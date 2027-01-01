//! The ledger's catalog failures, each a state the ledger has no
//! representation for. No OS: readings are handed in.

use super::*;
use seismic::memory::Wiring::Pageable;
use std::num::NonZeroU64;
use std::time::{Duration, Instant};

const GB: u64 = 1 << 30;

/// A load's shape: one store of one per-token history domain of 1024 f32
/// values a row, at 1024 tokens of context.
pub(crate) fn shape() -> Arc<LoadShape> {
    let component = magnitude_state::ComponentDescriptor::new(
        magnitude_state::LayerRef::Target(0),
        magnitude_state::CodecSpec::dense(seismic::DType::F32, 1024, 1024),
        1,
    )
    .expect("a component");
    let domains = vec![magnitude_state::HistoryDomainLayout::Token { components: vec![component] }];
    Arc::new(LoadShape { stores: vec![StoreShape::paged(domains, 1024, 16)] })
}

/// The rows of one page of [`shape`]'s history: a request's state is laid
/// out a page at a time.
pub(crate) fn page_rows() -> u64 {
    let shape = shape();
    let store = &shape.stores[0];
    store.domains[0].pages(&store.domains, store.context, store.max_advance).expect("its pages").page_rows as u64
}

/// A load's request slot of `bytes`.
fn slot(ledger: &Ledger, bytes: u64) -> Claim {
    ledger.change(|keeping| ledger.claim(&keeping.claims(), Need::RequestSlot { bytes })).expect("the slot fits")
}

/// `sequence`'s reservation of `pages` pages, drawn from `slot` first and
/// the rest beside it.
fn request(ledger: &Ledger, slot: &Claim, sequence: u64, pages: u64) -> Result<Reservation, Short> {
    ledger.change(|keeping| ledger.reserve(&keeping.claims(), slot, RequestId(sequence), pages * page_rows()))
}

/// A store's two pools' entries, each open while held: the records pool's,
/// which the bank's and backings' granules are charged to and which the
/// handle derefs to, and the state pool's.
struct Pools {
    records: Arc<dyn seismic::memory::Entry>,
    state: Arc<dyn seismic::memory::Entry>,
}

impl std::ops::Deref for Pools {
    type Target = Arc<dyn seismic::memory::Entry>;

    fn deref(&self) -> &Self::Target {
        &self.records
    }
}

/// A scope of its own, host RAM's ledger in it, and its granule pools'
/// entries ([`Pools`]), open while held.
fn host() -> (Ledgers, Ledger, Pools) {
    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let records = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(GB).unwrap()).blocks;
    let state = ledger.pool_block(PoolClass::HistoryState, NonZeroU64::new(GB).unwrap()).blocks;
    (scope, ledger, Pools { records, state })
}

/// Readings a reading interval apart, from one start.
struct Clock(Instant, u32);

impl Clock {
    fn new() -> Self {
        Self(Instant::now(), 0)
    }

    fn next(&mut self) -> Instant {
        self.1 += 1;
        self.0 + Duration::from_millis(100) * self.1
    }
}

/// No lag: every change shows at once.
const NOW: seismic::Lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };

/// A store of `total` bytes whose grant leaves `available`.
fn device(total: u64, available: u64) -> Reading {
    Reading::device(total, available, NOW)
}

/// Host RAM at `total`, `available` free above the OS's target and nothing
/// else: no cache, no cold pages, no paging, its counters showing the
/// machine as it is read.
pub(crate) fn host_sample(total: u64, available: u64) -> seismic::HostSample {
    let at = Instant::now();
    seismic::HostSample {
        at,
        page_bytes: 4096,
        total,
        supply: seismic::Supply { free_beyond_target: i64::try_from(available).expect("bytes fit i64"), clean_cache: 0, cold_reclaimable: 0 },
        reclaim_band: 0,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages::default(),
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: Some(seismic::OwnReclaimed::NONE),
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag: NOW,
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    }
}

/// Read `ledger` at `total` and `available`, bounded by a static host-memory
/// grant `grant` where given.
fn read(ledger: &Ledger, clock: &mut Clock, total: u64, available: u64, grant: Option<u64>) {
    let at = clock.next();
    let reading = match grant {
        None => device(total, available),
        Some(grant) => Reading::host_limit(&host_sample(total, available), grant),
    };
    ledger.read(ledger.sampled(at), reading);
}

/// A committed claim of exactly `bytes`, sized without any formula, and
/// allocated: memory the process made.
fn commit(ledger: &Ledger, bytes: u64) -> Claim {
    let claim = held(ledger, bytes).expect("the claim fits");
    ledger.change(|_| claim.entry().take(&claim.entry().change(), bytes, Pageable)).expect("the claim's own bytes");
    claim
}

/// A committed claim of exactly `bytes`, sized without any formula, none
/// of it allocated yet.
fn held(ledger: &Ledger, bytes: u64) -> Result<Claim, Short> {
    ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, bytes))
}

/// The OS file cache is supply, never others' memory: the same 48 GB
/// unified machine whose clean file cache holds 30 GB or 38 GB of the memory
/// others leave (the rest free) gives one room, one target and so one bank.
/// Main read 14.8 GB allocatable beside 29.7 GB of cache and 7.0 GB beside
/// 37.8 GB on one M4 Pro, sizing a 35B q4 bank to 147 slots, then 83.
#[test]
fn file_cache_is_supply_whatever_it_holds() {
    let estimate = |cache: u64| {
        let (_scope, ledger, _pool) = host();
        let (total, others) = (48 * GB, 8 * GB);
        let base = host_sample(total, 0);
        let sample = seismic::HostSample {
            supply: seismic::Supply { free_beyond_target: i64::try_from(total - others - cache).expect("bytes fit i64"), clean_cache: cache, cold_reclaimable: 0 },
            wired: Some(seismic::WiredFigures { limit: seismic::WiredLimit::Set(36 * GB), wire_count: GB, at: base.at }),
            ..base
        };
        ledger.read(ledger.sampled(Clock::new().next()), Reading::unified(&sample, u64::MAX));
        ledger.estimate()
    };
    let (thirty, thirty_eight) = (estimate(30 * GB), estimate(38 * GB));
    assert_eq!(thirty.others(), 8 * GB, "cache is no one's memory");
    assert_eq!(
        (thirty.others(), thirty.budget(), thirty.room(), thirty.target()),
        (thirty_eight.others(), thirty_eight.budget(), thirty_eight.room(), thirty_eight.target())
    );
}

/// Items 1, 31, 62: our own free is never other programs' memory: it
/// moves nothing until the next reading, which shows it, so it never
/// shrinks anything twice and never unloads.
#[test]
fn an_own_free_is_never_others_memory() {
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let weights = commit(&ledger, 40 * GB);
    let bank = ledger.cached(CacheKind::Bank, 20 * GB).expect("free room");
    read(&ledger, &mut clock, 64 * GB, 4 * GB, None);
    let before = ledger.estimate();
    assert_eq!(before.others(), 0);
    ledger.change(|_| {
        drop(bank);
        pool.freed(&pool.change(), 20 * GB, Pageable);
    });
    let freed = ledger.estimate();
    assert_eq!((freed.others(), freed.budget(), freed.guarantee()), (0, before.budget(), 0));
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none());
    read(&ledger, &mut clock, 64 * GB, 24 * GB, None);
    let shown = ledger.estimate();
    assert_eq!((shown.others(), shown.budget(), shown.guarantee()), (0, before.budget(), 0));
    drop(weights);
}

/// A Vulkan driver that shows our free two readings late shows it late in
/// its usage and its budget's grant alike, both read in one query: each
/// reading settles the driver's own entry to its usage less our blocks, so
/// the freed bytes stay counted as the driver's, never as others', until
/// the driver shows them free. Nothing moves meanwhile; then the driver's
/// entry drops by them and room grows by them.
#[test]
fn a_free_the_driver_shows_late_stays_the_drivers_until_it_shows() {
    use seismic::memory::Store as _;
    const TOTAL: u64 = 16 * GB;
    const FREED: u64 = 2 * GB;
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, TOTAL, TOTAL, None);
    let driver = ledger.own();
    let weights = commit(&ledger, 6 * GB);
    let scratch = commit(&ledger, FREED);
    // The driver's usage of the device heaps, each reading's: our blocks
    // until the free shows, two readings after it.
    let shown = [8 * GB, 8 * GB, 8 * GB, 6 * GB];
    let mut charged: Option<seismic::memory::Charge> = None;
    // One reading as `Sample::try_now` takes it, by the one function it
    // takes it with: `seismic_vulkan::Device::reconcile_driver_memory`
    // settles the driver's entry to the usage less our blocks and returns
    // the budget less that same usage, then the sample is stamped, then
    // `DeviceLedgers::read` reads the reconcile's grant.
    let mut reading = |usage: u64, ours: u64, charged: &mut Option<seismic::memory::Charge>| {
        let at = clock.next();
        let reconcile = || {
            let unheld = usage - ours;
            if charged.as_ref().map_or(0, seismic::memory::Charge::bytes) != unheld {
                ledger.change(|_| {
                    *charged = None;
                    *charged = (unheld > 0).then(|| seismic::memory::Charge::took(&driver.change(), &driver, unheld, Pageable));
                });
            }
            seismic::memory::Grant::of(TOTAL - usage)
        };
        let (sampled, grant, ()) = Sampled::reconciled(&ledger.store.changes, &|| at, reconcile, &|| ()).expect("no change of another thread is beside it");
        ledger.read(sampled, device(TOTAL, grant.left));
        ledger.estimate()
    };
    let before = reading(shown[0], 8 * GB, &mut charged);
    assert_eq!((before.others(), before.guarantee()), (0, 0));
    ledger.change(|_| {
        scratch.entry().freed(&scratch.entry().change(), FREED, Pageable);
        drop(scratch);
    });
    for usage in &shown[1..3] {
        let lagging = reading(*usage, 6 * GB, &mut charged);
        assert_eq!(lagging.others(), before.others(), "the freed bytes are never others'");
        assert_eq!(lagging.guarantee(), 0, "others rose by nothing");
        assert_eq!(lagging.cap(), before.cap(), "no settle or harm step");
        assert_eq!(lagging.room(), before.room(), "the driver still counts them");
        assert_eq!(charged.as_ref().map(seismic::memory::Charge::bytes), Some(FREED), "the driver's entry holds them");
        assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none(), "no shortage, so nothing yields, preempts or unloads");
    }
    let shown_free = reading(shown[3], 6 * GB, &mut charged);
    assert!(charged.is_none(), "the driver's entry drops by them");
    assert_eq!(shown_free.others(), before.others());
    assert_eq!(shown_free.room(), before.room() + FREED, "room grows by them");
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none());
    assert_eq!(ledger.allocated(), 6 * GB);
    drop(weights);
}

/// Bytes a GPU fence still reads stay held in their own entry until the
/// fence completes and the free returns: what the ledger holds covers them,
/// so no claim takes them meanwhile.
#[test]
fn a_fenced_free_stays_held_until_its_fence_completes() {
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 16 * GB, 16 * GB, None);
    let retired = ledger.cached(CacheKind::Bank, 10 * GB).expect("free room");
    // The fence is in flight: the holder keeps its handle.
    let fenced = retired;
    assert_eq!(ledger.estimate().cache(), 10 * GB);
    assert!(ledger.cached(CacheKind::Prefix, 7 * GB).is_err(), "the fenced bytes are not free");
    // The fence completes; the free returns.
    ledger.change(|_| {
        drop(fenced);
        pool.freed(&pool.change(), 10 * GB, Pageable);
    });
    assert_eq!(ledger.estimate().cache(), 0);
    assert!(ledger.cached(CacheKind::Prefix, 7 * GB).is_ok());
}

/// Items 2, 25: memory the process claims and backs is never read as other
/// programs taking it, so it sets no guarantee and moves no budget.
#[test]
fn own_claims_are_never_others_taking_memory() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 40 * GB, None);
    let idle = ledger.estimate();
    assert_eq!(idle.others(), (24 * GB));
    let mut held = Vec::new();
    for step in 1..=10 {
        held.push(commit(&ledger, 2 * GB));
        read(&ledger, &mut clock, 64 * GB, 40 * GB - step * 2 * GB, None);
        let backed = ledger.estimate();
        assert_eq!(backed.others(), (24 * GB));
        assert_eq!(backed.guarantee(), 0);
        assert_eq!(backed.budget(), idle.budget());
    }
}

/// Item 23: the guarantee is others' rise between the last two readings
/// alone: never a forecast scaled by our own release latency, and nothing
/// of the process's own (a request's state is committed ahead of the
/// rows it writes).
#[test]
fn the_guarantee_is_others_rise_only() {
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 30 * GB);
    let bank = ledger.cached(CacheKind::Bank, 20 * GB).expect("free room");
    read(&ledger, &mut clock, 64 * GB, 14 * GB, None);
    ledger.change(|_| {
        drop(bank);
        pool.freed(&pool.change(), 20 * GB, Pageable);
    });
    // Our free, shown: no term of it.
    read(&ledger, &mut clock, 64 * GB, 34 * GB, None);
    assert_eq!(ledger.estimate().guarantee(), 0);
    // Another program takes 2 GB in one interval.
    read(&ledger, &mut clock, 64 * GB, 32 * GB, None);
    assert_eq!(ledger.estimate().guarantee(), 2 * GB);
}

/// Others' rise stands across a reading that cannot judge it: the process's
/// own free, read before every figure shows it, leaves the guarantee the
/// rise it answered, so our own resize never reads as others' rise ending.
#[test]
fn our_own_change_out_of_step_keeps_others_rise() {
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 30 * GB);
    let bank = ledger.cached(CacheKind::Bank, 20 * GB).expect("free room");
    read(&ledger, &mut clock, 64 * GB, 14 * GB, None);
    // Another program takes 2 GB in one interval.
    read(&ledger, &mut clock, 64 * GB, 12 * GB, None);
    assert_eq!(ledger.estimate().guarantee(), 2 * GB);
    // The bank's cache yields; a reading whose figures show it a second
    // late judges no rise of others', and keeps the one it had.
    ledger.change(|_| {
        drop(bank);
        pool.freed(&pool.change(), 20 * GB, Pageable);
    });
    let late = seismic::Lag { release: Duration::from_secs(1), growth: Duration::from_secs(1) };
    ledger.read(ledger.sampled(clock.next()), Reading::device(64 * GB, 12 * GB, late));
    assert!(ledger.estimate().pending(), "the free is not yet shown");
    assert_eq!(ledger.estimate().guarantee(), 2 * GB, "others' rise stands across our own change");
}

/// A growth freed before the figures show it, where a release shows at
/// once and a growth late (a Linux cgroup's 2 s statistics flush): the
/// release shows no sooner than the growth it returns, so the process reads
/// as holding what it held before both, never less, and others hold
/// nothing throughout.
#[test]
fn a_growth_freed_before_it_shows_reads_as_neither() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let cgroup = seismic::Lag { release: Duration::ZERO, growth: Duration::from_secs(2) };
    let staging = commit(&ledger, 16 << 20);
    ledger.read(ledger.sampled(clock.next()), Reading::device(64 * GB, 64 * GB, cgroup));
    drop(staging);
    ledger.read(ledger.sampled(clock.next()), Reading::device(64 * GB, 64 * GB, cgroup));
    let estimate = ledger.estimate();
    assert!(estimate.pending(), "the growth is not yet shown, nor the release after it");
    assert_eq!(estimate.others(), 0);
    for _ in 0..20 {
        clock.next();
    }
    ledger.read(ledger.sampled(clock.next()), Reading::device(64 * GB, 64 * GB, cgroup));
    let estimate = ledger.estimate();
    assert!(!estimate.pending(), "both show once the growth's lag has passed");
    assert_eq!(estimate.others(), 0);
}

/// Items 35, 43: the budget is what the process holds plus what the OS
/// has available, bounded by a grant: never others' pages the OS would
/// compress or swap, never a figure counted twice.
#[test]
fn the_budget_is_held_and_available() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 48 * GB, 48 * GB, None);
    let _weights = commit(&ledger, 12 * GB);
    let _prefix = ledger.cached(CacheKind::Prefix, 2 * GB).expect("free room");
    read(&ledger, &mut clock, 48 * GB, 10 * GB, None);
    let snapshot = ledger.estimate();
    assert_eq!((snapshot.committed(), snapshot.cache()), (12 * GB, 2 * GB));
    assert_eq!(snapshot.budget(), 12 * GB + 2 * GB + 10 * GB);
    assert_eq!(snapshot.others(), (48 * GB - 10 * GB - 14 * GB));
    read(&ledger, &mut clock, 48 * GB, 10 * GB, Some(20 * GB));
    assert_eq!(ledger.estimate().budget(), 20 * GB);
}

/// Items 53, 61: other programs' memory lowers the budget as they take it
/// and raises it as they let it go, by the same reading; nothing of ours
/// moves it.
#[test]
fn others_memory_moves_the_budget_both_ways() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 20 * GB);
    read(&ledger, &mut clock, 64 * GB, 44 * GB, None);
    let alone = ledger.estimate();
    assert_eq!(alone.others(), 0);
    read(&ledger, &mut clock, 64 * GB, 19 * GB, None);
    let beside = ledger.estimate();
    assert_eq!(beside.others(), (25 * GB));
    assert_eq!(beside.budget(), alone.budget() - 25 * GB);
    assert_eq!(beside.guarantee(), 25 * GB);
    read(&ledger, &mut clock, 64 * GB, 19 * GB, None);
    assert_eq!(ledger.estimate().guarantee(), 0);
    read(&ledger, &mut clock, 64 * GB, 44 * GB, None);
    let after = ledger.estimate();
    assert_eq!(after.budget(), alone.budget());
    assert_eq!(after.guarantee(), 0);
}

/// Items 10, 19: a store has one ledger in a scope, whoever asks for it,
/// and readings from several holders never mix.
#[test]
fn a_store_has_one_ledger() {
    let scope = Ledgers::new();
    let one = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let two = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let mut clock = Clock::new();
    read(&two, &mut clock, 64 * GB, 64 * GB, None);
    let _claim = commit(&one, 5 * GB);
    assert_eq!(two.estimate().committed(), 5 * GB);
    read(&two, &mut clock, 64 * GB, 30 * GB, None);
    let stale = clock.0 + Duration::from_millis(50);
    one.read(one.sampled(stale), device(64 * GB, 1 * GB));
    assert_eq!(one.estimate().others(), (64 * GB - 30 * GB - 5 * GB));
    let other = Ledgers::new().ledger(seismic::StoreIdentity::HostRam, shape());
    assert!(other.entries().is_empty());
}

/// Item 20: every figure of a decision comes from one reading.
#[test]
fn a_snapshot_is_one_reading() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, Some(50 * GB));
    let _claim = commit(&ledger, 8 * GB);
    read(&ledger, &mut clock, 64 * GB, 40 * GB, Some(50 * GB));
    let snapshot = ledger.estimate();
    let _more = commit(&ledger, 4 * GB);
    read(&ledger, &mut clock, 64 * GB, 10 * GB, Some(50 * GB));
    let others = snapshot.others();
    assert_eq!(snapshot.committed(), 8 * GB);
    assert_eq!(others, 64 * GB - 40 * GB - 8 * GB);
    assert_eq!(snapshot.budget(), (64 * GB - others).min(50 * GB));
}

/// Item 46: the process's own memory never unloads it. The budget is
/// what it holds plus the store's supply, under a grant whose ceiling is
/// what it holds plus what the grant leaves, so committed memory never
/// exceeds it; a claim past it is refused instead.
#[test]
fn a_full_store_refuses_and_never_unloads() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, Some(32 * GB));
    let _weights = commit(&ledger, 30 * GB);
    // Other programs take everything else, and the grant leaves nothing.
    read(&ledger, &mut clock, 64 * GB, 34 * GB, Some(30 * GB));
    read(&ledger, &mut clock, 64 * GB, 34 * GB, Some(30 * GB));
    let full = ledger.estimate();
    assert_eq!(full.budget(), 30 * GB);
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none());
    assert!(matches!(held(&ledger, 1), Err(Short { over: 1, .. })));
}

/// Item 46: others squeezing the load at one reading is a real shortage,
/// but one reading decides no unload: others' rise stops at the next, the
/// guarantee falls to zero and the load stays.
#[test]
fn a_squeeze_at_one_reading_never_unloads() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 50 * GB);
    read(&ledger, &mut clock, 64 * GB, 14 * GB, None);
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none());
    // Others take 12 GB in one interval: 2 GB stay free.
    read(&ledger, &mut clock, 64 * GB, 2 * GB, None);
    let squeezed = ledger.estimate();
    assert_eq!(squeezed.guarantee(), 12 * GB);
    let shortage = ledger.shortage(&std::collections::BTreeSet::new()).expect("the guarantee cannot be kept");
    assert!(matches!(shortage.cause, shortage::Cause::RiseShort { over } if over == 10 * GB));
    assert!(!shortage.response.unload, "one reading decides nothing");
    // Others stop rising: the guarantee falls to zero, and the load stays.
    read(&ledger, &mut clock, 64 * GB, 2 * GB, None);
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none());
}

/// Others rising past what the budget holds beside committed memory is a
/// rise shortfall: relieved where it can be, new work waiting, never an
/// unload, however many readings it spans. A request refused for room
/// waits for the next reading.
#[test]
fn a_rise_shortfall_never_unloads() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 50 * GB);
    let slot = slot(&ledger, 0);
    read(&ledger, &mut clock, 64 * GB, 14 * GB, None);
    for available in [4, 1, 0] {
        read(&ledger, &mut clock, 64 * GB, available * GB, None);
        let shortage = ledger.shortage(&std::collections::BTreeSet::new()).expect("others' rise is a real shortage");
        assert!(matches!(shortage.cause, shortage::Cause::RiseShort { .. }), "{:?}", shortage.cause);
        assert!(shortage.response.admission_waits && !shortage.response.unload, "a rise shortfall never unloads");
    }
    read(&ledger, &mut clock, 64 * GB, 0, None);
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none(), "others stopped rising");
    assert!(request(&ledger, &slot, 1, 1).is_err(), "no room for a request");
    assert_eq!(ledger.standing(), Some(Standing::Wait), "the refused request waits for a reading");
    read(&ledger, &mut clock, 64 * GB, 0, None);
    assert_eq!(ledger.standing(), None, "a reading answers the wait");
}

/// Free memory below the OS's target reads whole: others' growth into the
/// OS's reserve is their rise, and a budget it takes below what is
/// committed is a floor shortfall.
#[test]
fn free_below_the_target_reads_as_others_rise_and_a_shortfall() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    let read_free = |ledger: &Ledger, clock: &mut Clock, free: i64| {
        let sample = seismic::HostSample { supply: seismic::Supply { free_beyond_target: free, clean_cache: 0, cold_reclaimable: 0 }, ..host_sample(64 * GB, 0) };
        ledger.read(ledger.sampled(clock.next()), Reading::host(&sample));
    };
    read_free(&ledger, &mut clock, 64 * GB as i64);
    let _weights = commit(&ledger, 50 * GB);
    read_free(&ledger, &mut clock, 14 * GB as i64);
    read_free(&ledger, &mut clock, 0);
    read_free(&ledger, &mut clock, -2 * GB as i64);
    let below = ledger.estimate();
    assert_eq!((below.supply(), below.guarantee(), below.budget()), (-2 * GB as i64, 2 * GB, 48 * GB), "the dip is others' rise, the budget below what is committed");
    let shortage = ledger.shortage(&std::collections::BTreeSet::new()).expect("committed past the budget");
    assert_eq!(shortage.cause, shortage::Cause::FloorShort { over: 2 * GB });
}

/// A floor shortfall following a rise shortfall that stood past λ is
/// judged from its own first reading: one reading of it decides nothing.
#[test]
fn a_floor_shortfall_after_a_standing_rise_waits_its_own_lambda() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = held(&ledger, 50 * GB).expect("room");
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    for available in [55, 52] {
        read(&ledger, &mut clock, 64 * GB, available * GB, None);
        let shortage = ledger.shortage(&std::collections::BTreeSet::new()).expect("others' rise is a real shortage");
        assert!(matches!(shortage.cause, shortage::Cause::RiseShort { .. }), "{:?}", shortage.cause);
    }
    read(&ledger, &mut clock, 64 * GB, 45 * GB, None);
    let floor = ledger.shortage(&std::collections::BTreeSet::new()).expect("the budget is short of what is committed");
    assert!(matches!(floor.cause, shortage::Cause::FloorShort { .. }), "{:?}", floor.cause);
    assert!(!floor.response.unload, "the rise's span is no part of the floor's");
    read(&ledger, &mut clock, 64 * GB, 45 * GB, None);
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).expect("still short").response.unload, "past its own λ: unload");
}

/// A floor shortfall (the budget short of what is committed) that holds
/// on readings spanning the store's λ, with nothing to relieve it and no
/// change of the process's pending, unloads; one reading decides nothing.
#[test]
fn a_floor_shortfall_past_lambda_unloads() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = held(&ledger, 50 * GB).expect("room");
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none());
    read(&ledger, &mut clock, 64 * GB, 40 * GB, None);
    let first = ledger.shortage(&std::collections::BTreeSet::new()).expect("the budget is short of what is committed");
    assert!(matches!(first.cause, shortage::Cause::FloorShort { over } if over == 10 * GB), "{:?}", first.cause);
    assert!(!first.response.unload, "one reading decides nothing");
    read(&ledger, &mut clock, 64 * GB, 40 * GB, None);
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).expect("still short").response.unload, "past λ, nothing to give: unload");
}

/// Each reading is answered once: asking again at a later event with no
/// new reading yields nothing more, however long the shortage stands, and
/// the shortage still stands until a reading clears it.
#[test]
fn a_shortage_is_answered_once_per_reading() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 56 * GB);
    let _bank = ledger.cached(CacheKind::Bank, 2 * GB).expect("free room");
    read(&ledger, &mut clock, 64 * GB, 6 * GB, None);
    read(&ledger, &mut clock, 64 * GB, GB, None);
    let shortage = ledger.shortage(&std::collections::BTreeSet::new()).expect("others rose by 5 GB: the budget holds 59, the weights and the rise 61");
    assert_eq!(shortage.response.relief.as_ref().map(ReliefPlan::covers), Some(2 * GB), "the whole cache");
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none(), "the reading was answered");
    assert!(matches!(ledger.standing(), Some(Standing::Shortage(_))), "and still stands");
    read(&ledger, &mut clock, 64 * GB, GB, None);
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none(), "others stopped rising: the next reading clears it");
    assert_eq!(ledger.standing(), None);
}

/// A rise shortfall covered by cache with cache remaining above floor yields
/// only the shortfall and never holds admission back (§4.5).
#[test]
fn a_rise_shortfall_covered_by_cache_above_floor_does_not_wait_admission() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 4 * GB);
    let bank = ledger.cached(CacheKind::Bank, 8 * GB).expect("free room");
    // Baseline: others hold 38 GB, supply 14 GB (budget 26 GB).
    read(&ledger, &mut clock, 64 * GB, 14 * GB, None);
    // Others rise by 13 GB -> supply 1 GB, budget 13 GB, guarantee 13 GB.
    // committed (4 GB) + guarantee (13 GB) - budget (13 GB) = 4 GB < bank (8 GB).
    read(&ledger, &mut clock, 64 * GB, GB, None);
    let shortage = ledger.shortage(&std::collections::BTreeSet::new()).expect("rise shortfall");
    assert_eq!(shortage.cause, shortage::Cause::RiseShort { over: 4 * GB });
    assert!(!shortage.response.admission_waits, "cache covers the shortfall with 4 GB remaining above floor");
    assert!(!shortage.response.unload);
    let plan = shortage.response.relief.expect("cache covers the rise shortfall");
    assert!(plan.preempt().is_empty());
    assert_eq!(plan.covers(), 4 * GB);
    let owed = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle));
    assert_eq!(owed.yielded, 4 * GB);
    assert_eq!(bank.bytes(), 4 * GB, "bank remains above floor after covering the shortfall");
}

/// A rise shortfall exceeding cache with no evictable requests still drains
/// all remaining cache to floor (Step 1 of §4.5) alongside waiting admission.
#[test]
fn a_rise_shortfall_past_cache_drains_cache_before_waiting_admission() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 4 * GB);
    let bank = ledger.cached(CacheKind::Bank, 8 * GB).expect("free room");
    // Baseline: others hold 32 GB, supply 20 GB (budget 32 GB).
    read(&ledger, &mut clock, 64 * GB, 20 * GB, None);
    // Others rise by 19 GB -> supply 1 GB, budget 13 GB, guarantee 19 GB.
    // committed (4 GB) + guarantee (19 GB) - budget (13 GB) = 10 GB > bank (8 GB).
    read(&ledger, &mut clock, 64 * GB, GB, None);
    let shortage = ledger.shortage(&std::collections::BTreeSet::new()).expect("rise shortfall past cache");
    assert_eq!(shortage.cause, shortage::Cause::RiseShort { over: 10 * GB });
    assert!(shortage.response.admission_waits, "bank drains to floor and cannot cover the full rise");
    assert!(!shortage.response.unload);
    let plan = shortage.response.relief.expect("remaining cache drains to floor");
    assert!(plan.preempt().is_empty());
    assert_eq!(plan.covers(), 8 * GB);
    let owed = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle));
    assert_eq!(owed.yielded, 8 * GB);
    assert_eq!(bank.bytes(), 0, "bank reached its floor");
}

/// A floor shortfall larger than remaining cache drains cache to floor first
/// (never unloading on a reading that yielded cache), and unloads only on a
/// subsequent reading past λ once cache is empty.
#[test]
fn a_floor_shortfall_with_cache_drains_cache_before_unloading() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = held(&ledger, 50 * GB).expect("room");
    let bank = ledger.cached(CacheKind::Bank, 4 * GB).expect("free room");
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    // Drop supply to 40 GB -> budget = 4 GB (cached) + 40 GB = 44 GB (FloorShort over 6 GB > bank 4 GB).
    read(&ledger, &mut clock, 64 * GB, 40 * GB, None);
    let first = ledger.shortage(&std::collections::BTreeSet::new()).expect("floor shortfall");
    assert_eq!(first.cause, shortage::Cause::FloorShort { over: 6 * GB });
    assert!(first.response.admission_waits);
    assert!(!first.response.unload, "must drain cache before unloading");
    let plan = first.response.relief.expect("remaining cache drains to floor");
    assert_eq!(plan.covers(), 4 * GB);
    ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle));
    assert_eq!(bank.bytes(), 0);
    // Next reading past λ with cache empty: now unloads.
    read(&ledger, &mut clock, 64 * GB, 40 * GB, None);
    let second = ledger.shortage(&std::collections::BTreeSet::new()).expect("floor shortfall persists");
    assert!(second.response.relief.is_none());
    assert!(second.response.unload, "past λ with cache at floor: unload");
}

/// The same squeeze beside a later request: relief has its reservation to
/// take, so the plan preempts it and nothing unloads.
#[test]
fn a_squeeze_with_a_later_request_preempts_it_instead() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 40 * GB);
    let page = ledger.bytes(&Need::Request { sequence: RequestId(1), rows: page_rows() });
    let slot = slot(&ledger, page);
    let _first = request(&ledger, &slot, 1, 1).expect("the slot");
    let _second = request(&ledger, &slot, 2, (8 * GB).div_ceil(page)).expect("room");
    let held = ledger.estimate().committed();
    read(&ledger, &mut clock, 64 * GB, 64 * GB - held, None);
    read(&ledger, &mut clock, 64 * GB, 1 * GB, None);
    let shortage = ledger.shortage(&[1, 2].map(RequestId).into()).expect("the guarantee cannot be kept");
    assert_eq!(shortage.response.relief.as_ref().map(ReliefPlan::preempt), Some(&[RequestId(2)][..]));
    assert!(!shortage.response.unload, "the second request is preemptible");
}

/// Four requests of one page each, the first drawn from the slot, beside a
/// retained prefix of a page and a bank filling the rest of a 40 GB grant;
/// the slot and the page's bytes.
fn four_requests(ledger: &Ledger) -> ([Reservation; 4], (Cached, Cached), Claim, u64) {
    let mut clock = Clock::new();
    read(ledger, &mut clock, 64 * GB, 64 * GB, Some(40 * GB));
    let page = ledger.bytes(&Need::Request { sequence: RequestId(1), rows: page_rows() });
    let slot = slot(ledger, page);
    let requests = [1, 2, 3, 4].map(|sequence| request(ledger, &slot, sequence, 1).expect("room"));
    let prefix = ledger.cached(CacheKind::Prefix, page).expect("room");
    let bank = ledger.cached(CacheKind::Bank, ledger.estimate().budget() - 5 * page).expect("the rest");
    (requests, (bank, prefix), slot, page)
}

/// A relief plan takes cache, then the requests admitted after the first,
/// the latest first and just enough, never the first nor one its holder
/// cannot evict now; it exists whole or not at all, and none takes
/// nothing: a need past what yields leaves the bank as it was.
#[test]
fn a_relief_plan_covers_its_need_whole_or_takes_nothing() {
    let (_scope, ledger, _pool) = host();
    let (_requests, (bank, prefix), _slot, page) = four_requests(&ledger);
    let cached = bank.bytes() + prefix.bytes();
    let every = [1, 2, 3, 4].map(RequestId).into();
    let plan = ledger.plan_relief(cached + 2 * page, Relief::CacheAndRequests(&every), crate::memory::ledger::Frees::Room).expect("the cache and two requests cover it");
    assert_eq!(plan.preempt(), [RequestId(4), RequestId(3)]);
    let held = [1, 2, 3].map(RequestId).into();
    let around = ledger.plan_relief(cached + 2 * page, Relief::CacheAndRequests(&held), crate::memory::ledger::Frees::Room).expect("the cache and two evictable requests cover it");
    assert_eq!(around.preempt(), [RequestId(3), RequestId(2)], "the request its holder cannot evict is never named");
    assert_eq!(ledger.plan_relief(cached + 4 * page, Relief::CacheAndRequests(&every), crate::memory::ledger::Frees::Room), None, "the first request is never preempted");
    assert_eq!(ledger.plan_relief(cached + 1, Relief::CacheOnly, crate::memory::ledger::Frees::Room), None, "cache alone cannot cover it");
    let after = ledger.estimate();
    assert_eq!((after.cache_of(CacheKind::Bank), after.cache_of(CacheKind::Prefix)), (cached - page, page), "no plan took the bank or the prefix");
    let owed = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle));
    assert_eq!((owed.yielded, owed.preempt), (cached, vec![RequestId(4), RequestId(3)]));
    assert_eq!((bank.bytes(), prefix.bytes()), (0, 0), "the plan carried out whole");
}

/// An invariant broken under the ledger's lock panics as itself: the
/// handles dropped while unwinding never touch the ledger it poisoned, so
/// the test binary goes on.
#[test]
#[should_panic(expected = "a request's state is reserved by its own path, never in units")]
fn an_invariant_broken_under_the_lock_panics_as_itself() {
    let (_scope, ledger, _pool) = host();
    let (_requests, _cache, _slot, _page) = four_requests(&ledger);
    let _ = ledger.change(|keeping| ledger.claim_units(&keeping.claims(), CommittedKind::Request(RequestId(5)), NonZeroU64::new(1).unwrap(), 1));
}

/// A claim shrinks by bytes its holder freed and claims no more: its bytes
/// and what it allocated fall together, the store's free room rising by
/// them.
#[test]
fn a_claim_shrinks_by_what_its_holder_freed() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 60 * GB, None);
    let (claim, units) = ledger.change(|keeping| ledger.claim_units(&keeping.claims(), CommittedKind::GroupClass, NonZeroU64::new(GB).unwrap(), 3));
    assert_eq!(units, 3);
    ledger.change(|_| claim.entry().take(&claim.entry().change(), 3 * GB, Pageable)).expect("the claim's own bytes");
    let free = ledger.estimate().free();
    ledger.change(|_| claim.entry().freed(&claim.entry().change(), GB, Pageable));
    assert_eq!((claim.bytes(), claim.allocated_bytes()), (2 * GB, 2 * GB));
    assert_eq!(ledger.estimate().free(), free + GB);
}

/// A claim takes cache synchronously and is refused only where committed
/// memory with it exceeds the budget; admission is the same check. Free
/// room inside the guarantee (here others' rise holds it) is the claim's only
/// once cache is gone: the guarantee is the state's growth's room.
#[test]
fn a_claim_takes_cache_and_is_refused_only_past_the_budget() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 20 * GB);
    let _bank = ledger.cached(CacheKind::Bank, 20 * GB).expect("free room");
    // Another program holds 20 GB: 4 GB are free.
    read(&ledger, &mut clock, 64 * GB, 4 * GB, None);
    assert_eq!(ledger.covers(None, 10 * GB), Ok(()));
    let _taken = held(&ledger, 10 * GB).expect("cache yields to it");
    let snapshot = ledger.estimate();
    assert_eq!(snapshot.committed(), 30 * GB);
    // The free 4 GB lie in the guarantee: 10 GB of the bank's.
    assert!(snapshot.guarantee() >= 4 * GB, "others' rise holds the free room: {}", snapshot.guarantee());
    assert_eq!(snapshot.cache(), 10 * GB);
    let short = Short::new(ledger.store(), 15 * GB, GB);
    assert_eq!(ledger.covers(None, 15 * GB), Err(short.clone()));
    assert!(matches!(held(&ledger, 15 * GB), Err(refused) if refused == short));
}

/// Every claim counts the store's supply from the first reading: free memory
/// above the OS's target, clean file cache, and cold reclaimable pages (minus
/// any unwired idle cache when the OS gives no own cold share).
#[test]
fn every_claim_counts_the_supply() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    let sample = host_sample(64 * GB, 4 * GB);
    let sample = seismic::HostSample {
        supply: seismic::Supply { clean_cache: 6 * GB, cold_reclaimable: 3 * GB, ..sample.supply },
        cold: seismic::ColdPages { machine: 6 * GB, own: None },
        ..sample
    };
    ledger.read(ledger.sampled(clock.next()), Reading::host(&sample));
    assert_eq!(ledger.estimate().free(), 13 * GB, "first reading counts cold reclaimable pages so loads never starve");
    let floor = held(&ledger, 13 * GB).expect("the supply covers it");
    assert!(ledger.covers(None, 1).is_err(), "what it took is held");
    drop(floor);
    let drafter_claim = commit(&ledger, 2 * GB);
    let drafter_reclaimer = LocalReclaimer::new(|_, _| Ok(ReclaimOutcome::AtFloor));
    let idle_drafter = ledger.change(|_| {
        drafter_claim.into_cache(
            CacheKind::Drafter,
            Reclaim::Backed(Arc::downgrade(&drafter_reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
        )
    });
    ledger.read(ledger.sampled(clock.next()), Reading::host(&sample));
    assert_eq!(ledger.estimate().supply(), 11 * GB as i64, "idle cache reduces unknown-owner cold supply conservatively");
    assert_eq!(ledger.estimate().free(), 11 * GB);
    let entry = idle_drafter.entry();
    ledger.change(|_| {
        entry.freed(&entry.change(), 2 * GB, Pageable);
        drop(idle_drafter);
    });
}

/// A reading whose supply exceeds its total is no reading.
#[test]
#[should_panic(expected = "a device's grant leaves")]
fn a_supply_past_the_total_is_an_invariant_violation() {
    let _ = device(8 * GB, 9 * GB);
}

/// The user's shrink cascades (55→20 and 76→20 bank slots ~100 ms apart):
/// a reading sampled before a shrink reached the ledger after it, read the
/// freed bytes as others' and set the guarantee by them, and the next
/// shrink was larger. A shrink never raises others or the guarantee,
/// whichever side of it the reading was sampled on.
#[test]
fn a_shrink_never_raises_others_or_the_guarantee() {
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 30 * GB);
    let mut bank: Vec<Cached> = (0..4).map(|_| ledger.cached(CacheKind::Bank, 5 * GB).expect("free room")).collect();
    // Other programs hold 4 GB.
    read(&ledger, &mut clock, 64 * GB, 64 * GB - 4 * GB - 50 * GB, None);
    read(&ledger, &mut clock, 64 * GB, 64 * GB - 4 * GB - 50 * GB, None);
    let before = ledger.estimate();
    assert_eq!((before.others(), before.guarantee()), (4 * GB, 0));
    while let Some(slice) = bank.pop() {
        // Sampled with the slice held, paired after its free.
        let held = ledger.estimate().allocated();
        let at = ledger.sampled(clock.next());
        let sampled = device(64 * GB, 64 * GB - 4 * GB - held);
        ledger.change(|_| {
            drop(slice);
            pool.freed(&pool.change(), 5 * GB, Pageable);
        });
        ledger.read(at, sampled);
        let after = ledger.estimate();
        assert_eq!((after.others(), after.guarantee(), after.budget()), (4 * GB, 0, before.budget()));
        // The next reading shows the free.
        read(&ledger, &mut clock, 64 * GB, 64 * GB - 4 * GB - ledger.estimate().allocated(), None);
        let shown = ledger.estimate();
        assert_eq!((shown.others(), shown.guarantee(), shown.budget()), (4 * GB, 0, before.budget()));
        assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none());
    }
}

/// A change that lands while a sample reads the OS (one bank slot backed
/// beside it) could show in one figure and not the other, or in the figure
/// and not the sample's place among the changes: such a sample does not
/// stand, and the one that does pairs exactly.
#[test]
fn a_sample_a_change_falls_within_is_taken_again() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 30 * GB);
    read(&ledger, &mut clock, 64 * GB, 64 * GB - 4 * GB - 30 * GB, None);
    let slot = std::cell::RefCell::new(None);
    let reads = std::cell::Cell::new(0);
    let at = clock.next();
    let figure = || {
        reads.set(reads.get() + 1);
        let figure = 64 * GB - 4 * GB - ledger.estimate().allocated();
        // The first read's figure is taken, then a slot lands beside it.
        if slot.borrow().is_none() {
            *slot.borrow_mut() = Some(ledger.cached(CacheKind::Bank, GB).expect("free room"));
        }
        figure
    };
    assert!(Sampled::attempt(&ledger.store.changes, &|| at, &figure, 0).is_none(), "the sample the slot fell within does not stand");
    let (sampled, figure) = Sampled::attempt(&ledger.store.changes, &|| at, &figure, 0).expect("the next stands");
    assert_eq!(reads.get(), 2);
    ledger.read(sampled, device(64 * GB, figure));
    assert_eq!((ledger.estimate().others(), ledger.estimate().guarantee()), (4 * GB, 0));
}

/// A shrink's memory is freed before its ledger record is written (the
/// release thread unmaps, the record follows): within the change that
/// spans both, no sample stands, so none reads the freed memory as others'
/// while the ledger still counts it; after it, others are exact. Others
/// never move.
#[test]
fn a_free_before_its_record_never_moves_others() {
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 30 * GB);
    let slice = ledger.cached(CacheKind::Bank, 8 * GB).expect("free room");
    read(&ledger, &mut clock, 64 * GB, 64 * GB - 4 * GB - 38 * GB, None);
    let used = std::cell::Cell::new(4 * GB + 38 * GB);
    let at = clock.next();
    let figure = || 64 * GB - used.get();
    ledger.store.changes.back(|_| {
        // The OS frees the slice; the ledger has not recorded it yet.
        used.set(4 * GB + 30 * GB);
        assert!(Sampled::attempt(&ledger.store.changes, &|| at, &figure, 0).is_none(), "no sample stands between the free and its record");
        drop(slice);
        pool.freed(&pool.change(), 8 * GB, Pageable);
        assert!(Sampled::attempt(&ledger.store.changes, &|| at, &figure, 0).is_none(), "nor before the change ends");
    });
    let (sampled, available) = Sampled::attempt(&ledger.store.changes, &|| at, &figure, 0).expect("a sample stands once the change ended");
    ledger.read(sampled, device(64 * GB, available));
    let after = ledger.estimate();
    assert_eq!((after.others(), after.guarantee()), (4 * GB, 0));
}

/// A host tier's slot backed at load, as the bank opens and before any
/// served bank exists, is allocated by the pool's block within one change
/// with its backing: between the slot's memory landing and its record no
/// sample stands, and after both others are exact. Others never move.
#[test]
fn a_slot_backed_at_load_before_its_record_never_moves_others() {
    let (scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 30 * GB);
    read(&ledger, &mut clock, 64 * GB, 64 * GB - 4 * GB - 30 * GB, None);
    // The tier's claim, held by the bank from its open.
    let backing = ledger.change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 8 * GB)).expect("room");
    let used = std::cell::Cell::new(4 * GB + 30 * GB);
    let at = clock.next();
    let figure = || 64 * GB - used.get();
    scope.changes().back(|_| {
        // The slot's memory lands; its record has not.
        used.set(4 * GB + 32 * GB);
        assert!(Sampled::attempt(&ledger.store.changes, &|| at, &figure, 0).is_none(), "no sample stands between the backing and its record");
        pool.take(&pool.change(), 2 * GB, Pageable).expect("the backing holds the block's granules");
    });
    drop(backing);
    let (sampled, available) = Sampled::attempt(&ledger.store.changes, &|| at, &figure, 0).expect("a sample stands once the change ended");
    ledger.read(sampled, device(64 * GB, available));
    let after = ledger.estimate();
    assert_eq!((after.others(), after.guarantee()), (4 * GB, 0));
}

/// Every reading lets go of every change it shows: the journal holds only
/// what samples to come may not show.
#[test]
fn readings_bound_the_journal() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let mut held: Vec<Claim> = (0..32).map(|_| commit(&ledger, GB)).collect();
    while let Some(claim) = held.pop() {
        drop(claim);
        assert!(ledger.estimate().pending());
        let allocated = ledger.state().allocated;
        read(&ledger, &mut clock, 64 * GB, 64 * GB - allocated, None);
        assert!(!ledger.estimate().pending(), "a reading lets go of what every later sample shows");
    }
    read(&ledger, &mut clock, 64 * GB, 60 * GB, None);
    assert_eq!(ledger.estimate().others(), 4 * GB);
}

/// The user's rebounds (45→79, 52→114 within a second): a reading sampled
/// before a growth reached the ledger after it, read others as having let
/// go of the growth's bytes, and the next true reading as their rise. A
/// growth never lowers others, and the reading after it raises nothing:
/// the guarantee stays what others' rise before the growth left it.
#[test]
fn a_growth_never_lowers_others() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 30 * GB);
    read(&ledger, &mut clock, 64 * GB, 64 * GB - 4 * GB - 30 * GB, None);
    let before = ledger.estimate();
    let mut bank = Vec::new();
    for _ in 0..4 {
        let held = ledger.estimate().allocated();
        let at = ledger.sampled(clock.next());
        let sampled = device(64 * GB, 64 * GB - 4 * GB - held);
        bank.push(ledger.cached(CacheKind::Bank, 5 * GB).expect("free room"));
        ledger.read(at, sampled);
        assert_eq!((ledger.estimate().others(), ledger.estimate().budget()), (4 * GB, before.budget()));
        read(&ledger, &mut clock, 64 * GB, 64 * GB - 4 * GB - ledger.estimate().allocated(), None);
        let shown = ledger.estimate();
        assert_eq!((shown.others(), shown.guarantee(), shown.budget()), (4 * GB, before.guarantee(), before.budget()));
    }
}

/// Every store's figure shows a release of the process's at once: its
/// bytes are free at the first sample after it, and others' memory stays
/// exact across it.
#[test]
fn a_release_is_free_at_the_first_sample_after_it() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 20 * GB);
    let scratch = commit(&ledger, 4 * GB);
    read(&ledger, &mut clock, 64 * GB, 64 * GB - 6 * GB - 24 * GB, None);
    let before = ledger.estimate();
    drop(scratch);
    read(&ledger, &mut clock, 64 * GB, 64 * GB - 6 * GB - 20 * GB, None);
    let shown = ledger.estimate();
    assert_eq!((shown.others(), shown.free()), (6 * GB, before.free() + 4 * GB));
}

/// Other programs' allocation landing while a sample reads: the sample
/// stands (no change of the process's is beside it) and shows their rise
/// at once.
#[test]
fn an_outside_allocation_racing_a_sample_shows_at_once() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 30 * GB);
    read(&ledger, &mut clock, 64 * GB, 64 * GB - 4 * GB - 30 * GB, None);
    let others = std::cell::Cell::new(4 * GB);
    let at = clock.next();
    let figure = || {
        let figure = 64 * GB - others.get() - 30 * GB;
        others.set(others.get() + 3 * GB);
        figure
    };
    let (sampled, available) = Sampled::attempt(&ledger.store.changes, &|| at, &figure, 0).expect("others' change never stops a sample");
    ledger.read(sampled, device(64 * GB, available));
    assert_eq!((ledger.estimate().others(), ledger.estimate().guarantee()), (4 * GB, 0));
    read(&ledger, &mut clock, 64 * GB, 64 * GB - 7 * GB - 30 * GB, None);
    assert_eq!((ledger.estimate().others(), ledger.estimate().guarantee()), (7 * GB, 3 * GB));
}

/// An allocation change recorded outside any change of its memory (a
/// holder dropped where no sample is held off) is the invariant's
/// violation, in the process's scope.
#[test]
#[should_panic(expected = "an allocation change recorded outside a change of its memory")]
fn a_record_outside_a_change_panics() {
    let scope = Ledgers::strict();
    let _owner = scope.changes().own();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    read(&ledger, &mut Clock::new(), 64 * GB, 64 * GB, None);
    let claim = ledger.change(|_| {
        let claim = held(&ledger, GB).expect("the claim fits");
        claim.entry().take(&claim.entry().change(), GB, Pageable).expect("the claim's own bytes");
        claim
    });
    drop(claim);
}

/// A unit claim takes the most whole units free room, spare granules and
/// bank cache cover, up to its most, yielding spare before the bank; it
/// never yields a prefix, a drafter or vision, never preempts a later
/// sequence, holds nothing with nothing to take, and frees what it held
/// as it drops.
#[test]
fn a_unit_claim_takes_whole_units_from_free_spare_and_bank_alone() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, Some(40 * GB));
    let unit = NonZeroU64::new(GB).unwrap();
    let slot = slot(&ledger, 0);
    let state = request(&ledger, &slot, 2, 1).expect("room");
    let page = state.bytes();
    let held = |claim: &Claim| claim.bytes();
    // Free room alone, capped by `most`.
    let (few, units) = ledger.change(|keeping| ledger.claim_units(&keeping.claims(), CommittedKind::Scratch, unit, 3));
    assert_eq!((units, held(&few)), (3, 3 * GB));
    drop(few);
    // Fill the store: some free room, spare, bank and a prefix.
    let free = ledger.estimate().budget() - ledger.estimate().committed();
    let prefix = ledger.cached(CacheKind::Prefix, 10 * GB).expect("room");
    let spare = ledger.cached(CacheKind::Spare, 3 * GB).expect("room");
    let bank = ledger.cached(CacheKind::Bank, free - 10 * GB - 3 * GB - GB / 2).expect("room");
    let bank_bytes = bank.bytes();
    // Free room is half a unit: whole units come from spare, then the bank.
    let (scratch, taken) = ledger.change(|keeping| ledger.claim_units(&keeping.claims(), CommittedKind::Scratch, unit, u64::MAX));
    assert_eq!(taken, (GB / 2 + 3 * GB + bank_bytes) / GB);
    assert_eq!(held(&scratch), taken * GB);
    assert_eq!(spare.bytes(), 0, "spare yields first");
    assert_eq!(bank.bytes(), bank_bytes + 3 * GB + GB / 2 - taken * GB, "the bank yields the rest");
    assert_eq!(prefix.bytes(), 10 * GB, "a prefix never yields to it");
    assert_eq!(state.bytes(), page, "no request is preempted");
    // Nothing left to take: it holds none.
    let (none, units) = ledger.change(|keeping| ledger.claim_units(&keeping.claims(), CommittedKind::Scratch, unit, 5));
    assert_eq!((units, held(&none)), (0, 0));
    drop(none);
    let committed = ledger.estimate().committed();
    drop(scratch);
    assert_eq!(ledger.estimate().committed(), committed - taken * GB, "dropping it frees its bytes");
}

/// A load's allocation is admitted or short by its store's figures.
#[test]
fn a_loads_allocation_is_admitted_or_short_by_its_figures() {
    let figures = device(8 * GB, 4 * GB);
    let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
    let device = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu).expect("the CPU backend opens");
    let (ledgers, _) = DeviceLedgers::open_in(&Ledgers::new(), &device, shape()).read_scripted(figures);
    let demand = crate::memory::ClaimDemand { device: GB, ..crate::memory::ClaimDemand::default() };
    let store = ledgers.device().store();
    let claim = |demand| ledgers.changes().change(|keeping| ledgers.claim(&keeping.claims(), &device, CommittedKind::Load, demand));
    assert!(claim(demand).is_ok());
    let more = crate::memory::ClaimDemand { device: 5 * GB, ..demand };
    assert_eq!(claim(more).err(), Some(Short::new(store, 5 * GB, GB)));
}

/// A claim in a store never read is an invariant violation: a load's
/// ledgers claim only once read ([`UnreadLedgers`]); a test's own ledger
/// handle reaches the violation.
#[test]
#[should_panic(expected = "admits before its first reading")]
fn a_claim_in_a_store_never_read_panics() {
    let (_scope, ledger, _pool) = host();
    let _ = held(&ledger, GB);
}

/// A device's own memory is charged as it opens, before its store's first
/// reading: the reading needs the opened device (its grant is the driver's),
/// so the order buffer Metal opens with, its probe's buffer and CUDA's host
/// word are charged through Seismic's view of the store ([`Ledgers::stores`])
/// with no reading to judge them by, never refused by the ledger. On unified
/// memory host RAM is the device's store; the first reading counts what
/// opening charged, and gives the ledgers every claim after it is judged in.
#[test]
fn a_devices_own_memory_is_charged_as_it_opens_before_its_store_is_read() {
    use seismic::memory::{Backed, Refused};
    const OPENING: u64 = 16 << 10;
    let scope = Ledgers::new();
    let [opening] = <[_; 1]>::try_from(scope.stores(vec![seismic::StoreIdentity::HostRam])).ok().expect("one store");
    let order = Backed::take(&opening.own(), OPENING, Pageable, |_| Ok::<_, Refused>(())).expect("opening's own bytes are admitted by no reading");
    let probe = Backed::take(&opening.own(), OPENING, Pageable, |_| Ok::<_, Refused>(())).expect("a second own entry's too");
    assert_eq!(opening.allocated(), 2 * OPENING, "the device's own memory is charged and counted");
    let sample = Sample::scripted(scope.changes(), seismic::host_samples::m4_pro());
    let (ledgers, reading) = DeviceLedgers::unified_in(&scope, shape()).read_granted(&sample, DeviceGrant::Wired { working_set: seismic::fixtures::M4_PRO_WORKING_SET, left: None });
    assert_eq!(reading.device.allocated(), 2 * OPENING, "the first reading counts what opening charged");
    assert!(ledgers.device().change(|keeping| ledgers.device().claim_at(&keeping.claims(), Some(&reading.device), CommittedKind::Load, GB)).is_ok(), "a load claims after the first reading, judged by it");
    drop((order, probe));
    assert_eq!(opening.allocated(), 0, "freed with the device's objects");
}

/// Unified Metal on a host that reads no wired figures (an Intel Mac's
/// integrated GPU, whose macOS defines no wired limit) is bounded by the
/// device's working set alone, a static ceiling, where the reading needed
/// a wired ceiling before.
#[test]
fn unified_metal_without_wired_figures_is_bounded_by_its_working_set() {
    let sample = seismic::HostSample { wired: None, ..seismic::host_samples::m4_pro() };
    let read = |grant| {
        let scope = Ledgers::new();
        let (_ledgers, reading) = DeviceLedgers::unified_in(&scope, shape()).read_granted(&Sample::scripted(scope.changes(), sample), grant);
        reading.device
    };
    let room = read(DeviceGrant::Host).budget();
    let working_set = room / 2;
    let unified = read(DeviceGrant::Wired { working_set, left: None });
    assert_eq!(unified.wired_limit(), None, "no wired ceiling is read");
    assert_eq!(unified.budget(), working_set, "the working set bounds the room");
}

/// What opening charges is the device's own entries': any other entry
/// allocating in a store never read is an invariant violation.
#[test]
#[should_panic(expected = "is charged before the store's first reading")]
fn an_entry_other_than_a_devices_own_allocating_in_a_store_never_read_panics() {
    let (_scope, ledger, pool) = host();
    let _ = ledger.change(|_| pool.take(&pool.change(), GB, Pageable));
}

/// The laptop's load: the target import allocated the bank 16.3 GB past
/// its floor, leaving 2.4 GB available. The bank's slots are granules of
/// the pool, charged once to its entry as the import allocates its blocks;
/// the floor's claim and the slots above it hold them, never claimed again
/// against a reading that already shows them allocated: nothing is
/// refused, free room and others' memory stand, and no guarantee rises.
#[test]
fn a_loads_bank_is_charged_once_to_the_pool() {
    const ABOVE: u64 = 16_331_243_520;
    const AVAILABLE: u64 = 2_444_917_344;
    const FLOOR: u64 = 2 * GB;
    const TOTAL: u64 = 36 * GB;
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    let others = TOTAL - FLOOR - ABOVE - AVAILABLE;
    read(&ledger, &mut clock, TOTAL, TOTAL - others, None);
    let floor = ledger.change(|keeping| ledger.claim(&keeping.claims(), Need::BankFloor { bytes: FLOOR })).expect("the floor fits");
    let bank = ledger.cache(CacheKind::Bank, ABOVE, Reclaim::Unbacked).expect("the slots above it fit");
    // The import allocates the blocks; the next reading shows them.
    ledger.change(|_| pool.take(&pool.change(), FLOOR + ABOVE, Pageable)).expect("the holdings hold the blocks' granules");
    read(&ledger, &mut clock, TOTAL, AVAILABLE, None);
    let served = ledger.estimate();
    assert_eq!((served.others(), served.free(), served.guarantee()), (others, AVAILABLE, 0));
    assert_eq!((served.allocated(), served.cache_of(CacheKind::Bank), served.cache_of(CacheKind::Spare)), (FLOOR + ABOVE, ABOVE, 0));
    assert_eq!((floor.allocated_bytes(), bank.bytes()), (0, ABOVE), "the holdings allocate nothing of their own");
}

/// The bank's room counts the records pool's spare granules, which its
/// slots grow into, and never the state pool's: those lie in granules of
/// another class, beside the bank, as every KV slab does.
#[test]
fn the_banks_room_holds_no_spare_of_the_state_pool() {
    const ABOVE: u64 = 12 * GB;
    const AVAILABLE: u64 = 2 * GB;
    const FLOOR: u64 = 2 * GB;
    const STATE_SPARE: u64 = GB;
    const TOTAL: u64 = 36 * GB;
    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    let others = TOTAL - FLOOR - ABOVE - STATE_SPARE - AVAILABLE;
    read(&ledger, &mut clock, TOTAL, TOTAL - others, None);
    let _floor = ledger.change(|keeping| ledger.claim(&keeping.claims(), Need::BankFloor { bytes: FLOOR })).expect("the floor fits");
    let _bank = ledger.cache(CacheKind::Bank, ABOVE, Reclaim::Unbacked).expect("the slots above it fit");
    ledger.change(|_| pools.records.take(&pools.records.change(), FLOOR + ABOVE, Pageable)).expect("the records pool holds the slots");
    ledger.change(|_| pools.state.take(&pools.state.change(), STATE_SPARE, Pageable)).expect("the state pool holds a spare block");
    read(&ledger, &mut clock, TOTAL, AVAILABLE, None);
    let estimate = ledger.estimate();
    assert_eq!(estimate.cache_of(CacheKind::Spare), STATE_SPARE, "the state pool's block is spare");
    assert_eq!(estimate.import_room(), ABOVE + AVAILABLE, "the bank's room: its slots and the supply, not the state's spare");
}

/// A claim taken but not yet allocated, such as a measurement job's 4 GiB
/// room, stays out of free room across a reading: the reading shows none
/// of it, and it never reads as free.
#[test]
fn a_claim_not_yet_allocated_stays_out_of_free_room_across_a_reading() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 24 * GB, None);
    let room = held(&ledger, 4 * GB).expect("room");
    assert_eq!(ledger.estimate().free(), 20 * GB);
    read(&ledger, &mut clock, 64 * GB, 24 * GB, None);
    let after = ledger.estimate();
    assert_eq!((after.others(), after.free(), after.guarantee()), (40 * GB, 20 * GB, 0));
    assert!(ledger.cached(CacheKind::Bank, 21 * GB).is_err(), "the bank never grows into the room");
    drop(room);
}

/// A closed group's class turns cache in place: one entry, its bytes and
/// their allocation unchanged, so no reading moves; a claim then takes it
/// just before the bank.
#[test]
fn a_claim_turns_cache_in_place_and_yields_before_the_bank() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let class = commit(&ledger, 4 * GB);
    let bank = ledger.cached(CacheKind::Bank, 60 * GB).expect("the rest");
    read(&ledger, &mut clock, 64 * GB, 0, None);
    let before = ledger.estimate();
    let entries = ledger.entries().len();
    let slots = class.into_test_cache(CacheKind::GraphSlots);
    let after = ledger.estimate();
    assert_eq!(ledger.entries().len(), entries, "the same entry");
    assert_eq!((after.allocated(), after.free(), after.others()), (before.allocated(), before.free(), before.others()));
    assert_eq!((after.committed(), after.cache_of(CacheKind::GraphSlots)), (before.committed() - 4 * GB, 4 * GB));
    let _taken = held(&ledger, 5 * GB).expect("cache yields to it");
    assert_eq!((slots.bytes(), bank.bytes()), (0, 59 * GB), "the idle slots yield first, then the bank");
}

/// Deferred cache (no synchronous reclaimer) is never taken directly by
/// admission: it must be shed through a relief plan and physically freed by
/// its holder before a claim can admit or allocate those bytes. Until freed,
/// the yielded bytes stay releasing so readings count them neither others'
/// nor free.
#[test]
fn a_claim_allocates_taken_cache_only_as_its_holder_frees_it() {
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 20 * GB);
    let bank = ledger.cached_with(CacheKind::Bank, 40 * GB, Reclaim::Unbacked).expect("free room");
    read(&ledger, &mut clock, 64 * GB, 4 * GB, None);
    assert!(held(&ledger, 10 * GB).is_err(), "deferred cache is not admitted without physical free");
    let plan = ledger.plan_relief(6 * GB, Relief::CacheOnly, crate::memory::ledger::Frees::Room).expect("bank covers 6 GB");
    assert_eq!(ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle)).yielded, 6 * GB);
    assert_eq!((bank.bytes(), bank.releasing()), (34 * GB, 0), "the bank yields 6 GB, the pool's still");
    let held_est = ledger.estimate();
    assert_eq!((held_est.allocated(), held_est.releasing(), held_est.allocatable()), (60 * GB, 6 * GB, 4 * GB), "only the free 4 GB are allocatable");
    assert!(held(&ledger, 10 * GB).is_err(), "still unfreed: admission waits for physical free");
    // The bank has not freed them: the next reading counts them the process's.
    read(&ledger, &mut clock, 64 * GB, 4 * GB, None);
    assert_eq!(ledger.estimate().others(), 0, "the yielded bytes read as the process's");
    ledger.change(|_| pool.freed(&pool.change(), 6 * GB, Pageable));
    let freed = ledger.estimate();
    assert_eq!((freed.allocated(), freed.releasing(), freed.allocatable()), (54 * GB, 0, 10 * GB), "freed, all 10 GB are allocatable");
    read(&ledger, &mut clock, 64 * GB, 10 * GB, None);
    assert_eq!(ledger.estimate().others(), 0);
    let taken = held(&ledger, 10 * GB).expect("freed, the claim is admitted");
    ledger.change(|_| taken.entry().take(&taken.entry().change(), 10 * GB, Pageable)).expect("freed, the claim allocates its bytes");
}

/// Cache shed to a shortage is held by no entry and allocated still, until
/// its holder frees it: it is never free room meanwhile, so no new holding
/// takes memory the process still has.
#[test]
fn a_shortages_yield_is_free_only_once_freed() {
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 40 * GB);
    let bank = ledger.cached_with(CacheKind::Bank, 20 * GB, Reclaim::Unbacked).expect("free room");
    assert_eq!(ledger.estimate().free(), 4 * GB);
    let plan = ledger.plan_relief(8 * GB, Relief::CacheOnly, crate::memory::ledger::Frees::Room).expect("the bank covers it");
    assert_eq!(ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle)).yielded, 8 * GB);
    assert_eq!((bank.bytes(), ledger.estimate().free()), (12 * GB, 4 * GB), "shed, still allocated: not free");
    assert!(ledger.cached(CacheKind::Prefix, 5 * GB).is_err());
    ledger.change(|_| pool.freed(&pool.change(), 8 * GB, Pageable));
    assert_eq!(ledger.estimate().free(), 12 * GB, "freed, it is free");
}

/// A shortage preempts the sequences of least value first, whatever their
/// admission, and never the earliest admitted: here the second, then the
/// fourth, just enough.
#[test]
fn a_shortage_preempts_the_lowest_value_first() {
    let (_scope, ledger, _pool) = host();
    read(&ledger, &mut Clock::new(), 64 * GB, 64 * GB, Some(40 * GB));
    let page = ledger.bytes(&Need::Request { sequence: RequestId(1), rows: page_rows() });
    let slot = slot(&ledger, page);
    // No cache: the shortage's relief is the requests'.
    let [first, second, third, fourth] = [1, 2, 3, 4].map(|sequence| request(&ledger, &slot, sequence, 1).expect("room"));
    let per_page = NonZeroU64::new(page).unwrap();
    for (request, seconds) in [(&first, 0.0), (&second, 0.1), (&third, 0.9), (&fourth, 0.5)] {
        request.value(Value::per_byte(seconds, per_page));
    }
    // The grant falls to two and a half pages: the four pages are a page
    // and a half over it.
    read(&ledger, &mut Clock::new(), 64 * GB, 64 * GB, Some(2 * page + page / 2));
    let shortage = ledger.shortage(&[1, 2, 3, 4].map(RequestId).into()).expect("committed past the budget");
    assert_eq!(shortage.response.relief.as_ref().map(ReliefPlan::preempt), Some(&[RequestId(2), RequestId(4)][..]));
}

/// A bank holding dropped leaves its granules spare in the pool, still
/// allocated: the pool's frees let go of what the bank yielded first, then
/// of the spare.
#[test]
fn a_dropped_bank_leaves_spare_granules_until_the_pool_frees_them() {
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let bank = ledger.cached_with(CacheKind::Bank, 64 * GB, Reclaim::Unbacked).expect("free room");
    let plan = ledger.plan_relief(8 * GB, Relief::CacheOnly, crate::memory::ledger::Frees::Room).expect("the bank covers 8 GB");
    assert_eq!(ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle)).yielded, 8 * GB);
    drop(bank);
    let dropped = ledger.estimate();
    assert_eq!((dropped.allocated(), dropped.releasing(), dropped.cache_of(CacheKind::Spare)), (64 * GB, 8 * GB, 56 * GB));
    ledger.change(|_| pool.freed(&pool.change(), 64 * GB, Pageable));
    let freed = ledger.estimate();
    assert_eq!((freed.allocated(), freed.releasing(), freed.cache_of(CacheKind::Spare), freed.allocatable()), (0, 0, 0, 64 * GB));
}

/// A backing's claim holds its bytes from free room at once; the pool
/// allocates its blocks as the slots back, charged to the pool's entry and
/// never to the backing's; ended, the backing is cache whole.
#[test]
fn a_backing_holds_its_bytes_and_the_pool_allocates_them() {
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let backing = ledger.change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 8 * GB)).expect("free room");
    assert!(ledger.change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 57 * GB)).is_err(), "its bytes are held from the start");
    assert_eq!((ledger.estimate().allocated(), ledger.estimate().free()), (0, 56 * GB));
    ledger.change(|_| pool.take(&pool.change(), 3 * GB, Pageable)).expect("the backing holds the block's granules");
    assert_eq!((ledger.estimate().allocated(), ledger.estimate().free(), backing.allocated_bytes()), (3 * GB, 56 * GB, 0));
    ledger.change(|_| pool.take(&pool.change(), 2 * GB, Pageable)).expect("the backing holds the block's granules");
    let cache = backing.into_backed_cache(CacheKind::Bank, Reclaim::Unbacked);
    let snapshot = ledger.estimate();
    assert_eq!((cache.bytes(), snapshot.allocated(), snapshot.cache_of(CacheKind::Bank), snapshot.free()), (8 * GB, 5 * GB, 8 * GB, 56 * GB));
}

/// The request slot is the first request's: it reserves what the slot
/// holds, holding nothing more than the slot did, and a second request
/// beside it draws free room. With every byte of the budget held, a third
/// has no room; the first's close gives the slot back, and the third
/// draws it then.
#[test]
fn a_reservation_draws_the_slot_and_gives_it_back() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 8 * GB, None);
    let page = ledger.bytes(&Need::Request { sequence: RequestId(1), rows: page_rows() });
    let slot = slot(&ledger, page);
    let committed = ledger.estimate().committed();
    let first = request(&ledger, &slot, 1, 1).expect("the first request draws the slot");
    assert_eq!((ledger.estimate().committed(), slot.bytes()), (committed, 0), "the slot's bytes are held once");
    let free = ledger.estimate().free();
    let _second = request(&ledger, &slot, 2, 1).expect("the second draws free room beside the slot in use");
    assert_eq!((ledger.estimate().committed(), ledger.estimate().free()), (committed + page, free - page), "the second's page is free room's");
    let _rest = commit(&ledger, ledger.estimate().free());
    assert!(request(&ledger, &slot, 3, 1).is_err(), "a third request has no room");
    drop(first);
    assert_eq!(slot.bytes(), page, "the close gives the slot back");
    let _third = request(&ledger, &slot, 3, 1).expect("the third draws it now");
}

/// A grant's process's footprint is the process's own, within the grant:
/// a measurement job that grows by exactly its grant leaves others, their
/// rise and the guarantee as they were, and causes nothing; one byte past
/// it is others'.
#[test]
fn a_grants_footprint_is_never_others_memory() {
    struct Scripted(std::sync::Mutex<u64>);
    impl Footprints for Scripted {
        fn footprint(&self, _: seismic::ProcessId, _: &seismic::StoreIdentity) -> seismic::ProcessFootprint {
            seismic::ProcessFootprint::Observed(*self.0.lock().unwrap())
        }
    }
    let footprint = Arc::new(Scripted(std::sync::Mutex::new(0)));
    let scope = Ledgers::footprinted(footprint.clone());
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 30 * GB);
    read(&ledger, &mut clock, 64 * GB, 34 * GB, None);
    let grant = ledger.change(|keeping| ledger.grant(&keeping.claims(), GrantRole::Measurement, 4 * GB)).expect("room");
    grant.attach(seismic::ProcessId::of(1));
    let before = ledger.estimate();
    *footprint.0.lock().unwrap() = 4 * GB;
    read(&ledger, &mut clock, 64 * GB, 30 * GB, None);
    let grown = ledger.estimate();
    let figures = |estimate: &Estimate| (estimate.others(), estimate.guarantee(), estimate.budget(), estimate.free());
    assert_eq!(figures(&grown), figures(&before), "the job's growth is its grant's");
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none(), "and causes nothing");
    *footprint.0.lock().unwrap() = 4 * GB + 1;
    read(&ledger, &mut clock, 64 * GB, 30 * GB - 1, None);
    assert_eq!(ledger.estimate().others(), before.others() + 1, "a byte past the grant is others'");
}

/// The bank's target as the catalog's failures met it (taken over from the
/// bank's own tests, in bytes): one store of the laptop's 64 GB, others'
/// memory handed in, slots of 0.4 GB.
mod target {
    use super::*;

    const TOTAL: u64 = 64 << 30;
    const SLOT: u64 = 400 << 20;
    /// The laptop catalog's bank: the slots a 64 GB store with 10 GB of
    /// committed weights holds (10 GB + 132 * 400 MiB < 64 GiB). The tests
    /// prove the target moves by claimed bytes, whatever the count.
    const SLOTS: u64 = 132;

    /// A reading with other programs holding `others`: the OS shows free
    /// what neither they nor the process's allocations hold.
    fn read(ledger: &Ledger, clock: &mut Clock, others: u64) {
        let allocated = ledger.state().allocated;
        let available = TOTAL.checked_sub(others + allocated).expect("others and the process fit the store");
        super::read(ledger, clock, TOTAL, available, None);
    }

    /// Item 9: the laptop's sequence. A bank of 132 slots past its floor in
    /// blocks of one slot, a load serving one sequence; others take a third
    /// of a slot for a reading and give it back, while the sequence's
    /// decode claims its state a page at a time: the bank resizes at no
    /// reading. The pages are written within the request's reservation,
    /// so the target never moves with them; others' jitter
    /// moves it by less than a block, which the bank keeps: a rise lowers
    /// the budget by its bytes and raises the guarantee by them.
    #[test]
    fn the_laptops_bank_holds_through_a_prompt_and_its_decode() {
        use crate::experts::derived::{bank_move, held_target, BankShape};
        let (_scope, ledger, _pool) = host();
        let mut clock = Clock::new();
        let committed = 10 * GB;
        let pages = 41;
        let page = ledger.bytes(&Need::Request { sequence: RequestId(1), rows: page_rows() });
        let whole = ledger.bytes(&Need::Request { sequence: RequestId(1), rows: pages * page_rows() });
        // A measurement job's room beside the load, none of it allocated
        // yet: what others' jitter takes of the store's free memory.
        let job = SLOT;
        let base = TOTAL - committed - whole - job - SLOTS * SLOT;
        read(&ledger, &mut clock, base);
        let _weights = commit(&ledger, committed);
        let _job = ledger.change(|keeping| ledger.grant(&keeping.claims(), GrantRole::Measurement, job)).expect("the job's room");
        let slot = slot(&ledger, whole);
        let mut sequence = request(&ledger, &slot, 1, pages).expect("the slot");
        let _bank = ledger.cached(CacheKind::Bank, SLOTS * SLOT).expect("the bank's room");
        read(&ledger, &mut clock, base);
        assert_eq!(ledger.estimate().target(), SLOTS * SLOT, "the bank as it stood");
        let shape = BankShape::new(SLOT, 0, 226, 226);
        let charge = |slots: u64| slots * SLOT;
        let resizes = |target: u64| bank_move(held_target(target, 132, 0, &shape, &charge), 132);
        let mut held = 1;
        for reading in 0..40 {
            // The decode's next page, claimed as it grows.
            sequence.grow((held + 1) * page_rows());
            held += 1;
            let jitter = if reading % 2 == 0 { SLOT / 3 } else { 0 };
            read(&ledger, &mut clock, base + jitter);
            let target = ledger.estimate().target();
            assert_eq!(target, SLOTS * SLOT - 2 * jitter, "reading {reading}: only others' jitter moves the target, in the budget and the guarantee");
            assert_eq!(resizes(target), None, "reading {reading}: no resize");
        }
        assert!(held * page <= sequence.bytes(), "the decode stayed within its reservation");
    }

    /// Items 4, 5, 12, 13, 15, 44: growth is never dropped. As another
    /// program gives its memory back over readings, each reading's target
    /// follows it up by every byte the freed room holds.
    #[test]
    fn the_target_follows_freed_memory_up_at_every_reading() {
        let (_scope, ledger, _pool) = host();
        let mut clock = Clock::new();
        let committed = 10 * GB;
        read(&ledger, &mut clock, TOTAL - committed - SLOT);
        let _weights = commit(&ledger, committed);
        let mut before = 0;
        for slots in (20..=SLOTS).step_by(20) {
            read(&ledger, &mut clock, TOTAL - committed - slots * SLOT);
            let target = ledger.estimate().target();
            assert_eq!(target, slots * SLOT, "a fall of others' memory is no rise");
            assert!(target >= before);
            before = target;
        }
    }

    /// Items 3, 42: a committed claim lowers the target by its bytes at the
    /// reading that pairs it with the OS's figure, and its release raises
    /// it back.
    #[test]
    fn a_committed_claim_moves_the_target_by_its_bytes() {
        let (_scope, ledger, _pool) = host();
        let mut clock = Clock::new();
        let base = TOTAL - 10 * GB - SLOTS * SLOT;
        read(&ledger, &mut clock, base);
        let _weights = commit(&ledger, 10 * GB);
        read(&ledger, &mut clock, base);
        assert_eq!(ledger.estimate().target(), SLOTS * SLOT);
        let job = commit(&ledger, 20 * SLOT);
        read(&ledger, &mut clock, base);
        assert_eq!(ledger.estimate().target(), (SLOTS - 20) * SLOT, "a measurement job's room");
        drop(job);
        read(&ledger, &mut clock, base);
        assert_eq!(ledger.estimate().target(), SLOTS * SLOT, "given back");
    }

    /// The guarantee is the only margin: a request's reservation lowers the
    /// target by its bytes as it opens, and committed memory filling the
    /// budget leaves none.
    #[test]
    fn the_guarantee_is_the_only_margin() {
        let (_scope, ledger, _pool) = host();
        let mut clock = Clock::new();
        let base = TOTAL - 10 * GB - SLOTS * SLOT;
        read(&ledger, &mut clock, base);
        let _weights = commit(&ledger, 10 * GB);
        read(&ledger, &mut clock, base);
        assert_eq!(ledger.estimate().target(), SLOTS * SLOT, "idle: nothing reserved");
        let slot = slot(&ledger, 0);
        let serving = request(&ledger, &slot, 1, 3).expect("room");
        assert_eq!(ledger.estimate().target(), SLOTS * SLOT - serving.bytes(), "serving: the request's reservation");
        drop((serving, slot));
        let _rest = commit(&ledger, SLOTS * SLOT);
        read(&ledger, &mut clock, base);
        assert_eq!(ledger.estimate().target(), 0, "committed fills the budget");
    }

    /// A load plans by the estimate it will hold: what the plan prices at
    /// load (`Ledger::room_after` the load sample, nothing claimed yet) is
    /// the target its first reading derives once the load holds it.
    #[test]
    fn a_load_holds_what_its_plan_priced() {
        let (_scope, ledger, _pool) = host();
        let mut clock = Clock::new();
        let others = 40 * GB;
        read(&ledger, &mut clock, others);
        let planned = ledger.room_after(&ledger.estimate()).room() - 7 * GB;
        let _held = commit(&ledger, 7 * GB);
        let _cache = ledger.cached(CacheKind::Bank, planned).expect("the plan's room holds its cache");
        read(&ledger, &mut clock, others);
        assert_eq!(ledger.estimate().target(), planned);
    }
}

/// Cache yields by value per byte, least first: a used prefix outlasts a
/// bank whose miss curve values it less, spare goes first.
#[test]
fn cache_yields_by_value_per_byte() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 40 * GB);
    let bank = ledger.cached(CacheKind::Bank, 8 * GB).expect("room");
    let prefix = ledger.cached(CacheKind::Prefix, 8 * GB).expect("room");
    let spare = ledger.cached(CacheKind::Spare, 8 * GB).expect("room");
    let gb = NonZeroU64::new(8 * GB).unwrap();
    bank.value(Value::per_byte(1.0, gb));
    prefix.value(Value::recompute(0.5, 4, gb));
    let plan = ledger.plan_relief(12 * GB, Relief::CacheOnly, crate::memory::ledger::Frees::Room).expect("the cache covers it");
    assert_eq!(ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle)).yielded, 12 * GB);
    assert_eq!((spare.bytes(), bank.bytes(), prefix.bytes()), (0, 4 * GB, 8 * GB), "spare, then the bank worth less");
}

/// Seismic allocates through an entry: what an entry holds unallocated
/// serves first, what it lacks is admitted, what a driver took is never
/// refused, and what it freed is neither allocated nor held.
#[test]
fn seismic_allocates_through_its_entry() {
    use seismic::memory::Store as _;
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 8 * GB, 8 * GB, None);
    let own = ledger.own();
    assert_eq!(own.take(&own.change(), 2 * GB, Pageable).err().map(|refused| refused.required), None);
    own.took(&own.change(), GB, Pageable);
    let estimate = ledger.estimate();
    assert_eq!((estimate.committed(), estimate.allocated()), (3 * GB, 3 * GB));
    assert!(own.take(&own.change(), 6 * GB, Pageable).is_err(), "past the budget: refused, nothing allocated");
    assert_eq!(ledger.estimate().allocated(), 3 * GB);
    own.freed(&own.change(), 2 * GB, Pageable);
    let estimate = ledger.estimate();
    assert_eq!((estimate.committed(), estimate.allocated()), (GB, GB));
}

/// A change keeps the cache it takes up again (an idle component made
/// active again) committed in place, whole, in its keep phase; a holding an
/// earlier claim took any of comes back as cache, every entry as it was,
/// its value kept.
#[test]
fn a_change_keeps_cache_whole_or_not_at_all() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let noop_reclaimer = LocalReclaimer::new(|_, _| Ok(ReclaimOutcome::AtFloor));
    let backed = || Reclaim::Backed(Arc::downgrade(&noop_reclaimer) as std::sync::Weak<dyn CacheReclaimer>);
    let weights = ledger.cached_with(CacheKind::Drafter, 4 * GB, backed()).expect("room");
    let active = ledger.change(|keeping| keeping.keep(vec![weights], CommittedKind::Component)).ok().expect("whole");
    assert_eq!((ledger.estimate().committed(), ledger.estimate().cache()), (4 * GB, 0));
    let weights = active.into_iter().next().expect("one claim").into_cache(CacheKind::Drafter, backed());
    weights.value(Value::per_byte(2.0, NonZeroU64::new(4 * GB).unwrap()));
    let binding = ledger.cached_with(CacheKind::Drafter, GB, backed()).expect("room");
    let rest = ledger.cached(CacheKind::Bank, 59 * GB).expect("room");
    rest.value(Value::per_byte(1.0, NonZeroU64::new(59 * GB).unwrap()));
    // The binding, worth least, yields first to in-flight logical relief.
    let plan = ledger.plan_relief(GB / 2, Relief::CacheOnly, crate::memory::ledger::Frees::Room).expect("binding covers 0.5 GB");
    assert_eq!(ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::InFlight)).yielded, GB / 2);
    let before = ledger.estimate();
    let kept = ledger.change(|keeping| keeping.keep(vec![weights, binding], CommittedKind::Component));
    let cached = kept.err().expect("the binding was taken in part");
    assert_eq!(cached.iter().map(Cached::kind).collect::<Vec<_>>(), [CacheKind::Drafter; 2]);
    assert_eq!((ledger.estimate().committed(), ledger.estimate().cache()), (before.committed(), before.cache()));
    // Its value kept, the weights yield after the bank.
    let _more = held(&ledger, GB).expect("cache yields");
    assert_eq!(cached[0].bytes(), 4 * GB, "the weights kept their value as they came back");
}

/// `Relief::CacheExcluding` skips excluded cache kinds even when they have
/// lower value than remaining cache, taking the remaining cache instead, and
/// returns `None` if only excluded cache exists.
#[test]
fn relief_cache_excluding_skips_required_optional_components() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let drafter = ledger.cache(CacheKind::Drafter, 4 * GB, Reclaim::Unbacked).expect("drafter fits");
    drafter.value(Value::per_byte(0.1, NonZeroU64::new(4 * GB).unwrap()));
    let bank = ledger.cache(CacheKind::Bank, 8 * GB, Reclaim::Unbacked).expect("bank fits");
    bank.value(Value::per_byte(10.0, NonZeroU64::new(8 * GB).unwrap()));

    let plan = ledger
        .plan_relief(2 * GB, Relief::CacheExcluding(&[CacheKind::Drafter]), crate::memory::ledger::Frees::Room)
        .expect("bank covers 2 GB while drafter is excluded");
    assert_eq!(ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle)).yielded, 2 * GB);
    assert_eq!(drafter.bytes(), 4 * GB, "excluded drafter is untouched");
    assert_eq!(bank.bytes(), 6 * GB, "bank yields instead of excluded drafter");

    let none = ledger.plan_relief(10 * GB, Relief::CacheExcluding(&[CacheKind::Drafter]), crate::memory::ledger::Frees::Room);
    assert!(none.is_none(), "excluded drafter cannot cover shortfall beyond remaining bank");
}

/// `Relief::CacheAndRequestsExcluding` skips excluded cache kinds (such as a
/// mandatory 1-place `CacheKind::GraphSlots` arena) while still taking
/// non-excluded cache and evictable requests to cover the shortfall.
#[test]
fn relief_cache_and_requests_excluding_skips_excluded_kind_and_preempts_requests() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let slot = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::RequestSlot, GB))
        .expect("slot");
    let first = ledger
        .change(|keeping| ledger.reserve(&keeping.claims(), &slot, RequestId(1), 1))
        .expect("first");
    let second = ledger
        .change(|keeping| ledger.reserve(&keeping.claims(), &slot, RequestId(2), 1))
        .expect("second");
    let evictable = std::collections::BTreeSet::from([RequestId(1), RequestId(2)]);
    let page = second.bytes();
    assert!(page > 0);
    let graph_slots = ledger
        .cache(CacheKind::GraphSlots, 4 * GB, Reclaim::Unbacked)
        .expect("graph slots");
    graph_slots.value(Value::NONE);

    // Excluding `GraphSlots` must skip the 4 GB GraphSlots entry and preempt
    // `RequestId(2)` instead (never `RequestId(1)`, the earliest admitted).
    let plan = ledger
        .plan_relief(
            page,
            Relief::CacheAndRequestsExcluding {
                requests: &evictable,
                excluded: &[CacheKind::GraphSlots],
            },
            crate::memory::ledger::Frees::RequestState,
        )
        .expect("evictable request covers shortfall when GraphSlots is excluded");
    assert_eq!(plan.preempt(), &[RequestId(2)]);
    let owed = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle));
    assert_eq!(owed.yielded, 0, "excluded GraphSlots must not yield");
    assert_eq!(graph_slots.bytes(), 4 * GB, "excluded GraphSlots remains untouched");
    drop((first, second, slot));
}

/// A change keeps nothing once it claims: a change joined to one that
/// claims already panics at a keep, so no claim of a change takes the cache
/// it keeps.
#[test]
#[should_panic(expected = "a change keeps cache after it claimed")]
fn a_change_keeps_nothing_once_it_claims() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let drafter = ledger.cached(CacheKind::Drafter, 4 * GB).expect("room");
    ledger.change(|keeping| {
        let _claim = ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, GB).expect("room");
        let _kept = ledger.change(|joined| joined.keep(vec![drafter], CommittedKind::Component));
    });
}

/// One charged allocation counts once: recording a claim or a cache holding
/// moves only what is held, and Seismic's allocation through the entry is
/// the one record of it allocated.
#[test]
fn one_charged_allocation_counts_once() {
    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _bank = ledger.cache(CacheKind::Bank, 4 * GB, Reclaim::Unbacked).expect("room");
    let claim = held(&ledger, 2 * GB).expect("room");
    let recorded = ledger.estimate();
    assert_eq!((recorded.allocated(), recorded.cache() + recorded.committed()), (0, 6 * GB), "recorded, held, none allocated");
    ledger.change(|_| {
        pool.take(&pool.change(), 4 * GB, Pageable).expect("the bank holds the block's granules");
        claim.entry().take(&claim.entry().change(), 2 * GB, Pageable).expect("the claim's own bytes");
    });
    assert_eq!(ledger.estimate().allocated(), 6 * GB, "each byte once");
    read(&ledger, &mut clock, 64 * GB, 58 * GB, None);
    assert_eq!(ledger.estimate().others(), 0, "the reading shows them once");
}

/// Two loads watching host RAM's store share its one watch: the second
/// starts none of its own, each event the watch delivers is counted once
/// for the store's next reading and wakes both loads, and the watch stops
/// only as the last load's drops. Where the OS gives no unprivileged
/// events, neither load watches.
#[test]
fn two_loads_share_one_pressure_watch_and_count_each_event_once() {
    use std::sync::atomic::AtomicUsize;
    let scope = Ledgers::new();
    let (first, second) = (scope.ledger(seismic::StoreIdentity::HostRam, shape()), scope.ledger(seismic::StoreIdentity::HostRam, shape()));
    let woken = |count: &Arc<AtomicUsize>| {
        let count = count.clone();
        move || {
            count.fetch_add(1, Ordering::SeqCst);
        }
    };
    let (a, b) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
    let (watch_a, watch_b) = (first.watch_pressure(woken(&a)), second.watch_pressure(woken(&b)));
    assert_eq!(watch_a.is_some(), watch_b.is_some(), "the OS gives both loads events or neither");
    if watch_a.is_none() {
        return;
    }
    let started = |ledger: &Ledger| matches!(ledger.store.pressure.watchers.lock().unwrap().watch, pressure::Watch::Events(_));
    assert!(started(&first) && Arc::ptr_eq(&first.store.pressure, &second.store.pressure), "one watch for the store");
    first.pressure_event();
    assert_eq!((a.load(Ordering::SeqCst), b.load(Ordering::SeqCst)), (1, 1), "the event wakes both loads");
    assert_eq!(first.store.pressure.take(), 1, "and is counted once");
    drop(watch_a);
    assert!(started(&second), "the watch stays while a load watches");
    second.pressure_event();
    assert_eq!((a.load(Ordering::SeqCst), b.load(Ordering::SeqCst)), (1, 2), "a dropped watch is woken no more");
    drop(watch_b);
    assert!(!started(&second), "the last watch's drop stops it");
}

/// A load's claims find the room its search priced, with no device: a load
/// prices the reading it holds, and its claims find that same room with
/// nothing held since (`Ledger::room_after`, the one each store's room is
/// read by), then less exactly what they took (`Ledger::claim_at`, the one
/// each store's claim is taken by). A later reading of the store, others
/// taking 36 GB of the 40 GB the load priced, moves neither: 64 GB, 40 GB
/// available, so the search's room is 40 GB, 34 GB after a 6 GB claim,
/// and a 30 GB claim still fits at the held reading. It does
/// not prove the plan's size is that room: `plan_load` sizes the plan from
/// the assessment capacity, not from the reading.
#[test]
fn a_loads_claims_find_the_room_its_search_priced() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    let held = ledger.read(ledger.sampled(clock.next()), device(64 * GB, 40 * GB));
    let searched = ledger.room_after(&held).room();
    assert_eq!(searched, 40 * GB, "the supply");
    let _claim = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), Some(&held), CommittedKind::Load, 6 * GB)).expect("the search's room holds it");
    assert_eq!(ledger.room_after(&held).room(), searched - 6 * GB, "less exactly the claim");
    read(&ledger, &mut clock, 64 * GB, 4 * GB, None);
    assert_eq!(ledger.estimate().others(), 60 * GB, "the store's latest reading moved");
    assert_eq!(ledger.room_after(&held).room(), searched - 6 * GB, "the load's reading stands");
    assert!(ledger.change(|keeping| ledger.claim_at(&keeping.claims(), Some(&held), CommittedKind::Load, 30 * GB)).is_ok(), "claims at the held reading");
}

/// The 48 GB M4 Pro's recorded idle sample, read by the path a load on
/// unified memory takes (`Sample::settled`, then `DeviceLedgers::read`'s
/// fold of `Reading::unified` into the store's ledger), prices a load's
/// room at the wired ceiling's grant: the 38,654,705,664-byte working set
/// less the 1,795,801,088 bytes others wire, 36,858,904,576 bytes, beside
/// 47,779,758,080 of supply in the 51,539,607,552-byte store. A load
/// claims the whole room it prices, and one byte past it is refused.
///
/// It proves the room the ledgers grant from a recorded sample: the one
/// room a load's plan settles into (`PlanningRoom`) and its claims read, so
/// a plan that fits the store is granted by it.
#[test]
fn the_m4_pros_recorded_sample_prices_the_wired_grant() {
    const STORE: u64 = 51_539_607_552;
    let recorded = seismic::host_samples::m4_pro();
    let reserve = recorded.reclaim_band;
    let grant = 36_858_904_576 - reserve;
    let scope = Ledgers::new();
    assert_eq!(recorded.total, STORE);
    let sample = Sample::scripted(scope.changes(), recorded);
    let (ledgers, reading) = DeviceLedgers::unified_in(&scope, shape()).read_granted(&sample, DeviceGrant::Wired { working_set: seismic::fixtures::M4_PRO_WORKING_SET, left: None });
    let ledger = ledgers.device();
    let held = &reading.device;
    assert_eq!((held.supply(), held.others()), (47_779_758_080, 3_759_849_472), "free above the target and clean cache; others' the rest");
    assert_eq!(held.budget(), grant, "the working set less others' wired bytes and Metal's execution reserve");
    let room = reading.room_after(&ledgers).device.room();
    assert_eq!(room, grant, "the grant");
    let _plan = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), Some(held), CommittedKind::Load, room)).expect("the room the load prices is admitted");
    assert_eq!(reading.room_after(&ledgers).device.room(), 0, "the claim takes the whole room");
    let past = 1;
    assert_eq!(
        ledger.change(|keeping| ledger.claim_at(&keeping.claims(), Some(held), CommittedKind::Load, past)).err(),
        Some(Short::new(ledger.store(), past, 1)),
        "one byte past it is refused"
    );
}

/// `PlanningRoom::capacity()` returns the store's structural capacity
/// (`total.min(grant_limit)`), never momentary free room (`net()`), so a load
/// starting under memory pressure plans a bank ceiling that can grow into
/// freed RAM later.
#[test]
fn planning_room_capacity_is_structural_not_momentary_free() {
    use crate::MemoryBudget;

    // 64 GiB Mac with 48 GiB working set, but only 20 GiB currently free because
    // another app holds ~44 GiB.
    const TOTAL_64G: u64 = 64 * GB;
    const WORKING_SET_48G: u64 = 48 * GB;
    const FREE_20G: u64 = 20 * GB;
    let m4_pro = seismic::fixtures::recorded::m4_pro();
    let metal = m4_pro.executors().iter().find(|e| e.backend() == seismic::BackendName::Metal).unwrap();
    let scope = Ledgers::new();
    let mut sample_data = seismic::host_samples::m4_pro();
    sample_data.total = TOTAL_64G;
    sample_data.supply = seismic::Supply {
        free_beyond_target: i64::try_from(FREE_20G).unwrap(),
        clean_cache: 0,
        cold_reclaimable: 0,
    };
    sample_data.wired = Some(seismic::WiredFigures {
        limit: seismic::WiredLimit::OsDefault,
        wire_count: 8 * GB,
        at: sample_data.at,
    });
    let sample = Sample::scripted(scope.changes(), sample_data);
    let (ledgers, reading) = DeviceLedgers::unified_in(&scope, shape())
        .read_granted(&sample, DeviceGrant::Wired { working_set: WORKING_SET_48G, left: None });
    let budget = MemoryBudget::live_ledger(&m4_pro, metal, &reading, &ledgers, 0);
    assert_eq!(budget.available(), FREE_20G, "momentary free room at load is 20 GiB");
    assert_eq!(
        budget.capacity(),
        WORKING_SET_48G - sample_data.reclaim_band,
        "structural capacity is 48 GiB working set less OS reclaim_band reserve, not momentary 20 GiB free"
    );

    // Unified Linux CUDA (128 GiB host, 120 GiB CUDA limit) with 30 GiB free at load.
    let gb10 = seismic::fixtures::recorded::gb10();
    let cuda = gb10.executors().iter().find(|e| e.backend() == seismic::BackendName::Cuda).unwrap();
    let mut linux_sample = seismic::host_samples::m4_pro();
    linux_sample.total = 128 * GB;
    linux_sample.wired = None;
    linux_sample.supply = seismic::Supply {
        free_beyond_target: i64::try_from(30 * GB).unwrap(),
        clean_cache: 0,
        cold_reclaimable: 0,
    };
    let l_scope = Ledgers::new();
    let l_sample = Sample::scripted(l_scope.changes(), linux_sample);
    let (l_ledgers, l_reading) = DeviceLedgers::unified_in(&l_scope, shape())
        .read_granted(&l_sample, DeviceGrant::HostLimit { limit: 120 * GB, dedicated: 0 });
    let l_budget = MemoryBudget::live_ledger(&gb10, cuda, &l_reading, &l_ledgers, 0);
    let expected_uma_room = l_ledgers.device().estimate().unwired_uma_settlement_room();
    assert_eq!(
        l_budget.available(),
        expected_uma_room,
        "momentary settlement room at load matches unwired_uma_settlement_room"
    );
    let expected_reserve = crate::memory::headroom::unified_gpu_bank_reserve(
        linux_sample.reclaim_band,
        linux_sample.page_bytes,
        linux_sample.total,
    );
    assert!(
        l_budget.available() <= (30 * GB).saturating_sub(expected_reserve)
            && l_budget.available() >= (30 * GB).saturating_sub(expected_reserve + (512 << 20)),
        "momentary settlement room ({}) deducts unwired UMA compaction reserve ({expected_reserve}) + unit from 30 GiB free",
        l_budget.available()
    );
    assert_eq!(l_budget.capacity(), 120 * GB, "structural capacity is 120 GiB CUDA limit");

    // Discrete GPU (24 GiB VRAM) with 10 GiB free at load.
    let discrete = Reading::device(24 * GB, 10 * GB, seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO });
    assert_eq!(discrete.capacity(), 24 * GB, "structural VRAM capacity is 24 GiB");
}

/// A Linux unified-memory host (NVIDIA GB10: CUDA and Vulkan sharing host
/// RAM with `wired == None`) prices CPU, CUDA total-memory, and Vulkan
/// heap-budget grants on the one host-RAM store without requiring macOS
/// wired-memory counters.
#[test]
fn linux_unified_host_prices_cuda_and_vulkan_grants_without_wired_figures() {
    let at = Instant::now();
    let linux_gb10 = seismic::HostSample {
        at,
        page_bytes: 4_096,
        total: seismic::fixtures::GB10_HOST,
        supply: seismic::Supply {
            free_beyond_target: i64::try_from(108 * GB).expect("bytes fit i64"),
            clean_cache: 8 * GB,
            cold_reclaimable: 4 * GB,
        },
        reclaim_band: 125 << 20,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 4 * GB, own: None },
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
    };

    // Unified CUDA on GB10: `path.grant()` is `CudaTotalMemory` (`GB10_CUDA_TOTAL`), `wired` is `None`.
    let cuda_scope = Ledgers::new();
    let cuda_sample = Sample::scripted(cuda_scope.changes(), linux_gb10.clone());
    let (cuda_ledgers, cuda_reading) = DeviceLedgers::unified_in(&cuda_scope, shape())
        .read_granted(&cuda_sample, DeviceGrant::HostLimit { limit: seismic::fixtures::GB10_CUDA_TOTAL, dedicated: 0 });
    assert!(Arc::ptr_eq(&cuda_ledgers.device.store, &cuda_ledgers.host.store));
    assert!(cuda_reading.host.is_none());
    assert_eq!(cuda_reading.device.wired_limit(), None);
    assert_eq!(cuda_reading.device.wire_count(), None);
    assert_eq!(
        cuda_reading.device.budget(),
        116 * GB,
        "without PSI harm monitoring, Linux retains clean page cache while withholding cold_reclaimable (#418)"
    );

    // Issue #492: even with PSI harm monitoring (`harm: Some(...)`, as on GB10 Linux),
    // unwired UMA (`HostLimit` / `HostBudget`) excludes swap-backed `cold_reclaimable`
    // (`116 GB`, not `120 GB`) so mandatory admissions never push anonymous pages to
    // swap and trigger TTM hangs, while plain CPU (`DeviceGrant::Host`) still includes
    // monitored `cold_reclaimable` (`120 GB`).
    let mut monitored_gb10 = linux_gb10.clone();
    monitored_gb10.harm = Some(seismic::Harm { machine: 0, own: 0 });
    let monitored_scope = Ledgers::new();
    let monitored_sample = Sample::scripted(monitored_scope.changes(), monitored_gb10.clone());
    let (monitored_ledgers, monitored_reading) = DeviceLedgers::unified_in(&monitored_scope, shape())
        .read_granted(&monitored_sample, DeviceGrant::HostLimit { limit: seismic::fixtures::GB10_CUDA_TOTAL, dedicated: 0 });
    assert_eq!(monitored_reading.device.wired_limit(), None);
    assert_eq!(
        monitored_reading.device.budget(),
        116 * GB,
        "unwired UMA excludes swap-backed cold_reclaimable even when PSI harm is monitored (#492)"
    );
    // Mandatory Load admission must refuse bytes that would consume swap-backed cold_reclaimable.
    assert!(
        monitored_ledgers
            .device()
            .change(|keeping| monitored_ledgers.device().claim_at(&keeping.claims(), None, CommittedKind::Load, 118 * GB))
            .is_err(),
        "unwired UMA mandatory Load must not admit into swap-backed cold_reclaimable"
    );

    let monitored_cpu_scope = Ledgers::new();
    let monitored_cpu_sample = Sample::scripted(monitored_cpu_scope.changes(), monitored_gb10);
    let (_, monitored_cpu_reading) = DeviceLedgers::unified_in(&monitored_cpu_scope, shape())
        .read_granted(&monitored_cpu_sample, DeviceGrant::Host);
    assert_eq!(
        monitored_cpu_reading.device.budget(),
        120 * GB,
        "monitored plain CPU host supply still includes clean cache and cold_reclaimable"
    );

    // Unified Vulkan on GB10: `path.grant()` is `VulkanHeaps` (`GB10_VULKAN_HEAP` < `112 GB` supply).
    let vulkan_scope = Ledgers::new();
    let vulkan_sample = Sample::scripted(vulkan_scope.changes(), linux_gb10.clone());
    let vulkan_left = seismic::fixtures::GB10_VULKAN_HEAP - 4 * GB;
    let (_, vulkan_reading) = DeviceLedgers::unified_in(&vulkan_scope, shape())
        .read_granted(&vulkan_sample, DeviceGrant::HostBudget { capacity: seismic::fixtures::GB10_VULKAN_HEAP, left: vulkan_left, dedicated: 0, dedicated_left: 0, max_block_left: None });
    assert_eq!(vulkan_reading.device.wired_limit(), None);
    assert_eq!(vulkan_reading.device.budget(), vulkan_left, "bounded by the Vulkan heap budget left");

    // CPU on the same unmonitored host: `path.grant()` is `None`.
    let cpu_scope = Ledgers::new();
    let cpu_sample = Sample::scripted(cpu_scope.changes(), linux_gb10);
    let (_, cpu_reading) = DeviceLedgers::unified_in(&cpu_scope, shape())
        .read_granted(&cpu_sample, DeviceGrant::Host);
    assert_eq!(cpu_reading.device.wired_limit(), None);
    assert_eq!(cpu_reading.device.budget(), 116 * GB);
}

/// A native object whose allocation and free are observed against the
/// scope's changes.
struct Observed(Arc<Changes>);

impl Drop for Observed {
    fn drop(&mut self) {
        assert!(self.0.open_here().is_some(), "a native free made outside a change");
    }
}

/// Our own effect and its record are one change, on a thread that holds
/// none: a reading never stands beside the allocation, its record, or the
/// free and the record of it, so neither shows as others' memory.
#[test]
fn an_effect_and_its_record_are_one_change_no_reading_stands_across() {
    use seismic::memory::{Backed, Store as _};
    let scope = Ledgers::strict();
    let _owner = scope.changes().own();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    read(&ledger, &mut Clock::new(), 64 * GB, 64 * GB, None);
    let claim = ledger.change(|_| held(&ledger, GB).expect("the claim fits"));
    let changes = scope.changes().clone();
    let reading = |changes: &Changes| Sampled::attempt(changes, &std::time::Instant::now, &|| (), 0).is_some();
    assert!(reading(&changes), "no change is under way");
    let backed = Backed::take(&claim.entry(), GB, Pageable, |_| {
        assert!(!reading(&changes), "no reading stands beside the allocation");
        Ok::<_, seismic::memory::Refused>(Observed(changes.clone()))
    })
    .expect("the claim's own bytes are admitted");
    assert!(reading(&changes), "the change ended with the record");
    assert_eq!(ledger.allocated(), GB);
    drop(backed);
    assert!(reading(&changes));
    assert_eq!(ledger.allocated(), 0);
    ledger.change(|_| drop(claim));
}

/// An entry's holder dropping is its close: what its allocations keep idle
/// returns then, and an entry already closed runs what is asked at once.
#[test]
fn a_holder_dropping_closes_its_entry() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let (_scope, ledger, _pool) = host();
    read(&ledger, &mut Clock::new(), 64 * GB, 64 * GB, None);
    let claim = held(&ledger, GB).expect("the claim fits");
    let entry = claim.entry();
    let ran = Arc::new(AtomicBool::new(false));
    entry.on_close(Box::new({
        let ran = ran.clone();
        move || ran.store(true, Ordering::SeqCst)
    }));
    assert!(!entry.closed() && !ran.load(Ordering::SeqCst));
    ledger.change(|_| drop(claim));
    assert!(entry.closed() && ran.load(Ordering::SeqCst), "the holder's drop ran what was waiting");
    let late = Arc::new(AtomicBool::new(false));
    entry.on_close(Box::new({
        let late = late.clone();
        move || late.store(true, Ordering::SeqCst)
    }));
    assert!(late.load(Ordering::SeqCst), "a closed entry runs it at once");
    ledger.change(|_| drop(entry));
}

/// Settling before an unmonitored idle sleep opens a fresh baseline at the
/// next reading rather than attributing everything that moved while asleep to
/// one step's rise, while active readings after waking chain again.
#[test]
fn a_settled_idle_sleep_opens_a_fresh_baseline_at_the_next_reading() {
    const LAG: Duration = Duration::from_millis(50);
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    for _ in 0..3 {
        let at = clock.next();
        let sample = seismic::HostSample {
            at,
            counted: seismic::Counted { at, lag: LAG },
            wired: Some(seismic::WiredFigures { limit: seismic::WiredLimit::Set(22 * GB), wire_count: ledger.state().wired, at }),
            ..host_sample(48 * GB, 40 * GB)
        };
        ledger.read(ledger.sampled(at), Reading::unified(&sample, u64::MAX));
    }
    assert_eq!(ledger.estimate().guarantee(), 0);
    assert_eq!(ledger.others_interval(), None);

    let wake = clock.next() + Duration::from_secs(15);
    let woken_sample = seismic::HostSample {
        at: wake,
        counted: seismic::Counted { at: wake, lag: LAG },
        harm: Some(seismic::Harm { machine: 1024, own: 0 }),
        wired: Some(seismic::WiredFigures { limit: seismic::WiredLimit::Set(22 * GB), wire_count: 4 * GB, at: wake }),
        ..host_sample(48 * GB, 20 * GB)
    };
    let reserve = woken_sample.reclaim_band;
    let woken = ledger.read_after(ledger.sampled(wake), Reading::unified(&woken_sample, u64::MAX), true);
    assert_eq!(woken.guarantee(), 0, "an unmonitored sleep is not one step's supply rise");
    assert_eq!(woken.budget(), 18 * GB - reserve, "wired ceiling takes the new wired baseline less execution reserve");
    assert_eq!(woken.room(), 18 * GB - reserve);
    assert_eq!(woken.cap(), None, "paging while asleep sets no active boundary");
    assert!(ledger.shortage(&std::collections::BTreeSet::new()).is_none(), "paging while asleep raises no active harm shortage");
    assert_eq!(ledger.standing(), None, "waking into ample free supply raises no false standing");
    assert_eq!(ledger.others_interval(), None, "an unmonitored idle gap is not an active-serving others interval");

    let active = wake + Duration::from_millis(100);
    let active_sample = seismic::HostSample {
        at: active,
        counted: seismic::Counted { at: active, lag: LAG },
        harm: Some(seismic::Harm { machine: 1024, own: 0 }),
        wired: Some(seismic::WiredFigures { limit: seismic::WiredLimit::Set(22 * GB), wire_count: 5 * GB, at: active }),
        ..host_sample(48 * GB, 18 * GB)
    };
    let chained = ledger.read(ledger.sampled(active), Reading::unified(&active_sample, u64::MAX));
    assert_eq!(chained.guarantee(), 2 * GB, "active readings after waking chain supply rise");
    assert_eq!(chained.budget(), 17 * GB - reserve, "budget reflects current others_wired without double-dipping wired_rise");
    assert_eq!(chained.room(), 15 * GB - reserve);
    assert_eq!(chained.import_room(), 15 * GB - reserve, "import_room applies bank block_unit (1 GB) and wired_rise (1 GB) to wired growth ceiling");
    assert_eq!(ledger.others_interval(), Some(Duration::from_millis(100)));

    // A pressure event arriving during an idle sleep is never suppressed as an unmonitored wake.
    ledger.pressure_event();
    let pressured_wake = active + Duration::from_secs(10);
    let pressured_sample = seismic::HostSample {
        at: pressured_wake,
        counted: seismic::Counted { at: pressured_wake, lag: LAG },
        harm: Some(seismic::Harm { machine: 1024, own: 0 }),
        wired: Some(seismic::WiredFigures { limit: seismic::WiredLimit::Set(22 * GB), wire_count: 6 * GB, at: pressured_wake }),
        ..host_sample(48 * GB, 15 * GB)
    };
    let pressured = ledger.read_after(ledger.sampled(pressured_wake), Reading::unified(&pressured_sample, u64::MAX), true);
    assert_eq!(pressured.guarantee(), 3 * GB, "a pressured wake preserves supply rise");
}

/// A reservation extends ahead of its rows from what the request slot
/// holds first, then from free room beside it; short, it holds what it
/// held and the extension waits; dropped, it gives the slot back exactly
/// what it drew of it, never the bytes it took beside it.
#[test]
fn a_reservation_extends_from_the_slot_then_free_room_and_gives_back_what_it_drew() {
    let (_scope, ledger, _pools) = host();
    let mut clock = Clock::new();
    let page = ledger.bytes(&Need::Request { sequence: RequestId(1), rows: page_rows() });
    read(&ledger, &mut clock, 64 * GB, 4 * page, Some(64 * GB));
    let slot = slot(&ledger, 2 * page);
    let mut sequence = request(&ledger, &slot, 1, 1).expect("a page of the slot");
    assert_eq!((sequence.bytes(), slot.bytes()), (page, page), "it drew its page of the slot");
    ledger.change(|keeping| ledger.extend(&keeping.claims(), &slot, &mut sequence, 3 * page_rows())).expect("the slot's page, then a page of free room");
    assert_eq!((sequence.rows(), sequence.bytes(), slot.bytes()), (3 * page_rows(), 3 * page, 0), "the slot first, the rest beside it");
    let free = ledger.estimate().free();
    assert!(ledger.change(|keeping| ledger.extend(&keeping.claims(), &slot, &mut sequence, 64 * page_rows())).is_err(), "an extension past free room is short");
    assert_eq!((sequence.rows(), sequence.bytes(), ledger.estimate().free()), (3 * page_rows(), 3 * page, free), "short, it holds what it held");
    drop(sequence);
    assert_eq!(slot.bytes(), 2 * page, "dropped, the slot has back the two pages drawn of it");
}

/// A growth's relief counts all a preempted request holds, since a
/// request's state draws on the slot first; any other claim's counts only
/// what it holds beside the slot, and a request that drew only the slot
/// frees nothing for it.
#[test]
fn a_preempted_request_frees_its_whole_reservation_for_state_and_beside_the_slot_for_room() {
    let (_scope, ledger, _pools) = host();
    let mut clock = Clock::new();
    let page = ledger.bytes(&Need::Request { sequence: RequestId(1), rows: page_rows() });
    read(&ledger, &mut clock, 64 * GB, 4 * page, Some(64 * GB));
    let slot = slot(&ledger, page);
    // The second drew beside the slot the first held; the first gone, the
    // third drew the slot, and the second is now the earliest admitted.
    let first = request(&ledger, &slot, 1, 1).expect("the slot's page");
    let _second = request(&ledger, &slot, 2, 1).expect("a page beside the slot");
    drop(first);
    let _third = request(&ledger, &slot, 3, 1).expect("the slot's page again");
    let every = [2, 3].map(RequestId).into();
    let state = ledger.plan_relief(page, Relief::CacheAndRequests(&every), Frees::RequestState).expect("the third's page covers a growth");
    assert_eq!(state.preempt(), [RequestId(3)], "the slot's page it frees is a growth's");
    assert_eq!(ledger.plan_relief(page, Relief::CacheAndRequests(&every), Frees::Room), None, "it frees nothing beside the slot");
}

/// `Ledger::admit_or_reclaim` invokes a registered [`CacheReclaimer`] outside
/// the ledger mutex so physical memory is freed (`allocatable >= bytes`)
/// before `claim_at` or `backing(PoolClass::HistoryState)` hands out a [`Claim`] —
/// and `entry_take` succeeds immediately against it.
#[test]
fn admit_or_reclaim_frees_bank_cache_before_handing_out_claim_and_backing() {
    struct FakeBankReclaimer {
        cached: Mutex<Option<Cached>>,
        pool: Arc<dyn seismic::memory::Entry>,
        calls: AtomicU64,
    }
    impl CacheReclaimer for FakeBankReclaimer {
        fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let mut guard = self.cached.lock().unwrap();
            let Some(cached) = guard.as_mut() else {
                return Ok(ReclaimOutcome::AtFloor);
            };
            let has = cached.bytes();
            let free = has.min(need);
            if free == 0 {
                return Ok(ReclaimOutcome::AtFloor);
            }
            if free == has {
                drop(guard.take());
            } else {
                drop(cached.split(free, CacheKind::Bank));
            }
            self.pool.freed(&self.pool.change(), free, seismic::memory::Wiring::Pageable);
            Ok(ReclaimOutcome::Reclaimed(free))
        }
    }

    let (_scope, ledger, pools) = host();
    let records_pool = pools.records.clone();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 8 * GB, Some(64 * GB));

    // Fill all 8 GB with Bank cache backed by the records pool and its reclaimer at creation.
    let reclaimer = Arc::new(FakeBankReclaimer {
        cached: Mutex::new(None),
        pool: records_pool.clone(),
        calls: AtomicU64::new(0),
    });
    let bank_cache = ledger
        .cached_with(CacheKind::Bank, 8 * GB, Reclaim::Backed(Arc::downgrade(&reclaimer) as Weak<dyn CacheReclaimer>))
        .expect("bank cache fits");
    *reclaimer.cached.lock().unwrap() = Some(bank_cache);
    assert_eq!(ledger.estimate().allocatable(), 0, "all 8 GB allocated in records pool");

    // 1. Non-pooled claim (`claim_at`) synchronously reclaims 2 GB before handing out Claim.
    let claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, 2 * GB))
        .expect("claim_at reclaims bank cache");
    assert!(reclaimer.calls.load(Ordering::Relaxed) >= 1, "reclaimer was invoked");
    assert!(ledger.estimate().allocatable() >= 2 * GB, "allocatable >= bytes before entry_take");
    claim.entry().take(&claim.entry().change(), 2 * GB, seismic::memory::Wiring::Pageable).expect("entry_take succeeds immediately");

    // 2. Pooled state backing (`backing(PoolClass::HistoryState)`) synchronously reclaims bank cache.
    let backing = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::HistoryState, 1 * GB))
        .expect("backing(PoolClass::HistoryState) reclaims bank cache");
    assert!(ledger.estimate().allocatable() >= 1 * GB, "state pool block is physically allocatable");
    drop((claim, backing));
}

/// When a registered `CacheReclaimer` cannot free any more bytes (`AtFloor`),
/// `admit_or_reclaim` terminates and returns `Err(Short)` rather than looping.
#[test]
fn admit_or_reclaim_returns_short_when_reclaimer_hits_floor() {
    struct FloorReclaimer(AtomicU64);
    impl CacheReclaimer for FloorReclaimer {
        fn reclaim(&self, _need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Ok(ReclaimOutcome::AtFloor)
        }
    }

    let (_scope, ledger, _pools) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 4 * GB, Some(64 * GB));
    let reclaimer = Arc::new(FloorReclaimer(AtomicU64::new(0)));
    let _bank_cache = ledger
        .cached_with(CacheKind::Bank, 4 * GB, Reclaim::Backed(Arc::downgrade(&reclaimer) as Weak<dyn CacheReclaimer>))
        .expect("bank cache fits");

    // Asking for 5 GB exceeds total budget (4 GB) -> immediate Short without even calling reclaimer.
    let short = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, 5 * GB));
    assert!(short.is_err(), "shortfall past total room returns Err(Short)");
    assert_eq!(reclaimer.0.load(Ordering::Relaxed), 0);

    // Asking for 2 GB invokes the reclaimer once, sees AtFloor, and returns Err(Short).
    let short_at_floor = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, 2 * GB));
    assert!(short_at_floor.is_err(), "AtFloor returns Err(Short)");
    assert_eq!(reclaimer.0.load(Ordering::Relaxed), 1);
}

/// A `CacheReclaimer` invariant violation panics immediately rather than
/// logging a warning and continuing with an inconsistent ledger.
#[test]
#[should_panic(expected = "invariant violated: cache reclaim failed")]
fn admit_or_reclaim_panics_on_reclaimer_invariant_violation() {
    struct BrokenReclaimer;
    impl CacheReclaimer for BrokenReclaimer {
        fn reclaim(&self, _need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            Err(ReclaimError::Invariant("synthetic device shrink failure".to_string()))
        }
    }

    let (_scope, ledger, _pools) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 4 * GB, Some(64 * GB));
    let reclaimer = Arc::new(BrokenReclaimer);
    let _bank_cache = ledger
        .cached_with(CacheKind::Bank, 4 * GB, Reclaim::Backed(Arc::downgrade(&reclaimer) as Weak<dyn CacheReclaimer>))
        .expect("bank cache fits");

    let _ = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, 2 * GB));
}

/// When `held_now` and `allocated` are already over `budget` (e.g. after an
/// exogenous memory spike shrunk `budget`), a small admission must request
/// the full `overhang + bytes` deficit in a single `CacheReclaimer::reclaim`
/// call rather than looping one slot at a time, and must fail fast with
/// `Err(Short)` without calling the reclaimer when cache cannot cover the
/// full deficit.
#[test]
fn admit_or_reclaim_over_budget_reclaims_full_deficit_in_one_call_or_fails_fast() {
    struct RecordingReclaimer {
        cached: Mutex<Option<Cached>>,
        pool: Arc<dyn seismic::memory::Entry>,
        needs: Mutex<Vec<u64>>,
    }
    impl CacheReclaimer for RecordingReclaimer {
        fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            self.needs.lock().unwrap().push(need);
            let mut guard = self.cached.lock().unwrap();
            let Some(cached) = guard.as_mut() else {
                return Ok(ReclaimOutcome::AtFloor);
            };
            let has = cached.bytes();
            let free = has.min(need);
            if free == 0 {
                return Ok(ReclaimOutcome::AtFloor);
            }
            if free == has {
                drop(guard.take());
            } else {
                drop(cached.split(free, CacheKind::Bank));
            }
            self.pool.freed(&self.pool.change(), free, seismic::memory::Wiring::Pageable);
            Ok(ReclaimOutcome::Reclaimed(free))
        }
    }

    let (_scope, ledger, pools) = host();
    let records_pool = pools.records.clone();
    let mut clock = Clock::new();
    // Start with 10 GB budget: 2 GB committed + 8 GB bank cache (all allocated).
    read(&ledger, &mut clock, 64 * GB, 10 * GB, Some(64 * GB));
    let committed = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, 2 * GB))
        .expect("committed fits");
    committed.entry().take(&committed.entry().change(), 2 * GB, seismic::memory::Wiring::Pageable).expect("committed allocates");

    let reclaimer = Arc::new(RecordingReclaimer {
        cached: Mutex::new(None),
        pool: records_pool.clone(),
        needs: Mutex::new(Vec::new()),
    });
    let bank_cache = ledger
        .cached_with(CacheKind::Bank, 8 * GB, Reclaim::Backed(Arc::downgrade(&reclaimer) as Weak<dyn CacheReclaimer>))
        .expect("bank cache fits");
    *reclaimer.cached.lock().unwrap() = Some(bank_cache);

    // Exogenous pressure drops supply to -5 GB -> budget drops to 5 GB, so
    // `held_now == allocated == 10 GB` is 5 GB over budget.
    // Note: `read` takes `supply` as a u64 via `host_sample`; instead drop
    // `budget` to 5 GB by shrinking the wired ceiling / grant to 5 GB.
    read(&ledger, &mut clock, 64 * GB, 10 * GB, Some(5 * GB));
    assert_eq!(ledger.estimate().budget(), 5 * GB);
    assert_eq!(ledger.estimate().free(), 0);
    assert_eq!(ledger.estimate().allocatable(), 0);

    // 1. Requesting 4 GB needs 5 GB (overhang) + 4 GB = 9 GB > 8 GB bank cache:
    // must fail fast with `Err(Short)` WITHOUT invoking the reclaimer.
    let short = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, 4 * GB));
    assert!(short.is_err(), "cannot cover 5 GB overhang + 4 GB request from 8 GB cache");
    assert!(reclaimer.needs.lock().unwrap().is_empty(), "must fail fast without reclaiming");

    // 2. Requesting 1 MB needs 5 GB (overhang) + 1 MB in ONE single reclaim call.
    let small = 1024 * 1024;
    let claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, small))
        .expect("5 GB overhang + 1 MB fits inside 8 GB bank cache");
    assert_eq!(
        *reclaimer.needs.lock().unwrap(),
        vec![5 * GB + small],
        "must request full overhang + request in a single reclaim call"
    );
    assert!(ledger.estimate().allocatable() >= small);
    drop((claim, committed));
}

/// Unreturned `Holding::Pool` spare bytes cannot mint a non-pooled `Claim`
/// (via `claim_at`, `claim_units`, or `entry_take`) unless a registered
/// `CacheReclaimer` physically returns the pool's blocks first.
#[test]
fn unreturned_pool_bytes_cannot_mint_claim_without_physical_return() {
    use seismic::memory::Store as _;

    struct FakePoolReclaimer {
        pool: Arc<dyn seismic::memory::Entry>,
        freed: AtomicU64,
    }
    impl CacheReclaimer for FakePoolReclaimer {
        fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            self.pool.freed(&self.pool.change(), need, Pageable);
            self.freed.fetch_add(need, Ordering::Relaxed);
            Ok(ReclaimOutcome::Reclaimed(need))
        }
    }

    let (_scope, ledger, pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 8 * GB, Some(64 * GB));

    // Allocate 8 GB of spare granules into the records pool (no reclaimer yet).
    ledger.change(|_| pool.take(&pool.change(), 8 * GB, Pageable)).expect("pool block fits");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Spare), 8 * GB);
    assert_eq!(ledger.estimate().allocatable(), 0);

    // Without a live pool reclaimer, non-pooled claims and entry_take cannot
    // take unreturned pool bytes.
    let short = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, 2 * GB));
    assert!(short.is_err(), "claim_at must refuse unreturned pool bytes without a reclaimer");
    let (_, units) = ledger.change(|keeping| {
        ledger.claim_units(&keeping.claims(), CommittedKind::GroupClass, NonZeroU64::new(2 * GB).unwrap(), 1)
    });
    assert_eq!(units, 0, "claim_units must yield 0 units from unreturned pool bytes");
    let own = ledger.own();
    assert!(
        own.take(&own.change(), 2 * GB, Pageable).is_err(),
        "entry_take must refuse unreturned pool bytes"
    );

    // Once a live pool reclaimer physically frees blocks, claims succeed.
    let reclaimer = Arc::new(FakePoolReclaimer { pool: pool.clone(), freed: AtomicU64::new(0) });
    ledger.register_pool_reclaimer(PoolClass::PRIMARY_RECORDS, reclaimer.clone());
    let claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, 2 * GB))
        .expect("reclaimer physically freed 2 GB");
    assert_eq!(reclaimer.freed.load(Ordering::Relaxed), 2 * GB);
    assert_eq!(ledger.estimate().allocatable(), 2 * GB);
    drop(claim);
}

/// A non-pooled committed entry (`CommittedKind::Device`, e.g. `self.own`)
/// asking for bytes when only unyieldable `Holding::Pool` spare bytes remain
/// (partial free room + pool spare >= request) must be refused cleanly rather
/// than taking a partial entry and panicking on `allocated > entry.bytes`.
#[test]
fn non_pooled_entry_take_refuses_when_only_pool_spare_remains() {
    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 4 * GB, 4 * GB, None);
    // Allocate 3 GB of spare granules in the records pool, leaving 1 GB free.
    ledger.change(|_| pools.records.take(&pools.records.change(), 3 * GB, Pageable)).expect("pool spare fits");
    // A non-pooled Device entry asking for 2 GB cannot take the records pool's
    // spare bytes: it must return Err(Refused), never panic.
    let own = seismic::memory::Store::own(&ledger);
    let refused = ledger
        .change(|_| own.take(&own.change(), 2 * GB, Pageable))
        .expect_err("non-pooled entry_take must refuse when only pool spare covers the shortfall");
    assert_eq!(refused, seismic::memory::Refused { required: 2 * GB, available: 1 * GB });
    // A pool entry refusing when free room < lacks must also report available < required,
    // never adding unrelated cache bytes onto `available`.
    let pool_refused = ledger
        .change(|_| pools.state.take(&pools.state.change(), 2 * GB, Pageable))
        .expect_err("pool entry_take must refuse when free room < lacks");
    assert_eq!(pool_refused, seismic::memory::Refused { required: 2 * GB, available: 1 * GB });
    ledger.change(|_| pools.records.freed(&pools.records.change(), 3 * GB, Pageable));
}

#[test]
fn relief_skips_at_floor_pool_and_reclaims_bank_synchronously() {
    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 4 * GB, 4 * GB, None);

    // State pool has 1 GB of unfreeable spare bytes (reclaimer returns AtFloor).
    ledger.change(|_| pools.state.take(&pools.state.change(), 1 * GB, Pageable)).expect("state pool fits");
    struct FloorPool;
    impl CacheReclaimer for FloorPool {
        fn reclaim(&self, _need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            Ok(ReclaimOutcome::AtFloor)
        }
    }
    ledger.register_pool_reclaimer(PoolClass::HistoryState, Arc::new(FloorPool));

    // Bank holds 3 GB of reclaimable cache (worth > 0 so it ranks after Pool spare).
    struct BankReclaim {
        ledger: Ledger,
        pool: Arc<dyn seismic::memory::Entry>,
        piece: std::sync::Mutex<Option<Cached>>,
    }
    impl CacheReclaimer for BankReclaim {
        fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            let mut guard = self.piece.lock().unwrap();
            let Some(cached) = guard.take() else {
                return Ok(ReclaimOutcome::AtFloor);
            };
            let bytes = cached.bytes();
            let cut = bytes.min(need);
            self.ledger.change(|_| {
                drop(cached);
                self.pool.freed(&self.pool.change(), bytes, Pageable);
            });
            Ok(ReclaimOutcome::Reclaimed(cut))
        }
    }
    let bank_claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 3 * GB))
        .expect("bank backing fits");
    ledger.change(|_| pools.records.take(&pools.records.change(), 3 * GB, Pageable)).expect("records pool allocates");
    let reclaimer = Arc::new(BankReclaim {
        ledger: ledger.clone(),
        pool: pools.records.clone(),
        piece: std::sync::Mutex::new(None),
    });
    let weak = Arc::downgrade(&reclaimer) as std::sync::Weak<dyn CacheReclaimer>;
    let bank_cache = ledger.change(|_| bank_claim.into_backed_cache(CacheKind::Bank, Reclaim::Backed(weak)));
    bank_cache.value(Value::per_byte(1.0, NonZeroU64::new(GB).unwrap()));
    *reclaimer.piece.lock().unwrap() = Some(bank_cache);

    // First relief pass picks Pool(State) spare (worth 0) -> AtFloor -> recorded in `exhausted`.
    let mut exhausted = std::collections::BTreeSet::new();
    let plan1 = ledger
        .plan_relief_excluding(1 * GB, Relief::CacheOnly, Frees::Room, &exhausted)
        .expect("first plan covers 1 GB from state pool spare");
    let owed1 = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan1, ReliefBoundary::Idle));
    assert_eq!(owed1.reclaimed, 0);
    assert_eq!(owed1.yielded, 0);
    assert!(!owed1.exhausted.is_empty());
    exhausted.extend(owed1.exhausted);

    // Second relief pass excludes exhausted Pool(State) and synchronously reclaims Bank.
    let plan2 = ledger
        .plan_relief_excluding(1 * GB, Relief::CacheOnly, Frees::Room, &exhausted)
        .expect("second plan covers 1 GB from bank cache");
    let owed2 = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan2, ReliefBoundary::Idle));
    assert_eq!(owed2.reclaimed, 1 * GB);
    assert!(owed2.exhausted.is_empty());

    ledger.change(|_| pools.state.freed(&pools.state.change(), 1 * GB, Pageable));
}

/// `Ledger::grant(GrantRole::Measurement, ...)` synchronously reclaims backed
/// `CacheKind::Bank` cache before admitting the grant, leaves `Reclaim::Deferred`
/// cache untouched, and refuses shortfalls (including a `PAST` room probe)
/// without spuriously draining the bank.
#[test]
fn measurement_grant_reclaims_bank_cache_and_refuses_shortfall_without_draining() {
    use std::sync::{Mutex, Weak};

    struct FakeBankReclaimer {
        cached: Mutex<Option<Cached>>,
        pool: Arc<dyn seismic::memory::Entry>,
        calls: AtomicU64,
    }
    impl CacheReclaimer for FakeBankReclaimer {
        fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            self.calls.fetch_add(1, Ordering::Relaxed);
            let mut guard = self.cached.lock().unwrap();
            let Some(cached) = guard.as_mut() else {
                return Ok(ReclaimOutcome::AtFloor);
            };
            let has = cached.bytes();
            let free = has.min(need);
            if free == 0 {
                return Ok(ReclaimOutcome::AtFloor);
            }
            if free == has {
                drop(guard.take());
            } else {
                drop(cached.split(free, CacheKind::Bank));
            }
            self.pool.freed(&self.pool.change(), free, Pageable);
            Ok(ReclaimOutcome::Reclaimed(free))
        }
    }

    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    // 12 GB available: 2 GB committed weights, 2 GB high-value Prefix cache
    // (backed by a floor reclaimer simulating pinned prefix slabs), and 8 GB
    // lower-value backed Bank cache (0 free, 0 allocatable).
    read(&ledger, &mut clock, 64 * GB, 12 * GB, Some(64 * GB));
    let _weights = commit(&ledger, 2 * GB);
    struct PinnedPrefixReclaimer;
    impl CacheReclaimer for PinnedPrefixReclaimer {
        fn reclaim(&self, _need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            Ok(ReclaimOutcome::AtFloor)
        }
    }
    let pinned_prefix = Arc::new(PinnedPrefixReclaimer);
    let prefix = ledger
        .cached_with(
            CacheKind::Prefix,
            2 * GB,
            Reclaim::Backed(Arc::downgrade(&pinned_prefix) as Weak<dyn CacheReclaimer>),
        )
        .expect("prefix fits");
    prefix.value(Value::per_byte(100.0, NonZeroU64::new(2 * GB).unwrap()));

    let reclaimer = Arc::new(FakeBankReclaimer {
        cached: Mutex::new(None),
        pool: pools.records.clone(),
        calls: AtomicU64::new(0),
    });
    let bank_cache = ledger
        .cached_with(CacheKind::Bank, 8 * GB, Reclaim::Backed(Arc::downgrade(&reclaimer) as Weak<dyn CacheReclaimer>))
        .expect("bank cache fits");
    bank_cache.value(Value::per_byte(1.0, NonZeroU64::new(8 * GB).unwrap()));
    *reclaimer.cached.lock().unwrap() = Some(bank_cache);
    assert_eq!(ledger.estimate().allocatable(), 0, "all 12 GB allocated");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 8 * GB);

    // 1. `PAST` room probe exceeds reclaimable room (10 GB = 8 GB bank + 2 GB prefix)
    //    -> Err(Short) without invoking the reclaimer or draining the bank.
    const PAST: u64 = u64::MAX / 4;
    let probe = ledger
        .change(|keeping| ledger.grant(&keeping.claims(), GrantRole::Measurement, PAST))
        .err()
        .expect("PAST probe must be refused");
    assert_eq!(PAST - probe.over, 10 * GB, "room equals total backed cache");
    assert_eq!(reclaimer.calls.load(Ordering::Relaxed), 0, "PAST probe must not drain the bank");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 8 * GB);

    // 2. Requesting 11 GB (exceeds 10 GB total cache) -> Err(Short { over: 1 GB }), 0 calls.
    let short = ledger
        .change(|keeping| ledger.grant(&keeping.claims(), GrantRole::Measurement, 11 * GB))
        .err()
        .expect("exceeds reclaimable room");
    assert_eq!(short.over, GB);
    assert_eq!(reclaimer.calls.load(Ordering::Relaxed), 0, "shortfall must not drain the bank");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), 2 * GB, "higher-value prefix untouched");

    // 3. Requesting 5 GB synchronously reclaims 5 GB of lower-value Bank cache first,
    //    leaving higher-value Prefix completely untouched.
    let grant = ledger
        .change(|keeping| ledger.grant(&keeping.claims(), GrantRole::Measurement, 5 * GB))
        .expect("measurement grant reclaims bank cache");
    assert!(reclaimer.calls.load(Ordering::Relaxed) >= 1, "reclaimer was invoked");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 3 * GB, "bank shrunk by 5 GB");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), 2 * GB, "higher-value prefix untouched");
    assert_eq!(ledger.estimate().committed(), 7 * GB, "2 GB weights + 5 GB measurement grant");
    assert!(ledger.estimate().allocatable() >= 5 * GB, "5 GB physically freed for measurement process");
    drop((grant, prefix));
}

/// A `CommittedKind::Measurement` claim synchronously reclaims backed bank
/// cache when `allocatable` is tight, keeps its peak reservation across
/// sequential measurement points (`entry_freed` does not shrink it), and
/// releases the whole reservation when dropped.
#[test]
fn measurement_claim_reclaims_bank_and_reuses_peak_reservation_across_points() {
    use std::sync::atomic::AtomicU64;
    use std::sync::{Mutex, Weak};

    const MIB: u64 = 1024 * 1024;
    const PROBE: u64 = 32 * MIB;
    const PEAK: u64 = 3 * PROBE;

    struct FakeBankReclaimer {
        pool: Arc<dyn seismic::memory::Entry>,
        cached: Mutex<Option<Cached>>,
        reclaimed: AtomicU64,
    }
    impl CacheReclaimer for FakeBankReclaimer {
        fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            let mut guard = self.cached.lock().unwrap();
            let Some(cached) = guard.as_mut() else {
                return Ok(ReclaimOutcome::AtFloor);
            };
            let current = cached.bytes();
            let drop_bytes = current.min(need);
            if drop_bytes == 0 {
                return Ok(ReclaimOutcome::AtFloor);
            }
            if drop_bytes == current {
                drop(guard.take());
            } else {
                drop(cached.split(drop_bytes, CacheKind::Bank));
            }
            self.pool.freed(&self.pool.change(), drop_bytes, Pageable);
            self.reclaimed.fetch_add(drop_bytes, Ordering::Relaxed);
            Ok(ReclaimOutcome::Reclaimed(drop_bytes))
        }
    }

    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 12 * GB, 12 * GB, None);

    // Fill the entire 12 GB budget: 4 GB committed + 8 GB backed bank cache.
    let _weights = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, 4 * GB))
        .expect("weights claim fits");
    ledger
        .change(|_| _weights.entry().take(&_weights.entry().change(), 4 * GB, Pageable))
        .expect("weights allocate");
    let reclaimer = Arc::new(FakeBankReclaimer {
        pool: pools.records.clone(),
        cached: Mutex::new(None),
        reclaimed: AtomicU64::new(0),
    });
    let bank_cache = ledger
        .cached_with(CacheKind::Bank, 8 * GB, Reclaim::Backed(Arc::downgrade(&reclaimer) as Weak<dyn CacheReclaimer>))
        .expect("bank cache fits");
    *reclaimer.cached.lock().unwrap() = Some(bank_cache);
    assert_eq!(ledger.estimate().allocatable(), 0, "VRAM completely full before measurement claim");

    // Pre-claim PEAK (96 MiB) for an in-process measurement: reclaims 96 MiB from Bank.
    let measurement = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Measurement, PEAK))
        .expect("measurement claim synchronously reclaims bank cache");
    assert_eq!(reclaimer.reclaimed.load(Ordering::Relaxed), PEAK);
    assert_eq!(measurement.bytes(), PEAK);
    assert!(ledger.estimate().allocatable() >= PEAK);

    let entry = measurement.entry();
    // Point 1 & 2 (`tier_copy` blocks=1 and 512): allocate 32 MiB then free;
    // peak reservation must NOT shrink on `freed`.
    for _ in 0..2 {
        ledger
            .change(|_| entry.take(&entry.change(), PROBE, Pageable))
            .expect("tier_copy point fits in peak reservation");
        ledger.change(|_| entry.freed(&entry.change(), PROBE, Pageable));
        assert_eq!(measurement.bytes(), PEAK, "measurement peak reservation survives point drop");
        assert_eq!(measurement.allocated_bytes(), 0);
    }

    // Point 3 (stall probe beside `into`): 3 x 32 MiB live simultaneously.
    for _ in 0..3 {
        ledger
            .change(|_| entry.take(&entry.change(), PROBE, Pageable))
            .expect("stall probe buffers fit in peak reservation");
    }
    assert_eq!(measurement.allocated_bytes(), PEAK);
    ledger.change(|_| entry.freed(&entry.change(), PEAK, Pageable));
    assert_eq!(measurement.bytes(), PEAK);

    // Dropping the measurement claim releases the entire peak reservation.
    drop(entry);
    drop(measurement);
    assert_eq!(ledger.estimate().committed(), 4 * GB, "measurement peak reservation released whole");
}

/// When a store is already past its budget (e.g. after unrefusable driver
/// allocations via `entry_took` or a supply drop), a small 40960-byte request
/// produces `Short { required: 40960, over: overhang + 40960 }` with
/// `over > required`. `Short::available()` must saturate to `0` (never
/// wrapping `u64`), and `CapacityError::from_short` must preserve the full
/// `over` shortfall in `lacks()`.
#[test]
fn over_budget_short_saturates_available_and_preserves_full_shortfall() {
    const OVERHANG: u64 = 4_511_108_864;
    const REQ: u64 = 40_960;

    let (_scope, ledger, _pools) = host();
    let mut clock = Clock::new();
    // 8 GB budget; driver `took` (which is never refused, e.g. CUDA graph
    // capture) pushes committed memory OVERHANG bytes past the 8 GB budget
    // before the 40960-byte claim arrives.
    read(&ledger, &mut clock, 16 * GB, 8 * GB, None);
    let _weights = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, 8 * GB))
        .expect("initial weights fit");
    let entry = _weights.entry();
    ledger.change(|_| entry.took(&entry.change(), 8 * GB + OVERHANG, Pageable));
    assert_eq!(ledger.estimate().budget(), 8 * GB);
    assert_eq!(ledger.estimate().held_now(), 8 * GB + OVERHANG);

    let short = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, REQ))
        .err()
        .expect("over-budget claim must be refused");
    assert_eq!(short.required, REQ);
    assert_eq!(short.over, OVERHANG + REQ);
    assert_eq!(short.available(), 0, "over > required must saturate available to 0, never wrap u64");

    let capacity = crate::CapacityError::from_short(crate::ResourceKind::RequestState, &short);
    assert_eq!(capacity.required, REQ);
    assert_eq!(capacity.available, 0);
    assert_eq!(capacity.lacks(), OVERHANG + REQ, "CapacityError::lacks must preserve full over-budget shortfall");

    let clamped = crate::CapacityError::new(crate::ResourceKind::DeviceMemory, REQ, REQ + 128);
    assert_eq!(clamped.available, 0, "available >= required is clamped to 0 by construction");
    assert_eq!(clamped.lacks(), REQ);
}

/// Ordered reclaim priority: `CacheKind::Table` (e.g. N-gram lookup tables)
/// reclaims synchronously BEFORE `CacheKind::Bank` (resident experts) in both
/// unit claims (`open_group` / `claim_units`) and general claims, leaving the
/// expert bank untouched whenever `Table` covers the deficit.
#[test]
fn table_cache_reclaims_synchronously_before_bank_in_claim_and_units() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 40 * GB);
    let bank = ledger.cached(CacheKind::Bank, 20 * GB).expect("bank fits");
    let table = ledger.cached(CacheKind::Table, 4 * GB).expect("table fits");
    read(&ledger, &mut clock, 64 * GB, 0, None);

    // 1. Unit claim (`open_group` / `claim_units`) needing 2 GB reclaims Table
    //    first, leaving Bank completely untouched (preserving `whole`).
    let unit = NonZeroU64::new(GB).unwrap();
    let (group_class, units) = ledger.change(|keeping| ledger.claim_units(&keeping.claims(), CommittedKind::GroupClass, unit, 2));
    assert_eq!(units, 2);
    assert_eq!(table.bytes(), 2 * GB, "Table yields first to unit claim");
    assert_eq!(bank.bytes(), 20 * GB, "Bank is untouched when Table covers the deficit");

    // 2. A further general claim needing 3 GB drains the remaining 2 GB of
    //    Table first, then takes only the 1 GB remainder from Bank.
    let _extra = held(&ledger, 3 * GB).expect("Table + Bank cover 3 GB");
    assert_eq!(table.bytes(), 0, "Table drains completely before Bank");
    assert_eq!(bank.bytes(), 19 * GB, "Bank yields only the 1 GB remainder past Table");
    drop(group_class);
}

/// Lower-priority `CacheKind::GraphSlots` counts toward `Estimate::import_room`
/// / `target` and is reclaimable by `Ledger::backing(PoolClass::Records)`, so
/// the ledger's single priority order lets a growing bank reclaim idle prefill
/// graph slots without any whole/partial conditional outside the ledger.
#[test]
fn bank_room_and_backing_include_graph_slots() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 40 * GB);
    let _bank = ledger.cached(CacheKind::Bank, 20 * GB).expect("bank fits");
    let graph_slots = ledger.cached(CacheKind::GraphSlots, 4 * GB).expect("graph slots fit");
    read(&ledger, &mut clock, 64 * GB, 0, None);

    let est = ledger.estimate();
    assert_eq!(est.import_room(), 24 * GB, "bank room includes lower-priority GraphSlots");
    assert_eq!(est.target(), 24 * GB, "bank growth target includes GraphSlots");

    let backing = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 2 * GB))
        .expect("Records backing reclaims GraphSlots");
    assert_eq!(graph_slots.bytes(), 2 * GB, "GraphSlots yielded 2 GB to Records backing");
    drop(backing);
}

/// When `CacheKind::GraphSlots` has higher recompute value per byte than
/// `CacheKind::Bank` (e.g. expensive CUDA prefill graph rebuild vs fast PCIe
/// misses), the ledger keeps `GraphSlots` warm out of `import_room`/`target`
/// and `PoolClass::Records` backing; when `Bank` value exceeds `GraphSlots`
/// (e.g. slow NVMe misses vs cheap Metal buffer rebuild), `GraphSlots` yields.
#[test]
fn graph_slots_yield_to_bank_only_when_bank_value_exceeds_rebuild_value() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 40 * GB);
    let bank = ledger.cached(CacheKind::Bank, 20 * GB).expect("bank fits");
    let graph_slots = ledger.cached(CacheKind::GraphSlots, 4 * GB).expect("graph slots fit");
    read(&ledger, &mut clock, 64 * GB, 0, None);

    // 5090 regime: GraphSlots rebuild value (0.41 s/GB) > Bank value (0.04 s/GB).
    bank.value(Value::per_byte(0.80, NonZeroU64::new(20 * GB).unwrap()));
    graph_slots.value(Value::per_byte(1.64, NonZeroU64::new(4 * GB).unwrap()));
    let est = ledger.estimate();
    assert_eq!(est.import_room(), 20 * GB, "high-value GraphSlots stay warm out of bank room");
    assert!(
        ledger.change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 2 * GB)).is_err(),
        "Records backing does not evict higher-value GraphSlots"
    );

    // M4 Pro regime: Bank miss-savings value (0.41 s/GB) > GraphSlots rebuild value (0.02 s/GB).
    bank.value(Value::per_byte(8.20, NonZeroU64::new(20 * GB).unwrap()));
    graph_slots.value(Value::per_byte(0.08, NonZeroU64::new(4 * GB).unwrap()));
    let est = ledger.estimate();
    assert_eq!(est.import_room(), 24 * GB, "lower-value GraphSlots count toward bank room");
    let backing = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 2 * GB))
        .expect("Records backing reclaims lower-value GraphSlots");
    assert_eq!(graph_slots.bytes(), 2 * GB, "GraphSlots yielded 2 GB to Records backing");
    drop(backing);
}

/// When `CacheKind::Bank` has been reclaimed to 0 bytes (at floor), its
/// prospective marginal value (`Ledger::set_bank_marginal_value`) still lets
/// lower-value `CacheKind::GraphSlots` yield to bank regrowth while preserving
/// higher-value `GraphSlots`.
#[test]
fn graph_slots_yield_to_bank_at_floor_via_marginal_value() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 60 * GB);
    let graph_slots = ledger.cached(CacheKind::GraphSlots, 4 * GB).expect("graph slots fit");
    read(&ledger, &mut clock, 64 * GB, 0, None);

    graph_slots.value(Value::per_byte(0.40, NonZeroU64::new(4 * GB).unwrap()));
    assert!(!ledger.estimate().graph_slots_yield_to_bank(), "unvalued empty bank does not evict valued GraphSlots");

    // Marginal value below GraphSlots rebuild value: GraphSlots stay warm.
    ledger.set_bank_marginal_value(Some(Value::per_byte(0.10, NonZeroU64::new(4 * GB).unwrap())));
    assert!(!ledger.estimate().graph_slots_yield_to_bank(), "lower-value bank does not evict GraphSlots");
    assert_eq!(ledger.estimate().import_room(), 0);

    // Marginal value above GraphSlots rebuild value: GraphSlots yield to bank regrowth.
    ledger.set_bank_marginal_value(Some(Value::per_byte(2.00, NonZeroU64::new(4 * GB).unwrap())));
    assert!(ledger.estimate().graph_slots_yield_to_bank(), "higher-value marginal bank evicts idle GraphSlots");
    assert_eq!(ledger.estimate().import_room(), 4 * GB);
    let backing = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 2 * GB))
        .expect("Records backing reclaims lower-value GraphSlots from floor");
    assert_eq!(graph_slots.bytes(), 2 * GB);
    drop(backing);
}

/// When the bank holds hot slots with high AVERAGE value but its next growth
/// step has low MARGINAL value, `GraphSlots` must be compared against the
/// marginal value — never evicted for tail bank slots worth less than its
/// rebuild cost.
#[test]
fn graph_slots_compare_against_marginal_bank_value_over_average_held_value() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 39 * GB);
    let bank = ledger.cached(CacheKind::Bank, 20 * GB).expect("bank fits");
    let graph_slots = ledger.cached(CacheKind::GraphSlots, 4 * GB).expect("graph slots fit");
    let prefix = ledger.cached(CacheKind::Prefix, GB).expect("prefix fits");
    read(&ledger, &mut clock, 64 * GB, 0, None);

    // High average value over held hot slots (5.0 s/GB), low marginal value for
    // the next tail growth step (0.05 s/GB), GraphSlots rebuild = 1.0 s/GB.
    bank.value(Value::per_byte(100.0, NonZeroU64::new(20 * GB).unwrap()));
    graph_slots.value(Value::per_byte(4.0, NonZeroU64::new(4 * GB).unwrap()));
    prefix.value(Value::per_byte(0.20, NonZeroU64::new(GB).unwrap()));
    ledger.set_bank_marginal_values(
        Some(Value::per_byte(0.20, NonZeroU64::new(4 * GB).unwrap())),
        Some(Value::NONE),
    );

    let est = ledger.estimate();
    assert!(
        !est.graph_slots_yield_to_bank(),
        "low marginal bank value must not evict higher-value GraphSlots despite high average bank value"
    );
    assert_eq!(est.import_room(), 20 * GB, "GraphSlots and Prefix stay warm out of bank growth room");

    // Distinct per-victim pricing: warm GraphSlots (4 GB, 1.0 s/GB) + smaller
    // Prefix (1 GB, 0.2 s/GB) that cannot fund an additional slot (`Value::NONE`)
    // must be evaluated independently; then unavailable observations (`Value::NONE`)
    // must clear any stale prior marginal price.
    ledger.set_bank_marginal_values(
        Some(Value::per_byte(8.0, NonZeroU64::new(4 * GB).unwrap())), // GraphSlots yields (2.0 > 1.0 s/GB)
        Some(Value::NONE),                                             // Prefix cannot fund a slot -> stays warm
    );
    let est = ledger.estimate();
    assert!(est.graph_slots_yield_to_bank(), "GraphSlots yields when its own marginal bank value exceeds rebuild");
    assert!(!est.prefix_yields_to_bank(), "small Prefix that funds no slot stays warm despite GraphSlots yielding");

    // Unavailable observations clear prior marginal prices to Value::NONE so
    // stale high values from an earlier request never evict either cache.
    ledger.set_bank_marginal_values(Some(Value::NONE), Some(Value::NONE));
    let est = ledger.estimate();
    assert!(!est.graph_slots_yield_to_bank(), "cleared marginal price keeps GraphSlots warm");
    assert!(!est.prefix_yields_to_bank(), "cleared marginal price keeps Prefix warm");
}

/// Discriminator tests for `Estimate::bank_growth_room`:
/// 1. Partial prefix release across a slot boundary: free room + partial prefix
///    bytes crosses the next slot boundary only when the combined admissible
///    growth room reaches a slot increment.
/// 2. Unwired UMA sample with nominal `free()` bytes (from swap-backed
///    `cold_reclaimable`) but exhausted `immediate_supply` (zero admissible
///    optional growth): `bank_growth_room` returns 0 even with a victim cache,
///    so marginal bank pricing never authorizes evicting `GraphSlots` or `Prefix`.
#[test]
fn bank_growth_room_partial_prefix_boundary_and_unwired_uma_zero_growth() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 40 * GB);
    let _bank = ledger.cached(CacheKind::Bank, 20 * GB).expect("bank fits");
    let _prefix = ledger.cached(CacheKind::Prefix, 2 * GB).expect("prefix fits");
    // 64 GB total - 40 GB weights - 20 GB bank - 2 GB prefix = 2 GB free room.
    read(&ledger, &mut clock, 64 * GB, 2 * GB, None);

    let est = ledger.estimate();
    let base_room = est.bank_growth_room(0, false, 0);
    assert_eq!(base_room, 2 * GB, "base admissible room matches free room");
    // With a 3 GB slot granule: 2 GB base buys 0 slots; releasing 512 MB of
    // prefix (2.5 GB < 3 GB) still buys 0 slots; releasing 1 GB of prefix
    // (3.0 GB >= 3 GB) crosses the slot boundary and buys 1 slot.
    let half_gb = GB / 2;
    assert_eq!(est.bank_growth_room(half_gb, false, 0), 2 * GB + half_gb);
    assert_eq!(est.bank_growth_room(GB, false, 0), 3 * GB);

    // 1-byte shortfall against a 16 MiB deferred Prefix victim must charge the
    // full 16 MiB physical entry unit, never 1 byte, so a 0.10 s bank gain
    // cannot evict a 2.0 s / 16 MiB retained prefix.
    const MIB: u64 = 1 << 20;
    let entry_unit = 16 * MIB;
    let surrendered = est
        .min_prefix_release(base_room + 1, 2 * GB, entry_unit, 0)
        .expect("16 MiB release covers 1-byte shortfall");
    assert_eq!(surrendered, entry_unit);
    let prefix_val = Value::per_byte(2.0, NonZeroU64::new(entry_unit).unwrap());
    let bank_marginal_val = Value::per_byte(0.10, NonZeroU64::new(surrendered).unwrap());
    _prefix.value(prefix_val);
    ledger.set_bank_marginal_values(Some(Value::NONE), Some(bank_marginal_val));
    assert!(
        !ledger.estimate().prefix_yields_to_bank(),
        "1-byte shortfall priced at full 16 MiB physical prefix unit keeps 2.0s prefix warm"
    );

    // Deficit below reserve: 3 MiB below reserve + 4 MiB slot growth with 1 MiB
    // prefix units — 6 units (6 MiB) yield only 3 MiB growth (< 4 MiB, None),
    // while 7 units (7 MiB) reach 4 MiB and must charge all 7 MiB, never 4 MiB.
    let (_def_scope, def, _def_pool) = host();
    let mut def_clock = Clock::new();
    let d1 = def_clock.next();
    let def_init = seismic::HostSample {
        at: d1,
        counted: seismic::Counted { at: d1, lag: Duration::ZERO },
        supply: seismic::Supply {
            free_beyond_target: i64::try_from(64 * GB).unwrap(),
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 0,
        wired: None,
        ..host_sample(64 * GB, 0)
    };
    def.read(
        def.sampled(d1),
        Reading::unified(&def_init, 64 * GB).with_cache_reserve(2 * GB),
    );
    let _def_weights = commit(&def, 51 * GB - 4 * MIB);
    let _def_bank = def.cached(CacheKind::Bank, 10 * GB).expect("def bank fits");
    let _def_prefix = def.cached(CacheKind::Prefix, 7 * MIB).expect("def prefix fits");
    // Allocated = 61 GB + 3 MiB; free_beyond_target = 3 GB - 3 MiB (others == 0,
    // peak_guarantee == 0). Reserve = cache_reserve (2 GB) + pool unit (1 GB) = 3 GB,
    // so immediate_supply is exactly 3 MiB below reserve (`base_room == 0`).
    let d2 = def_clock.next();
    let def_live = seismic::HostSample {
        at: d2,
        counted: seismic::Counted { at: d2, lag: Duration::ZERO },
        supply: seismic::Supply {
            free_beyond_target: i64::try_from(3 * GB - 3 * MIB).unwrap(),
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 0,
        wired: None,
        ..host_sample(64 * GB, 0)
    };
    def.read(
        def.sampled(d2),
        Reading::unified(&def_live, 64 * GB).with_cache_reserve(2 * GB),
    );
    let d3 = d2 + Duration::from_secs(5);
    let def_steady = seismic::HostSample {
        at: d3,
        counted: seismic::Counted { at: d3, lag: Duration::ZERO },
        ..def_live
    };
    def.read(
        def.sampled(d3),
        Reading::unified(&def_steady, 64 * GB).with_cache_reserve(2 * GB),
    );
    let def_est = def.estimate();
    assert_eq!(def_est.bank_growth_room(0, false, 0), 0);
    assert_eq!(def_est.bank_growth_room(6 * MIB, false, 0), 3 * MIB);
    assert_eq!(def_est.bank_growth_room(7 * MIB, false, 0), 4 * MIB);
    assert_eq!(
        def_est.min_prefix_release(4 * MIB, 6 * MIB, MIB, 0),
        None,
        "6 x 1 MiB prefix units at 3 MiB below reserve yield only 3 MiB (< 4 MiB)"
    );
    assert_eq!(
        def_est.min_prefix_release(4 * MIB, 7 * MIB, MIB, 0),
        Some(7 * MIB),
        "7 x 1 MiB prefix units at 3 MiB below reserve fund 4 MiB growth and must charge all 7 MiB"
    );

    // Unwired UMA store: `cold_reclaimable` (8 GB) is excluded even for mandatory
    // admission (#492), while `immediate_supply` is 0 and `cache_reserve` is 2 GB.
    let (_uma_scope, uma, _uma_pool) = host();
    let mut uma_clock = Clock::new();
    let base = host_sample(64 * GB, 0);
    let sample = seismic::HostSample {
        supply: seismic::Supply {
            free_beyond_target: 0,
            clean_cache: 0,
            cold_reclaimable: 8 * GB,
        },
        reclaim_band: 2 * GB,
        wired: None,
        ..base
    };
    uma.read(
        uma.sampled(uma_clock.next()),
        Reading::unified(&sample, 64 * GB).with_cache_reserve(2 * GB),
    );
    let uma_est = uma.estimate();
    assert!(uma_est.is_unwired_unified_host(), "configured as unwired unified host");
    assert_eq!(uma_est.free(), 0, "unwired UMA free() excludes swap-backed cold_reclaimable (#492)");
    assert_eq!(
        uma_est.bank_growth_room(0, false, 0),
        0,
        "unwired UMA with zero immediate supply has zero base admissible bank growth"
    );
    assert_eq!(
        uma_est.bank_growth_room(2 * GB, false, 0),
        0,
        "unwired UMA with zero immediate supply + 2 GB compaction reserve still has zero growth even with 2 GB victim"
    );

    // Unwired UMA with positive immediate supply + retained prefill GraphSlots
    // (2 GB) + Prefix (1 GB) and prefill_reserve = 2 GB:
    // - No-victim headroom matches `derived::derive` (credits retained GraphSlots:
    //   unallocated_prefill = 2 GB - 2 GB = 0).
    // - Prefix-only release (`evicts_graph_slots = false`) keeps GraphSlots
    //   credited and adds 1 GB of admissible bank growth.
    // - GraphSlots release (`evicts_graph_slots = true`) reserves the full
    //   2 GB prefill_reserve so it yields 0 net gain over base_room.
    let (_uma2_scope, uma2, _uma2_pool) = host();
    let mut uma2_clock = Clock::new();
    let t1 = uma2_clock.next();
    let init_sample = seismic::HostSample {
        at: t1,
        counted: seismic::Counted { at: t1, lag: Duration::ZERO },
        supply: seismic::Supply {
            free_beyond_target: i64::try_from(64 * GB).unwrap(),
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 0,
        wired: None,
        ..host_sample(64 * GB, 0)
    };
    uma2.read(
        uma2.sampled(t1),
        Reading::unified(&init_sample, 64 * GB).with_cache_reserve(2 * GB),
    );
    let _uma_weights = commit(&uma2, 40 * GB);
    let _uma_bank = uma2.cached(CacheKind::Bank, 10 * GB).expect("uma bank fits");
    let _uma_gs = uma2.cached(CacheKind::GraphSlots, 2 * GB).expect("uma graph slots fit");
    let _uma_prefix = uma2.cached(CacheKind::Prefix, GB).expect("uma prefix fits");
    _uma_gs.value(Value::per_byte(4.0, NonZeroU64::new(2 * GB).unwrap()));
    _uma_prefix.value(Value::per_byte(1.0, NonZeroU64::new(GB).unwrap()));
    // 64 GB total - 40 GB physically taken (`commit`) = 24 GB immediate supply
    // (cached Bank/GraphSlots/Prefix are logical in `uma2.cached()`).
    let t2 = uma2_clock.next();
    let live_sample = seismic::HostSample {
        at: t2,
        counted: seismic::Counted { at: t2, lag: Duration::ZERO },
        supply: seismic::Supply {
            free_beyond_target: i64::try_from(24 * GB).unwrap(),
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 0,
        wired: None,
        ..host_sample(64 * GB, 0)
    };
    uma2.read(
        uma2.sampled(t2),
        Reading::unified(&live_sample, 64 * GB).with_cache_reserve(2 * GB),
    );
    // Advance past the growth-step harm window so `grows == true`.
    let t3 = t2 + Duration::from_secs(5);
    let steady_sample = seismic::HostSample {
        at: t3,
        counted: seismic::Counted { at: t3, lag: Duration::ZERO },
        ..live_sample
    };
    uma2.read(
        uma2.sampled(t3),
        Reading::unified(&steady_sample, 64 * GB).with_cache_reserve(2 * GB),
    );
    uma2.set_bank_marginal_values(Some(Value::NONE), Some(Value::NONE));
    let u2 = uma2.estimate();
    assert!(u2.is_unwired_unified_host());
    assert!(!u2.graph_slots_yield_to_bank());
    assert!(!u2.prefix_yields_to_bank());
    let prefill_reserve = 2 * GB;
    let u2_base = u2.bank_growth_room(0, false, prefill_reserve);
    assert!(u2_base > 0, "unwired UMA with abundant immediate supply has positive growth room");
    let uma_grow_base = u2.unwired_uma_grow_room(prefill_reserve, 0).saturating_sub(10 * GB);
    assert_eq!(
        u2_base, uma_grow_base,
        "no-victim bank_growth_room matches unwired_uma_grow_room when GraphSlots cover prefill_reserve"
    );
    assert_eq!(
        u2.bank_growth_room(GB, false, prefill_reserve),
        u2_base + GB,
        "Prefix-only release on unwired UMA credits retained GraphSlots and adds 1 GB"
    );
    assert_eq!(
        u2.bank_growth_room(2 * GB, true, prefill_reserve),
        u2_base,
        "GraphSlots release on unwired UMA reserves full prefill_reserve (zero net gain)"
    );
    // When retained GraphSlots (2 GB) exceed prefill_reserve (1 GB), evicting
    // GraphSlots yields only the excess above prefill_reserve (1 GB).
    assert_eq!(
        u2.bank_growth_room(2 * GB, true, GB),
        u2.bank_growth_room(0, false, GB) + GB,
        "GraphSlots release above prefill_reserve yields only the excess bytes"
    );

    // Even if `graph_slots_yield_to_bank` is currently true from a prior
    // valuation, the no-victim counterfactual (`evicts_graph_slots = false`)
    // still credits retained GraphSlots, matching `u2_base`.
    uma2.set_bank_marginal_values(
        Some(Value::per_byte(100.0, NonZeroU64::new(GB).unwrap())),
        Some(Value::NONE),
    );
    let u2_yielding = uma2.estimate();
    assert!(u2_yielding.graph_slots_yield_to_bank());
    assert_eq!(
        u2_yielding.bank_growth_room(0, false, prefill_reserve),
        u2_base,
        "base counterfactual credits retained GraphSlots even when graph_slots_yield_to_bank is set"
    );
    uma2.set_bank_marginal_values(Some(Value::NONE), Some(Value::NONE));

    // Competing unbacked commitment (3 GB RequestSlot claimed but not yet
    // allocated): both `unwired_uma_grow_room` and `bank_growth_room` deduct
    // the exact same 3 GB.
    let _competing = uma2
        .change(|keeping| uma2.claim(&keeping.claims(), Need::RequestSlot { bytes: 3 * GB }))
        .expect("competing unbacked claim fits");
    let u2_comp = uma2.estimate();
    let uma_grow_comp = u2_comp.unwired_uma_grow_room(prefill_reserve, 0).saturating_sub(10 * GB);
    assert_eq!(
        uma_grow_comp,
        uma_grow_base.saturating_sub(3 * GB),
        "unwired_uma_grow_room deducts competing unbacked commitment"
    );
    assert_eq!(
        u2_comp.bank_growth_room(0, false, prefill_reserve),
        uma_grow_comp,
        "bank_growth_room matches unwired_uma_grow_room under competing unbacked commitments"
    );
    assert_eq!(
        u2_comp.bank_growth_room(GB, false, prefill_reserve),
        uma_grow_comp + GB,
        "Prefix release adds 1 GB above competing-commitment-reduced room"
    );
    assert_eq!(
        u2_comp.bank_growth_room(2 * GB, true, prefill_reserve),
        uma_grow_comp,
        "GraphSlots release still yields 0 net gain under competing unbacked commitments"
    );

    // An instantaneous `PressureLevel::Critical` tick with abundant immediate
    // supply (and no standing `Boundary` cap) does NOT collapse unwired UMA
    // admissible capacity to 0; sustained host stalls are confirmed in the
    // resize guard while `Boundary` owns scarcity + `cap` + `admits_growth`.
    let t4 = t3 + Duration::from_secs(1);
    let crit_sample = seismic::HostSample {
        at: t4,
        counted: seismic::Counted { at: t4, lag: Duration::ZERO },
        pressure: Some(seismic::PressureLevel::Critical),
        ..steady_sample
    };
    uma2.read(
        uma2.sampled(t4),
        Reading::unified(&crit_sample, 64 * GB).with_cache_reserve(2 * GB),
    );
    let u2_crit = uma2.estimate();
    assert_eq!(
        u2_crit.unwired_uma_grow_room(prefill_reserve, 0).saturating_sub(10 * GB),
        uma_grow_comp,
        "instantaneous Critical tick with abundant supply does not zero unwired_uma_grow_room"
    );
    assert_eq!(
        u2_crit.bank_growth_room(0, false, prefill_reserve),
        uma_grow_comp,
        "instantaneous Critical tick with abundant supply preserves base bank_growth_room"
    );
    assert_eq!(
        u2_crit.bank_growth_room(GB, false, prefill_reserve),
        uma_grow_comp + GB,
        "instantaneous Critical tick with abundant supply preserves Prefix-victim bank_growth_room"
    );
    // Live swap-out (`newly_evicted`) reduces live unwired UMA immediate-supply
    // headroom byte-for-byte: here immediate-supply headroom is `24 - 2 - 1 - 3 = 18 GB`
    // (grant-clamped to 5 GB), so 15 GB of live swap-out pulls headroom down to 3 GB.
    let mut swapped_sample = crit_sample.clone();
    swapped_sample.evicted_anon = 15 * GB;
    assert_eq!(
        u2_crit.live_uma_bank_headroom(&swapped_sample, prefill_reserve, 0, 0),
        3 * GB,
        "live swap-out (newly_evicted) must deduct from live_uma_bank_headroom byte-for-byte"
    );
}

/// Regression for #793: `Estimate::bank_growth_room_after_release` and
/// `Estimate::hold_room_after_release` account for bound committed component
/// releases (such as a bound optional drafter) honestly under budget, cap, and
/// `!admits_growth()` laws without ever hallucinating growth room when the
/// store is over ceiling or growth is gated.
#[test]
fn bank_growth_room_after_release_accounts_for_committed_and_respects_growth_gate() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    let t0 = clock.next();
    ledger.read(ledger.sampled(t0), device(16 * GB, 16 * GB));
    let _base = commit(&ledger, 8 * GB);
    let _drafter = commit(&ledger, GB);
    let _bank = ledger.cached(CacheKind::Bank, 7 * GB).expect("bank fits");

    // Store is at 16/16 GB, `grows == true`.
    let t1 = clock.next();
    ledger.read(ledger.sampled(t1), device(16 * GB, 0));
    let est = ledger.estimate();
    assert!(est.admits_growth());
    // Cache-only `bank_growth_room(GB, ..)` cannot see the bound committed
    // drafter (0 non-bank cache), whereas `bank_growth_room_after_release(GB, 0, ..)`
    // accurately sees 1 GB of freed committed headroom.
    assert_eq!(est.bank_growth_room(GB, false, 0), 0);
    assert_eq!(est.bank_growth_room_after_release(GB, 0, false, 0), GB);

    // Over-ceiling deficit (2 GB above budget): releasing a 1 GB committed
    // drafter improves `hold_room_after_release` by 1 GB (relieving part of
    // the hold deficit) but still leaves `bank_growth_room_after_release == 0`.
    let t2 = clock.next();
    ledger.read(ledger.sampled(t2), device(14 * GB, 0));
    let over = ledger.estimate();
    assert_eq!(over.hold_room_with(0), 5 * GB);
    assert_eq!(over.hold_room_after_release(GB, 0), 6 * GB);
    assert_eq!(over.bank_growth_room_after_release(GB, 0, false, 0), 0);

    // Paging harm gates growth (`!admits_growth()`): even with ample budget,
    // `bank_growth_room_after_release` MUST return 0.
    let (_hs, host_ledger, _hp) = host();
    let mut hclock = Clock::new();
    let s0 = hclock.next();
    let base_sample = seismic::HostSample {
        at: s0,
        counted: seismic::Counted { at: s0, lag: Duration::ZERO },
        ..host_sample(32 * GB, 32 * GB)
    };
    host_ledger.read(host_ledger.sampled(s0), Reading::host(&base_sample));
    let _hbase = commit(&host_ledger, 8 * GB);
    let _hdrafter = commit(&host_ledger, GB);
    let _hbank = host_ledger.cached(CacheKind::Bank, 7 * GB).expect("bank fits");
    let s1 = hclock.next();
    let harm_sample = seismic::HostSample {
        at: s1,
        counted: seismic::Counted { at: s1, lag: Duration::ZERO },
        harm: Some(seismic::Harm { machine: 1, own: 1 }),
        ..host_sample(32 * GB, 16 * GB)
    };
    host_ledger.read(host_ledger.sampled(s1), Reading::host(&harm_sample));
    let gated = host_ledger.estimate();
    assert!(!gated.admits_growth(), "paging harm must gate growth");
    assert_eq!(
        gated.bank_growth_room_after_release(GB, 0, false, 0),
        0,
        "gated growth must return 0 even with committed drafter release"
    );
}

#[test]
fn prefix_yields_to_bank_only_when_bank_value_exceeds_prefix_value() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 40 * GB);
    let bank = ledger.cached(CacheKind::Bank, 20 * GB).expect("bank fits");
    let prefix = ledger.cached(CacheKind::Prefix, 4 * GB).expect("prefix fits");
    read(&ledger, &mut clock, 64 * GB, 0, None);

    // Hot prefix value > Bank value: prefix stays warm out of bank room.
    bank.value(Value::per_byte(0.80, NonZeroU64::new(20 * GB).unwrap()));
    prefix.value(Value::per_byte(4.00, NonZeroU64::new(4 * GB).unwrap()));
    let est = ledger.estimate();
    assert_eq!(est.import_room(), 20 * GB, "high-value Prefix stays warm out of bank room");
    assert!(
        ledger.change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 2 * GB)).is_err(),
        "Records backing does not evict higher-value Prefix"
    );

    // Actively streaming Bank value > cold Prefix value: Prefix yields to bank growth.
    bank.value(Value::per_byte(8.20, NonZeroU64::new(20 * GB).unwrap()));
    prefix.value(Value::per_byte(0.40, NonZeroU64::new(4 * GB).unwrap()));
    let est = ledger.estimate();
    assert_eq!(est.import_room(), 24 * GB, "lower-value Prefix counts toward bank room");
    let backing = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 2 * GB))
        .expect("Records backing reclaims lower-value Prefix");
    assert_eq!(prefix.bytes(), 2 * GB, "Prefix yielded 2 GB to Records backing");
    drop(backing);
}

/// Reproduces the `m4-pro-01` unified Metal slot ping-pong regression:
/// on Apple Silicon, `WiredFigures::wire_count` is read live from IOGPU
/// (`wired.at == sample.at`) while `host_statistics64` (`sample.counted.at`)
/// can lag up to 1 s behind. Growing wired memory and reading 25 ms later
/// (while `counted.at` still predates the growth) must reconcile `wire_count`
/// against the process's wired bytes at `wired.at` (`visible.wired`), not
/// `counted.wired`, so our own growth is never misattributed to `others_wired`
/// and `budget()` stays steady instead of dropping and evicting the grown slots.
#[test]
fn live_iogpu_wire_count_does_not_attribute_own_growth_to_others_while_counted_lags() {
    const LAG_1S: Duration = Duration::from_secs(1);
    const WORKING_SET: u64 = 36 * GB;
    let reserve = 0u64;
    const OTHERS_WIRED: u64 = 142 << 20;
    const GROWTH: u64 = 750 << 20;

    let (_scope, ledger, _pool) = host();
    let base = Instant::now();
    let t0 = base + Duration::from_secs(2);
    let counted_t0 = t0 - Duration::from_millis(500);

    let sample_at = |at: Instant, counted_at: Instant, own_wired: u64, free: u64| seismic::HostSample {
        at,
        counted: seismic::Counted { at: counted_at, lag: LAG_1S },
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count: own_wired + OTHERS_WIRED,
            at,
        }),
        ..host_sample(48 * GB, free)
    };

    // Baseline reading with 34 GiB wired and 7 GiB free.
    ledger.read(ledger.sampled(t0), Reading::unified(&sample_at(t0, counted_t0, 0, 41 * GB), WORKING_SET));
    let base_claim = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, 32 * GB)).expect("base fits");
    ledger.change(|_| base_claim.entry().take(&base_claim.entry().change(), 32 * GB, seismic::memory::Wiring::Wired)).expect("base wired");
    let t1 = t0 + Duration::from_secs(2);
    let counted_t1 = t1 - Duration::from_millis(200);
    let est1 = ledger.read(ledger.sampled(t1), Reading::unified(&sample_at(t1, counted_t1, 32 * GB, 9 * GB), WORKING_SET));
    assert_eq!(est1.budget(), WORKING_SET - OTHERS_WIRED - reserve);
    assert_eq!(est1.unwired_shortfall(), 0);

    // Grow wired bank by +750 MiB, then read 25 ms later while `counted.at` is
    // still `counted_t1` (before the growth), matching Apple Silicon's 1 s
    // `host_statistics64` cache window alongside live `iogpu_in_use_memory()`.
    let grow_claim = ledger.change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, GROWTH)).expect("growth fits");
    ledger.change(|_| grow_claim.entry().take(&grow_claim.entry().change(), GROWTH, seismic::memory::Wiring::Wired)).expect("growth wired");
    let t2 = t1 + Duration::from_millis(25);
    let est2 = ledger.read(ledger.sampled(t2), Reading::unified(&sample_at(t2, counted_t1, 32 * GB + GROWTH, 9 * GB - GROWTH), WORKING_SET));
    assert_eq!(
        est2.budget(),
        WORKING_SET - OTHERS_WIRED - reserve,
        "live IOGPU wire_count must not misattribute own wired growth as others_wired when counted.at lags"
    );
    assert_eq!(est2.unwired_shortfall(), 0);
}

/// On Apple Silicon Metal (`HostGrant::Wired`), `Read::grant` subtracts
/// `Ceiling::execution_reserve()` (`clamp(limit / 12, 512 MiB, 2 GiB)`) directly so
/// committed claims (`PromptScratch`, KV slabs) cannot eat the execution
/// reserve, while `bank_budget()` keeps an additional `block_unit` cushion
/// below `grant` for elastic banks, and host-RAM-tight readings waste zero
/// bytes.
#[test]
fn metal_wired_ceiling_reserves_command_buffer_headroom_for_elastic_bank() {
    const TOTAL_16G: u64 = 16 * GB;
    const WORKING_SET: u64 = 11_453_251_584; // 16 GB M1 recommendedMaxWorkingSetSize
    let reserve_16g = 0u64;
    const BLOCK_512M: u64 = 512 << 20;
    const COMMITTED: u64 = 6 * GB;

    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let mut clock = Clock::new();
    let sample_with = |at: Instant, own_wired: u64, free: u64| seismic::HostSample {
        at,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count: own_wired,
            at,
        }),
        ..host_sample(TOTAL_16G, free)
    };

    let t0 = clock.next();
    ledger.read(ledger.sampled(t0), Reading::unified(&sample_with(t0, 0, 14 * GB), WORKING_SET));
    let base = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, COMMITTED))
        .expect("committed fits");
    ledger
        .change(|_| base.entry().take(&base.entry().change(), COMMITTED, seismic::memory::Wiring::Wired))
        .expect("committed wired");

    // Two calm readings past `lag` establish `judged == true` so `target()` admits growth.
    let t1 = clock.next();
    ledger.read(ledger.sampled(t1), Reading::unified(&sample_with(t1, COMMITTED, 8 * GB), WORKING_SET));
    let t2 = clock.next();
    let est = ledger.read(ledger.sampled(t2), Reading::unified(&sample_with(t2, COMMITTED, 8 * GB), WORKING_SET));
    assert_eq!(est.budget(), WORKING_SET - reserve_16g, "committed budget preserves Metal execution reserve");
    assert_eq!(est.import_room(), WORKING_SET - reserve_16g - COMMITTED);
    assert_eq!(est.hold_room(), WORKING_SET - reserve_16g - COMMITTED);
    assert_eq!(est.target(), WORKING_SET - reserve_16g - COMMITTED);

    // Opening a pool with a 512 MiB block preserves an additional full block_unit
    // cushion below `budget()` for elastic bank targets.
    let _records = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BLOCK_512M).unwrap()).blocks;
    let t3 = clock.next();
    let est_pool = ledger.read(ledger.sampled(t3), Reading::unified(&sample_with(t3, COMMITTED, 8 * GB), WORKING_SET));
    assert_eq!(est_pool.budget(), WORKING_SET - reserve_16g);
    assert_eq!(est_pool.import_room(), WORKING_SET - reserve_16g - BLOCK_512M - COMMITTED);
    assert_eq!(est_pool.hold_room(), WORKING_SET - reserve_16g - BLOCK_512M - COMMITTED);
    assert_eq!(est_pool.target(), WORKING_SET - reserve_16g - BLOCK_512M - COMMITTED);

    // When host RAM supply has reconciled in-RAM `cold_reclaimable`, wired Metal
    // elastic banks include it under `Normal` pressure (preserving `reclaim_band +
    // unit` and `grant - block_unit`), while `pinned_budget()` still excludes
    // `cold_reclaimable` (#614).
    let t4 = clock.next();
    let tight_sample = seismic::HostSample {
        supply: seismic::Supply {
            free_beyond_target: (3 * GB) as i64,
            clean_cache: 0,
            cold_reclaimable: 4 * GB,
        },
        cold: seismic::ColdPages { machine: 8 * GB, own: None },
        ..sample_with(t4, COMMITTED, 3 * GB)
    };
    let est_tight = ledger.read(ledger.sampled(t4), Reading::unified(&tight_sample, WORKING_SET));
    assert_eq!(est_tight.budget(), WORKING_SET - reserve_16g);
    assert_eq!(est_tight.pinned_budget(), 9 * GB - BLOCK_512M);
    assert_eq!(est_tight.hold_room(), WORKING_SET - reserve_16g - BLOCK_512M - COMMITTED);
    // One calm reading at the same supply clears transient `guarantee` and
    // confirms `import_room()` / `grow_room()` match `hold_room()` while
    // `pinned_import_room()` remains bounded by immediate supply.
    let t5 = clock.next();
    let tight_calm = seismic::HostSample { at: t5, counted: seismic::Counted { at: t5, lag: Duration::ZERO }, ..tight_sample };
    let est_tight_calm = ledger.read_after(ledger.sampled(t5), Reading::unified(&tight_calm, WORKING_SET), true);
    assert_eq!(est_tight_calm.import_room(), WORKING_SET - reserve_16g - BLOCK_512M - COMMITTED);
    assert_eq!(est_tight_calm.grow_room(), WORKING_SET - reserve_16g - BLOCK_512M - COMMITTED);
    assert_eq!(est_tight_calm.pinned_import_room(), 9 * GB - BLOCK_512M - COMMITTED);

    // On a 32 GiB Metal 4 M2 Pro (`26,800,603,136` recommended working set) with
    // ~516 MB `others_wired`, execution_reserve (capped at 2 GiB) sits below `grant`
    // for all claims, and opening a records pool adds a dedicated block_unit
    // cushion on top for elastic banks.
    const TOTAL_32G: u64 = 32 * GB;
    const WORKING_SET_M2PRO: u64 = 26_800_603_136;
    const OTHERS_WIRED_M2PRO: u64 = 515_842_180;
    let reserve_m2pro = 0u64;
    const COMMITTED_M2PRO: u64 = 7 * GB;
    let scope32 = Ledgers::new();
    let ledger32 = scope32.ledger(seismic::StoreIdentity::HostRam, shape());
    let sample32 = |at: Instant, own_wired: u64, free: u64| seismic::HostSample {
        at,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count: own_wired + OTHERS_WIRED_M2PRO,
            at,
        }),
        ..host_sample(TOTAL_32G, free)
    };
    let s0 = clock.next();
    ledger32.read(ledger32.sampled(s0), Reading::unified(&sample32(s0, 0, 28 * GB), WORKING_SET_M2PRO));
    let base32 = ledger32
        .change(|keeping| ledger32.claim_at(&keeping.claims(), None, CommittedKind::Load, COMMITTED_M2PRO))
        .expect("committed fits");
    ledger32
        .change(|_| base32.entry().take(&base32.entry().change(), COMMITTED_M2PRO, seismic::memory::Wiring::Wired))
        .expect("committed wired");
    let _records32 = ledger32.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BLOCK_512M).unwrap()).blocks;
    let s1 = clock.next();
    ledger32.read(ledger32.sampled(s1), Reading::unified(&sample32(s1, COMMITTED_M2PRO, 21 * GB), WORKING_SET_M2PRO));
    let s2 = clock.next();
    let est32 = ledger32.read(ledger32.sampled(s2), Reading::unified(&sample32(s2, COMMITTED_M2PRO, 21 * GB), WORKING_SET_M2PRO));
    let wired_grant = WORKING_SET_M2PRO - OTHERS_WIRED_M2PRO - reserve_m2pro;
    assert_eq!(est32.budget(), wired_grant);
    assert_eq!(est32.target(), wired_grant - BLOCK_512M - COMMITTED_M2PRO);
    assert!(
        COMMITTED_M2PRO + est32.target() <= WORKING_SET_M2PRO - (OTHERS_WIRED_M2PRO + BLOCK_512M),
        "32 GiB Metal 4 target must leave others_wired + one records block below recommendedMaxWorkingSetSize"
    );
}

/// Live `MTLDevice.currentAllocatedSize` headroom (`left = working_set -
/// currentAllocatedSize`) is reconciled into `HostGrant::Wired` so uncharged
/// Metal allocations (pipelines, driver heaps, command rings) reduce `grant`,
/// `budget()`, and elastic bank targets byte-for-byte while preserving
/// `Ceiling::execution_reserve()` and any pool `block_unit` cushion.
#[test]
fn metal_working_set_left_reconciles_uncharged_metal_allocations() {
    const TOTAL_16G: u64 = 16 * GB;
    const WORKING_SET: u64 = 11_453_251_584;
    let reserve = 0u64;
    const COMMITTED: u64 = 8 * GB;
    const UNCHARGED_METAL: u64 = 400 << 20;

    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let mut clock = Clock::new();
    let sample_with = |at: Instant, own_wired: u64, free: u64| seismic::HostSample {
        at,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count: own_wired,
            at,
        }),
        ..host_sample(TOTAL_16G, free)
    };

    let t0 = clock.next();
    ledger.read(
        ledger.sampled(t0),
        Reading::unified_with_left(&sample_with(t0, 0, 14 * GB), WORKING_SET, Some(WORKING_SET)),
    );
    let base = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, COMMITTED))
        .expect("committed fits");
    ledger
        .change(|_| base.entry().take(&base.entry().change(), COMMITTED, seismic::memory::Wiring::Wired))
        .expect("committed wired");

    let metal_left = WORKING_SET - COMMITTED - UNCHARGED_METAL;
    let t1 = clock.next();
    ledger.read(
        ledger.sampled(t1),
        Reading::unified_with_left(&sample_with(t1, COMMITTED, 6 * GB), WORKING_SET, Some(metal_left)),
    );
    let t2 = clock.next();
    let est = ledger.read(
        ledger.sampled(t2),
        Reading::unified_with_left(&sample_with(t2, COMMITTED, 6 * GB), WORKING_SET, Some(metal_left)),
    );
    assert_eq!(
        est.budget(),
        WORKING_SET - UNCHARGED_METAL - reserve,
        "uncharged Metal allocations in currentAllocatedSize must reduce wired grant byte-for-byte while preserving execution reserve"
    );
    assert_eq!(
        est.target(),
        WORKING_SET - UNCHARGED_METAL - reserve - COMMITTED,
        "elastic bank target must stay below remaining Metal working set minus execution reserve"
    );
}

/// A transient `MTLDevice.currentAllocatedSize` lag (e.g. ~3 GiB of retired
/// prompt-group Metal buffers still counted in `currentAllocatedSize` briefly
/// after async detach/drop) must bound `wired_grant` only while the lag is live
/// and recover full `budget()` and `grow_room()` on the next settled reading
/// instead of latching monotonically for the rest of the process.
#[test]
fn metal_transient_async_drop_lag_does_not_permanently_pin_wired_grant() {
    const TOTAL_48G: u64 = 48 * GB;
    const WORKING_SET: u64 = 44 * GB;
    const COMMITTED: u64 = 38 * GB;
    const STEADY_OVERHEAD: u64 = 300 << 20;
    const TRANSIENT_DROP_LAG: u64 = 3 * GB;

    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let mut clock = Clock::new();
    let sample_with = |at: Instant, own_wired: u64, free: u64| seismic::HostSample {
        at,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count: own_wired,
            at,
        }),
        ..host_sample(TOTAL_48G, free)
    };

    let t0 = clock.next();
    ledger.read(
        ledger.sampled(t0),
        Reading::unified_with_left(&sample_with(t0, 0, 44 * GB), WORKING_SET, Some(WORKING_SET)),
    );
    let base = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, COMMITTED))
        .expect("committed fits");
    ledger
        .change(|_| base.entry().take(&base.entry().change(), COMMITTED, seismic::memory::Wiring::Wired))
        .expect("committed wired");

    // Transient spike: Metal still counts 3 GiB of just-dropped prompt buffers.
    let spiked_left = WORKING_SET - COMMITTED - TRANSIENT_DROP_LAG;
    let t1 = clock.next();
    let est_spiked = ledger.read(
        ledger.sampled(t1),
        Reading::unified_with_left(&sample_with(t1, COMMITTED, 6 * GB), WORKING_SET, Some(spiked_left)),
    );
    assert_eq!(est_spiked.budget(), WORKING_SET - TRANSIENT_DROP_LAG);

    // Next settled reading: Metal reclaimed the dropped buffers; only steady overhead remains.
    let settled_left = WORKING_SET - COMMITTED - STEADY_OVERHEAD;
    let t2 = clock.next();
    let est_recovered = ledger.read(
        ledger.sampled(t2),
        Reading::unified_with_left(&sample_with(t2, COMMITTED, 6 * GB), WORKING_SET, Some(settled_left)),
    );
    assert_eq!(
        est_recovered.budget(),
        WORKING_SET - STEADY_OVERHEAD,
        "wired_grant must recover full headroom once transient Metal drop lag clears"
    );
    assert_eq!(
        est_recovered.grow_room(),
        WORKING_SET - STEADY_OVERHEAD - COMMITTED,
        "elastic bank grow_room must recover after transient Metal drop lag clears"
    );
}

/// Reproduces F-050 on discrete CUDA/Vulkan GPUs (A10G 23 GiB / RTX 4090 /
/// RX 9070 XT 16 GiB): `Reading::with_cache_reserve` reserves
/// `discrete_fixed_elastic_headroom(capacity)` strictly from elastic bank cache
/// sizing (`import_room`, `hold_room`, `target`) so background VRAM bank growth
/// leaves enough free VRAM for external CUDA primary contexts and Vulkan
/// serving-time ReBAR `argument_chunk` / driver allocations, while leaving
/// `budget`, `room`, `free`, and `allocatable` untouched for resident model
/// admission.
#[test]
fn discrete_device_cache_reserve_bounds_elastic_bank_without_reducing_resident_admission() {
    use crate::memory::supply::{discrete_fixed_elastic_headroom, DiscreteCacheReservePolicy};

    const MIB: u64 = 1 << 20;
    const VRAM: u64 = 23 * GB; // A10G 23 GiB
    const RESERVE: u64 = 512 * MIB;
    const COMMITTED: u64 = 10 * GB;
    const EXTERNAL_CTX: u64 = 260 * MIB;

    assert_eq!(discrete_fixed_elastic_headroom(8 * GB), 256 * MIB);
    assert_eq!(discrete_fixed_elastic_headroom(12 * GB), 384 * MIB);
    assert_eq!(discrete_fixed_elastic_headroom(16 * GB), RESERVE);
    assert_eq!(discrete_fixed_elastic_headroom(VRAM), RESERVE);
    assert_eq!(discrete_fixed_elastic_headroom(32 * GB), RESERVE);
    // Monotonicity across VRAM tiers.
    let below_4g = 4 * GB - 1;
    let at_4g = 4 * GB;
    let above_4g = 4 * GB + 1;
    for &(lo, hi) in &[(below_4g, at_4g), (at_4g, above_4g), (8 * GB, 12 * GB), (12 * GB, 16 * GB)] {
        assert!(
            lo - discrete_fixed_elastic_headroom(lo) <= hi - discrete_fixed_elastic_headroom(hi),
            "usable elastic VRAM must be monotone across {lo} -> {hi}"
        );
    }

    // 16 GiB Linux discrete Vulkan grant (`2 GiB` committed, `1.3 GiB` external):
    // uses `DiscreteCacheReservePolicy::Fixed` (512 MiB headroom, #1006) without
    // double-subtracting `others` or reducing resident admission (`budget()`, `room()`).
    let (_vk_scope, vk_ledger, _vk_pool) = host();
    let mut vk_clock = Clock::new();
    let vk_t0 = vk_clock.next();
    let vk_cap = 16 * GB;
    let vk_committed = 2 * GB;
    let vk_reserve = discrete_fixed_elastic_headroom(vk_cap);
    vk_ledger.read(
        vk_ledger.sampled(vk_t0),
        Reading::device(vk_cap, vk_cap, NOW)
            .with_cache_reserve(vk_reserve)
            .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
    );
    let _vk_weights = commit(&vk_ledger, vk_committed);
    let vk_est = vk_ledger.estimate();
    assert_eq!(vk_est.budget(), vk_cap, "resident admission budget unaffected");
    assert_eq!(vk_est.room(), vk_cap - vk_committed, "resident admission room unaffected");
    let solo_ceiling = vk_cap - vk_reserve;
    assert_eq!(vk_est.import_room(), solo_ceiling - vk_committed);
    assert_eq!(vk_est.hold_room(), solo_ceiling - vk_committed);

    let vk_external = 1300 * MIB;
    let (_ext_scope, ext_ledger, _ext_pool) = host();
    let mut ext_clock = Clock::new();
    let ext_t0 = ext_clock.next();
    ext_ledger.read(
        ext_ledger.sampled(ext_t0),
        Reading::device(vk_cap, vk_cap - vk_external, NOW)
            .with_cache_reserve(vk_reserve)
            .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
    );
    let _ext_weights = commit(&ext_ledger, vk_committed);
    let vk_ext_est = ext_ledger.estimate();
    let ext_budget = vk_cap - vk_external;
    let ext_ceiling = ext_budget - vk_reserve;
    assert_eq!(vk_ext_est.budget(), ext_budget);
    assert_eq!(vk_ext_est.import_room(), ext_ceiling - vk_committed);
    assert_eq!(vk_ext_est.hold_room(), ext_ceiling - vk_committed);
    assert!(
        ext_ceiling >= 14 * GB,
        "16 GiB Linux discrete Vulkan with 1.3 GiB external keeps ~14.2 GiB safe occupancy, not ~11.7 GiB"
    );

    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    let t0 = clock.next();
    ledger.read(
        ledger.sampled(t0),
        Reading::device(VRAM, VRAM, NOW).with_cache_reserve(RESERVE),
    );
    let _committed = commit(&ledger, COMMITTED);

    let est = ledger.estimate();
    assert_eq!(est.cache_reserve(), RESERVE);
    // Resident admission paths (`budget`, `room`, `free`, `allocatable`) see
    // full VRAM without subtracting the elastic cache reserve.
    assert_eq!(est.budget(), VRAM);
    assert_eq!(est.room(), VRAM - COMMITTED);
    assert_eq!(est.free(), VRAM - COMMITTED);
    assert_eq!(est.allocatable(), VRAM - COMMITTED);
    // Elastic bank cache sizing (`import_room`, `hold_room`, `target`) leaves
    // `RESERVE` free so external `cuDevicePrimaryCtxRetain` succeeds.
    assert_eq!(est.import_room(), VRAM - COMMITTED - RESERVE);
    assert_eq!(est.hold_room(), VRAM - COMMITTED - RESERVE);
    assert_eq!(est.target(), VRAM - COMMITTED - RESERVE);

    // Fill elastic bank cache up to `target()` (leaving `RESERVE` free VRAM).
    let bank_bytes = VRAM - COMMITTED - RESERVE;
    let _bank = ledger.cached(CacheKind::Bank, bank_bytes).expect("bank fits");
    let t1 = clock.next();
    ledger.read(
        ledger.sampled(t1),
        Reading::device(VRAM, RESERVE, NOW).with_cache_reserve(RESERVE),
    );
    let steady = ledger.estimate();
    assert_eq!(steady.hold_room(), bank_bytes);
    assert_eq!(steady.target(), bank_bytes);

    // External CUDA process retains its primary context (`+260 MiB`): VRAM
    // stays non-zero (`512 - 260 = 252 MiB` free), and `hold_room` drops by
    // `260 MiB` so the bank shrinks smoothly to restore the reserve.
    let t2 = clock.next();
    ledger.read(
        ledger.sampled(t2),
        Reading::device(VRAM, RESERVE - EXTERNAL_CTX, NOW).with_cache_reserve(RESERVE),
    );
    let pressed = ledger.estimate();
    assert_eq!(pressed.hold_room(), bank_bytes - EXTERNAL_CTX);
    assert_eq!(pressed.budget(), VRAM - EXTERNAL_CTX);
}

/// Issue #431 regression 1: Linux discrete CUDA with 4.5 GiB held by an
/// external process on a 10.79 GiB / 12 GiB GPU must NOT bake `others` into
/// `cache_reserve` and double-subtract it from elastic bank sizing.
#[test]
fn issue_431_discrete_cuda_external_contention_does_not_double_subtract_others() {
    use crate::memory::supply::{discrete_fixed_elastic_headroom, DiscreteCacheReservePolicy};

    const MIB: u64 = 1 << 20;
    const CAPACITY: u64 = 10_790 * MIB; // ~10.79 GiB usable on 12 GiB RTX 3060
    const OTHERS: u64 = 4_608 * MIB;    // 4.5 GiB held by external CUDA process
    const COMMITTED: u64 = 2_048 * MIB; // 2 GiB resident weights/state
    let reserve = discrete_fixed_elastic_headroom(CAPACITY);

    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device(CAPACITY, CAPACITY - OTHERS, NOW)
            .with_cache_reserve(reserve)
            .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
    );
    let _committed = commit(&ledger, COMMITTED);
    let est = ledger.estimate();

    assert_eq!(est.others(), OTHERS);
    assert_eq!(est.budget(), CAPACITY - OTHERS);
    assert_eq!(est.cache_reserve(), reserve);
    // Elastic bank sizing subtracts `others` ONCE (via `budget`) plus the small
    // bounded elastic cushion `reserve` (~337 MiB), NOT `others` a second time!
    let expected_bank_budget = (CAPACITY - OTHERS) - reserve;
    assert_eq!(est.bank_budget(), expected_bank_budget);
    assert_eq!(est.import_room(), expected_bank_budget - COMMITTED);
    assert_eq!(est.hold_room(), expected_bank_budget - COMMITTED);
}

/// Issue #431 regression 2: when competing processes hold more than half of
/// VRAM (`others > capacity / 2`), double-subtraction previously collapsed
/// elastic bank room to zero (`budget - others == 0`); with pure capacity
/// headroom, elastic bank room stays `budget - headroom - committed`.
#[test]
fn issue_431_discrete_cuda_others_over_half_capacity_keeps_remaining_room() {
    use crate::memory::supply::{discrete_fixed_elastic_headroom, DiscreteCacheReservePolicy};

    const MIB: u64 = 1 << 20;
    const CAPACITY: u64 = 12 * GB;
    const OTHERS: u64 = 7 * GB; // > 50% of 12 GiB
    const COMMITTED: u64 = 1 * GB;
    let reserve = discrete_fixed_elastic_headroom(CAPACITY);
    assert_eq!(reserve, 384 * MIB);

    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device(CAPACITY, CAPACITY - OTHERS, NOW)
            .with_cache_reserve(reserve)
            .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
    );
    let _committed = commit(&ledger, COMMITTED);
    let est = ledger.estimate();

    assert_eq!(est.budget(), 5 * GB);
    assert_eq!(est.bank_budget(), 5 * GB - 384 * MIB);
    assert_eq!(est.import_room(), 4 * GB - 384 * MIB);
    assert_eq!(est.hold_room(), 4 * GB - 384 * MIB);
}

/// Issue #431 regression 3: when a competing CUDA process exits after device
/// open, `cache_reserve` stays bounded at `discrete_cuda_elastic_headroom`
/// (no frozen global tracker!) and elastic bank room immediately recovers to
/// full `capacity - headroom`.
#[test]
fn issue_431_discrete_cuda_recovers_full_vram_when_external_process_exits() {
    use crate::memory::supply::{discrete_fixed_elastic_headroom, DiscreteCacheReservePolicy};

    const MIB: u64 = 1 << 20;
    const CAPACITY: u64 = 12 * GB;
    const OTHERS: u64 = 4_608 * MIB;
    const COMMITTED: u64 = 2 * GB;
    let reserve = discrete_fixed_elastic_headroom(CAPACITY);

    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    // Initial reading while external process holds 4.5 GiB:
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device(CAPACITY, CAPACITY - OTHERS, NOW)
            .with_cache_reserve(reserve)
            .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
    );
    let _committed = commit(&ledger, COMMITTED);
    let contended = ledger.estimate();
    assert_eq!(contended.hold_room(), CAPACITY - OTHERS - reserve - COMMITTED);

    // External process exits, freeing its 4.5 GiB (device now reports CAPACITY - COMMITTED free):
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device(CAPACITY, CAPACITY - COMMITTED, NOW)
            .with_cache_reserve(reserve)
            .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
    );
    let recovered = ledger.estimate();
    assert_eq!(recovered.others(), 0);
    assert_eq!(recovered.budget(), CAPACITY);
    assert_eq!(recovered.bank_budget(), CAPACITY - reserve);
    assert_eq!(recovered.hold_room(), CAPACITY - reserve - COMMITTED);
    assert_eq!(recovered.import_room(), CAPACITY - reserve - COMMITTED);
}

/// Issue #431 regression 4 (F-050 idle cushion): on a solo discrete CUDA GPU
/// with zero competing usage, `discrete_cuda_elastic_headroom` preserves a
/// 256–512 MiB elastic cushion so a newly started external CUDA process can
/// initialize its primary context (~260 MiB) and trigger live bank shrink
/// without immediate OOM, while resident admission (`budget`/`room`) still
/// sees full `capacity`.
#[test]
fn issue_431_discrete_cuda_solo_preserves_f050_idle_cushion() {
    use crate::memory::supply::{discrete_fixed_elastic_headroom, DiscreteCacheReservePolicy};

    const MIB: u64 = 1 << 20;
    for &(cap, expected_cushion) in &[
        (8 * GB, 256 * MIB),
        (12 * GB, 384 * MIB),
        (16 * GB, 512 * MIB),
        (24 * GB, 512 * MIB),
        (32 * GB, 512 * MIB),
    ] {
        let reserve = discrete_fixed_elastic_headroom(cap);
        assert_eq!(reserve, expected_cushion);

        let (_scope, ledger, _pool) = host();
        let mut clock = Clock::new();
        ledger.read(
            ledger.sampled(clock.next()),
            Reading::device(cap, cap, NOW)
                .with_cache_reserve(reserve)
                .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
        );
        let est = ledger.estimate();
        assert_eq!(est.budget(), cap, "resident admission sees full capacity");
        assert_eq!(est.room(), cap, "resident room sees full capacity");
        assert_eq!(est.bank_budget(), cap - expected_cushion);
        assert_eq!(est.target(), cap - expected_cushion);
        assert!(
            cap - est.target() >= 256 * MIB,
            "idle cushion must accommodate an external CUDA primary context"
        );
    }
}

/// Executing a relief plan at `ReliefBoundary::InFlight` must NEVER invoke a
/// synchronous `Reclaim::Backed` reclaimer (which would self-deadlock the
/// owner thread waiting for active steps to go idle); instead it records a
/// logical yield in the ledger so `release_running` or the next idle boundary
/// releases the cache safely. At `ReliefBoundary::Idle`, the backed reclaimer
/// is invoked synchronously as usual.
#[test]
fn in_flight_relief_defers_backed_reclaimer_and_idle_reclaims_synchronously() {
    use seismic::memory::Wiring::Pageable;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    struct GuardedBankReclaimer {
        ledger: Ledger,
        pool: Arc<dyn seismic::memory::Entry>,
        piece: std::sync::Mutex<Option<Cached>>,
        in_flight: Arc<AtomicBool>,
        calls: Arc<AtomicUsize>,
    }

    impl CacheReclaimer for GuardedBankReclaimer {
        fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            assert!(
                !self.in_flight.load(Ordering::Acquire),
                "Reclaim::Backed must never be invoked at ReliefBoundary::InFlight"
            );
            self.calls.fetch_add(1, Ordering::AcqRel);
            let mut guard = self.piece.lock().unwrap();
            let Some(cached) = guard.as_mut() else {
                return Ok(ReclaimOutcome::AtFloor);
            };
            let cut = cached.bytes().min(need);
            if cut == 0 {
                return Ok(ReclaimOutcome::AtFloor);
            }
            let split = cached.split(cut, CacheKind::Bank);
            self.ledger.change(|_| {
                drop(split);
                self.pool.freed(&self.pool.change(), cut, Pageable);
            });
            Ok(ReclaimOutcome::Reclaimed(cut))
        }
    }

    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 16 * GB, 16 * GB, None);
    let bank_claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 4 * GB))
        .expect("bank backing fits");
    ledger
        .change(|_| pools.records.take(&pools.records.change(), 4 * GB, Pageable))
        .expect("records pool allocates");

    let in_flight = Arc::new(AtomicBool::new(true));
    let calls = Arc::new(AtomicUsize::new(0));
    let reclaimer = Arc::new(GuardedBankReclaimer {
        ledger: ledger.clone(),
        pool: pools.records.clone(),
        piece: std::sync::Mutex::new(None),
        in_flight: in_flight.clone(),
        calls: calls.clone(),
    });
    let weak = Arc::downgrade(&reclaimer) as std::sync::Weak<dyn CacheReclaimer>;
    let bank_cache = ledger.change(|_| bank_claim.into_backed_cache(CacheKind::Bank, Reclaim::Backed(weak)));
    *reclaimer.piece.lock().unwrap() = Some(bank_cache);

    // 1. In-flight relief: records logical yield without invoking the backed reclaimer.
    let plan_in_flight = ledger
        .plan_relief(2 * GB, Relief::CacheOnly, Frees::Room)
        .expect("bank cache covers 2 GB in-flight");
    let owed = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan_in_flight, ReliefBoundary::InFlight));
    assert_eq!(calls.load(Ordering::Acquire), 0, "in-flight relief must not invoke backed reclaimer");
    assert_eq!(owed.yielded, 2 * GB);
    assert_eq!(owed.reclaimed, 0);
    assert!(owed.exhausted.is_empty());
    let after_in_flight = ledger.estimate();
    assert_eq!(after_in_flight.cache_of(CacheKind::Bank), 2 * GB);
    assert_eq!(after_in_flight.releasing(), 2 * GB);

    // 2. Once the flight ends (Idle boundary), relief invokes the backed reclaimer cleanly
    //    and returning the previously yielded pool blocks clears releasing back to 0.
    in_flight.store(false, Ordering::Release);
    let plan_idle = ledger
        .plan_relief(1 * GB, Relief::CacheOnly, Frees::Room)
        .expect("remaining bank cache covers 1 GB at idle");
    let owed_idle = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan_idle, ReliefBoundary::Idle));
    assert_eq!(calls.load(Ordering::Acquire), 1, "idle relief invokes backed reclaimer synchronously");
    assert_eq!(owed_idle.reclaimed, 1 * GB);
    assert_eq!(owed_idle.yielded, 1 * GB);
    assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 1 * GB);

    // Return the 2 GB that yielded logically while in-flight, plus the final 1 GB on drop.
    ledger.change(|_| {
        pools.records.freed(&pools.records.change(), 2 * GB, Pageable);
        let remaining = reclaimer.piece.lock().unwrap().take();
        drop(remaining);
        pools.records.freed(&pools.records.change(), 1 * GB, Pageable);
    });
    assert_eq!(ledger.estimate().releasing(), 0);
    assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 0);
}

/// Regression test for A-3 (Metal OOM + 52-growth resize thrash):
/// 1. Committed `Scratch` claims reclaim elastic bank slots instead of
///    consuming Metal's `Ceiling::execution_reserve()`, and a claim exceeding
///    `budget()` is refused before touching the reserve.
/// 2. `bank_budget()` keeps a dedicated `block_unit` cushion below `budget()`
///    so minor KV/scratch growth fits without reclaiming elastic bank slots.
/// 3. Single-sample `wired_rise` jitter in `others_wired` lowers `hold_room()`
///    by the actual wired delta (1x, never 2x), while holding back growth in
///    `import_room()` / `target()` by an extra `wired_rise`.
#[test]
fn metal_execution_reserve_bank_cushion_and_wired_jitter_stability() {
    const TOTAL_32G: u64 = 32 * GB;
    const WORKING_SET: u64 = 26_800_603_136; // M2 Pro 32 GB
    let reserve = 0u64;
    const BLOCK_UNIT: u64 = 256 << 20; // 256 MiB records pool block
    const COMMITTED: u64 = 10 * GB;
    const OTHERS_WIRED: u64 = 512 << 20;

    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let mut clock = Clock::new();
    let sample_with = |at: Instant, own_wired: u64, others_wired: u64, free: u64| seismic::HostSample {
        at,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count: own_wired + others_wired,
            at,
        }),
        ..host_sample(TOTAL_32G, free)
    };

    let t0 = clock.next();
    ledger.read(ledger.sampled(t0), Reading::unified(&sample_with(t0, 0, OTHERS_WIRED, 28 * GB), WORKING_SET));
    let base = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, COMMITTED))
        .expect("base committed fits");
    ledger
        .change(|_| base.entry().take(&base.entry().change(), COMMITTED, seismic::memory::Wiring::Wired))
        .expect("base wired");
    let _records = ledger.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BLOCK_UNIT).unwrap()).blocks;

    // Settle two calm readings so growth is judged.
    let t1 = clock.next();
    ledger.read(ledger.sampled(t1), Reading::unified(&sample_with(t1, COMMITTED, OTHERS_WIRED, 18 * GB), WORKING_SET));
    let t2 = clock.next();
    let est = ledger.read(ledger.sampled(t2), Reading::unified(&sample_with(t2, COMMITTED, OTHERS_WIRED, 18 * GB), WORKING_SET));

    let expected_grant = WORKING_SET - OTHERS_WIRED - reserve;
    assert_eq!(est.budget(), expected_grant, "grant excludes execution_reserve");
    assert_eq!(
        est.hold_room(),
        expected_grant - BLOCK_UNIT - COMMITTED,
        "bank_budget keeps a full block_unit cushion below budget()"
    );
    assert_eq!(est.import_room(), est.hold_room());
    assert_eq!(est.target(), est.hold_room());

    // Fill elastic bank right up to `target()`, leaving `BLOCK_UNIT` free below `budget()`.
    let bank_bytes = est.target();
    let bank = ledger.cache(CacheKind::Bank, bank_bytes, Reclaim::Unbacked).expect("bank fits target");
    assert_eq!(ledger.estimate().free(), BLOCK_UNIT, "block_unit cushion remains free below budget()");

    // (3) Minor scratch/KV claim (128 MiB < BLOCK_UNIT) fits inside the cushion
    // without touching the elastic bank at all.
    let minor = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, 128 << 20))
        .expect("minor scratch fits inside block_unit cushion");
    assert_eq!(bank.bytes(), bank_bytes, "minor scratch within block_unit cushion must not reclaim bank slots");
    ledger.change(|_| drop(minor));

    // (1) Larger PromptScratch claim (512 MiB > BLOCK_UNIT) reclaims bank slots
    // instead of eating into Metal's execution_reserve, and a claim that would
    // exceed `budget()` (into execution_reserve) is refused.
    let scratch_bytes = 512 << 20;
    let prompt_scratch = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, scratch_bytes))
        .expect("PromptScratch reclaims bank slots within budget()");
    assert_eq!(
        bank_bytes - bank.bytes(),
        scratch_bytes - BLOCK_UNIT,
        "PromptScratch beyond block_unit cushion must reclaim elastic bank slots"
    );
    let over_budget = ledger.estimate().room() + 1;
    assert!(
        ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Scratch, over_budget))
            .is_err(),
        "committed claim cannot eat into Metal's execution_reserve"
    );
    ledger.change(|_| drop(prompt_scratch));
    ledger.change(|_| drop(bank));

    // (2) Single-sample `others_wired` jitter (+128 MiB): `budget()` and `hold_room()`
    // drop by 1x jitter (128 MiB), NOT 2x (256 MiB), while `import_room()` / `target()`
    // drop by 2x jitter (128 MiB grant + 128 MiB wired_rise) to pause bank growth.
    let jitter: u64 = 128 << 20;
    let t3 = clock.next();
    let settled_before = ledger.read(
        ledger.sampled(t3),
        Reading::unified(&sample_with(t3, COMMITTED, OTHERS_WIRED, 18 * GB), WORKING_SET),
    );
    let t4 = clock.next();
    let jittered = ledger.read(
        ledger.sampled(t4),
        Reading::unified(&sample_with(t4, COMMITTED, OTHERS_WIRED + jitter, 18 * GB), WORKING_SET),
    );
    assert_eq!(
        settled_before.budget() - jittered.budget(),
        jitter,
        "budget drops by 1x wired jitter, not 2x"
    );
    assert_eq!(
        settled_before.hold_room() - jittered.hold_room(),
        jitter,
        "hold_room drops by 1x wired jitter (no double-dip shrink thrash)"
    );
    assert_eq!(
        settled_before.import_room() - jittered.import_room(),
        2 * jitter,
        "import_room applies wired_rise on top of grant drop to hold back growth"
    );
    assert_eq!(jittered.target(), jittered.import_room());
}

/// Regression test: `Ledger::reclaim_backed` at `ReliefBoundary::InFlight`
/// must NEVER invoke a `Reclaim::Backed` reclaimer (which could self-deadlock
/// on `wait_traffic_quiet()` while a flight is active on the owner thread).
#[test]
fn reclaim_backed_at_in_flight_boundary_never_invokes_reclaimer() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct PanicIfCalled(Arc<AtomicUsize>);
    impl CacheReclaimer for PanicIfCalled {
        fn reclaim(&self, _need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            self.0.fetch_add(1, Ordering::AcqRel);
            panic!("Reclaim::Backed must never be invoked at ReliefBoundary::InFlight");
        }
    }

    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 10 * GB, 10 * GB, None);
    let bank_claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 4 * GB))
        .expect("bank backing fits");
    ledger
        .change(|_| pools.records.take(&pools.records.change(), 4 * GB, Pageable))
        .expect("records pool allocates");

    let calls = Arc::new(AtomicUsize::new(0));
    let reclaimer = Arc::new(PanicIfCalled(calls.clone()));
    let weak = Arc::downgrade(&reclaimer) as std::sync::Weak<dyn CacheReclaimer>;
    let bank_cache = ledger.change(|_| bank_claim.into_backed_cache(CacheKind::Bank, Reclaim::Backed(weak)));

    assert_eq!(
        ledger.reclaim(2 * GB, ReliefBoundary::InFlight),
        0,
        "InFlight boundary must return 0 without invoking backed reclaimers"
    );
    assert_eq!(calls.load(Ordering::Acquire), 0);

    ledger.change(|_| {
        drop(bank_cache);
        pools.records.freed(&pools.records.change(), 4 * GB, Pageable);
    });
}

/// Regression test (monotonic progress in `reclaim_until`): a misbehaving or
/// stalled `CacheReclaimer` that reports `Ok(freed > 0)` without actually
/// reducing the ledger's deficit must be marked exhausted after 1 call rather
/// than spinning `reclaim_until` unboundedly.
#[test]
fn reclaim_until_terminates_in_bounded_steps_when_reclaimer_makes_no_progress() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct StalledReclaimer(Arc<AtomicUsize>);
    impl CacheReclaimer for StalledReclaimer {
        fn reclaim(&self, _need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            let n = self.0.fetch_add(1, Ordering::AcqRel) + 1;
            assert!(n <= 2, "reclaim_until exceeded bounded step budget ({n} calls)");
            // Pretend 1 byte was freed without updating ledger holdings or pool.
            Ok(ReclaimOutcome::Reclaimed(1))
        }
    }

    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 4 * GB, 4 * GB, None);
    let bank_claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 3 * GB))
        .expect("bank backing fits");
    ledger
        .change(|_| pools.records.take(&pools.records.change(), 3 * GB, Pageable))
        .expect("records pool allocates");

    let calls = Arc::new(AtomicUsize::new(0));
    let reclaimer = Arc::new(StalledReclaimer(calls.clone()));
    let weak = Arc::downgrade(&reclaimer) as std::sync::Weak<dyn CacheReclaimer>;
    let bank_cache = ledger.change(|_| bank_claim.into_backed_cache(CacheKind::Bank, Reclaim::Backed(weak)));

    // Request 2 GB (exceeds remaining 1 GB free): reclaimer reports `Ok(1)`
    // without freeing ledger/pool bytes, so `need` does not decrease and
    // `reclaim_until` MUST mark it exhausted on the next iteration and fail
    // fast with `Err(Short)`.
    let result = ledger.change(|keeping| ledger.claim(&keeping.claims(), Need::RequestSlot { bytes: 2 * GB }));
    assert!(result.is_err(), "stalled reclaimer must fail with Short rather than looping");
    assert_eq!(
        calls.load(Ordering::Acquire),
        1,
        "stalled reclaimer must be invoked at most once before monotonic-progress exhaustion"
    );

    ledger.change(|_| {
        drop(bank_cache);
        pools.records.freed(&pools.records.change(), 3 * GB, Pageable);
    });
}

/// Regression test (GitHub #269, Host-tier gain-2 resize oscillator):
/// CUDA-pinned/registered host blocks charged as `Wiring::Wired` are excluded
/// from `pageable = visible.allocated - visible.wired`, so `nonresident` stays
/// zero and `budget = in_use + supply` remains invariant across Host-tier
/// grow/shrink steps — even if an OS sample reports non-zero `own_reclaimed`,
/// and when Windows reports `own_reclaimed: None`.
#[test]
fn wired_host_blocks_keep_budget_invariant_under_grow_and_shrink() {
    use seismic::memory::Wiring::Wired;

    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    let total = 32 * GB;
    let others = 12 * GB;
    let initial_available = total - others; // 20 GB

    let read_host = |available: u64, own_reclaimed: Option<seismic::OwnReclaimed>, clock: &mut Clock| {
        let mut sample = host_sample(total, available);
        sample.own_reclaimed = own_reclaimed;
        sample.harm = None;
        ledger.read(ledger.sampled(clock.next()), Reading::host(&sample))
    };

    // Baseline reading with 0 allocated: budget = 20 GB.
    let e0 = read_host(initial_available, None, &mut clock);
    assert_eq!(e0.budget(), 20 * GB);
    assert_eq!(e0.nonresident(), 0);

    // Grow Host tier by 8 GB of CUDA-pinned (`Wiring::Wired`) memory; OS
    // supply drops by 8 GB (20 GB -> 12 GB).
    let bank_claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 8 * GB))
        .expect("8 GB host bank fits");
    ledger
        .change(|_| pools.records.take(&pools.records.change(), 8 * GB, Wired))
        .expect("8 GB wired host block allocates");

    // Even if an OS reports 14 GB of `own_reclaimed` (e.g. WDDM VRAM commit),
    // `Wired` blocks have `pageable = 0`, so `nonresident == 0` and `budget`
    // stays exactly 20 GB (never collapses to 12 GB).
    let fake_wddm_reclaimed = Some(seismic::OwnReclaimed {
        bytes: 14 * GB,
        stored: 0,
        exact: false,
    });
    let e_grow_with_reclaimed = read_host(initial_available - 8 * GB, fake_wddm_reclaimed, &mut clock);
    assert_eq!(e_grow_with_reclaimed.nonresident(), 0);
    assert_eq!(e_grow_with_reclaimed.budget(), 20 * GB);
    assert_eq!(e_grow_with_reclaimed.others(), others);

    // With Windows' `own_reclaimed: None`, `budget` stays invariant at 20 GB.
    let e_grow_windows = read_host(initial_available - 8 * GB, None, &mut clock);
    assert_eq!(e_grow_windows.nonresident(), 0);
    assert_eq!(e_grow_windows.budget(), 20 * GB);
    assert_eq!(e_grow_windows.others(), others);

    // Shrink Host tier by 4 GB (8 GB -> 4 GB); OS supply rises by 4 GB (12 GB -> 16 GB).
    ledger.change(|_| {
        drop(bank_claim);
        pools.records.freed(&pools.records.change(), 4 * GB, Wired);
    });
    let e_shrink = read_host(initial_available - 4 * GB, None, &mut clock);
    assert_eq!(e_shrink.nonresident(), 0);
    assert_eq!(e_shrink.budget(), 20 * GB);
    assert_eq!(e_shrink.others(), others);

    // Release remaining 4 GB; OS supply returns to 20 GB and budget stays 20 GB.
    ledger.change(|_| {
        pools.records.freed(&pools.records.change(), 4 * GB, Wired);
    });
    let e_empty = read_host(initial_available, None, &mut clock);
    assert_eq!(e_empty.nonresident(), 0);
    assert_eq!(e_empty.budget(), 20 * GB);
    assert_eq!(e_empty.others(), others);
}

#[test]
fn pool_shortfall_accounts_for_whole_pool_block_growth() {
    const MB: u64 = 1 << 20;
    let mut clock = Clock::new();
    let block = 40 * MB;
    let granule = 2 * MB;
    let scope = Ledgers::new();
    let ledger = scope.ledger(
        seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([1; 16])),
        shape(),
    );
    let state_pool = ledger
        .pool_block(PoolClass::HistoryState, NonZeroU64::new(block).unwrap())
        .blocks;
    ledger.read(ledger.sampled(clock.next()), device(24 * GB, 24 * GB));

    // Hold 122 MiB in `RequestSlot` (3 whole 40 MiB blocks + 2 MiB) and
    // allocate 3 whole 40 MiB blocks (120 MiB) into the state pool.
    let _slot = slot(&ledger, 3 * block + granule);
    ledger
        .change(|_| state_pool.take(&state_pool.change(), 3 * block, Pageable))
        .expect("three 40 MiB blocks fit");

    // Zero bytes requires zero shortfall.
    assert_eq!(ledger.pool_shortfall(PoolClass::HistoryState, 0), 0);

    // Growing by 1 granule (2 MiB) may allocate a full 40 MiB block on the
    // pool entry, taking allocated from 120 MiB to 160 MiB against 122 MiB
    // held: shortfall must be 38 MiB (not 0), so `StateSlabs::reserve` invokes
    // `Ledger::backing` and reclaims cache before `Pool::allocate` hits
    // `entry_take(40 MiB)`.
    assert_eq!(ledger.pool_shortfall(PoolClass::HistoryState, granule), block - granule);

    // Once the remaining 38 MiB is held (160 MiB = 4 whole blocks), growing by
    // 1 granule has zero shortfall.
    let _extra = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::HistoryState, block - granule))
        .expect("38 MiB backing fits");
    assert_eq!(ledger.pool_shortfall(PoolClass::HistoryState, granule), 0);
}

#[test]
fn reserve_pool_backing_reclaims_bank_when_shortfall_is_zero_or_partial() {
    use std::sync::{Arc, Mutex};
    const MIB: u64 = 1 << 20;
    const BLOCK: u64 = 40 * MIB; // 41,943,040 B (exact RTX 3090 state pool block)
    const BUDGET: u64 = 1000 * MIB;
    const BANK_SLOT: u64 = 400 * MIB;
    const LEFTOVER: u64 = 3_997_696; // exact 61efad available remainder

    struct TestBankReclaimer {
        ledger: Ledger,
        records_pool: Arc<dyn seismic::memory::Entry>,
        bank: Mutex<Option<Cached>>,
        reclaimed: Mutex<u64>,
    }
    impl super::CacheReclaimer for TestBankReclaimer {
        fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, super::ReclaimError> {
            let mut guard = self.bank.lock().unwrap();
            let Some(bank) = guard.take() else {
                return Ok(ReclaimOutcome::AtFloor);
            };
            let freed = bank.bytes();
            self.ledger.change(|_| {
                drop(bank);
                self.records_pool
                    .freed(&self.records_pool.change(), freed, Pageable);
            });
            *self.reclaimed.lock().unwrap() += freed;
            assert!(freed >= need);
            Ok(ReclaimOutcome::Reclaimed(freed))
        }
    }

    // Case 1: `pool_shortfall == 0` (RequestSlot already covers the 40 MiB
    // block) while `allocatable == 3,997,696 < 40 MiB` (e.g. after budget
    // tightened or releasing/driver bytes consumed allocatable room).
    // `reserve_pool_backing` must synchronously reclaim `CacheKind::Bank` so
    // `state_pool.take(40 MiB)` succeeds instead of refusing with 41943040 / 3997696.
    {
        let mut clock = Clock::new();
        let scope = Ledgers::new();
        let ledger = scope.ledger(
            seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([2; 16])),
            shape(),
        );
        let state_pool = ledger
            .pool_block(PoolClass::HistoryState, NonZeroU64::new(BLOCK).unwrap())
            .blocks;
        let records_pool = ledger
            .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BANK_SLOT).unwrap())
            .blocks;
        ledger.read(ledger.sampled(clock.next()), device(BUDGET, BUDGET));

        // Hold 160 MiB in `RequestSlot` (4 blocks) and physically allocate 3 blocks (120 MiB).
        let _slot = slot(&ledger, 4 * BLOCK);
        ledger
            .change(|_| state_pool.take(&state_pool.change(), 3 * BLOCK, Pageable))
            .expect("3 initial blocks fit");

        // Hold 400 MiB of `CacheKind::Bank` with a live `Reclaim::Backed` reclaimer.
        let bank_holder = Arc::new(TestBankReclaimer {
            ledger: ledger.clone(),
            records_pool: records_pool.clone(),
            bank: Mutex::new(None),
            reclaimed: Mutex::new(0),
        });
        let bank_cache = ledger
            .cache(
                CacheKind::Bank,
                BANK_SLOT,
                super::Reclaim::Backed(Arc::downgrade(&bank_holder) as _),
            )
            .expect("bank fits");
        ledger
            .change(|_| records_pool.take(&records_pool.change(), BANK_SLOT, Pageable))
            .expect("bank block allocates");
        *bank_holder.bank.lock().unwrap() = Some(bank_cache);

        // Fill remaining free room with resident weights, then simulate driver
        // overhead tightening the reading so `allocatable == LEFTOVER` while
        // `RequestSlot` still covers the 4th block (`pool_shortfall == 0`).
        let other = BUDGET - (4 * BLOCK) - BANK_SLOT;
        let _weights = commit(&ledger, other);
        assert_eq!(ledger.estimate().free(), 0);
        assert_eq!(ledger.estimate().allocatable(), BLOCK);
        use seismic::memory::Store as _;
        let allocated_now = ledger.allocated();
        let tightened_budget = allocated_now + LEFTOVER;
        ledger.read(
            ledger.sampled(clock.next()),
            device(BUDGET, tightened_budget - allocated_now),
        );
        assert_eq!(ledger.estimate().allocatable(), LEFTOVER);
        assert_eq!(ledger.pool_shortfall(PoolClass::HistoryState, BLOCK), 0);

        let backing = ledger
            .change(|keeping| ledger.reserve_pool_backing(&keeping.claims(), PoolClass::HistoryState, BLOCK))
            .expect("reserve_pool_backing must reclaim bank when allocatable < BLOCK");
        assert!(backing.is_none(), "no extra Backing claim needed when RequestSlot covers BLOCK");
        assert_eq!(*bank_holder.reclaimed.lock().unwrap(), BANK_SLOT);
        ledger
            .change(|_| state_pool.take(&state_pool.change(), BLOCK, Pageable))
            .expect("40 MiB state block now allocates cleanly");
    }

    // Case 2: Multi-block growth (`alloc_bytes = 80 MiB` = 2 blocks) where
    // `RequestSlot` covers 40 MiB (`shortfall = 40 MiB`) and `allocatable =
    // 40 MiB + LEFTOVER`: `reserve_pool_backing` must reclaim bank so BOTH
    // 40 MiB blocks allocate cleanly.
    {
        let mut clock = Clock::new();
        let scope = Ledgers::new();
        let ledger = scope.ledger(
            seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([3; 16])),
            shape(),
        );
        let state_pool = ledger
            .pool_block(PoolClass::HistoryState, NonZeroU64::new(BLOCK).unwrap())
            .blocks;
        let records_pool = ledger
            .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BANK_SLOT).unwrap())
            .blocks;
        ledger.read(ledger.sampled(clock.next()), device(BUDGET, BUDGET));

        let _slot = slot(&ledger, 4 * BLOCK);
        ledger
            .change(|_| state_pool.take(&state_pool.change(), 3 * BLOCK, Pageable))
            .expect("3 initial blocks fit");

        let bank_holder = Arc::new(TestBankReclaimer {
            ledger: ledger.clone(),
            records_pool: records_pool.clone(),
            bank: Mutex::new(None),
            reclaimed: Mutex::new(0),
        });
        let bank_cache = ledger
            .cache(
                CacheKind::Bank,
                BANK_SLOT,
                super::Reclaim::Backed(Arc::downgrade(&bank_holder) as _),
            )
            .expect("bank fits");
        ledger
            .change(|_| records_pool.take(&records_pool.change(), BANK_SLOT, Pageable))
            .expect("bank block allocates");
        *bank_holder.bank.lock().unwrap() = Some(bank_cache);

        // Leave `free == LEFTOVER` and `allocatable == BLOCK + LEFTOVER`
        // (enough for Block 1, short for Block 2).
        let other = BUDGET - (4 * BLOCK) - BANK_SLOT - LEFTOVER;
        let _weights = commit(&ledger, other);
        assert_eq!(ledger.estimate().allocatable(), BLOCK + LEFTOVER);
        assert_eq!(ledger.pool_shortfall(PoolClass::HistoryState, 2 * BLOCK), BLOCK);

        let backing = ledger
            .change(|keeping| ledger.reserve_pool_backing(&keeping.claims(), PoolClass::HistoryState, 2 * BLOCK))
            .expect("reserve_pool_backing must reclaim bank for full 2-block alloc_bytes");
        assert_eq!(backing.as_ref().map(Claim::bytes), Some(BLOCK));
        assert_eq!(*bank_holder.reclaimed.lock().unwrap(), BANK_SLOT);
        ledger
            .change(|_| {
                state_pool.take(&state_pool.change(), BLOCK, Pageable)?;
                state_pool.take(&state_pool.change(), BLOCK, Pageable)
            })
            .expect("both 40 MiB state blocks allocate cleanly");
    }
}

/// A hybrid state store registers distinct `PoolClass::HistoryState` (128 KiB
/// block) and `PoolClass::RecurrentState` (64 MiB block) ledger pools. Growing
/// KV history by 128 KiB with only 4 MiB free reserves the 128 KiB history
/// block without rounding up to 64 MiB or refusing / evicting bank cache.
#[test]
fn hybrid_kv_history_growth_reserves_history_block_with_small_free_room() {
    const KIB: u64 = 1 << 10;
    const MIB: u64 = 1 << 20;
    const HISTORY_BLOCK: u64 = 128 * KIB;
    const RECURRENT_BLOCK: u64 = 64 * MIB;
    const BANK_CACHE: u64 = 200 * MIB;
    const FREE_ROOM: u64 = 4 * MIB;
    const BUDGET: u64 = 512 * MIB;

    let mut clock = Clock::new();
    let scope = Ledgers::new();
    let hybrid_shape = LoadShape {
        stores: vec![StoreShape {
            domains: vec![],
            context: 1024,
            max_advance: 64,
            granule: HISTORY_BLOCK,
            recurrent_bank_granule: RECURRENT_BLOCK,
            recurrent_banks_per_slab: 1,
            separate_recurrent_pool: true,
            startup_recurrent_slot_bytes: RECURRENT_BLOCK,
        }],
    };
    let ledger = scope.ledger(
        seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([4; 16])),
        Arc::new(hybrid_shape),
    );
    let history_pool = ledger
        .pool_block(PoolClass::HistoryState, NonZeroU64::new(HISTORY_BLOCK).unwrap())
        .blocks;
    let recurrent_pool = ledger
        .pool_block(PoolClass::RecurrentState, NonZeroU64::new(RECURRENT_BLOCK).unwrap())
        .blocks;
    let records_pool = ledger
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BANK_CACHE).unwrap())
        .blocks;
    ledger.read(ledger.sampled(clock.next()), device(BUDGET, BUDGET));

    // Initial physical state allocation: one 64 MiB recurrent block + one 128 KiB history block,
    // covered by RequestSlot, plus 200 MiB backed bank cache (leaving exactly 4 MiB free AND
    // 4 MiB physically allocatable) which must NOT be evicted.
    let initial_state = RECURRENT_BLOCK + HISTORY_BLOCK;
    let _slot = slot(&ledger, initial_state);
    assert_eq!(_slot.recurrent_bytes(), RECURRENT_BLOCK);
    assert_eq!(_slot.history_bytes(), HISTORY_BLOCK);
    ledger
        .change(|_| {
            history_pool.take(&history_pool.change(), HISTORY_BLOCK, Pageable)?;
            recurrent_pool.take(&recurrent_pool.change(), RECURRENT_BLOCK, Pageable)
        })
        .expect("initial hybrid state fits");
    let bank = ledger
        .cache(CacheKind::Bank, BANK_CACHE, super::Reclaim::Unbacked)
        .expect("bank fits");
    ledger
        .change(|_| records_pool.take(&records_pool.change(), BANK_CACHE, Pageable))
        .expect("bank block allocates");
    let weights = BUDGET - initial_state - BANK_CACHE - FREE_ROOM;
    let _weights = commit(&ledger, weights);
    assert_eq!(ledger.estimate().free(), FREE_ROOM);
    assert_eq!(ledger.estimate().allocatable(), FREE_ROOM);

    let backing = ledger
        .change(|keeping| {
            ledger.reserve_pool_backing(&keeping.claims(), PoolClass::HistoryState, HISTORY_BLOCK)
        })
        .expect("128 KiB history growth fits within 4 MiB free without rounding to 64 MiB")
        .expect("shortfall is 128 KiB");
    assert_eq!(backing.bytes(), HISTORY_BLOCK);
    assert_eq!(bank.bytes(), BANK_CACHE, "bank cache must not be evicted for 128 KiB growth");
    ledger
        .change(|_| history_pool.take(&history_pool.change(), HISTORY_BLOCK, Pageable))
        .expect("128 KiB history block allocates physically");
}

/// Regression test: a `CommittedKind::Arena` peak reserve preserved via
/// `Claim::fit_allocated_with_reserve` must NOT evaporate when temporary or
/// replaced scratch buffers are freed (`State::entry_freed`), so background
/// `CacheKind::Bank` growth cannot steal the runtime-scratch reserve; while an
/// unreserved `fit_allocated()` claim still shrinks on free and dropping the
/// claim releases the entire reservation whole.
#[test]
fn arena_reserved_floor_survives_temporary_frees_and_blocks_bank_growth() {
    const MIB: u64 = 1 << 20;
    const BUDGET: u64 = 512 * MIB;
    const INITIAL_CLAIM: u64 = 200 * MIB;
    const PERMANENT: u64 = 40 * MIB;
    const RESERVE: u64 = 60 * MIB;
    const TEMP: u64 = 30 * MIB;

    let mut clock = Clock::new();
    let scope = Ledgers::new();
    let ledger = scope.ledger(
        seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([5; 16])),
        shape(),
    );
    let records_pool = ledger
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(64 * MIB).unwrap())
        .blocks;
    ledger.read(ledger.sampled(clock.next()), device(BUDGET, BUDGET));

    let mut arena = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Arena, INITIAL_CLAIM))
        .expect("arena claim fits");
    let arena_entry = arena.entry();
    ledger
        .change(|_| arena_entry.take(&arena_entry.change(), PERMANENT, Pageable))
        .expect("permanent arena allocation fits");
    let kept = arena.fit_allocated_with_reserve(RESERVE);
    assert_eq!(kept, RESERVE);
    assert_eq!(arena.bytes(), PERMANENT + RESERVE);
    assert_eq!(arena.allocated_bytes(), PERMANENT);

    // Allocate and drop a temporary buffer inside the reserve (modelling
    // per-step `upload_i32` or evicted `BoundBarFamily` prefill scratch).
    ledger
        .change(|_| arena_entry.take(&arena_entry.change(), TEMP, Pageable))
        .expect("temp arena allocation fits in reserve");
    assert_eq!(arena.allocated_bytes(), PERMANENT + TEMP);
    ledger.change(|_| arena_entry.freed(&arena_entry.change(), TEMP, Pageable));
    assert_eq!(
        arena.bytes(),
        PERMANENT + RESERVE,
        "reserved_floor must keep Arena reservation intact across temporary frees"
    );
    assert_eq!(arena.allocated_bytes(), PERMANENT);

    // Background bank growth can take only free room outside `PERMANENT + RESERVE`.
    let bank_room = BUDGET - (PERMANENT + RESERVE);
    assert_eq!(ledger.estimate().free(), bank_room);
    assert!(
        ledger.cache(CacheKind::Bank, bank_room + MIB, super::Reclaim::Unbacked).is_err(),
        "bank cache must not steal unallocated bytes protected by reserved_floor"
    );
    let bank = ledger
        .cache(CacheKind::Bank, bank_room, super::Reclaim::Unbacked)
        .expect("bank fills remaining free room");
    ledger
        .change(|_| records_pool.take(&records_pool.change(), bank_room, Pageable))
        .expect("bank physically fills non-reserved VRAM");
    assert_eq!(ledger.estimate().free(), 0);
    assert_eq!(ledger.estimate().allocatable(), RESERVE);

    // Subsequent lazy runtime scratch up to the full `RESERVE` still succeeds.
    ledger
        .change(|_| arena_entry.take(&arena_entry.change(), RESERVE, Pageable))
        .expect("full runtime-scratch reserve allocates cleanly with bank at ceiling");
    assert_eq!(arena.bytes(), PERMANENT + RESERVE);
    assert_eq!(arena.allocated_bytes(), PERMANENT + RESERVE);

    // Freeing all allocations while holding `arena` keeps `reserved_floor`;
    // dropping `arena` releases the entire reservation whole.
    ledger.change(|_| arena_entry.freed(&arena_entry.change(), PERMANENT + RESERVE, Pageable));
    assert_eq!(arena.bytes(), PERMANENT + RESERVE);
    drop(arena_entry);
    drop(arena);
    assert_eq!(ledger.estimate().free(), PERMANENT + RESERVE);
    drop(bank);
    ledger.change(|_| records_pool.freed(&records_pool.change(), bank_room, Pageable));
    assert_eq!(ledger.estimate().free(), BUDGET);

    // Unreserved `fit_allocated()` (`reserve == 0`) still shrinks on free.
    let mut unreserved = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Arena, 100 * MIB))
        .expect("unreserved claim fits");
    let unreserved_entry = unreserved.entry();
    ledger
        .change(|_| unreserved_entry.take(&unreserved_entry.change(), 40 * MIB, Pageable))
        .expect("unreserved alloc fits");
    unreserved.fit_allocated();
    assert_eq!(unreserved.bytes(), 40 * MIB);
    ledger.change(|_| unreserved_entry.freed(&unreserved_entry.change(), 10 * MIB, Pageable));
    assert_eq!(unreserved.bytes(), 30 * MIB, "unreserved claim must still shrink on free");
}

/// Regression test for Issue #370 (`Recorded::claim_arena` reserve-stealing):
/// when an earlier `CommittedKind::Arena` claim (e.g. graph `scratch`) has
/// unallocated slack, `Recorded::record_with_reserve` + `claim_arena` MUST
/// shrink `scratch` to its exact allocated bytes and preserve the entire
/// runtime-scratch reserve exclusively on the target `constants` claim.
#[test]
fn recorded_claim_arena_targets_reserve_to_owning_claim() {
    const MIB: u64 = 1 << 20;
    const BUDGET: u64 = 512 * MIB;
    const SCRATCH_CLAIM: u64 = 120 * MIB;
    const SCRATCH_ALLOC: u64 = 40 * MIB; // 80 MiB slack — must NOT steal reserve!
    const CONSTANTS_CLAIM: u64 = 140 * MIB;
    const CONSTANTS_ALLOC: u64 = 60 * MIB;
    const RESERVE: u64 = 50 * MIB;

    let mut clock = Clock::new();
    let scope = Ledgers::new();
    let store = seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([6; 16]));
    let ledger = scope.ledger(store.clone(), shape());
    let records_pool = ledger
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(64 * MIB).unwrap())
        .blocks;
    ledger.read(ledger.sampled(clock.next()), device(BUDGET, BUDGET));

    let scratch_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Arena, SCRATCH_CLAIM))
        .expect("scratch claim fits");
    let scratch_entry = scratch_claim.entry();
    ledger
        .change(|_| scratch_entry.take(&scratch_entry.change(), SCRATCH_ALLOC, Pageable))
        .expect("scratch alloc fits");

    let constants_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Arena, CONSTANTS_CLAIM))
        .expect("constants claim fits");
    let constants_entry = constants_claim.entry();
    ledger
        .change(|_| constants_entry.take(&constants_entry.change(), CONSTANTS_ALLOC, Pageable))
        .expect("constants alloc fits");

    let mut recorded = Recorded::default();
    recorded.record(Held::from_claim(scratch_claim));
    recorded.record_with_reserve(Held::from_claim(constants_claim), &store, RESERVE);

    let arena = recorded.claim_arena(&ledger);
    assert_eq!(
        arena.bytes(),
        SCRATCH_ALLOC + CONSTANTS_ALLOC + RESERVE,
        "scratch must shrink to exact allocated bytes while constants keeps full reserve"
    );

    // Fill all remaining non-reserved VRAM with bank cache.
    let bank_room = BUDGET - (SCRATCH_ALLOC + CONSTANTS_ALLOC + RESERVE);
    assert_eq!(ledger.estimate().free(), bank_room);
    let bank = ledger
        .cache(CacheKind::Bank, bank_room, super::Reclaim::Unbacked)
        .expect("bank fills remaining non-reserved room");
    ledger
        .change(|_| records_pool.take(&records_pool.change(), bank_room, Pageable))
        .expect("bank physically fills non-reserved VRAM");
    assert_eq!(ledger.estimate().free(), 0);

    // The entire `RESERVE` must be usable through `constants_entry` (not trapped on `scratch_entry`).
    ledger
        .change(|_| constants_entry.take(&constants_entry.change(), RESERVE, Pageable))
        .expect("full runtime-scratch reserve must belong to constants_claim, not scratch");
    // And `scratch_entry` must NOT hold any reserved slack.
    assert!(
        ledger
            .change(|_| scratch_entry.take(&scratch_entry.change(), MIB, Pageable))
            .is_err(),
        "scratch claim must have 0 unallocated reserve once fitted"
    );

    ledger.change(|_| constants_entry.freed(&constants_entry.change(), CONSTANTS_ALLOC + RESERVE, Pageable));
    ledger.change(|_| scratch_entry.freed(&scratch_entry.change(), SCRATCH_ALLOC, Pageable));
    drop(constants_entry);
    drop(scratch_entry);
    drop(arena);
    drop(bank);
    ledger.change(|_| records_pool.freed(&records_pool.change(), bank_room, Pageable));
    assert_eq!(ledger.estimate().free(), BUDGET);
}

/// Regression for #393 (Windows AMD/Intel integrated UMA GPUs):
/// - On a 16 GiB Windows Radeon 780M (`reclaim_band == 0`, 4 GiB BIOS carve-out
///   + 12 GiB Windows RAM), attaching `windows_uma_bank_reserve` activates
///   `is_unwired_unified_host()` so `unwired_uma_import_room` deducts
///   `cache_reserve` + `unit` + `prefill_idle_class_bytes` and clamps to live
///   Vulkan `grant` (preventing 64-slot -> 256-slot over-admission).
/// - On a 128 GiB Windows Strix Halo (`32 GiB` Windows RAM + `96 GiB` BIOS
///   carve-out via `Reading::with_dedicated`), `live_uma_bank_headroom` retains
///   `dedicated` in its fresh-sample `immediate_supply` while still clamping to
///   `grant - cache_reserve - unit`.
#[test]
fn windows_uma_16gb_radeon_780m_import_and_strix_halo_live_growth_are_bounded() {
    use crate::memory::supply::windows_uma_bank_reserve;

    const MIB: u64 = 1 << 20;

    // --- 1. 16 GiB Windows Radeon 780M (12 GiB OS RAM + 4 GiB BIOS carve-out) ---
    let (_scope1, apu16, _pool1) = host();
    let mut clock1 = Clock::new();
    let t1 = clock1.next();
    let win_sample_16 = seismic::HostSample {
        at: t1,
        counted: seismic::Counted { at: t1, lag: Duration::ZERO },
        supply: seismic::Supply {
            free_beyond_target: i64::try_from(7 * GB).unwrap(),
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 0, // Windows always reports reclaim_band == 0
        wired: None,
        ..host_sample(12 * GB, 0)
    };
    let reserve_16 = windows_uma_bank_reserve(16 * GB);
    assert_eq!(reserve_16, 512 * MIB);
    // Live Vulkan budget across both heaps (after submit_reserve): 8.5 GiB left of 12 GiB cap.
    let reading_16 = Reading::host_budget(&win_sample_16, 12 * GB, 8500 * MIB)
        .with_dedicated(4 * GB)
        .with_cache_reserve(reserve_16);
    apu16.read(apu16.sampled(t1), reading_16);
    let _non_bank = commit(&apu16, 4 * GB);
    let est16 = apu16.estimate();
    assert!(
        est16.is_unwired_unified_host(),
        "Windows UMA with non-zero windows_uma_bank_reserve must be classified as unwired unified host"
    );
    let prefill_reserve = 2 * GB;
    let import_room_16 = est16.unwired_uma_import_room(prefill_reserve, 0);
    // Grant is 8500 MiB (0 visible allocated at read + 8500 MiB left);
    // `used_and_demand` includes 4 GiB committed + 2 GiB prefill_reserve = 6 GiB,
    // leaving at most `8500 MiB - 512 MiB (reserve) - unit - 6 GiB` (< 2 GiB),
    // forbidding a 7.37 GiB 256-slot bank expansion that would exhaust Vulkan heaps.
    assert!(
        import_room_16 < 2 * GB,
        "16 GiB Radeon 780M unwired_uma_import_room ({import_room_16}) must reserve prefill + WDDM reserve and clamp to Vulkan grant"
    );
    assert!(
        import_room_16 > 0,
        "16 GiB Radeon 780M still admits planned partial bank slots inside grant"
    );

    // --- 2. 128 GiB Windows Strix Halo (32 GiB OS RAM + 96 GiB BIOS carve-out) ---
    let (_scope2, halo, _pool2) = host();
    let mut clock2 = Clock::new();
    let s1 = clock2.next();
    let halo_sample = |at| seismic::HostSample {
        at,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        supply: seismic::Supply {
            free_beyond_target: i64::try_from(20 * GB).unwrap(),
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 0,
        wired: None,
        ..host_sample(32 * GB, 0)
    };
    let reserve_128 = windows_uma_bank_reserve(128 * GB);
    assert_eq!(reserve_128, 2 * GB);
    let make_halo_reading = |at| {
        Reading::host_budget(&halo_sample(at), 112 * GB, 90 * GB)
            .with_dedicated(96 * GB)
            .with_cache_reserve(reserve_128)
    };
    halo.read(halo.sampled(s1), make_halo_reading(s1));
    let _weights = commit(&halo, 30 * GB);
    // Two settled post-commit readings advance the paging boundary past its
    // growth-step harm window so `grows == true`.
    let s2 = s1 + Duration::from_secs(5);
    halo.read(halo.sampled(s2), make_halo_reading(s2));
    let s3 = s2 + Duration::from_secs(5);
    halo.read(halo.sampled(s3), make_halo_reading(s3));
    let est_halo = halo.estimate();
    assert!(est_halo.is_unwired_unified_host());
    // Without preserving `dedicated` (96 GiB), `live_uma_bank_headroom` would see
    // only 20 GiB free Windows RAM (< 30 GiB committed!) and collapse to 0.
    // With `dedicated` preserved, it sees `20 + 96 = 116 GiB` immediate supply
    // and clamps cleanly to Vulkan grant (`30 + 90 = 120 GiB`, capped at `112 GiB` capacity).
    let live = est_halo.live_uma_bank_headroom(&halo_sample(s3), 4 * GB, 0, 0);
    assert!(
        live > 60 * GB,
        "Strix Halo live_uma_bank_headroom ({live}) must preserve 96 GiB BIOS carve-out instead of stalling at 20 GiB OS RAM"
    );
}

/// Regression test for Issue #409:
/// `Ledger::backing(PoolClass::Records(rank))` must enforce `bank_budget()`
/// (and any standing boundary `cap`) rather than raiding the
/// `budget() - bank_budget()` reserve band when unvacated `CacheKind::Prefix`
/// remains at floor; and `Ledger::backing_pinned` must enforce
/// `pinned_budget()`.
#[test]
fn records_backing_and_restore_enforce_bank_budget_and_pinned_budget() {
    const MIB: u64 = 1 << 20;
    let total = 8 * GB;
    let (_scope, ledger, _pools) = host();
    let mut clock = Clock::new();
    let read_wddm = |available: u64, clock: &mut Clock| {
        ledger.read(
            ledger.sampled(clock.next()),
            Reading::device(total, available, NOW)
                .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
        )
    };
    let e0 = read_wddm(total, &mut clock);
    let bank_budget = e0.bank_budget();
    assert!(
        bank_budget < e0.budget(),
        "pressure_cache_reserve must open a gap between bank_budget ({bank_budget}) and budget ({})",
        e0.budget()
    );

    // Fill right up to `bank_budget` with committed weights + bank cache +
    // `Reclaim::Deferred` Prefix cache (leaving `budget - bank_budget` free).
    // Note `host()` uses `1 GB` pool blocks (`PoolClass::Records`), so size
    // `prefix_bytes` and the backing request to one whole pool block (`1 GB`).
    let prefix_bytes = GB;
    let bank_bytes = GB;
    let committed_bytes = bank_budget - prefix_bytes - bank_bytes;
    let _weights = commit(&ledger, committed_bytes);
    let bank = ledger
        .cache(CacheKind::Bank, bank_bytes, Reclaim::Unbacked)
        .expect("bank cache fits");
    let pinned_prefix = LocalReclaimer::new(|_need, _boundary| Ok(ReclaimOutcome::AtFloor));
    let prefix = ledger
        .cache(
            CacheKind::Prefix,
            prefix_bytes,
            Reclaim::Backed(Arc::downgrade(&pinned_prefix) as std::sync::Weak<dyn CacheReclaimer>),
        )
        .expect("prefix cache fits");
    bank.value(Value::per_byte(10.0, NonZeroU64::new(bank_bytes).unwrap()));
    prefix.value(Value::per_byte(0.01, NonZeroU64::new(prefix_bytes).unwrap()));
    read_wddm(total - committed_bytes, &mut clock);

    let est = ledger.estimate();
    assert!(est.prefix_yields_to_bank(), "precondition: Prefix yields to Bank");
    assert!(
        est.free() >= GB,
        "precondition: reserve band budget - bank_budget has >= 1 GiB free"
    );
    assert_eq!(est.bank_free(), 0, "precondition: bank_budget is full");

    // 1. `backing(PoolClass::Records)` MUST refuse instead of raiding the
    //    `budget() - bank_budget()` WDDM reserve while Deferred Prefix stands.
    assert!(
        ledger
            .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, GB))
            .is_err(),
        "Records backing must not raid budget - bank_budget while Deferred Prefix is still held"
    );

    // 2. Once Prefix is actually evicted, `backing(PoolClass::Records)` admits
    //    cleanly inside `bank_budget()` — including heterogeneous multi-pool
    //    charges (`768 MiB` on a `1 GiB` representative `pool.block`) without
    //    fabricating phantom `div_ceil(pool.block)` inflation.
    drop(prefix);
    let sub_block = 768 * MIB;
    let claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, sub_block))
        .expect("Records backing admits exact multi-pool charge inside bank_budget once Prefix is evicted");
    assert!(
        ledger.estimate().held_now() <= ledger.estimate().bank_budget(),
        "held_now must stay within bank_budget after Records backing"
    );
    drop(claim);
    drop(bank);

    // 3. `hold_room_with` and `min_prefix_hold_release` price retention
    //    continuously when Prefix sits inside `budget() - bank_budget()`.
    let _bank_full = ledger
        .cache(CacheKind::Bank, bank_budget - committed_bytes, Reclaim::Unbacked)
        .expect("full bank fits bank_budget");
    let _over_prefix = ledger
        .cache(CacheKind::Prefix, prefix_bytes, Reclaim::Unbacked)
        .expect("prefix fits inside budget - bank_budget");
    let over_est = ledger.estimate();
    assert_eq!(
        over_est.hold_room_with(0),
        bank_budget - committed_bytes - prefix_bytes
    );
    assert_eq!(
        over_est.hold_room_with(prefix_bytes),
        bank_budget - committed_bytes
    );
    assert_eq!(
        over_est.min_prefix_hold_release(bank_budget - committed_bytes, prefix_bytes, 128 * MIB),
        Some(prefix_bytes)
    );

    // 4. `backing_pinned` enforces `pinned_budget()` (preserving `reclaim_band + unit`).
    let (_scope2, host_ledger, _host_pools) = host();
    let mut clock2 = Clock::new();
    let mut sample = host_sample(16 * GB, 16 * GB);
    sample.reclaim_band = 2 * GB;
    host_ledger.read(host_ledger.sampled(clock2.next()), Reading::host(&sample));
    let pinned_budget = host_ledger.estimate().pinned_budget();
    assert!(pinned_budget < host_ledger.estimate().budget());
    assert!(
        host_ledger
            .change(|keeping| host_ledger.backing_pinned(&keeping.claims(), pinned_budget + 512 * MIB))
            .is_err(),
        "backing_pinned must not raid pinned_reserve"
    );
    let pinned_ok = host_ledger
        .change(|keeping| host_ledger.backing_pinned(&keeping.claims(), pinned_budget))
        .expect("backing_pinned admits up to pinned_budget");
    drop(pinned_ok);
}

/// A `CommittedKind::Component` claim with an intentional unallocated
/// `reserved_floor` (`fit_allocated_with_reserve`) can strip its reserve via
/// `fit_allocated()`, idle as `CacheKind::Drafter`, be kept again, and restore
/// its `reserved_floor` via `Claim::restore_reserve` — reclaiming room from
/// cache that grew while it was idle.
#[test]
fn component_claim_restore_reserve_reclaims_bank_cache_after_idle_round_trip() {
    const MIB: u64 = 1 << 20;
    const BUDGET: u64 = 512 * MIB;
    const ALLOC: u64 = 100 * MIB;
    const RESERVE: u64 = 120 * MIB;
    const FLOOR: u64 = ALLOC + RESERVE;

    let mut clock = Clock::new();
    let scope = Ledgers::new();
    let ledger = scope.ledger(
        seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([7; 16])),
        shape(),
    );
    let _records_pool = ledger
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(64 * MIB).unwrap())
        .blocks;
    ledger.read(ledger.sampled(clock.next()), device(BUDGET, BUDGET));

    let mut claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, FLOOR + 32 * MIB))
        .expect("component claim fits");
    let entry = claim.entry();
    ledger
        .change(|_| entry.take(&entry.change(), ALLOC, Pageable))
        .expect("component allocates");
    assert_eq!(claim.fit_allocated_with_reserve(RESERVE), RESERVE);
    assert_eq!(claim.reserved_floor(), FLOOR);
    assert_eq!(claim.bytes(), FLOOR);

    // Strip reserve before entering cache.
    let saved_floor = claim.reserved_floor();
    claim.fit_allocated();
    assert_eq!(claim.reserved_floor(), 0);
    assert_eq!(claim.bytes(), ALLOC);
    let drafter_reclaimer = LocalReclaimer::new(|_, _| Ok(ReclaimOutcome::AtFloor));
    let idle = ledger.change(|_| {
        claim.into_cache(
            CacheKind::Drafter,
            super::Reclaim::Backed(Arc::downgrade(&drafter_reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
        )
    });
    assert_eq!(ledger.estimate().cache_of(CacheKind::Drafter), ALLOC);
    assert_eq!(ledger.estimate().free(), BUDGET - ALLOC);

    // While idle, Bank cache grows to fill the released reserve room.
    let bank = ledger
        .cache(CacheKind::Bank, BUDGET - ALLOC, super::Reclaim::Unbacked)
        .expect("bank fills free room while drafter is idle");
    assert_eq!(ledger.estimate().free(), 0);

    // Keep the idle drafter and restore its reserve: must reclaim from Bank.
    let restored = ledger.change(|keeping| {
        let mut kept = keeping
            .keep(vec![idle], CommittedKind::Component)
            .ok()
            .expect("idle drafter kept whole");
        let claiming = keeping.claims();
        kept[0]
            .restore_reserve(&claiming, saved_floor)
            .expect("restore_reserve reclaims unbacked bank cache");
        kept.pop().unwrap()
    });
    assert_eq!(restored.bytes(), FLOOR);
    assert_eq!(restored.allocated_bytes(), ALLOC);
    assert_eq!(restored.reserved_floor(), FLOOR);
    assert_eq!(bank.bytes(), BUDGET - FLOOR);

    // Subsequent lazy allocation inside the restored reserve succeeds.
    ledger
        .change(|_| entry.take(&entry.change(), RESERVE, Pageable))
        .expect("lazy scratch allocates inside restored reserve");
    assert_eq!(restored.allocated_bytes(), FLOOR);

    ledger.change(|_| entry.freed(&entry.change(), FLOOR, Pageable));
    drop(entry);
    drop(restored);
    drop(bank);
    assert_eq!(ledger.estimate().free(), BUDGET);
}

/// Regression test for Issue #378: `PoolClass::HistoryState` and
/// `PoolClass::RecurrentState` maintain independent slab/spare/backing
/// accounting without the old `own_spare = 0` workaround.
///
/// 1. Spare slabs physically allocated in `HistoryState` ARE reused by
///    `backing(HistoryState, ...)` without evicting external `CacheKind::Bank`
///    (proving `own_spare` works cleanly for state pools).
/// 2. Slabs physically allocated in `RecurrentState` do NOT count as
///    `HistoryState`'s spare (and vice versa): growing `HistoryState` with
///    zero free room MUST reclaim external cache rather than falsely thinking
///    recurrent slabs cover history demand.
#[test]
fn split_state_pools_track_independent_spare_without_own_spare_workaround() {
    const MIB: u64 = 1 << 20;
    const HISTORY_BLOCK: u64 = 32 * MIB;
    const RECURRENT_BLOCK: u64 = 64 * MIB;
    const BUDGET: u64 = 256 * MIB;

    let mut clock = Clock::new();
    let scope = Ledgers::new();
    let ledger = scope.ledger(
        seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([8; 16])),
        shape(),
    );
    let history_pool = ledger
        .pool_block(PoolClass::HistoryState, NonZeroU64::new(HISTORY_BLOCK).unwrap())
        .blocks;
    let recurrent_pool = ledger
        .pool_block(PoolClass::RecurrentState, NonZeroU64::new(RECURRENT_BLOCK).unwrap())
        .blocks;
    let records_pool = ledger
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(32 * MIB).unwrap())
        .blocks;
    ledger.read(ledger.sampled(clock.next()), device(BUDGET, BUDGET));

    // Allocate 64 MiB physically in RecurrentState (unclaimed spare) and 32 MiB
    // in HistoryState (unclaimed spare), plus fill the remaining 160 MiB with
    // backed evictable Bank cache (with a real CacheReclaimer so eviction frees
    // records_pool physical blocks too) so free == 0 and allocatable == 0.
    ledger
        .change(|_| {
            history_pool.take(&history_pool.change(), HISTORY_BLOCK, Pageable)?;
            recurrent_pool.take(&recurrent_pool.change(), RECURRENT_BLOCK, Pageable)
        })
        .expect("state pools allocate physically");
    struct BankReclaimer {
        cached: std::sync::Mutex<Option<Cached>>,
        pool: Arc<dyn seismic::memory::Entry>,
    }
    impl CacheReclaimer for BankReclaimer {
        fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            let mut guard = self.cached.lock().unwrap();
            let Some(cached) = guard.as_mut() else {
                return Ok(ReclaimOutcome::AtFloor);
            };
            let take = need.min(cached.bytes());
            if take == 0 {
                return Ok(ReclaimOutcome::AtFloor);
            }
            if take == cached.bytes() {
                *guard = None;
            } else {
                drop(cached.split(take, CacheKind::Bank));
            }
            self.pool.freed(&self.pool.change(), take, Pageable);
            Ok(ReclaimOutcome::Reclaimed(take))
        }
    }
    let bank_bytes = BUDGET - HISTORY_BLOCK - RECURRENT_BLOCK;
    let reclaimer = Arc::new(BankReclaimer {
        cached: std::sync::Mutex::new(None),
        pool: records_pool.clone(),
    });
    let bank = ledger
        .cache(
            CacheKind::Bank,
            bank_bytes,
            super::Reclaim::Backed(Arc::downgrade(&reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
        )
        .expect("bank fills remaining budget");
    *reclaimer.cached.lock().unwrap() = Some(bank);
    ledger
        .change(|_| records_pool.take(&records_pool.change(), bank_bytes, Pageable))
        .expect("bank allocates physically");
    let bank_held = || reclaimer.cached.lock().unwrap().as_ref().map_or(0, Cached::bytes);
    assert_eq!(ledger.estimate().free(), 0);
    assert_eq!(ledger.estimate().allocatable(), 0);
    assert_eq!(ledger.charge_classes().context, HISTORY_BLOCK + RECURRENT_BLOCK);

    // 1. Backing 32 MiB in HistoryState consumes HistoryState's own 32 MiB spare
    //    WITHOUT evicting a single byte of Bank cache.
    let hist_backing_1 = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::HistoryState, HISTORY_BLOCK))
        .expect("HistoryState reuses its own 32 MiB spare");
    assert_eq!(hist_backing_1.bytes(), HISTORY_BLOCK);
    assert_eq!(bank_held(), bank_bytes, "HistoryState own spare must cover backing without evicting Bank");

    // 2. A second 32 MiB backing in HistoryState sees 0 HistoryState spare
    //    (RecurrentState's 64 MiB spare MUST NOT mask HistoryState demand), so
    //    it synchronously evicts 32 MiB of Bank cache.
    let hist_backing_2 = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::HistoryState, HISTORY_BLOCK))
        .expect("second HistoryState backing reclaims Bank rather than masking behind RecurrentState");
    assert_eq!(hist_backing_2.bytes(), HISTORY_BLOCK);
    assert_eq!(
        bank_held(),
        bank_bytes - HISTORY_BLOCK,
        "RecurrentState spare must NOT be counted as HistoryState own_spare"
    );

    // 3. Meanwhile RecurrentState's own 64 MiB spare IS still intact and covers
    //    64 MiB of RecurrentState backing without evicting any further Bank cache.
    let rec_backing = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::RecurrentState, RECURRENT_BLOCK))
        .expect("RecurrentState reuses its own 64 MiB spare");
    assert_eq!(rec_backing.bytes(), RECURRENT_BLOCK);
    assert_eq!(
        bank_held(),
        bank_bytes - HISTORY_BLOCK,
        "RecurrentState own spare must cover its own backing without evicting Bank"
    );

    // 4. Releasing a RecurrentState cache entry marks ONLY RecurrentState releasing,
    //    leaving HistoryState releasing at 0.
    let rec_prefix = ledger.change(|_| rec_backing.into_cache(CacheKind::Prefix, super::Reclaim::Unbacked));
    let plan = ledger
        .plan_relief(RECURRENT_BLOCK, Relief::CacheExcluding(&[CacheKind::Bank]), Frees::RequestState)
        .expect("relief plans RecurrentState prefix");
    let _owed = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle));
    assert_eq!(ledger.pool_releasing(PoolClass::RecurrentState), RECURRENT_BLOCK);
    assert_eq!(ledger.pool_releasing(PoolClass::HistoryState), 0);
    ledger.reconcile_pool_releasing(PoolClass::RecurrentState);
    assert_eq!(ledger.pool_releasing(PoolClass::RecurrentState), 0);
    drop(rec_prefix);
    drop(hist_backing_1);
    drop(hist_backing_2);
    *reclaimer.cached.lock().unwrap() = None;
}

/// Regression test for Issue #378: `StoreShape::state_bytes` and
/// `LoadShape::state_bytes` include recurrent bank slabs alongside history
/// slabs, and hybrid `Request` reservations split their pool accounting
/// cleanly between `HistoryState` and `RecurrentState`.
#[test]
fn load_shape_state_bytes_includes_recurrent_banks_and_splits_request_pools() {
    const MIB: u64 = 1 << 20;
    const RECURRENT_GRANULE: u64 = 16 * MIB;
    const BUDGET: u64 = 512 * MIB;

    let component = magnitude_state::ComponentDescriptor::new(
        magnitude_state::LayerRef::Target(0),
        magnitude_state::CodecSpec::dense(seismic::DType::F32, 1024, 1024),
        1,
    )
    .expect("a component");
    let mut store = StoreShape::paged(
        vec![magnitude_state::HistoryDomainLayout::Token { components: vec![component] }],
        1024,
        16,
    );
    store.recurrent_bank_granule = RECURRENT_GRANULE;
    store.recurrent_banks_per_slab = 1;
    store.separate_recurrent_pool = true;
    store.startup_recurrent_slot_bytes = RECURRENT_GRANULE;

    let history_only = store.history_state_bytes(1, 128).unwrap();
    let recurrent_only = store.recurrent_state_bytes(1, 128);
    let total = store.state_bytes(1, 128).unwrap();
    assert!(history_only > 0);
    assert_eq!(recurrent_only, RECURRENT_GRANULE);
    assert_eq!(total, history_only + recurrent_only);
    assert_eq!(store.recurrent_state_bytes(1, 0), 0);

    let load_shape = Arc::new(LoadShape { stores: vec![store] });
    assert_eq!(load_shape.history_state_bytes(128), history_only);
    assert_eq!(load_shape.recurrent_state_bytes(128), recurrent_only);
    assert_eq!(load_shape.state_bytes(128), total);

    let mut clock = Clock::new();
    let scope = Ledgers::new();
    let ledger = scope.ledger(
        seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([9; 16])),
        load_shape,
    );
    let _history_pool = ledger
        .pool_block(PoolClass::HistoryState, NonZeroU64::new(history_only).unwrap())
        .blocks;
    let _recurrent_pool = ledger
        .pool_block(PoolClass::RecurrentState, NonZeroU64::new(RECURRENT_GRANULE).unwrap())
        .blocks;
    ledger.read(ledger.sampled(clock.next()), device(BUDGET, BUDGET));

    let request_slot = slot(&ledger, history_only + RECURRENT_GRANULE);
    assert_eq!(request_slot.history_bytes(), history_only);
    assert_eq!(request_slot.recurrent_bytes(), RECURRENT_GRANULE);

    // Reserve a request: draws from RequestSlot for both pools, and splits
    // reservation accounting cleanly between HistoryState and RecurrentState.
    let res = ledger
        .change(|keeping| ledger.reserve(&keeping.claims(), &request_slot, RequestId(1), 128))
        .expect("hybrid reservation fits");
    assert_eq!(res.bytes(), total);
    assert_eq!(res.history_bytes(), history_only);
    assert_eq!(res.recurrent_bytes(), RECURRENT_GRANULE);
    assert_eq!(ledger.history_pool_state_bytes(128), history_only);
    assert_eq!(ledger.recurrent_pool_state_bytes(128), RECURRENT_GRANULE);

    // Extending the request adds only history rows (recurrent bank stays 1 slab).
    let mut res = res;
    let before_ext = res.bytes();
    ledger
        .change(|keeping| ledger.extend(&keeping.claims(), &request_slot, &mut res, 512))
        .expect("hybrid extension fits");
    assert!(res.history_bytes() > history_only);
    assert_eq!(res.recurrent_bytes(), RECURRENT_GRANULE);
    assert_eq!(res.bytes() - before_ext, res.history_bytes() - history_only);

    drop(res);
    drop(request_slot);
    assert_eq!(ledger.estimate().free(), BUDGET);
}

/// Issue #383 / #614:
/// - On wired Apple Silicon Metal (`HostGrant::Wired`), `cold_reclaimable`
///   strictly excludes APFS swap (`vm.swapusage.xsu_avail`) and counts only
///   reconciled in-RAM compressor savings of idle inactive pages: non-shrinkable
///   `pinned_free()` stays inside immediate supply, while elastic `Bank` /
///   `Prefix` caches admit reconciled in-RAM `cold_reclaimable` under `Normal`
///   pressure (and `live_wired_bank_headroom` vetoes under `Warn`/`Critical`
///   or unbacked eviction).
/// - On unwired unified GPU hosts (`Reading::host_limit`, Linux/Windows UMA
///   where `cold_reclaimable` is swap/pagefile-backed), elastic caches
///   (`Prefix`, `Bank`) MUST stay strictly within immediate supply and never
///   consume `cold_reclaimable`, while mandatory `CommittedKind::Load` can still
///   admit alongside `cold_reclaimable`.
#[test]
fn wired_metal_admits_in_ram_cold_while_unwired_uma_excludes_swap_cold_reclaimable() {
    const MIB: u64 = 1 << 20;
    // 1. Wired Metal (`Reading::unified`): `pinned_free` excludes cold, elastic
    //    `bank_free` and cache admission use reconciled in-RAM `cold_reclaimable`.
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    let at = clock.next();
    let reclaim_band = 256 * MIB;
    let sample = seismic::HostSample {
        at,
        page_bytes: 16_384,
        total: 64 * GB,
        supply: seismic::Supply {
            free_beyond_target: (2 * GB) as i64,
            clean_cache: 0,
            cold_reclaimable: 12 * GB,
        },
        reclaim_band,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages { machine: 16 * GB, own: None },
        evicted_anon: 0,
        swap_used: 0,
        own_reclaimed: Some(seismic::OwnReclaimed::NONE),
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::Set(48 * GB),
            wire_count: 4 * GB,
            at,
        }),
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        psi_stall_us: None,
        lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
        applied_floor: 0,
        user_reserve: 0,
        user_cap: None,
        commit_headroom: None,
    };
    ledger.read(ledger.sampled(at), Reading::unified(&sample, 48 * GB));

    let est = ledger.estimate();
    assert_eq!(est.free(), 14 * GB);
    let expected_pinned = 2 * GB - (reclaim_band + GB);
    assert_eq!(est.pinned_free(), expected_pinned);
    assert_eq!(est.bank_free(), 14 * GB - (reclaim_band + GB));
    assert_eq!(est.elastic_immediate_free(), 14 * GB);
    // Live wired headroom includes in-RAM cold_reclaimable under Normal pressure,
    // and drops to 0 immediately under Warn pressure.
    assert_eq!(est.live_wired_bank_headroom(&sample, 0), 14 * GB - (reclaim_band + GB));
    let mut warn_sample = sample;
    warn_sample.pressure = Some(seismic::PressureLevel::Warn);
    assert_eq!(est.live_wired_bank_headroom(&warn_sample, 0), 0);

    // 2. Unwired UMA (`Reading::host_limit`): elastic `Prefix`/`Bank` caches
    //    MUST NOT grow past immediate supply into swap-backed `cold_reclaimable`.
    let (_u_scope, u_ledger, _u_pool) = host();
    let u_sample = seismic::HostSample { wired: None, ..sample };
    u_ledger.read(u_ledger.sampled(at), Reading::host_limit(&u_sample, 48 * GB));
    let u_est = u_ledger.estimate();
    assert_eq!(u_est.elastic_immediate_free(), 2 * GB);
    assert!(
        u_ledger.cache(CacheKind::Prefix, 2 * GB + MIB, Reclaim::Unbacked).is_err(),
        "Prefix cache must not grow into swap-backed cold_reclaimable on unwired UMA"
    );
    assert!(
        u_ledger.cache(CacheKind::Bank, 2 * GB + MIB, Reclaim::Unbacked).is_err(),
        "Bank cache must not grow into swap-backed cold_reclaimable on unwired UMA"
    );
    let prefix = u_ledger
        .cache(CacheKind::Prefix, GB, Reclaim::Unbacked)
        .expect("Prefix cache fits within immediate supply");
    let bank = u_ledger
        .cache(CacheKind::Bank, GB, Reclaim::Unbacked)
        .expect("Bank cache fits within remaining immediate supply");
    assert_eq!(u_ledger.estimate().elastic_immediate_free(), 0);
    assert!(u_ledger.cache(CacheKind::Prefix, MIB, Reclaim::Unbacked).is_err());
    drop(bank);
    drop(prefix);
}

#[test]
fn shared_host_ram_ranks_aggregate_accounting_and_isolate_bank_spare() {
    let scope = Ledgers::new();
    let total = 32 * GB;
    let grant = DeviceGrant::Own {
        capacity: 24 * GB,
        free: 24 * GB,
        cache_reserve: 0,
        reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy::Fixed,
    };

    let sample0 = Sample::scripted(scope.changes(), host_sample(total, total));
    let (rank0, _) = DeviceLedgers::discrete_in_rank(&scope, shape(), 0).read_granted(&sample0, grant);
    let (rank1, _) = DeviceLedgers::discrete_in_rank(&scope, shape(), 1).read_granted(&sample0, grant);

    assert_eq!(rank0.host().rank(), 0);
    assert_eq!(rank1.host().rank(), 1);
    assert_eq!(rank0.host().records_class(), PoolClass::Records(0));
    assert_eq!(rank1.host().records_class(), PoolClass::Records(1));
    assert!(Arc::ptr_eq(&rank0.host().store, &rank1.host().store), "ranks must share one HostRam Store");
    assert!(Arc::ptr_eq(rank0.changes(), rank1.changes()), "ranks must share one Changes coordinator");
    assert!(!Arc::ptr_eq(&rank0.device().store, &rank1.device().store), "ranks must keep distinct DeviceMemory stores");

    // Both ranks open their own `PoolClass::Records(rank)` pool on the single shared `HostRam` store.
    let pool0 = rank0
        .host()
        .pool_block(PoolClass::Records(0), NonZeroU64::new(GB).unwrap())
        .blocks;
    let pool1 = rank1
        .host()
        .pool_block(PoolClass::Records(1), NonZeroU64::new(GB).unwrap())
        .blocks;

    // Rank 0 backs 1 GiB bank cache inside 4 GiB of Records(0) pool blocks -> 3 GiB bank_spare.
    let bank0_claim = rank0
        .host()
        .change(|keeping| rank0.host().backing_pinned(&keeping.claims(), GB))
        .expect("rank 0 host backing fits");
    rank0
        .host()
        .change(|_| pool0.take(&pool0.change(), 4 * GB, Pageable))
        .expect("rank 0 host pool allocates 4 GiB");
    let bank0 = bank0_claim.into_backed_cache(CacheKind::Bank, Reclaim::Unbacked);

    // Rank 1 backs 1 GiB bank cache inside 2 GiB of Records(1) pool blocks -> 1 GiB bank_spare.
    let bank1_claim = rank1
        .host()
        .change(|keeping| rank1.host().backing_pinned(&keeping.claims(), GB))
        .expect("rank 1 host backing fits");
    rank1
        .host()
        .change(|_| pool1.take(&pool1.change(), 2 * GB, Pageable))
        .expect("rank 1 host pool allocates 2 GiB");
    let bank1 = bank1_claim.into_backed_cache(CacheKind::Bank, Reclaim::Unbacked);

    // Aggregate accounting across both ranks on the shared HostRam store.
    let est0 = rank0.host().estimate();
    let est1 = rank1.host().estimate();
    assert_eq!(est0.allocated(), 6 * GB);
    assert_eq!(est1.allocated(), 6 * GB);
    assert_eq!(est0.cache_of(CacheKind::Bank), 2 * GB);
    assert_eq!(est1.cache_of(CacheKind::Bank), 2 * GB);
    // Per-rank `bank_spare()` strictly isolates each rank's own Records(rank) pool.
    assert_eq!(est0.bank_spare(), 3 * GB, "rank 0 bank_spare must include only Records(0)");
    assert_eq!(est1.bank_spare(), GB, "rank 1 bank_spare must include only Records(1)");

    // Fold a fresh OS sample showing 6 GiB consumed by this process (4 GiB rank 0 + 2 GiB rank 1):
    // neither rank misattributes the peer rank's host allocation as exogenous `others`.
    let sample1 = Sample::scripted(scope.changes(), host_sample(total, total - 6 * GB));
    let r0 = rank0.read_granted(&sample1, grant);
    let r1 = rank1.read_granted(&sample1, grant);
    assert_eq!(r0.host.as_ref().unwrap().others(), 0, "rank 1 host allocation must not count as others for rank 0");
    assert_eq!(r1.host.as_ref().unwrap().others(), 0, "rank 0 host allocation must not count as others for rank 1");
    assert_eq!(r0.host.as_ref().unwrap().budget(), total);
    assert_eq!(r1.host.as_ref().unwrap().budget(), total);

    rank0.host().change(|_| {
        drop(bank0);
        drop(bank1);
        pool0.freed(&pool0.change(), 4 * GB, Pageable);
        pool1.freed(&pool1.change(), 2 * GB, Pageable);
    });
}

#[test]
fn shared_host_ram_cross_rank_reclaim_orders_by_value() {
    let scope = Ledgers::new();
    let total = 8 * GB;
    let grant = DeviceGrant::Own {
        capacity: 16 * GB,
        free: 16 * GB,
        cache_reserve: 0,
        reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy::Fixed,
    };

    let sample0 = Sample::scripted(scope.changes(), host_sample(total, total));
    let (rank0, _) = DeviceLedgers::discrete_in_rank(&scope, shape(), 0).read_granted(&sample0, grant);
    let (rank1, _) = DeviceLedgers::discrete_in_rank(&scope, shape(), 1).read_granted(&sample0, grant);

    let _pool0 = rank0
        .host()
        .pool_block(PoolClass::Records(0), NonZeroU64::new(GB).unwrap())
        .blocks;
    let _pool1 = rank1
        .host()
        .pool_block(PoolClass::Records(1), NonZeroU64::new(GB).unwrap())
        .blocks;

    // Rank 0 holds 3 GiB of low-value host bank cache; Rank 1 holds 3 GiB of high-value host bank cache.
    let bank0 = rank0.host().cached(CacheKind::Bank, 3 * GB).expect("rank 0 bank cache fits");
    bank0.value(Value::per_byte(1.0, NonZeroU64::new(3 * GB).unwrap()));
    let bank1 = rank1.host().cached(CacheKind::Bank, 3 * GB).expect("rank 1 bank cache fits");
    bank1.value(Value::per_byte(100.0, NonZeroU64::new(3 * GB).unwrap()));
    assert_eq!(rank0.host().estimate().allocated(), 6 * GB);

    // Rank 1 claims 4 GiB on HostRam (2 GiB free -> must reclaim 2 GiB across the shared store).
    // Strict `Value` ordering must reclaim rank 0's lower-value bank first and leave rank 1's intact.
    let upload = rank1
        .host()
        .change(|keeping| rank1.host().claim_at(&keeping.claims(), None, CommittedKind::Upload, 4 * GB))
        .expect("rank 1 claim reclaims lower-value rank 0 host bank");

    assert_eq!(bank0.bytes(), GB, "rank 0 lower-value bank must yield 2 GiB to rank 1 claim");
    assert_eq!(bank1.bytes(), 3 * GB, "rank 1 higher-value bank must stay untouched");
    assert_eq!(rank1.host().estimate().allocated(), 4 * GB);

    rank1.host().change(|_| {
        drop(upload);
        drop(bank0);
        drop(bank1);
    });
}

/// Pillar 2 (uniform synchronous `Reclaim` across all caches):
/// All caches (`GraphSlots`, `Prefix`, `Drafter`, `Vision`, `Bank`, `Spare`)
/// sit behind `LocalReclaimer` / `CacheReclaimer`, so `claim_at` reclaims them
/// strictly in ascending `Value` order with zero `"0 available"` `Short` while
/// evictable caches exist.
#[test]
fn uniform_synchronous_reclaim_orders_all_caches_by_value_without_zero_available_short() {
    use std::cell::RefCell;
    use std::rc::Rc;

    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    // 6 GiB total budget filled 100% by 6 distinct cache kinds (1 GiB each),
    // leaving 0 free and 0 allocatable.
    read(&ledger, &mut clock, 16 * GB, 6 * GB, None);

    let order: Rc<RefCell<Vec<CacheKind>>> = Rc::new(RefCell::new(Vec::new()));
    let make_entry = |kind: CacheKind, value_s: Option<f64>, entry: Option<Arc<dyn seismic::memory::Entry>>| {
        let slot: Rc<RefCell<Option<Cached>>> = Rc::new(RefCell::new(None));
        let slot_cb = Rc::clone(&slot);
        let order_cb = Rc::clone(&order);
        let ledger_cb = ledger.clone();
        let reclaimer = LocalReclaimer::new(move |_need, boundary| {
            assert_ne!(boundary, ReliefBoundary::InFlight);
            let Some(cached) = slot_cb.borrow_mut().take() else {
                return Ok(ReclaimOutcome::AtFloor);
            };
            let bytes = cached.bytes();
            order_cb.borrow_mut().push(kind);
            ledger_cb.change(|_| {
                if let Some(pool_entry) = &entry {
                    pool_entry.freed(&pool_entry.change(), bytes, Pageable);
                } else {
                    cached.entry().freed(&cached.entry().change(), bytes, Pageable);
                }
                drop(cached);
            });
            Ok(ReclaimOutcome::Reclaimed(bytes))
        });
        let cached = ledger
            .cached_with(
                kind,
                GB,
                Reclaim::Backed(Arc::downgrade(&reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
            )
            .expect("1 GiB cache entry fits");
        if let Some(v) = value_s {
            cached.value(Value::per_byte(v, NonZeroU64::new(GB).unwrap()));
        }
        *slot.borrow_mut() = Some(cached);
        (reclaimer, slot)
    };

    // Assign deliberately shuffled values so reclamation order proves `Value`
    // governs over `CacheKind` discriminant (with unvalued `Spare` first):
    //   Spare (NONE) < Vision (1.0) < Prefix (2.0) < GraphSlots (3.0) < Drafter (4.0) < Bank (5.0)
    let _vision = make_entry(CacheKind::Vision, Some(1.0), None);
    let _prefix = make_entry(CacheKind::Prefix, Some(2.0), Some(pools.state.clone()));
    let _graph_slots = make_entry(CacheKind::GraphSlots, Some(3.0), None);
    let _drafter = make_entry(CacheKind::Drafter, Some(4.0), None);
    let _bank = make_entry(CacheKind::Bank, Some(5.0), Some(pools.records.clone()));
    let _spare = make_entry(CacheKind::Spare, None, Some(pools.state.clone()));

    assert_eq!(ledger.estimate().free(), 0);
    assert_eq!(ledger.estimate().allocatable(), 0);

    // A 5 GiB committed claim must reclaim Spare, Vision, Prefix, GraphSlots, Drafter
    // in exact `Value` order and leave Bank intact — never failing with Short.
    let claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, 5 * GB))
        .expect("5 GiB claim synchronously reclaims 5 lowest-value caches without Short");
    assert_eq!(
        *order.borrow(),
        vec![CacheKind::Spare, CacheKind::Vision, CacheKind::Prefix, CacheKind::GraphSlots, CacheKind::Drafter],
        "uniform synchronous reclaim must strictly follow ascending Value across all cache kinds"
    );
    assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), GB);
    assert_eq!(ledger.estimate().cache_of(CacheKind::Spare), 0);
    assert!(ledger.estimate().allocatable() >= 5 * GB);

    drop(claim);
}

/// Pillar 2: `ReclaimOutcome::Pending` propagates cleanly without spinning and
/// falls through to the next lower-priority cache candidate; `LocalReclaimer`
/// revokes cleanly and refuses off-thread invocation.
#[test]
fn reclaim_outcome_pending_falls_through_and_local_reclaimer_revokes_safely() {
    use std::cell::RefCell;
    use std::rc::Rc;

    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 8 * GB, 4 * GB, None);

    // 2 GiB low-value GraphSlots returning `Pending` (e.g. awaiting quiet gap)
    // + 2 GiB higher-value Bank that can reclaim synchronously now.
    let pending_calls = Rc::new(std::cell::Cell::new(0usize));
    let pending_calls_cb = Rc::clone(&pending_calls);
    let pending_reclaimer = LocalReclaimer::new(move |_need, _boundary| {
        pending_calls_cb.set(pending_calls_cb.get() + 1);
        Ok(ReclaimOutcome::Pending)
    });
    let gs = ledger
        .cached_with(
            CacheKind::GraphSlots,
            2 * GB,
            Reclaim::Backed(Arc::downgrade(&pending_reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
        )
        .expect("graph slots fit");
    gs.value(Value::per_byte(1.0, NonZeroU64::new(2 * GB).unwrap()));

    let bank_slot: Rc<RefCell<Option<Cached>>> = Rc::new(RefCell::new(None));
    let bank_slot_cb = Rc::clone(&bank_slot);
    let bank_ledger = ledger.clone();
    let records_pool = pools.records.clone();
    let bank_reclaimer = LocalReclaimer::new(move |_need, _boundary| {
        let Some(cached) = bank_slot_cb.borrow_mut().take() else {
            return Ok(ReclaimOutcome::AtFloor);
        };
        let bytes = cached.bytes();
        bank_ledger.change(|_| {
            records_pool.freed(&records_pool.change(), bytes, Pageable);
            drop(cached);
        });
        Ok(ReclaimOutcome::Reclaimed(bytes))
    });
    let bank = ledger
        .cached_with(
            CacheKind::Bank,
            2 * GB,
            Reclaim::Backed(Arc::downgrade(&bank_reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
        )
        .expect("bank fits");
    bank.value(Value::per_byte(10.0, NonZeroU64::new(2 * GB).unwrap()));
    *bank_slot.borrow_mut() = Some(bank);

    // 1. `claim_at` hits `Pending` on GraphSlots (once, no spin), marks it
    //    exhausted, and falls through to synchronously reclaim Bank.
    let claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, 2 * GB))
        .expect("falls through past Pending GraphSlots to Bank");
    assert_eq!(pending_calls.get(), 1, "Pending reclaimer must be called once, never spun");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 0);
    drop(claim);

    // 2. `execute` sets `owed.pending == true` when a reclaimer returns `Pending`.
    let plan = ledger
        .plan_relief(GB, Relief::CacheOnly, Frees::Room)
        .expect("GraphSlots covers relief");
    let owed = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::Idle));
    assert!(owed.pending, "Owed::pending must record Pending reclaim outcome");
    assert_eq!(owed.reclaimed, 0);
    assert!(!owed.exhausted.is_empty());

    // 3. Cross-thread invocation and revocation return `AtFloor` safely without panicking.
    let cross_thread = Arc::clone(&pending_reclaimer);
    let outcome = std::thread::spawn(move || cross_thread.reclaim(GB, ReliefBoundary::Idle))
        .join()
        .expect("thread finishes");
    assert_eq!(outcome, Ok(ReclaimOutcome::AtFloor));

    pending_reclaimer.revoke();
    assert_eq!(pending_reclaimer.reclaim(GB, ReliefBoundary::Idle), Ok(ReclaimOutcome::AtFloor));

    ledger.change(|_| {
        gs.entry().freed(&gs.entry().change(), 2 * GB, Pageable);
        drop(gs);
    });
}

/// Regression for BUG-3B-2: when an `InFlight` shortage yield marks `CacheKind::Bank`
/// bytes releasing on `PoolClass::Records(0)` and a partial-block shrink returns
/// fewer whole blocks than yielded, reconciling `PoolClass::Records(0)` clears the
/// residual `releasing`/`shed` so `active_shrink` returns to `false` and `peak_rise`
/// decays smoothly instead of freezing bank growth permanently.
#[test]
fn reconcile_pool_releasing_for_records_unblocks_peak_rise_decay() {
    let (_scope, ledger, pools) = host();
    let start = Instant::now();
    let t0 = start + Duration::from_secs(1);
    ledger.read(ledger.sampled(t0), device(16 * GB, 12 * GB));

    let bank = ledger
        .cached_with(CacheKind::Bank, 4 * GB, Reclaim::Unbacked)
        .expect("4 GiB bank fits");
    // Baseline reading with 4 GiB bank allocated and 4 GiB others (`16 - 4 - 4 = 8 GiB` free).
    let t1 = start + Duration::from_secs(2);
    ledger.read(ledger.sampled(t1), device(16 * GB, 8 * GB));
    // Spike `others` by 2 GiB (`4 GiB -> 6 GiB`, so `6 GiB` free) -> `peak_rise == 2 GiB`.
    let t2 = start + Duration::from_secs(3);
    ledger.read(ledger.sampled(t2), device(16 * GB, 6 * GB));
    assert_eq!(ledger.estimate().peak_guarantee(), 2 * GB);

    // Yield 2 GiB of Bank via `InFlight` relief, putting 2 GiB into Records(0) releasing,
    // then return only 1 GiB of whole blocks (leaving 1 GiB fragmented in partially occupied blocks).
    let plan = ledger
        .plan_relief(2 * GB, Relief::CacheOnly, Frees::Room)
        .expect("bank covers 2 GiB relief");
    let _owed = ledger.change(|keeping| ledger.execute(&keeping.claims(), plan, ReliefBoundary::InFlight));
    ledger.change(|_| {
        pools.records.freed(&pools.records.change(), GB, Pageable);
    });
    assert_eq!(ledger.pool_releasing(PoolClass::Records(0)), GB);
    assert_eq!(ledger.estimate().releasing(), GB);

    // Reconcile the unreturnable residual releasing bytes on Records(0):
    // `releasing` and `shed` drop to 0 while preserving total `allocated`.
    let alloc_before = ledger.estimate().allocated();
    assert_eq!(ledger.reconcile_pool_releasing(PoolClass::Records(0)), GB);
    assert_eq!(ledger.pool_releasing(PoolClass::Records(0)), 0);
    assert_eq!(ledger.estimate().releasing(), 0);
    assert_eq!(ledger.estimate().shed(), 0);
    assert_eq!(ledger.estimate().allocated(), alloc_before);

    // With `releasing == 0` (`active_shrink == false`), calm readings decay `peak_rise`
    // smoothly toward 0 instead of freezing at 2 GiB forever.
    for sec in 4..=34 {
        let t = start + Duration::from_secs(sec);
        ledger.read(ledger.sampled(t), device(16 * GB, 9 * GB));
    }
    assert!(
        ledger.estimate().peak_guarantee() < 256 * (1 << 20),
        "peak_rise must decay once Records(0) releasing is reconciled, still {}",
        ledger.estimate().peak_guarantee()
    );

    ledger.change(|_| {
        let alloc = ledger.estimate().allocated();
        if alloc > 0 {
            pools.records.freed(&pools.records.change(), alloc, Pageable);
        }
        drop(bank);
    });
}

/// Regression: inserting `CacheKind::Prefix` into spare granules of a
/// multi-granule state pool block pinned by an active request (or holding an
/// unbacked prefix over an existing pool block) must never fabricate phantom
/// room in `yielding_cache()` / `hold_room()` / `grow_room()`, whereas a
/// backed prefix alongside an idle logical `RequestSlot` remains fully
/// releasable because shrinking an idle `StateStore` returns the whole block.
#[test]
fn releasable_prefix_respects_pinned_multi_granule_state_pool_block_floor() {
    const MIB: u64 = 1 << 20;
    let (_scope, ledger, pools) = host();
    let start = Instant::now();
    ledger.read(ledger.sampled(start), device(8 * GB, 8 * GB));

    // `host()` opens `HistoryState` with `block = 1 GB`. Back 1 whole 1 GiB
    // block and hold a 256 MiB logical `RequestSlot`, leaving 768 MiB of
    // `HistoryState` spare inside that 1 GiB block.
    let slot = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::RequestSlot, 256 * MIB))
        .expect("request slot fits");
    ledger
        .change(|_| pools.state.take(&pools.state.change(), GB, Pageable))
        .expect("1 GiB state block allocates");
    let bank = ledger
        .cached_with(CacheKind::Bank, GB, Reclaim::Unbacked)
        .expect("1 GiB bank fits");
    bank.value(Value::per_byte(10.0, NonZeroU64::new(GB).unwrap()));
    ledger.read(ledger.sampled(start + Duration::from_secs(1)), device(8 * GB, 6 * GB));

    let before = ledger.estimate();
    assert_eq!(before.cache_of(CacheKind::Spare), 768 * MIB);
    assert_eq!(before.releasable_prefix(), 0);
    let hold_before = before.hold_room();
    let grow_before = before.grow_room();

    // 1. An unbacked 512 MiB cold Prefix cannot shrink `pool.allocated`, so
    //    `releasable_prefix() == 0` and `hold_room()` / `grow_room()` stay
    //    strictly monotonic (never increase!).
    let small_prefix = ledger
        .cache(CacheKind::Prefix, 512 * MIB, Reclaim::Unbacked)
        .expect("512 MiB prefix fits inside state block");
    small_prefix.value(Value::per_byte(0.001, NonZeroU64::new(512 * MIB).unwrap()));
    let with_small = ledger.estimate();
    assert!(with_small.prefix_yields_to_bank());
    assert_eq!(with_small.cache_of(CacheKind::Spare), 256 * MIB);
    assert_eq!(with_small.releasable_prefix(), 0);
    assert_eq!(with_small.hold_room(), hold_before);
    assert_eq!(with_small.grow_room(), grow_before);
    drop(small_prefix);

    // 2. An unbacked 2 GiB cold Prefix spills 1280 MiB past the 1 GiB block:
    //    only the 1280 MiB above `pool.allocated` is releasable.
    let large_prefix = ledger
        .cache(CacheKind::Prefix, 2 * GB, Reclaim::Unbacked)
        .expect("2 GiB prefix fits");
    large_prefix.value(Value::per_byte(0.001, NonZeroU64::new(2 * GB).unwrap()));
    let with_large = ledger.estimate();
    assert!(with_large.prefix_yields_to_bank());
    assert_eq!(with_large.cache_of(CacheKind::Spare), 0);
    assert_eq!(with_large.releasable_prefix(), 1280 * MIB);
    assert_eq!(with_large.hold_room(), hold_before);
    assert_eq!(with_large.grow_room(), grow_before);
    drop(large_prefix);

    // 3. A `Reclaim::Backed` 512 MiB Prefix alongside an idle logical
    //    `RequestSlot` (0 active requests) IS releasable because evicting it
    //    and shrinking the idle `StateStore` returns the entire 1 GiB block;
    //    once an active `Request` pins slabs in that block, `releasable_prefix`
    //    drops back to 0.
    let prefix_reclaimer = LocalReclaimer::new(|_need, _boundary| Ok(ReclaimOutcome::AtFloor));
    let backed_prefix = ledger
        .cache(
            CacheKind::Prefix,
            512 * MIB,
            Reclaim::Backed(Arc::downgrade(&prefix_reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
        )
        .expect("backed 512 MiB prefix fits");
    backed_prefix.value(Value::per_byte(0.001, NonZeroU64::new(512 * MIB).unwrap()));
    assert_eq!(
        ledger.estimate().releasable_prefix(),
        512 * MIB,
        "backed Prefix alongside idle logical RequestSlot can return its emptied block"
    );
    let active_req = ledger
        .change(|keeping| ledger.reserve(&keeping.claims(), &slot, RequestId(1), 1))
        .expect("active request fits");
    assert_eq!(
        ledger.estimate().releasable_prefix(),
        0,
        "active Request physically pins the 1 GiB block, preventing 512 MiB Prefix from freeing bytes"
    );

    ledger.change(|_| {
        drop(active_req);
        drop(backed_prefix);
        drop(bank);
        drop(slot);
        pools.state.freed(&pools.state.change(), GB, Pageable);
        pools.records.freed(&pools.records.change(), GB, Pageable);
    });
}

/// Regression test: `Entry::take_unclaimed` on a device's own `CommittedKind::Device`
/// entry must admit strictly from unclaimed free room (`free - guarantee`,
/// bounded by `budget - held_now - credited`), never logically yielding
/// `CacheKind::Bank` and never consuming `allocatable` reserved for an
/// unallocated `CommittedKind::GroupClass` claim.
#[test]
fn take_unclaimed_never_yields_bank_or_starves_committed_group_class_claim() {
    const MIB: u64 = 1 << 20;
    let (_scope, ledger, _pools) = host();
    let mut clock = Clock::new();
    let total = 32 * GB;
    read(&ledger, &mut clock, total, total, None);
    let own = seismic::memory::Store::own(&ledger);

    // Resident load (5 GiB) + elastic Bank (25 GiB + 500 MiB) + GroupClass
    // committed claim (1 GiB + 514 MiB), leaving only 10 MiB genuinely
    // unclaimed free room while `allocatable` is `1 GiB + 524 MiB`.
    let load_bytes = 5 * GB;
    let load = commit(&ledger, load_bytes);

    let bank_bytes = 25 * GB + 500 * MIB;
    let bank = ledger.cached(CacheKind::Bank, bank_bytes).expect("bank fits");

    let group_bytes = GB + 514 * MIB;
    let group = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, group_bytes))
        .expect("group claim fits");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), bank_bytes);
    assert_eq!(ledger.estimate().free(), 10 * MIB);
    assert_eq!(ledger.estimate().allocatable(), group_bytes + 10 * MIB);

    // Speculative 128 MiB slack on `own` via `take_unclaimed` MUST be refused
    // with `available == 10 MiB` — neither yielding `CacheKind::Bank` nor
    // stealing `allocatable` from `group`.
    let refused = ledger
        .change(|_| own.take_unclaimed(&own.change(), 128 * MIB, Pageable))
        .expect_err("speculative 128 MiB slack must not steal GroupClass room or yield Bank");
    assert_eq!(refused.available, 10 * MIB);
    assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), bank_bytes);

    // Stepping down to 8 MiB slack succeeds strictly within the 10 MiB
    // unclaimed room, and `group` still allocates 100% of its committed claim
    // (including a final 300 MiB buffer) with zero refusals.
    let slack = ledger
        .change(|_| seismic::memory::Charge::take_unclaimed(&own.change(), &own, 8 * MIB, Pageable))
        .expect("8 MiB fits unclaimed room");
    assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), bank_bytes);

    let first_part = group_bytes - 300 * MIB;
    let c1 = ledger
        .change(|_| seismic::memory::Charge::take(&group.entry().change(), &group.entry(), first_part, Pageable))
        .expect("first GroupClass allocations fit");
    let c2 = ledger
        .change(|_| seismic::memory::Charge::take(&group.entry().change(), &group.entry(), 300 * MIB, Pageable))
        .expect("final 300 MiB GroupClass buffer must not be starved by block slack");

    ledger.change(|_| {
        drop(c2);
        drop(c1);
        drop(slack);
        drop(group);
        drop(bank);
        load.entry().freed(&load.entry().change(), load_bytes, Pageable);
        drop(load);
    });
}

/// Regression: `Ledger::cache_in_pool(CacheKind::Prefix, PoolClass::HistoryState, ...)`
/// (used by `StateSlabs::settle`) may freely occupy already-allocated spare
/// granules of its own state pool, but any excess beyond pool spare MUST stay
/// strictly within `bank_free()` — never raiding the discrete `cache_reserve`
/// band (`budget() - bank_budget()`), which would inflate `held()` above
/// physical `allocated()` and trigger sawtooth bank eviction.
#[test]
fn cache_in_pool_prefix_respects_bank_budget_without_raiding_reserve() {
    const MIB: u64 = 1 << 20;
    const VRAM: u64 = 24 * GB;
    const RESERVE: u64 = 512 * MIB;

    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device(VRAM, VRAM, NOW)
            .with_cache_reserve(RESERVE)
            .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::Fixed),
    );
    let bank_budget = ledger.estimate().bank_budget();
    assert_eq!(bank_budget, VRAM - RESERVE);

    // Physically allocate one 1 GiB state pool block (`HistoryState`), holding
    // a 512 MiB `RequestSlot` inside it so 512 MiB remains as spare granules.
    ledger.change(|_| {
        pools.state.took(&pools.state.change(), GB, Pageable);
    });
    let slot = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::RequestSlot, 512 * MIB))
        .expect("RequestSlot fits in HistoryState pool");
    let bank_bytes = bank_budget - GB;
    let bank = ledger
        .cache(CacheKind::Bank, bank_bytes, Reclaim::Unbacked)
        .expect("bank fills up to bank_budget");
    assert_eq!(ledger.estimate().bank_free(), 0);
    assert_eq!(ledger.estimate().free(), RESERVE);

    // 1. Prefix fitting inside the state pool's already-allocated 512 MiB spare
    //    granules admits cleanly even when `bank_free == 0`, with zero change
    //    to `held()`!
    let p1 = ledger
        .cache_in_pool(CacheKind::Prefix, PoolClass::HistoryState, 512 * MIB, Reclaim::Unbacked)
        .expect("prefix within spare pool granules must admit even when bank_free == 0");
    assert_eq!(ledger.estimate().held(), bank_budget);
    assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), 512 * MIB);

    // 2. Additional prefix exceeding spare pool granules when `bank_free == 0`
    //    MUST be refused instead of raiding the 512 MiB `budget - bank_budget`
    //    CUDA reserve band.
    assert!(
        ledger
            .cache_in_pool(CacheKind::Prefix, PoolClass::HistoryState, 160 * MIB, Reclaim::Unbacked)
            .is_err(),
        "cache_in_pool(Prefix) beyond pool spare must not raid budget - bank_budget reserve"
    );
    assert_eq!(ledger.estimate().held(), bank_budget);
    assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), 512 * MIB);

    ledger.change(|_| {
        drop(p1);
        drop(bank);
        drop(slot);
        pools.state.freed(&pools.state.change(), GB, Pageable);
    });
}

/// Issue #421 regression: on a discrete GPU's `HostRam` ledger, `CacheKind::Table`
/// holds pageable `HostOverflow` (`HostOverflowReclaimer`). When driver host
/// aperture (e.g. Vulkan GTT) frees room and pinned `HostTier` expands via
/// `Ledger::backing_pinned`, `admit_records_backing` must synchronously reclaim
/// `CacheKind::Table` instead of returning `Short` / stranding `HostTier` in
/// `BankStep::Deferred`.
#[test]
fn backing_pinned_reclaims_host_overflow_table_cache_synchronously() {
    use crate::experts::overflow::{HostOverflow, HostOverflowReclaimer};

    let scope = Ledgers::new();
    let total = 16 * GB;
    let grant = DeviceGrant::Own {
        capacity: 12 * GB,
        free: 12 * GB,
        cache_reserve: 0,
        reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy::Fixed,
    };
    let sample = Sample::scripted(scope.changes(), host_sample(total, 10 * GB));
    let (ledgers, _) = DeviceLedgers::discrete_in(&scope, shape()).read_granted(&sample, grant);
    let host = ledgers.host();
    let _pool = host.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(GB).unwrap());
    // Re-read after opening the records pool so `pinned_reserve` reflects the 2 GiB OS
    // working-set reserve (16 GiB RAM, applied_floor=0) + 1 GiB block unit -> 7 GiB pinned_budget.
    ledgers.read_granted(&Sample::scripted(scope.changes(), host_sample(total, 10 * GB)), grant);
    assert_eq!(host.estimate().pinned_budget(), 7 * GB);

    // Fill 4 GiB with pinned HostTier (`CacheKind::Bank`) and the remaining
    // ~3 GiB of `pinned_budget()` (8 GiB - 1 GiB unit = 7 GiB) with pageable
    // `HostOverflow` (`CacheKind::Table`, `Reclaim::Backed`).
    let pinned_claim = host
        .change(|keeping| host.backing_pinned(&keeping.claims(), 4 * GB))
        .expect("4 GiB pinned HostTier fits");
    let pinned_bank = pinned_claim.into_backed_cache(CacheKind::Bank, Reclaim::Unbacked);

    let ov = Arc::new(HostOverflow::new(&[3], &[0], &[GB]));
    ov.set_capacities(&[3]);
    let reclaimer = Arc::new(HostOverflowReclaimer::new(ov.clone()));
    let dyn_reclaimer: Arc<dyn CacheReclaimer> = reclaimer.clone();
    let overflow_cached = host
        .cache(CacheKind::Table, 3 * GB, Reclaim::Backed(Arc::downgrade(&dyn_reclaimer)))
        .expect("3 GiB pageable HostOverflow fits");
    reclaimer.attach_claim(overflow_cached);
    assert_eq!(host.estimate().pinned_free(), 0);
    assert_eq!(host.estimate().cache_of(CacheKind::Table), 3 * GB);

    // Pinned HostTier expands by 2 GiB into newly freed Vulkan GTT aperture:
    // `backing_pinned` must synchronously shrink HostOverflow from 3 GiB to 1 GiB.
    let grow_claim = host
        .change(|keeping| host.backing_pinned(&keeping.claims(), 2 * GB))
        .expect("backing_pinned must reclaim pageable HostOverflow (CacheKind::Table)");
    assert_eq!(ov.capacity_bytes(), GB, "HostOverflow must yield 2 GiB synchronously");
    assert_eq!(host.estimate().cache_of(CacheKind::Table), GB);

    reclaimer.release_claim();
    host.change(|_| {
        drop(grow_claim);
        drop(pinned_bank);
    });
}

/// Regression (#556): `Ledger::cache_up_to_in_pool` (used by `StateSlabs::settle`)
/// must transfer already-allocated pool spare granules into `CacheKind::Prefix`
/// even when the total requested `referenced` bytes exceed `spare_of + bank_free`
/// (e.g. when `RequestSlot` overlaps `referenced` and `bank_free == 0`), instead
/// of failing all-or-nothing and stranding prefix slabs in `Holding::Pool` as
/// un-reclaimable `CacheKind::Spare`.
#[test]
fn cache_up_to_in_pool_transfers_spare_granules_without_stranding_prefix() {
    const MIB: u64 = 1 << 20;
    const VRAM: u64 = 24 * GB;
    const RESERVE: u64 = 512 * MIB;

    let (_scope, ledger, pools) = host();
    let mut clock = Clock::new();
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device(VRAM, VRAM, NOW)
            .with_cache_reserve(RESERVE)
            .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::Fixed),
    );
    let bank_budget = ledger.estimate().bank_budget();

    // Physically allocate 1 GiB in `HistoryState` with a 256 MiB `RequestSlot`,
    // leaving 768 MiB as `Holding::Pool(HistoryState)` spare granules, while
    // `bank` fills the rest of `bank_budget` so `bank_free() == 0`.
    ledger.change(|_| {
        pools.state.took(&pools.state.change(), GB, Pageable);
    });
    let slot = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::RequestSlot, 256 * MIB))
        .expect("RequestSlot fits");
    let bank = ledger
        .cache(CacheKind::Bank, bank_budget - GB, Reclaim::Unbacked)
        .expect("bank fills up to bank_budget");
    assert_eq!(ledger.estimate().bank_free(), 0);
    assert_eq!(ledger.estimate().cache_of(CacheKind::Spare), 768 * MIB);

    // Asking for the full 1 GiB of `referenced` prefix slabs in one call MUST
    // clamp to the 768 MiB of already-allocated `spare_of(HistoryState)`
    // (preserving `held == bank_budget`) rather than returning `None` and
    // leaving 768 MiB stranded in `CacheKind::Spare`.
    let prefix = ledger
        .cache_up_to_in_pool(CacheKind::Prefix, PoolClass::HistoryState, GB, Reclaim::Unbacked)
        .expect("cache_up_to_in_pool must admit already-allocated spare granules");
    assert_eq!(prefix.bytes(), 768 * MIB);
    assert_eq!(ledger.estimate().held(), bank_budget);
    assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), 768 * MIB);
    assert_eq!(ledger.estimate().cache_of(CacheKind::Spare), 0);

    // Calling again when `spare == 0 && bank_free == 0` admits 0 without
    // raiding the `budget - bank_budget` reserve band.
    assert!(ledger
        .cache_up_to_in_pool(CacheKind::Prefix, PoolClass::HistoryState, 256 * MIB, Reclaim::Unbacked)
        .is_none());
    assert_eq!(ledger.estimate().held(), bank_budget);

    ledger.change(|_| {
        drop(prefix);
        drop(bank);
        drop(slot);
        pools.state.freed(&pools.state.change(), GB, Pageable);
    });
}

/// Issue #568 follow-up (Strix Halo Windows 11, 128 GiB RAM, AMD VGM = 64 GiB):
/// `heap0` host-visible 37.22 GiB (budget 35.35 GiB) + `heap1` device-local 74.43 GiB
/// (budget 70.71 GiB) minus ~6.2 GiB `dwm.exe`.
///
/// Once the 64 GiB dedicated carve-out is full (leaving only `1 GiB` of Vulkan
/// grant headroom and `1 GiB` of Windows `ullAvailPhys`), `Reading::with_dedicated`
/// MUST NOT add the entire 64 GiB carve-out back into `supply` / `immediate_supply`:
/// - `others` must still reflect Windows OS + `dwm.exe` instead of collapsing to 0;
/// - `live_uma_bank_headroom` must drop to 0 instead of seeing +64 GiB of phantom
///   immediate supply and allowing bank growth to slam into `Vulkan allocation refused`.
#[test]
fn strix_halo_win11_vgm_64gb_dedicated_exhaustion_preserves_others_and_stops_phantom_growth() {
    use crate::memory::supply::windows_uma_bank_reserve;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let heap0_bytes: u64 = 39_964_672_000; // 37.22 GiB
    let heap1_bytes: u64 = 79_918_604_288; // 74.43 GiB
    let capacity: u64 = heap0_bytes + heap1_bytes; // 111.65 GiB
    let windows_total_phys: u64 = 64 * GIB;
    let dedicated_vgm: u64 = 64 * GIB;
    let reserve_128 = windows_uma_bank_reserve(windows_total_phys + dedicated_vgm);
    assert_eq!(reserve_128, 2 * GIB);

    let (_scope, ledger, _pools) = host();
    let mut clock = Clock::new();
    let t0 = clock.next();
    let win_sample = |at, avail_phys: u64| seismic::HostSample {
        at,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        supply: seismic::Supply {
            free_beyond_target: i64::try_from(avail_phys).unwrap(),
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 0,
        wired: None,
        ..host_sample(windows_total_phys, 0)
    };

    // Initial idle reading: Windows OS uses 18 GiB (46 GiB free), dwm.exe uses 6.2 GiB on heap1.
    let idle_left: u64 = 99 * GIB;
    ledger.read(
        ledger.sampled(t0),
        Reading::host_budget(&win_sample(t0, 46 * GIB), capacity, idle_left)
            .with_dedicated(dedicated_vgm)
            .with_cache_reserve(reserve_128),
    );

    // Model + bank allocate 64 GiB on heap1 (dedicated full!) + 30 GiB on heap0
    // (shared Windows RAM), leaving 16 GiB of Windows `ullAvailPhys` and 5 GiB of
    // Vulkan grant headroom (after dwm.exe's 6.2 GiB).
    let _loaded = commit(&ledger, 94 * GIB);
    let t1 = t0 + Duration::from_secs(5);
    ledger.read(
        ledger.sampled(t1),
        Reading::host_budget(&win_sample(t1, 16 * GIB), capacity, 5 * GIB)
            .with_dedicated(dedicated_vgm)
            .with_cache_reserve(reserve_128),
    );
    let est1 = ledger.estimate();
    assert!(
        est1.others() >= 10 * GIB,
        "Windows OS + dwm.exe occupancy must NOT be erased to 0 once dedicated VGM is allocated; got others={}",
        est1.others()
    );

    // Now simulate heap0 & Windows RAM tightening to 1 GiB free while grant headroom
    // is only 1 GiB (below 2 GiB cache_reserve + 1 GiB unit): `live_uma_bank_headroom`
    // MUST return 0, never adding +64 GiB of phantom dedicated supply.
    let t2 = t1 + Duration::from_secs(5);
    ledger.read(
        ledger.sampled(t2),
        Reading::host_budget(&win_sample(t2, GIB), capacity, GIB)
            .with_dedicated(dedicated_vgm)
            .with_cache_reserve(reserve_128),
    );
    let est2 = ledger.estimate();
    let live = est2.live_uma_bank_headroom(&win_sample(t2, GIB), 2 * GIB, 0, 0);
    assert_eq!(
        live, 0,
        "live_uma_bank_headroom must be 0 when dedicated VGM is exhausted and only 1 GiB Windows RAM remains, got {live}"
    );

    // Even if `self.read.grant` were stale at 10 GiB while fresh `ullAvailPhys` just
    // collapsed to 1 GiB after dedicated VGM was already exhausted (left = 1 GiB at read),
    // fresh `immediate_supply` must NOT add +64 GiB phantom dedicated RAM.
    assert!(
        est2.unwired_uma_import_room(2 * GIB, 0) < 256 * MIB,
        "unwired_uma_import_room must not admit another 256 MiB block when only 1 GiB remains"
    );

    // Live per-block Vulkan grant guard (`live_uma_bank_headroom_with_grant`):
    // 1. Cross-heap fragmentation (`heap1 = 180 MiB`, `heap0 = 180 MiB` -> `left = 360 MiB`,
    //    `max_block_left = 180 MiB`) on a healthy estimate MUST stop a 256 MiB block.
    let frag_grant = seismic::memory::Grant {
        left: 360 * MIB,
        device_local_left: Some(180 * MIB),
        max_block_left: Some(180 * MIB),
    };
    let frag_live = est1.live_uma_bank_headroom_with_grant(
        &win_sample(t1, 16 * GIB),
        Some(frag_grant),
        0,
        0,
        0,
    );
    assert!(
        frag_live < 256 * MIB,
        "cross-heap fragmentation (max_block_left = 180 MiB) must stop a 256 MiB bank block, got {frag_live}"
    );

    // 2. Mid-growth WDDM budget snapback (`dwm.exe` 6.2 GiB) dropping live Vulkan grant
    //    `left` to 1 GiB and `device_local_left` to 0 MUST immediately stop growth to 0
    //    even while `est1`'s earlier `self.read.grant` was still 5 GiB above committed.
    let snapped_grant = seismic::memory::Grant {
        left: GIB,
        device_local_left: Some(0),
        max_block_left: Some(GIB),
    };
    let snapped_live = est1.live_uma_bank_headroom_with_grant(
        &win_sample(t1, 16 * GIB),
        Some(snapped_grant),
        2 * GIB,
        0,
        0,
    );
    assert_eq!(
        snapped_live, 0,
        "mid-growth WDDM budget snapback must immediately stop bank growth with 0 overshoot, got {snapped_live}"
    );
}

#[test]
fn releasable_state_spare_and_prefix_unlocked_spare_conserve_state_pool_blocks() {
    const MIB: u64 = 1 << 20;
    let (_scope, ledger, pools) = host();
    let start = Instant::now();
    ledger.read(ledger.sampled(start), device(8 * GB, 8 * GB));

    let bank = ledger
        .cached_with(CacheKind::Bank, GB, Reclaim::Unbacked)
        .expect("1 GiB bank fits");
    bank.value(Value::per_byte(10.0, NonZeroU64::new(GB).unwrap()));
    ledger.read(ledger.sampled(start + Duration::from_secs(1)), device(8 * GB, 7 * GB));

    // Back 1 whole 1 GiB `HistoryState` pool block with backed `Spare` and `Prefix`
    // reclaimers (matching production `StateSlabs`).
    ledger
        .change(|_| pools.state.take(&pools.state.change(), GB, Pageable))
        .expect("1 GiB state block allocates");
    let spare_reclaimer = LocalReclaimer::new(|_need, _boundary| Ok(ReclaimOutcome::AtFloor));
    let prefix_reclaimer = LocalReclaimer::new(|_need, _boundary| Ok(ReclaimOutcome::AtFloor));

    // 1. With 0 active requests and 0 Prefix, a 1 GiB backed `Spare` block is
    //    immediately releasable via `releasable_spare()`.
    let backed_spare_full = ledger
        .cache(
            CacheKind::Spare,
            GB,
            Reclaim::Backed(Arc::downgrade(&spare_reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
        )
        .expect("backed 1 GiB spare fits");
    let est_spare = ledger.estimate();
    assert_eq!(est_spare.releasable_spare(), GB);
    assert_eq!(est_spare.releasable_prefix(), 0);
    assert_eq!(est_spare.prefix_unlocked_spare(), 0);
    drop(backed_spare_full);

    // 2. Split the 1 GiB block into 256 MiB backed `Prefix` + 768 MiB backed `Spare`
    //    with 0 active requests: `Spare` alone cannot free the block (`releasable_spare == 0`),
    //    `releasable_prefix == 256 MiB`, and evicting `Prefix` unlocks the remaining
    //    `768 MiB` (`prefix_unlocked_spare == 768 MiB`), totaling exactly `1 GiB` with
    //    zero double-counting.
    let backed_prefix = ledger
        .cache(
            CacheKind::Prefix,
            256 * MIB,
            Reclaim::Backed(Arc::downgrade(&prefix_reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
        )
        .expect("backed 256 MiB prefix fits");
    backed_prefix.value(Value::per_byte(0.001, NonZeroU64::new(256 * MIB).unwrap()));
    let backed_spare = ledger
        .cache(
            CacheKind::Spare,
            768 * MIB,
            Reclaim::Backed(Arc::downgrade(&spare_reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
        )
        .expect("backed 768 MiB spare fits");
    let est_both = ledger.estimate();
    assert!(est_both.prefix_yields_to_bank());
    assert_eq!(est_both.releasable_spare(), 0);
    assert_eq!(est_both.releasable_prefix(), 256 * MIB);
    assert_eq!(est_both.prefix_unlocked_spare(), 768 * MIB);
    assert_eq!(est_both.yielding_cache(), GB);

    ledger.change(|_| {
        drop(backed_spare);
        drop(backed_prefix);
        drop(bank);
    });
}

/// Regression for #620 (Symptom B):
/// 1. Mandatory request-state reservation (`reserve` / `extend` via `reclaim_and_draw`)
///    must NOT be blocked by transient `others` jitter (`guarantee`) or an elastic-cache
///    `Boundary::cap`.
/// 2. When a request-state reservation genuinely exceeds `min(capacity, user_cap)` even
///    with all reclaimable valued cache freed, `Short::scope` reports
///    `RefusalScope::Structural { available }` including reclaimable cache, and
///    `CapacityError::from_short` marks `is_structural() == true`.
/// 3. When a request-state reservation fits structurally under `min(capacity, user_cap)`
///    but is pinched by live OS supply (`others`), `Short::scope` reports
///    `RefusalScope::Live { available }` (`is_structural() == false`).
#[test]
fn issue_620_reserve_bypasses_guarantee_and_cap_and_classifies_structural_vs_live() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    let page = page_rows();
    let page_bytes = shape().state_bytes(page);

    // 64 GB host with 8 GB user_cap (`structural_budget = 8 GB`):
    let total = 64 * GB;
    let user_cap = 8 * GB;
    let mut sample_at = |supply: u64, harm_machine: u64, cap_user: Option<u64>| {
        let at = clock.next();
        let r = Reading::host(&seismic::HostSample {
            at,
            page_bytes: 4096,
            total,
            supply: seismic::Supply {
                free_beyond_target: i64::try_from(supply).unwrap(),
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at, lag: Duration::ZERO },
            cold: seismic::ColdPages { machine: 4 * GB, own: Some(0) },
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: Some(seismic::Harm { machine: harm_machine, own: 0 }),
            pressure: None,
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: cap_user,
            commit_headroom: None,
        });
        ledger.read(ledger.sampled(at), r);
    };

    // Baseline: 20 GB free -> live_budget = min(20 GB, 8 GB) = 8 GB.
    sample_at(20 * GB, 0, Some(user_cap));
    let _weights = commit(&ledger, 5 * GB);
    let request_slot = slot(&ledger, 1); // 1 page in RequestSlot
    // Hold 2 GB of valued Bank cache -> held = 5 GB + 1 page + 2 GB (~7 GB).
    let _bank = ledger.cached(CacheKind::Bank, 2 * GB).expect("bank cache fits");
    // Establish a clean post-allocation shown reading so the next external drop
    // is judged as a competing `others` rise (`guarantee > 0`).
    sample_at(15 * GB, 0, Some(user_cap));

    // 1. Trigger a transient `others` rise (`guarantee = 1.5 GB` > free room ~1 GB).
    sample_at(13 * GB + 500_000_000, 0, Some(user_cap));
    let est = ledger.estimate();
    assert!(est.guarantee() >= GB, "transient others rise produced non-zero guarantee: {}", est.guarantee());
    assert!(est.budget() == user_cap, "live budget is still 8 GB");

    // Request needing 2 pages (~1 page past RequestSlot) fits inside free room (~1 GB)
    // and MUST succeed despite `guarantee > free`.
    let req_ok = ledger
        .change(|keeping| ledger.reserve(&keeping.claims(), &request_slot, RequestId(1), 2 * page))
        .expect("mandatory request state must not be refused by transient guarantee");
    drop(req_ok);

    // 2. Structural overflow: ask for 4 GB of state (exceeds 8 GB user_cap - 5 GB committed = 3 GB,
    //    even if the 2 GB Bank cache were completely freed).
    let structural_pages = (4 * GB).div_ceil(page_bytes);
    let structural_err = match ledger.change(|keeping| {
        ledger.reserve(&keeping.claims(), &request_slot, RequestId(2), structural_pages * page)
    }) {
        Ok(_) => panic!("4 GB state past 8 GB cap with 5 GB committed is structurally impossible"),
        Err(err) => err,
    };
    let expected_structural_avail = user_cap - 5 * GB;
    match structural_err.scope {
        Some(super::RefusalScope::Structural { available }) => {
            assert_eq!(
                available, expected_structural_avail,
                "structural available must include the 2 GB reclaimable Bank cache"
            );
        }
        other => panic!("expected RefusalScope::Structural, got {other:?}"),
    }
    let cap_structural = crate::CapacityError::from_short(crate::ResourceKind::RequestState, &structural_err);
    assert!(cap_structural.is_structural());
    assert_eq!(cap_structural.available, expected_structural_avail);

    // 3. Transient live OS pinch: live supply drops to 500 MB free (`in_use + supply = 5.5 GB < 8 GB user_cap`),
    //    request asks for 1 GB (fits structurally inside 3 GB, fails live supply 5.5 - 5 = 0.5 GB).
    drop(_bank);
    sample_at(500_000_000, 0, Some(user_cap));
    let live_pages = GB.div_ceil(page_bytes);
    let live_err = match ledger.change(|keeping| {
        ledger.reserve(&keeping.claims(), &request_slot, RequestId(3), live_pages * page)
    }) {
        Ok(_) => panic!("1 GB state fails when live supply only leaves 500 MB above 5 GB committed"),
        Err(err) => err,
    };
    match live_err.scope {
        Some(super::RefusalScope::Live { available }) => {
            assert!(
                available >= 490_000_000 && available <= 510_000_000,
                "live available should reflect ~500 MB live room, got {available}"
            );
        }
        other => panic!("expected RefusalScope::Live, got {other:?}"),
    }
    let cap_live = crate::CapacityError::from_short(crate::ResourceKind::RequestState, &live_err);
    assert!(!cap_live.is_structural(), "transient live pinch must NOT be marked structural");
}

/// Regression for #698 (Bug A):
/// When `Boundary::cap` is pinned at `committed` under standing OS `Warn`
/// pressure (e.g. a 16 GiB macOS desktop where immediate free RAM dipped into
/// `reclaim_band`), mandatory request-state admission (`reserve` / `extend` via
/// `reclaim_and_draw`) MUST still succeed whenever `estimate.budget()` has live
/// headroom, while optional elastic caches (`Bank` records backing, `Grant`,
/// `Prefix`/`Bank` growth) remain strictly capped at `Boundary::cap >= committed`.
#[test]
fn issue_698_mandatory_request_state_bypasses_boundary_cap_while_elastic_caches_stay_capped() {
    const MIB: u64 = 1 << 20;
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    let page = page_rows();
    let page_bytes = shape().state_bytes(page);

    let total = 16 * GB;
    let reclaim_band = 512 * MIB;
    let mut sample_at = |free: u64, cold_reclaimable: u64, pressure: seismic::PressureLevel| {
        let at = clock.next();
        let r = Reading::host(&seismic::HostSample {
            at,
            page_bytes: 16 * 1024,
            total,
            supply: seismic::Supply {
                free_beyond_target: i64::try_from(free).unwrap(),
                clean_cache: 0,
                cold_reclaimable,
            },
            reclaim_band,
            counted: seismic::Counted { at, lag: Duration::ZERO },
            cold: seismic::ColdPages { machine: 4 * GB, own: None },
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: Some(seismic::OwnReclaimed::NONE),
            wired: None,
            harm: Some(seismic::Harm { machine: 0, own: 0 }),
            pressure: Some(pressure),
            psi_stall_us: None,
            lag: NOW,
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        });
        ledger.read(ledger.sampled(at), r);
    };

    // Baseline healthy load: 5 GiB weights + 1-page request slot.
    sample_at(6 * GB, 2 * GB, seismic::PressureLevel::Normal);
    let _weights = commit(&ledger, 5 * GB);
    let request_slot = slot(&ledger, page_bytes);
    sample_at(6 * GB, 2 * GB, seismic::PressureLevel::Normal);

    // Standing Warn under immediate scarcity (`free = 128 MiB <= reclaim_band = 512 MiB`)
    // pins `Boundary::cap == committed`, while live `estimate.budget()` still has
    // ~2.125 GiB of headroom above `committed`.
    ledger.pressure_event();
    sample_at(128 * MIB, 2 * GB, seismic::PressureLevel::Warn);
    let est = ledger.estimate();
    assert_eq!(
        est.cap(),
        Some(est.committed()),
        "pressure event under scarcity with zero cache pins Boundary::cap at committed"
    );
    assert!(
        est.budget() >= est.committed() + 2 * GB,
        "live estimate.budget() still has >2 GiB headroom above committed"
    );

    // Optional elastic caches (`Records` backing and `Grant`) remain strictly capped by B.
    assert!(
        ledger
            .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 64 * MIB))
            .is_err(),
        "elastic Bank backing must remain refused while Boundary::cap == committed"
    );
    assert!(
        ledger
            .change(|keeping| ledger.grant(&keeping.claims(), GrantRole::Measurement, 64 * MIB))
            .is_err(),
        "optional Grant must remain refused while Boundary::cap == committed"
    );

    // Mandatory request-state reservation past `request_slot` MUST succeed
    // against live `estimate.budget()` headroom despite `Boundary::cap == committed`.
    let req = ledger
        .change(|keeping| ledger.reserve(&keeping.claims(), &request_slot, RequestId(1), 4 * page))
        .expect("mandatory request state must admit when live budget has headroom despite Boundary::cap");
    let after = ledger.estimate();
    assert!(
        after.cap().is_some_and(|cap| cap >= after.committed()),
        "Estimate::cap must stay >= committed after mandatory admission"
    );
    // Elastic cache growth remains strictly capped even after mandatory committed grew.
    assert!(
        ledger
            .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 64 * MIB))
            .is_err(),
        "elastic Bank backing must remain capped at the updated committed floor"
    );
    drop(req);
}

#[test]
fn yielding_prefix_and_bank_idle_reclaim_gate_each_state_pool_independently() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const MIB: u64 = 1 << 20;
    let (_scope, ledger, _pools) = host();
    let start = Instant::now();
    ledger.read(ledger.sampled(start), device(8 * GB, 8 * GB));

    let bank = ledger
        .cached_with(CacheKind::Bank, 2 * GB, Reclaim::Unbacked)
        .expect("bank fits");
    bank.value(Value::per_byte(2.0, NonZeroU64::new(GB).unwrap()));
    ledger.set_bank_marginal_values(None, Some(Value::per_byte(2.0, NonZeroU64::new(GB).unwrap())));

    let history_calls = Arc::new(AtomicUsize::new(0));
    let h_calls = Arc::clone(&history_calls);
    let history_reclaimer = LocalReclaimer::new(move |_need, _boundary| {
        h_calls.fetch_add(1, Ordering::SeqCst);
        Ok(ReclaimOutcome::AtFloor)
    });
    let recurrent_calls = Arc::new(AtomicUsize::new(0));
    let r_calls = Arc::clone(&recurrent_calls);
    let recurrent_reclaimer = LocalReclaimer::new(move |_need, _boundary| {
        r_calls.fetch_add(1, Ordering::SeqCst);
        Ok(ReclaimOutcome::AtFloor)
    });

    // Hot HistoryState prefix (value = 10.0/GB > Bank 2.0/GB) beside a cheap
    // RecurrentState prefix (value = 0.5/GB <= Bank 2.0/GB).
    let history_prefix = ledger
        .cache_in_pool(
            CacheKind::Prefix,
            PoolClass::HistoryState,
            2 * GB,
            Reclaim::Backed(Arc::downgrade(&history_reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
        )
        .expect("history prefix fits");
    history_prefix.value(Value::per_byte(20.0, NonZeroU64::new(2 * GB).unwrap()));

    let recurrent_prefix = ledger
        .cache_in_pool(
            CacheKind::Prefix,
            PoolClass::RecurrentState,
            256 * MIB,
            Reclaim::Backed(Arc::downgrade(&recurrent_reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
        )
        .expect("recurrent prefix fits");
    recurrent_prefix.value(Value::per_byte(0.125, NonZeroU64::new(256 * MIB).unwrap()));

    let est = ledger.estimate();
    assert_eq!(est.releasable_prefix(), 2 * GB + 256 * MIB);
    assert_eq!(
        est.yielding_cache(),
        256 * MIB,
        "yielding_cache must include ONLY the yielding RecurrentState pool, never hot HistoryState"
    );
    assert!(!ledger.pool_prefix_yields_to_bank(PoolClass::HistoryState));
    assert!(ledger.pool_prefix_yields_to_bank(PoolClass::RecurrentState));

    // BankIdle reclaim must touch ONLY RecurrentState and NEVER invoke HistoryState's reclaimer.
    let _ = ledger.reclaim_kinds(2 * GB, ReliefBoundary::BankIdle, |ck| ck == CacheKind::Prefix);
    assert_eq!(
        history_calls.load(Ordering::SeqCst),
        0,
        "BankIdle reclaim must never invoke HistoryState reclaimer when HistoryState outvalues Bank"
    );
    assert!(
        recurrent_calls.load(Ordering::SeqCst) > 0,
        "BankIdle reclaim may still invoke yielding RecurrentState reclaimer"
    );

    // Unconditional Idle reclaim (e.g. mandatory committed request admission)
    // still reaches HistoryState cleanly.
    let _ = ledger.reclaim_kinds(2 * GB, ReliefBoundary::Idle, |ck| ck == CacheKind::Prefix);
    assert!(
        history_calls.load(Ordering::SeqCst) > 0,
        "unconditional Idle reclaim must still reach HistoryState"
    );

    drop(recurrent_prefix);
    drop(history_prefix);
    drop(bank);
}

/// Issue #413 Bug #2: committed admissions (`reserve_pool_alloc`, `admit_units`,
/// `claim_at(None, ...)`) on a store with `bank_hold_ceiling() < budget()`
/// (such as Windows WDDM `WddmLocal` 1 GiB VidMm reserve) must proactively
/// reclaim backed elastic cache so `live_left` never drops below `wddm_reserve`,
/// while still admitting mandatory committed work inside `budget()` once all
/// backed cache is at floor. Also verifies `AdmitBudget::Bank` never uses
/// `own_spare` (`bank_spare`) to bypass `bank_budget()` while over ceiling.
#[test]
fn issue_413_bug2_committed_admission_preserves_wddm_reserve_and_bank_spare_cannot_bypass() {
    use std::sync::Mutex;
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 16 * GIB;
    const OTHERS: u64 = 2 * GIB;
    const BUDGET: u64 = TOTAL - OTHERS; // 14 GiB
    const WDDM_RESERVE: u64 = 1024 * MIB; // 1 GiB
    const BANK_BUDGET: u64 = BUDGET - WDDM_RESERVE; // 13 GiB
    const STATE_BLOCK: u64 = 256 * MIB;
    const BANK_BLOCK: u64 = 64 * MIB;

    let scope = Ledgers::new();
    let sample0 = Sample::scripted(scope.changes(), host_sample(64 * GIB, 32 * GIB));
    let (ledgers, _) = DeviceLedgers::discrete_in(&scope, shape()).read_granted(
        &sample0,
        DeviceGrant::Own {
            capacity: TOTAL,
            free: BUDGET,
            cache_reserve: WDDM_RESERVE,
            reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal,
        },
    );
    let ledger = ledgers.device().clone();
    let t0 = Instant::now();
    let read_wddm = |at: Instant| {
        let alloc = ledger.estimate().allocated();
        ledger.read(
            ledger.sampled(at),
            Reading::device(TOTAL, BUDGET.saturating_sub(alloc), NOW)
                .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
        );
    };
    read_wddm(t0);
    assert_eq!(ledger.estimate().budget(), BUDGET);
    assert_eq!(ledger.estimate().bank_budget(), BANK_BUDGET);

    let history_pool = ledger
        .pool_block(PoolClass::HistoryState, NonZeroU64::new(STATE_BLOCK).unwrap())
        .blocks;
    let records_pool = ledger
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BANK_BLOCK).unwrap())
        .blocks;

    // 1. Committed baseline (4 GiB) + backed expert bank (8.5 GiB) + 448 MiB
    //    records-pool `bank_spare` -> allocated = 12.9375 GiB (64 MiB below
    //    `bank_budget = 13 GiB`, `live_left = 1088 MiB >= wddm_reserve`).
    let base_committed = 4 * GIB;
    let base_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, base_committed))
        .expect("base committed fits");
    ledger
        .change(|_| base_claim.entry().take(&base_claim.entry().change(), base_committed, Pageable))
        .expect("base committed allocated");

    let initial_bank = 8 * GIB + 512 * MIB;
    let bank_spare = 448 * MIB;
    let bank_claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, initial_bank))
        .expect("bank fits");
    ledger
        .change(|_| records_pool.take(&records_pool.change(), initial_bank + bank_spare, Pageable))
        .expect("records pool allocated");

    let bank_slot: Arc<Mutex<Option<Cached>>> = Arc::new(Mutex::new(None));
    let bank_held = Arc::new(std::sync::atomic::AtomicU64::new(initial_bank));
    let bank_reclaimed = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let bank_slot_for_reclaim = Arc::clone(&bank_slot);
    let bank_held_for_reclaim = Arc::clone(&bank_held);
    let bank_reclaimed_for_reclaim = Arc::clone(&bank_reclaimed);
    let records_pool_for_reclaim = Arc::clone(&records_pool);
    let bank_reclaimer: Arc<dyn CacheReclaimer> = LocalReclaimer::new(move |need, _boundary| {
        let cur = bank_held_for_reclaim.load(Ordering::SeqCst);
        if cur == 0 {
            return Ok(ReclaimOutcome::AtFloor);
        }
        let drop_bytes = need.div_ceil(BANK_BLOCK).saturating_mul(BANK_BLOCK).min(cur);
        if drop_bytes == 0 {
            return Ok(ReclaimOutcome::AtFloor);
        }
        let next = cur - drop_bytes;
        bank_held_for_reclaim.store(next, Ordering::SeqCst);
        bank_reclaimed_for_reclaim.fetch_add(drop_bytes, Ordering::SeqCst);
        if let Some(cached) = bank_slot_for_reclaim.lock().unwrap().as_mut() {
            cached.shrink_to(next);
        }
        records_pool_for_reclaim.freed(&records_pool_for_reclaim.change(), drop_bytes, Pageable);
        Ok(ReclaimOutcome::Reclaimed(drop_bytes))
    });
    let bank_cached = bank_claim.into_backed_cache(
        CacheKind::Bank,
        Reclaim::Backed(Arc::downgrade(&bank_reclaimer)),
    );
    *bank_slot.lock().unwrap() = Some(bank_cached);
    read_wddm(t0 + Duration::from_secs(1));
    assert_eq!(ledger.estimate().bank_spare(), bank_spare);
    assert_eq!(ledger.estimate().bank_reserve_excess(), 0);

    // 2. Request 3 allocates a new 256 MiB HistoryState physical block via
    //    `reserve_pool_backing`: without proactive reserve protection, this would
    //    fit inside `budget = 14 GiB` and push `live_left` 192 MiB below
    //    `wddm_reserve = 1024 MiB`. With the fix, `reserve_pool_backing`
    //    reclaims >= 192 MiB from `BankReclaimer` BEFORE the 256 MiB block
    //    allocates so `live_left >= wddm_reserve` throughout!
    let state_backing = ledger
        .change(|keeping| ledger.reserve_pool_backing(&keeping.claims(), PoolClass::HistoryState, STATE_BLOCK))
        .expect("reserve_pool_backing succeeds");
    assert!(
        bank_reclaimed.load(Ordering::SeqCst) >= 192 * MIB,
        "reserve_pool_alloc must proactively reclaim backed bank cache before breaching wddm_reserve (reclaimed={})",
        bank_reclaimed.load(Ordering::SeqCst)
    );
    ledger
        .change(|_| history_pool.take(&history_pool.change(), STATE_BLOCK, Pageable))
        .expect("state block allocated");
    read_wddm(t0 + Duration::from_secs(2));
    assert_eq!(
        ledger.estimate().bank_reserve_excess(),
        0,
        "live_left ({}) must remain >= wddm_reserve ({WDDM_RESERVE}) after +256 MiB state block",
        ledger.estimate().supply()
    );
    assert!(
        ledger.estimate().supply() >= WDDM_RESERVE as i64,
        "WDDM live_left ({}) must stay >= wddm_reserve ({WDDM_RESERVE})",
        ledger.estimate().supply()
    );

    // 3. Request 5 16k prefill allocates 2 GiB `GroupClass` via `admit_units`:
    //    must reclaim down to `bank_hold_ceiling()` (not stop at `budget()`!).
    let unit = NonZeroU64::new(512 * MIB).unwrap();
    let (group_claim, units) = ledger.change(|keeping| {
        ledger.claim_units(&keeping.claims(), CommittedKind::GroupClass, unit, 4)
    });
    assert_eq!(units, 4, "GroupClass must still receive all 4 requested units (2 GiB)");
    ledger
        .change(|_| group_claim.entry().take(&group_claim.entry().change(), 4 * unit.get(), Pageable))
        .expect("group class allocated");
    read_wddm(t0 + Duration::from_secs(3));
    assert_eq!(
        ledger.estimate().bank_reserve_excess(),
        0,
        "admit_units must reclaim down to bank_hold_ceiling so live_left ({}) stays >= wddm_reserve ({WDDM_RESERVE})",
        ledger.estimate().supply()
    );

    // 4. Verify `AdmitBudget::Bank` (`backing(Records, ...)`) MUST NOT bypass
    //    `bank_budget()` via `own_spare` (`bank_spare`) when external pressure
    //    pushes `physical_resident() > bank_budget()` (`live_left < wddm_reserve`).
    let alloc_now = ledger.estimate().allocated();
    let tightened_left = WDDM_RESERVE - 192 * MIB; // 832 MiB < 1024 MiB
    ledger.read(
        ledger.sampled(t0 + Duration::from_secs(4)),
        Reading::device(TOTAL, tightened_left, NOW)
            .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal),
    );
    assert_eq!(ledger.estimate().bank_reserve_excess(), 192 * MIB);
    assert!(ledger.estimate().bank_spare() >= BANK_BLOCK);
    let grow_while_over = ledger.change(|keeping| {
        ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, BANK_BLOCK)
    });
    assert!(
        grow_while_over.is_err(),
        "AdmitBudget::Bank must refuse growth via own_spare while live_left < wddm_reserve (alloc={alloc_now})"
    );

    // 5. Mandatory committed claim MUST still succeed inside `budget()` once
    //    all backed cache has drained to floor (`AtFloor`), with zero false refusals.
    let big_need = ledger.estimate().free() + bank_held.load(Ordering::SeqCst) - 64 * MIB;
    let mandatory = ledger.change(|keeping| {
        ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, big_need)
    });
    assert!(
        mandatory.is_ok(),
        "mandatory committed admission inside budget() must still succeed once backed bank reaches floor"
    );

    drop(mandatory);
    drop(group_claim);
    drop(state_backing);
    drop(bank_slot.lock().unwrap().take());
    drop(base_claim);
}

/// Regression test (#413): multi-pool `bank_spare` allocated by
/// `PoolClass::Records` during elastic bank growth must never push live
/// physical residency past `bank_hold_ceiling()` (e.g. Linux CUDA 512 MiB
/// `Fixed` reserve or Windows `WddmLocal` reserve), which would otherwise
/// immediately trip `bank_reserve_excess()` and oscillate grow -> shrink.
/// Mandatory `BankFloor` (before any `CacheKind::Bank` / `Table` exists)
/// remains bounded only by full `budget()`.
#[test]
fn records_pool_elastic_block_allocation_respects_bank_hold_ceiling() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 16 * GIB;
    const RESERVE: u64 = 512 * MIB;
    const BANK_CEILING: u64 = TOTAL - RESERVE;
    const BLOCK: u64 = 64 * MIB;

    let scope = Ledgers::new();
    let sample0 = Sample::scripted(scope.changes(), host_sample(64 * GIB, 32 * GIB));
    let (ledgers, _) = DeviceLedgers::discrete_in(&scope, shape()).read_granted(
        &sample0,
        DeviceGrant::Own {
            capacity: TOTAL,
            free: TOTAL,
            cache_reserve: RESERVE,
            reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy::Fixed,
        },
    );
    let ledger = ledgers.device().clone();
    let t0 = Instant::now();
    ledger.read(
        ledger.sampled(t0),
        Reading::device(TOTAL, TOTAL, NOW)
            .with_cache_reserve(RESERVE)
            .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::Fixed),
    );
    assert_eq!(ledger.estimate().budget(), TOTAL);
    assert_eq!(ledger.estimate().bank_hold_ceiling(), BANK_CEILING);

    let records_pool = ledger
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BLOCK).unwrap())
        .blocks;

    // 1. Committed baseline + elastic bank cache + fragmented `bank_spare`
    //    sitting 128 MiB below `bank_hold_ceiling` (640 MiB below `budget`).
    let base_committed = 5 * GIB;
    let base_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, base_committed))
        .expect("base committed fits");
    ledger
        .change(|_| base_claim.entry().take(&base_claim.entry().change(), base_committed, Pageable))
        .expect("base committed allocated");

    let initial_bank = 10 * GIB;
    let initial_spare = 384 * MIB; // 5 GiB + 10 GiB + 384 MiB = 15.375 GiB (128 MiB below 15.5 GiB ceiling)
    let bank_claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, initial_bank))
        .expect("initial bank fits");
    let bank_cached = bank_claim.into_backed_cache(CacheKind::Bank, Reclaim::Unbacked);
    ledger
        .change(|_| records_pool.take(&records_pool.change(), initial_bank + initial_spare, Pageable))
        .expect("initial records blocks fit within bank_hold_ceiling");
    assert_eq!(ledger.estimate().bank_reserve_excess(), 0);
    assert_eq!(ledger.estimate().physical_resident(), BANK_CEILING - 128 * MIB);

    // 2. Grow logical bank claim via `own_spare` (succeeds with external == 0),
    //    then try to physically allocate 256 MiB of new pool blocks (fits in
    //    `budget` with 640 MiB free, but would exceed `bank_hold_ceiling` by
    //    128 MiB): MUST be refused with `available == 128 MiB` so physical
    //    residency never crosses `bank_hold_ceiling`.
    let extra_claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), PoolClass::PRIMARY_RECORDS, 128 * MIB))
        .expect("logical backing fits via own_spare");
    let extra_cached = extra_claim.into_backed_cache(CacheKind::Bank, Reclaim::Unbacked);
    let over_err = ledger
        .change(|_| records_pool.take(&records_pool.change(), 256 * MIB, Pageable))
        .expect_err("elastic records pool block past bank_hold_ceiling must be refused");
    assert_eq!(over_err.available, 128 * MIB);
    assert_eq!(ledger.estimate().bank_reserve_excess(), 0);

    // 3. A 128 MiB block that lands right at `bank_hold_ceiling` still succeeds.
    ledger
        .change(|_| records_pool.take(&records_pool.change(), 128 * MIB, Pageable))
        .expect("records block landing at bank_hold_ceiling succeeds");
    assert_eq!(ledger.estimate().physical_resident(), BANK_CEILING);
    assert_eq!(ledger.estimate().bank_reserve_excess(), 0);

    drop(extra_cached);
    drop(bank_cached);
    records_pool.freed(&records_pool.change(), initial_bank + initial_spare + 128 * MIB, Pageable);
    drop(base_claim);

    // 4. Mandatory `BankFloor` (no `CacheKind::Bank`/`Table` held) can still
    //    allocate inside the last 512 MiB of full `budget()`.
    let big_committed = TOTAL - 256 * MIB;
    let big_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, big_committed))
        .expect("big committed fits");
    ledger
        .change(|_| big_claim.entry().take(&big_claim.entry().change(), big_committed, Pageable))
        .expect("big committed allocated");
    let floor_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::BankFloor, 128 * MIB))
        .expect("mandatory bank floor fits inside budget");
    ledger
        .change(|_| records_pool.take(&records_pool.change(), 128 * MIB, Pageable))
        .expect("mandatory bank floor pool allocation is not blocked by elastic reserve");
    records_pool.freed(&records_pool.change(), 128 * MIB, Pageable);
    drop(floor_claim);
    drop(big_claim);
}

/// Regression for Apple Silicon IOGPU deferred-release lag:
/// 1. Mid-run release of wired Metal buffers returns pages to XNU immediately
///    (`free_beyond_target` rises, `others` stays flat) while `AGXAccelerator`
///    `"In use system memory"` lags 100-600 ms (M4 Pro) to multi-second (M2
///    Pro). `others_wired` must NOT absorb our own just-freed buffers 1:1
///    (eliminating the M2 Pro 226->89 self-shrink death spiral and M4 Pro
///    echo-shrink) and `accounting_violations` must stay 0.
/// 2. Once AGX flushes the released buffers, pending wired releases are
///    acknowledged so a subsequent real external GPU competitor is caught
///    immediately.
/// 3. A simultaneous own wired release and real external GPU competitor
///    immediately reports the competitor's exact wired growth.
/// 4. At startup after a dead Metal process exits (AGX stale at 22 GiB while
///    26 GiB of 32 GiB is free), physical RAM conservation (`others_wired <=
///    others`) prevents `wired_grant` and `MemoryBudget::live_status()` from
///    collapsing to 0.
#[test]
fn macos_iogpu_deferred_release_prevents_self_shrink_death_spiral_and_echo_shrink() {
    use crate::MemoryBudget;
    use seismic::memory::Wiring::Wired;

    const TOTAL_32G: u64 = 32 * GB;
    const WORKING_SET: u64 = 22 * GB;
    const RESERVE: u64 = 512 << 20;
    const BASE_OTHERS: u64 = 6 * GB; // macOS kernel + CPU apps
    const BASE_OTHERS_WIRED: u64 = 512 << 20; // WindowServer
    const OWN_BASE: u64 = 14 * GB;
    const OWN_RELEASE: u64 = 2 * GB;

    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let base = Instant::now();
    let sample_at = |at: Instant, wire_count: u64, free: u64| seismic::HostSample {
        at,
        reclaim_band: RESERVE,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count,
            at,
        }),
        ..host_sample(TOTAL_32G, free)
    };

    // Reading 0: steady state with 14 GiB own wired + 512 MiB WindowServer wired.
    let t0 = base;
    ledger.read(
        ledger.sampled(t0),
        Reading::unified(&sample_at(t0, BASE_OTHERS_WIRED, TOTAL_32G - BASE_OTHERS), WORKING_SET),
    );
    let own_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, OWN_BASE))
        .expect("14 GiB fits");
    let release_claim = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, OWN_RELEASE))
        .expect("2 GiB fits");
    ledger
        .change(|_| {
            own_claim.entry().take(&own_claim.entry().change(), OWN_BASE, Wired)?;
            release_claim.entry().take(&release_claim.entry().change(), OWN_RELEASE, Wired)
        })
        .expect("16 GiB wired");
    let t1 = t0 + Duration::from_secs(1);
    let est_steady = ledger.read(
        ledger.sampled(t1),
        Reading::unified(
            &sample_at(
                t1,
                OWN_BASE + OWN_RELEASE + BASE_OTHERS_WIRED,
                TOTAL_32G - BASE_OTHERS - OWN_BASE - OWN_RELEASE,
            ),
            WORKING_SET,
        ),
    );
    let expected_budget = WORKING_SET - BASE_OTHERS_WIRED - RESERVE;
    assert_eq!(est_steady.budget(), expected_budget);

    // 1. Release 2 GiB wired; XNU immediately returns 2 GiB to `free`, while
    //    AGXAccelerator lags for 2+ seconds at the old 16.5 GiB wire_count!
    ledger.change(|_| release_claim.entry().freed(&release_claim.entry().change(), OWN_RELEASE, Wired));
    drop(release_claim);

    for ms in [100u64, 500, 1500, 2500] {
        let t = t1 + Duration::from_millis(ms);
        let est_lagged = ledger.read(
            ledger.sampled(t),
            Reading::unified(
                &sample_at(
                    t,
                    OWN_BASE + OWN_RELEASE + BASE_OTHERS_WIRED, // STALE AGX!
                    TOTAL_32G - BASE_OTHERS - OWN_BASE,         // XNU freed immediately!
                ),
                WORKING_SET,
            ),
        );
        assert_eq!(
            est_lagged.budget(),
            expected_budget,
            "at +{ms}ms stale AGX must not drop wired_grant or trigger echo-shrink"
        );
        assert_eq!(est_lagged.accounting_violations(), 0, "immediate free return must not cause accounting violations");
    }

    // 2. At +3.0s AGX flushes our 2 GiB release; at +3.2s a real 1 GiB external
    //    GPU competitor arrives and MUST be caught immediately (not masked by
    //    already-flushed releases).
    let t_flushed = t1 + Duration::from_millis(3000);
    let est_flushed = ledger.read(
        ledger.sampled(t_flushed),
        Reading::unified(
            &sample_at(t_flushed, OWN_BASE + BASE_OTHERS_WIRED, TOTAL_32G - BASE_OTHERS - OWN_BASE),
            WORKING_SET,
        ),
    );
    assert_eq!(est_flushed.budget(), expected_budget);

    let t_comp = t1 + Duration::from_millis(3200);
    let est_comp = ledger.read(
        ledger.sampled(t_comp),
        Reading::unified(
            &sample_at(
                t_comp,
                OWN_BASE + BASE_OTHERS_WIRED + GB,
                TOTAL_32G - BASE_OTHERS - OWN_BASE - GB,
            ),
            WORKING_SET,
        ),
    );
    assert_eq!(
        est_comp.budget(),
        expected_budget - GB,
        "real 1 GiB external GPU competitor after AGX flush must reduce wired_grant immediately"
    );

    // 3. Echo-shrink & simultaneous competitor: release 1 GiB to answer the
    //    competitor while ANOTHER 1 GiB external GPU competitor arrives AND AGX
    //    lags on our 1 GiB release -> net +1 GiB competitor is caught immediately
    //    while our own 1 GiB release does NOT echo-shrink!
    ledger.change(|_| own_claim.entry().freed(&own_claim.entry().change(), GB, Wired));
    let t_both = t_comp + Duration::from_millis(200);
    let est_both = ledger.read(
        ledger.sampled(t_both),
        Reading::unified(
            &sample_at(
                t_both,
                OWN_BASE + BASE_OTHERS_WIRED + 2 * GB, // our 1 GiB release lagged + 1 GiB new competitor
                TOTAL_32G - BASE_OTHERS - (OWN_BASE - GB) - 2 * GB,
            ),
            WORKING_SET,
        ),
    );
    assert_eq!(
        est_both.budget(),
        expected_budget - 2 * GB,
        "simultaneous own release + real competitor catches competitor without echoing own release"
    );

    ledger.change(|_| own_claim.entry().freed(&own_claim.entry().change(), OWN_BASE - GB, Wired));
    drop(own_claim);

    // 4. Startup stale dead-process AGX counter: 22 GiB reported in wire_count
    //    while 26 GiB of 32 GiB is free (`others = 6 GiB`). Neither `Ledger`
    //    nor `MemoryBudget::live_status()` may collapse to 0.
    let fresh_scope = Ledgers::new();
    let fresh_ledger = fresh_scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let t_start = Instant::now();
    let stale_startup = sample_at(t_start, 22 * GB, 26 * GB);
    let est_start = fresh_ledger.read(
        fresh_ledger.sampled(t_start),
        Reading::unified(&stale_startup, WORKING_SET),
    );
    assert_eq!(
        est_start.budget(),
        WORKING_SET - BASE_OTHERS - RESERVE,
        "startup stale dead-process AGX must be bounded by physical `others`, never 0"
    );
    let m4_pro = seismic::fixtures::recorded::m4_pro();
    let metal = m4_pro
        .executors()
        .iter()
        .find(|e| e.backend() == seismic::BackendName::Metal)
        .unwrap();
    let status = seismic::Status {
        sample: seismic::Sample {
            taken: std::time::SystemTime::now(),
            host: stale_startup,
            volumes: Vec::new(),
            executors: m4_pro.executors().iter().map(|executor| executor.id()).collect(),
            grants: Vec::new(),
            memory_limits: seismic::MemoryLimits::default(),
        },
        runtime: Default::default(),
    };
    let live = MemoryBudget::live_status(&m4_pro, metal, &status).unwrap();
    assert!(
        live.available() >= 15 * GB,
        "live_status budget_available must not collapse to 0 under stale dead-process AGX, got {}",
        live.available()
    );

    // 5. Small `others` + lagged AGX release followed by CPU `others` growth:
    //    `deferred_own` must be reconciled against `raw_others_wired` before
    //    clamping by `phys_wired_cap`, so a tight `phys_wired_cap` never
    //    prematurely drops pending AGX releases and causes a later false
    //    echo-shrink when a non-GPU process allocates host RAM.
    let small_scope = Ledgers::new();
    let small_ledger = small_scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let ts0 = Instant::now();
    small_ledger.read(
        small_ledger.sampled(ts0),
        Reading::unified(&sample_at(ts0, BASE_OTHERS_WIRED, TOTAL_32G - (1536 << 20)), WORKING_SET),
    );
    let small_base = small_ledger
        .change(|keeping| small_ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, OWN_BASE))
        .expect("14 GiB fits");
    let small_rel = small_ledger
        .change(|keeping| small_ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, OWN_RELEASE))
        .expect("2 GiB fits");
    small_ledger
        .change(|_| {
            small_base.entry().take(&small_base.entry().change(), OWN_BASE, Wired)?;
            small_rel.entry().take(&small_rel.entry().change(), OWN_RELEASE, Wired)
        })
        .expect("16 GiB wired");
    let ts1 = ts0 + Duration::from_secs(1);
    small_ledger.read(
        small_ledger.sampled(ts1),
        Reading::unified(
            &sample_at(
                ts1,
                OWN_BASE + OWN_RELEASE + BASE_OTHERS_WIRED,
                TOTAL_32G - (1536 << 20) - OWN_BASE - OWN_RELEASE,
            ),
            WORKING_SET,
        ),
    );
    small_ledger.change(|_| small_rel.entry().freed(&small_rel.entry().change(), OWN_RELEASE, Wired));
    drop(small_rel);
    // At +100ms: `phys_wired_cap` is only 1.5 GiB < `raw_others_wired` (2.5 GiB).
    let ts2 = ts1 + Duration::from_millis(100);
    let est_tight = small_ledger.read(
        small_ledger.sampled(ts2),
        Reading::unified(
            &sample_at(
                ts2,
                OWN_BASE + OWN_RELEASE + BASE_OTHERS_WIRED,
                TOTAL_32G - (1536 << 20) - OWN_BASE,
            ),
            WORKING_SET,
        ),
    );
    assert_eq!(est_tight.budget(), expected_budget);
    // At +200ms: a CPU-only app allocates 1 GiB (`phys_wired_cap` rises to 2.5 GiB)
    // while AGX still lags at the same stale `wire_count` -> ZERO false echo-shrink!
    let ts3 = ts1 + Duration::from_millis(200);
    let est_cpu_rise = small_ledger.read(
        small_ledger.sampled(ts3),
        Reading::unified(
            &sample_at(
                ts3,
                OWN_BASE + OWN_RELEASE + BASE_OTHERS_WIRED,
                TOTAL_32G - (2560 << 20) - OWN_BASE,
            ),
            WORKING_SET,
        ),
    );
    assert_eq!(
        est_cpu_rise.budget(),
        expected_budget,
        "CPU-only RAM growth during AGX lag must not echo-shrink after tight phys_wired_cap"
    );
    small_ledger.change(|_| small_base.entry().freed(&small_base.entry().change(), OWN_BASE, Wired));
    drop(small_base);
}

/// Regression for Track 2: opening a multi-place prefill `GroupClass` via
/// `claim_units` (`admit_units`) must reclaim cold/yielding `CacheKind::Prefix`
/// BEFORE shrinking live `CacheKind::Bank`, while sparing hot `Prefix` that
/// genuinely outvalues `Bank` (and leaving `CommittedKind::Scratch` untouched).
#[test]
fn admit_units_group_class_reclaims_cold_prefix_before_bank_and_spares_hot_prefix() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 64 * GB, 64 * GB, None);
    let _weights = commit(&ledger, 40 * GB);
    let bank = ledger.cached(CacheKind::Bank, 18 * GB).expect("bank fits");
    let cold_prefix = ledger.cached(CacheKind::Prefix, 4 * GB).expect("cold prefix fits");
    let hot_prefix = ledger.cached(CacheKind::Prefix, 2 * GB).expect("hot prefix fits");
    read(&ledger, &mut clock, 64 * GB, 0, None);

    // Bank valued at 500 ns/B, cold Prefix at 50 ns/B (yields to Bank),
    // hot Prefix at 2000 ns/B (outvalues Bank).
    bank.value(Value::per_byte(500.0e-9 * (18 * GB) as f64, NonZeroU64::new(18 * GB).unwrap()));
    cold_prefix.value(Value::per_byte(50.0e-9 * (4 * GB) as f64, NonZeroU64::new(4 * GB).unwrap()));
    hot_prefix.value(Value::per_byte(2000.0e-9 * (2 * GB) as f64, NonZeroU64::new(2 * GB).unwrap()));

    // 1. Opening a 3 GB prefill `GroupClass` reclaims cold Prefix first and
    //    leaves live `Bank` and `hot_prefix` 100% untouched.
    let unit = NonZeroU64::new(GB).unwrap();
    let (group_class, units) = ledger.change(|keeping| {
        ledger.claim_units(&keeping.claims(), CommittedKind::GroupClass, unit, 3)
    });
    assert_eq!(units, 3, "GroupClass gets all 3 GB from cold Prefix");
    assert_eq!(cold_prefix.bytes(), GB, "cold Prefix yielded 3 GB");
    assert_eq!(bank.bytes(), 18 * GB, "live Bank must remain 100% untouched");
    assert_eq!(hot_prefix.bytes(), 2 * GB, "hot Prefix must remain untouched");
    drop(group_class);

    // 2. A huge GroupClass request exhausting cold Prefix + Bank must STILL
    //    never evict `hot_prefix` (which outvalues Bank).
    let (big_group, big_units) = ledger.change(|keeping| {
        ledger.claim_units(&keeping.claims(), CommittedKind::GroupClass, unit, 24)
    });
    assert_eq!(big_units, 22, "free (3 GB) + remaining cold Prefix (1 GB) + Bank (18 GB) = 22 GB, sparing hot Prefix (2 GB)");
    assert_eq!(cold_prefix.bytes(), 0, "cold Prefix fully reclaimed");
    assert_eq!(hot_prefix.bytes(), 2 * GB, "hot Prefix outvaluing Bank must NOT be evicted by optional GroupClass");
    drop(big_group);
}

/// Regression for Issue #685 (Bug 2): `settled = true` (`read_after(..., true)`,
/// as called by `settle_startup_memory` and `settle_bank_after_startup`) must
/// reconcile pending startup Metal `WiredRelease`s (already age-gated by
/// `IOGPU_WIRE_RELEASE_LAG`) instead of wiping them and absorbing our own
/// lagging temporary buffers into `others_wired`, while keeping `wired_rise = 0`
/// and still catching genuine external GPU wiring once AGX flushes or
/// `IOGPU_WIRE_RELEASE_LAG` expires.
#[test]
fn settled_startup_read_preserves_pending_wired_releases_and_catches_external_wiring_past_lag() {
    use seismic::memory::Wiring::Wired;

    const TOTAL_16G: u64 = 16 * GB;
    const WORKING_SET: u64 = 11 * GB;
    const RESERVE: u64 = 256 << 20;
    const BASE_OTHERS: u64 = 3 * GB;
    const BASE_OTHERS_WIRED: u64 = 512 << 20;
    const WEIGHTS: u64 = 8 * GB;
    const TEMP_UPLOAD: u64 = 1600 << 20; // ~1.6 GiB startup upload/formation release

    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let t0 = Instant::now();
    let sample_at = |at: Instant, wire_count: u64, free: u64| seismic::HostSample {
        at,
        reclaim_band: RESERVE,
        counted: seismic::Counted { at, lag: seismic::MACOS_STATISTICS_WINDOW },
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count,
            at,
        }),
        ..host_sample(TOTAL_16G, free)
    };

    // Reading 0 (device open): baseline others_wired = 512 MiB.
    ledger.read(
        ledger.sampled(t0),
        Reading::unified(&sample_at(t0, BASE_OTHERS_WIRED, TOTAL_16G - BASE_OTHERS), WORKING_SET),
    );
    let expected_budget = WORKING_SET - BASE_OTHERS_WIRED - RESERVE;

    // Load weights (8 GiB wired) + temporary startup upload/formation buffers (1.6 GiB wired),
    // then release the temporary 1.6 GiB right before `settle_startup_memory` /
    // `settle_bank_after_startup` (`after_idle = true` -> `settled = true`).
    let weights = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, WEIGHTS))
        .expect("weights fit");
    let temp = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, TEMP_UPLOAD))
        .expect("temp upload fits");
    ledger
        .change(|_| {
            weights.entry().take(&weights.entry().change(), WEIGHTS, Wired)?;
            temp.entry().take(&temp.entry().change(), TEMP_UPLOAD, Wired)
        })
        .expect("startup wired allocations");
    ledger.change(|_| temp.entry().freed(&temp.entry().change(), TEMP_UPLOAD, Wired));
    drop(temp);

    // 1. `settle_startup_memory` (`settled = true`) 50 ms later while AGX still
    //    lags at `WEIGHTS + TEMP_UPLOAD + BASE_OTHERS_WIRED` (XNU already freed TEMP_UPLOAD):
    //    must reconcile `TEMP_UPLOAD` instead of wiping `wired_releases` and dropping `wired_grant`.
    let t1 = t0 + Duration::from_millis(50);
    let est_settle_1 = ledger.read_after(
        ledger.sampled(t1),
        Reading::unified(
            &sample_at(
                t1,
                WEIGHTS + TEMP_UPLOAD + BASE_OTHERS_WIRED,
                TOTAL_16G - BASE_OTHERS - WEIGHTS,
            ),
            WORKING_SET,
        ),
        true,
    );
    assert_eq!(
        est_settle_1.budget(),
        expected_budget,
        "settled startup read #1 must not absorb our own lagging 1.6 GiB Metal release into others_wired"
    );
    assert_eq!(est_settle_1.guarantee(), 0, "settled read keeps rise = 0");
    assert_eq!(
        est_settle_1.import_room(),
        expected_budget - WEIGHTS,
        "settled read keeps wired_rise = 0 so import_room is unreduced"
    );

    // 2. `settle_bank_after_startup` (`settled = true`) 150 ms later, AGX still lagging:
    //    pending wired releases were NOT wiped by settled read #1!
    let t2 = t0 + Duration::from_millis(150);
    let est_settle_2 = ledger.read_after(
        ledger.sampled(t2),
        Reading::unified(
            &sample_at(
                t2,
                WEIGHTS + TEMP_UPLOAD + BASE_OTHERS_WIRED,
                TOTAL_16G - BASE_OTHERS - WEIGHTS,
            ),
            WORKING_SET,
        ),
        true,
    );
    assert_eq!(
        est_settle_2.budget(),
        expected_budget,
        "settled startup read #2 must still reconcile pending startup wired releases"
    );
    // Live per-block bank growth headroom (`live_wired_bank_headroom`) must ALSO
    // credit the un-flushed startup Metal release instead of stalling on stale AGX,
    // while immediately deducting any concurrent external GPU competitor.
    let lagged_live_sample = sample_at(
        t2 + Duration::from_millis(20),
        WEIGHTS + TEMP_UPLOAD + BASE_OTHERS_WIRED,
        TOTAL_16G - BASE_OTHERS - WEIGHTS,
    );
    let live_headroom = est_settle_2.live_wired_bank_headroom(&lagged_live_sample, 0);
    assert_eq!(
        live_headroom,
        expected_budget - WEIGHTS,
        "live_wired_bank_headroom must credit un-flushed startup Metal wired release"
    );
    let lagged_plus_competitor = sample_at(
        t2 + Duration::from_millis(40),
        WEIGHTS + TEMP_UPLOAD + BASE_OTHERS_WIRED + (512 << 20),
        TOTAL_16G - BASE_OTHERS - WEIGHTS - (512 << 20),
    );
    assert_eq!(
        est_settle_2.live_wired_bank_headroom(&lagged_plus_competitor, 0),
        expected_budget - WEIGHTS - (512 << 20),
        "live_wired_bank_headroom must immediately deduct a real concurrent 512 MiB GPU competitor"
    );

    // 3. Past `IOGPU_WIRE_RELEASE_LAG` (e.g. post-idle settled read at +6 s):
    //    pending releases have expired, so genuine 1.6 GiB external GPU wiring IS caught!
    let t_past_lag = t0 + seismic::IOGPU_WIRE_RELEASE_LAG + Duration::from_secs(1);
    let est_external = ledger.read_after(
        ledger.sampled(t_past_lag),
        Reading::unified(
            &sample_at(
                t_past_lag,
                WEIGHTS + TEMP_UPLOAD + BASE_OTHERS_WIRED,
                TOTAL_16G - BASE_OTHERS - WEIGHTS - TEMP_UPLOAD,
            ),
            WORKING_SET,
        ),
        true,
    );
    assert_eq!(
        est_external.budget(),
        expected_budget - TEMP_UPLOAD,
        "past IOGPU_WIRE_RELEASE_LAG, genuine external GPU wiring must reduce wired_grant even on settled reads"
    );

    ledger.change(|_| weights.entry().freed(&weights.entry().change(), WEIGHTS, Wired));
    drop(weights);
}

/// Regression for Issue #685 (Bug 3): on Apple Silicon wired unified Metal,
/// `FloorShort` must NEVER auto-unload after only `MIN_UNLOAD_SPAN` (50 ms) —
/// it must span strictly past two `MACOS_STATISTICS_WINDOW`s (2 s) even when
/// fast polling reports a small instantaneous `counted.lag`, must never unload
/// while own Metal wired releases are still actively reconciling in AGX, and
/// must clear persistence across `settled = true` boundaries.
#[test]
fn macos_wired_floor_short_requires_counter_windows_and_no_pending_wired_releases_before_unload() {
    use seismic::memory::Wiring::Wired;

    const TOTAL_16G: u64 = 16 * GB;
    const WORKING_SET: u64 = 11 * GB;
    const RESERVE: u64 = 256 << 20;
    const WEIGHTS: u64 = 9 * GB;

    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let base = Instant::now();
    let sample_at = |at: Instant, wire_count: u64, free: u64, counted_lag: Duration| seismic::HostSample {
        at,
        reclaim_band: RESERVE,
        counted: seismic::Counted { at, lag: counted_lag },
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count,
            at,
        }),
        ..host_sample(TOTAL_16G, free)
    };

    // Baseline load of 9 GiB wired weights.
    ledger.read(
        ledger.sampled(base),
        Reading::unified(&sample_at(base, 0, TOTAL_16G, seismic::MACOS_STATISTICS_WINDOW), WORKING_SET),
    );
    let weights = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, WEIGHTS))
        .expect("weights fit");
    ledger
        .change(|_| weights.entry().take(&weights.entry().change(), WEIGHTS, Wired))
        .expect("weights wired");

    // 1. A `settled = true` reading that momentarily hits FloorShort must NOT
    //    seed `persistence.since` so a single post-warmup reading 3 s later cannot unload.
    let t_settle = base + Duration::from_millis(100);
    ledger.read_after(
        ledger.sampled(t_settle),
        Reading::unified(
            &sample_at(t_settle, WEIGHTS + 3 * GB, 4 * GB, Duration::from_millis(50)),
            WORKING_SET,
        ),
        true,
    );
    let t_first_serving = t_settle + Duration::from_secs(3);
    ledger.read(
        ledger.sampled(t_first_serving),
        Reading::unified(
            &sample_at(t_first_serving, WEIGHTS + 3 * GB, 4 * GB, Duration::from_millis(50)),
            WORKING_SET,
        ),
    );
    let first_short = ledger.shortage(&std::collections::BTreeSet::new()).expect("FloorShort stands");
    assert!(matches!(first_short.cause, shortage::Cause::FloorShort { .. }));
    assert!(
        !first_short.response.unload,
        "first serving reading after a settled boundary must never unload immediately"
    );

    // 2. Fast-polled readings at +50ms, +500ms, +1000ms, +2000ms (even with
    //    instantaneous `counted.lag = 50ms`) must NOT unload before 2 * STATISTICS_WINDOW.
    for ms in [50u64, 500, 1000, 2000] {
        let t = t_first_serving + Duration::from_millis(ms);
        ledger.read(
            ledger.sampled(t),
            Reading::unified(
                &sample_at(t, WEIGHTS + 3 * GB, 4 * GB, Duration::from_millis(50)),
                WORKING_SET,
            ),
        );
        let s = ledger.shortage(&std::collections::BTreeSet::new()).expect("FloorShort persists");
        assert!(
            !s.response.unload,
            "macOS wired FloorShort must not auto-unload at +{ms}ms (<= 2 * STATISTICS_WINDOW)"
        );
    }

    // 3. Past 2 * STATISTICS_WINDOW (+2100ms) with no pending wired releases:
    //    genuine persistent FloorShort unloads cleanly.
    let t_unload = t_first_serving + Duration::from_millis(2100);
    ledger.read(
        ledger.sampled(t_unload),
        Reading::unified(
            &sample_at(t_unload, WEIGHTS + 3 * GB, 4 * GB, Duration::from_millis(50)),
            WORKING_SET,
        ),
    );
    let s_unload = ledger.shortage(&std::collections::BTreeSet::new()).expect("FloorShort persists");
    assert!(
        s_unload.response.unload,
        "genuine FloorShort persisting past 2 * STATISTICS_WINDOW with nothing pending must unload"
    );

    // 4. Separate store: while an own wired release is still actively reconciling
    //    in AGX within `IOGPU_WIRE_RELEASE_LAG`, FloorShort (e.g. host RAM squeeze)
    //    must NOT unload even past 2 * STATISTICS_WINDOW, and unloads once AGX flushes.
    let scope2 = Ledgers::new();
    let ledger2 = scope2.ledger(seismic::StoreIdentity::HostRam, shape());
    let b2 = Instant::now();
    ledger2.read(
        ledger2.sampled(b2),
        Reading::unified(&sample_at(b2, 0, TOTAL_16G, seismic::MACOS_STATISTICS_WINDOW), WORKING_SET),
    );
    let w2 = ledger2
        .change(|keeping| ledger2.claim_at(&keeping.claims(), None, CommittedKind::Load, WEIGHTS))
        .expect("weights fit");
    let tmp2 = ledger2
        .change(|keeping| ledger2.claim_at(&keeping.claims(), None, CommittedKind::Load, GB))
        .expect("temp fits");
    ledger2
        .change(|_| {
            w2.entry().take(&w2.entry().change(), WEIGHTS, Wired)?;
            tmp2.entry().take(&tmp2.entry().change(), GB, Wired)
        })
        .expect("wired");
    ledger2.change(|_| tmp2.entry().freed(&tmp2.entry().change(), GB, Wired));
    drop(tmp2);

    // Host RAM drops below committed (`free = 0`, `supply = -1 GB` -> `FloorShort`),
    // while AGX still lags on our 1 GiB release (`wire_count = WEIGHTS + GB`):
    // `wired_release_pending` holds unload back even at +2.5 s.
    for ms in [100u64, 1500, 2500] {
        let t = b2 + Duration::from_millis(ms);
        let squeezed = seismic::HostSample {
            supply: seismic::Supply {
                free_beyond_target: -(GB as i64),
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            ..sample_at(t, WEIGHTS + GB, 0, seismic::MACOS_STATISTICS_WINDOW)
        };
        ledger2.read(ledger2.sampled(t), Reading::unified(&squeezed, WORKING_SET));
        let s = ledger2.shortage(&std::collections::BTreeSet::new()).expect("host FloorShort");
        assert!(
            !s.response.unload,
            "FloorShort must not unload at +{ms}ms while own Metal wired release is still reconciling in AGX"
        );
    }
    // Once AGX flushes our 1 GiB release (`wire_count = WEIGHTS`), the persisting
    // host RAM FloorShort unloads cleanly.
    let t_flushed = b2 + Duration::from_millis(2600);
    let squeezed_flushed = seismic::HostSample {
        supply: seismic::Supply {
            free_beyond_target: -(GB as i64),
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        ..sample_at(t_flushed, WEIGHTS, 0, seismic::MACOS_STATISTICS_WINDOW)
    };
    ledger2.read(ledger2.sampled(t_flushed), Reading::unified(&squeezed_flushed, WORKING_SET));
    let s_flushed = ledger2.shortage(&std::collections::BTreeSet::new()).expect("host FloorShort");
    assert!(
        s_flushed.response.unload,
        "once AGX flushes pending wired release, persistent FloorShort past 2 * STATISTICS_WINDOW unloads"
    );

    ledger.change(|_| weights.entry().freed(&weights.entry().change(), WEIGHTS, Wired));
    drop(weights);
    ledger2.change(|_| w2.entry().freed(&w2.entry().change(), WEIGHTS, Wired));
    drop(w2);
}

/// Regression for M2 Pro 32 GiB `wired_grant` double-counting:
/// when `MTLDevice.currentAllocatedSize` (`working_set - left`) includes our own
/// uncharged Metal driver/pipeline/command-buffer allocations that are also wired
/// in `AGXAccelerator` (`wire_count`), those own Metal bytes must be reconciled
/// out of `others_wired` before subtracting `reserve = max(execution_reserve,
/// live_driver_delta)`. External GPU competitors beyond `own_metal` must still
/// be caught byte-for-byte, and `wired_own <= wire_count < own_metal` must clear
/// prior `others_wired` without triggering the unwired-shortfall branch.
#[test]
fn metal_own_current_allocated_size_is_not_double_counted_as_others_wired() {
    use seismic::memory::Wiring::Wired;

    const TOTAL_32G: u64 = 32 * GB;
    const WORKING_SET: u64 = 22_906_503_168; // M2 Pro 32 GiB recommendedMaxWorkingSetSize
    const RESERVE: u64 = 692_518_912;        // M2 Pro 32 GiB reclaim_band (~660 MiB)
    const HELD: u64 = 21_590_355_034;        // Inkling 2 Mini 128/128 resident bank + weights
    const OWN_DRIVER: u64 = 600 << 20;       // Own uncharged Metal allocations inside currentAllocatedSize
    const EXT_GPU: u64 = 512 << 20;          // External GPU process wiring

    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, shape());
    let mut clock = Clock::new();
    let sample_at = |at: Instant, wire_count: u64, free: u64| seismic::HostSample {
        at,
        reclaim_band: RESERVE,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        wired: Some(seismic::WiredFigures {
            limit: seismic::WiredLimit::OsDefault,
            wire_count,
            at,
        }),
        ..host_sample(TOTAL_32G, free)
    };

    let t0 = clock.next();
    ledger.read(
        ledger.sampled(t0),
        Reading::unified_with_left(&sample_at(t0, 0, 28 * GB), WORKING_SET, Some(WORKING_SET)),
    );
    let weights = ledger
        .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, HELD))
        .expect("HELD fits below WORKING_SET - RESERVE");
    ledger
        .change(|_| weights.entry().take(&weights.entry().change(), HELD, Wired))
        .expect("HELD wired");

    // 1. Steady-state M2 Pro: AGX `wire_count == currentAllocatedSize == HELD + OWN_DRIVER`.
    //    `OWN_DRIVER < RESERVE`, so `others_wired` must be 0 and `budget == WORKING_SET - RESERVE`
    //    (NOT `WORKING_SET - RESERVE - OWN_DRIVER`, which previously forced 128 -> 126 bank shrink).
    let left_own = WORKING_SET - (HELD + OWN_DRIVER);
    let t1 = clock.next();
    let est1 = ledger.read(
        ledger.sampled(t1),
        Reading::unified_with_left(
            &sample_at(t1, HELD + OWN_DRIVER, 8 * GB),
            WORKING_SET,
            Some(left_own),
        ),
    );
    assert_eq!(
        est1.read.wired_others,
        0,
        "own Metal allocations in currentAllocatedSize must never be counted as others_wired"
    );
    assert_eq!(
        est1.budget(),
        WORKING_SET - RESERVE,
        "budget must subtract execution_reserve once without double-counting own Metal driver bytes"
    );
    assert!(
        est1.budget() > HELD,
        "128/128 resident bank ({HELD}) must stay comfortably within budget ({})",
        est1.budget()
    );

    // 2. External GPU competitor adds `EXT_GPU` wired bytes beyond `currentAllocatedSize`:
    //    caught byte-for-byte in `others_wired` and subtracted from `budget`.
    let t2 = clock.next();
    let est2 = ledger.read(
        ledger.sampled(t2),
        Reading::unified_with_left(
            &sample_at(t2, HELD + OWN_DRIVER + EXT_GPU, 7 * GB),
            WORKING_SET,
            Some(left_own),
        ),
    );
    assert_eq!(
        est2.read.wired_others,
        EXT_GPU,
        "external GPU wiring beyond own currentAllocatedSize must be caught byte-for-byte"
    );
    assert_eq!(est2.budget(), WORKING_SET - RESERVE - EXT_GPU);

    // 3. External GPU exits and AGX reports `HELD <= wire_count < HELD + OWN_DRIVER`
    //    (some own Metal resources unwired): must clear `others_wired` back to 0 rather
    //    than entering the unwired-shortfall branch and freezing stale `EXT_GPU`.
    let t3 = clock.next();
    let est3 = ledger.read(
        ledger.sampled(t3),
        Reading::unified_with_left(
            &sample_at(t3, HELD + (OWN_DRIVER / 2), 8 * GB),
            WORKING_SET,
            Some(left_own),
        ),
    );
    assert_eq!(
        est3.read.wired_others,
        0,
        "clearing external GPU wiring when wired_own <= wire_count < own_metal must reset others_wired to 0"
    );
    assert_eq!(est3.budget(), WORKING_SET - RESERVE);

    ledger.change(|_| weights.entry().freed(&weights.entry().change(), HELD, Wired));
    drop(weights);
}

/// Regression for non-yielding transient rehome charges (`DeviceLedgers::with_transient_charges`):
/// - At `allocatable == 0` (entire budget held by committed + `CacheKind::Bank`),
///   `with_transient_charges` refuses cleanly with a typed capacity refusal and
///   NEVER yields `CacheKind::Bank` / `CacheKind::Prefix`.
/// - Even when `allocatable > 0` while `unclaimed_transient_room() == 0`
///   (e.g. unbacked cache or another claim holds the remaining budget),
///   `with_transient_charges` refuses without yielding any cache.
/// - Once genuine unclaimed room opens (`unclaimed_transient_room() >= bytes`),
///   transient allocations succeed and immediately return their reservation on
///   drop so subsequent batches observe exact live `unclaimed_transient_room()`.
#[test]
fn with_transient_charges_never_yields_cache_and_refuses_at_zero_allocatable() {
    const MB: u64 = 1 << 20;
    const TOTAL: u64 = 8 * MB;
    const ALLOC_WORDS: u64 = 16 * 1024; // 64 KiB in u32 elements

    let catalog = seismic::Devices::discover(&[]).expect("device catalog");
    let device = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu)
        .expect("CPU backend opens");
    let scope = Ledgers::new();
    let figures = Reading::device(TOTAL, TOTAL, crate::domain::fixtures::NO_LAG);
    let (ledgers, _) = DeviceLedgers::open_in(&scope, &device, shape()).read_scripted(figures);
    let ledger = ledgers.device().clone();
    let records_pool = ledger.pool_block(
        PoolClass::PRIMARY_RECORDS,
        NonZeroU64::new(MB).expect("non-zero block"),
    );
    let state_pool = ledger.pool_block(
        PoolClass::HistoryState,
        NonZeroU64::new(MB).expect("non-zero block"),
    );

    // 1. Fill the entire budget: 4 MiB committed + 4 MiB backed `CacheKind::Bank`.
    //    `allocatable == 0`, `free == 0`, `unclaimed_transient_room() == 0`.
    let weights = commit(&ledger, 4 * MB);
    let bank = ledger.cached(CacheKind::Bank, 4 * MB).expect("bank fits");
    assert_eq!(ledger.estimate().allocatable(), 0);
    assert_eq!(ledger.estimate().unclaimed_transient_room(), 0);

    let err = ledgers
        .with_transient_charges(&device, CommittedKind::Upload, |charges| {
            seismic::Tensor::zeros(charges, seismic::Element::u32(), &[ALLOC_WORDS])
        })
        .expect_err("transient upload must refuse at zero allocatable");
    assert!(
        err.capacity_refusal().is_some(),
        "transient refusal must preserve typed capacity refusal, got {err:?}"
    );
    assert_eq!(
        bank.bytes(),
        4 * MB,
        "non-yielding transient charges must never yield CacheKind::Bank"
    );
    assert_eq!(ledger.estimate().cache_of(CacheKind::Bank), 4 * MB);
    assert_eq!(ledger.estimate().releasing(), 0);

    // 2. Even when `allocatable > 0` (2 MiB unallocated `CacheKind::Prefix` +
    //    2 MiB backed `CacheKind::Bank`), `free == 0` so
    //    `unclaimed_transient_room() == 0`: must still refuse and NEVER yield
    //    either `CacheKind::Prefix` or `CacheKind::Bank`.
    drop(bank);
    ledger.change(|_| {
        records_pool
            .blocks
            .freed(&records_pool.blocks.change(), 4 * MB, Pageable);
    });
    let mut clock = Clock::new();
    let bank2 = ledger.cached(CacheKind::Bank, 2 * MB).expect("2 MiB bank fits");
    let prefix = ledger
        .cache(CacheKind::Prefix, 2 * MB, Reclaim::Unbacked)
        .expect("2 MiB unbacked prefix fits");
    assert_eq!(ledger.estimate().allocatable(), 2 * MB);
    assert_eq!(ledger.estimate().free(), 0);
    assert_eq!(ledger.estimate().unclaimed_transient_room(), 0);

    let err2 = ledgers
        .with_transient_charges(&device, CommittedKind::Upload, |charges| {
            seismic::Tensor::zeros(charges, seismic::Element::u32(), &[ALLOC_WORDS])
        })
        .expect_err("transient upload must refuse when free == 0 even if allocatable > 0");
    assert!(err2.capacity_refusal().is_some());
    assert_eq!(bank2.bytes(), 2 * MB, "CacheKind::Bank must remain untouched");
    assert_eq!(prefix.bytes(), 2 * MB, "CacheKind::Prefix must remain untouched");
    assert_eq!(ledger.estimate().releasing(), 0);

    // 3. Once genuine unclaimed room opens (+1 MiB), transient allocations
    //    succeed across consecutive batches without yielding caches or
    //    retaining a stale peak reservation between drops.
    let expanded = Reading::device(TOTAL + MB, 3 * MB, crate::domain::fixtures::NO_LAG);
    ledger.read(ledger.sampled(clock.next()), expanded);
    let room_before = ledger.estimate().unclaimed_transient_room();
    assert_eq!(room_before, MB);

    ledgers.with_transient_charges(&device, CommittedKind::Upload, |charges| {
        let first = seismic::Tensor::zeros(charges, seismic::Element::u32(), &[ALLOC_WORDS])
            .expect("first transient allocation fits unclaimed room");
        let after_first = ledger.estimate().unclaimed_transient_room();
        assert!(after_first < room_before);
        drop(first);
        let second = seismic::Tensor::zeros(charges, seismic::Element::u32(), &[ALLOC_WORDS])
            .expect("second transient allocation fits live unclaimed room");
        assert!(
            ledger.estimate().unclaimed_transient_room() >= after_first,
            "second sequential transient allocation must reuse or stay within first batch footprint"
        );
        drop(second);
    });
    assert_eq!(
        ledger.estimate().unclaimed_transient_room(),
        room_before,
        "exiting with_transient_charges must close holders and return all transient room"
    );
    assert_eq!(bank2.bytes(), 2 * MB);
    assert_eq!(prefix.bytes(), 2 * MB);

    drop((prefix, bank2, weights));
    ledger.change(|_| {
        records_pool
            .blocks
            .freed(&records_pool.blocks.change(), 2 * MB, Pageable);
    });
    drop((records_pool, state_pool));
}

/// Pure read-only pressure probes (`reclaim_would_evict_graph_slots_or_prefix`,
/// `claim_would_evict_graph_slots_or_prefix`, and
/// `ReliefPlan::yields_graph_slots_or_prefix`) must strictly follow ledger
/// `(Value, CacheKind, EntryId)` ordering: return `false` when free room or
/// strictly cheaper caches (`Spare`, `Table`, lower-value `Bank`) cover `need`,
/// and `true` only when `GraphSlots` or `Prefix` would actually be reached.
#[test]
fn pressure_probes_detect_graph_slots_or_prefix_eviction_in_exact_value_order() {
    let (_scope, ledger, _pool) = host();
    let mut clock = Clock::new();
    read(&ledger, &mut clock, 10 * GB, 10 * GB, None);

    // Hold 4 GiB committed + 1 GiB Table (val=1.0) + 2 GiB GraphSlots (val=3.0)
    // + 2 GiB Prefix (val=4.0), leaving 1 GiB free.
    let _committed = ledger
        .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Component, 4 * GB))
        .expect("committed fits");
    let table = ledger
        .cache(CacheKind::Table, GB, Reclaim::Unbacked)
        .expect("table fits");
    table.value(Value::per_byte(1.0, NonZeroU64::new(GB).unwrap()));
    let gs = ledger
        .cache(CacheKind::GraphSlots, 2 * GB, Reclaim::Unbacked)
        .expect("graph slots fit");
    gs.value(Value::per_byte(3.0, NonZeroU64::new(2 * GB).unwrap()));
    let prefix = ledger
        .cache(CacheKind::Prefix, 2 * GB, Reclaim::Unbacked)
        .expect("prefix fits");
    prefix.value(Value::per_byte(4.0, NonZeroU64::new(2 * GB).unwrap()));

    // 1. Reclaim up to 1 GiB is covered by `Table` alone (val=1.0 < GraphSlots=3.0).
    assert!(
        !ledger.reclaim_would_evict_graph_slots_or_prefix(GB, ReliefBoundary::Idle, |_| true, false),
        "1 GiB reclaim covered by cheaper Table must not flag GraphSlots/Prefix"
    );
    // 2. Reclaim of 1.5 GiB spills past `Table` into `GraphSlots`.
    assert!(
        ledger.reclaim_would_evict_graph_slots_or_prefix(
            GB + GB / 2,
            ReliefBoundary::Idle,
            |_| true,
            false
        ),
        "1.5 GiB reclaim spilling past Table into GraphSlots must flag protected eviction"
    );

    // 3. Claim fitting in free (1 GiB) or free + Table (2 GiB) must NOT flag.
    assert!(
        !ledger.claim_would_evict_graph_slots_or_prefix(CommittedKind::GroupClass, GB, true, false),
        "1 GiB claim fits in free room"
    );
    assert!(
        !ledger.claim_would_evict_graph_slots_or_prefix(
            CommittedKind::GroupClass,
            2 * GB,
            true,
            false
        ),
        "2 GiB claim covered by 1 GiB free + 1 GiB Table must not flag"
    );
    // 4. Claim of 2.5 GiB spills past free + Table into GraphSlots -> MUST flag.
    assert!(
        ledger.claim_would_evict_graph_slots_or_prefix(
            CommittedKind::GroupClass,
            2 * GB + GB / 2,
            true,
            false
        ),
        "2.5 GiB claim spilling into GraphSlots must flag"
    );

    // 5. ReliefPlan::yields_graph_slots_or_prefix matches the exact same order.
    let small_plan = ledger
        .plan_relief(GB, Relief::CacheOnly, Frees::Room)
        .expect("1 GiB relief covered by Table");
    assert!(
        !small_plan.yields_graph_slots_or_prefix(),
        "1 GiB relief covered by Table must not report yields_graph_slots_or_prefix"
    );
    let large_plan = ledger
        .plan_relief(2 * GB, Relief::CacheOnly, Frees::Room)
        .expect("2 GiB relief takes Table + GraphSlots");
    assert!(
        large_plan.yields_graph_slots_or_prefix(),
        "2 GiB relief taking GraphSlots must report yields_graph_slots_or_prefix"
    );
    drop((prefix, gs, table));
}

/// Regression for Issue #704 (comment #7944158604):
/// `Ledger::reserve_resuming` credits already-resident `CacheKind::Prefix`
/// slabs transferring in place within the request's state pool so opening a
/// resumed request does not double-count `0..position` KV slabs against free
/// room, while clamping any transfer credit strictly to live pooled
/// `CacheKind::Prefix` bytes.
#[test]
fn reserve_resuming_credits_in_place_prefix_transfer_without_double_counting() {
    let component = magnitude_state::ComponentDescriptor::new(
        magnitude_state::LayerRef::Target(0),
        magnitude_state::CodecSpec::dense(seismic::DType::F32, 1024, 1024),
        1,
    )
    .expect("a component");
    let domains = vec![magnitude_state::HistoryDomainLayout::Token { components: vec![component] }];
    let store_shape = StoreShape::paged(domains, 8192, 16);
    let rows_per_page = store_shape.domains[0]
        .pages(&store_shape.domains, store_shape.context, store_shape.max_advance)
        .expect("its pages")
        .page_rows as u64;
    let load_shape = Arc::new(LoadShape { stores: vec![store_shape] });
    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, load_shape.clone());
    let mut clock = Clock::new();
    let page = load_shape.state_bytes(rows_per_page);
    let open_pages = (8192 / rows_per_page).min(16);
    assert!(open_pages >= 6, "shape must fit at least 6 pages in 8192 context (got {open_pages})");
    let prefix_pages = open_pages - 2;
    let total = (open_pages + 3) * page;
    let state_pool = ledger
        .pool_block(PoolClass::HistoryState, NonZeroU64::new(page).unwrap())
        .blocks;
    read(&ledger, &mut clock, total, total, None);

    // Back `prefix_pages` of retained `Prefix` plus a 1-page `RequestSlot`,
    // leaving 4 pages of free room (strictly less than the `open_pages - 1`
    // pages an opening request would double-count without `prefix_transfer`
    // credit, yet comfortably covering the 1 page of net new demand).
    let slot = ledger
        .change(|keeping| ledger.claim(&keeping.claims(), Need::RequestSlot { bytes: page }))
        .expect("request slot fits");
    let prefix_bytes = prefix_pages * page;
    let prefix = ledger
        .cache_in_pool(CacheKind::Prefix, PoolClass::HistoryState, prefix_bytes, Reclaim::Unbacked)
        .expect("prefix pages fit");
    ledger.change(|_| {
        state_pool
            .take(&state_pool.change(), prefix_bytes, seismic::memory::Wiring::Pageable)
            .expect("pool backs prefix pages");
    });
    read(&ledger, &mut clock, total, total - prefix_bytes, None);

    let est = ledger.estimate();
    assert_eq!(est.cache_of(CacheKind::Prefix), prefix_bytes);
    assert_eq!(est.free(), 4 * page);

    // 1. Plain `reserve` for `open_pages` (`open_pages - 1` pages past the
    //    1-page RequestSlot) double-counts the `prefix_pages` already-resident
    //    prefix pages and fails with Short.
    let open_rows = open_pages * rows_per_page;
    let plain_res = ledger.change(|keeping| ledger.reserve(&keeping.claims(), &slot, RequestId(1), open_rows));
    assert!(
        plain_res.is_err(),
        "plain reserve without prefix_transfer double-counts resident prefix slabs and refuses"
    );

    // 2. `reserve_resuming` crediting the `prefix_pages` transferring prefix
    //    pages sees only 1 page of net new external demand (<= 4 pages free)
    //    and succeeds.
    let resumed = ledger
        .change(|keeping| {
            ledger.reserve_resuming(&keeping.claims(), &slot, RequestId(1), open_rows, (prefix_bytes, 0))
        })
        .expect("reserve_resuming credits already-resident prefix slabs without double-counting");
    assert_eq!(resumed.rows(), open_rows);
    assert_eq!(resumed.bytes(), open_pages * page);
    // Simulate `StateSlabs::settle` dropping the transferred prefix slabs.
    drop(prefix);
    assert_eq!(ledger.estimate().cache_of(CacheKind::Prefix), 0);
    assert_eq!(ledger.estimate().free(), 3 * page);
    drop(resumed);

    // 3. Clamping safety: after freeing the pool slabs so 0 live
    //    `CacheKind::Prefix` bytes remain in the pool, passing a non-zero
    //    `prefix_transfer` cannot fabricate phantom room.
    ledger.change(|_| {
        state_pool.freed(&state_pool.change(), prefix_bytes, seismic::memory::Wiring::Pageable);
    });
    read(&ledger, &mut clock, total, total, None);
    let _filler = commit(&ledger, prefix_bytes);
    let over_res = ledger.change(|keeping| {
        ledger.reserve_resuming(&keeping.claims(), &slot, RequestId(2), open_rows, (prefix_bytes, 0))
    });
    assert!(
        over_res.is_err(),
        "prefix_transfer must clamp to live pooled CacheKind::Prefix bytes (0) and refuse"
    );

    drop(_filler);
    drop(slot);
    drop(state_pool);
}

#[test]
fn a_plan_of_wider_launches_holds_no_more_rows_ahead_for_a_request() {
    let reach = |launch_rows| RequestRows::from_plan_parts(16384, launch_rows, crate::PlannedMethod::Plain).reach(1024);
    assert_eq!(reach(256), 1024 + 256);
    assert_eq!([1024, 2048, 4096].map(reach), [reach(512); 3]);
}

#[test]
fn a_request_draws_on_the_spare_slabs_of_its_own_pool_and_frees_none_of_them() {
    struct Asked(Mutex<Vec<u64>>);
    impl CacheReclaimer for Asked {
        fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            self.0.lock().unwrap().push(need);
            Ok(ReclaimOutcome::AtFloor)
        }
    }

    let component = magnitude_state::ComponentDescriptor::new(
        magnitude_state::LayerRef::Target(0),
        magnitude_state::CodecSpec::dense(seismic::DType::F32, 1024, 1024),
        1,
    )
    .expect("a component");
    let domains = vec![magnitude_state::HistoryDomainLayout::Token { components: vec![component] }];
    let store_shape = StoreShape::paged(domains, 8192, 16);
    let page_rows = store_shape.domains[0]
        .pages(&store_shape.domains, store_shape.context, store_shape.max_advance)
        .expect("its pages")
        .page_rows as u64;
    let load_shape = Arc::new(LoadShape { stores: vec![store_shape] });
    let scope = Ledgers::new();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, load_shape.clone());
    let mut clock = Clock::new();
    let page = load_shape.state_bytes(page_rows);
    let state_pool = ledger
        .pool_block(PoolClass::HistoryState, NonZeroU64::new(page).unwrap())
        .blocks;
    let total = 5 * page;
    read(&ledger, &mut clock, total, total, None);

    let slot = ledger
        .change(|keeping| ledger.claim(&keeping.claims(), Need::RequestSlot { bytes: page }))
        .expect("request slot fits");
    let mut request = ledger
        .change(|keeping| ledger.reserve(&keeping.claims(), &slot, RequestId(1), page_rows))
        .expect("the slot covers the first page");
    let asked = Arc::new(Asked(Mutex::new(Vec::new())));
    let backed = Reclaim::Backed(Arc::downgrade(&asked) as Weak<dyn CacheReclaimer>);
    let spare = ledger
        .cache_in_pool(CacheKind::Spare, PoolClass::HistoryState, 3 * page, backed)
        .expect("spare slabs fit");
    ledger.change(|_| {
        state_pool
            .take(&state_pool.change(), 3 * page, seismic::memory::Wiring::Pageable)
            .expect("the pool backs the spare slabs");
    });
    read(&ledger, &mut clock, total, total - 3 * page, None);
    assert_eq!(ledger.estimate().free(), page);

    let past_the_spare = ledger.change(|keeping| ledger.extend(&keeping.claims(), &slot, &mut request, 6 * page_rows));
    assert!(past_the_spare.is_err(), "two pages past the spare slabs stand against one free");
    ledger
        .change(|keeping| ledger.extend(&keeping.claims(), &slot, &mut request, 4 * page_rows))
        .expect("the spare slabs cover three pages");
    assert_eq!(request.rows(), 4 * page_rows);
    assert!(asked.0.lock().unwrap().is_empty(), "no slab the request draws on was freed");

    drop(spare);
    assert_eq!(ledger.estimate().free(), page);
}

/// Regression test for Bug #10 Part 2: `Ledger::backing_exact` for
/// `PoolClass::Records(_)` must NEVER credit non-fungible spare granules from
/// another heterogeneous expert pool (e.g. Pool A's 384 MiB `bank_spare`)
/// toward new physical blocks required by Pool B (`exact_alloc > 0`), and must
/// enforce `limit = min(budget, cap)` on BOTH `physical_resident + exact_alloc`
/// and `held_now + exact_alloc` (matching `State::entry_take`).
#[test]
fn backing_exact_does_not_credit_non_fungible_records_spare_across_heterogeneous_pools() {
    use seismic::memory::Wiring::Pageable;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 16 * GIB;
    const BANK_RESERVE: u64 = 512 * MIB;
    const BANK_CEILING: u64 = TOTAL - BANK_RESERVE; // 15.5 GiB
    const BLOCK: u64 = 64 * MIB;

    let scope = Ledgers::new();
    let sample0 = Sample::scripted(scope.changes(), host_sample(64 * GIB, 32 * GIB));
    let (ledgers, _) = DeviceLedgers::discrete_in(&scope, shape()).read_granted(
        &sample0,
        DeviceGrant::Own {
            capacity: TOTAL,
            free: TOTAL,
            cache_reserve: BANK_RESERVE,
            reserve_policy: crate::memory::supply::DiscreteCacheReservePolicy::Fixed,
        },
    );
    let ledger = ledgers.device().clone();
    let t0 = Instant::now();
    ledger.read(
        ledger.sampled(t0),
        Reading::device(TOTAL, TOTAL, NOW)
            .with_cache_reserve(BANK_RESERVE)
            .with_reserve_policy(crate::memory::supply::DiscreteCacheReservePolicy::Fixed),
    );
    assert_eq!(ledger.estimate().budget(), TOTAL);
    assert_eq!(ledger.estimate().bank_hold_ceiling(), BANK_CEILING);

    let records_pool = ledger
        .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BLOCK).unwrap())
        .blocks;

    // 1. Hold 5 GiB committed + 10 GiB bank cache + 384 MiB non-fungible
    //    `bank_spare` from Pool A -> `physical_resident = 15.375 GiB` (only
    //    128 MiB below `bank_budget = 15.5 GiB`), while `held_now = 15 GiB`.
    let base_committed = 5 * GIB;
    let base_claim = ledger
        .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Load, base_committed))
        .expect("base committed fits");
    ledger
        .change(|_| base_claim.entry().take(&base_claim.entry().change(), base_committed, Pageable))
        .expect("base committed allocates");

    let initial_bank = 10 * GIB;
    let pool_a_spare = 384 * MIB;
    let bank_claim = ledger
        .change(|k| ledger.backing(&k.claims(), PoolClass::PRIMARY_RECORDS, initial_bank))
        .expect("initial bank fits");
    let bank_cached = bank_claim.into_backed_cache(CacheKind::Bank, Reclaim::Unbacked);
    ledger
        .change(|_| records_pool.take(&records_pool.change(), initial_bank + pool_a_spare, Pageable))
        .expect("initial records blocks fit");
    assert_eq!(ledger.estimate().bank_spare(), pool_a_spare);
    assert_eq!(ledger.estimate().physical_resident(), BANK_CEILING - 128 * MIB);

    // 2. Pool B needs 256 MiB of brand-new physical blocks (`bytes = 256 MiB`,
    //    `exact_alloc = 256 MiB`). Legacy `backing()` would credit Pool A's
    //    384 MiB `own_spare`, take the `external == 0` fast path, and then
    //    explode inside `State::entry_take`! `backing_exact` must refuse
    //    upfront because `physical_resident + 256 MiB > bank_budget (15.5 GiB)`.
    assert!(
        ledger
            .change(|k| {
                ledger.backing_exact(&k.claims(), PoolClass::PRIMARY_RECORDS, 256 * MIB, 256 * MIB)
            })
            .is_err(),
        "backing_exact must not credit non-fungible Pool A spare toward Pool B's 256 MiB new blocks"
    );

    // 3. A 128 MiB new block for Pool B fits (`physical_resident + 128 MiB == BANK_CEILING`)
    //    and succeeds cleanly, and `records_pool.take(128 MiB)` then succeeds too.
    let ok_claim = ledger
        .change(|k| {
            ledger.backing_exact(&k.claims(), PoolClass::PRIMARY_RECORDS, 128 * MIB, 128 * MIB)
        })
        .expect("128 MiB new block fits within bank_budget");
    drop(ok_claim);

    // 4. With `exact_alloc == 0` (reusing Pool B's own spare granules) while
    //    `held_now <= limit && physical_resident <= limit`, `backing_exact`
    //    takes the fast path cleanly. Conversely, if an unbacked committed
    //    claim pushes `held_now` to `BANK_CEILING - 64 MiB`, even when
    //    `physical_resident` still has 128 MiB of room, a 128 MiB `exact_alloc`
    //    is refused because `held_now + exact_alloc > bank_budget`.
    let zero_alloc = ledger
        .change(|k| {
            ledger.backing_exact(&k.claims(), PoolClass::PRIMARY_RECORDS, 64 * MIB, 0)
        })
        .expect("exact_alloc == 0 with held_now <= limit and physical_resident <= limit uses own spare");
    drop(zero_alloc);

    let unbacked = ledger
        .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Arena, 64 * MIB))
        .expect("unbacked committed claim fits");
    assert_eq!(ledger.estimate().held_now(), BANK_CEILING - 64 * MIB);
    assert_eq!(ledger.estimate().physical_resident(), BANK_CEILING - 128 * MIB);
    assert!(
        ledger
            .change(|k| {
                ledger.backing_exact(&k.claims(), PoolClass::PRIMARY_RECORDS, 128 * MIB, 128 * MIB)
            })
            .is_err(),
        "backing_exact must enforce bank_budget on held_now + exact_alloc as well as physical_resident + exact_alloc"
    );

    drop(unbacked);
    drop(bank_cached);
    ledger.change(|_| records_pool.freed(&records_pool.change(), initial_bank + pool_a_spare, Pageable));
    drop(base_claim);
}

#[test]
fn discrete_user_cap_subtracts_nvml_own_untracked_and_never_overshoots() {
    use crate::memory::supply::DiscreteCacheReservePolicy;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 24 * GIB;
    const USER_CAP: u64 = 12 * GIB;
    const RESERVE: u64 = 512 * MIB;
    const OWN_UNTRACKED_1: u64 = 1228 * MIB; // ~1.2 GiB
    const OWN_UNTRACKED_2: u64 = 2048 * MIB; // 2.0 GiB

    struct ScriptedFootprint(std::sync::Mutex<seismic::ProcessFootprint>);
    impl Footprints for ScriptedFootprint {
        fn footprint(
            &self,
            _: seismic::ProcessId,
            _: &seismic::StoreIdentity,
        ) -> seismic::ProcessFootprint {
            *self.0.lock().unwrap()
        }
    }

    let fp = Arc::new(ScriptedFootprint(std::sync::Mutex::new(
        seismic::ProcessFootprint::Observed(OWN_UNTRACKED_1),
    )));
    let scope = Ledgers::footprinted(fp.clone());
    let store_id = seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([0xA1; 16]));
    let ledger = scope.ledger(store_id, shape());
    let mut clock = Clock::new();
    let limit = seismic::StoreMemoryLimit {
        max_bytes: Some(USER_CAP),
        reserve_bytes: None,
    };

    // Initial reading: 0 ledger-allocated, 1.2 GiB untracked driver/NCCL overhead.
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device_with_limits(TOTAL, TOTAL - OWN_UNTRACKED_1, NOW, limit)
            .with_cache_reserve(RESERVE)
            .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
    );
    let est0 = ledger.estimate();
    assert_eq!(est0.own_untracked(), OWN_UNTRACKED_1);
    assert_eq!(est0.budget(), USER_CAP - OWN_UNTRACKED_1);
    assert_eq!(est0.allocatable(), USER_CAP - OWN_UNTRACKED_1);
    assert!(
        est0.bank_hold_ceiling() <= USER_CAP - OWN_UNTRACKED_1 - RESERVE,
        "bank_hold_ceiling ({}) must reserve at least {RESERVE} below effective user_cap ({})",
        est0.bank_hold_ceiling(),
        USER_CAP - OWN_UNTRACKED_1
    );
    assert_eq!(est0.bank_hold_ceiling(), USER_CAP - OWN_UNTRACKED_1 - RESERVE);

    // Fill ledger-tracked allocations right up to bank_hold_ceiling().
    let fill = est0.bank_hold_ceiling();
    let _held = commit(&ledger, fill);
    *fp.0.lock().unwrap() = seismic::ProcessFootprint::Observed(fill + OWN_UNTRACKED_1);
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device_with_limits(TOTAL, TOTAL - fill - OWN_UNTRACKED_1, NOW, limit)
            .with_cache_reserve(RESERVE)
            .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
    );
    let est1 = ledger.estimate();
    assert_eq!(est1.own_untracked(), OWN_UNTRACKED_1);
    assert_eq!(est1.budget(), USER_CAP - OWN_UNTRACKED_1);
    assert_eq!(est1.bank_reserve_excess(), 0);
    assert_eq!(est1.allocatable(), RESERVE);

    // Mid-run untracked growth (+820 MiB): own_untracked rises to 2.0 GiB,
    // lowering effective_user_cap and bank_hold_ceiling() so bank_reserve_excess() > 0.
    *fp.0.lock().unwrap() = seismic::ProcessFootprint::Observed(fill + OWN_UNTRACKED_2);
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device_with_limits(TOTAL, TOTAL - fill - OWN_UNTRACKED_2, NOW, limit)
            .with_cache_reserve(RESERVE)
            .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
    );
    let est2 = ledger.estimate();
    assert_eq!(est2.own_untracked(), OWN_UNTRACKED_2);
    assert_eq!(est2.budget(), USER_CAP - OWN_UNTRACKED_2);
    assert_eq!(est2.bank_hold_ceiling(), USER_CAP - OWN_UNTRACKED_2 - RESERVE);
    assert_eq!(
        est2.bank_reserve_excess(),
        OWN_UNTRACKED_2 - OWN_UNTRACKED_1,
        "mid-run own_untracked growth must raise bank_reserve_excess() by exact delta"
    );

    // WDDM when footprint is truly Unobserved: falls back to `0` instead of
    // charging external desktop/DWM `others` against `user_cap`.
    const DWM_EXTERNAL: u64 = 2 * GIB;
    *fp.0.lock().unwrap() = seismic::ProcessFootprint::Unobserved;
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device_with_limits(
            TOTAL,
            TOTAL - fill - OWN_UNTRACKED_2 - DWM_EXTERNAL,
            NOW,
            limit,
        )
        .with_reserve_policy(DiscreteCacheReservePolicy::WddmLocal),
    );
    let est_wddm_unobserved = ledger.estimate();
    assert_eq!(
        est_wddm_unobserved.own_untracked(),
        0,
        "Unobserved WDDM footprint must not double-subtract external DWM/browser others from user_cap"
    );
    assert_eq!(est_wddm_unobserved.budget(), USER_CAP);

    // WDDM with observed DXGI CurrentUsage (`fill + OWN_UNTRACKED_2`):
    // isolates our own untracked VRAM from DWM_EXTERNAL, bounds `budget()` and
    // `wddm_resident_room()` directly by `effective_user_cap`, and keeps
    // `bank_hold_ceiling()` at `effective_user_cap - unit` (without subtracting
    // a second full 1 GiB `wddm_local_cache_reserve`).
    *fp.0.lock().unwrap() = seismic::ProcessFootprint::Observed(fill + OWN_UNTRACKED_2);
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device_with_limits(
            TOTAL,
            TOTAL - fill - OWN_UNTRACKED_2 - DWM_EXTERNAL,
            NOW,
            limit,
        )
        .with_reserve_policy(DiscreteCacheReservePolicy::WddmLocal),
    );
    let est_wddm = ledger.estimate();
    assert_eq!(est_wddm.own_untracked(), OWN_UNTRACKED_2);
    assert_eq!(est_wddm.budget(), USER_CAP - OWN_UNTRACKED_2);
    assert_eq!(
        est_wddm.bank_hold_ceiling(),
        (USER_CAP - OWN_UNTRACKED_2).saturating_sub(est_wddm.block_unit()),
        "WDDM bank_hold_ceiling under --vram-max must not subtract a second full 1 GiB reserve from effective_user_cap"
    );
}

#[test]
fn discrete_user_cap_ignores_other_processes_when_nvml_isolates_own_footprint() {
    use crate::memory::supply::DiscreteCacheReservePolicy;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const TOTAL: u64 = 24 * GIB;
    const USER_CAP: u64 = 12 * GIB;
    const RESERVE: u64 = 512 * MIB;
    const ALLOCATED: u64 = 4 * GIB;
    const EXTERNAL_PROC: u64 = 6 * GIB;
    const OWN_UNTRACKED: u64 = 400 * MIB;

    struct ScriptedFootprint(std::sync::Mutex<seismic::ProcessFootprint>);
    impl Footprints for ScriptedFootprint {
        fn footprint(
            &self,
            _: seismic::ProcessId,
            _: &seismic::StoreIdentity,
        ) -> seismic::ProcessFootprint {
            *self.0.lock().unwrap()
        }
    }

    let fp = Arc::new(ScriptedFootprint(std::sync::Mutex::new(
        seismic::ProcessFootprint::Observed(OWN_UNTRACKED),
    )));
    let scope = Ledgers::footprinted(fp.clone());
    let store_id = seismic::StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([0xA2; 16]));
    let ledger = scope.ledger(store_id, shape());
    let mut clock = Clock::new();
    let limit = seismic::StoreMemoryLimit {
        max_bytes: Some(USER_CAP),
        reserve_bytes: None,
    };

    // Initial reading with 6 GiB external process + 400 MiB own untracked (`others = 6.4 GiB`).
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device_with_limits(TOTAL, TOTAL - EXTERNAL_PROC - OWN_UNTRACKED, NOW, limit)
            .with_cache_reserve(RESERVE)
            .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
    );
    let _held = commit(&ledger, ALLOCATED);
    *fp.0.lock().unwrap() = seismic::ProcessFootprint::Observed(ALLOCATED + OWN_UNTRACKED);
    ledger.read(
        ledger.sampled(clock.next()),
        Reading::device_with_limits(
            TOTAL,
            TOTAL - ALLOCATED - EXTERNAL_PROC - OWN_UNTRACKED,
            NOW,
            limit,
        )
        .with_cache_reserve(RESERVE)
        .with_reserve_policy(DiscreteCacheReservePolicy::Fixed),
    );

    let est = ledger.estimate();
    assert_eq!(est.others(), EXTERNAL_PROC + OWN_UNTRACKED);
    assert_eq!(
        est.own_untracked(),
        OWN_UNTRACKED,
        "NVML must isolate our own 400 MiB untracked VRAM instead of charging external process's 6 GiB"
    );
    assert_eq!(est.budget(), USER_CAP - OWN_UNTRACKED);
    assert_eq!(est.bank_hold_ceiling(), USER_CAP - OWN_UNTRACKED - RESERVE);
}
