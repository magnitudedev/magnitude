use crate::CompletionWake;
use std::time::{Duration, Instant};
use std::sync::atomic::{AtomicBool, AtomicU64};
use crate::experts::watcher::Join;
use super::resize::{Cut, Joining, RecordsAt, Stores, grow_by_slots};
use crate::storage_thread::StorageThread;

use super::*;

/// A growth joins slot by slot, each only once every group holds its
/// records, its pool's blocks charged to the store's pool entry within the
/// slot's change (a charge outside one panics in this scope), and a stop
/// ends it at the next slot: two groups of a record a slot in one pool of
/// two-granule blocks on the CPU backend, grown from one slot toward six,
/// stopped as slot 3 joins, joined 2 and 3 and stopped there; a record
/// freed is claimed again in its hole. A block is charged what the backend
/// allocates for it (whole host pages at least), as the first slot's block
/// was, beside what the pool and its stores charged as they opened.
#[test]
fn a_growth_joins_each_slot_as_every_group_holds_it() {
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    let regions = [seismic::SlabRegion { element: seismic::Element::bool(), row_shape: vec![64] }];
    let layout = seismic::SlabLayout::for_regions(1, 8, &regions).unwrap();
    let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
    let scope = crate::memory::ledger::Ledgers::strict();
    let _owner = scope.changes().own();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, std::sync::Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() }));
    ledger.read(ledger.sampled(Instant::now()), crate::memory::supply::Reading::device(1 << 40, 1 << 40, crate::domain::fixtures::NO_LAG));
    let changes = scope.changes().clone();
    // A slot is a block: a granule of each group.
    let entries = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(2 * granule).expect("a slot's block"));
    let charges = seismic::Charges::tally(&device);
    let pool = seismic::Pool::open(&entries.charges(&device, seismic::Contract::Shared), seismic::Contract::Shared, granule, 2 * granule).unwrap();
    let groups = (0..2).map(|_| (seismic::SlabTensor::in_pool(&charges, &pool, 1, 8, &regions).unwrap(), 0, vec![64])).collect();
    let stores = Arc::new(Stores::new(
        vec![(pool, seismic::BlockSize { bytes: 2 * granule, held: 2 * granule, absent: granule })],
        vec![0, 0],
        groups,
    ));
    let opened = ledger.estimate().allocated();
    let records: RecordsAt = Arc::new(|_, at| at);
    // The first slot's records, claimed as the bank opened; the growth's
    // claim holds the granules its slots take.
    changes.change(|_| (0..2).for_each(|group| assert_eq!(stores.claim_to(group, 1).unwrap(), [0])));
    let block = ledger.estimate().allocated() - opened;
    assert!(block >= 2 * granule, "a block is charged its granules at least: {block} bytes");
    let blocks = |slots: u64| opened + slots * block;
    let claim = ledger.change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 6 * 2 * granule)).expect("the slots fit");
    let (slots, stop, rises) = (AtomicU64::new(1), AtomicBool::new(false), Mutex::new(()));
    let posted = Mutex::new(Vec::new());
    let grown = grow_by_slots(
        &stores,
        (1, 6),
        &records,
        Joining::Bank,
        &changes,
        |join| {
            let Join::Bank { records, .. } = join else { panic!("a bank's join") };
            let at = records[0][0] as u64 + 1;
            assert_eq!(records, vec![vec![at as usize - 1]; 2], "each group claims the slot's record in its lowest hole");
            assert!((0..2).all(|group| stores.present(group) >= at), "slot {at} joined before every group holds it");
            assert_eq!(ledger.estimate().allocated(), blocks(at), "slot {at} joined before its block was charged");
            posted.lock().unwrap().push(at);
            if at == 3 {
                stop.store(true, Ordering::Release);
            }
        },
        (&slots, &rises),
        &stop,
        || Some(()),
    );
    assert_eq!(*posted.lock().unwrap(), [2, 3]);
    assert_eq!(slots.load(Ordering::Acquire), 3);
    assert!(matches!(grown.cut, Cut::Preempted) && grown.joined.is_some());
    assert_eq!(stores.charged(), 3 * 2 * granule, "a granule a record held");
    // Stopped before its first slot, it joins none: its end says so.
    let again = grow_by_slots(&stores, (3, 6), &records, Joining::Bank, &changes, |_| unreachable!("no slot joins"), (&slots, &rises), &stop, || Some(()));
    assert!(again.joined.is_none() && matches!(again.cut, Cut::Preempted));
    // A slot the load's traffic does not let begin ends the growth there.
    let held = grow_by_slots(&stores, (3, 6), &records, Joining::Bank, &changes, |_| unreachable!("no slot joins"), (&slots, &rises), &AtomicBool::new(false), || None::<()>);
    assert!(held.joined.is_none() && matches!(held.cut, Cut::Preempted));
    assert!((0..2).all(|group| stores.present(group) == 3));
    // A record freed leaves a hole, which the next claim fills from the
    // granule free in its block.
    stores.free(0, &[1]).unwrap();
    assert_eq!(stores.present(0), 2);
    changes.change(|_| assert_eq!(stores.claim_to(0, 3).unwrap(), [1]));
    assert_eq!(ledger.estimate().allocated(), blocks(3), "the hole refilled in place");
    changes.change(|_| drop((claim, stores)));
}

/// A records pool's absent granule, which every free slot names and no
/// slab holds, is committed memory of its own entry, never the pool's
/// spare: opened on the ledger, the pool allocates it and holds no spare,
/// and the spare a claim then leaves is what a growth claims without
/// allocating. Its spare counting as the bank's room
/// (`Estimate::import_room`) sized a Metal bank one granule past its budget
/// when the absent granule was charged to the blocks' entry.
#[test]
fn a_pools_absent_granule_is_committed_never_spare() {
    use crate::memory::ledger::CacheKind;
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    let regions = [seismic::SlabRegion { element: seismic::Element::bool(), row_shape: vec![64] }];
    let layout = seismic::SlabLayout::for_regions(1, 2, &regions).unwrap();
    let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
    let scope = crate::memory::ledger::Ledgers::strict();
    let _owner = scope.changes().own();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, std::sync::Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() }));
    ledger.read(ledger.sampled(Instant::now()), crate::memory::supply::Reading::device(1 << 40, 1 << 40, crate::domain::fixtures::NO_LAG));
    let changes = scope.changes().clone();
    let entries = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(2 * granule).expect("a block"));
    let charges = seismic::Charges::tally(&device);
    let pool = seismic::Pool::open(&entries.charges(&device, seismic::Contract::Shared), seismic::Contract::Shared, granule, 2 * granule).unwrap();
    let groups = vec![(seismic::SlabTensor::in_pool(&charges, &pool, 1, 2, &regions).unwrap(), 0, vec![64])];
    let stores = Arc::new(Stores::new(
        vec![(pool, seismic::BlockSize { bytes: 2 * granule, held: 2 * granule, absent: granule })],
        vec![0],
        groups,
    ));
    let opened = ledger.estimate();
    assert!(opened.allocated() >= granule, "the pool allocated its absent granule as it opened");
    assert_eq!((opened.cache(), opened.committed()), (0, opened.allocated()), "committed, none of it spare");
    // A growth's first record takes a block: its other granule and the
    // block's rounding are spare.
    let claim = ledger.change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, granule)).expect("room");
    changes.change(|_| assert_eq!(stores.claim_to(0, 1).unwrap(), [0]));
    let one = ledger.estimate();
    let block = one.allocated() - opened.allocated();
    assert!(block >= 2 * granule, "a block is charged its granules at least: {block} bytes");
    assert_eq!(one.cache_of(CacheKind::Spare), block - granule, "spare is the block's free granule and its rounding");
    assert_eq!(one.committed(), opened.committed() + granule, "the absent granule beside the claim's record");
    // The next record is the spare granule, claimed in place.
    changes.change(|_| assert_eq!(stores.claim_to(0, 2).unwrap(), [1]));
    assert_eq!(ledger.estimate().allocated(), one.allocated(), "the spare granule is one a growth claims");
    changes.change(|_| drop((claim, stores)));
}

/// A long growth never starves the load's settled samples, nor they it,
/// nor does either panic: the bank grows from one slot to ninety on its
/// resize thread, each slot's claims one change begun only while no settled
/// sample waits ([`Changes::back`]), while the sampling thread, the scope's
/// owner with its own change open as a load's is (`OpenChange`), takes
/// settled samples one after another until the growth ends. A settled
/// sample waits for the steps under way when it began (and the entry changes
/// beside it, which this growth makes none of), because the owner's open
/// change does not hold steps off while its thread waits in the sample
/// (`Sampled::settled`).
///
/// What it guards: that no sample waits on the growth's length, in the
/// product's configuration. The 60-second guard is a bound, not a timing:
/// ninety slots finish far inside it only if samples yield to steps; a
/// regression shows as the guard's panic, not as a measured delay. Every sample returns
/// within the test's time guard, some while slots were joining, and the
/// growth ends whole: all ninety slots joined, their granules charged.
///
/// It guards the failure a real GLM run met as its expert bank grew from 88
/// to 89 slots: the sampler, which then waited with a deadline, found no
/// sample standing within a reading interval though no change was under
/// way, and panicked ("no sample stood within a reading interval with no
/// change under way"), its slot-by-slot growth having left it no quiet
/// moment.
///
/// The samples the owner takes also move as a streamed load's page cache
/// does: between samples clean file cache rises and free falls by the same
/// bytes, as expert reads fill the cache. What makes a sample stand is only
/// our own changes (`Sampled::attempt` compares the scope's change counter
/// before and after the read, never an OS figure), so OS page-cache churn
/// can neither starve nor stall one. And the cache is supply, never
/// others': each reading, folded into the ledger as the load folds it, leaves
/// the supply it derives (free above target plus clean cache) unchanged
/// while their sum is, and others' bytes never rise, the bank's own charges
/// only ever lowering what the store uses beyond its supply and the
/// process's.
#[test]
fn a_long_growth_beside_settled_samples_never_starves_or_panics_them() {
    const SLOTS: u64 = 90;
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    let regions = [seismic::SlabRegion { element: seismic::Element::bool(), row_shape: vec![64] }];
    let layout = seismic::SlabLayout::for_regions(1, SLOTS, &regions).unwrap();
    let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
    let scope = crate::memory::ledger::Ledgers::strict();
    // The sampling thread owns the scope with a change open, as a load does
    // (`OpenChange::begin` in the load path), and takes its settled samples
    // inside it: the one configuration the product reaches.
    let _load = crate::memory::ledger::OpenChange::begin(scope.changes());
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, std::sync::Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() }));
    // Host RAM of 1 TiB whose free and clean cache always sum to 1 GiB.
    const TOTAL: u64 = 1 << 40;
    const SUPPLY: u64 = 1 << 30;
    let host = |clean: u64| seismic::HostSample {
        supply: seismic::Supply { free_beyond_target: i64::try_from(SUPPLY - clean).expect("bytes fit i64"), clean_cache: clean, cold_reclaimable: 0 },
        ..crate::memory::ledger::tests::host_sample(TOTAL, SUPPLY)
    };
    let first = host(0);
    let start = ledger.read(ledger.sampled(Instant::now()), crate::memory::supply::Reading::host(&first));
    let (others, supply) = (start.others(), start.supply());
    assert_eq!(supply, SUPPLY as i64);
    let changes = scope.changes().clone();
    let entries = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(2 * granule).expect("a slot's block"));
    let charges = seismic::Charges::tally(&device);
    let pool = seismic::Pool::open(&entries.charges(&device, seismic::Contract::Shared), seismic::Contract::Shared, granule, 2 * granule).unwrap();
    // A store of a slot for each of the ninety.
    let groups = (0..2).map(|_| (seismic::SlabTensor::in_pool(&charges, &pool, 1, SLOTS, &regions).unwrap(), 0, vec![64])).collect();
    let stores = Arc::new(Stores::new(
        vec![(pool, seismic::BlockSize { bytes: 2 * granule, held: 2 * granule, absent: granule })],
        vec![0, 0],
        groups,
    ));
    let opened = ledger.estimate().allocated();
    let records: RecordsAt = Arc::new(|_, at| at);
    changes.change(|_| (0..2).for_each(|group| assert_eq!(stores.claim_to(group, 1).unwrap(), [0])));
    // What the backend charges a block (whole host pages at least).
    let block = ledger.estimate().allocated() - opened;
    let claim = ledger.change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, SLOTS * 2 * granule)).expect("the slots fit");
    let (slots, stop, rises, joined) = (Arc::new(AtomicU64::new(1)), Arc::new(AtomicBool::new(false)), Arc::new(Mutex::new(())), Arc::new(AtomicU64::new(0)));
    // The growth runs on the resize thread as the bank's does.
    let resize_thread = StorageThread::start("bank-test-growth").unwrap();
    let done = {
        let (stores, changes, records, slots, stop, rises, joined) =
            (stores.clone(), changes.clone(), records.clone(), slots.clone(), stop.clone(), rises.clone(), joined.clone());
        resize_thread.run(CompletionWake::new(|| {}), move || {
            grow_by_slots(
                &stores,
                (1, SLOTS),
                &records,
                Joining::Bank,
                &changes,
                |join| {
                    let Join::Bank { .. } = join else { panic!("a bank's join") };
                    joined.fetch_add(1, Ordering::AcqRel);
                },
                (&slots, &rises),
                &stop,
                || Some(()),
            )
        })
    };
    // The owner samples, settled, until the growth ends: each sample is a
    // load's (`Sample::settled` beside the scope's changes).
    let deadline = Instant::now() + Duration::from_secs(60);
    let (mut samples, mut seen) = (0u64, std::collections::BTreeSet::new());
    while done.lock().unwrap().is_none() {
        assert!(Instant::now() < deadline, "a settled sample or the growth starved: {samples} samples, {} slots joined", joined.load(Ordering::Acquire));
        // The cache fills a megabyte a sample and wraps at half the supply.
        let sample = crate::memory::ledger::Sample::scripted(&changes, host((samples * (1 << 20)) % (SUPPLY / 2)));
        let read = ledger.read(sample.at(), crate::memory::supply::Reading::host(sample.host()));
        assert_eq!(read.supply(), supply, "cache movement is supply: the reading derives the same supply");
        assert!(read.others() <= others, "cache movement is never others': {} beside {others}", read.others());
        samples += 1;
        seen.insert(joined.load(Ordering::Acquire));
        if samples >= 1 {
            std::thread::sleep(Duration::from_micros(50));
        }
    }
    let (grown, _) = done.lock().unwrap().take().expect("the growth ended");
    assert!(samples >= 3 && seen.len() >= 3, "samples were taken while slots were joining: {samples} samples saw {seen:?}");
    assert!(matches!(grown.cut, Cut::None) && grown.joined.is_some());
    assert_eq!(joined.load(Ordering::Acquire), SLOTS - 1, "every slot after the first joined");
    assert_eq!(slots.load(Ordering::Acquire), SLOTS);
    assert!((0..2).all(|group| stores.present(group) == SLOTS));
    assert_eq!(stores.charged(), SLOTS * 2 * granule);
    assert_eq!(ledger.estimate().allocated(), opened + SLOTS * block, "a block a slot");
    changes.change(|_| drop((claim, stores)));
}

/// `Growing::ended` acquires `done` before reading the reached slot count or
/// evaluating the store's post-growth charge, so an advance racing the resize
/// thread's completion can never pair a pre-completion slot count (`from == to`)
/// with a completed `Grown` outcome or read `charged` while still `None`.
#[test]
fn growing_ended_reads_reached_slots_and_charge_after_done_is_taken() {
    use super::resize::{Cut, Growing, Grown, Spent};
    use crate::{BankHolding, BankResized};
    let done: crate::storage_thread::Done<Grown> = crate::storage_thread::Done::new();
    let growing = Growing {
        from: 39,
        charged: 39 * 1024,
        decided: Instant::now(),
        stop: Arc::new(AtomicBool::new(false)),
        done: done.clone(),
    };
    assert!(
        growing
            .ended(BankHolding::Experts, || panic!("charged must not run before done is ready"))
            .is_none()
    );
    let now = Instant::now();
    *done.lock().unwrap() = Some((
        Grown {
            at: 40,
            joined: Some((now, now)),
            cut: Cut::None,
            spent: Spent::default(),
        },
        now,
    ));
    let (resized, _) = growing
        .ended(BankHolding::Experts, || 40 * 1024)
        .expect("done is ready")
        .expect("growth succeeded");
    assert!(
        matches!(resized, BankResized::Grown { holding: BankHolding::Experts, from: 39, to: 40, grown: 1024, refused: None, .. }),
        "{resized:?}"
    );
}

/// `Stores::records()` resolves slab views on demand without pinning idle
/// slabs, so a shrink that punches holes across blocks can vacate and return
/// blocks to the OS; holding an active `HeldRecord` pins only that record's
/// slab until dropped.
#[test]
fn pooled_records_do_not_pin_idle_slabs_against_pool_vacation() {
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    let regions = [seismic::SlabRegion { element: seismic::Element::i32(), row_shape: vec![16] }];
    let layout = seismic::SlabLayout::for_regions(1, 8, &regions).unwrap();
    let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
    let block_bytes = 4 * granule;
    let scope = crate::memory::ledger::Ledgers::strict();
    let _owner = scope.changes().own();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() }));
    ledger.read(ledger.sampled(Instant::now()), crate::memory::supply::Reading::device(1 << 40, 1 << 40, crate::domain::fixtures::NO_LAG));
    let changes = scope.changes().clone();
    let entries = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(block_bytes).unwrap());
    let charges = seismic::Charges::tally(&device);
    let pool = seismic::Pool::open(&entries.charges(&device, seismic::Contract::Shared), seismic::Contract::Shared, granule, block_bytes).unwrap();
    let store = seismic::SlabTensor::in_pool(&charges, &pool, 1, 8, &regions).unwrap();
    let stores = Arc::new(Stores::new(
        vec![(pool.clone(), seismic::BlockSize { bytes: block_bytes, held: block_bytes, absent: granule })],
        vec![0],
        vec![(store, 0, vec![64])],
    ));
    let claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 8 * granule))
        .expect("8 slabs fit");
    // Claim 8 slabs across 2 blocks of 4 granules each.
    changes.change(|_| assert_eq!(stores.claim_to(0, 8).unwrap().len(), 8));
    let records = stores.records().unwrap();
    // Free 2 slabs in block 0 and 2 slabs in block 1 (holes in both blocks,
    // neither empty on its own).
    stores.free(0, &[0, 1, 4, 5]).unwrap();
    // While active holds pin a live slab in both blocks (slot 3 in block 0,
    // slot 7 in block 1), neither block can vacate; once one hold drops,
    // `return_freed` skips the still-pinned block and vacates the other.
    let held_0 = records[0][0].hold(3);
    let held_1 = records[0][0].hold(7);
    let returned_while_both_held = changes.change(|_| pool.return_freed(4 * granule).unwrap());
    assert_eq!(returned_while_both_held, 0, "active holds on both blocks defer vacation");
    drop(held_0);
    let returned = changes.change(|_| pool.return_freed(0).unwrap());
    assert!(returned >= block_bytes, "idle pooled records must not pin slabs: returned {returned}");
    drop(held_1);
    // The moved slabs remain readable through `records` at their new addresses.
    let _ = records[0][0].hold(3);
    let _ = records[0][0].hold(7);
    changes.change(|_| drop((claim, records, stores)));
}

/// `Stores::charged` reports whole-block charge (`BlockSize::charge`), matching
/// `ExpertBankPlan::resident_charge` and `BankCache::fit`, and `Pool::owed`
/// reflects deferred owed bytes until settled blocks drain via `return_freed(0)`
/// or `return_freed_sync`.
#[test]
fn stores_charged_uses_whole_blocks_and_owed_drains_settled_blocks() {
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    let regions = [seismic::SlabRegion { element: seismic::Element::bool(), row_shape: vec![64] }];
    let layout = seismic::SlabLayout::for_regions(1, 8, &regions).unwrap();
    let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
    let block_bytes = 4 * granule;
    let block = seismic::BlockSize { bytes: block_bytes, held: block_bytes, absent: granule };
    let scope = crate::memory::ledger::Ledgers::strict();
    let _owner = scope.changes().own();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, std::sync::Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() }));
    ledger.read(ledger.sampled(Instant::now()), crate::memory::supply::Reading::device(1 << 40, 1 << 40, crate::domain::fixtures::NO_LAG));
    let changes = scope.changes().clone();
    let entries = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(block_bytes).unwrap());
    let charges = seismic::Charges::tally(&device);
    let pool = seismic::Pool::open(&entries.charges(&device, seismic::Contract::Shared), seismic::Contract::Shared, granule, block_bytes).unwrap();
    let store = seismic::SlabTensor::in_pool(&charges, &pool, 1, 8, &regions).unwrap();
    let stores = Arc::new(Stores::new(vec![(pool.clone(), block)], vec![0], vec![(store, 0, vec![64])]));
    let claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 8 * granule))
        .expect("8 slabs fit");

    // 1..=4 granules charge 1 whole block; 5..=8 granules charge 2 whole blocks.
    assert_eq!(stores.charged(), 0);
    changes.change(|_| assert_eq!(stores.claim_to(0, 1).unwrap().len(), 1));
    assert_eq!(stores.charged(), block_bytes);
    changes.change(|_| assert_eq!(stores.claim_to(0, 4).unwrap().len(), 3));
    assert_eq!(stores.charged(), block_bytes);
    changes.change(|_| assert_eq!(stores.claim_to(0, 8).unwrap().len(), 4));
    assert_eq!(stores.charged(), 2 * block_bytes);

    // Free 2 slabs in each block while both blocks are pinned by views:
    // `return_freed` defers and `pool.owed()` stays non-zero.
    let records = stores.records().unwrap();
    stores.free(0, &[0, 1, 4, 5]).unwrap();
    assert_eq!(stores.charged(), block_bytes, "4 remaining granules fit 1 block");
    let held_0 = records[0][0].hold(3);
    let held_1 = records[0][0].hold(7);
    assert_eq!(changes.change(|_| pool.return_freed(block_bytes).unwrap()), 0);
    assert!(pool.owed() > 0, "deferred return keeps pool.owed() > 0");

    // Once a view drops, draining via `return_freed(0)` vacates and pays `owed`.
    drop(held_0);
    let drained = changes.change(|_| pool.return_freed(0).unwrap());
    assert!(drained >= block_bytes, "return_freed(0) drained settled block: {drained}");
    assert_eq!(pool.owed(), 0, "owed clears once block returns");

    drop(held_1);
    changes.change(|_| drop((claim, records, stores)));
}

/// Reproduces RC1: a fragmented multi-block pool (20 blocks x 10 granules/block =
/// 200 live slots) where evicting 1 block's worth of slots scattered across 10
/// distinct blocks leaves zero empty blocks. Because `Group::bank` now holds
/// on-demand `Stores::records()` instead of permanent `Tensor` views,
/// `return_freed_sync(block_bytes)` vacates a block in one pass and returns
/// `>= block_bytes` while preserving 190/200 (95%) of live slots and keeping
/// moved slabs intact.
#[test]
fn fragmented_multiblock_reclaim_vacates_one_block_without_collateral_wipeout() {
    const BLOCKS: u64 = 20;
    const PER_BLOCK: u64 = 10;
    const TOTAL_SLOTS: u64 = BLOCKS * PER_BLOCK;

    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    let regions = [seismic::SlabRegion { element: seismic::Element::i32(), row_shape: vec![16] }];
    let layout = seismic::SlabLayout::for_regions(1, TOTAL_SLOTS, &regions).unwrap();
    let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
    let block_bytes = PER_BLOCK * granule;
    let block = seismic::BlockSize { bytes: block_bytes, held: block_bytes, absent: granule };

    let scope = crate::memory::ledger::Ledgers::strict();
    let _owner = scope.changes().own();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() }));
    ledger.read(ledger.sampled(Instant::now()), crate::memory::supply::Reading::device(1 << 40, 1 << 40, crate::domain::fixtures::NO_LAG));
    let changes = scope.changes().clone();
    let entries = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(block_bytes).unwrap());
    let charges = seismic::Charges::tally(&device);
    let pool = seismic::Pool::open(&entries.charges(&device, seismic::Contract::Shared), seismic::Contract::Shared, granule, block_bytes).unwrap();
    let store = seismic::SlabTensor::in_pool(&charges, &pool, 1, TOTAL_SLOTS, &regions).unwrap();
    let stores = Arc::new(Stores::new(vec![(pool.clone(), block)], vec![0], vec![(store, 0, vec![64])]));
    let claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, TOTAL_SLOTS * granule))
        .expect("200 slabs fit");

    // Claim 200 slabs across 20 full blocks and resolve on-demand `Records`
    // (the same handle `Group::bank` holds for `Placer::Tier`).
    changes.change(|_| assert_eq!(stores.claim_to(0, TOTAL_SLOTS).unwrap().len(), TOTAL_SLOTS as usize));
    let bank_records = stores.records().unwrap();
    assert_eq!(stores.present(0), TOTAL_SLOTS);
    assert_eq!(stores.charged(), BLOCKS * block_bytes);

    // Stamp a distinct value into every live slab using on-demand `tensor()`
    // (temporary views drop immediately, leaving idle slabs unviewed).
    for slot in 0..TOTAL_SLOTS {
        let marker = [slot as i32; 16];
        let bytes: &[u8] = unsafe { std::slice::from_raw_parts(marker.as_ptr().cast::<u8>(), std::mem::size_of_val(&marker)) };
        bank_records[0][0].tensor(slot).write_from_host(bytes).unwrap();
    }

    // Evict exactly 1 block's worth (10 slots) scattered across 10 different
    // blocks (1 slot per block: slots 0, 10, 20, ..., 90) so zero blocks are
    // empty on their own.
    let scattered: Vec<u32> = (0..PER_BLOCK).map(|b| (b * PER_BLOCK) as u32).collect();
    stores.free(0, &scattered).unwrap();

    // Synchronous reclaim returns >= 1 block via pool vacation while keeping
    // 190/200 (95%) of live slots intact (never wiping out 89% of the bank).
    let returned = changes.change(|_| pool.return_freed_sync(block_bytes).unwrap());
    assert!(returned >= block_bytes, "expected at least one block ({block_bytes} B) returned, got {returned}");
    assert_eq!(stores.present(0), TOTAL_SLOTS - PER_BLOCK, "must preserve 95% of live slots");
    assert_eq!(stores.charged(), (BLOCKS - 1) * block_bytes);

    // Verify surviving slabs (including any relocated out of the vacated block)
    // still read back their exact markers through on-demand `Records::tensor`.
    let evicted_set: std::collections::BTreeSet<u64> = scattered.iter().map(|&s| u64::from(s)).collect();
    for slot in 0..TOTAL_SLOTS {
        if evicted_set.contains(&slot) {
            continue;
        }
        let buf = bank_records[0][0].tensor(slot).read_to_host().unwrap();
        let word = i32::from_ne_bytes(buf[..4].try_into().unwrap());
        assert_eq!(word, slot as i32, "surviving slab {slot} corrupted after vacation");
    }

    changes.change(|_| drop((claim, bank_records, stores)));
}

/// Shared global tail decode-stage scratch (`Stores::alias_tail_stage`) maps
/// multiple groups' `[stage_base .. stage_base + stage_slots)` ranges onto ONE
/// shared backing tensor outside the pool's granule tracker: zero pool blocks
/// are charged for tail scratch, `present()` excludes tail slots, subsequent
/// `claim_to()` growth never collides with `stage_base`, and writes to group 0's
/// tail slot are visible through group 1's aliased tail slot.
#[test]
fn stores_alias_tail_stage_shares_one_backing_and_excludes_present() {
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    let stage_base = 16u64;
    let stage_slots = 4u64;
    let total_slots = stage_base + stage_slots;
    let regions = [seismic::SlabRegion { element: seismic::Element::i32(), row_shape: vec![16] }];
    let layout = seismic::SlabLayout::for_regions(1, total_slots, &regions).unwrap();
    let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
    let block_bytes = 4 * granule;
    let block = seismic::BlockSize { bytes: block_bytes, held: block_bytes, absent: granule };

    let scope = crate::memory::ledger::Ledgers::strict();
    let _owner = scope.changes().own();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() }));
    ledger.read(ledger.sampled(Instant::now()), crate::memory::supply::Reading::device(1 << 40, 1 << 40, crate::domain::fixtures::NO_LAG));
    let changes = scope.changes().clone();
    let entries = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(block_bytes).unwrap());
    let charges = seismic::Charges::tally(&device);
    let pool = seismic::Pool::open(&entries.charges(&device, seismic::Contract::Shared), seismic::Contract::Shared, granule, block_bytes).unwrap();
    let store0 = seismic::SlabTensor::in_pool(&charges, &pool, 1, total_slots, &regions).unwrap();
    let store1 = seismic::SlabTensor::in_pool(&charges, &pool, 1, total_slots, &regions).unwrap();
    let stores = Arc::new(Stores::new(
        vec![(pool.clone(), block)],
        vec![0, 0],
        vec![(store0, 0, vec![64]), (store1, 0, vec![64])],
    ));
    let claim = ledger
        .change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 2 * stage_base * granule))
        .expect("32 slabs fit");
    // SAFETY: test immediately initializes or inspects aliased tail slots.
    let backing = unsafe { seismic::Tensor::uninitialized(&charges, seismic::Element::u32(), &[(stage_slots * granule) / 4]) }.unwrap();

    changes.change(|_| {
        let initial = stores.claim_to(0, 8).unwrap();
        assert_eq!(initial, (0..8).collect::<Vec<_>>());
        let tail0 = stores.alias_tail_stage(0, stage_base, stage_slots, &backing, granule).unwrap();
        let tail1 = stores.alias_tail_stage(1, stage_base, stage_slots, &backing, granule).unwrap();
        assert_eq!(tail0, (16..20).collect::<Vec<_>>());
        assert_eq!(tail1, (16..20).collect::<Vec<_>>());
    });
    assert_eq!(stores.present(0), 8, "present() must exclude aliased tail decode stage scratch");
    assert_eq!(stores.present(1), 0, "present() must exclude aliased tail decode stage scratch");
    assert_eq!(stores.charged(), 2 * block_bytes, "aliased tail slots must consume zero pool blocks (only 8 slabs = 2 blocks)");

    changes.change(|_| {
        let growth = stores.claim_to(0, 12).unwrap();
        assert_eq!(growth, (8..12).collect::<Vec<_>>(), "claim_to must claim below stage_base");
    });
    assert_eq!(stores.present(0), 12);
    assert_eq!(stores.charged(), 3 * block_bytes, "12 slabs = 3 blocks, zero pool charge for aliased tail slots");

    changes.change(|_| drop((claim, stores, backing)));
}

/// Issue #529 regression: when multi-group growth claims a new slot for group 0
/// (allocating a new block in the shared pool) and group 1 hits a capacity
/// refusal, `grow_by_slots` rolls back group 0 cleanly without panicking,
/// restores `present()` / `charged()`, and returns the freshly emptied block.
#[test]
fn grow_by_slots_rollback_on_multi_group_refusal_unclaims_and_returns_empty_block() {
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    let regions = [seismic::SlabRegion { element: seismic::Element::bool(), row_shape: vec![64] }];
    let layout = seismic::SlabLayout::for_regions(1, 8, &regions).unwrap();
    let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
    let block_bytes = granule;
    let block_size = seismic::BlockSize { bytes: block_bytes, held: block_bytes, absent: granule };

    let scope = crate::memory::ledger::Ledgers::strict();
    let _owner = scope.changes().own();
    let changes = scope.changes().clone();
    let tally = Arc::new(seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam));
    let pool_charges = seismic::PoolCharges::one(&device.charges_in(
        seismic::Contract::Shared,
        tally.clone(),
    ));
    let charges = seismic::Charges::tally(&device);
    let pool = seismic::Pool::open(&pool_charges, seismic::Contract::Shared, granule, block_bytes).unwrap();
    let opened_held = tally.held();
    let store0 = seismic::SlabTensor::in_pool(&charges, &pool, 1, 8, &regions).unwrap();
    let store1 = seismic::SlabTensor::in_pool(&charges, &pool, 1, 8, &regions).unwrap();
    let stores = Arc::new(Stores::new(
        vec![(pool.clone(), block_size)],
        vec![0, 0],
        vec![(store0, 0, vec![64]), (store1, 0, vec![64])],
    ));

    // Claim slot 1 across both groups (2 blocks) and measure the exact
    // host-page-rounded block charge.
    changes.change(|_| {
        assert_eq!(stores.claim_to(0, 1).unwrap(), vec![0]);
        assert_eq!(stores.claim_to(1, 1).unwrap(), vec![0]);
    });
    let before_held = tally.held();
    let actual_block = (before_held - opened_held) / 2;
    assert!(actual_block >= block_bytes);

    // Allow room for exactly 1 more block (3 blocks total): slot 2 succeeds on
    // group 0 by allocating block #3, then hits capacity refusal on group 1
    // when requesting block #4.
    tally.bound(opened_held + 3 * actual_block);

    let records: RecordsAt = Arc::new(|_, at| at);
    let (slots, stop, rises) = (AtomicU64::new(1), AtomicBool::new(false), Mutex::new(()));
    let grown = grow_by_slots(
        &stores,
        (1, 4),
        &records,
        Joining::Bank,
        &changes,
        |_| panic!("aborted slot 2 must never join"),
        (&slots, &rises),
        &stop,
        || Some(()),
    );
    assert_eq!(grown.at, 1);
    assert!(grown.joined.is_none());
    assert!(matches!(grown.cut, Cut::Refused(_)), "expected refusal on group 1");
    assert_eq!(stores.present(0), 1, "group 0 record rolled back cleanly");
    assert_eq!(stores.present(1), 1, "group 1 unchanged");
    assert_eq!(stores.charged(), 2 * block_bytes);
    let deadline = Instant::now() + Duration::from_secs(5);
    while pool.releasing() && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(
        tally.held(),
        before_held,
        "freshly allocated empty block returned cleanly on rollback"
    );
    changes.change(|_| drop(stores));
}

/// Regression for Issue #612: on boundary-parked backends (Vulkan,
/// `fence_host_repoints == true`), host-mapped slab address tables
/// (`Contract::Upload` / `Contract::Shared`) are repointed synchronously on the
/// CPU without incrementing `device_repoints`, yet already-submitted GPU
/// batches (`< next_unbegun`) cannot see those host writes until the next
/// `DirectBatch::open` `HOST_WRITE -> COMPUTE_SHADER` barrier. `grow_by_slots_gated`
/// must therefore fence newly claimed `SlabFill::Unwritten` records at
/// `ready_at = next_unbegun()`.
#[test]
fn grow_by_slots_fences_host_repoints_on_boundary_parked_backends() {
    use super::resize::grow_by_slots_gated;
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
    let regions = [seismic::SlabRegion { element: seismic::Element::bool(), row_shape: vec![64] }];
    let layout = seismic::SlabLayout::for_regions(1, 8, &regions).unwrap();
    let granule = layout.slab_bytes.next_multiple_of(layout.slab_alignment);
    let scope = crate::memory::ledger::Ledgers::strict();
    let _owner = scope.changes().own();
    let ledger = scope.ledger(seismic::StoreIdentity::HostRam, std::sync::Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() }));
    ledger.read(ledger.sampled(Instant::now()), crate::memory::supply::Reading::device(1 << 40, 1 << 40, crate::domain::fixtures::NO_LAG));
    let changes = scope.changes().clone();
    let entries = ledger.pool_block(crate::memory::ledger::PoolClass::PRIMARY_RECORDS, std::num::NonZeroU64::new(granule).expect("granule"));
    let charges = seismic::Charges::tally(&device);
    let pool = seismic::Pool::open(&entries.charges(&device, seismic::Contract::Shared), seismic::Contract::Shared, granule, granule).unwrap();
    let store = seismic::SlabTensor::in_pool(&charges, &pool, 1, 8, &regions).unwrap();
    let stores = Arc::new(Stores::new(
        vec![(pool, seismic::BlockSize { bytes: granule, held: granule, absent: granule })],
        vec![0],
        vec![(store, 0, vec![64])],
    ));
    changes.change(|_| assert_eq!(stores.claim_to(0, 1).unwrap(), [0]));
    let _claim = ledger.change(|keeping| ledger.backing(&keeping.claims(), crate::memory::ledger::PoolClass::PRIMARY_RECORDS, 4 * granule)).expect("slots fit");
    let records: RecordsAt = Arc::new(|_, at| at);
    let (slots, stop, rises) = (AtomicU64::new(1), AtomicBool::new(false), Mutex::new(()));
    let posted_ready = Mutex::new(Vec::new());
    let grown = grow_by_slots_gated(
        &stores,
        (1, 3),
        &records,
        Joining::Landed { tier_views: false },
        &changes,
        |join| {
            let Join::Landed { ready_at, .. } = join else {
                panic!("expected Join::Landed");
            };
            posted_ready.lock().unwrap().push(ready_at);
        },
        (&slots, &rises, None),
        &stop,
        || Some(()),
        None,
        true,
        || 42,
    );
    assert_eq!(grown.at, 3);
    assert_eq!(stores.device_repoints(0), 0, "host-mapped CPU slab table uses host repoints");
    assert_eq!(
        *posted_ready.lock().unwrap(),
        vec![42, 42],
        "host-repoint fencing must hold newly grown slabs at next_unbegun even when device_repoints == 0"
    );
    changes.change(|_| drop(stores));
}

/// Regression for Issues #606 and #612: both Metal (per-CB `MTLResidencySet`
/// snapshot + non-coherent plain loads) and Vulkan (boundary-parked
/// submission barriers) must fence host-written `Slots::point_many` repoints
/// of newly grown `SlabFill::Unwritten` records at `next_unbegun()`.
#[test]
fn fence_host_repoints_covers_metal_and_vulkan() {
    use super::resize::fence_host_repoints;
    assert!(fence_host_repoints(seismic::BackendName::Metal));
    assert!(fence_host_repoints(seismic::BackendName::Vulkan));
    assert!(!fence_host_repoints(seismic::BackendName::Cuda));
    assert!(!fence_host_repoints(seismic::BackendName::Cpu));
}
