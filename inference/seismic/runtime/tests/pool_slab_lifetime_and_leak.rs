//! Pool growth refusal, pinned-reader retention, immediate retry, and carved
//! `PageBlock` view lifetime zero-leak tests over real `seismic_runtime::pool`
//! and `seismic_runtime::memory`.

use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use seismic_lang::registry::representation;
use seismic_memory::observation::Lag;
use seismic_runtime::api::tensor::TensorInner;
use seismic_runtime::api::{ExecutionError, TensorError};
use seismic_runtime::devices::Devices;
use seismic_runtime::memory::ledger::{
    EntryBehavior, EntryClass, MemoryScope, OwnerTag, PoolDraw, PoolId, Reading,
};
use seismic_runtime::memory::{Change, Charges, Entry, Refused, Store, Wiring};
use seismic_runtime::pool::{
    block_bytes, BlockSizing, NativeAllocations, Pool, PoolCharges, SlabFill, SlabGeometry,
    SlabStore, BLOCK_ALIGNMENT,
};
use seismic_topology::{BackendName, Contract, StoreIdentity};

fn zero_lag() -> Lag {
    Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    }
}

/// Bounded `Entry` wrapper over a shared atomic ceiling that deterministically
/// refuses allocations when `refuse_next` is armed or when `used + bytes > cap`.
struct FaultInjectingEntry {
    store: StoreIdentity,
    used: Arc<AtomicU64>,
    cap: Arc<AtomicU64>,
    refuse_next: Arc<AtomicBool>,
    inner: Arc<dyn Entry>,
}

impl Entry for FaultInjectingEntry {
    fn store(&self) -> &StoreIdentity {
        &self.store
    }

    fn change(&self) -> Change {
        self.inner.change()
    }

    fn on_close(&self, closed: Box<dyn FnOnce() + Send>) {
        self.inner.on_close(closed);
    }

    fn closed(&self) -> bool {
        self.inner.closed()
    }

    fn take(&self, change: &Change, bytes: u64, wiring: Wiring) -> Result<(), Refused> {
        if self.refuse_next.swap(false, Ordering::AcqRel) {
            return Err(Refused {
                required: bytes,
                available: 0,
            });
        }
        loop {
            let cur = self.used.load(Ordering::Acquire);
            let limit = self.cap.load(Ordering::Acquire);
            if cur.saturating_add(bytes) > limit {
                return Err(Refused {
                    required: bytes,
                    available: limit.saturating_sub(cur),
                });
            }
            if self
                .used
                .compare_exchange(cur, cur + bytes, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                break;
            }
        }
        if let Err(err) = self.inner.take(change, bytes, wiring) {
            self.used.fetch_sub(bytes, Ordering::AcqRel);
            return Err(err);
        }
        Ok(())
    }

    fn took(&self, change: &Change, bytes: u64, wiring: Wiring) {
        self.used.fetch_add(bytes, Ordering::AcqRel);
        self.inner.took(change, bytes, wiring);
    }

    fn freed(&self, change: &Change, bytes: u64, wiring: Wiring) {
        let prev = self.used.fetch_sub(bytes, Ordering::AcqRel);
        assert!(prev >= bytes, "FaultInjectingEntry underflow: {prev} < {bytes}");
        self.inner.freed(change, bytes, wiring);
    }
}

#[test]
#[ignore = "opens real device; run via mrig"]
fn pool_growth_refusal_pinned_reader_and_immediate_retry() {
    const GRANULE: u64 = 1 << 20;
    let devices = Devices::discover(&[]).expect("devices discover");
    let scope = MemoryScope::scripted(Instant::now);
    let registry = scope.fixture_registry();
    let host_ledger = registry.ledger(StoreIdentity::HostRam);
    let now = Instant::now();
    let host_cap = 512u64 << 20;
    host_ledger.read(
        host_ledger.sampled(now),
        Reading::device(host_cap, host_cap, zero_lag()),
    );

    let cpu_id = devices
        .topology()
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Cpu)
        .expect("CPU executor present")
        .id();
    let reached = devices.reached_stores(cpu_id);
    let device = devices
        .open_own(cpu_id, Default::default(), scope.stores(reached))
        .expect("open CPU device in isolated MemoryScope");

    let allocations = Pool::native_allocations(&device);
    let allocations = NativeAllocations {
        least: allocations.least.max(2 * GRANULE),
        ..allocations
    };
    let block = block_bytes(BlockSizing {
        granule: GRANULE,
        allocations,
    })
    .unwrap()
    .bytes;
    let per_block = block / GRANULE;
    assert!(per_block >= 2);

    // Shared ceiling between Owner A's pool and Owner B's pool: enough for
    // both absent granules + 2 blocks total (not 3).
    let shared_used = Arc::new(AtomicU64::new(0));
    let shared_cap = Arc::new(AtomicU64::new(2 * GRANULE + 2 * block));
    let refuse_a = Arc::new(AtomicBool::new(false));
    let refuse_b = Arc::new(AtomicBool::new(false));

    let owner_a = registry.mint_owner();
    let owner_b = registry.mint_owner();
    let inner_a = host_ledger.growing_entry(
        OwnerTag::new(owner_a, 1),
        BTreeSet::new(),
        EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(owner_a, 1))),
    );
    let inner_b = host_ledger.growing_entry(
        OwnerTag::new(owner_b, 1),
        BTreeSet::new(),
        EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(owner_b, 1))),
    );

    let entry_a: Arc<dyn Entry> = Arc::new(FaultInjectingEntry {
        store: StoreIdentity::HostRam,
        used: Arc::clone(&shared_used),
        cap: Arc::clone(&shared_cap),
        refuse_next: Arc::clone(&refuse_a),
        inner: inner_a,
    });
    let entry_b: Arc<dyn Entry> = Arc::new(FaultInjectingEntry {
        store: StoreIdentity::HostRam,
        used: Arc::clone(&shared_used),
        cap: Arc::clone(&shared_cap),
        refuse_next: Arc::clone(&refuse_b),
        inner: inner_b,
    });

    let charges_a = Charges::in_store(&device, Contract::DeviceOnly, Arc::clone(&entry_a));
    let charges_b = Charges::in_store(&device, Contract::DeviceOnly, Arc::clone(&entry_b));
    let pool_a = Pool::open(
        &PoolCharges::one(&charges_a),
        Contract::DeviceOnly,
        GRANULE,
        block,
    )
    .expect("open pool A");
    let pool_b = Pool::open(
        &PoolCharges::one(&charges_b),
        Contract::DeviceOnly,
        GRANULE,
        block,
    )
    .expect("open pool B");

    let baseline_a = pool_a.held_bytes();
    let baseline_shared = shared_used.load(Ordering::Acquire);
    assert_eq!(baseline_a, GRANULE, "absent granule charged");
    assert_eq!(baseline_shared, 2 * GRANULE, "both absent granules charged");

    // 1. Deterministic growth refusal on Pool A leaves zero leaked bytes.
    refuse_a.store(true, Ordering::Release);
    let err = pool_a.grow().expect_err("injected refusal must fail pool grow");
    assert!(
        matches!(err, TensorError::Execution(ExecutionError::AllocationCapacity { .. })),
        "expected AllocationCapacity, got {err:?}"
    );
    assert_eq!(pool_a.held_bytes(), baseline_a);
    assert_eq!(pool_a.free_granules(), 0);
    assert_eq!(shared_used.load(Ordering::Acquire), baseline_shared);

    // 2. Owner A grows 2 blocks (filling the shared ceiling), allocates slabs,
    //    and Owner B's concurrent growth is refused by the shared ceiling.
    let f32_repr = representation("f32").expect("f32 representation");
    let capacity = usize::try_from(2 * per_block).expect("slab capacity");
    let geometry = SlabGeometry {
        rows_per_slab: 1,
        logical_rows: 2 * per_block,
        capacity,
        slab_bytes: GRANULE,
        slab_alignment: BLOCK_ALIGNMENT,
        regions: vec![(f32_repr, vec![GRANULE / 4], 0)],
    };
    let table_charges = device.charges(|_| Arc::clone(&entry_a));
    // Give headroom for the small slab address table beside the 2 blocks.
    shared_cap.fetch_add(1 << 20, Ordering::AcqRel);
    let slabs_a = SlabStore::in_pool(&table_charges, &pool_a, geometry, &[])
        .expect("create slabs_a");
    for _ in 0..(2 * per_block) {
        slabs_a.add_slab(SlabFill::Zeroed).expect("add slab");
    }
    assert_eq!(pool_a.held_bytes(), GRANULE + 2 * block);

    // Owner B cannot grow while Owner A holds both blocks under the shared cap.
    let err_b = pool_b
        .grow()
        .expect_err("concurrent owner B must hit shared ceiling");
    assert!(
        matches!(err_b, TensorError::Execution(ExecutionError::AllocationCapacity { .. })),
        "expected AllocationCapacity for owner B, got {err_b:?}"
    );
    assert_eq!(pool_b.held_bytes(), GRANULE);

    // 3. Pin a reader alias (Tensor view) on a slab in block 1 while freeing
    //    all other slabs in block 1: return_freed_sync must NOT reclaim the
    //    pinned block or grant premature credit.
    let pinned_slot = (2 * per_block - 1) as usize;
    let reader_pin = slabs_a
        .slab_region(pinned_slot, 0)
        .expect("lookup reader alias slab")
        .expect("pinned slot must be backed")
        .slice_leading(0, 1)
        .expect("create reader alias view");
    for slot in (per_block as usize)..pinned_slot {
        assert!(slabs_a.free_slab(slot).unwrap());
    }
    assert!(slabs_a.free_slab(pinned_slot).unwrap());
    let held_while_pinned = pool_a.held_bytes();
    let returned_while_pinned = pool_a.return_freed_sync(block).unwrap();
    assert_eq!(
        returned_while_pinned, 0,
        "pinned reader alias must prevent block reclamation"
    );
    assert_eq!(
        pool_a.held_bytes(),
        held_while_pinned,
        "no premature credit while reader alias is alive"
    );

    // 4. Reader alias unpins -> synchronous return physically drops block 1
    //    and returns its exact byte charge so Owner B's immediate retry succeeds.
    drop(reader_pin);
    let returned_after_unpin = pool_a.return_freed_sync(block).unwrap();
    assert_eq!(returned_after_unpin, block);
    assert_eq!(pool_a.held_bytes(), GRANULE + block);

    pool_b
        .grow()
        .expect("Owner B immediate retry must succeed once Owner A unpins and returns block");
    assert_eq!(pool_b.held_bytes(), GRANULE + block);
    assert_eq!(pool_b.return_empty_blocks(), block);
    assert_eq!(pool_b.held_bytes(), GRANULE);

    // 5. Full teardown leaves zero leaked bytes in the shared entry & ledger.
    drop(slabs_a);
    drop(pool_a);
    drop(pool_b);
    drop(table_charges);
    drop(charges_a);
    drop(charges_b);
    assert_eq!(shared_used.load(Ordering::Acquire), 0, "zero leaked pool bytes");
}

/// Unheld `Entry` + carved `PageBlock` must NOT prematurely release the
/// `PageBlock` or ledger bytes while any surviving allocation or sliced view is
/// still alive (even after sibling tensors, `Charges`, and the caller's
/// `Arc<dyn Entry>` drop), and must drop cleanly to `0` final ledger bytes the
/// instant the last surviving view drops.
#[test]
#[ignore = "opens real device; run via mrig"]
fn unheld_entry_carved_page_block_retained_while_view_alive_then_zero_leak() {
    let catalog = Devices::discover(&[]).expect("discover devices");
    let scope = MemoryScope::scripted(Instant::now);
    let registry = scope.fixture_registry();
    let host = registry.ledger(StoreIdentity::HostRam);
    let now = Instant::now();
    host.read(
        host.sampled(now),
        Reading::device(256 << 20, 256 << 20, zero_lag()),
    );
    let cpu_id = catalog
        .topology()
        .executors()
        .iter()
        .find(|e| e.backend() == BackendName::Cpu)
        .expect("CPU executor")
        .id();
    let reached = catalog.reached_stores(cpu_id);
    let device = catalog
        .open_own(cpu_id, Default::default(), scope.stores(reached))
        .expect("open CPU device");

    let owner = registry.mint_owner();
    let tag = OwnerTag::new(owner, 1);
    let pool_id = PoolId::new(owner, 1);
    let (pool_blocks, _pool_absent) =
        host.open_pool_entries(pool_id, tag, NonZeroU64::new(1 << 20).unwrap());
    let _pool_draw_claim = host.insert_committed(
        tag,
        1 << 20,
        &[PoolDraw {
            pool: pool_id,
            bytes: 1 << 20,
        }],
        EntryBehavior::for_class(EntryClass::Committed(tag)),
    );
    let cases: [(&str, Arc<dyn Entry>); 3] = [
        (
            "growing_entry",
            host.growing_entry(
                tag,
                BTreeSet::new(),
                EntryBehavior::for_class(EntryClass::Committed(tag)),
            ),
        ),
        ("Store::own", host.own()),
        ("open_pool_entries::blocks", pool_blocks),
    ];

    let f32_repr = representation("f32").expect("f32 representation");
    let pattern: Vec<u8> = [1.25f32, 2.5, 3.75, 5.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();

    for (label, entry) in cases {
        let charges = device.charges(|_| Arc::clone(&entry));
        // Both small allocations (<= CARVED_LIMIT) share one CPU Carver PageBlock.
        let sibling = TensorInner::zeros(&charges, f32_repr, &[64]).expect("carved sibling");
        let live = TensorInner::zeros(&charges, f32_repr, &[64]).expect("carved live");
        let carved_bytes = host.allocated();
        assert!(carved_bytes > 0, "{label} must charge its carved PageBlock");

        live.slice_leading(0, 4)
            .expect("write slice")
            .write_from_host(&pattern)
            .expect("write pattern");
        let surviving_view = live.slice_leading(0, 4).expect("surviving view");

        // Dropping sibling tensor, parent tensor handle, Charges, and caller's
        // Arc<dyn Entry> must NOT prematurely unmap or credit the carved block
        // while `surviving_view` is still alive.
        drop(sibling);
        assert_eq!(
            host.allocated(),
            carved_bytes,
            "{label} must retain carved PageBlock after sibling drops"
        );
        drop(live);
        drop(charges);
        drop(entry);
        assert_eq!(
            host.allocated(),
            carved_bytes,
            "{label} must NOT prematurely release carved PageBlock while surviving view is alive"
        );
        assert_eq!(
            surviving_view.read_to_host().expect("read surviving view"),
            pattern,
            "{label} surviving view must remain valid and readable"
        );

        // The instant the last surviving view drops, the carved PageBlock and
        // ledger bytes must return cleanly to 0.
        drop(surviving_view);
        assert_eq!(
            host.allocated(),
            0,
            "{label} must return all carved PageBlock bytes when last surviving view drops"
        );
    }

    drop(device);
    assert_eq!(host.allocated(), 0, "device teardown leaves 0 HostRam bytes");
}
