//! Integration witness tests for `seismic-memory::ledger` (Lane 2).
//!
//! Zero ML concepts: every test exercises the generic `Ledgers`,
//! `UnreadLedgers`, `StoreGroupLedgers`, `StoreSnapshot`, `StoreEstimate`,
//! `AdmitIntent`, `GroupedClaim`, `Charges`, `ReliefTransaction`, `WakeToken`,
//! `PoolReclaimer`, `LocalReclaimer`, `PressureWatch`, `Grant`, and stable
//! physical `ConstraintId` APIs.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use seismic_memory::entry::{Refused, Store as MemoryStore, Wiring};
use seismic_memory::ledger::{
    preview, AdmitBudget, AdmitIntent, AdmitOutcome, CacheReclaimer, EntryBehavior, EntryClass,
    Footprints, GrantMode, Ledgers, LocalReclaimer, OwnerTag, PoolDraw, PoolId, PoolReclaimer,
    PressureEventsHandle, PressureSource, PreviewOutcome, Reading, Reclaim, ReclaimClass,
    ReclaimError, ReclaimOutcome, ReclaimablePool, ReliefBoundary, ReliefOffer, ReliefTransaction,
    Sampled, SourcesAlreadyRegistered, StoreRequirement, UnreadLedgers, Value,
};
use seismic_memory::observation::{
    ColdPages, Counted, DeviceGrantSample, HostSample, Lag, PressureWake, ProcessFootprint,
    ProcessId, Supply,
};
use seismic_topology::{
    build, Availability, CacheSize, ConstraintId, Contract, CpuReport, ExecutorKind,
    ExecutorSelector, HostNode, HostReads, KindMemory, KindReport, PhysicalIdentity, Processors,
    Reach, Reported, ReportedBy, Reports, Revision, StoreIdentity, SystemIdentity, VulkanHeap,
    VulkanMemory, VulkanReport,
};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

fn host_sample(at: Instant, total: u64, free: i64, lag: Lag) -> HostSample {
    HostSample {
        at,
        page_bytes: 4096,
        total,
        supply: Supply {
            free_beyond_target: free,
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 0,
        counted: Counted {
            at,
            lag: Duration::ZERO,
        },
        cold: ColdPages::default(),
        evicted_anon: 0,
        own_reclaimed: None,
        wired: None,
        harm: None,
        pressure: None,
        lag,
        user_reserve: 0,
        user_cap: None,
    }
}

fn settled_at(changes: &Arc<seismic_memory::ledger::Changes>, at: Instant) -> Sampled {
    Sampled::settled(changes, &|| at, || (), &|| ()).0
}

fn device_store(tag: u8) -> StoreIdentity {
    StoreIdentity::DeviceMemory(PhysicalIdentity::Uuid([tag; 16]))
}

/// Witness 1: Two owners both at rank 0 sharing `HostRam` with one pending
/// retirement; drop the first owner's `Ledger` handle and reopen before the
/// fence completes.
#[test]
fn two_rank0_owners_share_host_ram_across_drop_reopen_before_fence_with_no_phantom_headroom() {
    let scope = Ledgers::new();
    let _owner_thread = scope.changes().own();
    let t0 = Instant::now();
    let lag = Lag {
        release: Duration::from_secs(2),
        growth: Duration::ZERO,
    };

    let owner_a = scope.mint_owner();
    let owner_b = scope.mint_owner();
    let pool_a = PoolId::new(owner_a, 0);
    let pool_b = PoolId::new(owner_b, 0);
    assert_ne!(pool_a, pool_b, "minted owners never collide on local pool 0");
    let block = NonZeroU64::new(64 * MIB).unwrap();

    let ledger_a = scope.ledger(StoreIdentity::HostRam);
    let at0 = settled_at(scope.changes(), t0);
    ledger_a.read(
        at0,
        Reading::host(&host_sample(t0, GIB, (512 * MIB) as i64, lag)),
    );

    let ledger_b = scope.ledger(StoreIdentity::HostRam);
    assert_eq!(ledger_b.readings(), 1);
    assert_eq!(ledger_b.estimate().budget(), 512 * MIB);

    let (pool_a_blocks, _pool_a_absent) =
        ledger_a.open_pool_entries(pool_a, OwnerTag::new(owner_a, 1), block);
    let (pool_b_blocks, _pool_b_absent) =
        ledger_b.open_pool_entries(pool_b, OwnerTag::new(owner_b, 1), block);

    // Allocate 128 MiB in pool A and 64 MiB in pool B (unclaimed pool growth).
    ledger_a.change(|_| {
        let ch = pool_a_blocks.change();
        pool_a_blocks
            .take_unclaimed(&ch, 128 * MIB, Wiring::Pageable)
            .expect("pool A allocation fits");
    });
    ledger_b.change(|_| {
        let ch = pool_b_blocks.change();
        pool_b_blocks
            .take_unclaimed(&ch, 64 * MIB, Wiring::Pageable)
            .expect("pool B allocation fits");
    });

    assert_eq!(ledger_a.spare_of(pool_a), 128 * MIB);
    assert_eq!(ledger_b.spare_of(pool_b), 64 * MIB);
    assert_eq!(ledger_a.allocated(), 192 * MIB);

    // Drop Owner A's Ledger while its fenced pool blocks are still live, then reopen.
    drop(ledger_a);
    let ledger_a_reopened = scope.ledger(StoreIdentity::HostRam);
    assert_eq!(ledger_a_reopened.readings(), 1);
    assert_eq!(ledger_a_reopened.allocated(), 192 * MIB);
    assert_eq!(ledger_a_reopened.spare_of(pool_a), 128 * MIB);
    assert_eq!(ledger_a_reopened.spare_of(pool_b), 64 * MIB);

    // Fence completes and frees Owner A's 128 MiB; delayed OS sample within lag.release
    // still shows 320 MiB free -> journal prevents phantom headroom!
    ledger_a_reopened.change(|_| {
        let ch = pool_a_blocks.change();
        pool_a_blocks.freed(&ch, 128 * MIB, Wiring::Pageable);
    });
    assert_eq!(ledger_a_reopened.allocated(), 64 * MIB);

    let t1 = t0 + Duration::from_millis(200);
    let at1 = settled_at(scope.changes(), t1);
    let est1 = ledger_a_reopened.read(
        at1,
        Reading::host(&host_sample(t1, GIB, (320 * MIB) as i64, lag)),
    );
    assert_eq!(
        est1.budget(),
        512 * MIB,
        "no phantom headroom from delayed OS sample"
    );
    assert_eq!(est1.others(), 512 * MIB);
    assert_eq!(est1.allocated(), 64 * MIB);
    assert!(est1.pending(), "release is still within lag.release");

    ledger_b.change(|_| {
        let ch = pool_b_blocks.change();
        pool_b_blocks.freed(&ch, 64 * MIB, Wiring::Pageable);
    });
}

/// Witness 2: Grouped all-or-none rollback across two stores and a process-level
/// shared `ProcessCommit` constraint when the second store or constraint is short.
#[test]
fn grouped_all_or_none_rollback_across_two_stores_and_shared_constraint() {
    let scope = Ledgers::new();
    let _owner = scope.changes().own();
    let now = Instant::now();
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };
    let dev = device_store(0xAA);
    let host = StoreIdentity::HostRam;
    let constraint = ConstraintId::ProcessCommit;

    // Set the shared constraint limit ONCE on the owning Ledgers authority.
    scope.set_constraint_limit(constraint.clone(), Some(300 * MIB));

    let unread = UnreadLedgers::open(&scope, [dev.clone(), host.clone()]);
    let at = settled_at(unread.changes(), now);
    let group = unread.read([
        (dev.clone(), at, Reading::device(GIB, 256 * MIB, lag)),
        (
            host.clone(),
            at,
            Reading::host(&host_sample(now, GIB, (200 * MIB) as i64, lag)),
        ),
    ]);

    let owner = scope.mint_owner();
    let tag_dev = OwnerTag::new(owner, 1);
    let tag_host = OwnerTag::new(owner, 2);

    // Case A: First store fits 128 MiB, second store asks 256 MiB (> 200 MiB).
    let intent_store_short = AdmitIntent::new(
        owner,
        vec![
            StoreRequirement::committed(dev.clone(), tag_dev, 128 * MIB),
            StoreRequirement::committed(host.clone(), tag_host, 256 * MIB),
        ],
    );
    assert!(matches!(
        group.preview(&intent_store_short),
        PreviewOutcome::Short(ref s) if s.store == host && s.over == 56 * MIB
    ));
    let outcome = group
        .changes()
        .change(|keeping| group.admit(&keeping.claims(), intent_store_short));
    assert!(matches!(
        outcome,
        AdmitOutcome::Short(ref s) if s.store == host && s.over == 56 * MIB
    ));
    assert_eq!(group.ledger(&dev).unwrap().estimate().committed(), 0);
    assert_eq!(group.ledger(&host).unwrap().estimate().committed(), 0);

    // Case B: Each store fits (180 <= 256, 180 <= 200), but combined 360 MiB > 300 MiB ProcessCommit!
    let intent_constraint_short = AdmitIntent::new(
        owner,
        vec![
            StoreRequirement::committed(dev.clone(), tag_dev, 180 * MIB)
                .with_constraints([constraint.clone()]),
            StoreRequirement::committed(host.clone(), tag_host, 180 * MIB)
                .with_constraints([constraint.clone()]),
        ],
    );
    assert!(matches!(
        group.preview(&intent_constraint_short),
        PreviewOutcome::Short(ref s) if s.constraint == Some(constraint.clone()) && s.over == 60 * MIB
    ));
    let outcome = group
        .changes()
        .change(|keeping| group.admit(&keeping.claims(), intent_constraint_short));
    assert!(matches!(
        outcome,
        AdmitOutcome::Short(ref s) if s.constraint == Some(constraint.clone()) && s.over == 60 * MIB
    ));
    assert_eq!(group.ledger(&dev).unwrap().estimate().committed(), 0);
    assert_eq!(group.ledger(&host).unwrap().estimate().committed(), 0);

    // Case C: 150 + 150 == 300 MiB fits both stores and ProcessCommit.
    let intent_fits = AdmitIntent::new(
        owner,
        vec![
            StoreRequirement::committed(dev.clone(), tag_dev, 150 * MIB)
                .with_constraints([constraint.clone()]),
            StoreRequirement::committed(host.clone(), tag_host, 150 * MIB)
                .with_constraints([constraint.clone()]),
        ],
    );
    let grouped = match group
        .changes()
        .change(|keeping| group.admit(&keeping.claims(), intent_fits))
    {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("expected grouped admission to succeed"),
    };
    assert_eq!(grouped.total_bytes(), 300 * MIB);
    drop(grouped);
    assert_eq!(group.ledger(&dev).unwrap().estimate().committed(), 0);
    assert_eq!(group.ledger(&host).unwrap().estimate().committed(), 0);
}

/// Witness 3: Pooled guarantee lending + strict cross-owner isolation (neither
/// guarantee lending nor pool/cache relief crosses owners without explicit
/// `ReliefOffer`).
#[test]
fn pooled_guarantee_lending_and_strict_cross_owner_isolation() {
    let scope = Ledgers::new();
    let _owner = scope.changes().own();
    let now = Instant::now();
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };

    let ledger = scope.ledger(StoreIdentity::HostRam);
    let at = settled_at(scope.changes(), now);
    ledger.read(
        at,
        Reading::host(&host_sample(now, GIB, (256 * MIB) as i64, lag)),
    );

    let owner_a = scope.mint_owner();
    let owner_b = scope.mint_owner();
    let pool_a = PoolId::new(owner_a, 0);
    let pool_b = PoolId::new(owner_b, 0);
    let block = NonZeroU64::new(64 * MIB).unwrap();
    let (pool_a_blocks, _absent_a) =
        ledger.open_pool_entries(pool_a, OwnerTag::new(owner_a, 99), block);
    let (_pool_b_blocks, _absent_b) =
        ledger.open_pool_entries(pool_b, OwnerTag::new(owner_b, 99), block);

    // Physically back 192 MiB in pool A.
    ledger.change(|_| {
        let ch = pool_a_blocks.change();
        pool_a_blocks
            .take_unclaimed(&ch, 192 * MIB, Wiring::Pageable)
            .expect("pool blocks allocated");
    });

    // Owner A admits a 64 MiB logical guarantee drawing from pool A (leaving 128 MiB spare in pool A).
    let mut g_behavior = EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(owner_a, 1)));
    g_behavior.pins_pool_blocks = false;
    let guarantee_req = StoreRequirement {
        store: StoreIdentity::HostRam,
        tag: OwnerTag::new(owner_a, 1),
        bytes: 64 * MIB,
        pool_draws: vec![PoolDraw::new(pool_a, 64 * MIB)],
        constraints: BTreeSet::new(),
        behavior: g_behavior,
        budget: AdmitBudget::Store,
        within_boundary: false,
        allow_guarantee: true,
        exact_alloc: None,
        lend_from: Vec::new(),
    };
    let guarantee_group = match ledger.change(|keeping| {
        ledger.admit(
            &keeping.claims(),
            AdmitIntent::new(owner_a, vec![guarantee_req]),
        )
    }) {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("guarantee admission should succeed"),
    };
    let guarantee = &guarantee_group.claims()[0];
    assert_eq!(guarantee.bytes(), 64 * MIB);
    assert_eq!(ledger.spare_of(pool_a), 128 * MIB);

    // Owner A lends 40 MiB to a child, returns 16 MiB early, then drops child.
    let mut child = ledger
        .change(|keeping| {
            guarantee.lend_from(
                &keeping.claims(),
                OwnerTag::new(owner_a, 2),
                pool_a,
                40 * MIB,
                EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(owner_a, 2))),
            )
        })
        .expect("lend from own guarantee succeeds");
    assert_eq!(child.return_lent(pool_a, 16 * MIB), 16 * MIB);
    assert_eq!(guarantee.bytes(), 40 * MIB);
    assert_eq!(child.bytes(), 24 * MIB);
    drop(child);
    assert_eq!(guarantee.bytes(), 64 * MIB);

    // Owner B cannot relieve Owner A's 128 MiB spare in pool 0 without a ReliefOffer!
    // Budget is 256 MiB, held_now is 192 MiB -> only 64 MiB free. Owner B asks 128 MiB -> SHORT.
    let b_no_offer = AdmitIntent::new(
        owner_b,
        vec![StoreRequirement::committed(
            StoreIdentity::HostRam,
            OwnerTag::new(owner_b, 1),
            128 * MIB,
        )],
    );
    assert!(matches!(
        ledger.change(|keeping| ledger.admit(&keeping.claims(), b_no_offer)),
        AdmitOutcome::Short(_)
    ));
    assert_eq!(
        ledger.spare_of(pool_a),
        128 * MIB,
        "Owner A's pool 0 spare must be untouched without ReliefOffer"
    );

    // Owner B cannot borrow from Owner A's guarantee without a ReliefOffer.
    let mut cross_req = StoreRequirement::committed(
        StoreIdentity::HostRam,
        OwnerTag::new(owner_b, 2),
        32 * MIB,
    );
    cross_req.pool_draws = vec![PoolDraw::new(pool_a, 32 * MIB)];
    cross_req.lend_from = vec![(guarantee.guarantee_id(), pool_a, 32 * MIB)];
    assert!(matches!(
        ledger.change(|keeping| {
            ledger.admit(
                &keeping.claims(),
                AdmitIntent::new(owner_b, vec![cross_req.clone()]),
            )
        }),
        AdmitOutcome::Short(_)
    ));

    // With explicit ReliefOffer from Owner A, Owner B succeeds and dropping returns coverage.
    let mut cross_with_offer = AdmitIntent::new(owner_b, vec![cross_req]);
    cross_with_offer
        .offers
        .push(ReliefOffer::guarantees(owner_a, [guarantee.guarantee_id()]));
    let b_group = match ledger
        .change(|keeping| ledger.admit(&keeping.claims(), cross_with_offer))
    {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("authorized cross-owner lending with ReliefOffer should succeed"),
    };
    assert_eq!(guarantee.bytes(), 32 * MIB);
    drop(b_group);
    assert_eq!(guarantee.bytes(), 64 * MIB);
    drop(guarantee_group);
    ledger.change(|_| {
        let ch = pool_a_blocks.change();
        pool_a_blocks.freed(&ch, 192 * MIB, Wiring::Pageable);
    });
}

/// Witness 4: `Pending` reclaim wakeup on retirement + warm reuse through
/// eviction + no spin on lying reclaimer.
#[test]
fn pending_reclaim_wakeup_warm_reuse_and_no_spin_on_lying_reclaimer() {
    let scope = Ledgers::new();
    let _owner = scope.changes().own();
    let now = Instant::now();
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };

    let ledger = scope.ledger(StoreIdentity::HostRam);
    let at = settled_at(scope.changes(), now);
    ledger.read(
        at,
        Reading::host(&host_sample(now, GIB, (256 * MIB) as i64, lag)),
    );

    let owner = scope.mint_owner();
    let class_a = ReclaimClass(1);
    let class_b = ReclaimClass(2);

    // 4a. Lying reclaimer claims it freed 512 MiB without freeing any real bytes.
    struct LyingReclaimer(AtomicUsize);
    impl CacheReclaimer for LyingReclaimer {
        fn reclaim(
            &self,
            _need: u64,
            _boundary: ReliefBoundary,
        ) -> Result<ReclaimOutcome, ReclaimError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(ReclaimOutcome::Reclaimed(512 * MIB))
        }
    }
    let liar = Arc::new(LyingReclaimer(AtomicUsize::new(0)));
    let lying_cache = ledger
        .cache(
            OwnerTag::new(owner, 1),
            class_a,
            200 * MIB,
            &[],
            Value::NONE,
            Reclaim::Backed(Arc::downgrade(&liar) as _),
        )
        .expect("cache fits");
    ledger.change(|_| {
        let e = lying_cache.entry();
        let ch = e.change();
        e.take(&ch, 200 * MIB, Wiring::Pageable).expect("allocated");
    });

    let outcome = ledger.change(|keeping| {
        ledger.admit(
            &keeping.claims(),
            AdmitIntent::new(
                owner,
                vec![StoreRequirement::committed(
                    StoreIdentity::HostRam,
                    OwnerTag::new(owner, 2),
                    128 * MIB,
                )],
            ),
        )
    });
    assert!(matches!(outcome, AdmitOutcome::Short(_)));
    assert_eq!(liar.0.load(Ordering::SeqCst), 1, "must not spin");
    ledger.change(|_| {
        let e = lying_cache.entry();
        let ch = e.change();
        e.freed(&ch, 200 * MIB, Wiring::Pageable);
    });
    drop(lying_cache);

    // 4b. Warm reuse through eviction via `Cached::keep(&keeping, ...)`.
    let warm = ledger
        .cache(
            OwnerTag::new(owner, 3),
            class_b,
            128 * MIB,
            &[],
            Value::per_byte(10.0, NonZeroU64::new(128 * MIB).unwrap()),
            Reclaim::Unbacked,
        )
        .expect("warm cache fits");
    let reused = ledger.change(|keeping| {
        let kept = warm.keep(
            &keeping,
            EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(owner, 3))),
        );
        let _claiming = keeping.claims();
        kept
    });
    assert_eq!(reused.bytes(), 128 * MIB);
    drop(reused);

    // 4c. Pending reclaim wakeup on background retirement.
    struct PendingReclaimer(AtomicUsize);
    impl CacheReclaimer for PendingReclaimer {
        fn reclaim(
            &self,
            _need: u64,
            boundary: ReliefBoundary,
        ) -> Result<ReclaimOutcome, ReclaimError> {
            assert_eq!(boundary, ReliefBoundary::Idle);
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(ReclaimOutcome::Pending)
        }
    }
    let pending_rec = Arc::new(PendingReclaimer(AtomicUsize::new(0)));
    let fenced_cache = ledger
        .cache(
            OwnerTag::new(owner, 4),
            class_a,
            200 * MIB,
            &[],
            Value::NONE,
            Reclaim::Backed(Arc::downgrade(&pending_rec) as _),
        )
        .expect("fenced cache fits");
    ledger.change(|_| {
        let e = fenced_cache.entry();
        let ch = e.change();
        e.take(&ch, 200 * MIB, Wiring::Pageable).expect("allocated");
    });

    let intent = AdmitIntent::new(
        owner,
        vec![StoreRequirement::committed(
            StoreIdentity::HostRam,
            OwnerTag::new(owner, 5),
            128 * MIB,
        )],
    );
    let wake_token = match ledger.change(|keeping| ledger.admit(&keeping.claims(), intent.clone())) {
        AdmitOutcome::Pending(token) => token,
        _ => panic!("expected AdmitOutcome::Pending(WakeToken)"),
    };
    assert!(!wake_token.is_ready());

    let bg_changes = scope.changes().clone();
    let handle = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(25));
        bg_changes.back(|_| {
            let e = fenced_cache.entry();
            let ch = e.change();
            e.freed(&ch, 200 * MIB, Wiring::Pageable);
            drop(fenced_cache);
        });
    });

    assert!(wake_token.wait(Duration::from_secs(2)));
    handle.join().unwrap();

    let admitted = match ledger.change(|keeping| ledger.admit(&keeping.claims(), intent)) {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("expected admission to succeed after retirement wakeup"),
    };
    assert_eq!(admitted.total_bytes(), 128 * MIB);
}

/// Witness 5: Non-ML Seismic consumer exercising `Ledgers` + `AdmitIntent` +
/// `Charges` + bounded `entry_take` (no silent auto-resize past admitted layout).
#[test]
fn non_ml_consumer_and_bounded_entry_take_refuses_excess() {
    let scope = Ledgers::new();
    let _owner = scope.changes().own();
    let now = Instant::now();
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };
    let gpu = device_store(0x55);
    let host = StoreIdentity::HostRam;

    let unread = UnreadLedgers::open(&scope, [gpu.clone(), host.clone()]);
    let at = settled_at(unread.changes(), now);
    let group = unread.read([
        (gpu.clone(), at, Reading::device(4 * GIB, 2 * GIB, lag)),
        (
            host.clone(),
            at,
            Reading::host(&host_sample(now, 8 * GIB, (4 * GIB) as i64, lag)),
        ),
    ]);

    let consumer = scope.mint_owner();
    let tag_staging = OwnerTag::new(consumer, 1);
    let tag_mesh = OwnerTag::new(consumer, 2);

    let intent = AdmitIntent::new(
        consumer,
        vec![
            StoreRequirement::committed(host.clone(), tag_staging, 32 * MIB),
            StoreRequirement::committed(gpu.clone(), tag_mesh, 128 * MIB),
        ],
    );
    assert!(matches!(group.preview(&intent), PreviewOutcome::Fits { .. }));

    let grouped = match group
        .changes()
        .change(|keeping| group.admit(&keeping.claims(), intent))
    {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("non-ML consumer admission should succeed"),
    };
    let charges = grouped.charges();
    assert_eq!(charges.len(), 2);

    // Bounded capability: allocating 32 MiB succeeds, attempting 1 more byte MUST be refused!
    group.changes().change(|_| {
        let host_entry = charges.require(&host);
        let ch = host_entry.change();
        host_entry
            .take(&ch, 32 * MIB, Wiring::Pageable)
            .expect("within admitted 32 MiB");
        assert_eq!(
            host_entry.take(&ch, 1, Wiring::Pageable),
            Err(Refused {
                required: 1,
                available: 0,
            }),
            "bounded entry_take must refuse excess rather than silently auto-resizing"
        );

        let gpu_entry = charges.require(&gpu);
        let ch = gpu_entry.change();
        gpu_entry
            .take(&ch, 128 * MIB, Wiring::Pageable)
            .expect("gpu mesh allocated");
    });

    let host_report = group.ledger(&host).unwrap().owner_report(consumer);
    assert_eq!(host_report.committed, 32 * MIB);
    assert_eq!(host_report.allocated, 32 * MIB);
    assert_eq!(host_report.by_tag[&tag_staging].allocated, 32 * MIB);

    group.changes().change(|_| {
        for (sid, bytes) in [(&host, 32 * MIB), (&gpu, 128 * MIB)] {
            let entry = charges.require(sid);
            let ch = entry.change();
            entry.freed(&ch, bytes, Wiring::Pageable);
        }
    });
    drop(charges);
    drop(grouped);
    assert_eq!(group.ledger(&host).unwrap().owner_report(consumer).held(), 0);
}

/// Witness 6 (Astra mmnfqm #1): Same adapter rediscovered across two topology
/// revisions with different revision-local `ExecutorId`/`PhysicalDeviceId` maps
/// to the exact same `ConstraintId`, and unknown revision lookups return `None`
/// (never silently unconstrained).
#[test]
fn rediscovered_adapter_across_topology_revisions_maps_to_same_constraint_id() {
    let gpu_uuid = [0x42; 16];
    let decoy_uuid = [0x11; 16];

    let make_vulkan_gpu = |uuid: [u8; 16], name: &str| VulkanReport {
        uuid,
        kind: ExecutorKind::DiscreteGpu,
        memory_is_host: Some(false),
        name: name.into(),
        floor: Ok(()),
        driver: "test-vulkan".into(),
        max_allocation: 4 * GIB,
        least_object: Ok(4096),
        host_node: HostNode::Any,
        memory: VulkanMemory {
            luid: None,
            heaps: vec![
                VulkanHeap {
                    bytes: 8 * GIB,
                    device_local: true,
                },
                VulkanHeap {
                    bytes: 4 * GIB,
                    device_local: false,
                },
            ],
            drm: None,
        },
        kinds: vec![
            KindReport {
                id: 0,
                name: "vram".into(),
                reach: Reach::Device,
                memory: KindMemory::Heap {
                    index: 0,
                    device_local: true,
                    bytes: 8 * GIB,
                },
            },
            KindReport {
                id: 1,
                name: "host-aperture".into(),
                reach: Reach::Mapped {
                    reads: HostReads::Cached,
                },
                memory: KindMemory::Heap {
                    index: 1,
                    device_local: false,
                    bytes: 4 * GIB,
                },
            },
        ],
        properties: None,
        has_side_queue: false,
    };

    let base_reports = |gpus: Vec<VulkanReport>| Reports {
        host: Reported::new(32 * GIB, ReportedBy::LinuxMemTotal),
        cpu_model: "Test CPU".into(),
        os_build: "test-os".into(),
        page: 4096,
        processors: Processors::flat(
            [0usize].into_iter().collect(),
            std::num::NonZeroUsize::new(1).unwrap(),
        ),
        system: SystemIdentity::default(),
        cpu: CpuReport {
            name: "Test CPU".into(),
            identity: "test-cpu".into(),
            cache: CacheSize {
                bytes: 0,
                is_last_level: false,
            },
            availability: Availability::Available,
            max_allocation: 32 * GIB,
            kind: KindReport {
                id: 0,
                name: "host".into(),
                reach: Reach::Mapped {
                    reads: HostReads::Cached,
                },
                memory: KindMemory::HostRam,
            },
            properties: None,
        },
        cuda: Vec::new(),
        metal: Vec::new(),
        vulkan: gpus,
        adapters: Vec::new(),
        volumes: Vec::new(),
        diagnostics: Vec::new(),
    };

    // Revision 1: only `gpu_uuid`.
    let topo1 = build(
        Revision::next(),
        &base_reports(vec![make_vulkan_gpu(gpu_uuid, "GPU-A")]),
    );
    // Revision 2: `decoy_uuid` appears before `gpu_uuid`, shifting revision-local IDs!
    let topo2 = build(
        Revision::next(),
        &base_reports(vec![
            make_vulkan_gpu(decoy_uuid, "GPU-Decoy"),
            make_vulkan_gpu(gpu_uuid, "GPU-A"),
        ]),
    );

    let exec1 = topo1
        .resolve(ExecutorSelector::Vulkan { uuid: gpu_uuid })
        .expect("GPU-A present in rev 1");
    let exec2 = topo2
        .resolve(ExecutorSelector::Vulkan { uuid: gpu_uuid })
        .expect("GPU-A present in rev 2");
    assert_ne!(
        exec1.id(),
        exec2.id(),
        "revision-local ExecutorId shifted across rediscovery"
    );
    assert_ne!(
        exec1.physical(),
        exec2.physical(),
        "revision-local PhysicalDeviceId shifted across rediscovery"
    );

    let c1 = topo1
        .executor_constraints(exec1.id(), Contract::Shared)
        .expect("valid executor in rev 1");
    let c2 = topo2
        .executor_constraints(exec2.id(), Contract::Shared)
        .expect("valid executor in rev 2");
    assert_eq!(
        c1, c2,
        "rediscovered adapter across revisions must map to identical ConstraintIds"
    );
    assert!(c1.contains(&ConstraintId::DiscreteHostAperture(
        PhysicalIdentity::Uuid(gpu_uuid)
    )));

    // Unknown revision lookup MUST return None (never silently unconstrained!).
    let shifted_only_in_rev2 = exec2.id();
    assert_eq!(
        topo1.executor_constraints(shifted_only_in_rev2, Contract::Shared),
        None
    );
    let rev2_path = exec2.paths(Contract::Shared)[0];
    assert_eq!(topo1.path_constraints(rev2_path), None);
}

/// Witness 7 (Astra mmnfqm #2): Ordinary CPU RAM (6 GiB) alongside GPU
/// aperture-only demand (4 GiB aperture on `HostRam`) does NOT charge ordinary
/// CPU RAM against the GPU aperture constraint.
#[test]
fn ordinary_cpu_ram_does_not_charge_against_gpu_host_aperture() {
    let scope = Ledgers::new();
    let _owner = scope.changes().own();
    let now = Instant::now();
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };
    let gpu_id = PhysicalIdentity::Uuid([0x77; 16]);
    let aperture = ConstraintId::DiscreteHostAperture(gpu_id);
    scope.set_constraint_limit(aperture.clone(), Some(4 * GIB));

    let host = scope.ledger(StoreIdentity::HostRam);
    let at = settled_at(scope.changes(), now);
    host.read(
        at,
        Reading::host(&host_sample(now, 32 * GIB, (16 * GIB) as i64, lag)),
    );

    let cpu_owner = scope.mint_owner();
    let gpu_owner = scope.mint_owner();

    // Admit 6 GiB of ordinary CPU RAM on HostRam (carries HostRam only, NOT aperture).
    let cpu_claim = match host.change(|keeping| {
        host.admit(
            &keeping.claims(),
            AdmitIntent::new(
                cpu_owner,
                vec![StoreRequirement::committed(
                    StoreIdentity::HostRam,
                    OwnerTag::new(cpu_owner, 1),
                    6 * GIB,
                )],
            ),
        )
    }) {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("6 GiB ordinary CPU RAM should fit in 16 GiB HostRam"),
    };

    // Admit 4 GiB GPU aperture allocation on HostRam -> MUST SUCCEED because
    // the 6 GiB CPU RAM is NOT charged against the 4 GiB GPU aperture!
    let gpu_claim = match host.change(|keeping| {
        host.admit(
            &keeping.claims(),
            AdmitIntent::new(
                gpu_owner,
                vec![StoreRequirement::committed(
                    StoreIdentity::HostRam,
                    OwnerTag::new(gpu_owner, 1),
                    4 * GIB,
                )
                .with_constraints([aperture.clone()])],
            ),
        )
    }) {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("4 GiB GPU aperture must succeed beside 6 GiB ordinary CPU RAM"),
    };

    // An extra 1 MiB on the GPU aperture MUST fail against the 4 GiB aperture limit.
    let extra = host.change(|keeping| {
        host.admit(
            &keeping.claims(),
            AdmitIntent::new(
                gpu_owner,
                vec![StoreRequirement::committed(
                    StoreIdentity::HostRam,
                    OwnerTag::new(gpu_owner, 2),
                    MIB,
                )
                .with_constraints([aperture.clone()])],
            ),
        )
    });
    assert!(matches!(
        extra,
        AdmitOutcome::Short(ref s) if s.constraint == Some(aperture) && s.over == MIB
    ));

    drop(gpu_claim);
    drop(cpu_claim);
}

/// Witness 8 (Astra mmnfqm #3): Two independent `StoreGroupLedgers` views over
/// disjoint GPU device stores share ONE process-level `ProcessCommit` cap
/// coherently, including live cap snapback and rollback.
#[test]
fn two_independent_store_group_views_coherently_enforce_shared_process_commit() {
    let scope = Ledgers::new();
    let _owner = scope.changes().own();
    let now = Instant::now();
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };
    let gpu0 = device_store(0x10);
    let gpu1 = device_store(0x20);
    let commit = ConstraintId::ProcessCommit;
    scope.set_constraint_limit(commit.clone(), Some(512 * MIB));

    let at = settled_at(scope.changes(), now);
    let group0 = UnreadLedgers::open(&scope, [gpu0.clone()])
        .read([(gpu0.clone(), at, Reading::device(GIB, GIB, lag))]);
    let group1 = UnreadLedgers::open(&scope, [gpu1.clone()])
        .read([(gpu1.clone(), at, Reading::device(GIB, GIB, lag))]);

    let owner0 = scope.mint_owner();
    let owner1 = scope.mint_owner();

    // Group 0 admits 300 MiB under ProcessCommit.
    let c0 = match group0.changes().change(|keeping| {
        group0.admit(
            &keeping.claims(),
            AdmitIntent::new(
                owner0,
                vec![StoreRequirement::committed(
                    gpu0.clone(),
                    OwnerTag::new(owner0, 1),
                    300 * MIB,
                )
                .with_constraints([commit.clone()])],
            ),
        )
    }) {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("group 0 300 MiB fits 512 MiB ProcessCommit"),
    };

    // Group 1 (independent view, disjoint store gpu1!) asks 300 MiB under ProcessCommit ->
    // combined 600 MiB > 512 MiB -> MUST fail with over = 88 MiB!
    let r1 = group1.changes().change(|keeping| {
        group1.admit(
            &keeping.claims(),
            AdmitIntent::new(
                owner1,
                vec![StoreRequirement::committed(
                    gpu1.clone(),
                    OwnerTag::new(owner1, 1),
                    300 * MIB,
                )
                .with_constraints([commit.clone()])],
            ),
        )
    });
    assert!(matches!(
        r1,
        AdmitOutcome::Short(ref s) if s.constraint == Some(commit.clone()) && s.over == 88 * MIB
    ));
    assert_eq!(group1.ledger(&gpu1).unwrap().estimate().committed(), 0);

    // Live snapback: tighten ProcessCommit on `scope` to 350 MiB -> Group 1 immediately sees
    // only 50 MiB remaining without any stale local copy!
    scope.set_constraint_limit(commit.clone(), Some(350 * MIB));
    let r2 = group1.changes().change(|keeping| {
        group1.admit(
            &keeping.claims(),
            AdmitIntent::new(
                owner1,
                vec![StoreRequirement::committed(
                    gpu1.clone(),
                    OwnerTag::new(owner1, 2),
                    60 * MIB,
                )
                .with_constraints([commit.clone()])],
            ),
        )
    });
    assert!(matches!(
        r2,
        AdmitOutcome::Short(ref s) if s.constraint == Some(commit) && s.over == 10 * MIB
    ));
    drop(c0);
}

/// Witness 9 (Astra mx4qah #2): Unified pure evaluator is order-independent and
/// never double-spends free room or guarantees across multiple requirements in
/// one intent.
#[test]
fn evaluator_is_order_independent_with_zero_double_spending() {
    let scope = Ledgers::new();
    let _owner = scope.changes().own();
    let now = Instant::now();
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };

    let host = StoreIdentity::HostRam;
    let group = UnreadLedgers::open(&scope, [host.clone()]).read([(
        host.clone(),
        settled_at(scope.changes(), now),
        Reading::host(&host_sample(now, 1024, 96, lag)),
    )]);

    let owner = scope.mint_owner();
    let req_a = StoreRequirement::committed(host.clone(), OwnerTag::new(owner, 1), 64);
    let req_b = StoreRequirement::committed(host.clone(), OwnerTag::new(owner, 2), 64);

    // Two 64-byte requests on a store with 96 free -> 128 - 96 = 32 short in BOTH orders!
    let intent_ab = AdmitIntent::new(owner, vec![req_a.clone(), req_b.clone()]);
    let intent_ba = AdmitIntent::new(owner, vec![req_b, req_a]);
    let snaps = group.snapshots();
    let csnaps = group.constraint_snapshots();
    let p_ab = preview(&snaps, &csnaps, &intent_ab);
    let p_ba = preview(&snaps, &csnaps, &intent_ba);
    assert_eq!(p_ab, p_ba);
    assert!(matches!(p_ab, PreviewOutcome::Short(ref s) if s.over == 32));
    assert!(matches!(
        group
            .changes()
            .change(|keeping| group.admit(&keeping.claims(), intent_ab)),
        AdmitOutcome::Short(ref s) if s.over == 32
    ));
    assert_eq!(group.ledger(&host).unwrap().estimate().committed(), 0);

    // Two 40-byte draws against one 64-byte guarantee -> 80 - 64 = 16 short in BOTH orders!
    let pool = PoolId::new(owner, 1);
    let ledger = group.ledger(&host).unwrap();
    let (pool_blocks, _) = ledger.open_pool_entries(
        pool,
        OwnerTag::new(owner, 99),
        NonZeroU64::new(64).unwrap(),
    );
    ledger.change(|_| {
        let ch = pool_blocks.change();
        pool_blocks
            .take_unclaimed(&ch, 64, Wiring::Pageable)
            .expect("64 bytes in pool");
    });
    let mut g_behavior = EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(owner, 10)));
    g_behavior.pins_pool_blocks = false;
    let g_claim = match ledger.change(|keeping| {
        ledger.admit(
            &keeping.claims(),
            AdmitIntent::new(
                owner,
                vec![StoreRequirement {
                    store: host.clone(),
                    tag: OwnerTag::new(owner, 10),
                    bytes: 64,
                    pool_draws: vec![PoolDraw::new(pool, 64)],
                    constraints: BTreeSet::new(),
                    behavior: g_behavior,
                    budget: AdmitBudget::Store,
                    within_boundary: false,
                    allow_guarantee: true,
                    exact_alloc: None,
                    lend_from: Vec::new(),
                }],
            ),
        )
    }) {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("64-byte guarantee fits"),
    };
    let gid = g_claim.claims()[0].guarantee_id();
    let mut draw1 = StoreRequirement::committed(host.clone(), OwnerTag::new(owner, 11), 40);
    draw1.pool_draws = vec![PoolDraw::new(pool, 40)];
    draw1.lend_from = vec![(gid.clone(), pool, 40)];
    let mut draw2 = StoreRequirement::committed(host.clone(), OwnerTag::new(owner, 12), 40);
    draw2.pool_draws = vec![PoolDraw::new(pool, 40)];
    draw2.lend_from = vec![(gid, pool, 40)];

    let g_snaps = group.snapshots();
    let g_csnaps = group.constraint_snapshots();
    let gp_12 = preview(
        &g_snaps,
        &g_csnaps,
        &AdmitIntent::new(owner, vec![draw1.clone(), draw2.clone()]),
    );
    let gp_21 = preview(
        &g_snaps,
        &g_csnaps,
        &AdmitIntent::new(owner, vec![draw2, draw1]),
    );
    assert_eq!(gp_12, gp_21);
    assert!(matches!(gp_12, PreviewOutcome::Short(ref s) if s.over == 16));
    assert_eq!(g_claim.claims()[0].bytes(), 64, "zero partial side effects");
    drop(g_claim);
    ledger.change(|_| {
        let ch = pool_blocks.change();
        pool_blocks.freed(&ch, 64, Wiring::Pageable);
    });
}

/// Witness 10: Single `HostRam` pressure subscription, atomic `register_sources`,
/// external process `Grant`, `LocalReclaimer`, `PoolReclaimer`, and
/// `ReliefTransaction`.
#[test]
fn pressure_watch_grant_reclaimers_and_atomic_source_registration() {
    struct FixedFootprints(Arc<Mutex<BTreeMap<ProcessId, ProcessFootprint>>>);
    impl Footprints for FixedFootprints {
        fn footprint(&self, process: ProcessId, _store: &StoreIdentity) -> ProcessFootprint {
            self.0
                .lock()
                .unwrap()
                .get(&process)
                .copied()
                .unwrap_or(ProcessFootprint::Unobserved)
        }
    }

    struct ScriptedPressureSource {
        opened: AtomicUsize,
        state: Arc<(Mutex<Vec<PressureWake>>, Condvar)>,
    }
    struct ScriptedHandle {
        state: Arc<(Mutex<Vec<PressureWake>>, Condvar)>,
    }
    impl PressureEventsHandle for ScriptedHandle {
        fn wait(&self) -> PressureWake {
            let (lock, cv) = &*self.state;
            let mut q = lock.lock().unwrap();
            while q.is_empty() {
                q = cv.wait(q).unwrap();
            }
            q.remove(0)
        }
        fn waker(&self) -> Box<dyn Fn() + Send + Sync> {
            let state = self.state.clone();
            Box::new(move || {
                let (lock, cv) = &*state;
                lock.lock().unwrap().push(PressureWake::Asked);
                cv.notify_all();
            })
        }
    }
    impl PressureSource for ScriptedPressureSource {
        fn open(&self) -> Option<Box<dyn PressureEventsHandle>> {
            self.opened.fetch_add(1, Ordering::SeqCst);
            Some(Box::new(ScriptedHandle {
                state: self.state.clone(),
            }))
        }
    }

    let fp_map = Arc::new(Mutex::new(BTreeMap::new()));
    let fp = Arc::new(FixedFootprints(fp_map.clone()));
    let pressure_state = Arc::new((Mutex::new(Vec::new()), Condvar::new()));
    let pressure_src = Arc::new(ScriptedPressureSource {
        opened: AtomicUsize::new(0),
        state: pressure_state.clone(),
    });

    let scope = Ledgers::with_sources(
        Arc::new(seismic_memory::ledger::Changes::default()),
        fp.clone(),
        pressure_src.clone(),
    );
    assert_eq!(
        scope.register_sources(fp.clone(), pressure_src.clone()),
        Err(SourcesAlreadyRegistered)
    );

    let _owner = scope.changes().own();
    let now = Instant::now();
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };
    let host_ledger = scope.ledger(StoreIdentity::HostRam);
    let gpu_ledger = scope.ledger(device_store(0x88));

    // Non-HostRam GPU store does NOT open a duplicate host OS pressure subscription!
    assert!(gpu_ledger.watch_pressure(Arc::new(|| {})).is_none());
    assert_eq!(pressure_src.opened.load(Ordering::SeqCst), 0);

    let woken = Arc::new(AtomicUsize::new(0));
    let w_clone = woken.clone();
    let watch = host_ledger
        .watch_pressure(Arc::new(move || {
            w_clone.fetch_add(1, Ordering::SeqCst);
        }))
        .expect("HostRam opens the single host pressure subscription");
    assert_eq!(pressure_src.opened.load(Ordering::SeqCst), 1);
    {
        let (lock, cv) = &*pressure_state;
        lock.lock().unwrap().push(PressureWake::Pressure);
        cv.notify_all();
    }
    let deadline = Instant::now() + Duration::from_secs(2);
    while woken.load(Ordering::SeqCst) == 0 && Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert_eq!(woken.load(Ordering::SeqCst), 1);
    drop(watch);

    // External process Grant with Footprints.
    let at0 = settled_at(scope.changes(), now);
    host_ledger.read(
        at0,
        Reading::host(&host_sample(now, GIB, (512 * MIB) as i64, lag)),
    );
    let owner = scope.mint_owner();
    let child_pid = ProcessId::of(9001);
    fp_map
        .lock()
        .unwrap()
        .insert(child_pid, ProcessFootprint::Observed(100 * MIB));
    let grant = host_ledger
        .change(|keeping| {
            host_ledger.grant(
                &keeping.claims(),
                OwnerTag::new(owner, 50),
                128 * MIB,
                GrantMode::WholeProcess,
            )
        })
        .expect("grant fits");
    grant.attach(child_pid);

    let t1 = now + Duration::from_secs(1);
    let at1 = settled_at(scope.changes(), t1);
    let est = host_ledger.read(
        at1,
        Reading::host(&host_sample(t1, GIB, (412 * MIB) as i64, lag)),
    );
    assert_eq!(est.credited(), 100 * MIB);
    assert_eq!(est.others(), 512 * MIB);
    assert_eq!(est.budget(), 512 * MIB);
    drop(grant);

    // LocalReclaimer + PoolReclaimer + ReliefTransaction.
    let local_calls = Arc::new(AtomicUsize::new(0));
    let lc = local_calls.clone();
    let local = LocalReclaimer::new(move |need, _| {
        lc.fetch_add(1, Ordering::SeqCst);
        Ok(ReclaimOutcome::Reclaimed(need))
    });
    assert_eq!(
        local.reclaim(64, ReliefBoundary::InFlight).unwrap(),
        ReclaimOutcome::AtFloor
    );
    assert_eq!(
        local.reclaim(64, ReliefBoundary::Idle).unwrap(),
        ReclaimOutcome::Reclaimed(64)
    );
    let local_foreign = local.clone();
    assert_eq!(
        std::thread::spawn(move || local_foreign.reclaim(64, ReliefBoundary::Idle))
            .join()
            .unwrap()
            .unwrap(),
        ReclaimOutcome::AtFloor
    );

    struct FakePool {
        avail: AtomicU64,
        releasing: AtomicBool,
    }
    impl ReclaimablePool for FakePool {
        fn return_freed_sync(&self, need: u64) -> Result<u64, String> {
            let cur = self.avail.load(Ordering::SeqCst);
            let take = cur.min(need);
            self.avail.fetch_sub(take, Ordering::SeqCst);
            Ok(take)
        }
        fn releasing(&self) -> bool {
            self.releasing.load(Ordering::SeqCst)
        }
    }
    let fake_pool = Arc::new(FakePool {
        avail: AtomicU64::new(64 * MIB),
        releasing: AtomicBool::new(true),
    });
    let pr = PoolReclaimer::new(vec![Arc::downgrade(&fake_pool) as _]);
    assert_eq!(
        pr.reclaim(32 * MIB, ReliefBoundary::InFlight).unwrap(),
        ReclaimOutcome::AtFloor
    );
    assert_eq!(
        pr.reclaim(64 * MIB, ReliefBoundary::Idle).unwrap(),
        ReclaimOutcome::Reclaimed(64 * MIB)
    );
    assert_eq!(
        pr.reclaim(32 * MIB, ReliefBoundary::Idle).unwrap(),
        ReclaimOutcome::Pending
    );
    fake_pool.releasing.store(false, Ordering::SeqCst);
    assert_eq!(
        pr.reclaim(32 * MIB, ReliefBoundary::Idle).unwrap(),
        ReclaimOutcome::AtFloor
    );

    let cache = host_ledger
        .cache(
            OwnerTag::new(owner, 77),
            ReclaimClass(5),
            64 * MIB,
            &[],
            Value::NONE,
            Reclaim::Unbacked,
        )
        .expect("cache fits");
    let plan = ReliefTransaction::plan(
        &host_ledger,
        owner,
        64 * MIB,
        &[],
        &BTreeSet::new(),
        &BTreeSet::new(),
        &BTreeSet::new(),
        ReliefBoundary::Idle,
    )
    .expect("plan covers 64 MiB");
    let owed = host_ledger.change(|keeping| {
        ReliefTransaction::execute(&host_ledger, &keeping.claims(), plan, ReliefBoundary::Idle)
    });
    assert_eq!(owed.yielded, 64 * MIB);
    assert_eq!(cache.bytes(), 0);
}

/// Witness 11 (Astra mmfj89 #1): Two independent non-pooled requirements on
/// the same `HostRam` store (CPU 80 + GPU aperture 16) in BOTH orders,
/// exercised through actual `Entry::take` and independent release.
#[test]
fn multiple_independent_claims_on_same_store_bind_and_release_independently_in_both_orders() {
    let gpu_id = PhysicalIdentity::Uuid([0x99; 16]);
    let aperture = ConstraintId::DiscreteHostAperture(gpu_id);

    for reverse in [false, true] {
        let scope = Ledgers::new();
        let _owner = scope.changes().own();
        let now = Instant::now();
        let lag = Lag {
            release: Duration::ZERO,
            growth: Duration::ZERO,
        };
        scope.set_constraint_limit(aperture.clone(), Some(16 * MIB));

        let host = StoreIdentity::HostRam;
        let group = UnreadLedgers::open(&scope, [host.clone()]).read([(
            host.clone(),
            settled_at(scope.changes(), now),
            Reading::host(&host_sample(now, GIB, (256 * MIB) as i64, lag)),
        )]);
        let owner = scope.mint_owner();
        let req_cpu = StoreRequirement::committed(host.clone(), OwnerTag::new(owner, 1), 80 * MIB);
        let req_ap = StoreRequirement::committed(host.clone(), OwnerTag::new(owner, 2), 16 * MIB)
            .with_constraints([aperture.clone()]);

        let (reqs, cpu_idx, ap_idx) = if reverse {
            (vec![req_ap, req_cpu], 1usize, 0usize)
        } else {
            (vec![req_cpu, req_ap], 0usize, 1usize)
        };

        let mut grouped = match group
            .changes()
            .change(|keeping| group.admit(&keeping.claims(), AdmitIntent::new(owner, reqs)))
        {
            AdmitOutcome::Admitted(g) => g,
            _ => panic!("CPU 80 MiB + aperture 16 MiB must admit (reverse={reverse})"),
        };

        let charges = grouped.charges();
        assert_eq!(charges.len(), 2, "both HostRam entries must reach bind");
        assert_eq!(charges.entries_for(&host).len(), 2);

        let cpu_entry = charges.require_requirement(cpu_idx).clone();
        let ap_entry = charges.require_requirement(ap_idx).clone();
        assert_eq!(grouped.claim(cpu_idx).unwrap().bytes(), 80 * MIB);
        assert_eq!(grouped.claim(ap_idx).unwrap().bytes(), 16 * MIB);

        // Allocate through BOTH entries independently and verify each enforces its own bound.
        group.changes().change(|_| {
            let ch = cpu_entry.change();
            cpu_entry
                .take(&ch, 80 * MIB, Wiring::Pageable)
                .expect("CPU 80 MiB fits");
            assert_eq!(
                cpu_entry.take(&ch, 1, Wiring::Pageable),
                Err(Refused {
                    required: 1,
                    available: 0,
                }),
                "CPU entry bound is strictly 80 MiB"
            );

            ap_entry
                .take(&ch, 16 * MIB, Wiring::Pageable)
                .expect("aperture 16 MiB fits");
            assert_eq!(
                ap_entry.take(&ch, 1, Wiring::Pageable),
                Err(Refused {
                    required: 1,
                    available: 0,
                }),
                "aperture entry bound is strictly 16 MiB"
            );
        });
        assert_eq!(group.ledger(&host).unwrap().allocated(), 96 * MIB);

        // Free and release the aperture claim independently; CPU claim stays live at 80 MiB!
        group.changes().change(|_| {
            let ch = ap_entry.change();
            ap_entry.freed(&ch, 16 * MIB, Wiring::Pageable);
        });
        drop(ap_entry);
        drop(charges);
        assert!(grouped.release_claim(ap_idx));
        assert!(grouped.claim(ap_idx).is_none());
        assert_eq!(grouped.claim(cpu_idx).unwrap().bytes(), 80 * MIB);
        assert_eq!(group.ledger(&host).unwrap().estimate().committed(), 80 * MIB);
        assert_eq!(group.ledger(&host).unwrap().allocated(), 80 * MIB);

        // Now free and release the CPU claim.
        group.changes().change(|_| {
            let ch = cpu_entry.change();
            cpu_entry.freed(&ch, 80 * MIB, Wiring::Pageable);
        });
        drop(cpu_entry);
        assert!(grouped.release_claim(cpu_idx));
        assert_eq!(group.ledger(&host).unwrap().estimate().committed(), 0);
        assert_eq!(group.ledger(&host).unwrap().allocated(), 0);
    }
}

/// Witness 12 (Astra mmfj89 #2): A stale positive preview under a loose reading
/// pinned in `intent.at` MUST NEVER authorize commit after a tighter live
/// reading arrives.
#[test]
fn stale_loose_preview_never_authorizes_commit_after_tighter_live_reading() {
    let scope = Ledgers::new();
    let _owner = scope.changes().own();
    let t0 = Instant::now();
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };

    let host = StoreIdentity::HostRam;
    let group = UnreadLedgers::open(&scope, [host.clone()]).read([(
        host.clone(),
        settled_at(scope.changes(), t0),
        Reading::host(&host_sample(t0, GIB, (256 * MIB) as i64, lag)),
    )]);
    let loose_estimate = group.ledger(&host).unwrap().estimate();
    let owner = scope.mint_owner();

    let mut intent = AdmitIntent::new(
        owner,
        vec![StoreRequirement::committed(
            host.clone(),
            OwnerTag::new(owner, 1),
            200 * MIB,
        )],
    );
    intent.at.insert(host.clone(), loose_estimate);

    // Preview passes under the loose reading (256 MiB free >= 200 MiB).
    assert!(matches!(group.preview(&intent), PreviewOutcome::Fits { .. }));

    // Before commit, a tighter live reading arrives (only 100 MiB free!).
    let t1 = t0 + Duration::from_secs(1);
    group.ledger(&host).unwrap().read(
        settled_at(scope.changes(), t1),
        Reading::host(&host_sample(t1, GIB, (100 * MIB) as i64, lag)),
    );

    // Commit MUST recheck the live folded reading (100 MiB) and refuse (over = 100 MiB),
    // NEVER authorizing from stale `intent.at`!
    let outcome = group
        .changes()
        .change(|keeping| group.admit(&keeping.claims(), intent));
    assert!(
        matches!(outcome, AdmitOutcome::Short(ref s) if s.store == host && s.over == 100 * MIB),
        "commit must refuse using the tighter live reading, never stale intent.at"
    );
    assert_eq!(group.ledger(&host).unwrap().estimate().committed(), 0);
}

/// Witness 13 (Astra m2p7zr): `Ledger::cache` / `cache_with_constraints` routes
/// through the ONE shared `evaluate_intent` evaluator, enforcing tighter shared
/// constraints than store free and never double-counting `spare_of` across
/// duplicate draws on the same pool.
#[test]
fn cache_admission_enforces_shared_constraints_and_monotonic_pool_spare() {
    let scope = Ledgers::new();
    let _owner = scope.changes().own();
    let now = Instant::now();
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };
    let host = scope.ledger(StoreIdentity::HostRam);
    host.read(
        settled_at(scope.changes(), now),
        Reading::host(&host_sample(now, GIB, (512 * MIB) as i64, lag)),
    );

    let owner = scope.mint_owner();
    let gpu_id = PhysicalIdentity::Uuid([0xAB; 16]);
    let aperture = ConstraintId::DiscreteHostAperture(gpu_id);
    // Shared constraint limit (100 MiB) is much tighter than HostRam free (512 MiB).
    scope.set_constraint_limit(aperture.clone(), Some(100 * MIB));

    // Commit 60 MiB under `aperture`.
    let committed = match host.change(|keeping| {
        host.admit(
            &keeping.claims(),
            AdmitIntent::new(
                owner,
                vec![StoreRequirement::committed(
                    StoreIdentity::HostRam,
                    OwnerTag::new(owner, 1),
                    60 * MIB,
                )
                .with_constraints([aperture.clone()])],
            ),
        )
    }) {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("60 MiB committed under 100 MiB aperture should fit"),
    };

    // Trying to cache 50 MiB under `aperture` (60 + 50 = 110 > 100 MiB) MUST fail
    // against `aperture` even though HostRam has 452 MiB free!
    let cache_over = host.cache_with_constraints(
        OwnerTag::new(owner, 2),
        ReclaimClass(1),
        50 * MIB,
        &[],
        [aperture.clone()].into_iter().collect(),
        AdmitBudget::Store,
        Value::NONE,
        Reclaim::Unbacked,
    );
    assert!(
        matches!(cache_over, Err(ref s) if s.constraint == Some(aperture.clone()) && s.over == 10 * MIB),
        "cache admission must enforce shared constraint limit"
    );

    // 40 MiB cache under `aperture` fits (60 + 40 == 100 MiB).
    let cached_ok = host
        .cache_with_constraints(
            OwnerTag::new(owner, 2),
            ReclaimClass(1),
            40 * MIB,
            &[],
            [aperture].into_iter().collect(),
            AdmitBudget::Store,
            Value::NONE,
            Reclaim::Unbacked,
        )
        .expect("40 MiB cache fits remaining aperture");
    drop(cached_ok);
    drop(committed);

    // Monotonic pool spare check: open a pool with 64 MiB spare, consume all
    // remaining store free room (448 MiB) so store free == 0, then attempt a
    // cache entry with TWO 64 MiB draws on the SAME pool (total 128 MiB).
    // Must fail with `over == 64 MiB` (never double-counting the 64 MiB spare!).
    let pool = PoolId::new(owner, 1);
    let (pool_blocks, _) = host.open_pool_entries(
        pool,
        OwnerTag::new(owner, 99),
        NonZeroU64::new(64 * MIB).unwrap(),
    );
    host.change(|_| {
        let ch = pool_blocks.change();
        pool_blocks
            .take_unclaimed(&ch, 64 * MIB, Wiring::Pageable)
            .expect("64 MiB pool spare");
    });
    let filler = match host.change(|keeping| {
        host.admit(
            &keeping.claims(),
            AdmitIntent::new(
                owner,
                vec![StoreRequirement::committed(
                    StoreIdentity::HostRam,
                    OwnerTag::new(owner, 3),
                    448 * MIB,
                )],
            ),
        )
    }) {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("filler fits remaining 448 MiB"),
    };
    assert_eq!(host.estimate().free(), 0);
    assert_eq!(host.spare_of(pool), 64 * MIB);

    let dup_draw_cache = host.cache(
        OwnerTag::new(owner, 4),
        ReclaimClass(2),
        128 * MIB,
        &[PoolDraw::new(pool, 64 * MIB), PoolDraw::new(pool, 64 * MIB)],
        Value::NONE,
        Reclaim::Unbacked,
    );
    assert!(
        matches!(dup_draw_cache, Err(ref s) if s.over == 64 * MIB),
        "duplicate PoolDraw on same pool must never double-count spare_of"
    );

    drop(filler);
    host.change(|_| {
        let ch = pool_blocks.change();
        pool_blocks.freed(&ch, 64 * MIB, Wiring::Pageable);
    });
}

/// Witness 14 (Astra mvbwz7 #1): `Ledger::growing_entry` enforces shared
/// `ConstraintId` caps atomically across stores in canonical lock order,
/// accounts bytes in `constraint_held` through deferred free (fence), admits
/// at most one winner on concurrent race, preserves fixed `Claim` overrun
/// refusal, and automatically enforces `ConstraintId::HostRam` on `HostRam`.
#[test]
fn growing_entry_enforces_shared_constraints_through_fence_and_concurrent_race() {
    use std::sync::Barrier;

    let scope = Ledgers::new();
    let _owner = scope.changes().own();
    let now = Instant::now();
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };

    let store_a = device_store(0xA1);
    let store_b = device_store(0xB2);
    let cap = ConstraintId::ProcessCommit;
    scope.set_constraint_limit(cap.clone(), Some(100));

    let unread = UnreadLedgers::open(&scope, [store_a.clone(), store_b.clone()]);
    let at = settled_at(unread.changes(), now);
    let group = unread.read([
        (store_a.clone(), at, Reading::device(GIB, 512 * MIB, lag)),
        (store_b.clone(), at, Reading::device(GIB, 512 * MIB, lag)),
    ]);

    let owner = scope.mint_owner();
    let ledger_a = group.ledger(&store_a).unwrap().clone();
    let ledger_b = group.ledger(&store_b).unwrap().clone();

    // 90 bytes already held under `cap` on store_a; local room is ample (512 MiB) on both stores.
    let base_claim = match ledger_a.change(|keeping| {
        ledger_a.admit(
            &keeping.claims(),
            AdmitIntent::new(
                owner,
                vec![StoreRequirement::committed(
                    store_a.clone(),
                    OwnerTag::new(owner, 1),
                    90,
                )
                .with_constraints([cap.clone()])],
            ),
        )
    }) {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("base 90-byte claim must fit under cap 100"),
    };
    assert_eq!(scope.constraint_snapshots()[&cap].held, 90);

    // Fixed Claim overrun MUST still be refused (even with 10 bytes of cap room + ample local room).
    ledger_a.change(|_| {
        let fixed_entry = base_claim.claims()[0].entry();
        let ch = fixed_entry.change();
        fixed_entry
            .take(&ch, 90, Wiring::Pageable)
            .expect("within fixed 90-byte claim");
        assert_eq!(
            fixed_entry.take(&ch, 1, Wiring::Pageable),
            Err(Refused {
                required: 1,
                available: 0,
            }),
            "fixed Claim overrun must remain strictly refused"
        );
    });

    // Open growing entries on store_b and store_a carrying `cap`.
    let grow_b = ledger_b.growing_entry(
        OwnerTag::new(owner, 2),
        [cap.clone()].into_iter().collect(),
        EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(owner, 2))),
    );
    let grow_a = ledger_a.growing_entry(
        OwnerTag::new(owner, 3),
        [cap.clone()].into_iter().collect(),
        EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(owner, 3))),
    );

    // 1. Grow 11 on store_b -> refuses unchanged (only 10 bytes remain in shared cap 100).
    ledger_b.change(|_| {
        let ch = grow_b.change();
        assert_eq!(
            grow_b.take(&ch, 11, Wiring::Pageable),
            Err(Refused {
                required: 11,
                available: 10,
            }),
            "growing_entry must refuse growth exceeding shared constraint cap"
        );
    });
    assert_eq!(ledger_b.allocated(), 0);
    assert_eq!(scope.constraint_snapshots()[&cap].held, 90);

    // 2. Grow 10 on store_b -> succeeds and accounts bytes in `constraint_held`.
    ledger_b.change(|_| {
        let ch = grow_b.change();
        grow_b
            .take(&ch, 10, Wiring::Pageable)
            .expect("grow 10 fits exact remaining cap");
    });
    assert_eq!(ledger_b.allocated(), 10);
    assert_eq!(scope.constraint_snapshots()[&cap].held, 100);

    // 3. While fenced (before freed), peer store_a +1 is denied (both growing_entry and admit).
    ledger_a.change(|_| {
        let ch = grow_a.change();
        assert_eq!(
            grow_a.take(&ch, 1, Wiring::Pageable),
            Err(Refused {
                required: 1,
                available: 0,
            }),
            "peer growing_entry +1 must be denied while store_b holds fenced bytes"
        );
    });
    let peer_admit_denied = ledger_a.change(|keeping| {
        ledger_a.admit(
            &keeping.claims(),
            AdmitIntent::new(
                owner,
                vec![StoreRequirement::committed(
                    store_a.clone(),
                    OwnerTag::new(owner, 4),
                    1,
                )
                .with_constraints([cap.clone()])],
            ),
        )
    });
    assert!(
        matches!(peer_admit_denied, AdmitOutcome::Short(ref s) if s.constraint == Some(cap.clone()) && s.over == 1),
        "peer admit +1 must also observe growing_entry bytes in constraint_held through fence"
    );

    // 4. After deferred free completes on store_b, peer +1 succeeds!
    ledger_b.change(|_| {
        let ch = grow_b.change();
        grow_b.freed(&ch, 10, Wiring::Pageable);
    });
    assert_eq!(scope.constraint_snapshots()[&cap].held, 90);
    ledger_a.change(|_| {
        let ch = grow_a.change();
        grow_a
            .take(&ch, 1, Wiring::Pageable)
            .expect("peer +1 must succeed after store_b freed");
        grow_a.freed(&ch, 1, Wiring::Pageable);
    });
    assert_eq!(scope.constraint_snapshots()[&cap].held, 90);

    // 5. Concurrent race on last 10 across store_a and store_b admits at most one winner!
    let barrier = Arc::new(Barrier::new(2));
    let changes_a = scope.changes().clone();
    let changes_b = scope.changes().clone();
    let entry_a = grow_a.clone();
    let entry_b = grow_b.clone();
    let b1 = barrier.clone();
    let b2 = barrier.clone();

    let t1 = std::thread::spawn(move || {
        b1.wait();
        changes_a.back(|_| {
            let ch = entry_a.change();
            entry_a.take(&ch, 10, Wiring::Pageable).is_ok()
        })
    });
    let t2 = std::thread::spawn(move || {
        b2.wait();
        changes_b.back(|_| {
            let ch = entry_b.change();
            entry_b.take(&ch, 10, Wiring::Pageable).is_ok()
        })
    });

    let won_a = t1.join().unwrap();
    let won_b = t2.join().unwrap();
    assert_eq!(
        usize::from(won_a) + usize::from(won_b),
        1,
        "concurrent race on last 10 bytes must admit exactly one winner (won_a={won_a}, won_b={won_b})"
    );
    assert_eq!(scope.constraint_snapshots()[&cap].held, 100);

    // Clean up winner and base claim.
    if won_a {
        ledger_a.change(|_| {
            let ch = grow_a.change();
            grow_a.freed(&ch, 10, Wiring::Pageable);
        });
    }
    if won_b {
        ledger_b.change(|_| {
            let ch = grow_b.change();
            grow_b.freed(&ch, 10, Wiring::Pageable);
        });
    }
    ledger_a.change(|_| {
        let fixed_entry = base_claim.claims()[0].entry();
        let ch = fixed_entry.change();
        fixed_entry.freed(&ch, 90, Wiring::Pageable);
    });
    drop(base_claim);

    // 6. `growing_entry` on `HostRam` automatically enforces `ConstraintId::HostRam`
    //    even when explicit constraints are empty.
    scope.set_constraint_limit(ConstraintId::HostRam, Some(50));
    let host = scope.ledger(StoreIdentity::HostRam);
    host.read(
        settled_at(scope.changes(), now),
        Reading::host(&host_sample(now, GIB, (512 * MIB) as i64, lag)),
    );
    let host_grow = host.growing_entry(
        OwnerTag::new(owner, 5),
        BTreeSet::new(),
        EntryBehavior::for_class(EntryClass::Committed(OwnerTag::new(owner, 5))),
    );
    host.change(|_| {
        let ch = host_grow.change();
        assert_eq!(
            host_grow.take(&ch, 51, Wiring::Pageable),
            Err(Refused {
                required: 51,
                available: 50,
            }),
            "HostRam growing_entry must automatically enforce ConstraintId::HostRam"
        );
        host_grow
            .take(&ch, 50, Wiring::Pageable)
            .expect("50 bytes fits HostRam constraint");
        assert_eq!(scope.constraint_snapshots()[&ConstraintId::HostRam].held, 50);
        host_grow.freed(&ch, 50, Wiring::Pageable);
    });
    assert_eq!(scope.constraint_snapshots()[&ConstraintId::HostRam].held, 0);
}

/// Every new block consumes physical room. The draw covers both existing
/// padding and growth, less the portion already held by a reservation.
#[test]
fn pool_growth_coverage() {
    let block = 52_510_720;
    let padding = 10_240;
    for (held, required) in [
        (block - padding, block + padding),
        (block, block),
        (block + padding, block - padding),
        (2 * block, 0),
    ] {
        let scope = Ledgers::new();
        let _thread = scope.changes().own();
        let owner = scope.mint_owner();
        let pool = PoolId::new(owner, 0);
        let tag = OwnerTag::new(owner, 1);
        let ledger = scope.ledger(StoreIdentity::HostRam);
        let now = Instant::now();
        let lag = Lag { release: Duration::ZERO, growth: Duration::ZERO };
        ledger.read(
            settled_at(scope.changes(), now),
            Reading::host(&host_sample(now, GIB, (2 * block) as i64, lag)),
        );
        let (blocks, _absent) = ledger.open_pool_entries(pool, tag, NonZeroU64::new(block).unwrap());
        let admit = |bytes, exact| {
            let mut req = StoreRequirement::committed(StoreIdentity::HostRam, tag, bytes);
            req.pool_draws = vec![PoolDraw::new(pool, bytes)];
            req.exact_alloc = exact;
            ledger.change(|keeping| ledger.admit(&keeping.claims(), AdmitIntent::new(owner, vec![req])))
        };
        let AdmitOutcome::Admitted(_base) = admit(held, None) else {
            panic!("base must fit");
        };
        ledger.change(|_| {
            if held < block {
                blocks.take_unclaimed(&blocks.change(), block, Wiring::Pageable).unwrap();
            } else {
                blocks.take(&blocks.change(), block, Wiring::Pageable).unwrap();
            }
        });
        let draw = ledger.pool_growth_hold(pool, block);
        if held < block {
            // Treating allocated padding as coverage for another block
            // reproduces the observed refusal despite ample physical room.
            let AdmitOutcome::Admitted(_short) = admit(block - padding, Some(block)) else {
                panic!("a smaller draw fits");
            };
            ledger.change(|_| {
                assert_eq!(
                    blocks.take(&blocks.change(), block, Wiring::Pageable),
                    Err(Refused { required: block, available: block - 2 * padding })
                );
            });
        }
        assert_eq!(draw, required);
        assert!(matches!(admit(draw, Some(block + 1)), AdmitOutcome::Short(_)));
        let AdmitOutcome::Admitted(_extension) = admit(draw, Some(block)) else {
            panic!("one more block must fit exactly");
        };
        ledger.change(|_| {
            blocks.take(&blocks.change(), block, Wiring::Pageable).unwrap();
            assert_eq!(ledger.spare_of(pool), 0);
            assert_eq!(ledger.allocated(), 2 * block);
            blocks.freed(&blocks.change(), 2 * block, Wiring::Pageable);
        });
    }
}

#[test]
fn memory_limits_clamp_budget_and_device_reading_without_accounting_drift() {
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };
    let t0 = Instant::now();
    let ledgers = Ledgers::new();
    let host_ledger = ledgers.ledger(StoreIdentity::HostRam);
    let dev_id = device_store(0x55);
    let dev_ledger = ledgers.ledger(dev_id.clone());

    let mut limited_host = host_sample(t0, 64 * GIB, (48 * GIB) as i64, lag);
    limited_host.user_cap = Some(20 * GIB);
    let est = host_ledger.read(
        settled_at(host_ledger.changes(), t0),
        Reading::host(&limited_host),
    );
    assert_eq!(est.host_capacity(), 20 * GIB);
    assert_eq!(est.budget(), 20 * GIB);
    assert_eq!(est.host_room(), 20 * GIB);
    assert_eq!(est.user_cap(), Some(20 * GIB));
    // Physical `others` = 64 - 48 = 16 GiB (unaffected by user_cap).
    assert_eq!(est.others(), 16 * GIB);

    let limit = seismic_topology::StoreMemoryLimit {
        max_bytes: Some(12 * GIB),
        reserve_bytes: Some(4 * GIB),
    };
    let dev_reading = Reading::device_with_limits(24 * GIB, 18 * GIB, lag, limit);
    assert_eq!(dev_reading.total(), 20 * GIB);
    assert_eq!(dev_reading.capacity(), 12 * GIB);
    let dev_est = dev_ledger.read(settled_at(dev_ledger.changes(), t0), dev_reading);
    assert_eq!(dev_est.budget(), 12 * GIB);
    assert_eq!(dev_est.capacity(), 12 * GIB);
    assert_eq!(dev_est.others(), 6 * GIB);
}

/// Issue #568 follow-up (Strix Halo Windows 11, 128 GiB RAM, AMD VGM = 64 GiB):
/// `heap0` host-visible 37.22 GiB (budget 35.35 GiB) + `heap1` device-local 74.43 GiB
/// (budget 70.71 GiB) minus ~6.2 GiB `dwm.exe`.
///
/// Once the 64 GiB dedicated carve-out is full (leaving only `1 GiB` of Vulkan
/// grant headroom and `1 GiB` of Windows `ullAvailPhys`), `Reading::with_dedicated`
/// MUST NOT add the entire 64 GiB carve-out back into `supply` / `immediate_supply`:
/// - `others` must still reflect Windows OS + `dwm.exe` instead of collapsing to 0;
/// - `live_uma_headroom` must drop to 0 instead of seeing +64 GiB of phantom
///   immediate supply and allowing bank growth to slam into `Vulkan allocation refused`;
/// - `live_uma_headroom_with_grant` must enforce both `max_block_left` under
///   cross-heap fragmentation and live `grant.left` / `device_local_left` under
///   mid-growth WDDM budget snapbacks.
#[test]
fn strix_halo_win11_vgm_64gb_dedicated_exhaustion_preserves_others_and_stops_phantom_growth() {
    use seismic_memory::ledger::headroom::windows_uma_bank_reserve;

    let heap0_bytes: u64 = 39_964_672_000; // 37.22 GiB
    let heap1_bytes: u64 = 79_918_604_288; // 74.43 GiB
    let capacity: u64 = heap0_bytes + heap1_bytes; // 111.65 GiB
    let windows_total_phys: u64 = 64 * GIB;
    let dedicated_vgm: u64 = 64 * GIB;
    let reserve_128 = windows_uma_bank_reserve(windows_total_phys + dedicated_vgm);
    assert_eq!(reserve_128, 2 * GIB);

    let scope = Ledgers::new();
    let _thread = scope.changes().own();
    let ledger = scope.ledger(StoreIdentity::HostRam);
    let lag = Lag {
        release: Duration::ZERO,
        growth: Duration::ZERO,
    };
    let t0 = Instant::now();
    let win_sample = |at, avail_phys: u64| {
        host_sample(
            at,
            windows_total_phys,
            i64::try_from(avail_phys).unwrap(),
            lag,
        )
    };

    // Initial idle reading: Windows OS uses 18 GiB (46 GiB free), dwm.exe uses 6.2 GiB on heap1.
    let idle_left: u64 = 99 * GIB;
    ledger.read(
        settled_at(scope.changes(), t0),
        Reading::host_budget(&win_sample(t0, 46 * GIB), capacity, idle_left)
            .with_dedicated(dedicated_vgm)
            .with_cache_reserve(reserve_128),
    );

    // Model + bank allocate 64 GiB on heap1 (dedicated full!) + 30 GiB on heap0
    // (shared Windows RAM), leaving 16 GiB of Windows `ullAvailPhys` and 5 GiB of
    // Vulkan grant headroom (after dwm.exe's 6.2 GiB).
    let owner = scope.mint_owner();
    let loaded = match ledger.change(|keeping| {
        ledger.admit(
            &keeping.claims(),
            AdmitIntent::new(
                owner,
                vec![StoreRequirement::committed(
                    StoreIdentity::HostRam,
                    OwnerTag::new(owner, 1),
                    94 * GIB,
                )],
            ),
        )
    }) {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("94 GiB committed model + bank must fit idle budget"),
    };
    let entry = loaded.charges().require(&StoreIdentity::HostRam).clone();
    ledger.change(|_| {
        entry
            .take(&entry.change(), 94 * GIB, Wiring::Pageable)
            .expect("94 GiB allocated");
    });

    let t1 = t0 + Duration::from_secs(5);
    let est1 = ledger.read(
        settled_at(scope.changes(), t1),
        Reading::host_budget(&win_sample(t1, 16 * GIB), capacity, 5 * GIB)
            .with_dedicated(dedicated_vgm)
            .with_cache_reserve(reserve_128),
    );
    assert!(
        est1.others() >= 10 * GIB,
        "Windows OS + dwm.exe occupancy must NOT be erased to 0 once dedicated VGM is allocated; got others={}",
        est1.others()
    );

    // Now simulate heap0 & Windows RAM tightening to 1 GiB free while grant headroom
    // is only 1 GiB (below 2 GiB cache_reserve + 1 GiB unit): `live_uma_headroom`
    // MUST return 0, never adding +64 GiB of phantom dedicated supply.
    let t2 = t1 + Duration::from_secs(5);
    let est2 = ledger.read(
        settled_at(scope.changes(), t2),
        Reading::host_budget(&win_sample(t2, GIB), capacity, GIB)
            .with_dedicated(dedicated_vgm)
            .with_cache_reserve(reserve_128),
    );
    let live = est2.live_uma_headroom(&win_sample(t2, GIB), 2 * GIB, 0);
    assert_eq!(
        live, 0,
        "live_uma_headroom must be 0 when dedicated VGM is exhausted and only 1 GiB Windows RAM remains, got {live}"
    );
    assert!(
        est2.elastic_free() < 256 * MIB,
        "elastic_free must not admit another 256 MiB block when only 1 GiB remains, got {}",
        est2.elastic_free()
    );

    // Live per-block Vulkan grant guard (`live_uma_headroom_with_grant`):
    // 1. Cross-heap fragmentation (`heap1 = 180 MiB`, `heap0 = 180 MiB` -> `left = 360 MiB`,
    //    `max_block_left = 180 MiB`) on a healthy estimate MUST stop a 256 MiB block.
    let frag_grant = DeviceGrantSample {
        left: 360 * MIB,
        device_local_left: Some(180 * MIB),
        max_block_left: Some(180 * MIB),
    };
    let frag_live = est1.live_uma_headroom_with_grant(
        &win_sample(t1, 16 * GIB),
        Some(frag_grant),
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
    let snapped_grant = DeviceGrantSample {
        left: GIB,
        device_local_left: Some(0),
        max_block_left: Some(GIB),
    };
    let snapped_live = est1.live_uma_headroom_with_grant(
        &win_sample(t1, 16 * GIB),
        Some(snapped_grant),
        2 * GIB,
        0,
    );
    assert_eq!(
        snapped_live, 0,
        "mid-growth WDDM budget snapback must immediately stop bank growth with 0 overshoot, got {snapped_live}"
    );

    ledger.change(|_| {
        entry.freed(&entry.change(), 94 * GIB, Wiring::Pageable);
    });
    drop(entry);
    drop(loaded);
}
