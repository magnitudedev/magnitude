//! End-to-end verification of `magnitude-executor`'s cutover onto the single
//! process-wide `seismic_memory::ledger` authority (`Ledgers::process()`),
//! Astra `m3q8ug` owner-scoped policy isolation, and preserved ledger dynamics
//! regressions (`pressure -> regrowth`, `steady decode zero resize`,
//! `delayed own-free + cgroup lag`, `wired cap`).

use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::sync::Arc;
use std::time::{Duration, Instant};

use magnitude_executor::memory::ledger::{
    CacheKind, CommittedKind, DeviceLedgers, Frees, Ledgers, LoadShape, PoolClass, Reclaim,
    Relief, Sample,
};
use magnitude_executor::memory::scratch::{PromptScratch, ScratchShape};
use magnitude_executor::memory::supply::Reading;
use seismic::memory::Wiring::Pageable;
use seismic::{BackendName, Devices, StoreIdentity};

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;
const NO_LAG: seismic::Lag = seismic::Lag {
    release: Duration::ZERO,
    growth: Duration::ZERO,
};

fn host_sample_at(at: Instant, total: u64, available: u64, lag: seismic::Lag) -> seismic::HostSample {
    seismic::HostSample {
        at,
        page_bytes: 4096,
        total,
        supply: seismic::Supply {
            free_beyond_target: i64::try_from(available).expect("bytes fit i64"),
            clean_cache: 0,
            cold_reclaimable: 0,
        },
        reclaim_band: 0,
        counted: seismic::Counted { at, lag: Duration::ZERO },
        cold: seismic::ColdPages::default(),
        evicted_anon: 0,
        own_reclaimed: Some(seismic::OwnReclaimed::NONE),
        wired: None,
        harm: Some(seismic::Harm { machine: 0, own: 0 }),
        pressure: Some(seismic::PressureLevel::Normal),
        lag,
        user_reserve: 0,
        user_cap: None,
    }
}

fn open_cpu_device() -> seismic::Device {
    let devices = Devices::discover(&[]).expect("discover devices");
    devices
        .open_backend(BackendName::Cpu)
        .expect("open CPU backend")
}

#[test]
fn process_ledgers_shares_single_seismic_memory_authority() {
    let exec = Ledgers::process();
    let seismic = seismic::memory::process_ledgers();
    let l1 = exec.scope().fixture_registry().ledger(StoreIdentity::HostRam);
    let l2 = seismic.ledger(StoreIdentity::HostRam);
    assert!(
        l1.same_store(&l2),
        "executor Ledgers::process() and seismic::memory::process_ledgers() must share the exact same physical Store"
    );
}

#[test]
fn steady_decode_zero_resize_under_unchanged_supply() {
    let device = open_cpu_device();
    let scope = Ledgers::isolated();
    let _owner = scope.changes().own();
    let t0 = Instant::now();
    let s0 = Sample::scripted(scope.changes(), host_sample_at(t0, 32 * GIB, 24 * GIB, NO_LAG));
    let (ledgers, _) = DeviceLedgers::open_in(&scope, &device, Arc::new(LoadShape { stores: Vec::new() }))
        .read(&device, &s0);
    let ledger = ledgers.host();

    let _pool = ledger.pool_block(PoolClass::Records(0), NonZeroU64::new(GIB).unwrap());
    let _load = ledger
        .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Load, 8 * GIB))
        .expect("load fits");
    let _bank = ledger
        .cache(CacheKind::Bank, 8 * GIB, Reclaim::Unbacked)
        .expect("bank fits");

    let r1 = ledgers.read(
        &device,
        &Sample::scripted(
            scope.changes(),
            host_sample_at(t0 + Duration::from_secs(1), 32 * GIB, 24 * GIB, NO_LAG),
        ),
    );
    let r2 = ledgers.read(
        &device,
        &Sample::scripted(
            scope.changes(),
            host_sample_at(t0 + Duration::from_secs(2), 32 * GIB, 24 * GIB, NO_LAG),
        ),
    );
    let e1 = r1.room_after(&ledgers).device;
    let e2 = r2.room_after(&ledgers).device;
    assert_eq!(e1.target(), e2.target());
    assert_eq!(e1.hold_room(), e2.hold_room());
    assert!(ledger.shortage(&BTreeSet::new()).is_none());
}

#[test]
fn delayed_own_free_and_cgroup_lag_do_not_poison_others_or_guarantee() {
    let device = open_cpu_device();
    let lag = seismic::Lag {
        release: Duration::from_secs(2),
        growth: Duration::from_secs(2),
    };
    let scope = Ledgers::isolated();
    let _owner = scope.changes().own();
    let t0 = Instant::now();
    let s0 = Sample::scripted(scope.changes(), host_sample_at(t0, 16 * GIB, 12 * GIB, lag));
    let (ledgers, r0) = DeviceLedgers::open_in(&scope, &device, Arc::new(LoadShape { stores: Vec::new() }))
        .read(&device, &s0);
    let ledger = ledgers.host();
    let others0 = r0.room_after(&ledgers).device.others();

    let claim = ledger
        .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Load, 2 * GIB))
        .expect("claim fits");
    let entry = claim.entry();
    let ch = entry.change();
    entry.take(&ch, 2 * GIB, Pageable).expect("take");
    drop(ch);
    let ch = entry.change();
    entry.freed(&ch, 2 * GIB, Pageable);
    drop(ch);
    drop(claim);

    let t1 = t0 + Duration::from_millis(100);
    let r1 = ledgers.read(
        &device,
        &Sample::scripted(scope.changes(), host_sample_at(t1, 16 * GIB, 12 * GIB, lag)),
    );
    let e1 = r1.room_after(&ledgers).device;
    assert_eq!(e1.others(), others0);
    assert_eq!(e1.guarantee(), 0);
}

#[test]
fn wired_cap_bounds_unified_metal_budget_and_headroom() {
    let device = open_cpu_device();
    let scope = Ledgers::isolated();
    let t0 = Instant::now();
    let mut h0 = host_sample_at(t0, 32 * GIB, 24 * GIB, NO_LAG);
    h0.wired = Some(seismic::WiredFigures {
        limit: seismic::WiredLimit::Set(20 * GIB),
        wire_count: 4 * GIB,
        at: t0,
    });
    let s0 = Sample::scripted(scope.changes(), h0.clone());
    let (ledgers, _) = DeviceLedgers::open_in(&scope, &device, Arc::new(LoadShape { stores: Vec::new() }))
        .read(&device, &s0);
    let t1 = t0 + Duration::from_secs(1);
    h0.at = t1;
    let s1 = Sample::scripted(scope.changes(), h0);
    s1.read_granted(
        ledgers.device().account(),
        ledgers.host().account(),
        seismic::memory::DeviceGrant::Wired { working_set: 24 * GIB, left: Some(22 * GIB) },
    );
    let est = ledgers.host().estimate();
    assert!(est.wired_limit().is_some());
    assert!(est.budget() <= 16 * GIB);
    assert!(est.bank_budget() <= est.budget());
}

#[test]
fn two_rank0_owners_share_host_ram_with_strict_policy_isolation_and_prompt_scratch() {
    let device = open_cpu_device();
    let scope = Ledgers::isolated();
    let _owner = scope.changes().own();
    let t0 = Instant::now();
    let s0 = Sample::scripted(scope.changes(), host_sample_at(t0, 16 * GIB, 12 * GIB, NO_LAG));

    let (ledgers_a, _) = DeviceLedgers::open_in(&scope, &device, Arc::new(LoadShape { stores: Vec::new() }))
        .read(&device, &s0);
    let (ledgers_b, _) = DeviceLedgers::open_in(&scope, &device, Arc::new(LoadShape { stores: Vec::new() }))
        .read(&device, &s0);
    let a = ledgers_a.host();
    let b = ledgers_b.host();
    assert_ne!(a.owner(), b.owner(), "distinct loads mint distinct OwnerIds");

    // Owner B opens rank-0 pool and holds 256 MiB Bank + 512 MiB Prefix (unoffered).
    let pool_b = b.pool_block(PoolClass::Records(0), NonZeroU64::new(256 * MIB).unwrap());
    let ch = pool_b.blocks.change();
    pool_b.blocks.took(&ch, 512 * MIB, Pageable);
    drop(ch);
    let _b_bank = b
        .cache_in_pool(CacheKind::Bank, PoolClass::Records(0), 256 * MIB, Reclaim::Unbacked)
        .expect("b bank");
    let _b_prefix = b
        .cache(CacheKind::Prefix, 512 * MIB, Reclaim::Unbacked)
        .expect("b prefix");

    // Owner A holds only 256 MiB of its own Prefix.
    let _a_prefix = a
        .cache(CacheKind::Prefix, 256 * MIB, Reclaim::Unbacked)
        .expect("a prefix");

    // Owner A's Estimate sees ONLY owner A's cache (never B's Bank/Prefix/Spare).
    let est_a = a.estimate();
    assert_eq!(est_a.cache_of(CacheKind::Prefix), 256 * MIB);
    assert_eq!(est_a.cache_of(CacheKind::Bank), 0);
    assert_eq!(est_a.cache_of(CacheKind::Spare), 0);

    // Owner A cannot plan relief for 512 MiB (B's 768 MiB is unoffered!).
    assert!(a.plan_relief(512 * MIB, Relief::CacheOnly, Frees::Room).is_none());
    // Owner A CAN plan relief for its own 256 MiB.
    let plan_a = a
        .plan_relief(256 * MIB, Relief::CacheOnly, Frees::Room)
        .expect("a covers own 256 MiB");
    assert_eq!(plan_a.covers(), 256 * MIB);

    // PromptScratch takes whole cold records and frees them on drop.
    let scratch = a.change(|keeping| {
        PromptScratch::open(
            a,
            &keeping.claims(),
            ScratchShape {
                decode: 16,
                cold: 24,
                record_bytes: NonZeroU64::new(MIB).unwrap(),
            },
        )
    });
    assert_eq!((scratch.records(), scratch.bytes()), (24, 8 * MIB));
    drop(scratch);

    // Cleanly free pool_b's synthetic allocation inside a change before drop.
    let ch = pool_b.blocks.change();
    pool_b.blocks.freed(&ch, 512 * MIB, Pageable);
    drop(ch);
}

/// Astra `mu3r84` #1 witness:
/// Excluded cheapest drafter, exhausted second entry, eligible prefix third ->
/// only prefix moves; then drop third before execution -> verify NO
/// unauthorized fallback to drafter/exhausted and NO futile preemption.
#[test]
fn relief_preserves_exclusions_exhaustions_and_avoids_futile_preemption() {
    let device = open_cpu_device();
    let scope = Ledgers::isolated();
    let _owner = scope.changes().own();
    let t0 = Instant::now();
    let s0 = Sample::scripted(scope.changes(), host_sample_at(t0, 16 * GIB, 12 * GIB, NO_LAG));
    let (ledgers, _) = DeviceLedgers::open_in(&scope, &device, Arc::new(LoadShape { stores: Vec::new() }))
        .read(&device, &s0);
    let ledger = ledgers.host();
    let _rec_pool = ledger.pool_block(PoolClass::Records(0), NonZeroU64::new(256 * MIB).unwrap());
    let _hist_pool = ledger.pool_block(PoolClass::HistoryState, NonZeroU64::new(256 * MIB).unwrap());

    // 1. Cheapest Drafter (value 0.0, excluded by policy).
    let drafter = ledger
        .cache(CacheKind::Drafter, 256 * MIB, Reclaim::Unbacked)
        .expect("drafter fits");
    // 2. Second entry: Bank (marked exhausted).
    let bank = ledger
        .cache(CacheKind::Bank, 256 * MIB, Reclaim::Unbacked)
        .expect("bank fits");
    // 3. Eligible Prefix (higher value, eligible).
    let prefix = ledger
        .cache(CacheKind::Prefix, 256 * MIB, Reclaim::Unbacked)
        .expect("prefix fits");
    prefix.value(magnitude_executor::memory::ledger::Value::per_byte(
        5.0,
        NonZeroU64::new(256 * MIB).unwrap(),
    ));

    let excluded = [CacheKind::Drafter];
    let mut exhausted = BTreeSet::new();
    exhausted.insert(bank.id());

    // Plan for 128 MiB -> only Prefix moves.
    let plan = ledger
        .plan_relief_excluding(128 * MIB, Relief::CacheExcluding(&excluded), Frees::Room, &exhausted)
        .expect("prefix covers 128 MiB");
    let owed = ledger.change(|k| {
        ledger.execute(&k.claims(), plan, magnitude_executor::memory::ledger::ReliefBoundary::Idle)
    });
    assert_eq!(owed.yielded, 128 * MIB);
    assert_eq!(drafter.bytes(), 256 * MIB, "excluded drafter must not be touched");
    assert_eq!(bank.bytes(), 256 * MIB, "exhausted bank must not be touched");
    assert_eq!(prefix.bytes(), 128 * MIB, "only eligible prefix yielded");

    // Now add two requests (Request(1) earliest protected, Request(2) evictable)
    // and plan relief needing 128 MiB cache + 256 MiB request preemption = 384 MiB.
    let _r1 = ledger
        .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Request(magnitude_executor::RequestId(1)), 256 * MIB))
        .expect("r1");
    let _r2 = ledger
        .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::Request(magnitude_executor::RequestId(2)), 256 * MIB))
        .expect("r2");
    let mut evictable = BTreeSet::new();
    evictable.insert(magnitude_executor::RequestId(2));

    let plan2 = ledger
        .plan_relief_excluding(
            384 * MIB,
            Relief::CacheAndRequestsExcluding {
                requests: &evictable,
                excluded: &excluded,
            },
            Frees::Room,
            &exhausted,
        )
        .expect("128 MiB prefix + 256 MiB r2 covers 384 MiB");
    assert_eq!(plan2.preempt(), &[magnitude_executor::RequestId(2)]);

    // Drop the third (eligible prefix) BEFORE executing plan2 -> stale & infeasible!
    drop(prefix);
    let owed2 = ledger.change(|k| {
        ledger.execute(&k.claims(), plan2, magnitude_executor::memory::ledger::ReliefBoundary::Idle)
    });
    assert_eq!(owed2.yielded, 0, "must NOT fall back to excluded drafter or exhausted bank");
    assert!(owed2.preempt.is_empty(), "must NOT return futile preemption on infeasible relief");
    assert_eq!(drafter.bytes(), 256 * MIB, "excluded drafter untouched");
    assert_eq!(bank.bytes(), 256 * MIB, "exhausted bank untouched");
}

/// Astra `mu3r84` #2 witness:
/// A hybrid `RequestSlot` holding both `HistoryState` and `RecurrentState`
/// covers an identical first request at zero new room, extends cleanly,
/// reports zero general room on `Frees::Room` while fully lent, and returns
/// BOTH pool loans back to `RequestSlot` on drop.
#[test]
fn hybrid_request_slot_lends_history_and_recurrent_pools_and_returns_both_on_drop() {
    use magnitude_executor::memory::ledger::{StoreShape};
    use magnitude_state::{CodecSpec, ComponentDescriptor, HistoryDomainLayout, LayerRef};

    let device = open_cpu_device();
    let scope = Ledgers::isolated();
    let _owner = scope.changes().own();

    // Hybrid store shape: 1 per-token history domain + separate recurrent pool (32 KiB per slot).
    let hist_comp = ComponentDescriptor::new(
        LayerRef::Target(0),
        CodecSpec::dense(seismic::DType::F32, 1024, 1024),
        1,
    )
    .expect("hist component");
    let store_shape = StoreShape {
        domains: vec![HistoryDomainLayout::Token { components: vec![hist_comp] }],
        context: 1024,
        max_advance: 16,
        granule: 2 * MIB,
        recurrent_bank_granule: 32 * 1024,
        recurrent_banks_per_slab: 1,
        separate_recurrent_pool: true,
        startup_recurrent_slot_bytes: 32 * 1024,
    };
    let shape = Arc::new(LoadShape {
        stores: vec![store_shape],
    });
    let opening_rows = 16u64;
    let total_open = shape.state_bytes(opening_rows);
    let rec_open = shape.separate_recurrent_state_bytes(opening_rows);
    let hist_open = total_open - rec_open;
    assert!(hist_open > 0 && rec_open > 0, "hybrid shape must have both history ({hist_open}) and recurrent ({rec_open}) bytes");

    let t0 = Instant::now();
    let s0 = Sample::scripted(scope.changes(), host_sample_at(t0, 16 * GIB, 12 * GIB, NO_LAG));
    let (ledgers, _) = DeviceLedgers::open_in(&scope, &device, shape.clone()).read(&device, &s0);
    let ledger = ledgers.host();
    let _hist_pool = ledger.pool_block(PoolClass::HistoryState, NonZeroU64::new(64 * MIB).unwrap());
    let _rec_pool = ledger.pool_block(PoolClass::RecurrentState, NonZeroU64::new(64 * MIB).unwrap());

    // Claim the RequestSlot covering `total_open` (hist_open + rec_open).
    let slot = ledger
        .change(|k| ledger.claim_at(&k.claims(), None, CommittedKind::RequestSlot, total_open))
        .expect("slot fits");
    assert_eq!(slot.history_bytes(), hist_open);
    assert_eq!(slot.recurrent_bytes(), rec_open);
    let committed_after_slot = ledger.estimate().committed();
    assert_eq!(committed_after_slot, total_open);

    // Reserve Request(1) for `opening_rows`: must borrow BOTH pools from `slot` at ZERO new committed bytes!
    let mut res1 = ledger
        .change(|k| ledger.reserve(&k.claims(), &slot, magnitude_executor::RequestId(1), opening_rows))
        .expect("r1 covered by slot");
    assert_eq!(res1.history_bytes(), hist_open);
    assert_eq!(res1.recurrent_bytes(), rec_open);
    assert_eq!(slot.bytes(), 0, "both history and recurrent bytes borrowed from slot");
    assert_eq!(
        ledger.estimate().committed(),
        committed_after_slot,
        "first request covered by hybrid RequestSlot must take zero new room"
    );

    // Reserve Request(2) as well so Request(2) is non-earliest; verify Request(1) extends cleanly.
    let res2 = ledger
        .change(|k| ledger.reserve(&k.claims(), &slot, magnitude_executor::RequestId(2), opening_rows))
        .expect("r2 fits from free room");
    ledger
        .change(|k| ledger.extend(&k.claims(), &slot, &mut res1, opening_rows * 2))
        .expect("r1 extends cleanly");
    assert!(res1.history_bytes() >= hist_open);
    assert_eq!(res1.recurrent_bytes(), rec_open);

    // Drop res1 -> BOTH history and recurrent loans return cleanly to `slot`!
    drop(res1);
    assert_eq!(slot.history_bytes(), hist_open, "history loan returned to slot");
    assert_eq!(slot.recurrent_bytes(), rec_open, "recurrent loan returned to slot");
    assert_eq!(slot.bytes(), total_open, "full hybrid slot restored on drop");

    // Reserve Request(3) fully from `slot` -> with all bytes lent from `slot`,
    // `Frees::Room` relief must NOT count Request(3) as freeing general room!
    let _res3 = ledger
        .change(|k| ledger.reserve(&k.claims(), &slot, magnitude_executor::RequestId(3), opening_rows))
        .expect("r3 borrows full slot");
    let mut evictable = BTreeSet::new();
    evictable.insert(magnitude_executor::RequestId(3));
    assert!(
        ledger
            .plan_relief(1, Relief::CacheAndRequests(&evictable), Frees::Room)
            .is_none(),
        "a request fully lent from RequestSlot frees 0 general room under Frees::Room"
    );
    drop((_res3, res2, slot));
}

/// Astra `mtzca7` application-path witness:
/// Real `DeviceLedgers` + `CompiledStepPlan` (`Charges::none(&device)` -> zero
/// compile-entry spare), tightening live shared `ConstraintId::HostRam`
/// refuses `prepare -> admit_residual` BEFORE bind, and lifting the constraint
/// allows cold admission -> warm reuse with zero residual bytes.
#[test]
fn step_plan_enforces_live_constraint_tightening_and_resumes_cold_to_warm() {
    use seismic::kernel::{
        AdmitStepOutcome, BindingGenerations, ComposedStepGraphBuilder,
        EventOpKind, ScratchSlotId, ScratchSlotSpec, StepLaunchNode, StepNodeAction, StepNodeId,
        StepNodeKind, ViewGeometryKey,
    };
    use seismic_lang::program::DeviceId;

    let device = open_cpu_device();
    let scope = Ledgers::isolated();
    let _owner = scope.changes().own();
    let t0 = Instant::now();
    let s0 = Sample::scripted(scope.changes(), host_sample_at(t0, 16 * GIB, 12 * GIB, NO_LAG));
    let (ledgers, _) = DeviceLedgers::open_in(&scope, &device, Arc::new(LoadShape { stores: Vec::new() }))
        .read(&device, &s0);
    let group = ledgers.store_group();
    let owner = ledgers.device().owner();
    let tag = CommittedKind::Arena.owner_tag(owner);

    // Verify `DeviceLedgers::read` propagated real `ConstraintId::HostRam` limit into the registry.
    assert!(
        scope.scope().fixture_registry().constraint_limit(&seismic::ConstraintId::HostRam).is_some(),
        "DeviceLedgers::read must propagate live ConstraintId::HostRam limit"
    );

    // Build a real arena-backed ComposedStepGraph with a 256 KiB workspace slot,
    // compiled with `Charges::none(&device)` (ZERO compile-entry spare!).
    const SLOT_BYTES: u64 = 256 * 1024;
    let f32_id = seismic::Element::f32().id();
    let mut builder = ComposedStepGraphBuilder::new();
    builder
        .add_scratch_slot(ScratchSlotSpec {
            id: ScratchSlotId(0),
            byte_len: SLOT_BYTES,
            align_bytes: 256,
            geometry: ViewGeometryKey {
                allocation_id: 901,
                slab_lease: None,
                byte_offset: 0,
                byte_len: SLOT_BYTES,
                repr: f32_id,
                shape: vec![(SLOT_BYTES / 4) as usize],
                strides: vec![1],
            },
        })
        .expect("add scratch slot");
    builder
        .add_node(StepLaunchNode {
            id: StepNodeId(0),
            name: "step_sync".to_owned(),
            device: DeviceId(0),
            predecessors: Vec::new(),
            pdl_eligible: false,
            kind: StepNodeKind::EventFence {
                event_id: 1,
                kind: EventOpKind::Barrier,
            },
            workload: seismic::kernel::NodeWorkloadMetrics::default(),
        })
        .expect("add node");
    let graph = builder.finalize().expect("finalize step graph");

    let mut plan = seismic::step::decoder::compile_arena_backed(
        graph,
        &seismic::Charges::none(&device),
    ).expect("compile step on its owning device");

    let make_actions = || {
        let mut actions = std::collections::HashMap::new();
        actions.insert(StepNodeId(0), StepNodeAction::ControlOp);
        actions
    };

    // 1. Tighten live shared `ConstraintId::HostRam` below 64 KiB -> refused BEFORE bind!
    scope.scope().fixture_registry().set_constraint_limit(seismic::ConstraintId::HostRam, Some(16 * 1024));
    let prepared = plan.prepare(make_actions()).expect("prepare succeeds without allocating");
    let outcome = group
        .changes()
        .change(|k| prepared.admit_residual(&group, tag, &k.claims()));
    match outcome {
        AdmitStepOutcome::Short(short) => {
            assert_eq!(
                short.constraint,
                Some(seismic::ConstraintId::HostRam),
                "must fail closed on tightened live HostRam constraint"
            );
        }
        _ => panic!("expected Short on tightened HostRam constraint"),
    }
    assert_eq!(plan.scratch_arena().capacity_bytes(), 0, "zero allocation on refused step");

    // 2. Lift constraint -> cold admission succeeds and binds strictly via admitted charges!
    scope.scope().fixture_registry().set_constraint_limit(seismic::ConstraintId::HostRam, Some(12 * GIB));
    let gens = BindingGenerations::default();
    let empty_meta = std::collections::HashMap::new();
    let run1 = plan
        .rebind_and_revalidate(None, gens.clone(), &empty_meta, None)
        .expect("revalidate cold");
    let prepared2 = plan.prepare(make_actions()).expect("prepare cold");
    let admitted = match group
        .changes()
        .change(|k| prepared2.admit_residual(&group, tag, &k.claims()))
    {
        AdmitStepOutcome::Admitted(step) => step,
        AdmitStepOutcome::Short(s) => panic!("expected Admitted after lifting constraint, got Short({s:?})"),
        AdmitStepOutcome::Pending(_) => panic!("unexpected Pending"),
    };
    let completion = admitted.execute_async(run1, None).expect("execute_async cold");
    completion.wait().expect("completion wait");
    assert!(
        plan.scratch_arena().capacity_bytes() >= 64 * 1024,
        "arena allocated strictly via admitted claim"
    );

    // 3. Warm reuse: 0 residual bytes, succeeds even if constraint is tightened to current held!
    let run2 = plan
        .rebind_and_revalidate(None, gens, &empty_meta, None)
        .expect("revalidate warm");
    let prepared3 = plan.prepare(make_actions()).expect("prepare warm");
    assert_eq!(prepared3.memory_layout().total_residual_bytes(), 0, "warm reuse has 0 residual bytes");
    let admitted2 = match group
        .changes()
        .change(|k| prepared3.admit_residual(&group, tag, &k.claims()))
    {
        AdmitStepOutcome::Admitted(step) => step,
        AdmitStepOutcome::Short(s) => panic!("expected warm Admitted, got Short({s:?})"),
        AdmitStepOutcome::Pending(_) => panic!("expected warm Admitted, got Pending"),
    };
    admitted2
        .execute_async(run2, None)
        .expect("execute_async warm")
        .wait()
        .expect("warm wait");
}

/// Astra `mffgws` #1 witness:
/// Shared discrete host aperture limit must convert ADDITIONAL `(available, excess)`
/// into an ABSOLUTE ceiling from lag-reconciled visible own backed bytes (`in_use()`):
/// - 80 MiB backed + 16 MiB additional available -> absolute limit 96 MiB -> 15 MiB new admits cleanly!
/// - Unbacked 10 MiB promise does NOT inflate `visible_own_backed` -> leaves 6 MiB, refuses 7 MiB.
/// - External snapback (`available = 0, excess = 10 MiB`) -> absolute limit 70 MiB -> refuses 1 MiB.
#[test]
fn aperture_absolute_limit_accounts_for_backed_unbacked_and_external_snapback() {
    use magnitude_executor::memory::ledger::{
        aperture_absolute_limit, AdmitIntent, AdmitOutcome, StoreRequirement,
    };

    let device = open_cpu_device();
    let scope = Ledgers::isolated();
    let _owner = scope.changes().own();
    let t0 = Instant::now();
    let s0 = Sample::scripted(scope.changes(), host_sample_at(t0, 16 * GIB, 12 * GIB, NO_LAG));
    let (ledgers, _) = DeviceLedgers::open_in(&scope, &device, Arc::new(LoadShape { stores: Vec::new() }))
        .read(&device, &s0);
    let host = ledgers.host();
    let owner = host.owner();
    let aperture_cid = seismic::ConstraintId::DiscreteHostAperture(
        seismic::PhysicalIdentity::Uuid([0xA5; 16]),
    );

    // 1. Hold and physically back 80 MiB under `aperture_cid`.
    let mut backed_req = StoreRequirement::committed(
        StoreIdentity::HostRam,
        CommittedKind::Load.owner_tag(owner),
        80 * MIB,
    );
    backed_req.constraints.insert(aperture_cid.clone());
    let backed = match host
        .change(|k| host.account().admit(&k.claims(), AdmitIntent::new(owner, vec![backed_req])))
    {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("80 MiB backed claim must admit"),
    };
    let entry = backed.claim(0).expect("claim 0").entry();
    let ch = entry.change();
    entry.take(&ch, 80 * MIB, Pageable).expect("back 80 MiB");
    drop(ch);

    // Fold a reading so `in_use()` reflects the 80 MiB backed bytes.
    let s1 = Sample::scripted(
        scope.changes(),
        host_sample_at(t0 + Duration::from_secs(1), 16 * GIB, 12 * GIB - 80 * MIB, NO_LAG),
    );
    let r1 = ledgers.read(&device, &s1);
    let visible_backed = r1.room_after(&ledgers).device.in_use();
    assert_eq!(visible_backed, 80 * MIB);

    // Report 16 MiB ADDITIONAL available -> absolute ceiling = 80 + 16 = 96 MiB.
    let abs_96 = aperture_absolute_limit(visible_backed, 16 * MIB, 0);
    assert_eq!(abs_96, 96 * MIB);
    scope.scope().fixture_registry().set_constraint_limit(aperture_cid.clone(), Some(abs_96));

    // 15 MiB new demand MUST admit cleanly (80 + 15 = 95 <= 96 MiB)!
    let mut req_15 = StoreRequirement::committed(
        StoreIdentity::HostRam,
        CommittedKind::Upload.owner_tag(owner),
        15 * MIB,
    );
    req_15.constraints.insert(aperture_cid.clone());
    let claim_15 = match host
        .change(|k| host.account().admit(&k.claims(), AdmitIntent::new(owner, vec![req_15])))
    {
        AdmitOutcome::Admitted(g) => g,
        AdmitOutcome::Short(s) => panic!("15 MiB must fit in 96 MiB absolute ceiling (80 backed + 16 avail), got Short({s:?})"),
        AdmitOutcome::Pending(_) => panic!("unexpected Pending"),
    };
    drop(claim_15);

    // 2. Unbacked 10 MiB promise: `visible_backed` is STILL 80 MiB, so `available = 16 MiB`
    //    still yields 96 MiB ceiling; 6 MiB fits (80 + 10 + 6 = 96), 7 MiB is refused!
    let mut unbacked_10 = StoreRequirement::committed(
        StoreIdentity::HostRam,
        CommittedKind::Upload.owner_tag(owner),
        10 * MIB,
    );
    unbacked_10.constraints.insert(aperture_cid.clone());
    let _unbacked = match host
        .change(|k| host.account().admit(&k.claims(), AdmitIntent::new(owner, vec![unbacked_10])))
    {
        AdmitOutcome::Admitted(g) => g,
        _ => panic!("10 MiB unbacked promise must admit"),
    };
    let mut req_7 = StoreRequirement::committed(
        StoreIdentity::HostRam,
        CommittedKind::Upload.owner_tag(owner),
        7 * MIB,
    );
    req_7.constraints.insert(aperture_cid.clone());
    match host.change(|k| host.account().admit(&k.claims(), AdmitIntent::new(owner, vec![req_7]))) {
        AdmitOutcome::Short(s) => assert_eq!(s.constraint, Some(aperture_cid.clone())),
        _ => panic!("7 MiB must be refused (80 + 10 + 7 = 97 > 96 MiB)"),
    }

    // 3. External snapback (`available = 0, excess = 10 MiB`) -> absolute limit = 70 MiB -> refuses 1 MiB!
    let abs_snapback = aperture_absolute_limit(visible_backed, 0, 10 * MIB);
    assert_eq!(abs_snapback, 70 * MIB);
    scope.scope().fixture_registry().set_constraint_limit(aperture_cid.clone(), Some(abs_snapback));
    let mut req_1 = StoreRequirement::committed(
        StoreIdentity::HostRam,
        CommittedKind::Upload.owner_tag(owner),
        1 * MIB,
    );
    req_1.constraints.insert(aperture_cid.clone());
    match host.change(|k| host.account().admit(&k.claims(), AdmitIntent::new(owner, vec![req_1]))) {
        AdmitOutcome::Short(s) => assert_eq!(s.constraint, Some(aperture_cid.clone())),
        _ => panic!("1 MiB must be refused under external snapback (held 90 > 70 MiB)"),
    }

    // Free synthetic backed bytes cleanly inside a change before drop.
    let ch = entry.change();
    entry.freed(&ch, 80 * MIB, Pageable);
    drop(ch);
}

/// Astra `m6ksmz` #1 witness:
/// Grouped two-store `AdmitIntent`: first store would reclaim via a backed
/// reclaimer, second store is impossible -> assert `Short` AND ZERO reclaim
/// callbacks fired on the first store!
#[test]
fn grouped_admit_invokes_zero_reclaim_on_first_store_when_second_store_is_impossible() {
    use magnitude_executor::memory::ledger::{
        AdmitIntent, AdmitOutcome, CacheReclaimer, ReclaimError, ReclaimOutcome, ReliefBoundary,
        StoreRequirement,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingReclaimer(Arc<AtomicUsize>);
    impl CacheReclaimer for CountingReclaimer {
        fn reclaim(&self, _need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            self.0.fetch_add(1, Ordering::SeqCst);
            Ok(ReclaimOutcome::AtFloor)
        }
    }

    let scope = Ledgers::isolated();
    let _owner = scope.changes().own();
    let owner = scope.scope().fixture_registry().mint_owner();
    let dev_store = StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([0x77; 16]));
    let host_store = StoreIdentity::HostRam;
    let group = scope.scope().fixture_registry().group([dev_store.clone(), host_store.clone()]);
    let dev = group.ledger(&dev_store).unwrap();
    let host = group.ledger(&host_store).unwrap();

    let t0 = Instant::now();
    let s = Sample::scripted(scope.changes(), host_sample_at(t0, 1 * GIB, 512 * MIB, NO_LAG));
    dev.read(s.at(), Reading::device(1 * GIB, 512 * MIB, NO_LAG));
    host.read(s.at(), Reading::device(1 * GIB, 128 * MIB, NO_LAG));

    // Put a backed cache entry on `dev_store` with a counting reclaimer.
    let calls = Arc::new(AtomicUsize::new(0));
    let reclaimer: Arc<dyn CacheReclaimer> = Arc::new(CountingReclaimer(calls.clone()));
    let _cached = dev
        .cache(
            CacheKind::GraphSlots.owner_tag(owner),
            CacheKind::GraphSlots.reclaim_class(),
            256 * MIB,
            &[],
            magnitude_executor::memory::ledger::Value::NONE,
            Reclaim::Backed(Arc::downgrade(&reclaimer)),
        )
        .expect("dev cache fits");

    // Request 400 MiB on `dev_store` (would need reclaim from 256 MiB free + 256 MiB cache)
    // AND 512 MiB on `host_store` (impossible: only 128 MiB free, 0 cache!).
    let intent = AdmitIntent::new(
        owner,
        vec![
            StoreRequirement::committed(dev_store, CommittedKind::Load.owner_tag(owner), 400 * MIB),
            StoreRequirement::committed(host_store.clone(), CommittedKind::Load.owner_tag(owner), 512 * MIB),
        ],
    );
    match group.changes().change(|k| group.admit(&k.claims(), intent)) {
        AdmitOutcome::Short(short) => assert_eq!(short.store, host_store),
        _ => panic!("expected Short on impossible second store"),
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        0,
        "first store's reclaimer must NOT be invoked when second store is impossible"
    );
}

/// Astra `m6ksmz` #2 witness:
/// Delayed fenced retirement beyond 60ms: `AdmitOutcome::Pending(wake)` releases
/// `Change`/locks before waiting on `wake.wait(...)`, does NOT abort on a 50ms
/// slice timeout, and resumes cleanly as soon as the background retirement frees
/// bytes!
#[test]
fn pending_retirement_waits_outside_change_past_60ms_and_resumes_cleanly() {
    use magnitude_executor::memory::ledger::{
        AdmitIntent, AdmitOutcome, CacheReclaimer, ReclaimError, ReclaimOutcome, ReliefBoundary,
        StoreRequirement,
    };
    use std::sync::atomic::{AtomicBool, Ordering};

    struct PendingOnceReclaimer(Arc<AtomicBool>);
    impl CacheReclaimer for PendingOnceReclaimer {
        fn reclaim(&self, _need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
            if !self.0.swap(true, Ordering::SeqCst) {
                Ok(ReclaimOutcome::Pending)
            } else {
                Ok(ReclaimOutcome::AtFloor)
            }
        }
    }

    let scope = Ledgers::isolated();
    let _owner = scope.changes().own();
    let owner = scope.scope().fixture_registry().mint_owner();
    let store = StoreIdentity::HostRam;
    let group = scope.scope().fixture_registry().group([store.clone()]);
    let host = group.ledger(&store).unwrap();

    let t0 = Instant::now();
    let s = Sample::scripted(scope.changes(), host_sample_at(t0, 1 * GIB, 256 * MIB, NO_LAG));
    host.read(s.at(), Reading::device(1 * GIB, 256 * MIB, NO_LAG));

    // Hold 200 MiB backed cache that reports `Pending` once, leaving 56 MiB free.
    let fired = Arc::new(AtomicBool::new(false));
    let reclaimer: Arc<dyn CacheReclaimer> = Arc::new(PendingOnceReclaimer(fired));
    let cached = host
        .cache(
            CacheKind::GraphSlots.owner_tag(owner),
            CacheKind::GraphSlots.reclaim_class(),
            200 * MIB,
            &[],
            magnitude_executor::memory::ledger::Value::NONE,
            Reclaim::Backed(Arc::downgrade(&reclaimer)),
        )
        .expect("cache fits");
    let entry = cached.entry();
    let ch = entry.change();
    entry.take(&ch, 200 * MIB, Pageable).expect("take 200 MiB");
    drop(ch);

    // Ask for 200 MiB -> returns `Pending(wake)`!
    let intent = AdmitIntent::new(
        owner,
        vec![StoreRequirement::committed(
            store,
            CommittedKind::Load.owner_tag(owner),
            200 * MIB,
        )],
    );
    let wake = match group.changes().change(|k| group.admit(&k.claims(), intent.clone())) {
        AdmitOutcome::Pending(w) => w,
        _ => panic!("expected Pending(wake)"),
    };

    // Spawn a background thread that sleeps 75ms (> 60ms!) and then retires `cached`.
    let retired_at = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(75));
        let ch = entry.change();
        entry.freed(&ch, 200 * MIB, Pageable);
        drop(ch);
        drop(cached);
    });

    // Wait strictly outside `Change` using 50ms slices (must cross the 50ms boundary
    // without aborting, then wake cleanly at ~75ms!).
    let start = Instant::now();
    while !wake.wait(Duration::from_millis(50)) {}
    assert!(
        start.elapsed() >= Duration::from_millis(60),
        "must have waited for real ~75ms retirement"
    );
    retired_at.join().expect("retirement thread");

    // Re-attempt admission -> succeeds cleanly now!
    match group.changes().change(|k| group.admit(&k.claims(), intent)) {
        AdmitOutcome::Admitted(claim) => assert_eq!(claim.total_bytes(), 200 * MIB),
        _ => panic!("expected Admitted after retirement"),
    }
}

/// Regression witness for `rtx3090` `6f38ec` (`failed to qualify attention ...
/// 17825792 bytes; 0 bytes available`):
/// `Held::allocate_pair` charges surviving program storage (`AttestedPrograms::DEVICE_BYTES` = 4 B)
/// and transient qualification fixtures (`16 MiB`) against their own bounded claims under a single
/// `Changes` lock without deadlock, refusing overruns on the 4 B claim and releasing the transient
/// qualification reservation on drop while keeping the surviving owner intact.
#[test]
fn held_allocate_pair_separates_surviving_program_owner_from_transient_qualification() {
    use magnitude_executor::memory::ClaimDemand;
    use magnitude_executor::AttestedPrograms;
    use seismic::{Element, Tensor};

    let device = open_cpu_device();
    let scope = Ledgers::isolated();
    let _owner = scope.changes().own();
    let t0 = Instant::now();
    let s0 = Sample::scripted(scope.changes(), host_sample_at(t0, 16 * GIB, 12 * GIB, NO_LAG));
    let (ledgers, reading) = DeviceLedgers::open_in(&scope, &device, Arc::new(LoadShape { stores: Vec::new() }))
        .read(&device, &s0);

    let programs_bytes = device.backing_bytes_for_allocation(AttestedPrograms::DEVICE_BYTES);
    let mut programs_claim = ledgers
        .changes()
        .change(|k| {
            ledgers.claim_at(
                &k.claims(),
                &reading,
                &device,
                CommittedKind::Load,
                ClaimDemand {
                    device: programs_bytes,
                    ..ClaimDemand::default()
                },
            )
        })
        .expect("block-rounded programs_claim fits");
    let mut qualification_claim = ledgers
        .changes()
        .change(|k| {
            ledgers.claim_at(
                &k.claims(),
                &reading,
                &device,
                CommittedKind::Qualification,
                ClaimDemand {
                    device: 32 * MIB,
                    ..ClaimDemand::default()
                },
            )
        })
        .expect("32 MiB qualification_claim fits");

    let committed_with_qual = ledgers.host().estimate().committed();
    assert!(committed_with_qual >= 32 * MIB + programs_bytes);

    let owner_tensor = programs_claim.allocate_pair(
        &mut qualification_claim,
        &device,
        |programs_charges, qualification_charges| {
            // 1. Allocating a 16 MiB fixture on `programs_charges` (single-slab cap) MUST fail.
            let overrun = Tensor::zeros(programs_charges, Element::f32(), &[4 * 1024 * 1024]);
            assert!(
                overrun.is_err(),
                "16 MiB allocation on single-slab programs_claim must be refused"
            );

            // 2. Surviving 4-byte owner tensor fits on `programs_charges`.
            let owner = Tensor::zeros(programs_charges, Element::u32(), &[1])
                .expect("4-byte owner fits block-rounded programs_claim");

            // 3. Transient 20 MiB qualification fixture fits on `qualification_charges`;
            //    while it is live, a CONCURRENT second 20 MiB allocation MUST fail (proving
            //    the 32 MiB bound is enforced, not unbounded!). After dropping fixture 1,
            //    a sequential second 20 MiB fixture MUST succeed (reusable_peak = true —
            //    freeing fixture 1 must NOT shrink the 32 MiB peak budget to 12 MiB!
            //    Regression witness for `rtx3090` `886995`).
            let transient_fixture_1 =
                Tensor::zeros(qualification_charges, Element::f32(), &[5 * 1024 * 1024])
                    .expect("first 20 MiB transient fixture fits 32 MiB qualification_claim");
            let concurrent_overrun =
                Tensor::zeros(qualification_charges, Element::f32(), &[5 * 1024 * 1024]);
            assert!(
                concurrent_overrun.is_err(),
                "concurrent 20 MiB + 20 MiB = 40 MiB must be refused inside 32 MiB qualification_claim"
            );
            drop(transient_fixture_1);
            let transient_fixture_2 =
                Tensor::zeros(qualification_charges, Element::f32(), &[5 * 1024 * 1024])
                    .expect("second sequential 20 MiB fixture must reuse the 32 MiB peak claim");
            drop(transient_fixture_2);

            owner
        },
    );

    // Dropping `qualification_claim` frees the 32 MiB transient reservation while
    // `programs_claim` still holds the surviving owner slab.
    drop(qualification_claim);
    let committed_after_qual = ledgers.host().estimate().committed();
    assert!(
        committed_after_qual < committed_with_qual,
        "dropping qualification_claim must release transient qualification bytes"
    );
    assert_eq!(programs_claim.bytes_in(&StoreIdentity::HostRam), programs_bytes);
    drop(owner_tensor);
    drop(programs_claim);
}

/// Runtime allocation and placement must use the same physical expert tiles.
/// At 32 rows and top-8 each of the 256 choices can hit a different expert.
#[test]
fn routed_grouped_allocation_matches_the_priced_tile_height() {
    use magnitude_executor::programs::decoder::routed_group_max_blocks;
    let blocks = routed_group_max_blocks(32, 8, 256);
    let tile = magnitude_cost_model::ROUTED_TILE_ROWS;
    assert_eq!(blocks, 256);
    assert_eq!(blocks * tile * 2048 * 2, 16 * 1024 * 1024);
    // One expert puts one choice per row in its tile. Probe both sides
    // of the boundary to detect any disagreement with the allocation bound.
    assert_eq!(routed_group_max_blocks(tile as usize, 1, 1), 1);
    assert_eq!(routed_group_max_blocks(tile as usize + 1, 1, 1), 2);
}

#[test]
fn witness_16_metal_state_table_pricing_and_sharded_startup_no_double_count() {
    use magnitude_executor::{
        price_table_allocations, startup_state_bytes_with_priced_tables,
    };
    let metal_page = 16_384u64;
    let metal_round = |bytes: u64| {
        if bytes == 0 {
            0
        } else {
            bytes.div_ceil(metal_page) * metal_page
        }
    };

    // Two non-16KiB-aligned tables whose sum is an exact multiple of 16 KiB
    // (4_096 + 4_091_904 = 4_096_000 = 250 * 16_384).
    let topology = seismic::fixtures::recorded::m4_pro();
    let metal = topology.executors().iter()
        .find(|executor| executor.backend() == seismic::BackendName::Metal)
        .unwrap();
    let target_allocs = [4_096u64, 4_091_904u64];
    let target_logical_sum: u64 = target_allocs.iter().sum();
    assert_eq!(target_logical_sum, 4_096_000);
    // Old single-sum rounding under-priced by one 16 KiB Metal page:
    assert_eq!(
        price_table_allocations(metal, &[target_logical_sum], metal_round)
            .unwrap(),
        4_096_000
    );
    // Per-allocation pricing rounds each SlabStore table independently:
    assert_eq!(
        price_table_allocations(metal, &target_allocs, metal_round).unwrap(),
        4_112_384
    );

    // Optional head table (8_192 -> 16_384) + absent granule (65_536) + request_slot (2 MiB):
    let all_allocs = [4_096u64, 4_091_904u64, 8_192u64];
    let all_logical_tables: u64 = all_allocs.iter().sum();
    let all_priced_tables =
        price_table_allocations(metal, &all_allocs, metal_round).unwrap();
    assert_eq!(all_priced_tables, 4_112_384 + 16_384);

    let logical_startup = (2 << 20) + all_logical_tables + 65_536;
    let priced_startup = startup_state_bytes_with_priced_tables(
        logical_startup,
        metal,
        &all_allocs,
        metal_round,
    )
    .unwrap();
    let rounding_delta = all_priced_tables - all_logical_tables;
    assert_eq!(priced_startup - logical_startup, rounding_delta);
    assert_eq!(
        rounding_delta,
        (16_384 - 4_096) + (4_096_000 - 4_091_904) + (16_384 - 8_192)
    );
}

#[test]
fn witness_17_warmup_request_id_tag_roundtrip_and_serving_issuer_exhaustion() {
    use magnitude_executor::memory::ledger::CommittedKind;
    use magnitude_executor::memory::{next_serving_request_id, WARMUP_REQUEST_ID};

    let owner = seismic_memory::ledger::Ledgers::new().mint_owner();
    let warmup_tag = CommittedKind::Request(WARMUP_REQUEST_ID).owner_tag(owner);
    assert_eq!(
        CommittedKind::from_owner_tag(warmup_tag),
        Some(CommittedKind::Request(WARMUP_REQUEST_ID))
    );

    // Last legal serving RequestId (`WARMUP_REQUEST_ID.0 - 1`) is issued and roundtrips;
    // the next call at `WARMUP_REQUEST_ID.0` fails closed (`None`) without colliding.
    let mut counter = WARMUP_REQUEST_ID.0 - 1;
    let last_legal = next_serving_request_id(&mut counter).expect("last legal serving ID");
    assert_eq!(last_legal.0, WARMUP_REQUEST_ID.0 - 1);
    let last_tag = CommittedKind::Request(last_legal).owner_tag(owner);
    assert_eq!(
        CommittedKind::from_owner_tag(last_tag),
        Some(CommittedKind::Request(last_legal))
    );
    assert_ne!(last_tag, warmup_tag);
    assert_eq!(next_serving_request_id(&mut counter), None);
    assert_eq!(counter, WARMUP_REQUEST_ID.0);
}

/// Qwen4-like discrete CUDA tiered bank reconciliation witness (4 routed MoE layers,
/// 256 experts, top-8): verifies that `ExpertBankPlan` accounts for every host-pinned
/// `Words`/`Shared` allocation `ExpertBank::open` creates (`layout`, `floor`,
/// `DeviceTableMirror`, and host `SlabTensor` address tables), rounded identically to
/// `seismic::memory::host_page()`, and that `storage_demand`, `charges`,
/// `storage_demand_at`, and `target_weight_demand` reconcile with zero drift.
#[test]
fn qwen4_cuda_tiered_host_page_and_storage_reconciliation() {
    use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
    use magnitude_artifacts::{
        ArtifactIdentity, ComponentFile, ComponentManifest, PackageIdentity, PackageManifest,
    };
    use magnitude_executor::memory::ClaimDemand;
    use magnitude_executor::{
        resident_layout, BankSubstrate, ComponentSelection, ExecutionPath, HostTier,
        ModelLoadPlan, PlannedMethod, ResourceLimits,
    };
    use magnitude_family_contracts::{
        ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks, Block,
        Decoder, EmbeddingScale, EntryForm, ExitForm, ExitNorm, ExpertSelection, FamilyId,
        FeedForwardUp, GateFunction, HeadNorm, HistoryRows, HistorySource, InputNorm,
        InputSemantics, MediaRowAttention, ModelDefinition, Operator, OutputForm, OutputProjection,
        ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm, Rotary,
        RouteNormalization, RoutedFfn, Router, RouterInput, RowProducer, RowRounding,
        ScoreFunction, Sublayer, TokenDomain, ValueNorm, ValueSource, WeightDescriptor,
    };

    const HIDDEN: u64 = 128;
    const WIDTH: u64 = 64;
    const FEATURES: u64 = 128;
    const VOCABULARY: u64 = 256;
    const EXPERTS: u64 = 256;
    const SELECTED: u64 = 8;
    const LAYERS: u64 = 4;

    let desc = |name: &str, shape: &[u64]| WeightDescriptor::stored(name, shape);
    let rms = |name: &str, width| RmsNorm {
        weight: desc(name, &[width]),
        epsilon: 1e-6,
    };
    let identity = PackageIdentity {
        target: ArtifactIdentity([7; 32]),
        projector: None,
    };
    let mut tensors: Vec<TensorDescriptor> = Vec::new();
    let mut push_tensor = |name: &str, shape: &[u64], encoding: Encoding| {
        let elements: u64 = shape.iter().product();
        let byte_len = match encoding {
            Encoding::F32 => elements * 4,
            Encoding::BF16 => elements * 2,
            Encoding::Q8_0 => (elements / 32) * 34,
            _ => elements * 2,
        };
        tensors.push(TensorDescriptor {
            name: name.to_owned(),
            shape: shape.to_vec(),
            encoding,
            offset: 0,
            nbytes: byte_len,
        });
    };

    push_tensor("embedding", &[VOCABULARY, HIDDEN], Encoding::BF16);
    push_tensor("output_norm", &[HIDDEN], Encoding::F32);
    push_tensor("output", &[VOCABULARY, HIDDEN], Encoding::BF16);

    let mut blocks = Vec::new();
    for block in 0..LAYERS {
        let n = |part: &str| format!("blk.{block}.{part}");
        push_tensor(&n("attn_norm"), &[HIDDEN], Encoding::F32);
        push_tensor(&n("qg"), &[2 * 2 * WIDTH, HIDDEN], Encoding::BF16);
        push_tensor(&n("qn"), &[WIDTH], Encoding::F32);
        push_tensor(&n("k"), &[WIDTH, HIDDEN], Encoding::BF16);
        push_tensor(&n("kn"), &[WIDTH], Encoding::F32);
        push_tensor(&n("v"), &[WIDTH, HIDDEN], Encoding::BF16);
        push_tensor(&n("o"), &[HIDDEN, 2 * WIDTH], Encoding::BF16);
        push_tensor(&n("ffn_norm"), &[HIDDEN], Encoding::F32);
        push_tensor(&n("ffn_gate_inp"), &[EXPERTS, HIDDEN], Encoding::F32);
        push_tensor(&n("ffn_gate_exps"), &[EXPERTS, FEATURES, HIDDEN], Encoding::Q8_0);
        push_tensor(&n("ffn_up_exps"), &[EXPERTS, FEATURES, HIDDEN], Encoding::Q8_0);
        push_tensor(&n("ffn_down_exps"), &[EXPERTS, HIDDEN, FEATURES], Encoding::Q8_0);

        let attention = Attention {
            heads: 2,
            kv_heads: 1,
            width: WIDTH,
            query: QueryProjection::Full(desc(&n("qg"), &[2 * 2 * WIDTH, HIDDEN])),
            query_keys: QueryKeys::Direct,
            gate: AttentionGate::Interleaved {
                function: GateFunction::Sigmoid,
            },
            query_norm: HeadNorm::Rms(rms(&n("qn"), WIDTH)),
            history: vec![HistorySource::visible(HistoryRows::Own(RowProducer::Projected(
                ProjectedRows {
                    key: desc(&n("k"), &[WIDTH, HIDDEN]),
                    value: ValueSource::Projected(desc(&n("v"), &[WIDTH, HIDDEN])),
                    key_norm: HeadNorm::Rms(rms(&n("kn"), WIDTH)),
                    value_norm: ValueNorm::None,
                    key_conv: None,
                    value_conv: None,
                    domain: TokenDomain::Token,
                    rounding: RowRounding::None,
                },
            )))],
            rotary: Rotary::Interleaved {
                width: WIDTH / 2,
                base: 10_000.0,
                sections: vec![WIDTH / 4],
                axis_pattern: vec![0],
            },
            relative_bias: None,
            scale: 1.0 / (WIDTH as f64).sqrt(),
            log_scale: None,
            media_rows: MediaRowAttention::Causal,
            sinks: AttentionSinks::None,
            output: OutputProjection::Full(desc(&n("o"), &[HIDDEN, 2 * WIDTH])),
        };
        let routed = RoutedFfn {
            experts: EXPERTS,
            selected: SELECTED,
            intermediate: FEATURES,
            router: Router {
                weight: desc(&n("ffn_gate_inp"), &[EXPERTS, HIDDEN]),
                input: RouterInput::Operator,
                score: ScoreFunction::Softmax,
                selection: ExpertSelection::TopK { bias: None },
                media_bias: None,
                normalization: RouteNormalization::Sum,
                scale: 1.0,
            },
            expert_up: FeedForwardUp::Gated {
                activation: ActivationFunction::Silu,
                limit: None,
                gate: desc(&n("ffn_gate_exps"), &[EXPERTS, FEATURES, HIDDEN]),
                up: desc(&n("ffn_up_exps"), &[EXPERTS, FEATURES, HIDDEN]),
            },
            expert_down: desc(&n("ffn_down_exps"), &[EXPERTS, HIDDEN, FEATURES]),
            expert_scale: None,
            expert_output_norm: None,
            input_basis: None,
            latent: None,
            shared: None,
        };
        blocks.push(Block {
            transition: None,
            sublayers: vec![
                Sublayer {
                    input: InputNorm::Rms(rms(&n("attn_norm"), HIDDEN)),
                    op: Operator::Attention(Box::new(attention)),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
                Sublayer {
                    input: InputNorm::Rms(rms(&n("ffn_norm"), HIDDEN)),
                    op: Operator::RoutedFfn(Box::new(routed)),
                    post_conv: None,
                    output: OutputForm::Residual,
                },
            ],
        });
    }

    let definition = ModelDefinition {
        family: FamilyId("qwen4-cuda-reconcile-fixture".into()),
        artifact_identity: identity,
        inputs: InputSemantics { coordinate_axes: 1 },
        decoder: Decoder {
            activation_dtype: ActivationDType::BF16,
            hidden: HIDDEN,
            vocabulary: VOCABULARY,
            context_limit: 128,
            residual: ResidualForm::Single,
            entry: EntryForm {
                embedding: desc("embedding", &[VOCABULARY, HIDDEN]),
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks,
            exit: ExitForm {
                norm: ExitNorm::Rms(rms("output_norm", HIDDEN)),
                output: desc("output", &[VOCABULARY, HIDDEN]),
                unpadded_vocabulary: None,
                softcap: None,
            },
        },
        head: None,
        vision: None,
        draft: None,
    };
    let manifest = PackageManifest {
        identity,
        target: ComponentManifest {
            identity: identity.target,
            files: vec![ComponentFile {
                path: "qwen4-fixture.gguf".into(),
                size: 0,
            }],
            tensors,
        },
        projector: None,
        draft: None,
    };
    let limits = ResourceLimits {
        max_launch_rows: 512,
        max_prefill_rows: 512,
        max_launch_slots: 8,
        max_selected_rows: 8,
        max_drafting_slots: 8,
        exported_logits_rows: 0,
        max_images_per_request: 1,
        max_image_cells: 0,
        lookahead: true,
        chain_capacity: std::num::NonZeroUsize::MIN,
        conversations: std::num::NonZeroUsize::MIN,
    };
    let resident = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        resident_layout(ExecutionPath::Native, BackendName::Cuda),
        PlannedMethod::Plain,
        limits,
    )
    .expect("derive qwen4-like CUDA load plan");
    let substrate = BankSubstrate::new(
        BackendName::Cuda,
        seismic::NativeAllocations::EXACT,
        HostTier::Linked,
    );
    let flights = limits.flights();
    let floor = resident
        .bank_floor(&definition, 1, flights, substrate)
        .expect("qwen4 CUDA bank floor");
    let load = resident
        .with_expert_bank(&definition, floor, None, 1, flights, substrate)
        .expect("qwen4 CUDA tiered bank plan");
    let bank = load.expert_bank().expect("streamed expert bank present");

    let page = seismic::memory::host_page().expect("host_page");
    assert!(bank.uses_cuda_prefill_conversion());
    // The physical address tables cover exactly the directory's records.
    let table_bytes = bank.slab_table_device_allocations().unwrap();
    assert_eq!(table_bytes.len(), bank.groups().len());
    for (index, &bytes) in table_bytes.iter().enumerate() {
        let entries = bank.regions(index).len() as u64 * bank.records(index);
        assert_eq!(bytes, seismic::record_table_bytes(entries).unwrap());
    }

    // Every host-pinned demand (`bank.storage_demand().shared`, `slab_table_demand().host`,
    //    `load.target_weight_demand().shared`) is an exact multiple of `host_page()`.
    let storage = bank.storage_demand().expect("bank storage_demand");
    let slab_tables = bank.slab_table_demand().expect("slab_table_demand");
    assert_eq!(
        storage.shared % page,
        0,
        "bank storage_demand.shared ({}) must be a multiple of host_page ({page})",
        storage.shared
    );
    assert_eq!(
        slab_tables.host % page,
        0,
        "bank slab_table_demand.host ({}) must be a multiple of host_page ({page})",
        slab_tables.host
    );
    let target_weights = load.target_weight_demand().expect("target_weight_demand");
    assert_eq!(
        target_weights.shared % page,
        0,
        "target_weight_demand.shared ({}) must be a multiple of host_page ({page})",
        target_weights.shared
    );

    // `charges()` sum and `storage_demand_at(slots, places, paths)` reconcile bit-for-bit.
    let charges_sum = bank
        .charges()
        .expect("bank charges")
        .into_iter()
        .try_fold(ClaimDemand::default(), |acc, (_, d)| acc.checked_plus(d))
        .expect("sum bank charges");
    assert_eq!(
        charges_sum, storage,
        "ExpertBankPlan::charges() must reconcile bit-for-bit with storage_demand()"
    );
    let at_current = bank
        .storage_demand_at(bank.slots, bank.places, bank.paths)
        .expect("storage_demand_at current");
    assert_eq!(
        at_current, storage,
        "storage_demand_at(slots, places, paths) must reconcile bit-for-bit with storage_demand()"
    );
}

/// Witness 19: Streamed table (`DeviceTable` / `StoredTable`) logical residency
/// bytes vs physical host-page ledger demand.
///
/// Reproduces the RTX 3090 `token_embd.weight` `+8056 B` overcharge class:
/// - `ModelLoadPlan::weight_storage_bytes(weight)` MUST return the exact unrounded
///   logical allocation bytes matching `ResidentWeight::storage_bytes()` bit-for-bit
///   (zero tolerance, zero host-page overcharge).
/// - `ModelLoadPlan::target_weight_demand().shared` MUST round each unique
///   host-shared allocation (`directory`, `slot_table`,
///   unbanked `StoredTable` slots) once to `host_page()`, so `MemoryLedger` claims
///   match `HostMapped` / `HostPinned` backing with 0 shortfall.
#[test]
fn witness_19_stored_table_residency_exact_match_and_host_page_reconciliation() {
    use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
    use magnitude_artifacts::{
        ArtifactIdentity, ComponentFile, ComponentManifest, PackageIdentity, PackageManifest,
    };
    use magnitude_executor::{
        resident_layout, BankSubstrate, ComponentSelection, ExecutionPath, HostTier,
        ModelLoadPlan, PlannedMethod, ResourceLimits,
    };
    use magnitude_family_contracts::{
        ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks, Block,
        Decoder, EmbeddingScale, EntryForm, ExitForm, ExitNorm, ExpertSelection, FamilyId,
        FeedForwardUp, GateFunction, HeadNorm, HistoryRows, HistorySource, InputNorm,
        InputSemantics, MediaRowAttention, ModelDefinition, Operator, OutputForm,
        OutputProjection, ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm,
        Rotary, RouteNormalization, RoutedFfn, Router, RouterInput, RowProducer, RowRounding,
        ScoreFunction, Sublayer, TokenDomain, ValueNorm, ValueSource, WeightDescriptor, WeightKind,
    };

    // Exact Qwen4-35B-A3B `token_embd.weight` row count (`248_320 > STREAMED_TABLE_ROWS`)
    // so `token_embd.weight` is planned as a streamed `DeviceTable` (`TableFill::Imported`).
    const HIDDEN: u64 = 128;
    const WIDTH: u64 = 64;
    const FEATURES: u64 = 128;
    const VOCABULARY: u64 = 248_320;
    const EXPERTS: u64 = 32;
    const SELECTED: u64 = 4;

    let desc = |name: &str, shape: &[u64]| WeightDescriptor::stored(name, shape);
    let rms = |name: &str, width| RmsNorm {
        weight: desc(name, &[width]),
        epsilon: 1e-6,
    };
    let identity = PackageIdentity {
        target: ArtifactIdentity([19; 32]),
        projector: None,
    };
    let mut tensors: Vec<TensorDescriptor> = Vec::new();
    let mut push_tensor = |name: &str, shape: &[u64], encoding: Encoding| {
        let elements: u64 = shape.iter().product();
        let byte_len = match encoding {
            Encoding::F32 => elements * 4,
            Encoding::BF16 => elements * 2,
            Encoding::Q8_0 => (elements / 32) * 34,
            _ => elements * 2,
        };
        tensors.push(TensorDescriptor {
            name: name.to_owned(),
            shape: shape.to_vec(),
            encoding,
            offset: 0,
            nbytes: byte_len,
        });
    };

    push_tensor("token_embd.weight", &[VOCABULARY, HIDDEN], Encoding::BF16);
    push_tensor("output_norm", &[HIDDEN], Encoding::F32);
    push_tensor("output", &[VOCABULARY, HIDDEN], Encoding::BF16);
    push_tensor("blk.0.attn_norm", &[HIDDEN], Encoding::F32);
    push_tensor("blk.0.qg", &[2 * 2 * WIDTH, HIDDEN], Encoding::BF16);
    push_tensor("blk.0.qn", &[WIDTH], Encoding::F32);
    push_tensor("blk.0.k", &[WIDTH, HIDDEN], Encoding::BF16);
    push_tensor("blk.0.kn", &[WIDTH], Encoding::F32);
    push_tensor("blk.0.v", &[WIDTH, HIDDEN], Encoding::BF16);
    push_tensor("blk.0.o", &[HIDDEN, 2 * WIDTH], Encoding::BF16);
    push_tensor("blk.0.ffn_norm", &[HIDDEN], Encoding::F32);
    push_tensor("blk.0.ffn_gate_inp", &[EXPERTS, HIDDEN], Encoding::F32);
    push_tensor("blk.0.ffn_gate_exps", &[EXPERTS, FEATURES, HIDDEN], Encoding::Q8_0);
    push_tensor("blk.0.ffn_up_exps", &[EXPERTS, FEATURES, HIDDEN], Encoding::Q8_0);
    push_tensor("blk.0.ffn_down_exps", &[EXPERTS, HIDDEN, FEATURES], Encoding::Q8_0);

    let attention = Attention {
        heads: 2,
        kv_heads: 1,
        width: WIDTH,
        query: QueryProjection::Full(desc("blk.0.qg", &[2 * 2 * WIDTH, HIDDEN])),
        query_keys: QueryKeys::Direct,
        gate: AttentionGate::Interleaved {
            function: GateFunction::Sigmoid,
        },
        query_norm: HeadNorm::Rms(rms("blk.0.qn", WIDTH)),
        history: vec![HistorySource::visible(HistoryRows::Own(RowProducer::Projected(
            ProjectedRows {
                key: desc("blk.0.k", &[WIDTH, HIDDEN]),
                value: ValueSource::Projected(desc("blk.0.v", &[WIDTH, HIDDEN])),
                key_norm: HeadNorm::Rms(rms("blk.0.kn", WIDTH)),
                value_norm: ValueNorm::None,
                key_conv: None,
                value_conv: None,
                domain: TokenDomain::Token,
                rounding: RowRounding::None,
            },
        )))],
        rotary: Rotary::Interleaved {
            width: WIDTH / 2,
            base: 10_000.0,
            sections: vec![WIDTH / 4],
            axis_pattern: vec![0],
        },
        relative_bias: None,
        scale: 1.0 / (WIDTH as f64).sqrt(),
        log_scale: None,
        media_rows: MediaRowAttention::Causal,
        sinks: AttentionSinks::None,
        output: OutputProjection::Full(desc("blk.0.o", &[HIDDEN, 2 * WIDTH])),
    };
    let routed = RoutedFfn {
        experts: EXPERTS,
        selected: SELECTED,
        intermediate: FEATURES,
        router: Router {
            weight: desc("blk.0.ffn_gate_inp", &[EXPERTS, HIDDEN]),
            input: RouterInput::Operator,
            score: ScoreFunction::Softmax,
            selection: ExpertSelection::TopK { bias: None },
            media_bias: None,
            normalization: RouteNormalization::Sum,
            scale: 1.0,
        },
        expert_up: FeedForwardUp::Gated {
            activation: ActivationFunction::Silu,
            limit: None,
            gate: desc("blk.0.ffn_gate_exps", &[EXPERTS, FEATURES, HIDDEN]),
            up: desc("blk.0.ffn_up_exps", &[EXPERTS, FEATURES, HIDDEN]),
        },
        expert_down: desc("blk.0.ffn_down_exps", &[EXPERTS, HIDDEN, FEATURES]),
        expert_scale: None,
        expert_output_norm: None,
        input_basis: None,
        latent: None,
        shared: None,
    };

    let definition = ModelDefinition {
        family: FamilyId("qwen4-streamed-table-reconcile-fixture".into()),
        artifact_identity: identity,
        inputs: InputSemantics { coordinate_axes: 1 },
        decoder: Decoder {
            activation_dtype: ActivationDType::BF16,
            hidden: HIDDEN,
            vocabulary: VOCABULARY,
            context_limit: 128,
            residual: ResidualForm::Single,
            entry: EntryForm {
                embedding: desc("token_embd.weight", &[VOCABULARY, HIDDEN]),
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks: vec![Block {
                transition: None,
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::Rms(rms("blk.0.attn_norm", HIDDEN)),
                        op: Operator::Attention(Box::new(attention)),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                    Sublayer {
                        input: InputNorm::Rms(rms("blk.0.ffn_norm", HIDDEN)),
                        op: Operator::RoutedFfn(Box::new(routed)),
                        post_conv: None,
                        output: OutputForm::Residual,
                    },
                ],
            }],
            exit: ExitForm {
                norm: ExitNorm::Rms(rms("output_norm", HIDDEN)),
                output: desc("output", &[VOCABULARY, HIDDEN]),
                unpadded_vocabulary: None,
                softcap: None,
            },
        },
        head: None,
        vision: None,
        draft: None,
    };
    let manifest = PackageManifest {
        identity,
        target: ComponentManifest {
            identity: identity.target,
            files: vec![ComponentFile {
                path: "qwen4-streamed-table.gguf".into(),
                size: 0,
            }],
            tensors,
        },
        projector: None,
        draft: None,
    };
    let limits = ResourceLimits {
        max_launch_rows: 512,
        max_prefill_rows: 512,
        max_launch_slots: 8,
        max_selected_rows: 8,
        max_drafting_slots: 8,
        exported_logits_rows: 0,
        max_images_per_request: 1,
        max_image_cells: 0,
        lookahead: true,
        chain_capacity: std::num::NonZeroUsize::MIN,
        conversations: std::num::NonZeroUsize::MIN,
    };

    let resident = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        resident_layout(ExecutionPath::Native, BackendName::Cuda),
        PlannedMethod::Plain,
        limits,
    )
    .expect("derive streamed-table CUDA load plan");
    let substrate = BankSubstrate::new(
        BackendName::Cuda,
        seismic::NativeAllocations::EXACT,
        HostTier::Linked,
    );
    let flights = limits.flights();
    let floor = resident
        .bank_floor(&definition, 1, flights, substrate)
        .expect("CUDA bank floor");
    let banked = resident
        .with_expert_bank(&definition, floor, None, 1, flights, substrate)
        .expect("CUDA banked load");

    let page = seismic::memory::host_page().expect("host_page");
    // Imported rows bind physical indices and hold no host-mapped
    // directory or landing storage.
    let embd = banked
        .target()
        .iter()
        .find(|w| w.role.kind == WeightKind::Embedding)
        .expect("embedding weight present");
    assert!(
        embd.streamed().is_some() && !embd.stored_in_slots(),
        "token_embd.weight must be a streamed DeviceTable"
    );
    let [embd_dir, embd_stage] =
        embd.streamed_bytes().expect("embd streamed_bytes");
    let embd_device: u64 = banked
        .weight_device_allocations(embd)
        .expect("embd device allocations")
        .into_iter()
        .sum();
    assert_eq!(embd_dir, 0);
    assert!(embd_stage > 0);
    let embd_expected_logical = embd_device;
    let embd_planned_logical = banked
        .weight_storage_bytes(embd)
        .expect("embd weight_storage_bytes");
    assert_eq!(
        embd_planned_logical, embd_expected_logical,
        "streamed DeviceTable token_embd.weight weight_storage_bytes must match exact unrounded logical bytes (no +8056 B host_page overcharge)"
    );
    // 2. Physical `target_weight_demand().shared` remains an exact multiple of `host_page()`.
    let demand = banked
        .target_weight_demand()
        .expect("target_weight_demand");
    assert_eq!(
        demand.shared % page,
        0,
        "target_weight_demand.shared ({}) must remain an exact multiple of host_page ({page})",
        demand.shared
    );
}





