//! A reading as the ledger estimated it, and the estimate every decision reads.

use std::time::{Duration, Instant};

use crate::memory::headroom::{
    LiveIncrementalInput, StoreHeadroom, StoreHeadroomInput, StoreReserveKind, StoreReservePolicy,
};
use crate::memory::shortage;
use crate::memory::supply::{Ceiling, HostGrant, Observed, Reading};

use super::changes::Sampled;
use super::state::{FoldedReading, State};
use super::vocabulary::{CacheKind, Value};

/// Derive `(peak_hold, peak_half_life)` directly from the store's measured
/// competing-process pulse interval (`others_interval`) and OS counter lag
/// (`lag`): holds flat across 2 full pulse intervals so recurring OS UMA
/// pulses never oscillate, then decays smoothly with a 3× hold half-life.
fn peak_decay_window(others_interval: Option<Duration>, lag: seismic::Lag) -> (Duration, Duration) {
    let base = others_interval
        .unwrap_or_else(|| lag.release.max(lag.growth))
        .max(Duration::from_secs(1));
    let hold = base.saturating_mul(2);
    let half_life = hold.saturating_mul(3);
    (hold, half_life)
}

#[cfg(test)]
mod m5_estimate_derivation_tests {
    use super::*;

    #[test]
    fn peak_decay_window_derives_from_others_interval() {
        let lag = seismic::Lag { release: Duration::from_secs(1), growth: Duration::from_secs(1) };
        let (hold, half_life) = peak_decay_window(Some(Duration::from_secs(4)), lag);
        assert_eq!(hold, Duration::from_secs(8));
        assert_eq!(half_life, Duration::from_secs(24));
    }

    #[test]
    fn update_peak_decays_through_small_jitter_while_holding_commensurate_pulses() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let t0 = Instant::now();
        let hold = Duration::from_secs(2);
        let half_life = Duration::from_secs(6);
        let floor = 4096;

        // Large 2 GiB contention spike sets peak_rise = 2 GiB.
        let (p0, at0) = update_peak(None, 2 * GIB, t0, false, false, hold, half_life, floor);
        assert_eq!(p0, 2 * GIB);

        // Continuous small WDDM/compositor jitter (2 MiB every 1s) must NOT
        // freeze peak_rise at 2 GiB: after hold (2s) + 3 half-lives (18s),
        // peak_rise decays smoothly to <= 256 MiB.
        let (mut p, mut at, mut prev_t) = (p0, at0, t0);
        for sec in 1..=20 {
            let now = t0 + Duration::from_secs(sec);
            let (next_p, next_at) = update_peak(Some((p, at, prev_t)), 2 * MIB, now, false, false, hold, half_life, floor);
            p = next_p;
            at = next_at;
            prev_t = now;
        }
        assert!(
            p <= 260 * MIB,
            "small 2 MiB jitter must not freeze 2 GiB peak_rise: still {p} bytes after 20s"
        );

        // Conversely, a recurring commensurate pulse (>= decayed / 2) refreshes
        // the hold timer so recurring multi-slot UMA pulses do not oscillate.
        let (p_rec, at_rec) = update_peak(
            Some((2 * GIB, t0, t0 + Duration::from_secs(1))),
            GIB,
            t0 + Duration::from_secs(2),
            false,
            false,
            hold,
            half_life,
            floor,
        );
        assert_eq!(p_rec, 2 * GIB);
        assert_eq!(at_rec, t0 + Duration::from_secs(2));
    }

    /// Issue #413 (Bug B1): when WDDM snaps `DXGI.Budget` back downward mid-grow
    /// (e.g. `15.76 GB -> 14.72 GB`), `live_wddm_bank_headroom` immediately drops
    /// below `delta` with 0 overshoot slots, while allowing growth when live
    /// headroom genuinely exceeds `wddm_local_cache_reserve(live_budget) + guarantee`.
    #[test]
    fn live_wddm_bank_headroom_stops_immediately_on_dxgi_budget_snapback() {
        use crate::memory::ledger::{CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, Sample};
        use crate::memory::supply::DiscreteCacheReservePolicy;
        use std::sync::Arc;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let scope = Ledgers::new();
        let now = Instant::now();
        let host = seismic::HostSample {
            at: now,
            page_bytes: 4096,
            total: 64 * GIB,
            supply: seismic::Supply { free_beyond_target: (32 * GIB) as i64, clean_cache: 0, cold_reclaimable: 0 },
            reclaim_band: 0,
            counted: seismic::Counted { at: now, lag: Duration::ZERO },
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
        };
        let dxgi_bumped = 15_765_368_832u64;
        let dxgi_normal = 14_720_036_864u64;
        let sample = Sample::scripted(scope.changes(), host);
        let (ledgers, _) = DeviceLedgers::discrete_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(
                &sample,
                DeviceGrant::Own {
                    capacity: 16 * GIB,
                    free: dxgi_bumped,
                    cache_reserve: crate::memory::supply::wddm_local_cache_reserve(dxgi_bumped),
                    reserve_policy: DiscreteCacheReservePolicy::WddmLocal,
                },
            );
        let ledger = ledgers.device();
        let held = 13_850_000_000u64;
        let claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Load, held))
            .expect("claim fits bumped DXGI budget");
        ledger
            .change(|_| claim.entry().take(&claim.entry().change(), held, seismic::memory::Wiring::Pageable))
            .expect("backed");
        let est = ledger.estimate();
        assert!(est.is_wddm_local());
        let slot_delta = 68 * MIB;
        // While DXGI reports the bumped 15.76 GB budget (`left = 1.915 GB`),
        // `live_wddm_bank_headroom` admits growth (`1.915 GB - ~985 MB > 68 MiB`).
        let bumped_left = dxgi_bumped - held;
        assert!(
            est.live_wddm_bank_headroom(dxgi_bumped, bumped_left, 0) >= slot_delta,
            "must admit slot while live DXGI budget leaves margin above WDDM reserve"
        );
        // The instant WDDM snaps DXGI.Budget back to 14.72 GB (`left = 870 MB < ~920 MB reserve`),
        // `live_wddm_bank_headroom` drops to 0 (< slot_delta) with 0 overshoot slots.
        let snapped_left = dxgi_normal - held;
        assert_eq!(
            est.live_wddm_bank_headroom(dxgi_normal, snapped_left, 0),
            0,
            "must stop immediately with 0 overshoot when DXGI.Budget snaps back"
        );
    }

    /// Issue #568: on asymmetric BIOS-split Windows Strix Halo (96 GiB BIOS
    /// VRAM + 31.78 GiB OS RAM + `--ram-max 90G`), `Estimate` must report
    /// OS-managed RAM separately (`os_ram_capacity` / `os_ram_room`) and
    /// `live_uma_bank_headroom_with_grant` must stop optional bank growth when
    /// EITHER Windows physical OS RAM collapses below `windows_uma_bank_reserve`
    /// (even with a 300 GB pagefile and 20 GiB free in `heap[1]`) OR Windows
    /// virtual commit headroom is exhausted.
    #[test]
    fn live_uma_bank_headroom_stops_when_os_ram_or_commit_exhausted_on_strix_halo_96_32() {
        use crate::memory::ledger::{DeviceGrant, DeviceLedgers, Ledgers, LoadShape, Sample};
        use std::sync::Arc;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        let scope = Ledgers::new();
        let now = Instant::now();
        let os_ram = 34_118_959_104u64; // ~31.78 GiB
        let dedicated = 96 * GIB; // 103,079,215,104 B
        let heap1_budget = 97_925_251_072u64; // 91.20 GiB
        let heap0_budget = 16_206_505_984u64; // 15.09 GiB

        let mk_host = |os_free: u64, commit: u64| seismic::HostSample {
            at: now,
            page_bytes: 4096,
            total: os_ram,
            // Mirrors `windows::memory::sample_with_limits`, which bounds
            // `HostSample::supply` to `min(phys_balance, commit_balance)`.
            supply: seismic::Supply {
                free_beyond_target: os_free.min(commit) as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            counted: seismic::Counted { at: now, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: Some(seismic::PressureLevel::Normal),
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: Some(90 * GIB),
            commit_headroom: Some(commit),
        };

        let init_host = mk_host(18 * GIB, 200 * GIB);
        let sample = Sample::scripted(scope.changes(), init_host);
        let (ledgers, _) = DeviceLedgers::unified_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(
                &sample,
                DeviceGrant::HostBudget {
                    capacity: heap1_budget + heap0_budget,
                    left: heap1_budget + heap0_budget,
                    dedicated,
                    dedicated_left: heap1_budget,
                    max_block_left: None,
                },
            );
        let est = ledgers.device().estimate();
        assert_eq!(est.dedicated(), dedicated);
        assert_eq!(est.os_ram_capacity(), os_ram);
        assert_eq!(est.os_ram_room(), 18 * GIB);

        let live_grant = Some(seismic::memory::Grant {
            left: 20 * GIB + heap0_budget,
            device_local_left: Some(20 * GIB),
            max_block_left: Some(20 * GIB),
        });

        // 1. Healthy OS RAM (18 GiB) + healthy commit (200 GiB) + 20 GiB free on heap[1]: admits growth.
        let healthy = est.live_uma_bank_headroom_with_grant(&init_host, live_grant, 0, 0, 0);
        assert!(healthy >= 15 * GIB, "healthy Strix Halo 96/32 must admit bank growth, got {healthy}");

        // 2. OS physical RAM collapses to 500 MiB (< windows_uma_bank_reserve(31.78 GiB) ~1017 MiB)
        //    even with a 300 GB pagefile (200 GiB commit) and 20 GiB free on heap[1]: stops at 0.
        let starved_os = mk_host(500 * MIB, 200 * GIB);
        assert_eq!(
            est.live_uma_bank_headroom_with_grant(&starved_os, live_grant, 0, 0, 0),
            0,
            "optional bank growth must stop when Windows physical OS RAM collapses below OS reserve even with a 300 GB pagefile"
        );

        // 3. Moderate commit ceiling (15 GiB) with 10 GiB OS RAM + 20 GiB free on heap[1]:
        //    must cap combined supply at exactly `15 GiB - cache_reserve` (never 30 GiB).
        let moderate_commit = mk_host(10 * GIB, 15 * GIB);
        let bounded = est.live_uma_bank_headroom_with_grant(&moderate_commit, live_grant, 0, 0, 0);
        assert_eq!(
            bounded,
            15 * GIB - est.cache_reserve(),
            "Windows virtual commit (15 GiB) must cap UMA bank headroom to exact 15 GiB - cache_reserve"
        );

        // 4. Exhausted Windows commit (1 GiB, below 2 GiB cache_reserve) with 20 GiB free
        //    on heap[1]: must stop at 0 rather than letting `with_dedicated_free` add +20 GiB.
        let tight_commit = mk_host(18 * GIB, GIB);
        assert_eq!(
            est.live_uma_bank_headroom_with_grant(&tight_commit, live_grant, 0, 0, 0),
            0,
            "optional bank growth must stop when Windows virtual commit headroom falls below reserve"
        );
    }

    /// Regression for #691:
    /// 1. Grant-bounded `StoreReserveKind::UnwiredUnified` stores (Linux/Windows
    ///    Vulkan APUs) must return `bank_hold_ceiling()` from
    ///    `admission_reserve_ceiling()` so committed `provision()` admissions
    ///    proactively reclaim backed `CacheKind::Bank` instead of packing
    ///    `allocated` to 0–162 KiB below `budget()` while mandatory admissions
    ///    still succeed up to full `budget()` once backed cache is exhausted.
    /// 2. `unwired_uma_grow_room()` must clamp incremental headroom by
    ///    `Read.max_block_left` so `derived::derive` agrees with
    ///    `device_bank_guard` under multi-heap fragmentation instead of
    ///    launching doomed `251 -> 252` growths, while `unwired_uma_import_room()`
    ///    still spans both heaps at initial load.
    #[test]
    fn unwired_unified_grant_preserves_admission_reserve_and_clamps_grow_room_by_max_block_left() {
        use crate::memory::ledger::{
            CacheKind, CacheReclaimer, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers,
            LoadShape, LocalReclaimer, PoolClass, Reclaim, ReclaimOutcome, Sample,
        };
        use std::cell::{Cell, RefCell};
        use std::num::NonZeroU64;
        use std::rc::Rc;
        use std::sync::Arc;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        let now = Instant::now();
        let host = seismic::HostSample {
            at: now,
            page_bytes: 4096,
            total: 31 * GIB,
            supply: seismic::Supply {
                free_beyond_target: (26 * GIB) as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 0,
            cold: seismic::ColdPages::default(),
            own_reclaimed: None,
            evicted_anon: 0,
            swap_used: 0,
            wired: None,
            harm: None,
            pressure: None,
            counted: seismic::Counted { at: now, lag: Duration::ZERO },
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: 0,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };

        // 1. Grant-bounded UnwiredUnified (`HostBudget`): `admission_reserve_ceiling() == bank_hold_ceiling() < budget()`.
        let scope = Ledgers::new();
        let sample = Sample::scripted(scope.changes(), host);
        let (ledgers, _) = DeviceLedgers::unified_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(
                &sample,
                DeviceGrant::HostBudget {
                    capacity: 16 * GIB,
                    left: 16 * GIB,
                    dedicated: 0,
                    dedicated_left: 0,
                    max_block_left: Some(12 * GIB),
                },
            );
        let device = ledgers.device();
        let est = device.estimate();
        assert!(est.is_unwired_unified_host());
        assert_eq!(
            est.admission_reserve_ceiling(),
            est.bank_hold_ceiling(),
            "grant-bounded UnwiredUnified must preserve bank_hold_ceiling in admission_reserve_ceiling"
        );
        assert!(
            est.admission_reserve_ceiling() < est.budget(),
            "reserve ceiling ({}) must stay strictly below budget ({})",
            est.admission_reserve_ceiling(),
            est.budget()
        );
        // Initial multi-heap import room must NOT be truncated to `max_block_left` (12 GiB).
        assert!(
            est.unwired_uma_import_room(0, 0) > 12 * GIB,
            "unwired_uma_import_room ({}) must span combined multi-heap room (> 12 GiB)",
            est.unwired_uma_import_room(0, 0)
        );
        // Runtime growth room IS clamped by `max_block_left` (12 GiB).
        assert_eq!(
            est.unwired_uma_grow_room(0, 0),
            12 * GIB,
            "unwired_uma_grow_room must clamp incremental headroom to max_block_left (12 GiB)"
        );

        // Allocate backed `CacheKind::Bank` right up to `bank_hold_ceiling()`, then
        // admit a 256 MiB committed allocation via `claim_at` (`AdmitBudget::Store`):
        // it must proactively reclaim `CacheKind::Bank` to preserve `cache_reserve`
        // below `budget()`.
        let records_pool = device
            .pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(64 * MIB).unwrap())
            .blocks;
        let hold_ceiling = device.estimate().bank_hold_ceiling();
        let reclaimed_bank = Rc::new(Cell::new(0u64));
        let bank_holder: Rc<RefCell<Option<crate::memory::ledger::Cached>>> =
            Rc::new(RefCell::new(None));
        let reclaimer = {
            let reclaimed = Rc::clone(&reclaimed_bank);
            let holder = Rc::clone(&bank_holder);
            let pool = records_pool.clone();
            LocalReclaimer::new(move |need, _boundary| {
                let mut guard = holder.borrow_mut();
                let Some(cached) = guard.as_mut() else {
                    return Ok(ReclaimOutcome::AtFloor);
                };
                let avail = cached.bytes();
                if avail == 0 {
                    return Ok(ReclaimOutcome::AtFloor);
                }
                let drop_bytes = need.min(avail);
                let change = pool.change();
                pool.freed(&change, drop_bytes, seismic::memory::Wiring::Pageable);
                cached.shrink_to(avail - drop_bytes);
                reclaimed.set(reclaimed.get() + drop_bytes);
                Ok(ReclaimOutcome::Reclaimed(drop_bytes))
            })
        };
        let bank = device
            .cache(
                CacheKind::Bank,
                hold_ceiling,
                Reclaim::Backed(Arc::downgrade(&reclaimer) as std::sync::Weak<dyn CacheReclaimer>),
            )
            .expect("bank fits up to bank_hold_ceiling");
        device
            .change(|_| {
                records_pool.take(
                    &records_pool.change(),
                    hold_ceiling,
                    seismic::memory::Wiring::Pageable,
                )
            })
            .expect("back bank up to bank_hold_ceiling");
        *bank_holder.borrow_mut() = Some(bank);

        let committed_need = 256 * MIB;
        let _committed = device
            .change(|keeping| {
                device.claim_at(&keeping.claims(), None, CommittedKind::GroupClass, committed_need)
            })
            .expect("committed admission succeeds after proactively reclaiming bank");
        assert!(
            reclaimed_bank.get() >= committed_need,
            "grant-bounded UnwiredUnified committed admission must proactively reclaim backed Bank ({} >= {committed_need})",
            reclaimed_bank.get()
        );
        // Once backed cache is completely released, mandatory committed admission
        // still succeeds into the reserve band up to full `budget()`.
        let remaining_bank = bank_holder.borrow().as_ref().unwrap().bytes();
        device.change(|_| {
            records_pool.freed(
                &records_pool.change(),
                remaining_bank,
                seismic::memory::Wiring::Pageable,
            );
        });
        *bank_holder.borrow_mut() = None;
        let into_reserve = device.estimate().budget().saturating_sub(committed_need);
        let _mandatory_fill = device
            .change(|keeping| {
                device.claim_at(&keeping.claims(), None, CommittedKind::Scratch, into_reserve)
            })
            .expect("mandatory admission still succeeds up to full budget once cache is exhausted");

        // 2. Cross-heap fragmentation (`left = 2 GiB`, `max_block_left = 180 MiB`):
        //    `unwired_uma_grow_room` and `live_uma_bank_headroom(..., None)` both stop
        //    below a 256 MiB bank block so `derive()` never launches a doomed growth.
        let frag_scope = Ledgers::new();
        let frag_sample = Sample::scripted(frag_scope.changes(), host);
        let (frag_ledgers, _) =
            DeviceLedgers::unified_in(&frag_scope, Arc::new(LoadShape { stores: Vec::new() }))
                .read_granted(
                    &frag_sample,
                    DeviceGrant::HostBudget {
                        capacity: 16 * GIB,
                        left: 2 * GIB,
                        dedicated: 0,
                        dedicated_left: 0,
                        max_block_left: Some(180 * MIB),
                    },
                );
        let frag_est = frag_ledgers.device().estimate();
        assert_eq!(
            frag_est.unwired_uma_grow_room(0, 0),
            180 * MIB,
            "fragmented multi-heap APU unwired_uma_grow_room must clamp to max_block_left (180 MiB)"
        );
        assert_eq!(
            frag_est.live_uma_bank_headroom(&host, 0, 0, 0),
            180 * MIB,
            "live_uma_bank_headroom fallback must agree with unwired_uma_grow_room on max_block_left"
        );
    }

    #[test]
    fn allows_uma_slab_fault_guards_wired_and_unwired_uma_without_blocking_on_cap() {
        use crate::memory::ledger::{DeviceGrant, DeviceLedgers, Ledgers, LoadShape, Sample};
        use std::sync::Arc;
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const BATCH: u64 = 16 * MIB;

        let now = Instant::now();
        let mk_wired = |free: u64, pressure: seismic::PressureLevel, user_cap: Option<u64>| seismic::HostSample {
            at: now,
            page_bytes: 16384,
            total: 64 * GIB,
            supply: seismic::Supply {
                free_beyond_target: free as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 1 * GIB,
            counted: seismic::Counted { at: now, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: Some(seismic::WiredFigures {
                at: now,
                wire_count: 32 * GIB,
                limit: seismic::WiredLimit::Set(48 * GIB),
            }),
            harm: None,
            pressure: Some(pressure),
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: 0,
            user_reserve: 0,
            user_cap,
            commit_headroom: None,
        };

        // 1. Wired UMA (macOS Metal): healthy supply allows faulting even if a user_cap is set,
        //    while Warn/Critical pressure or supply below pinned_reserve + batch pauses it.
        let scope = Ledgers::new();
        let init = mk_wired(4 * GIB, seismic::PressureLevel::Normal, Some(40 * GIB));
        let sample = Sample::scripted(scope.changes(), init);
        let (ledgers, _) = DeviceLedgers::unified_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(
                &sample,
                DeviceGrant::Wired {
                    working_set: 48 * GIB,
                    left: Some(16 * GIB),
                },
            );
        let est = ledgers.device().estimate();
        assert!(
            est.allows_uma_slab_fault(&init, BATCH),
            "wired UMA with ample supply must admit 16 MiB slab fault"
        );
        let warn = mk_wired(4 * GIB, seismic::PressureLevel::Warn, Some(40 * GIB));
        assert!(
            !est.allows_uma_slab_fault(&warn, BATCH),
            "wired UMA under Warn pressure must pause slab faulting"
        );
        let tight = mk_wired(512 * MIB, seismic::PressureLevel::Normal, Some(40 * GIB));
        assert!(
            !est.allows_uma_slab_fault(&tight, BATCH),
            "wired UMA with supply below pinned_reserve + batch must pause slab faulting"
        );

        // 2. Non-UMA discrete/plain host store always returns true (slabs are not demand-faulted UMA).
        let discrete = Ledgers::new();
        let (dev_ledgers, _) = DeviceLedgers::unified_in(&discrete, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&sample, DeviceGrant::Host);
        let dev_est = dev_ledgers.device().estimate();
        assert!(
            dev_est.allows_uma_slab_fault(&warn, BATCH),
            "non-UMA store must not pause on host sample"
        );
    }

    /// Regression for issue #822: `Estimate::live_pinned_headroom` and
    /// `live_pinned_headroom_with_reserved` on a 125 GiB Linux host:
    /// - preserve `remaining_pinned_os_reserve(sample)` (`6 GiB` remaining on top of
    ///   `2 GiB` `applied_floor` = `8 GiB` total OS working-set headroom);
    /// - avoid double-counting explicit `--ram-reserve 24GB` (`applied_floor = 2 GiB`,
    ///   `user_reserve = 22 GiB` -> `remaining_pinned_os_reserve == 0`);
    /// - deduct live swap growth `newly_evicted = sample.evicted_anon - read.evicted_anon`;
    /// - deduct `competing_unbacked` ledger commitments while crediting
    ///   `self_reserved_unbacked` and yielding pageable `CacheKind::Table`.
    #[test]
    fn live_pinned_headroom_preserves_os_reserve_and_deducts_swap_and_competing_unbacked() {
        use crate::memory::ledger::{CacheKind, Ledgers, LoadShape, PoolClass, Reclaim};
        use std::num::NonZeroU64;
        use std::sync::Arc;

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        const TOTAL: u64 = 125 * GIB;
        const FLOOR: u64 = 2 * GIB;
        const BAND: u64 = 128 * MIB;
        const BLOCK: u64 = 256 * MIB;

        let t0 = Instant::now();
        let mk_sample = |at: Instant,
                         free: u64,
                         evicted_anon: u64,
                         applied_floor: u64,
                         user_reserve: u64| seismic::HostSample {
            at,
            page_bytes: 4096,
            total: TOTAL - user_reserve,
            supply: seismic::Supply {
                free_beyond_target: (free - applied_floor - user_reserve) as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: BAND,
            counted: seismic::Counted { at, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon,
            swap_used: evicted_anon,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: Some(seismic::PressureLevel::Normal),
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor,
            user_reserve,
            user_cap: None,
            commit_headroom: None,
        };

        let scope = Ledgers::new();
        let host = scope.ledger(seismic::StoreIdentity::HostRam, Arc::new(LoadShape { stores: Vec::new() }));
        let _pool = host.pool_block(PoolClass::PRIMARY_RECORDS, NonZeroU64::new(BLOCK).unwrap());

        // Baseline: 125 GiB Linux host with 100 GiB physical free, 2 GiB oom_floor, 1 GiB prior swap.
        let s0 = mk_sample(t0, 100 * GIB, GIB, FLOOR, 0);
        let est0 = host.read(host.sampled(t0), Reading::host(&s0));
        // 8 GiB OS working set - 2 GiB floor = 6 GiB remaining pinned OS reserve.
        let expected_pinned_reserve = 6 * GIB + BAND + BLOCK;
        assert_eq!(est0.pinned_reserve(), expected_pinned_reserve);
        assert_eq!(
            est0.live_pinned_headroom(&s0),
            (100 * GIB - FLOOR) - expected_pinned_reserve,
            "automatic 125 GiB pinned headroom must leave 8 GiB + band + block untouched"
        );

        // 1. Live swap growth (+2 GiB evicted_anon) is subtracted 1:1 from live_pinned_headroom.
        let s_swapped = mk_sample(t0 + Duration::from_secs(1), 100 * GIB, 3 * GIB, FLOOR, 0);
        assert_eq!(
            est0.live_pinned_headroom(&s_swapped),
            (100 * GIB - FLOOR) - expected_pinned_reserve - 2 * GIB,
            "live newly_evicted swap growth must be subtracted 1:1"
        );

        // 2. Competing unbacked commitments (e.g. a 3 GiB upload/load claim) reduce
        //    live_pinned_headroom 1:1, while yielding unbacked pageable `CacheKind::Table`
        //    (4 GiB, like HostOverflow) and `self_reserved_unbacked` (5 GiB) are credited
        //    without starving host backing.
        let _competing = host
            .change(|keeping| {
                host.claim_at(
                    &keeping.claims(),
                    None,
                    crate::memory::ledger::CommittedKind::Upload,
                    3 * GIB,
                )
            })
            .expect("competing unbacked upload claim fits");
        let _table = host
            .cache(CacheKind::Table, 4 * GIB, Reclaim::Unbacked)
            .expect("pageable HostOverflow Table claim fits");
        let _self_bank = host
            .cache(CacheKind::Bank, 5 * GIB, Reclaim::Unbacked)
            .expect("self host-tier growth claim fits");
        let est1 = host.estimate();
        assert_eq!(
            est1.live_pinned_headroom_with_reserved(&s_swapped, 5 * GIB),
            (100 * GIB - FLOOR) - expected_pinned_reserve - 2 * GIB - 3 * GIB,
            "must deduct competing_unbacked (3 GiB) + newly_evicted (2 GiB) while crediting HostOverflow Table (4 GiB) and self_reserved (5 GiB)"
        );
        // Without crediting `self_reserved_unbacked`, all 8 GiB of unbacked non-Table claims count.
        assert_eq!(
            est1.live_pinned_headroom(&s_swapped),
            (100 * GIB - FLOOR) - expected_pinned_reserve - 2 * GIB - 8 * GIB
        );

        // 3. Explicit `--ram-reserve 24GB` (2 GiB floor + 22 GiB user_reserve): zero double-count.
        let s_reserved = mk_sample(t0 + Duration::from_secs(2), 100 * GIB, GIB, FLOOR, 22 * GIB);
        assert_eq!(
            est0.live_pinned_headroom(&s_reserved),
            (100 * GIB - 24 * GIB) - (BAND + BLOCK),
            "--ram-reserve 24GB must leave exact 24 GiB + band + block untouched with zero double-count"
        );
    }

    /// Regression for issue #961 (`@declan2010`, Linux 7.0 AMD RADV Renoir APU):
    /// On an `UnwiredUnified` store (`HostBudget`), lazy/unfaulted RADV TTM GTT
    /// allocations charged during load raise `in_use` before OS `used = total -
    /// supply` reflects them, temporarily depressing `others`. When Request 1
    /// faults those pages into `GPUActive` (even across a `settled` startup
    /// boundary), `State::read` must absorb our own unfaulted pages via
    /// `deferred_fault` instead of fabricating `observed_rise` / `RiseShort`,
    /// while still detecting subsequent genuine competing-process growth 1:1.
    #[test]
    fn unwired_uma_lazy_gtt_faulting_on_first_request_never_fabricates_rise_short() {
        use crate::memory::ledger::{
            CacheKind, CommittedKind, DeviceGrant, DeviceLedgers, Ledgers, LoadShape, Reclaim,
            Sample,
        };
        use crate::memory::shortage;
        use std::sync::Arc;

        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        // Exact @declan2010 geometry: 62.22 GiB OS RAM + 512 MiB UMA carve-out = 67.35 GB.
        let os_ram: u64 = 66_810_445_824;
        let dedicated: u64 = 512 * MIB;
        let gtt_cap: u64 = 48 * GIB + dedicated;
        let t0 = Instant::now();

        let mk_sample = |at: Instant, supply_bytes: u64| seismic::HostSample {
            at,
            page_bytes: 4096,
            total: os_ram,
            supply: seismic::Supply {
                free_beyond_target: supply_bytes as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 128 * MIB,
            counted: seismic::Counted { at, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: Some(seismic::PressureLevel::Normal),
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor: 2 * GIB,
            user_reserve: 0,
            user_cap: None,
            commit_headroom: None,
        };
        let grant_at = |left: u64| DeviceGrant::HostBudget {
            capacity: gtt_cap,
            left,
            dedicated,
            dedicated_left: 0,
            max_block_left: Some(left),
        };

        let scope = Ledgers::new();
        // 1. Pre-load baseline: 35.78 GB supply -> 31.57 GB other processes.
        let s0 = Sample::scripted(scope.changes(), mk_sample(t0, 35_782_119_424));
        let (ledgers, _) = DeviceLedgers::unified_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
            .read_granted(&s0, grant_at(45 * GIB));
        let dev = ledgers.device();
        let baseline_others = dev.estimate().others();
        assert!(baseline_others > 31 * GIB / 2);

        // 2. Load allocates 5.72 GB committed + 7.72 GB expert bank = 13.44 GB.
        //    RADV creates lazy GTT BOs (only 1.44 GB faulted during load, 12.0 GB
        //    still unfaulted in OS MemFree/GPUReclaim).
        let committed_bytes: u64 = 5_723_374_167;
        let bank_bytes: u64 = 7_720_000_000;
        let pool = dev.pool_block(
            crate::memory::ledger::PoolClass::PRIMARY_RECORDS,
            std::num::NonZeroU64::new(64 * MIB).unwrap(),
        );
        let weights = dev
            .change(|keeping| dev.claim_at(&keeping.claims(), None, CommittedKind::Upload, committed_bytes))
            .expect("committed weights fit");
        let _bank = dev
            .cache(CacheKind::Bank, bank_bytes, Reclaim::Unbacked)
            .expect("expert bank fits");
        let total_alloc = committed_bytes + bank_bytes;
        let faulted_at_load: u64 = 1_443_374_167;
        let unfaulted_at_load = total_alloc - faulted_at_load; // 12.0 GB
        let entry_w = weights.entry();
        let entry_b = pool.blocks.clone();
        let chg = entry_w.change();
        let _w_charge = seismic::memory::Charge::take(
            &chg,
            &entry_w,
            committed_bytes,
            seismic::memory::Wiring::Pageable,
        )
        .expect("take weights");
        let _b_charge = seismic::memory::Charge::take(
            &chg,
            &entry_b,
            bank_bytes,
            seismic::memory::Wiring::Pageable,
        )
        .expect("take bank");
        drop(chg);

        // Post-load reading + settled startup boundary (`after_idle = true`).
        let loaded_supply = 35_782_119_424 - faulted_at_load;
        let s1 = Sample::scripted(scope.changes(), mk_sample(t0 + Duration::from_secs(1), loaded_supply));
        ledgers.read_granted(&s1, grant_at(32 * GIB));
        let s_settled = Sample::scripted(scope.changes(), mk_sample(t0 + Duration::from_secs(2), loaded_supply));
        ledgers.read_granted_after(&s_settled, grant_at(32 * GIB), true);
        assert_eq!(dev.estimate().guarantee(), 0);

        // 3. Request 1 faults all 12.0 GB of lazy RADV GTT pages into `GPUActive`:
        //    supply drops by 12.0 GB while `in_use` is unchanged. Must NOT
        //    fabricate `guarantee` or trigger `Cause::RiseShort`.
        let post_req1_supply = loaded_supply - unfaulted_at_load;
        let s2 = Sample::scripted(scope.changes(), mk_sample(t0 + Duration::from_secs(3), post_req1_supply));
        ledgers.read_granted(&s2, grant_at(32 * GIB));
        let est_req1 = dev.estimate();
        assert_eq!(
            est_req1.guarantee(),
            0,
            "faulting own lazy RADV GTT pages on Request 1 must produce 0 guarantee, got {}",
            est_req1.guarantee()
        );
        assert_eq!(est_req1.others(), baseline_others);
        assert!(
            dev.shortage(&std::collections::BTreeSet::new()).is_none(),
            "faulting own lazy GTT pages must never trigger RiseShort"
        );

        // 4. Subsequent genuine competing-process allocation (+6 GiB) IS detected 1:1.
        let s3 = Sample::scripted(
            scope.changes(),
            mk_sample(t0 + Duration::from_secs(4), post_req1_supply - 6 * GIB),
        );
        ledgers.read_granted(&s3, grant_at(32 * GIB));
        let est_compete = dev.estimate();
        assert_eq!(
            est_compete.guarantee(),
            6 * GIB,
            "genuine competing-process rise after lazy fault must be detected 1:1"
        );
        assert_eq!(est_compete.others(), baseline_others + 6 * GIB);
        assert!(!matches!(
            dev.shortage(&std::collections::BTreeSet::new()).map(|s| s.cause),
            Some(shortage::Cause::FloorShort { .. })
        ));
    }
}

/// Update a time-decayed high-water pulse envelope (`peak_rise` or
/// `peak_wired_rise`):
/// - On idle settle (`settled`) or first reading, resets to `current`.
/// - On a pulse reaching or exceeding the current envelope (`current >= decayed`),
///   raises to `current` and refreshes the calm timer to `now`.
/// - While actively shrinking (`active_shrink`), holds the envelope and
///   refreshes the calm timer so a shrink never decays the pulse it answers.
/// - Over sustained calm readings (`!active_shrink`), holds flat for `peak_hold`
///   and then decays smoothly with `peak_half_life` down to `decay_floor`.
/// - A recurring pulse commensurate with the active envelope
///   (`current >= decayed / 2`) refreshes the calm timer, whereas tiny
///   background jitter (`current < decayed / 2`, e.g. a few MiB of WDDM or
///   compositor noise after a multi-GiB contender exits) never freezes the
///   decayed envelope.
#[allow(clippy::too_many_arguments)]
fn update_peak(
    prev: Option<(u64, Instant, Instant)>,
    current: u64,
    now: Instant,
    settled: bool,
    active_shrink: bool,
    peak_hold: Duration,
    peak_half_life: Duration,
    decay_floor: u64,
) -> (u64, Instant) {
    let Some((prev_peak, prev_peak_at, prev_at)) = prev.filter(|_| !settled) else {
        return (current, now);
    };
    if current >= prev_peak && current > 0 {
        return (current, now);
    }
    if active_shrink {
        return (prev_peak, now);
    }
    if prev_peak == 0 {
        return (0, now);
    }
    let calm = now.saturating_duration_since(prev_peak_at);
    let decayed = if calm <= peak_hold {
        prev_peak
    } else {
        let hold_end = prev_peak_at + peak_hold;
        let dt = now.saturating_duration_since(prev_at.max(hold_end));
        if dt.is_zero() || peak_half_life.is_zero() {
            prev_peak
        } else {
            let factor = 0.5_f64.powf(dt.as_secs_f64() / peak_half_life.as_secs_f64());
            let d = (prev_peak as f64 * factor).floor() as u64;
            if d < decay_floor { 0 } else { d }
        }
    };
    if current >= decayed && current > 0 {
        return (current, now);
    }
    if current >= decayed / 2 && current > 0 {
        return (decayed, now);
    }
    (decayed, prev_peak_at)
}

/// A reading as the ledger estimated it (§4.1-4.3): every figure of one
/// sample's instant, the process's own as the sample shows it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Read {
    pub(super) at: Sampled,
    /// The store's structural capacity (`Reading::capacity`): the most bytes
    /// the store could grant the process beside nothing else.
    capacity: u64,
    /// The store's total physical bytes (`Reading::total`), without a wired
    /// GPU ceiling subtracted.
    total: u64,
    /// OS-unmanaged device-dedicated bytes folded into `total` via
    /// `Reading::with_dedicated` / `Reading::with_dedicated_free` (Windows APUs
    /// with BIOS/VGM carve-outs); `0` everywhere else.
    dedicated: u64,
    /// Live unused portion of [`Self::dedicated`] folded into `immediate_supply`
    /// at the reading (`<= dedicated`).
    dedicated_free: u64,
    /// The store's supply, others' cold pages in it only once harm is
    /// judged ([`Boundary::judges`]).
    supply: i64,
    /// Immediate non-swapping supply (`Reading::immediate_supply`): excludes
    /// swap/compressor-backed `cold_reclaimable` pages.
    immediate_supply: i64,
    /// Immediate non-swapping supply of OS-managed host RAM alone
    /// (`Reading::os_immediate_supply`), before folding in any OS-unmanaged
    /// BIOS-dedicated VRAM carve-out.
    os_immediate_supply: i64,
    /// OS/container reserve that unreclaimable pinned host allocations must
    /// leave untouched (`Reading::pinned_reserve(unit)`): 0 on device stores.
    pinned_reserve: u64,
    /// Structural static usable capacity for pinned host staging
    /// (`Reading::pinned_capacity`).
    pinned_capacity: u64,
    /// Elastic-cache-only headroom reserved below `budget()` (`Reading::cache_reserve`,
    /// e.g. discrete CUDA primary-context headroom or Linux/Windows UMA
    /// compaction floor); 0 on plain host stores and wired-ceiling Metal.
    /// Never subtracted from `budget()` or resident admission `room()`.
    cache_reserve: u64,
    /// Single-owner reserve policy profile derived from [`Reading`], feeding
    /// [`StoreReservePolicy::compute`] and [`StoreReservePolicy::live_incremental_headroom`].
    policy: StoreReservePolicy,
    /// The store's pool block unit at the reading (`State::unit`).
    unit: u64,
    /// What the process had allocated as the sample shows it (including any
    /// own growth within `lag.growth` that the OS already flushed into
    /// `supply`).
    visible: u64,
    /// Of `visible`, the pageable bytes the OS reports holding outside RAM,
    /// compressed or swapped ([`Reading::own_reclaimed`]): the process's
    /// still, and in no figure of what the store uses.
    nonresident: u64,
    /// Of `visible` beyond `nonresident`, what the store's use does not hold
    /// and the OS did not report: [`Estimate::unobserved_resident`].
    unobserved: u64,
    /// What the grants' processes hold of their grants
    /// (`State::credited`): the process's own in the store's use, held by
    /// the grants' committed bytes, never allocatable by this process.
    credited: u64,
    /// Others' memory: what the store uses beyond the supply and the
    /// process's own bytes in it as the sample shows them.
    others: u64,
    /// Others' rise since the reading before.
    rise: u64,
    /// Time-decayed high-water single-reading `rise` observed on this store:
    /// applied only to runtime growth (`grow_room` / `pinned_grow_room`),
    /// never to `budget`, `hold_room`, or `guarantee`, so transient
    /// `guarantee == 0` dips between recurring multi-slot OS UMA pulses do
    /// not regrow slots that cannot survive the next pulse.
    peak_rise: u64,
    /// Instant `peak_rise` was last raised or refreshed by a non-zero `rise`
    /// or active shrink.
    peak_rise_at: Instant,
    /// Others' wired rise since the reading before; applied only to growth
    /// targets (`import_room` / `target`), never baked into `grant` or
    /// `hold_room`, so single-sample wired jitter does not trigger shrink thrash.
    wired_rise: u64,
    /// Time-decayed high-water single-reading `wired_rise` observed on this
    /// store; applied only to runtime growth (`grow_room`), never to `grant`
    /// or `hold_room`.
    peak_wired_rise: u64,
    /// Instant `peak_wired_rise` was last raised or refreshed by a non-zero
    /// `wired_rise` or active shrink.
    peak_wired_rise_at: Instant,
    /// The wired ceiling's grant: the limit less others' wired bytes and
    /// `Ceiling::execution_reserve()`; none where no ceiling bounds the store.
    pub(super) grant: Option<u64>,
    /// Whether [`Self::grant`] comes from a live GPU driver budget
    /// (`HostGrant::Budget`, e.g. Linux/Windows Vulkan `VK_EXT_memory_budget`
    /// or live split-carveout DXGI/CUDA budget) rather than a static host RAM
    /// limit (`HostGrant::Limit`).
    live_gpu_budget: bool,
    /// Largest single-heap admissible room reported by a multi-heap unified
    /// device grant (`Grant::max_block_left`), bounding runtime single-block
    /// incremental growth so `derived::derive` agrees with `device_bank_guard`.
    max_block_left: Option<u64>,
    /// The system's wired ceiling and wire count at the reading, as the
    /// sample gave them; none where no ceiling bounds the store.
    ceiling: Option<Ceiling>,
    /// Reconciled external GPU wired bytes (`others_wired`) at the reading;
    /// zero where no wired ceiling bounds the store.
    pub(super) wired_others: u64,
    /// What the process wires beyond the OS's wire count:
    /// [`Estimate::unwired_shortfall`].
    unwired: u64,
    lag: seismic::Lag,
    /// OS counter snapshot lag (`paging.counted.lag`), or zero on non-paged
    /// device stores.
    counted_lag: Duration,
    /// Whether the reading shows every change of the process's: others'
    /// rise is judged only between two such readings.
    shown: bool,
    /// OS memory pressure level at the reading, if reported.
    pressure: Option<seismic::PressureLevel>,
    /// OS-evicted anonymous bytes (compression/swap-out savings) at the reading.
    evicted_anon: u64,
    /// Bytes written to disk swap at the reading (`vm.swapusage.xsu_used` / Linux swap).
    swap_used: u64,
    /// The boundary B the reading left standing (`memory::supply`).
    cap: Option<u64>,
    /// User-configured hard ceiling (`MemoryLimits::max_bytes`), if any.
    user_cap: Option<u64>,
    /// Live untracked bytes held by THIS process on a discrete device store
    /// beside ledger-tracked `in_use` (e.g. CUDA primary context, cuBLAS/NCCL
    /// pools, or unledgered device allocations), queried via `Footprints`
    /// (NVML on non-Windows, DXGI `CurrentUsage` on Windows WDDM) when
    /// `user_cap` is set. Subtracted from `user_cap` via
    /// [`Self::effective_user_cap`] so total process VRAM
    /// (`in_use + own_untracked`) never overshoots `--vram-max`.
    own_untracked: u64,
    /// Growth is admissible at the reading: the store reads no paging
    /// signals, or a baseline judges harm and no growth step's window λ_h
    /// is open.
    grows: bool,
}

impl Read {
    /// What the store's use held of the process's bytes at the reading:
    /// those the sample shows, less those out of RAM, reported or not, and
    /// what its grants' processes hold of their grants.
    fn in_use(&self) -> u64 {
        self.visible - self.nonresident - self.unobserved + self.credited
    }

    /// Effective user cap available to ledger-tracked holdings after
    /// subtracting [`Self::own_untracked`].
    fn effective_user_cap(&self) -> Option<u64> {
        self.user_cap.map(|cap| cap.saturating_sub(self.own_untracked))
    }
}

/// The ledger's estimate of its store at the latest reading's instant
/// (§4.1-4.4): every figure one decision reads, the entries as they stand
/// and the reading as the journal attributes it.
#[derive(Clone, Debug)]
pub struct Estimate {
    pub(super) read: Read,
    committed: u64,
    cache: u64,
    /// What entries' holders allocated of them, and cache still releasing.
    allocated: u64,
    /// Of [`Self::allocated`], bytes charged as wired (`Wiring::Wired`).
    wired: u64,
    /// What cache yielded and its holders have not freed yet.
    releasing: u64,
    /// Of it, what was shed to a shortage: held by no claim.
    shed: u64,
    cache_of: [u64; CacheKind::ALL.len()],
    /// Of the spare cache, the records pool's free granules: the only spare
    /// the bank's slots grow into, each pool holding its own class
    /// (`PoolClass`).
    bank_spare: u64,
    /// Highest live per-byte [`Value`] of held `CacheKind::Bank` entries.
    bank_value: Value,
    /// Whether `CacheKind::GraphSlots` yields to `CacheKind::Bank` growth
    /// under the ledger's per-byte value comparison (`Value`).
    graph_slots_yield_to_bank: bool,
    /// Whether `CacheKind::Prefix` yields to `CacheKind::Bank` growth
    /// under the ledger's per-byte value comparison (`Value`).
    prefix_yields_to_bank: bool,
    /// Maximum net bytes evicting `CacheKind::Prefix` can actually release from
    /// `held()` after honoring each state pool's pinned physical block floor
    /// (`State::releasable_prefix`).
    releasable_prefix: u64,
    /// Net bytes of backed non-`Records` `CacheKind::Spare` releasable right
    /// now without evicting `CacheKind::Prefix` (`State::releasable_pooled_caches`).
    releasable_spare: u64,
    /// Additional backed non-`Records` `CacheKind::Spare` bytes in state pool
    /// blocks unlocked when backed `CacheKind::Prefix` evicts.
    prefix_unlocked_spare: u64,
    /// Maximum net bytes evicting yielding `CacheKind::Prefix` entries (plus
    /// any backed state-pool `Spare` unlocked by those yielding entries) can
    /// release from `held()` (`State::yielding_prefix`).
    yielding_prefix: u64,
    /// A change of the process's no reading shows yet.
    pending: bool,
    /// Bytes of own Metal wired releases still pending AGXAccelerator flush
    /// within `IOGPU_WIRE_RELEASE_LAG`.
    pending_wired_release: u64,
    /// The store's readings so far with some of the process's bytes
    /// unobserved ([`Self::unobserved_resident`]).
    unobserved_readings: u64,
    /// The store's readings so far with bytes of the process's that its
    /// use does not hold, where the OS counts those out of RAM exactly:
    /// the ledger charged what the OS does not show
    /// ([`Self::accounting_violations`]).
    accounting_violations: u64,
    /// The store's readings so far with a wire count short of the
    /// process's wired bytes ([`Self::unwired_shortfall`]).
    unwired_readings: u64,
}

impl Estimate {
    /// The instant of the reading it estimates.
    pub fn at(&self) -> Sampled {
        self.read.at
    }

    /// The store's lag: the longest any change of the process's takes to
    /// show in its live figures ([`seismic::Lag`]).
    pub fn lag(&self) -> Duration {
        let lag = self.read.lag;
        lag.release.max(lag.growth)
    }

    /// Minimum persistence span before a `FloorShort` may auto-unload:
    /// at least the store's own live change lag (`self.lag()`), at least two
    /// OS counter refresh windows (macOS `MACOS_STATISTICS_WINDOW` on wired
    /// unified Metal, or `counted_lag` on paged host stores such as Linux
    /// `vm.stat_interval` / memcg `FLUSH_TIME`), and at least `min_span`.
    pub(crate) fn unload_span(&self, min_span: Duration) -> Duration {
        let counter_window = self.read.counted_lag.max(if self.read.ceiling.is_some() {
            seismic::MACOS_STATISTICS_WINDOW
        } else {
            Duration::ZERO
        });
        self.lag()
            .max(counter_window.saturating_mul(2))
            .max(min_span)
    }

    /// Whether own Metal wired releases are still actively reconciling in
    /// `AGXAccelerator` within `IOGPU_WIRE_RELEASE_LAG`.
    pub(crate) fn wired_release_pending(&self) -> bool {
        self.pending_wired_release > 0
    }

    /// Committed bytes held.
    pub fn committed(&self) -> u64 {
        self.committed
    }

    /// Cache bytes held.
    pub fn cache(&self) -> u64 {
        self.cache
    }

    /// Cache bytes of `kind` held.
    pub fn cache_of(&self, kind: CacheKind) -> u64 {
        self.cache_of[kind.index()]
    }

    /// Free granules in the records pool (`PoolClass::Records`): the only spare
    /// cache the elastic bank can grow into.
    pub fn bank_spare(&self) -> u64 {
        self.bank_spare
    }

    /// What entries hold, committed and cache (yielded releasing cache excluded).
    pub(crate) fn held(&self) -> u64 {
        self.committed + self.cache
    }

    /// What the process holds now in the store's room: its entries, and
    /// what cache shed to a shortage still releases.
    pub(crate) fn held_now(&self) -> u64 {
        self.held().saturating_add(self.shed)
    }

    /// Bytes the process allocated: of what it holds, and what cache
    /// yielded that its holders have not freed yet.
    pub fn allocated(&self) -> u64 {
        self.allocated
    }

    /// What cache yielded that its holders have not freed yet
    /// ([`Cached::released`]).
    pub fn releasing(&self) -> u64 {
        self.releasing
    }

    /// Of releasing cache, what was shed to a shortage (held by no claim).
    pub fn shed(&self) -> u64 {
        self.shed
    }

    /// What grants' processes hold of their grants in this store's use.
    pub(super) fn credited(&self) -> u64 {
        self.read.credited
    }

    /// Live physical bytes of this process resident in the store: `allocated`
    /// less pages known nonresident or unobserved at the latest reading, plus
    /// grants' `credited` bytes. Equals `read.in_use()` at the reading instant
    /// (so `physical_resident() - bank_hold_ceiling()` equals the exact reserve
    /// deficit `reserve - supply`), and immediately reflects subsequent
    /// allocations and frees before the next OS reading.
    pub(crate) fn physical_resident(&self) -> u64 {
        self.allocated
            .saturating_sub(self.read.nonresident)
            .saturating_sub(self.read.unobserved)
            .saturating_add(self.read.credited)
    }

    /// The store's supply at the reading (§4.2): free memory less the OS's
    /// target, clean cache and, once harm is judged, cold reclaimable pages;
    /// below zero where the OS has fallen below its target by more than the
    /// rest gives.
    pub fn supply(&self) -> i64 {
        self.read.supply
    }

    /// Other programs' memory at the reading: what the store uses beyond
    /// its supply and the process's own as the sample shows it. No claim or
    /// free of the process's moves it.
    pub fn others(&self) -> u64 {
        self.read.others
    }

    /// Live untracked bytes held by THIS process on a discrete device store
    /// when a `user_cap` (`--vram-max`) is active, deducted from `user_cap` so
    /// total process VRAM never overshoots the configured cap.
    pub fn own_untracked(&self) -> u64 {
        self.read.own_untracked
    }

    /// The process's pageable bytes the OS reported holding outside RAM
    /// at the reading, compressed or swapped
    /// (`seismic::HostSample::own_reclaimed`): the process's still, held by
    /// its entries and never others', and out of the budget, as they come
    /// back into RAM only from the supply ([`Self::budget`]).
    pub fn nonresident(&self) -> u64 {
        self.read.nonresident
    }

    /// The process's bytes at the reading that neither what the store used
    /// held nor the OS reported outside RAM: out of RAM unreported (no OS
    /// figure, or an approximate one), or a device driver's charge counted
    /// at its bound. Never others', and out of the budget as
    /// [`Self::nonresident`] is; none where every byte was observed.
    pub fn unobserved_resident(&self) -> u64 {
        self.read.unobserved
    }

    /// The store's readings so far at which some of the process's bytes
    /// were unobserved ([`Self::unobserved_resident`]) where the OS gives no
    /// exact count of those out of RAM.
    pub fn unobserved_readings(&self) -> u64 {
        self.unobserved_readings
    }

    /// The store's readings so far at which bytes were unobserved where the
    /// OS counts those out of RAM exactly (macOS): the ledger charged bytes
    /// the OS does not show. An error, never a missing figure; none in a
    /// correct run, so a run's gate fails on any.
    pub fn accounting_violations(&self) -> u64 {
        self.accounting_violations
    }

    /// The wired ceiling's limit at the reading, `min(iogpu.wired_limit_mb
    /// or its default, recommendedMaxWorkingSetSize)`; none where no
    /// ceiling bounds the store.
    pub fn wired_limit(&self) -> Option<u64> {
        self.read.ceiling.map(|ceiling| ceiling.limit)
    }

    /// The bytes the OS wires machine-wide at the reading, the process's
    /// included; none where no ceiling bounds the store.
    pub fn wire_count(&self) -> Option<u64> {
        self.read.ceiling.map(|ceiling| ceiling.wired)
    }

    /// What the process wires beyond the OS's wire count at the reading:
    /// a residency set the OS let lapse and has not wired again. Others'
    /// wired bytes stand at the last count that showed them meanwhile.
    pub fn unwired_shortfall(&self) -> u64 {
        self.read.unwired
    }

    /// The store's readings so far whose wire count was short of the
    /// process's wired bytes ([`Self::unwired_shortfall`]).
    pub fn unwired_readings(&self) -> u64 {
        self.unwired_readings
    }

    /// The store's structural capacity at the reading (`Reading::capacity`):
    /// the most bytes it could grant the process beside nothing else.
    pub fn capacity(&self) -> u64 {
        self.read.capacity
    }

    /// Structural ceiling for this process beside nothing else:
    /// `min(capacity, user_cap)`.
    pub fn structural_budget(&self) -> u64 {
        self.read
            .user_cap
            .map_or(self.read.capacity, |cap| self.read.capacity.min(cap))
    }

    /// Total physical bytes of the store (`Reading::total`), without applying
    /// a GPU wired ceiling, bounded by any configured `user_cap`. On unified
    /// Metal (`HostGrant::Wired`), this bounds wired allocations plus unwired
    /// host heap (`allocation_bytes + host_bytes`).
    pub fn host_capacity(&self) -> u64 {
        self.read
            .user_cap
            .map_or(self.read.total, |cap| self.read.total.min(cap))
    }

    /// OS-unmanaged BIOS-dedicated VRAM bytes folded into this unified store
    /// (`Reading::dedicated`); `0` on non-carveout stores.
    pub fn dedicated(&self) -> u64 {
        self.read.dedicated
    }

    /// Structural capacity of OS-managed host RAM (`total - dedicated`,
    /// bounded by `user_cap`) on asymmetric BIOS-split UMA hosts where host
    /// heap / runtime / pipelines cannot reside in BIOS-dedicated VRAM.
    pub fn os_ram_capacity(&self) -> u64 {
        let os_total = self.read.total.saturating_sub(self.read.dedicated);
        self.read
            .user_cap
            .map_or(os_total, |cap| os_total.min(cap))
    }

    /// Live immediate non-swapping room in OS-managed host RAM alone
    /// (`max(0, os_immediate_supply)` bounded by [`Self::os_ram_capacity`]).
    /// Never credits BIOS-dedicated VRAM onto OS host RAM.
    pub fn os_ram_room(&self) -> u64 {
        let avail = u64::try_from(self.read.os_immediate_supply.max(0))
            .expect("a store's bytes fit u64");
        avail.min(self.os_ram_capacity())
    }

    /// Room in the store's own supply without the wired GPU grant ceiling:
    /// `min(effective_user_cap, (in_use + supply).max(0)) - committed - guarantee`.
    pub fn host_room(&self) -> u64 {
        let room = u64::try_from(
            (i128::from(self.read.in_use()) + i128::from(self.read.supply)).max(0),
        )
        .expect("a store's bytes fit u64");
        let room = self.read.effective_user_cap().map_or(room, |cap| room.min(cap));
        room.saturating_sub(self.committed.saturating_add(self.guarantee()))
    }

    /// What the process may hold in the store: `min(effective_user_cap, grant,
    /// in_use + supply)`, `in_use` what the store's use holds of the process's
    /// allocated bytes as the sample shows them (those out of RAM come
    /// back only into the supply), the grant the wired ceiling's where one
    /// bounds the store (§4.3).
    pub fn budget(&self) -> u64 {
        let room = u64::try_from((i128::from(self.read.in_use()) + i128::from(self.read.supply)).max(0)).expect("a store's bytes fit u64");
        let base = self.read.grant.map_or(room, |grant| grant.min(room));
        self.read.effective_user_cap().map_or(base, |cap| base.min(cap))
    }

    /// Room a new holding may take: the budget less everything held and
    /// what cache shed to a shortage still releases, allocated by no entry
    /// that holds it. What a claim took in process is held by the claim.
    pub fn free(&self) -> u64 {
        self.budget().saturating_sub(self.held().saturating_add(self.shed))
    }

    /// Room a new pinned host holding may take: `pinned_budget` less everything
    /// held and what cache shed to a shortage still releases.
    pub fn pinned_free(&self) -> u64 {
        self.pinned_budget().saturating_sub(self.held().saturating_add(self.shed))
    }

    /// Room a new elastic bank holding may take within [`Self::bank_budget`]:
    /// `bank_budget` less everything held and what cache shed to a shortage
    /// still releases.
    pub fn bank_free(&self) -> u64 {
        self.bank_budget().saturating_sub(self.held().saturating_add(self.shed))
    }

    /// Whether optional elastic caches (`Bank`, `Prefix`) on this store must
    /// stay strictly within immediate non-swapping supply (never consuming
    /// swap/pagefile-backed `cold_reclaimable`): true on unwired unified GPU
    /// host stores (Linux/Windows UMA where `cold_reclaimable` is swap-backed
    /// and causes kernel compaction stalls). On macOS Metal (`WiredUnified`),
    /// `cold_reclaimable` already excludes APFS swap (`vm.swapusage.xsu_avail`)
    /// and counts only reconciled in-RAM compressor savings of idle inactive
    /// pages (#614).
    pub(crate) fn is_elastic_immediate_store(&self) -> bool {
        self.is_unwired_unified_host()
    }

    /// What the process may hold in the store using immediate non-swapping
    /// supply alone (`free_beyond_target + clean_cache`, excluding
    /// `cold_reclaimable`), bounded by the store's `grant` where one applies
    /// (#383).
    pub(crate) fn immediate_budget(&self) -> u64 {
        let room = u64::try_from(
            (i128::from(self.read.in_use()) + i128::from(self.read.immediate_supply)).max(0),
        )
        .expect("a store's bytes fit u64");
        let base = self.read.grant.map_or(room, |grant| grant.min(room));
        self.read.effective_user_cap().map_or(base, |cap| base.min(cap))
    }

    /// Room a new optional elastic cache holding (`CacheKind::Prefix`,
    /// `CacheKind::Bank`, `CacheKind::Table`) may take without spending
    /// swap/compressor-backed `cold_reclaimable` (#383). Bank-specific safety
    /// cushions (`pinned_reserve`, `cache_reserve + unit`) remain enforced by
    /// [`Self::bank_budget`] / [`Self::pinned_budget`].
    pub(crate) fn elastic_immediate_free(&self) -> u64 {
        if self.is_elastic_immediate_store() {
            self.immediate_budget()
                .saturating_sub(self.held().saturating_add(self.shed))
        } else {
            self.free()
        }
    }

    /// Maximum net bytes evicting `CacheKind::Prefix` can actually release from
    /// `held()` across all state pools, excluding bytes trapped inside
    /// multi-granule state pool blocks pinned by non-prefix holdings.
    pub fn releasable_prefix(&self) -> u64 {
        self.releasable_prefix
    }

    pub fn releasable_spare(&self) -> u64 {
        self.releasable_spare
    }

    pub fn prefix_unlocked_spare(&self) -> u64 {
        self.prefix_unlocked_spare
    }

    /// Net bytes of yielding `CacheKind::Prefix` (plus any state-pool
    /// `CacheKind::Spare` unlocked in the same blocks) that currently yield to
    /// `CacheKind::Bank` under per-byte value comparison.
    pub fn yielding_prefix(&self) -> u64 {
        self.yielding_prefix
    }

    /// Non-bank cache bytes (`GraphSlots`, `Prefix` + any state-pool `Spare`
    /// unlocked by evicting `Prefix`) that currently yield to `CacheKind::Bank`
    /// under the ledger's per-byte value comparison.
    pub(crate) fn yielding_cache(&self) -> u64 {
        let graph_slots = if self.graph_slots_yield_to_bank {
            self.cache_of(CacheKind::GraphSlots)
        } else {
            0
        };
        graph_slots.saturating_add(self.yielding_prefix)
    }

    /// Holdings that compete with the elastic bank against `bank_budget()` /
    /// `pinned_budget()` / `cap()`: total `held()` less non-bank caches that
    /// currently yield to `CacheKind::Bank` ([`Self::yielding_cache`]),
    /// already-evicted free granules waiting in `bank_spare`, and immediately
    /// releasable backed non-bank `Spare` blocks (`releasable_spare`), so
    /// yielding caches or returning pool blocks never falsely trigger a
    /// cascading shrink against `CacheKind::Table` (#614).
    pub(crate) fn held_non_yielding(&self) -> u64 {
        self.held()
            .saturating_sub(self.yielding_cache())
            .saturating_sub(self.bank_spare)
            .saturating_sub(self.releasable_spare)
    }

    /// The one bound on an allocation (Seismic's, through an entry): the
    /// bytes the budget leaves beside what the process has allocated,
    /// releasing bytes included. A claim that took cache in process
    /// allocates those bytes only once their holder freed them.
    pub fn allocatable(&self) -> u64 {
        self.budget().saturating_sub(self.allocated.saturating_add(self.read.credited))
    }

    /// Unclaimed free room available to a non-yielding transient allocation
    /// (such as idle-boundary rehome wave-copy scratch or `<= 16 MiB` disk
    /// import upload buffers): bounded by physical [`Self::allocatable`],
    /// free room beyond [`Self::guarantee`], and `budget - held_now - credited`
    /// (matching [`State::entry_take_unclaimed`] so pre-checks and charges
    /// share one authority and never silently yield cache).
    pub fn unclaimed_transient_room(&self) -> u64 {
        self.allocatable()
            .min(self.free().saturating_sub(self.guarantee()))
            .min(self.budget().saturating_sub(self.held_now().saturating_add(self.credited())))
    }

    /// The speed guarantee: free room the bank's target leaves for growth
    /// that arrives within one reading, others' rise since the reading
    /// before. Nothing of the process's own grows unreserved: a request's
    /// rows draw within its reservation ([`Reservation`]), and a grant's
    /// process's growth is credited against the grant.
    pub fn guarantee(&self) -> u64 {
        self.read.rise
    }

    /// High-water single-reading `guarantee` (`others` rise) observed on this
    /// store since open or the last idle settle: used by runtime bank growth
    /// ([`Self::grow_room`] / [`Self::pinned_grow_room`]) so transient
    /// `guarantee == 0` dips between recurring OS pulses never grow a slot that
    /// cannot survive the next pulse.
    pub fn peak_guarantee(&self) -> u64 {
        self.read.peak_rise
    }

    /// What the process holds past the budget less the guarantee: the
    /// guarantee's room its holdings spend, exact where free room
    /// ([`Self::free`]) reads none.
    pub fn over_guarantee(&self) -> u64 {
        self.held().saturating_add(self.shed).saturating_add(self.guarantee()).saturating_sub(self.budget())
    }

    /// What a claim may take beside what is committed and the guarantee:
    /// free room and every cache, which yields to it.
    pub fn room(&self) -> u64 {
        self.budget().saturating_sub(self.committed.saturating_add(self.guarantee()))
    }

    /// Safe live resident ceiling on a Windows WDDM discrete store
    /// (`headroom(false).resident_budget`), preserving
    /// `wddm_local_resident_reserve` (384–512 MiB) below live `DXGI.Budget`
    /// while bounding directly by `effective_user_cap` without double-taxing it.
    pub fn wddm_resident_budget(&self) -> u64 {
        self.headroom(false).resident_budget
    }

    /// Bytes by which physical resident holdings exceed the dense WDDM
    /// resident ceiling (`min(wddm_resident_budget(), cap)`).
    pub fn wddm_resident_reserve_excess(&self) -> u64 {
        let ceiling = self.wddm_resident_budget();
        let limit = self.cap().map_or(ceiling, |cap| ceiling.min(cap));
        self.physical_resident().saturating_sub(limit)
    }

    /// Room available for resident admission on a live Windows WDDM discrete
    /// store (`wddm_resident_budget() - committed - guarantee`), preserving
    /// `wddm_local_resident_reserve` below live `DXGI.Budget` while bounding
    /// directly by `effective_user_cap` without double-taxing it.
    pub fn wddm_resident_room(&self) -> u64 {
        self.wddm_resident_budget()
            .saturating_sub(self.committed.saturating_add(self.guarantee()))
    }

    /// The boundary B: the most the process may hold, where it stands. Never
    /// falls below `self.committed` (matching `Boundary::cap`), so mandatory
    /// committed admissions between readings stay above floor while optional
    /// elastic caches remain strictly capped.
    pub fn cap(&self) -> Option<u64> {
        self.read.cap.map(|cap| cap.max(self.committed))
    }

    /// OS memory pressure level at the latest reading, if reported.
    pub fn pressure(&self) -> Option<seismic::PressureLevel> {
        self.read.pressure
    }

    /// Whether a change of the process's is not yet shown by the reading.
    pub fn pending(&self) -> bool {
        self.pending
    }

    /// Elastic-cache-only headroom reserved below `budget()`
    /// (`Reading::cache_reserve`): discrete CUDA primary-context reserve or
    /// unified GPU host compaction floor; 0 on plain host stores and wired Metal.
    pub fn cache_reserve(&self) -> u64 {
        self.read.cache_reserve
    }

    /// Host-RAM supply ceiling for unreclaimable (pinned or wired) host
    /// allocations: `(in_use + immediate_supply - pinned_reserve).max(0)`.
    /// Never counts swap/compressor-backed `cold_reclaimable` pages and always
    /// preserves the OS's active reclaim band plus one pool block
    /// (`pinned_reserve`).
    fn pinned_supply_budget(&self) -> u64 {
        let supply = i128::from(self.read.immediate_supply) - i128::from(self.read.pinned_reserve);
        let raw = u64::try_from((i128::from(self.read.in_use()) + supply).max(0)).expect("a store's bytes fit u64");
        self.read.effective_user_cap().map_or(raw, |cap| raw.min(cap))
    }

    /// Host-RAM supply ceiling for elastic wired-Metal (`HostGrant::Wired`)
    /// growth: `(in_use + supply - pinned_reserve).max(0)` clamped by `user_cap`.
    /// Matches `StoreReserveKind::WiredUnified::elastic_bank_budget` (which
    /// includes reconciled in-RAM `cold_reclaimable`, excluding APFS swap) while
    /// keeping `rise` (`others` host pulse) separated from `wired_rise` (#614).
    fn elastic_supply_budget(&self) -> u64 {
        let supply = i128::from(self.read.supply) - i128::from(self.read.pinned_reserve);
        let raw = u64::try_from((i128::from(self.read.in_use()) + supply).max(0)).expect("a store's bytes fit u64");
        self.read.effective_user_cap().map_or(raw, |cap| raw.min(cap))
    }

    /// Single-owner headroom snapshot from [`StoreReservePolicy::compute`].
    fn headroom(&self, allow_critical_veto: bool) -> StoreHeadroom {
        let unclamped_room = u64::try_from(
            (i128::from(self.read.in_use()) + i128::from(self.read.supply)).max(0),
        )
        .expect("a store's bytes fit u64");
        let budget = self
            .read
            .grant
            .map_or(unclamped_room, |grant| grant.min(unclamped_room));
        let immediate_budget = u64::try_from(
            (i128::from(self.read.in_use()) + i128::from(self.read.immediate_supply)).max(0),
        )
        .expect("a store's bytes fit u64");
        self.read.policy.compute(StoreHeadroomInput {
            mode: crate::platform::FitMode::Live,
            total: self.read.total,
            capacity: self.read.capacity,
            budget,
            supply_budget: unclamped_room,
            immediate_budget,
            others: self.read.others,
            grant: self.read.grant,
            unit: self.read.unit,
            guarantee: self.guarantee(),
            cap: self.cap(),
            user_cap: self.read.effective_user_cap(),
            pressure: self.read.pressure,
            allow_critical_veto,
        })
    }

    /// The store's pool block unit at the latest reading (`State::block_unit`).
    pub fn block_unit(&self) -> u64 {
        self.read.unit
    }

    /// Whether runtime elastic bank growth is currently admitted by the
    /// store's paging harm / step-window boundary (`Boundary::admits_growth`).
    pub fn admits_growth(&self) -> bool {
        self.read.grows
    }

    /// Effective budget ceiling for elastic bank holdings (`hold_room`,
    /// `grow_room`, `import_room`, and runtime shrink derivation), delegated
    /// to the single-owner [`StoreReservePolicy::compute`]:
    /// - on a wired GPU ceiling (`HostGrant::Wired`, e.g. Apple Silicon Metal),
    ///   bank buffers are unreclaimable wired host memory (`Wiring::Wired`), so
    ///   they obey the same physical law as pinned host tiers
    ///   ([`Self::pinned_supply_budget`]: never spending `cold_reclaimable` and
    ///   always preserving `pinned_reserve` = `reclaim_band + unit`), bounded by
    ///   `grant - unit` (where `grant` already excludes `Ceiling::execution_reserve()`);
    /// - on unwired unified GPU host stores, bounds by `immediate_supply` minus
    ///   `cache_reserve` and one `unit` cushion (and `grant - cache_reserve - unit`);
    /// - on discrete stores, delegates to
    ///   [`DiscreteCacheReservePolicy::safe_occupancy`] (`WddmLocal` reserves
    ///   `wddm_local_cache_reserve` below `budget()`, and `Fixed` subtracts
    ///   `cache_reserve`).
    pub fn bank_budget(&self) -> u64 {
        self.headroom(false).elastic_bank_budget
    }

    /// Hard ceiling above which external budget/supply pressure triggers
    /// elastic bank shrink ([`StoreHeadroom::elastic_bank_hold_ceiling`]):
    /// equals [`Self::bank_budget`] on discrete/unwired/host stores, and
    /// retains the `unit`-wide hysteresis cushion below `min(immediate_budget -
    /// reclaim_band, wired_cap)` on wired unified Metal stores.
    pub fn bank_hold_ceiling(&self) -> u64 {
        self.headroom(false).elastic_bank_hold_ceiling
    }

    /// Bytes by which live physical residency exceeds `min(bank_hold_ceiling(), cap())`:
    /// on Windows WDDM discrete devices (`WddmLocal`), equals `wddm_reserve - live_left`
    /// at the reading instant; on non-WDDM discrete CUDA/Vulkan (`Fixed`), equals
    /// fixed elastic-headroom deficit; on UMA/Metal, equals compaction / wired /
    /// reclaim-band excess.
    pub fn bank_reserve_excess(&self) -> u64 {
        let ceiling = self.bank_hold_ceiling();
        let limit = self.cap().map_or(ceiling, |cap| ceiling.min(cap));
        self.physical_resident().saturating_sub(limit)
    }

    /// Ceiling that runtime committed admissions (`AdmitBudget::Store`)
    /// proactively preserve by reclaiming backed elastic cache before eating
    /// into the store's reserve band:
    /// - On discrete device stores (`StoreReserveKind::Discrete`: Windows WDDM
    ///   `WddmLocal`, Linux CUDA/Vulkan `Fixed`), which have
    ///   no OS paging/pressure `Boundary`, returns [`Self::bank_hold_ceiling`]
    ///   so committed KV/scratch/component allocations never silently push VRAM
    ///   into WDDM VidMm or AMDGPU TTM paging while backed elastic cache sits
    ///   above floor.
    /// - On live-budget unwired unified GPU stores (`StoreReserveKind::UnwiredUnified`
    ///   with `HostGrant::Budget`, e.g. Linux/Windows Vulkan APUs where
    ///   `VK_EXT_memory_budget` is tighter than host RAM and OS paging pressure
    ///   does not fire at the GPU budget ceiling), returns
    ///   [`Self::bank_hold_ceiling`] so `provision()` proactively reclaims
    ///   backed `CacheKind::Bank`/`Table` to preserve `cache_reserve` below
    ///   `grant` instead of packing `allocated` to 0–162 KiB below `budget()`.
    /// - On host-backed stores without a live GPU budget (`Host`,
    ///   `WiredUnified`, and static `HostGrant::Limit` `UnwiredUnified`), where
    ///   OS paging/pressure `Boundary` governs shortages and elastic cache
    ///   follows `bank_hold_ceiling()` at flight boundaries, returns
    ///   [`Self::budget`].
    ///
    /// Mandatory committed admission refusal (`Err(Short)`) always remains
    /// bounded by full [`Self::budget`] once backed cache is exhausted.
    pub(crate) fn admission_reserve_ceiling(&self) -> u64 {
        match self.read.policy.kind {
            StoreReserveKind::Discrete {
                policy: crate::memory::supply::DiscreteCacheReservePolicy::WddmLocal,
                ..
            } if self.cache_of(CacheKind::Bank) == 0 => self.wddm_resident_budget(),
            StoreReserveKind::Discrete { .. } => self.bank_hold_ceiling(),
            StoreReserveKind::UnwiredUnified { .. } if self.read.live_gpu_budget => {
                self.bank_hold_ceiling()
            }
            StoreReserveKind::Host { .. }
            | StoreReserveKind::WiredUnified { .. }
            | StoreReserveKind::UnwiredUnified { .. } => self.budget(),
        }
    }

    /// Room available to elastic bank growth under `rise` (host supply pulse)
    /// and `wired_rise` (wired ceiling pulse).
    fn room_for_growth(&self, rise: u64, wired_rise: u64) -> u64 {
        self.room_for_growth_with(rise, wired_rise, self.yielding_cache())
    }

    /// Single-owner growth-room calculation under `rise`, `wired_rise`, and
    /// `reclaimed_cache` bytes of non-bank cache treated as available to bank
    /// growth.
    fn room_for_growth_with(&self, rise: u64, wired_rise: u64, reclaimed_cache: u64) -> u64 {
        self.room_for_growth_after_release(rise, wired_rise, 0, reclaimed_cache)
    }

    /// Single-owner growth-room calculation if `released_committed` bytes of
    /// committed holdings (e.g. a bound optional component) and
    /// `reclaimed_cache` bytes of non-bank cache yield to the bank.
    fn room_for_growth_after_release(
        &self,
        rise: u64,
        wired_rise: u64,
        released_committed: u64,
        reclaimed_cache: u64,
    ) -> u64 {
        match (self.read.ceiling, self.read.grant) {
            (Some(_), Some(grant)) => {
                let supply_budget = self.elastic_supply_budget().saturating_sub(rise);
                let wired_budget = grant
                    .saturating_sub(self.read.unit)
                    .saturating_sub(wired_rise);
                self.room_in_after_release(
                    supply_budget.min(wired_budget),
                    0,
                    released_committed,
                    reclaimed_cache,
                )
            }
            _ => self.room_in_after_release(self.bank_budget(), rise, released_committed, reclaimed_cache),
        }
    }

    /// Apply the paging harm / step-window growth gate to `room`: when growth
    /// is gated (`!self.read.grows`), cap at current bank holdings.
    fn gate_growth(&self, room: u64) -> u64 {
        let bank = self.cache_of(CacheKind::Bank) + self.cache_of(CacheKind::Table) + self.bank_spare;
        match self.read.grows {
            true => room,
            false => room.min(bank),
        }
    }

    /// The room the store leaves the bank and its records pool's spare
    /// granules before growth's harm/step gate (`Self::target`): `bank_budget`
    /// less committed memory, other caches, unreleased shed cache, and the
    /// growth rise (`read.rise` against host supply and `read.wired_rise`
    /// against a wired GPU ceiling's grant), bounded by `cap`. Load import
    /// sizes what the store's room holds at open (`experts::derived::import_target`).
    pub fn import_room(&self) -> u64 {
        self.room_for_growth(self.guarantee(), self.read.wired_rise)
    }

    /// Total elastic bank room for `BankHolding::Experts` during one-shot
    /// post-startup settlement (`settle_bank_after_startup` /
    /// `settle_device_bank_sync`):
    /// - uses ungated load-import room (`import_room` / `unwired_uma_import_room`)
    ///   because startup settlement is the deferred load-time import (guarded
    ///   per OS block on the resize thread) and runs right after
    ///   `settled_read_after(..., true)` before runtime `Boundary::admits_growth`
    ///   opens;
    /// - deducts already-claimed `CacheKind::Table` records (which
    ///   `Ledger::backing` does not reclaim for `Experts`) and
    ///   `device_growth_reserve` (parked head/component bytes);
    /// - on unified host stores (both wired Metal and unwired UMA), preserves
    ///   `unallocated_prefill_reserve(prefill_idle_class_bytes)` so startup
    ///   never overshoots into Request 1's prefill arena only to evict slots
    ///   and lose `RunStage::Resident` on the very first prompt.
    pub fn startup_bank_room(
        &self,
        prefill_idle_class_bytes: u64,
        device_growth_reserve: u64,
    ) -> u64 {
        let table = self.cache_of(CacheKind::Table);
        if self.is_unwired_unified_host() {
            self.unwired_uma_import_room(
                prefill_idle_class_bytes.max(device_growth_reserve),
                0,
            )
            .saturating_sub(table)
        } else if self.is_wired_unified_host() {
            self.import_room()
                .saturating_sub(table)
                .saturating_sub(self.unallocated_prefill_reserve(prefill_idle_class_bytes))
                .saturating_sub(device_growth_reserve)
        } else {
            self.import_room()
                .saturating_sub(table)
                .saturating_sub(device_growth_reserve)
        }
    }

    /// The room the store leaves the bank and its records pool's spare
    /// granules for holding already-resident slots without subtracting the
    /// transient `guarantee` derivative a second time (`budget` already
    /// reflects others' growth).
    pub fn hold_room(&self) -> u64 {
        self.hold_room_with(self.yielding_cache())
    }

    /// Counterfactual [`Self::hold_room`] if exactly `reclaimed_cache` bytes of
    /// non-bank cache (`GraphSlots` or `Prefix`) yield to the bank.
    pub fn hold_room_with(&self, reclaimed_cache: u64) -> u64 {
        self.hold_room_after_release(0, reclaimed_cache)
    }

    /// Counterfactual [`Self::hold_room`] if `released_committed` bytes of
    /// committed holdings (e.g. a bound optional component) and
    /// `reclaimed_cache` bytes of non-bank cache yield to the bank.
    pub fn hold_room_after_release(&self, released_committed: u64, reclaimed_cache: u64) -> u64 {
        self.room_in_after_release(self.bank_budget(), 0, released_committed, reclaimed_cache)
    }

    /// OS/container reserve preserved in immediate supply for unreclaimable
    /// pinned host allocations (`Reading::pinned_reserve`): 0 on device stores.
    pub fn pinned_reserve(&self) -> u64 {
        self.read.pinned_reserve
    }

    /// Structural static usable capacity for pinned host staging
    /// (`static_os_ram_usable`), excluding OS working-set headroom without
    /// double-counting explicit `--ram-reserve`.
    pub fn pinned_capacity(&self) -> u64 {
        self.read.pinned_capacity
    }

    /// OS active reclaim band (`StoreReservePolicy::reclaim_band`): 0 on device stores.
    pub fn reclaim_band(&self) -> u64 {
        self.read.policy.reclaim_band()
    }

    /// What the process may hold in the store for unreclaimable pinned host
    /// allocations: `min(grant, in_use + immediate_supply - pinned_reserve)`,
    /// never counting swap-backed `cold_reclaimable` pages and always keeping
    /// the OS/container clean-page-cache reserve intact.
    pub fn pinned_budget(&self) -> u64 {
        self.headroom(false).pinned_budget
    }

    /// What a pinned host allocation may take beside committed memory and the
    /// guarantee: `pinned_budget` less committed memory and `guarantee`.
    pub fn pinned_room(&self) -> u64 {
        self.pinned_budget().saturating_sub(self.committed.saturating_add(self.guarantee()))
    }

    /// The room the store leaves a pinned host bank and its records pool's
    /// spare granules before growth's harm/step gate: `pinned_budget` less
    /// committed memory, other caches, unreleased shed cache, and `guarantee`,
    /// bounded by `cap`.
    pub fn pinned_import_room(&self) -> u64 {
        self.room_in(self.pinned_budget(), self.guarantee())
    }

    /// The room the store leaves a pinned host bank for holding already-resident
    /// slots without subtracting the transient `guarantee` derivative a second
    /// time.
    pub fn pinned_hold_room(&self) -> u64 {
        self.pinned_hold_room_with(self.yielding_cache())
    }

    /// Counterfactual [`Self::pinned_hold_room`] if exactly `reclaimed_cache`
    /// bytes of non-bank cache yield to the pinned host bank.
    pub fn pinned_hold_room_with(&self, reclaimed_cache: u64) -> u64 {
        self.room_in_with(self.pinned_budget(), 0, reclaimed_cache)
    }

    /// Runtime growth target for a pinned host bank: [`Self::pinned_import_room`]
    /// when growth is admissible, else capped at current bank holdings.
    pub fn pinned_target(&self) -> u64 {
        self.gate_growth(self.pinned_import_room())
    }

    /// Runtime growth room for a pinned host bank (`experts::derived::derive`):
    /// reserves the time-decayed `peak_rise` envelope (at least instantaneous
    /// `guarantee()`) so transient `guarantee == 0` dips between recurring OS
    /// pulses do not grow into the pulse band while large exogenous releases
    /// still regrow immediately.
    pub fn pinned_grow_room(&self) -> u64 {
        let rise = self.read.rise.max(self.read.peak_rise);
        self.gate_growth(self.room_in(self.pinned_budget(), rise))
    }

    /// Live pinned-host headroom for a fresh `sample` taken during background
    /// host-tier growth, preserving this store's OS/container reserve
    /// (`pinned_os_reserve + reclaim_band + unit`), `guarantee` (others' rise),
    /// competing unbacked ledger commitments, live anonymous swap growth
    /// (`sample.evicted_anon - self.read.evicted_anon`), and any standing
    /// boundary `cap` / `user_cap`.
    pub fn live_pinned_headroom(&self, sample: &seismic::HostSample) -> u64 {
        self.live_pinned_headroom_with_reserved(sample, 0)
    }

    /// Like [`Self::live_pinned_headroom`], crediting `self_reserved_unbacked`
    /// bytes already pre-claimed on the ledger for THIS in-progress growth so
    /// the growth does not double-count itself while still deducting all
    /// competing unrelated unbacked commitments (loads, uploads, reservations).
    pub fn live_pinned_headroom_with_reserved(
        &self,
        sample: &seismic::HostSample,
        self_reserved_unbacked: u64,
    ) -> u64 {
        // On a discrete GPU's `HostRam` ledger, `CacheKind::Table` holds
        // pageable `HostOverflow` which yields synchronously to pinned
        // `HostTier` (`Ledger::backing_pinned`) and is demand-allocated lazily
        // (showing in OS `immediate_supply` as soon as pages fault in). Do not
        // let unallocated yielding `HostOverflow` reserve starve pinned
        // `HostTier` backing; all other unbacked ledger commitments are deducted.
        let competing_unbacked = self
            .held_now()
            .saturating_sub(self.cache_of(CacheKind::Table))
            .saturating_sub(self.allocated)
            .saturating_sub(self_reserved_unbacked);
        let newly_evicted = sample.evicted_anon.saturating_sub(self.read.evicted_anon);
        StoreReservePolicy::host_for_sample(sample, u64::MAX).live_incremental_headroom(
            LiveIncrementalInput {
                immediate_supply: Reading::host(sample).immediate_supply(),
                pressure: sample.pressure,
                allow_pressure_veto: false,
                unit: self.read.unit,
                rise: self.guarantee(),
                allocated: self.allocated,
                credited: self.read.credited,
                competing_unbacked,
                extra_demand: 0,
                newly_evicted,
                wired_room: None,
                grant: None,
                cap: self.cap(),
                user_cap: self.read.effective_user_cap().or(sample.user_cap),
                discrete_live: None,
            },
        )
    }

    /// Whether this store is an unwired unified GPU host store (e.g. Linux
    /// CUDA/Vulkan UMA with `HostGrant::Limit` / `HostGrant::Budget` and a
    /// non-zero `/proc/zoneinfo` compaction `cache_reserve`, as distinct from
    /// discrete VRAM or wired Apple Metal `recommendedMaxWorkingSetSize`).
    pub fn is_unwired_unified_host(&self) -> bool {
        self.read.policy.is_unwired_unified()
    }

    /// Whether this store is a wired unified GPU host store (Apple Silicon
    /// Metal `HostGrant::Wired`).
    pub fn is_wired_unified_host(&self) -> bool {
        self.read.policy.is_wired_unified()
    }

    /// Whether this store is a Windows WDDM discrete device store
    /// (`DiscreteCacheReservePolicy::WddmLocal`), whose live `DXGI.Budget` can
    /// tighten mid-growth and must be checked per slot during elastic bank
    /// growth ([`Self::live_wddm_bank_headroom`]).
    pub fn is_wddm_local(&self) -> bool {
        self.read.policy.is_wddm_local()
    }

    /// Live incremental headroom for `BankTier::Bank` growth on a Windows WDDM
    /// discrete device store (`Self::is_wddm_local`), evaluated per slot from a
    /// live device query `(live_budget, live_left)` before allocating a new OS
    /// block:
    /// `live_left - wddm_local_cache_reserve(live_budget) - guarantee - competing_unbacked`,
    /// bounded by any standing `cap`. Stops immediately with 0 overshoot slots
    /// if WDDM snaps `DXGI.Budget` back downward mid-growth.
    pub fn live_wddm_bank_headroom(
        &self,
        live_budget: u64,
        live_left: u64,
        self_reserved_unbacked: u64,
    ) -> u64 {
        let competing_unbacked = self
            .held_now()
            .saturating_sub(self.allocated)
            .saturating_sub(self_reserved_unbacked);
        self.read.policy.live_incremental_headroom(LiveIncrementalInput {
            immediate_supply: 0,
            pressure: None,
            allow_pressure_veto: false,
            unit: self.read.unit,
            rise: self.guarantee(),
            allocated: self.allocated,
            credited: self.read.credited,
            competing_unbacked,
            extra_demand: 0,
            newly_evicted: 0,
            wired_room: None,
            grant: None,
            cap: self.cap(),
            user_cap: self.read.effective_user_cap(),
            discrete_live: Some((live_budget, live_left)),
        })
    }

    /// Portion of `planned_prefill_reserve` not yet physically held in
    /// non-yielding `CacheKind::GraphSlots` on this store. Shared single owner
    /// across unwired UMA bank admission (`unwired_uma_incremental_headroom`)
    /// and discrete pinned host-tier admission (`clamped_host_slots`,
    /// `begin_host_backing`, `host_guard`, `derive`, `pinned_bank_growth_room`).
    pub fn unallocated_prefill_reserve(&self, planned_prefill_reserve: u64) -> u64 {
        if self.graph_slots_yield_to_bank() {
            planned_prefill_reserve
        } else {
            planned_prefill_reserve.saturating_sub(self.cache_of(CacheKind::GraphSlots))
        }
    }

    /// Single-owner unwired-UMA HostRam-ledger admissible capacity calculation
    /// across load settlement (`unwired_uma_settlement_room`), load import
    /// (`unwired_uma_import_room`), runtime derivation (`unwired_uma_grow_room`),
    /// and per-OS-block growth guards (`live_uma_bank_headroom`):
    /// - prices incremental backing directly against `immediate_supply`
    ///   (`free_beyond_target + clean_cache`), never consuming swap-backed
    ///   `cold_reclaimable`, never adding uncharged `rest_bytes` as bank room,
    ///   and never double-subtracting `rest_bytes` already reflected in
    ///   `immediate_supply`;
    /// - reserves `cache_reserve`, one `unit` cushion, `rise` (`guarantee` /
    ///   `peak_guarantee`), competing unbacked ledger commitments
    ///   (`(held_now - allocated) - self_reserved_unbacked`, where
    ///   `self_reserved_unbacked` credits only the still-unbacked portion of
    ///   THIS growth already claimed on the ledger before backing), unallocated
    ///   `planned_prefill_reserve` (crediting `GraphSlots` only when retained
    ///   and excluded from bank room, i.e. `!graph_slots_yield_to_bank()`),
    ///   any unclaimed `remaining_non_bank_load`, and live anonymous swap
    ///   growth (`newly_evicted`);
    /// - bounds by any standing `grant`, boundary `cap`, and `user_cap`.
    ///   Sustained host stalls are handled separately in the growth guard
    ///   (`experts::bank::resize`) rather than collapsing capacity to 0 on a
    ///   single instantaneous `PressureLevel::Critical` tick.
    #[allow(clippy::too_many_arguments)]
    fn unwired_uma_incremental_headroom(
        &self,
        immediate_supply: i64,
        rise: u64,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
        self_reserved_unbacked: u64,
    ) -> u64 {
        self.unwired_uma_incremental_headroom_with_grant(
            immediate_supply,
            rise,
            planned_prefill_reserve,
            remaining_non_bank_load,
            self_reserved_unbacked,
            0,
            self.read.grant,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn unwired_uma_incremental_headroom_with_grant(
        &self,
        immediate_supply: i64,
        rise: u64,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
        self_reserved_unbacked: u64,
        newly_evicted: u64,
        grant: Option<u64>,
    ) -> u64 {
        let competing_unbacked = self
            .held_now()
            .saturating_sub(self.allocated)
            .saturating_sub(self_reserved_unbacked);
        let extra_demand = self
            .unallocated_prefill_reserve(planned_prefill_reserve)
            .saturating_add(remaining_non_bank_load);
        let policy = StoreReservePolicy {
            kind: StoreReserveKind::UnwiredUnified {
                cache_reserve: self.read.cache_reserve,
                reclaim_band: self.read.policy.reclaim_band(),
            },
            max_allocation_bytes: u64::MAX,
        };
        policy.live_incremental_headroom(LiveIncrementalInput {
            immediate_supply,
            pressure: None,
            allow_pressure_veto: false,
            unit: self.read.unit,
            rise,
            allocated: self.allocated,
            credited: self.read.credited,
            competing_unbacked,
            extra_demand,
            newly_evicted,
            wired_room: None,
            grant,
            cap: self.cap(),
            user_cap: self.read.effective_user_cap(),
            discrete_live: None,
        })
    }

    /// Total non-displacing settlement room on an unwired unified host store
    /// (`planning::Budget::live_ledger`): reclaimable caches (`self.cache()`,
    /// which already includes `PoolClass::Records` spare blocks via
    /// `State::count(Holding::Pool(_))`) plus
    /// [`Self::unwired_uma_incremental_headroom`] (the planner prices non-bank
    /// load and `prefill_idle_class_bytes` out of this room itself).
    pub fn unwired_uma_settlement_room(&self) -> u64 {
        self.cache()
            .saturating_add(self.unwired_uma_incremental_headroom(
                self.read.immediate_supply,
                self.guarantee(),
                0,
                0,
                0,
            ))
    }

    /// Total elastic bank room (current bank holdings plus admissible
    /// incremental growth) at load import on an unwired unified host store.
    pub fn unwired_uma_import_room(
        &self,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
    ) -> u64 {
        let bank = self.cache_of(CacheKind::Bank) + self.cache_of(CacheKind::Table) + self.bank_spare;
        bank.saturating_add(self.unwired_uma_incremental_headroom(
            self.read.immediate_supply,
            self.guarantee(),
            planned_prefill_reserve,
            remaining_non_bank_load,
            0,
        ))
    }

    /// Total elastic bank growth room (current bank holdings plus admissible
    /// incremental growth, gated by `grows` and clamped by multi-heap
    /// `max_block_left` so `derived::derive` never launches doomed growths that
    /// `device_bank_guard` immediately aborts under cross-heap fragmentation)
    /// for `derived::derive` on an unwired unified host store.
    pub fn unwired_uma_grow_room(
        &self,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
    ) -> u64 {
        let bank = self.cache_of(CacheKind::Bank) + self.cache_of(CacheKind::Table) + self.bank_spare;
        let incremental = self.unwired_uma_incremental_headroom(
            self.read.immediate_supply,
            self.peak_guarantee(),
            planned_prefill_reserve,
            remaining_non_bank_load,
            0,
        );
        let incremental = self
            .read
            .max_block_left
            .map_or(incremental, |max_block| incremental.min(max_block));
        let room = bank.saturating_add(incremental);
        self.gate_growth(room)
    }

    /// Live incremental headroom for `BankTier::Bank` growth on an unwired
    /// unified GPU host store (`Self::is_unwired_unified_host`), evaluated
    /// against a fresh `sample` taken before each OS block on the resize
    /// thread. `self_reserved_unbacked` is the still-unbacked portion of THIS
    /// growth already claimed on the ledger before backing began, credited so
    /// the growth does not double-count itself while still deducting all
    /// competing unrelated unbacked commitments. Delegates to the single-owner
    /// [`Self::unwired_uma_incremental_headroom_with_grant`], deducting live
    /// anonymous swap growth (`sample.evicted_anon - self.read.evicted_anon`).
    ///
    /// Does not check `self.read.grows`: `Boundary::admits_growth()` is a
    /// between-growth gate enforced before starting a resize, whereas an
    /// in-progress multi-slot growth's own `live_allocated` delta opens
    /// `Boundary::step` (flipping `read.grows` false) while slots are still
    /// backing. Per-slot immediate supply, `newly_evicted`, grant, and
    /// standing `cap` / `user_cap` remain enforced on every slot, while
    /// sustained host stalls are confirmed separately in `experts::bank::resize`.
    pub fn live_uma_bank_headroom(
        &self,
        sample: &seismic::HostSample,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
        self_reserved_unbacked: u64,
    ) -> u64 {
        self.live_uma_bank_headroom_with_grant(
            sample,
            None,
            planned_prefill_reserve,
            remaining_non_bank_load,
            self_reserved_unbacked,
        )
    }

    /// Like [`Self::live_uma_bank_headroom`], incorporating a fresh live
    /// Vulkan unified heap grant (`device.unified_heap_headroom()`) sampled
    /// before each OS block on the resize thread:
    /// - bounds `dedicated_free` by live `device_local_left` (never adding
    ///   already-allocated dedicated VRAM into `immediate_supply`);
    /// - deducts live anonymous swap growth (`sample.evicted_anon -
    ///   self.read.evicted_anon`) so swap-out during a growth burst never
    ///   fabricates phantom free headroom;
    /// - updates the grant ceiling to live `allocated + credited + grant.left`
    ///   (so mid-growth WDDM budget drops such as `dwm.exe` stop growth with
    ///   0 overshoot);
    /// - bounds single-block incremental headroom by `grant.max_block_left` so
    ///   cross-heap fragmentation stops cleanly before `block_kinds` refuses.
    pub fn live_uma_bank_headroom_with_grant(
        &self,
        sample: &seismic::HostSample,
        live_grant: Option<seismic::memory::Grant>,
        planned_prefill_reserve: u64,
        remaining_non_bank_load: u64,
        self_reserved_unbacked: u64,
    ) -> u64 {
        let (dedicated_free, effective_grant, max_block_left) = match live_grant {
            Some(grant) => {
                let ded_free = self
                    .read
                    .dedicated
                    .min(grant.device_local_left.unwrap_or(grant.left));
                let live_ceiling = self
                    .allocated
                    .saturating_add(self.read.credited)
                    .saturating_add(grant.left)
                    .min(self.read.capacity);
                (ded_free, Some(live_ceiling), grant.max_block_left)
            }
            None => (self.read.dedicated_free, self.read.grant, self.read.max_block_left),
        };
        let newly_evicted = sample.evicted_anon.saturating_sub(self.read.evicted_anon);
        let os_reading = Reading::host(sample);
        if self.read.dedicated > 0 {
            let os_reserve = crate::memory::headroom::windows_uma_bank_reserve(sample.total);
            if os_reading.immediate_supply() < i64::try_from(os_reserve).unwrap_or(i64::MAX) {
                return 0;
            }
        }
        let immediate_supply = os_reading
            .with_dedicated_free(self.read.dedicated, dedicated_free)
            .immediate_supply();
        let headroom = self.unwired_uma_incremental_headroom_with_grant(
            immediate_supply,
            self.guarantee(),
            planned_prefill_reserve,
            remaining_non_bank_load,
            self_reserved_unbacked,
            newly_evicted,
            effective_grant,
        );
        max_block_left.map_or(headroom, |max_block| headroom.min(max_block))
    }

    /// Live incremental headroom for `BankTier::Bank` growth on a wired unified
    /// GPU host store (Apple Silicon Metal `HostGrant::Wired`), evaluated
    /// against a fresh `sample` taken before each OS block on the resize
    /// thread:
    /// - vetoes optional growth while macOS reports `Warn` / `Critical` memory
    ///   pressure;
    /// - includes reconciled in-RAM `cold_reclaimable` (swap-free idle inactive
    ///   page compression savings) alongside `immediate_supply`, and subtracts
    ///   only unbacked eviction (`Δevicted_anon - Δcold_reclaimable`) so normal
    ///   in-RAM compression of idle desktop apps does not prematurely halt
    ///   growth while unbacked compression/SSD swap still cancels phantom free
    ///   refills 1-for-1 (#383, #614);
    /// - bounds by both the live wired ceiling (`limit - wire_count -
    ///   execution_reserve - unit`) and any standing boundary `cap`.
    ///
    /// Does not check `self.read.grows`: `Boundary::admits_growth()` is a
    /// between-growth gate enforced before starting a resize, whereas an
    /// in-progress multi-slot growth's own `live_allocated` delta opens
    /// `Boundary::step` (flipping `read.grows` false) inside macOS's 1 s
    /// `host_statistics64` window.
    pub fn live_wired_bank_headroom(
        &self,
        sample: &seismic::HostSample,
        self_reserved_unbacked: u64,
    ) -> u64 {
        let competing_unbacked = self
            .held_now()
            .saturating_sub(self.allocated)
            .saturating_sub(self_reserved_unbacked);
        let immediate_supply = Reading::host(sample).immediate_supply();
        let live_cold = self.reconciled_cold_supply(sample, sample.total, i128::from(immediate_supply));
        let newly_swapped = sample.swap_used.saturating_sub(self.read.swap_used);
        let live_supply = immediate_supply.saturating_add(i64::try_from(live_cold).unwrap_or(i64::MAX));
        let wired_room = match (self.read.ceiling, sample.wired) {
            (Some(ceiling), Some(wired)) => {
                let effective_limit = match wired.limit {
                    seismic::WiredLimit::OsDefault => ceiling.limit,
                    seismic::WiredLimit::Set(bytes) => bytes.min(ceiling.limit),
                };
                // Reconcile un-flushed own Metal wired releases (matching
                // `State::read`) so bank settlement/regrowth right after
                // startup upload releases or shrink-then-regrow does not stall
                // on lagged `AGXAccelerator` counters while still catching any
                // concurrent external GPU competitor above `wired_others`.
                let deferred_own = if self.pending_wired_release > 0
                    && wired.at < self.read.at.at() + seismic::IOGPU_WIRE_RELEASE_LAG
                {
                    let raw_others_wired = wired.wire_count.saturating_sub(self.wired);
                    raw_others_wired
                        .saturating_sub(self.read.wired_others)
                        .min(self.pending_wired_release)
                } else {
                    0
                };
                let effective_wired = wired.wire_count.saturating_sub(deferred_own);
                Some(
                    effective_limit
                        .saturating_sub(effective_wired)
                        .saturating_sub(ceiling.execution_reserve()),
                )
            }
            _ => None,
        };
        let policy = StoreReservePolicy {
            kind: StoreReserveKind::WiredUnified {
                reclaim_band: sample.reclaim_band,
                wired_limit: self.read.ceiling.map_or(self.read.total, |c| c.limit),
            },
            max_allocation_bytes: u64::MAX,
        };
        policy.live_incremental_headroom(LiveIncrementalInput {
            immediate_supply: live_supply,
            pressure: sample.pressure,
            allow_pressure_veto: true,
            unit: self.read.unit,
            rise: self.guarantee(),
            allocated: self.allocated,
            credited: self.read.credited,
            competing_unbacked,
            extra_demand: 0,
            newly_evicted: newly_swapped,
            wired_room,
            grant: self.read.grant,
            cap: self.cap(),
            user_cap: self.read.effective_user_cap().or(sample.user_cap),
            discrete_live: None,
        })
    }

    /// Whether faulting `batch_bytes` into already-allocated UMA bank slabs
    /// (for example during idle `rehome_and_fill_homes` SSD import on macOS
    /// Metal or unwired Linux/Windows UMA, where buffers are demand-paged into
    /// `phys_footprint` on first write) stays above the store's OS supply
    /// reserve without triggering OS memory pressure or swap growth. Non-UMA
    /// stores always return `true` because their device slabs are already
    /// physically backed.
    pub fn allows_uma_slab_fault(&self, sample: &seismic::HostSample, batch_bytes: u64) -> bool {
        let unwired_uma = self.is_unwired_unified_host();
        let wired_uma = !unwired_uma && self.wired_limit().is_some();
        if !unwired_uma && !wired_uma {
            return true;
        }
        if matches!(
            sample.pressure,
            Some(seismic::PressureLevel::Warn | seismic::PressureLevel::Critical)
        ) {
            return false;
        }
        let immediate = Reading::host(sample).immediate_supply();
        if wired_uma {
            let live_cold = self.reconciled_cold_supply(sample, sample.total, i128::from(immediate));
            let newly_swapped = sample.swap_used.saturating_sub(self.read.swap_used);
            let live_supply = i128::from(immediate) + i128::from(live_cold) - i128::from(newly_swapped);
            let reserve = i128::from(self.read.pinned_reserve)
                + i128::from(self.guarantee())
                + i128::from(batch_bytes);
            live_supply >= reserve
        } else {
            let newly_evicted = sample.evicted_anon.saturating_sub(self.read.evicted_anon);
            let live_supply = i128::from(immediate) - i128::from(newly_evicted);
            let reserve = i128::from(self.read.cache_reserve.max(self.read.pinned_reserve))
                + i128::from(self.guarantee())
                + i128::from(batch_bytes);
            live_supply >= reserve
        }
    }

    /// Reconcile `host.supply.cold_reclaimable` against this ledger's own
    /// resident/unwired pages and compressed-store occupancy via the
    /// single-owner conservation laws [`reconcile_own_residency`] and
    /// [`reconcile_unobserved_cold_supply`], shared across live wired headroom
    /// and `magnitude hardware` physical free reporting (#614).
    fn reconciled_cold_supply(&self, host: &seismic::HostSample, total_bytes: u64, immediate_free: i128) -> u64 {
        if host.cold.own.is_some() || host.harm.is_none() || self.is_unwired_unified_host() {
            return host.supply.cold_reclaimable;
        }
        let immediate_used = u64::try_from((i128::from(total_bytes) - immediate_free).max(0)).unwrap_or(0);
        let unwired = match host.wired {
            Some(wired) => self.wired.saturating_sub(wired.wire_count),
            None => 0,
        };
        let own = reconcile_own_residency(
            self.allocated,
            self.wired,
            unwired,
            host.wired.is_some(),
            host.own_reclaimed,
        );
        let own_idle = self.cache_of[CacheKind::Prefix.index()]
            .saturating_add(self.cache_of[CacheKind::Drafter.index()])
            .saturating_add(self.cache_of[CacheKind::Vision.index()])
            .saturating_add(self.cache_of[CacheKind::Spare.index()]);
        reconcile_unobserved_cold_supply(
            host.supply.cold_reclaimable,
            immediate_used,
            own.resident,
            own.stored,
            own.pageable_resident,
            own_idle,
        )
    }

    /// Physical free bytes of host RAM from a fresh `host` sample reconciled
    /// against this ledger's resident memory via the same conservation law as
    /// `State::cold_supply`: when the OS cannot isolate our own cold pages
    /// (`host.cold.own.is_none()`), our own resident pages, compressed store,
    /// and stale inactive snapshots are never counted as free RAM in
    /// `magnitude hardware` (#614).
    pub fn reconcile_host_physical_free(&self, host: &seismic::HostSample, os_capacity: u64) -> u64 {
        let os_total = host.total.saturating_add(host.user_reserve).min(os_capacity);
        let immediate_free = i128::from(host.supply.free_beyond_target)
            + i128::from(host.supply.clean_cache)
            + i128::from(host.user_reserve);
        let cold = self.reconciled_cold_supply(host, os_total, immediate_free);
        u64::try_from((immediate_free + i128::from(cold)).max(0))
            .unwrap_or(u64::MAX)
            .min(os_total)
    }

    /// Highest live per-byte [`Value`] of held `CacheKind::Bank` entries
    /// (seconds saved per byte held), or [`Value::NONE`] when unvalued.
    pub fn bank_value(&self) -> Value {
        self.bank_value
    }

    /// Whether `CacheKind::GraphSlots` yields to `CacheKind::Bank` growth
    /// under the ledger's per-byte value comparison (`Value`).
    pub fn graph_slots_yield_to_bank(&self) -> bool {
        self.graph_slots_yield_to_bank
    }

    /// Whether `CacheKind::Prefix` yields to `CacheKind::Bank` growth
    /// under the ledger's per-byte value comparison (`Value`).
    pub fn prefix_yields_to_bank(&self) -> bool {
        self.prefix_yields_to_bank
    }

    fn room_in(&self, budget: u64, reserve: u64) -> u64 {
        self.room_in_with(budget, reserve, self.yielding_cache())
    }

    fn room_in_with(&self, budget: u64, reserve: u64, reclaimed_cache: u64) -> u64 {
        self.room_in_after_release(budget, reserve, 0, reclaimed_cache)
    }

    fn room_in_after_release(
        &self,
        budget: u64,
        reserve: u64,
        released_committed: u64,
        reclaimed_cache: u64,
    ) -> u64 {
        let bank = self.cache_of(CacheKind::Bank)
            + self.cache_of(CacheKind::Table)
            + self.bank_spare
            + self.releasable_spare
            + reclaimed_cache;
        let committed_after = self.committed.saturating_sub(released_committed);
        let beside = committed_after
            .saturating_add(self.cache.saturating_sub(bank))
            .saturating_add(self.shed);
        let room = budget.saturating_sub(beside.saturating_add(reserve));
        self.read
            .cap
            .map(|cap| cap.max(committed_after))
            .map_or(room, |cap| room.min(cap.saturating_sub(beside)))
    }

    /// Additional admissible bytes available to elastic bank growth above
    /// current bank/table/bank-spare holdings if `reclaimed_cache` bytes of
    /// non-bank cache (`GraphSlots` or `Prefix`) were evicted.
    ///
    /// On unwired unified host stores (`Self::is_unwired_unified_host`),
    /// delegates directly to the single-owner [`Self::unwired_uma_grow_room`]
    /// on the counterfactual store state (with `reclaimed_cache` released,
    /// competing unbacked commitments, and retained
    /// `GraphSlots` credited against `prefill_reserve` unless evicted). On
    /// discrete and wired stores, reuses [`Self::room_for_growth_with`] gated
    /// by `read.grows`.
    pub fn bank_growth_room(&self, reclaimed_cache: u64, evicts_graph_slots: bool, prefill_reserve: u64) -> u64 {
        self.bank_growth_room_after_release(0, reclaimed_cache, evicts_graph_slots, prefill_reserve)
    }

    /// Single-owner counterfactual [`Self::bank_growth_room`] when both
    /// `released_committed` bytes of committed holdings (e.g. a bound optional
    /// component such as a drafter) and `reclaimed_cache` bytes of non-bank
    /// cache are released together.
    pub fn bank_growth_room_after_release(
        &self,
        released_committed: u64,
        reclaimed_cache: u64,
        evicts_graph_slots: bool,
        prefill_reserve: u64,
    ) -> u64 {
        let held = self.cache_of(CacheKind::Bank) + self.cache_of(CacheKind::Table) + self.bank_spare;
        let total = if self.is_unwired_unified_host() {
            let mut counterfactual = self.clone();
            let clamped_committed = released_committed.min(counterfactual.committed);
            let clamped_cache = reclaimed_cache
                .saturating_add(self.releasable_spare)
                .min(counterfactual.cache.saturating_sub(held));
            let physical = clamped_committed
                .saturating_add(clamped_cache)
                .min(counterfactual.allocated);
            counterfactual.committed = counterfactual.committed.saturating_sub(clamped_committed);
            counterfactual.cache = counterfactual.cache.saturating_sub(clamped_cache);
            counterfactual.allocated = counterfactual.allocated.saturating_sub(physical);
            counterfactual.read.immediate_supply = counterfactual
                .read
                .immediate_supply
                .saturating_add(i64::try_from(physical).unwrap_or(i64::MAX));
            if physical > 0 {
                counterfactual.read.max_block_left = counterfactual
                    .read
                    .max_block_left
                    .map(|max_block| max_block.saturating_add(physical));
            }
            counterfactual.graph_slots_yield_to_bank = false;
            if evicts_graph_slots {
                let gs = counterfactual.cache_of[CacheKind::GraphSlots.index()];
                counterfactual.cache_of[CacheKind::GraphSlots.index()] = gs.saturating_sub(clamped_cache);
            }
            counterfactual.unwired_uma_grow_room(prefill_reserve, 0)
        } else {
            if !self.read.grows {
                return 0;
            }
            let rise = self.read.rise.max(self.read.peak_rise);
            let wired_rise = self.read.wired_rise.max(self.read.peak_wired_rise);
            self.room_for_growth_after_release(rise, wired_rise, released_committed, reclaimed_cache)
        };
        total.saturating_sub(held)
    }

    /// Additional admissible bytes available to pinned host-tier bank growth
    /// above current bank/table/bank-spare holdings if `reclaimed_cache` bytes
    /// of non-bank cache (`GraphSlots`) were evicted, matching
    /// [`Self::pinned_grow_room`] and preserving unallocated `prefill_reserve`.
    pub fn pinned_bank_growth_room(
        &self,
        reclaimed_cache: u64,
        evicts_graph_slots: bool,
        prefill_reserve: u64,
    ) -> u64 {
        if !self.read.grows {
            return 0;
        }
        let held = self.cache_of(CacheKind::Bank) + self.cache_of(CacheKind::Table) + self.bank_spare;
        let rise = self.read.rise.max(self.read.peak_rise);
        let unallocated_prefill = if evicts_graph_slots {
            prefill_reserve
        } else {
            self.unallocated_prefill_reserve(prefill_reserve)
        };
        self.room_in_with(self.pinned_budget(), rise, reclaimed_cache)
            .saturating_sub(unallocated_prefill)
            .saturating_sub(held)
    }

    /// Least physical release (whole multiples of `release_unit`, capped at
    /// `victim_bytes`) satisfying a monotone predicate `satisfies(released)`,
    /// or `None` when even releasing all `victim_bytes` cannot satisfy it.
    fn min_release_for(
        victim_bytes: u64,
        release_unit: u64,
        satisfies: impl Fn(u64) -> bool,
    ) -> Option<u64> {
        if victim_bytes == 0 || !satisfies(victim_bytes) {
            return None;
        }
        let unit = release_unit.max(1).min(victim_bytes);
        let max_units = victim_bytes.div_ceil(unit);
        let release_for = |units: u64| units.saturating_mul(unit).min(victim_bytes);
        let mut lo = 1u64;
        let mut hi = max_units;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if satisfies(release_for(mid)) {
                hi = mid;
            } else {
                lo = mid + 1;
            }
        }
        Some(release_for(lo))
    }

    /// Least physical release (whole multiples of `release_unit`, capped at
    /// `victim_bytes`) of non-`GraphSlots` cache (`Prefix`) whose admissible
    /// bank growth room reaches `needed_growth`, or `None` when even releasing
    /// all `victim_bytes` cannot fund `needed_growth`.
    ///
    /// Binary-searches `1..=max_units` against [`Self::bank_growth_room`]
    /// (monotone non-decreasing in `reclaimed_cache`) so any deficit below the
    /// store's reserve (where `bank_growth_room(0, ..) == 0`) is charged into
    /// the surrendered bytes rather than lost to zero-clamping.
    pub fn min_prefix_release(
        &self,
        needed_growth: u64,
        victim_bytes: u64,
        release_unit: u64,
        prefill_reserve: u64,
    ) -> Option<u64> {
        if needed_growth == 0 {
            return None;
        }
        Self::min_release_for(victim_bytes, release_unit, |released| {
            self.bank_growth_room(released, false, prefill_reserve) >= needed_growth
        })
    }

    /// Least physical release (whole multiples of `release_unit`, capped at
    /// `victim_bytes`) of non-`GraphSlots` cache (`Prefix`) whose counterfactual
    /// [`Self::hold_room_with`] reaches `target_above_floor`, or `None` when
    /// even releasing all `victim_bytes` cannot cover `target_above_floor`.
    pub fn min_prefix_hold_release(
        &self,
        target_above_floor: u64,
        victim_bytes: u64,
        release_unit: u64,
    ) -> Option<u64> {
        if target_above_floor == 0 {
            return None;
        }
        Self::min_release_for(victim_bytes, release_unit, |released| {
            self.hold_room_with(released) >= target_above_floor
        })
    }

    pub fn target(&self) -> u64 {
        self.gate_growth(self.import_room())
    }

    /// Runtime growth room for an elastic bank (`experts::derived::derive`):
    /// reserves the time-decayed `peak_rise` and `peak_wired_rise` envelopes
    /// (at least instantaneous `rise` / `wired_rise`) so transient
    /// `guarantee == 0` dips between recurring multi-slot OS UMA pulses do not
    /// grow slots that cannot survive the next pulse, while genuine exogenous
    /// releases still regrow immediately.
    pub fn grow_room(&self) -> u64 {
        let rise = self.read.rise.max(self.read.peak_rise);
        let wired_rise = self.read.wired_rise.max(self.read.peak_wired_rise);
        self.gate_growth(self.room_for_growth(rise, wired_rise))
    }
}

impl State {
    /// The estimate of the store now for mesh `rank`; none before its first reading.
    pub(super) fn estimate(&self, rank: u32) -> Option<Estimate> {
        self.folded.map(|folded| self.estimate_at(folded.read, rank))
    }

    /// The estimate of the store at `read`'s OS figures with what the
    /// process holds now: the latest reading's ([`Self::estimate`]), or
    /// one a load holds ([`DeviceReading::room_after`]), every holding
    /// since counted. `bank_spare` reports ONLY `PoolClass::Records(rank)`'s
    /// free granules so peer ranks sharing `HostRam` never count each other's
    /// records-pool spare granules as their own in-place spare.
    pub(super) fn estimate_at(&self, read: Read, rank: u32) -> Estimate {
        let (releasable_spare, releasable_prefix, prefix_unlocked_spare) = self.releasable_pooled_caches();
        Estimate {
            read,
            committed: self.committed,
            cache: self.cache,
            allocated: self.allocated,
            wired: self.wired,
            releasing: self.releasing,
            shed: self.releasing - self.taken,
            cache_of: self.cache_of,
            bank_spare: self.spare_of(super::state::PoolKey::Records(rank)),
            bank_value: self.bank_value(),
            graph_slots_yield_to_bank: self.graph_slots_yield_to_bank(),
            prefix_yields_to_bank: self.prefix_yields_to_bank(),
            releasable_prefix,
            releasable_spare,
            prefix_unlocked_spare,
            yielding_prefix: self.yielding_prefix(),
            pending: self.journal.pending(),
            pending_wired_release: if read.ceiling.is_some() {
                self.journal.pending_wired_bytes()
            } else {
                0
            },
            unobserved_readings: self.unobserved_readings,
            accounting_violations: self.accounting_violations,
            unwired_readings: self.unwired_readings,
        }
    }

    /// The reading a decision is judged at: `at`, a reading a load holds
    /// ([`DeviceLedgers::claim_at`]), or else the latest. The one way a
    /// judgment obtains its reading: what admits, covers or sizes takes a
    /// [`Read`], so none can be made of a store with none. A claim is made
    /// only in ledgers read before they claim ([`super::UnreadLedgers`]),
    /// and Seismic's charge of a device's own entry in a store never read
    /// takes no judgment (`State::entry_take`).
    ///
    /// # Panics
    /// Where the store was never read: no ledger that judges exists then.
    pub(super) fn reading(&self, store: &seismic::StoreIdentity, at: Option<Read>) -> Read {
        at.or(self.folded.map(|folded| folded.read))
            .unwrap_or_else(|| panic!("invariant violated: {store:?} admits before its first reading"))
    }

    /// The estimate at the latest reading ([`Self::reading`]) for mesh `rank`.
    pub(super) fn judged(&self, store: &seismic::StoreIdentity, rank: u32) -> Estimate {
        self.estimate_at(self.reading(store, None), rank)
    }

    /// Fold in `reading`, sampled at `at` (§4.1-4.3), `events`, the OS's
    /// pressure events in the store no reading took yet, `after_idle`,
    /// whether the store had no readings across an unmonitored idle sleep,
    /// `footprints`, each grant's process's footprint, and `own_footprint`,
    /// this process's live device footprint when `user_cap` is set on a
    /// discrete device store.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn read(
        &mut self,
        store: &seismic::StoreIdentity,
        at: Sampled,
        reading: Reading,
        events: u64,
        after_idle: bool,
        footprints: &super::grant::Footprinted,
        own_footprint: seismic::ProcessFootprint,
    ) {
        self.readings += 1;
        self.waiting = false;
        let settled = after_idle && events == 0;
        let lag = reading.lag();
        // The live figures show the machine at the sample's instant; the
        // counters (cold, harm) at `counted_at`; and the wired ceiling's wire
        // count at `wired_at` (live at `at` for Apple Silicon IOGPU, or
        // `counted_at` when falling back to `vm_statistics64.wire_count`).
        // A change leaves the journal only once every figure shows it.
        let counted_at = reading.paging().map_or(at.at(), |paging| paging.counted.at);
        let wired_at = reading.ceiling().map_or(at.at(), |ceiling| ceiling.at);
        let own = self.own();
        let visible = self.journal.visible(own, at, at.at(), lag);
        let counted = self.journal.visible(own, at, counted_at, lag);
        let wired_own = self.journal.visible(own, at, wired_at, lag).wired;
        self.journal.settle(at, counted_at.min(wired_at).min(at.at()), lag);
        // Every change of the process's shows in this reading.
        let shown = !self.journal.pending();
        let prev = self.folded;
        let prev_read = prev.map(|folded| folded.read);
        let mut unwired = 0;
        if let Some(HostGrant::Wired { ceiling, .. }) = reading.grant() {
            // Resolve any unwired shortfall (`wired_own - ceiling.wired`)
            // before `reconcile_own_residency` so compressed and inactive own
            // pages account for residency lapses (#614). `others_wired` is
            // resolved after `others` below so it obeys physical RAM
            // conservation (`others_wired <= others`) and reconciles IOGPU
            // deferred-release lag.
            if let Some(shortfall) = wired_own.checked_sub(ceiling.wired).filter(|&bytes| bytes > 0) {
                unwired = shortfall;
                self.unwired_readings += 1;
            }
        }
        let figures = reading.supply();
        // None of the process's pages is supply (its cold pages are left
        // out of it below), but those the OS compressed or swapped out are
        // in no figure of what the store uses either ([`reconcile_own_residency`]).
        let reclaimed = reading.own_reclaimed();
        let own_residency = reconcile_own_residency(
            visible.allocated,
            visible.wired,
            unwired,
            reading.ceiling().is_some(),
            reclaimed,
        );
        let nonresident = own_residency.nonresident;
        let resident = own_residency.resident;
        let stored = own_residency.stored;
        let pageable_resident = own_residency.pageable_resident;
        let immediate_used = u64::try_from(
            (i128::from(reading.total())
                - i128::from(figures.free_beyond_target)
                - i128::from(reading.clean_cache_supply()))
            .max(0),
        )
        .expect("a store's use fits u64");
        // Others' cold pages are supply by the judgment of the readings
        // before this one: the boundary folds this reading below, with the
        // room the process's bytes in use leave, which the supply sets.
        let reconciled_cold = self.cold_supply(&reading, figures, immediate_used, resident, stored, pageable_resident);
        let rest = i64::try_from(reading.clean_cache_supply() + reconciled_cold).expect("a store's bytes fit i64");
        let supply = figures.free_beyond_target + rest;
        // What the store uses beyond its supply is others' and the
        // process's own bytes in RAM. What its use does not hold of
        // `resident` is the process's bytes out of RAM that the OS did not
        // report: where it reports none (a cgroup shared with other
        // processes, Windows before 1809), where its count is approximate
        // (Linux's batched swap count), or where the store is a device's,
        // whose driver objects are charged at a bound (CUDA's module and
        // stack charge). Never others', and no failed reading: a term of
        // its own, its readings counted. Where the OS's count is exact
        // (macOS) nothing is unreported: the shortfall is a ledger charge
        // the OS does not show, an accounting error, counted apart and
        // logged. It stays a count, never a panic: a driver's charge or a
        // page the OS has not yet faulted in may produce it, and a budget
        // lowered by it is the safe side.
        // A supply below zero is the OS below its target: others' (or the
        // process's) growth it has not yet reclaimed for, used all the same.
        let used = u64::try_from(i128::from(reading.total()) - i128::from(supply)).expect("a store's use is no less than none");
        let unobserved = resident.saturating_sub(used);
        if unobserved > 0 {
            match reclaimed.is_some_and(|own| own.exact) {
                true => {
                    self.accounting_violations += 1;
                    tracing::error!(
                        target: crate::MEMORY_TRACE,
                        unobserved,
                        resident,
                        used,
                        allocated = visible.allocated,
                        nonresident,
                        immediate_used,
                        reconciled_cold,
                        unwired,
                        "the ledger holds bytes in RAM that the store's use does not, where the OS reports its own pages out of RAM exactly"
                    );
                }
                false => self.unobserved_readings += 1,
            }
        }
        // A grant's process's memory is the grant's, within its bytes: its
        // growth is the process's own in the store's use, never others'
        // (none where its footprint is unobserved).
        let credited = self.credited(store, footprints).min(used.saturating_sub(resident - unobserved));
        let in_use = resident - unobserved + credited;
        // The OS's compressed store holds the process's compressed pages in
        // RAM, in what the store uses and in no byte of `in_use`: its
        // figure is an estimate at the compressor's machine-wide ratio, so
        // others' are no less than none.
        let raw_others = (used - in_use).saturating_sub(stored);
        // Under a positive `lag.growth` (e.g. a Linux cgroup's 2 s memcg
        // flush), the OS may flush an own growth into `supply` earlier than
        // `lag.growth` (Linux flushes `memory.stat` past a few MiB of updates).
        // Any rise in `raw_others` matched by an unexplained drop in `in_use +
        // supply` up to `unshown_growth` is our own growth already deducted
        // from `supply`: credit it to `in_use` rather than `others` so
        // `budget()`, `free()`, `allocatable()`, `hold_room()`, and
        // `import_room()` never double-subtract our own growth while staying
        // exact (zero double-spending) when the OS has not flushed yet.
        let unshown_growth = own.allocated.saturating_sub(visible.allocated);
        let flushed = match prev_read.filter(|_| !settled && unshown_growth > 0) {
            None => 0,
            Some(before) => {
                let risen = raw_others.saturating_sub(before.others);
                let fall = i128::from(before.supply) - i128::from(supply) - (i128::from(in_use) - i128::from(before.in_use()));
                let drop = u64::try_from(fall.max(0)).expect("a supply's fall fits u64");
                unshown_growth.min(risen).min(drop)
            }
        };
        let visible_allocated = visible.allocated + flushed;
        let in_use = in_use + flushed;
        let others = raw_others - flushed;
        if settled {
            self.boundary.settle_idle();
        }
        // Others' rise counts only where it is attributed to them, between
        // readings that show every change of the process's: their harm, or a
        // fall of the supply that the process's own bytes in use do not
        // explain. A total that moves (a binding scope's) or the process's
        // own change shown out of step raises `others` with no such fall,
        // and raises nothing. A reading that cannot judge it, its own change
        // not yet shown in either side, keeps the rise last judged: our own
        // resize must not erase the rise it answered (macOS's counters, a
        // second stale, left 285 of 1,184 readings unshown on an M4 Pro,
        // and each one regrew a slot just shed into that rise). A reading
        // after an idle sleep judges none: the rise is none.
        // On unwired unified GPU stores (`HostLimit` / `HostBudget`, e.g. Linux
        // AMD RADV / `amdgpu` TTM GTT), lazy/unfaulted GPU allocations charged
        // during load raise `in_use` before OS `used = total - supply` reflects
        // them, temporarily depressing `others` by up to `Δin_use`. Track that
        // unfaulted own credit across readings (including across `settled`
        // startup boundaries) so faulting or freeing those own pages on Request
        // 1 never fabricates a competing-process `observed_rise` (`RiseShort`,
        // #961).
        let tracks_deferred_fault = reading.reserve_policy_spec(u64::MAX).is_unwired_unified();
        let mut faulted_own = 0u64;
        let observed_rise = match prev_read.filter(|_| !settled) {
            None => {
                if tracks_deferred_fault {
                    if let Some(before) = prev_read {
                        let risen = others.saturating_sub(before.others);
                        self.deferred_fault = self.deferred_fault.saturating_sub(risen);
                    }
                }
                0
            }
            Some(before) if !(before.shown && shown) => before.rise,
            Some(before) => {
                let risen = others.saturating_sub(before.others);
                let fall = i128::from(before.supply) - i128::from(supply) - (i128::from(in_use) - i128::from(before.in_use()));
                let raw_rise = risen.min(u64::try_from(fall.max(0)).expect("a supply's fall fits u64"));
                if tracks_deferred_fault {
                    faulted_own = raw_rise.min(self.deferred_fault);
                    self.deferred_fault -= faulted_own;
                }
                raw_rise - faulted_own
            }
        };
        if tracks_deferred_fault {
            if let Some(before) = prev_read {
                let own_growth = in_use.saturating_sub(before.in_use());
                let others_drop = before.others.saturating_sub(others);
                self.deferred_fault = self
                    .deferred_fault
                    .saturating_add(own_growth.min(others_drop));
            }
            self.deferred_fault = self.deferred_fault.min(in_use);
        }
        if let Some(paging) = reading.paging() {
            let reconciled_supply_total = u64::try_from(figures.free_beyond_target.max(0))
                .unwrap_or(0)
                .saturating_add(reading.clean_cache_supply())
                .saturating_add(reconciled_cold);
            let room = in_use.saturating_add(reconciled_supply_total);
            let free = u64::try_from(figures.free_beyond_target.max(0)).unwrap_or(0).saturating_add(reading.clean_cache_supply());
            let held = self.committed.saturating_add(self.cache).saturating_add(self.releasing - self.taken);
            self.boundary.observe(Observed {
                paging,
                live_at: at.at(),
                reclaim_band: reading.reclaim_band(),
                others_step: observed_rise,
                allocated: counted.allocated,
                live_allocated: own.allocated,
                held,
                room,
                free,
                unit: self.unit(),
                events,
                committed: self.committed,
            });
        }
        let rise = match (prev_read.filter(|_| !settled), self.boundary.harmed()) {
            (Some(before), Some(_)) if before.shown && shown => {
                others.saturating_sub(before.others).saturating_sub(faulted_own)
            }
            _ => observed_rise,
        };
        let mut wired_others = prev.and_then(|before| before.wired_others);
        let mut wired_rise = 0;
        let mut wired_others_now = None;
        if let Some(HostGrant::Wired { ceiling, left }) = reading.grant() {
            let pending_release =
                self.journal
                    .pending_wired_release(at, wired_at, seismic::IOGPU_WIRE_RELEASE_LAG);
            // Physical RAM conservation: wired pages are strictly disjoint from
            // live free/purgeable (`free_beyond_target`), clean file cache
            // (`clean_cache_supply`), our own wired pages (`wired_own - unwired`),
            // and our own compressed pages (`stored`). Using live
            // `immediate_used` rather than `others` avoids 1 s stale
            // `reconciled_cold` skew and never subtracts our own potentially
            // unfaulted pageable allocations (`pageable_resident`) from an
            // external GPU competitor's wired footprint, while still bounding
            // stale dead-process `AGXAccelerator` counters at startup.
            let phys_wired_cap = immediate_used
                .saturating_sub(wired_own.saturating_sub(unwired))
                .saturating_sub(stored);
            // Reconcile our own live Metal allocations (`MTLDevice.currentAllocatedSize`
            // = `ceiling.limit - left`) out of `ceiling.wired` (`AGXAccelerator`
            // `"In use system memory"`) before attributing any excess to
            // `others_wired`. Our uncharged Metal resources (pipelines, command
            // buffers, driver heaps = `live_driver_delta`) are already reserved
            // in `reserve = ceiling.execution_reserve().max(live_driver_delta)`
            // below; subtracting only `wired_own` here would double-count our
            // own Metal/AGX driver overhead in both `others_wired` and `reserve`.
            let own_metal = left
                .map(|l| ceiling.limit.saturating_sub(l))
                .unwrap_or(0);
            let own_metal_extra = own_metal.saturating_sub(wired_own);
            let (others_wired, rise) = match ceiling.wired.checked_sub(wired_own) {
                Some(above_wired_own) => {
                    let raw_others_wired = above_wired_own.saturating_sub(own_metal_extra);
                    // IOGPU deferred-release reconciliation: Metal buffer
                    // release returns pages to XNU immediately while
                    // `AGXAccelerator` `"In use system memory"` lags
                    // 100-600 ms (M4 Pro) to multi-second (M2 Pro). Reconcile
                    // against `raw_others_wired` BEFORE clamping to
                    // `phys_wired_cap` so un-flushed AGX releases are never
                    // prematurely acknowledged when `phys_wired_cap` is small
                    // (preventing a later false echo-shrink if CPU `others`
                    // rises while AGX still lags).
                    // Reconcile pending releases even on `settled = true` reads
                    // (`settle_startup_memory` / `settle_bank_after_startup`):
                    // `pending_release` is already age-gated by
                    // `IOGPU_WIRE_RELEASE_LAG`, so discarding it on startup
                    // settled reads would permanently absorb our own lagging
                    // temporary Metal buffers into `others_wired` while keeping
                    // `judged` / `wired_rise = 0` below.
                    let deferred_own = if pending_release > 0 {
                        let baseline = wired_others.unwrap_or(0);
                        raw_others_wired.saturating_sub(baseline).min(pending_release)
                    } else {
                        0
                    };
                    // Trim releases already flushed by AGX so subsequent
                    // external GPU wiring cannot hide behind flushed releases.
                    self.journal.acknowledge_wired_releases(at, deferred_own);
                    let others_wired = (raw_others_wired - deferred_own).min(phys_wired_cap);
                    let judged = !settled && prev_read.is_some_and(|before| before.shown) && shown;
                    let rise = wired_others
                        .filter(|_| judged)
                        .map_or(0, |before| others_wired.saturating_sub(before));
                    wired_others = Some(others_wired);
                    (others_wired, rise)
                }
                // The count shows less than the process wires: a residency
                // set the OS let lapse or silently declined to wire, so the
                // shortfall is its own term (`unwired`), its readings counted.
                // Others' wired bytes stand at the last count that showed them
                // (or 0 before any such count — never `ceiling.wired` itself,
                // which holds our own GPU-wired allocations and would halve
                // `wired_grant` to `(ceiling.limit - reserve) / 2`), bounded
                // by `phys_wired_cap`, and rise by nothing (#614).
                None => {
                    self.journal.acknowledge_wired_releases(at, 0);
                    (wired_others.unwrap_or(0).min(phys_wired_cap), 0)
                }
            };
            wired_rise = rise;
            wired_others_now = Some(others_wired);
        }
        let grant = match reading.grant() {
            Some(HostGrant::Wired { ceiling, left }) => {
                let others_wired = wired_others_now.expect("wired grant resolved above");
                let live_driver_delta = left
                    .map(|l| ceiling.limit.saturating_sub(l).saturating_sub(visible_allocated))
                    .unwrap_or(0);
                let reserve = ceiling.execution_reserve().max(live_driver_delta);
                let wired_grant = ceiling.limit.saturating_sub(others_wired).saturating_sub(reserve);
                let grant = match left {
                    Some(left) => {
                        let extra_reserve = reserve.saturating_sub(live_driver_delta);
                        wired_grant.min(
                            visible_allocated
                                .saturating_add(left)
                                .min(ceiling.limit)
                                .saturating_sub(extra_reserve),
                        )
                    }
                    None => wired_grant,
                };
                Some(grant)
            }
            Some(HostGrant::Limit(limit)) => Some(limit),
            Some(HostGrant::Budget { capacity, left }) => Some(visible_allocated.saturating_add(left).min(capacity)),
            None => None,
        };
        if let Some(before) = prev_read.filter(|before| !settled && before.others != others) {
            let interval = at.at().duration_since(before.at.at());
            self.others_interval = Some(self.others_interval.map_or(interval, |shortest| shortest.min(interval)));
        }
        let paged = reading.paging().is_some();
        let unit = self.block_unit();
        let immediate_supply = reading.immediate_supply();
        let pinned_reserve = reading.pinned_reserve(unit);
        let cache_reserve = reading.cache_reserve();
        let policy = reading.reserve_policy_spec(u64::MAX);
        // On a discrete device with an explicit `--vram-max` (`user_cap`),
        // deduct this process's own untracked VRAM (CUDA primary context,
        // cuBLAS/NCCL pools, unledgered buffers) from `user_cap` so total
        // process VRAM (`in_use + own_untracked`) never overshoots the cap.
        // `ProcessFootprint::Observed` (NVML on Linux, DXGI `CurrentUsage` on
        // Windows WDDM) isolates our own PID from external processes; when
        // truly unobserved, fall back to `0` so external desktop/browser VRAM
        // (`others`) is never double-subtracted from `user_cap`.
        let own_untracked = if reading.user_cap().is_some()
            && matches!(store, seismic::StoreIdentity::DeviceMemory(_))
        {
            match own_footprint {
                seismic::ProcessFootprint::Observed(own_fp) => {
                    own_fp.saturating_sub(in_use).min(others)
                }
                seismic::ProcessFootprint::Unobserved => 0,
            }
        } else {
            0
        };
        let (cap, grows) = (self.boundary.cap(), !paged || self.boundary.admits_growth());
        let active_shrink = self.releasing > 0;
        let now = at.at();
        let (peak_hold, peak_half_life) = peak_decay_window(self.others_interval, lag);
        let decay_floor = reading.paging().map_or(4096, |p| p.page_bytes.max(1));
        let (peak_rise, peak_rise_at) = update_peak(
            prev_read.map(|before| (before.peak_rise, before.peak_rise_at, before.at.at())),
            rise,
            now,
            settled,
            active_shrink,
            peak_hold,
            peak_half_life,
            decay_floor,
        );
        let (peak_wired_rise, peak_wired_rise_at) = update_peak(
            prev_read.map(|before| (before.peak_wired_rise, before.peak_wired_rise_at, before.at.at())),
            wired_rise,
            now,
            settled,
            active_shrink,
            peak_hold,
            peak_half_life,
            decay_floor,
        );
        let read = Read {
            at,
            capacity: reading.capacity(),
            total: reading.total(),
            dedicated: reading.dedicated(),
            dedicated_free: reading.dedicated_free(),
            supply,
            immediate_supply,
            os_immediate_supply: reading.os_immediate_supply(),
            pinned_reserve,
            pinned_capacity: reading.pinned_capacity(),
            cache_reserve,
            policy,
            unit,
            visible: visible_allocated,
            nonresident,
            unobserved,
            credited,
            others,
            rise,
            peak_rise,
            peak_rise_at,
            wired_rise,
            peak_wired_rise,
            peak_wired_rise_at,
            grant,
            live_gpu_budget: matches!(reading.grant(), Some(HostGrant::Budget { .. })),
            max_block_left: reading.max_block_left(),
            ceiling: reading.ceiling(),
            wired_others: wired_others_now.unwrap_or(0),
            unwired,
            lag,
            counted_lag: reading.paging().map_or(Duration::ZERO, |paging| paging.counted.lag),
            shown,
            pressure: reading.paging().and_then(|p| p.pressure),
            evicted_anon: reading.paging().map_or(0, |p| p.evicted_anon),
            swap_used: reading.paging().map_or(0, |p| p.swap_used),
            cap,
            user_cap: reading.user_cap(),
            own_untracked,
            grows,
        };
        self.folded = Some(FoldedReading { read, wired_others, answered: prev.and_then(|before| before.answered) });
        let estimate = self.estimate_at(read, 0);
        if settled {
            // A settled startup or post-idle baseline boundary never inherits
            // stale pre-idle shortage timestamps nor seeds a pre-warmup timer.
            self.persistence.clear();
        } else {
            let cause = shortage::cause(&estimate, self.boundary.harmed(), self.boundary.pressed());
            // Only a floor shortfall unloads: its persistence alone is kept,
            // so a rise, harm or pressure that stood before it never makes it
            // unload at once.
            self.persistence.observe(at, cause.filter(|cause| matches!(cause, shortage::Cause::FloorShort { .. })));
        }
    }

    /// The cold pages of `reading` that are supply (§4.2): available from
    /// reading #1 whenever host paging is monitored (`harm.is_some()`, e.g.
    /// macOS and dedicated Linux cgroups) so model opens never fail while
    /// gigabytes of cold app pages can be compressed/swapped. Left out (`0`)
    /// when `harm.is_none()` (shared multi-tenant Linux cgroup where other
    /// processes' inactive anon cannot be isolated) or on unwired unified GPU
    /// host stores (`StoreReserveKind::UnwiredUnified`), where pushing
    /// anonymous pages to swap triggers Linux TTM / WDDM swap-out hangs (#492).
    /// Where the OS isolates the process's own cold pages (`own_cold = Some`),
    /// others' alone; where it does not (`own_cold = None`), delegate to
    /// [`reconcile_unobserved_cold_supply`] so our own unwired/lapsed resident
    /// pages in OS inactive queues are never credited as free supply (#614).
    fn cold_supply(
        &self,
        reading: &Reading,
        figures: seismic::Supply,
        immediate_used: u64,
        resident: u64,
        stored: u64,
        pageable_resident: u64,
    ) -> u64 {
        let Some(paging) = reading.paging() else {
            return figures.cold_reclaimable;
        };
        if paging.harm.is_none() || reading.reserve_policy_spec(u64::MAX).is_unwired_unified() {
            return 0;
        }
        let max_others_resident = immediate_used.saturating_sub(resident.saturating_add(stored));
        match paging.own_cold {
            Some(_) => figures.cold_reclaimable.min(paging.cold).min(max_others_resident),
            None => {
                let own_idle = self.cache_of[CacheKind::Prefix.index()]
                    .saturating_add(self.cache_of[CacheKind::Drafter.index()])
                    .saturating_add(self.cache_of[CacheKind::Vision.index()])
                    .saturating_add(self.cache_of[CacheKind::Spare.index()]);
                reconcile_unobserved_cold_supply(
                    figures.cold_reclaimable,
                    immediate_used,
                    resident,
                    stored,
                    pageable_resident,
                    own_idle,
                )
            }
        }
    }
}

/// Reconciled view of this process's own ledgered allocations inside a host
/// store reading: bytes held out of RAM by the OS (`nonresident`), bytes
/// remaining uncompressed in RAM (`resident`), bytes of our compressed pages
/// occupying the OS's in-RAM compressed store (`stored`), and known-pageable
/// resident bytes (`pageable_resident`).
///
/// Single owner shared across [`State::read`] and
/// [`Estimate::reconciled_cold_supply`] (#614).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct OwnResidency {
    nonresident: u64,
    resident: u64,
    stored: u64,
    pageable_resident: u64,
}

/// Reconcile this process's ledgered `allocated` / `wired` bytes against an
/// optional OS per-process compression/swap report (`own_reclaimed`).
///
/// - For hard OS-pinned host memory (`advisory_wired == false`, e.g. CUDA
///   `cudaHostAlloc` / `cuMemHostRegister`), wired bytes cannot be compressed
///   or swapped by the OS, so `nonresident` is bounded by `pageable =
///   allocated - (wired - unwired)`.
/// - For advisory GPU residency ceilings (`advisory_wired == true`, Apple
///   Silicon Metal `MTLResidencySet`), macOS can lapse residency and compress
///   our `MAP_ANON` backing pages into `task_vm_info.compressed`
///   (`own.exact == true`). Because the ceiling's wire count
///   (`iogpu_in_use_memory`) is machine-wide (`our_wired + others_iogpu`),
///   `unwired = wired_own.saturating_sub(ceiling.wired)` under-reports our true
///   unwired bytes by up to `others_iogpu` (reading `0` whenever
///   `others_iogpu >= true_unwired`). Exact per-process `own.bytes` is
///   therefore credited directly against `allocated` so masked residency lapses
///   never leave compressed bytes counted as resident (#614).
fn reconcile_own_residency(
    allocated: u64,
    wired: u64,
    unwired: u64,
    advisory_wired: bool,
    own_reclaimed: Option<seismic::OwnReclaimed>,
) -> OwnResidency {
    let actually_wired = wired.saturating_sub(unwired);
    let pageable = allocated.saturating_sub(actually_wired);
    let nonresident = own_reclaimed.map_or(0, |own| {
        let compressible = if advisory_wired && own.exact {
            allocated
        } else {
            pageable
        };
        own.bytes.min(compressible)
    });
    let resident = allocated - nonresident;
    let stored = own_reclaimed.map_or(0, |own| own.stored.min(nonresident));
    let pageable_resident = pageable.saturating_sub(nonresident);
    OwnResidency {
        nonresident,
        resident,
        stored,
        pageable_resident,
    }
}

/// Single-owner physical conservation bound on `cold_reclaimable` when the OS
/// cannot isolate this process's own inactive anonymous pages (`own_cold == None`,
/// e.g. macOS):
/// - subtracts our own known-pageable idle caches (`own_idle.min(pageable_resident)`);
/// - unconditionally bounds the remainder by
///   `immediate_used.saturating_sub(resident.saturating_add(stored))` (the
///   maximum resident RAM outside our own uncompressed resident pages and our
///   own compressed-store occupancy that other processes can physically occupy).
///
/// Enforcing this bound unconditionally (including when `pageable_resident == 0`)
/// prevents both 1 s `host_statistics64` snapshot skew against live
/// `vm.page_free_count` / `vm.page_pageable_external_count` and masked-lapse
/// own pages in `inactive_count` from pushing `used = total - supply` below
/// `resident`, while genuine accounting errors (`resident > immediate_used`)
/// still produce `max_others_resident == 0` and report `accounting_violations`
/// (#614).
pub(crate) fn reconcile_unobserved_cold_supply(
    cold_reclaimable: u64,
    immediate_used: u64,
    resident: u64,
    stored: u64,
    pageable_resident: u64,
    own_idle: u64,
) -> u64 {
    let supply = cold_reclaimable.saturating_sub(own_idle.min(pageable_resident));
    let max_others_resident = immediate_used.saturating_sub(resident.saturating_add(stored));
    supply.min(max_others_resident)
}
