//! Host RAM: its total and its sample at one instant, every figure from its
//! sources in order, or its documented value where none answers.

use super::super::{
    apply_host_user_limit, beyond, binding, resolve, ColdPages, Counted, Harm, HostSample, Lag,
    Limit, OwnReclaimed, PressureLevel, ProcessLimitKind, PsiStallUs, Scope, Supply,
    PSI_FULL_CRITICAL_PCT,
};
use super::limits::{self, Cgroups};
use super::Sys;
use seismic_topology::{Reported, ReportedBy, StoreMemoryLimit};
use std::path::Path;
use std::time::{Duration, Instant};

/// Host RAM's total: `/proc/meminfo`'s `MemTotal`, else `sysinfo(2)`'s
/// `totalram`, the same kernel count (`si_meminfo`), which always answers.
pub(super) fn host_total(sys: &impl Sys) -> Reported<u64> {
    total_of(sys, sys.text(Path::new("/proc/meminfo")).as_deref())
}

/// `meminfo`'s `MemTotal`, else `sysinfo(2)`'s `totalram` ([`host_total`]).
fn total_of(sys: &impl Sys, meminfo: Option<&str>) -> Reported<u64> {
    let (value, by) = resolve(
        &[(ReportedBy::LinuxMemTotal, &|| meminfo_field(meminfo, "MemTotal:"))],
        ReportedBy::LinuxSysinfo,
        || sys.sysinfo().0,
    );
    Reported::new(value, by)
}

/// Host RAM now, each figure from its sources in order:
/// - `MemTotal`, `MemFree`: `/proc/meminfo`, else `sysinfo(2)`.
/// - The floor the kernel keeps free: [`reclaim_floor`].
/// - Clean cache (`Active(file) + Inactive(file) − Dirty − Writeback`), cold
///   anonymous pages (`Inactive(anon)`) and free swap (`SwapFree`):
///   `/proc/meminfo`, 0 where it has none.
/// - Harm: `/proc/vmstat`'s refaults with this process's own cgroup's
///   ([`Cgroups::own`]) read just after; none where either is missing.
/// - Pressure: [`pressure`].
/// - The counters' lag: [`counters_lag`].
/// - Own cold and zswapped pages: the own cgroup's `memory.stat`
///   (`None` and 0 where it has none); own swapped bytes:
///   `/proc/self/status`'s `VmSwap`, none where it has none.
///
/// The whole is bound by every limit on this process
/// ([`limits::process_limits`], [`super::super::binding`]). The cgroups
/// are found again at every sample, so a process moved to another cgroup
/// is read in the one it is in.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn sample(sys: &impl Sys) -> HostSample {
    sample_with_limits(sys, &StoreMemoryLimit::default())
}

pub(crate) fn sample_with_limits(sys: &impl Sys, limit: &StoreMemoryLimit) -> HostSample {
    let at = Instant::now();
    let page = sys.page();
    let meminfo = sys.text(Path::new("/proc/meminfo"));
    let field = |name: &str| meminfo_field(meminfo.as_deref(), name);
    let total = total_of(sys, meminfo.as_deref()).value;
    let raw_free = resolve(&[((), &|| field("MemFree:"))], (), || sys.sysinfo().1)
        .0
        .min(total);
    let mountinfo = sys.text(Path::new("/proc/self/mountinfo"));
    let virtualized_meminfo = is_meminfo_virtualized(mountinfo.as_deref());
    let cgroups = Cgroups::of_process_with_mountinfo(sys, mountinfo.as_deref());
    let swap_disabled = field("SwapTotal:") == Some(0);
    let limits = limits::process_limits(sys, &cgroups, swap_disabled);
    let cold_machine = resolve(&[((), &|| field("Inactive(anon):"))], (), || 0).0;
    let file_clean = clean_cache(
        ["Active(file):", "Inactive(file):", "Dirty:", "Writeback:"].map(field),
    );
    // When `/proc/meminfo` is virtualized by a container filesystem such as
    // `fuse.lxcfs` (Proxmox/LXC), `MemTotal`, `MemFree`, file LRU counts, and
    // `SReclaimable` are container-scoped while `/proc/zoneinfo`,
    // `CmaTotal`/`CmaFree`, and `KReclaimable` still pass through host-wide
    // counters. Mixing host-wide `KReclaimable` with container `SReclaimable`
    // inflates `clean_cache` past container `MemTotal` (and host CMA would
    // subtract unrelated host reserves from container `MemFree`), so derive
    // watermarks from container `total` with zero host CMA and exclude
    // host-wide `kernel_misc_reclaimable` there.
    let (zone_floor, host_reclaim_band, cma_free, cma_used) = if virtualized_meminfo {
        let (low, band) = watermark_formula(sys, total);
        (low, band, 0, 0)
    } else {
        let (zone_floor, host_reclaim_band, zone_cma_total, zone_cma_free) =
            reclaim_watermarks_and_cma(sys, total, page);
        // Linux includes `MIGRATE_CMA` pages (`CmaFree:` / `nr_free_cma`) in
        // `MemFree`, yet `mm/page_alloc.c:__zone_watermark_ok` excludes them from
        // unmovable kernel allocations (`GFP_KERNEL`, vmalloc, slab, page tables)
        // and long-term DMA-pinned user pages (`FOLL_LONGTERM` / `pin_user_pages`
        // / CUDA `cuMemHostAlloc` migrates pages out of CMA before pinning).
        // Clean file-cache pages residing inside CMA likewise evict into `CmaFree`
        // rather than freeing non-CMA RAM; excluding `cma_free` from `free` and
        // `cma_used = cma_total - cma_free` from `clean_cache` keeps non-CMA
        // immediate supply exact and invariant as file cache moves into or out of
        // CMA. Some kernels (e.g. Linux 7.0 AWS) report `CmaTotal: 0 kB` while
        // `/proc/zoneinfo` still holds multi-GiB per-zone `cma`, so take the max.
        let cma_free = field("CmaFree:").unwrap_or(zone_cma_free);
        let cma_total = zone_cma_total
            .max(field("CmaTotal:").unwrap_or(0))
            .max(cma_free);
        (zone_floor, host_reclaim_band, cma_free, cma_total.saturating_sub(cma_free))
    };
    let free = raw_free.saturating_sub(cma_free);
    let zfs = if virtualized_meminfo {
        None
    } else {
        ZfsArc::read(sys)
    };
    let zfs_unallocated_min = zfs.as_ref().map_or(0, |arc| {
        arc.c_min.min(total).saturating_sub(arc.size.min(total))
    });
    let misc_reclaimable = if virtualized_meminfo {
        0
    } else {
        bounded_kernel_misc_reclaimable(total, raw_free, meminfo.as_deref())
    };
    let zfs_reclaimable = zfs.as_ref().map_or(0, |arc| {
        bounded_zfs_arc_reclaimable(
            total,
            raw_free,
            meminfo.as_deref(),
            misc_reclaimable,
            arc,
        )
    });
    // Reclaimable cache occupies non-free pages within `total`: capping at
    // `total - raw_free` guarantees `supply.total() <= total` by construction
    // even under per-CPU vmstat counter skew or inconsistent virtualized procfs.
    let clean_cache = file_clean
        .saturating_sub(cma_used)
        .saturating_add(misc_reclaimable)
        .saturating_add(zfs_reclaimable)
        .min(total.saturating_sub(raw_free));
    // Protect hot mapped executables (`sshd`, `systemd`, `libcuda.so`), kernel
    // slab/PTEs, and uncharged serving/driver RSS uniformly across bare-metal
    // hosts and hard cgroups (`min(total / 12, 2 GiB)` when swap-enabled,
    // `min(total / 12, 4 GiB)` when swapless), since `clean_cache` credits 100%
    // of `Active(file)` (#822). When OpenZFS throttles its shrinker
    // (`zfs_arc_shrinker_limit > 0`, default `10000` on OpenZFS 2.1/2.2), add
    // a constant shrinker-lag cushion (`min(total / 32, 4 GiB)`) so bulk loads
    // keep headroom while `arc_reap_zthr` drains ARC. `applied_floor` stays
    // independent of live `arcstats.size`, while any unallocated portion of
    // ZFS's mandatory `c_min` floor (`zfs_unallocated_min`) is withheld from
    // `free_beyond_target` so cold-ARC -> warm-ARC transitions conserve supply
    // and never shift `applied_floor` or over-budget into `c_min`.
    let zfs_shrinker_floor = zfs
        .as_ref()
        .map_or(0, |arc| zfs_shrinker_cushion(total, arc.shrinker_limit));
    let floor = zone_floor
        .max(limits::oom_floor(total, swap_disabled))
        .saturating_add(zfs_shrinker_floor);
    let free_beyond_target = beyond(free, floor.saturating_add(zfs_unallocated_min));
    let immediate = u64::try_from(free_beyond_target.max(0))
        .unwrap_or(0)
        .saturating_add(clean_cache);
    let swap_total = field("SwapTotal:").unwrap_or(0);
    let swap_free = resolve(&[((), &|| field("SwapFree:"))], (), || 0).0;
    let evicted_anon = swap_total.saturating_sub(swap_free);
    let cold_reclaimable = cold_machine.min(swap_free).min(total.saturating_sub(immediate));
    let (pressure, psi_stall_us) = pressure(sys, &cgroups);
    let machine = sys
        .text(Path::new("/proc/vmstat"))
        .and_then(|vmstat| refault_count(&vmstat));
    // Read after the machine's, so an event between the two counts as this
    // process's alone: never another program's.
    let own = cgroups.own(sys).and_then(|cgroup| {
        let path = cgroup.join("memory.stat");
        sys.text(&path).map(|stat| (path, stat))
    });
    let own_field = |key: &str| own.as_ref().and_then(|(path, stat)| stat_field(path, stat, key));
    let harm = machine
        .zip(own.as_ref().and_then(|(_, stat)| refault_count(stat)))
        .map(|(machine, own)| Harm { machine, own });
    let cold_own = own_field("inactive_anon");
    let own_reclaimed = sys
        .text(Path::new("/proc/self/status"))
        .and_then(|status| kib_field(&status, "VmSwap:"))
        .map(|bytes| OwnReclaimed {
            bytes,
            stored: resolve(&[((), &|| own_field("zswap"))], (), || 0).0,
            exact: false,
        });
    let host = Scope {
        total,
        supply: Supply {
            free_beyond_target,
            clean_cache,
            cold_reclaimable,
        },
    };
    let binding = binding(host, &limits);
    let applied_floor = match binding.supplier {
        None => floor,
        Some(index) => limits[index].floor_bytes,
    };
    let (effective_total, effective_supply, user_reserve, user_cap) =
        apply_host_user_limit(binding.scope.total, binding.scope.supply, applied_floor, limit);
    let reclaim_band = match binding.supplier.map(|index| &limits[index]) {
        Some(Limit {
            kind: ProcessLimitKind::AllowedNodes { nodes },
            limit_bytes,
            ..
        }) => nodes_info(sys, nodes, *limit_bytes).1,
        _ => host_reclaim_band,
    };
    // The counters show every event their folds had passed as the reading
    // began.
    let counted_at = Instant::now();
    let counted = Counted {
        at: counted_at,
        lag: counters_lag(sys, own.is_some()) + counted_at.duration_since(at),
    };
    HostSample {
        at,
        page_bytes: page,
        total: effective_total,
        supply: effective_supply,
        reclaim_band,
        counted,
        cold: ColdPages {
            machine: cold_machine,
            own: cold_own,
        },
        evicted_anon,
        swap_used: evicted_anon,
        own_reclaimed,
        wired: None,
        harm,
        pressure,
        psi_stall_us,
        lag: Lag {
            // A free returns its pages in the call, and a cgroup's
            // `memory.current` uncharges them in it.
            release: Duration::ZERO,
            // The host's supply, a node's and the address space show a
            // growth in the call; a cgroup's `memory.current` charges in
            // the call too, so while `free_beyond_target > 0` (headroom
            // below `memory.max - floor` or `memory.high`) growth lowers
            // `free_beyond_target` synchronously without evicting page
            // cache. Only when `free_beyond_target <= 0` and the binding
            // cgroup carries clean cache can growth evict file cache whose
            // drop in `memory.stat` lags within memcg's flush.
            growth: match binding.supplier.map(|index| &limits[index].kind) {
                Some(
                    ProcessLimitKind::CgroupV1 { .. }
                    | ProcessLimitKind::CgroupV2 { .. }
                    | ProcessLimitKind::CgroupV2High { .. },
                ) if effective_supply.clean_cache > 0
                    && effective_supply.free_beyond_target <= 0 =>
                {
                    FLUSH_TIME
                }
                _ => Duration::ZERO,
            },
        },
        applied_floor,
        user_reserve,
        user_cap,
        commit_headroom: None,
    }
}

/// memcg's periodic statistics flush (`FLUSH_TIME`, `mm/memcontrol.c`,
/// Linux 5.15 on): a cgroup's `memory.stat` shows an event within it. A
/// read may flush sooner, past a count of pending updates, never later.
const FLUSH_TIME: Duration = Duration::from_secs(2);

/// How late the counters show an event ([`Counted::lag`]): the per-CPU
/// counts `/proc` sums fold within `vm.stat_interval` ([`stat_interval`]),
/// their timer rounded up to the next whole second
/// (`round_jiffies_relative`, `mm/vmstat.c`); a cgroup's, where the
/// counters read one (`cgroup`), within memcg's flush.
fn counters_lag(sys: &impl Sys, cgroup: bool) -> Duration {
    let fold = stat_interval(sys) + Duration::from_secs(1);
    match cgroup {
        true => fold.max(FLUSH_TIME),
        false => fold,
    }
}

/// `vm.stat_interval` (`/proc/sys/vm/stat_interval`): how often the kernel
/// folds the per-CPU counts into the machine's; 1 s, the kernel's default,
/// where it is missing.
///
/// # Panics
/// Where it does not parse.
fn stat_interval(sys: &impl Sys) -> Duration {
    let path = "/proc/sys/vm/stat_interval";
    resolve(
        &[((), &|| {
            let value = sys.text(Path::new(path))?;
            Some(Duration::from_secs(value.trim().parse().unwrap_or_else(
                |error| panic!("invariant violated: {path} reads {value:?}: {error}"),
            )))
        })],
        (),
        || Duration::from_secs(1),
    )
    .0
}

/// The kernel's reclaim watermarks `(low, high − low)` and CMA pool counts
/// `(cma_total, cma_free)`, in bytes: kswapd wakes once free pages fall below
/// `low` (subtracted from `free_beyond_target`) and reclaims back up to
/// `high`, so `high − low` is the active reclaim band above `low`. Read from
/// `/proc/zoneinfo` in pages of `page` bytes; where missing or zero, the
/// kernel's own formula from `total` ([`watermark_formula`]) with zero CMA.
#[cfg_attr(not(test), allow(dead_code))]
pub(super) fn reclaim_watermarks_and_cma(sys: &impl Sys, total: u64, page: u64) -> (u64, u64, u64, u64) {
    resolve(
        &[((), &|| {
            let zoneinfo = sys.text(Path::new("/proc/zoneinfo"))?;
            let (low, band, cma_total, cma_free) = zones_info(&zoneinfo, |_| true);
            (low > 0).then(|| (low * page, band * page, cma_total * page, cma_free * page))
        })],
        (),
        || {
            let (low, band) = watermark_formula(sys, total);
            (low, band, 0, 0)
        },
    )
    .0
}

/// The `(low, high − low, cma_total, cma_free)` figures on the memory nodes
/// `nodes`, of `nodes_total` bytes, from `/proc/zoneinfo` (or the scaled
/// kernel watermark formula with zero CMA where `/proc/zoneinfo` is missing).
pub(super) fn nodes_info(sys: &impl Sys, nodes: &[usize], nodes_total: u64) -> (u64, u64, u64, u64) {
    let page = sys.page();
    resolve(
        &[((), &|| {
            let zoneinfo = sys.text(Path::new("/proc/zoneinfo"))?;
            let (low, band, cma_total, cma_free) = zones_info(&zoneinfo, |node| nodes.contains(&node));
            (low > 0).then(|| (low * page, band * page, cma_total * page, cma_free * page))
        })],
        (),
        || {
            let total = host_total(sys).value;
            let (low, band) = watermark_formula(sys, total);
            let scale = |bytes: u64| {
                let share = u128::from(bytes) * u128::from(nodes_total) / u128::from(total.max(1));
                u64::try_from(share).unwrap_or_else(|_| {
                    panic!("invariant violated: node reclaim watermark share {share} exceeds u64")
                })
            };
            (scale(low), scale(band), 0, 0)
        },
    )
    .0
}

/// The zones' `(low, high − low)` watermarks summed, in bytes, as
/// `mm/page_alloc.c` sets them for a host of `total` bytes.
///
/// `__setup_per_zone_wmarks` splits `min_free_kbytes` (`pages_min`) over
/// the zones in proportion to their managed pages (`min_z = pages_min ×
/// managed_z / lowmem`), then sets each zone's `distance = max(min_z / 4,
/// managed_z × watermark_scale_factor / 10000)`, `low = min_z + distance`,
/// and `high = min_z + 2 × distance` (so `high − low = distance`). As `min_z`
/// is proportional to `managed_z`, the same term wins in every zone, so over
/// the zones `Σ low = min_free + distance` and `Σ(high − low) = distance`,
/// with `total` the managed pages, which `MemTotal` counts.
///
/// The tunables, each from its file else the kernel's default:
/// `/proc/sys/vm/min_free_kbytes`, else `calculate_min_free_kbytes`'s
/// `int_sqrt(lowmem_kbytes × 16)` clamped to [128, 262144] KiB, `lowmem`
/// taken as `total` (on 64-bit hosts every zone is lowmem; the kernel's
/// count less the high watermarks differs by under a percent);
/// `/proc/sys/vm/watermark_scale_factor`, else 10.
///
/// # Panics
/// Where a tunable does not parse.
fn watermark_formula(sys: &impl Sys, total: u64) -> (u64, u64) {
    let tunable = |path: &str| {
        sys.text(Path::new(path)).map(|value| {
            value
                .trim()
                .parse::<u64>()
                .unwrap_or_else(|error| panic!("invariant violated: {path} reads {value:?}: {error}"))
        })
    };
    let min_free = resolve(
        &[((), &|| tunable("/proc/sys/vm/min_free_kbytes"))],
        (),
        || (total / 1024 * 16).isqrt().clamp(128, 262_144),
    )
    .0 * 1024;
    let scale = resolve(
        &[((), &|| tunable("/proc/sys/vm/watermark_scale_factor"))],
        (),
        || 10,
    )
    .0;
    let scaled = u64::try_from(u128::from(total) * u128::from(scale) / 10_000).unwrap_or_else(|_| {
        panic!("invariant violated: watermark_scale_factor {scale} overflows u64")
    });
    let distance = (min_free / 4).max(scaled);
    (min_free.saturating_add(distance), distance)
}

/// The `(low, high − low, cma_total, cma_free)` counts summed over every zone
/// of a `/proc/zoneinfo` text on a node `keep` keeps, in pages.
///
/// # Panics
/// Where a node header or a `low`/`high`/`cma`/`nr_free_cma` line does not parse.
fn zones_info(zoneinfo: &str, keep: impl Fn(usize) -> bool) -> (u64, u64, u64, u64) {
    let mut kept = false;
    let mut total_low = 0u64;
    let mut total_band = 0u64;
    let mut total_cma = 0u64;
    let mut total_cma_free = 0u64;
    let mut zone_low: Option<u64> = None;
    let mut zone_high: Option<u64> = None;
    let flush = |low: &mut Option<u64>, high: &mut Option<u64>, total_low: &mut u64, total_band: &mut u64| {
        if let Some(l) = low.take() {
            *total_low = total_low.saturating_add(l);
            if let Some(h) = high.take() {
                *total_band = total_band.saturating_add(h.saturating_sub(l));
            }
        } else {
            *high = None;
        }
    };
    for line in zoneinfo.lines() {
        if let Some(header) = line.strip_prefix("Node ") {
            flush(&mut zone_low, &mut zone_high, &mut total_low, &mut total_band);
            let node = header
                .split(',')
                .next()
                .and_then(|node| node.trim().parse::<usize>().ok());
            kept = keep(
                node.unwrap_or_else(|| panic!("invariant violated: /proc/zoneinfo reads {line:?}")),
            );
            continue;
        }
        if !kept {
            continue;
        }
        let mut fields = line.split_whitespace();
        let parse_val = |fields: &mut std::str::SplitWhitespace<'_>| {
            fields
                .next()
                .and_then(|value| value.parse::<u64>().ok())
                .unwrap_or_else(|| panic!("invariant violated: /proc/zoneinfo reads {line:?}"))
        };
        match fields.next() {
            Some("low") => zone_low = Some(parse_val(&mut fields)),
            Some("high") => zone_high = Some(parse_val(&mut fields)),
            Some("cma") => total_cma = total_cma.saturating_add(parse_val(&mut fields)),
            Some("nr_free_cma") => total_cma_free = total_cma_free.saturating_add(parse_val(&mut fields)),
            _ => {}
        }
    }
    flush(&mut zone_low, &mut zone_high, &mut total_low, &mut total_band);
    (total_low, total_band, total_cma, total_cma_free)
}

/// The pressure level and raw cumulative `full total=` stall counters: the
/// higher level of the machine's PSI (`/proc/pressure/memory`) and this
/// process's cgroup v2's (`memory.pressure`), each where it answers, plus both
/// raw monotonic `full total=` microsecond counters when present; none where
/// neither answers (a kernel built without PSI, booted `psi=0`, a cgroup with
/// `cgroup.pressure` 0, a sandbox's `/proc`).
fn pressure(sys: &impl Sys, cgroups: &Cgroups) -> (Option<PressureLevel>, Option<PsiStallUs>) {
    let machine = psi_sample(sys, Path::new("/proc/pressure/memory"));
    let cgroup = cgroups
        .unified()
        .and_then(|directory| psi_sample(sys, &directory.join("memory.pressure")));
    let level = machine.map(|(l, _)| l).max(cgroup.map(|(l, _)| l));
    let machine_full_us = machine.and_then(|(_, full)| full);
    let cgroup_full_us = cgroup.and_then(|(_, full)| full);
    let stall_us = (machine_full_us.is_some() || cgroup_full_us.is_some()).then_some(PsiStallUs {
        machine_full_us,
        cgroup_full_us,
    });
    (level, stall_us)
}

/// Parsed fields of a Linux PSI file (`/proc/pressure/memory` or
/// `memory.pressure`): 10-second moving averages (percent) and cumulative
/// monotonic stall microseconds (`total=`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PsiReading {
    pub(super) some_avg10: f64,
    pub(super) full_avg10: f64,
    pub(super) some_total_us: Option<u64>,
    pub(super) full_total_us: Option<u64>,
}

/// Minimum elapsed wall interval before computing instantaneous PSI stall rate
/// `Δtotal_us / Δwall_us` from consecutive readings; shorter gaps preserve the
/// prior valid window's classified [`PressureLevel`] without shifting the
/// baseline or silently falling back to the 10-second `avg10` moving average.
const PSI_MIN_DELTA: Duration = Duration::from_millis(10);

/// Stateful tracker converting cumulative Linux PSI `total=<us>` counters into
/// instantaneous stall percentages (`100 * Δtotal_us / Δwall_us`) between
/// consecutive samples, avoiding multi-second shrink ratchets caused by
/// Linux's 10-second `avg10` decay tail after a transient stall has ended.
#[derive(Default)]
pub(super) struct PsiTracker {
    prev: std::collections::HashMap<std::path::PathBuf, (Instant, u64, u64, PressureLevel)>,
}

impl PsiTracker {
    pub(super) fn observe(
        &mut self,
        path: &Path,
        at: Instant,
        reading: PsiReading,
    ) -> PressureLevel {
        match (reading.some_total_us, reading.full_total_us) {
            (Some(some_us), Some(full_us)) => {
                if let Some((prev_at, prev_some, prev_full, last_level)) =
                    self.prev.get(path).copied()
                {
                    let Some(dt) = at.checked_duration_since(prev_at) else {
                        return last_level;
                    };
                    if dt < PSI_MIN_DELTA {
                        return last_level;
                    }
                    let dt_us = dt.as_secs_f64() * 1e6;
                    if dt_us <= 0.0 {
                        return last_level;
                    }
                    let d_some = some_us.saturating_sub(prev_some) as f64;
                    let d_full = full_us.saturating_sub(prev_full) as f64;
                    let level = classify_psi(100.0 * d_some / dt_us, 100.0 * d_full / dt_us);
                    self.prev
                        .insert(path.to_path_buf(), (at, some_us, full_us, level));
                    level
                } else {
                    let level = classify_psi(reading.some_avg10, reading.full_avg10);
                    self.prev
                        .insert(path.to_path_buf(), (at, some_us, full_us, level));
                    level
                }
            }
            _ => classify_psi(reading.some_avg10, reading.full_avg10),
        }
    }

    fn clear(&mut self) {
        self.prev.clear();
    }
}

fn classify_psi(some_pct: f64, full_pct: f64) -> PressureLevel {
    match (some_pct, full_pct) {
        (_, full) if full >= PSI_FULL_CRITICAL_PCT => PressureLevel::Critical,
        (some, _) if some >= 1.0 => PressureLevel::Warn,
        _ => PressureLevel::Normal,
    }
}

static LIVE_PSI: std::sync::OnceLock<std::sync::Mutex<PsiTracker>> = std::sync::OnceLock::new();

pub(super) fn observe_live_psi(path: &Path, reading: PsiReading) -> PressureLevel {
    let mut tracker = LIVE_PSI
        .get_or_init(|| std::sync::Mutex::new(PsiTracker::default()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    tracker.observe(path, Instant::now(), reading)
}

/// Clear this process's cached Linux PSI sample history so the next host
/// sample starts fresh, matching a newly spawned worker process.
pub(crate) fn reset_sample_history() {
    if let Some(tracker) = LIVE_PSI.get() {
        tracker
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

/// The pressure level and raw `full total=` microsecond counter a PSI file
/// `path` reports: instantaneous stall rate `Δtotal_us / Δwall_us` between
/// samples (falling back to `avg10` only on the first reading or when `total=`
/// is absent), critical at `full >= 0.5%`, warn at `some >= 1.0%`; none where
/// the file is missing.
///
/// # Panics
/// Where the file reads no level.
fn psi_sample(sys: &impl Sys, path: &Path) -> Option<(PressureLevel, Option<u64>)> {
    let text = sys.text(path)?;
    let reading = parse_psi_reading(&text)
        .unwrap_or_else(|| panic!("invariant violated: {} reads {text:?}", path.display()));
    let level = sys.observe_psi(path, reading);
    Some((level, reading.full_total_us))
}

pub(super) fn parse_psi_reading(text: &str) -> Option<PsiReading> {
    let field = |kind: &str, key: &str| -> Option<&str> {
        text.lines()
            .find_map(|line| line.strip_prefix(kind))?
            .split_whitespace()
            .find_map(|entry| entry.strip_prefix(key))
    };
    let some_avg10 = field("some ", "avg10=")?.parse().ok()?;
    let full_avg10 = field("full ", "avg10=")?.parse().ok()?;
    let some_total_us = field("some ", "total=").and_then(|v| v.parse().ok());
    let full_total_us = field("full ", "total=").and_then(|v| v.parse().ok());
    Some(PsiReading {
        some_avg10,
        full_avg10,
        some_total_us,
        full_total_us,
    })
}

/// The refaults a `/proc/vmstat` or `memory.stat` text counts, under the
/// same names in both: anonymous and file since Linux 5.9, the one count
/// before; none where it counts neither.
///
/// # Panics
/// Where it counts one of anonymous and file without the other, or a count
/// does not parse.
fn refault_count(text: &str) -> Option<u64> {
    let count = |name: &str| {
        text.lines().find_map(|line| {
            let mut fields = line.split_whitespace();
            (fields.next() == Some(name)).then(|| {
                fields
                    .next()
                    .and_then(|value| value.parse::<u64>().ok())
                    .unwrap_or_else(|| panic!("invariant violated: a refault count reads {line:?}"))
            })
        })
    };
    match (
        count("workingset_refault_anon"),
        count("workingset_refault_file"),
        count("workingset_refault"),
    ) {
        (Some(anon), Some(file), _) => Some(anon + file),
        (None, None, all) => all,
        (anon, file, _) => panic!(
            "invariant violated: refault counts read anon {anon:?} and file {file:?}"
        ),
    }
}

/// Clean file page cache from its four LRU counts (`active`, `inactive`,
/// `dirty`, `writeback`): `(active + inactive) - (dirty + writeback)`, or 0
/// where any of the four primary counts is missing.
///
/// Linux's `NR_FILE_MAPPED` (`Mapped:` in `/proc/meminfo`, `file_mapped` in
/// cgroup v2 `memory.stat`, `total_mapped_file` in cgroup v1) counts not only
/// regular-file mappings on the file LRU, but also `shmem` and non-LRU
/// character-device mappings inserted via `vm_insert_page` / `VM_MIXEDMAP`
/// (such as NVIDIA `/dev/nvidia-uvm` `cuMemAllocManaged` allocations on Linux
/// UMA, which increment both `Mapped:` and cgroup `file_mapped` 1:1 while
/// adding 0 to `Active(file)`, `Inactive(file)`, and `Shmem`). Subtracting
/// marginal `Mapped - Shmem` from the file LRU is therefore unsound and wipes
/// real clean file cache to 0 once managed GPU memory exceeds cached file
/// pages.
///
/// Both `active` and `inactive` file LRU lists are credited uniformly across
/// host RAM, NUMA, and cgroups (including swapless hard cgroups): Linux's
/// two-list LRU and MGLRU promote unmapped clean file cache (such as
/// downloaded GGUF shards, build artifacts, and files read more than once) to
/// `active_file`, where memcg reclaims it cleanly under pressure. Excluding
/// `active_file` traps multi-GiB dead page cache in `memory.current` forever
/// because usage stops below `memory.max` and reclaim never runs. Hot mapped
/// executables, kernel slab/PTEs, and uncharged serving/driver RSS are instead
/// protected by the single-owner OOM-safety reserve (`oom_floor`:
/// `min(limit / 12, 4 GiB)` when swapless, `min(limit / 12, 2 GiB)` when
/// swap-enabled) and OS watermarks.
pub(super) fn clean_cache([active, inactive, dirty, writeback]: [Option<u64>; 4]) -> u64 {
    resolve(
        &[((), &|| {
            Some(
                active?
                    .saturating_add(inactive?)
                    .saturating_sub(dirty?.saturating_add(writeback?)),
            )
        })],
        (),
        || 0,
    )
    .0
}

/// Whether `/proc/meminfo` is mounted from a non-`proc` filesystem (such as
/// `fuse.lxcfs` in LXC/Proxmox containers), where `MemTotal`/`MemFree`/LRU/slab
/// counters are container-scoped while host-global fields (`KReclaimable`,
/// `CmaFree`, `/proc/zoneinfo`, `/proc/spl/kstat/zfs/arcstats`) pass through
/// from the physical host.
pub(super) fn is_meminfo_virtualized(mountinfo: Option<&str>) -> bool {
    let Some(mountinfo) = mountinfo else {
        return false;
    };
    mountinfo.lines().any(|line| {
        let Some((mount, filesystem)) = line.split_once(" - ") else {
            return false;
        };
        let Some(kind) = filesystem.split_whitespace().next() else {
            return false;
        };
        let Some(point) = mount.split_whitespace().nth(4) else {
            return false;
        };
        super::unescape(point) == "/proc/meminfo" && kind != "proc"
    })
}

/// Shrinker-reclaimable non-slab kernel pools from `/proc/meminfo` (or per-node
/// `/sys/devices/system/node/nodeN/meminfo`), bounded against disjoint buckets
/// inside `total` so container-leaked or buggy counters never overlap active
/// allocations or push `supply > total`:
///
/// 1. `NR_KERNEL_MISC_RECLAIMABLE` (`KReclaimable − SReclaimable`, Linux 4.20+):
///    shrinker-backed driver and filesystem page pools (NVIDIA
///    `EnableSystemMemoryPools`, older DRM/TTM pools). OpenZFS on Linux does
///    not report scatter-ABD ARC pages here (nor in `MemAvailable`); ZFS ARC
///    is accounted separately from `/proc/spl/kstat/zfs/arcstats`. Bounded by
///    `total − (raw_free + LRU + slab)`.
/// 2. `NR_GPU_RECLAIM` (`GPUReclaim:`, Linux 7.x+): TTM shrinkable GPU page
///    pool holding freed GTT pages for fast reuse (disjoint from `MemFree`,
///    LRU, slab, `KReclaimable`, and `GPUActive`, and excluded from kernel
///    `MemAvailable`; Issue #893). Bounded further by `GPUActive:` so active
///    GPU allocations are never overlapped even on kernels with DMA pool
///    accounting bugs.
///
/// Unlike movable file page cache, these are non-CMA kernel allocations
/// (`GFP_KERNEL` / `alloc_pages`), so `cma_used` is excluded only from file
/// cache before adding them.
pub(super) fn bounded_kernel_misc_reclaimable(
    total: u64,
    raw_free: u64,
    meminfo: Option<&str>,
) -> u64 {
    let field = |name: &str| meminfo_field(meminfo, name).unwrap_or(0);
    let non_gpu_accounted = raw_free
        .saturating_add(field("Active(file):"))
        .saturating_add(field("Inactive(file):"))
        .saturating_add(field("Active(anon):"))
        .saturating_add(field("Inactive(anon):"))
        .saturating_add(field("Unevictable:"))
        .saturating_add(field("SReclaimable:"))
        .saturating_add(field("SUnreclaim:"));
    let kernel_misc = field("KReclaimable:")
        .saturating_sub(field("SReclaimable:"))
        .min(total.saturating_sub(non_gpu_accounted));
    let gpu_reclaim = field("GPUReclaim:").min(
        total.saturating_sub(
            non_gpu_accounted
                .saturating_add(kernel_misc)
                .saturating_add(field("GPUActive:")),
        ),
    );
    kernel_misc.saturating_add(gpu_reclaim)
}

/// Live OpenZFS ARC state read from `/proc/spl/kstat/zfs/arcstats` and
/// `/sys/module/zfs/parameters/zfs_arc_shrinker_limit`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ZfsArc {
    /// Total current ARC size in bytes (`arcstats.size`).
    pub(super) size: u64,
    /// Hard minimum floor in bytes (`arcstats.c_min`) ZFS refuses to shrink below.
    pub(super) c_min: u64,
    /// Configured maximum ARC ceiling in bytes (`arcstats.c_max`).
    pub(super) c_max: u64,
    /// Per-call shrinker eviction cap (`zfs_arc_shrinker_limit`: `0` = unlimited,
    /// default `10000` on OpenZFS 2.1/2.2).
    pub(super) shrinker_limit: Option<u64>,
}

impl ZfsArc {
    /// Read ZFS ARC counters when OpenZFS is loaded on this host; `None` on
    /// non-ZFS hosts or when `arcstats` lacks `size`/`c_min`.
    pub(super) fn read(sys: &impl Sys) -> Option<Self> {
        let text = sys.text(Path::new("/proc/spl/kstat/zfs/arcstats"))?;
        let (size, c_min, c_max) = parse_arcstats(&text)?;
        let shrinker_limit = sys
            .text(Path::new("/sys/module/zfs/parameters/zfs_arc_shrinker_limit"))
            .and_then(|value| value.trim().parse::<u64>().ok());
        Some(Self {
            size,
            c_min,
            c_max,
            shrinker_limit,
        })
    }
}

/// Parse `size`, `c_min`, and `c_max` (in bytes) from `/proc/spl/kstat/zfs/arcstats`.
fn parse_arcstats(text: &str) -> Option<(u64, u64, u64)> {
    let (mut size, mut c_min, mut c_max) = (None, None, None);
    for line in text.lines() {
        let mut fields = line.split_whitespace();
        let Some(name) = fields.next() else { continue };
        let Some(_kind) = fields.next() else { continue };
        let Some(raw) = fields.next() else { continue };
        match name {
            "size" => size = raw.parse::<u64>().ok(),
            "c_min" => c_min = raw.parse::<u64>().ok(),
            "c_max" => c_max = raw.parse::<u64>().ok(),
            _ => {}
        }
        if size.is_some() && c_min.is_some() && c_max.is_some() {
            break;
        }
    }
    let size = size?;
    let c_min = c_min?;
    let c_max = c_max.unwrap_or_else(|| size.max(c_min));
    Some((size, c_min, c_max))
}

/// Parse the leading `major.minor` pair from `/sys/module/zfs/version`
/// (e.g. `"2.1.11-1+deb12u1"` -> `Some((2, 1))`, `"2.3.0-1"` -> `Some((2, 3))`).
pub(super) fn parse_zfs_version(text: &str) -> Option<(u32, u32)> {
    let mut parts = text.trim().split('.');
    let major = parts.next()?.parse::<u32>().ok()?;
    let minor_part = parts.next()?;
    let digits_len = minor_part
        .bytes()
        .take_while(|byte| byte.is_ascii_digit())
        .count();
    if digits_len == 0 {
        return None;
    }
    let minor = minor_part[..digits_len].parse::<u32>().ok()?;
    Some((major, minor))
}

/// Extra OOM-safety floor when OpenZFS throttles kernel shrinker eviction
/// (`zfs_arc_shrinker_limit > 0`, default `10000` in OpenZFS 2.1/2.2):
/// `min(total / 32, 4 GiB)` (zero on tiny synthetic limits `< 64 MiB` or
/// when `zfs_arc_shrinker_limit == 0`).
pub(super) fn zfs_shrinker_cushion(total: u64, shrinker_limit: Option<u64>) -> u64 {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    if total < 64 * MIB || !shrinker_limit.is_some_and(|limit| limit > 0) {
        return 0;
    }
    (total / 32).min(4 * GIB)
}

/// Reclaimable ZFS ARC bytes (`size - c_min`) bounded against `/proc/meminfo`
/// buckets that cannot overlap OpenZFS ARC (`MemFree`, file/anon LRU,
/// `Unevictable`, `SUnreclaim`, `kernel_misc + gpu_reclaim`, `GPUActive`).
/// `SReclaimable` is intentionally excluded because OpenZFS's slab-backed ARC
/// caches live in `SReclaimable` (and neither `file_clean` nor `kernel_misc`
/// credits `SReclaimable`), while scatter-ABD ARC pages are unaccounted in
/// `/proc/meminfo`.
fn bounded_zfs_arc_reclaimable(
    total: u64,
    raw_free: u64,
    meminfo: Option<&str>,
    misc_reclaimable: u64,
    arc: &ZfsArc,
) -> u64 {
    let raw_reclaimable = arc.size.min(total).saturating_sub(arc.c_min.min(total));
    if raw_reclaimable == 0 {
        return 0;
    }
    let field = |name: &str| meminfo_field(meminfo, name).unwrap_or(0);
    let non_arc_accounted = raw_free
        .saturating_add(field("Active(file):"))
        .saturating_add(field("Inactive(file):"))
        .saturating_add(field("Active(anon):"))
        .saturating_add(field("Inactive(anon):"))
        .saturating_add(field("Unevictable:"))
        .saturating_add(field("SUnreclaim:"))
        .saturating_add(misc_reclaimable)
        .saturating_add(field("GPUActive:"));
    raw_reclaimable.min(total.saturating_sub(non_arc_accounted))
}

/// The field `name` of a `/proc/meminfo` text, none where the text or the
/// field is missing.
fn meminfo_field(meminfo: Option<&str>, name: &str) -> Option<u64> {
    kib_field(meminfo?, name)
}

/// The `name` (`Key:`) field of a `<Key>: <n> kB` text, in bytes.
pub(super) fn kib_field(text: &str, name: &str) -> Option<u64> {
    text.lines()
        .find_map(|line| line.strip_prefix(name))
        .and_then(|value| value.split_whitespace().next())
        .and_then(|value| value.parse::<u64>().ok())
        .and_then(|kib| kib.checked_mul(1024))
}

/// The value of `key` in the `memory.stat` text `stat` of `path`.
///
/// # Panics
/// Where it does not parse.
pub(super) fn stat_field(path: &Path, stat: &str, key: &str) -> Option<u64> {
    stat.lines().find_map(|line| {
        let mut fields = line.split_whitespace();
        (fields.next() == Some(key)).then(|| parse_bytes(path, fields.next().unwrap_or("")))
    })
}

/// The figure `value` the file `path` holds.
///
/// # Panics
/// Where it does not parse.
pub(super) fn parse_bytes(path: &Path, value: &str) -> u64 {
    value
        .parse::<u64>()
        .unwrap_or_else(|_| panic!("invariant violated: {} contains {value:?}", path.display()))
}
