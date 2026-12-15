//! The host: RAM capacity, the OS build, the CPU, and host RAM's sample at
//! one instant ([`HostSample`]) within the process limits that bound every
//! path into it. Host modules never load GPU drivers.

#[cfg(target_os = "linux")]
mod linux;
#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "windows")]
mod windows;

#[cfg(target_os = "linux")]
use linux as platform;
#[cfg(target_os = "macos")]
use macos as platform;
#[cfg(target_os = "windows")]
use windows as platform;

#[cfg(target_os = "linux")]
pub(crate) use linux::pressure_files;
pub(crate) use platform::{LiveSys, Sys};
#[cfg(all(test, target_os = "linux"))]
pub(crate) use linux::Tree;

use seismic_topology::{
    CacheSize, DrmMemory, Firmware, HostNode, PciLocation, Processors, Reported, StoreMemoryLimit,
};
use std::fmt;
#[cfg(any(target_os = "macos", test))]
use std::sync::Mutex;

pub use seismic_memory::observation::{
    ColdPages, Counted, Harm, HostSample, Lag, OwnReclaimed, PressureLevel, Supply, WiredFigures,
    WiredLimit,
};

/// One OS read: the value, or `None` when the source is missing or refused
/// ([`seismic_memory::unanswered`]). Any other error (`EIO`, invalid UTF-8)
/// is an invariant violation and panics.
pub(crate) fn read<T>(what: impl fmt::Display, result: std::io::Result<T>) -> Option<T> {
    match result {
        Ok(value) => Some(value),
        Err(error) if seismic_memory::unanswered(&error) => None,
        Err(error) => panic!("invariant violated: {what}: {error}"),
    }
}

pub(crate) use seismic_topology::resolve;

/// The host's diagnostics for the hardware report: on Linux, a container
/// whose own cgroup sets no memory limit, so limits above it are not
/// visible (the one line of its kind).
pub(crate) fn diagnostics(sys: &impl Sys) -> Vec<seismic_topology::Diagnostic> {
    platform::diagnostics(sys)
}

/// Host RAM capacity: RAM the OS can use.
pub(crate) fn capacity(sys: &impl Sys) -> Reported<u64> {
    platform::capacity(sys)
}

/// The OS version and build, as the OS reports it: the driver of the CPU
/// executor and of Metal.
pub(crate) fn os_build(sys: &impl Sys) -> String {
    platform::os_build(sys)
}

/// Human-readable CPU brand string (e.g. `"Apple M4 Pro"`, `"AMD EPYC 7763"`),
/// falling back to `"CPU (<arch>)"` when no source answers.
pub(crate) fn cpu_model(sys: &impl Sys) -> String {
    platform::cpu_model(sys)
}

/// OS-specific fields of the CPU identity, completed by the CPU backend.
pub(crate) fn cpu_identity(sys: &impl Sys) -> String {
    platform::cpu_identity(sys)
}

/// The CPU's last-level cache size and whether it is the full LLC before RAM.
pub(crate) fn last_level_cache(sys: &impl Sys) -> CacheSize {
    platform::last_level_cache(sys)
}

/// The system's firmware strings (`seismic_topology::SystemIdentity`).
pub(crate) fn firmware(sys: &impl Sys) -> Firmware {
    platform::firmware(sys)
}

/// The host's processors (`seismic_topology::Processors`).
pub(crate) fn processors(sys: &impl Sys) -> Processors {
    platform::processors(sys)
}

/// The memory node of the PCI device at `location`.
pub(crate) fn device_node(sys: &impl Sys, location: PciLocation) -> HostNode {
    platform::device_node(sys, location)
}

/// Structural DRM memory limits of the PCI device at `location`, where the
/// OS exposes them (Linux `amdgpu` sysfs).
#[cfg_attr(target_os = "macos", allow(dead_code))]
pub(crate) fn device_drm_memory(sys: &impl Sys, location: PciLocation) -> Option<DrmMemory> {
    platform::device_drm_memory(sys, location)
}

/// Place every thread of the process on `cpus`
/// (`crate::processors::place_process`).
pub(crate) fn place_process(cpus: &[usize]) -> Result<(), String> {
    platform::place_process(cpus)
}

/// Place the calling thread on `cpus` (`crate::processors::pin`).
pub(crate) fn pin(cpus: &[usize]) -> Result<(), String> {
    platform::pin(cpus)
}

/// Host RAM at one instant ([`HostSample`]), read now: every figure from
/// its sources in order, or its documented value where none answers.
pub fn host_sample() -> HostSample {
    host_sample_with_limits(&StoreMemoryLimit::default())
}

/// Host RAM at one instant ([`HostSample`]), read now with configured host
/// memory limits applied on top of OS / cgroup / job limits.
pub fn host_sample_with_limits(limit: &StoreMemoryLimit) -> HostSample {
    sample_with_limits(&LiveSys, limit)
}

/// Remaining host virtual commit headroom above the OS safety floor (or above
/// zero inside an isolated job-object commit limit) on platforms where GPU
/// VRAM allocations consume host virtual commit 1:1 (Windows WDDM); `None` on
/// Linux and macOS.
pub fn host_commit_headroom() -> Option<u64> {
    platform::commit_headroom(&LiveSys)
}

/// Clear any process-local sample history (such as macOS's latched file-cache floor)
/// so the next [`host_sample`] starts fresh, matching a newly spawned worker process.
pub fn reset_host_sample_history() {
    platform::reset_sample_history();
}

/// Host RAM at one instant from `sys` with configured host memory limits.
pub(crate) fn sample_with_limits(sys: &impl Sys, limit: &StoreMemoryLimit) -> HostSample {
    platform::sample_with_limits(sys, limit)
}

/// Apply user-configured host memory limits (`reserve_bytes` and `max_bytes`)
/// onto the post-binding `(total, supply)` scope without accounting drift:
/// - `extra = reserve_bytes.saturating_sub(applied_floor).min(total)`
/// - shifts `total -= extra` and `supply.free_beyond_target -= extra` so
///   `used = total - supply` stays invariant (zero accounting drift)
/// - re-clamps `cold_reclaimable` so `supply.total() <= total` holds by construction
/// - carries `user_cap = limit.max_bytes` without shifting `used`.
pub(crate) fn apply_host_user_limit(
    total: u64,
    mut supply: Supply,
    applied_floor: u64,
    limit: &StoreMemoryLimit,
) -> (u64, Supply, u64, Option<u64>) {
    let extra = limit
        .reserve_bytes
        .unwrap_or(0)
        .saturating_sub(applied_floor)
        .min(total);
    if extra > 0 {
        let effective_total = total - extra;
        let extra_i64 = i64::try_from(extra).unwrap_or(i64::MAX);
        supply.free_beyond_target = supply.free_beyond_target.saturating_sub(extra_i64);
        let max_cold = u64::try_from(
            (i128::from(effective_total)
                - i128::from(supply.free_beyond_target)
                - i128::from(supply.clean_cache))
            .max(0),
        )
        .unwrap_or(0);
        supply.cold_reclaimable = supply.cold_reclaimable.min(max_cold);
        (effective_total, supply, extra, limit.max_bytes)
    } else {
        (total, supply, 0, limit.max_bytes)
    }
}

/// `free` less `floor`, signed: what [`Supply::free_beyond_target`] holds.
/// Clamped to `i64::MIN..=i64::MAX` so OS limits above `i64::MAX` (such as
/// Linux `RLIMIT_AS` or Windows working-set/job caps) never panic.
pub(crate) fn beyond(free: u64, floor: u64) -> i64 {
    (i128::from(free) - i128::from(floor)).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// A 32-bit cumulative OS count widened to 64 bits across its wraps: every
/// reading of the count goes through one, so no wrap is missed while a
/// reading is taken more often than the count can wrap (4.3 billion events).
#[cfg(any(target_os = "macos", test))]
pub(crate) struct Widened(Mutex<Option<(u32, u64)>>);

#[cfg(any(target_os = "macos", test))]
impl Widened {
    pub(crate) const fn new() -> Self {
        Self(Mutex::new(None))
    }

    /// The count `raw` reads, widened.
    pub(crate) fn of(&self, raw: u32) -> u64 {
        let mut last = self.0.lock().expect("a widened count's lock is never poisoned");
        let wide = match *last {
            None => u64::from(raw),
            Some((before, wide)) => wide + u64::from(raw.wrapping_sub(before)),
        };
        *last = Some((raw, wide));
        wide
    }
}

/// A scope's total and supply: the host's, or a limit's.
#[cfg(any(not(target_os = "macos"), test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Scope {
    pub(crate) total: u64,
    pub(crate) supply: Supply,
}

/// The binding scope of a sample ([`binding`]), and which scope its supply
/// is.
#[cfg(any(not(target_os = "macos"), test))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Binding {
    pub(crate) scope: Scope,
    /// The index in `limits` of the limit whose supply binds; none where the
    /// host's does. How late a growth shows in the supply is that scope's,
    /// so of scopes leaving the same supply the earliest binds, the host's
    /// first: a growth shows in the least supply as soon as in any of
    /// theirs.
    pub(crate) supplier: Option<usize>,
}

/// The binding scope of `host` and each limit of `limits`:
/// the least total of them all, the least total supply (`balance`) any of
/// them leaves, and the least immediate non-swapping supply
/// (`free_beyond_target + clean_cache`) any of them leaves.
///
/// Bounding immediate supply independently of `cold_reclaimable` ensures a
/// physical host with swap (`SwapFree > 0`) never masks its own immediate-RAM
/// exhaustion behind a container cgroup whose `cold_reclaimable == 0` has a
/// smaller total `balance` but a larger `free_beyond_target + clean_cache`.
#[cfg(any(not(target_os = "macos"), test))]
pub(crate) fn binding(host: Scope, limits: &[Limit]) -> Binding {
    let immediate = |supply: Supply| {
        i128::from(supply.free_beyond_target) + i128::from(supply.clean_cache)
    };
    limits.iter().map(|limit| limit.scope(host.total)).enumerate().fold(
        Binding { scope: host, supplier: None },
        |least, (index, bound)| {
            let least_bal = i128::from(least.scope.supply.balance());
            let bound_bal = i128::from(bound.supply.balance());
            let least_imm = immediate(least.scope.supply);
            let bound_imm = immediate(bound.supply);
            let min_bal = least_bal.min(bound_bal);
            let (supply, supplier) = if bound_imm < least_imm {
                let cold = u64::try_from((min_bal - bound_imm).max(0))
                    .expect("a store's cold supply fits u64");
                (
                    Supply {
                        free_beyond_target: bound.supply.free_beyond_target,
                        clean_cache: bound.supply.clean_cache,
                        cold_reclaimable: cold,
                    },
                    Some(index),
                )
            } else {
                let cold = u64::try_from((min_bal - least_imm).max(0))
                    .expect("a store's cold supply fits u64");
                (
                    Supply {
                        free_beyond_target: least.scope.supply.free_beyond_target,
                        clean_cache: least.scope.supply.clean_cache,
                        cold_reclaimable: cold,
                    },
                    least.supplier,
                )
            };
            Binding {
                scope: Scope {
                    total: least.scope.total.min(bound.total),
                    supply,
                },
                supplier,
            }
        },
    )
}

/// A limit on this process's memory, read, with the usage it is enforced
/// against. A limit no source shows is no limit: the host's figures and the
/// process's rlimits bound it.
#[cfg(any(not(target_os = "macos"), test))]
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Limit {
    /// Which limit it is.
    pub(crate) kind: ProcessLimitKind,
    /// The limit.
    pub(crate) limit_bytes: u64,
    /// The usage the limit is enforced against.
    pub(crate) used_bytes: u64,
    /// Clean file cache the OS can reclaim within this limit. Zero for a
    /// limit of address space or commit, where reclaiming physical pages
    /// does not release the accounted resource.
    pub(crate) reclaimable_bytes: u64,
    /// Safety floor already added to `used_bytes` (e.g. Linux cgroup `oom_floor`
    /// or `AllowedNodes` zone floor), so user `reserve_bytes` deducts only the
    /// excess above it without double-reserving.
    pub(crate) floor_bytes: u64,
}

#[cfg(any(not(target_os = "macos"), test))]
impl Limit {
    /// The limit as a scope of host RAM of `capacity` bytes: its room
    /// beyond its usage, negative where the usage overran it (cgroup v2's
    /// `memory.high` lets it, reclaiming and throttling past it), and the
    /// clean file cache within it, never more than its usage (the counters
    /// are read apart), so its supply never exceeds the limit.
    ///
    /// Soft throttle watermarks ([`ProcessLimitKind::CgroupV2High`]) bound
    /// unthrottled supply without clamping hard capacity (`total`), because
    /// the kernel does not cap capacity or invoke the OOM killer at
    /// `memory.high`.
    fn scope(&self, capacity: u64) -> Scope {
        let total = match self.kind {
            ProcessLimitKind::CgroupV2High { .. } => capacity,
            _ => self.limit_bytes.min(capacity),
        };
        Scope {
            total,
            supply: Supply {
                free_beyond_target: beyond(self.limit_bytes, self.used_bytes),
                clean_cache: self.reclaimable_bytes.min(self.used_bytes),
                cold_reclaimable: 0,
            },
        }
    }
}

/// An OS limit on this process's memory.
#[cfg(any(not(target_os = "macos"), test))]
#[derive(Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)] // each OS builds only its own kinds; a cgroup is named for Debug
pub(crate) enum ProcessLimitKind {
    /// cgroup v1: `memory.stat`'s `hierarchical_memory_limit` of this
    /// process's cgroup, the least limit of it and every ancestor (past any
    /// namespace), enforced against its `memory.usage_in_bytes`.
    CgroupV1 { cgroup: String },
    /// cgroup v2 hard limit (`memory.max`) of this process's cgroup or a
    /// visible ancestor, enforced against that cgroup's `memory.current`
    /// plus its OOM-safety floor.
    CgroupV2 { cgroup: String },
    /// cgroup v2 soft throttle watermark (`memory.high`) of this process's
    /// cgroup or a visible ancestor, past which the kernel reclaims and
    /// throttles without invoking the OOM killer. Bounds unthrottled supply
    /// against `memory.current` (with no OOM-safety floor) without clamping
    /// hard host capacity (`total`).
    CgroupV2High { cgroup: String },
    /// `RLIMIT_AS`, enforced against the process's `VmSize`.
    AddressSpace,
    /// The memory nodes `Mems_allowed` confines the process to, a strict
    /// subset of those with memory: their total, enforced against their
    /// used memory.
    AllowedNodes { nodes: Vec<usize> },
    /// The commit limit of the Windows job this process runs in (its job's
    /// or its process limit), enforced against the commit it counts.
    WindowsJobCommit,
    /// A Windows job's working-set limit (`MaximumWorkingSetSize`): a
    /// physical-memory scope, past which pages are trimmed.
    WindowsJobWorkingSet,
}

#[cfg(test)]
mod tests {
    use super::*;

    const GB: u64 = 1 << 30;

    fn cgroup(limit: u64, used: u64, reclaimable: u64) -> Limit {
        Limit {
            kind: ProcessLimitKind::CgroupV2 { cgroup: "/load".into() },
            limit_bytes: limit,
            used_bytes: used,
            reclaimable_bytes: reclaimable,
            floor_bytes: 0,
        }
    }

    fn host(total: u64, free: u64, clean: u64, cold: u64) -> Scope {
        Scope { total, supply: Supply { free_beyond_target: beyond(free, 0), clean_cache: clean, cold_reclaimable: cold } }
    }

    /// A cgroup's file cache is supply within it, all of it the kernel can
    /// reclaim, not only its inactive part; it binds where its supply is
    /// the least.
    #[test]
    fn a_cgroups_reclaimable_file_cache_is_supply() {
        let within = binding(host(64 * GB, 40 * GB, 0, 0), &[cgroup(32 * GB, 30 * GB, 10 * GB)]);
        assert_eq!(within, Binding { scope: host(32 * GB, 2 * GB, 10 * GB, 0), supplier: Some(0) });
    }

    /// The host's supply binds where it is less than every limit's, cold
    /// pages included, and the total stays the least of them.
    #[test]
    fn the_least_supply_binds_within_the_least_total() {
        let machine = host(64 * GB, 8 * GB, 4 * GB, 6 * GB);
        assert_eq!(
            binding(machine, &[cgroup(32 * GB, 10 * GB, 0)]),
            Binding { scope: host(32 * GB, 8 * GB, 4 * GB, 6 * GB), supplier: None },
            "the host's supply binds, so a growth shows in it at once"
        );
    }

    /// The scope never flips: as the host's supply falls past the cgroup's,
    /// the total holds and the supply falls with the host's alone. Where the
    /// two supplies are equal the host's binds, as it shows a growth at once
    /// and the cgroup's only within memcg's flush.
    #[test]
    fn the_scope_holds_as_the_least_supply_moves() {
        let limit = [cgroup(32 * GB, 20 * GB, 0)];
        let readings: Vec<Binding> = [16, 13, 12, 11, 8].map(|free| binding(host(64 * GB, free * GB, 0, 0), &limit)).into();
        assert!(readings.iter().all(|binding| binding.scope.total == 32 * GB));
        assert_eq!(readings.iter().map(|binding| binding.scope.supply.total() / GB).collect::<Vec<_>>(), [12, 12, 12, 11, 8]);
        assert_eq!(
            readings.iter().map(|binding| binding.supplier).collect::<Vec<_>>(),
            [Some(0), Some(0), None, None, None],
            "the scope whose supply binds is named with it"
        );
    }

    /// A cgroup v2 usage past its `memory.high` is an overrun its supply
    /// shows, less its clean cache, not saturated to none: it binds below
    /// a host with room, without clamping hard host capacity (`total`).
    #[test]
    fn a_cgroups_overrun_is_negative_supply() {
        let high = Limit {
            kind: ProcessLimitKind::CgroupV2High { cgroup: "/load".into() },
            limit_bytes: 32 * GB,
            used_bytes: 35 * GB,
            reclaimable_bytes: GB,
            floor_bytes: 0,
        };
        let overrun = binding(host(64 * GB, 40 * GB, 0, 0), &[high]);
        let supply = Supply { free_beyond_target: -3 * GB as i64, clean_cache: GB, cold_reclaimable: 0 };
        assert_eq!(overrun, Binding { scope: Scope { total: 64 * GB, supply }, supplier: Some(0) });
        assert_eq!(supply.balance(), -2 * GB as i64);
    }

    /// Soft `memory.high` bounds unthrottled supply without clamping hard
    /// host RAM capacity (`total`), whereas hard `memory.max` clamps `total`.
    #[test]
    fn soft_cgroup_high_bounds_supply_without_clamping_total() {
        let high = Limit {
            kind: ProcessLimitKind::CgroupV2High { cgroup: "/user.slice".into() },
            limit_bytes: 14 * GB,
            used_bytes: 10 * GB,
            reclaimable_bytes: GB,
            floor_bytes: 0,
        };
        let bound = binding(host(32 * GB, 20 * GB, 0, 0), &[high]);
        assert_eq!(bound.scope.total, 32 * GB, "soft memory.high must not clamp host RAM capacity");
        assert_eq!(bound.scope.supply.free_beyond_target, (4 * GB) as i64);
        assert_eq!(bound.scope.supply.clean_cache, GB);
        assert_eq!(bound.scope.supply.total(), 5 * GB);
        assert_eq!(bound.supplier, Some(0));
    }

    /// A cgroup with `cold_reclaimable = 0` must never inflate immediate
    /// non-swapping supply (`free_beyond_target + clean_cache`) above the
    /// physical host's when host swap (`cold_reclaimable > 0`) makes the
    /// host's total `balance()` larger than the cgroup's.
    #[test]
    fn host_swap_never_masks_physical_immediate_ram_exhaustion_behind_cgroup() {
        // Physical host: 64 GiB total, only 1 GiB immediate (0.5 free + 0.5 cache),
        // plus 8 GiB swap-backed cold_reclaimable -> balance = 9 GiB.
        let machine = host(64 * GB, GB / 2, GB / 2, 8 * GB);
        // Cgroup: 60 GiB limit, 57 GiB used, 0.5 GiB cache -> 3.5 GiB immediate, 0 cold -> balance = 3.5 GiB.
        let limit = [cgroup(60 * GB, 57 * GB, GB / 2)];
        let bound = binding(machine, &limit);
        assert_eq!(bound.scope.total, 60 * GB);
        // Total balance is still bounded by the cgroup (3.5 GiB).
        assert_eq!(bound.scope.supply.balance(), (3 * GB + GB / 2) as i64);
        // Immediate non-swapping supply MUST stay bounded by the physical host (1 GiB),
        // with the remaining 2.5 GiB explicitly accounted as swap-backed cold_reclaimable.
        assert_eq!(bound.scope.supply.free_beyond_target, (GB / 2) as i64);
        assert_eq!(bound.scope.supply.clean_cache, GB / 2);
        assert_eq!(bound.scope.supply.cold_reclaimable, 2 * GB + GB / 2);
        assert_eq!(bound.supplier, None, "host binds immediate supply");
    }

    /// A 32-bit count read across its wrap keeps rising.
    #[test]
    fn a_widened_count_rises_across_its_wrap() {
        let count = Widened::new();
        assert_eq!(count.of(u32::MAX - 1), u64::from(u32::MAX - 1));
        assert_eq!(count.of(3), u64::from(u32::MAX) + 4);
        assert_eq!(count.of(3), u64::from(u32::MAX) + 4);
    }

    #[test]
    fn apply_host_user_limit_preserves_used_and_handles_max_and_reserve() {
        let base_total = 64 * GB;
        let base_supply = Supply {
            free_beyond_target: (2 * GB) as i64,
            clean_cache: 20 * GB,
            cold_reclaimable: 5 * GB,
        };
        let base_used = i128::from(base_total) - i128::from(base_supply.balance());

        // Default limit is a strict no-op.
        let (t0, s0, r0, c0) =
            apply_host_user_limit(base_total, base_supply, 256 << 20, &StoreMemoryLimit::default());
        assert_eq!((t0, s0, r0, c0), (base_total, base_supply, 0, None));

        // Reserve below applied OS floor is a no-op.
        let (t1, s1, r1, c1) = apply_host_user_limit(
            base_total,
            base_supply,
            512 << 20,
            &StoreMemoryLimit {
                max_bytes: Some(40 * GB),
                reserve_bytes: Some(256 << 20),
            },
        );
        assert_eq!((t1, s1, r1, c1), (base_total, base_supply, 0, Some(40 * GB)));

        // Reserve exceeding applied floor shifts total and free_beyond_target equally,
        // keeping `used = total - supply.balance()` strictly invariant (zero drift).
        let os_floor = 256 << 20;
        let reserve = 10 * GB;
        let expected_extra = reserve - os_floor;
        let (t2, s2, r2, c2) = apply_host_user_limit(
            base_total,
            base_supply,
            os_floor,
            &StoreMemoryLimit {
                max_bytes: Some(44 * GB),
                reserve_bytes: Some(reserve),
            },
        );
        assert_eq!(r2, expected_extra);
        assert_eq!(t2, base_total - expected_extra);
        assert_eq!(c2, Some(44 * GB));
        assert!(s2.total() <= t2);
        let used2 = i128::from(t2) - i128::from(s2.balance());
        assert_eq!(used2, base_used, "reserve_bytes must never shift used/others");
    }
}
