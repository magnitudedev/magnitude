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
use std::time::{Duration, Instant};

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

/// The CPU as the OS reports it: the platform's identifying CPU fields,
/// then `;isa=<tier>` for the highest native tier it supports, and
/// `;cache=<bytes>` for its reported cache when non-zero.
pub(crate) fn cpu_identity(sys: &impl Sys, cache: CacheSize) -> String {
    let mut identity = platform::cpu_identity(sys);
    if let Some(tier) = seismic_native_cpu::Tier::detected() {
        identity.push_str(&format!(";isa={}", tier.name()));
    }
    if cache.bytes > 0 {
        identity.push_str(&format!(";cache={}", cache.bytes));
    }
    identity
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

/// Host RAM at one instant from `sys` ([`host_sample`]).
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn sample(sys: &impl Sys) -> HostSample {
    sample_with_limits(sys, &StoreMemoryLimit::default())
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

/// Host RAM at one instant: what the OS can give a taker without writing
/// anyone's dirty data ([`Supply`]), the total it is of, the OS's pressure
/// level, and the machine's counters ([`Counted`]): other programs' cold
/// pages, the harm that shows where their working sets lie with this
/// process's own share of it, and on macOS the wired count the GPU's
/// ceiling reads. Every figure is the machine's, ours included: the memory
/// ledger attributes its own changes ([`Lag`] says how late each shows in
/// the supply, [`Counted`] what the counters show).
///
/// Its total is the least of the host's RAM and each limit on this
/// process ([`Limit`]: a Linux cgroup's, `RLIMIT_AS`, its memory nodes', a
/// Windows job's), read again at every sample, and its supply the least
/// any of them leaves ([`binding`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HostSample {
    /// When the reading of the live figures (`total`, `supply`,
    /// `pressure`, `wired.limit`) began.
    pub at: Instant,
    /// The page size `cold`, `harm` and `wired` count in.
    pub page_bytes: u64,
    /// Bytes of the binding scope.
    pub total: u64,
    pub supply: Supply,
    /// The OS's own active reclaim band above the floor already subtracted
    /// from [`Supply::free_beyond_target`], in bytes:
    /// - Linux: the zones' `high − low` watermark span (`/proc/zoneinfo`, or
    ///   the kernel's `watermark_scale_factor` / `min_free_kbytes` distance),
    ///   scoped to allowed NUMA nodes where `Mems_allowed` binds.
    /// - macOS: `vm.vm_page_background_target` above `free_target` (`0` where
    ///   unreported).
    /// - Windows: `0` (`windows_floor` is already subtracted from
    ///   `free_beyond_target`).
    pub reclaim_band: u64,
    /// When the counters below show the machine.
    pub counted: Counted,
    /// Cold anonymous pages machine-wide and, where the OS isolates it
    /// (Linux solo cgroup v2), this process's own share. A counter ([`Counted`]).
    pub cold: ColdPages,
    /// Physical RAM bytes currently freed by OS anonymous reclamation
    /// (compression and swap-out of anonymous pages out of RAM):
    /// - macOS: `max(total_uncompressed_pages_in_compressor - compressor_page_count, swap_used)`
    ///   (physical RAM savings from compressing pages into the compressor plus
    ///   swapped-out compressor segments).
    /// - Linux: `SwapTotal - SwapFree`.
    /// - Windows: `0`.
    ///
    /// Used by the memory ledger's boundary and live headroom guards so free
    /// pages manufactured by OS compression/swap-out are never mistaken for an
    /// exogenous app exit freeing RAM.
    pub evicted_anon: u64,
    /// Bytes currently written out to disk swap:
    /// - macOS: `vm.swapusage.xsu_used` (strictly APFS SSD swap, excluding
    ///   in-RAM compressed segments so normal macOS in-RAM compression of idle
    ///   desktop apps under `Normal` pressure is distinguished from disk swap).
    /// - Linux: `SwapTotal - SwapFree` (same as `evicted_anon`).
    /// - Windows: `0`.
    pub swap_used: u64,
    /// This process's own anonymous memory the OS holds outside RAM at the
    /// sample, compressed or swapped ([`OwnReclaimed`]): what of the
    /// process's allocations `total − supply` no longer shows. Read live
    /// with `supply`, never a counter.
    /// The OS reports it directly, where a resident figure would not
    /// separate the process's allocations from what else is mapped into it
    /// (a macOS task's resident size includes the Metal buffers and files
    /// it maps; a cgroup's `memory.current` includes its page cache, which
    /// `supply` counts).
    /// - macOS: `task_vm_info.compressed`, the task's `internal_compressed`
    ///   ledger: a page compressed is debited from the task's resident
    ///   anonymous pages and credited here at a whole page, and stays here
    ///   while its compressor segment is swapped out. Wired pages are never
    ///   compressed.
    /// - Linux: `/proc/self/status`'s `VmSwap`, the process's anonymous
    ///   pages in swap, zswap's included (the mm's `MM_SWAPENTS`); none
    ///   where the kernel reports no `VmSwap` (no `CONFIG_SWAP`, a sandbox's
    ///   own `/proc`). It is
    ///   the mm's counter as `/proc` reads it: per-thread caches of up to 64
    ///   events before Linux 6.2, a per-CPU counter's approximate read
    ///   since, so it may be off by those batches either way. A driver's
    ///   pinned pages (CUDA's page-locked host memory) are never swapped.
    /// - Windows: the process's private commit (`PrivateUsage`) less its
    ///   private working set (`PrivateWorkingSetSize`): private pages
    ///   trimmed out of the working set, an upper bound of those out of
    ///   RAM, since a trimmed page waits on the modified list until it is
    ///   written to the page file, and a committed page never touched
    ///   counts too. None before Windows 10 1809, which reports no private
    ///   working set.
    pub own_reclaimed: Option<OwnReclaimed>,
    /// The GPU's wired figures: on macOS only, where the GPU wires host RAM.
    pub wired: Option<WiredFigures>,
    /// The machine's harm and this process's share of it, counted together;
    /// none where the OS counts no share of this process's in the machine's
    /// unit ([`Harm`]).
    pub harm: Option<Harm>,
    /// The OS's pressure level; none where the OS reports none (Linux built
    /// or booted without PSI, `psi=0`).
    pub pressure: Option<PressureLevel>,
    /// Cumulative monotonic OS memory full-stall counters in microseconds
    /// (Linux `/proc/pressure/memory` and cgroup v2 `memory.pressure`
    /// `full total=`), if reported by the OS. Consumers measuring their own
    /// quiet intervals use deltas of these counters directly instead of sharing
    /// process-global PSI delta state.
    pub psi_stall_us: Option<PsiStallUs>,
    pub lag: Lag,
    /// OS/cgroup safety floor already subtracted from [`Supply::free_beyond_target`]
    /// (never deducted from [`Self::total`]):
    /// - Linux: binding cgroup's `oom_floor` (or `0` for soft `memory.high` /
    ///   `RLIMIT_AS`), or bare-metal/NUMA `max(zone_floor, oom_floor(total, swap_disabled))`.
    /// - macOS: `free_target` bytes (`vm.vm_page_free_target` floored by the OS reserve).
    /// - Windows: `windows_floor` (or binding job's floor).
    ///
    /// Combined with [`Self::user_reserve`] via [`Self::os_reserve_applied`] so
    /// downstream pinned host-tier reserves never double-reserve headroom
    /// already withheld here.
    pub applied_floor: u64,
    /// Extra bytes beyond the OS/cgroup floor deducted from [`Self::total`] and
    /// [`Supply::free_beyond_target`] by configured `MemoryLimits::host.reserve_bytes`.
    /// `0` when automatic or already covered by the OS/cgroup floor.
    pub user_reserve: u64,
    /// Hard ceiling on bytes Magnitude itself may hold in host RAM (and unified
    /// memory), from configured `MemoryLimits::host.max_bytes`. Never shifts
    /// `used = total - supply`.
    pub user_cap: Option<u64>,
    /// Remaining OS virtual commit headroom above the safety floor (and user
    /// reserve, or above zero inside an isolated job-object commit limit) on
    /// platforms where GPU allocations consume host virtual commit 1:1 (Windows
    /// WDDM); `None` on Linux and macOS.
    pub commit_headroom: Option<u64>,
}

impl HostSample {
    /// Total OS/cgroup safety floor and explicit user reserve already deducted
    /// from [`Supply::free_beyond_target`]: `applied_floor + user_reserve`.
    pub const fn os_reserve_applied(&self) -> u64 {
        self.applied_floor.saturating_add(self.user_reserve)
    }

    /// Physical/binding-scope host total before deducting [`Self::user_reserve`]:
    /// `total + user_reserve`.
    pub const fn raw_total(&self) -> u64 {
        self.total.saturating_add(self.user_reserve)
    }
}

/// What the OS can give a taker without writing anyone's dirty data, in
/// bytes, in its three parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Supply {
    /// Free pages less the floor the OS keeps free by reclaiming, negative
    /// where the OS has fallen below that floor (pages taken of its reserve
    /// that its reclaim has not yet refilled), so a fall of free memory
    /// shows whole, above the floor or below it: macOS
    /// `vm.page_free_count + vm.page_purgeable_count` less
    /// `vm.vm_page_free_target` (with a small multi-GB reserve floor);
    /// Linux `MemFree` less `max(zone_low, oom_floor)` (`/proc/zoneinfo` and
    /// [`limits::oom_floor`]);
    /// Windows `Free & Zero` less Windows' host safety floor. In a binding
    /// limit, the limit less its usage.
    pub free_beyond_target: i64,
    /// File pages no one has dirtied, which the OS drops without writing:
    /// macOS live file-backed pages (`vm.page_pageable_external_count`, else
    /// `external_page_count`) above the larger of `vm.vm_page_xpmapped_min`
    /// and any temporary compression floor while the OS compresses others'
    /// memory;
    /// Linux `Active(file) + Inactive(file) − Dirty − Writeback` uniformly
    /// across bare metal, NUMA, and cgroups (protected by OS watermarks and
    /// `oom_floor`);
    /// Windows reclaimable standby
    /// lists (`Normal Priority` + `Reserve`, keeping `Standby Cache Core`
    /// protected), bounded with free pages by available system commit.
    pub clean_cache: u64,
    /// What compressing or swapping the cold anonymous pages frees, bounded
    /// by where they can go: macOS [`HostSample::cold`] times what the
    /// compressor saves of a page (`1 − compressor_page_count /
    /// total_uncompressed_pages_in_compressor`, of the snapshot `cold` is
    /// counted in, none while it stores nothing) plus free swap
    /// (`vm.swapusage`), never more than the cold pages; Linux `Inactive(anon)` within `SwapFree`; none on Windows
    /// ([`HostSample::cold`]) and none within a binding limit.
    pub cold_reclaimable: u64,
}

impl Supply {
    /// The three parts together, signed: below zero where the OS is short
    /// of its own floor by more than its cache and cold pages give.
    pub fn balance(&self) -> i64 {
        let rest = i64::try_from(self.clean_cache.saturating_add(self.cold_reclaimable)).expect("a store's bytes fit i64");
        self.free_beyond_target.saturating_add(rest)
    }

    /// The three parts together in signed 128-bit arithmetic (never saturating
    /// around large negative `free_beyond_target` + large cache).
    pub fn signed_total(&self) -> i128 {
        i128::from(self.free_beyond_target)
            + i128::from(self.clean_cache)
            + i128::from(self.cold_reclaimable)
    }

    /// What a taker can have now: the balance, none where it is short.
    pub fn total(&self) -> u64 {
        self.balance().max(0).unsigned_abs()
    }
}

/// `free` less `floor`, signed: what [`Supply::free_beyond_target`] holds.
/// Clamped to `i64::MIN..=i64::MAX` so OS limits above `i64::MAX` (such as
/// Linux `RLIMIT_AS` or Windows working-set/job caps) never panic.
pub(crate) fn beyond(free: u64, floor: u64) -> i64 {
    (i128::from(free) - i128::from(floor)).clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64
}

/// When a sample's counters show the machine, by the OS's mechanism that
/// serves them: every event at least `lag` before `at` shows in them, and
/// none after `at`. The counters are `cold`, `own_cold`, `harm` and the
/// wired count, read together, this process's share of `harm` just after
/// the machine's, so an event between the two is counted as its own and
/// never as another program's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counted {
    pub at: Instant,
    /// - macOS: how long before `at` the snapshot `host_statistics64`
    ///   served may have been taken. It serves an ordinary process the
    ///   latest snapshot any ordinary process took while a window of XNU's
    ///   `HOST_STATISTICS_TIME_WINDOW` (1 s) holds more requests than the
    ///   window's random allowance, so a snapshot that differs from the one
    ///   the sample before was served was taken after that sample began, and
    ///   within the window: `lag` is the lesser of the two, and a snapshot
    ///   served again keeps the `at` and `lag` it was first read with.
    /// - Linux: the slower of the folds the counters pass through, the
    ///   per-CPU counts `/proc` sums (`vm.stat_interval`, its timer rounded
    ///   up to the next whole second by `round_jiffies_relative`) and, where
    ///   `harm` or `own_cold` is a cgroup's, memcg's periodic statistics
    ///   flush (`FLUSH_TIME`, 2 s, `mm/memcontrol.c`), from when the reading
    ///   began.
    /// - Windows: since the reading began, the counters being the kernel's
    ///   own counts, read in the call.
    pub lag: Duration,
}

/// This process's own anonymous bytes the OS holds outside RAM, compressed
/// or swapped ([`HostSample::own_reclaimed`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OwnReclaimed {
    /// The bytes out of RAM, counted at their uncompressed size.
    pub bytes: u64,
    /// Of `bytes`, what the OS's compressed store (macOS's compressor,
    /// Linux's zswap) holds of them in RAM, at its compressed size: in
    /// what the machine uses, and in no figure of what the process holds.
    /// None where the OS gives no figure (Linux outside a cgroup of this
    /// process alone or without zswap, Windows): the process's compressed
    /// pages then read as other programs' memory, by at most that store's
    /// size.
    /// - macOS: `bytes` at the compressor's machine-wide ratio
    ///   (`compressor_page_count / total_uncompressed_pages_in_compressor`),
    ///   the task's own ratio not being reported.
    /// - Linux: the own cgroup's `memory.stat` `zswap`.
    pub stored: u64,
    /// Whether `bytes` is the OS's exact count (macOS's `internal_compressed`
    /// ledger) or approximate (Linux's batched swap count; Windows reports
    /// `None` because `PagefileUsage` includes WDDM GPU backing commit): where
    /// it is exact, a process's bytes the machine's use does not hold beyond
    /// it can only be an accounting error.
    pub exact: bool,
}

impl OwnReclaimed {
    /// None of the process's bytes out of RAM, exactly.
    pub const NONE: Self = Self { bytes: 0, stored: 0, exact: true };
}

/// Cold anonymous bytes machine-wide and this process's own share where the
/// OS isolates it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ColdPages {
    /// Machine-wide cold anonymous bytes (0 where the OS has no cold queue,
    /// e.g. Windows).
    pub machine: u64,
    /// This process's own share of `machine`: Linux's `inactive_anon` of this
    /// process's own cgroup v2 (`memory.stat`); `None` on macOS, Windows, and
    /// Linux in a shared cgroup or cgroup v1.
    pub own: Option<u64>,
}

/// How late Apple Silicon `AGXAccelerator` `"In use system memory"` can lag
/// behind this process's own Metal buffer releases after XNU has already
/// returned the freed pages to `vm.page_free_count` / `vm.page_purgeable_count`
/// (observed 100–600 ms on M4 Pro and multi-second on M2 Pro).
pub const IOGPU_WIRE_RELEASE_LAG: Duration = Duration::from_secs(5);

/// XNU's `HOST_STATISTICS_TIME_WINDOW` (`osfmk/kern/host.c`): `host_statistics64`
/// caches VM counter snapshots across this window for ordinary processes.
pub const MACOS_STATISTICS_WINDOW: Duration = Duration::from_secs(1);

/// macOS's wired figures: the system's GPU wired ceiling and what is wired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WiredFigures {
    pub limit: WiredLimit,
    /// Bytes wired against the GPU's wired ceiling, ours included: on Apple
    /// Silicon, IOGPU's `AGXAccelerator` `PerformanceStatistics`
    /// `"In use system memory"` (live at [`HostSample::at`], excluding XNU
    /// kernel wired pages that do not count against `iogpu.wired_limit_mb` /
    /// `recommendedMaxWorkingSetSize`), falling back to machine-wide
    /// `vm_statistics64.wire_count` (at [`HostSample::counted`]) where
    /// `AGXAccelerator` is unavailable.
    pub wire_count: u64,
    /// When `wire_count` was sampled: [`HostSample::at`] when read live from
    /// IOGPU `AGXAccelerator`, or [`HostSample::counted`]'s `at` when falling
    /// back to `vm_statistics64.wire_count`.
    pub at: Instant,
}

/// The ceiling on host RAM Apple silicon's GPU may wire, as the IOGPU
/// stack's sysctls state it: `iogpu.wired_limit_mb` (macOS 14+, in MiB),
/// then `debug.iogpu.wired_limit` (macOS 13, in bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WiredLimit {
    /// Neither set (zero): the OS's default, which is no number the host
    /// reads; the device's `recommendedMaxWorkingSetSize` reports it, and
    /// the memory ledger reads it there.
    OsDefault,
    /// Set, in bytes.
    Set(u64),
}

/// The machine's harm: programs bringing back what the OS reclaimed from
/// them, cumulative and never decreasing (an OS count narrower than 64 bits
/// is widened across its wraps), and this process's share of the same
/// events in the same unit, so its own paging never reads as another
/// program's. One count of each OS:
/// - macOS: pages decompressed and swapped in, the machine's
///   (`HOST_VM_INFO64`'s `decompressions + swapins`) and the task's
///   (`task_vm_info`'s `decompressions` plus its `ledger_swapins` bytes in
///   pages).
/// - Linux: pages refaulted, the machine's (`/proc/vmstat`'s
///   `workingset_refault_anon + workingset_refault_file`,
///   `workingset_refault` before Linux 5.9) and those of this process's
///   own cgroup v2 (its `memory.stat`'s same counts). No count is kept per
///   process, so a cgroup's counts are this process's only where the
///   cgroup has a memory controller, lists this process alone and has no
///   descendant; in a cgroup shared with any other process, an ancestor's,
///   or without a cgroup v2 memory controller, there is no share, and no
///   harm.
/// - Windows: none. Windows has no unprivileged counter that separates
///   reclaimed-page refaults from cold file, DLL, or memory-mapped reads
///   (`\Memory\Page Reads/sec` and `HardFaultCount` count all hard faults).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Harm {
    pub machine: u64,
    pub own: u64,
}

/// Linux PSI `full` memory-stall percentage threshold classified as
/// [`PressureLevel::Critical`]. Shared by Linux `PsiTracker` and consumers
/// computing self-scoped quiet-window stall rates from [`PsiStallUs`].
pub const PSI_FULL_CRITICAL_PCT: f64 = 0.5;

/// Cumulative monotonic OS memory full-stall counters in microseconds
/// (Linux `/proc/pressure/memory` and cgroup v2 `memory.pressure` `full total=`),
/// kept separate so consumers can compute exact stall rates over any `[s0, s1]`
/// wall interval without sharing process-global PSI delta state or mixing
/// machine and cgroup baselines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PsiStallUs {
    /// Machine-wide `/proc/pressure/memory` `full total=` in microseconds.
    pub machine_full_us: Option<u64>,
    /// Process cgroup v2 `memory.pressure` `full total=` in microseconds.
    pub cgroup_full_us: Option<u64>,
}

impl PsiStallUs {
    /// Maximum cumulative `full` stall delta (in microseconds) across machine
    /// and cgroup counters between `earlier` and `self`, computed independently
    /// per counter without mixing baselines.
    ///
    /// Returns `None` (unproven recovery) if neither counter is present or if
    /// any counter present in `earlier` disappears or regresses (`now < prev`,
    /// e.g. cgroup move/reset) so a missing/reset cgroup counter can never
    /// certify recovery from a quiet machine counter alone.
    pub fn delta_full_us_since(self, earlier: Self) -> Option<u64> {
        let checked_delta = |now: Option<u64>, prev: Option<u64>| -> Result<Option<u64>, ()> {
            match (prev, now) {
                (Some(p), Some(n)) if n >= p => Ok(Some(n - p)),
                (Some(_), _) => Err(()),
                (None, _) => Ok(None),
            }
        };
        let machine = checked_delta(self.machine_full_us, earlier.machine_full_us).ok()?;
        let cgroup = checked_delta(self.cgroup_full_us, earlier.cgroup_full_us).ok()?;
        match (machine, cgroup) {
            (Some(m), Some(c)) => Some(m.max(c)),
            (Some(m), None) => Some(m),
            (None, Some(c)) => Some(c),
            (None, None) => None,
        }
    }
}

/// The OS's memory pressure level now.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PressureLevel {
    Normal,
    /// macOS `kern.memorystatus_vm_pressure_level` warn; Linux PSI `some >= 1.0%`;
    /// Windows the low-memory resource notification or commit headroom within
    /// the host safety floor.
    Warn,
    /// macOS critical; Linux PSI `full >= 0.5%` ([`PSI_FULL_CRITICAL_PCT`]);
    /// Windows critical commit exhaustion (`<= floor / 2`) or low-memory
    /// notification with physical availability within the host safety floor.
    Critical,
}

/// How late this process's own changes to host RAM show in a sample's
/// supply, by the OS's own mechanisms. Only the host's: a GPU allocator's
/// release on unified memory shows by that allocator's mechanism, which its
/// backend states.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lag {
    /// How late this process's release shows: at once everywhere (`munmap`
    /// and `free` return the pages in the call; a cgroup's `memory.current`
    /// and a Windows job's commit uncharge them in it).
    pub release: Duration,
    /// How late this process's growth shows: at once on the host and in a
    /// Windows job (first touch, wiring and commit count in the call).
    /// Where a Linux cgroup's supply binds ([`binding`]), its clean cache is
    /// read from `memory.stat`, which shows the cache a growth displaced
    /// within memcg's periodic statistics flush (`FLUSH_TIME`, 2 s,
    /// `mm/memcontrol.c`): a growth shows whole within it.
    pub growth: Duration,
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

    #[test]
    fn psi_stall_us_computes_independent_machine_and_cgroup_deltas() {
        let s0 = PsiStallUs {
            machine_full_us: Some(11_684_804_491),
            cgroup_full_us: Some(5_000),
        };
        // Zero advance on both -> 0 us even with huge baseline.
        assert_eq!(s0.delta_full_us_since(s0), Some(0));

        // Cgroup advances more than machine -> takes max of independent deltas.
        let s1 = PsiStallUs {
            machine_full_us: Some(11_684_804_591), // +100 us
            cgroup_full_us: Some(5_400),           // +400 us
        };
        assert_eq!(s1.delta_full_us_since(s0), Some(400));

        // Machine advances more than cgroup.
        let s2 = PsiStallUs {
            machine_full_us: Some(11_684_805_491), // +1000 us from s0
            cgroup_full_us: Some(5_200),           // +200 us from s0
        };
        assert_eq!(s2.delta_full_us_since(s0), Some(1_000));

        // Machine-only or cgroup-only comparisons work when the same source persists.
        let m0 = PsiStallUs { machine_full_us: Some(11_684_804_491), cgroup_full_us: None };
        let m1 = PsiStallUs { machine_full_us: Some(11_684_804_791), cgroup_full_us: None };
        assert_eq!(m1.delta_full_us_since(m0), Some(300));
        let c0 = PsiStallUs { machine_full_us: None, cgroup_full_us: Some(5_000) };
        let c1 = PsiStallUs { machine_full_us: None, cgroup_full_us: Some(5_250) };
        assert_eq!(c1.delta_full_us_since(c0), Some(250));

        // Disappearing or regressing counter returns None (unproven recovery —
        // a lost/reset cgroup counter never certifies recovery from machine alone).
        let cgroup_gone = PsiStallUs { machine_full_us: Some(11_684_804_491), cgroup_full_us: None };
        assert_eq!(cgroup_gone.delta_full_us_since(s0), None);
        let cgroup_reset = PsiStallUs { machine_full_us: Some(11_684_804_491), cgroup_full_us: Some(4_999) };
        assert_eq!(cgroup_reset.delta_full_us_since(s0), None);

        // Disjoint counters yield None (never mix machine and cgroup baselines).
        assert_eq!(c1.delta_full_us_since(m0), None);
    }
}
