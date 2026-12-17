//! Host RAM sample on macOS: live `vm.*` sysctls, `host_statistics64`
//! snapshots paired with task paging, and Apple Silicon IOGPU wired limits.

use super::super::{
    apply_host_user_limit, beyond, resolve, ColdPages, Counted, Harm, HostSample, Lag,
    OwnReclaimed, PressureLevel, Supply, Widened, WiredFigures, WiredLimit,
};
use super::{capacity, sysctl_always, sysctl_count, Sys};
use seismic_topology::StoreMemoryLimit;
use std::ffi::{c_char, c_void};
use std::time::{Duration, Instant};

type CFTypeRef = *const c_void;
type IoObject = u32;

#[link(name = "IOKit", kind = "framework")]
unsafe extern "C" {
    fn IOServiceMatching(name: *const c_char) -> *mut c_void;
    fn IOServiceGetMatchingService(main_port: u32, matching: *mut c_void) -> IoObject;
    fn IORegistryEntryCreateCFProperty(
        entry: IoObject,
        key: CFTypeRef,
        allocator: CFTypeRef,
        options: u32,
    ) -> CFTypeRef;
    fn IOObjectRelease(object: IoObject) -> i32;
}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFStringCreateWithCString(
        allocator: CFTypeRef,
        text: *const c_char,
        encoding: u32,
    ) -> CFTypeRef;
    fn CFGetTypeID(value: CFTypeRef) -> usize;
    fn CFDictionaryGetTypeID() -> usize;
    fn CFDictionaryGetValue(dict: CFTypeRef, key: CFTypeRef) -> CFTypeRef;
    fn CFNumberGetTypeID() -> usize;
    fn CFNumberGetValue(number: CFTypeRef, kind: isize, value: *mut c_void) -> u8;
    fn CFRelease(value: CFTypeRef);
}

/// `kIOMainPortDefault`.
const MAIN_PORT: u32 = 0;
/// `kCFStringEncodingUTF8`.
const UTF8: u32 = 0x0800_0100;
/// `kCFNumberSInt64Type`.
const SINT64: isize = 4;

struct IoGuard(IoObject);

impl Drop for IoGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a non-zero owned `io_object_t`.
        unsafe {
            let _ = IOObjectRelease(self.0);
        }
    }
}

struct CfGuard(CFTypeRef);

impl Drop for CfGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` is a non-null owned `CFTypeRef`.
        unsafe {
            CFRelease(self.0);
        }
    }
}

/// Apple Silicon IOGPU's `"In use system memory"` from IORegistry
/// `AGXAccelerator` → `PerformanceStatistics`, in bytes.
///
/// On Apple Silicon, `recommendedMaxWorkingSetSize` / `iogpu.wired_limit_mb`
/// caps the IOGPU subsystem's wired allocations alone (macOS reserves the
/// remainder of RAM for XNU kernel wired pages). Reading IOGPU's in-use system
/// memory excludes XNU kernel wired pages that do not count against the GPU
/// wired ceiling; returns `None` where `AGXAccelerator` or the property is
/// unavailable (e.g. Intel Mac or VM).
pub(super) fn iogpu_in_use_memory() -> Option<u64> {
    // SAFETY: each IOKit and CoreFoundation call receives valid arguments per
    // its documentation; `IOServiceGetMatchingService` consumes the matching
    // dictionary, and every owned `io_object_t` / `CFTypeRef` is wrapped in a
    // drop guard immediately upon creation.
    unsafe {
        let matching = IOServiceMatching(c"AGXAccelerator".as_ptr());
        if matching.is_null() {
            return None;
        }
        let service = IOServiceGetMatchingService(MAIN_PORT, matching);
        if service == 0 {
            return None;
        }
        let service = IoGuard(service);

        let stats_key =
            CFStringCreateWithCString(std::ptr::null(), c"PerformanceStatistics".as_ptr(), UTF8);
        if stats_key.is_null() {
            return None;
        }
        let stats_key = CfGuard(stats_key);

        let stats = IORegistryEntryCreateCFProperty(service.0, stats_key.0, std::ptr::null(), 0);
        if stats.is_null() {
            return None;
        }
        let stats = CfGuard(stats);
        if CFGetTypeID(stats.0) != CFDictionaryGetTypeID() {
            return None;
        }

        let mem_key =
            CFStringCreateWithCString(std::ptr::null(), c"In use system memory".as_ptr(), UTF8);
        if mem_key.is_null() {
            return None;
        }
        let mem_key = CfGuard(mem_key);

        // Borrowed from `stats`; stays valid until `stats` is dropped.
        let value = CFDictionaryGetValue(stats.0, mem_key.0);
        if value.is_null() || CFGetTypeID(value) != CFNumberGetTypeID() {
            return None;
        }
        let mut bytes = 0i64;
        if CFNumberGetValue(value, SINT64, (&raw mut bytes).cast()) == 0 {
            return None;
        }
        u64::try_from(bytes).ok()
    }
}

/// XNU's `HOST_STATISTICS_TIME_WINDOW` (`osfmk/kern/host.c`): within a
/// window of it, once ordinary processes have asked a flavor more often than
/// the window's random allowance (2 to 10 requests), `host_statistics64`
/// serves the snapshot the latest ordinary request took. The inactive,
/// decompression and swap-in counts have no live sysctl, nor does the wired
/// count before macOS 26 (macOS 15.7.9 defines no `vm.page_wired_count`),
/// so they show the machine as late as this.
pub(super) const STATISTICS_WINDOW: Duration = Duration::from_secs(1);

/// The bytes of `statistics`, zeroed before the kernel wrote it, padding
/// included: two snapshots are the same exactly where these are.
fn snapshot_bytes(
    statistics: &libc::vm_statistics64,
) -> [u8; std::mem::size_of::<libc::vm_statistics64>()] {
    // SAFETY: a plain C structure of integers, read as its bytes.
    unsafe { std::mem::transmute_copy(statistics) }
}

/// The counters' snapshot a sample read, with what it pairs with.
#[derive(Clone, Copy)]
pub(super) struct Snapshot {
    pub(super) statistics: libc::vm_statistics64,
    pub(super) counted: Counted,
    /// This process's own paging, read as the snapshot was first served.
    pub(super) own: u64,
    /// The file pages the OS keeps ([`file_floor`]), in pages.
    pub(super) file_floor: u64,
    /// IOGPU `"In use system memory"` captured beside `statistics.wire_count`
    /// when this snapshot was first served, so `non_gpu_wired = vm_wired -
    /// iogpu_in_use` stays free of 1 s clock skew while `statistics` is cached.
    pub(super) iogpu_in_use: Option<u64>,
}

/// The non-speculative file pages the OS keeps while it compresses or swaps
/// others' memory instead of evicting file cache, as the snapshot `statistics`
/// after `before` shows them:
/// - Under non-`Normal` pressure (`Warn`/`Critical`) or unreported pressure:
///   - latches `non_spec` when `compressions + swapouts` exceeded both the free
///     margin above `free_target` and a full `free_target` refill, `non_spec`
///     did not surge past minor jitter (`<= prev_non_spec + free_target`), and
///     reclamation outpaced file-cache eviction (`reclaimed_out > evicted`);
///   - or, under standing `Warn`/`Critical` pressure with low free memory
///     (`free <= background_target.max(free_target)`), an occupied compressor
///     (`compressor_page_count > 0`), and little/no file eviction
///     (`evicted <= free_target`), latches `non_spec` even if the compression
///     burst already completed in an earlier snapshot.
/// - Under `Normal` pressure: opportunistic background compression alongside
///   active file-cache eviction (clean GGUF downloads or eviction drains) never
///   latches `file_floor`; however, once XNU's compressor holds a substantial
///   compressed store (`compressor_page_count > free_target`) or swaps out
///   pages while `free` sits inside the background reclaim band
///   (`free <= background_target.max(free_target)`) and anonymous reclamation
///   exceeds both `free_target` and `2 * evicted` with flat `non_spec`, XNU has
///   hit its protected mapped-binary/framework floor even if
///   `kern.memorystatus_vm_pressure_level` still reads `Normal`, so `non_spec`
///   latches as the floor.
/// - Otherwise preserves `before.file_floor`, clamped to current `non_spec`.
pub(super) fn file_floor(
    before: Option<&Snapshot>,
    statistics: &libc::vm_statistics64,
    free_target: u64,
    background_target: u64,
    pressure: Option<PressureLevel>,
) -> u64 {
    let Some(before) = before else { return 0 };
    let compressed =
        u64::from(statistics.compressions).saturating_sub(u64::from(before.statistics.compressions));
    let swapouts =
        u64::from(statistics.swapouts).saturating_sub(u64::from(before.statistics.swapouts));
    let reclaimed_out = compressed.saturating_add(swapouts);
    let non_spec = u64::from(statistics.external_page_count)
        .saturating_sub(u64::from(statistics.speculative_count));
    let prev_non_spec = u64::from(before.statistics.external_page_count)
        .saturating_sub(u64::from(before.statistics.speculative_count));
    let evicted = prev_non_spec.saturating_sub(non_spec);
    let free = u64::from(statistics.free_count).saturating_sub(u64::from(statistics.speculative_count))
        + u64::from(statistics.purgeable_count);
    let low_free_band = background_target.max(free_target);
    let not_bulk_file_growth = non_spec <= prev_non_spec.saturating_add(free_target);
    let heavy_reclaim = reclaimed_out > free.saturating_sub(free_target).max(free_target);
    let latched = match pressure {
        Some(PressureLevel::Normal) => {
            let compressor_occupied =
                u64::from(statistics.compressor_page_count) > free_target || swapouts > 0;
            compressor_occupied
                && free <= low_free_band
                && heavy_reclaim
                && not_bulk_file_growth
                && reclaimed_out > evicted.saturating_mul(2)
        }
        Some(PressureLevel::Warn | PressureLevel::Critical) => {
            let active_compression =
                heavy_reclaim && not_bulk_file_growth && reclaimed_out > evicted;
            let standing_pressure_floor = free <= low_free_band
                && not_bulk_file_growth
                && evicted <= free_target
                && (statistics.compressor_page_count > 0 || swapouts > 0);
            active_compression || standing_pressure_floor
        }
        None => heavy_reclaim && not_bulk_file_growth && reclaimed_out > evicted,
    };
    let floor = if latched { non_spec } else { before.file_floor };
    floor.min(non_spec)
}

/// The snapshot the latest sample was served, and when that sample began.
pub(super) struct Served {
    pub(super) snapshot: Snapshot,
    pub(super) began: Instant,
}

/// The process's samples' snapshots, in order.
static SERVED: std::sync::Mutex<Option<Served>> = std::sync::Mutex::new(None);

/// Clear this process's cached snapshot history (including any latched `file_floor`),
/// so the next host sample starts fresh — matching a newly spawned worker process.
pub(crate) fn reset_sample_history() {
    *SERVED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
}

/// The VM's counts and this process's own paging as one snapshot, read in a
/// sample that began at `began`, with the task's figures read beside it,
/// live.
///
/// A snapshot differing from the one the sample before was served was taken
/// after that sample began (the kernel serves the latest one taken), within
/// [`STATISTICS_WINDOW`] of now, and before now: its counters count every
/// event before the later of the two bounds, none after now, and this
/// process's paging is read just before now, beside it. One the same as the
/// sample before's is that snapshot, served again, or the machine's counts
/// unchanged since, this process's paging among them: it keeps the instant
/// and the paging it was first read with.
fn snapshot(
    sys: &impl Sys,
    began: Instant,
    page: u64,
    free_target: u64,
    background_target: u64,
    pressure: Option<PressureLevel>,
    iogpu_in_use: Option<u64>,
) -> (Snapshot, TaskVm) {
    // A holder that panicked left the last snapshot whole: it is replaced
    // in one store.
    let mut served = SERVED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let statistics = sys.vm_statistics();
    // Read on every sample, so its 32-bit decompressions widen across
    // every wrap; after the machine's, so a page between the two counts as
    // the process's alone, never another program's.
    let task = sys.task_vm();
    let snapshot = paired(
        served.take(),
        statistics,
        Instant::now(),
        own_paging(&task, page),
        free_target,
        background_target,
        pressure,
        iogpu_in_use,
    );
    *served = Some(Served { snapshot, began });
    (snapshot, task)
}

/// The snapshot `statistics`, served at `at` beside this process's paging
/// `own`, after the sample `before` ([`snapshot`]), its file floor judged
/// against the free-page target `free_target` and `background_target`
/// ([`file_floor`]).
#[allow(clippy::too_many_arguments)]
pub(super) fn paired(
    before: Option<Served>,
    statistics: libc::vm_statistics64,
    at: Instant,
    own: u64,
    free_target: u64,
    background_target: u64,
    pressure: Option<PressureLevel>,
    iogpu_in_use: Option<u64>,
) -> Snapshot {
    match before {
        Some(Served { snapshot, .. })
            if snapshot_bytes(&snapshot.statistics) == snapshot_bytes(&statistics) =>
        {
            if at.saturating_duration_since(snapshot.counted.at) >= STATISTICS_WINDOW {
                // Beyond XNU's 1s cache window, identical statistics show that no
                // event occurred; advance `counted.at` so journal settlement never stalls.
                Snapshot {
                    counted: Counted { at, lag: STATISTICS_WINDOW },
                    own,
                    iogpu_in_use,
                    ..snapshot
                }
            } else {
                snapshot
            }
        }
        before => {
            let lag = before.as_ref().map_or(STATISTICS_WINDOW, |before| {
                at.duration_since(before.began).min(STATISTICS_WINDOW)
            });
            let file_floor = file_floor(
                before.as_ref().map(|before| &before.snapshot),
                &statistics,
                free_target,
                background_target,
                pressure,
            );
            Snapshot {
                statistics,
                counted: Counted { at, lag },
                own,
                file_floor,
                iogpu_in_use,
            }
        }
    }
}

/// `task_vm_info` (`TASK_VM_INFO`) through revision 7, owned by
/// `seismic_native_target::process::macos::TaskVmInfo`.
pub(crate) use seismic_native_target::process::macos::TaskVmInfo as TaskVm;

/// The process's task's decompressions, widened across their wraps.
static OWN_DECOMPRESSIONS: Widened = Widened::new();

/// This process's own paging over the harm counters' events: its pages
/// decompressed (`task_vm_info.decompressions`) and swapped in
/// (`ledger_swapins`, in bytes), as pages of `page`.
///
/// # Panics
/// Where the swap-ins read negative.
fn own_paging(vm: &TaskVm, page: u64) -> u64 {
    let ledger_swapins = vm.ledger_swapins;
    let swapins = u64::try_from(ledger_swapins).unwrap_or_else(|_| {
        panic!("invariant violated: task_vm_info.ledger_swapins is {ledger_swapins}")
    });
    OWN_DECOMPRESSIONS.of(vm.decompressions as u32) + swapins / page
}

/// Swap `(avail, used)` bytes from `vm.swapusage`; `(0, 0)` where unreported.
///
/// # Panics
/// Where it reports another size than its structure's.
pub(super) fn swap_usage(sys: &impl Sys) -> (u64, u64) {
    resolve(
        &[((), &|| {
            let bytes = sys.sysctl("vm.swapusage")?;
            assert_eq!(
                bytes.len(),
                std::mem::size_of::<libc::xsw_usage>(),
                "invariant violated: sysctl vm.swapusage returned {} bytes",
                bytes.len()
            );
            // SAFETY: the structure's bytes, as the OS wrote them.
            let usage: libc::xsw_usage = unsafe { std::ptr::read_unaligned(bytes.as_ptr().cast()) };
            Some((usage.xsu_avail, usage.xsu_used))
        })],
        (),
        || (0, 0),
    )
    .0
}

/// Free swap (`vm.swapusage`'s `xsu_avail`); none where it is not reported.
#[cfg(test)]
pub(super) fn swap_free(sys: &impl Sys) -> u64 {
    swap_usage(sys).0
}

/// `kern.memorystatus_vm_pressure_level`: 1 normal, 2 warn, 4 critical;
/// none where it is not reported.
///
/// # Panics
/// Where it reads another level.
pub(super) fn pressure_level(sys: &impl Sys) -> Option<PressureLevel> {
    Some(
        match sysctl_count(sys, "kern.memorystatus_vm_pressure_level")? {
            1 => PressureLevel::Normal,
            2 => PressureLevel::Warn,
            4 => PressureLevel::Critical,
            level => panic!(
                "invariant violated: kern.memorystatus_vm_pressure_level is {level}"
            ),
        },
    )
}

/// The ceiling on host RAM the GPU may wire, where the GPU wires host RAM:
/// Apple silicon's IOGPU stack defines `iogpu.wired_limit_mb` (macOS 14+,
/// in MiB) or `debug.iogpu.wired_limit` (macOS 13, in bytes). The first of
/// them set (non-zero) is the limit; neither set is the OS's default
/// ([`WiredLimit::OsDefault`]). None where the OS defines neither: the GPU
/// wires nothing through IOGPU (an Intel Mac: `ENOENT` on macOS 15.7.9
/// x86_64), and the sample has no wired figures.
pub(super) fn wired_limit(sys: &impl Sys) -> Option<WiredLimit> {
    let megabytes = sysctl_count(sys, "iogpu.wired_limit_mb");
    let bytes = sysctl_count(sys, "debug.iogpu.wired_limit");
    if megabytes.is_none() && bytes.is_none() {
        return None;
    }
    Some(
        resolve(
            &[
                ((), &|| {
                    megabytes
                        .filter(|megabytes| *megabytes > 0)
                        .map(|megabytes| WiredLimit::Set(megabytes << 20))
                }),
                ((), &|| {
                    bytes.filter(|bytes| *bytes > 0).map(WiredLimit::Set)
                }),
            ],
            (),
            || WiredLimit::OsDefault,
        )
        .0,
    )
}

/// `bytes` times `numerator / denominator`, never more than `bytes`, so it
/// fits `bytes`'s width whatever the ratio.
fn share(bytes: u64, numerator: u64, denominator: u64) -> u64 {
    (u128::from(bytes) * u128::from(numerator) / u128::from(denominator))
        .min(u128::from(bytes)) as u64
}

/// What `stored` compressed bytes holding `logical` bytes save of each byte
/// compressed, applied to `bytes`: none while the compressor stores nothing.
pub(super) fn compressed_saving(bytes: u64, stored: u64, logical: u64) -> u64 {
    match logical {
        0 => 0,
        logical => share(bytes, logical.saturating_sub(stored), logical),
    }
}

/// What `bytes` compressed bytes occupy in a compressor storing `stored`
/// bytes for `logical` bytes, at its ratio: none while it stores nothing,
/// and never more than `bytes`.
pub(super) fn compressed_stored(bytes: u64, stored: u64, logical: u64) -> u64 {
    match logical {
        0 => 0,
        logical => share(bytes, stored, logical),
    }
}

/// Host RAM now: the levels from the live `vm.*` sysctls (the free and
/// purgeable counts, the free target, free swap, the pressure level and the
/// GPU's wired limit), and the counts no sysctl reads from
/// `host_statistics64`'s snapshot, with this process's own paging beside it
/// ([`snapshot`]). The clean cache, the cold pages and what compressing them
/// saves are all that one snapshot's (its file-backed pages above the floor
/// the OS keeps, its inactive pages, the pages the compressor occupies and
/// the pages it holds), so no page counts in two parts and the saving is the
/// compressor's as it stood when those pages were counted; free swap, where
/// the rest can go, is the live figure. macOS enforces no process
/// memory limit (`RLIMIT_AS`/`RLIMIT_DATA` bind no allocation), so the host
/// is the scope.
///
/// Every macOS reports `hw.memsize`, `vm.page_free_count` and
/// `vm.vm_page_free_target`. Where the rest is not reported: no purgeable
/// pages or free swap (`vm.page_purgeable_count`, `vm.swapusage`), no
/// pressure level, and no wired figures without the IOGPU stack
/// ([`wired_limit`]).
///
/// # Panics
/// Where `hw.memsize`, `vm.page_free_count` or `vm.vm_page_free_target` is
/// not reported.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn sample(sys: &impl Sys) -> HostSample {
    sample_with_limits(sys, &StoreMemoryLimit::default())
}

pub(crate) fn sample_with_limits(sys: &impl Sys, limit: &StoreMemoryLimit) -> HostSample {
    let at = Instant::now();
    let page = sys.page();
    let pages = |count: u64| {
        count
            .checked_mul(page)
            .unwrap_or_else(|| panic!("invariant violated: {count} pages overflow bytes"))
    };
    let total = capacity(sys).value;
    let free = sysctl_always(sys, "vm.page_free_count");
    let purgeable = resolve(
        &[((), &|| sysctl_count(sys, "vm.page_purgeable_count"))],
        (),
        || 0,
    )
    .0;
    let free_target_raw = sysctl_always(sys, "vm.vm_page_free_target");
    // Preserve at least a small OS reserve cushion on multi-GB Macs where XNU's
    // raw free_target (4000 pages = 64 MiB on 64 GiB) leaves almost no buffer
    // against background app spikes before hitting the compressor.
    let reserve_pages = (total / page / 256).min((256 << 20) / page);
    let free_target = if free_target_raw > 0 {
        free_target_raw.max(reserve_pages)
    } else {
        0
    };
    let background_target = sysctl_count(sys, "vm.vm_page_background_target").unwrap_or(0);
    let reclaim_band = pages(background_target.saturating_sub(free_target));
    let external_live = sysctl_count(sys, "vm.page_pageable_external_count");
    let wired_limit = wired_limit(sys);
    let iogpu_live = wired_limit.and_then(|_| sys.iogpu_in_use_memory());
    let (_swap_avail, swap_used) = swap_usage(sys);
    let pressure = pressure_level(sys);
    let (
        Snapshot {
            statistics,
            counted,
            own,
            file_floor,
            iogpu_in_use: snap_iogpu,
        },
        task,
    ) = snapshot(
        sys,
        at,
        page,
        free_target_raw,
        background_target,
        pressure,
        iogpu_live,
    );
    // Free and volatile purgeable pages (purged at no one's cost) less the
    // free-page target, which the pageout daemon refills by compressing,
    // swapping and evicting other pages: pages taken below it are never free
    // without displacing someone, and a fall below it is a fall all the
    // same.
    let free_beyond_target = beyond(pages(free + purgeable), pages(free_target));
    // Inactive anonymous pages (`inactive` minus non-speculative file-backed
    // pages and volatile purgeable pages, which are already counted 100% in
    // `free_beyond_target`), computed within the one snapshot so supply can
    // never exceed `total` nor double-count volatile pages.
    let external_snap = u64::from(statistics.external_page_count);
    let non_spec_external = external_snap.saturating_sub(u64::from(statistics.speculative_count));
    let purgeable_snap = u64::from(statistics.purgeable_count).max(purgeable);
    let cold = pages(
        u64::from(statistics.inactive_count)
            .saturating_sub(non_spec_external)
            .saturating_sub(purgeable_snap),
    );
    // Live file-backed pages (`vm.page_pageable_external_count` when present,
    // preventing 1s clock skew against `vm.page_free_count`), minus any
    // empirically observed compression floor (`file_floor`). Do not subtract
    // `vm.vm_page_xpmapped_min`: in XNU (`vm_pageout.c`) that sysctl is a
    // dynamic watermark proportional to `vm_page_external_count` (~28-37% of
    // all file cache, e.g. 2.92 GB after a GGUF download on a 16 GB Mac) that
    // only protects executable-mapped (`vmp_xpmapped`) pages, never clean
    // data-file cache pages.
    let external = external_live.unwrap_or(external_snap);
    let clean_cache = pages(external.saturating_sub(file_floor));
    // Prefer live `vm.compressor_bytes_used` + `vm.compressor_segment_pages_compressed`
    // paired together so compressor occupancy, compression savings, `evicted_anon`,
    // and `own_reclaimed.stored` stay in lockstep with live `vm.page_free_count`
    // without XNU's 1 s `host_statistics64` cache lag (#383).
    let (stored, logical) = match (
        sysctl_count(sys, "vm.compressor_bytes_used"),
        sysctl_count(sys, "vm.compressor_segment_pages_compressed").map(pages),
    ) {
        (Some(stored), Some(logical)) => (stored.min(logical), logical),
        _ => (
            pages(u64::from(statistics.compressor_page_count)),
            pages(statistics.total_uncompressed_pages_in_compressor),
        ),
    };
    // `free_beyond_target` and `clean_cache` come from live `vm.*` sysctls while
    // `cold` comes from the `host_statistics64` snapshot; bound `cold_reclaimable`
    // so an app exiting inside that window never causes `supply.total() > total`.
    // Never add dynamic APFS SSD swap (`vm.swapusage.xsu_avail`) into
    // `cold_reclaimable`: pushing inactive pages out to disk swap is never free
    // RAM supply (#383). Count only in-RAM compressor savings.
    let immediate = u64::try_from(free_beyond_target.max(0))
        .unwrap_or(0)
        .saturating_add(clean_cache);
    let cold_reclaimable = cold
        .min(compressed_saving(cold, stored, logical))
        .min(total.saturating_sub(immediate));
    // Physical RAM freed by XNU compressing anonymous pages into the compressor
    // and swapping compressed segments out to disk: `logical - stored` already
    // includes both in-core compression savings and swapped-out segments (whose
    // pages leave `compressor_bytes_used` / `compressor_page_count` while
    // remaining in compressed segment counts); taking `.max(swap_used)` also
    // reflects live swap-file growth immediately.
    let evicted_anon = logical.saturating_sub(stored).max(swap_used);
    let (total, supply, user_reserve, user_cap) = apply_host_user_limit(
        total,
        Supply {
            free_beyond_target,
            clean_cache,
            cold_reclaimable,
        },
        pages(free_target),
        limit,
    );
    HostSample {
        at,
        page_bytes: page,
        total,
        supply,
        reclaim_band,
        counted,
        cold: ColdPages {
            machine: cold,
            own: None,
        },
        evicted_anon,
        swap_used,
        own_reclaimed: Some(OwnReclaimed {
            bytes: task.compressed,
            stored: compressed_stored(task.compressed, stored, logical),
            exact: true,
        }),
        wired: wired_limit.map(|limit| {
            // Prefer live `vm.page_wired_count` when available; otherwise pair
            // `vm_statistics64.wire_count` with `snap_iogpu` captured at the
            // same snapshot instant so `non_gpu_wired` never skews by up to 1 s
            // when our Metal wired allocations change inside `STATISTICS_WINDOW`
            // (#383), while `wire_count` stays live from IOGPU at `at`.
            let vm_wired_live = sysctl_count(sys, "vm.page_wired_count").map(pages);
            let (wire_count, wired_at, non_gpu_wired) = match (iogpu_live, vm_wired_live) {
                (Some(bytes), Some(vm_wired)) => (bytes, at, vm_wired.saturating_sub(bytes)),
                (Some(bytes), None) => {
                    let vm_wired_snap = pages(u64::from(statistics.wire_count));
                    let iogpu_snap = snap_iogpu.unwrap_or(bytes);
                    (bytes, at, vm_wired_snap.saturating_sub(iogpu_snap))
                }
                (None, Some(vm_wired)) => (vm_wired, at, 0),
                (None, None) => (pages(u64::from(statistics.wire_count)), counted.at, 0),
            };
            let phys_gpu_cap = total
                .saturating_sub(non_gpu_wired)
                .saturating_sub(reclaim_band);
            let limit = match limit {
                WiredLimit::Set(bytes) => WiredLimit::Set(bytes.min(phys_gpu_cap)),
                WiredLimit::OsDefault if phys_gpu_cap < total.saturating_sub(total / 5) => {
                    WiredLimit::Set(phys_gpu_cap)
                }
                WiredLimit::OsDefault => WiredLimit::OsDefault,
            };
            WiredFigures {
                limit,
                wire_count,
                at: wired_at,
            }
        }),
        harm: Some(Harm {
            machine: statistics.decompressions.saturating_add(statistics.swapins),
            own,
        }),
        pressure,
        psi_stall_us: None,
        // A release of anonymous memory returns its pages in the call, and
        // a growth counts at its first touch.
        lag: Lag {
            release: Duration::ZERO,
            growth: Duration::ZERO,
        },
        user_reserve,
        user_cap,
        commit_headroom: None,
    }
}
