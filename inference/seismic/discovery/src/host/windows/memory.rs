//! Host RAM sample on Windows: `GlobalMemoryStatusEx`, PDH memory counters,
//! NUMA node free lists, job-object limits, and expandable pagefile commit
//! capacity.

use super::super::{
    apply_host_user_limit, beyond, binding, resolve, ColdPages, Counted, HostSample, Lag, Limit,
    PressureLevel, ProcessLimitKind, Scope, Supply,
};
use super::limits::job_limits;
use super::Sys;
use seismic_topology::StoreMemoryLimit;
use std::collections::{HashMap, HashSet};
use std::time::{Duration, Instant};
use windows_sys::Win32::System::Performance::{PDH_HCOUNTER, PDH_HQUERY};
use windows_sys::Win32::System::SystemInformation::MEMORYSTATUSEX;

/// The performance counters a sample reads, collected together.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Counters {
    /// `\Memory\Free & Zero Page List Bytes`.
    pub(super) free_zero: u64,
    /// `\Memory\Standby Cache Core Bytes`: protected system and core mapped
    /// pages that apps depend on to avoid hard-fault stalls.
    pub(super) standby_core: u64,
    /// `\Memory\Standby Cache {Normal Priority, Reserve} Bytes`: reclaimable
    /// standby cache.
    pub(super) standby_reclaimable: u64,
}

/// The open query of [`Counters`], opened once.
pub(super) struct Query {
    pub(super) query: PDH_HQUERY,
    /// Free & zero and the three standby lists.
    pub(super) counters: [PDH_HCOUNTER; 4],
}

// SAFETY: PDH's handles are process-wide; the query is only collected under
// its lock.
unsafe impl Send for Query {}

pub(super) const COUNTER_PATHS: [&str; 4] = [
    "\\Memory\\Free & Zero Page List Bytes",
    "\\Memory\\Standby Cache Core Bytes",
    "\\Memory\\Standby Cache Normal Priority Bytes",
    "\\Memory\\Standby Cache Reserve Bytes",
];

/// Configured Windows paging file entry parsed from
/// `HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management\PagingFiles`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PagefilePolicy {
    /// Normalized file path (e.g. `C:\pagefile.sys`), or `None` for the
    /// automatic wildcard (`?:\pagefile.sys` / `?\pagefile.sys`) entry
    /// resolved via `ExistingPageFiles`.
    pub(super) path: Option<String>,
    /// Explicit maximum size in bytes (`max_mb * 1 MiB`), or `None` for
    /// system-managed sizing (`0 0` or automatic wildcard).
    pub(super) max_bytes: Option<u64>,
}

/// Live on-disk state of one active Windows paging file and its hosting volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PagefileVolumeState {
    pub(super) current_bytes: u64,
    pub(super) volume_free_bytes: u64,
    pub(super) volume_total_bytes: u64,
}

/// Host safety reserve on Windows: preserves free physical and system commit
/// headroom above zero so kernel and desktop allocations never hit hard-fault
/// stalls or commit-limit OOM before `LowMemoryResourceNotification` triggers.
pub(super) fn windows_floor(total: u64) -> u64 {
    if total == 0 {
        return 0;
    }
    (total / 128).clamp(64 << 20, 512 << 20).min(total / 8)
}

/// Free disk space kept untouched on a pagefile's hosting volume when sizing
/// Windows' auto-expandable commit headroom (`5%` of the volume, clamped to
/// `[1 GiB, 4 GiB]`, bounded by `volume_total / 4`).
pub(super) fn pagefile_disk_reserve(volume_total_bytes: u64) -> u64 {
    if volume_total_bytes == 0 {
        return 0;
    }
    (volume_total_bytes / 20)
        .clamp(1 << 30, 4 << 30)
        .min(volume_total_bytes / 4)
}

/// Strip NT object-manager (`\??\`) or extended Win32 (`\\?\`) path prefixes.
fn strip_nt_prefix(path: &str) -> &str {
    path.trim()
        .strip_prefix(r"\??\")
        .or_else(|| path.trim().strip_prefix(r"\\?\"))
        .unwrap_or_else(|| path.trim())
}

/// Extract `<drive>:\` volume root from a normalized Windows path (e.g.
/// `C:\pagefile.sys` -> `Some("C:\\")`).
pub(super) fn volume_root(path: &str) -> Option<String> {
    let bytes = path.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        Some(format!("{}:\\", char::from(bytes[0]).to_ascii_uppercase()))
    } else {
        None
    }
}

/// Parse one `REG_MULTI_SZ` string from Windows `PagingFiles`
/// (`<path> [<min_mb> <max_mb>]`, or automatic wildcard `?:\pagefile.sys` / `?\pagefile.sys`).
pub(super) fn parse_pagefile_policy(entry: &str) -> Option<PagefilePolicy> {
    let trimmed = entry.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Parse trailing `<min_mb> <max_mb>` from the right so paths containing
    // spaces stay intact.
    let (raw_path, max_bytes) = (|| -> Option<(&str, Option<u64>)> {
        let idx_max = trimmed.rfind(char::is_whitespace)?;
        let max_mb = trimmed[idx_max..].trim().parse::<u64>().ok()?;
        let before_max = trimmed[..idx_max].trim_end();
        let idx_min = before_max.rfind(char::is_whitespace)?;
        let _min_mb = before_max[idx_min..].trim().parse::<u64>().ok()?;
        let path_part = before_max[..idx_min].trim_end();
        if path_part.is_empty() {
            return None;
        }
        let max_bytes = (max_mb > 0).then(|| max_mb.saturating_mul(1 << 20));
        Some((path_part, max_bytes))
    })()
    .unwrap_or((trimmed, None));

    let normalized = strip_nt_prefix(raw_path);
    if normalized.is_empty() {
        return None;
    }
    if normalized.starts_with(r"?:\")
        || normalized.starts_with("?:/")
        || normalized.starts_with(r"?\")
        || normalized.starts_with("?/")
    {
        Some(PagefilePolicy {
            path: None,
            max_bytes: None,
        })
    } else {
        Some(PagefilePolicy {
            path: Some(normalized.to_owned()),
            max_bytes,
        })
    }
}

/// Compute total additional commit bytes Windows' active pagefiles can
/// automatically expand by beyond their current on-disk sizes.
///
/// Windows' documented system-managed pagefile maximum is
/// `min(max(3 * RAM, 4 GiB), volume_total / 8)` (capped by free disk space
/// beyond [`pagefile_disk_reserve`]); custom `<min_mb> <max_mb>` pagefiles
/// expand up to `max_mb * 1 MiB` (so fixed `min == max` pagefiles at their
/// configured size contribute `0`). Empty `paging_files` ("No paging file")
/// contributes `0`.
///
/// Because `ullAvailPageFile = (usable_phys + sum(current_i)) - CommitTotal`,
/// adding `sum(max_i - current_i)` yields `MaxCommitLimit - CommitTotal` with
/// zero double-counting and remains continuous across lazy pagefile growth.
pub(super) fn compute_pagefile_expansion_room(
    total_phys: u64,
    paging_files: &[String],
    existing_pagefiles: &[String],
    mut query_state: impl FnMut(&str, &str) -> Option<PagefileVolumeState>,
) -> u64 {
    if paging_files.is_empty() {
        return 0;
    }
    let mut resolved: Vec<(String, Option<u64>)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for entry in paging_files {
        let Some(policy) = parse_pagefile_policy(entry) else {
            continue;
        };
        match policy.path {
            None => {
                for existing in existing_pagefiles {
                    let norm = strip_nt_prefix(existing);
                    if !norm.is_empty() && seen.insert(norm.to_ascii_lowercase()) {
                        resolved.push((norm.to_owned(), None));
                    }
                }
            }
            Some(path) => {
                if seen.insert(path.to_ascii_lowercase()) {
                    resolved.push((path, policy.max_bytes));
                }
            }
        }
    }

    let mut volume_remaining: HashMap<String, u64> = HashMap::new();
    let mut total_room = 0u64;
    let system_ram_cap = total_phys.saturating_mul(3).max(4 << 30);
    for (path, custom_max) in resolved {
        let Some(root) = volume_root(&path) else {
            continue;
        };
        let Some(state) = query_state(&path, &root) else {
            continue;
        };
        let vol_key = root.to_ascii_lowercase();
        let vol_rem = volume_remaining.entry(vol_key).or_insert_with(|| {
            state
                .volume_free_bytes
                .saturating_sub(pagefile_disk_reserve(state.volume_total_bytes))
        });
        let max_bytes = match custom_max {
            Some(max) => max,
            None => system_ram_cap.min(state.volume_total_bytes / 8),
        };
        let file_room = max_bytes.saturating_sub(state.current_bytes).min(*vol_rem);
        *vol_rem = vol_rem.saturating_sub(file_room);
        total_room = total_room.saturating_add(file_room);
    }
    total_room
}

/// Read `HKLM\SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management`
/// and active pagefile sizes/volumes to compute Windows' live auto-expandable
/// pagefile commit room. Fails safe to `0` on any OS refusal or error.
pub(super) fn live_pagefile_expansion_room(total_phys: u64) -> u64 {
    use windows_sys::Win32::Foundation::{ERROR_MORE_DATA, ERROR_SUCCESS, INVALID_HANDLE_VALUE};
    use windows_sys::Win32::Storage::FileSystem::{
        FindClose, FindFirstFileW, GetDiskFreeSpaceExW, WIN32_FIND_DATAW,
    };
    use windows_sys::Win32::System::Registry::{
        RegCloseKey, RegOpenKeyExW, RegQueryValueExW, HKEY, HKEY_LOCAL_MACHINE, KEY_READ,
        REG_MULTI_SZ, REG_SZ,
    };

    struct RegKeyGuard(HKEY);
    impl Drop for RegKeyGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                // SAFETY: `self.0` was opened by `RegOpenKeyExW`.
                unsafe { RegCloseKey(self.0) };
            }
        }
    }

    fn to_wide(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn read_multi_sz(key: HKEY, value_name: &str) -> Option<Vec<String>> {
        let wide_name = to_wide(value_name);
        let mut reg_type = 0u32;
        let mut byte_len = 0u32;
        // SAFETY: querying required byte length with null data pointer.
        let status = unsafe {
            RegQueryValueExW(
                key,
                wide_name.as_ptr(),
                std::ptr::null(),
                &mut reg_type,
                std::ptr::null_mut(),
                &mut byte_len,
            )
        };
        if status != ERROR_SUCCESS || (reg_type != REG_MULTI_SZ && reg_type != REG_SZ) {
            return None;
        }
        if byte_len == 0 {
            return Some(Vec::new());
        }
        let mut words = Vec::new();
        for _ in 0..4 {
            words.resize((byte_len as usize).div_ceil(2), 0u16);
            let mut actual_bytes = (words.len().saturating_mul(2)).min(u32::MAX as usize) as u32;
            // SAFETY: `words` holds at least `actual_bytes` writable bytes.
            let status = unsafe {
                RegQueryValueExW(
                    key,
                    wide_name.as_ptr(),
                    std::ptr::null(),
                    &mut reg_type,
                    words.as_mut_ptr().cast::<u8>(),
                    &mut actual_bytes,
                )
            };
            if status == ERROR_MORE_DATA {
                byte_len = actual_bytes;
                continue;
            }
            if status != ERROR_SUCCESS || (reg_type != REG_MULTI_SZ && reg_type != REG_SZ) {
                return None;
            }
            words.truncate((actual_bytes as usize) / 2);
            let mut entries = Vec::new();
            for segment in words.split(|&w| w == 0) {
                if segment.is_empty() {
                    break;
                }
                entries.push(String::from_utf16_lossy(segment));
            }
            return Some(entries);
        }
        None
    }

    fn query_live_state(path: &str, root: &str) -> Option<PagefileVolumeState> {
        let wide_path = to_wide(path);
        // SAFETY: zeroed POD struct filled by `FindFirstFileW`.
        let mut find_data: WIN32_FIND_DATAW = unsafe { std::mem::zeroed() };
        let handle = unsafe { FindFirstFileW(wide_path.as_ptr(), &mut find_data) };
        if handle == INVALID_HANDLE_VALUE || handle.is_null() {
            return None;
        }
        // SAFETY: `handle` is valid and non-null.
        unsafe { FindClose(handle) };
        let current_bytes =
            (u64::from(find_data.nFileSizeHigh) << 32) | u64::from(find_data.nFileSizeLow);

        let wide_root = to_wide(root);
        let mut free_avail = 0u64;
        let mut total_bytes = 0u64;
        let mut total_free = 0u64;
        // SAFETY: valid NUL-terminated path and writable output pointers.
        let ok = unsafe {
            GetDiskFreeSpaceExW(
                wide_root.as_ptr(),
                &mut free_avail,
                &mut total_bytes,
                &mut total_free,
            )
        };
        if ok == 0 {
            return None;
        }
        Some(PagefileVolumeState {
            current_bytes,
            volume_free_bytes: free_avail,
            volume_total_bytes: total_bytes,
        })
    }

    let subkey = to_wide(r"SYSTEM\CurrentControlSet\Control\Session Manager\Memory Management");
    let mut raw_key: HKEY = std::ptr::null_mut();
    // SAFETY: read-only open of HKLM Memory Management key.
    let status = unsafe {
        RegOpenKeyExW(
            HKEY_LOCAL_MACHINE,
            subkey.as_ptr(),
            0,
            KEY_READ,
            &mut raw_key,
        )
    };
    if status != ERROR_SUCCESS || raw_key.is_null() {
        return 0;
    }
    let guard = RegKeyGuard(raw_key);
    let Some(paging_files) = read_multi_sz(guard.0, "PagingFiles") else {
        return 0;
    };
    let existing_pagefiles = read_multi_sz(guard.0, "ExistingPageFiles").unwrap_or_default();
    compute_pagefile_expansion_room(
        total_phys,
        &paging_files,
        &existing_pagefiles,
        query_live_state,
    )
}

/// Single-owner Windows effective virtual commit capacity `(effective_avail, reserve)`:
/// - Inside a Windows Job Object with a commit limit (`WindowsJobCommit`),
///   pagefile expansion cannot raise the job ceiling, so `effective_avail` is
///   `min(ullAvailPageFile, job_commit_left)` and `reserve = 0`.
/// - Outside a job commit limit, adds `sys.pagefile_expansion_room(ullTotalPhys)`
///   to `ullAvailPageFile` and preserves `reserve = floor`.
fn effective_commit(
    sys: &impl Sys,
    status: &MEMORYSTATUSEX,
    floor: u64,
    limits: &[Limit],
) -> (u64, u64) {
    let job_commit_left = limits
        .iter()
        .filter(|limit| matches!(limit.kind, ProcessLimitKind::WindowsJobCommit))
        .map(|limit| limit.limit_bytes.saturating_sub(limit.used_bytes))
        .min();
    if let Some(job_left) = job_commit_left {
        return (status.ullAvailPageFile.min(job_left), 0);
    }
    let expansion = sys.pagefile_expansion_room(status.ullTotalPhys);
    (status.ullAvailPageFile.saturating_add(expansion), floor)
}

/// Remaining Windows virtual commit headroom above the safety floor (or above
/// zero inside an isolated job-object commit limit). Used by WDDM discrete
/// VRAM bank growth (`device_bank_guard`) because WDDM backs `cuMemAlloc` 1:1
/// in Windows virtual commit without consuming physical RAM.
pub(crate) fn commit_headroom(sys: &impl Sys) -> Option<u64> {
    let status = sys.memory_status();
    let limits = job_limits(sys, &status);
    let floor = windows_floor(status.ullTotalPhys);
    let (effective_avail, reserve) = effective_commit(sys, &status, floor, &limits);
    Some(effective_avail.saturating_sub(reserve))
}

/// Host RAM now: the free and zero lists and the reclaimable standby lists
/// ([`lists`]), keeping Windows' safety floor ([`windows_floor`]) and
/// `Standby Cache Core` protected, bounded by the effective commit this
/// process has left (`GlobalMemoryStatusEx` plus active growable pagefile
/// expansion room outside job-commit limits) and by its own job's limits
/// ([`job_limits`]); pressure from `LowMemoryResourceNotification` and tight
/// effective commit/physical headroom. Windows reports no `harm`: no
/// unprivileged counter separates reclaimed-page refaults from cold file, DLL,
/// or memory-mapped reads.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn sample(sys: &impl Sys) -> HostSample {
    sample_with_limits(sys, &StoreMemoryLimit::default())
}

pub(crate) fn sample_with_limits(sys: &impl Sys, limit: &StoreMemoryLimit) -> HostSample {
    let at = Instant::now();
    let status = sys.memory_status();
    let counters = sys.counters();
    let (free_zero, standby) = lists(sys, counters.as_ref(), status.ullAvailPhys);
    let limits = job_limits(sys, &status);
    let floor = windows_floor(status.ullTotalPhys);
    let (effective_avail_commit, commit_reserve) =
        effective_commit(sys, &status, floor, &limits);
    let low_memory = sys.low_memory();
    let pressure = if floor > 0
        && (effective_avail_commit <= floor / 2 || (low_memory && status.ullAvailPhys <= floor))
    {
        PressureLevel::Critical
    } else if low_memory || (floor > 0 && effective_avail_commit <= floor) {
        PressureLevel::Warn
    } else {
        PressureLevel::Normal
    };
    let counted_at = Instant::now();
    // Physical supply reserves `floor` once across `free_zero + standby`;
    // effective commit reserves `commit_reserve` once across
    // `effective_avail_commit`. Compare net balances so `floor` is never
    // double-subtracted when `free_zero < floor` (Windows' normal Standby-heavy
    // state).
    let phys_free_beyond = beyond(free_zero, floor);
    let phys_balance = i128::from(free_zero) + i128::from(standby) - i128::from(floor);
    let commit_balance = i128::from(effective_avail_commit) - i128::from(commit_reserve);
    let (free_beyond_target, clean_cache) = if commit_balance >= phys_balance {
        (phys_free_beyond, standby)
    } else if commit_balance <= 0 {
        let clamped = commit_balance.clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        (clamped, 0)
    } else {
        let cap = u64::try_from(commit_balance).unwrap_or(u64::MAX);
        if phys_free_beyond > 0 {
            let free_pos = (phys_free_beyond as u64).min(cap);
            let cache = standby.min(cap - free_pos);
            (free_pos as i64, cache)
        } else {
            // `free_zero < floor` is covered by `standby` (`commit_balance <
            // phys_balance <= standby`), so `cap` is strictly within `standby`
            // and equals `Supply::balance()`, `immediate_supply()`, and
            // `Boundary::free`.
            (0, cap)
        }
    };
    let host = Scope {
        total: status.ullTotalPhys,
        supply: Supply {
            free_beyond_target,
            clean_cache,
            cold_reclaimable: 0,
        },
    };
    // A job's commit and working set count a growth in the call, whichever
    // scope binds.
    let bound = binding(host, &limits);
    let applied_floor = match bound.supplier {
        None => floor,
        Some(index) => limits[index].floor_bytes,
    };
    let (effective_total, effective_supply, user_reserve, user_cap) =
        apply_host_user_limit(bound.scope.total, bound.scope.supply, applied_floor, limit);
    HostSample {
        at,
        page_bytes: sys.page(),
        total: effective_total,
        supply: effective_supply,
        // `windows_floor` is already subtracted from `free_beyond_target`.
        reclaim_band: 0,
        counted: Counted {
            at: counted_at,
            lag: counted_at.duration_since(at),
        },
        // The working-set manager trims cold pages to the standby list,
        // which `clean_cache` counts.
        cold: ColdPages {
            machine: 0,
            own: None,
        },
        evicted_anon: 0,
        swap_used: 0,
        // Windows has no per-process counter that separates trimmed host RAM
        // pages from WDDM's system-memory backing commit for `cuMemAlloc` VRAM
        // or unfaulted private commit (`PagefileUsage - PrivateWorkingSetSize`
        // counts both as trimmed host RAM and collapses `in_use`).
        own_reclaimed: None,
        wired: None,
        harm: None,
        pressure: Some(pressure),
        psi_stall_us: None,
        // A free decommits in the call, and a growth commits in it.
        lag: Lag {
            release: Duration::ZERO,
            growth: Duration::ZERO,
        },
        applied_floor,
        user_reserve,
        user_cap,
        commit_headroom: Some(
            effective_avail_commit
                .saturating_sub(commit_reserve)
                .saturating_sub(user_reserve),
        ),
    }
}

/// The free and zero lists and the standby lists, in bytes: the
/// performance counters' (`counters`); where they are unanswered, the free
/// and zero lists the sum of every memory node's available bytes
/// (`GetNumaAvailableMemoryNodeEx`, which on a machine of more than one
/// node counts exactly those lists), within `available` (`ullAvailPhys`,
/// the free, zero and standby lists together), and the standby lists the
/// rest of `available`. On a machine of one node, whose available bytes
/// include its standby lists, all of `available` then reads as free.
fn lists(sys: &impl Sys, counters: Option<&Counters>, available: u64) -> (u64, u64) {
    resolve(
        &[
            ((), &|| {
                counters.map(|c| {
                    let _ = c.standby_core;
                    (c.free_zero, c.standby_reclaimable)
                })
            }),
            ((), &|| {
                let mut answered = false;
                let mut sum = 0u64;
                for node in 0..=sys.highest_node() {
                    if let Some(bytes) = sys.numa_available(node) {
                        answered = true;
                        sum = sum.saturating_add(bytes);
                    }
                }
                answered.then(|| {
                    let free_zero = sum.min(available);
                    (free_zero, available - free_zero)
                })
            }),
        ],
        (),
        || (0, available),
    )
    .0
}
