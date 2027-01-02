//! Single-owner reserve and headroom calculator shared across static catalog
//! assessment (`MemoryBudget::stable`), device-free load preview
//! (`MemoryBudget::live_status`), opened-device settlement
//! (`MemoryBudget::live_ledger`), and runtime ledger admission / growth guards
//! (`Estimate` & `Reading`).
//!
//! Every store kind's reserve policy lives here once:
//! - [`StoreReserveKind::Host`]: plain host RAM (`pinned_os_reserve` +
//!   `reclaim_band` + `unit` pinned reserve for unswappable pinned host
//!   allocations, while keeping pageable `resident_budget` untouched).
//! - [`StoreReserveKind::WiredUnified`]: macOS Metal (`HostGrant::Wired`) wired
//!   execution reserve, pinned immediate-supply ceiling, and `Warn | Critical`
//!   optional elastic growth veto.
//! - [`StoreReserveKind::UnwiredUnified`]: Linux/Windows CUDA/Vulkan UMA
//!   (`HostLimit` / `HostBudget`) compaction/driver `cache_reserve`, immediate
//!   non-swapping supply ceiling, and `Critical` optional elastic growth veto.
//! - [`StoreReserveKind::Discrete`]: discrete GPU VRAM elastic-bank reserve
//!   policy (`Fixed`, `WddmLocal`).

use crate::platform::FitMode;
use seismic::{
    BackendName, Contract, DeviceTopology, Executor, GrantKind, HostSample, PressureLevel, Status,
    StoreKind,
};

/// Derived immediate-supply scarcity threshold in bytes:
///
/// `reclaim_band + unit + others_step`
///
/// - `reclaim_band`: the OS's own active reclaim band above the floor already
///   subtracted from `Supply::free_beyond_target` (Linux `/proc/zoneinfo`
///   `Σ(high - low)`, macOS `vm.vm_page_background_target - free_target`,
///   Windows `0` since `windows_floor` is already subtracted). Never
///   double-counts the floor already removed from `free_beyond_target`.
/// - `unit`: the smallest block we can give back to the OS (one pool granule /
///   expert slot).
/// - `others_step`: the competing-process allocation step measured by the
///   ledger (`guarantee`: others' attributed rise between judged readings).
///
/// When immediate non-swapping supply (`free_beyond_target + clean_cache`) is
/// at or below this threshold, either one more block of ours or one more step
/// of competing processes pushes the OS into its active reclaim band.
pub(crate) fn scarcity_threshold(reclaim_band: u64, unit: u64, others_step: u64) -> u64 {
    reclaim_band.saturating_add(unit).saturating_add(others_step)
}

/// Operating headroom withheld when a streamable MoE falls back from an
/// elastic `WholeForm::Bank` (which has tens of GBs of shrinkable expert-bank
/// cache) to inelastic `WholeForm::Resident` (`dev_bank_cache = 0`, zero
/// shrink capacity).
///
/// Without this cushion, a streamable MoE that misses `WholeForm::Bank` by a
/// few hundred MiB can lock into `WholeForm::Resident` with <1% free margin
/// and immediately hit `FloorShort` on Request 1 at the first OS RAM jitter
/// or `dev_guarantee` rise, instead of choosing elastic `PlanForm::Streamed`
/// (which holds ~95%+ of experts with full `FloorShort` immunity).
///
/// Scales continuously and monotonically with store `capacity` (`capacity / 24`,
/// clamped to `[512 MiB, 2 GiB]` on real `>= 4 GiB` stores), floored at
/// `2 * reclaim_band` so OS active reclaim jitter never crosses into committed
/// memory, and bounded by `capacity / 16` so headroom never consumes an
/// excessive fraction of smaller stores.
pub(crate) fn streamable_resident_cushion(capacity: u64, reclaim_band: u64) -> u64 {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    let scaled = if capacity >= 4 * GIB {
        (capacity / 24).clamp(512 * MIB, 2 * GIB)
    } else {
        0
    };
    scaled.max(reclaim_band.saturating_mul(2)).min(capacity / 16)
}

/// Bounded elastic-bank VRAM headroom kept free on non-WDDM discrete CUDA and
/// Vulkan devices (`DiscreteCacheReservePolicy::Fixed`).
///
/// Derived purely from physical device `capacity` rather than live free VRAM so
/// competing processes present at device-open time can never pollute
/// `cache_reserve` and be double-subtracted alongside `others` (Issue #431),
/// nor freeze stale headroom across external process exits or under-measure
/// deferred contexts. On Linux discrete Vulkan, `VK_EXT_memory_budget` already
/// deducts `others` (`budget = capacity - others`) and per-epoch TTM
/// VRAM→GTT eviction detection guards runtime spills, so a bounded 256–512 MiB
/// cushion avoids withholding ~3 GiB of usable VRAM (#1006).
///
/// Formula: `(capacity / 32).clamp(256 MiB, 512 MiB).min(capacity / 4)`
/// (256 MiB @ 8 GiB, 384 MiB @ 12 GiB, 512 MiB @ 16–32 GiB). Leaves room for
/// external contexts / driver allocations and triggers Magnitude's live shrink
/// path instead of failing immediately with out-of-memory (F-050).
///
/// Applied strictly to elastic bank cache sizing (`import_room`, `hold_room`,
/// `target`), never to `budget()` / `room()` / resident model admission.
pub(crate) fn discrete_fixed_elastic_headroom(capacity: u64) -> u64 {
    const MIB: u64 = 1 << 20;
    (capacity / 32).clamp(256 * MIB, 512 * MIB).min(capacity / 4)
}

/// Elastic VRAM cache reserve for Windows WDDM discrete devices
/// (`DiscreteCacheReservePolicy::WddmLocal`).
///
/// Windows DXGI `Budget` (`IDXGIAdapter3::QueryVideoMemoryInfo`) already
/// excludes other processes' allocations (`others`), so subtracting Linux TTM's
/// `external_used`-amplified 3 GiB spill ramp double-counts WDDM's ~2.1 GB
/// desktop haircut and caps a 16 GB desktop GPU at ~10.94 GiB. Keeping a
/// bounded VidMm residency/page-table/module-code margin of
/// `(1024 MiB).min(process_budget / 4)` below `process_budget` is continuous
/// and strictly monotone in `process_budget`, keeps 1 GiB of local VidMm
/// headroom on 6–32 GiB WDDM GPUs (preventing WDDM VidMm from paging out CUDA
/// module code/lookup tables during streamed-MoE `StateStore` growth on 8 GiB
/// cards), and scales down proportionally on <=4 GiB adapters.
pub(crate) fn wddm_local_cache_reserve(process_budget: u64) -> u64 {
    const MIB: u64 = 1 << 20;
    (1024 * MIB).min(process_budget / 4)
}

/// Bounded VidMm residency/context/driver margin kept below live `DXGI.Budget`
/// for dense (non-banked) resident admission and dense WDDM over-ceiling relief
/// on Windows WDDM discrete devices (`DiscreteCacheReservePolicy::WddmLocal`).
///
/// Unlike an elastic MoE bank ([`wddm_local_cache_reserve`], which aggressively
/// fills VRAM with speculative expert slots up to its ceiling while streaming
/// experts and growing `StateStore` concurrently), a dense resident model only
/// needs headroom for untracked CUDA/Vulkan primary-context, module-code,
/// page-table, and transient DWM spikes (~250–500 MiB). Scaling proportionally
/// as `(process_budget / 16).clamp(384 MiB, 512 MiB).min(process_budget / 4)`
/// is continuous, strictly monotone, always `<= wddm_local_cache_reserve`,
/// preserves ~5.08 GB usable live VRAM on a 6 GiB WDDM laptop (~5.48 GB DXGI
/// budget) instead of slashing 20% down to 4.4 GB (#1054), and holds 512 MiB
/// below `DXGI.Budget` on 12–32 GiB desktop GPUs to prevent Shared GPU Memory
/// spills.
pub(crate) fn wddm_local_resident_reserve(process_budget: u64) -> u64 {
    const MIB: u64 = 1 << 20;
    (process_budget / 16).clamp(384 * MIB, 512 * MIB).min(process_budget / 4)
}

/// Single-owner elastic VRAM cache reserve policy for discrete device stores
/// (`DeviceGrant::Own`, `Reading`, `Estimate::bank_budget`, and
/// `MemoryBudget::for_elastic_bank`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DiscreteCacheReservePolicy {
    /// Non-WDDM discrete CUDA and Vulkan (Linux / Windows TCC) and discrete
    /// Metal: subtract only the bounded fixed elastic reserve.
    #[default]
    Fixed,
    /// Windows WDDM discrete CUDA and Vulkan: reserve
    /// [`wddm_local_cache_reserve`] below `process_budget` without
    /// double-counting `others`.
    WddmLocal,
}

impl DiscreteCacheReservePolicy {
    /// Derive the discrete elastic-cache reserve policy once from `executor`.
    pub fn for_discrete_executor(executor: &Executor) -> Self {
        match executor.backend() {
            BackendName::Cuda | BackendName::Vulkan if executor.is_wddm() => Self::WddmLocal,
            _ => Self::Fixed,
        }
    }

    /// Single-owner fixed elastic headroom reserve for discrete `Fixed`
    /// executors (non-WDDM discrete CUDA and Vulkan). Returns `0` for
    /// `WddmLocal` and non-CUDA/Vulkan `Fixed` backends.
    ///
    /// Never subtracts `reserve_bytes` from the elastic headroom:
    /// `Reading::device_with_limits` and `Fit::placement` already shift `total`
    /// and `free_beyond_target` by `reserve_bytes`, so `budget()` already
    /// excludes `reserve_bytes`. Keeps the full capacity-derived elastic
    /// cushion (`discrete_fixed_elastic_headroom(physical_vram)`), bounded only
    /// by a quarter of usable VRAM after `reserve_bytes` (matching
    /// `--vram-max`'s `fixed_reserve.min(cap / 4)` bound), so first-prefill
    /// module/stack/driver spikes stay absorbed below `budget()` instead
    /// of tripping `FloorShort` (#982, #1006).
    pub fn fixed_elastic_reserve(
        self,
        executor: &Executor,
        physical_vram: u64,
        reserve_bytes: u64,
    ) -> u64 {
        match (self, executor.backend()) {
            (Self::Fixed, BackendName::Cuda | BackendName::Vulkan) => {
                let usable = physical_vram.saturating_sub(reserve_bytes);
                discrete_fixed_elastic_headroom(physical_vram).min(usable / 4)
            }
            _ => 0,
        }
    }

    /// Single-owner elastic VRAM cache reserve attached to a live discrete
    /// device grant (`DeviceGrant::Own`) for `(executor, capacity,
    /// reserve_bytes)`.
    pub fn own_cache_reserve(
        self,
        executor: &Executor,
        capacity: u64,
        reserve_bytes: u64,
    ) -> u64 {
        match self {
            Self::WddmLocal => wddm_local_cache_reserve(capacity),
            Self::Fixed => self.fixed_elastic_reserve(executor, capacity, reserve_bytes),
        }
    }

    /// Largest safe elastic-bank VRAM occupancy under this policy given this
    /// process's `process_budget` and any `fixed_reserve`.
    pub fn safe_occupancy(self, process_budget: u64, fixed_reserve: u64) -> u64 {
        match self {
            Self::Fixed => process_budget.saturating_sub(fixed_reserve),
            Self::WddmLocal => process_budget.saturating_sub(wddm_local_cache_reserve(process_budget)),
        }
    }

    /// Largest safe live resident VRAM occupancy under this policy given this
    /// process's `process_budget`:
    /// - `WddmLocal`: reserves [`wddm_local_resident_reserve`] (`384–512 MiB`)
    ///   below live `DXGI.Budget` for untracked driver/context/VidMm headroom.
    /// - `Fixed`: uses full `process_budget`.
    pub fn safe_resident_occupancy(self, process_budget: u64) -> u64 {
        match self {
            Self::Fixed => process_budget,
            Self::WddmLocal => {
                process_budget.saturating_sub(wddm_local_resident_reserve(process_budget))
            }
        }
    }
}

/// Parse Linux `/proc/zoneinfo` `high` watermarks plus `/proc/sys/vm/min_free_kbytes`
/// (or summed zone `min` watermarks when `min_free_kbytes` is absent) into the
/// kernel compaction/reclaim reserve in bytes.
///
/// High-order GPU/DMA page allocations (`cuMemAlloc`, Vulkan `DEVICE_LOCAL`) on
/// Linux UMA trigger direct reclaim and compaction stalls when free RAM drops
/// below the kernel's `high` watermark + `min_free_kbytes` floor.
pub(crate) fn parse_linux_uma_reserve(
    zoneinfo: &str,
    min_free_kbytes: Option<u64>,
    page_bytes: u64,
) -> Option<u64> {
    if page_bytes == 0 {
        return None;
    }
    let mut total_high_pages = 0u64;
    let mut total_min_pages = 0u64;
    let mut in_zone = false;
    for line in zoneinfo.lines() {
        if line.starts_with("Node ") {
            in_zone = true;
            continue;
        }
        if !in_zone {
            continue;
        }
        let mut fields = line.split_whitespace();
        match fields.next() {
            Some("high") => {
                if let Some(val) = fields.next().and_then(|v| v.parse::<u64>().ok()) {
                    total_high_pages = total_high_pages.saturating_add(val);
                }
            }
            Some("min") => {
                if let Some(val) = fields.next().and_then(|v| v.parse::<u64>().ok()) {
                    total_min_pages = total_min_pages.saturating_add(val);
                }
            }
            _ => {}
        }
    }
    if total_high_pages == 0 {
        return None;
    }
    let high_bytes = total_high_pages.saturating_mul(page_bytes);
    let min_bytes = match min_free_kbytes {
        Some(kib) => kib.saturating_mul(1024),
        None => total_min_pages.saturating_mul(page_bytes),
    };
    Some(high_bytes.saturating_add(min_bytes))
}

/// Windows WDDM / DWM / UMA driver headroom kept free below elastic bank
/// growth on Windows unwired unified GPU hosts (e.g. AMD Radeon 780M/890M,
/// Strix Halo, Intel Arc iGPU), where `HostSample::reclaim_band == 0` and
/// `GlobalMemoryStatusEx` does not expose a Linux `/proc/zoneinfo` watermark.
///
/// Scales at `total / 32` clamped to `[512 MiB, 2 GiB]` (capped at `total / 4`
/// for small synthetic test stores), keeping `cache_reserve > 0` so Windows
/// UMA participates in `Estimate::is_unwired_unified_host()`.
pub(crate) fn windows_uma_bank_reserve(total: u64) -> u64 {
    const MIN: u64 = 512 << 20;
    const MAX: u64 = 2 << 30;
    (total / 32).clamp(MIN, MAX).min(total / 4)
}

/// Fallback driver/compaction reserve on non-Windows unwired UMA hosts when
/// `/proc/zoneinfo` is unavailable (e.g. restricted container or cross-OS test)
/// or `reclaim_band == 0`, so unwired UMA never drops to a zero compaction
/// cushion (#492).
///
/// Formula: `(total / 64).clamp(256 MiB, 2 GiB).min(total / 4)`
/// (256 MiB @ 8–16 GiB, 512 MiB @ 32 GiB, 1 GiB @ 64 GiB, 2 GiB @ 128 GiB).
#[cfg_attr(target_os = "windows", allow(dead_code))]
pub(crate) fn unwired_uma_fallback_reserve(total: u64) -> u64 {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    (total / 64).clamp(256 * MIB, 2 * GIB).min(total / 4)
}

/// Baseline OS working-set headroom preserved in OS-managed host RAM (`os_ram`)
/// for unreclaimable GPU/pinned host allocations:
/// - static sizing of unwired unified GPUs (`UnwiredUnified` / `MemoryBudget::stable`);
/// - static & live pinned host-tier budgets (`StoreReserveKind::Host`, e.g.
///   Linux discrete CUDA `cuMemHostRegister_v2` / `cuMemHostAlloc` pinned pages)
///   via [`remaining_pinned_os_reserve`], avoiding double-reservation with
///   `HostSample::os_reserve_applied()` (`applied_floor + user_reserve`) and
///   leaving pageable CPU `resident_budget` untouched (#822).
///
/// Unlike macOS Metal (`recommendedMaxWorkingSetSize`, ~66–75% of RAM),
/// Linux/Windows unwired UMA drivers and bare-metal discrete CUDA host pinning
/// expose up to 100% of `MemTotal`. On APUs with an OS-unmanaged BIOS
/// carve-out (`dedicated`), the OS resides solely in `os_ram`, so only the
/// host-backed portion of the placement is bounded by
/// `os_ram - host_os_working_set_reserve(os_ram)` while `dedicated` remains usable.
///
/// Formula: `(os_ram / 8).clamp(2 GiB, 8 GiB).min(os_ram / 4)`
/// (2 GiB @ 8–16 GiB, 4 GiB @ 32 GiB, 8 GiB @ 64–128 GiB; continuous and
/// strictly monotone in `os_ram`).
pub(crate) fn host_os_working_set_reserve(os_ram: u64) -> u64 {
    const GIB: u64 = 1 << 30;
    (os_ram / 8).clamp(2 * GIB, 8 * GIB).min(os_ram / 4)
}

/// Remaining OS working-set headroom to preserve in immediate supply for
/// unreclaimable pinned host allocations (`StoreReserveKind::Host`) after
/// crediting any OS/cgroup floor and explicit user `--ram-reserve` already
/// deducted from `sample.supply.free_beyond_target`:
///
/// `host_os_working_set_reserve(sample.raw_total()).saturating_sub(sample.os_reserve_applied())`
///
/// Returns `0` on Windows WDDM (`sample.commit_headroom.is_some()`), where
/// shared GPU host-tier allocations are backed by Windows virtual commit /
/// pagefile and already guarded by `wddm_non_local_reserve` + `windows_floor`
/// rather than unswappable Linux/macOS OS-pinned pages (#822, #954).
///
/// Guarantees zero double-reservation when `oom_floor` or `--ram-reserve`
/// already withholds part or all of the OS working set (#822).
pub(crate) fn remaining_pinned_os_reserve(sample: &HostSample) -> u64 {
    if sample.commit_headroom.is_some() {
        return 0;
    }
    host_os_working_set_reserve(sample.raw_total()).saturating_sub(sample.os_reserve_applied())
}

/// Safe elastic-bank ceiling below an explicit `user_cap` (`--vram-max` /
/// per-GPU limit, already adjusted to `effective_user_cap = raw_cap - own_untracked`)
/// on [`StoreReserveKind::Discrete`] stores:
/// - `WddmLocal`: keep only `unit` (one pool block slack, or `0` before a pool
///   opens) below `cap` rather than subtracting a second full 1 GiB
///   `wddm_local_cache_reserve`, because `phys_safe` already keeps
///   `wddm_local_cache_reserve` below live `DXGI.Budget`.
/// - `Fixed` (Linux / Windows TCC): enforce `fixed_reserve.min(cap / 4)` below
///   `cap` itself so spare physical VRAM above `cap` never absorbs the elastic
///   reserve.
fn discrete_user_cap_safe(
    policy: DiscreteCacheReservePolicy,
    cap: u64,
    fixed_reserve: u64,
    unit: u64,
) -> u64 {
    match policy {
        DiscreteCacheReservePolicy::WddmLocal => cap.saturating_sub(unit),
        DiscreteCacheReservePolicy::Fixed => {
            policy.safe_occupancy(cap, fixed_reserve.min(cap / 4))
        }
    }
}

/// Safe elastic-bank ceiling below an explicit `user_cap` (`--ram-max` /
/// `memoryLimits.host.maxBytes`) on [`StoreReserveKind::UnwiredUnified`]
/// stores: keeps `cache_reserve.min(cap / 4) + unit` free below `cap` itself
/// (mirroring `Discrete`'s `cap_safe`), so spare physical RAM above `cap`
/// never lets the elastic bank pack to 99.8% of `cap` and starve prefill or
/// `HostStaging` (#961 §6.7, #355).
fn unwired_user_cap_safe(cap: u64, cache_reserve: u64, unit: u64) -> u64 {
    cap.saturating_sub(cache_reserve.min(cap / 4))
        .saturating_sub(unit)
}

/// Static usable ceiling of OS-managed host RAM (`os_ram`) after preserving
/// baseline OS working-set headroom ([`host_os_working_set_reserve`]), avoiding
/// double-reserving when `host_user_reserve > 0` and clamping by `user_cap`.
///
/// Shared by unwired UMA (`UnwiredUnified`), macOS wired unified Metal
/// (`WiredUnified` `unified_host_ram`), and split discrete GPU pinned host
/// staging (`StoreReserveKind::Host` in `MemoryBudget`) so static assessment
/// never budgets unreclaimable footprint into RAM the OS itself requires
/// (#620, #822).
pub(crate) fn static_os_ram_usable(
    os_ram: u64,
    host_user_reserve: u64,
    user_cap: Option<u64>,
) -> u64 {
    let raw_os_ram = os_ram.saturating_add(host_user_reserve);
    let remaining_os_reserve =
        host_os_working_set_reserve(raw_os_ram).saturating_sub(host_user_reserve);
    let os_usable = os_ram.saturating_sub(remaining_os_reserve);
    user_cap.map_or(os_usable, |cap| os_usable.min(cap))
}

/// Driver/compaction headroom reserved below `budget()` on unified GPU host
/// stores without a wired ceiling (`HostGrant::Limit` / `HostGrant::Budget` on
/// Linux/Windows UMA), derived directly from OS watermark state:
/// - On Linux: `/proc/zoneinfo` summed `high` watermarks + `/proc/sys/vm/min_free_kbytes`,
///   floored at [`unwired_uma_fallback_reserve`] for kernel IOMMU/GPU page-table overhead.
/// - On Windows: `max(2 * reclaim_band, windows_uma_bank_reserve(total))`.
/// - Fallback (other non-Windows platforms or unreadable `/proc/zoneinfo`):
///   `max(2 * reclaim_band, unwired_uma_fallback_reserve(total))`.
pub(crate) fn unified_gpu_bank_reserve(reclaim_band: u64, page_bytes: u64, total: u64) -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(zoneinfo) = std::fs::read_to_string("/proc/zoneinfo") {
            let min_free_kbytes = std::fs::read_to_string("/proc/sys/vm/min_free_kbytes")
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok());
            if let Some(reserve) = parse_linux_uma_reserve(&zoneinfo, min_free_kbytes, page_bytes) {
                return reserve.max(unwired_uma_fallback_reserve(total)).min(total);
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        let _ = page_bytes;
        reclaim_band
            .saturating_mul(2)
            .max(windows_uma_bank_reserve(total))
            .min(total)
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = page_bytes;
        reclaim_band
            .saturating_mul(2)
            .max(unwired_uma_fallback_reserve(total))
            .min(total)
    }
}

/// Single-owner usable ceiling of a discrete GPU's driver-capped host-RAM
/// aperture (`GrantKind::DiscreteHostAperture` on `Contract::Shared`), derived
/// via [`seismic::discrete_host_aperture_usable`] so static assessment,
/// device-free live preview, opened-device planning, and runtime
/// `Device::host_tier_headroom()` agree on the exact same reserve and ceiling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DiscreteHostAperture {
    /// Structural static usable ceiling (`grant.bytes - reserve(grant.bytes)`).
    pub static_usable: u64,
    /// Live usable ceiling (`live_grant_left - reserve(live_grant_left)`),
    /// bounded by `static_usable`.
    pub live_usable: u64,
}

fn discrete_host_aperture_path<'a>(
    topology: &'a DeviceTopology,
    executor: &Executor,
) -> Option<(&'a seismic::AccessPath, u64, u64, Option<u64>)> {
    let host_ram = topology.host_ram().id();
    let path = executor
        .paths(Contract::Shared)
        .iter()
        .filter_map(|id| topology.access_path(*id))
        .find(|path| {
            path.store() == host_ram
                && path
                    .grant()
                    .is_some_and(|grant| grant.kind == GrantKind::DiscreteHostAperture)
        })?;
    let raw_cap = path.grant()?.bytes.value;
    let device_local_bytes: u64 = executor
        .paths(Contract::DeviceOnly)
        .iter()
        .filter_map(|id| topology.access_path(*id))
        .filter_map(|p| topology.store(p.store()))
        .map(|s| s.capacity().value)
        .sum();
    let vulkan_least_object = (executor.backend() == BackendName::Vulkan)
        .then(|| executor.limits().allocations().least);
    Some((path, raw_cap, device_local_bytes, vulkan_least_object))
}

/// Static usable ceiling of `executor`'s discrete host-RAM aperture, or `None`
/// when `executor` has no `DiscreteHostAperture` grant (e.g. Linux CUDA,
/// discrete Metal, unified GPUs, or CPU).
pub(crate) fn discrete_host_aperture_static(
    topology: &DeviceTopology,
    executor: &Executor,
) -> Option<u64> {
    let (_, raw_cap, device_local_bytes, vulkan_least_object) =
        discrete_host_aperture_path(topology, executor)?;
    Some(seismic::discrete_host_aperture_usable(
        executor.is_wddm(),
        raw_cap,
        device_local_bytes,
        vulkan_least_object,
    ))
}

/// Static and live usable ceilings of `executor`'s discrete host-RAM aperture
/// at `status` under `mode`, or `None` when `executor` has no
/// `DiscreteHostAperture` grant.
pub(crate) fn discrete_host_aperture(
    topology: &DeviceTopology,
    executor: &Executor,
    status: &Status,
    mode: FitMode,
) -> Option<DiscreteHostAperture> {
    let (path, raw_cap, device_local_bytes, vulkan_least_object) =
        discrete_host_aperture_path(topology, executor)?;
    let static_usable = seismic::discrete_host_aperture_usable(
        executor.is_wddm(),
        raw_cap,
        device_local_bytes,
        vulkan_least_object,
    );
    let live_usable = match mode {
        FitMode::Stable => static_usable,
        FitMode::Live => {
            let raw_live = if status.sample.executors.contains(&executor.id()) {
                status
                    .grant_left(path)
                    .and_then(Result::ok)
                    .map_or(raw_cap, |reported| reported.value.min(raw_cap))
            } else {
                raw_cap
            };
            seismic::discrete_host_aperture_usable(
                executor.is_wddm(),
                raw_live,
                device_local_bytes,
                vulkan_least_object,
            )
            .min(static_usable)
        }
    };
    Some(DiscreteHostAperture {
        static_usable,
        live_usable,
    })
}

/// Structural and OS reserve policy profile of one store, derived once from
/// `(topology, executor, host_sample)` or carried on `Reading` / `Read`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreReservePolicy {
    pub kind: StoreReserveKind,
    pub max_allocation_bytes: u64,
}

/// Store reserve class governing resident, elastic-bank, and pinned budgets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreReserveKind {
    /// Plain host RAM (CPU or discrete GPU staging/host-tier store).
    Host {
        reclaim_band: u64,
        /// Remaining OS working-set headroom preserved in immediate supply for
        /// unreclaimable pinned host allocations ([`remaining_pinned_os_reserve`]),
        /// never deducted from pageable `resident_budget`.
        pinned_os_reserve: u64,
    },
    /// Wired unified GPU (macOS Metal `HostGrant::Wired`).
    WiredUnified { reclaim_band: u64, wired_limit: u64 },
    /// Unwired unified GPU (Linux/Windows CUDA/Vulkan UMA `HostLimit` / `HostBudget`)
    /// with a non-zero OS/driver compaction reserve.
    UnwiredUnified { cache_reserve: u64, reclaim_band: u64 },
    /// Discrete GPU VRAM (`Fixed`, `WddmLocal`).
    Discrete {
        policy: DiscreteCacheReservePolicy,
        fixed_reserve: u64,
    },
}

/// Instantaneous store figures fed into [`StoreReservePolicy::compute`].
#[derive(Clone, Copy, Debug)]
pub struct StoreHeadroomInput {
    /// Whether this calculation evaluates static catalog capacity
    /// (`FitMode::Stable`) or live headroom (`FitMode::Live` / runtime ledger).
    pub mode: FitMode,
    /// Physical store total (`Reading::total`, or device capacity for static/status).
    pub total: u64,
    /// Structural capacity (after wired execution reserve on Metal).
    pub capacity: u64,
    /// Process total budget (`min(grant, in_use + supply)` or live ceiling).
    pub budget: u64,
    /// Unclamped host/store supply budget `(in_use + supply).max(0)` (including
    /// reconciled in-RAM `cold_reclaimable` on macOS Metal), before clamping to
    /// `grant`, so `reclaim_band` is never double-subtracted from `grant` (#614).
    pub supply_budget: u64,
    /// Immediate non-swapping budget `(in_use + immediate_supply).max(0)`
    /// (excluding `cold_reclaimable`), before clamping to `grant`.
    pub immediate_budget: u64,
    /// Competing processes' occupancy in this store.
    pub others: u64,
    /// Device grant ceiling (`wired_grant`, `HostLimit`, `HostBudget`, or `None`).
    pub grant: Option<u64>,
    /// Pool block unit (`0` when no pool is open / static).
    pub unit: u64,
    /// Competing-process rise (`others_step`, `0` for static / `live_status`).
    pub guarantee: u64,
    /// Standing boundary cap (`None` for static / `live_status`).
    pub cap: Option<u64>,
    /// User-configured hard ceiling (`MemoryLimits::max_bytes`), applied as a
    /// final upper bound without double-penalizing OS scarcity reserves.
    pub user_cap: Option<u64>,
    /// OS memory pressure level, if reported.
    pub pressure: Option<PressureLevel>,
    /// Whether OS pressure vetoes optional elastic growth on wired unified
    /// Metal (`true` for optional elastic growth; `false` for mandatory load
    /// settlement / hold ceilings). Unwired UMA capacity is never zeroed on a
    /// single instantaneous pressure tick; sustained stalls are confirmed in
    /// the growth guard (`experts::bank::resize`).
    pub allow_critical_veto: bool,
}

/// Unified headroom output computed by [`StoreReservePolicy::compute`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreHeadroom {
    /// Ceiling for resident / mandatory load admission (respects wired ceiling,
    /// never subtracts discrete elastic `cache_reserve`).
    pub resident_budget: u64,
    /// Ceiling for elastic bank holdings (`Estimate::bank_budget` /
    /// `MemoryBudget::for_elastic_bank`).
    pub elastic_bank_budget: u64,
    /// Hard ceiling above which external budget/supply pressure triggers
    /// elastic bank shrink (`Estimate::bank_hold_ceiling`): equals
    /// `elastic_bank_budget` on discrete/unwired/host stores, and adds back
    /// the `unit`-wide cushion on `WiredUnified` (`min(immediate_budget -
    /// reclaim_band, wired_cap)`) so sub-`unit` macOS `others_wired` /
    /// `immediate_supply` jitter never thrashes small-block `Table` holdings
    /// or oscillates `Experts` while still preserving `reclaim_band` and
    /// `wired_cap` intact.
    pub elastic_bank_hold_ceiling: u64,
    /// Ceiling for unreclaimable pinned / wired host allocations
    /// (`Estimate::pinned_budget` / `wired_immediate_available`).
    pub pinned_budget: u64,
    /// Single-allocation hardware cap.
    pub max_allocation_bytes: u64,
}

/// Instantaneous figures fed into [`StoreReservePolicy::live_incremental_headroom`]
/// for per-OS-block growth guards and incremental admission calculations.
#[derive(Clone, Copy, Debug)]
pub struct LiveIncrementalInput {
    /// Immediate non-swapping supply (`free_beyond_target + clean_cache + dedicated`).
    pub immediate_supply: i64,
    /// Fresh OS memory pressure level, if reported.
    pub pressure: Option<PressureLevel>,
    /// Whether OS pressure vetoes optional elastic growth (wired unified Metal).
    pub allow_pressure_veto: bool,
    /// Pool block unit.
    pub unit: u64,
    /// Competing-process rise (`guarantee` or `peak_guarantee`).
    pub rise: u64,
    /// Currently allocated bytes on the ledger.
    pub allocated: u64,
    /// Grants' credited bytes.
    pub credited: u64,
    /// Competing unbacked commitments (`(held_now - allocated) - self_reserved_unbacked`).
    pub competing_unbacked: u64,
    /// Additional unallocated demand (`unallocated_prefill + remaining_non_bank_load`).
    pub extra_demand: u64,
    /// Newly evicted anonymous bytes since the last reading (for host, wired
    /// Metal, and unwired UMA so swap/compressor refills never fabricate
    /// phantom free headroom).
    pub newly_evicted: u64,
    /// Live wired room (`effective_limit - wire_count - execution_reserve`), for wired Metal.
    pub wired_room: Option<u64>,
    /// Standing device grant ceiling (for unwired UMA `HostLimit` / `HostBudget`).
    pub grant: Option<u64>,
    /// Standing boundary `cap`.
    pub cap: Option<u64>,
    /// User-configured hard ceiling (`MemoryLimits::max_bytes`).
    pub user_cap: Option<u64>,
    /// Live discrete `(live_budget, live_left)` query (for discrete stores).
    pub discrete_live: Option<(u64, u64)>,
}

impl StoreReservePolicy {
    /// Construct a plain host-RAM reserve policy with explicit OS `reclaim_band`
    /// and remaining pinned OS working-set reserve `pinned_os_reserve`.
    pub const fn host(
        reclaim_band: u64,
        pinned_os_reserve: u64,
        max_allocation_bytes: u64,
    ) -> Self {
        Self {
            kind: StoreReserveKind::Host {
                reclaim_band,
                pinned_os_reserve,
            },
            max_allocation_bytes,
        }
    }

    /// Derive a plain host-RAM reserve policy directly from `sample`, computing
    /// `pinned_os_reserve = remaining_pinned_os_reserve(sample)` without
    /// double-counting `applied_floor` or `--ram-reserve`.
    pub fn host_for_sample(sample: &HostSample, max_allocation_bytes: u64) -> Self {
        Self::host(
            sample.reclaim_band,
            remaining_pinned_os_reserve(sample),
            max_allocation_bytes,
        )
    }

    /// Derive the device store's reserve policy and any OS-unmanaged dedicated
    /// carve-out bytes (Windows APUs with `[DeviceMemory(dedicated), HostRam]`)
    /// from `(topology, executor, host_sample, device_stable_bytes)`.
    pub fn from_executor(
        topology: &DeviceTopology,
        executor: &Executor,
        host: &HostSample,
        device_stable_bytes: u64,
    ) -> (Self, u64) {
        Self::from_executor_with_limits(
            topology,
            executor,
            host,
            device_stable_bytes,
            seismic::StoreMemoryLimit::default(),
        )
    }

    /// Derive the device store's reserve policy and any OS-unmanaged dedicated
    /// carve-out bytes, accounting for configured `device_limit` so discrete
    /// CUDA's `fixed_reserve` keeps its elastic cushion intact below the
    /// `reserve_bytes`-shifted budget (#982).
    pub fn from_executor_with_limits(
        topology: &DeviceTopology,
        executor: &Executor,
        host: &HostSample,
        device_stable_bytes: u64,
        device_limit: seismic::StoreMemoryLimit,
    ) -> (Self, u64) {
        let max_allocation_bytes = executor.limits().max_allocation.bytes();
        let unified_host = crate::platform::is_unified_host(topology, executor);
        if !unified_host {
            let policy = DiscreteCacheReservePolicy::for_discrete_executor(executor);
            let physical_vram = executor
                .paths(Contract::DeviceOnly)
                .first()
                .and_then(|id| topology.access_path(*id))
                .and_then(|path| topology.store(path.store()))
                .map_or(device_stable_bytes, |s| s.capacity().value);
            let reserve_bytes = device_limit.reserve_bytes.unwrap_or(0);
            let fixed_reserve = policy.fixed_elastic_reserve(executor, physical_vram, reserve_bytes);
            return (
                Self {
                    kind: StoreReserveKind::Discrete {
                        policy,
                        fixed_reserve,
                    },
                    max_allocation_bytes,
                },
                0,
            );
        }

        let path_ids = executor.paths(Contract::DeviceOnly);
        let first_grant = path_ids
            .first()
            .and_then(|id| topology.access_path(*id))
            .and_then(|path| path.grant());
        let dedicated: u64 = path_ids
            .iter()
            .filter_map(|id| topology.access_path(*id))
            .filter(|path| {
                topology
                    .store(path.store())
                    .is_some_and(|s| matches!(s.kind(), StoreKind::DeviceMemory(_)))
            })
            .filter_map(|path| path.grant().map(|g| g.bytes.value))
            .fold(0u64, u64::saturating_add);

        let kind = match first_grant.map(|g| g.kind) {
            Some(GrantKind::Wired) => {
                let os_grant = path_ids
                    .iter()
                    .filter_map(|id| topology.access_path(*id))
                    .filter_map(|path| path.grant().map(|g| g.bytes.value))
                    .fold(0u64, u64::saturating_add);
                let os_wired_base = if os_grant > 0 {
                    os_grant.min(host.total)
                } else {
                    device_stable_bytes
                };
                let wired_limit = match host.wired {
                    Some(wired) => match wired.limit {
                        seismic::WiredLimit::OsDefault => os_wired_base,
                        seismic::WiredLimit::Set(bytes) => bytes.min(os_wired_base),
                    },
                    None => os_wired_base,
                };
                StoreReserveKind::WiredUnified {
                    reclaim_band: host.reclaim_band,
                    wired_limit,
                }
            }
            Some(GrantKind::HostLimit | GrantKind::HostBudget) => {
                let total_with_dedicated = host.total.saturating_add(dedicated);
                let mut cache_reserve =
                    unified_gpu_bank_reserve(host.reclaim_band, host.page_bytes, host.total);
                if dedicated > 0 {
                    cache_reserve = cache_reserve.max(unified_gpu_bank_reserve(
                        host.reclaim_band,
                        host.page_bytes,
                        total_with_dedicated,
                    ));
                }
                StoreReserveKind::UnwiredUnified {
                    cache_reserve,
                    reclaim_band: host.reclaim_band,
                }
            }
            None if executor.backend() == BackendName::Metal => StoreReserveKind::WiredUnified {
                reclaim_band: host.reclaim_band,
                wired_limit: device_stable_bytes,
            },
            _ => StoreReserveKind::Host {
                reclaim_band: host.reclaim_band,
                pinned_os_reserve: remaining_pinned_os_reserve(host),
            },
        };

        (
            Self {
                kind,
                max_allocation_bytes,
            },
            dedicated,
        )
    }

    /// Return a copy with an updated OS `reclaim_band` (for fresh host samples).
    pub const fn with_reclaim_band(mut self, reclaim_band: u64) -> Self {
        self.kind = match self.kind {
            StoreReserveKind::Host {
                pinned_os_reserve, ..
            } => StoreReserveKind::Host {
                reclaim_band,
                pinned_os_reserve,
            },
            StoreReserveKind::WiredUnified { wired_limit, .. } => StoreReserveKind::WiredUnified {
                reclaim_band,
                wired_limit,
            },
            StoreReserveKind::UnwiredUnified { cache_reserve, .. } => {
                StoreReserveKind::UnwiredUnified {
                    cache_reserve,
                    reclaim_band,
                }
            }
            discrete @ StoreReserveKind::Discrete { .. } => discrete,
        };
        self
    }

    /// True iff this store is an unwired unified GPU host store with a non-zero
    /// compaction/driver reserve.
    pub const fn is_unwired_unified(&self) -> bool {
        matches!(self.kind, StoreReserveKind::UnwiredUnified { .. })
    }

    /// True iff this store is a wired unified GPU host store (macOS Metal).
    pub const fn is_wired_unified(&self) -> bool {
        matches!(self.kind, StoreReserveKind::WiredUnified { .. })
    }

    /// True iff this store is a Windows WDDM discrete device store.
    pub const fn is_wddm_local(&self) -> bool {
        matches!(
            self.kind,
            StoreReserveKind::Discrete {
                policy: DiscreteCacheReservePolicy::WddmLocal,
                ..
            }
        )
    }

    /// OS active reclaim band (`0` on discrete device stores), separate from
    /// any pinned OS working-set reserve.
    pub const fn reclaim_band(&self) -> u64 {
        match self.kind {
            StoreReserveKind::Host { reclaim_band, .. }
            | StoreReserveKind::WiredUnified { reclaim_band, .. }
            | StoreReserveKind::UnwiredUnified { reclaim_band, .. } => reclaim_band,
            StoreReserveKind::Discrete { .. } => 0,
        }
    }

    /// OS/container reserve preserved in immediate supply for unreclaimable
    /// pinned/wired host allocations (`pinned_os_reserve + reclaim_band + unit`
    /// on plain host stores, `reclaim_band + unit` on unified GPU stores, `0`
    /// on discrete device stores).
    pub const fn pinned_reserve(&self, unit: u64) -> u64 {
        match self.kind {
            StoreReserveKind::Host {
                reclaim_band,
                pinned_os_reserve,
            } => pinned_os_reserve
                .saturating_add(reclaim_band)
                .saturating_add(unit),
            StoreReserveKind::WiredUnified { reclaim_band, .. }
            | StoreReserveKind::UnwiredUnified { reclaim_band, .. } => {
                reclaim_band.saturating_add(unit)
            }
            StoreReserveKind::Discrete { .. } => 0,
        }
    }

    /// Elastic-cache-only headroom reserved below `budget()`, if explicit
    /// (`UnwiredUnified::cache_reserve` or `Discrete::fixed_reserve`).
    pub const fn explicit_cache_reserve(&self) -> u64 {
        match self.kind {
            StoreReserveKind::UnwiredUnified { cache_reserve, .. } => cache_reserve,
            StoreReserveKind::Discrete { fixed_reserve, .. } => fixed_reserve,
            StoreReserveKind::Host { .. } | StoreReserveKind::WiredUnified { .. } => 0,
        }
    }

    /// Execution reserve below a wired GPU ceiling (`reclaim_band.min(wired_limit)`),
    /// or `0` on non-wired stores.
    pub const fn wired_execution_reserve(&self) -> u64 {
        match self.kind {
            StoreReserveKind::WiredUnified {
                reclaim_band,
                wired_limit,
            } => {
                if reclaim_band < wired_limit {
                    reclaim_band
                } else {
                    wired_limit
                }
            }
            _ => 0,
        }
    }

    /// Pre-`cache_reserve` static ceiling for this store given placement
    /// `stable_bytes`, OS-managed host RAM `os_ram`, and any OS-unmanaged BIOS
    /// carve-out `dedicated`:
    /// - `WiredUnified`: `stable_bytes - wired_execution_reserve()`.
    /// - `UnwiredUnified`: `min(stable_bytes, dedicated + (os_ram - host_os_working_set_reserve(os_ram)))`
    ///   (bounds only the host-backed portion by OS working-set headroom while
    ///   preserving OS-unmanaged BIOS carve-outs; `compute()` then deducts
    ///   `cache_reserve` once).
    /// - `Host` / `Discrete`: `stable_bytes` (live WDDM local VRAM headroom is
    ///   enforced dynamically from real `DxgiLocalBudget` / `VulkanHeaps`
    ///   status readings, never via a fabricated static haircut).
    pub fn static_pre_cache_capacity(&self, stable_bytes: u64, os_ram: u64, dedicated: u64) -> u64 {
        self.static_pre_cache_capacity_with_limits(stable_bytes, os_ram, dedicated, 0, None)
    }

    /// Like [`Self::static_pre_cache_capacity`], avoiding double-reserving on
    /// `UnwiredUnified` when `host_user_reserve > 0` and clamping by `user_cap`
    /// after OS execution reserves on `WiredUnified`.
    pub fn static_pre_cache_capacity_with_limits(
        &self,
        stable_bytes: u64,
        os_ram: u64,
        dedicated: u64,
        host_user_reserve: u64,
        user_cap: Option<u64>,
    ) -> u64 {
        let base = match self.kind {
            StoreReserveKind::WiredUnified { wired_limit, .. } => {
                let os_wired_usable = wired_limit.saturating_sub(self.wired_execution_reserve());
                match user_cap {
                    Some(cap) => os_wired_usable.min(cap),
                    None => stable_bytes.saturating_sub(self.wired_execution_reserve()),
                }
            }
            StoreReserveKind::UnwiredUnified { .. } => {
                let os_usable = static_os_ram_usable(os_ram, host_user_reserve, None);
                let host_ceiling = dedicated.saturating_add(os_usable);
                stable_bytes.min(host_ceiling)
            }
            StoreReserveKind::Host { .. } | StoreReserveKind::Discrete { .. } => stable_bytes,
        };
        user_cap.map_or(base, |cap| base.min(cap))
    }

    /// Final structural static capacity after all static reserves (`wired_reserve`
    /// on wired Metal, OS working-set headroom + `cache_reserve` on unwired UMA).
    pub fn static_capacity(&self, stable_bytes: u64, os_ram: u64, dedicated: u64) -> u64 {
        self.static_capacity_with_limits(stable_bytes, os_ram, dedicated, 0, None)
    }

    /// Like [`Self::static_capacity`] with configured `host_user_reserve` and `user_cap`.
    pub fn static_capacity_with_limits(
        &self,
        stable_bytes: u64,
        os_ram: u64,
        dedicated: u64,
        host_user_reserve: u64,
        user_cap: Option<u64>,
    ) -> u64 {
        match self.kind {
            StoreReserveKind::UnwiredUnified { cache_reserve, .. } => {
                // Compute OS/driver ceiling before user_cap so a tight user_cap
                // does not double-subtract cache_reserve when physical RAM has room.
                let os_pre = self.static_pre_cache_capacity_with_limits(
                    stable_bytes,
                    os_ram,
                    dedicated,
                    host_user_reserve,
                    None,
                );
                let os_after_cache = os_pre.saturating_sub(cache_reserve);
                user_cap.map_or(os_after_cache, |cap| os_after_cache.min(cap))
            }
            _ => self.static_pre_cache_capacity_with_limits(
                stable_bytes,
                os_ram,
                dedicated,
                host_user_reserve,
                user_cap,
            ),
        }
    }

    /// Single-owner computation of resident, elastic-bank, and pinned budgets
    /// for every store class across static, device-free live status, live
    /// ledger, and runtime `Estimate`.
    pub fn compute(&self, input: StoreHeadroomInput) -> StoreHeadroom {
        let clamp_cap = |bytes: u64| input.user_cap.map_or(bytes, |cap| bytes.min(cap));
        let resident_budget = clamp_cap(input.budget);
        match self.kind {
            StoreReserveKind::Host {
                reclaim_band,
                pinned_os_reserve,
            } => {
                let pinned_reserve = pinned_os_reserve
                    .saturating_add(scarcity_threshold(reclaim_band, input.unit, 0));
                let pinned_supply = input.immediate_budget.saturating_sub(pinned_reserve);
                let pinned_budget = clamp_cap(
                    input
                        .grant
                        .map_or(pinned_supply, |grant| pinned_supply.min(grant)),
                );
                StoreHeadroom {
                    resident_budget,
                    elastic_bank_budget: resident_budget,
                    elastic_bank_hold_ceiling: resident_budget,
                    pinned_budget,
                    max_allocation_bytes: self.max_allocation_bytes,
                }
            }
            StoreReserveKind::WiredUnified {
                reclaim_band,
                wired_limit,
            } => {
                let pinned_reserve = scarcity_threshold(reclaim_band, input.unit, 0);
                let pinned_supply = input.immediate_budget.saturating_sub(pinned_reserve);
                // On macOS Metal (`WiredUnified`), `HostSample::supply.cold_reclaimable`
                // strictly excludes APFS swap (`vm.swapusage.xsu_avail`) and counts only
                // reconciled in-RAM compressor savings of idle `inactive_count` pages.
                // Permanent non-shrinkable `pinned_budget` (and `for_streamable_whole`)
                // stays within `immediate_budget`, while instantly-reclaimable elastic
                // bank/table holdings use `input.budget` under `Normal` pressure so
                // normal macOS desktop idle apps do not cap experts at ~40–49% (#614).
                let elastic_supply = input.supply_budget.saturating_sub(pinned_reserve);
                let wired_cap = input
                    .grant
                    .unwrap_or_else(|| wired_limit.saturating_sub(reclaim_band.min(wired_limit)));
                let pinned_budget = clamp_cap(pinned_supply.min(wired_cap));
                let vetoed = input.allow_critical_veto
                    && matches!(
                        input.pressure,
                        Some(PressureLevel::Warn | PressureLevel::Critical)
                    );
                let elastic_bank_budget = if vetoed {
                    0
                } else {
                    clamp_cap(elastic_supply.min(wired_cap.saturating_sub(input.unit)))
                };
                let elastic_bank_hold_ceiling = if vetoed {
                    0
                } else {
                    clamp_cap(
                        input
                            .supply_budget
                            .saturating_sub(reclaim_band)
                            .min(wired_cap),
                    )
                };
                StoreHeadroom {
                    resident_budget,
                    elastic_bank_budget,
                    elastic_bank_hold_ceiling,
                    pinned_budget,
                    max_allocation_bytes: self.max_allocation_bytes,
                }
            }
            StoreReserveKind::UnwiredUnified {
                cache_reserve,
                reclaim_band,
            } => {
                let pinned_reserve = scarcity_threshold(reclaim_band, input.unit, 0);
                let pinned_supply = input.immediate_budget.saturating_sub(pinned_reserve);
                let pinned_budget = clamp_cap(
                    input
                        .grant
                        .map_or(pinned_supply, |grant| pinned_supply.min(grant)),
                );
                let from_budget = input.budget.saturating_sub(cache_reserve);
                let from_immediate = input
                    .immediate_budget
                    .saturating_sub(cache_reserve)
                    .saturating_sub(input.unit);
                let mut unwired_cap = from_budget.min(from_immediate);
                if let Some(grant) = input.grant {
                    unwired_cap = unwired_cap.min(
                        grant
                            .saturating_sub(cache_reserve)
                            .saturating_sub(input.unit),
                    );
                }
                let resident_budget = clamp_cap(unwired_cap);
                let elastic_bank_budget = match input.user_cap {
                    Some(cap) => {
                        let cap_safe = unwired_user_cap_safe(cap, cache_reserve, input.unit);
                        resident_budget.min(cap_safe)
                    }
                    None => resident_budget,
                };
                StoreHeadroom {
                    resident_budget,
                    elastic_bank_budget,
                    elastic_bank_hold_ceiling: elastic_bank_budget,
                    pinned_budget,
                    max_allocation_bytes: self.max_allocation_bytes,
                }
            }
            StoreReserveKind::Discrete {
                policy,
                fixed_reserve,
            } => {
                let phys_safe = policy.safe_occupancy(input.budget, fixed_reserve);
                // On live Windows WDDM readings (`FitMode::Live` / live ledger
                // `Estimate`), DXGI `Budget` is a soft VidMm target with zero
                // hard enforcement — allocating right up to `DXGI.Budget`
                // triggers silent Shared GPU Memory paging. Reserve
                // `wddm_local_resident_reserve` (384–512 MiB) on live
                // `resident_budget` for dense/mandatory admission while keeping
                // the full 1 GiB `wddm_local_cache_reserve` (`phys_safe`) on
                // `elastic_bank_budget` for streamed MoE banks, and keeping
                // `FitMode::Stable` static `resident_budget` equal to physical
                // usable VRAM (#986, #1054).
                //
                // When an explicit `--vram-max` (`user_cap`, already adjusted
                // to `effective_user_cap = raw_cap - own_untracked`) is set on
                // `WddmLocal`, bound `resident_budget` directly by `cap`
                // (`resident_safe.min(cap)`) and keep only `unit` slack below
                // `cap` for `elastic_bank_budget` (via `discrete_user_cap_safe`)
                // instead of subtracting a second full 1 GiB reserve from `cap`.
                let resident_budget = if policy == DiscreteCacheReservePolicy::WddmLocal
                    && input.mode == FitMode::Live
                {
                    clamp_cap(policy.safe_resident_occupancy(input.budget))
                } else {
                    resident_budget
                };
                let elastic_bank_budget = match input.user_cap {
                    Some(cap) => {
                        let cap_safe =
                            discrete_user_cap_safe(policy, cap, fixed_reserve, input.unit);
                        phys_safe.min(cap_safe)
                    }
                    None => phys_safe,
                };
                StoreHeadroom {
                    resident_budget,
                    elastic_bank_budget,
                    elastic_bank_hold_ceiling: elastic_bank_budget,
                    pinned_budget: resident_budget,
                    max_allocation_bytes: self.max_allocation_bytes,
                }
            }
        }
    }

    /// Single-owner live incremental headroom for per-OS-block growth guards
    /// and unwired-UMA / wired-Metal / WDDM / pinned-host admission.
    pub fn live_incremental_headroom(&self, input: LiveIncrementalInput) -> u64 {
        let demand = input.competing_unbacked.saturating_add(input.extra_demand);
        let used_and_demand = input
            .allocated
            .saturating_add(input.credited)
            .saturating_add(demand);
        let effective_cap = match (input.cap, input.user_cap) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        let apply_cap = |live: u64| match effective_cap {
            Some(cap) => live.min(cap.saturating_sub(used_and_demand)),
            None => live,
        };
        match self.kind {
            StoreReserveKind::Host {
                reclaim_band,
                pinned_os_reserve,
            } => {
                let pinned_reserve = pinned_os_reserve
                    .saturating_add(scarcity_threshold(reclaim_band, input.unit, 0));
                let reserve = i128::from(pinned_reserve)
                    .saturating_add(i128::from(input.rise))
                    .saturating_add(i128::from(demand))
                    .saturating_add(i128::from(input.newly_evicted));
                let live = u64::try_from((i128::from(input.immediate_supply) - reserve).max(0))
                    .expect("a store's bytes fit u64");
                apply_cap(live)
            }
            StoreReserveKind::WiredUnified { reclaim_band, .. } => {
                if input.allow_pressure_veto
                    && matches!(
                        input.pressure,
                        Some(PressureLevel::Warn | PressureLevel::Critical)
                    )
                {
                    return 0;
                }
                let pinned_reserve = scarcity_threshold(reclaim_band, input.unit, 0);
                let reserve = i128::from(pinned_reserve)
                    .saturating_add(i128::from(input.rise))
                    .saturating_add(i128::from(demand))
                    .saturating_add(i128::from(input.newly_evicted));
                let mut live = u64::try_from((i128::from(input.immediate_supply) - reserve).max(0))
                    .expect("a store's bytes fit u64");
                if let Some(wired_room) = input.wired_room {
                    live = live.min(
                        wired_room
                            .saturating_sub(input.unit)
                            .saturating_sub(demand),
                    );
                }
                apply_cap(live)
            }
            StoreReserveKind::UnwiredUnified { cache_reserve, .. } => {
                let reserve = i128::from(cache_reserve)
                    .saturating_add(i128::from(input.unit))
                    .saturating_add(i128::from(input.rise))
                    .saturating_add(i128::from(demand))
                    .saturating_add(i128::from(input.newly_evicted));
                let mut live = u64::try_from((i128::from(input.immediate_supply) - reserve).max(0))
                    .expect("a store's bytes fit u64");
                if let Some(grant) = input.grant {
                    let grant_room = grant
                        .saturating_sub(cache_reserve)
                        .saturating_sub(input.unit)
                        .saturating_sub(used_and_demand);
                    live = live.min(grant_room);
                }
                if let Some(user_cap) = input.user_cap {
                    let cap_safe = unwired_user_cap_safe(user_cap, cache_reserve, input.unit);
                    live = live.min(cap_safe.saturating_sub(used_and_demand));
                }
                apply_cap(live)
            }
            StoreReserveKind::Discrete {
                policy,
                fixed_reserve,
            } => {
                let (live_budget, live_left) = input.discrete_live.unwrap_or((0, 0));
                let safe = policy.safe_occupancy(live_budget, fixed_reserve);
                let reserve = live_budget.saturating_sub(safe);
                let mut live = live_left
                    .saturating_sub(reserve)
                    .saturating_sub(input.rise)
                    .saturating_sub(demand);
                if let Some(user_cap) = input.user_cap {
                    // `user_cap` is already the effective cap (`raw_cap - own_untracked`).
                    let cap_safe =
                        discrete_user_cap_safe(policy, user_cap, fixed_reserve, input.unit);
                    live = live.min(cap_safe.saturating_sub(used_and_demand));
                }
                apply_cap(live)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;

    fn base_input(total: u64, budget: u64, immediate_budget: u64) -> StoreHeadroomInput {
        StoreHeadroomInput {
            mode: FitMode::Live,
            total,
            capacity: total,
            budget,
            supply_budget: budget,
            immediate_budget,
            others: total.saturating_sub(budget),
            grant: None,
            unit: 64 * MIB,
            guarantee: 0,
            cap: None,
            user_cap: None,
            pressure: Some(PressureLevel::Normal),
            allow_critical_veto: true,
        }
    }

    #[test]
    fn host_policy_computes_pinned_scarcity_and_preserves_resident_budget() {
        let policy = StoreReservePolicy::host(256 * MIB, 6 * GIB, 64 * GIB);
        let input = base_input(64 * GIB, 40 * GIB, 32 * GIB);
        let h = policy.compute(input);
        // Pageable CPU resident/elastic budgets are never penalized by pinned_os_reserve.
        assert_eq!(h.resident_budget, 40 * GIB);
        assert_eq!(h.elastic_bank_budget, 40 * GIB);
        // Pinned host budget preserves pinned_os_reserve + reclaim_band + unit.
        assert_eq!(h.pinned_budget, 32 * GIB - (6 * GIB + 256 * MIB + 64 * MIB));
        assert_eq!(policy.reclaim_band(), 256 * MIB);
        assert_eq!(policy.pinned_reserve(64 * MIB), 6 * GIB + 256 * MIB + 64 * MIB);
        assert_eq!(h.max_allocation_bytes, 64 * GIB);
    }

    #[test]
    fn host_pinned_os_reserve_leaves_8g_on_125g_without_double_counting_ram_reserve() {
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let make_125g = |applied_floor: u64, user_reserve: u64| HostSample {
            at: now,
            page_bytes: 4096,
            total: 125 * GIB - user_reserve,
            supply: seismic::Supply {
                free_beyond_target: (100 * GIB - applied_floor - user_reserve) as i64,
                clean_cache: 0,
                cold_reclaimable: 0,
            },
            reclaim_band: 128 * MIB,
            counted: seismic::Counted { at: now, lag: Duration::ZERO },
            cold: seismic::ColdPages::default(),
            evicted_anon: 0,
            swap_used: 0,
            own_reclaimed: None,
            wired: None,
            harm: None,
            pressure: Some(PressureLevel::Normal),
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor,
            user_reserve,
            user_cap: None,
            commit_headroom: None,
        };

        // 1. Automatic mode on 125 GiB Linux (2 GiB oom_floor): remaining pinned OS
        //    reserve is 6 GiB -> 2 GiB (applied_floor) + 6 GiB = 8 GiB untouched!
        let auto = make_125g(2 * GIB, 0);
        assert_eq!(remaining_pinned_os_reserve(&auto), 6 * GIB);
        let auto_policy = StoreReservePolicy::host_for_sample(&auto, 125 * GIB);
        assert_eq!(auto_policy.reclaim_band(), 128 * MIB);
        assert_eq!(auto_policy.pinned_reserve(200 * MIB), 6 * GIB + 128 * MIB + 200 * MIB);

        // 2. Explicit `--ram-reserve 24GB` (2 GiB floor + 22 GiB user_reserve = 24 GiB):
        //    remaining pinned OS reserve is 0 -> zero double-reservation!
        let reserved_24 = make_125g(2 * GIB, 22 * GIB);
        assert_eq!(remaining_pinned_os_reserve(&reserved_24), 0);
        let reserved_policy = StoreReservePolicy::host_for_sample(&reserved_24, 125 * GIB);
        assert_eq!(reserved_policy.pinned_reserve(200 * MIB), 128 * MIB + 200 * MIB);

        // 3. Explicit `--ram-reserve 5GB` (2 GiB floor + 3 GiB user_reserve = 5 GiB):
        //    remaining pinned OS reserve is 3 GiB -> total 8 GiB untouched!
        let reserved_5 = make_125g(2 * GIB, 3 * GIB);
        assert_eq!(remaining_pinned_os_reserve(&reserved_5), 3 * GIB);
    }

    #[test]
    fn wired_unified_policy_applies_pinned_supply_wired_cap_and_warn_critical_veto() {
        let policy = StoreReservePolicy {
            kind: StoreReserveKind::WiredUnified {
                reclaim_band: 2 * GIB,
                wired_limit: 48 * GIB,
            },
            max_allocation_bytes: 32 * GIB,
        };
        let mut input = base_input(64 * GIB, 46 * GIB, 40 * GIB);
        input.grant = Some(44 * GIB);
        let normal = policy.compute(input);
        assert_eq!(normal.resident_budget, 46 * GIB);
        assert_eq!(normal.pinned_budget, 40 * GIB - (2 * GIB + 64 * MIB));
        assert_eq!(
            normal.elastic_bank_budget,
            (46 * GIB - (2 * GIB + 64 * MIB)).min(44 * GIB - 64 * MIB)
        );
        assert_eq!(
            normal.elastic_bank_hold_ceiling,
            (46 * GIB - 2 * GIB).min(44 * GIB)
        );

        input.pressure = Some(PressureLevel::Warn);
        assert_eq!(policy.compute(input).elastic_bank_budget, 0);
        input.pressure = Some(PressureLevel::Critical);
        assert_eq!(policy.compute(input).elastic_bank_budget, 0);
        // When veto is disabled (settlement / hold ceiling), pressure does not zero elastic budget.
        input.allow_critical_veto = false;
        assert_eq!(
            policy.compute(input).elastic_bank_budget,
            normal.elastic_bank_budget
        );
    }

    #[test]
    fn unwired_unified_policy_enforces_capacity_and_newly_evicted_without_instant_critical_zero() {
        let cache_reserve = 2 * GIB;
        let policy = StoreReservePolicy {
            kind: StoreReserveKind::UnwiredUnified {
                cache_reserve,
                reclaim_band: 256 * MIB,
            },
            max_allocation_bytes: 120 * GIB,
        };
        // 30 GiB immediate + 10 GiB cold = 40 GiB total supply, grant = 120 GiB.
        // Issue #492: unwired UMA resident_budget AND elastic_bank_budget both
        // exclude swap-backed cold_reclaimable and deduct cache_reserve + unit.
        let mut input = base_input(128 * GIB, 40 * GIB, 30 * GIB);
        input.grant = Some(120 * GIB);
        let normal = policy.compute(input);
        assert_eq!(
            normal.resident_budget,
            30 * GIB - cache_reserve - 64 * MIB
        );
        assert_eq!(
            normal.elastic_bank_budget,
            30 * GIB - cache_reserve - 64 * MIB
        );

        // Instantaneous Warn or Critical PSI ticks must NOT collapse unwired
        // UMA admissible capacity to 0 (sustained stalls are confirmed in the
        // growth guard and scarcity/cap are owned by `Boundary`).
        input.pressure = Some(PressureLevel::Warn);
        assert_eq!(policy.compute(input).elastic_bank_budget, normal.elastic_bank_budget);
        input.pressure = Some(PressureLevel::Critical);
        assert_eq!(policy.compute(input).elastic_bank_budget, normal.elastic_bank_budget);
        assert_eq!(policy.compute(input).resident_budget, normal.resident_budget);

        // `live_incremental_headroom` enforces every capacity domain:
        // cache_reserve, unit, rise, competing_unbacked, extra_demand,
        // newly_evicted (byte-for-byte!), grant, cap, and user_cap.
        let base_live = LiveIncrementalInput {
            immediate_supply: (20 * GIB) as i64,
            pressure: Some(PressureLevel::Critical),
            allow_pressure_veto: true,
            unit: 64 * MIB,
            rise: 128 * MIB,
            allocated: 40 * GIB,
            credited: 0,
            competing_unbacked: 256 * MIB,
            extra_demand: 512 * MIB,
            newly_evicted: 0,
            wired_room: None,
            grant: Some(120 * GIB),
            cap: None,
            user_cap: None,
            discrete_live: None,
        };
        let expected_base = 20 * GIB - cache_reserve - 64 * MIB - 128 * MIB - 256 * MIB - 512 * MIB;
        assert_eq!(policy.live_incremental_headroom(base_live), expected_base);

        // Swap growth (`newly_evicted`) reduces live unwired UMA headroom byte-for-byte.
        let mut with_eviction = base_live;
        with_eviction.newly_evicted = 3 * GIB;
        assert_eq!(
            policy.live_incremental_headroom(with_eviction),
            expected_base - 3 * GIB
        );

        // Standing `cap` and `user_cap` still bound headroom strictly, and
        // `user_cap` enforces `cache_reserve + unit` below the cap itself
        // (#961 §6.7, #355).
        let mut with_cap = base_live;
        with_cap.cap = Some(40 * GIB + 256 * MIB + 512 * MIB + GIB);
        assert_eq!(policy.live_incremental_headroom(with_cap), GIB);
        // Tight `user_cap` leaving only 512 MiB (< cache_reserve + unit) admits 0 growth.
        with_cap.user_cap = Some(40 * GIB + 256 * MIB + 512 * MIB + 512 * MIB);
        assert_eq!(policy.live_incremental_headroom(with_cap), 0);
        // `user_cap` leaving `cache_reserve + unit + 512 MiB` admits exactly 512 MiB.
        with_cap.user_cap =
            Some(40 * GIB + 256 * MIB + 512 * MIB + cache_reserve + 64 * MIB + 512 * MIB);
        assert_eq!(policy.live_incremental_headroom(with_cap), 512 * MIB);
    }

    #[test]
    fn unwired_uma_os_and_fallback_reserves_are_monotone_continuous_and_non_zero() {
        assert_eq!(host_os_working_set_reserve(0), 0);
        assert_eq!(host_os_working_set_reserve(4 * GIB), GIB);
        assert_eq!(host_os_working_set_reserve(8 * GIB), 2 * GIB);
        assert_eq!(host_os_working_set_reserve(16 * GIB), 2 * GIB);
        assert_eq!(host_os_working_set_reserve(32 * GIB), 4 * GIB);
        assert_eq!(host_os_working_set_reserve(64 * GIB), 8 * GIB);
        assert_eq!(host_os_working_set_reserve(128 * GIB), 8 * GIB);

        assert_eq!(unwired_uma_fallback_reserve(0), 0);
        assert_eq!(unwired_uma_fallback_reserve(512 * MIB), 128 * MIB);
        assert_eq!(unwired_uma_fallback_reserve(8 * GIB), 256 * MIB);
        assert_eq!(unwired_uma_fallback_reserve(16 * GIB), 256 * MIB);
        assert_eq!(unwired_uma_fallback_reserve(32 * GIB), 512 * MIB);
        assert_eq!(unwired_uma_fallback_reserve(64 * GIB), GIB);
        assert_eq!(unwired_uma_fallback_reserve(128 * GIB), 2 * GIB);

        // Continuity & monotonicity across clamping boundaries.
        let samples = [
            0,
            256 * MIB,
            512 * MIB,
            GIB,
            4 * GIB,
            8 * GIB - 1,
            8 * GIB,
            8 * GIB + 1,
            16 * GIB - 1,
            16 * GIB,
            16 * GIB + 1,
            32 * GIB,
            64 * GIB - 1,
            64 * GIB,
            64 * GIB + 1,
            128 * GIB,
        ];
        for pair in samples.windows(2) {
            let (lo, hi) = (pair[0], pair[1]);
            for f in [host_os_working_set_reserve, unwired_uma_fallback_reserve] {
                let r_lo = f(lo);
                let r_hi = f(hi);
                assert!(r_lo <= r_hi, "reserve must be non-decreasing across {lo} -> {hi}");
                assert!(lo - r_lo <= hi - r_hi, "usable must be non-decreasing across {lo} -> {hi}");
            }
        }

        // unified_gpu_bank_reserve never collapses to 0 even when reclaim_band == 0.
        assert!(unified_gpu_bank_reserve(0, 4096, 16 * GIB) >= 256 * MIB);
        assert!(unified_gpu_bank_reserve(0, 4096, 128 * GIB) >= 2 * GIB);
    }

    #[test]
    fn discrete_policies_match_fixed_and_wddm_formulas() {
        let total = 16 * GIB;
        let others = 2 * GIB;
        let budget = total - others;
        let input = StoreHeadroomInput {
            mode: FitMode::Live,
            total,
            capacity: total,
            budget,
            supply_budget: budget,
            immediate_budget: budget,
            others,
            grant: None,
            unit: 64 * MIB,
            guarantee: 0,
            cap: None,
            user_cap: None,
            pressure: None,
            allow_critical_veto: true,
        };

        let fixed = StoreReservePolicy {
            kind: StoreReserveKind::Discrete {
                policy: DiscreteCacheReservePolicy::Fixed,
                fixed_reserve: 300 * MIB,
            },
            max_allocation_bytes: total,
        }
        .compute(input);
        assert_eq!(fixed.resident_budget, budget);
        assert_eq!(fixed.elastic_bank_budget, budget - 300 * MIB);

        let wddm = StoreReservePolicy {
            kind: StoreReserveKind::Discrete {
                policy: DiscreteCacheReservePolicy::WddmLocal,
                fixed_reserve: 0,
            },
            max_allocation_bytes: total,
        }
        .compute(input);
        let expected_wddm_resident = budget - wddm_local_resident_reserve(budget);
        let expected_wddm_bank = budget - wddm_local_cache_reserve(budget);
        assert_eq!(wddm.resident_budget, expected_wddm_resident);
        assert_eq!(wddm.elastic_bank_budget, expected_wddm_bank);
    }

    #[test]
    fn discrete_fixed_elastic_headroom_scales_smoothly_across_vram_tiers() {
        assert_eq!(discrete_fixed_elastic_headroom(8 * GIB), 256 * MIB);
        assert_eq!(discrete_fixed_elastic_headroom(12 * GIB), 384 * MIB);
        assert_eq!(discrete_fixed_elastic_headroom(16 * GIB), 512 * MIB);
        assert_eq!(discrete_fixed_elastic_headroom(32 * GIB), 512 * MIB);
        assert_eq!(discrete_fixed_elastic_headroom(512 * MIB), 128 * MIB);
    }

    /// Issue #1006 regression: non-WDDM Linux discrete Vulkan GPUs (e.g. AMD
    /// RX 9070 XT 16 GB with ~17.1 GB capacity and ~1.3 GB desktop `others`)
    /// share `DiscreteCacheReservePolicy::Fixed` (512 MiB bounded headroom)
    /// with Linux discrete CUDA instead of a 3.07 GiB ramp, keeping
    /// `safe_occupancy` at ~15.3 GB instead of ~12.7 GB.
    #[test]
    fn linux_discrete_vulkan_uses_fixed_512mib_headroom_reclaiming_vram() {
        let topology = seismic::fixtures::recorded::rtx3090();
        let vk = topology
            .executors()
            .iter()
            .find(|e| e.backend() == BackendName::Vulkan && !e.is_wddm())
            .expect("Linux discrete Vulkan executor");
        let policy = DiscreteCacheReservePolicy::for_discrete_executor(vk);
        assert_eq!(policy, DiscreteCacheReservePolicy::Fixed);

        let capacity_16g = 16 * GIB; // 17,179,869,184 B (16 GiB RX 9070 XT)
        let others = 1_300_000_000u64; // ~1.3 GB desktop compositor
        let process_budget = capacity_16g - others; // ~15.88 GB
        let reserve = policy.fixed_elastic_reserve(vk, capacity_16g, 0);
        assert_eq!(reserve, 512 * MIB);
        assert_eq!(policy.own_cache_reserve(vk, capacity_16g, 0), 512 * MIB);

        let safe = policy.safe_occupancy(process_budget, reserve);
        assert_eq!(safe, process_budget - 512 * MIB);
        assert!(
            safe > 15_300_000_000,
            "16 GB Linux discrete Vulkan safe_occupancy ({safe}) must reach ~15.3 GB, not ~12.7 GB"
        );
    }

    /// Issue #986: WDDM `static_pre_cache_capacity` / `static_capacity` must
    /// preserve full physical usable VRAM (never applying a fabricated static
    /// `vram / 8` haircut), while `DiscreteCacheReservePolicy::WddmLocal`
    /// still reserves `wddm_local_cache_reserve` for elastic banks.
    #[test]
    fn wddm_local_static_preserves_physical_vram_while_elastic_reserves_cache_headroom() {
        for physical_vram in [
            7_644_119_040u64,
            9_126_805_504,
            16_829_644_800,
            16 * GIB,
            24 * GIB,
            32 * GIB,
        ] {
            let policy = StoreReservePolicy {
                kind: StoreReserveKind::Discrete {
                    policy: DiscreteCacheReservePolicy::WddmLocal,
                    fixed_reserve: 0,
                },
                max_allocation_bytes: physical_vram,
            };
            assert_eq!(
                policy.static_pre_cache_capacity(physical_vram, 64 * GIB, 0),
                physical_vram,
                "WDDM static_pre_cache_capacity must preserve physical usable VRAM ({physical_vram})"
            );
            assert_eq!(
                policy.static_capacity(physical_vram, 64 * GIB, 0),
                physical_vram,
                "WDDM static_capacity must preserve physical usable VRAM ({physical_vram})"
            );
            let mut stable_input = base_input(physical_vram, physical_vram, physical_vram);
            stable_input.mode = FitMode::Stable;
            let h = policy.compute(stable_input);
            assert_eq!(h.resident_budget, physical_vram);
            assert_eq!(
                h.elastic_bank_budget,
                physical_vram - wddm_local_cache_reserve(physical_vram),
                "WddmLocal elastic bank must still reserve wddm_local_cache_reserve"
            );
            let live_h = policy.compute(base_input(physical_vram, physical_vram, physical_vram));
            assert_eq!(
                live_h.resident_budget,
                physical_vram - wddm_local_resident_reserve(physical_vram),
                "WddmLocal live resident_budget must enforce wddm_local_resident_reserve"
            );
            assert_eq!(
                live_h.elastic_bank_budget,
                physical_vram - wddm_local_cache_reserve(physical_vram),
                "WddmLocal live elastic_bank_budget must keep wddm_local_cache_reserve"
            );
        }
    }

    #[test]
    fn wddm_local_live_separates_resident_and_elastic_reserves_without_double_taxing_user_cap() {
        let total = 16 * GIB;
        let dxgi_budget = 14 * GIB + 512 * MIB;
        let phys_resident_safe = dxgi_budget - wddm_local_resident_reserve(dxgi_budget); // 14.0 GiB
        let phys_bank_safe = dxgi_budget - wddm_local_cache_reserve(dxgi_budget); // 13.5 GiB
        let unit = 64 * MIB;
        let policy = StoreReservePolicy {
            kind: StoreReserveKind::Discrete {
                policy: DiscreteCacheReservePolicy::WddmLocal,
                fixed_reserve: 0,
            },
            max_allocation_bytes: total,
        };

        // 1. Live without user_cap: resident uses `wddm_local_resident_reserve`
        //    (512 MiB) while elastic bank retains `wddm_local_cache_reserve` (1 GiB).
        let mut live_input = base_input(total, dxgi_budget, dxgi_budget);
        live_input.unit = unit;
        let uncapped = policy.compute(live_input);
        assert_eq!(uncapped.resident_budget, phys_resident_safe);
        assert_eq!(uncapped.elastic_bank_budget, phys_bank_safe);
        assert_eq!(uncapped.elastic_bank_hold_ceiling, phys_bank_safe);

        // 2. Live with tight `user_cap` (10 GiB < phys_bank_safe = 13.5 GiB):
        //    `resident_budget` is bounded directly by `cap`, and `elastic_bank_budget`
        //    subtracts only `unit` (64 MiB), NEVER a second full 1 GiB reserve.
        let tight_cap = 10 * GIB;
        live_input.user_cap = Some(tight_cap);
        let tight = policy.compute(live_input);
        assert_eq!(tight.resident_budget, tight_cap);
        assert_eq!(tight.elastic_bank_budget, tight_cap - unit);
        assert_eq!(tight.elastic_bank_hold_ceiling, tight_cap - unit);

        // 3. Live with loose `user_cap` (14.25 GiB > phys_resident_safe = 14.0 GiB):
        //    physical WDDM safe ceilings still govern both resident and elastic budgets.
        live_input.user_cap = Some(14 * GIB + 256 * MIB);
        let loose = policy.compute(live_input);
        assert_eq!(loose.resident_budget, phys_resident_safe);
        assert_eq!(loose.elastic_bank_budget, phys_bank_safe);

        // 4. `live_incremental_headroom` matches `compute` under tight `user_cap`
        //    without deducting a second full 1 GiB reserve from `user_cap`.
        let live_room = policy.live_incremental_headroom(LiveIncrementalInput {
            immediate_supply: 0,
            pressure: None,
            allow_pressure_veto: false,
            unit,
            rise: 0,
            allocated: 8 * GIB,
            credited: 0,
            competing_unbacked: 0,
            extra_demand: 0,
            newly_evicted: 0,
            wired_room: None,
            grant: None,
            cap: None,
            user_cap: Some(tight_cap),
            discrete_live: Some((dxgi_budget, dxgi_budget - 8 * GIB)),
        });
        assert_eq!(live_room, (tight_cap - unit) - 8 * GIB);

        // 5. Issue #1054 regression: 6 GiB RTX 3060 laptop (~5.1 GiB = 5.48 GB
        //    idle DXGI.Budget) reserves 384 MiB (not 1024 MiB) for dense
        //    resident admission, preserving ~5.08 GB usable live VRAM instead
        //    of capping the GPU at 4.4 GB.
        let rtx3060_total = 6 * GIB;
        let rtx3060_dxgi = 5_480_000_000u64;
        let rtx3060_policy = StoreReservePolicy {
            kind: StoreReserveKind::Discrete {
                policy: DiscreteCacheReservePolicy::WddmLocal,
                fixed_reserve: 0,
            },
            max_allocation_bytes: rtx3060_total,
        };
        let rtx3060_live = rtx3060_policy.compute(base_input(rtx3060_total, rtx3060_dxgi, rtx3060_dxgi));
        assert_eq!(wddm_local_resident_reserve(rtx3060_dxgi), 384 * MIB);
        assert_eq!(rtx3060_live.resident_budget, rtx3060_dxgi - 384 * MIB);
        assert!(
            rtx3060_live.resident_budget > 5_000_000_000,
            "6 GiB WDDM laptop live resident_budget ({}) must exceed 5.0 GB, not collapse to 4.4 GB (#1054)",
            rtx3060_live.resident_budget
        );
        assert_eq!(
            rtx3060_live.elastic_bank_budget,
            rtx3060_dxgi - wddm_local_cache_reserve(rtx3060_dxgi),
            "elastic bank still keeps full wddm_local_cache_reserve"
        );
    }

    /// Setting a discrete `--vram-max` user cap below physical VRAM (e.g.
    /// `12 GiB` or `8 GiB` on a `24 GiB` card) must still reserve discrete
    /// elastic headroom below `user_cap` so untracked driver/collective pools
    /// do not push total process VRAM past the configured cap.
    #[test]
    fn discrete_user_cap_applies_elastic_reserve_below_cap() {
        let total = 24 * GIB;
        let others = 400 * MIB;
        let budget = total - others;
        let fixed_reserve = discrete_fixed_elastic_headroom(total);

        for cap in [12 * GIB, 8 * GIB] {
            let input = StoreHeadroomInput {
                mode: FitMode::Live,
                total,
                capacity: cap,
                budget,
                supply_budget: budget,
                immediate_budget: budget,
                others,
                grant: None,
                unit: 64 * MIB,
                guarantee: 0,
                cap: None,
                user_cap: Some(cap),
                pressure: None,
                allow_critical_veto: true,
            };
            let h = StoreReservePolicy {
                kind: StoreReserveKind::Discrete {
                    policy: DiscreteCacheReservePolicy::Fixed,
                    fixed_reserve,
                },
                max_allocation_bytes: total,
            }
            .compute(input);
            assert_eq!(h.resident_budget, cap);
            assert!(
                h.elastic_bank_budget <= cap - fixed_reserve,
                "discrete elastic_bank_budget ({}) under user_cap ({cap}) must reserve at least fixed_reserve ({fixed_reserve}) below cap",
                h.elastic_bank_budget
            );
            assert_eq!(h.elastic_bank_hold_ceiling, h.elastic_bank_budget);
        }
    }

    /// Regression for issue #954 (Windows 11 Arc A750, 16 GB RAM, 8 GB VRAM):
    /// `remaining_pinned_os_reserve` must return `0` on Windows WDDM host samples
    /// (`commit_headroom.is_some()`), where shared host-tier allocations are
    /// backed by Windows commit/pagefile and already guarded by
    /// `wddm_non_local_reserve` + `windows_floor`, while preserving #822's full
    /// 2-8 GiB OS working-set reserve on Linux (`commit_headroom.is_none()`).
    #[test]
    fn windows_wddm_host_sample_skips_linux_pinned_os_reserve_while_preserving_linux_822() {
        use std::time::{Duration, Instant};

        let now = Instant::now();
        let mk = |total: u64, applied_floor: u64, commit_headroom: Option<u64>| HostSample {
            at: now,
            page_bytes: 4096,
            total,
            supply: seismic::Supply {
                free_beyond_target: (total / 2) as i64,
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
            pressure: Some(PressureLevel::Normal),
            psi_stall_us: None,
            lag: seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO },
            applied_floor,
            user_reserve: 0,
            user_cap: None,
            commit_headroom,
        };

        // #954: Windows 11 16 GiB RAM + 48.7 GB pagefile commit headroom, 128 MiB windows_floor.
        let win_16g = mk(16 * GIB, 128 * MIB, Some(48_727_157_376));
        assert_eq!(remaining_pinned_os_reserve(&win_16g), 0);
        let win_policy = StoreReservePolicy::host_for_sample(&win_16g, 16 * GIB);
        assert_eq!(win_policy.pinned_reserve(4 * MIB), 4 * MIB);

        // Windows 11 32 GiB / 64 GiB RAM likewise skip Linux's pinned OS reserve.
        assert_eq!(remaining_pinned_os_reserve(&mk(32 * GIB, 256 * MIB, Some(60 * GIB))), 0);
        assert_eq!(remaining_pinned_os_reserve(&mk(64 * GIB, 512 * MIB, Some(80 * GIB))), 0);

        // #822 Linux (commit_headroom == None) keeps exact 8 GiB - 2 GiB = 6 GiB remaining.
        let linux_125g = mk(125 * GIB, 2 * GIB, None);
        assert_eq!(remaining_pinned_os_reserve(&linux_125g), 6 * GIB);
    }

    /// Regression for #961 §6.7 (`@tomzhi` 32 GB Arc B370 with `--ram-max 16G`)
    /// and #355 (24 GB Windows UMA with `memoryLimits.host.maxBytes = 11 GB`):
    /// `UnwiredUnified` must enforce `cache_reserve.min(cap / 4) + unit` below
    /// `user_cap` itself across `compute` (`elastic_bank_budget`,
    /// `elastic_bank_hold_ceiling`) and `live_incremental_headroom` (mirroring
    /// `Discrete`'s `cap_safe`), so spare physical RAM above `user_cap` never
    /// lets the elastic bank pack to 99.8% of `user_cap` and starve prefill or
    /// `HostStaging`.
    #[test]
    fn unwired_unified_user_cap_enforces_cache_reserve_and_unit_below_cap() {
        let unit = 32 * MIB;

        // 1. #961 §6.7: 32 GiB Windows Arc B370 with `--ram-max 16G`.
        let cache_32g = windows_uma_bank_reserve(32 * GIB); // 1 GiB
        let policy_32g = StoreReservePolicy {
            kind: StoreReserveKind::UnwiredUnified {
                cache_reserve: cache_32g,
                reclaim_band: 0,
            },
            max_allocation_bytes: 32 * GIB,
        };
        let mut input_32g = base_input(32 * GIB, 25 * GIB, 22 * GIB);
        input_32g.grant = Some(26 * GIB);
        input_32g.unit = unit;
        input_32g.user_cap = Some(16 * GIB);
        let h_32g = policy_32g.compute(input_32g);
        assert_eq!(h_32g.resident_budget, 16 * GIB);
        assert_eq!(h_32g.elastic_bank_budget, 16 * GIB - cache_32g - unit);
        assert_eq!(h_32g.elastic_bank_hold_ceiling, h_32g.elastic_bank_budget);

        // Live incremental headroom stops elastic bank growth at `16 GiB - cache_reserve - unit`,
        // never packing to 99.8% of 16 GiB even with 6 GiB of OS RAM still free.
        let live_at_edge = LiveIncrementalInput {
            immediate_supply: (6 * GIB) as i64,
            pressure: Some(PressureLevel::Normal),
            allow_pressure_veto: true,
            unit,
            rise: 0,
            allocated: 16 * GIB - cache_32g - unit,
            credited: 0,
            competing_unbacked: 0,
            extra_demand: 0,
            newly_evicted: 0,
            wired_room: None,
            grant: Some(26 * GIB),
            cap: None,
            user_cap: Some(16 * GIB),
            discrete_live: None,
        };
        assert_eq!(policy_32g.live_incremental_headroom(live_at_edge), 0);

        // 2. #355: 24 GiB Windows UMA with `maxBytes = 11 GB` (11,811,160,064 B).
        let cap_11g: u64 = 11_811_160_064;
        let cache_24g = windows_uma_bank_reserve(24 * GIB); // 768 MiB
        let policy_24g = StoreReservePolicy {
            kind: StoreReserveKind::UnwiredUnified {
                cache_reserve: cache_24g,
                reclaim_band: 0,
            },
            max_allocation_bytes: 24 * GIB,
        };
        let mut input_24g = base_input(24 * GIB, 18 * GIB, 16 * GIB);
        input_24g.grant = Some(18 * GIB);
        input_24g.unit = unit;
        input_24g.user_cap = Some(cap_11g);
        let h_24g = policy_24g.compute(input_24g);
        assert_eq!(h_24g.resident_budget, cap_11g);
        assert_eq!(h_24g.elastic_bank_budget, cap_11g - cache_24g - unit);
        assert!(
            cap_11g - h_24g.elastic_bank_budget >= cache_24g + unit,
            "11 GB cap must keep >= cache_reserve + unit free for 32K/64K HostStaging"
        );
    }
}
