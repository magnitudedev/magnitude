//! What a store can give the process and where others' working set lies
//! (design §4.2, §4.3).
//!
//! - **One reading per store** ([`Reading`]): the store's total, its supply
//!   (`free_beyond_target + clean_cache + cold_reclaimable`: bytes the OS
//!   gives without writing anyone's dirty data), on unified Metal its wired
//!   ceiling, on host RAM its paging signals, and the store's lag. Built
//!   from one host sample ([`seismic::HostSample`], which panics naming any
//!   figure it cannot read) or from one device grant. A figure that is not
//!   one (supply past the total) is an invariant violation naming it.
//! - **Supply is attributed** by the journal (`memory::journal`): what the
//!   store may let the process hold is what the sample shows of it beside
//!   the sample's supply, so the process's own release is never new supply
//!   and its own growth never taken twice.
//! - **The boundary** ([`Boundary`]): prevents breaking other apps (sustained
//!   active thrashing under scarcity and OS memory pressure) while allowing
//!   normal OS compression and lazy background page wakeups.
//!   - Others' harm only: the machine's pages in less the process's own,
//!     counted together in one snapshot ([`seismic::Harm`]), judged on the
//!     counters' own clock ([`seismic::Counted`]) and only over spans of at
//!     least the counters' lag, so a share of the process's own that a fold
//!     shows late (Linux memcg's flush) is never read as others'. Where the
//!     OS counts no share of the process's, harm cannot be judged: growth
//!     is bounded by supply and OS pressure there.
//!   - Normal OS compression is not contention: occasional or modest lazy
//!     decompressions/refaults, refaults while immediate free + clean cache
//!     exceeds the host scarcity cushion, and decompressions during exogenous
//!     memory releases (`free` or `room` jumping) set no cap and trigger no
//!     shrink.
//!   - Sustained thrashing under scarcity (`rate >= THRASH_RATE_BPS` across
//!     consecutive judged spans spanning at least `THRASH_CONFIRM_WINDOW`
//!     while immediate free + clean cache sits at or below the scarcity
//!     cushion and others are not freeing memory):
//!     - During an open growth step (`allocated > last.allocated` within
//!       `lag`), marks B at the holding before the step began (`step.from`).
//!     - Outside a growth step, lowers B by the sustained thrash excess, once
//!       per confirmed streak, tightening an existing cap in place without
//!       snapping down to lower held bytes.
//!   - Regrowth past B never clears B to `None` across an unverified cold
//!     overhang:
//!     - Exogenous free release (`held + free` rising above `cap.anchor` by
//!       `min_gain`, invariant under our own shrinks since `-Δheld + Δfree == 0`
//!       and immune to inactive `cold` page re-aging) raises B by that exact
//!       gain, clearing B to `None` only when no unverified cold overhang sits
//!       above the raised ceiling.
//!     - On judged OSes, sustained uninterrupted calm (`CALM_PROBE_BASE` with
//!       exponential backoff per consecutive wall strike) raises B by one
//!       bounded probe increment, never jumping straight to `None`.
//!   - Each OS pressure event (`seismic::PressureEvents`) while pressure is
//!     above `Normal` lowers B by one block (`unit`) per event; if pressure
//!     persists silently under immediate scarcity (`free <= scarcity_threshold`)
//!     without new edge events, `Critical` steps B down every `250 ms` on every
//!     OS, while standing `Warn` steps down every `1 s` only when the OS reports
//!     no harm counters (level-triggered OSes such as Windows
//!     `LowMemoryResourceNotification`). On macOS and judged Linux, standing
//!     `Warn` with `events == 0` never drains cache on its own. B never falls
//!     below committed memory.

use std::time::{Duration, Instant};

/// Derive the sustained paging thrash threshold (bytes/s) from measured
/// volume bandwidth (`volume_bps`): 2% of sustained volume throughput (on a
/// 3.2 GB/s NVMe this is ~64 MB/s; scales proportionally on faster Gen5 NVMe
/// or slower SATA/USB storage). When no volume rate is supplied, falls back
/// to the 64 MiB/s byte-rate floor (independent of OS page granularity so
/// 16 KiB Apple Silicon pages do not inflate the threshold 4x).
fn thrash_rate_bps(volume_bps: Option<f64>, _page_bytes: u64) -> f64 {
    match volume_bps {
        Some(bps) if bps.is_finite() && bps > 0.0 => bps * 0.02,
        _ => (64 * (1 << 20)) as f64,
    }
}

/// Derive the exogenous relief tolerance (bytes) directly from the pool
/// granule `unit` and scarcity band `threshold`: an exogenous memory release
/// must exceed at least one pool granule (or `threshold / 8`).
fn exogenous_relief_tolerance(unit: u64, threshold: u64) -> u64 {
    unit.max(threshold / 8)
}

/// Derive the calm-probe increment (bytes) directly from the pool granule
/// `unit` and scarcity band `threshold`, bounded within `[unit, threshold.max(unit)]`.
fn calm_probe_bytes(unit: u64, threshold: u64) -> u64 {
    unit.max(threshold / 2).min(threshold.max(unit))
}

/// Derive the base uninterrupted calm dwell before probing a standing `Harm`
/// cap upward from the OS counter lag (`lag`), scaling proportionally with
/// counter lag (at least `30 * THRASH_CONFIRM_WINDOW`).
fn calm_probe_base(lag: Duration) -> Duration {
    lag.max(THRASH_CONFIRM_WINDOW).saturating_mul(30)
}

#[cfg(test)]
mod m5_supply_derivation_tests {
    use super::*;

    #[test]
    fn thrash_and_relief_scale_from_volume_and_granule() {
        // 5 GB/s NVMe -> 2% = 100 MB/s; 500 MB/s SATA -> 10 MB/s.
        assert!((thrash_rate_bps(Some(5.0e9), 4096) - 100.0e6).abs() < 1e-6);
        assert!((thrash_rate_bps(Some(500.0e6), 4096) - 10.0e6).abs() < 1e-6);
        // Byte tolerances scale with pool granule `unit` and scarcity `threshold`.
        let unit = 16 << 20;
        let threshold = 512 << 20;
        assert_eq!(exogenous_relief_tolerance(unit, threshold), threshold / 8);
        assert_eq!(calm_probe_bytes(unit, threshold), threshold / 2);
        // Small threshold never shrinks below one pool granule `unit`.
        assert_eq!(exogenous_relief_tolerance(unit, 8 << 20), unit);
        assert_eq!(calm_probe_bytes(unit, 8 << 20), unit);
    }

    #[test]
    fn wddm_local_cache_reserve_is_monotone_continuous_and_bounded() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        // 6-8 GiB WDDM GPU (~5-7.2 GiB DXGI budget): full 1024 MiB VidMm headroom
        // so StateStore/module-code allocations never trigger WDDM paging stalls.
        assert_eq!(wddm_local_cache_reserve(6 * GIB), 1024 * MIB);
        assert_eq!(wddm_local_cache_reserve(7_200 * MIB), 1024 * MIB);
        assert_eq!(wddm_local_cache_reserve(8 * GIB), 1024 * MIB);
        // 16-32 GiB WDDM desktop GPU: capped at 1024 MiB (1 GiB).
        let dxgi_16g = 14_720_000_000u64;
        assert_eq!(wddm_local_cache_reserve(dxgi_16g), 1024 * MIB);
        assert_eq!(wddm_local_cache_reserve(16 * GIB), 1024 * MIB);
        assert_eq!(wddm_local_cache_reserve(24 * GIB), 1024 * MIB);
        assert_eq!(wddm_local_cache_reserve(32 * GIB), 1024 * MIB);
        // Tiny <=4 GiB adapter scales proportionally (25% of process_budget) and never underflows.
        assert_eq!(wddm_local_cache_reserve(2 * GIB), 512 * MIB);
        assert_eq!(wddm_local_cache_reserve(256 * MIB), 64 * MIB);

        // Continuity & monotonicity across clamping boundaries (512 MiB, 8 GiB, 16 GiB).
        let samples = [
            0,
            256 * MIB,
            512 * MIB - 1,
            512 * MIB,
            512 * MIB + 1,
            8 * GIB - 1,
            8 * GIB,
            8 * GIB + 1,
            12 * GIB,
            16 * GIB - 1,
            16 * GIB,
            16 * GIB + 1,
            24 * GIB,
        ];
        for pair in samples.windows(2) {
            let (lo, hi) = (pair[0], pair[1]);
            let r_lo = wddm_local_cache_reserve(lo);
            let r_hi = wddm_local_cache_reserve(hi);
            assert!(r_lo <= r_hi, "reserve must be non-decreasing across {lo} -> {hi}");
            assert!(
                lo - r_lo <= hi - r_hi,
                "safe occupancy must be non-decreasing across {lo} -> {hi}"
            );
        }

        // Issue #413 regression: WddmLocal must NOT double-count `others` already
        // deducted from DXGI.Budget.
        let total_16g = 16 * GIB;
        let others_wddm = 2_104_365_056u64;
        let dxgi_budget = total_16g - others_wddm;
        let wddm_safe = DiscreteCacheReservePolicy::WddmLocal.safe_occupancy(dxgi_budget, 0);
        assert_eq!(wddm_safe, dxgi_budget - wddm_local_cache_reserve(dxgi_budget));
        assert!(
            wddm_safe >= 13_900_000_000,
            "WddmLocal ({wddm_safe}) must keep ~1 GiB reserve below DXGI.Budget without double-counting others"
        );
    }

    #[test]
    fn wddm_local_resident_reserve_is_monotone_continuous_and_bounded_by_cache_reserve() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        assert_eq!(wddm_local_resident_reserve(5 * GIB), 384 * MIB);
        assert_eq!(wddm_local_resident_reserve(6 * GIB), 384 * MIB);
        assert_eq!(wddm_local_resident_reserve(7 * GIB), 448 * MIB);
        assert_eq!(wddm_local_resident_reserve(8 * GIB), 512 * MIB);
        assert_eq!(wddm_local_resident_reserve(16 * GIB), 512 * MIB);
        assert_eq!(wddm_local_resident_reserve(24 * GIB), 512 * MIB);
        assert_eq!(wddm_local_resident_reserve(1 * GIB), 256 * MIB);

        let samples = [
            0,
            256 * MIB,
            1536 * MIB - 1,
            1536 * MIB,
            1536 * MIB + 1,
            5 * GIB,
            6 * GIB - 1,
            6 * GIB,
            6 * GIB + 1,
            7 * GIB,
            8 * GIB - 1,
            8 * GIB,
            8 * GIB + 1,
            16 * GIB,
            24 * GIB,
        ];
        for &b in &samples {
            assert!(
                wddm_local_resident_reserve(b) <= wddm_local_cache_reserve(b),
                "wddm_local_resident_reserve({b}) must never exceed wddm_local_cache_reserve({b})"
            );
        }
        for pair in samples.windows(2) {
            let (lo, hi) = (pair[0], pair[1]);
            let r_lo = wddm_local_resident_reserve(lo);
            let r_hi = wddm_local_resident_reserve(hi);
            assert!(r_lo <= r_hi, "resident reserve must be non-decreasing across {lo} -> {hi}");
            assert!(
                lo - r_lo <= hi - r_hi,
                "resident safe occupancy must be non-decreasing across {lo} -> {hi}"
            );
        }
    }
}

/// Minimum elapsed time across consecutive thrashing spans (>= 2 spans) before
/// confirming contention so a single tab switch or process exit never locks `cap`.
const THRASH_CONFIRM_WINDOW: Duration = Duration::from_secs(1);

/// Dwell intervals before a standing OS pressure level with no edge events
/// steps `cap` down by one block (`unit`).
const STANDING_WARN_DWELL: Duration = Duration::from_secs(1);
const STANDING_CRITICAL_DWELL: Duration = Duration::from_millis(250);

/// Maximum exponential-backoff shift (`2^4 = 16x`) across consecutive probe strikes.
const CALM_PROBE_MAX_SHIFT: u32 = 4;

pub use super::headroom::DiscreteCacheReservePolicy;
#[cfg(any(target_os = "windows", test))]
pub(crate) use super::headroom::windows_uma_bank_reserve;
#[cfg(test)]
pub(crate) use super::headroom::{discrete_fixed_elastic_headroom, parse_linux_uma_reserve};
pub(crate) use super::headroom::{
    remaining_pinned_os_reserve, scarcity_threshold, static_os_ram_usable,
    unified_gpu_bank_reserve, wddm_local_cache_reserve, wddm_local_resident_reserve,
};

/// One store's figures at one sample: the ledger's one OS input
/// ([`super::ledger::Ledger::read`]). Fields are private: `supply ≤ total`
/// holds by construction.
#[derive(Clone, Copy, Debug)]
pub struct Reading {
    total: u64,
    /// OS-unmanaged device-dedicated bytes folded into `total` via
    /// [`Self::with_dedicated`] / [`Self::with_dedicated_free`] (e.g. Windows
    /// DXGI BIOS/VGM carve-out on AMD/Intel APUs); `0` everywhere else.
    dedicated: u64,
    /// Unallocated portion of [`Self::dedicated`] folded into
    /// `supply.free_beyond_target` (bounded by live device-local Vulkan heap
    /// headroom and OS virtual commit headroom so already-allocated,
    /// `dwm.exe`-occupied, or commit-unbacked dedicated VRAM is never
    /// double-counted as free supply).
    dedicated_free: u64,
    /// Immediate non-swapping OS-managed host RAM supply (`free_beyond_target
    /// + clean_cache`) captured BEFORE [`Self::with_dedicated_free`] folds in
    /// OS-unmanaged BIOS-dedicated VRAM; `0` on non-host device stores.
    os_immediate_supply: i64,
    /// Remaining OS virtual commit headroom (`HostSample::commit_headroom`) on
    /// platforms where GPU allocations consume host virtual commit 1:1
    /// (Windows WDDM); `None` on Linux/macOS and non-host device stores.
    commit_headroom: Option<u64>,
    supply: seismic::Supply,
    /// The OS's active reclaim band above the floor already subtracted from
    /// `supply.free_beyond_target` (`0` on non-host device stores).
    reclaim_band: u64,
    /// Remaining OS working-set reserve preserved in immediate supply for
    /// unreclaimable pinned host allocations ([`remaining_pinned_os_reserve`],
    /// `0` on non-host device stores).
    pinned_os_reserve: u64,
    /// Structural static usable capacity for pinned host staging
    /// ([`static_os_ram_usable`], or `total` bounded by `user_cap` on device
    /// stores).
    pinned_capacity: u64,
    /// Elastic-cache-only headroom reserved below `budget()` on discrete device
    /// stores (CUDA primary-context and Vulkan ReBAR upload/driver headroom);
    /// `0` on host stores. Never subtracted from `budget()` or resident
    /// admission `room()`.
    cache_reserve: u64,
    /// Elastic VRAM cache reserve policy for discrete device stores
    /// (`Fixed` or `WddmLocal`).
    reserve_policy: DiscreteCacheReservePolicy,
    /// Whether this reading represents an unwired unified GPU host store
    /// (`Reading::host_limit` / `Reading::host_budget`), keeping
    /// `StoreReserveKind::UnwiredUnified` structural even when `reclaim_band == 0`
    /// without misclassifying `Reading::unified` (`DeviceGrant::Wired`) when
    /// `sample.wired` is absent (#492).
    unwired_uma: bool,
    /// A unified device's grant over host RAM (§4.3).
    grant: Option<HostGrant>,
    /// Largest single-heap admissible room reported by a multi-heap unified
    /// device grant (`Grant::max_block_left`), bounding runtime single-block
    /// incremental growth so `derived::derive` agrees with `device_bank_guard`
    /// under cross-heap fragmentation.
    max_block_left: Option<u64>,
    /// Host RAM's paging signals, where the store is host RAM.
    paging: Option<Paging>,
    /// The process's anonymous bytes the OS holds outside RAM, where the
    /// store is host RAM and the OS reports them
    /// ([`seismic::HostSample::own_reclaimed`]).
    own_reclaimed: Option<seismic::OwnReclaimed>,
    /// Hard ceiling on bytes Magnitude itself may hold in this store
    /// (`MemoryLimits::max_bytes`). Never shifts `used = total - supply`.
    user_cap: Option<u64>,
    lag: seismic::Lag,
}

/// What a unified device grants the process of host RAM, where a backend
/// or OS limit bounds it beside host RAM's supply (§4.3).
#[derive(Clone, Copy, Debug)]
pub(crate) enum HostGrant {
    /// macOS Metal's kernel wired ceiling and current wire count, optionally
    /// paired with the live working-set headroom reported by the device
    /// (`recommendedMaxWorkingSetSize - currentAllocatedSize`) so uncharged
    /// Metal resources (pipelines, command buffers, driver heaps) never hide
    /// from the wired ceiling.
    Wired { ceiling: Ceiling, left: Option<u64> },
    /// A static byte ceiling on device-accessible host RAM (unified CUDA's
    /// total or usable memory).
    Limit(u64),
    /// A Vulkan heap budget on host RAM: `left` bytes still granted beyond
    /// current heap usage, bounded by `capacity`.
    Budget { capacity: u64, left: u64 },
}

/// The system's wired ceiling and what is wired now, the process's
/// included, at the instant `wire_count` was sampled, together with the
/// OS-derived baseline execution reserve (`sample.reclaim_band`, i.e. macOS
/// `vm_page_background_target - free_target`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ceiling {
    pub(crate) limit: u64,
    pub(crate) wired: u64,
    pub(crate) reserve: u64,
    pub(crate) at: Instant,
}

impl Ceiling {
    /// OS-derived baseline execution headroom reserved below Metal's wired
    /// working-set ceiling (`sample.reclaim_band`, bounded by `limit`).
    /// During active execution, `Ledger` additionally tracks the live Metal
    /// driver/command-buffer delta (`currentAllocatedSize - Pool::allocated`)
    /// and takes the maximum of both without double-counting.
    pub(crate) fn execution_reserve(&self) -> u64 {
        self.reserve.min(self.limit)
    }
}

/// Host RAM's counters at a sample, as of when they show the machine
/// (`counted`): cumulative pages brought in, the machine's and the
/// process's own, of `page_bytes` each, where the OS counts the process's
/// share; others' cold anonymous bytes ([`others_cold`]); and the OS's
/// pressure level, where it reports one.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Paging {
    pub(crate) harm: Option<seismic::Harm>,
    pub(crate) page_bytes: u64,
    pub(crate) cold: u64,
    /// The process's own cold bytes, where the OS counts them: what the
    /// ledger leaves out of cold supply (`memory::ledger`).
    pub(crate) own_cold: Option<u64>,
    /// Physical RAM bytes currently freed by OS anonymous compression/swap-out
    /// (`seismic::HostSample::evicted_anon`).
    pub(crate) evicted_anon: u64,
    /// Bytes written to disk swap (`seismic::HostSample::swap_used`), excluding
    /// in-RAM macOS compressor segments.
    pub(crate) swap_used: u64,
    pub(crate) pressure: Option<seismic::PressureLevel>,
    pub(crate) counted: seismic::Counted,
}

impl Reading {
    /// Host RAM's reading from `sample`.
    ///
    /// # Panics
    /// Where the sample's supply exceeds its total: no reading.
    pub fn host(sample: &seismic::HostSample) -> Self {
        let supply = sample.supply.total();
        assert!(supply <= sample.total, "invariant violated: host RAM's supply reads {supply} of {} total", sample.total);
        let clean = i64::try_from(sample.supply.clean_cache).expect("a store's bytes fit i64");
        let os_immediate_supply = sample.supply.free_beyond_target.saturating_add(clean);
        Self {
            total: sample.total,
            dedicated: 0,
            dedicated_free: 0,
            os_immediate_supply,
            commit_headroom: sample.commit_headroom,
            supply: sample.supply,
            reclaim_band: sample.reclaim_band,
            pinned_os_reserve: remaining_pinned_os_reserve(sample),
            pinned_capacity: static_os_ram_usable(sample.total, sample.user_reserve, sample.user_cap),
            cache_reserve: 0,
            reserve_policy: DiscreteCacheReservePolicy::Fixed,
            unwired_uma: false,
            grant: None,
            max_block_left: None,
            paging: Some(Paging {
                harm: sample.harm,
                page_bytes: sample.page_bytes,
                cold: others_cold(sample),
                own_cold: sample.cold.own,
                evicted_anon: sample.evicted_anon,
                swap_used: sample.swap_used,
                pressure: sample.pressure,
                counted: sample.counted,
            }),
            own_reclaimed: sample.own_reclaimed,
            user_cap: sample.user_cap,
            lag: sample.lag,
        }
    }

    /// Unified Metal's reading from `sample`: host RAM's, its grant bounded
    /// by `working_set`, the device's `recommendedMaxWorkingSetSize`. On
    /// Apple silicon the bound is the wired ceiling: the wired limit set
    /// ([`seismic::WiredLimit::Set`]) within `working_set`, or the OS's
    /// default, which `working_set` reports
    /// ([`seismic::WiredLimit::OsDefault`]). Where the GPU wires no host RAM
    /// (the sample has no wired figures: an Intel Mac's integrated GPU, no
    /// IOGPU stack), `working_set` alone bounds it, a static ceiling within
    /// host RAM's supply. Its release lag is the host's, none: a pool
    /// block's buffer is made purgeable-Empty before it is released, which
    /// discards its pages in that call, so the free shows at once.
    pub fn unified(sample: &seismic::HostSample, working_set: u64) -> Self {
        Self::unified_with_left(sample, working_set, None)
    }

    /// [`Self::unified`] with the live device working-set headroom `left`
    /// (`recommendedMaxWorkingSetSize - currentAllocatedSize`), when sampled
    /// from an opened Metal device.
    pub fn unified_with_left(sample: &seismic::HostSample, working_set: u64, left: Option<u64>) -> Self {
        let grant = match sample.wired {
            Some(wired) => {
                let limit = match wired.limit {
                    seismic::WiredLimit::OsDefault => working_set,
                    seismic::WiredLimit::Set(bytes) => bytes.min(working_set),
                };
                HostGrant::Wired {
                    ceiling: Ceiling {
                        limit,
                        wired: wired.wire_count,
                        reserve: sample.reclaim_band.min(limit),
                        at: wired.at,
                    },
                    left: left.map(|left| left.min(working_set)),
                }
            }
            None => match left {
                Some(left) => HostGrant::Budget { capacity: working_set, left: left.min(working_set) },
                None => HostGrant::Limit(working_set),
            },
        };
        Self { grant: Some(grant), ..Self::host(sample) }
    }

    /// Unified host RAM bounded by a static device ceiling `limit` (unified
    /// CUDA's total or usable memory on Linux or Windows).
    pub fn host_limit(sample: &seismic::HostSample, limit: u64) -> Self {
        let mut reading = Self { unwired_uma: true, grant: Some(HostGrant::Limit(limit)), ..Self::host(sample) };
        reading.cache_reserve = unified_gpu_bank_reserve(sample.reclaim_band, sample.page_bytes, sample.total);
        reading
    }

    /// Unified host RAM bounded by a Vulkan heap budget (`left` left of
    /// `capacity` after current heap usage, reconciled in step with the
    /// driver's own memory).
    ///
    /// # Panics
    /// Where the grant leaves more than `capacity`.
    pub fn host_budget(sample: &seismic::HostSample, capacity: u64, left: u64) -> Self {
        assert!(left <= capacity, "invariant violated: a host-memory device grant leaves {left} of its {capacity} bytes");
        let mut reading = Self { unwired_uma: true, grant: Some(HostGrant::Budget { capacity, left }), ..Self::host(sample) };
        reading.cache_reserve = unified_gpu_bank_reserve(sample.reclaim_band, sample.page_bytes, sample.total);
        reading
    }

    /// Add `dedicated` bytes of OS-unmanaged device-dedicated memory (e.g.
    /// Windows DXGI `DedicatedVideoMemory` on an integrated GPU whose placement
    /// spans `[DeviceMemory(dedicated), HostRam(beyond)]`) to this unified
    /// host reading's total, and fold only the unused portion into immediate
    /// free supply (`dedicated.min(left)` when bounded by a live
    /// [`HostGrant::Budget`], or `dedicated` when no live budget exists).
    pub fn with_dedicated(self, dedicated: u64) -> Self {
        let dedicated_free = match self.grant {
            Some(HostGrant::Budget { left, .. }) => dedicated.min(left),
            _ => dedicated,
        };
        self.with_dedicated_free(dedicated, dedicated_free)
    }

    /// Like [`Self::with_dedicated`], specifying the exact live unused portion
    /// `dedicated_free` (clamped to `dedicated`) of the OS-unmanaged dedicated
    /// carve-out (e.g. `dedicated.min(device_local_left)` on 2-heap Windows
    /// Vulkan APUs). Keeps `total = os_ram + dedicated` constant while adding
    /// only genuinely free dedicated VRAM to `supply.free_beyond_target`,
    /// bounded by `self.commit_headroom` on Windows WDDM (where every
    /// `vkAllocateMemory` / `cuMemAlloc` in BIOS-dedicated VRAM still consumes
    /// Windows virtual commit 1:1), so already-allocated dedicated VRAM,
    /// competing `dwm.exe` occupancy, and exhausted Windows virtual commit are
    /// never erased into `others == 0` or phantom `immediate_supply`.
    pub fn with_dedicated_free(mut self, dedicated: u64, dedicated_free: u64) -> Self {
        if dedicated > 0 {
            let max_add = match self.commit_headroom {
                Some(commit) => {
                    let os_imm = i128::from(self.supply.free_beyond_target)
                        + i128::from(self.supply.clean_cache);
                    let os_pos = u64::try_from(os_imm.max(0)).unwrap_or(u64::MAX);
                    commit.saturating_sub(os_pos)
                }
                None => u64::MAX,
            };
            let free = dedicated_free.min(dedicated).min(max_add);
            self.dedicated = self.dedicated.saturating_add(dedicated);
            self.dedicated_free = self.dedicated_free.saturating_add(free);
            self.total = self.total.saturating_add(dedicated);
            let add = i64::try_from(free).expect("dedicated memory fits i64");
            self.supply.free_beyond_target = self.supply.free_beyond_target.saturating_add(add);
            if matches!(self.grant, Some(HostGrant::Limit(_) | HostGrant::Budget { .. })) {
                self.cache_reserve = self
                    .cache_reserve
                    .max(unified_gpu_bank_reserve(self.reclaim_band, 0, self.total));
            }
        }
        self
    }

    pub(crate) fn dedicated(&self) -> u64 {
        self.dedicated
    }

    pub(crate) fn dedicated_free(&self) -> u64 {
        self.dedicated_free
    }

    /// Attach the largest single-heap admissible block headroom from a live
    /// multi-heap unified device grant (`Grant::max_block_left`).
    pub fn with_max_block_left(mut self, max_block_left: Option<u64>) -> Self {
        self.max_block_left = max_block_left;
        self
    }

    pub(crate) fn max_block_left(&self) -> Option<u64> {
        self.max_block_left
    }

    /// Immediate non-swapping OS-managed host RAM supply before folding in any
    /// OS-unmanaged BIOS-dedicated VRAM carve-out.
    pub(crate) fn os_immediate_supply(&self) -> i64 {
        self.os_immediate_supply
    }

    /// A device store's reading: `free` of `capacity` its grant leaves
    /// (CUDA's free, Vulkan's budget less usage), its changes showing after
    /// `lag` (the device's, held by the machine's assessment).
    ///
    /// # Panics
    /// Where the grant leaves more than the store's capacity.
    pub fn device(capacity: u64, free: u64, lag: seismic::Lag) -> Self {
        Self::device_with_limits(capacity, free, lag, seismic::StoreMemoryLimit::default())
    }

    /// A discrete device store's reading with configured `limit`
    /// (`reserve_bytes` shifts both `total` and signed `free_beyond_target`
    /// equally so `used = total - supply` stays exact; `max_bytes` sets
    /// `user_cap` without shifting `used`).
    ///
    /// # Panics
    /// Where the grant leaves more than the store's physical capacity.
    pub fn device_with_limits(
        physical_capacity: u64,
        raw_free: u64,
        lag: seismic::Lag,
        limit: seismic::StoreMemoryLimit,
    ) -> Self {
        assert!(
            raw_free <= physical_capacity,
            "invariant violated: a device's grant leaves {raw_free} of its {physical_capacity} bytes"
        );
        let reserve = limit.reserve_bytes.unwrap_or(0).min(physical_capacity);
        let total = physical_capacity.saturating_sub(reserve);
        let free_beyond_target = (i128::from(raw_free) - i128::from(reserve))
            .clamp(i128::from(i64::MIN), i128::from(i64::MAX)) as i64;
        let supply = seismic::Supply {
            free_beyond_target,
            clean_cache: 0,
            cold_reclaimable: 0,
        };
        Self {
            total,
            dedicated: 0,
            dedicated_free: 0,
            os_immediate_supply: 0,
            commit_headroom: None,
            supply,
            reclaim_band: 0,
            pinned_os_reserve: 0,
            pinned_capacity: limit.max_bytes.map_or(total, |cap| total.min(cap)),
            cache_reserve: 0,
            reserve_policy: DiscreteCacheReservePolicy::Fixed,
            unwired_uma: false,
            grant: None,
            max_block_left: None,
            paging: None,
            own_reclaimed: None,
            user_cap: limit.max_bytes,
            lag,
        }
    }

    pub(crate) fn user_cap(&self) -> Option<u64> {
        self.user_cap
    }

    /// Attach an elastic-cache-only headroom reserve to a discrete device
    /// reading (never subtracted from `budget()` or resident admission).
    pub fn with_cache_reserve(mut self, reserve: u64) -> Self {
        self.cache_reserve = reserve.min(self.total);
        self
    }

    /// Attach an elastic VRAM cache reserve policy to a discrete device reading
    /// (`DiscreteCacheReservePolicy::Fixed` or `WddmLocal`).
    pub fn with_reserve_policy(mut self, policy: DiscreteCacheReservePolicy) -> Self {
        self.reserve_policy = policy;
        self
    }

    /// Elastic-cache-only headroom reserved below `budget()`:
    /// - explicit device reserve attached via [`Self::with_cache_reserve`]
    ///   (e.g. discrete CUDA measured primary-context overhead), or
    /// - OS-derived UMA compaction/reclaim reserve populated by
    ///   [`Self::host_limit`] / [`Self::host_budget`] via
    ///   [`unified_gpu_bank_reserve`].
    ///
    /// Never subtracted from `budget()` or resident admission `room()`, and
    /// never excludes `cold_reclaimable`.
    pub(crate) fn cache_reserve(&self) -> u64 {
        self.cache_reserve
    }

    pub fn total(&self) -> u64 {
        self.total
    }

    /// The store's structural capacity: the most bytes it could grant the
    /// process beside nothing else, bounding a load's growth ceiling
    /// (`PlanningRoom::capacity`) independently of momentary free supply.
    /// On unified Metal (`HostGrant::Wired`), excludes
    /// [`Ceiling::execution_reserve`] so structural capacity agrees with live
    /// `Read::grant` and static assessment (`MemoryBudget::stable`).
    pub fn capacity(&self) -> u64 {
        let base = match self.grant {
            Some(HostGrant::Wired { ceiling, .. }) => {
                self.total.min(ceiling.limit).saturating_sub(ceiling.execution_reserve())
            }
            Some(HostGrant::Limit(limit)) => self.total.min(limit),
            Some(HostGrant::Budget { capacity, .. }) => self.total.min(capacity),
            None => self.total,
        };
        self.user_cap.map_or(base, |cap| base.min(cap))
    }

    pub(crate) fn supply(&self) -> seismic::Supply {
        self.supply
    }

    pub(crate) fn reclaim_band(&self) -> u64 {
        self.reclaim_band
    }

    pub(crate) fn pinned_capacity(&self) -> u64 {
        self.pinned_capacity
    }

    pub(crate) fn grant(&self) -> Option<HostGrant> {
        self.grant
    }

    pub(crate) fn ceiling(&self) -> Option<Ceiling> {
        match self.grant {
            Some(HostGrant::Wired { ceiling, .. }) => Some(ceiling),
            _ => None,
        }
    }

    pub(crate) fn paging(&self) -> Option<Paging> {
        self.paging
    }

    /// The process's anonymous bytes the OS holds outside RAM, compressed
    /// or swapped, where it reports them: none for a device store.
    pub(crate) fn own_reclaimed(&self) -> Option<seismic::OwnReclaimed> {
        self.own_reclaimed
    }

    /// The clean cache that is supply: all clean, unmapped, non-dirty file
    /// cache reported by the OS (`Supply::clean_cache`). Even in a shared
    /// Linux cgroup without PSI (`harm: None, pressure: None`), clean file
    /// cache (such as freshly read GGUF model pages) is immediately
    /// reclaimable by the kernel without writing dirty pages or swapping
    /// anonymous working sets, while swap-backed `cold_reclaimable` remains
    /// excluded when `harm` is unavailable (#418).
    pub(crate) fn clean_cache_supply(&self) -> u64 {
        self.supply.clean_cache
    }

    /// Immediate non-swapping supply: free pages beyond the OS target plus
    /// monitored clean file cache, never counting swap/compressor-backed
    /// `cold_reclaimable` pages. Signed because `free_beyond_target` may be
    /// negative when the OS has dipped below its target.
    pub(crate) fn immediate_supply(&self) -> i64 {
        let clean = i64::try_from(self.clean_cache_supply()).expect("a store's bytes fit i64");
        self.supply.free_beyond_target.saturating_add(clean)
    }

    /// Structural and OS reserve policy profile of this reading, feeding the
    /// single-owner headroom calculator in [`super::headroom`].
    pub(crate) fn reserve_policy_spec(
        &self,
        max_allocation_bytes: u64,
    ) -> super::headroom::StoreReservePolicy {
        use super::headroom::{StoreReserveKind, StoreReservePolicy};
        let kind = match (self.grant, self.paging) {
            (Some(HostGrant::Wired { ceiling, .. }), _) => StoreReserveKind::WiredUnified {
                reclaim_band: self.reclaim_band,
                wired_limit: ceiling.limit,
            },
            (Some(HostGrant::Limit(_) | HostGrant::Budget { .. }), Some(_))
                if self.unwired_uma || self.cache_reserve > 0 =>
            {
                StoreReserveKind::UnwiredUnified {
                    cache_reserve: self.cache_reserve,
                    reclaim_band: self.reclaim_band,
                }
            }
            (_, Some(_)) => StoreReserveKind::Host {
                reclaim_band: self.reclaim_band,
                pinned_os_reserve: self.pinned_os_reserve,
            },
            (_, None) => StoreReserveKind::Discrete {
                policy: self.reserve_policy,
                fixed_reserve: self.cache_reserve,
            },
        };
        StoreReservePolicy {
            kind,
            max_allocation_bytes,
        }
    }

    /// OS/container reserve that unreclaimable pinned host allocations must
    /// leave untouched in immediate supply (`free_beyond_target + clean_cache`)
    /// beside `guarantee`: [`scarcity_threshold`] with `others_step = 0`
    /// (`reclaim_band + unit`) on host stores, and `0` on non-host device
    /// stores. [`Self::pinned_headroom`] and `Estimate::pinned_room` subtract
    /// `guarantee` (`others_step`) separately so total preserved immediate
    /// supply equals `scarcity_threshold(reclaim_band, unit, guarantee)`
    /// without double-counting `guarantee`.
    pub(crate) fn pinned_reserve(&self, unit: u64) -> u64 {
        self.reserve_policy_spec(u64::MAX).pinned_reserve(unit)
    }

    /// Live pinned-host headroom in bytes beyond the OS/container reserve
    /// ([`Self::pinned_reserve`]) and `guarantee` (others' rise):
    /// `max(0, immediate_supply - pinned_reserve(unit) - guarantee)`.
    ///
    /// Delegates to the single-owner [`super::headroom::StoreReservePolicy`].
    #[cfg(test)]
    pub(crate) fn pinned_headroom(&self, guarantee: u64, unit: u64) -> u64 {
        let immediate_budget =
            u64::try_from(self.immediate_supply().max(0)).expect("a store's bytes fit u64");
        self.reserve_policy_spec(u64::MAX)
            .compute(super::headroom::StoreHeadroomInput {
                mode: crate::platform::FitMode::Live,
                total: self.total,
                capacity: self.capacity(),
                budget: immediate_budget,
                supply_budget: immediate_budget,
                immediate_budget,
                others: 0,
                grant: None,
                unit,
                guarantee,
                cap: None,
                user_cap: self.user_cap,
                pressure: self.paging.and_then(|p| p.pressure),
                allow_critical_veto: false,
            })
            .pinned_budget
            .saturating_sub(guarantee)
    }

    pub fn lag(&self) -> seismic::Lag {
        self.lag
    }
}

/// Others' cold anonymous bytes in `sample`: the machine's less the
/// process's own, where the OS gives that (Linux, a cgroup v2 of the
/// process alone). The two are read apart (the cgroup's `memory.stat`,
/// flushed lazily, and the machine's `/proc/meminfo`), and on a host where
/// the process holds nearly every inactive page its own may read past the
/// machine's by the skew: others' then count none, the least they can be.
/// That gives no cold supply, and as regrowth evidence (below) it can
/// mislead by one step at most, as any wrong evidence can.
///
/// Where the OS gives no own share (macOS, Windows, a shared cgroup) the
/// figure is the machine's and includes the process's own cold pages: any
/// of its pageable bytes (CPU buffers, host blocks, a discrete device's
/// host tier, on unified Metal what lies outside the residency set). Such
/// cold bytes are never supply (`memory::ledger`'s `cold_supply`, which
/// counts none while the process holds pageable memory there), and serve
/// only as regrowth evidence past B, which needs a rise of a whole step's
/// bytes (11-11 §4.2): a rise of the process's own aging read as others'
/// admits at most one step, whose harm sets B again, one step's faults,
/// the bound the rule already pays for wrong evidence.
fn others_cold(sample: &seismic::HostSample) -> u64 {
    match sample.cold.own {
        Some(own) => sample.cold.machine.saturating_sub(own),
        None => sample.cold.machine,
    }
}

/// A store's boundary state, fed one reading at a time ([`Self::observe`]).
#[derive(Clone, Debug, Default)]
pub(crate) struct Boundary {
    last: Option<Point>,
    /// Whether at least one non-growing stretch has spanned the counters' lag.
    judged: bool,
    quiet_since: Option<Instant>,
    step: Option<Step>,
    /// Consecutive scarce spans above `THRASH_RATE_BPS` without exogenous relief.
    thrash: Option<ThrashStreak>,
    cap: Option<Cap>,
    /// Sustained thrash excess past threshold at the latest reading, with no
    /// growth step open.
    harmed: Option<u64>,
    /// The OS's pressure level at the latest reading, where it is set.
    level: Option<seismic::PressureLevel>,
    /// Whether immediate free supply sat at or below the scarcity threshold
    /// at the latest reading.
    scarce: bool,
    /// Latest observed `evicted_anon` on the live clock (updated every reading,
    /// not only across `lag`-gated counter spans) so live compressor/swap
    /// growth triggers standing `Warn` dwell immediately inside a 1 s
    /// `host_statistics64` cache window (#383).
    last_evicted_anon: Option<u64>,
    /// When standing pressure began (or last stepped `cap` downward).
    pressure_at: Option<Instant>,
    /// The level when a pressure event or standing dwell step triggered at this reading.
    pressed: Option<seismic::PressureLevel>,
    /// The OS counts no share of the process's in the machine's harm:
    /// supply and OS pressure bound growth there.
    unjudged: bool,
    /// What the process has committed at the latest reading: B never falls
    /// below it, so a boundary sheds cache alone and never the floor the
    /// load serves with.
    committed: u64,
    /// Optional measured backing volume bandwidth (bytes/s) used to scale the
    /// paging thrash threshold proportionally to device I/O speed.
    volume_bps: Option<f64>,
}

/// What one reading gives the boundary.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Observed {
    pub(crate) paging: Paging,
    /// The live sample timestamp (distinct from `paging.counted.at`, which on
    /// macOS stays cached for up to 1 s inside `host_statistics64`).
    pub(crate) live_at: Instant,
    /// The OS's active reclaim band above the floor already subtracted from
    /// `free_beyond_target`.
    pub(crate) reclaim_band: u64,
    /// Competing-process allocation step measured by the ledger (`guarantee`).
    pub(crate) others_step: u64,
    /// What the process had physically allocated as the counters show it (at
    /// `paging.counted.at`): what physical growth steps are judged against.
    pub(crate) allocated: u64,
    /// What the process has physically allocated live at `live_at`: opens a
    /// growth step immediately even while `paging.counted.at` sits inside a
    /// stale 1 s counter cache window.
    pub(crate) live_allocated: u64,
    /// What the process holds in the ledger (`committed + cache + shed`):
    /// the unit that `cap` bounds across `import_room`, admission, and shortage.
    pub(crate) held: u64,
    /// What the process held and the supply beside it: what only others'
    /// changes move.
    pub(crate) room: u64,
    /// Immediate supply beside the process (free pages beyond target and clean
    /// file cache): bytes the OS can hand out without compressing anonymous
    /// working sets.
    pub(crate) free: u64,
    /// What one pressure event lowers B by: one block of the store's pool,
    /// the unit a shrink returns to the OS, of the cache there is.
    pub(crate) unit: u64,
    /// The pressure events the OS delivered (`seismic::PressureEvents`)
    /// that no reading of the store has taken yet
    /// (`memory::ledger::Ledger::watch_pressure`).
    pub(crate) events: u64,
    /// What the process has committed: the least B may be.
    pub(crate) committed: u64,
}

#[derive(Clone, Copy, Debug)]
struct Point {
    at: Instant,
    machine: u64,
    own: u64,
    allocated: u64,
    live_allocated: u64,
    held: u64,
    free: u64,
    room: u64,
    evicted_anon: u64,
    swap_used: u64,
}

#[derive(Clone, Copy, Debug)]
struct ThrashStreak {
    since: Instant,
    spans: u32,
    excess_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
struct Step {
    /// What the process held as the step began.
    from: u64,
    /// The reading that last saw it grow.
    grown: Instant,
    /// Whether this growth step triggered `Harm` or compression harm before closing.
    harmed: bool,
    /// OS-evicted anonymous bytes (compression/swap-out savings) when the step began.
    evicted_anon: u64,
    /// Disk swap bytes (`vm.swapusage.xsu_used` / Linux swap) when the step began.
    swap_used: u64,
}

#[derive(Clone, Copy, Debug)]
struct Cap {
    /// The most the process may hold.
    bytes: u64,
    /// The step's bytes: minimum exogenous gain before raising `bytes`.
    step: u64,
    /// Immediate free supply and `held + free` anchor captured when this cap
    /// was created (tracking the trough on others' growth, invariant under our
    /// own shrinks since `-Δheld + Δfree == 0`, and excluding `cold` so
    /// inactive page re-aging never self-lifts B).
    free: u64,
    anchor: u64,
    /// OS-evicted anonymous bytes baseline captured with `anchor` (tracking the
    /// trough as apps decompress/exit) so free pages manufactured by OS
    /// compression or swap-out (`Δfree == Δevicted_anon`) never masquerade as
    /// genuine exogenous app releases.
    evicted_anon: u64,
    /// When the current uninterrupted calm stretch under this cap began.
    calm_since: Option<Instant>,
    /// Consecutive times a probe past this wall re-triggered Harm or pressure;
    /// doubles the calm dwell before the next probe (up to
    /// `1 << CALM_PROBE_MAX_SHIFT`) and resets on a calm completed growth step
    /// or exogenous free release.
    strikes: u32,
}

impl Boundary {
    /// Fold in one reading.
    pub(crate) fn observe(&mut self, now: Observed) {
        let Observed {
            paging,
            live_at,
            reclaim_band,
            others_step,
            allocated,
            live_allocated,
            held,
            room,
            free,
            unit,
            events,
            committed,
        } = now;
        self.committed = committed;
        let seismic::Counted { at, lag } = paging.counted;
        let evicted_anon = paging.evicted_anon;
        let swap_used = paging.swap_used;
        self.harmed = None;
        let threshold = scarcity_threshold(reclaim_band, unit, others_step);
        // Track the trough of immediate `free`, `held + free`, and `evicted_anon`
        // while `cap` stands: our own shrinks preserve `held + free`
        // (`-Δheld + Δfree == 0`), OS compression/swap-out refills preserve
        // `(held + free) - evicted_anon`, and other apps' pages cycling
        // `active <-> inactive` never enter `free`, so measuring scarcity
        // against `cap.free + max(0, (held + free - cap.anchor) - (evicted_anon - cap.evicted_anon))`
        // keeps scarcity invariant under both our own shrinks and XNU/swap
        // compression refills while lifting immediately when another app
        // genuinely exits and frees RAM.
        let effective_free = match self.cap.as_mut() {
            Some(cap) => {
                cap.free = cap.free.min(free);
                cap.anchor = cap.anchor.min(held.saturating_add(free));
                cap.evicted_anon = cap.evicted_anon.min(evicted_anon);
                let evicted_delta = evicted_anon.saturating_sub(cap.evicted_anon);
                let exogenous_gain = held
                    .saturating_add(free)
                    .saturating_sub(cap.anchor)
                    .saturating_sub(evicted_delta);
                cap.free.saturating_add(exogenous_gain)
            }
            None => free,
        };
        let scarce_free = effective_free <= threshold;
        self.scarce = scarce_free;
        let prev_level = self.level;
        self.level = paging.pressure.filter(|level| *level != seismic::PressureLevel::Normal);
        let evicted_anon_grew = self
            .last_evicted_anon
            .or_else(|| self.last.map(|last| last.evicted_anon))
            .is_some_and(|prev| evicted_anon > prev);
        self.last_evicted_anon = Some(evicted_anon);
        // Immediate free + clean cache above `scarcity_threshold` means the host
        // can satisfy allocations without swapping/compressing anonymous pages
        // (e.g. Linux PSI firing on clean page-cache reclaim or compaction with
        // tens of GiB of clean cache free): never fire pressure or latch `cap`
        // while immediate supply is non-scarce.
        let mut pressure_trigger = self.level.filter(|_| events > 0 && scarce_free);
        match self.level {
            None => self.pressure_at = None,
            Some(level) => {
                let standing_dwell = match level {
                    seismic::PressureLevel::Critical if scarce_free => Some(STANDING_CRITICAL_DWELL),
                    seismic::PressureLevel::Warn if scarce_free && (paging.harm.is_none() || evicted_anon_grew) => {
                        Some(STANDING_WARN_DWELL)
                    }
                    _ => None,
                };
                match standing_dwell {
                    None => self.pressure_at = None,
                    Some(dwell) => {
                        if events > 0 || prev_level.is_none() || self.pressure_at.is_none() {
                            self.pressure_at = Some(live_at);
                        } else if unit > 0
                            && held > self.committed
                            && self.pressure_at.is_some_and(|since| live_at.saturating_duration_since(since) >= dwell)
                        {
                            pressure_trigger = Some(level);
                            self.pressure_at = Some(live_at);
                        }
                    }
                }
            }
        }
        self.pressed = pressure_trigger;
        if self.pressed.is_some() {
            // Each pressure event or standing dwell lowers B by one block
            // (or `events` blocks) even if an earlier async shrink is still
            // releasing toward the previous cap, never below committed memory.
            let step_units = events.max(1);
            let blocks = unit.saturating_mul(step_units);
            let bytes = held.saturating_sub(blocks).max(self.committed);
            let anchor = held.saturating_add(free);
            let cap = match self.cap {
                Some(cap) => {
                    let next = cap.bytes.saturating_sub(blocks).min(bytes).max(self.committed);
                    let lowered = cap.bytes.saturating_sub(next);
                    Cap {
                        bytes: next,
                        step: cap.step.saturating_add(lowered),
                        calm_since: None,
                        strikes: cap.strikes.saturating_add(1),
                        ..cap
                    }
                }
                None => Cap {
                    bytes,
                    step: blocks,
                    free,
                    anchor,
                    evicted_anon,
                    calm_since: None,
                    strikes: 0,
                },
            };
            self.cap = Some(cap);
        }
        let pressure_calm = self.level.is_none() || (self.pressed.is_none() && !scarce_free);
        let Some(harm) = paging.harm else {
            // No share of this process's refaults is counted (e.g. bare-metal
            // Linux outside a solo cgroup v2, or Windows): refault thrash is
            // unjudged, but live growth steps still track swap/eviction growth
            // (`evaluate_step_compression_harm`) so swap-out under scarcity or
            // `Warn`/`Critical` pressure immediately settles `cap` and blocks
            // elastic regrowth (#822).
            self.unjudged = true;
            let point = Point {
                at: live_at,
                machine: 0,
                own: 0,
                allocated,
                live_allocated,
                held,
                free,
                room,
                evicted_anon,
                swap_used,
            };
            let mut step_compression_harm = false;
            if let Some(last) = self.last {
                if live_allocated > last.live_allocated || allocated > last.allocated {
                    self.open_or_extend_step(last, live_at);
                }
                let (harmful_eviction, triggered) = evaluate_step_compression_harm(
                    self.step,
                    unit,
                    threshold,
                    held,
                    evicted_anon,
                    swap_used,
                    scarce_free,
                    self.level.is_some(),
                    0,
                );
                step_compression_harm = triggered;
                match self.step {
                    Some(step) if triggered => {
                        self.settle_step_harm(
                            step,
                            false,
                            harmful_eviction,
                            held,
                            free,
                            evicted_anon,
                            unit,
                            paging.page_bytes,
                        );
                    }
                    Some(step)
                        if allocated <= last.allocated
                            && live_allocated <= last.live_allocated
                            && live_at >= step.grown + lag =>
                    {
                        self.step = None;
                    }
                    _ => {}
                }
            }
            self.last = Some(point);
            let step_harmed = self.step.is_some_and(|step| step.harmed);
            if pressure_calm && !step_compression_harm && !step_harmed {
                self.raise_on_exogenous_release(held, free, room, evicted_anon, unit, threshold, at);
            } else if let Some(cap) = self.cap.as_mut() {
                cap.calm_since = None;
            }
            return;
        };
        self.unjudged = false;
        let point = Point {
            at,
            machine: harm.machine,
            own: harm.own,
            allocated,
            live_allocated,
            held,
            free,
            room,
            evicted_anon,
            swap_used,
        };
        // Open a growth step immediately on live physical allocation growth even
        // while `paging.counted.at` sits inside a stale counter cache window
        // (e.g. macOS `host_statistics64` 1 s window), so a second growth can
        // never pile onto an unjudged growth before the OS counters show its
        // compression or paging effect.
        if self.judged {
            if let Some(last) = self.last {
                if live_allocated > last.live_allocated {
                    self.open_or_extend_step(last, live_at);
                    self.quiet_since = None;
                }
            }
        }
        // Harm is judged only over spans of at least the counters' lag: a
        // share of the process's own a fold shows late is then shown.
        let Some(last) = self.last.filter(|last| last.at < at && at.duration_since(last.at) >= lag) else {
            // The growth since the judged reading, if any, opens its step at
            // the next one judged, from what was held there.
            self.last.get_or_insert(point);
            return;
        };
        self.last = Some(point);
        // λ_h: the counters' lag, over which a step's harm shows.
        let window = lag;
        let span = at.duration_since(last.at).as_secs_f64();
        let harmed = harm.machine.saturating_sub(last.machine).saturating_sub(harm.own.saturating_sub(last.own));
        let harmed_bytes = harmed.saturating_mul(paging.page_bytes);
        let rate_bps = harmed_bytes as f64 / span;
        let scarce = scarce_free;
        let relief_tol = exogenous_relief_tolerance(unit, threshold);
        let evicted_step_gain = evicted_anon.saturating_sub(last.evicted_anon);
        let no_exogenous_relief = free.saturating_sub(evicted_step_gain) <= last.free.saturating_add(relief_tol)
            && room <= last.room.saturating_add(relief_tol);
        let thrash_bps = thrash_rate_bps(self.volume_bps, paging.page_bytes);
        let excess_span = ((rate_bps - thrash_bps).max(0.0) * span).round() as u64;
        let confirmed_excess = if scarce && no_exogenous_relief && excess_span > 0 {
            let streak = self.thrash.get_or_insert(ThrashStreak {
                since: last.at,
                spans: 0,
                excess_bytes: 0,
            });
            streak.spans = streak.spans.saturating_add(1);
            streak.excess_bytes = streak.excess_bytes.saturating_add(excess_span);
            if streak.spans >= 2 && at.duration_since(streak.since) >= THRASH_CONFIRM_WINDOW {
                let confirmed = streak.excess_bytes;
                *streak = ThrashStreak { since: at, spans: 0, excess_bytes: 0 };
                Some(confirmed)
            } else {
                None
            }
        } else {
            self.thrash = None;
            None
        };
        if allocated > last.allocated {
            self.open_or_extend_step(last, at.max(live_at));
            self.quiet_since = None;
        }
        let thrashing = confirmed_excess.is_some();
        let (harmful_eviction, step_compression_harm) = evaluate_step_compression_harm(
            self.step,
            unit,
            threshold,
            held,
            evicted_anon,
            swap_used,
            scarce_free,
            self.level.is_some(),
            harmed_bytes,
        );
        match self.step {
            Some(step) if thrashing || step_compression_harm => {
                self.settle_step_harm(
                    step,
                    thrashing,
                    harmful_eviction,
                    held,
                    free,
                    evicted_anon,
                    unit,
                    paging.page_bytes,
                );
            }
            Some(step) if allocated <= last.allocated && live_allocated <= last.live_allocated && last.at >= step.grown + window => {
                self.step = None;
                self.judged = true;
                if !step.harmed && harmful_eviction <= unit / 4 {
                    if let Some(cap) = self.cap.as_mut() {
                        cap.strikes = 0;
                    }
                }
            }
            Some(_) => {}
            None => {
                if let Some(excess) = confirmed_excess {
                    // Others' active working set is thrashing under scarcity:
                    // tighten B in place by the sustained excess without
                    // snapping down to lower `held`, falling below committed,
                    // or overwriting `anchor`.
                    self.harmed = Some(excess);
                    let anchor = held.saturating_add(free);
                    self.cap = Some(match self.cap {
                        Some(cap) => {
                            let next = cap.bytes.saturating_sub(excess).max(self.committed);
                            let lowered = cap.bytes.saturating_sub(next);
                            Cap {
                                bytes: next,
                                step: cap.step.saturating_add(lowered),
                                calm_since: None,
                                strikes: cap.strikes.saturating_add(1),
                                ..cap
                            }
                        }
                        None => Cap {
                            bytes: held.saturating_sub(excess).max(self.committed),
                            step: excess.max(unit).max(paging.page_bytes),
                            free,
                            anchor,
                            evicted_anon,
                            calm_since: None,
                            strikes: 0,
                        },
                    });
                }
                let since = *self.quiet_since.get_or_insert(last.at);
                if at.duration_since(since) >= window {
                    self.judged = true;
                }
            }
        }
        let calm = !thrashing && !step_compression_harm && self.thrash.is_none() && self.step.is_none() && pressure_calm;
        if calm {
            if !self.raise_on_exogenous_release(held, free, room, evicted_anon, unit, threshold, at) {
                self.probe_after_calm(held, room, unit, threshold, lag, at);
            }
        } else if let Some(cap) = self.cap.as_mut() {
            cap.calm_since = None;
        }
    }

    /// Raise (or clear) a standing cap when genuine exogenous free supply
    /// (`(held + free) - evicted_anon`, excluding `cold_reclaimable` and any
    /// free pages manufactured by OS compression/swap-out) rises above
    /// `cap.anchor - cap.evicted_anon` by at least `min_gain`. Clears `cap` to
    /// `None` only when no unverified `cold` overhang remains above the raised
    /// ceiling (`raised >= room` or `room <= held + free + unit`), so an
    /// exogenous release never triggers an unbounded leap into a known `Harm`
    /// wall. Returns whether `cap` moved.
    #[allow(clippy::too_many_arguments)]
    fn raise_on_exogenous_release(
        &mut self,
        held: u64,
        free: u64,
        room: u64,
        evicted_anon: u64,
        unit: u64,
        threshold: u64,
        at: Instant,
    ) -> bool {
        let Some(cap) = self.cap else { return false };
        let max_lift_gain = threshold.max(unit);
        let min_gain = cap.step.min(max_lift_gain).max(unit);
        let evicted_delta = evicted_anon.saturating_sub(cap.evicted_anon);
        let held_plus_free = held.saturating_add(free);
        let gain = held_plus_free.saturating_sub(cap.anchor).saturating_sub(evicted_delta);
        let free_gain = free.saturating_sub(cap.free).saturating_sub(evicted_delta);
        if gain < min_gain || free_gain < min_gain {
            return false;
        }
        let raised = cap.bytes.saturating_add(gain);
        let no_cold_overhang = room <= held_plus_free.saturating_add(unit);
        if no_cold_overhang || raised >= room {
            self.cap = None;
        } else {
            self.cap = Some(Cap {
                bytes: raised,
                free,
                anchor: held_plus_free,
                evicted_anon,
                calm_since: Some(at),
                strikes: 0,
                ..cap
            });
        }
        true
    }

    /// After sustained uninterrupted calm under a standing cap on a judged OS
    /// (never while standing OS pressure `Warn`/`Critical` is active), raise
    /// `cap.bytes` by one bounded probe increment (never clearing to `None`)
    /// with exponential backoff across consecutive wall-hit strikes.
    fn probe_after_calm(&mut self, held: u64, room: u64, unit: u64, threshold: u64, lag: Duration, at: Instant) {
        if self.level.is_some() {
            return;
        }
        let Some(cap) = self.cap.as_mut() else { return };
        if unit == 0 {
            return;
        }
        let since = *cap.calm_since.get_or_insert(at);
        let dwell = calm_probe_base(lag).saturating_mul(1u32 << cap.strikes.min(CALM_PROBE_MAX_SHIFT));
        if at.saturating_duration_since(since) < dwell {
            return;
        }
        let probe = calm_probe_bytes(unit, threshold);
        let next = cap.bytes.saturating_add(probe);
        if held.saturating_add(probe) > cap.bytes && room >= next {
            cap.bytes = next;
            cap.calm_since = Some(at);
        }
    }

    /// Open a growth step anchored at `last`, or extend an already-open step's
    /// `grown` timestamp while preserving its original baseline (`from`,
    /// `harmed`, `evicted_anon`, `swap_used`).
    fn open_or_extend_step(&mut self, last: Point, grown: Instant) {
        let (from, harmed, evicted_anon, swap_used) = self
            .step
            .map_or((last.held, false, last.evicted_anon, last.swap_used), |step| {
                (step.from, step.harmed, step.evicted_anon, step.swap_used)
            });
        self.step = Some(Step {
            from,
            grown,
            harmed,
            evicted_anon,
            swap_used,
        });
    }

    /// Mark an open growth step as harmed and settle `cap` downward:
    /// sustained active thrashing reverts the whole step to `step.from`;
    /// growth-induced swap or pressured/active compression trims only the
    /// harmful eviction overshoot (`held - harmful_eviction`, bounded to
    /// `[step.from, held - unit]`), firing at most once per open step
    /// (`!step.harmed`) so a multi-GB startup burst never double-subtracts or
    /// throws away safe uncompressed free RAM (#383, #614, #822).
    #[allow(clippy::too_many_arguments)]
    fn settle_step_harm(
        &mut self,
        step: Step,
        thrashing: bool,
        harmful_eviction: u64,
        held: u64,
        free: u64,
        evicted_anon: u64,
        unit: u64,
        page_bytes: u64,
    ) {
        self.step = Some(Step { harmed: true, ..step });
        let floor_from = if thrashing {
            step.from
        } else {
            held.saturating_sub(harmful_eviction)
                .min(held.saturating_sub(unit))
                .max(step.from)
        }
        .max(self.committed);
        let delta = held.saturating_sub(floor_from).max(unit).max(page_bytes);
        self.settle(Cap {
            bytes: floor_from,
            step: delta,
            free,
            anchor: held.saturating_add(free),
            evicted_anon,
            calm_since: None,
            strikes: 0,
        });
    }

    /// Hold no more than `cap` allows from now, a lower boundary standing.
    fn settle(&mut self, mut cap: Cap) {
        self.cap = Some(match self.cap {
            Some(standing) if standing.bytes <= cap.bytes => Cap {
                calm_since: None,
                strikes: standing.strikes.saturating_add(1),
                ..standing
            },
            Some(standing) => {
                cap.strikes = standing.strikes.saturating_add(1);
                cap
            }
            None => cap,
        });
    }

    /// Whether at least one quiet lag window has been observed.
    #[cfg(test)]
    pub(crate) fn judges(&self) -> bool {
        self.judged
    }

    /// The most the process may hold in the store, where B stands: never
    /// below what is committed at the latest reading, so B bounds the
    /// cache and the floor the load serves with is never shed to it.
    pub(crate) fn cap(&self) -> Option<u64> {
        self.cap.map(|cap| cap.bytes.max(self.committed))
    }

    /// Whether growth is admissible: no active OS pressure under scarcity, and
    /// either at least one quiet lag window has settled with no growth step's
    /// window open, or the OS counts no share of the process's (where supply
    /// and OS pressure bound growth).
    pub(crate) fn admits_growth(&self) -> bool {
        if self.level.is_some() && self.scarce {
            return false;
        }
        if self.unjudged {
            return self.step.is_none_or(|step| !step.harmed);
        }
        self.judged && self.step.is_none()
    }

    /// End any active counter span before an unmonitored idle sleep, keeping
    /// the judged state and any standing boundary B: the next reading starts a
    /// fresh span at its wake instant instead of attributing paging while asleep
    /// to one active interval.
    pub(crate) fn settle_idle(&mut self) {
        self.last = None;
        self.last_evicted_anon = None;
        self.quiet_since = None;
        self.step = None;
        self.thrash = None;
        self.harmed = None;
        self.pressed = None;
        if let Some(cap) = self.cap.as_mut() {
            cap.calm_since = None;
        }
    }

    /// Whether a growth step's window λ_h is open, so only a later reading
    /// shows whether the growth harmed others or closes.
    pub(crate) fn step_open(&self) -> bool {
        self.step.is_some()
    }

    /// Sustained thrashing excess at the latest reading with no step of the
    /// process's open, in bytes.
    pub(crate) fn harmed(&self) -> Option<u64> {
        self.harmed
    }

    /// The pressure level when an edge event or standing-pressure dwell step
    /// triggered at the latest reading.
    pub(crate) fn pressed(&self) -> Option<seismic::PressureLevel> {
        self.pressed
    }
}

/// Evaluate swap / pressured compression harm during an open growth step.
/// Single owner shared across both judged (`paging.harm.is_some()`) and
/// unjudged (`paging.harm.is_none()`, e.g. bare-metal Linux outside a solo
/// cgroup v2) hosts so swap growth under scarcity or pressure always settles
/// `cap` and blocks elastic regrowth (#822).
#[allow(clippy::too_many_arguments)]
fn evaluate_step_compression_harm(
    step: Option<Step>,
    unit: u64,
    threshold: u64,
    held: u64,
    evicted_anon: u64,
    swap_used: u64,
    scarce_free: bool,
    pressure_active: bool,
    harmed_bytes: u64,
) -> (u64, bool) {
    let Some(step) = step.filter(|_| unit > 0) else {
        return (0, false);
    };
    let evicted_gain = evicted_anon.saturating_sub(step.evicted_anon);
    let swap_gain = swap_used.saturating_sub(step.swap_used);
    // Genuine eviction harm during a growth step under scarcity or OS pressure:
    // - Any disk swap growth (`swap_gain`), e.g. macOS APFS swap or Linux swap (#383).
    // - Any compression/eviction growth under non-Normal pressure (`Warn`/`Critical`)
    //   or alongside active other-app decompressions/refaults (`harmed_bytes > 0`).
    // Pure in-RAM compression of idle desktop apps on macOS (`swap_gain == 0`,
    // `pressure == Normal`, `harmed_bytes == 0`) is normal XNU VM behavior (#614).
    let harmful = if pressure_active || harmed_bytes > 0 {
        evicted_gain.max(swap_gain)
    } else {
        swap_gain
    };
    let step_growth = held.saturating_sub(step.from);
    let harm_threshold = (step_growth / 2)
        .max(unit / 2)
        .min(unit.max(threshold / 2))
        .max(1);
    let triggered = !step.harmed
        && (scarce_free || pressure_active)
        && harmful >= harm_threshold;
    (harmful, triggered)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// Unified Metal's wired ceiling: the OS's default is the device's
    /// working set, a limit set is bounded by it, and a host whose GPU
    /// wires nothing (an Intel Mac's integrated GPU) is bounded by the
    /// working set alone, never a panic.
    #[test]
    fn unified_metals_grant_is_its_working_set_under_any_wired_limit() {
        let working_set = 48 * GB;
        let wired = |limit| {
            let base = seismic::host_samples::m4_pro();
            seismic::HostSample {
                wired: Some(seismic::WiredFigures { limit, wire_count: 4 * GB, at: base.at }),
                ..base
            }
        };
        let limit = |sample: seismic::HostSample| Reading::unified(&sample, working_set).ceiling().map(|ceiling| ceiling.limit);
        assert_eq!(limit(wired(seismic::WiredLimit::OsDefault)), Some(working_set));
        assert_eq!(limit(wired(seismic::WiredLimit::Set(36 * GB))), Some(36 * GB));
        assert_eq!(limit(wired(seismic::WiredLimit::Set(60 * GB))), Some(working_set));
        let unwired = Reading::unified(&seismic::HostSample { wired: None, ..seismic::host_samples::m4_pro() }, working_set);
        assert!(matches!(unwired.grant(), Some(HostGrant::Limit(bytes)) if bytes == working_set));
    }

    const GB: u64 = 1 << 30;
    const MB: u64 = 1 << 20;

    /// The counters' lag, λ_h.
    const LAG: Duration = Duration::from_millis(100);

    /// Typical macOS 64 GiB XNU background reclaim band above `free_target`
    /// (`50_000 * 16 KiB - 256 MiB = 525.25 MiB`).
    const MACOS_64G_BAND: u64 = 50_000 * 16_384 - 256 * MB;

    fn obs(at: Instant, reclaim_band: u64, machine: u64, held: u64, free: u64, unit: u64, events: u64, pressure: seismic::PressureLevel) -> Observed {
        let paging = Paging {
            harm: Some(seismic::Harm { machine, own: 0 }),
            page_bytes: 16 * 1024,
            cold: 0,
            own_cold: None,
            evicted_anon: 0,
            swap_used: 0,
            pressure: Some(pressure),
            counted: seismic::Counted { at, lag: LAG },
        };
        Observed { paging, live_at: at, reclaim_band, others_step: 0, allocated: held, live_allocated: held, held, room: held + free, free, unit, events, committed: 20 * GB }
    }

    /// Normal OS compression/wakeup activity (e.g. a few MB/s of lazy
    /// decompressions, any burst when free+clean headroom is abundant, or an
    /// exogenous memory release where free rises) never locks `cap` or shrinks
    /// the model under `Normal` pressure.
    #[test]
    fn normal_background_decompressions_and_abundant_bursts_never_harm() {
        let mut boundary = Boundary::default();
        let start = Instant::now();
        let band = MACOS_64G_BAND;
        let unit = 256 * MB;
        let page = 16 * 1024;
        boundary.observe(obs(start, band, 0, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));
        boundary.observe(obs(start + Duration::from_secs(1), band, 0, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));
        assert!(boundary.judges());

        // Continuous 20 MB/s background decompressions even with free = 0 remain well below THRASH_RATE_BPS (64 MiB/s).
        let mut pages = 0u64;
        for tick in 2..=6 {
            pages += (20 * MB) / page;
            boundary.observe(obs(start + Duration::from_secs(tick), band, pages, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));
            assert_eq!(boundary.cap(), None, "normal compression touch tick {tick} must not set B");
            assert_eq!(boundary.harmed(), None);
        }

        // Single huge tab-switch / app wakeup while free headroom is abundant (4 GB > threshold).
        pages += (512 * MB) / page;
        boundary.observe(obs(start + Duration::from_secs(7), band, pages, 30 * GB, 4 * GB, unit, 0, seismic::PressureLevel::Normal));
        pages += (512 * MB) / page;
        boundary.observe(obs(start + Duration::from_secs(8), band, pages, 30 * GB, 4 * GB, unit, 0, seismic::PressureLevel::Normal));
        assert_eq!(boundary.cap(), None, "paging under abundant free supply never sets B");

        // Multi-GB decompression burst when an app frees memory (free rises +4 GB).
        pages += (4 * GB) / page;
        boundary.observe(obs(start + Duration::from_secs(9), band, pages, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));
        pages += (4 * GB) / page;
        boundary.observe(obs(start + Duration::from_secs(10), band, pages, 30 * GB, 4 * GB, unit, 0, seismic::PressureLevel::Normal));
        assert_eq!(boundary.cap(), None, "exogenous memory release must not be read as contention");
    }

    /// A single short spike above THRASH_RATE_BPS clears cleanly when the next
    /// window calms down, without setting `cap`.
    #[test]
    fn transient_one_shot_spike_does_not_fire_thrashing() {
        let mut boundary = Boundary::default();
        let start = Instant::now();
        let band = MACOS_64G_BAND;
        let unit = 256 * MB;
        let page = 16 * 1024;
        boundary.observe(obs(start, band, 0, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));
        boundary.observe(obs(start + Duration::from_secs(1), band, 0, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));

        // Single 150 MB/s spike for 1s, then back to calm 4 MB/s.
        let spike = (150 * MB) / page;
        boundary.observe(obs(start + Duration::from_secs(2), band, spike, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));
        assert_eq!(boundary.cap(), None);
        boundary.observe(obs(start + Duration::from_secs(3), band, spike + (4 * MB) / page, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));
        assert_eq!(boundary.cap(), None, "one-shot wakeup never sets B");
    }

    /// Sustained active thrashing under scarcity (>= 2 spans over >= 1 s above
    /// 64 MiB/s) sets and tightens `cap` by sustained excess without snapping
    /// down to lower `held`, and our own shrink never self-lifts `cap` via
    /// freed bytes (`-Δheld + Δfree == 0`).
    #[test]
    fn sustained_thrashing_under_scarcity_caps_without_snapping_or_self_lifting() {
        let mut boundary = Boundary::default();
        let start = Instant::now();
        let band = MACOS_64G_BAND;
        let unit = 256 * MB;
        let page = 16 * 1024;
        boundary.observe(obs(start, band, 0, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));
        boundary.observe(obs(start + Duration::from_secs(1), band, 0, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));

        // Two consecutive 1s spans at 128 MB/s under scarcity (excess = 2 * 64 MB = 128 MB).
        let rate_pages = (128 * MB) / page;
        boundary.observe(obs(start + Duration::from_secs(2), band, rate_pages, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));
        assert_eq!(boundary.cap(), None, "first span arms without firing yet");
        boundary.observe(obs(start + Duration::from_secs(3), band, 2 * rate_pages, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));
        let first_cap = boundary.cap().expect("second sustained thrash span sets B");
        assert_eq!(first_cap, 30 * GB - 128 * MB);

        // Model shrinks to `held = first_cap - 600 MB`, returning 600 MB + 128 MB to free.
        // Because `held + free` equals the captured anchor (`30 GB`), calm readings
        // must NOT self-lift B.
        let held_after_shrink = first_cap - 600 * MB;
        let free_from_shrink = 728 * MB;
        boundary.observe(obs(start + Duration::from_secs(4), band, 2 * rate_pages, held_after_shrink, free_from_shrink, unit, 0, seismic::PressureLevel::Normal));
        assert_eq!(boundary.cap(), Some(first_cap), "own shrink must never self-lift B");

        // Renewed sustained thrashing at 128 MB/s tightens cap in place by excess alone, never snapping to `held`.
        boundary.observe(obs(start + Duration::from_secs(5), band, 3 * rate_pages, held_after_shrink, free_from_shrink, unit, 0, seismic::PressureLevel::Normal));
        boundary.observe(obs(start + Duration::from_secs(6), band, 4 * rate_pages, held_after_shrink, free_from_shrink, unit, 0, seismic::PressureLevel::Normal));
        let second_cap = boundary.cap().expect("standing B tightens cleanly");
        assert!(second_cap > held_after_shrink + 400 * MB);
        assert_eq!(second_cap, first_cap - 128 * MB);

        // Calm exogenous app release lifts B once `held + free >= anchor + step` and `free >= cap.free + step`.
        boundary.observe(obs(start + Duration::from_secs(7), band, 4 * rate_pages, held_after_shrink, free_from_shrink + GB, unit, 0, seismic::PressureLevel::Normal));
        assert_eq!(boundary.cap(), None, "exogenous free lifts B cleanly");
    }

    /// Standing OS pressure under scarcity yields one block per dwell interval
    /// without edge events:
    /// - `Warn` past 1 s only on level-triggered / unjudged OSes (`harm: None`,
    ///   e.g. Windows `LowMemoryResourceNotification`), never on judged OSes
    ///   (macOS/Linux) where standing `Warn` is normal desktop compressor state;
    /// - `Critical` past 250 ms on every OS while `free <= scarcity_threshold`;
    /// - neither fires when immediate `free` exceeds `scarcity_threshold`.
    #[test]
    fn standing_pressure_yields_past_dwell_even_without_edge_events() {
        let start = Instant::now();
        let band = MACOS_64G_BAND;
        let unit = 256 * MB;
        let unjudged = |at, held, free, pressure| {
            let mut o = obs(at, 0, 0, held, free, unit, 0, pressure);
            o.paging.harm = None;
            o
        };

        // Level-triggered / unjudged OS (Windows, reclaim_band = 0): Warn past 1s under scarcity yields.
        let mut boundary = Boundary::default();
        boundary.observe(unjudged(start, 30 * GB, 0, seismic::PressureLevel::Normal));
        boundary.observe(unjudged(start + Duration::from_millis(100), 30 * GB, 0, seismic::PressureLevel::Warn));
        boundary.observe(unjudged(start + Duration::from_millis(400), 30 * GB, 0, seismic::PressureLevel::Warn));
        assert_eq!(boundary.pressed(), None);
        assert_eq!(boundary.cap(), None);

        boundary.observe(unjudged(start + Duration::from_millis(1100), 30 * GB, 0, seismic::PressureLevel::Warn));
        assert_eq!(boundary.pressed(), Some(seismic::PressureLevel::Warn));
        assert_eq!(boundary.cap(), Some(30 * GB - unit));

        // Standing Critical steps faster (250ms dwell) under scarcity.
        boundary.observe(unjudged(start + Duration::from_millis(1350), 30 * GB, 0, seismic::PressureLevel::Critical));
        assert_eq!(boundary.pressed(), Some(seismic::PressureLevel::Critical));
        assert_eq!(boundary.cap(), Some(30 * GB - 2 * unit));

        // Abundant free supply (+4 GB exogenous release above threshold)
        // suppresses standing dwell and lifts the standing cap even while Critical
        // has not yet cleared.
        boundary.observe(unjudged(start + Duration::from_millis(2500), 30 * GB, 4 * GB, seismic::PressureLevel::Critical));
        assert_eq!(boundary.pressed(), None);
        assert_eq!(boundary.cap(), None);

        // Judged OS (macOS / Linux): standing Warn with events == 0 NEVER drains,
        // even for 60s, while Critical under scarcity still yields at 250ms.
        let mut macos = Boundary::default();
        macos.observe(obs(start, band, 0, 30 * GB, 0, unit, 0, seismic::PressureLevel::Normal));
        for sec in 1..=60 {
            macos.observe(obs(start + Duration::from_secs(sec), band, 0, 30 * GB, 0, unit, 0, seismic::PressureLevel::Warn));
            assert_eq!(macos.pressed(), None, "standing Warn on macOS/Linux must never drain (sec {sec})");
            assert_eq!(macos.cap(), None);
        }
        // Escalation to Critical under scarcity starts dwell cleanly and yields after 250ms.
        macos.observe(obs(start + Duration::from_secs(61), band, 0, 30 * GB, 0, unit, 0, seismic::PressureLevel::Critical));
        assert_eq!(macos.pressed(), None);
        macos.observe(obs(start + Duration::from_millis(61_250), band, 0, 30 * GB, 0, unit, 0, seismic::PressureLevel::Critical));
        assert_eq!(macos.pressed(), Some(seismic::PressureLevel::Critical));
        assert_eq!(macos.cap(), Some(30 * GB - unit));
    }

    /// Standing macOS `Warn` with abundant free supply never triggers false
    /// `Harm` on lazy decompressions, and after a competing app grows (pushing
    /// `room` down and setting `cap`) then exits, `cap` lifts cleanly from the
    /// trough even if `Warn` remains standing.
    #[test]
    fn standing_warn_never_false_harms_and_lifts_cap_from_trough_on_recovery() {
        let mut boundary = Boundary::default();
        let start = Instant::now();
        let band = MACOS_64G_BAND;
        let unit = 256 * MB;
        let page = 16 * 1024;
        boundary.observe(obs(start, band, 0, 30 * GB, 4 * GB, unit, 0, seismic::PressureLevel::Warn));
        boundary.observe(obs(start + Duration::from_secs(1), band, 0, 30 * GB, 4 * GB, unit, 0, seismic::PressureLevel::Warn));
        assert!(boundary.judges());

        // High-rate lazy decompressions (128 MiB/s) under standing Warn with 4 GB free (> threshold):
        // must NOT fire Harm because immediate free supply is abundant.
        let rate_pages = (128 * MB) / page;
        boundary.observe(obs(start + Duration::from_secs(2), band, rate_pages, 30 * GB, 4 * GB, unit, 0, seismic::PressureLevel::Warn));
        boundary.observe(obs(start + Duration::from_secs(3), band, 2 * rate_pages, 30 * GB, 4 * GB, unit, 0, seismic::PressureLevel::Warn));
        assert_eq!(boundary.harmed(), None, "standing Warn with abundant free must not fire Harm");
        assert_eq!(boundary.cap(), None);

        // Competing app grows +10 GB: triggers pressure events, pushes room down from 30 GB to 20 GB.
        boundary.observe(obs(start + Duration::from_secs(4), band, 2 * rate_pages, 30 * GB, 0, unit, 1, seismic::PressureLevel::Warn));
        assert_eq!(boundary.cap(), Some(30 * GB - unit));
        for tick in 5..=14 {
            let held = 30 * GB - (tick - 4) * GB;
            boundary.observe(obs(start + Duration::from_secs(tick), band, 2 * rate_pages, held, 0, unit, 1, seismic::PressureLevel::Warn));
        }
        assert!(boundary.cap().is_some());

        // Competing app exits, freeing 10 GB: room recovers from trough (20 GB) to 30 GB,
        // free jumps to 10 GB (> threshold), even while macOS stays at standing Warn.
        boundary.observe(obs(start + Duration::from_secs(15), band, 2 * rate_pages, 20 * GB, 10 * GB, unit, 0, seismic::PressureLevel::Warn));
        assert_eq!(boundary.cap(), None, "exogenous recovery from trough must lift cap even under standing Warn");

        // Abundant free supply suppresses even edge pressure events
        // (e.g. Linux PSI compaction stalls when tens of GiB are free).
        boundary.observe(obs(start + Duration::from_secs(16), band, 2 * rate_pages, 20 * GB, 36 * GB, unit, 1, seismic::PressureLevel::Critical));
        assert_eq!(boundary.pressed(), None, "pressure event with abundant free RAM must not fire");
        assert_eq!(boundary.cap(), None);
    }

    /// Linux GGUF page-cache scenario (`total = 64 GiB`, `free_beyond_target = 16 GiB`,
    /// `clean_cache = 24 GiB`, immediate reclaimable supply = `40 GiB`):
    /// `Critical` PSI blips and file-cache refaults must NOT fire `Pressure(Critical)`
    /// or `Harm` or ratchet down `Cap`. Also verifies `Cap::bytes` never ratchets
    /// below `committed` on repeated pressure events at floor.
    #[test]
    fn linux_gguf_clean_page_cache_suppresses_critical_psi_and_cap_stays_above_committed() {
        let start = Instant::now();
        let total = 64 * GB;
        let band = 64 * MB; // Linux 64 GiB zone (high - low)
        let unit = 256 * MB;
        let page = 16 * 1024;
        let sample = seismic::HostSample {
            total,
            supply: seismic::Supply {
                free_beyond_target: (16 * GB) as i64,
                clean_cache: 24 * GB,
                cold_reclaimable: 0,
            },
            reclaim_band: band,
            wired: None,
            pressure: Some(seismic::PressureLevel::Critical),
            ..seismic::host_samples::m4_pro()
        };
        let reading = Reading::host(&sample);
        assert_eq!(reading.clean_cache_supply(), 24 * GB);
        let immediate_supply = u64::try_from(reading.supply().free_beyond_target.max(0))
            .unwrap_or(0)
            .saturating_add(reading.clean_cache_supply());
        assert_eq!(immediate_supply, 40 * GB);

        let mut boundary = Boundary::default();
        boundary.observe(obs(start, band, 0, 22 * GB, immediate_supply, unit, 0, seismic::PressureLevel::Normal));
        boundary.observe(obs(start + Duration::from_secs(1), band, 0, 22 * GB, immediate_supply, unit, 0, seismic::PressureLevel::Normal));
        assert!(boundary.judges());

        // Critical PSI edge event + high-rate refaults (128 MiB/s over 2s) while
        // free + clean_cache = 40 GiB: neither Pressure nor Harm fires.
        let rate_pages = (128 * MB) / page;
        boundary.observe(obs(start + Duration::from_secs(2), band, rate_pages, 22 * GB, immediate_supply, unit, 1, seismic::PressureLevel::Critical));
        assert_eq!(boundary.pressed(), None, "Critical PSI with 40/64 GiB free+clean must not fire");
        assert_eq!(boundary.harmed(), None);
        assert_eq!(boundary.cap(), None);

        boundary.observe(obs(start + Duration::from_secs(3), band, 2 * rate_pages, 22 * GB, immediate_supply, unit, 1, seismic::PressureLevel::Critical));
        assert_eq!(boundary.pressed(), None, "repeated Critical PSI with 40/64 GiB free+clean must not fire");
        assert_eq!(boundary.harmed(), None, "Critical PSI with abundant free+clean must not mark host scarce for Harm");
        assert_eq!(boundary.cap(), None);

        // Under genuine scarcity at floor (held == committed == 20 GiB), repeated
        // pressure events never ratchet `cap.bytes` below committed.
        let mut floored = Boundary::default();
        for tick in 0..10 {
            floored.observe(obs(start + Duration::from_secs(tick), band, 0, 20 * GB, 0, unit, 1, seismic::PressureLevel::Critical));
            assert_eq!(floored.cap(), Some(20 * GB));
        }
        let mut lower_committed = obs(start + Duration::from_secs(10), band, 0, 20 * GB, 0, unit, 0, seismic::PressureLevel::Normal);
        lower_committed.committed = 16 * GB;
        floored.observe(lower_committed);
        assert_eq!(floored.cap(), Some(20 * GB), "cap.bytes must never have ratcheted below the committed floor");
    }

    /// Reproduces the 64 GiB M4 Max sawtooth oscillation (`PID 91361`):
    /// growing into `cold_reclaimable` triggers `Harm` at the working-set wall
    /// while other apps' pages wake up (`cold` and `room` dip); shrinking back
    /// returns our own bytes to `free`, and 2 s later those apps' pages age
    /// back to `cold` (`cold` and `room` jump +3.5 GiB). `Cap` must NOT clear
    /// to `None` on own shrink or `cold`/`room` re-aging; calm probing must
    /// step up in bounded increments with exponential backoff on repeated wall
    /// hits; and a genuine exogenous free release must raise `Cap` smoothly by
    /// the freed bytes without leaping into an unverified `cold` overhang.
    #[test]
    fn harm_wall_never_sawtooths_on_cold_reaging_or_own_shrink_and_backs_off_probes() {
        let mut boundary = Boundary::default();
        let start = Instant::now();
        let unit = 68 * MB;
        let committed = 7 * GB;
        let page = 16 * 1024;
        let obs_with_cold = |at: Instant, machine: u64, held: u64, free: u64, cold: u64| Observed {
            paging: Paging {
                harm: Some(seismic::Harm { machine, own: 0 }),
                page_bytes: page,
                cold,
                own_cold: None,
                evicted_anon: 0,
                swap_used: 0,
                pressure: Some(seismic::PressureLevel::Normal),
                counted: seismic::Counted { at, lag: LAG },
            },
            live_at: at,
            reclaim_band: MACOS_64G_BAND,
            others_step: 0,
            allocated: held,
            live_allocated: held,
            held,
            room: held + free + cold,
            free,
            unit,
            events: 0,
            committed,
        };

        // Calm baseline at 35.7 GiB held with 3.5 GiB of inactive desktop pages (`cold`).
        let wall = 35 * GB + 700 * MB;
        boundary.observe(obs_with_cold(start, 0, wall, 2 * GB, 3500 * MB));
        boundary.observe(obs_with_cold(start + Duration::from_secs(1), 0, wall, 2 * GB, 3500 * MB));
        assert!(boundary.judges());

        // Bank grows +3.3 GiB into `cold_reclaimable`; apps wake their pages (`cold` dips to 500 MiB)
        // and thrash at 256 MiB/s across 2 spans -> Harm sets `cap = Some(wall)`.
        let grown = wall + 3300 * MB;
        let rate_pages = (256 * MB) / page;
        boundary.observe(obs_with_cold(start + Duration::from_secs(2), rate_pages, grown, 0, 500 * MB));
        boundary.observe(obs_with_cold(start + Duration::from_secs(3), 2 * rate_pages, grown, 0, 500 * MB));
        assert_eq!(boundary.cap(), Some(wall), "growth-step Harm must cap at pre-step holding");

        // Bank shrinks -3.3 GiB back to `wall`, returning 3.3 GiB to `free` (`held + free == anchor`).
        // 2 s later, other apps' pages age back to inactive (`cold` jumps +3.5 GiB, `room` jumps +3.5 GiB).
        for sec in 4..=25 {
            let cold = if sec <= 5 { 500 * MB } else { 4000 * MB };
            boundary.observe(obs_with_cold(start + Duration::from_secs(sec), 2 * rate_pages, wall, 3300 * MB, cold));
            assert_eq!(
                boundary.cap(),
                Some(wall),
                "own shrink and cold/room re-aging at sec {sec} must never clear Cap to None"
            );
        }

        // After calm_probe_base (30 s) of uninterrupted calm (starting from step close at sec 4),
        // `cap` probes upward by one bounded increment (`calm_probe_bytes(unit, threshold)`), never clearing to `None`.
        boundary.observe(obs_with_cold(start + Duration::from_secs(35), 2 * rate_pages, wall, 3300 * MB, 4000 * MB));
        let expected_probe = calm_probe_bytes(unit, scarcity_threshold(MACOS_64G_BAND, unit, 0));
        let probed = wall + expected_probe;
        assert_eq!(boundary.cap(), Some(probed), "sustained calm probes by one bounded increment");

        // Probe grows and hits the exact same Harm wall -> snaps back to `wall` with backoff strike 1.
        let mut pages = 2 * rate_pages;
        pages += rate_pages;
        boundary.observe(obs_with_cold(start + Duration::from_secs(36), pages, probed, 0, 500 * MB));
        pages += rate_pages;
        boundary.observe(obs_with_cold(start + Duration::from_secs(37), pages, probed, 0, 500 * MB));
        assert_eq!(boundary.cap(), Some(wall), "failed probe snaps back to wall");

        // Shrink back (returning probe bytes to `free`, preserving `held + free == anchor`)
        // and wait 40 s (> 30 s base, < 60 s backed-off dwell): must NOT probe yet.
        let free_after_probe_shrink = expected_probe;
        boundary.observe(obs_with_cold(start + Duration::from_secs(38), pages, wall, free_after_probe_shrink, 4000 * MB));
        boundary.observe(obs_with_cold(start + Duration::from_secs(78), pages, wall, free_after_probe_shrink, 4000 * MB));
        assert_eq!(boundary.cap(), Some(wall), "backed-off dwell (60 s) holds steady at +40 s");

        // At +60 s of calm (sec 99), second bounded probe fires.
        boundary.observe(obs_with_cold(start + Duration::from_secs(99), pages, wall, free_after_probe_shrink, 4000 * MB));
        assert_eq!(boundary.cap(), Some(probed), "second probe fires once 60 s backoff dwell elapses");

        // Genuine exogenous app exit frees +2 GiB of real RAM while 4 GiB of `cold` still overhangs:
        // `cap` rises smoothly by +2 GiB (NOT `None`), preventing a +4 GiB leap into the cold wall.
        boundary.observe(obs_with_cold(start + Duration::from_secs(100), pages, wall, free_after_probe_shrink + 2 * GB, 4000 * MB));
        assert_eq!(
            boundary.cap(),
            Some(probed + 2 * GB),
            "exogenous free release under cold overhang raises cap by the exact freed bytes"
        );

        // Another +6 GiB exogenous exit while 4 GiB of `cold` still overhangs raises cap by +6 GiB
        // without leaping into the unverified cold overhang; once `cold` clears, an exogenous release
        // clears `cap` cleanly to `None`.
        boundary.observe(obs_with_cold(start + Duration::from_secs(101), pages, wall, free_after_probe_shrink + 8 * GB, 4000 * MB));
        assert_eq!(
            boundary.cap(),
            Some(probed + 8 * GB),
            "exogenous release under remaining cold overhang still bounds cap by exact freed bytes"
        );
        boundary.observe(obs_with_cold(start + Duration::from_secs(102), pages, wall, free_after_probe_shrink + 10 * GB, 0));
        assert_eq!(boundary.cap(), None, "exogenous release with no cold overhang clears cap to None");
    }

    /// Reproduces the `sparky` 122 GiB unified CUDA Linux PSI regression:
    /// with a 46 GiB model resident and 39 GiB of clean page cache (`< total/2`
    /// = 61 GiB, yet far above `scarcity_threshold` = `reclaim_band + unit`), a
    /// Linux PSI `Critical` edge event from clean-cache reclaim/compaction must
    /// NOT fire `Pressure(Critical)` or latch `cap`; and if a `cap` was latched
    /// under genuine scarcity, exogenous free recovery above
    /// `scarcity_threshold` must lift `cap` immediately even while PSI's 10 s
    /// `avg10` still reads `Critical`.
    #[test]
    fn non_scarce_clean_cache_below_half_total_suppresses_critical_psi_and_lifts_cap_on_recovery() {
        let mut boundary = Boundary::default();
        let start = Instant::now();
        let total = 122 * GB;
        let band = 125 * MB; // Linux 122 GiB zone (high - low)
        let held = 46 * GB;
        let free = 39 * GB;
        let unit = 65 * MB;
        let page = 4096;
        assert!(free < total / 2, "below half of total RAM");
        assert!(free > scarcity_threshold(band, unit, 0), "far above derived scarcity threshold");

        boundary.observe(obs(start, band, 0, held, free, unit, 0, seismic::PressureLevel::Normal));
        boundary.observe(obs(start + Duration::from_secs(1), band, 0, held, free, unit, 0, seismic::PressureLevel::Normal));
        assert!(boundary.judges());

        // Transient Critical PSI edge event + high-rate file refaults with 39 GiB clean cache:
        // must neither fire Pressure(Critical) nor Harm nor latch cap.
        let rate_pages = (128 * MB) / page;
        boundary.observe(obs(start + Duration::from_secs(2), band, rate_pages, held, free, unit, 1, seismic::PressureLevel::Critical));
        assert_eq!(boundary.pressed(), None, "Critical PSI with 39 GiB free+clean must not fire");
        assert_eq!(boundary.harmed(), None);
        assert_eq!(boundary.cap(), None, "cap must not latch when immediate supply is non-scarce");

        boundary.observe(obs(start + Duration::from_secs(3), band, 2 * rate_pages, held, free, unit, 1, seismic::PressureLevel::Critical));
        assert_eq!(boundary.pressed(), None);
        assert_eq!(boundary.harmed(), None);
        assert_eq!(boundary.cap(), None);

        // Under genuine scarcity (`free = 0 <= threshold`), Critical PSI fires and latches cap.
        boundary.observe(obs(start + Duration::from_secs(4), band, 2 * rate_pages, held, 0, unit, 1, seismic::PressureLevel::Critical));
        assert_eq!(boundary.pressed(), Some(seismic::PressureLevel::Critical));
        assert_eq!(boundary.cap(), Some(held - unit));

        // Competing app exits, freeing 10 GiB (`free = 10 GiB > threshold`) while Linux PSI's
        // 10 s avg10 still reports standing Critical with 0 new events: cap lifts cleanly.
        boundary.observe(obs(start + Duration::from_secs(5), band, 2 * rate_pages, held - unit, 10 * GB, unit, 0, seismic::PressureLevel::Critical));
        assert_eq!(boundary.pressed(), None);
        assert_eq!(boundary.cap(), None, "exogenous recovery above scarcity threshold lifts cap even while PSI avg10 decays from Critical");
    }

    /// Derived scarcity threshold equals `reclaim_band + unit + others_step`:
    /// competing-process allocation bursts (`others_step`) expand the scarcity
    /// horizon without magic percentages, and `pinned_headroom` preserves the
    /// exact same total without double-counting `guarantee`.
    #[test]
    fn derived_scarcity_threshold_covers_reclaim_band_unit_and_others_step() {
        let band = 125 * MB;
        let unit = 384 * MB;
        let others_step = 512 * MB;
        assert_eq!(scarcity_threshold(band, unit, others_step), band + unit + others_step);

        // With free = 800 MiB: above `band + unit` (509 MiB) when idle, so a
        // Critical edge event does not fire; once competing processes rise by
        // 512 MiB (`others_step`), threshold = 1021 MiB >= 800 MiB and the
        // exact same free level is scarce.
        let start = Instant::now();
        let mut boundary = Boundary::default();
        boundary.observe(obs(start, band, 0, 30 * GB, 800 * MB, unit, 1, seismic::PressureLevel::Critical));
        assert_eq!(boundary.pressed(), None, "idle free above reclaim_band + unit is not scarce");

        let mut competing = obs(start + Duration::from_secs(1), band, 0, 30 * GB, 800 * MB, unit, 1, seismic::PressureLevel::Critical);
        competing.others_step = others_step;
        boundary.observe(competing);
        assert_eq!(boundary.pressed(), Some(seismic::PressureLevel::Critical), "competing allocation step makes free <= threshold scarce");

        // `pinned_reserve(unit) + guarantee == pinned_os_reserve + scarcity_threshold(band, unit, guarantee)`.
        let sample = seismic::HostSample {
            supply: seismic::Supply { free_beyond_target: (10 * GB) as i64, clean_cache: 0, cold_reclaimable: 0 },
            reclaim_band: band,
            ..seismic::host_samples::m4_pro()
        };
        let pinned_os = remaining_pinned_os_reserve(&sample);
        let reading = Reading::host(&sample);
        assert_eq!(reading.pinned_reserve(unit), pinned_os + band + unit);
        assert_eq!(
            reading.pinned_headroom(others_step, unit),
            10 * GB - pinned_os - scarcity_threshold(band, unit, others_step),
            "pinned_headroom preserves pinned_os_reserve + reclaim_band + unit + guarantee without double-counting"
        );
    }

    /// Regression for issue #822: outside a solo cgroup v2 (`paging.harm == None`,
    /// e.g. bare-metal Linux), `Boundary::observe` must STILL catch swap growth
    /// during a growth step under `Warn`/`Critical` pressure, settle `cap`
    /// downward, and block elastic growth from relaunching into swap thrash.
    #[test]
    fn unjudged_boundary_catches_swap_growth_under_pressure_when_harm_is_none() {
        let t0 = Instant::now();
        let unit = 256 * MB;
        let band = 128 * MB;
        let obs = |at: Instant, allocated: u64, held: u64, free: u64, swap_used: u64, pressure: seismic::PressureLevel| Observed {
            paging: Paging {
                harm: None,
                page_bytes: 4096,
                cold: 0,
                own_cold: None,
                evicted_anon: swap_used,
                swap_used,
                pressure: Some(pressure),
                counted: seismic::Counted { at, lag: Duration::from_secs(2) },
            },
            live_at: at,
            reclaim_band: band,
            others_step: 0,
            allocated,
            live_allocated: allocated,
            held,
            room: held + free,
            free,
            unit,
            events: 0,
            committed: 10 * GB,
        };

        let mut boundary = Boundary::default();
        // Baseline reading before growth: calm, 0 swap.
        boundary.observe(obs(t0, 60 * GB, 60 * GB, 12 * GB, 0, seismic::PressureLevel::Normal));
        assert!(boundary.admits_growth());
        assert_eq!(boundary.cap(), None);

        // Growth step (+2 GiB) causes 1 GiB swap-out under Warn pressure (even
        // before `free` falls below `scarcity_threshold` and without `harm`!).
        boundary.observe(obs(
            t0 + Duration::from_secs(1),
            62 * GB,
            62 * GB,
            10 * GB,
            GB,
            seismic::PressureLevel::Warn,
        ));
        assert!(
            !boundary.admits_growth(),
            "swap growth under pressure with harm == None must immediately gate elastic regrowth"
        );
        let cap = boundary.cap().expect("swap growth under pressure must settle cap");
        assert!(
            cap <= 61 * GB,
            "cap ({cap}) must trim swap overshoot below grown held (62 GiB)"
        );

        // Once the lag window closes calmly without exogenous release, `cap`
        // remains standing so growth cannot relaunch above the settled ceiling.
        boundary.observe(obs(
            t0 + Duration::from_secs(4),
            61 * GB,
            61 * GB,
            11 * GB,
            GB,
            seismic::PressureLevel::Normal,
        ));
        assert_eq!(boundary.cap(), Some(cap));
    }

    #[test]
    fn os_and_driver_derived_reserves_cover_linux_uma_cuda_and_metal() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;

        // 1. Linux UMA: `/proc/zoneinfo` `high` watermarks + `/proc/sys/vm/min_free_kbytes`.
        // Realistic 128 GiB UMA host (4 KiB pages, DMA32 + Normal zones):
        // Normal high = 76_800 pages (300 MiB), DMA32 high = 2_048 pages (8 MiB),
        // min_free_kbytes = 46_340 KiB (~45.3 MiB) -> total = 308 MiB + 46_340 KiB.
        let zoneinfo_128g = "\
Node 0, zone    DMA32
  pages free     100000
        min      1024
        low      1536
        high     2048
Node 0, zone   Normal
  pages free     30000000
        min      10561
        low      43680
        high     76800
";
        let reserve_128g = parse_linux_uma_reserve(zoneinfo_128g, Some(46_340), 4096).unwrap();
        assert_eq!(reserve_128g, (2_048 + 76_800) * 4096 + 46_340 * 1024);

        // When `min_free_kbytes` is absent, falls back to summed zone `min` pages.
        let reserve_from_zone_min = parse_linux_uma_reserve(zoneinfo_128g, None, 4096).unwrap();
        assert_eq!(reserve_from_zone_min, (2_048 + 76_800 + 1_024 + 10_561) * 4096);

        // Empty or missing zoneinfo returns None cleanly.
        assert_eq!(parse_linux_uma_reserve("", Some(65536), 4096), None);

        // 2. CUDA: pure capacity-derived elastic headroom on 8/12/16/24/32 GB & tiny stores.
        assert_eq!(discrete_fixed_elastic_headroom(8 * GIB), 256 * MIB);
        assert_eq!(discrete_fixed_elastic_headroom(12 * GIB), 384 * MIB);
        assert_eq!(discrete_fixed_elastic_headroom(16 * GIB), 512 * MIB);
        assert_eq!(discrete_fixed_elastic_headroom(24 * GIB), 512 * MIB);
        assert_eq!(discrete_fixed_elastic_headroom(32 * GIB), 512 * MIB);
        assert_eq!(discrete_fixed_elastic_headroom(512 * MIB), 128 * MIB);

        // 3. Metal: `Ceiling::execution_reserve()` derives from OS `reclaim_band`, bounded by `limit`.
        let m4_sample = seismic::host_samples::m4_pro();
        let reading = Reading::unified(&m4_sample, seismic::fixtures::M4_PRO_WORKING_SET);
        let ceiling = reading.ceiling().expect("unified Metal reading has a wired ceiling");
        assert_eq!(ceiling.execution_reserve(), m4_sample.reclaim_band);
        // Bounded by `limit` even if `reclaim_band` exceeds a tiny working set.
        let tiny = Reading::unified(&m4_sample, 256 * MIB);
        assert_eq!(tiny.ceiling().unwrap().execution_reserve(), 256 * MIB);
    }

    /// Reproduces Issue #383 on Apple Silicon macOS:
    /// 1. A live allocation growth inside the 1 s `host_statistics64` cache
    ///    window immediately opens `self.step` and blocks further growth until
    ///    the OS counters settle (preventing 14x/sec back-to-back ratchets).
    /// 2. Growth that forces OS compression/swap-out (`evicted_anon` rising)
    ///    under scarcity settles `cap` back at `step.from`.
    /// 3. Free pages manufactured by XNU compression/swap-out refills
    ///    (`Δfree == Δevicted_anon`) never lift or clear `cap` (unlike a real
    ///    app exit where `free` rises while `evicted_anon` stays flat/drops).
    /// 4. Standing `Warn` under scarcity blocks growth (`!admits_growth()`) and
    ///    steps `cap` down while `evicted_anon` is actively growing; repeated
    ///    `Warn` / post-step `Harm` increments backoff `strikes`.
    #[test]
    fn issue_383_compression_refills_never_lift_cap_and_stale_window_gates_growth() {
        let mut boundary = Boundary::default();
        let start = Instant::now();
        let band = MACOS_64G_BAND;
        let unit = 256 * MB;
        let page = 16 * 1024;
        let mac_lag = Duration::from_secs(1);

        let make_obs = |counted_at: Instant,
                        live_at: Instant,
                        held: u64,
                        allocated: u64,
                        live_allocated: u64,
                        free: u64,
                        evicted_anon: u64,
                        pressure: seismic::PressureLevel| Observed {
            paging: Paging {
                harm: Some(seismic::Harm { machine: 0, own: 0 }),
                page_bytes: page,
                cold: 0,
                own_cold: None,
                evicted_anon,
                swap_used: evicted_anon,
                pressure: Some(pressure),
                counted: seismic::Counted { at: counted_at, lag: mac_lag },
            },
            live_at,
            reclaim_band: band,
            others_step: 0,
            allocated,
            live_allocated,
            held,
            room: held + free,
            free,
            unit,
            events: 0,
            committed: 16 * GB,
        };

        // Calm baseline: judged after 1 s lag window.
        let base = 36 * GB;
        boundary.observe(make_obs(start, start, base, base, base, 2 * GB, 0, seismic::PressureLevel::Normal));
        let t1 = start + Duration::from_secs(1);
        boundary.observe(make_obs(t1, t1, base, base, base, 2 * GB, 0, seismic::PressureLevel::Normal));
        assert!(boundary.judges());
        assert!(boundary.admits_growth());

        // 1. Live allocation grows +1 GB while `host_statistics64` is still
        //    serving the stale t1 snapshot: `admits_growth()` flips false at once!
        let grown = base + GB;
        let t1_1 = t1 + Duration::from_millis(100);
        boundary.observe(make_obs(t1, t1_1, grown, base, grown, 500 * MB, 0, seismic::PressureLevel::Normal));
        assert!(
            !boundary.admits_growth(),
            "unjudged live allocation inside 1 s counter cache window must immediately gate further growth"
        );

        // 2. Next fresh snapshot at t2 shows XNU compressed +1.5 GB of other
        //    apps (`evicted_anon` rose +1.5 GB) under scarcity -> settles cap at `base`.
        let t2 = start + Duration::from_secs(2);
        boundary.observe(make_obs(t2, t2, grown, grown, grown, 200 * MB, 1500 * MB, seismic::PressureLevel::Normal));
        assert_eq!(boundary.cap(), Some(base), "growth-induced compression must cap at pre-step holding");

        // 3. Bank shrinks back to `base`, and XNU compresses/swaps another +2 GB
        //    of apps to refill `free` by +2 GB (`Δfree == Δevicted_anon`):
        //    `cap` MUST NOT lift or clear!
        let t3 = start + Duration::from_secs(3);
        boundary.observe(make_obs(t3, t3, base, base, base, 3200 * MB, 3500 * MB, seismic::PressureLevel::Normal));
        let t4 = start + Duration::from_secs(4);
        boundary.observe(make_obs(t4, t4, base, base, base, 3200 * MB, 3500 * MB, seismic::PressureLevel::Normal));
        assert_eq!(
            boundary.cap(),
            Some(base),
            "XNU compression/swap-out refill must never be mistaken for an exogenous app exit"
        );

        // 4. Standing Warn under scarcity blocks growth and steps cap down while
        //    compression (`evicted_anon`) keeps rising.
        let t5 = start + Duration::from_secs(5);
        boundary.observe(make_obs(t5, t5, base, base, base, 100 * MB, 3500 * MB, seismic::PressureLevel::Warn));
        assert!(!boundary.admits_growth(), "standing Warn under scarcity must block growth");
        let t6 = start + Duration::from_secs(6);
        boundary.observe(make_obs(t6, t6, base, base, base, 100 * MB, 4000 * MB, seismic::PressureLevel::Warn));
        let t7 = start + Duration::from_secs(7);
        boundary.observe(make_obs(t7, t7, base, base, base, 100 * MB, 4500 * MB, seismic::PressureLevel::Warn));
        assert_eq!(boundary.pressed(), Some(seismic::PressureLevel::Warn));
        assert_eq!(boundary.cap(), Some(base - unit));

        // 5. Real app exits: `free` jumps +6 GB while `evicted_anon` stays flat
        //    (or drops) and pressure returns to Normal -> cap lifts cleanly!
        let t8 = start + Duration::from_secs(8);
        boundary.observe(make_obs(t8, t8, base - unit, base - unit, base - unit, 6 * GB, 3000 * MB, seismic::PressureLevel::Normal));
        assert_eq!(boundary.cap(), None, "genuine app exit freeing RAM lifts cap cleanly");

        // 6. Standing Critical pressure reacts on `live_at` (250 ms) even when
        //    `paging.counted.at` stays frozen inside macOS's 1 s
        //    `host_statistics64` cache window (#383).
        let t9 = start + Duration::from_secs(9);
        boundary.observe(make_obs(t9, t9, base, base, base, 100 * MB, 3000 * MB, seismic::PressureLevel::Critical));
        assert_eq!(boundary.pressed(), None, "first standing Critical reading arms dwell timer");
        let t9_300ms = t9 + Duration::from_millis(300);
        boundary.observe(make_obs(t9, t9_300ms, base, base, base, 100 * MB, 3000 * MB, seismic::PressureLevel::Critical));
        assert_eq!(
            boundary.pressed(),
            Some(seismic::PressureLevel::Critical),
            "standing Critical dwell (250 ms) must fire on live_at without waiting 1 s for host_statistics64"
        );
        assert_eq!(boundary.cap(), Some(base - unit));
    }

    /// Regression for #393: `windows_uma_bank_reserve` provides non-zero WDDM/UMA
    /// headroom across 16 GiB (Radeon 780M), 32 GiB (Arc 140V), and 128 GiB
    /// (Strix Halo) Windows APUs, capped at `total / 4` on small synthetic stores.
    #[test]
    fn windows_uma_bank_reserve_scales_and_bounds_cleanly() {
        assert_eq!(windows_uma_bank_reserve(16 * GB), 512 * MB);
        assert_eq!(windows_uma_bank_reserve(32 * GB), GB);
        assert_eq!(windows_uma_bank_reserve(64 * GB), 2 * GB);
        assert_eq!(windows_uma_bank_reserve(128 * GB), 2 * GB);
        assert_eq!(windows_uma_bank_reserve(GB), 256 * MB, "small synthetic store capped at total / 4");
        assert_eq!(windows_uma_bank_reserve(0), 0);
    }

    /// Regression for #383: a 1-slot (`unit = 85 MB`) bank growth under scarcity
    /// on a 64 GB Mac that causes XNU to compress ~1 slot (`85 MB`) of other
    /// apps (`evicted_anon += 85 MB`) must immediately trigger
    /// `step_compression_harm` and cap at `step.from`, instead of slipping under
    /// `threshold / 2` (`622 MB`) and ratcheting endlessly one slot at a time.
    #[test]
    fn issue_383_single_slot_compression_ratchet_caps_immediately_under_scarcity() {
        let mut boundary = Boundary::default();
        let start = Instant::now();
        let unit = 85 * MB;
        let band = 1244 * MB;
        let page = 16 * 1024;
        let mac_lag = Duration::from_secs(1);
        let base = 42 * GB;
        let grown = base + unit;

        let make_obs = |at: Instant, held: u64, free: u64, evicted_anon: u64| Observed {
            paging: Paging {
                harm: Some(seismic::Harm { machine: 0, own: 0 }),
                page_bytes: page,
                cold: 0,
                own_cold: None,
                evicted_anon,
                swap_used: evicted_anon,
                pressure: Some(seismic::PressureLevel::Normal),
                counted: seismic::Counted { at, lag: mac_lag },
            },
            live_at: at,
            reclaim_band: band,
            held,
            allocated: held,
            live_allocated: held,
            free,
            room: free,
            unit,
            others_step: 0,
            events: 0,
            committed: 10 * GB,
        };

        // Baseline settled under scarcity.
        boundary.observe(make_obs(start, base, 400 * MB, 2 * GB));
        // Grow by 1 slot (`unit = 85 MB`) -> XNU compresses 85 MB of other apps.
        let t1 = start + Duration::from_secs(2);
        boundary.observe(make_obs(t1, grown, 400 * MB, 2 * GB + unit));
        assert_eq!(
            boundary.cap(),
            Some(base),
            "1-slot growth causing 1-slot OS compression under scarcity must cap at step.from immediately"
        );
    }

    /// Regression for #614: on macOS Metal,
    /// 1. Normal-pressure growth that compresses idle desktop apps in DRAM
    ///    (`evicted_anon` rising while `swap_used` stays flat, `pressure == Normal`,
    ///    and other-app decompressions `harm == 0`) does NOT false-fire
    ///    `step_compression_harm` (even when pages moved straight from `active`
    ///    into the compressor during a single startup burst).
    /// 2. A multi-GB bulk startup burst (`+4.5 GB`) whose tail spills `+500 MB`
    ///    into actual disk swap (`swap_used += 500 MB`) trims only the `500 MB`
    ///    overshoot (`cap = held - 500 MB`), and NEVER double-subtracts on a
    ///    subsequent reading of the same open step (`!step.harmed`).
    /// 3. Active other-app decompressions (`harm > 0`) or `Warn` pressure
    ///    alongside compression immediately trigger `step_compression_harm`.
    #[test]
    fn issue_614_in_ram_cold_conversion_and_bulk_tail_trim_preserve_safe_headroom() {
        let mut boundary = Boundary::default();
        let start = Instant::now();
        let unit = 134 * MB;
        let band = 512 * MB;
        let page = 16 * 1024;
        let mac_lag = Duration::from_secs(1);

        let make_obs = |at: Instant,
                        held: u64,
                        free: u64,
                        evicted_anon: u64,
                        swap_used: u64,
                        pressure: seismic::PressureLevel| Observed {
            paging: Paging {
                harm: Some(seismic::Harm { machine: 0, own: 0 }),
                page_bytes: page,
                cold: 0,
                own_cold: None,
                evicted_anon,
                swap_used,
                pressure: Some(pressure),
                counted: seismic::Counted { at, lag: mac_lag },
            },
            live_at: at,
            reclaim_band: band,
            others_step: 0,
            allocated: held,
            live_allocated: held,
            held,
            room: held + free,
            free,
            unit,
            events: 0,
            committed: 7 * GB,
        };

        // Calm baseline with 16 GiB idle desktop app in RAM (0 swap).
        let base = 21 * GB;
        boundary.observe(make_obs(start, base, 5 * GB, 0, 0, seismic::PressureLevel::Normal));
        let t1 = start + Duration::from_secs(1);
        boundary.observe(make_obs(t1, base, 5 * GB, 0, 0, seismic::PressureLevel::Normal));
        assert!(boundary.judges());

        // 1. Growth of +7.6 GB causes XNU to compress 11.6 GB of idle desktop
        //    apps in DRAM (`evicted_anon = 11.6 GB`, `swap_used = 0`, `harm = 0`,
        //    `pressure = Normal`): no spurious cap!
        let grown_clean = base + 7600 * MB;
        let t2 = start + Duration::from_secs(2);
        boundary.observe(make_obs(
            t2,
            grown_clean,
            300 * MB,
            11600 * MB,
            0,
            seismic::PressureLevel::Normal,
        ));
        assert_eq!(
            boundary.cap(),
            None,
            "pure in-RAM compression of idle apps with zero swap and zero decompressions must not cap"
        );

        // Settle the step over one quiet lag window.
        let t3 = start + Duration::from_secs(3);
        boundary.observe(make_obs(t3, grown_clean, 300 * MB, 11600 * MB, 0, seismic::PressureLevel::Normal));
        let t4 = start + Duration::from_secs(4);
        boundary.observe(make_obs(t4, grown_clean, 300 * MB, 11600 * MB, 0, seismic::PressureLevel::Normal));
        assert!(boundary.admits_growth());

        // 2. Bulk +4.5 GB growth burst spills +500 MB into APFS SSD swap:
        //    cap trims only the 500 MB swap overshoot, NOT reverting 4.5 GB.
        let burst = grown_clean + 4500 * MB;
        let t5 = start + Duration::from_secs(5);
        boundary.observe(make_obs(
            t5,
            burst,
            200 * MB,
            12100 * MB,
            500 * MB,
            seismic::PressureLevel::Normal,
        ));
        let expected_cap = burst - 500 * MB;
        assert_eq!(
            boundary.cap(),
            Some(expected_cap),
            "multi-GB burst with 500 MB swap overshoot must trim only 500 MB, not revert 4.5 GB to step.from"
        );

        // 3. Subsequent reading on the same open step after shrinking to `expected_cap`
        //    MUST NOT double-subtract the same 500 MB swap overshoot!
        let t6 = start + Duration::from_secs(6);
        boundary.observe(make_obs(
            t6,
            expected_cap,
            700 * MB,
            12100 * MB,
            500 * MB,
            seismic::PressureLevel::Normal,
        ));
        assert_eq!(
            boundary.cap(),
            Some(expected_cap),
            "same open harmed step must never double-subtract its own eviction overshoot"
        );
    }

    /// Issue #568: on Windows WDDM asymmetric BIOS-split APUs (96 GiB BIOS
    /// VRAM + 31.78 GiB OS RAM), every `vkAllocateMemory` / `cuMemAlloc` in
    /// BIOS VRAM still consumes Windows virtual commit 1:1. `with_dedicated_free`
    /// must bound combined immediate supply by `HostSample::commit_headroom`,
    /// keep `used = total - supply` drift-free as allocations consume commit
    /// 1:1, and never lift negative OS supply when commit is exhausted.
    #[test]
    fn with_dedicated_free_bounds_by_wddm_commit_headroom_with_zero_drift() {
        const MIB: u64 = 1 << 20;
        const GIB: u64 = 1 << 30;
        let now = Instant::now();
        let os_ram = 34_118_959_104u64; // ~31.78 GiB (bogdanvarlamov Strix Halo 96/32)
        let dedicated = 96 * GIB; // 103,079,215,104 B
        let dedicated_budget = 97_925_251_072u64; // 91.20 GiB

        let mk_sample = |os_free: i64, commit: Option<u64>| seismic::HostSample {
            at: now,
            page_bytes: 4096,
            total: os_ram,
            supply: seismic::Supply {
                free_beyond_target: os_free,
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
            commit_headroom: commit,
        };

        // 1. Tight Windows commit (55 GiB) bounds combined immediate_supply to 55 GiB
        //    even though `os_free (20 GiB) + dedicated_budget (91.2 GiB) = 111.2 GiB`.
        let s0 = mk_sample((20 * GIB) as i64, Some(55 * GIB));
        let r0 = Reading::host(&s0).with_dedicated_free(dedicated, dedicated_budget);
        assert_eq!(r0.total(), os_ram + dedicated);
        assert_eq!(r0.os_immediate_supply(), (20 * GIB) as i64);
        assert_eq!(r0.dedicated_free(), 35 * GIB);
        assert_eq!(r0.immediate_supply(), (55 * GIB) as i64);
        let used0 = i128::from(r0.total()) - r0.supply().signed_total();

        // 2. Allocating 10 GiB in BIOS VRAM reduces both `dedicated_free` and
        //    Windows `commit_headroom` by 10 GiB -> `used = total - supply` grows
        //    by exactly +10 GiB (zero accounting drift for `others = used - in_use`).
        let s1 = mk_sample((20 * GIB) as i64, Some(45 * GIB));
        let r1 = Reading::host(&s1).with_dedicated_free(dedicated, dedicated_budget - 10 * GIB);
        assert_eq!(r1.immediate_supply(), (45 * GIB) as i64);
        let used1 = i128::from(r1.total()) - r1.supply().signed_total();
        assert_eq!(used1 - used0, i128::from(10 * GIB));

        // 3. With a 300 GB pagefile (`commit_headroom = 280 GiB`), dedicated_free
        //    is unconstrained by commit while `os_immediate_supply` stays exact.
        let s_big_pf = mk_sample((20 * GIB) as i64, Some(280 * GIB));
        let r_big_pf = Reading::host(&s_big_pf).with_dedicated_free(dedicated, dedicated_budget);
        assert_eq!(r_big_pf.dedicated_free(), dedicated_budget);
        assert_eq!(r_big_pf.immediate_supply(), (20 * GIB + dedicated_budget) as i64);
        assert_eq!(r_big_pf.os_immediate_supply(), (20 * GIB) as i64);

        // 4. Exhausted commit (`0`) with negative OS supply (`-100 MiB`) adds 0
        //    dedicated free and never lifts supply back to positive.
        let s_zero = mk_sample(-(100 * MIB as i64), Some(0));
        let r_zero = Reading::host(&s_zero).with_dedicated_free(dedicated, dedicated_budget);
        assert_eq!(r_zero.dedicated_free(), 0);
        assert_eq!(r_zero.immediate_supply(), -(100 * MIB as i64));
    }
}
