//! Normalized, OS- and backend-neutral memory observation value types.
//!
//! These pure value types live in `seismic-memory` so both the process memory
//! ledger (`crate::ledger`) and hardware discovery (`seismic-discovery`,
//! `seismic-native-target`) share one canonical representation without any
//! reverse dependency from discovery into memory accounting.
//!
//! OS probes, platform calibration (such as 32-bit counter widening), and
//! event-loop open/wait stay in `seismic-discovery` and `seismic-native-target`.

use std::time::{Duration, Instant};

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
/// process (a Linux cgroup's, `RLIMIT_AS`, its memory nodes', a Windows
/// job's), read again at every sample, and its supply the least any of
/// them leaves.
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
    /// This process's own anonymous memory the OS holds outside RAM at the
    /// sample, compressed or swapped ([`OwnReclaimed`]): what of the
    /// process's allocations `total − supply` no longer shows. Read live
    /// with `supply`, never a counter.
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
    pub lag: Lag,
    /// Extra bytes subtracted from `total` and `supply.free_beyond_target` by a
    /// user-configured host reserve beyond the OS floor (0 when unconfigured or
    /// already covered by the OS floor). Used to report physical OS free RAM
    /// without conflating user reserve with "Other apps".
    pub user_reserve: u64,
    /// User-configured hard ceiling (`MemoryLimits::host.max_bytes`) on bytes
    /// Magnitude itself may hold in host/unified RAM. Never shifts
    /// `used = total - supply`, so zero accounting drift is introduced.
    pub user_cap: Option<u64>,
}

/// What the OS can give a taker without writing anyone's dirty data, in
/// bytes, in its three parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Supply {
    /// Free pages less the floor the OS keeps free by reclaiming, negative
    /// where the OS has fallen below that floor (pages taken of its reserve
    /// that its reclaim has not yet refilled), so a fall of free memory
    /// shows whole, above the floor or below it.
    pub free_beyond_target: i64,
    /// File pages no one has dirtied, which the OS drops without writing.
    pub clean_cache: u64,
    /// What compressing or swapping the cold anonymous pages frees, bounded
    /// by where they can go.
    pub cold_reclaimable: u64,
}

impl Supply {
    /// The three parts together, signed: below zero where the OS is short
    /// of its own floor by more than its cache and cold pages give.
    pub fn balance(&self) -> i64 {
        let rest = i64::try_from(self.clean_cache.saturating_add(self.cold_reclaimable))
            .expect("a store's bytes fit i64");
        self.free_beyond_target.saturating_add(rest)
    }

    /// The three parts together, signed in `i128` without `i64` saturation.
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

/// When a sample's counters show the machine, by the OS's mechanism that
/// serves them: every event at least `lag` before `at` shows in them, and
/// none after `at`. The counters are `cold`, `own_cold`, `harm` and the
/// wired count, read together, this process's share of `harm` just after
/// the machine's, so an event between the two is counted as its own and
/// never as another program's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counted {
    pub at: Instant,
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

/// macOS's wired figures: the system's GPU wired ceiling and what is wired.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WiredFigures {
    pub limit: WiredLimit,
    /// Bytes wired against the GPU's wired ceiling, ours included: on Apple
    /// Silicon, IOGPU's `AGXAccelerator` `PerformanceStatistics`
    /// `"In use system memory"` (live at [`HostSample::at`]), falling back to
    /// machine-wide `vm_statistics64.wire_count` (at [`HostSample::counted`])
    /// where `AGXAccelerator` is unavailable.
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
/// program's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Harm {
    pub machine: u64,
    pub own: u64,
}

/// The OS's memory pressure level now.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PressureLevel {
    Normal,
    /// macOS `kern.memorystatus_vm_pressure_level` warn; Linux PSI `some
    /// avg10 >= 1.0`; Windows the low-memory resource notification or commit
    /// headroom within the host safety floor.
    Warn,
    /// macOS critical; Linux PSI `full avg10 >= 0.5`; Windows critical
    /// commit exhaustion (`<= floor / 2`) or low-memory notification with
    /// physical availability within the host safety floor.
    Critical,
}

/// What ended a wait on an OS memory pressure event source.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PressureWake {
    /// The OS signalled a change of its memory pressure.
    Pressure,
    /// A waker explicitly ended the wait.
    Asked,
    /// The OS's pressure events ended and could not be set again.
    Lost,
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
    /// Windows job; within memcg's periodic statistics flush where a Linux
    /// cgroup's supply binds.
    pub growth: Duration,
}

/// A process of the machine, by its operating system's identifier: one the
/// service owns (a measurement job), or this one ([`Self::current`]).
#[derive(
    Clone,
    Copy,
    Debug,
    PartialEq,
    Eq,
    Hash,
    PartialOrd,
    Ord,
    serde::Serialize,
    serde::Deserialize,
)]
pub struct ProcessId(u32);

impl ProcessId {
    /// The process of the operating system's identifier `raw`.
    pub const fn of(raw: u32) -> Self {
        Self(raw)
    }

    /// This process.
    pub fn current() -> Self {
        Self(std::process::id())
    }

    /// The operating system's identifier.
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// What a process holds in a store at one reading.
///
/// Distinct from `Observed(0)`: `Unobserved` means the system reports no
/// footprint for the process (it ended, or the platform exposes no such
/// figure), whereas `Observed(0)` means the OS affirmatively reported zero.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProcessFootprint {
    Observed(u64),
    /// The system reports none for it: it ended, or reads no such figure.
    Unobserved,
}

/// What a driver grants the process of a device store beyond what it uses
/// now, read in the same query as the usage its driver's memory was just
/// settled from: the two are of one instant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceGrantSample {
    pub left: u64,
    /// Admissible room on `DEVICE_LOCAL` heaps alone (when the backend
    /// distinguishes device-local from host-visible heaps, e.g. 2-heap
    /// unified Vulkan APUs). `None` when not separately reported.
    pub device_local_left: Option<u64>,
    /// Largest single-heap admissible room across `device_heaps`. `None` when
    /// not separately reported.
    pub max_block_left: Option<u64>,
}

impl DeviceGrantSample {
    /// A grant carrying only aggregate remaining room `left`.
    pub const fn of(left: u64) -> Self {
        Self {
            left,
            device_local_left: None,
            max_block_left: None,
        }
    }
}
