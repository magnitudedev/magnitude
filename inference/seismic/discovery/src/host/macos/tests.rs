use super::super::{Counted, PressureLevel, WiredLimit};
use super::memory::{
    compressed_saving, compressed_stored, file_floor, paired, pressure_level, swap_free,
    wired_limit, Served, Snapshot, STATISTICS_WINDOW,
};
use super::*;
use seismic_topology::{flat_nodes, CacheSize, HostNode, PciLocation};
use std::collections::BTreeMap;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

const GB: u64 = 1 << 30;

/// Serializes tests that exercise the process-global `SERVED` snapshot history.
static SAMPLE_HISTORY_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A Mac as a test states it: the sysctls it reports, every other name
/// unreported. Its Mach counts are zero: a sample reads them of the
/// running OS alone.
struct Mac {
    sysctls: BTreeMap<String, Vec<u8>>,
    parallelism: NonZeroUsize,
    profiler_json: Option<Vec<u8>>,
    vm_wire_count: u32,
    iogpu_in_use: Option<u64>,
}

impl Mac {
    /// A Mac of 64 GB and a quota of one CPU, reporting nothing else.
    fn new() -> Self {
        Self {
            sysctls: BTreeMap::new(),
            parallelism: NonZeroUsize::MIN,
            profiler_json: None,
            vm_wire_count: 0,
            iogpu_in_use: None,
        }
        .count("hw.memsize", 64 * GB)
    }

    /// The Mac with `name` reporting `value`, a 64-bit count.
    fn count(mut self, name: &str, value: u64) -> Self {
        self.sysctls.insert(name.into(), value.to_ne_bytes().to_vec());
        self
    }

    /// The Mac with `counts` reported, each `(name, value)`.
    fn counts(self, counts: &[(&str, u64)]) -> Self {
        counts
            .iter()
            .fold(self, |mac, (name, value)| mac.count(name, *value))
    }

    /// The Mac with `name` reporting the NUL-terminated string `value`.
    fn text(mut self, name: &str, value: &str) -> Self {
        let mut bytes = value.as_bytes().to_vec();
        bytes.push(0);
        self.sysctls.insert(name.into(), bytes);
        self
    }
}

impl Sys for Mac {
    fn sysctl(&self, name: &str) -> Option<Vec<u8>> {
        self.sysctls.get(name).cloned()
    }
    fn vm_statistics(&self) -> libc::vm_statistics64 {
        libc::vm_statistics64 {
            wire_count: self.vm_wire_count,
            ..unsafe { std::mem::zeroed() }
        }
    }
    fn task_vm(&self) -> TaskVm {
        TaskVm::default()
    }
    fn page(&self) -> u64 {
        16 << 10
    }
    fn parallelism(&self) -> NonZeroUsize {
        self.parallelism
    }
    fn hardware_profiler_json(&self) -> Option<Vec<u8>> {
        self.profiler_json.clone()
    }
    fn iogpu_in_use_memory(&self) -> Option<u64> {
        self.iogpu_in_use
    }
}

/// A compressor storing 1 GB in 4 GB saves three quarters of what it
/// compresses; one storing nothing is not counted to save anything.
#[test]
fn the_compressor_saves_what_it_does_not_store() {
    assert_eq!(compressed_saving(8 << 30, 1 << 30, 4 << 30), 6 << 30);
    assert_eq!(compressed_saving(8 << 30, 0, 0), 0);
    assert_eq!(compressed_stored(8 << 30, 1 << 30, 4 << 30), 2 << 30);
    assert_eq!(compressed_stored(8 << 30, 0, 0), 0);
}

/// A snapshot served again keeps the instant and the paging it was
/// first read with; a new one counts from when the sample before began,
/// never more than the window before it, with the paging read beside it.
#[test]
fn a_snapshot_pairs_with_the_paging_read_when_it_was_first_served() {
    let statistics = |decompressions| libc::vm_statistics64 {
        decompressions,
        ..unsafe { std::mem::zeroed() }
    };
    let start = Instant::now();
    let first = paired(None, statistics(10), start, 3, 0, 0, None, None);
    assert_eq!(
        (first.counted, first.own),
        (
            Counted {
                at: start,
                lag: STATISTICS_WINDOW
            },
            3
        )
    );
    let again = paired(
        Some(Served {
            snapshot: first,
            began: start,
        }),
        statistics(10),
        start + Duration::from_millis(40),
        5,
        0,
        0,
        None,
        None,
    );
    assert_eq!(
        (again.counted, again.own),
        (
            Counted {
                at: start,
                lag: STATISTICS_WINDOW
            },
            3
        )
    );
    let began = start + Duration::from_millis(40);
    let fresh = paired(
        Some(Served {
            snapshot: again,
            began,
        }),
        statistics(12),
        start + Duration::from_millis(70),
        6,
        0,
        0,
        None,
        None,
    );
    assert_eq!(
        (fresh.counted, fresh.own),
        (
            Counted {
                at: start + Duration::from_millis(70),
                lag: Duration::from_millis(30)
            },
            6
        )
    );
    let late = paired(
        Some(Served {
            snapshot: fresh,
            began,
        }),
        statistics(13),
        start + Duration::from_secs(5),
        7,
        0,
        0,
        None,
        None,
    );
    assert_eq!(
        late.counted,
        Counted {
            at: start + Duration::from_secs(5),
            lag: STATISTICS_WINDOW
        }
    );
}

/// The file floor is the file pages standing where the OS compressed
/// more than was free above its target (excluding speculative pages as
/// `vm.page_free_count` does), held across calm free recovery (so freeing our
/// own memory never fabricates phantom `clean_cache` from mapped binaries),
/// and clamped to current external pages whenever files are evicted or closed.
#[test]
fn the_file_floor_is_what_the_os_keeps_as_it_compresses() {
    let statistics = |compressions, free, external| libc::vm_statistics64 {
        compressions,
        free_count: free,
        external_page_count: external,
        ..unsafe { std::mem::zeroed() }
    };
    let snapshot = |statistics, file_floor| Snapshot {
        statistics,
        counted: Counted {
            at: Instant::now(),
            lag: STATISTICS_WINDOW,
        },
        own: 0,
        file_floor,
        iogpu_in_use: None,
    };
    let target = 4000;
    let bg = 50_000;
    assert_eq!(file_floor(None, &statistics(0, 100_000, 120_000), target, bg, None), 0);
    let rest = snapshot(statistics(10, 100_000, 120_000), 0);
    assert_eq!(
        file_floor(Some(&rest), &statistics(5_000, 100_000, 120_000), target, bg, None),
        0
    );
    let pressed = statistics(30_000, 4_500, 95_000);
    assert_eq!(file_floor(Some(&rest), &pressed, target, bg, None), 95_000);
    assert_eq!(
        file_floor(Some(&rest), &pressed, target, bg, Some(PressureLevel::Warn)),
        95_000,
        "under Warn pressure, genuine compression exceeding eviction latches the floor"
    );
    assert_eq!(
        file_floor(Some(&rest), &pressed, target, bg, Some(PressureLevel::Normal)),
        0,
        "at PressureLevel::Normal, opportunistic background compression must not latch clean file cache"
    );
    // Under PressureLevel::Normal when XNU's compressor is already occupied and
    // active compression overwhelms file eviction (> 2x evicted) inside the
    // background reclaim band (e.g. macOS 26/27 compressing GBs while pressure
    // still reads Normal), latch the un-evictable mapped-binary floor.
    let active_comp_before = snapshot(
        libc::vm_statistics64 {
            compressions: 100_000,
            free_count: 10_000,
            external_page_count: 200_000,
            compressor_page_count: 200_000,
            ..unsafe { std::mem::zeroed() }
        },
        0,
    );
    let active_comp_after = libc::vm_statistics64 {
        compressions: 160_000,
        free_count: 8_000,
        external_page_count: 199_500,
        compressor_page_count: 220_000,
        ..unsafe { std::mem::zeroed() }
    };
    assert_eq!(
        file_floor(Some(&active_comp_before), &active_comp_after, target, bg, Some(PressureLevel::Normal)),
        199_500,
        "heavy Normal-pressure compression past file floor with occupied compressor latches floor"
    );
    // Standing Warn with low free RAM and occupied compressor latches the file
    // floor even when the compression burst already happened in an earlier tick.
    let warn_steady = libc::vm_statistics64 {
        compressions: 100_000,
        free_count: 10_000,
        external_page_count: 200_000,
        compressor_page_count: 200_000,
        ..unsafe { std::mem::zeroed() }
    };
    assert_eq!(
        file_floor(Some(&active_comp_before), &warn_steady, target, bg, Some(PressureLevel::Warn)),
        200_000,
        "standing Warn with low free and occupied compressor latches floor"
    );
    // When XNU actively drains gigabytes of clean file cache during a large
    // allocation burst (`evicted >= compressed`), clean cache is still being
    // reclaimed and must not be latched as an un-evictable floor.
    let pre_load = snapshot(statistics(100, 15_000, 611_000), 0);
    let during_load = statistics(12_000, 1_000, 500_000);
    assert_eq!(
        file_floor(Some(&pre_load), &during_load, target, bg, Some(PressureLevel::Warn)),
        0,
        "active file-cache eviction exceeding compressions must not latch file_floor"
    );
    let kept = snapshot(pressed, 95_000);
    // Without new compressions: floor stays standing (even when free recovers
    // above 4x target after our own shrink), clamped to current external pages.
    assert_eq!(
        file_floor(Some(&kept), &statistics(30_000, 7_000, 140_000), target, bg, None),
        95_000
    );
    assert_eq!(
        file_floor(Some(&kept), &statistics(30_000, 7_000, 80_000), target, bg, None),
        80_000
    );
    assert_eq!(
        file_floor(Some(&kept), &statistics(30_000, 60_000, 140_000), target, bg, None),
        95_000
    );
    assert_eq!(
        file_floor(Some(&kept), &statistics(60_000, 4_200, 88_000), target, bg, None),
        88_000
    );
    // Bulk file-cache writes (e.g. downloading a GGUF) growing `external`
    // while dipping `free` below `free_target`, or stray background
    // compressions <= `free_target` while `free < free_target`, must not
    // latch gigabytes of reclaimable clean file cache into `file_floor`.
    let pre_download = snapshot(statistics(100, 80_000, 90_000), 0);
    let during_download = statistics(12_000, 2_000, 640_679);
    assert_eq!(
        file_floor(Some(&pre_download), &during_download, target, bg, None),
        0,
        "growing file cache during download must not latch file_floor"
    );
    let post_download = snapshot(during_download, 0);
    let stray_bg_compression = statistics(12_000 + target, 2_000, 640_679);
    assert_eq!(
        file_floor(Some(&post_download), &stray_bg_compression, target, bg, None),
        0,
        "background compressions within free_target must not latch file_floor"
    );
    // Speculative pages are always excluded from `file_floor`.
    let mut with_spec = statistics(60_000, 4_200, 120_000);
    with_spec.speculative_count = 40_000;
    assert_eq!(
        file_floor(Some(&kept), &with_spec, target, bg, None),
        80_000,
        "speculative file pages are excluded from file_floor"
    );
}

/// Live `vm.page_pageable_external_count` exposes clean file cache without
/// subtracting XNU's proportional `vm.vm_page_xpmapped_min` watermark (which
/// scales to ~28-37% of `external` after large GGUF downloads on 16 GB Macs
/// even though non-executable file cache is 100% reclaimable).
#[test]
fn live_external_does_not_hide_clean_cache_behind_xpmapped_min() {
    let _guard = SAMPLE_HISTORY_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_sample_history();
    let mac = Mac::new().counts(&[
        ("vm.page_free_count", 13_832),
        ("vm.vm_page_free_target", 4_000),
        ("vm.page_pageable_external_count", 640_679),
        ("vm.vm_page_xpmapped_min", 177_971),
    ]);
    let s = sample(&mac);
    assert_eq!(s.supply.clean_cache, 640_679 * (16 << 10));
}

#[test]
fn reset_sample_history_clears_latched_file_floor() {
    struct SequenceMac {
        base: Mac,
        vm: std::sync::Mutex<libc::vm_statistics64>,
    }
    impl Sys for SequenceMac {
        fn sysctl(&self, name: &str) -> Option<Vec<u8>> {
            self.base.sysctl(name)
        }
        fn vm_statistics(&self) -> libc::vm_statistics64 {
            *self
                .vm
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
        }
        fn task_vm(&self) -> TaskVm {
            self.base.task_vm()
        }
        fn page(&self) -> u64 {
            self.base.page()
        }
        fn parallelism(&self) -> NonZeroUsize {
            self.base.parallelism()
        }
        fn hardware_profiler_json(&self) -> Option<Vec<u8>> {
            self.base.hardware_profiler_json()
        }
        fn iogpu_in_use_memory(&self) -> Option<u64> {
            self.base.iogpu_in_use_memory()
        }
    }

    let _guard = SAMPLE_HISTORY_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_sample_history();
    let page = 16u64 << 10;
    let base = Mac::new().counts(&[
        ("vm.page_free_count", 100_000),
        ("vm.vm_page_free_target", 4_000),
        ("vm.page_pageable_external_count", 120_000),
        ("kern.memorystatus_vm_pressure_level", 2),
    ]);
    let rest = libc::vm_statistics64 {
        compressions: 10,
        free_count: 100_000,
        external_page_count: 120_000,
        ..unsafe { std::mem::zeroed() }
    };
    let pressed = libc::vm_statistics64 {
        compressions: 30_000,
        free_count: 4_500,
        external_page_count: 95_000,
        ..unsafe { std::mem::zeroed() }
    };
    let mac = SequenceMac {
        base,
        vm: std::sync::Mutex::new(rest),
    };
    let _ = sample(&mac);
    *mac.vm.lock().unwrap() = pressed;
    let latched = sample(&mac);
    assert_eq!(
        latched.supply.clean_cache,
        (120_000 - 95_000) * page,
        "Warn compression latches file_floor and suppresses clean_cache"
    );

    // Clearing host sample history drops the latched floor so the next sample starts fresh.
    reset_sample_history();
    let fresh = sample(&mac);
    assert_eq!(
        fresh.supply.clean_cache,
        120_000 * page,
        "reset_sample_history clears latched file_floor for the next load preview"
    );
    reset_sample_history();
}

/// `iogpu.wired_limit_mb` of zero is the OS's default, which the ledger
/// reads as the device's working set; a limit set is read in bytes.
#[test]
fn a_wired_limit_of_zero_is_the_os_default() {
    assert_eq!(
        wired_limit(&Mac::new().count("iogpu.wired_limit_mb", 0)),
        Some(WiredLimit::OsDefault)
    );
    assert_eq!(
        wired_limit(&Mac::new().count("iogpu.wired_limit_mb", 40_960)),
        Some(WiredLimit::Set(40 * GB))
    );
}

/// macOS 13's `debug.iogpu.wired_limit`, in bytes, is the limit where
/// `iogpu.wired_limit_mb` is not defined; zero is the OS's default.
#[test]
fn macos_13s_wired_limit_is_read_in_bytes() {
    assert_eq!(
        wired_limit(&Mac::new().count("debug.iogpu.wired_limit", 36 * GB)),
        Some(WiredLimit::Set(36 * GB))
    );
    assert_eq!(
        wired_limit(&Mac::new().count("debug.iogpu.wired_limit", 0)),
        Some(WiredLimit::OsDefault)
    );
}

/// A Mac reporting none of the optional sysctls (an Intel Mac defines
/// no IOGPU sysctl) reads each one's documented value: no wired
/// figures, free swap or pressure level.
#[test]
fn the_optional_sysctls_unreported_read_their_documented_values() {
    let mac = Mac::new();
    assert_eq!(wired_limit(&mac), None, "no IOGPU stack wires host RAM");
    assert_eq!(swap_free(&mac), 0);
    assert_eq!(pressure_level(&mac), None);
    assert_eq!(capacity(&mac).value, 64 * GB);
    assert_eq!(
        device_node(
            &mac,
            PciLocation {
                domain: 0,
                bus: 0,
                device: 0
            }
        ),
        HostNode::Any
    );
}

/// Without performance levels every core is one performance level: the
/// physical cores, or each CPU of the quota.
#[test]
fn without_performance_levels_every_core_is_one_performance_level() {
    let intel = processors(&Mac::new().counts(&[("hw.physicalcpu", 6), ("hw.logicalcpu", 12)]));
    assert_eq!(intel.performance_cores(), 6);
    assert!(intel.nodes()[0]
        .cores
        .iter()
        .all(|core| core.threads.len() == 2));
    let counted = processors(&Mac {
        parallelism: NonZeroUsize::new(4).unwrap(),
        ..Mac::new()
    });
    assert_eq!(counted.performance_cores(), 4);
    assert_eq!(counted.nodes(), flat_nodes(counted.allowed()));
    assert_eq!(processors(&Mac::new()).performance_cores(), 1);
}

/// Three performance levels (an Apple M6 reports `hw.nperflevels` 3):
/// level 0 is the performance cores, the rest efficiency cores.
#[test]
fn of_three_performance_levels_the_first_is_the_performance_cores() {
    let mac = Mac::new().counts(&[
        ("hw.nperflevels", 3),
        ("hw.perflevel0.physicalcpu", 4),
        ("hw.perflevel0.logicalcpu", 4),
        ("hw.perflevel1.physicalcpu", 6),
        ("hw.perflevel1.logicalcpu", 6),
        ("hw.perflevel2.physicalcpu", 2),
        ("hw.perflevel2.logicalcpu", 2),
    ]);
    let processors = processors(&mac);
    assert_eq!(processors.nodes()[0].cores.len(), 12);
    assert_eq!(processors.performance_cores(), 4);
    assert!(processors.nodes()[0].cores[..4]
        .iter()
        .all(|core| core.performance));
}

/// The reported caches are the highest level each core type reports,
/// over its instances; where a core type's sharing is not reported, the
/// largest L2 reported; with no cache reported, `CacheSize::UNREPORTED`.
#[test]
fn the_last_level_cache_falls_back_to_the_largest_l2() {
    let levels = Mac::new().counts(&[
        ("hw.nperflevels", 2),
        ("hw.perflevel0.logicalcpu", 10),
        ("hw.perflevel0.l2cachesize", 16 << 20),
        ("hw.perflevel0.cpusperl2", 5),
        ("hw.perflevel1.logicalcpu", 4),
        ("hw.perflevel1.l2cachesize", 4 << 20),
    ]);
    assert_eq!(
        last_level_cache(&levels),
        CacheSize {
            bytes: 16 << 20,
            is_last_level: false,
        },
        "no sharing for level 1: the largest L2"
    );
    let shared = levels.count("hw.perflevel1.cpusperl2", 4);
    assert_eq!(
        last_level_cache(&shared),
        CacheSize {
            bytes: (2 * 16 + 4) << 20,
            is_last_level: false,
        }
    );
    assert_eq!(
        last_level_cache(&Mac::new().count("hw.l2cachesize", 256 << 10)),
        CacheSize {
            bytes: 256 << 10,
            is_last_level: false,
        }
    );
    assert_eq!(last_level_cache(&Mac::new()), CacheSize::UNREPORTED);
}

/// A Mac reporting none of the CPU's identifying sysctls is identified
/// by its architecture alone.
#[test]
fn a_cpu_reporting_no_identity_is_its_architecture() {
    assert_eq!(
        cpu_identity(&Mac::new()),
        format!("unknown;arch={}", std::env::consts::ARCH)
    );
}

#[test]
fn os_build_and_cpu_model_read_sysctls_with_fallbacks() {
    let bare = Mac::new();
    assert_eq!(os_build(&bare), "macOS");
    assert_eq!(cpu_model(&bare), format!("CPU ({})", std::env::consts::ARCH));
    let mac = bare
        .text("kern.osproductversion", "15.7.9")
        .text("kern.osversion", "24G830")
        .text("machdep.cpu.brand_string", "Apple M4 Pro");
    assert_eq!(os_build(&mac), "macOS 15.7.9 (24G830)");
    assert_eq!(cpu_model(&mac), "Apple M4 Pro");
}

#[test]
fn firmware_reads_hw_model_and_system_profiler_json() {
    let mac = Mac {
        profiler_json: Some(
            br#"{"SPHardwareDataType":[{"machine_name":"MacBook Pro"}]}"#.to_vec(),
        ),
        ..Mac::new().text("hw.model", "Mac16,11")
    };
    let fw = firmware(&mac);
    assert_eq!(fw.manufacturer, b"Apple");
    assert_eq!(fw.model, b"Mac16,11\0");
    assert_eq!(fw.name, b"MacBook Pro");
}

/// The machine's sample reads every figure, within the machine.
#[test]
fn the_host_sample_reads_within_the_machine() {
    let _guard = SAMPLE_HISTORY_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let sample = sample(&LiveSys);
    assert!(sample.supply.total() <= sample.total);
    assert!(sample.supply.cold_reclaimable <= sample.cold.machine && sample.cold.machine <= sample.total);
    assert_eq!(sample.cold.own, None);
    if let Some(wired) = sample.wired {
        assert!(wired.wire_count > 0 && wired.wire_count < sample.total);
    }
    let harm = sample.harm.expect("macOS counts the task's own paging");
    assert!(harm.own <= harm.machine);
    assert!(
        sample
            .own_reclaimed
            .is_some_and(|own| own.bytes < sample.total && own.stored <= own.bytes && own.exact),
        "macOS reports the task's compressed bytes"
    );
    assert!(sample.counted.at <= Instant::now() && sample.counted.lag <= STATISTICS_WINDOW);
}

/// `WiredFigures::wire_count` prefers IOGPU's `"In use system memory"` when
/// available and falls back to `vm_statistics64.wire_count` otherwise.
#[test]
fn wired_count_prefers_iogpu_in_use_memory_and_falls_back_to_vm_wire_count() {
    let _guard = SAMPLE_HISTORY_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let base = Mac::new().counts(&[
        ("vm.page_free_count", 100_000),
        ("vm.vm_page_free_target", 4_000),
        ("iogpu.wired_limit_mb", 0),
    ]);
    let with_iogpu = Mac {
        vm_wire_count: 120_000,
        iogpu_in_use: Some(256 << 20),
        ..base
    };
    let sample_iogpu = sample(&with_iogpu);
    let wired = sample_iogpu
        .wired
        .expect("iogpu.wired_limit_mb reports wired figures");
    assert_eq!(wired.limit, WiredLimit::OsDefault);
    assert_eq!(wired.wire_count, 256 << 20);
    assert_eq!(wired.at, sample_iogpu.at, "live IOGPU wire_count carries sample.at");

    let fallback = Mac {
        iogpu_in_use: None,
        ..with_iogpu
    };
    let sample_fallback = sample(&fallback);
    let wired_fallback = sample_fallback
        .wired
        .expect("fallback still reports wired figures");
    assert_eq!(wired_fallback.wire_count, 120_000 * (16 << 10));
    assert_eq!(
        wired_fallback.at, sample_fallback.counted.at,
        "fallback vm_statistics64 wire_count carries counted.at"
    );
}

/// On Apple Silicon, IORegistry `AGXAccelerator` → `PerformanceStatistics` →
/// `"In use system memory"` returns `Some(bytes)` strictly below machine-wide
/// `vm_statistics64.wire_count` (excluding XNU kernel wired pages).
#[test]
fn iogpu_in_use_memory_excludes_kernel_wired_pages() {
    let stats = LiveSys.vm_statistics();
    let vm_wired = u64::from(stats.wire_count) * LiveSys.page();
    let iogpu = LiveSys.iogpu_in_use_memory();
    if cfg!(target_arch = "aarch64") && wired_limit(&LiveSys).is_some() {
        let bytes = iogpu.expect("Apple Silicon AGXAccelerator reports In use system memory");
        assert!(
            bytes < vm_wired,
            "IOGPU in-use system memory ({bytes}) should be less than machine-wide vm_statistics64.wire_count ({vm_wired})"
        );
    } else if let Some(bytes) = iogpu {
        assert!(bytes < vm_wired);
    }
}

/// `reclaim_band` is `vm.vm_page_background_target` above the `free_target`
/// already subtracted from `free_beyond_target` (never double-counting
/// `free_target`), and `0` when unreported.
#[test]
fn reclaim_band_is_background_target_above_free_target() {
    let _guard = SAMPLE_HISTORY_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let page = 16 << 10;
    let total = 48 * GB;
    let base = Mac::new()
        .count("hw.memsize", total)
        .count("vm.page_free_count", 100_000)
        .count("vm.vm_page_free_target", 4_000);
    // Unreported `vm.vm_page_background_target` yields 0 (no double-counting).
    assert_eq!(sample(&base).reclaim_band, 0);

    // 48 GiB reserve_pages = 48 GiB / 256 / 16 KiB = 12_288 pages (192 MiB);
    // background_target = 50_000 pages -> reclaim_band = (50_000 - 12_288) * 16 KiB.
    let with_bg = base.count("vm.vm_page_background_target", 50_000);
    let s = sample(&with_bg);
    assert_eq!(s.reclaim_band, (50_000 - 12_288) * page);
}

/// On Apple Silicon, high non-GPU kernel wired pages clamp the effective GPU
/// wired ceiling against physical RAM minus `reclaim_band`, while normal clean
/// Macs retain `WiredLimit::OsDefault`.
#[test]
fn high_non_gpu_wired_clamps_wired_ceiling_against_physical_ram() {
    let _guard = SAMPLE_HISTORY_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_sample_history();
    let page = 16 << 10;
    let total = 64 * GB;
    let base = Mac::new().counts(&[
        ("hw.memsize", total),
        ("vm.page_free_count", 100_000),
        ("vm.vm_page_free_target", 4_000),
        ("vm.vm_page_background_target", 50_000),
        ("iogpu.wired_limit_mb", 0),
    ]);
    // 18 GiB total vm_wired with only 2 GiB in IOGPU -> 16 GiB non-GPU kernel
    // wired -> physical cap ~47.4 GiB (< 80% of 64 GiB) clamps OsDefault.
    let heavy_kernel = Mac {
        vm_wire_count: ((18 * GB) / page) as u32,
        iogpu_in_use: Some(2 * GB),
        ..base
    };
    let s = sample(&heavy_kernel);
    let wired = s.wired.expect("wired figures reported");
    assert_eq!(wired.wire_count, 2 * GB);
    assert_eq!(
        wired.limit,
        WiredLimit::Set(total - 16 * GB - s.reclaim_band),
        "high non-GPU kernel wired pages must bound effective GPU wired limit below physical RAM"
    );
}

/// Issue #383: macOS dynamic APFS SSD swap (`vm.swapusage.xsu_avail`) must
/// never inflate `cold_reclaimable`, while live `xsu_used` continues to update
/// `evicted_anon` immediately.
#[test]
fn swap_avail_is_excluded_from_cold_reclaimable_while_swap_used_updates_evicted_anon() {
    let _guard = SAMPLE_HISTORY_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_sample_history();
    let page = 16u64 << 10;
    let swap = libc::xsw_usage {
        xsu_total: 32 * GB,
        xsu_avail: 30 * GB,
        xsu_used: 2 * GB,
        xsu_pagesize: page as u32,
        xsu_encrypted: 1,
    };
    let swap_bytes: [u8; std::mem::size_of::<libc::xsw_usage>()] =
        unsafe { std::mem::transmute_copy(&swap) };
    let mut base = Mac::new().counts(&[
        ("vm.page_free_count", 100_000),
        ("vm.vm_page_free_target", 4_000),
    ]);
    base.sysctls.insert("vm.swapusage".into(), swap_bytes.to_vec());

    struct ColdMac {
        base: Mac,
        stats: libc::vm_statistics64,
    }
    impl Sys for ColdMac {
        fn sysctl(&self, name: &str) -> Option<Vec<u8>> { self.base.sysctl(name) }
        fn vm_statistics(&self) -> libc::vm_statistics64 { self.stats }
        fn task_vm(&self) -> TaskVm { self.base.task_vm() }
        fn page(&self) -> u64 { self.base.page() }
        fn parallelism(&self) -> NonZeroUsize { self.base.parallelism() }
        fn hardware_profiler_json(&self) -> Option<Vec<u8>> { self.base.hardware_profiler_json() }
        fn iogpu_in_use_memory(&self) -> Option<u64> { self.base.iogpu_in_use_memory() }
    }

    // 10 GiB inactive anon, empty compressor, 30 GiB APFS swap available:
    // `cold_reclaimable` must be 0 (never backed by disk swap), while
    // `evicted_anon` reflects live `xsu_used` (2 GiB).
    let mac = ColdMac {
        base,
        stats: libc::vm_statistics64 {
            inactive_count: ((10 * GB) / page) as u32,
            ..unsafe { std::mem::zeroed() }
        },
    };
    let s = sample(&mac);
    assert_eq!(s.cold.machine, 10 * GB);
    assert_eq!(
        s.supply.cold_reclaimable, 0,
        "dynamic APFS swap xsu_avail must never count as cold_reclaimable"
    );
    assert_eq!(s.evicted_anon, 2 * GB, "live swap xsu_used still updates evicted_anon");
    reset_sample_history();
}

/// Issue #383: live `vm.compressor_bytes_used` and
/// `vm.compressor_segment_pages_compressed` update `evicted_anon`,
/// `cold_reclaimable`, and `own_reclaimed.stored` immediately even while
/// `host_statistics64` serves a 1 s-cached snapshot, and `non_gpu_wired`
/// stays invariant without 1 s skew when `iogpu_in_use_memory` changes inside
/// the cached snapshot window.
#[test]
fn live_compressor_and_paired_iogpu_eliminate_1s_host_statistics_skew() {
    let _guard = SAMPLE_HISTORY_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_sample_history();
    let page = 16u64 << 10;
    let total = 64 * GB;

    struct LiveMac {
        sysctls: std::sync::Mutex<BTreeMap<String, Vec<u8>>>,
        stats: libc::vm_statistics64,
        iogpu: std::sync::Mutex<Option<u64>>,
        task_compressed: u64,
    }
    impl Sys for LiveMac {
        fn sysctl(&self, name: &str) -> Option<Vec<u8>> {
            self.sysctls.lock().unwrap().get(name).cloned()
        }
        fn vm_statistics(&self) -> libc::vm_statistics64 { self.stats }
        fn task_vm(&self) -> TaskVm {
            TaskVm { compressed: self.task_compressed, ..TaskVm::default() }
        }
        fn page(&self) -> u64 { 16 << 10 }
        fn parallelism(&self) -> NonZeroUsize { NonZeroUsize::MIN }
        fn hardware_profiler_json(&self) -> Option<Vec<u8>> { None }
        fn iogpu_in_use_memory(&self) -> Option<u64> { *self.iogpu.lock().unwrap() }
    }

    let mut map = BTreeMap::new();
    for (k, v) in [
        ("hw.memsize", total),
        ("vm.page_free_count", 100_000),
        ("vm.vm_page_free_target", 4_000),
        ("vm.vm_page_background_target", 50_000),
        ("iogpu.wired_limit_mb", 0),
        ("vm.compressor_bytes_used", 0),
        ("vm.compressor_segment_pages_compressed", 0),
    ] {
        map.insert(k.into(), v.to_ne_bytes().to_vec());
    }
    // Cached `host_statistics64`: 18 GiB total wired, 8 GiB inactive anon, 0 compressor.
    let cached_stats = libc::vm_statistics64 {
        wire_count: ((18 * GB) / page) as u32,
        inactive_count: ((8 * GB) / page) as u32,
        ..unsafe { std::mem::zeroed() }
    };
    let mac = LiveMac {
        sysctls: std::sync::Mutex::new(map),
        stats: cached_stats,
        iogpu: std::sync::Mutex::new(Some(2 * GB)),
        task_compressed: 4 * GB,
    };

    // Sample 1: captures `non_gpu_wired = 18 - 2 = 16 GiB`, compressor = 0.
    let s1 = sample(&mac);
    assert_eq!(s1.evicted_anon, 0);
    assert_eq!(s1.supply.cold_reclaimable, 0);
    assert_eq!(s1.own_reclaimed.unwrap().stored, 0);
    let cap1 = s1.wired.unwrap().limit;
    assert_eq!(cap1, WiredLimit::Set(total - 16 * GB - s1.reclaim_band));

    // Inside the 1 s `host_statistics64` cache window:
    // - XNU compresses 4 GiB logical into 1 GiB compressed (3 GiB evicted_anon, 75% saving).
    // - Metal wires +6 GiB (`iogpu_in_use`: 2 GiB -> 8 GiB), while `vm_statistics64` is still cached!
    {
        let mut s = mac.sysctls.lock().unwrap();
        s.insert("vm.compressor_bytes_used".into(), GB.to_ne_bytes().to_vec());
        s.insert(
            "vm.compressor_segment_pages_compressed".into(),
            ((4 * GB) / page).to_ne_bytes().to_vec(),
        );
    }
    *mac.iogpu.lock().unwrap() = Some(8 * GB);

    let s2 = sample(&mac);
    assert_eq!(s2.evicted_anon, 3 * GB, "live compressor sysctls report 3 GiB evicted_anon immediately");
    assert_eq!(
        s2.supply.cold_reclaimable,
        6 * GB,
        "live 75% compressor ratio applied to 8 GiB cold immediately without 1 s lag"
    );
    assert_eq!(
        s2.own_reclaimed.unwrap().stored,
        GB,
        "live 25% stored ratio applied to task.compressed immediately"
    );
    let wired2 = s2.wired.unwrap();
    assert_eq!(wired2.wire_count, 8 * GB, "live IOGPU wire_count jumps immediately to 8 GiB");
    assert_eq!(
        wired2.limit, cap1,
        "paired snapshot non_gpu_wired stays 16 GiB with zero 1 s skew when IOGPU grows"
    );
    reset_sample_history();
}

#[test]
fn macos_user_reserve_preserves_used_and_deducts_above_free_target() {
    let _guard = SAMPLE_HISTORY_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    reset_sample_history();
    let page = 16u64 << 10;
    let total = 64 * GB;
    let free_target_pages = (256 << 20) / page;
    let mac = Mac::new().counts(&[
        ("hw.memsize", total),
        ("vm.page_free_count", (16 * GB) / page),
        ("vm.vm_page_free_target", free_target_pages),
        ("vm.page_pageable_external_count", (8 * GB) / page),
    ]);

    let base = super::memory::sample_with_limits(&mac, &seismic_topology::StoreMemoryLimit::default());
    let base_used = i128::from(base.total) - i128::from(base.supply.balance());

    // Reserve at or below applied `free_target` (256 MiB) is a strict no-op.
    let at_floor = super::memory::sample_with_limits(
        &mac,
        &seismic_topology::StoreMemoryLimit {
            max_bytes: Some(40 * GB),
            reserve_bytes: Some(256 << 20),
        },
    );
    assert_eq!(at_floor.total, base.total);
    assert_eq!(at_floor.supply, base.supply);

    // Reserve of 6 GiB deducts only the excess above 256 MiB and keeps `used` invariant.
    let extra = 6 * GB - (256 << 20);
    let limited = super::memory::sample_with_limits(
        &mac,
        &seismic_topology::StoreMemoryLimit {
            max_bytes: Some(40 * GB),
            reserve_bytes: Some(6 * GB),
        },
    );
    assert_eq!(limited.total, total - extra);
    assert_eq!(limited.supply.total(), base.supply.total() - extra);
    assert_eq!(
        i128::from(limited.total) - i128::from(limited.supply.balance()),
        base_used,
        "macOS reserve_bytes must keep used invariant"
    );
    reset_sample_history();
}
