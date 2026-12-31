use super::super::{ColdPages, Limit, PressureLevel, ProcessLimitKind, PsiStallUs};
use super::limits::{diagnostics, limits, oom_floor, own_cgroup};
use super::memory::{host_total, reclaim_watermarks_and_cma, sample};
use super::*;
use seismic_topology::ReportedBy;
use std::time::Duration;

const GB: u64 = 1 << 30;

/// A machine's OS readings over a fixture tree of its own, removed on drop.
struct Machine(Tree);

impl Machine {
    fn new(name: &str) -> Self {
        let root = std::env::temp_dir().join(format!("seismic-linux-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        Self(Tree::new(root))
    }

    /// A machine whose process is in the cgroup `cgroup` (a
    /// `/proc/self/cgroup` text) with the mounts `mountinfo`.
    fn in_cgroup(name: &str, cgroup: &str, mountinfo: &str) -> Self {
        let machine = Self::new(name);
        machine.file("/proc/self/cgroup", cgroup);
        machine.file("/proc/self/mountinfo", mountinfo);
        machine
    }

    fn refuse(mut self, path: &str) -> Self {
        self.0.refused.push(PathBuf::from(path));
        self
    }
}

impl std::ops::Deref for Machine {
    type Target = Tree;
    fn deref(&self) -> &Tree {
        &self.0
    }
}

impl std::ops::DerefMut for Machine {
    fn deref_mut(&mut self) -> &mut Tree {
        &mut self.0
    }
}

impl Drop for Machine {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0.root);
    }
}

fn cgroup_v2(cgroup: &str, limit_bytes: u64, used_bytes: u64) -> Limit {
    Limit {
        kind: ProcessLimitKind::CgroupV2 { cgroup: cgroup.into() },
        limit_bytes,
        used_bytes,
        reclaimable_bytes: 0,
        floor_bytes: super::limits::oom_floor(limit_bytes, false),
    }
}

fn cgroup_v2_high(cgroup: &str, limit_bytes: u64, used_bytes: u64) -> Limit {
    Limit {
        kind: ProcessLimitKind::CgroupV2High { cgroup: cgroup.into() },
        limit_bytes,
        used_bytes,
        reclaimable_bytes: 0,
        floor_bytes: 0,
    }
}

/// The v1 page counter's maximum as `hierarchical_memory_limit` shows it
/// for no limit, of 4 KiB pages.
fn v1_unlimited() -> u64 {
    i64::MAX as u64 / 4096 * 4096
}

const V2_MOUNT: &str = "30 25 0:26 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime shared:4 - cgroup2 cgroup2 rw,nsdelegate\n";
const V1_MOUNTS: &str = "\
24 21 0:22 / /sys/fs/cgroup ro,nosuid,nodev,noexec shared:9 - tmpfs tmpfs ro,mode=755
33 24 0:29 / /sys/fs/cgroup/memory rw,nosuid,nodev,noexec,relatime shared:15 - cgroup cgroup rw,memory
34 24 0:30 / /sys/fs/cgroup/cpu,cpuacct rw,nosuid,nodev,noexec,relatime shared:16 - cgroup cgroup rw,cpu,cpuacct
";

/// 16 GiB with 8 GiB free, as `/proc/meminfo` writes it.
const MEMINFO: &str = "MemTotal:       16777216 kB\nMemFree:         8388608 kB\n";

// Fallbacks: each reading past its last source is its documented value.

/// The zone watermark floor is the zones' low watermarks summed, in pages;
/// `sample()` takes `max(zone_floor, oom_floor(total, swap_disabled))`.
#[test]
fn the_floor_is_the_zones_low_watermarks() {
    let machine = Machine::new("floor-zoneinfo");
    machine.file("/proc/meminfo", MEMINFO);
    machine.file(
        "/proc/zoneinfo",
        "Node 0, zone   Normal\n  pages free     3\n        min      10\n        low      12\n        high     14\n        protection: (0, 0)\nNode 0, zone DMA32\n        low      5\n",
    );
    assert_eq!(reclaim_watermarks_and_cma(&*machine, 16 * GB, 4096), (17 * 4096, 2 * 4096, 0, 0));
    let s = sample(&*machine);
    let expected_floor = (17 * 4096).max(oom_floor(16 * GB, false));
    assert_eq!(s.applied_floor, expected_floor);
    assert_eq!(s.supply.free_beyond_target, (8 * GB - expected_floor) as i64);
    assert_eq!(s.reclaim_band, 2 * 4096);
}

/// Where `/proc/zoneinfo` is refused, the zone watermark floor is the kernel's
/// formula from its tunables: `min_free + max(min_free / 4, total × scale /
/// 10000)`, and `sample()` takes `max(zone_floor, oom_floor)`.
#[test]
fn the_floor_is_the_kernels_formula_where_zoneinfo_is_refused() {
    let machine = Machine::new("floor-formula").refuse("/proc/zoneinfo");
    machine.file("/proc/meminfo", MEMINFO);
    machine.file("/proc/sys/vm/min_free_kbytes", "67584\n");
    machine.file("/proc/sys/vm/watermark_scale_factor", "10\n");
    let min_free = 67584 * 1024;
    let distance = (min_free / 4).max(16 * GB * 10 / 10_000);
    let zone_floor = min_free + distance;
    assert_eq!(zone_floor, 86_507_520);
    assert_eq!(reclaim_watermarks_and_cma(&*machine, 16 * GB, 4096), (zone_floor, distance, 0, 0));
    let s = sample(&*machine);
    let expected_floor = zone_floor.max(oom_floor(16 * GB, false));
    assert_eq!(s.applied_floor, expected_floor);
    assert_eq!(s.supply.free_beyond_target, (8 * GB - expected_floor) as i64);
    assert_eq!(s.reclaim_band, distance);
}

/// Where the tunables are refused too, the formula takes the kernel's
/// defaults: `min_free_kbytes` = `int_sqrt(16 GiB in KiB × 16)` = 16384
/// KiB, scale factor 10.
#[test]
fn the_floor_takes_the_kernels_defaults_where_the_tunables_are_refused() {
    let machine = Machine::new("floor-defaults")
        .refuse("/proc/zoneinfo")
        .refuse("/proc/sys/vm");
    machine.file("/proc/meminfo", MEMINFO);
    machine.file("/proc/sys/vm/min_free_kbytes", "67584\n");
    let distance = 16 * GB * 10 / 10_000;
    let zone_floor = 16384 * 1024 + distance;
    assert_eq!(reclaim_watermarks_and_cma(&*machine, 16 * GB, 4096), (zone_floor, distance, 0, 0));
    let expected_floor = zone_floor.max(oom_floor(16 * GB, false));
    assert_eq!(sample(&*machine).supply.free_beyond_target, (8 * GB - expected_floor) as i64);
}

/// Where `/proc/meminfo` is missing, `MemTotal` and `MemFree` are
/// `sysinfo`'s, tagged with `ReportedBy::LinuxSysinfo`.
#[test]
fn total_and_free_are_sysinfos_where_meminfo_is_missing() {
    let mut machine = Machine::new("sysinfo");
    machine.sysinfo = (32 * GB, 20 * GB);
    machine.file("/proc/zoneinfo", "Node 0, zone   Normal\n        low      1\n");
    let total = host_total(&*machine);
    assert_eq!((total.value, total.by), (32 * GB, ReportedBy::LinuxSysinfo));
    let sample = sample(&*machine);
    let expected_floor = 4096u64.max(oom_floor(32 * GB, false));
    assert_eq!(sample.total, 32 * GB);
    assert_eq!(sample.applied_floor, expected_floor);
    assert_eq!(sample.supply.free_beyond_target, (20 * GB - expected_floor) as i64);
}

/// Clean cache, cold pages and free swap are 0 where `/proc/meminfo` has
/// none of them, or not all of the cache's four counts.
#[test]
fn clean_cache_cold_and_swap_are_zero_where_meminfo_has_none() {
    let machine = Machine::new("no-cache");
    machine.file("/proc/meminfo", MEMINFO);
    let sample_of = |meminfo: &str| {
        machine.file("/proc/meminfo", meminfo);
        sample(&*machine)
    };
    let bare = sample_of(MEMINFO);
    assert_eq!(
        (bare.supply.clean_cache, bare.cold.machine, bare.supply.cold_reclaimable),
        (0, 0, 0)
    );
    let no_dirty = sample_of(&format!(
        "{MEMINFO}Active(file): 100 kB\nInactive(file): 100 kB\nWriteback: 0 kB\nInactive(anon): 50 kB\n"
    ));
    assert_eq!(
        (no_dirty.supply.clean_cache, no_dirty.cold.machine, no_dirty.supply.cold_reclaimable),
        (0, 50 * 1024, 0)
    );
    let whole = sample_of(&format!(
        "{MEMINFO}Active(file): 100 kB\nInactive(file): 100 kB\nDirty: 20 kB\nWriteback: 10 kB\nInactive(anon): 50 kB\nSwapFree: 30 kB\n"
    ));
    assert_eq!(
        (whole.supply.clean_cache, whole.cold.machine, whole.supply.cold_reclaimable),
        (170 * 1024, 50 * 1024, 30 * 1024)
    );
    let with_shmem = sample_of(&format!(
        "{MEMINFO}Active(file): 100 kB\nInactive(file): 100 kB\nDirty: 20 kB\nWriteback: 10 kB\nShmem: 80 kB\nMapped: 80 kB\n"
    ));
    assert_eq!(
        with_shmem.supply.clean_cache,
        170 * 1024,
        "Shmem is on anon/unevictable LRU, never in Active(file)+Inactive(file); mapped Shmem must not reduce clean file cache"
    );
    let with_managed_gpu_mapped = sample_of(&format!(
        "{MEMINFO}Active(file): 100 kB\nInactive(file): 100 kB\nDirty: 20 kB\nWriteback: 10 kB\nShmem: 50 kB\nMapped: 800000 kB\n"
    ));
    assert_eq!(
        with_managed_gpu_mapped.supply.clean_cache,
        170 * 1024,
        "NR_FILE_MAPPED (Mapped:) includes non-LRU driver mappings such as cuMemAllocManaged and must not erase clean file LRU cache"
    );
}

/// With no PSI anywhere there is no pressure level; with the machine's
/// refused, the cgroup's is it; with both, the higher. Sub-percent micro
/// stalls remain Normal; sustained >= 1% some stall is Warn, >= 0.5% full is
/// Critical.
#[test]
fn pressure_is_none_without_psi_and_the_cgroups_without_the_machines() {
    let psi = |some: &str, full: &str| {
        format!("some avg10={some} avg60=0.00 avg300=0.00\nfull avg10={full} avg60=0.00 avg300=0.00\n")
    };
    let machine = Machine::in_cgroup("pressure", "0::/app\n", V2_MOUNT);
    machine.file("/proc/meminfo", MEMINFO);
    assert_eq!(sample(&*machine).pressure, None);
    machine.file("/sys/fs/cgroup/app/memory.pressure", &psi("0.12", "0.00"));
    assert_eq!(sample(&*machine).pressure, Some(PressureLevel::Normal));
    machine.file("/sys/fs/cgroup/app/memory.pressure", &psi("1.50", "0.00"));
    assert_eq!(sample(&*machine).pressure, Some(PressureLevel::Warn));
    machine.file("/proc/pressure/memory", &psi("0.00", "0.00"));
    assert_eq!(sample(&*machine).pressure, Some(PressureLevel::Warn));
    machine.file("/proc/pressure/memory", &psi("1.50", "0.60"));
    assert_eq!(sample(&*machine).pressure, Some(PressureLevel::Critical));
}

/// Instantaneous PSI stall rate (`Δtotal_us / Δwall_us`) drops immediately to
/// `Normal` once a stall ends even while Linux's 10-second `avg10` moving
/// average remains elevated, preventing multi-second HostRam shrink ratchets.
#[test]
fn psi_tracker_uses_instantaneous_total_rate_and_ignores_stale_avg10_tail() {
    use super::memory::{parse_psi_reading, PsiTracker};
    use std::path::Path;
    use std::time::Instant;

    let mut tracker = PsiTracker::default();
    let path = Path::new("/proc/pressure/memory");
    let t0 = Instant::now();

    // First sample falls back to `avg10` (active full stall >= 0.5%).
    let r0 = parse_psi_reading(
        "some avg10=2.40 avg60=0.40 avg300=0.10 total=100000\nfull avg10=0.80 avg60=0.15 avg300=0.05 total=50000\n",
    )
    .expect("valid psi");
    assert_eq!(tracker.observe(path, t0, r0), PressureLevel::Critical);

    // 500 ms later: stall has completely stopped (`Δtotal = 0`), even though
    // `avg10` is still 0.72% (decays over 10s). Instantaneous rate is 0% -> Normal!
    let r1 = parse_psi_reading(
        "some avg10=2.10 avg60=0.40 avg300=0.10 total=100000\nfull avg10=0.72 avg60=0.15 avg300=0.05 total=50000\n",
    )
    .expect("valid psi");
    assert_eq!(
        tracker.observe(path, t0 + Duration::from_millis(500), r1),
        PressureLevel::Normal
    );

    // 500 ms later: genuine ongoing `some` stall of 8_000 us over 500_000 us (1.6% >= 1.0%) -> Warn.
    let r2 = parse_psi_reading(
        "some avg10=1.80 avg60=0.40 avg300=0.10 total=108000\nfull avg10=0.60 avg60=0.15 avg300=0.05 total=50000\n",
    )
    .expect("valid psi");
    assert_eq!(
        tracker.observe(path, t0 + Duration::from_millis(1000), r2),
        PressureLevel::Warn
    );

    // 500 ms later: genuine ongoing `full` stall of 4_000 us over 500_000 us (0.8% >= 0.5%) -> Critical.
    let r3 = parse_psi_reading(
        "some avg10=2.00 avg60=0.40 avg300=0.10 total=112000\nfull avg10=0.20 avg60=0.15 avg300=0.05 total=54000\n",
    )
    .expect("valid psi");
    assert_eq!(
        tracker.observe(path, t0 + Duration::from_millis(1500), r3),
        PressureLevel::Critical
    );
}

/// End-to-end `sample()` PSI rate tracking uses the fixture's deterministic
/// clock rather than wall time: advancing the clock past `PSI_MIN_DELTA` with
/// unchanged `total=` drops immediately to `Normal`, while an active `total=`
/// increment raises `Warn`/`Critical` deterministically.
#[test]
fn sample_psi_tracks_instantaneous_rate_deterministically() {
    let mut machine = Machine::in_cgroup("psi-rate", "0::/app\n", V2_MOUNT);
    machine.file("/proc/meminfo", MEMINFO);
    machine.file(
        "/proc/pressure/memory",
        "some avg10=2.40 avg60=0.40 avg300=0.10 total=100000\nfull avg10=0.80 avg60=0.15 avg300=0.05 total=50000\n",
    );
    assert_eq!(sample(&*machine).pressure, Some(PressureLevel::Critical));

    machine.advance(Duration::from_millis(500));
    machine.file(
        "/proc/pressure/memory",
        "some avg10=2.10 avg60=0.40 avg300=0.10 total=100000\nfull avg10=0.72 avg60=0.15 avg300=0.05 total=50000\n",
    );
    assert_eq!(sample(&*machine).pressure, Some(PressureLevel::Normal));

    machine.advance(Duration::from_millis(500));
    machine.file(
        "/proc/pressure/memory",
        "some avg10=0.10 avg60=0.10 avg300=0.10 total=108000\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=50000\n",
    );
    assert_eq!(sample(&*machine).pressure, Some(PressureLevel::Warn));
}

/// A sub-10ms (`< PSI_MIN_DELTA`) poll after a calm delta MUST preserve the
/// prior valid window's classified level (`Normal`) instead of silently falling
/// back to the 10-second decaying `avg10` (`5.0` -> `Critical`), and must not
/// starve the next valid delta window.
#[test]
fn psi_tracker_sub_min_delta_poll_preserves_last_level_without_avg10_fallback() {
    use super::memory::{parse_psi_reading, PsiTracker};
    use std::path::Path;
    use std::time::Instant;

    let mut tracker = PsiTracker::default();
    let path = Path::new("/proc/pressure/memory");
    let t0 = Instant::now();

    // Initial observation uses `avg10` (5.0 -> Critical).
    let r0 = parse_psi_reading(
        "some avg10=5.00 avg60=1.00 avg300=0.50 total=100000\nfull avg10=5.00 avg60=1.00 avg300=0.50 total=50000\n",
    )
    .expect("valid psi");
    assert_eq!(tracker.observe(path, t0, r0), PressureLevel::Critical);

    // 100 ms later with Δtotal == 0: instantaneous rate is 0% -> Normal.
    let r1 = parse_psi_reading(
        "some avg10=5.00 avg60=1.00 avg300=0.50 total=100000\nfull avg10=5.00 avg60=1.00 avg300=0.50 total=50000\n",
    )
    .expect("valid psi");
    assert_eq!(
        tracker.observe(path, t0 + Duration::from_millis(100), r1),
        PressureLevel::Normal
    );

    // 3 ms later (< PSI_MIN_DELTA = 10 ms), e.g. a concurrent thread polling:
    // MUST stay Normal and NOT revert to `avg10 = 5.0` (Critical).
    assert_eq!(
        tracker.observe(path, t0 + Duration::from_millis(103), r1),
        PressureLevel::Normal
    );

    // 15 ms after r1 (12 ms after the sub-10ms poll): baseline remained at
    // t0+100ms, so Δfull = 200 us over 15_000 us (1.33% >= 0.5%) -> Critical.
    let r2 = parse_psi_reading(
        "some avg10=0.10 avg60=0.10 avg300=0.10 total=100200\nfull avg10=0.10 avg60=0.10 avg300=0.10 total=50200\n",
    )
    .expect("valid psi");
    assert_eq!(
        tracker.observe(path, t0 + Duration::from_millis(115), r2),
        PressureLevel::Critical
    );
}

/// `HostSample::psi_stall_us` reports exact monotonic machine and cgroup
/// `full total=` microsecond counters independently so consumers can measure
/// their own quiet intervals without sharing process-global PSI state.
#[test]
fn sample_psi_stall_us_reports_exact_monotonic_machine_and_cgroup_full_totals() {
    let machine = Machine::in_cgroup("psi-stall-us", "0::/app\n", V2_MOUNT);
    machine.file("/proc/meminfo", MEMINFO);
    assert_eq!(sample(&*machine).psi_stall_us, None);

    machine.file(
        "/sys/fs/cgroup/app/memory.pressure",
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=200\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=12345\n",
    );
    assert_eq!(
        sample(&*machine).psi_stall_us,
        Some(PsiStallUs {
            machine_full_us: None,
            cgroup_full_us: Some(12345),
        })
    );

    machine.file(
        "/proc/pressure/memory",
        "some avg10=1.12 avg60=0.50 avg300=0.10 total=20000000000\nfull avg10=1.12 avg60=0.50 avg300=0.10 total=11684804491\n",
    );
    let s0 = sample(&*machine);
    assert_eq!(
        s0.psi_stall_us,
        Some(PsiStallUs {
            machine_full_us: Some(11_684_804_491),
            cgroup_full_us: Some(12345),
        })
    );

    machine.file(
        "/proc/pressure/memory",
        "some avg10=1.12 avg60=0.50 avg300=0.10 total=20000000100\nfull avg10=1.12 avg60=0.50 avg300=0.10 total=11684804591\n",
    );
    machine.file(
        "/sys/fs/cgroup/app/memory.pressure",
        "some avg10=0.00 avg60=0.00 avg300=0.00 total=500\nfull avg10=0.00 avg60=0.00 avg300=0.00 total=12745\n",
    );
    let s1 = sample(&*machine);
    assert_eq!(
        s1.psi_stall_us
            .unwrap()
            .delta_full_us_since(s0.psi_stall_us.unwrap()),
        Some(400),
        "delta takes max(machine=+100us, cgroup=+400us) independently"
    );
}

/// Without `/proc/vmstat` there is no harm, even with the own cgroup's
/// refaults.
#[test]
fn harm_is_none_without_vmstat() {
    let machine = Machine::in_cgroup("no-harm", "0::/app.scope\n", V2_MOUNT);
    machine.file("/proc/meminfo", MEMINFO);
    machine.file(
        "/sys/fs/cgroup/app.scope/memory.stat",
        "workingset_refault_anon 5\nworkingset_refault_file 6\n",
    );
    machine.file(
        "/sys/fs/cgroup/app.scope/cgroup.procs",
        &format!("{}\n", std::process::id()),
    );
    machine.file("/sys/fs/cgroup/app.scope/cgroup.stat", "nr_descendants 0\n");
    assert_eq!(sample(&*machine).harm, None);
    machine.file(
        "/proc/vmstat",
        "workingset_refault_anon 30\nworkingset_refault_file 40\n",
    );
    assert_eq!(
        sample(&*machine).harm,
        Some(super::super::Harm { machine: 70, own: 11 })
    );
}

/// Where `vm.stat_interval` is missing it is the kernel's default, 1 s:
/// the counters lag by it rounded up to the next second, 2 s.
#[test]
fn stat_interval_is_one_second_where_missing() {
    let machine = Machine::new("stat-interval");
    machine.file("/proc/meminfo", MEMINFO);
    let lag = sample(&*machine).counted.lag;
    assert!(lag >= Duration::from_secs(2) && lag < Duration::from_secs(3), "{lag:?}");
}

/// Where no cgroup hierarchy is mounted, no cgroup limits the process,
/// and no container line is reported.
#[test]
fn no_cgroup_mount_gives_no_limit() {
    let machine = Machine::in_cgroup("unmounted", "0::/docker/abc\n", "");
    assert!(limits(&*machine).is_empty());
    assert!(diagnostics(&*machine).is_empty());
    let v1 = Machine::in_cgroup("unmounted-v1", "2:memory:/docker/abc\n", "");
    assert!(limits(&*v1).is_empty());
}

// Defects fixed.

/// cgroup v2: every visible level that sets a limit is reported, innermost
/// first, separating hard `memory.max` (`CgroupV2`) from soft `memory.high`
/// (`CgroupV2High`, when strictly below `memory.max`); the root (no
/// `memory.max` or `memory.high`) none.
#[test]
fn v2_reports_every_limited_level_up_to_the_root() {
    let machine = Machine::in_cgroup(
        "v2-levels",
        "0::/user.slice/user-1.slice/app.scope\n",
        V2_MOUNT,
    );
    let level = |path: &str, max: &str, high: &str, current: &str| {
        machine.file(&format!("/sys/fs/cgroup{path}/memory.max"), max);
        machine.file(&format!("/sys/fs/cgroup{path}/memory.high"), high);
        machine.file(&format!("/sys/fs/cgroup{path}/memory.current"), current);
    };
    level("/user.slice/user-1.slice/app.scope", "max\n", "max\n", "400\n");
    level("/user.slice/user-1.slice", "5000\n", "4000\n", "900\n");
    level("/user.slice", "8000\n", "max\n", "1200\n");
    assert_eq!(
        limits(&*machine),
        [
            cgroup_v2("/user.slice/user-1.slice", 5000, 900),
            cgroup_v2_high("/user.slice/user-1.slice", 4000, 900),
            cgroup_v2("/user.slice", 8000, 1200)
        ]
    );
}

/// A level whose usage is missing is no limit, never an unknown one.
#[test]
fn a_v2_level_without_its_usage_is_no_limit() {
    let machine = Machine::in_cgroup("v2-no-usage", "0::/app\n", V2_MOUNT);
    machine.file("/sys/fs/cgroup/app/memory.max", "1000\n");
    assert!(limits(&*machine).is_empty());
}

/// cgroup v1: the own cgroup's `hierarchical_memory_limit`, an ancestor's
/// below its own (past any namespace), against the usage of the level that
/// sets it, which its siblings share, with that level's hierarchical clean
/// cache.
#[test]
fn v1_reads_the_hierarchical_limit_below_the_own_levels() {
    let machine = Machine::in_cgroup(
        "v1-hierarchical",
        "4:memory:/system.slice/svc.service\n3:cpu,cpuacct:/system.slice/svc.service\n1:name=systemd:/system.slice/svc.service\n",
        V1_MOUNTS,
    );
    let own = "/sys/fs/cgroup/memory/system.slice/svc.service";
    let slice = "/sys/fs/cgroup/memory/system.slice";
    machine.file(&format!("{own}/memory.limit_in_bytes"), &v1_unlimited().to_string());
    machine.file(&format!("{own}/memory.usage_in_bytes"), "1000\n");
    machine.file(
        &format!("{own}/memory.stat"),
        "hierarchical_memory_limit 3000\ntotal_active_file 1\n",
    );
    machine.file(&format!("{slice}/memory.limit_in_bytes"), "3000\n");
    machine.file(&format!("{slice}/memory.usage_in_bytes"), "2500\n");
    machine.file(
        &format!("{slice}/memory.stat"),
        "hierarchical_memory_limit 3000\ntotal_active_file 200\ntotal_inactive_file 400\ntotal_dirty 100\ntotal_writeback 50\n",
    );
    assert_eq!(
        limits(&*machine),
        [Limit {
            kind: ProcessLimitKind::CgroupV1 {
                cgroup: "/system.slice".into()
            },
            limit_bytes: 3000,
            used_bytes: 2500,
            reclaimable_bytes: 450,
            floor_bytes: 0,
        }]
    );
    machine.file(
        &format!("{own}/memory.stat"),
        &format!("hierarchical_memory_limit {}\n", v1_unlimited()),
    );
    assert!(limits(&*machine).is_empty(), "no limit up the hierarchy");
}

/// A hybrid host's memory limits are its v1 hierarchy's, a container's
/// v1 mount rooted at its own cgroup.
#[test]
fn a_hybrid_container_reads_its_v1_cgroup() {
    let machine = Machine::in_cgroup(
        "hybrid-container",
        "13:misc:/docker/abc\n2:memory:/docker/abc\n1:name=systemd:/docker/abc\n0::/docker/abc\n",
        "1294 1287 0:78 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime - tmpfs tmpfs rw,mode=755\n\
         1296 1294 0:34 /docker/abc /sys/fs/cgroup/memory ro,nosuid,nodev,noexec,relatime master:16 - cgroup cgroup rw,memory\n",
    );
    machine.file("/sys/fs/cgroup/memory/memory.usage_in_bytes", "1500\n");
    machine.file("/sys/fs/cgroup/memory/memory.stat", "hierarchical_memory_limit 4000\n");
    assert_eq!(
        limits(&*machine),
        [Limit {
            kind: ProcessLimitKind::CgroupV1 { cgroup: "/".into() },
            limit_bytes: 4000,
            used_bytes: 1500,
            reclaimable_bytes: 0,
            floor_bytes: 0,
        }]
    );
}

/// A cgroup v2 limit credits only clean file cache, never more than its
/// usage, and binds the sample where it leaves the least.
#[test]
fn v2_headroom_credits_only_clean_file_cache() {
    let machine = Machine::in_cgroup("v2-cache", "0::/worker\n", V2_MOUNT);
    machine.file("/sys/fs/cgroup/worker/memory.max", "1000\n");
    machine.file("/sys/fs/cgroup/worker/memory.current", "900\n");
    for (stat, reclaimable, remaining) in [
        ("active_file 200\ninactive_file 400\nfile_dirty 100\nfile_writeback 50\nanon 300\n", 450, 550),
        ("active_file 200\ninactive_file 400\nfile_dirty 100\nfile_writeback 50\nfile_mapped 900\n", 450, 550),
        ("active_file 300\ninactive_file 300\nfile_dirty 700\nfile_writeback 0\n", 0, 100),
        ("active_file 0\ninactive_file 600\nfile_writeback 0\n", 0, 100),
        ("active_file 600\ninactive_file 600\nfile_dirty 0\nfile_writeback 0\n", 900, 1000),
    ] {
        machine.file("/sys/fs/cgroup/worker/memory.stat", stat);
        let limits = limits(&*machine);
        assert_eq!((limits[0].used_bytes, limits[0].reclaimable_bytes), (900, reclaimable));
        assert_eq!(limits[0].scope(u64::MAX).supply.balance(), remaining);
    }
    // A real multi-GiB container reserves a 2 GiB OOM-safety floor below
    // `memory.max`; when swap is disabled (`memory.swap.max = 0`), it raises
    // the OOM-safety floor cap to 4 GiB while still crediting both clean
    // `active_file` and `inactive_file` (invariant to non-LRU `file_mapped`).
    let limit = 30 * GB;
    let current = 20 * GB;
    machine.file("/sys/fs/cgroup/worker/memory.max", &format!("{limit}\n"));
    machine.file("/sys/fs/cgroup/worker/memory.current", &format!("{current}\n"));
    machine.file(
        "/sys/fs/cgroup/worker/memory.stat",
        &format!(
            "active_file {}\ninactive_file {}\nfile_dirty 0\nfile_writeback 0\nfile_mapped {}\n",
            2 * GB,
            2 * GB,
            10 * GB
        ),
    );
    let container = &limits(&*machine)[0];
    assert_eq!(container.used_bytes, current + 2 * GB, "2 GiB OOM-safety floor reserved");
    assert_eq!(container.reclaimable_bytes, 4 * GB, "non-LRU file_mapped must not erase clean file LRU cache");
    assert_eq!(container.scope(u64::MAX).supply.balance(), (limit - current - 2 * GB + 4 * GB) as i64);
    machine.file("/sys/fs/cgroup/worker/memory.swap.max", "0\n");
    let swapless = &limits(&*machine)[0];
    assert_eq!(swapless.used_bytes, current + limit / 12, "swapless OOM-safety floor reserved");
    assert_eq!(
        swapless.reclaimable_bytes,
        4 * GB,
        "swapless cgroup retains both clean active_file and inactive_file alongside swapless oom_floor"
    );
    machine.file("/sys/fs/cgroup/worker/memory.swap.max", "max\n");
    // Small real container (128 MiB) scales proportionally without exceeding the limit.
    let small_limit = 128 * 1024 * 1024;
    machine.file("/sys/fs/cgroup/worker/memory.max", &format!("{small_limit}\n"));
    machine.file("/sys/fs/cgroup/worker/memory.current", "0\n");
    machine.file("/sys/fs/cgroup/worker/memory.stat", "active_file 0\ninactive_file 0\nfile_dirty 0\nfile_writeback 0\n");
    assert_eq!(limits(&*machine)[0].used_bytes, small_limit / 12);
}

/// `RLIMIT_AS` is a limit enforced against `VmSize`.
#[test]
fn rlimit_as_is_a_limit_against_vmsize() {
    let mut machine = Machine::new("rlimit-as");
    machine.address_space_limit = Some(8 * GB);
    machine.file("/proc/self/status", "VmPeak:\t 2097152 kB\nVmSize:\t 1048576 kB\n");
    assert_eq!(
        limits(&*machine),
        [Limit {
            kind: ProcessLimitKind::AddressSpace,
            limit_bytes: 8 * GB,
            used_bytes: GB,
            reclaimable_bytes: 0,
            floor_bytes: 0,
        }]
    );
    machine.address_space_limit = None;
    assert!(limits(&*machine).is_empty());
}

/// `cpuset.mems` allowing a strict subset of the nodes with memory limits
/// the process to theirs, their free pages above their own zones' low
/// watermarks; allowing every one, to none.
#[test]
fn cpuset_mems_a_strict_subset_limits_to_those_nodes() {
    let machine = Machine::new("cpuset-mems");
    machine.file("/sys/devices/system/node/has_memory", "0-2\n");
    machine.file(
        "/proc/zoneinfo",
        "Node 0, zone   Normal\n        low      1000\nNode 1, zone   Normal\n        low      100\nNode 2, zone   Normal\n        low      50\n",
    );
    machine.file(
        "/sys/devices/system/node/node1/meminfo",
        "Node 1 MemTotal:       16777216 kB\nNode 1 MemFree:         4194304 kB\nNode 1 Active(file):      102400 kB\nNode 1 Inactive(file):    102400 kB\nNode 1 Dirty:                  0 kB\nNode 1 Writeback:              0 kB\n",
    );
    machine.file(
        "/sys/devices/system/node/node2/meminfo",
        "Node 2 MemTotal:       16777216 kB\nNode 2 MemFree:        12582912 kB\n",
    );
    machine.file("/proc/self/status", "Mems_allowed:\t00000006\nMems_allowed_list:\t1-2\n");
    let expected_floor = (150 * 4096).max(oom_floor(32 * GB, false));
    assert_eq!(
        limits(&*machine),
        [Limit {
            kind: ProcessLimitKind::AllowedNodes { nodes: vec![1, 2] },
            limit_bytes: 32 * GB,
            used_bytes: 16 * GB + expected_floor,
            reclaimable_bytes: 200 * 1024 * 1024,
            floor_bytes: expected_floor,
        }]
    );
    machine.file("/proc/self/status", "Mems_allowed_list:\t0-2\n");
    assert!(limits(&*machine).is_empty());
}

/// A private namespace's root setting no memory limit is reported once;
/// one with rtx3090-b's 79.3 GB `memory.max` is a limit, not reported.
#[test]
fn an_unlimited_container_root_is_reported() {
    let machine = Machine::in_cgroup("container", "0::/\n", V2_MOUNT);
    machine.file("/sys/fs/cgroup/memory.max", "max\n");
    machine.file("/sys/fs/cgroup/memory.high", "max\n");
    machine.file("/sys/fs/cgroup/memory.current", "1000\n");
    let reported = diagnostics(&*machine);
    assert_eq!(reported.len(), 1);
    assert_eq!(reported[0].source, seismic_topology::DiagnosticSource::Host);
    assert!(reported[0].message.starts_with("container memory limit not set"));
    assert!(limits(&*machine).is_empty());
    machine.file("/sys/fs/cgroup/memory.max", "79337357312\n");
    assert!(diagnostics(&*machine).is_empty());
    assert_eq!(limits(&*machine), [cgroup_v2("/", 79_337_357_312, 1000 + 2 * GB)]);
}

/// The host's own root cgroup (no `memory.max`) is no container.
#[test]
fn the_hosts_root_cgroup_is_not_reported() {
    let machine = Machine::in_cgroup("host-root", "0::/\n", V2_MOUNT);
    assert!(diagnostics(&*machine).is_empty());
}

// The own cgroup.

/// A cgroup v2 of this process alone is its own: its refaults, cold and
/// zswapped pages are this process's.
#[test]
fn a_cgroup_of_this_process_alone_counts_its_own_paging_and_cold_pages() {
    let machine = Machine::in_cgroup("own", "0::/app.scope\n", V2_MOUNT);
    machine.file("/proc/meminfo", MEMINFO);
    machine.file(
        "/proc/vmstat",
        "workingset_refault_anon 30\nworkingset_refault_file 40\n",
    );
    machine.file("/proc/self/status", "VmSwap:\t     100 kB\n");
    machine.file(
        "/sys/fs/cgroup/app.scope/memory.stat",
        "inactive_anon 300\nzswap 70\nworkingset_refault_anon 5\nworkingset_refault_file 6\n",
    );
    machine.file(
        "/sys/fs/cgroup/app.scope/cgroup.procs",
        &format!("{}\n", std::process::id()),
    );
    machine.file(
        "/sys/fs/cgroup/app.scope/cgroup.stat",
        "nr_descendants 0\nnr_dying_descendants 0\n",
    );
    assert_eq!(
        own_cgroup(&*machine),
        Some(PathBuf::from("/sys/fs/cgroup/app.scope"))
    );
    let sample = sample(&*machine);
    assert_eq!(
        sample.harm,
        Some(super::super::Harm { machine: 70, own: 11 })
    );
    assert_eq!(sample.cold, ColdPages { machine: 0, own: Some(300) });
    assert_eq!(
        sample.own_reclaimed.map(|own| (own.bytes, own.stored)),
        Some((100 * 1024, 70))
    );
}

/// A cgroup this process shares, by another member or a descendant, or
/// under cgroup v1 alone, is not its own: no count of it is this
/// process's.
#[test]
fn a_shared_cgroup_is_not_the_processs_own() {
    let pid = std::process::id();
    let own = |name: &str, procs: String, descendants: u32| {
        let machine = Machine::in_cgroup(name, "0::/session-2.scope\n", V2_MOUNT);
        machine.file("/sys/fs/cgroup/session-2.scope/cgroup.procs", &procs);
        machine.file(
            "/sys/fs/cgroup/session-2.scope/cgroup.stat",
            &format!("nr_descendants {descendants}\n"),
        );
        own_cgroup(&*machine)
    };
    assert!(own("shared-sole", format!("{pid}\n"), 0).is_some());
    assert_eq!(
        own("shared-member", format!("{pid}\n1\n"), 0),
        None,
        "another process in the cgroup"
    );
    assert_eq!(
        own("shared-descendant", format!("{pid}\n"), 1),
        None,
        "a descendant's counts in the cgroup's"
    );
    let v1 = Machine::in_cgroup("shared-v1", "4:memory:/svc\n", V1_MOUNTS);
    v1.file("/sys/fs/cgroup/memory/svc/cgroup.procs", &format!("{pid}\n"));
    assert_eq!(own_cgroup(&*v1), None);
}

/// `cpu_model` reads `/proc/cpuinfo`'s `model name`, falling back through ARM MIDR,
/// `/proc/cpuinfo`'s `Hardware`, `/proc/device-tree/model`, and finally `CPU (<arch>)`.
#[test]
fn cpu_model_reads_cpuinfo_or_falls_back() {
    let machine = Machine::new("cpu-model");
    assert_eq!(cpu_model(&*machine), format!("CPU ({})", std::env::consts::ARCH));
    machine.file("/proc/cpuinfo", "processor\t: 0\nmodel name\t: AMD EPYC 7763 64-Core Processor\n");
    assert_eq!(cpu_model(&*machine), "AMD EPYC 7763 64-Core Processor");
}

#[test]
fn cpu_model_decodes_arm_midr_graviton_and_big_little() {
    let graviton4 = Machine::new("cpu-model-graviton4");
    graviton4.file(
        "/proc/cpuinfo",
        "\
processor\t: 0
BogoMIPS\t: 2100.00
Features\t: fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics
CPU implementer\t: 0x41
CPU architecture: 8
CPU variant\t: 0x0
CPU part\t: 0xd4f
CPU revision\t: 1

processor\t: 1
CPU implementer\t: 0x41
CPU architecture: 8
CPU variant\t: 0x0
CPU part\t: 0xd4f
CPU revision\t: 1
",
    );
    assert_eq!(cpu_model(&*graviton4), "ARM Neoverse-V2");

    let graviton2 = Machine::new("cpu-model-graviton2");
    graviton2.file(
        "/proc/cpuinfo",
        "processor\t: 0\nCPU implementer\t: 0x41\nCPU part\t: 0xd0c\n",
    );
    assert_eq!(cpu_model(&*graviton2), "ARM Neoverse-N1");

    let big_little = Machine::new("cpu-model-big-little");
    big_little.file(
        "/proc/cpuinfo",
        "\
processor\t: 0
CPU implementer\t: 0x41
CPU part\t: 0xd05

processor\t: 1
CPU implementer\t: 0x41
CPU part\t: 0xd05

processor\t: 2
CPU implementer\t: 0x41
CPU part\t: 0xd0b

processor\t: 3
CPU implementer\t: 0x41
CPU part\t: 0xd0b
",
    );
    assert_eq!(cpu_model(&*big_little), "ARM Cortex-A55 / ARM Cortex-A76");
}

#[test]
fn cpu_model_falls_back_to_hardware_and_device_tree_model() {
    let dt = Machine::new("cpu-model-device-tree");
    dt.file(
        "/proc/cpuinfo",
        "processor\t: 0\nCPU implementer\t: 0x99\nCPU part\t: 0x999\n",
    );
    dt.file("/proc/device-tree/model", "Raspberry Pi 5 Model B Rev 1.0\0");
    assert_eq!(cpu_model(&*dt), "Raspberry Pi 5 Model B Rev 1.0");

    let hw = Machine::new("cpu-model-hardware");
    hw.file(
        "/proc/cpuinfo",
        "processor\t: 0\nCPU implementer\t: 0x99\nCPU part\t: 0x999\nHardware\t: BCM2712\n",
    );
    hw.file("/proc/device-tree/model", "Raspberry Pi 5 Model B Rev 1.0\0");
    assert_eq!(cpu_model(&*hw), "BCM2712");
}

/// `last_level_cache` returns `CacheSize::UNREPORTED` when cacheinfo is absent.
#[test]
fn last_level_cache_is_unreported_without_sysfs() {
    let machine = Machine::new("no-cacheinfo");
    assert_eq!(last_level_cache(&*machine), CacheSize::UNREPORTED);
}

/// A binding cgroup charges `memory.current` synchronously: `lag.growth` is
/// `Duration::ZERO` when its clean file cache is 0 OR when `free_beyond_target > 0`
/// (headroom below `memory.max - floor`), and `FLUSH_TIME` (2 s) only when
/// `free_beyond_target <= 0` and clean cache from `memory.stat` can be evicted.
#[test]
fn cgroup_growth_lag_is_zero_without_clean_cache() {
    let machine = Machine::in_cgroup("cgroup-lag", "0::/worker\n", V2_MOUNT);
    machine.file("/proc/meminfo", MEMINFO);
    machine.file("/sys/fs/cgroup/worker/memory.max", &format!("{}\n", 4 * GB));
    machine.file("/sys/fs/cgroup/worker/memory.current", &format!("{}\n", GB));
    machine.file(
        "/sys/fs/cgroup/worker/memory.stat",
        "active_file 0\ninactive_file 0\nfile_dirty 0\nfile_writeback 0\n",
    );
    let no_cache = sample(&*machine);
    assert_eq!(no_cache.total, 4 * GB, "cgroup binds over host");
    assert_eq!(no_cache.supply.clean_cache, 0);
    assert_eq!(no_cache.lag.growth, Duration::ZERO);

    // Clean cache present, but `memory.current` (1 GiB) is well below
    // `memory.max - floor` (4 GiB - 341 MiB), so `free_beyond_target > 0`
    // and growth charges `memory.current` synchronously without evicting cache.
    machine.file(
        "/sys/fs/cgroup/worker/memory.stat",
        "active_file 4096\ninactive_file 0\nfile_dirty 0\nfile_writeback 0\n",
    );
    let with_headroom = sample(&*machine);
    assert_eq!(with_headroom.total, 4 * GB, "cgroup binds over host");
    assert_eq!(with_headroom.supply.clean_cache, 4096);
    assert!(with_headroom.supply.free_beyond_target > 0);
    assert_eq!(with_headroom.lag.growth, Duration::ZERO);

    // Once `memory.current` reaches `memory.max - floor` (`free_beyond_target <= 0`)
    // and clean cache is present, growth can evict cache whose drop in
    // `memory.stat` lags within `FLUSH_TIME` (2 s).
    machine.file("/sys/fs/cgroup/worker/memory.current", &format!("{}\n", 4 * GB));
    let at_limit = sample(&*machine);
    assert_eq!(at_limit.total, 4 * GB, "cgroup binds over host");
    assert_eq!(at_limit.supply.clean_cache, 4096);
    assert!(at_limit.supply.free_beyond_target <= 0);
    assert_eq!(at_limit.lag.growth, Duration::from_secs(2));
}

/// Regression: CUDA `cuMemHostAlloc` (`shmem`) and `cuMemAllocManaged`
/// (`nvidia-uvm` non-LRU `file_mapped`) both increment `file_mapped` in cgroup
/// v2 `memory.stat` without adding pages to `active_file + inactive_file`.
/// `v2_limits` must never subtract `file_mapped` from the file LRU, and
/// swapless containers must keep crediting both clean `active_file` and
/// `inactive_file` while protecting hot working sets via the swapless
/// `oom_floor` (`min(limit / 12, 4 GiB)`).
#[test]
fn v2_clean_cache_is_invariant_to_non_lru_file_mapped_and_retains_swapless_active_file() {
    let machine = Machine::in_cgroup("v2-cuda-mapped", "0::/worker\n", V2_MOUNT);
    let limit = 45 * GB;
    let current = 40 * GB;
    let shmem = 9 * GB;
    let managed_gpu = 25 * GB;
    let file_mapped = shmem + managed_gpu;
    let active_file = 6 * GB;
    let inactive_file = 12 * GB;
    machine.file("/sys/fs/cgroup/worker/memory.max", &format!("{limit}\n"));
    machine.file("/sys/fs/cgroup/worker/memory.current", &format!("{current}\n"));
    machine.file(
        "/sys/fs/cgroup/worker/memory.stat",
        &format!(
            "active_file {active_file}\ninactive_file {inactive_file}\nfile_dirty 0\nfile_writeback 0\nshmem {shmem}\nfile_mapped {file_mapped}\n"
        ),
    );
    let container = &limits(&*machine)[0];
    assert_eq!(
        container.reclaimable_bytes,
        active_file + inactive_file,
        "34 GiB shmem + cuMemAllocManaged file_mapped must not erase 18 GiB clean file cache"
    );
    machine.file("/sys/fs/cgroup/worker/memory.swap.max", "0\n");
    let swapless = &limits(&*machine)[0];
    assert_eq!(
        swapless.used_bytes,
        current + limit / 12,
        "swapless cgroup reserves the swapless oom_floor"
    );
    assert_eq!(
        swapless.reclaimable_bytes,
        active_file + inactive_file,
        "swapless cgroup credits both active_file and inactive_file under large non-LRU file_mapped"
    );
}

/// Reproduces `a56890` on a 64 GiB Vast.ai Linux container (`memory.max = 60 GiB`,
/// `memory.swap.max = 0`, physical `MemTotal = 64 GiB`, host `SwapFree = 8 GiB`):
/// 1. `v2_limit` reads `memory.swap.max = 0` and reserves `min(limit / 12, 4 GiB)`
///    instead of capping at 2 GiB (leaving room for uncharged serving/driver RSS
///    and `file_mapped` fault-ins that cannot swap).
/// 2. `binding()` bounds immediate non-swapping supply (`free_beyond_target +
///    clean_cache`) by the physical host even when host `SwapFree` inflates the
///    host's total `balance()` above the cgroup's.
#[test]
fn swapless_v2_cgroup_reserves_swapless_floor_and_never_masks_host_immediate_exhaustion() {
    let machine = Machine::in_cgroup("v2-swapless-64g", "0::/worker\n", V2_MOUNT);
    let host_total_kib = 64 * 1024 * 1024;
    // Physical host has only 1 GiB free + 0.5 GiB clean cache, plus 8 GiB swap-backed cold anon.
    machine.file(
        "/proc/meminfo",
        &format!(
            "MemTotal: {host_total_kib} kB\n\
             MemFree: 1048576 kB\n\
             Active(file): 262144 kB\n\
             Inactive(file): 262144 kB\n\
             Dirty: 0 kB\n\
             Writeback: 0 kB\n\
             Inactive(anon): 8388608 kB\n\
             SwapFree: 8388608 kB\n"
        ),
    );
    machine.file("/proc/zoneinfo", "Node 0, zone Normal\n        low 1\n");
    let limit = 60 * GB;
    let current = 52 * GB;
    machine.file("/sys/fs/cgroup/worker/memory.max", &format!("{limit}\n"));
    machine.file("/sys/fs/cgroup/worker/memory.current", &format!("{current}\n"));
    machine.file("/sys/fs/cgroup/worker/memory.swap.max", "0\n");
    machine.file(
        "/sys/fs/cgroup/worker/memory.stat",
        "active_file 0\ninactive_file 0\nfile_dirty 0\nfile_writeback 0\n",
    );

    // 1. Verify swapless cgroup_floor is 4 GiB (`min(60 GiB / 12, 4 GiB)`), not 2 GiB.
    let container = &limits(&*machine)[0];
    assert_eq!(container.used_bytes, current + 4 * GB);

    // 2. Verify sample() does NOT let cgroup's 4 GiB immediate supply hide
    //    the physical host's immediate supply (1.5 GiB - 2 GiB swap-enabled
    //    host oom_floor = -0.5 GiB) behind 8 GiB host swap.
    let s = sample(&*machine);
    assert_eq!(s.total, limit);
    assert_eq!(
        s.supply.free_beyond_target + s.supply.clean_cache as i64,
        (GB + GB / 2) as i64 - (2 * GB) as i64,
        "immediate non-swapping supply must stay bounded by the physical host (1.5 GiB - 2 GiB host oom_floor)"
    );
    assert_eq!(
        s.supply.balance(),
        (4 * GB) as i64,
        "total pageable balance stays bounded by the cgroup (4 GiB)"
    );
}

/// Reproduces F-047 on `cliqa-r3-cuda` (30.97 GiB bare-metal/VM Linux 7.0 AWS,
/// `SwapTotal: 0 kB`, no cgroup limit, 2.49 GiB CMA in `/proc/zoneinfo` while
/// `/proc/meminfo` reports `CmaTotal: 0 kB` and `CmaFree: ~2.3 GiB`):
/// 1. `CmaFree` is excluded from `MemFree` (Linux `__zone_watermark_ok` excludes
///    `NR_FREE_CMA_PAGES` from `GFP_KERNEL` and `pin_user_pages(FOLL_LONGTERM)`),
///    and `cma_used = zoneinfo_cma - CmaFree` is excluded from `clean_cache` so
///    immediate non-CMA supply is invariant as file cache moves into/out of CMA.
/// 2. Explicit `SwapTotal: 0 kB` reserves the same `min(total / 12, 4 GiB)`
///    swapless OOM-safety floor as a swapless cgroup, while hosts with swap
///    enabled (`SwapTotal > 0`) keep the kernel zone `low` watermark.
#[test]
fn linux_cma_and_swapless_host_floor_prevent_pinned_oom() {
    const TOTAL_KIB: u64 = 32_479_396; // 30.97 GiB (cliqa-r3-cuda)
    const TOTAL: u64 = TOTAL_KIB * 1024;
    const DMA32_CMA: u64 = 40_448;
    const NORMAL_CMA: u64 = 613_376;
    const TOTAL_CMA: u64 = (DMA32_CMA + NORMAL_CMA) * 4096; // 2.494 GiB
    const SWAPLESS_FLOOR: u64 = TOTAL / 12; // 2.581 GiB (< 4 GiB cap)

    let zoneinfo = format!(
        "Node 0, zone    DMA32\n\
                 low      2352\n\
                 high     3072\n\
                 cma      {DMA32_CMA}\n\
               nr_free_cma  40448\n\
         Node 0, zone   Normal\n\
                 low      34789\n\
                 high     41524\n\
                 cma      {NORMAL_CMA}\n\
               nr_free_cma  556030\n"
    );

    let machine = Machine::new("cliqa-r3-cma-swapless");
    machine.file("/proc/zoneinfo", &zoneinfo);

    // Case 1: At post-load with 22.5 GiB clean file cache (2.0 GiB sitting in CMA,
    // CmaFree = 0.5 GiB) vs after clean cache evicts out of CMA into CmaFree.
    let cma_free_a = 512 * 1024u64; // 512 MiB in KiB
    let mem_free_a = 900 * 1024u64; // 900 MiB in KiB
    let file_cache_a = 22 * 1024 * 1024u64; // 22 GiB in KiB
    machine.file(
        "/proc/meminfo",
        &format!(
            "MemTotal: {TOTAL_KIB} kB\n\
             MemFree: {mem_free_a} kB\n\
             Active(file): 1048576 kB\n\
             Inactive(file): {} kB\n\
             Dirty: 0 kB\n\
             Writeback: 0 kB\n\
             SwapTotal: 0 kB\n\
             SwapFree: 0 kB\n\
             CmaTotal: 0 kB\n\
             CmaFree: {cma_free_a} kB\n",
            file_cache_a - 1048576,
        ),
    );
    let at_load = sample(&*machine);
    let imm_a = at_load.supply.free_beyond_target + at_load.supply.clean_cache as i64;
    let expected_imm_a = (mem_free_a * 1024 + file_cache_a * 1024 - TOTAL_CMA) as i64 - SWAPLESS_FLOOR as i64;
    assert_eq!(imm_a, expected_imm_a, "immediate supply must exclude total CMA and swapless floor");
    assert_eq!(at_load.reclaim_band, (720 + 6735) * 4096, "reclaim_band remains zone high - low");

    // Evicting 1.5 GiB of file cache out of CMA raises CmaFree and MemFree by 1.5 GiB
    // while lowering clean_cache by 1.5 GiB: immediate non-CMA supply is strictly invariant!
    let shift_kib = 1536 * 1024u64;
    machine.file(
        "/proc/meminfo",
        &format!(
            "MemTotal: {TOTAL_KIB} kB\n\
             MemFree: {} kB\n\
             Active(file): 1048576 kB\n\
             Inactive(file): {} kB\n\
             Dirty: 0 kB\n\
             Writeback: 0 kB\n\
             SwapTotal: 0 kB\n\
             SwapFree: 0 kB\n\
             CmaTotal: 0 kB\n\
             CmaFree: {} kB\n",
            mem_free_a + shift_kib,
            file_cache_a - 1048576 - shift_kib,
            cma_free_a + shift_kib,
        ),
    );
    let after_shift = sample(&*machine);
    let imm_b = after_shift.supply.free_beyond_target + after_shift.supply.clean_cache as i64;
    assert_eq!(imm_b, imm_a, "moving clean file cache out of CMA into CmaFree must not move non-CMA supply");

    // Case 2: Exact dmesg state at OOM-kill on cliqa-r3-cuda (MemFree 2.49 GiB,
    // CmaFree 2.29 GiB, file cache 3.8 MiB, SwapTotal 0): immediate supply MUST
    // be deeply negative so host_guard stops long before non-CMA exhaustion.
    machine.file(
        "/proc/meminfo",
        &format!(
            "MemTotal: {TOTAL_KIB} kB\n\
             MemFree: 2615840 kB\n\
             Active(file): 1124 kB\n\
             Inactive(file): 2740 kB\n\
             Dirty: 0 kB\n\
             Writeback: 0 kB\n\
             SwapTotal: 0 kB\n\
             SwapFree: 0 kB\n\
             CmaTotal: 0 kB\n\
             CmaFree: 2399972 kB\n"
        ),
    );
    let at_oom = sample(&*machine);
    assert!(
        at_oom.supply.free_beyond_target < -2 * GB as i64,
        "at dmesg OOM state free_beyond_target must be deeply negative, got {}",
        at_oom.supply.free_beyond_target
    );
    assert_eq!(at_oom.supply.total(), 0, "at dmesg OOM state supply must be 0");

    // Case 3: With swap enabled (`SwapTotal > 0`) and no CMA, bare-metal host
    // applies `max(zone_floor, oom_floor(total, false))` (`min(total / 12, 2 GiB)`),
    // matching hard cgroup limits and protecting `Active(file)` hot executables
    // (`sshd`, `systemd`, `libcuda.so`) (#822).
    machine.file(
        "/proc/zoneinfo",
        "Node 0, zone Normal\n        low 34789\n        high 41524\n",
    );
    machine.file(
        "/proc/meminfo",
        &format!(
            "MemTotal: {TOTAL_KIB} kB\n\
             MemFree: 10485760 kB\n\
             SwapTotal: 8388608 kB\n\
             SwapFree: 8388608 kB\n"
        ),
    );
    let with_swap = sample(&*machine);
    let expected_swap_floor = oom_floor(TOTAL_KIB * 1024, false);
    assert_eq!(expected_swap_floor, 2 * GB);
    assert_eq!(with_swap.applied_floor, expected_swap_floor);
    assert_eq!(
        with_swap.supply.free_beyond_target,
        (10 * GB - expected_swap_floor) as i64,
        "swap-enabled bare-metal Linux host applies min(total / 12, 2 GiB) oom_floor"
    );
}

/// Regression for issue #156: cgroup v2 `memory.high` is a soft kernel
/// reclaim/throttle watermark (never OOM-killing), NOT a hard OOM ceiling:
/// 1. When only `memory.high` is set (`memory.max = max`), `HostSample::total`
///    stays at `MemTotal` (not clamped to `memory.high`), and `oom_floor` is
///    NOT subtracted from `memory.high`.
/// 2. When both `memory.max` and `memory.high` are set, `HostSample::total` is
///    clamped to `memory.max`, `oom_floor` applies ONLY to `memory.max`, and
///    `supply` takes the tighter of `(memory.max - oom_floor)` and `memory.high`.
/// 3. Clear host diagnostics are emitted whenever a hard cgroup limit caps
///    host RAM below `MemTotal` or a soft `memory.high` throttles below it.
#[test]
fn v2_memory_high_does_not_apply_oom_floor_or_clamp_total_and_diagnostics_report_caps() {
    let machine = Machine::in_cgroup(
        "v2-high-vs-max",
        "0::/user.slice/user-1000.slice/app.scope\n",
        V2_MOUNT,
    );
    // 32 GiB host with 24 GiB free and swap enabled.
    machine.file(
        "/proc/meminfo",
        "MemTotal:       33554432 kB\n\
         MemFree:        25165824 kB\n\
         SwapTotal:       8388608 kB\n\
         SwapFree:        8388608 kB\n",
    );
    machine.file("/proc/zoneinfo", "Node 0, zone Normal\n        low 1\n");

    let slice = "/sys/fs/cgroup/user.slice/user-1000.slice";
    let app = "/sys/fs/cgroup/user.slice/user-1000.slice/app.scope";
    machine.file(&format!("{app}/memory.max"), "max\n");
    machine.file(&format!("{app}/memory.high"), "max\n");
    machine.file(&format!("{app}/memory.current"), &format!("{}\n", 2 * GB));

    // Case 1: Soft `memory.high = 14 GiB`, `memory.max = max`, `memory.current = 10 GiB`.
    machine.file(&format!("{slice}/memory.max"), "max\n");
    machine.file(&format!("{slice}/memory.high"), &format!("{}\n", 14 * GB));
    machine.file(&format!("{slice}/memory.current"), &format!("{}\n", 10 * GB));
    machine.file(
        &format!("{slice}/memory.stat"),
        "active_file 0\ninactive_file 0\nfile_dirty 0\nfile_writeback 0\n",
    );

    let active = limits(&*machine);
    assert_eq!(active, [cgroup_v2_high("/user.slice/user-1000.slice", 14 * GB, 10 * GB)]);
    let s = sample(&*machine);
    assert_eq!(s.total, 32 * GB, "soft memory.high must not clamp HostSample::total below MemTotal");
    assert_eq!(
        s.supply.free_beyond_target,
        (4 * GB) as i64,
        "memory.high must not subtract oom_floor (would have lost 14 GiB / 12 = 1.17 GiB)"
    );
    let diags = diagnostics(&*machine);
    assert_eq!(diags.len(), 1, "expected soft memory.high diagnostic: {diags:?}");
    assert!(
        diags[0].message.contains("cgroup soft memory throttle active")
            && diags[0].message.contains("/user.slice/user-1000.slice")
            && diags[0].message.contains("memory.high"),
        "unexpected diagnostic: {}",
        diags[0].message
    );

    // Case 2: Hard `memory.max = 16 GiB` AND soft `memory.high = 14 GiB`, `current = 10 GiB`.
    // `memory.max - oom_floor(16 GiB)` = 16 - 1.33 = 14.67 GiB > 14 GiB (`memory.high` binds supply),
    // while `total` is clamped to hard `memory.max = 16 GiB`.
    machine.file(&format!("{slice}/memory.max"), &format!("{}\n", 16 * GB));
    let s = sample(&*machine);
    assert_eq!(s.total, 16 * GB, "hard memory.max clamps HostSample::total");
    assert_eq!(
        s.supply.free_beyond_target,
        (4 * GB) as i64,
        "supply is 14 GiB - 10 GiB (memory.high without oom_floor), not 14 GiB - 1.17 GiB - 10 GiB"
    );
    let diags = diagnostics(&*machine);
    assert_eq!(diags.len(), 2, "expected both hard cap and soft throttle diagnostics: {diags:?}");
    assert!(
        diags.iter().any(|d| d.message.contains("cgroup memory limit active") && d.message.contains("memory.max")),
        "missing hard memory.max diagnostic: {diags:?}"
    );
    assert!(
        diags.iter().any(|d| d.message.contains("cgroup soft memory throttle active") && d.message.contains("memory.high")),
        "missing soft memory.high diagnostic: {diags:?}"
    );

    // Case 3: Hard `memory.max = 15 GiB` AND soft `memory.high = 14.5 GiB`, `current = 10 GiB`.
    // `memory.max - oom_floor(15 GiB)` = 15 - 1.25 = 13.75 GiB < 14.5 GiB (`memory.max` OOM floor binds supply).
    machine.file(&format!("{slice}/memory.max"), &format!("{}\n", 15 * GB));
    machine.file(&format!("{slice}/memory.high"), &format!("{}\n", 14 * GB + GB / 2));
    let s = sample(&*machine);
    assert_eq!(s.total, 15 * GB);
    assert_eq!(
        s.supply.free_beyond_target,
        (15 * GB - 10 * GB - (15 * GB) / 12) as i64,
        "OOM-safety floor below hard memory.max binds when tighter than memory.high"
    );
}

#[test]
fn kernel_misc_reclaimable_counts_as_clean_cache_outside_cma() {
    // Regression for NVIDIA Linux driver 615+ `EnableSystemMemoryPools` (and
    // ZFS ARC / DRM TTM): unloading a Vulkan/CUDA model returns pinned host
    // pages into a shrinker-backed pool reported under `KReclaimable`
    // (`NR_KERNEL_MISC_RECLAIMABLE = KReclaimable - SReclaimable`). Even when
    // `cma_used` exceeds file cache (wiping movable file cache to 0), non-CMA
    // kernel misc reclaimable pools must remain counted in `clean_cache`.
    let machine = Machine::new("kernel-misc-reclaimable");
    machine.file(
        "/proc/meminfo",
        "MemTotal:       65758800 kB\n\
         MemFree:         3708032 kB\n\
         Active(file):    1282096 kB\n\
         Inactive(file):  2592036 kB\n\
         Dirty:               348 kB\n\
         Writeback:             0 kB\n\
         Mapped:           717768 kB\n\
         Shmem:            271852 kB\n\
         KReclaimable:   15093416 kB\n\
         SReclaimable:     360096 kB\n\
         SwapTotal:       8388604 kB\n\
         SwapFree:        8166140 kB\n\
         CmaTotal:              0 kB\n\
         CmaFree:           98172 kB\n",
    );
    // 4.63 GiB CMA in zone Normal (~4.60 GiB used) wipes file cache (3.27 GiB) to 0.
    machine.file(
        "/proc/zoneinfo",
        "Node 0, zone Normal\n\
                 low      31697\n\
                 high     39621\n\
                 cma      1213952\n\
               nr_free_cma  8158\n",
    );
    let s = sample(&*machine);
    let expected_misc = (15_093_416u64 - 360_096u64) * 1024;
    assert_eq!(
        s.supply.clean_cache, expected_misc,
        "NR_KERNEL_MISC_RECLAIMABLE must survive CMA exclusion and count as clean_cache"
    );
}

/// Regression for issue #536: Proxmox/Debian LXC containers with `lxcfs`
/// virtualize `MemTotal`, `MemFree`, LRU file/anon counts, and `SReclaimable`
/// to the container's cgroup (e.g. 64 GiB = 68,719,476,736 bytes) while passing
/// host-wide `KReclaimable` (and `CmaFree` / `/proc/zoneinfo`) through from
/// the larger physical host (e.g. 187 GiB).
///
/// 1. When `/proc/self/mountinfo` shows `/proc/meminfo` mounted on `fuse.lxcfs`,
///    host-wide `KReclaimable` and host CMA/zoneinfo are excluded so container
///    supply stays exact (both near-empty and half-full) and never exceeds
///    `MemTotal`.
/// 2. Even without `/proc/self/mountinfo`, disjoint-bucket bounding of
///    `kernel_misc_reclaimable` and capping `clean_cache <= total - raw_free`
///    guarantee `supply.total() <= sample.total` by construction, preventing
///    the startup `SIGABRT` in `memory/supply.rs`.
#[test]
fn lxcfs_host_wide_kreclaimable_never_exceeds_container_memtotal_or_inflates_supply() {
    const TOTAL_KIB: u64 = 67_108_864; // 64 GiB = 68,719,476,736 bytes (exact #536 figure)
    const TOTAL: u64 = TOTAL_KIB * 1024;
    const LXCFS_MOUNTINFO: &str = "\
        29 22 0:26 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime - cgroup2 cgroup2 rw\n\
        88 21 0:42 /proc/meminfo /proc/meminfo rw,nosuid,nodev,relatime - fuse.lxcfs lxcfs rw,user_id=0,group_id=0,allow_other\n";

    // Case 1: Near-empty 64 GiB Proxmox LXC container where raw
    // `MemFree + file_cache + (host KReclaimable - container SReclaimable)`
    // exceeds 64 GiB (~68.24 GiB, matching #536's 73,270,541,312 > 68,719,476,736).
    let lxc = Machine::new("lxcfs-64g-near-empty");
    lxc.file("/proc/self/mountinfo", LXCFS_MOUNTINFO);
    lxc.file(
        "/proc/zoneinfo",
        // Unvirtualized 187 GiB host zoneinfo with 4 GiB host CMA.
        "Node 0, zone Normal\n\
                 low      131072\n\
                 high     163840\n\
                 cma      1048576\n\
               nr_free_cma 1048576\n",
    );
    lxc.file(
        "/proc/meminfo",
        &format!(
            "MemTotal:       {TOTAL_KIB} kB\n\
             MemFree:        62914560 kB\n\
             MemAvailable:   65011712 kB\n\
             Active(file):    1048576 kB\n\
             Inactive(file):  1048576 kB\n\
             Active(anon):    1572864 kB\n\
             Inactive(anon):   262144 kB\n\
             Dirty:                 0 kB\n\
             Writeback:             0 kB\n\
             SReclaimable:     131072 kB\n\
             SUnreclaim:       131072 kB\n\
             KReclaimable:    8388608 kB\n\
             CmaTotal:              0 kB\n\
             CmaFree:         4194304 kB\n\
             SwapTotal:       4194304 kB\n\
             SwapFree:        4194304 kB\n"
        ),
    );
    let s = sample(&*lxc);
    assert_eq!(s.total, TOTAL);
    assert!(
        s.supply.total() <= s.total,
        "supply {} must never exceed total {}",
        s.supply.total(),
        s.total
    );
    // Container has 2 GiB clean file cache and 2 GiB swap-enabled oom_floor
    // (60 GiB free - 2 GiB floor = 58 GiB); host's 8 GiB KReclaimable and
    // 4 GiB CmaFree must neither inflate clean_cache nor subtract from MemFree.
    assert_eq!(s.supply.clean_cache, 2 * GB);
    assert_eq!(
        s.supply.free_beyond_target,
        (58 * GB) as i64,
        "host CmaFree must not subtract 4 GiB from lxcfs container MemFree (got {})",
        s.supply.free_beyond_target
    );

    // Case 2: Half-full 64 GiB LXC container (MemFree = 30 GiB) where host's
    // 16 GiB KReclaimable would NOT exceed MemTotal, yet still must not inflate
    // container clean_cache under fuse.lxcfs.
    lxc.file(
        "/proc/meminfo",
        &format!(
            "MemTotal:       {TOTAL_KIB} kB\n\
             MemFree:        31457280 kB\n\
             Active(file):    1048576 kB\n\
             Inactive(file):  1048576 kB\n\
             Dirty:                 0 kB\n\
             Writeback:             0 kB\n\
             SReclaimable:     131072 kB\n\
             KReclaimable:   16777216 kB\n\
             SwapTotal:       4194304 kB\n\
             SwapFree:        4194304 kB\n"
        ),
    );
    let half = sample(&*lxc);
    assert_eq!(half.supply.clean_cache, 2 * GB);
    assert!(half.supply.total() <= half.total);

    // Case 3: Synthetic inconsistent `/proc/meminfo` WITHOUT `/proc/self/mountinfo`
    // (e.g. restricted sandbox or unit fixture where MemFree + file_cache +
    // KReclaimable > MemTotal): supply MUST still stay <= total by construction.
    let no_mount = Machine::new("lxcfs-no-mountinfo");
    no_mount.file("/proc/zoneinfo", "Node 0, zone Normal\n        low 1\n");
    no_mount.file(
        "/proc/meminfo",
        &format!(
            "MemTotal:       {TOTAL_KIB} kB\n\
             MemFree:        62914560 kB\n\
             Active(file):    1048576 kB\n\
             Inactive(file):  1048576 kB\n\
             Dirty:                 0 kB\n\
             Writeback:             0 kB\n\
             SReclaimable:     131072 kB\n\
             KReclaimable:   16777216 kB\n\
             SwapTotal:       4194304 kB\n\
             SwapFree:        4194304 kB\n"
        ),
    );
    let capped = sample(&*no_mount);
    assert_eq!(capped.total, TOTAL);
    assert!(
        capped.supply.total() <= capped.total,
        "supply {} must stay <= total {} even without mountinfo",
        capped.supply.total(),
        capped.total
    );

    // Case 4: Pathological `/proc/meminfo` where MemFree + file_cache alone
    // exceeds MemTotal (e.g. per-CPU vmstat skew or broken virtualizer).
    no_mount.file(
        "/proc/meminfo",
        &format!(
            "MemTotal:       {TOTAL_KIB} kB\n\
             MemFree:        67108864 kB\n\
             Active(file):    4194304 kB\n\
             Inactive(file):  4194304 kB\n\
             Dirty:                 0 kB\n\
             Writeback:             0 kB\n\
             SwapTotal:       4194304 kB\n\
             SwapFree:        4194304 kB\n"
        ),
    );
    let skewed = sample(&*no_mount);
    assert_eq!(skewed.total, TOTAL);
    assert_eq!(skewed.supply.clean_cache, 0);
    assert!(skewed.supply.total() <= skewed.total);
}

#[test]
fn linux_user_reserve_composes_with_cgroup_without_double_reserving_or_drift() {
    use super::memory::sample_with_limits;
    use seismic_topology::StoreMemoryLimit;

    let machine = Machine::new("user-limits-cgroup");
    machine.file(
        "/proc/meminfo",
        "MemTotal:       67108864 kB\n\
         MemFree:        41943040 kB\n\
         Active(file):    4194304 kB\n\
         Inactive(file):  4194304 kB\n\
         Dirty:                 0 kB\n\
         Writeback:             0 kB\n\
         Mapped:                0 kB\n\
         Shmem:                 0 kB\n\
         SwapTotal:       8388608 kB\n\
         SwapFree:        8388608 kB\n",
    );
    machine.file("/proc/self/cgroup", "0::/app\n");
    machine.file("/proc/self/mountinfo", "28 1 0:25 / /sys/fs/cgroup rw - cgroup2 cgroup2 rw\n");
    machine.file("/sys/fs/cgroup/app/memory.max", &format!("{}\n", 24 * GB));
    machine.file("/sys/fs/cgroup/app/memory.current", &format!("{}\n", 4 * GB));
    machine.file("/sys/fs/cgroup/app/memory.stat", "active_file 0\ninactive_file 0\nfile_dirty 0\nfile_writeback 0\n");

    let base = sample_with_limits(&*machine, &StoreMemoryLimit::default());
    // Cgroup 24 GiB has oom_floor = min(24 GiB / 12, 2 GiB) = 2 GiB, so supply = 24 - 4 - 2 = 18 GiB.
    assert_eq!(base.total, 24 * GB);
    assert_eq!(base.supply.total(), 18 * GB);
    let base_used = i128::from(base.total) - i128::from(base.supply.balance());

    // User sets reserve_bytes = 6 GiB (> 2 GiB cgroup oom_floor): extra = 4 GiB only (no double-reserve).
    let limited = sample_with_limits(
        &*machine,
        &StoreMemoryLimit {
            max_bytes: Some(30 * GB),
            reserve_bytes: Some(6 * GB),
        },
    );
    assert_eq!(limited.user_reserve, 4 * GB);
    assert_eq!(limited.total, 20 * GB);
    assert_eq!(limited.supply.total(), 14 * GB);
    assert_eq!(limited.user_cap, Some(30 * GB));
    assert_eq!(
        i128::from(limited.total) - i128::from(limited.supply.balance()),
        base_used,
        "cgroup + reserve_bytes must keep used invariant"
    );
}

/// Regression for issue #822: 125 GiB swap-enabled bare-metal Linux host applies
/// `oom_floor(125 GiB, false) == 2 GiB` in automatic mode and composes cleanly
/// with `--ram-reserve 24GB` without double-counting `applied_floor`.
#[test]
fn bare_metal_125g_swap_enabled_applies_oom_floor_without_double_counting_ram_reserve() {
    use super::memory::sample_with_limits;
    use seismic_topology::StoreMemoryLimit;

    const TOTAL_KIB: u64 = 125 * 1024 * 1024;
    const TOTAL: u64 = 125 * GB;
    let machine = Machine::new("bare-metal-125g-swap");
    machine.file(
        "/proc/zoneinfo",
        "Node 0, zone Normal\n        low 48640\n        high 80640\n",
    );
    machine.file(
        "/proc/meminfo",
        &format!(
            "MemTotal:       {TOTAL_KIB} kB\n\
             MemFree:        104857600 kB\n\
             Active(file):     4194304 kB\n\
             Inactive(file):   4194304 kB\n\
             Dirty:                  0 kB\n\
             Writeback:              0 kB\n\
             SwapTotal:        8388608 kB\n\
             SwapFree:         8388608 kB\n"
        ),
    );

    // 1. Automatic mode: applies 2 GiB swap-enabled oom_floor (> ~190 MiB zone_floor).
    let auto = sample_with_limits(&*machine, &StoreMemoryLimit::default());
    assert_eq!(auto.total, TOTAL);
    assert_eq!(auto.raw_total(), TOTAL);
    assert_eq!(auto.applied_floor, 2 * GB);
    assert_eq!(auto.user_reserve, 0);
    assert_eq!(auto.os_reserve_applied(), 2 * GB);
    assert_eq!(auto.supply.free_beyond_target, (100 * GB - 2 * GB) as i64);
    let auto_used = i128::from(auto.total) - i128::from(auto.supply.balance());

    // 2. Explicit `--ram-reserve 24GB`: extra = 22 GiB only, so total applied
    //    reserve is exact 24 GiB (zero double-counting of 2 GiB oom_floor).
    let reserved = sample_with_limits(
        &*machine,
        &StoreMemoryLimit {
            max_bytes: None,
            reserve_bytes: Some(24 * GB),
        },
    );
    assert_eq!(reserved.applied_floor, 2 * GB);
    assert_eq!(reserved.user_reserve, 22 * GB);
    assert_eq!(reserved.os_reserve_applied(), 24 * GB);
    assert_eq!(reserved.total, TOTAL - 22 * GB);
    assert_eq!(reserved.raw_total(), TOTAL);
    assert_eq!(reserved.supply.free_beyond_target, (100 * GB - 24 * GB) as i64);
    assert_eq!(
        i128::from(reserved.total) - i128::from(reserved.supply.balance()),
        auto_used,
        "--ram-reserve must keep used invariant"
    );

    // 3. Explicit `--ram-reserve 1GB` (< 2 GiB oom_floor): extra = 0, floor stays 2 GiB.
    let small_reserve = sample_with_limits(
        &*machine,
        &StoreMemoryLimit {
            max_bytes: None,
            reserve_bytes: Some(GB),
        },
    );
    assert_eq!(small_reserve.applied_floor, 2 * GB);
    assert_eq!(small_reserve.user_reserve, 0);
    assert_eq!(small_reserve.os_reserve_applied(), 2 * GB);
    assert_eq!(small_reserve.total, TOTAL);
}

/// Swapless constraints inherit from both an ancestor cgroup (`memory.swap.max = 0`
/// on `/parent` while child `/parent/worker` has `memory.swap.max = max`) and a
/// swapless physical host (`SwapTotal: 0 kB`), applying the 4 GiB swapless
/// `oom_floor` to the child cgroup while continuing to credit clean
/// `active_file + inactive_file` as reclaimable page cache.
#[test]
fn v2_cgroup_inherits_swapless_floor_from_ancestor_and_host_while_crediting_active_file() {
    let machine = Machine::in_cgroup("v2-swapless-inherit", "0::/parent/worker\n", V2_MOUNT);
    let limit = 60 * GB;
    let current = 40 * GB;
    machine.file("/sys/fs/cgroup/parent/memory.swap.max", "0\n");
    machine.file("/sys/fs/cgroup/parent/worker/memory.max", &format!("{limit}\n"));
    machine.file("/sys/fs/cgroup/parent/worker/memory.current", &format!("{current}\n"));
    machine.file("/sys/fs/cgroup/parent/worker/memory.swap.max", "max\n");
    machine.file(
        "/sys/fs/cgroup/parent/worker/memory.stat",
        &format!(
            "active_file {}\ninactive_file {}\nfile_dirty 0\nfile_writeback 0\n",
            4 * GB,
            6 * GB
        ),
    );
    let via_ancestor = &limits(&*machine)[0];
    assert_eq!(via_ancestor.used_bytes, current + 4 * GB, "inherits 4 GiB swapless floor from ancestor");
    assert_eq!(
        via_ancestor.reclaimable_bytes,
        10 * GB,
        "credits both clean active_file and inactive_file alongside inherited swapless floor"
    );

    // Clear ancestor swap.max, but disable swap on the physical host (`SwapTotal: 0 kB`).
    machine.file("/sys/fs/cgroup/parent/memory.swap.max", "max\n");
    machine.file(
        "/proc/meminfo",
        "MemTotal: 67108864 kB\nMemFree: 33554432 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n",
    );
    let via_host = &limits(&*machine)[0];
    assert_eq!(via_host.used_bytes, current + 4 * GB, "inherits 4 GiB swapless floor from SwapTotal=0 host");
    assert_eq!(
        via_host.reclaimable_bytes,
        10 * GB,
        "credits both clean active_file and inactive_file on SwapTotal=0 host"
    );
}

/// Regression for `rtx3060-demo` (Vast.ai Docker cgroup v1 container, 30.01 GiB
/// `hierarchical_memory_limit == hierarchical_memsw_limit`, 8.40 GiB clean
/// `total_active_file` from GGUF / build-artifact page cache, 0.27 GiB
/// `total_inactive_file`, 1.42 GiB `total_mapped_file`):
/// 1. Swapless cgroup v1 reserves `oom_floor(limit, true)` (`limit / 12` = 2.50 GiB)
///    both when `memory.memsw.limit_in_bytes == limit` and when enforced above
///    the mount via `hierarchical_memsw_limit == limit`.
/// 2. Clean `total_active_file + total_inactive_file - total_dirty - total_writeback`
///    is credited in full (invariant to `total_mapped_file`) so multi-GiB clean
///    file cache is never stranded unreclaimed below `memory.limit_in_bytes`.
#[test]
fn v1_swapless_container_credits_active_file_and_reserves_swapless_floor() {
    let machine = Machine::in_cgroup(
        "v1-swapless-rtx3060",
        "11:memory:/docker/abc\n0::/docker/abc\n",
        "2010 2003 0:126 / /sys/fs/cgroup rw,nosuid,nodev,noexec,relatime - tmpfs tmpfs rw\n\
         2021 2010 0:44 /docker/abc /sys/fs/cgroup/memory ro,nosuid,nodev,noexec,relatime - cgroup cgroup rw,memory\n",
    );
    let limit = 32_221_691_904u64; // 30.01 GiB
    let active_file = 9_015_193_600u64; // 8.40 GiB
    let inactive_file = 291_823_616u64; // 0.27 GiB
    let mapped_file = 1_527_414_784u64; // 1.42 GiB
    let dirty = 4_096u64;
    let raw_used = 24_000_000_000u64;
    machine.file("/sys/fs/cgroup/memory/memory.limit_in_bytes", &format!("{limit}\n"));
    machine.file("/sys/fs/cgroup/memory/memory.memsw.limit_in_bytes", &format!("{limit}\n"));
    machine.file("/sys/fs/cgroup/memory/memory.usage_in_bytes", &format!("{raw_used}\n"));
    machine.file(
        "/sys/fs/cgroup/memory/memory.stat",
        &format!(
            "hierarchical_memory_limit {limit}\n\
             hierarchical_memsw_limit {limit}\n\
             total_active_file {active_file}\n\
             total_inactive_file {inactive_file}\n\
             total_mapped_file {mapped_file}\n\
             total_dirty {dirty}\n\
             total_writeback 0\n"
        ),
    );
    let expected_floor = limit / 12;
    let expected_clean = active_file + inactive_file - dirty;
    let cgroup = &limits(&*machine)[0];
    assert_eq!(cgroup.floor_bytes, expected_floor, "swapless v1 cgroup reserves limit / 12 floor");
    assert_eq!(cgroup.used_bytes, raw_used + expected_floor);
    assert_eq!(
        cgroup.reclaimable_bytes, expected_clean,
        "swapless v1 cgroup credits active_file + inactive_file - dirty - writeback"
    );

    // Even when `memory.limit_in_bytes` / `memory.memsw.limit_in_bytes` at the
    // visible mount root are unlimited (limit set by an ancestor above the
    // container mount), `hierarchical_memsw_limit == hierarchical_memory_limit`
    // still detects swapless mode and reserves the swapless floor.
    let unlimited = v1_unlimited();
    machine.file("/sys/fs/cgroup/memory/memory.limit_in_bytes", &format!("{unlimited}\n"));
    machine.file("/sys/fs/cgroup/memory/memory.memsw.limit_in_bytes", &format!("{unlimited}\n"));
    let from_ancestor = &limits(&*machine)[0];
    assert_eq!(
        from_ancestor.floor_bytes, expected_floor,
        "ancestor-enforced hierarchical_memsw_limit == hierarchical_memory_limit reserves swapless floor"
    );
    assert_eq!(from_ancestor.reclaimable_bytes, expected_clean);
}

/// Regression for issue #893 (Linux 7.x `/proc/meminfo` `GPUReclaim:`):
/// When `ttm.page_pool_size` is large on a Linux 7.x AMD APU, freed GPU/GTT
/// pages stay parked in the kernel's shrinkable TTM page pool (`GPUReclaim`),
/// which the kernel does not include in `MemAvailable` or `KReclaimable`.
///
/// Verifies:
/// 1. Exact #893 Linux 7.3.6 `/proc/meminfo` (`62.1 GiB` RAM, `30.2 GiB` free,
///    `0.4 GiB` `GPUActive`, `22.45 GiB` `GPUReclaim`): `GPUReclaim` counts as
///    `clean_cache` outside CMA so `others` stays ~4–6 GiB instead of ~32.8 GiB.
/// 2. Runaway/buggy `GPUReclaim` is bounded by `total - accounted_elsewhere - GPUActive`,
///    never overlapping active GPU allocations or pushing `supply > total`.
/// 3. Container-virtualized `/proc/meminfo` (`fuse.lxcfs`) excludes host-wide
///    `GPUReclaim`, while per-node NUMA `allowed_nodes` credits node-local `GPUReclaim`.
#[test]
fn linux_7x_gpu_reclaim_counts_as_clean_cache_and_stays_disjoint_from_gpu_active_and_lxcfs() {
    // Case 1: Exact #893 snapshot on Linux 7.3.6 (Ryzen 7 5825U, 64 GB RAM).
    let machine = Machine::new("linux-7x-gpu-reclaim-893");
    machine.file(
        "/proc/meminfo",
        "MemTotal:       65163628 kB\n\
         MemFree:        31631816 kB\n\
         MemAvailable:   33225688 kB\n\
         Active(file):     800000 kB\n\
         Inactive(file):   900000 kB\n\
         Active(anon):    4000000 kB\n\
         Inactive(anon):   639152 kB\n\
         Dirty:              1024 kB\n\
         Writeback:             0 kB\n\
         SReclaimable:     350000 kB\n\
         SUnreclaim:       450000 kB\n\
         KReclaimable:     400000 kB\n\
         GPUActive:        456664 kB\n\
         GPUReclaim:     23538036 kB\n\
         SwapTotal:       8388604 kB\n\
         SwapFree:        8388604 kB\n",
    );
    let s = sample(&*machine);
    let file_clean = (800_000u64 + 900_000 - 1_024) * 1024;
    let misc = (400_000u64 - 350_000) * 1024;
    let gpu_reclaim = 23_538_036u64 * 1024;
    assert_eq!(
        s.supply.clean_cache,
        file_clean + misc + gpu_reclaim,
        "GPUReclaim must be credited alongside file_clean and KReclaimable - SReclaimable"
    );
    let total = 65_163_628u64 * 1024;
    let immediate = u64::try_from(s.supply.free_beyond_target.max(0)).unwrap() + s.supply.clean_cache;
    let used = total.saturating_sub(immediate);
    assert!(
        used < 10 * GB,
        "with 22.45 GiB GPUReclaim credited, non-reclaimable used ({used}) must stay under 10 GiB (not ~32.8 GB)"
    );
    assert!(s.supply.total() <= s.total);

    // Case 2: Buggy/runaway `GPUReclaim` (e.g. drm_need_swiotlb accounting drift)
    // must be bounded by `total - (free + LRU + slab + kernel_misc + GPUActive)`
    // so active GPU allocations (`GPUActive = 20 GiB`) are never overlapped.
    let buggy = Machine::new("linux-7x-gpu-reclaim-runaway");
    buggy.file(
        "/proc/meminfo",
        "MemTotal:       65163628 kB\n\
         MemFree:        25000000 kB\n\
         Active(file):     500000 kB\n\
         Inactive(file):   500000 kB\n\
         Active(anon):    4000000 kB\n\
         Inactive(anon):        0 kB\n\
         Dirty:                 0 kB\n\
         Writeback:             0 kB\n\
         SReclaimable:     500000 kB\n\
         SUnreclaim:       500000 kB\n\
         KReclaimable:     500000 kB\n\
         GPUActive:      20971520 kB\n\
         GPUReclaim:     40000000 kB\n",
    );
    let s_buggy = sample(&*buggy);
    let max_unaccounted = (65_163_628u64
        - (25_000_000 + 500_000 + 500_000 + 4_000_000 + 500_000 + 500_000 + 20_971_520))
        * 1024;
    let file_buggy = 1_000_000u64 * 1024;
    assert_eq!(
        s_buggy.supply.clean_cache,
        file_buggy + max_unaccounted,
        "runaway GPUReclaim must be capped at unaccounted RAM excluding GPUActive"
    );
    assert!(s_buggy.supply.total() <= s_buggy.total);

    // Case 3: Virtualized `/proc/meminfo` (`fuse.lxcfs`) excludes host-wide `GPUReclaim`.
    let lxc = Machine::new("linux-7x-gpu-reclaim-lxcfs");
    lxc.file(
        "/proc/self/mountinfo",
        "88 21 0:42 /proc/meminfo /proc/meminfo rw,nosuid,nodev,relatime - fuse.lxcfs lxcfs rw\n",
    );
    lxc.file(
        "/proc/meminfo",
        "MemTotal:       33554432 kB\n\
         MemFree:        20000000 kB\n\
         Active(file):     500000 kB\n\
         Inactive(file):   500000 kB\n\
         Dirty:                 0 kB\n\
         Writeback:             0 kB\n\
         GPUReclaim:     23538036 kB\n",
    );
    let s_lxc = sample(&*lxc);
    assert_eq!(
        s_lxc.supply.clean_cache,
        1_000_000u64 * 1024,
        "fuse.lxcfs container must exclude host-wide GPUReclaim"
    );
    assert!(s_lxc.supply.total() <= s_lxc.total);

    // Case 4: NUMA `allowed_nodes` credits per-node `GPUReclaim` bounded by node `GPUActive`.
    let numa = Machine::new("linux-7x-gpu-reclaim-numa");
    numa.file("/proc/self/status", "Mems_allowed_list:\t0\n");
    numa.file("/sys/devices/system/node/has_memory", "0-1\n");
    numa.file(
        "/proc/zoneinfo",
        "Node 0, zone   Normal\n        low      1000\n        high     1500\n",
    );
    numa.file(
        "/sys/devices/system/node/node0/meminfo",
        "Node 0 MemTotal:       33554432 kB\n\
         Node 0 MemFree:        10000000 kB\n\
         Node 0 Active(file):     500000 kB\n\
         Node 0 Inactive(file):   500000 kB\n\
         Node 0 Active(anon):    2000000 kB\n\
         Node 0 Inactive(anon):        0 kB\n\
         Node 0 Dirty:                 0 kB\n\
         Node 0 Writeback:             0 kB\n\
         Node 0 SReclaimable:     200000 kB\n\
         Node 0 SUnreclaim:       200000 kB\n\
         Node 0 KReclaimable:     200000 kB\n\
         Node 0 GPUActive:       1000000 kB\n\
         Node 0 GPUReclaim:     15000000 kB\n",
    );
    let node_limits = limits(&*numa);
    assert_eq!(node_limits.len(), 1);
    assert_eq!(
        node_limits[0].reclaimable_bytes,
        (1_000_000u64 + 15_000_000) * 1024,
        "NUMA allowed_nodes must credit per-node GPUReclaim"
    );
}

/// Regression for #961 (`@declan2010`, Linux 7.0 AMD RADV Renoir APU, 62.2 GiB RAM):
/// When lazy GTT allocations fault from `MemFree` and `GPUReclaim` into
/// `GPUActive` on Request 1, `bounded_kernel_misc_reclaimable` must drop
/// `supply` by the exact bytes moved into `GPUActive` without double-counting
/// `GPUReclaim` or letting `GPUActive` clip unrelated `file_clean` / `MemFree`.
#[test]
fn linux_7x_gpu_reclaim_transition_to_gpu_active_conserves_supply_without_double_count() {
    let before = Machine::new("linux-7x-renoir-before-req1");
    before.file(
        "/proc/meminfo",
        "MemTotal:       65244576 kB\n\
         MemFree:        30000000 kB\n\
         Active(file):    1000000 kB\n\
         Inactive(file):   800000 kB\n\
         Active(anon):   20000000 kB\n\
         Inactive(anon):  1000000 kB\n\
         Dirty:                 0 kB\n\
         Writeback:             0 kB\n\
         SReclaimable:     500000 kB\n\
         SUnreclaim:       500000 kB\n\
         KReclaimable:     500000 kB\n\
         GPUActive:       3000000 kB\n\
         GPUReclaim:      5000000 kB\n\
         SwapTotal:       8388604 kB\n\
         SwapFree:        8388604 kB\n",
    );
    let s0 = sample(&*before);

    // Request 1 faults 12,000,000 kB into GPUActive: 5,000,000 kB reused from
    // GPUReclaim + 7,000,000 kB allocated from MemFree.
    let after = Machine::new("linux-7x-renoir-after-req1");
    after.file(
        "/proc/meminfo",
        "MemTotal:       65244576 kB\n\
         MemFree:        23000000 kB\n\
         Active(file):    1000000 kB\n\
         Inactive(file):   800000 kB\n\
         Active(anon):   20000000 kB\n\
         Inactive(anon):  1000000 kB\n\
         Dirty:                 0 kB\n\
         Writeback:             0 kB\n\
         SReclaimable:     500000 kB\n\
         SUnreclaim:       500000 kB\n\
         KReclaimable:     500000 kB\n\
         GPUActive:      15000000 kB\n\
         GPUReclaim:            0 kB\n\
         SwapTotal:       8388604 kB\n\
         SwapFree:        8388604 kB\n",
    );
    let s1 = sample(&*after);

    let imm0 = u64::try_from(s0.supply.free_beyond_target).unwrap() + s0.supply.clean_cache;
    let imm1 = u64::try_from(s1.supply.free_beyond_target).unwrap() + s1.supply.clean_cache;
    assert_eq!(
        imm0 - imm1,
        12_000_000u64 * 1024,
        "transitioning 5M kB GPUReclaim + 7M kB MemFree into GPUActive must reduce immediate supply by exact 12M kB"
    );
    assert_eq!(s1.supply.clean_cache, 1_800_000u64 * 1024);
    assert!(s1.supply.total() <= s1.total);
}

#[test]
fn zfs_arc_cold_to_warm_conserves_supply_and_reserves_c_min_floor() {
    // Debian 12 + OpenZFS 2.1.11 on a 256 GiB host:
    // - `c_min` = 8 GiB (hard minimum ZFS refuses to shrink below)
    // - `c_max` = 128 GiB
    // - `zfs_arc_shrinker_limit` = 10000 (default in OpenZFS 2.1/2.2 -> 4 GiB shrinker cushion)
    // - 10 GiB active anon + 4 GiB SUnreclaim + 2 GiB file cache = 16 GiB non-ARC used/cached.
    const TOTAL_KIB: u64 = 256 * 1024 * 1024;
    const TOTAL: u64 = TOTAL_KIB * 1024;
    const C_MIN: u64 = 8 * GB;
    const C_MAX: u64 = 128 * GB;
    let arcstats = |size: u64| {
        format!(
            "5 1 0x01 99 4752 4651961209 398123456789\n\
             name                            type data\n\
             hits                            4    12345\n\
             c                               4    {size}\n\
             c_min                           4    {C_MIN}\n\
             c_max                           4    {C_MAX}\n\
             size                            4    {size}\n"
        )
    };
    let make_host = |name: &str, arc_size: u64, slab_arc_kib: u64, shrinker_limit: &str| {
        let m = Machine::new(name);
        let arc_kib = arc_size / 1024;
        // Scatter-ABD pages (`arc_kib - slab_arc_kib`) leave MemFree without appearing
        // in file LRU, SReclaimable, or KReclaimable; slab ARC appears in SReclaimable.
        let free_kib = TOTAL_KIB - (10 * 1024 * 1024) - (4 * 1024 * 1024) - (2 * 1024 * 1024) - arc_kib;
        m.file(
            "/proc/meminfo",
            &format!(
                "MemTotal:       {TOTAL_KIB} kB\n\
                 MemFree:         {free_kib} kB\n\
                 Active(file):    1048576 kB\n\
                 Inactive(file):  1048576 kB\n\
                 Active(anon):   10485760 kB\n\
                 Inactive(anon):        0 kB\n\
                 Dirty:                 0 kB\n\
                 Writeback:             0 kB\n\
                 SReclaimable:   {slab_arc_kib} kB\n\
                 SUnreclaim:      4194304 kB\n\
                 KReclaimable:   {slab_arc_kib} kB\n\
                 SwapTotal:       8388604 kB\n\
                 SwapFree:        8388604 kB\n"
            ),
        );
        m.file("/proc/spl/kstat/zfs/arcstats", &arcstats(arc_size));
        m.file(
            "/sys/module/zfs/parameters/zfs_arc_shrinker_limit",
            &format!("{shrinker_limit}\n"),
        );
        m
    };

    let cold = sample(&*make_host("zfs-cold", 0, 0, "10000"));
    let at_min = sample(&*make_host("zfs-at-min", C_MIN, 512 * 1024, "10000"));
    let warm = sample(&*make_host("zfs-warm-80g", 80 * GB, 4 * 1024 * 1024, "10000"));
    let unthrottled = sample(&*make_host("zfs-unthrottled-80g", 80 * GB, 4 * 1024 * 1024, "0"));

    // Expected floor: oom_floor(256 GiB, swap) = 2 GiB + shrinker cushion min(256/32, 4 GiB) = 4 GiB -> 6 GiB.
    let expected_floor = oom_floor(TOTAL, false) + 4 * GB;
    assert_eq!(cold.applied_floor, expected_floor);
    assert_eq!(at_min.applied_floor, expected_floor);
    assert_eq!(warm.applied_floor, expected_floor);
    assert_eq!(
        unthrottled.applied_floor,
        oom_floor(TOTAL, false),
        "zfs_arc_shrinker_limit=0 (OpenZFS 2.3+ / tuned) must not add shrinker cushion"
    );

    // Immediate supply is strictly conserved across cold (0) -> c_min (8 GiB) -> warm (80 GiB):
    // 256 - 10 anon - 4 SUnreclaim - 8 c_min - 6 floor = 228 GiB.
    let imm = |s: &crate::HostSample| {
        u64::try_from(s.supply.free_beyond_target).unwrap() + s.supply.clean_cache
    };
    assert_eq!(imm(&cold), 228 * GB, "cold ARC must withhold unallocated c_min from supply");
    assert_eq!(imm(&at_min), 228 * GB, "reaching c_min must conserve supply exactly");
    assert_eq!(imm(&warm), 228 * GB, "growing ARC to 80 GiB must conserve supply exactly");
    assert_eq!(cold.supply.clean_cache, 2 * GB);
    assert_eq!(at_min.supply.clean_cache, 2 * GB);
    assert_eq!(warm.supply.clean_cache, 2 * GB + (80 * GB - C_MIN));
    assert_eq!(imm(&unthrottled), 232 * GB);
    assert!(cold.supply.total() <= cold.total);
    assert!(warm.supply.total() <= warm.total);
}

#[test]
fn zfs_arc_bounded_against_disjoint_buckets_and_ignored_under_lxcfs() {
    // 1. Proxmox/LXC container (`fuse.lxcfs`): host-wide arcstats must be ignored so
    //    host ARC neither inflates container supply nor steals container c_min.
    const TOTAL_KIB: u64 = 64 * 1024 * 1024;
    let lxc = Machine::new("zfs-under-lxcfs");
    lxc.file(
        "/proc/self/mountinfo",
        "88 21 0:42 /proc/meminfo /proc/meminfo rw,nosuid,nodev,relatime - fuse.lxcfs lxcfs rw\n",
    );
    lxc.file(
        "/proc/meminfo",
        &format!(
            "MemTotal:       {TOTAL_KIB} kB\n\
             MemFree:        60000000 kB\n\
             Active(file):    2000000 kB\n\
             Inactive(file):        0 kB\n\
             Dirty:                 0 kB\n\
             Writeback:             0 kB\n\
             SwapTotal:       8388604 kB\n\
             SwapFree:        8388604 kB\n"
        ),
    );
    lxc.file(
        "/proc/spl/kstat/zfs/arcstats",
        "name type data\nsize 4 128849018880\nc_min 4 8589934592\nc_max 4 137438953472\n",
    );
    lxc.file("/sys/module/zfs/parameters/zfs_arc_shrinker_limit", "10000\n");
    lxc.file("/sys/module/zfs/version", "2.1.11-1+deb12u1\n");
    let s_lxc = sample(&*lxc);
    assert_eq!(s_lxc.supply.clean_cache, 2_000_000u64 * 1024);
    assert_eq!(s_lxc.applied_floor, oom_floor(TOTAL_KIB * 1024, false));
    assert!(s_lxc.supply.total() <= s_lxc.total);
    assert!(
        diagnostics(&*lxc).is_empty(),
        "virtualized lxcfs container must not emit host-global ZFS diagnostics"
    );

    // 2. Non-virtualized host where KReclaimable already accounts for large kernel misc
    //    pools: ZFS ARC crediting must stay strictly disjoint and never exceed MemTotal.
    let disjoint = Machine::new("zfs-disjoint-bound");
    disjoint.file(
        "/proc/meminfo",
        "MemTotal:       67108864 kB\n\
         MemFree:        20000000 kB\n\
         Active(file):    1000000 kB\n\
         Inactive(file):        0 kB\n\
         Active(anon):   20000000 kB\n\
         Inactive(anon):        0 kB\n\
         Dirty:                 0 kB\n\
         Writeback:             0 kB\n\
         SReclaimable:     500000 kB\n\
         SUnreclaim:       500000 kB\n\
         KReclaimable:   20500000 kB\n\
         SwapTotal:       8388604 kB\n\
         SwapFree:        8388604 kB\n",
    );
    disjoint.file(
        "/proc/spl/kstat/zfs/arcstats",
        "name type data\nsize 4 32212254720\nc_min 4 2147483648\nc_max 4 34359738368\n",
    );
    let s_disjoint = sample(&*disjoint);
    assert!(
        s_disjoint.supply.total() <= s_disjoint.total,
        "clean_cache + free_beyond_target must never exceed MemTotal"
    );
}

#[test]
fn zfs_diagnostics_reports_openzfs_21_direct_io_and_throttled_shrinker() {
    let make = |name: &str, version: &str, shrinker_limit: &str| {
        let m = Machine::new(name);
        m.file(
            "/proc/meminfo",
            "MemTotal:       268435456 kB\n\
             MemFree:        200000000 kB\n\
             SwapTotal:        8388604 kB\n\
             SwapFree:         8388604 kB\n",
        );
        m.file(
            "/proc/spl/kstat/zfs/arcstats",
            "name type data\nsize 4 42949672960\nc_min 4 8589934592\nc_max 4 137438953472\n",
        );
        m.file("/sys/module/zfs/version", &format!("{version}\n"));
        m.file(
            "/sys/module/zfs/parameters/zfs_arc_shrinker_limit",
            &format!("{shrinker_limit}\n"),
        );
        m
    };

    // Debian 12 / OpenZFS 2.1.11 default: reports both O_DIRECT and shrinker_limit=10000.
    let deb12 = diagnostics(&*make("zfs-deb12", "2.1.11-1+deb12u1", "10000"));
    assert_eq!(deb12.len(), 1);
    assert!(deb12[0].message.contains("OpenZFS 2.1.11-1+deb12u1 ignores O_DIRECT"));
    assert!(deb12[0].message.contains("zfs_arc_shrinker_limit=10000"));
    assert!(deb12[0].message.contains("primarycache=metadata"));

    // OpenZFS 2.3.0 with shrinker_limit=0: clean, emits no ZFS warning.
    let zfs23 = diagnostics(&*make("zfs-23", "2.3.0-1", "0"));
    assert!(zfs23.is_empty(), "OpenZFS 2.3+ with unthrottled shrinker needs no warning: {zfs23:?}");
}
