use super::super::{beyond, ColdPages, Limit, PressureLevel, ProcessLimitKind, Supply};
use super::limits::job_limits;
use super::memory::{
    commit_headroom, compute_pagefile_expansion_room, pagefile_disk_reserve, parse_pagefile_policy,
    volume_root, windows_floor, Counters, PagefilePolicy, PagefileVolumeState,
};
use super::*;
use seismic_topology::{flat_nodes, CacheSize, HostNode, PciLocation};
use windows_sys::Win32::System::JobObjects::{
    JOB_OBJECT_LIMIT_JOB_MEMORY, JOB_OBJECT_LIMIT_PROCESS_MEMORY, JOB_OBJECT_LIMIT_WORKINGSET,
};

const GB: u64 = 1 << 30;
const MB: u64 = 1 << 20;

/// A Windows machine's fixture for one case: 64 GiB, 40 GiB of it
/// available, a commit room of 100 GiB, no job, two memory nodes, a
/// process of 3 GiB private commit and 2 GiB working set.
struct Machine {
    status: MEMORYSTATUSEX,
    counters: Option<Counters>,
    nodes: Vec<Option<u64>>,
    job: Option<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>,
    process: PROCESS_MEMORY_COUNTERS,
    records: Vec<(LOGICAL_PROCESSOR_RELATIONSHIP, topology::ProcessorRecords)>,
    groups: Option<Vec<u16>>,
    affinity: Option<usize>,
    brand: Option<String>,
    smbios: Option<Vec<u8>>,
    parallelism: NonZeroUsize,
    build: u32,
    pagefile_expansion: u64,
}

impl Machine {
    fn new() -> Self {
        Self {
            status: MEMORYSTATUSEX {
                ullTotalPhys: 64 * GB,
                ullAvailPhys: 40 * GB,
                ullTotalPageFile: 120 * GB,
                ullAvailPageFile: 100 * GB,
                ..Default::default()
            },
            counters: Some(Counters {
                free_zero: 10 * GB,
                standby_core: 2 * GB,
                standby_reclaimable: 28 * GB,
            }),
            nodes: vec![Some(6 * GB), Some(4 * GB)],
            job: None,
            process: PROCESS_MEMORY_COUNTERS {
                PagefileUsage: 3 * GB as usize,
                WorkingSetSize: 2 * GB as usize,
                ..Default::default()
            },
            records: Vec::new(),
            groups: None,
            affinity: None,
            brand: None,
            smbios: None,
            parallelism: NonZeroUsize::new(4).unwrap(),
            build: 26100,
            pagefile_expansion: 0,
        }
    }

    fn in_job(
        mut self,
        flags: u32,
        edit: impl FnOnce(&mut JOBOBJECT_EXTENDED_LIMIT_INFORMATION),
    ) -> Self {
        let mut job = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
        job.BasicLimitInformation.LimitFlags = flags;
        edit(&mut job);
        self.job = Some(job);
        self
    }
}

impl Sys for Machine {
    fn memory_status(&self) -> MEMORYSTATUSEX {
        self.status
    }
    fn os_version(&self) -> OSVERSIONINFOW {
        OSVERSIONINFOW {
            dwMajorVersion: 10,
            dwBuildNumber: self.build,
            ..unsafe { std::mem::zeroed() }
        }
    }
    fn cpu_identity(&self) -> String {
        "cpu".into()
    }
    fn cpu_brand(&self) -> Option<String> {
        self.brand.clone()
    }
    fn processor_records(&self, relationship: LOGICAL_PROCESSOR_RELATIONSHIP) -> Option<topology::ProcessorRecords> {
        self.records
            .iter()
            .find(|(rel, _)| *rel == relationship)
            .map(|(_, records)| records.clone())
    }
    fn highest_node(&self) -> u16 {
        (self.nodes.len() - 1) as u16
    }
    fn numa_available(&self, node: u16) -> Option<u64> {
        self.nodes[usize::from(node)]
    }
    fn process_groups(&self) -> Option<Vec<u16>> {
        self.groups.clone()
    }
    fn affinity_mask(&self) -> Option<usize> {
        self.affinity
    }
    fn counters(&self) -> Option<Counters> {
        self.counters
    }
    fn memory_counters(&self) -> PROCESS_MEMORY_COUNTERS {
        self.process
    }
    fn low_memory(&self) -> bool {
        false
    }
    fn job(&self) -> Option<JOBOBJECT_EXTENDED_LIMIT_INFORMATION> {
        self.job
    }
    fn smbios_table(&self) -> Option<Vec<u8>> {
        self.smbios.clone()
    }
    fn page(&self) -> u64 {
        4096
    }
    fn parallelism(&self) -> NonZeroUsize {
        self.parallelism
    }
    fn pagefile_expansion_room(&self, _total_phys: u64) -> u64 {
        self.pagefile_expansion
    }
}

fn supply(free: u64, floor: u64, clean: u64) -> Supply {
    Supply {
        free_beyond_target: beyond(free, floor),
        clean_cache: clean,
        cold_reclaimable: 0,
    }
}

/// The performance counters split free+zero from reclaimable standby while
/// keeping `Standby Cache Core` protected and reserving Windows' safety floor;
/// Windows reports no harm because no unprivileged counter separates
/// reclaimed-page refaults from cold file reads.
#[test]
fn the_counters_split_free_from_standby() {
    let sample = sample(&Machine::new());
    let floor = windows_floor(64 * GB);
    assert_eq!(floor, 512 * MB);
    assert_eq!(
        (sample.total, sample.supply, sample.cold, sample.harm),
        (
            64 * GB,
            supply(10 * GB, floor, 28 * GB),
            ColdPages {
                machine: 0,
                own: None
            },
            None,
        )
    );
}

/// Exhausting system commit below the safety floor signals pressure even
/// before `LowMemoryResourceNotification` triggers.
#[test]
fn tight_commit_signals_pressure_proactively() {
    let mut tight = Machine::new();
    let floor = windows_floor(64 * GB);
    tight.status.ullAvailPageFile = floor;
    assert_eq!(sample(&tight).pressure, Some(PressureLevel::Warn));
    tight.status.ullAvailPageFile = floor / 2;
    assert_eq!(sample(&tight).pressure, Some(PressureLevel::Critical));
}

/// Windows never misreports `PagefileUsage - PrivateWorkingSetSize` as trimmed
/// host RAM: WDDM backs `cuMemAlloc` VRAM in `PagefileUsage`, which would
/// otherwise report gigabytes of fake trimmed host memory.
#[test]
fn wddm_pagefile_commit_never_reports_fake_own_reclaimed() {
    let mut machine = Machine::new();
    machine.process.PagefileUsage = 16 * GB as usize;
    machine.process.WorkingSetSize = 2 * GB as usize;
    assert_eq!(sample(&machine).own_reclaimed, None);
}

/// Without the performance counters (an account outside Performance
/// Monitor Users), the free and zero lists are the nodes' available
/// bytes summed, the standby lists the rest of `ullAvailPhys`, less the
/// host safety floor, and no harm is counted.
#[test]
fn without_the_counters_free_is_the_nodes_and_standby_the_rest() {
    let floor = windows_floor(64 * GB);
    let taken = sample(&Machine {
        counters: None,
        ..Machine::new()
    });
    assert_eq!(
        (taken.total, taken.supply, taken.harm),
        (64 * GB, supply(10 * GB, floor, 30 * GB), None)
    );
    // One node's available bytes include its standby lists: all free.
    let one_node = Machine {
        counters: None,
        nodes: vec![Some(40 * GB)],
        ..Machine::new()
    };
    assert_eq!(sample(&one_node).supply, supply(40 * GB, floor, 0));
    // A number naming no node adds nothing.
    let sparse = Machine {
        counters: None,
        nodes: vec![Some(5 * GB), None, Some(2 * GB)],
        ..Machine::new()
    };
    assert_eq!(sample(&sparse).supply, supply(7 * GB, floor, 33 * GB));
}

/// Outside a job, no limit: the host's total and supply.
#[test]
fn outside_a_job_there_is_no_limit() {
    let machine = Machine::new();
    assert!(job_limits(&machine, &machine.status).is_empty());
    assert_eq!(sample(&machine).total, 64 * GB);
}

/// A job-wide commit limit (a process-isolated container's `--memory`)
/// is the scope's total, its room the commit the job has left
/// (`ullTotalPageFile − ullAvailPageFile` used of it), never an unknown.
#[test]
fn a_job_commit_limit_bounds_the_scope() {
    let mut machine = Machine::new()
        .in_job(JOB_OBJECT_LIMIT_JOB_MEMORY, |job| job.JobMemoryLimit = 8 * GB as usize);
    machine.status.ullTotalPageFile = 8 * GB;
    machine.status.ullAvailPageFile = 2 * GB;
    assert_eq!(
        job_limits(&machine, &machine.status),
        [Limit {
            kind: ProcessLimitKind::WindowsJobCommit,
            limit_bytes: 8 * GB,
            used_bytes: 6 * GB,
            reclaimable_bytes: 0,
            floor_bytes: 0,
        }]
    );
    let sample = sample(&machine);
    assert_eq!((sample.total, sample.supply.total()), (8 * GB, 2 * GB));
}

/// A job's per-process commit limit binds against this process's
/// private commit.
#[test]
fn a_job_process_limit_binds_against_private_commit() {
    let machine = Machine::new().in_job(JOB_OBJECT_LIMIT_PROCESS_MEMORY, |job| {
        job.ProcessMemoryLimit = 4 * GB as usize
    });
    let sample = sample(&machine);
    assert_eq!((sample.total, sample.supply), (4 * GB, supply(GB, 0, 0)));
}

/// A job's working-set limit is a physical scope against this process's
/// working set.
#[test]
fn a_job_working_set_limit_is_a_physical_scope() {
    let machine = Machine::new().in_job(JOB_OBJECT_LIMIT_WORKINGSET, |job| {
        job.BasicLimitInformation.MaximumWorkingSetSize = 5 * GB as usize
    });
    assert_eq!(
        job_limits(&machine, &machine.status),
        [Limit {
            kind: ProcessLimitKind::WindowsJobWorkingSet,
            limit_bytes: 5 * GB,
            used_bytes: 2 * GB,
            reclaimable_bytes: 0,
            floor_bytes: 0,
        }]
    );
    let sample = sample(&machine);
    assert_eq!((sample.total, sample.supply), (5 * GB, supply(3 * GB, 0, 0)));
}

/// Without the processor records, the flat topology of the quota's
/// CPUs, and `CacheSize::UNREPORTED` for cache.
#[test]
fn without_the_records_the_processors_are_flat() {
    let machine = Machine::new();
    let flat = processors(&machine);
    assert_eq!(flat.nodes()[0].cores.len(), 4);
    assert_eq!(flat.nodes(), flat_nodes(flat.allowed()));
    assert_eq!(last_level_cache(&machine), CacheSize::UNREPORTED);
    assert_eq!(
        device_node(
            &machine,
            PciLocation {
                domain: 0,
                bus: 0,
                device: 0
            }
        ),
        HostNode::Any
    );
    assert_eq!(
        cpu_model(&machine),
        format!("CPU ({})", std::env::consts::ARCH)
    );
    let named = Machine {
        brand: Some("AMD Ryzen 9 9950X".into()),
        ..Machine::new()
    };
    assert_eq!(cpu_model(&named), "AMD Ryzen 9 9950X");
}

/// On Windows 10 22H2 (build 19045), which fails `RelationNumaNodeEx`, the
/// nodes come from `RelationNumaNode` (whose records there carry
/// `GroupCount == 0`), with the real cores and their threads.
#[test]
fn before_numa_node_ex_the_nodes_come_from_numa_node() {
    use windows_sys::Win32::System::SystemInformation::{
        GROUP_AFFINITY, NUMA_NODE_RELATIONSHIP, NUMA_NODE_RELATIONSHIP_0, PROCESSOR_RELATIONSHIP,
        RelationNumaNode, RelationProcessorCore, SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX,
    };

    fn pack(items: &[SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX]) -> topology::ProcessorRecords {
        let byte_len = std::mem::size_of_val(items);
        let mut words = vec![0u64; byte_len.div_ceil(8)];
        // SAFETY: `items` is a contiguous slice of `byte_len` initialized bytes and `words`
        // holds at least `byte_len` bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(
                items.as_ptr().cast::<u8>(),
                words.as_mut_ptr().cast::<u8>(),
                byte_len,
            );
        }
        topology::ProcessorRecords::new(words, byte_len)
    }

    let record_size = std::mem::size_of::<SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>() as u32;
    let core_record = |mask: usize| {
        // SAFETY: `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` is a C ABI struct/union where
        // all-zeroes is a valid bit pattern, ensuring union padding bytes are initialized.
        let mut record: SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX = unsafe { std::mem::zeroed() };
        record.Relationship = RelationProcessorCore;
        record.Size = record_size;
        record.Anonymous.Processor = PROCESSOR_RELATIONSHIP {
            Flags: 1,
            EfficiencyClass: 0,
            Reserved: [0; 20],
            GroupCount: 1,
            GroupMask: [GROUP_AFFINITY {
                Mask: mask,
                Group: 0,
                Reserved: [0; 3],
            }],
        };
        record
    };
    let numa_record = {
        // SAFETY: all-zeroes initializes all union padding bytes before populating `NumaNode`.
        let mut record: SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX = unsafe { std::mem::zeroed() };
        record.Relationship = RelationNumaNode;
        record.Size = record_size;
        record.Anonymous.NumaNode = NUMA_NODE_RELATIONSHIP {
            NodeNumber: 0,
            Reserved: [0; 18],
            // Windows 10 `RelationNumaNode` sets `GroupCount = 0` with one `GroupMask`.
            GroupCount: 0,
            Anonymous: NUMA_NODE_RELATIONSHIP_0 {
                GroupMask: GROUP_AFFINITY {
                    Mask: 0b1111,
                    Group: 0,
                    Reserved: [0; 3],
                },
            },
        };
        record
    };

    let machine = Machine {
        nodes: vec![Some(16 * GB)],
        records: vec![
            (RelationProcessorCore, pack(&[core_record(0b0011), core_record(0b1100)])),
            (RelationNumaNode, pack(&[numa_record])),
        ],
        groups: Some(vec![0]),
        affinity: Some(0b1111),
        build: 19045,
        ..Machine::new()
    };

    let topo = processors(&machine);
    assert_eq!(topo.nodes().len(), 1);
    assert_eq!(topo.nodes()[0].id, 0);
    assert!(topo.nodes()[0].memory);
    assert_eq!(topo.nodes()[0].cores.len(), 2);
    assert_eq!(topo.nodes()[0].cores[0].threads, vec![0, 1]);
    assert_eq!(topo.nodes()[0].cores[1].threads, vec![2, 3]);
    assert_eq!(topo.allowed().iter().copied().collect::<Vec<_>>(), vec![0, 1, 2, 3]);
}

/// `RelationNumaNodeEx` only on builds that know it ([`topology::NUMA_NODE_EX_BUILD`]).
#[test]
fn numa_nodes_come_from_the_relationship_the_build_knows() {
    use windows_sys::Win32::System::SystemInformation::{RelationNumaNode, RelationNumaNodeEx};
    let on = |build| topology::numa_relationship(&Machine { build, ..Machine::new() });
    assert_eq!(on(19045), RelationNumaNode);
    assert_eq!(on(topology::NUMA_NODE_EX_BUILD - 1), RelationNumaNode);
    assert_eq!(on(topology::NUMA_NODE_EX_BUILD), RelationNumaNodeEx);
    assert_eq!(on(26100), RelationNumaNodeEx);
}

#[test]
fn retry_insufficient_buffer_succeeds_immediately_and_after_resize() {
    use windows_sys::Win32::Foundation::ERROR_INSUFFICIENT_BUFFER;
    let insufficient = ERROR_INSUFFICIENT_BUFFER as i32;

    let immediate = retry_insufficient_buffer("test_immediate", || Ok::<_, std::io::Error>(42u32));
    assert_eq!(immediate.unwrap(), 42);

    let mut attempts = 0usize;
    let resized = retry_insufficient_buffer("test_resize", || {
        attempts += 1;
        if attempts < 3 {
            Err(std::io::Error::from_raw_os_error(insufficient))
        } else {
            Ok(vec![1u16, 2u16])
        }
    });
    assert_eq!(attempts, 3);
    assert_eq!(resized.unwrap(), vec![1u16, 2u16]);

    let mut err_attempts = 0usize;
    let other_err = retry_insufficient_buffer("test_other_err", || {
        err_attempts += 1;
        Err::<(), _>(std::io::Error::new(std::io::ErrorKind::PermissionDenied, "denied"))
    });
    assert_eq!(err_attempts, 1);
    assert_eq!(other_err.unwrap_err().kind(), std::io::ErrorKind::PermissionDenied);
}

#[test]
fn retry_insufficient_buffer_terminates_on_persistent_error() {
    use windows_sys::Win32::Foundation::ERROR_INSUFFICIENT_BUFFER;
    let insufficient = ERROR_INSUFFICIENT_BUFFER as i32;

    let mut attempts = 0usize;
    let result = retry_insufficient_buffer("test_spin", || {
        attempts += 1;
        Err::<(), _>(std::io::Error::from_raw_os_error(insufficient))
    });
    assert_eq!(attempts, MAX_BUFFER_ATTEMPTS);
    assert_eq!(result.unwrap_err().raw_os_error(), Some(insufficient));
}

/// Issue #460 Part A: when WDDM `cuMemAlloc` leaves Windows' lazy
/// `ullAvailPageFile` near `windows_floor` while physical Standby RAM and
/// auto-expandable pagefile room are abundant, `HostSample` keeps full
/// physical supply and `PressureLevel::Normal` instead of collapsing to 0.
#[test]
fn wddm_lazy_pagefile_expansion_preserves_physical_supply_and_normal_pressure() {
    let mut machine = Machine::new();
    machine.status.ullTotalPhys = 48 * GB;
    machine.status.ullAvailPhys = 20 * GB;
    // Lazy Windows watermark right after +21.4 GiB WDDM `cuMemAlloc`:
    // `ullAvailPageFile` is only 459 MiB, while Standby holds 20 GiB and
    // system-managed `pagefile.sys` can still expand by 80 GiB.
    machine.status.ullAvailPageFile = 459 * MB;
    machine.counters = Some(Counters {
        free_zero: 2 * MB,
        standby_core: 512 * MB,
        standby_reclaimable: 20 * GB,
    });
    machine.pagefile_expansion = 80 * GB;

    let floor = windows_floor(48 * GB);
    let taken = sample(&machine);
    assert_eq!(taken.pressure, Some(PressureLevel::Normal));
    assert_eq!(taken.supply.free_beyond_target, beyond(2 * MB, floor));
    assert_eq!(taken.supply.clean_cache, 20 * GB);
    assert_eq!(
        taken.supply.balance(),
        (20 * GB + 2 * MB - floor) as i64,
        "expandable pagefile room must prevent lazy ullAvailPageFile from collapsing Standby supply"
    );
    assert_eq!(
        commit_headroom(&machine),
        Some((459 * MB + 80 * GB) - floor),
        "WDDM virtual commit headroom includes expandable pagefile capacity"
    );
}

/// Issue #460 Part A: even under a hard commit ceiling (fixed/disabled pagefile,
/// `pagefile_expansion = 0`) when `free_zero < windows_floor` (Windows' normal
/// Standby-heavy state), `sample()` must NOT double-subtract `windows_floor`
/// and fabricate a negative `FloorShort` balance while `ullAvailPageFile > floor`.
#[test]
fn hard_commit_bound_never_double_subtracts_floor_when_free_zero_is_small() {
    let mut machine = Machine::new();
    machine.status.ullTotalPhys = 48 * GB;
    machine.status.ullAvailPhys = 20 * GB;
    let floor = windows_floor(48 * GB); // 384 MiB
    // Hard commit ceiling leaves 60 MiB above `floor` (`free_zero = 2 MiB < floor`).
    machine.status.ullAvailPageFile = floor + 60 * MB;
    machine.counters = Some(Counters {
        free_zero: 2 * MB,
        standby_core: 512 * MB,
        standby_reclaimable: 20 * GB,
    });
    machine.pagefile_expansion = 0;

    let taken = sample(&machine);
    assert_eq!(taken.supply.free_beyond_target, 0);
    assert_eq!(taken.supply.clean_cache, 60 * MB);
    assert_eq!(
        taken.supply.balance(),
        (60 * MB) as i64,
        "positive commit room above floor must never turn negative via double floor subtraction"
    );
    assert_eq!(taken.supply.total(), 60 * MB);
    assert_eq!(taken.pressure, Some(PressureLevel::Normal));
    assert_eq!(commit_headroom(&machine), Some(60 * MB));

    // Once hard commit actually falls below `floor`, balance goes negative by the exact deficit
    // and proactive pressure triggers.
    machine.status.ullAvailPageFile = floor - 100 * MB;
    let short = sample(&machine);
    assert_eq!(short.supply.free_beyond_target, -(100 * MB as i64));
    assert_eq!(short.supply.clean_cache, 0);
    assert_eq!(short.supply.balance(), -(100 * MB as i64));
    assert_eq!(short.pressure, Some(PressureLevel::Warn));
    assert_eq!(commit_headroom(&machine), Some(0));

    machine.status.ullAvailPageFile = floor / 2;
    let critical = sample(&machine);
    assert_eq!(critical.pressure, Some(PressureLevel::Critical));
    assert_eq!(commit_headroom(&machine), Some(0));
}

/// A Windows Job Object commit limit cannot be raised by expanding `pagefile.sys`:
/// `pagefile_expansion` must be ignored inside a job commit limit for both
/// `sample()` and `commit_headroom()`.
#[test]
fn job_commit_limit_ignores_pagefile_expansion() {
    let mut machine = Machine::new()
        .in_job(JOB_OBJECT_LIMIT_JOB_MEMORY, |job| {
            job.JobMemoryLimit = 8 * GB as usize
        });
    machine.status.ullTotalPageFile = 8 * GB;
    machine.status.ullAvailPageFile = 2 * GB;
    machine.pagefile_expansion = 100 * GB;

    let taken = sample(&machine);
    assert_eq!((taken.total, taken.supply.total()), (8 * GB, 2 * GB));
    assert_eq!(commit_headroom(&machine), Some(2 * GB));

    // Per-process job commit limit bounds `commit_headroom` even when system
    // `ullAvailPageFile` is larger.
    let mut proc_limited = Machine::new()
        .in_job(JOB_OBJECT_LIMIT_PROCESS_MEMORY, |job| {
            job.ProcessMemoryLimit = 4 * GB as usize
        });
    proc_limited.process.PagefileUsage = 3 * GB as usize;
    proc_limited.pagefile_expansion = 100 * GB;
    assert_eq!(commit_headroom(&proc_limited), Some(GB));
}

/// Parsing and sizing of Windows `PagingFiles` / `ExistingPageFiles` entries
/// across auto-managed, explicit system-managed, custom growable, fixed-size,
/// disabled, multi-drive, and disk-constrained configurations.
#[test]
fn pagefile_policy_parsing_and_expansion_room() {
    assert_eq!(
        parse_pagefile_policy(r"?:\pagefile.sys"),
        Some(PagefilePolicy {
            path: None,
            max_bytes: None,
        })
    );
    assert_eq!(
        parse_pagefile_policy(r"?:\pagefile.sys 0 0"),
        Some(PagefilePolicy {
            path: None,
            max_bytes: None,
        })
    );
    assert_eq!(
        parse_pagefile_policy(r"?\pagefile.sys"),
        Some(PagefilePolicy {
            path: None,
            max_bytes: None,
        })
    );
    assert_eq!(
        parse_pagefile_policy(r"D:\pagefile.sys 0 0"),
        Some(PagefilePolicy {
            path: Some(r"D:\pagefile.sys".into()),
            max_bytes: None,
        })
    );
    assert_eq!(
        parse_pagefile_policy(r"C:\pagefile.sys 4096 32768"),
        Some(PagefilePolicy {
            path: Some(r"C:\pagefile.sys".into()),
            max_bytes: Some(32 * GB),
        })
    );
    assert_eq!(
        parse_pagefile_policy(r"C:\My Dir\pagefile.sys 8192 8192"),
        Some(PagefilePolicy {
            path: Some(r"C:\My Dir\pagefile.sys".into()),
            max_bytes: Some(8 * GB),
        })
    );
    assert_eq!(volume_root(r"d:\pagefile.sys"), Some(r"D:\".into()));
    assert_eq!(volume_root("relative.sys"), None);

    // 1. Disabled pagefile ("No paging file") -> 0 expansion room.
    assert_eq!(
        compute_pagefile_expansion_room(48 * GB, &[], &[r"\??\C:\pagefile.sys".into()], |_, _| {
            unreachable!("empty PagingFiles must not query disk")
        }),
        0
    );

    // 2. Wildcard `?:\pagefile.sys` (Windows 10/11 default automatic pagefile)
    // and legacy `?\pagefile.sys` on 1 TiB C: drive (200 GiB free), 48 GiB RAM,
    // current pagefile 20 GiB -> system cap = min(144 GiB, 1024/8 = 128 GiB) = 128 GiB
    // -> room = 108 GiB.
    for wildcard in [r"?:\pagefile.sys", r"?\pagefile.sys"] {
        let auto_room = compute_pagefile_expansion_room(
            48 * GB,
            &[wildcard.into()],
            &[r"\??\C:\pagefile.sys".into()],
            |path, root| {
                assert_eq!(path, r"C:\pagefile.sys");
                assert_eq!(root, r"C:\");
                Some(PagefileVolumeState {
                    current_bytes: 20 * GB,
                    volume_free_bytes: 200 * GB,
                    volume_total_bytes: 1024 * GB,
                })
            },
        );
        assert_eq!(auto_room, 108 * GB, "wildcard {wildcard}");
    }

    // 2b. Windows 11 Strix Halo asymmetric BIOS split (96 GiB BIOS VRAM +
    // 32 GiB OS RAM) with default `?:\pagefile.sys` currently at 4 GiB on a
    // 1 TiB NVMe (200 GiB free): system cap = min(3 * 32 GiB = 96 GiB, 128 GiB)
    // = 96 GiB -> 92 GiB expansion room (#568).
    let strix_halo_room = compute_pagefile_expansion_room(
        32 * GB,
        &[r"?:\pagefile.sys".into()],
        &[r"\??\C:\pagefile.sys".into()],
        |path, root| {
            assert_eq!(path, r"C:\pagefile.sys");
            assert_eq!(root, r"C:\");
            Some(PagefileVolumeState {
                current_bytes: 4 * GB,
                volume_free_bytes: 200 * GB,
                volume_total_bytes: 1024 * GB,
            })
        },
    );
    assert_eq!(strix_halo_room, 92 * GB);

    // 3. Explicit `D:\pagefile.sys 0 0` on 360 GiB D: (293 GiB free), 110 GiB RAM,
    // current 16 GiB -> system cap = min(330 GiB, 360/8 = 45 GiB) = 45 GiB -> room = 29 GiB.
    let explicit_sys = compute_pagefile_expansion_room(
        110 * GB,
        &[r"D:\pagefile.sys 0 0".into()],
        &[r"\??\D:\pagefile.sys".into()],
        |_, _| {
            Some(PagefileVolumeState {
                current_bytes: 16 * GB,
                volume_free_bytes: 293 * GB,
                volume_total_bytes: 360 * GB,
            })
        },
    );
    assert_eq!(explicit_sys, 29 * GB);

    // 4. Fixed pagefile (`8192 8192`) already at 8 GiB -> 0 room.
    let fixed_room = compute_pagefile_expansion_room(
        48 * GB,
        &[r"C:\pagefile.sys 8192 8192".into()],
        &[r"\??\C:\pagefile.sys".into()],
        |_, _| {
            Some(PagefileVolumeState {
                current_bytes: 8 * GB,
                volume_free_bytes: 200 * GB,
                volume_total_bytes: 1024 * GB,
            })
        },
    );
    assert_eq!(fixed_room, 0);

    // 5. Custom growable (`4096 32768`) currently at 12 GiB -> 20 GiB room,
    // bounded by free disk space minus `pagefile_disk_reserve`.
    let custom_room = compute_pagefile_expansion_room(
        48 * GB,
        &[r"C:\pagefile.sys 4096 32768".into()],
        &[],
        |_, _| {
            Some(PagefileVolumeState {
                current_bytes: 12 * GB,
                volume_free_bytes: 10 * GB,
                volume_total_bytes: 500 * GB,
            })
        },
    );
    assert_eq!(pagefile_disk_reserve(500 * GB), 4 * GB);
    assert_eq!(custom_room, 6 * GB);

    // 6. Nearly-full disk (free <= disk_reserve) -> 0 expansion room.
    let full_disk = compute_pagefile_expansion_room(
        48 * GB,
        &[r"C:\pagefile.sys 0 0".into()],
        &[],
        |_, _| {
            Some(PagefileVolumeState {
                current_bytes: 8 * GB,
                volume_free_bytes: 3 * GB,
                volume_total_bytes: 500 * GB,
            })
        },
    );
    assert_eq!(full_disk, 0);
}

/// User `reserve_bytes` deducts cleanly beyond `windows_floor` from both physical
/// supply and pagefile commit headroom while keeping `PressureLevel` strictly on
/// `windows_floor` and preserving `used = total - supply` (zero accounting drift).
#[test]
fn windows_user_reserve_bounds_commit_without_false_pressure_or_drift() {
    let mut machine = Machine::new();
    machine.status.ullAvailPageFile = 12 * GB;
    let baseline = sample(&machine);
    let floor = windows_floor(64 * GB);
    assert_eq!(baseline.pressure, Some(PressureLevel::Normal));
    assert_eq!(baseline.supply.total(), 12 * GB - floor);
    let baseline_used = (baseline.total as i128) - baseline.supply.signed_total();

    let limit = seismic_topology::StoreMemoryLimit {
        max_bytes: Some(32 * GB),
        reserve_bytes: Some(8 * GB),
    };
    let limited = memory::sample_with_limits(&machine, &limit);
    let extra = 8 * GB - floor;
    assert_eq!(limited.pressure, Some(PressureLevel::Normal));
    assert_eq!(limited.user_reserve, extra);
    assert_eq!(limited.user_cap, Some(32 * GB));
    assert_eq!(limited.total, 64 * GB - extra);
    assert_eq!(limited.supply.total(), 4 * GB);
    let limited_used = (limited.total as i128) - limited.supply.signed_total();
    assert_eq!(limited_used, baseline_used);

    // Even when `ullAvailPageFile` drops below `reserve_bytes` (but remains well above
    // `windows_floor`), usable supply goes to 0 without triggering false Warn/Critical.
    machine.status.ullAvailPageFile = 6 * GB;
    let below_reserve = memory::sample_with_limits(&machine, &limit);
    assert_eq!(below_reserve.pressure, Some(PressureLevel::Normal));
    assert_eq!(below_reserve.supply.total(), 0);
}

/// Issue #568: Windows `HostSample::commit_headroom` always captures effective
/// virtual commit (including growable pagefile expansion even when current
/// `ullAvailPageFile > ullAvailPhys + floor`, as on asymmetric 96/32 BIOS-split
/// APUs), deducts configured `user_reserve`, and respects Windows Job Object
/// commit limits.
#[test]
fn windows_host_sample_populates_commit_headroom_with_pagefile_and_job_limits() {
    let mut halo = Machine::new();
    halo.status.ullTotalPhys = 32 * GB;
    halo.status.ullAvailPhys = 24 * GB;
    halo.status.ullTotalPageFile = 48 * GB;
    halo.status.ullAvailPageFile = 40 * GB;
    halo.counters = Some(Counters {
        free_zero: 10 * GB,
        standby_core: GB,
        standby_reclaimable: 13 * GB,
    });
    halo.pagefile_expansion = 60 * GB;

    let floor = windows_floor(32 * GB); // 256 MiB
    let taken = sample(&halo);
    assert_eq!(
        taken.commit_headroom,
        Some(100 * GB - floor),
        "commit_headroom must include pagefile expansion room even when ullAvailPageFile > ullAvailPhys"
    );
    assert_eq!(commit_headroom(&halo), Some(100 * GB - floor));

    // User reserve deducts `extra = reserve - floor` from `commit_headroom` too.
    let limit = seismic_topology::StoreMemoryLimit {
        max_bytes: Some(90 * GB),
        reserve_bytes: Some(4 * GB),
    };
    let reserved = memory::sample_with_limits(&halo, &limit);
    assert_eq!(reserved.commit_headroom, Some(100 * GB - 4 * GB));

    // Inside a Job Object commit limit, pagefile expansion is ignored.
    let mut jobbed = halo.in_job(JOB_OBJECT_LIMIT_JOB_MEMORY, |job| {
        job.JobMemoryLimit = 12 * GB as usize
    });
    jobbed.status.ullTotalPageFile = 12 * GB;
    jobbed.status.ullAvailPageFile = 5 * GB;
    let job_sample = sample(&jobbed);
    assert_eq!(job_sample.commit_headroom, Some(5 * GB));
}
