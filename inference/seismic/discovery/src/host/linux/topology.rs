//! The host's processors and the placement of threads on them, a PCI
//! device's memory node, the machine's firmware names, and the PSI files a
//! pressure trigger watches.

use super::super::resolve;
use super::Sys;
use seismic_topology::{
    flat_nodes, Core, DrmMemory, Firmware, HostNode, MemoryNode, PciLocation, Processors,
};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The PSI files a pressure trigger watches (`crate::pressure`), the ones a
/// sample's pressure level reads: the machine's (`/proc/pressure/memory`)
/// and this process's cgroup v2's `memory.pressure`
/// ([`super::limits::Cgroups::unified`]) where it has one. Each file whose
/// trigger the kernel refuses is left unwatched alone.
pub(crate) fn pressure_files(sys: &impl Sys) -> Vec<PathBuf> {
    let cgroups = super::limits::Cgroups::of_process(sys);
    std::iter::once(PathBuf::from("/proc/pressure/memory"))
        .chain(cgroups.unified().map(|cgroup| cgroup.join("memory.pressure")))
        .collect()
}

/// A Linux CPU or node range list (`0-3,8,10-11`), every part parsed or an
/// error.
pub(super) fn parse_range_list(list: &str) -> Result<Vec<usize>, String> {
    let number = |text: &str| {
        text.parse::<usize>()
            .map_err(|_| format!("{list:?} is no range list"))
    };
    let mut values = Vec::new();
    for part in list.trim().split(',').filter(|part| !part.is_empty()) {
        match part.split_once('-') {
            Some((low, high)) => {
                let (low, high) = (number(low)?, number(high)?);
                if low > high {
                    return Err(format!("{list:?} is no range list"));
                }
                values.extend(low..=high);
            }
            None => values.push(number(part)?),
        }
    }
    Ok(values)
}

/// A Linux PCI `numa_node` file's contents: `-1` is no preference ([`HostNode::Any`]).
fn parse_device_node(text: &str) -> Result<HostNode, String> {
    match text.trim().parse::<i64>() {
        Ok(-1) => Ok(HostNode::Any),
        Ok(node) => usize::try_from(node)
            .map(HostNode::Node)
            .map_err(|_| format!("{text:?} is no node")),
        Err(_) => Err(format!("{text:?} is no node")),
    }
}

/// The nodes sysfs reports (`/sys/devices`): each online node (one node
/// of every online CPU where the kernel has no nodes: no `system/node`),
/// whether it has memory, and its online CPUs grouped into cores by their
/// thread siblings. A hybrid part lists its performance CPUs
/// (`cpu_core/cpus`, x86) or states them by capacity
/// ([`above_lowest_capacity`], arm64); where it does neither, the kernel
/// states no core kinds and every core serves.
///
/// Linux guarantees every CPU in a task's affinity mask (`allowed`) is online;
/// if `/sys/devices/system/cpu/online` omits any allowed CPU (for instance
/// when `lxcfs` virtualizes `online` to `0-(N-1)` for a non-contiguous
/// container cpuset like `0,8,13,17,21,22,33,34`), `allowed` is used as the
/// authoritative online set. None where any required sysfs topology file is
/// absent or where the resulting nodes omit any CPU in `allowed`: a partial or
/// mismatched sysfs topology falls back to [`flat_nodes`] over `allowed`.
///
/// # Panics
/// Where a list present does not parse.
fn sysfs_nodes(sys: &impl Sys, allowed: &BTreeSet<usize>) -> Option<Vec<MemoryNode>> {
    let list = |path: &str| -> Option<Vec<usize>> {
        let path = Path::new("/sys/devices").join(path);
        let text = sys.text(&path)?;
        Some(
            parse_range_list(&text)
                .unwrap_or_else(|error| panic!("invariant violated: {}: {error}", path.display())),
        )
    };
    let sysfs_online: BTreeSet<usize> = list("system/cpu/online")?.into_iter().collect();
    let online: &BTreeSet<usize> = if allowed.is_subset(&sysfs_online) {
        &sysfs_online
    } else {
        allowed
    };
    let performance = list("cpu_core/cpus").or_else(|| above_lowest_capacity(sys, online, allowed));
    let nodes: Vec<(usize, bool, Vec<usize>)> = match list("system/node/online") {
        Some(indices) => {
            let memory = list("system/node/has_memory")?;
            indices
                .into_iter()
                .map(|index| {
                    Some((
                        index,
                        memory.contains(&index),
                        list(&format!("system/node/node{index}/cpulist"))?,
                    ))
                })
                .collect::<Option<_>>()?
        }
        None => vec![(0, true, online.iter().copied().collect())],
    };
    let built: Vec<MemoryNode> = nodes
        .into_iter()
        .map(|(id, memory, cpus)| {
            let mut cores: Vec<Core> = Vec::new();
            for cpu in cpus.into_iter().filter(|cpu| online.contains(cpu)) {
                let mut threads =
                    list(&format!("system/cpu/cpu{cpu}/topology/thread_siblings_list"))?;
                threads.retain(|thread| online.contains(thread));
                threads.sort_unstable();
                if !threads.is_empty() && !cores.iter().any(|core| core.threads == threads) {
                    let performance = performance
                        .as_ref()
                        .is_none_or(|performance| performance.contains(&cpu));
                    cores.push(Core { threads, performance });
                }
            }
            Some(MemoryNode { id, memory, cores })
        })
        .collect::<Option<_>>()?;
    let covered: BTreeSet<usize> = built
        .iter()
        .flat_map(|node| &node.cores)
        .flat_map(|core| &core.threads)
        .copied()
        .collect();
    if !allowed.is_subset(&covered) {
        return None;
    }
    Some(built)
}

/// The CPUs of `online` above the lowest capacity any of them states
/// (`system/cpu/cpu<n>/cpu_capacity`), where they differ. A part whose
/// clusters differ in capacity (arm64's big, mid and little clusters, or one
/// core at two clocks) keeps its lowest-capacity cores, its efficiency cores,
/// out of the performance cores, as a hybrid x86 part's `cpu_core/cpus` and an
/// Apple part's first performance level do. A pool split evenly over its
/// participants waits at every step for its slowest. None where an online CPU
/// states no capacity, where every one states the same, or where `allowed`
/// holds none above the lowest (an efficiency-only cpuset): there every core
/// serves.
///
/// # Panics
/// Where a capacity present does not parse.
fn above_lowest_capacity(
    sys: &impl Sys,
    online: &BTreeSet<usize>,
    allowed: &BTreeSet<usize>,
) -> Option<Vec<usize>> {
    let capacities = online
        .iter()
        .map(|&cpu| {
            let path = PathBuf::from(format!("/sys/devices/system/cpu/cpu{cpu}/cpu_capacity"));
            let text = sys.text(&path)?;
            let capacity = text.trim().parse::<u64>().unwrap_or_else(|_| {
                panic!("invariant violated: {}: {text:?} is no capacity", path.display())
            });
            Some((cpu, capacity))
        })
        .collect::<Option<Vec<_>>>()?;
    let lowest = capacities.iter().map(|&(_, capacity)| capacity).min()?;
    let above = capacities
        .into_iter()
        .filter(|&(_, capacity)| capacity > lowest)
        .map(|(cpu, _)| cpu)
        .collect::<Vec<_>>();
    above.iter().any(|cpu| allowed.contains(cpu)).then_some(above)
}

/// Allowed CPUs parsed from `/proc/self/status`'s `Cpus_allowed_list:` line,
/// used as a fallback if `sched_getaffinity` is refused (e.g. seccomp).
fn status_allowed_cpus(sys: &impl Sys) -> Option<BTreeSet<usize>> {
    let status = sys.text(Path::new("/proc/self/status"))?;
    let list = status
        .lines()
        .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
    let cpus: BTreeSet<usize> = parse_range_list(list).ok()?.into_iter().collect();
    (!cpus.is_empty()).then_some(cpus)
}

/// The host's processors (`crate::processors`):
/// - its nodes: sysfs's ([`sysfs_nodes`]); where sysfs
///   reports none, one node holding the CPUs the process may run on
///   ([`flat_nodes`]);
/// - the CPUs the process may run on: its affinity (`sched_getaffinity`),
///   else `/proc/self/status`'s `Cpus_allowed_list`; where the OS states none,
///   as many as its quota, numbered from 0;
/// - its quota ([`Sys::parallelism`], `seismic_threads::quota`): the
///   affinity under the cgroup's CPU quota (`cpu.max`), which a container's
///   `--cpus` sets apart from its affinity (20.48 CPUs of a 128-CPU
///   affinity).
///
/// # Panics
/// Where the OS reports processors that contradict themselves, or an
/// affinity of no CPU.
pub(crate) fn processors(sys: &impl Sys) -> Processors {
    let parallelism = sys.parallelism();
    let allowed = resolve(
        &[
            ((), &|| sys.affinity()),
            ((), &|| status_allowed_cpus(sys)),
        ],
        (),
        || (0..parallelism.get()).collect(),
    )
    .0;
    let nodes = resolve(&[((), &|| sysfs_nodes(sys, &allowed))], (), || {
        flat_nodes(&allowed)
    })
    .0;
    Processors::new(nodes, allowed, parallelism)
        .unwrap_or_else(|error| panic!("invariant violated: the processors the OS reports: {error}"))
}

/// `sched_setaffinity` of every thread of the process (`/proc/self/task`)
/// but those [`pin`] placed to `cpus`, coordinated through
/// [`seismic_threads::affinity::place_process`].
pub(crate) fn place_process(cpus: &[usize]) -> Result<(), String> {
    seismic_threads::affinity::place_process(cpus)
}

/// `sched_setaffinity` of the calling thread to `cpus`, which [`place_process`]
/// then leaves where it is, coordinated through
/// [`seismic_threads::affinity::pin`].
pub(crate) fn pin(cpus: &[usize]) -> Result<(), String> {
    seismic_threads::affinity::pin(cpus)
}

/// The PCI function's `numa_node` (`crate::processors::device_node`): that
/// node where it is one (0 or more); no preference ([`HostNode::Any`]) where
/// it is `-1` (firmware giving no proximity, a single-node host), absent
/// (WSL2's GPU, on a paravirtual bus) or refused.
///
/// # Panics
/// Where the `numa_node` present names no node.
pub(crate) fn device_node(sys: &impl Sys, location: PciLocation) -> HostNode {
    let PciLocation { domain, bus, device } = location;
    let path = format!("/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{device:02x}.0/numa_node");
    resolve(
        &[((), &|| {
            let text = sys.text(Path::new(&path))?;
            Some(
                parse_device_node(&text)
                    .unwrap_or_else(|error| panic!("invariant violated: {path}: {error}")),
            )
        })],
        (),
        || HostNode::Any,
    )
    .0
}

/// Structural DRM memory limits reported by the Linux `amdgpu` kernel driver
/// in sysfs (`mem_info_vram_total`, `mem_info_gtt_total`) for the PCI device
/// at `location`. Scans PCI functions `0..8` so multifunction APU bridges are
/// matched cleanly, and returns `None` on non-`amdgpu` drivers (Intel
/// `i915`/`xe`, NVIDIA, software) or when sysfs is unavailable.
pub(crate) fn device_drm_memory(sys: &impl Sys, location: PciLocation) -> Option<DrmMemory> {
    let PciLocation { domain, bus, device } = location;
    for function in 0..8u8 {
        let base = format!("/sys/bus/pci/devices/{domain:04x}:{bus:02x}:{device:02x}.{function}");
        let vram_path = format!("{base}/mem_info_vram_total");
        let gtt_path = format!("{base}/mem_info_gtt_total");
        let (Some(vram_text), Some(gtt_text)) = (
            sys.text(Path::new(&vram_path)),
            sys.text(Path::new(&gtt_path)),
        ) else {
            continue;
        };
        let (Ok(vram_total), Ok(gtt_total)) = (
            vram_text.trim().parse::<u64>(),
            gtt_text.trim().parse::<u64>(),
        ) else {
            continue;
        };
        if vram_total > 0 || gtt_total > 0 {
            return Some(DrmMemory { vram_total, gtt_total });
        }
    }
    None
}

/// The machine's names (`seismic_topology::SystemIdentity`): DMI's system and
/// chassis fields (`/sys/devices/virtual/dmi/id`), and a board's device-tree
/// model (`/proc/device-tree/model`) as its name where DMI names no product.
/// A field missing or refused reads as nothing.
pub(crate) fn firmware(sys: &impl Sys) -> Firmware {
    let read = |path: &str| resolve(&[((), &|| sys.bytes(Path::new(path)))], (), Vec::new).0;
    let dmi = |field: &str| read(&format!("/sys/devices/virtual/dmi/id/{field}"));
    let model = dmi("product_name");
    let name = match seismic_topology::label(&model) {
        Some(_) => Vec::new(),
        None => read("/proc/device-tree/model"),
    };
    Firmware {
        manufacturer: dmi("sys_vendor"),
        model,
        family: dmi("product_family"),
        version: dmi("product_version"),
        chassis_type: String::from_utf8_lossy(&dmi("chassis_type"))
            .trim()
            .parse()
            .ok(),
        name,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::host::Tree;
    use std::collections::BTreeSet;
    use std::num::NonZeroUsize;

    /// A machine's fixture with nothing in its tree, under a root of its own.
    fn tree(name: &str) -> Tree {
        let root = std::env::temp_dir().join(format!(
            "seismic-topology-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&root);
        Tree::new(root)
    }

    fn sysfs(name: &str, files: &[(&str, &str)]) -> Tree {
        let tree = tree(name);
        for (path, contents) in files {
            tree.file(&format!("/sys/devices/{path}"), contents);
        }
        tree
    }

    fn quota(cpus: usize) -> NonZeroUsize {
        NonZeroUsize::new(cpus).unwrap()
    }

    #[test]
    fn a_device_node_of_minus_one_is_any() {
        assert_eq!(parse_device_node("1\n"), Ok(HostNode::Node(1)));
        assert_eq!(parse_device_node("-1\n"), Ok(HostNode::Any));
        assert!(parse_device_node("x").is_err());
    }

    #[test]
    fn lists_parse_strictly() {
        assert_eq!(
            parse_range_list("0-3,8,10-11\n"),
            Ok(vec![0, 1, 2, 3, 8, 10, 11])
        );
        assert_eq!(parse_range_list(""), Ok(vec![]));
        assert!(
            parse_range_list("0-x").is_err(),
            "a bad bound is an error, never zero"
        );
        assert!(parse_range_list("3-1").is_err());
    }

    #[test]
    fn nodes_without_memory_and_second_threads_serve_no_core() {
        // Two nodes, the second without memory; two cores a node, each of
        // two threads (CPU n and n + 4).
        let mut files = vec![
            ("system/cpu/online", "0-7"),
            ("system/node/online", "0-1"),
            ("system/node/has_memory", "0"),
            ("system/node/node0/cpulist", "0-1,4-5"),
            ("system/node/node1/cpulist", "2-3,6-7"),
        ];
        let siblings = ["0,4", "1,5", "2,6", "3,7", "0,4", "1,5", "2,6", "3,7"];
        let paths = (0..8)
            .map(|cpu| format!("system/cpu/cpu{cpu}/topology/thread_siblings_list"))
            .collect::<Vec<_>>();
        files.extend(paths.iter().map(String::as_str).zip(siblings));
        let root = sysfs("numa", &files);
        let nodes = sysfs_nodes(&root, &BTreeSet::new()).unwrap();
        let core = |threads: &[usize]| Core {
            threads: threads.to_vec(),
            performance: true,
        };
        assert_eq!(
            nodes,
            vec![
                MemoryNode {
                    id: 0,
                    memory: true,
                    cores: vec![core(&[0, 4]), core(&[1, 5])]
                },
                MemoryNode {
                    id: 1,
                    memory: false,
                    cores: vec![core(&[2, 6]), core(&[3, 7])]
                },
            ]
        );
        // The process may run on CPUs 1 to 7: core [0, 4] serves on 4.
        let processors =
            Processors::new(nodes, (1..8).collect(), quota(7))
                .unwrap();
        assert_eq!(
            processors.memory_cores(),
            vec![(0, vec![vec![4], vec![1, 5]])]
        );
        assert_eq!(processors.performance_cores(), 4);
        std::fs::remove_dir_all(&root.root).unwrap();
    }

    #[test]
    fn a_hybrid_part_counts_its_performance_cores_and_a_kernel_without_nodes_has_one() {
        let mut files = vec![("system/cpu/online", "0-3"), ("cpu_core/cpus", "0-1")];
        let paths = (0..4)
            .map(|cpu| format!("system/cpu/cpu{cpu}/topology/thread_siblings_list"))
            .collect::<Vec<_>>();
        files.extend(
            paths
                .iter()
                .map(String::as_str)
                .zip(["0-1", "0-1", "2", "3"]),
        );
        let root = sysfs("hybrid", &files);
        let nodes = sysfs_nodes(&root, &BTreeSet::new()).unwrap();
        assert_eq!(
            nodes,
            vec![MemoryNode {
                id: 0,
                memory: true,
                cores: vec![
                    Core {
                        threads: vec![0, 1],
                        performance: true
                    },
                    Core {
                        threads: vec![2],
                        performance: false
                    },
                    Core {
                        threads: vec![3],
                        performance: false
                    },
                ],
            }]
        );
        let processors =
            Processors::new(nodes, (0..4).collect(), quota(4))
                .unwrap();
        assert_eq!(
            (processors.performance_cores(), processors.memory_cores()),
            (1, vec![(0, vec![vec![0, 1]])])
        );
        std::fs::remove_dir_all(&root.root).unwrap();
    }

    /// An arm64 phone (Tensor G6) states no core kinds but its clusters'
    /// capacities: two cores at 627, four at 800, one at 1024. Its two
    /// lowest-capacity cores are its efficiency cores; a process placed on
    /// those alone (an efficiency-only cpuset) runs on every core it may.
    #[test]
    fn an_arm64_part_states_its_performance_cores_by_capacity() {
        let mut files = vec![("system/cpu/online", "0-6")];
        let siblings = (0..7)
            .map(|cpu| format!("system/cpu/cpu{cpu}/topology/thread_siblings_list"))
            .collect::<Vec<_>>();
        let capacities = (0..7)
            .map(|cpu| format!("system/cpu/cpu{cpu}/cpu_capacity"))
            .collect::<Vec<_>>();
        files.extend(
            siblings
                .iter()
                .map(String::as_str)
                .zip(["0", "1", "2", "3", "4", "5", "6"]),
        );
        files.extend(
            capacities
                .iter()
                .map(String::as_str)
                .zip(["627", "627", "800", "800", "800", "800", "1024"]),
        );
        let root = sysfs("capacity", &files);
        let every: BTreeSet<usize> = (0..7).collect();
        let nodes = sysfs_nodes(&root, &every).unwrap();
        let kinds = nodes[0]
            .cores
            .iter()
            .map(|core| (core.threads.clone(), core.performance))
            .collect::<Vec<_>>();
        assert_eq!(
            kinds,
            (0..7).map(|cpu| (vec![cpu], cpu >= 2)).collect::<Vec<_>>()
        );
        let processors = Processors::new(nodes, every.clone(), quota(7)).unwrap();
        assert_eq!(processors.performance_cores(), 5);
        assert_eq!(processors.performance_cpus(), Some(vec![2, 3, 4, 5, 6]));
        let little: BTreeSet<usize> = [0, 1].into();
        let nodes = sysfs_nodes(&root, &little).unwrap();
        assert!(nodes[0].cores.iter().all(|core| core.performance));
        std::fs::remove_dir_all(&root.root).unwrap();
    }

    /// A topology sysfs reports in part is none: the process's CPUs are
    /// then flat, each its own core.
    #[test]
    fn a_partial_report_is_a_flat_topology() {
        let root = sysfs(
            "partial",
            &[
                ("system/cpu/online", "0-1"),
                ("system/cpu/cpu0/topology/thread_siblings_list", "0"),
            ],
        );
        assert_eq!(sysfs_nodes(&root, &BTreeSet::new()), None, "CPU 1's siblings are unreported");
        let processors = processors(&root);
        assert_eq!(processors.nodes(), flat_nodes(processors.allowed()));
        assert_eq!(processors.performance_cores(), processors.allowed().len());
        std::fs::remove_dir_all(&root.root).unwrap();
    }

    /// Regression for issue #536: Proxmox LXC with `lxcfs` virtualizes
    /// `/sys/devices/system/cpu/online` to `0-7` while `sched_getaffinity`
    /// returns the container's real non-contiguous host CPU IDs
    /// (`0, 8, 13, 17, 21, 22, 33, 34`). Discovery must preserve all 8 real
    /// allowed OS CPU IDs rather than dropping CPUs outside `0-7` or
    /// fabricating `0..8`.
    #[test]
    fn non_contiguous_cpuset_with_virtualized_lxcfs_online_preserves_allowed_cpus() {
        let allowed = BTreeSet::from([0, 8, 13, 17, 21, 22, 33, 34]);
        let mut sys = tree("lxcfs-non-contiguous");
        for (path, contents) in [
            ("system/cpu/online", "0-7"),
            ("system/node/online", "0-1"),
            ("system/node/has_memory", "0-1"),
            ("system/node/node0/cpulist", "0-19"),
            ("system/node/node1/cpulist", "20-39"),
        ] {
            sys.file(&format!("/sys/devices/{path}"), contents);
        }
        // Real host SMT siblings for the allowed CPUs (21 and 22 are separate
        // cores; 8's sibling 48 is outside the container's cpuset).
        for &(cpu, sibs) in &[
            (0usize, "0,40"),
            (8, "8,48"),
            (13, "13,53"),
            (17, "17,57"),
            (21, "21,61"),
            (22, "22,62"),
            (33, "33,73"),
            (34, "34,74"),
        ] {
            sys.file(
                &format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"),
                sibs,
            );
        }
        sys.affinity = Some(allowed.clone());
        sys.parallelism = quota(allowed.len());

        let procs = processors(&sys);
        assert_eq!(procs.allowed(), &allowed);
        assert_eq!(procs.performance_cores(), 8);
        assert_eq!(procs.cores().unwrap().get(), 8);
        assert_eq!(
            procs.memory_cores(),
            vec![
                (0, vec![vec![0], vec![8], vec![13], vec![17]]),
                (1, vec![vec![21], vec![22], vec![33], vec![34]]),
            ]
        );
        // Never fabricates disallowed intermediate CPUs such as 4.
        let reported: BTreeSet<usize> = procs
            .memory_cores()
            .into_iter()
            .flat_map(|(_, cores)| cores)
            .flatten()
            .collect();
        assert_eq!(reported, allowed);
        assert!(!reported.contains(&4));
        std::fs::remove_dir_all(&sys.root).unwrap();
    }

    /// When a non-contiguous cpuset has no overlap with virtualized `0-7` (or
    /// when sysfs node cpulists omit allowed CPUs), discovery falls back to
    /// `flat_nodes(&allowed)` with the exact allowed OS CPU IDs instead of
    /// returning 0 performance cores.
    #[test]
    fn non_contiguous_cpuset_disjoint_from_virtualized_sysfs_falls_back_to_allowed() {
        let allowed = BTreeSet::from([8, 13, 17, 21, 22, 33, 34, 35]);
        let mut sys = tree("lxcfs-disjoint");
        sys.file("/sys/devices/system/cpu/online", "0-7");
        sys.file("/sys/devices/system/node/online", "0");
        sys.file("/sys/devices/system/node/has_memory", "0");
        sys.file("/sys/devices/system/node/node0/cpulist", "0-7");
        for cpu in 0..8 {
            sys.file(
                &format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"),
                &cpu.to_string(),
            );
        }
        sys.affinity = Some(allowed.clone());
        sys.parallelism = quota(allowed.len());

        let procs = processors(&sys);
        assert_eq!(procs.allowed(), &allowed);
        assert_eq!(procs.nodes(), flat_nodes(&allowed));
        assert_eq!(procs.performance_cores(), 8);
        assert_eq!(procs.cores().unwrap().get(), 8);
        std::fs::remove_dir_all(&sys.root).unwrap();
    }

    /// If `sched_getaffinity` is refused (e.g. seccomp), discovery reads
    /// `/proc/self/status`'s `Cpus_allowed_list` rather than fabricating `0..N`.
    #[test]
    fn status_cpus_allowed_list_backs_up_refused_affinity() {
        let mut sys = tree("status-cpus-allowed");
        sys.affinity = None;
        sys.parallelism = quota(4);
        sys.file(
            "/proc/self/status",
            "Name:\tmagnitude\nCpus_allowed_list:\t0,8,13,17\n",
        );
        let procs = processors(&sys);
        assert_eq!(procs.allowed(), &BTreeSet::from([0, 8, 13, 17]));
        assert_eq!(procs.performance_cores(), 4);
        std::fs::remove_dir_all(&sys.root).unwrap();
    }

    /// Without sysfs's nodes, the processors are one node holding the CPUs
    /// the process may run on, each its own serving core.
    #[test]
    fn no_sysfs_nodes_is_one_node_of_the_allowed_cpus() {
        let mut sys = tree("flat");
        sys.affinity = Some(BTreeSet::from([2, 3, 5]));
        let processors = processors(&sys);
        assert_eq!(processors.nodes(), flat_nodes(&BTreeSet::from([2, 3, 5])));
        assert_eq!(processors.allowed(), &BTreeSet::from([2, 3, 5]));
    }

    /// Without an affinity, the process may run on `available_parallelism`'s
    /// count of CPUs, numbered from 0.
    #[test]
    fn no_affinity_is_available_parallelism() {
        let mut sys = tree("parallelism");
        sys.affinity = None;
        sys.parallelism = NonZeroUsize::new(6).unwrap();
        let processors = processors(&sys);
        assert_eq!(processors.allowed(), &(0..6).collect::<BTreeSet<_>>());
        assert_eq!(processors.cores().unwrap().get(), 6);
    }

    /// A cgroup's CPU quota below the affinity caps the pool: rtx3090-b's
    /// container runs on an affinity of 128 CPUs under `cpu.max` 2048000
    /// 100000 (20.48 CPUs), which `available_parallelism` reads as 20.
    #[test]
    fn a_cpu_quota_below_the_affinity_caps_the_pool() {
        let mut sys = tree("quota");
        sys.affinity = Some((0..128).collect());
        sys.parallelism = NonZeroUsize::new(20).unwrap();
        let processors = processors(&sys);
        assert_eq!(processors.performance_cores(), 128);
        assert_eq!(processors.cores().unwrap().get(), 20);
    }

    /// A PCI `numa_node` of 0 or more is that node; `-1`, absent or refused
    /// is no preference.
    #[test]
    fn a_numa_node_of_minus_one_absent_or_refused_is_no_preference() {
        let mut sys = tree("numa-node");
        let at = |bus| PciLocation {
            domain: 0,
            bus,
            device: 0,
        };
        sys.file("/sys/bus/pci/devices/0000:41:00.0/numa_node", "1\n");
        sys.file("/sys/bus/pci/devices/0000:42:00.0/numa_node", "-1\n");
        sys.file("/sys/bus/pci/devices/0000:43:00.0/numa_node", "0\n");
        sys.refused
            .push(PathBuf::from("/sys/bus/pci/devices/0000:43:00.0"));
        assert_eq!(device_node(&sys, at(0x41)), HostNode::Node(1));
        assert_eq!(device_node(&sys, at(0x42)), HostNode::Any);
        assert_eq!(device_node(&sys, at(0x43)), HostNode::Any, "refused");
        assert_eq!(device_node(&sys, at(0x44)), HostNode::Any, "absent");
        std::fs::remove_dir_all(&sys.root).unwrap();
    }

    #[test]
    fn firmware_reads_dmi_and_falls_back_to_device_tree() {
        let sys = tree("firmware");
        sys.file("/sys/devices/virtual/dmi/id/sys_vendor", "Lenovo\n");
        sys.file("/sys/devices/virtual/dmi/id/product_name", "21HD\n");
        sys.file("/sys/devices/virtual/dmi/id/chassis_type", "10\n");
        let fw = firmware(&sys);
        assert_eq!(fw.manufacturer, b"Lenovo\n");
        assert_eq!(fw.model, b"21HD\n");
        assert_eq!(fw.chassis_type, Some(10));
        assert!(fw.name.is_empty());
        std::fs::remove_dir_all(&sys.root).unwrap();
    }

    #[test]
    fn device_drm_memory_reads_amdgpu_vram_and_gtt_across_pci_functions() {
        let sys = tree("drm-memory");
        let at = |bus| PciLocation {
            domain: 0,
            bus,
            device: 0,
        };
        // Standard amdgpu APU on function 0 (512 MiB BIOS carve-out + 15.75 GiB GTT).
        sys.file("/sys/bus/pci/devices/0000:c6:00.0/mem_info_vram_total", "536870912\n");
        sys.file("/sys/bus/pci/devices/0000:c6:00.0/mem_info_gtt_total", "16911433728\n");
        assert_eq!(
            device_drm_memory(&sys, at(0xc6)),
            Some(DrmMemory {
                vram_total: 536_870_912,
                gtt_total: 16_911_433_728,
            })
        );

        // Multifunction device where GPU sits on function 1.
        sys.file("/sys/bus/pci/devices/0000:c7:00.1/mem_info_vram_total", "68719476736\n");
        sys.file("/sys/bus/pci/devices/0000:c7:00.1/mem_info_gtt_total", "34359738368\n");
        assert_eq!(
            device_drm_memory(&sys, at(0xc7)),
            Some(DrmMemory {
                vram_total: 68_719_476_736,
                gtt_total: 34_359_738_368,
            })
        );

        // Non-amdgpu (missing files) and malformed files return None cleanly.
        sys.file("/sys/bus/pci/devices/0000:c8:00.0/mem_info_vram_total", "not-a-number\n");
        sys.file("/sys/bus/pci/devices/0000:c8:00.0/mem_info_gtt_total", "1024\n");
        assert_eq!(device_drm_memory(&sys, at(0xc8)), None);
        assert_eq!(device_drm_memory(&sys, at(0xc9)), None);
        std::fs::remove_dir_all(&sys.root).unwrap();
    }
}
