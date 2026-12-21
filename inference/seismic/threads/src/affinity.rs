//! Process-wide CPU affinity coordination on the Linux kernel (Linux and
//! Android) shared by `seismic-discovery`
//! (`place_process`, `pin`) and `seismic-cpu` (`Workers` physical-core pinning).
//!
//! A single [`PLACEMENT`] lock serializes process-wide placement updates
//! (`place_process`), persistent thread pins (`pin`), and closure-bound scoped
//! thread pins (`with_scoped_pin`) so:
//! - `place_process` never overwrites a thread pinned by `pin` or
//!   `with_scoped_pin`;
//! - scoped pins cannot be sent across threads or dropped out of LIFO order;
//! - leaving a scoped pin preserves any persistent `pin()` acquired during the
//!   scope and adopts any concurrent `place_process` update instead of
//!   restoring a stale pre-scope mask.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;

struct PlacementState {
    persistent: BTreeSet<libc::pid_t>,
    scoped: BTreeMap<libc::pid_t, usize>,
    generation: u64,
    last_process_set: Option<libc::cpu_set_t>,
}

static PLACEMENT: Mutex<PlacementState> = Mutex::new(PlacementState {
    persistent: BTreeSet::new(),
    scoped: BTreeMap::new(),
    generation: 0,
    last_process_set: None,
});

struct Pinned(libc::pid_t);

impl Drop for Pinned {
    fn drop(&mut self) {
        PLACEMENT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .persistent
            .remove(&self.0);
    }
}

thread_local! {
    static PIN: std::cell::OnceCell<Pinned> = const { std::cell::OnceCell::new() };
}

fn cpu_set(cpus: &[usize]) -> Result<libc::cpu_set_t, String> {
    if let Some(cpu) = cpus.iter().find(|&&cpu| cpu >= libc::CPU_SETSIZE as usize) {
        return Err(format!("CPU {cpu} is beyond a CPU set"));
    }
    // SAFETY: a zeroed set holding `cpus`.
    Ok(unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        cpus.iter().for_each(|&cpu| libc::CPU_SET(cpu, &mut set));
        set
    })
}

fn place_thread(tid: libc::pid_t, set: &libc::cpu_set_t, cpus: &[usize]) -> Result<(), String> {
    // SAFETY: a CPU set, applied to thread `tid` of this process.
    if unsafe { libc::sched_setaffinity(tid, std::mem::size_of::<libc::cpu_set_t>(), set) } != 0 {
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::ESRCH) {
            return Err(format!(
                "sched_setaffinity of thread {tid} to CPUs {cpus:?}: {error}"
            ));
        }
    }
    Ok(())
}

/// Private LIFO guard held exclusively on the stack of [`with_scoped_pin`].
struct ScopedPinGuard {
    tid: libc::pid_t,
    saved: libc::cpu_set_t,
    generation: u64,
}

impl Drop for ScopedPinGuard {
    fn drop(&mut self) {
        let mut state = PLACEMENT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let remaining_scopes = match state.scoped.get_mut(&self.tid) {
            Some(depth) if *depth > 1 => {
                *depth -= 1;
                *depth
            }
            Some(_) => {
                state.scoped.remove(&self.tid);
                0
            }
            None => 0,
        };
        // A persistent `pin()` owns the thread's affinity from that point on.
        if state.persistent.contains(&self.tid) {
            return;
        }
        let target = if remaining_scopes == 0 && state.generation != self.generation {
            state.last_process_set.unwrap_or(self.saved)
        } else {
            self.saved
        };
        // SAFETY: restores the calling thread's own CPU affinity mask.
        unsafe {
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &target);
        }
    }
}

/// `sched_setaffinity` of every thread of the process (`/proc/self/task`)
/// except those currently pinned via [`pin`] or [`with_scoped_pin`].
pub fn place_process(cpus: &[usize]) -> Result<(), String> {
    let set = cpu_set(cpus)?;
    let mut state = PLACEMENT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let mut placed: BTreeSet<libc::pid_t> = state
        .persistent
        .iter()
        .chain(state.scoped.keys())
        .copied()
        .collect();
    loop {
        let tasks = std::fs::read_dir("/proc/self/task")
            .map_err(|error| format!("/proc/self/task: {error}"))?;
        let mut new = false;
        for task in tasks {
            let name = task
                .map_err(|error| format!("/proc/self/task: {error}"))?
                .file_name();
            let tid = name
                .to_str()
                .and_then(|name| name.parse::<libc::pid_t>().ok())
                .ok_or_else(|| format!("/proc/self/task/{name:?} is no thread"))?;
            if placed.insert(tid) {
                new = true;
                place_thread(tid, &set, cpus)?;
            }
        }
        if !new {
            state.generation = state.generation.wrapping_add(1);
            state.last_process_set = Some(set);
            return Ok(());
        }
    }
}

/// Applies `set` to the calling thread and registers its persistent pin under
/// an already-held [`PLACEMENT`] guard.
fn apply_persistent_pin(
    state: &mut PlacementState,
    set: &libc::cpu_set_t,
) -> Result<libc::pid_t, std::io::Error> {
    // SAFETY: a CPU set, applied to the calling thread.
    if unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), set) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    // SAFETY: the calling thread's id.
    let tid = unsafe { libc::syscall(libc::SYS_gettid) } as libc::pid_t;
    state.persistent.insert(tid);
    Ok(tid)
}

fn register_pin_tls(tid: libc::pid_t) {
    PIN.with(|pin| {
        pin.get_or_init(|| Pinned(tid));
    });
}

/// Persistently pins the calling thread to `cpus` and registers it so
/// [`place_process`] leaves it untouched.
pub fn pin(cpus: &[usize]) -> Result<(), String> {
    let set = cpu_set(cpus)?;
    let tid = {
        let mut state = PLACEMENT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        apply_persistent_pin(&mut state, &set)
            .map_err(|error| format!("sched_setaffinity to CPUs {cpus:?}: {error}"))?
    };
    register_pin_tls(tid);
    Ok(())
}

/// Persistently pins the calling thread to `cpus` ONLY if every CPU in `cpus`
/// is still permitted by the calling thread's current affinity mask (checked
/// atomically under [`PLACEMENT`]). If a concurrent [`place_process`] narrowed
/// the thread's mask before startup, this leaves the mask untouched and does
/// not register a stale persistent pin, returning `false`.
pub fn pin_if_permitted(cpus: &[usize]) -> bool {
    if cpus.is_empty() {
        return false;
    }
    let Ok(set) = cpu_set(cpus) else {
        return false;
    };
    let tid = {
        let mut state = PLACEMENT
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let mut current: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        if unsafe {
            libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut current)
        } != 0
        {
            return false;
        }
        if !cpus.iter().all(|&cpu| unsafe { libc::CPU_ISSET(cpu, &current) }) {
            return false;
        }
        match apply_persistent_pin(&mut state, &set) {
            Ok(tid) => tid,
            Err(_) => return false,
        }
    };
    register_pin_tls(tid);
    true
}

fn enter_scoped_pin(cpus: &[usize]) -> Option<ScopedPinGuard> {
    if cpus.is_empty() {
        return None;
    }
    let set = cpu_set(cpus).ok()?;
    let mut state = PLACEMENT
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    // SAFETY: the calling thread's id.
    let tid = unsafe { libc::syscall(libc::SYS_gettid) } as libc::pid_t;
    if state.persistent.contains(&tid) {
        return None;
    }
    let mut saved: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut saved) }
        != 0
    {
        return None;
    }
    if !cpus.iter().all(|&cpu| unsafe { libc::CPU_ISSET(cpu, &saved) }) {
        return None;
    }
    if unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set) } != 0 {
        return None;
    }
    *state.scoped.entry(tid).or_insert(0) += 1;
    Some(ScopedPinGuard {
        tid,
        saved,
        generation: state.generation,
    })
}

/// Runs `f` with the calling thread temporarily pinned to `cpus` when every
/// CPU in `cpus` is permitted by the thread's current affinity mask and the
/// thread is not persistently pinned. Restores the prior affinity on return
/// (or unwind) in strict LIFO order, adopting any concurrent [`place_process`]
/// update instead of restoring a stale mask.
pub fn with_scoped_pin<R>(cpus: &[usize], f: impl FnOnce() -> R) -> R {
    let _guard = enter_scoped_pin(cpus);
    f()
}

/// The logical CPU IDs currently permitted for the calling thread by
/// `sched_getaffinity(0, ...)`.
pub fn allowed_cpus() -> Result<BTreeSet<usize>, std::io::Error> {
    // SAFETY: a zeroed set the kernel fills for the calling thread.
    unsafe {
        let mut set: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut set) != 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok((0..libc::CPU_SETSIZE as usize)
            .filter(|&cpu| libc::CPU_ISSET(cpu, &set))
            .collect())
    }
}

/// The calling thread's allowed CPUs ([`allowed_cpus`]) grouped into
/// physical cores ([`cores_and_siblings`], by the kernel's
/// `thread_siblings_list`). Returns `None` if `sched_getaffinity` fails.
fn allowed_cores_and_siblings() -> Option<Vec<(usize, Vec<usize>)>> {
    let allowed = allowed_cpus().ok()?;
    Some(cores_and_siblings(allowed, |cpu| {
        std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")).ok()
    }))
}

/// `allowed` grouped into physical cores in ascending CPU order, each entry
/// `(primary_cpu, allowed_smt_siblings)`: CPUs whose hardware thread
/// siblings (`siblings(cpu)`, the kernel's `thread_siblings_list`) begin at
/// the same CPU are one core's. `core_id` is no key: on arm64 it restarts
/// in every cluster, so it would fuse cores of different clusters into one
/// with SMT siblings it does not have. A CPU whose list is unread or does
/// not parse is a core of its own.
fn cores_and_siblings(allowed: BTreeSet<usize>, siblings: impl Fn(usize) -> Option<String>) -> Vec<(usize, Vec<usize>)> {
    let mut keys: Vec<usize> = Vec::new();
    let mut cores: Vec<(usize, Vec<usize>)> = Vec::new();
    for cpu in allowed {
        let key = siblings(cpu).and_then(|list| lowest_cpu(list.trim())).unwrap_or(cpu);
        if let Some(pos) = keys.iter().position(|&k| k == key) {
            cores[pos].1.push(cpu);
        } else {
            keys.push(key);
            cores.push((cpu, Vec::new()));
        }
    }
    cores
}

/// The lowest CPU of a kernel CPU list (`0-3,8,10-11`), none where a part
/// does not parse.
fn lowest_cpu(list: &str) -> Option<usize> {
    list.split(',')
        .map(|part| part.split('-').next().and_then(|first| first.trim().parse::<usize>().ok()))
        .collect::<Option<Vec<_>>>()?
        .into_iter()
        .min()
}

/// Returns `count` distinct physical-core CPUs from the calling thread's
/// current affinity mask when SMT siblings are present and at least `count`
/// distinct physical cores are available.
pub fn distinct_physical_cpus(count: usize) -> Option<Vec<usize>> {
    if count <= 1 {
        return None;
    }
    let cores = allowed_cores_and_siblings()?;
    let has_smt = cores.iter().any(|(_, siblings)| !siblings.is_empty());
    if has_smt && cores.len() >= count {
        Some(cores.into_iter().take(count).map(|(primary, _)| primary).collect())
    } else {
        None
    }
}

/// Returns `physical` distinct physical-core CPUs followed by only the allowed
/// SMT sibling CPUs belonging to those exact `physical` cores (total
/// `<= max_total`) when any of those cores has an allowed SMT sibling.
pub fn physical_then_smt_cpus(physical: usize, max_total: usize) -> Option<Vec<usize>> {
    if physical <= 1 || max_total <= physical {
        return None;
    }
    let cores = allowed_cores_and_siblings()?;
    if cores.len() < physical {
        return None;
    }
    let selected = &cores[..physical];
    let mut cpus: Vec<usize> = selected.iter().map(|(primary, _)| *primary).collect();
    for (_, siblings) in selected {
        for &sib in siblings {
            if cpus.len() >= max_total {
                break;
            }
            cpus.push(sib);
        }
    }
    (cpus.len() > physical).then_some(cpus)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An arm64 phone (Tensor G6: two clusters' `core_id` both restart at
    /// 0, no `die_id`) has seven cores and no SMT: each CPU lists itself as
    /// its only sibling. An x86 part with SMT lists both threads of a core.
    #[test]
    fn cores_group_by_thread_siblings_not_by_core_id() {
        let every: BTreeSet<usize> = (0..7).collect();
        let phone = cores_and_siblings(every.clone(), |cpu| Some(format!("{cpu}\n")));
        assert_eq!(phone, (0..7).map(|cpu| (cpu, Vec::new())).collect::<Vec<_>>());
        let smt = cores_and_siblings((0..8).collect(), |cpu| Some(format!("{},{}\n", cpu % 4, cpu % 4 + 4)));
        assert_eq!(smt, (0..4).map(|cpu| (cpu, vec![cpu + 4])).collect::<Vec<_>>());
        let ranges = cores_and_siblings((0..4).collect(), |cpu| Some(if cpu < 2 { "0-1".into() } else { "2-3".into() }));
        assert_eq!(ranges, vec![(0, vec![1]), (2, vec![3])]);
        let unread = cores_and_siblings(every, |cpu| (cpu != 3).then(|| "garbage".into()));
        assert_eq!(unread, (0..7).map(|cpu| (cpu, Vec::new())).collect::<Vec<_>>());
    }

    #[test]
    fn physical_then_smt_selects_only_allowed_siblings_of_chosen_cores() {
        let Some(cores) = allowed_cores_and_siblings() else {
            return;
        };
        if cores.len() < 2 || !cores.iter().any(|(_, s)| !s.is_empty()) {
            return;
        }
        let chosen = (cores.len() / 2).max(2);
        let Some(cpus) = physical_then_smt_cpus(chosen, chosen * 2) else {
            return;
        };
        let expected_primaries: Vec<usize> = cores[..chosen].iter().map(|(p, _)| *p).collect();
        assert_eq!(&cpus[..chosen], &expected_primaries[..]);
        let allowed_sibs: BTreeSet<usize> = cores[..chosen]
            .iter()
            .flat_map(|(_, s)| s.iter().copied())
            .collect();
        for &sib in &cpus[chosen..] {
            assert!(
                allowed_sibs.contains(&sib),
                "sibling CPU {sib} does not belong to the chosen {chosen} physical cores"
            );
        }
    }

    #[test]
    fn allowed_cpus_and_pin_respect_non_contiguous_affinity_mask() {
        const CHILD: &str = "SEISMIC_AFFINITY_NON_CONTIGUOUS_CHILD";
        const NAME: &str = "affinity::tests::allowed_cpus_and_pin_respect_non_contiguous_affinity_mask";
        if std::env::var_os(CHILD).is_some() {
            let all: Vec<usize> = allowed_cpus().expect("sched_getaffinity").into_iter().collect();
            if all.len() < 3 {
                return;
            }
            // Pick a non-contiguous subset (skipping at least one intermediate CPU).
            let subset = vec![all[0], all[all.len() - 1]];
            let excluded = all[1];
            assert!(!subset.contains(&excluded));
            place_process(&subset).expect("narrow process to non-contiguous subset");
            let observed = allowed_cpus().expect("allowed_cpus after narrowing");
            assert_eq!(observed, subset.iter().copied().collect());
            // Pinning to an allowed non-contiguous CPU succeeds; pinning to an
            // excluded intermediate CPU is refused by `pin_if_permitted`.
            assert!(!pin_if_permitted(&[excluded]));
            assert!(pin_if_permitted(&[subset[1]]));
            return;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", NAME, "--nocapture", "--test-threads", "1"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
    }
}
