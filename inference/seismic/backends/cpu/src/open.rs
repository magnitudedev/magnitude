//! CPU backend composition over one exact production worker pool.

use crate::executor::{Device, Executor};
use crate::workers::{SharedWorkers, Workers};
use crate::profile::Host;
use seismic_memory::entry::Store;
use seismic_native_target::errors::TargetError;
use std::sync::{Arc, Mutex, Weak};

pub struct OpenedCpu {
    pub service: Device,
    pub executor: Executor,
}

pub(crate) struct HostPool {
    pub(crate) host: Host,
    pub(crate) instructions: crate::Instructions,
    pub(crate) siblings: Arc<[u32]>,
    pub(crate) workers: SharedWorkers,
}

/// The host pool while any opened CPU device holds it. The pool has one
/// participant per performance core, so every CPU device of the process
/// shares it: two pools would place two participants on each core.
static HOST: Mutex<Weak<HostPool>> = Mutex::new(Weak::new());

/// A tool can open a deliberately narrower pool before discovery. Publish
/// that exact pool as long as the process still permits its width.
pub(crate) fn capabilities(processors: &seismic_topology::Processors) -> Result<Host, String> {
    let cores = processors.cores()?;
    let current = HOST.lock().unwrap_or_else(std::sync::PoisonError::into_inner).upgrade();
    match current {
        Some(pool) if pool.host.workers() > cores.get() => Err(format!(
            "active CPU pool has {} workers, process permits {cores}", pool.host.workers()
        )),
        Some(pool) if pool.host.workers() + pool.siblings.len() > processors.quota().get() =>
            Err("active CPU pool exceeds the current thread quota".into()),
        Some(pool) => Ok(pool.host),
        None => Host::detect(cores),
    }
}

/// A borrowed worker executes its complete grid on the submitting
/// thread. Measure that exact placement without joining the process
/// pool, spawning a thread, or changing the inventory of host cores.
pub fn open_caller(store: Arc<dyn Store>) -> Result<OpenedCpu, TargetError> {
    let host = Host::detect(std::num::NonZeroUsize::MIN).map_err(TargetError::DeviceUnavailable)?;
    let workers = Workers::new(1).map_err(|error| TargetError::DeviceUnavailable(error.to_string()))?;
    let pool = Arc::new(HostPool {
        host,
        instructions: crate::Instructions::host(),
        siblings: workers.sibling_owners.clone(),
        workers: SharedWorkers::new(workers),
    });
    Ok(OpenedCpu { service: Device, executor: Executor::from_pool(pool, store.own()) })
}

#[test]
fn caller_placement_has_no_sibling_workers() {
    use seismic_memory::entry::Tally;
    let store = Arc::new(Tally::unbounded(seismic_topology::StoreIdentity::HostRam));
    let caller = open_caller(store).unwrap();
    assert_eq!(caller.executor.workers(), 1);
    assert_eq!(caller.executor.smt_workers(), 1);
    assert!(caller.executor.sibling_owners().is_empty());
}

/// The host CPU over its pool of one participant per core of `cores`, the
/// performance cores the process may keep busy
/// (`seismic_discovery::Processors::cores`): the pool any open CPU device of the
/// process holds already. What the device holds that no allocation names
/// (the pool scratch its launches grow) is charged to `store`'s own entry.
pub fn open_host(
    cores: std::num::NonZeroUsize,
    store: Arc<dyn Store>,
) -> Result<OpenedCpu, TargetError> {
    open_pool(cores, seismic_threads::quota(), store)
}

fn open_pool(
    cores: std::num::NonZeroUsize,
    quota: std::num::NonZeroUsize,
    store: Arc<dyn Store>,
) -> Result<OpenedCpu, TargetError> {
    let limit = Host::worker_limit(quota);
    if Host::worker_limit(cores) > limit {
        return Err(TargetError::DeviceUnavailable(format!(
            "opening requires {cores} CPU workers, process permits {quota}"
        )));
    }
    let pool = {
        let mut slot = HOST.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        match slot.upgrade() {
            Some(pool) => {
                if pool.host.workers() + pool.siblings.len() > limit {
                    return Err(TargetError::DeviceUnavailable(
                        "active CPU pool exceeds the current thread quota".into()
                    ));
                }
                if pool.host.workers() != Host::worker_limit(cores) {
                    return Err(TargetError::DeviceUnavailable(format!(
                        "active CPU pool has {} workers, opening requires {cores}", pool.host.workers()
                    )));
                }
                pool
            }
            None => {
                let host = Host::detect(cores).map_err(TargetError::DeviceUnavailable)?;
                let instructions = crate::Instructions::host();
                let workers = Workers::new_host(host.workers(), limit)
                    .map_err(|error| TargetError::DeviceUnavailable(error.to_string()))?;
                let pool = Arc::new(HostPool {
                    host,
                    instructions,
                    siblings: workers.sibling_owners.clone(),
                    workers: SharedWorkers::new(workers),
                });
                *slot = Arc::downgrade(&pool);
                pool
            }
        }
    };
    Ok(OpenedCpu {
        service: Device,
        executor: Executor::from_pool(pool, store.own()),
    })
}

/// A deliberately narrower pre-open pool is reflected by discovery.
/// Require the same permissions when that report is used to open.
pub fn open_reported(
    processors: &seismic_topology::Processors,
    properties: Option<seismic_lang::device::DeviceProperties>,
    store: Arc<dyn Store>,
) -> Result<OpenedCpu, TargetError> {
    use seismic_lang::device::DeviceProperties;
    let permitted = processors.cores().map_err(TargetError::DeviceUnavailable)?;
    let cores = match properties {
        Some(DeviceProperties::Cpu(cpu)) => {
            let count = std::num::NonZeroUsize::new(cpu.units.get() as usize)
                .expect("CPU units are positive");
            if count > permitted {
                return Err(TargetError::DeviceUnavailable(format!(
                    "CPU report requires {count} workers, process permits {permitted}"
                )));
            }
            count
        }
        None => permitted,
        Some(_) => unreachable!("the CPU reports CPU properties"),
    };
    let opened = open_pool(cores, processors.quota(), store)?;
    if properties.is_some_and(|reported| reported != DeviceProperties::Cpu(*opened.executor.properties())) {
        return Err(TargetError::DeviceUnavailable("CPU permissions changed since discovery".into()));
    }
    Ok(opened)
}

#[cfg(test)]
#[test]
fn cpu_open_report_and_tuning_share_the_actual_worker_pool() {
    use seismic_memory::entry::Tally;
    use seismic_topology::{CacheSize, Processors, StoreIdentity};
    use std::num::NonZeroUsize;

    let one = NonZeroUsize::MIN;
    let two = NonZeroUsize::new(2).unwrap();
    let store = || Arc::new(Tally::unbounded(StoreIdentity::HostRam));
    let processors = Processors::flat([3, 17].into_iter().collect(), two);
    let report = || crate::topology::report("fixture".into(), CacheSize::UNREPORTED, &processors);
    assert!(open_pool(two, one, store()).is_err());
    let wider = report();
    if wider.properties.is_none() {
        assert!(open_pool(one, one, store()).is_err());
        return;
    }
    // A noncontiguous mask can lose one CPU before the first pool
    // opens. No already-open pool is needed to reject stale properties.
    let narrowed = Processors::flat([17].into_iter().collect(), one);
    assert!(open_reported(&narrowed, wider.properties, store()).is_err());
    let first = open_pool(one, one, store()).unwrap();
    let active = report();
    assert_ne!(active.properties, wider.properties);
    assert_eq!(active.identity, wider.identity);
    assert!(open_reported(&processors, wider.properties, store()).is_err());
    let second = open_reported(&processors, active.properties, store()).unwrap();
    assert_eq!(second.executor.workers(), 1);
    assert!(Arc::ptr_eq(&first.executor.pool, &second.executor.pool));
    assert_eq!(first.executor.tuning_identity(), second.executor.tuning_identity());
    drop((first, second));
    assert_eq!(report().properties, wider.properties);
}
