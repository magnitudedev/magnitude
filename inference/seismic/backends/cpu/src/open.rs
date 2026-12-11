//! CPU backend composition over one exact production worker pool.

use crate::executor::{Device, Executor};
use crate::workers::{SharedWorkers, Workers};
use seismic_memory::entry::Store;
use seismic_native_target::errors::TargetError;
use std::sync::{Arc, Mutex, Weak};

pub struct OpenedCpu {
    pub service: Device,
    pub executor: Executor,
}

/// The host pool while any opened CPU device holds it. The pool has one
/// participant per performance core, so every CPU device of the process
/// shares it: two pools would place two participants on each core.
static HOST: Mutex<Weak<SharedWorkers>> = Mutex::new(Weak::new());

/// The host CPU over its pool of one participant per core of `cores`, the
/// performance cores the process may keep busy
/// (`seismic_discovery::Processors::cores`): the pool any open CPU device of the
/// process holds already. What the device holds that no allocation names
/// (the pool scratch its launches grow) is charged to `store`'s own entry.
pub fn open_host(
    cores: std::num::NonZeroUsize,
    store: Arc<dyn Store>,
) -> Result<OpenedCpu, TargetError> {
    let workers = {
        let mut host = HOST
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match host.upgrade() {
            Some(workers) => workers,
            None => {
                let workers = Arc::new(SharedWorkers::new(
                    Workers::new_host(cores.get())
                        .map_err(|error| TargetError::DeviceUnavailable(error.to_string()))?,
                ));
                *host = Arc::downgrade(&workers);
                workers
            }
        }
    };
    Ok(OpenedCpu {
        service: Device,
        executor: Executor::from_workers(workers, store.own()),
    })
}
