//! The inventory: the current topology revision of the machine, refreshed
//! on request, and its status samples.

use crate::gather::{self, DiscoveryError, Gathered, Natives};
use crate::status::{self, Sample};
use seismic_native_target::ArtifactStore;
use seismic_topology::{DeviceTopology, ExecutorId, Identity, MemoryLimits, Revision};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard};

/// The machine as discovery last found it: the current topology revision,
/// and the native handles its status samples read. Shared by everything in
/// the process that reads the machine.
pub struct Inventory {
    /// The paths the inventory serves, whose volumes each revision holds.
    paths: Vec<PathBuf>,
    /// The program store discovery's probe answers are kept in.
    store: Arc<dyn ArtifactStore>,
    state: Mutex<Arc<State>>,
    /// Configured RAM/VRAM limits overlaid onto status samples without mutating
    /// physical [`DeviceTopology`] capacities or [`Revision`].
    memory_limits: Arc<MemoryLimits>,
}

struct State {
    topology: Arc<DeviceTopology>,
    natives: Natives,
}

impl Inventory {
    /// The machine as its backends and OS report it, with the volumes of
    /// `paths` (the model store, the kernel cache): what the backend crates
    /// report of each device, the OS's memory, CPU, adapter and filesystem
    /// interfaces, and nothing timed. What a backend probes to report a
    /// device (Metal's capability probes) is read from and kept in `store`,
    /// the process's program store.
    pub fn discover(paths: &[PathBuf], store: Arc<dyn ArtifactStore>) -> Result<Self, DiscoveryError> {
        Self::discover_with_limits(paths, store, MemoryLimits::default())
    }

    /// [`Self::discover`] with configured [`MemoryLimits`] overlaid onto all
    /// samples without altering physical [`DeviceTopology`] capacities.
    pub fn discover_with_limits(
        paths: &[PathBuf],
        store: Arc<dyn ArtifactStore>,
        limits: MemoryLimits,
    ) -> Result<Self, DiscoveryError> {
        seismic_lang::registry::test_device_reached("discovers devices");
        let gathered = gather::gather(paths, &*store)?;
        Ok(Self::from_gathered_with_limits(paths.to_vec(), store, gathered, limits))
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn from_gathered(
        paths: Vec<PathBuf>,
        store: Arc<dyn ArtifactStore>,
        gathered: Gathered,
    ) -> Self {
        Self::from_gathered_with_limits(paths, store, gathered, MemoryLimits::default())
    }

    pub(crate) fn from_gathered_with_limits(
        paths: Vec<PathBuf>,
        store: Arc<dyn ArtifactStore>,
        gathered: Gathered,
        limits: MemoryLimits,
    ) -> Self {
        Self {
            paths,
            store,
            state: Mutex::new(Arc::new(State {
                topology: Arc::new(seismic_topology::build(Revision::next(), &gathered.reports)),
                natives: gathered.natives,
            })),
            memory_limits: Arc::new(limits.normalized()),
        }
    }

    /// Return a new [`Inventory`] sharing the exact same physical
    /// [`DeviceTopology`], [`Revision`], and native handles, with `limits`
    /// overlaid. Preserving [`Revision`] guarantees zero kernel re-measurement
    /// when limits change and clean rollback if a runtime swap fails.
    pub fn with_limits(&self, limits: MemoryLimits) -> Self {
        let snapshot = self.state().clone();
        Self {
            paths: self.paths.clone(),
            store: Arc::clone(&self.store),
            state: Mutex::new(snapshot),
            memory_limits: Arc::new(limits.normalized()),
        }
    }

    /// Configured memory limits active on this inventory.
    pub fn memory_limits(&self) -> &Arc<MemoryLimits> {
        &self.memory_limits
    }

    fn state(&self) -> MutexGuard<'_, Arc<State>> {
        self.state.lock().expect("inventory lock poisoned")
    }

    /// The current revision.
    pub fn topology(&self) -> Arc<DeviceTopology> {
        self.state().topology.clone()
    }

    /// Discover again. A machine that reads the same keeps its revision and
    /// identifiers; one that reads differently is a new revision, whose
    /// identifiers are all its own.
    pub fn refresh(&self) -> Result<Arc<DeviceTopology>, DiscoveryError> {
        let gathered = gather::refresh(&self.paths, &*self.store)?;
        Ok(self.advance(gathered))
    }

    pub(crate) fn advance(&self, gathered: Gathered) -> Arc<DeviceTopology> {
        let mut state = self.state();
        let unchanged = seismic_topology::build(state.topology.revision(), &gathered.reports);
        let topology = if unchanged != *state.topology {
            Arc::new(seismic_topology::build(Revision::next(), &gathered.reports))
        } else {
            state.topology.clone()
        };
        *state = Arc::new(State {
            topology: topology.clone(),
            natives: gathered.natives,
        });
        topology
    }

    /// One reading of host RAM ([`crate::HostSample`]), of `topology`'s
    /// volumes and of the grants of `executors`, taken now.
    pub fn sample(&self, topology: &DeviceTopology, executors: &[ExecutorId]) -> Sample {
        let snapshot = self.state().clone();
        status::sample(topology, executors, &snapshot.natives, &self.memory_limits)
    }

    /// The persistent identity of an executor of the current revision, what
    /// measurements of work on it are keyed by; none for an executor of
    /// another revision.
    pub fn executor_identity(&self, executor: ExecutorId) -> Option<Identity> {
        self.topology().executor_identity(executor)
    }
}
