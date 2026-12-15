use super::{OpenError, ResolveError};
use crate::api::device::DeviceInner;
use crate::artifacts::{DeviceOptions, ProgramStore};
use crate::execution::qualification::QualificationLog;
use crate::memory::{DeviceStores, Store, Tally};
use seismic_discovery::{DiscoveryError, Inventory, RuntimeStatus, Status};
use seismic_topology::{
    Availability, BackendName, DeviceMemory, DeviceTopology, DiagnosticSource, ExecutorId,
    ExecutorSelector, MemoryLimits, Reported, ReportedBy,
};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, Weak};

/// The executors this process has open, shared by every [`Devices`], held
/// across an open so that an executor opens once. An open that panics has
/// changed nothing (an executor is entered only once it opened, and the
/// entries of dropped ones are only ever removed), so the panic is that
/// open's alone: the lock does not pass it on to every later open of the
/// process as poison.
fn opened() -> MutexGuard<'static, HashMap<ExecutorId, Weak<DeviceInner>>> {
    static OPENED: OnceLock<Mutex<HashMap<ExecutorId, Weak<DeviceInner>>>> = OnceLock::new();
    OPENED
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A session has its own discovery answers, measured services, compiled
/// programs and execution log. Neither the inventory nor a device selector
/// carries this capability into another catalog.
pub(crate) struct Qualification {
    log: Arc<QualificationLog>,
    store: Arc<ProgramStore>,
    opened: OnceLock<()>,
}

impl Qualification {
    #[cfg(any(test, feature = "machine-line", feature = "fixtures"))]
    fn new(log: QualificationLog) -> Self {
        Self {
            opened: OnceLock::new(),
            log: Arc::new(log),
            store: Arc::new(ProgramStore::new(Arc::new(crate::artifacts::MemoryStore::default()))),
        }
    }

    pub(crate) fn store(&self) -> Arc<ProgramStore> {
        self.store.clone()
    }

    pub(crate) fn log(&self) -> Arc<QualificationLog> {
        self.log.clone()
    }
}

fn same_objective(a: Option<&Arc<QualificationLog>>, b: Option<&Arc<QualificationLog>>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(a), Some(b)) => Arc::ptr_eq(a, b),
        _ => false,
    }
}

/// Runtime resources over an inventory. Machine discovery and sampling
/// belong to the inventory.
pub struct Devices {
    qualification: Option<Qualification>,
    inventory: Arc<Inventory>,
}

impl Devices {
    /// Devices over `inventory`, which discovers and samples the machine.
    pub fn new(inventory: Arc<Inventory>) -> Self {
        Self { inventory, qualification: None }
    }

    /// Devices over a newly discovered inventory serving `paths`, its
    /// probe answers (Metal's capability probes) read from and kept in the
    /// process's store ([`crate::artifacts::ProgramStore::user`]).
    pub fn discover(paths: &[PathBuf]) -> Result<Self, DiscoveryError> {
        Self::discover_with_limits(paths, MemoryLimits::default())
    }

    /// Devices over a newly discovered inventory serving `paths` with
    /// configured [`MemoryLimits`] overlaid onto all samples and opened devices.
    pub fn discover_with_limits(
        paths: &[PathBuf],
        limits: MemoryLimits,
    ) -> Result<Self, DiscoveryError> {
        Inventory::discover_with_limits(paths, crate::artifacts::ProgramStore::user(), limits)
            .map(|inventory| Self::new(Arc::new(inventory)))
    }

    /// Configured memory limits active on these devices' inventory.
    pub fn memory_limits(&self) -> &Arc<MemoryLimits> {
        self.inventory.memory_limits()
    }

    /// Only the development harness and numerical fixtures can initiate qualification.
    #[cfg(any(test, feature = "machine-line", feature = "fixtures"))]
    pub fn discover_for_numerical_qualification(paths: &[PathBuf]) -> Result<Self, DiscoveryError> {
        Self::discover_private(paths, QualificationLog::default())
    }

    #[cfg(feature = "machine-line")]
    pub fn discover_for_step_experiment(paths: &[PathBuf]) -> Result<Self, DiscoveryError> {
        Self::discover_private(paths, QualificationLog::experiment())
    }

    /// Exercise the real private opening and ledger admission in numerical
    /// fixtures that own no external model load or memory budget.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn open_numerical_fixture(&self, id: ExecutorId) -> Result<Arc<DeviceInner>, OpenError> {
        let session = self.qualification.as_ref().expect("private numerical fixture catalog");
        assert!(!session.log.is_step_experiment());
        let topology = self.topology();
        let executor = topology.executor(id).ok_or(OpenError::Stale(id))?;
        let stores = tallies(&topology, executor);
        // Serialize the session claim against an open_in on the same
        // catalog. Independent fixtures never share the resulting device.
        let registry = opened();
        if session.opened.set(()).is_err() {
            return Err(OpenError::Unavailable {
                selector: executor.selector(),
                reason: "private fixture already consumed its opening".into(),
            });
        }
        drop(registry);
        self.open_isolated(id, DeviceOptions::default(), stores, Some(session))
    }

    #[cfg(any(test, feature = "machine-line", feature = "fixtures"))]
    fn discover_private(paths: &[PathBuf], log: QualificationLog) -> Result<Self, DiscoveryError> {
        let qualification = Qualification::new(log);
        let inventory = Arc::new(Inventory::discover(paths, qualification.store.clone())?);
        Ok(Self { inventory, qualification: Some(qualification) })
    }

    /// The inventory these devices are over.
    pub fn inventory(&self) -> &Arc<Inventory> {
        &self.inventory
    }

    /// The inventory's current topology revision.
    pub fn topology(&self) -> Arc<DeviceTopology> {
        self.inventory.topology()
    }

    /// The executor of `selector` in the current revision. Never
    /// substitutes another executor.
    pub fn resolve(&self, selector: ExecutorSelector) -> Result<ExecutorId, ResolveError> {
        self.topology()
            .resolve(selector)
            .map(|executor| executor.id())
            .ok_or(ResolveError::Missing(selector))
    }

    /// The unique stores required by an opened executor, including host RAM.
    pub fn reached_stores(&self, id: ExecutorId) -> Vec<seismic_topology::StoreIdentity> {
        reached_stores(&self.topology(), id)
    }

    /// Open executor `id` of the current revision with default options;
    /// see [`Devices::open_with`].
    pub fn open(&self, id: ExecutorId) -> Result<Arc<DeviceInner>, OpenError> {
        self.open_with(id, DeviceOptions::default())
    }

    /// Open `id` with `options`, outside any embedder's ledger: an executor
    /// already open is shared, and one not open yet charges a [`Tally`] of
    /// each store it reaches, its own. Asking an open executor for a
    /// different artifact store is an error.
    pub fn open_with(&self, id: ExecutorId, options: DeviceOptions) -> Result<Arc<DeviceInner>, OpenError> {
        self.open_shared(id, options, None)
    }

    /// Open `id` with `options`, charging `stores`, the embedder's ledger of
    /// every store it reaches: the product's open. An executor already open
    /// is shared where it charges these same stores; asking it for others,
    /// or for a different artifact store, is an error.
    pub fn open_in(
        &self,
        id: ExecutorId,
        options: DeviceOptions,
        stores: Vec<Arc<dyn Store>>,
    ) -> Result<Arc<DeviceInner>, OpenError> {
        self.open_shared(id, options, Some(stores))
    }

    fn open_shared(
        &self,
        id: ExecutorId,
        options: DeviceOptions,
        stores: Option<Vec<Arc<dyn Store>>>,
    ) -> Result<Arc<DeviceInner>, OpenError> {
        Self::open_on(
            self.topology(),
            Arc::clone(self.inventory.memory_limits()),
            self.qualification.as_ref(),
            id,
            options,
            stores,
        )
    }

    /// Borrow this load's host ledger and its exact processor inventory. A
    /// qualification session is confined to its single admitted executor.
    pub(crate) fn cpu_worker_device(primary: &Arc<DeviceInner>) -> Result<Arc<DeviceInner>, OpenError> {
        if primary.qualification.is_some() {
            return Err(OpenError::ObjectiveConflict(ExecutorSelector::HostCpu));
        }
        if matches!(&primary.kind, crate::backends::OpenedKind::Cpu(cpu) if cpu.caller_only) {
            return Ok(Arc::clone(primary));
        }
        let mut slot = primary.caller.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(device) = slot.as_ref() {
            return Ok(Arc::clone(device));
        }
        let topology = primary.topology();
        let cpu = topology.executors().iter()
            .find(|executor| executor.selector() == ExecutorSelector::HostCpu)
            .ok_or_else(|| OpenError::NoDevice {
                backend: BackendName::Cpu,
                diagnostics: topology.diagnostics().iter().filter(|d|
                    d.source == DiagnosticSource::Backend(BackendName::Cpu)
                ).map(|d| d.message.clone()).collect(),
            })?;
        let store = primary.memory.host_store();
        if let Availability::Unavailable { reason } = cpu.availability() {
            return Err(OpenError::Unavailable { selector: cpu.selector(), reason: reason.clone() });
        }
        let memory = DeviceStores::new(topology, cpu, vec![store.clone()], true);
        let device = crate::backends::open_caller(
            cpu.clone(),
            topology.clone(),
            memory,
            Arc::clone(&primary.memory_limits),
            primary.artifacts.clone(),
        )?;
        if !Arc::ptr_eq(&store, &device.memory.host_store()) {
            return Err(OpenError::StoreConflict(ExecutorSelector::HostCpu));
        }
        *slot = Some(device.clone());
        Ok(device)
    }

    fn open_on(
        topology: Arc<DeviceTopology>,
        memory_limits: Arc<MemoryLimits>,
        qualification: Option<&Qualification>,
        id: ExecutorId,
        options: DeviceOptions,
        stores: Option<Vec<Arc<dyn Store>>>,
    ) -> Result<Arc<DeviceInner>, OpenError> {
        let info = topology.executor(id).ok_or(OpenError::Stale(id))?.clone();
        if qualification.is_some() {
            if stores.is_none() {
                return Err(OpenError::Unavailable {
                    selector: info.selector(),
                    reason: "private opening requires the load's memory ledger".into(),
                });
            }
            if options.artifacts.is_some() {
                return Err(OpenError::ArtifactStoreConflict(info.selector()));
            }
        }
        let mut opened = opened();
        opened.retain(|_, device| device.strong_count() != 0);
        // ExecutorId is revision-local. Two independent inventories can
        // name the same native executor with different IDs.
        let requested = qualification.map(|session| &session.log);
        if opened.values().filter_map(Weak::upgrade).any(|device| {
            device.info().selector() == info.selector()
                && !same_objective(device.qualification.as_ref(), requested)
        }) {
            return Err(OpenError::ObjectiveConflict(info.selector()));
        }
        if let Some(device) = opened.get(&id).and_then(Weak::upgrade) {
            if options.artifacts.as_ref().is_some_and(|requested| !Arc::ptr_eq(&device.artifacts, requested)) {
                return Err(OpenError::ArtifactStoreConflict(info.selector()));
            }
            if stores.as_ref().is_some_and(|stores| !device.memory.opened_with(stores)) {
                return Err(OpenError::StoreConflict(info.selector()));
            }
            // A test that shares an open device opened it too, and is credited with the work
            // its threads do on it (`seismic_lang::registry::TestDevice`).
            if let Some(test) = &device.test {
                test.reopened();
            }
            return Ok(device);
        }
        // One invocation may share its live, ledger-bound opening. It
        // cannot replace it after teardown or accumulate a second device.
        if qualification.is_some_and(|session| session.opened.get().is_some()) {
            return Err(OpenError::Unavailable {
                selector: info.selector(),
                reason: "private session already consumed its opening".into(),
            });
        }
        if let Availability::Unavailable { reason } = info.availability() {
            return Err(OpenError::Unavailable {
                selector: info.selector(),
                reason: reason.clone(),
            });
        }
        let shared_in = stores.is_some();
        let stores = stores.unwrap_or_else(|| tallies(&topology, &info));
        let memory = DeviceStores::new(&topology, &info, stores, shared_in);
        let device = crate::backends::open(info, topology, memory, memory_limits, options, qualification)?;
        if let Some(session) = qualification {
            session.opened.set(()).expect("the opening registry serializes admissions");
        }
        opened.insert(id, Arc::downgrade(&device));
        Ok(device)
    }

    /// Open `id` with `options` as a device of its own, charging `stores`,
    /// shared with no other open: for a test, whose process other tests
    /// share, reading and bounding what its own stores count.
    #[doc(hidden)]
    pub fn open_own(
        &self,
        id: ExecutorId,
        options: DeviceOptions,
        stores: Vec<Arc<dyn Store>>,
    ) -> Result<Arc<DeviceInner>, OpenError> {
        self.open_isolated(id, options, stores, None)
    }

    fn open_isolated(
        &self,
        id: ExecutorId,
        options: DeviceOptions,
        stores: Vec<Arc<dyn Store>>,
        fixture: Option<&Qualification>,
    ) -> Result<Arc<DeviceInner>, OpenError> {
        let topology = self.topology();
        let info = topology.executor(id).ok_or(OpenError::Stale(id))?.clone();
        if let Availability::Unavailable { reason } = info.availability() {
            return Err(OpenError::Unavailable {
                selector: info.selector(),
                reason: reason.clone(),
            });
        }
        if self.qualification.is_some() && fixture.is_none() {
            return Err(OpenError::Unavailable {
                selector: info.selector(),
                reason: "private opening requires a shared ledger opening".into(),
            });
        }
        let memory = DeviceStores::new(&topology, &info, stores, false);
        crate::backends::open(
            info,
            topology,
            memory,
            Arc::clone(self.inventory.memory_limits()),
            options,
            fixture,
        )
    }

    /// The measurement job's running of executor `id`'s probes: each its
    /// backend declares (`seismic_lang::device`) that `store` holds no
    /// result of for the executor's device and driver, in a probe process
    /// of the running executable, keeping each result in `store` as it
    /// comes, before `deadline` ([`crate::probes`]). Opening the executor
    /// afterwards with `store` reads them; nothing here opens it. A backend
    /// without probes runs none.
    pub fn probe(
        &self,
        id: ExecutorId,
        store: &dyn crate::artifacts::ArtifactStore,
        deadline: std::time::Instant,
    ) -> Result<crate::probes::ProbeRun, OpenError> {
        let topology = self.topology();
        let selector = topology.executor(id).ok_or(OpenError::Stale(id))?.selector();
        if self.qualification.is_some() {
            return Err(OpenError::Unavailable {
                selector,
                reason: "private session cannot publish probe results".into(),
            });
        }
        match selector {
            #[cfg(not(target_os = "macos"))]
            ExecutorSelector::Vulkan { uuid } => {
                let identity = topology.executor_identity(id).ok_or(OpenError::Stale(id))?;
                let unavailable = |reason: String| OpenError::Unavailable { selector, reason };
                let program = std::env::current_exe()
                    .map_err(|error| unavailable(format!("locating the running executable for its probes: {error}")))?;
                let device = seismic_vulkan::probe::argument(&uuid);
                Ok(crate::probes::run::<seismic_vulkan::Probed>(
                    store,
                    &identity,
                    seismic_vulkan::probe::REVISION,
                    &program,
                    &["vulkan", device.as_str()],
                    deadline,
                ))
            }
            #[cfg(target_os = "macos")]
            ExecutorSelector::Vulkan { .. } => unreachable!("this build discovers no Vulkan executor"),
            // Their backends declare no probes.
            ExecutorSelector::HostCpu | ExecutorSelector::Metal { .. } | ExecutorSelector::Cuda { .. } => {
                Ok(crate::probes::ProbeRun::default())
            }
        }
    }

    /// Low-level control: opens the first discovered executor of a backend.
    /// Managed callers select by requirements and open by identity.
    pub fn open_backend(&self, backend: BackendName) -> Result<Arc<DeviceInner>, OpenError> {
        self.open_backend_with(backend, DeviceOptions::default())
    }

    /// [`Devices::open_backend`] with `options`, as [`Devices::open_with`].
    pub fn open_backend_with(&self, backend: BackendName, options: DeviceOptions) -> Result<Arc<DeviceInner>, OpenError> {
        self.open_with(self.executor_of(backend)?, options)
    }

    /// The first discovered executor of `backend`.
    #[doc(hidden)]
    pub fn executor_of(&self, backend: BackendName) -> Result<ExecutorId, OpenError> {
        let topology = self.topology();
        let executor = topology
            .executors()
            .iter()
            .find(|executor| executor.backend() == backend)
            .ok_or_else(|| OpenError::NoDevice {
                backend,
                diagnostics: topology
                    .diagnostics()
                    .iter()
                    .filter(|diagnostic| diagnostic.source == DiagnosticSource::Backend(backend))
                    .map(|diagnostic| diagnostic.message.clone())
                    .collect(),
            })?;
        Ok(executor.id())
    }

    /// The status of `executor` of `topology`: a sample of the stores and
    /// of the executor's grants, with what this process's opened executors
    /// hold.
    pub fn status(&self, topology: &DeviceTopology, executor: ExecutorId) -> Status {
        // Read outside the lock: a driver query must not hold up an open.
        let devices = opened()
            .values()
            .filter_map(Weak::upgrade)
            .collect::<Vec<_>>();
        Status {
            sample: self.inventory.sample(topology, &[executor]),
            runtime: Self::runtime_status(&devices, topology, executor),
        }
    }

    /// The status of opened `device`, as [`Self::status`] reads it.
    pub fn device_status(&self, device: &Arc<DeviceInner>) -> Status {
        let (topology, executor) = (device.topology(), device.info().id());
        Status {
            sample: self.inventory.sample(topology, &[executor]),
            runtime: Self::runtime_status(std::slice::from_ref(device), topology, executor),
        }
    }

    /// What only opened executors know: what is left of each grant of `of`
    /// on its own memory when it is one of `devices`, an opened CUDA
    /// executor (`cuMemGetInfo`'s free). A grant on host memory is the
    /// host's figure, read by the embedder's ledger beside what it holds.
    fn runtime_status(devices: &[Arc<DeviceInner>], topology: &DeviceTopology, of: ExecutorId) -> RuntimeStatus {
        let free = devices
            .iter()
            .filter(|device| {
                topology
                    .resolve(device.info().selector())
                    .is_some_and(|executor| executor.id() == of)
            })
            .filter_map(|device| device.kind.cuda_free())
            .reduce(|a, b| match (a, b) {
                (Ok(a), Ok(b)) => Ok(a.min(b)),
                (Err(error), _) | (_, Err(error)) => Err(error),
            });
        let mut grants = Vec::new();
        if let Some(free) = free {
            let executor = topology.executor(of).expect("opened executor belongs to topology");
            let memory = topology
                .physical_device(executor.physical())
                .expect("an executor's device belongs to topology")
                .memory();
            if memory == DeviceMemory::Own {
                for path in topology.access_paths().iter().filter(|path| {
                    path.executor() == of
                        && path
                            .grant()
                            .is_some_and(|grant| grant.kind == seismic_topology::GrantKind::DeviceOpened)
                }) {
                    grants.push((path.id(), free.clone().map(|value| Reported::new(value, ReportedBy::CudaFree))));
                }
            }
        }
        RuntimeStatus { grants }
    }
}

/// An unbounded [`Tally`] of every store `executor` of `topology` reaches:
/// the stores of a device opened outside any embedder's ledger.
fn tallies(topology: &DeviceTopology, executor: &seismic_topology::Executor) -> Vec<Arc<dyn Store>> {
    reached_stores(topology, executor.id()).into_iter().map(|identity| Arc::new(Tally::unbounded(identity)) as Arc<dyn Store>).collect()
}

fn reached_stores(topology: &DeviceTopology, id: ExecutorId) -> Vec<seismic_topology::StoreIdentity> {
    let mut identities = Vec::new();
    let reached = topology
        .access_paths()
        .iter()
        .filter(|path| path.executor() == id)
        .map(|path| path.store())
        .chain([topology.host_ram().id()]);
    for store in reached {
        let identity = topology.store_identity(store).expect("a path's store belongs to its topology");
        if !identities.contains(&identity) {
            identities.push(identity);
        }
    }
    identities
}

/// Vulkan is not built on macOS: there a Vulkan request is refused with the
/// Vulkan backend's diagnostic and no other source's.
#[cfg(all(test, target_os = "macos"))]
mod tests {
    use super::*;

    #[test]
    fn a_vulkan_request_is_refused_with_the_missing_runtime() {
        let devices = Devices::discover(&[]).unwrap();
        assert_eq!(
            devices.open_backend(BackendName::Vulkan).err(),
            Some(OpenError::NoDevice {
                backend: BackendName::Vulkan,
                diagnostics: vec!["this build has no Vulkan runtime".into()],
            })
        );
    }
}

#[cfg(test)]
mod opened_tests {
    use super::*;

    #[test]
    fn qualification_uses_private_evidence_and_opening_identity() {
        use crate::artifacts::{ArtifactKey, ArtifactStore};
        let a = Qualification::new(QualificationLog::default());
        let b = Qualification::new(QualificationLog::default());
        let timing = Qualification::new(QualificationLog::experiment());
        assert!(timing.log.is_step_experiment());
        assert!(!a.log.is_step_experiment());
        assert!(!same_objective(Some(&a.log), Some(&timing.log)));
        let key = ArtifactKey::of(&[b"qualification"]);
        a.store.put("test", &key, b"session A");
        assert_eq!(a.store.get("test", &key).as_deref(), Some(b"session A".as_slice()));
        assert!(b.store.get("test", &key).is_none());
        assert!(timing.store.get("test", &key).is_none());
        assert!(same_objective(None, None));
        assert!(same_objective(Some(&a.log), Some(&a.log.clone())));
        assert!(!same_objective(Some(&a.log), Some(&b.log)));
        assert!(!same_objective(None, Some(&a.log)));
        assert!(!same_objective(Some(&a.log), None));
    }

    /// An open that panics while it holds the opened executors leaves
    /// every later open of the process working.
    #[test]
    fn a_panicked_open_leaves_later_opens_working() {
        let panicked = std::thread::spawn(|| {
            let _held = opened();
            panic!("the open failed");
        })
        .join();
        assert!(panicked.is_err());
        Devices::discover(&[]).unwrap().open_backend(BackendName::Cpu).unwrap();
    }
}
