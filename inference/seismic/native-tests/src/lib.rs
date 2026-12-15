//! Device fixtures shared by the compiler and engine integration tests.

#![allow(non_snake_case)]

pub mod rounding;

include!(concat!(env!("OUT_DIR"), "/fixtures.rs"));

/// The checked module used by graph tests that construct plans directly.
pub const ROUTE_SOURCE: &str = <scale_rows::Entry as seismic::kernel::KernelEntry>::SOURCE_MODULE;

/// Available test backends of this test's capability domain, or exactly
/// the backend explicitly requested by the runner. A test's domain states
/// the backends it runs on, so under a requested backend outside it the
/// test selects none; a requested backend inside it must be available and
/// open, as absence is never a successful empty run.
///
/// Every device forms through the user store, the one store of the process
/// (`seismic::ProgramStore::user`): a program any test of any process of
/// the user formed, for any case, device or test, loads from the store, and
/// one the process forms compiles once. A test that observes its compiles
/// opens its devices with its own store ([`devices_with`]).
pub fn devices(backends: &[seismic::BackendName]) -> Vec<seismic::Device> {
    devices_with(backends, Default::default())
}

/// Validate the same generated spec the test will prepare, before opening a device.
/// Hardware-dependent formation and execution are always checked on the device.
pub struct Setup {
    backend: seismic::BackendName,
    checked: usize,
}

impl Setup {
    pub fn admit<E: seismic::kernel::KernelEntry>(&mut self, spec: &E::Spec) {
        use seismic_lang::program::{check_module, monomorphize_entry, parse_module};
        let source = E::SOURCE_MODULE;
        let program = check_module(
            source,
            &parse_module(source).expect("generated entry parses"),
        )
        .expect("generated entry typechecks");
        monomorphize_entry(
            &program,
            E::ENTRY_NAME,
            E::encode_spec(spec),
            E::spec_precision(spec).clone(),
        )
        .unwrap_or_else(|error| {
            panic!(
                "{} on {:?}: preparation refuses it: {error}",
                E::ENTRY_NAME,
                self.backend
            )
        });
        self.checked += 1;
    }
}

/// Validate the generated requests for each selected backend. In setup-only
/// mode the runner reads the count before discovery can reach any hardware.
pub fn setup(
    domain: &[seismic::BackendName],
    mut form: impl FnMut(&mut Setup),
) -> Vec<seismic::Device> {
    let backends = match seismic::testing::requested_backend() {
        Some(requested) => domain
            .iter()
            .copied()
            .filter(|backend| *backend == requested)
            .collect(),
        None => domain.to_vec(),
    };
    let mut checked = 0;
    for &backend in &backends {
        let mut setup = Setup {
            backend,
            checked: 0,
        };
        form(&mut setup);
        checked += setup.checked;
    }
    if seismic::testing::setup_only() {
        assert!(
            backends.is_empty() || checked != 0,
            "{}: no requests checked",
            seismic::testing::SETUP_UNCHECKED
        );
        panic!(
            "{} {checked} requests admitted on {backends:?}",
            seismic::testing::SETUP_CHECKED
        );
    }
    devices(domain)
}

/// A line of a test's progress, written to stderr past the test harness's
/// capture: a test whose host model takes minutes stays visibly alive, so its
/// silence means no progress.
pub fn progress(line: std::fmt::Arguments) {
    use std::io::Write;
    writeln!(std::io::stderr(), "{line}").unwrap();
}

/// Every available backend's device, the CPU's included, or the backend
/// the runner requests ([`devices`]): for a test every backend runs.
pub fn every_device() -> Vec<seismic::Device> {
    use seismic::BackendName::{Cpu, Cuda, Metal, Vulkan};
    devices(&[Cpu, Metal, Cuda, Vulkan])
}

/// A DeviceOnly granule pool of `device`, of 1 MiB granules in 4 MiB
/// blocks, charged to an unbounded entry of its store.
pub fn pool(device: &seismic::Device) -> seismic::Pool {
    let topology = device.topology();
    let store = topology
        .first_store(device.info(), seismic::Contract::DeviceOnly)
        .expect("the device places DeviceOnly");
    let identity = topology
        .store_identity(store)
        .expect("a placement names stores of its revision");
    let entry: std::sync::Arc<dyn seismic::memory::Entry> =
        std::sync::Arc::new(seismic::memory::Tally::unbounded(identity));
    seismic::Pool::open(
        &seismic::PoolCharges::one(&device.charges_in(seismic::Contract::DeviceOnly, entry)),
        seismic::Contract::DeviceOnly,
        1 << 20,
        4 << 20,
    )
    .expect("the pool opens")
}

/// Select test devices with the caller's artifact-store configuration. Each
/// call discovers and opens fresh devices, each with its own ledgers, so a
/// test bounds them alone beside the process's other tests; selection has
/// the same contract as [`devices`].
pub fn devices_with(
    backends: &[seismic::BackendName],
    options: seismic::DeviceOptions,
) -> Vec<seismic::Device> {
    tallied_devices(backends, options)
        .into_iter()
        .map(|(device, _)| device)
        .collect()
}

/// [`devices_with`], each device with its device store's tally, which a
/// test reads and bounds.
fn tallied_devices(
    backends: &[seismic::BackendName],
    options: seismic::DeviceOptions,
) -> Vec<(seismic::Device, seismic::memory::Tally)> {
    use seismic::Devices;
    let selected = seismic::testing::requested_backend();
    if let Some(backend) = selected.filter(|backend| !backends.contains(backend)) {
        eprintln!("native test backends: none, {backend:?} is outside this test's backend domain");
        seismic::testing::record_selected_none(backend);
        return Vec::new();
    }
    let discovery = Devices::discover(&[]).expect("test device discovery");
    let topology = discovery.topology();
    let opened = backends
        .iter()
        .copied()
        .filter_map(|backend| {
            seismic::testing::selected(&topology, backend).map(|device| (backend, device.id()))
        })
        .map(|(backend, id)| {
            seismic::testing::open_tallied(&discovery, id, options.clone()).unwrap_or_else(
                |error| panic!("available {backend:?} test device must open: {error}"),
            )
        })
        .collect::<Vec<_>>();
    if let Some(backend) = selected {
        assert!(
            !opened.is_empty(),
            "selected {backend:?} test backend is unavailable"
        );
    }
    eprintln!(
        "native test backends: {:?}",
        opened
            .iter()
            .map(|(device, _)| device.backend())
            .collect::<Vec<_>>()
    );
    opened
}

/// The device of `backend` a test of that one backend runs on, as
/// [`devices`] selects it, with its own ledgers: a test that bounds its
/// memory sees only its own work.
pub fn fresh_device(backend: seismic::BackendName) -> Option<seismic::Device> {
    tallied_device(backend).map(|(device, _)| device)
}

/// The host's CPU, whatever backend the runner requests: the device of a
/// test of the CPU's own forms, which every host opens, so no request
/// skips it.
pub fn cpu() -> seismic::Device {
    let discovery = seismic::Devices::discover(&[]).expect("test device discovery");
    seismic::testing::open_backend_tallied(
        &discovery,
        seismic::BackendName::Cpu,
        seismic::DeviceOptions::default(),
    )
    .unwrap_or_else(|error| panic!("the CPU test device must open: {error}"))
    .0
}

/// [`fresh_device`] with its device store's tally, which the test reads and
/// bounds.
pub fn tallied_device(
    backend: seismic::BackendName,
) -> Option<(seismic::Device, seismic::memory::Tally)> {
    tallied_devices(&[backend], seismic::DeviceOptions::default()).pop()
}

/// One device of the first backend of `preferred` the host has, then the
/// CPU, for a test that checks one accelerator beside the CPU; under a
/// requested backend ([`seismic::testing::requested_backend`]), that
/// backend alone where it lies in `domain` and none outside it, as
/// [`devices`] selects.
pub fn first_and_cpu(
    preferred: &[seismic::BackendName],
    domain: &[seismic::BackendName],
) -> Vec<seismic::Device> {
    if seismic::testing::requested_backend().is_some() {
        return devices(domain);
    }
    let mut chosen = devices(preferred);
    chosen.truncate(1);
    chosen.extend(devices(&[seismic::BackendName::Cpu]));
    chosen
}
