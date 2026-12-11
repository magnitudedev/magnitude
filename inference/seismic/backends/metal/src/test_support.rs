//! The Metal device every backend unit test runs on, the store its probe
//! answers are kept in, and unbounded host-RAM memory ledgers.
use crate::{DeviceHandle, MetalDevice};
use seismic_native_target::MemoryStore;
use std::sync::Once;

/// The process's probe-answer store: each device's probes run once a test process.
pub(crate) fn probes() -> &'static MemoryStore {
    static STORE: std::sync::OnceLock<MemoryStore> = std::sync::OnceLock::new();
    STORE.get_or_init(MemoryStore::default)
}

static VALIDATION: Once = Once::new();

/// Opens the system default device with the Metal API validation layer
/// enabled. Metal reads `MTL_DEBUG_LAYER` when the process makes its first
/// Metal call, so the variable is set once before any test touches Metal;
/// an encoding the API forbids then aborts the test process.
pub(crate) fn metal_device() -> MetalDevice {
    VALIDATION.call_once(|| std::env::set_var("MTL_DEBUG_LAYER", "1"));
    MetalDevice::open(DeviceHandle::system_default().unwrap(), store()).unwrap()
}

/// The store a backend test's device opens with: a tally of host RAM, the
/// store Metal's shared storage lies in, admitting everything.
pub(crate) fn store() -> std::sync::Arc<dyn seismic_memory::entry::Store> {
    std::sync::Arc::new(seismic_memory::entry::Tally::unbounded(
        seismic_topology::StoreIdentity::HostRam,
    ))
}

/// The ledger entry a backend test's allocations are charged to: a tally
/// of its own, as [`store`]'s.
pub(crate) fn entry() -> std::sync::Arc<dyn seismic_memory::entry::Entry> {
    std::sync::Arc::new(seismic_memory::entry::Tally::unbounded(
        seismic_topology::StoreIdentity::HostRam,
    ))
}
