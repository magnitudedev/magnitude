//! Two-rank discovery and completion accounting for direct CUDA peer tests.

use super::{CollectiveGroup, CudaCollectiveConfig, CudaCollectiveGroup};
use seismic_cuda::peer::PeerContext;
use seismic_lang::registry::{
    record_test_asked, record_test_selected_none, requested_test_backend, test_device_reached,
    TestDevice,
};
use seismic_topology::BackendName;
use std::sync::{Mutex, MutexGuard};

pub(crate) fn cuda_pair() -> Option<MutexGuard<'static, ()>> {
    let requested = requested_test_backend();
    record_test_asked(requested);
    if let Some(other) = requested.filter(|backend| *backend != BackendName::Cuda) {
        record_test_selected_none(other);
        return None;
    }
    test_device_reached("discovers a CUDA pair");
    static LOCK: Mutex<()> = Mutex::new(());
    let guard = LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let required = std::env::var("MAGNITUDE_REQUIRE_MULTI_GPU").as_deref() == Ok("1");
    match seismic_cuda::device_count() {
        Ok(2..) => return Some(guard),
        Ok(count) => {
            assert!(!required, "required two CUDA devices, found {count}");
            eprintln!("CUDA pair unavailable: found {count} devices");
        }
        Err(error) => {
            assert!(
                !required && requested.is_none(),
                "CUDA discovery failed: {error:?}"
            );
            eprintln!("CUDA unavailable: {error:?}");
        }
    }
    record_test_selected_none(BackendName::Cuda);
    None
}

// Direct peer contexts bypass the runtime's device recorder. Keep one
// recorder per actual rank. Credit only completed work, before comparing
// its bytes, so a wrong result is still attributed to the device.
pub(crate) struct PeerActivity([Option<TestDevice>; 2]);

impl PeerActivity {
    pub(crate) fn opened(contexts: [&PeerContext; 2]) -> Self {
        assert_eq!(contexts.map(PeerContext::ordinal), [0, 1]);
        Self(contexts.map(|_| TestDevice::opened(BackendName::Cuda)))
    }

    pub(crate) fn rank_completed(&self, rank: usize, result: Result<(), impl std::fmt::Debug>) {
        result.unwrap();
        if let Some(record) = &self.0[rank] {
            record.ran();
        }
    }

    pub(crate) fn group_completed<T>(&self, result: Result<T, impl std::fmt::Debug>) -> T {
        let value = result.unwrap();
        for record in self.0.iter().flatten() {
            record.ran();
        }
        value
    }
}

fn rank_entries(ordinal: u32, host: &seismic_memory::entry::Tally) -> seismic_cuda::peer::PeerEntries {
    use seismic_memory::entry::{Store, Tally};
    use seismic_topology::{PhysicalIdentity, StoreIdentity};

    let device = seismic_cuda::describe(ordinal).unwrap();
    let entry = if device.memory_is_host() {
        host.own()
    } else {
        Tally::unbounded(StoreIdentity::DeviceMemory(PhysicalIdentity::Uuid(device.uuid))).own()
    };
    seismic_cuda::peer::PeerEntries { device: entry, host: host.own() }
}

pub(crate) fn entries(ordinals: &[u32]) -> Vec<seismic_cuda::peer::PeerEntries> {
    let host = seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam);
    ordinals.iter().map(|&ordinal| rank_entries(ordinal, &host)).collect()
}

pub(crate) fn retain_pair() -> ([PeerContext; 2], seismic_memory::entry::Tally) {
    let host = seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam);
    let pair = [0, 1].map(|ordinal| PeerContext::retain(ordinal, rank_entries(ordinal, &host)).unwrap());
    (pair, host)
}

pub(crate) fn open_pair(config: CudaCollectiveConfig) -> (Box<CudaCollectiveGroup>, PeerActivity) {
    let entries = entries(&config.ordinals);
    let CollectiveGroup::Cuda(cuda) = CollectiveGroup::cuda(config, entries).expect("open CUDA pair") else {
        panic!("expected a two-rank CUDA group");
    };
    assert_eq!(cuda.ranks(), 2);
    let activity = PeerActivity::opened([cuda.context(0), cuda.context(1)]);
    (cuda, activity)
}
