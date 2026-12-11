//! CUDA backend for the direct native route: device discovery, memory blocks,
//! PTX/NVRTC toolchains, direct launches, graphs, and transfers.

mod blocks;
mod buffer;
pub mod direct;
mod driver;
mod enqueue;
mod errata;
mod executor;
mod graph_cost;
#[cfg(not(target_os = "windows"))]
mod nvml;
pub mod nvrtc;
mod open;
pub mod peer;
mod profile;
mod registered;
pub mod toolchain;
pub mod topology;
pub mod transfer;
pub use driver::Event;
pub use executor::PooledEvent;

/// What `process` holds on the NVIDIA GPU `uuid` (`cuDeviceGetUuid_v2`,
/// Vulkan's `deviceUUID`) through CUDA or graphics contexts, as NVML counts
/// it; unobserved where NVML cannot say, and on Windows, which reads no
/// NVML.
pub fn process_footprint(
    process: seismic_native_target::process::ProcessId,
    uuid: [u8; 16],
) -> seismic_native_target::process::ProcessFootprint {
    #[cfg(not(target_os = "windows"))]
    {
        nvml::process_footprint(process, uuid)
    }
    #[cfg(target_os = "windows")]
    {
        let _ = (process, uuid);
        seismic_native_target::process::ProcessFootprint::Unobserved
    }
}

/// UUIDs of CUDA devices whose memory is host RAM (unified-memory GPUs such as
/// Grace Blackwell), enumerated once without creating a CUDA context.
pub fn unified_device_uuids() -> &'static [[u8; 16]] {
    static UNIFIED: std::sync::OnceLock<Vec<[u8; 16]>> = std::sync::OnceLock::new();
    UNIFIED.get_or_init(|| {
        let Ok(count) = device_count() else {
            return Vec::new();
        };
        (0..count)
            .filter_map(|ordinal| describe(ordinal).ok())
            .filter(|descriptor| descriptor.memory_is_host())
            .map(|descriptor| descriptor.uuid)
            .collect()
    })
}

/// The ledger a test's device and allocations charge: one tally of host
/// RAM that bounds nothing, which every store and entry of a test is, so a
/// range carved for a test's entry lies in its block's store.
#[cfg(test)]
fn test_tally() -> seismic_memory::entry::Tally {
    static TALLY: std::sync::OnceLock<seismic_memory::entry::Tally> = std::sync::OnceLock::new();
    TALLY
        .get_or_init(|| {
            seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam)
        })
        .clone()
}

/// The stores a test opens a device with ([`test_tally`]).
#[cfg(test)]
pub(crate) fn test_stores() -> CudaStores {
    let tally: std::sync::Arc<dyn seismic_memory::entry::Store> =
        std::sync::Arc::new(test_tally());
    CudaStores {
        device: tally.clone(),
        host: tally,
    }
}

/// The entry a test's allocations charge ([`test_tally`]).
#[cfg(test)]
pub(crate) fn test_entry() -> std::sync::Arc<dyn seismic_memory::entry::Entry> {
    std::sync::Arc::new(test_tally())
}

/// Test-only: the first device, opened and held alone for the test.
#[cfg(test)]
pub(crate) fn test_device() -> Option<(std::sync::MutexGuard<'static, ()>, OpenedCuda)> {
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    seismic_lang::registry::test_device_reached("opens the CUDA test device");
    let exclusive = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let selected = seismic_lang::registry::requested_test_backend()
        == Some(seismic_lang::registry::BackendName::Cuda);
    match device_count() {
        Ok(count) if count > 0 => {}
        absent => {
            assert!(!selected, "no selected CUDA device: {absent:?}");
            eprintln!("no CUDA device: {absent:?}");
            return None;
        }
    }
    let opened = open(0, test_stores())
        .unwrap_or_else(|error| panic!("the CUDA device fails to open: {error}"));
    Some((exclusive, opened))
}

/// Test-only: PTX programs of `opened` that compile every source they are
/// given and keep nothing, for this crate's tests of the driver below the
/// runtime's program store.
#[cfg(test)]
pub(crate) fn test_ptx_programs(opened: &OpenedCuda) -> CudaPtxPrograms {
    use seismic_native_target::{
        ArtifactKey, Compile, Formed, NativeCompilationError, ProgramSource, Programs, Toolchain,
    };
    struct Compiling(toolchain::CudaPtxToolchain);
    impl Programs<toolchain::CudaPtxToolchain> for Compiling {
        fn form(
            &self,
            sources: &[ProgramSource],
        ) -> Result<Vec<Formed<direct::DirectModule>>, NativeCompilationError> {
            sources
                .iter()
                .map(|source| {
                    let (_, program) = self.0.compile(source)?;
                    let compile = std::sync::Arc::new(Compile::new(source.entries.clone(), program));
                    Ok(Formed::new(
                        ArtifactKey::of(&[source.text.as_bytes()]),
                        vec![compile],
                    ))
                })
                .collect()
        }
    }
    let capability = opened.info.compute_capability;
    let architecture = u32::from(capability.major) * 10 + u32::from(capability.minor);
    std::sync::Arc::new(Compiling(toolchain::CudaPtxToolchain::new(
        opened.service.clone(),
        architecture,
    )))
}

pub use buffer::Buffer;
pub use direct::{DagToken, DirectExternalOp};
pub use executor::{
    wddm_non_local_headroom, CudaStores, Device, Executor, MemoryInfo, NativeStream,
};
pub use graph_cost::{graph_cost, UNMEASURED as UNMEASURED_GRAPH_COST};
pub use open::{open, usable_memory_bytes, OpenedCuda};
pub use peer::BatchOpKind;
pub use profile::{
    describe, device_count, max_allocation_bytes, ComputeCapability, CudaDeviceInfo,
    DeviceDescriptor, DriverApiVersion, PtxFeatureSet, PtxTarget, TensorMemory,
    ALLOCATION_ALIGNMENT, BACKEND_REVISION,
};

/// The PTX programs of one opened device ([`toolchain::CudaPtxToolchain`]):
/// the one way this backend forms PTX kernels and its device probe kernels.
pub type CudaPtxPrograms =
    std::sync::Arc<dyn seismic_native_target::Programs<toolchain::CudaPtxToolchain>>;
