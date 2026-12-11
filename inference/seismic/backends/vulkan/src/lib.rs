//! Seismic's Vulkan backend: direct SPIR-V 1.6 compute pipelines run on
//! one queue of the opened device through ash.
//!
//! Kernels arrive as pre-validated SPIR-V binaries emitted directly by
//! `seismic-codegen` (or the probe emitters in `crate::probe`) with zero
//! `glslang` dependency and zero post-emit SPIR-V binary rewriting.

#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

mod device;
mod device_info;
pub mod direct;
pub mod direct_module;
mod errata;
pub mod formation;
mod graph_cost;
mod instance;
mod memory;
pub mod probe;
pub mod toolchain;
pub mod topology;
pub mod transfer;

pub use ash::vk;
pub use device::{Device, DeviceHandle, HeapBudget, MemoryBudget, OpenError};
pub use device_info::{
    Allocation, CoopMatComponent, CoopMatTuple, Description, DeviceInfo, DeviceType,
    FormationTarget, Limits, MemoryHeap, MemoryLayout, MemoryType, Probed, Properties,
    ShaderBfloat16, SUBGROUP_WIDTH,
};
pub use graph_cost::{graph_cost, UNMEASURED as UNMEASURED_GRAPH_COST};

/// The programs of one opened device under its toolchain: the one way the
/// backend's code forms a program (the runtime's program former, over the
/// process's program store).
pub type VulkanPrograms = std::sync::Arc<dyn seismic_native_target::Programs<toolchain::VulkanToolchain>>;
pub use instance::LoaderError;
pub use memory::{Buffer, MemoryStores};

/// Enumerate the physical devices against the floor, from their reported
/// properties alone: discovery opens no logical device. GPUs come first, so
/// the first device of the backend is a GPU when there is one.
pub fn discover() -> Result<Vec<Description>, LoaderError> {
    let instance = instance::instance()?;
    let mut descriptions = instance
        .physical_devices()?
        .into_iter()
        .map(|physical| device_info::describe(&instance, physical))
        .collect::<Result<Vec<_>, _>>()?;
    descriptions.sort_by_key(|description| !description.info.is_gpu());
    Ok(descriptions)
}

/// One tally, bounding nothing, as every store of a device of `info`: a
/// test's, and the probe process's, which allocates only its probes' few
/// buffers and keeps no count of its stores apart.
pub fn unbounded_stores(info: &DeviceInfo) -> MemoryStores {
    let tally: std::sync::Arc<dyn seismic_memory::entry::Store> =
        std::sync::Arc::new(seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam));
    let kinds = (0..info.memory.types.len() as u32).map(|kind| (kind, tally.clone())).collect();
    MemoryStores { kinds, host: tally }
}

/// The devices meeting the floor a test exercises; none without a loader,
/// or where the runner requests another backend
/// (`seismic_lang::registry::requested_test_backend`). A run that requests
/// Vulkan refuses a failed discovery or finding no such device.
#[cfg(test)]
pub(crate) fn test_devices() -> Vec<Description> {
    seismic_lang::registry::test_device_reached("discovers the Vulkan test devices");
    let requested = seismic_lang::registry::requested_test_backend();
    if requested.is_some_and(|backend| backend != seismic_lang::registry::BackendName::Vulkan) {
        return Vec::new();
    }
    let selected = requested.is_some();
    let devices = match discover() {
        Ok(devices) => devices,
        Err(error) => {
            assert!(!selected, "requested Vulkan discovery failed: {error}");
            eprintln!("no Vulkan loader: {error}");
            return Vec::new();
        }
    };
    let devices = devices.into_iter().filter(|description| description.floor.is_ok()).collect::<Vec<_>>();
    assert!(!selected || !devices.is_empty(), "no eligible requested Vulkan device");
    devices
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every device discovery reports available opens, and one it reports
    /// unavailable (below the floor) fails to open for the same reason;
    /// storage round-trips through host writes and reads.
    #[test]
    fn devices_meeting_the_floor_open_and_round_trip_storage() {
        let devices = match discover() {
            Ok(devices) => devices,
            Err(error) => {
                eprintln!("no Vulkan loader: {error}");
                return;
            }
        };
        for description in devices {
            eprintln!(
                "{} ({}, {}): unprobed properties {:?}, subgroup size required {:?}, errata {:?}, shader fma {:?}, uuid {}",
                description.info.name,
                description.info.driver_name,
                description.info.driver_info,
                description.properties(&Probed::default()).as_ref().map(Properties::identity),
                description.floor.is_ok().then(|| description.info.requires_subgroup_size()),
                description.info.errata().ids(),
                description.info.shader_fma(),
                device_info::hex(&description.info.uuid)
            );
            if let Err(reason) = &description.floor {
                let error = Device::open(description.info.uuid, crate::unbounded_stores(&description.info), &Default::default())
                    .err()
                    .expect("a device discovery reports unavailable does not open");
                eprintln!("  {error}");
                if let Some(open_reason) = error.floor_reason() {
                    assert_eq!(&open_reason, reason);
                }
                continue;
            }
            let device = Device::open(description.info.uuid, crate::unbounded_stores(&description.info), &Default::default()).unwrap_or_else(|error| {
                panic!("a device discovery reports available opens: {error}")
            });
            let buffer = device.allocate(1 << 20, 256, &device.own()).expect("allocation");
            let bytes = (0..1u32 << 18)
                .flat_map(|word| word.to_le_bytes())
                .collect::<Vec<_>>();
            device.write(&buffer, 0, &bytes).expect("host write");
            let mut back = vec![0u8; bytes.len()];
            device.read(&buffer, 0, &mut back).expect("host read");
            assert_eq!(back, bytes);
            let budget = device.memory_budget();
            assert!(budget.heap_budget_bytes > 0);
        }
    }
}
