//! The Metal backend's description of its devices in the topology's terms
//! (`seismic_topology::MetalReport`).

use crate::DeviceHandle;
use objc2_metal::{MTLDevice, MTLGPUFamily};
use seismic_lang::registry::BackendName;
use seismic_native_target::ArtifactStore;
use seismic_topology::{Diagnostic, HostReads, KindMemory, KindReport, MetalReport, Reach};

/// The id of shared storage mode ([`kinds`]).
pub const SHARED_KIND: u32 = 0;

/// The id of private storage mode ([`kinds`]).
pub const PRIVATE_KIND: u32 = 1;

/// The backend's kinds on a device whose memory is the host's
/// (`unified`), or its own:
/// - shared storage mode, which the host maps: host RAM, and on a unified
///   device every contract's;
/// - on a device whose memory is its own (an Intel Mac's discrete AMD GPU),
///   private storage mode too: its own memory, which the host cannot map,
///   and where device work's own buffers lie.
pub fn kinds(unified: bool) -> Vec<KindReport> {
    let shared = KindReport {
        id: SHARED_KIND,
        name: "shared storage".into(),
        reach: Reach::Mapped { reads: HostReads::Cached },
        memory: KindMemory::HostRam,
    };
    match unified {
        true => vec![shared],
        false => vec![
            KindReport { id: PRIVATE_KIND, name: "private storage".into(), reach: Reach::Device, memory: KindMemory::DeviceMemory },
            shared,
        ],
    }
}

/// The kind of the device's own memory, which the store it is opened with
/// ledgers (device work's own buffers): private storage on a device whose
/// memory is its own, shared storage on a unified one.
pub fn own_kind(unified: bool) -> u32 {
    match unified {
        true => SHARED_KIND,
        false => PRIVATE_KIND,
    }
}

/// Every Metal device's report, with its handle, which status samples
/// read; that there is none, as `diagnostics`. A device's capability probes
/// answer its language and tensor-operation support, read from `store` and
/// compiled only where it lacks them (`profile::probe_answers`).
pub fn describe(
    diagnostics: &mut Vec<Diagnostic>,
    store: &dyn ArtifactStore,
) -> Vec<(MetalReport, DeviceHandle)> {
    let handles = match DeviceHandle::discover() {
        Ok(handles) => handles,
        Err(error) => {
            tracing::warn!(%error, "Metal device discovery failed");
            diagnostics.push(Diagnostic {
                source: seismic_topology::DiagnosticSource::Backend(BackendName::Metal),
                message: format!("Metal device discovery failed: {error}"),
            });
            return Vec::new();
        }
    };
    if handles.is_empty() {
        diagnostics.push(Diagnostic::no_device(BackendName::Metal));
    }
    handles
        .into_iter()
        .filter_map(|handle| {
            let mut device_diagnostics = Vec::new();
            match crate::try_pooled(|| describe_device(&handle, &mut device_diagnostics, store)) {
                Ok(report) => {
                    diagnostics.extend(device_diagnostics);
                    Some((report, handle))
                }
                Err(error) => {
                    tracing::warn!(
                        %error,
                        "Metal device threw an Objective-C exception during discovery; skipping"
                    );
                    diagnostics.push(Diagnostic {
                        source: seismic_topology::DiagnosticSource::Backend(BackendName::Metal),
                        message: format!(
                            "Metal device skipped because Metal threw an Objective-C exception during discovery: {error}"
                        ),
                    });
                    None
                }
            }
        })
        .collect()
}

fn describe_device(
    handle: &DeviceHandle,
    diagnostics: &mut Vec<Diagnostic>,
    store: &dyn ArtifactStore,
) -> MetalReport {
    if !handle.supports_residency_sets() {
        diagnostics.push(Diagnostic {
            source: seismic_topology::DiagnosticSource::Backend(BackendName::Metal),
            message: format!(
                "Metal device `{}` has no residency sets; using per-encoder resource declarations",
                handle.name()
            ),
        });
    }
    let answers = crate::profile::probe_answers(handle, store);
    let properties = answers.properties(handle);
    let admission = answers
        .language()
        .and_then(|language| {
            let supports_apple7 =
                crate::pooled(|| handle.raw().supportsFamily(MTLGPUFamily::Apple7));
            crate::profile::admit_device_floor(&handle.name(), supports_apple7, language)
        })
        .map_err(|error| error.to_string())
        .and_then(|()| properties.as_ref().map(|_| ()).ok_or_else(|| {
            format!("{} lacks required Metal device properties", handle.name())
        }))
        .and_then(|()| {
            handle
                .supports_stage_boundary_timestamps()
                .then_some(())
                .ok_or_else(|| crate::device::no_stage_boundary_timestamps(handle))
        });
    let unified = handle.has_unified_memory();
    let apple_gpu_family = crate::pooled(|| {
        [
            (MTLGPUFamily::Apple10, 10u8),
            (MTLGPUFamily::Apple9, 9),
            (MTLGPUFamily::Apple8, 8),
            (MTLGPUFamily::Apple7, 7),
        ]
        .into_iter()
        .find_map(|(family, generation)| handle.raw().supportsFamily(family).then_some(generation))
        .unwrap_or(0)
    });
    MetalReport {
        registry_id: handle.registry_id(),
        name: handle.name(),
        unified,
        tensor_operations: properties.is_some_and(|p| p.tensor_ops.holds()),
        apple_gpu_family,
        admission,
        working_set: handle.recommended_working_set_bytes(),
        max_allocation: handle.max_allocation_bytes(),
        kinds: kinds(unified),
        properties: properties.map(seismic_lang::device::DeviceProperties::Metal),
    }
}
