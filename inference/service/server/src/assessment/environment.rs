//! The execution environment models are assessed in: its structure, established once from
//! discovery before assessment, and what the measurement job has stored of this machine.

use magnitude_engine::assessment::{AssessmentSetup, AssessmentStructure, Measurements};
use magnitude_engine::options::{DeviceSelection, ModelPolicy, standard_service_limits};
use magnitude_engine::worker::protocol::EngineBuild;
use magnitude_executor::ExecutionPath;
use magnitude_executor::NumericalProfile;
use magnitude_executor::platform::{
    AUTOMATIC_BACKEND_ORDER, DeviceRequest, ReleaseRate, SelectionError, select, unusable_reason,
};
use magnitude_service_contracts::models::AssessmentEnvironmentId;
use magnitude_service_contracts::{
    DeviceSelectionMode, HardwareDeviceId, HardwareDeviceSelection, HardwareInterconnect,
    SetHardwareDevicesRequest,
};
use seismic::{Devices, ExecutorKind, ExecutorSelector, InterconnectKind};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::sync::Arc;

/// The engine configuration the service loads and assesses every model with.
pub fn serving_policy() -> ModelPolicy {
    ModelPolicy::default()
}

pub fn owner_policy(cpu_experts: bool) -> ModelPolicy {
    ModelPolicy {
        numerical_profile: (!cpu_experts)
            .then(|| NumericalProfile { cpu_sites: false, ..NumericalProfile::standard() }),
        ..serving_policy()
    }
}

/// The request the service's primary device is selected by: the engine's automatic selection.
const SERVING_REQUEST: DeviceRequest = DeviceRequest::Automatic;

pub fn hardware_interconnect(kind: InterconnectKind) -> HardwareInterconnect {
    match kind {
        InterconnectKind::NvLink => HardwareInterconnect::NvLink,
        InterconnectKind::PcieP2p => HardwareInterconnect::PcieP2p,
        InterconnectKind::HostStaged => HardwareInterconnect::Pcie,
    }
}

/// The active serving device set the service assesses, loads and reports every model on.
/// In `Automatic` mode, all usable GPUs on the best backend are pooled automatically (so
/// single-GPU machines hold `[gpu0]` and multi-GPU machines hold `[gpu0, gpu1, ...]`).
/// In `Custom` mode, only the user's selected usable GPUs are active.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServingDevice {
    primary: ExecutorSelector,
    active: Vec<ExecutorSelector>,
    mode: DeviceSelectionMode,
    interconnect: Option<HardwareInterconnect>,
}

/// Resolve one custom device preference entry against `topology`.
/// Accepts either an exact executor selector (`cuda:<uuid>`, `vulkan:<uuid>`,
/// `metal:<id>`, `host-cpu`) or a backend name (`cuda`, `vulkan`, `metal`,
/// `cpu`), delegating directly to `magnitude_executor::platform::select` so
/// rejected or unavailable devices always surface their exact typed admission
/// reason.
pub(crate) fn resolve_custom_device(
    topology: &seismic::DeviceTopology,
    id: &str,
) -> Result<ExecutorSelector, String> {
    let request = id.parse::<DeviceRequest>().map_err(|error| error.to_string())?;
    match request {
        DeviceRequest::Selector(_) | DeviceRequest::Backend(_) => {
            select(topology, ExecutionPath::Native, request)
                .map(|executor| executor.selector())
                .map_err(|error| error.to_string())
        }
        DeviceRequest::Automatic => Err(
            "custom device selection requires a device selector or backend name, not `auto`"
                .to_owned(),
        ),
    }
}

/// Discovered non-CPU executors on backends strictly ahead of `selected` in
/// [`AUTOMATIC_BACKEND_ORDER`] that were rejected/unavailable during discovery.
fn skipped_higher_priority_executors(
    topology: &seismic::DeviceTopology,
    selected: seismic::BackendName,
) -> Vec<(ExecutorSelector, String, seismic::BackendName, String)> {
    let mut skipped = Vec::new();
    for backend in AUTOMATIC_BACKEND_ORDER {
        if backend == selected {
            break;
        }
        for executor in topology
            .executors()
            .iter()
            .filter(|ex| ex.backend() == backend && ex.kind() != ExecutorKind::Cpu)
        {
            if let Some(reason) = unusable_reason(executor) {
                skipped.push((
                    executor.selector(),
                    executor.name().to_owned(),
                    backend,
                    reason.to_owned(),
                ));
            }
        }
    }
    skipped
}

impl ServingDevice {
    /// Select the serving device set automatically over `devices`' topology.
    pub fn select(devices: &Devices) -> Result<Self, SelectionError> {
        Self::select_with(devices, None)
    }

    /// Select the serving device set over `devices`' topology, honoring an optional
    /// user preference (`Automatic` or `Custom` device IDs).
    pub fn select_with(
        devices: &Devices,
        preference: Option<&SetHardwareDevicesRequest>,
    ) -> Result<Self, SelectionError> {
        Self::select_with_topology(&devices.topology(), preference)
    }

    /// Select the serving device set over `topology`, honoring an optional user
    /// preference (`Automatic` or `Custom` device IDs or backend names).
    pub(crate) fn select_with_topology(
        topology: &seismic::DeviceTopology,
        preference: Option<&SetHardwareDevicesRequest>,
    ) -> Result<Self, SelectionError> {
        tracing::debug!(
            has_preference = preference.is_some(),
            "selecting serving device from discovered topology"
        );
        let (mode, active) = match preference {
            Some(pref) if pref.mode == DeviceSelectionMode::Custom && !pref.device_ids.is_empty() => {
                let mut resolved = Vec::new();
                let mut rejected = Vec::new();
                for id in &pref.device_ids {
                    match resolve_custom_device(topology, id.as_str()) {
                        Ok(sel) => {
                            if !resolved.contains(&sel) {
                                resolved.push(sel);
                            }
                        }
                        Err(reason) => {
                            tracing::warn!(
                                device_id = %id.as_str(),
                                reason = %reason,
                                "requested custom serving device is unusable"
                            );
                            rejected.push(format!("{}: {reason}", id.as_str()));
                        }
                    }
                }
                if resolved.is_empty() {
                    // Saved custom IDs no longer match any usable device; warn with the exact
                    // rejection reasons and fall back safely to automatic.
                    tracing::warn!(
                        rejected = %rejected.join("; "),
                        "no configured custom serving device is usable; falling back to automatic device selection"
                    );
                    let primary = select(topology, ExecutionPath::Native, SERVING_REQUEST)?;
                    (DeviceSelectionMode::Automatic, auto_pool(topology, primary.selector()))
                } else {
                    (DeviceSelectionMode::Custom, resolved)
                }
            }
            _ => {
                let primary = select(topology, ExecutionPath::Native, SERVING_REQUEST)?;
                (DeviceSelectionMode::Automatic, auto_pool(topology, primary.selector()))
            }
        };
        let primary = active[0];
        if mode == DeviceSelectionMode::Automatic {
            for (selector, name, backend, reason) in
                skipped_higher_priority_executors(topology, primary.backend())
            {
                tracing::warn!(
                    selected_backend = primary.backend().as_str(),
                    selected_device = %primary,
                    skipped_backend = backend.as_str(),
                    skipped_device = %selector,
                    skipped_name = %name,
                    reason = %reason,
                    "higher-priority backend device was discovered but not admitted; falling back"
                );
            }
        }
        let interconnect = detect_interconnect(topology, &active);
        tracing::info!(
            device = %primary,
            device_count = active.len(),
            mode = ?mode,
            interconnect = ?interconnect,
            "serving device selection established"
        );
        Ok(Self {
            primary,
            active,
            mode,
            interconnect,
        })
    }

    /// The serving device named by `selector`, for tests that serve on a chosen device.
    #[cfg(test)]
    pub(crate) fn of(selector: ExecutorSelector) -> Self {
        Self {
            primary: selector,
            active: vec![selector],
            mode: DeviceSelectionMode::Custom,
            interconnect: None,
        }
    }

    pub fn selector(&self) -> ExecutorSelector {
        self.primary
    }

    pub fn active_selectors(&self) -> &[ExecutorSelector] {
        &self.active
    }

    pub fn mode(&self) -> DeviceSelectionMode {
        self.mode
    }

    pub fn interconnect(&self) -> Option<HardwareInterconnect> {
        self.interconnect
    }

    pub fn as_contract(&self) -> HardwareDeviceSelection {
        HardwareDeviceSelection {
            mode: self.mode,
            device_ids: self
                .active
                .iter()
                .map(|sel| HardwareDeviceId::new(sel.to_string()))
                .collect(),
        }
    }

    pub fn as_preference(&self) -> SetHardwareDevicesRequest {
        SetHardwareDevicesRequest {
            mode: self.mode,
            device_ids: match self.mode {
                DeviceSelectionMode::Automatic => Vec::new(),
                DeviceSelectionMode::Custom => self
                    .active
                    .iter()
                    .map(|sel| HardwareDeviceId::new(sel.to_string()))
                    .collect(),
            },
        }
    }

    /// The engine request that opens the primary device.
    pub fn request(&self) -> DeviceRequest {
        DeviceRequest::Selector(self.primary)
    }

    /// The unified single- or multi-device selection passed to engine assessment,
    /// preview, and worker loading.
    pub fn device_selection(&self) -> DeviceSelection {
        if self.active.len() <= 1 {
            DeviceSelection::Single(DeviceRequest::Selector(self.primary))
        } else {
            match self.mode {
                DeviceSelectionMode::Automatic => DeviceSelection::AutoMesh {
                    backend: Some(self.primary.backend()),
                },
                DeviceSelectionMode::Custom => DeviceSelection::Mesh(self.active.clone()),
            }
        }
    }
}

fn auto_pool(topology: &seismic::DeviceTopology, primary: ExecutorSelector) -> Vec<ExecutorSelector> {
    let backend = primary.backend();
    let gpus: Vec<ExecutorSelector> = topology
        .executors()
        .iter()
        .filter(|ex| {
            ex.backend() == backend
                && unusable_reason(ex).is_none()
                && matches!(ex.kind(), ExecutorKind::DiscreteGpu)
        })
        .map(|ex| ex.selector())
        .collect();
    if gpus.len() >= 2 {
        // Put the primary selector first if present, preserving relative order for the rest.
        let mut ordered = Vec::with_capacity(gpus.len());
        if gpus.contains(&primary) {
            ordered.push(primary);
        }
        for sel in gpus {
            if !ordered.contains(&sel) {
                ordered.push(sel);
            }
        }
        ordered
    } else {
        vec![primary]
    }
}

fn detect_interconnect(
    topology: &seismic::DeviceTopology,
    active: &[ExecutorSelector],
) -> Option<HardwareInterconnect> {
    if active.len() < 2 {
        return None;
    }
    let active_ids: Vec<_> = topology
        .executors()
        .iter()
        .filter(|ex| active.contains(&ex.selector()))
        .map(|ex| ex.id())
        .collect();
    let mut best: Option<InterconnectKind> = None;
    for path in topology.transfer_paths() {
        if active_ids.contains(&path.by()) {
            if let Some(kind) = path.interconnect() {
                best = Some(match (best, kind) {
                    (Some(InterconnectKind::NvLink), _) | (_, InterconnectKind::NvLink) => {
                        InterconnectKind::NvLink
                    }
                    (Some(InterconnectKind::PcieP2p), _) | (_, InterconnectKind::PcieP2p) => {
                        InterconnectKind::PcieP2p
                    }
                    _ => InterconnectKind::HostStaged,
                });
            }
        }
    }
    Some(hardware_interconnect(best.unwrap_or(InterconnectKind::HostStaged)))
}

/// The structure every model is assessed on: the [`ServingDevice`], its graphs priced as a load
/// prices them from the kernel cache at `kernels`. Opens no device and measures nothing.
pub fn assessment_structure(
    devices: &Devices,
    serving: &ServingDevice,
    kernels: Option<&std::path::Path>,
    policy: ModelPolicy,
) -> anyhow::Result<AssessmentStructure> {
    tracing::debug!(
        device = %serving.selector(),
        device_count = serving.active_selectors().len(),
        "establishing assessment structure"
    );
    let structure = AssessmentStructure::discover_selection(
        devices,
        serving.device_selection(),
        kernels,
        ReleaseRate::of_machine(kernels.zip(Some(&*devices.topology()))),
        policy,
        standard_service_limits(),
    )?;
    tracing::info!(
        device = %structure.selected.info.selector(),
        device.name = %structure.selected.info.name(),
        device_count = structure.devices.len(),
        backend = structure.selected.info.backend().as_str(),
        "assessment structure established"
    );
    Ok(structure)
}

/// One structure under what is measured of the machine, with the identity that keys every
/// cached assessment made in it.
pub struct AssessmentEnvironment {
    pub id: AssessmentEnvironmentId,
    pub setup: AssessmentSetup,
    /// The identity of the structure without what the records price of it (its graphs' cost),
    /// derived once with it: what a model's preparation, which reads nothing the records price,
    /// is keyed by, so records that land prepare no model again.
    pub structure_id: Arc<str>,
}

impl AssessmentEnvironment {
    /// The environment of `structure` under `measurements`. Fails only when the structure's
    /// host sample did: the process limits it read enter every identity on it.
    pub fn new(
        structure: Arc<AssessmentStructure>,
        measurements: Measurements,
    ) -> anyhow::Result<Self> {
        let structure_id = structure_id(&structure);
        Ok(Self::of(structure, structure_id, measurements))
    }

    /// The environment of what the stored records give assessment now (`stored`,
    /// [`AssessmentStructure::stored`]): the records price only this structure's graphs, which
    /// its identity leaves out, so it is this one's.
    pub fn stored(&self, stored: AssessmentSetup) -> Self {
        Self::of(stored.structure, Arc::clone(&self.structure_id), stored.measurements)
    }

    /// Only stable evidence enters identity: the structure's, its graphs' cost, and the executor costs once
    /// derived (that they are pending, or unavailable and why, otherwise), not current usage or
    /// measurement timestamps. The costs enter as the stored records they were derived from (the
    /// structure's identity includes the engine build, which derives costs from records). No
    /// model's own measurement enters it. The identity keys every assessment's work, cache entry and contract
    /// identity, the candidates' cache, and the snapshot's `environment_id`, and a new one is
    /// what moves the pool to new records ([`super::assessor::ModelAssessor::adopt`]).
    fn of(
        structure: Arc<AssessmentStructure>,
        structure_id: Arc<str>,
        measurements: Measurements,
    ) -> Self {
        let measured = match &measurements {
            Measurements::Pending(_) => json!("pending"),
            Measurements::Unavailable { reason } => json!({ "unavailable": reason }),
            Measurements::Measured { records, .. } => json!({ "records": records.as_ref() }),
        };
        let material = json!({
            "structure": &*structure_id,
            "graph_cost": structure.selected.graph_cost,
            "measurements": measured,
        });
        Self {
            id: AssessmentEnvironmentId(format!(
                "environment_{:x}",
                Sha256::digest(material.to_string().as_bytes())
            )),
            setup: AssessmentSetup {
                structure,
                measurements,
            },
            structure_id,
        }
    }
}

/// The identity of `structure`'s [`structure_identity`].
fn structure_id(structure: &AssessmentStructure) -> Arc<str> {
    let identity = structure_identity(structure);
    format!("structure_{:x}", Sha256::digest(identity.to_string().as_bytes())).into()
}

/// What of `structure` enters identity: the engine build, the selected device, the topology's
/// normalized structure, the bytes of host RAM's binding scope (the host's, or the process
/// limit that binds), and the configuration models are assessed with. Its graphs' cost, which the records price, enters
/// the environment's ([`AssessmentEnvironment::of`]).
fn structure_identity(structure: &AssessmentStructure) -> serde_json::Value {
    let devices: Vec<String> = structure
        .devices
        .iter()
        .map(|dev| dev.info.selector().to_string())
        .collect();
    json!({
        "engine_build": EngineBuild::current().0,
        "device": structure.selected.info.selector().to_string(),
        "devices": devices,
        "topology": structure.topology.normalized(),
        "host_scope_bytes": structure.status.sample.host.total,
        "memory_limits": structure.status.sample.memory_limits,
        "policy": structure.policy,
        "service": structure.service,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::BackendName;

    fn cpu_structure() -> AssessmentStructure {
        assessment_structure(
            &seismic::Devices::discover(&[]).expect("device catalog"),
            &ServingDevice::of(ExecutorSelector::HostCpu),
            None,
            serving_policy(),
        )
        .expect("the host CPU is usable")
    }

    /// The serving device is the automatic selection, and the structure is assessed on exactly
    /// the serving device it is given, whatever the automatic selection is.
    #[test]
    fn the_structure_is_assessed_on_the_serving_device() {
        let devices = seismic::Devices::discover(&[]).expect("device catalog");
        let automatic = select(&devices.topology(), ExecutionPath::Native, SERVING_REQUEST)
            .expect("the host CPU is usable");
        let serving = ServingDevice::select(&devices).unwrap();
        assert_eq!(serving.selector(), automatic.selector());
        for executor in devices
            .topology()
            .executors()
            .iter()
            .filter(|executor| magnitude_executor::platform::unusable_reason(executor).is_none())
        {
            let serving = ServingDevice::of(executor.selector());
            let structure = assessment_structure(&devices, &serving, None, serving_policy()).unwrap();
            assert_eq!(structure.selected.info.selector(), serving.selector());
            assert_eq!(structure.device, serving.request());
        }
    }

    fn environment_id(
        structure: AssessmentStructure,
        measurements: Measurements,
    ) -> AssessmentEnvironmentId {
        AssessmentEnvironment::new(Arc::new(structure), measurements)
            .unwrap()
            .id
    }

    #[test]
    fn a_different_backend_hardware_or_measurement_is_a_different_environment() {
        let pending = || {
            Measurements::Pending(magnitude_executor::assessment::PendingPrices::standing(
                magnitude_executor::assessment::PointRequest::Costs(magnitude_executor::assessment::CostWalk::Required),
            ))
        };
        let id = environment_id(cpu_structure(), pending());
        assert_eq!(
            environment_id(cpu_structure(), pending()),
            id,
            "the identity is stable"
        );

        // Any other executor of the machine (another backend, another device).
        let mut other = cpu_structure();
        if let Some(executor) = other
            .topology
            .executors()
            .iter()
            .find(|executor| executor.backend() != BackendName::Cpu)
            .cloned()
        {
            other.selected.info = executor;
            assert_ne!(environment_id(other, pending()), id);
        }

        let unavailable = Measurements::Unavailable {
            reason: "no record".to_owned(),
        };
        assert_ne!(environment_id(cpu_structure(), unavailable), id);
    }

    #[test]
    fn custom_backend_name_selects_gb10_cuda_and_unadmitted_cuda_surfaces_reason() {
        let mut reports = seismic::fixtures::gb10();
        let healthy = seismic::fixtures::topology(&reports);

        // Backend name ("cuda") resolves to the GB10 CUDA executor in Custom mode
        // rather than silently falling back to Automatic (#549).
        let pref = SetHardwareDevicesRequest {
            mode: DeviceSelectionMode::Custom,
            device_ids: vec![HardwareDeviceId::new("cuda")],
        };
        let selected = ServingDevice::select_with_topology(&healthy, Some(&pref))
            .expect("healthy GB10 CUDA selects");
        assert_eq!(selected.mode(), DeviceSelectionMode::Custom);
        assert_eq!(selected.selector().backend(), BackendName::Cuda);
        assert!(skipped_higher_priority_executors(&healthy, selected.selector().backend()).is_empty());

        // When CUDA admission fails on GB10, resolve_custom_device surfaces CUDA's
        // exact typed reason, Automatic falls back to Vulkan, and
        // skipped_higher_priority_executors identifies the rejected CUDA device.
        let reason = "NVIDIA GB10: CUDA graph support probe failed: CUDA native image loading: a PTX JIT compilation failed (218)";
        reports.cuda[0].admission = Err(reason.to_owned());
        let fallback_topology = seismic::fixtures::topology(&reports);

        let custom_err = resolve_custom_device(&fallback_topology, "cuda")
            .expect_err("unadmitted CUDA must fail custom resolution with typed reason");
        assert!(
            custom_err.contains(reason),
            "expected typed admission reason in error, got: {custom_err}"
        );

        let fallback = ServingDevice::select_with_topology(&fallback_topology, Some(&pref))
            .expect("unusable custom preference falls back safely to automatic Vulkan");
        assert_eq!(fallback.mode(), DeviceSelectionMode::Automatic);
        assert_eq!(fallback.selector().backend(), BackendName::Vulkan);

        let skipped =
            skipped_higher_priority_executors(&fallback_topology, fallback.selector().backend());
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].1, "NVIDIA GB10");
        assert_eq!(skipped[0].2, BackendName::Cuda);
        assert_eq!(skipped[0].3, reason);
    }

    #[test]
    fn vulkan_floor_probe_failure_falls_back_to_cpu_or_healthy_peer_gpu() {
        // 1. Single-GPU host (#717, #749, #688): when the sole Vulkan GPU is marked
        //    unavailable by a failed compute_numerics floor probe, Automatic falls back
        //    to host-cpu, Custom rejects selecting it with the exact probe diagnostic,
        //    and stale Custom preference falls back safely to host-cpu.
        let mut single = seismic::fixtures::ryzen_7530u_windows();
        let floor_reason = "compute_numerics probe failed on AMD Radeon Graphics (RADV RENOIR) (Mesa 26.2.4, 64 lanes): gemv bfly row 0: got -1.1972498e4, expected -3.6859227e1 (32 mismatches)";
        single.vulkan[0].floor = Err(floor_reason.to_owned());
        let single_topology = seismic::fixtures::topology(&single);
        let bad_selector = seismic::ExecutorSelector::Vulkan {
            uuid: single.vulkan[0].uuid,
        };

        let auto_single = ServingDevice::select_with_topology(&single_topology, None)
            .expect("must fall back to host-cpu when sole Vulkan GPU fails floor probe");
        assert_eq!(auto_single.mode(), DeviceSelectionMode::Automatic);
        assert_eq!(auto_single.selector(), ExecutorSelector::HostCpu);
        assert_eq!(auto_single.active_selectors(), &[ExecutorSelector::HostCpu]);

        let custom_err = resolve_custom_device(&single_topology, &bad_selector.to_string())
            .expect_err("floor-failed Vulkan GPU must be rejected for custom selection");
        assert!(custom_err.contains("compute_numerics"), "{custom_err}");

        let stale_custom = SetHardwareDevicesRequest {
            mode: DeviceSelectionMode::Custom,
            device_ids: vec![HardwareDeviceId::new(bad_selector.to_string())],
        };
        let recovered_single =
            ServingDevice::select_with_topology(&single_topology, Some(&stale_custom))
                .expect("stale custom preference for floor-failed GPU must fall back to host-cpu");
        assert_eq!(recovered_single.mode(), DeviceSelectionMode::Automatic);
        assert_eq!(recovered_single.selector(), ExecutorSelector::HostCpu);

        let skipped = skipped_higher_priority_executors(&single_topology, BackendName::Cpu);
        assert_eq!(skipped.len(), 1);
        assert_eq!(skipped[0].0, bad_selector);
        assert_eq!(skipped[0].3, floor_reason);

        // 2. Multi-GPU host (#757): when one Vulkan GPU fails compute_numerics and a
        //    healthy peer GPU exists, Automatic selects the healthy peer GPU instead of
        //    dropping to CPU or leaving the broken GPU active.
        let mut multi = seismic::fixtures::ryzen_igpu_and_rtx4070();
        multi.vulkan[0].floor = Err(floor_reason.to_owned());
        let healthy_selector = seismic::ExecutorSelector::Vulkan {
            uuid: multi.vulkan[1].uuid,
        };
        let multi_topology = seismic::fixtures::topology(&multi);
        let auto_multi = ServingDevice::select_with_topology(&multi_topology, None)
            .expect("must select healthy peer Vulkan GPU");
        assert_eq!(auto_multi.mode(), DeviceSelectionMode::Automatic);
        assert_eq!(auto_multi.selector(), healthy_selector);
        assert_eq!(auto_multi.active_selectors(), &[healthy_selector]);
    }
}
