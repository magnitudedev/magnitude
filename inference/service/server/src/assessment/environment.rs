//! The execution environment models are assessed in: its structure, established once from
//! discovery before assessment, and what the measurement job has stored of this machine.

use magnitude_engine::assessment::{AssessmentSetup, AssessmentStructure, Measurements};
use magnitude_engine::options::{DeviceSelection, ModelPolicy, standard_service_limits};
use magnitude_engine::worker::protocol::EngineBuild;
use magnitude_executor::ExecutionPath;
use magnitude_executor::platform::{DeviceRequest, ReleaseRate, SelectionError, select, unusable_reason};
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
        tracing::debug!(
            has_preference = preference.is_some(),
            "selecting serving device from discovered topology"
        );
        let topology = devices.topology();
        let (mode, active) = match preference {
            Some(pref) if pref.mode == DeviceSelectionMode::Custom && !pref.device_ids.is_empty() => {
                let mut resolved = Vec::new();
                for id in &pref.device_ids {
                    if let Some(ex) = topology.executors().iter().find(|ex| {
                        ex.selector().to_string() == id.as_str() && unusable_reason(ex).is_none()
                    }) {
                        let sel = ex.selector();
                        if !resolved.contains(&sel) {
                            resolved.push(sel);
                        }
                    }
                }
                if resolved.is_empty() {
                    // Saved custom IDs no longer match any usable device; fall back safely to automatic.
                    let primary = select(&topology, ExecutionPath::Native, SERVING_REQUEST)?;
                    (DeviceSelectionMode::Automatic, auto_pool(&topology, primary.selector()))
                } else {
                    (DeviceSelectionMode::Custom, resolved)
                }
            }
            _ => {
                let primary = select(&topology, ExecutionPath::Native, SERVING_REQUEST)?;
                (DeviceSelectionMode::Automatic, auto_pool(&topology, primary.selector()))
            }
        };
        let primary = active[0];
        let interconnect = detect_interconnect(&topology, &active);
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
            DeviceSelection::Single(if self.mode == DeviceSelectionMode::Automatic && matches!(self.primary.backend(), seismic::BackendName::Cpu | seismic::BackendName::Vulkan) { DeviceRequest::Automatic } else { self.request() })
        } else {
            match self.mode {
                DeviceSelectionMode::Automatic => DeviceSelection::AutoMesh {
                    backend: (self.primary.backend() != seismic::BackendName::Vulkan).then_some(self.primary.backend()),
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
        serving_policy(),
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
            let structure = assessment_structure(&devices, &serving, None).unwrap();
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
}
