//! Device selection over the Seismic topology (integration spec §5.5).
//!
//! A host either names the device (a backend or an exact selector) or asks
//! for automatic selection. Automatic selection takes backends in the fixed
//! order Metal > CUDA > Vulkan > CPU and uses the first backend that has a
//! usable device. Within a backend, whether automatic or requested by name,
//! a usable discrete GPU comes before every other usable device (an
//! integrated GPU sharing host memory), then Seismic's enumeration order
//! decides. A device is usable when Seismic reports it available (its
//! driver or loader is present and it meets its backend's floor; Seismic
//! discovery is the authority) and its memory backing is established.
//! Automatic Vulkan candidates are GPUs: a software Vulkan device (lavapipe)
//! is never an accelerator, so the native CPU backend is automatic when no
//! accelerator is usable. Selection orders devices by kind only, never by
//! fit or speed. An exact selector resolves exactly that device or fails.

use crate::ExecutionPath;
use seismic::{
    Availability, BackendName, DeviceTopology, DiagnosticSource, Executor, ExecutorKind,
    ExecutorSelector,
};
use std::{fmt, str::FromStr};

/// Which device the host asks the engine to execute on. Its text form is
/// its stable, cross-process encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DeviceRequest {
    /// The automatic rule: first usable device of the first usable backend.
    Automatic,
    /// The first usable device of this backend.
    Backend(BackendName),
    /// Exactly this device.
    Selector(ExecutorSelector),
}

/// The automatic backend order.
pub const AUTOMATIC_BACKEND_ORDER: [BackendName; 4] = [
    BackendName::Metal,
    BackendName::Cuda,
    BackendName::Vulkan,
    BackendName::Cpu,
];

impl fmt::Display for DeviceRequest {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Automatic => formatter.write_str("auto"),
            Self::Backend(backend) => formatter.write_str(backend.as_str()),
            Self::Selector(selector) => write!(formatter, "{selector}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceRequestParseError(String);

impl fmt::Display for DeviceRequestParseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "invalid device `{}`: expected auto, metal, cuda, hip, vulkan, cpu, or an exact selector (host-cpu, metal:<id>, cuda:<uuid>, hip:<uuid>, vulkan:<uuid>)",
            self.0
        )
    }
}

impl std::error::Error for DeviceRequestParseError {}

impl FromStr for DeviceRequest {
    type Err = DeviceRequestParseError;

    /// Parses exactly the [`fmt::Display`] form.
    fn from_str(text: &str) -> Result<Self, Self::Err> {
        if text == "auto" {
            return Ok(Self::Automatic);
        }
        if let Some(backend) = BackendName::parse(text) {
            return Ok(Self::Backend(backend));
        }
        text.parse::<ExecutorSelector>()
            .map(Self::Selector)
            .map_err(|_| DeviceRequestParseError(text.to_owned()))
    }
}

impl serde::Serialize for DeviceRequest {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> serde::Deserialize<'de> for DeviceRequest {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let text = <String as serde::Deserialize>::deserialize(deserializer)?;
        text.parse().map_err(serde::de::Error::custom)
    }
}

/// Why a discovered device cannot be selected, when it cannot. `None` means
/// the device is usable. This is Seismic's own reason (for example a driver
/// below the backend floor), surfaced unchanged.
pub fn unusable_reason(device: &Executor) -> Option<&str> {
    match device.availability() {
        Availability::Unavailable { reason } => Some(reason),
        Availability::Available => None,
    }
}

fn automatic_candidate(device: &Executor) -> bool {
    device.backend() != BackendName::Vulkan || is_gpu(device.kind())
}

fn is_gpu(kind: ExecutorKind) -> bool {
    matches!(
        kind,
        ExecutorKind::IntegratedGpu | ExecutorKind::DiscreteGpu
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectionError {
    /// No usable device matches the request. `evidence` names each matching
    /// device's unusable reason and each relevant backend's discovery
    /// diagnostic.
    NoCandidate {
        path: ExecutionPath,
        request: DeviceRequest,
        evidence: Vec<String>,
    },
}

impl fmt::Display for SelectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NoCandidate {
                path,
                request,
                evidence,
            } => write!(
                formatter,
                "no device matching `{request}` can execute {path}: {}",
                evidence.join("; ")
            ),
        }
    }
}

impl std::error::Error for SelectionError {}

pub fn select(
    topology: &DeviceTopology,
    path: ExecutionPath,
    request: DeviceRequest,
) -> Result<Executor, SelectionError> {
    let backends: &[BackendName] = match request {
        DeviceRequest::Automatic => &AUTOMATIC_BACKEND_ORDER,
        DeviceRequest::Backend(backend) => &[backend],
        DeviceRequest::Selector(selector) => {
            return match topology.resolve(selector) {
                Some(device) => match unusable_reason(device) {
                    None => Ok(device.clone()),
                    Some(reason) => Err(SelectionError::NoCandidate {
                        path,
                        request,
                        evidence: vec![format!(
                            "{} ({}): {reason}",
                            device.selector(),
                            device.name()
                        )],
                    }),
                },
                None => Err(SelectionError::NoCandidate {
                    path,
                    request,
                    evidence: vec![format!("device {selector} was not discovered")],
                }),
            };
        }
    };
    let mut evidence = Vec::new();
    for &backend in backends {
        let candidates = || {
            topology.executors().iter().filter(move |device| {
                device.backend() == backend
                    && (request != DeviceRequest::Automatic || automatic_candidate(device))
            })
        };
        // `min_by_key` keeps the first of equal keys: enumeration order
        // within each kind.
        if let Some(device) = candidates()
            .filter(|device| unusable_reason(device).is_none())
            .min_by_key(|device| device.kind() != ExecutorKind::DiscreteGpu)
        {
            return Ok(device.clone());
        }
        evidence.extend(candidates().filter_map(|device| {
            unusable_reason(device)
                .map(|reason| format!("{} ({}): {reason}", device.selector(), device.name()))
        }));
        evidence.extend(
            topology
                .diagnostics()
                .iter()
                .filter(|diagnostic| diagnostic.source == DiagnosticSource::Backend(backend))
                .map(|diagnostic| format!("{}: {}", backend.as_str(), diagnostic.message)),
        );
    }
    if evidence.is_empty() {
        evidence.push("no matching device was discovered".into());
    }
    Err(SelectionError::NoCandidate {
        path,
        request,
        evidence,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_requests_round_trip_through_their_text_form() {
        for text in [
            "auto",
            "metal",
            "cuda",
            "cpu",
            "host-cpu",
            "metal:00000001000004a5",
            "cuda:00112233-4455-6677-8899-aabbccddeeff",
            "vulkan",
            "vulkan:00112233-4455-6677-8899-aabbccddeeff",
        ] {
            let request: DeviceRequest = text.parse().unwrap();
            assert_eq!(request.to_string(), text);
            let encoded = serde_json::to_string(&request).unwrap();
            assert_eq!(
                serde_json::from_str::<DeviceRequest>(&encoded).unwrap(),
                request
            );
        }
        assert_eq!(
            "metal".parse::<DeviceRequest>(),
            Ok(DeviceRequest::Backend(BackendName::Metal))
        );
        assert_eq!(
            "host-cpu".parse::<DeviceRequest>(),
            Ok(DeviceRequest::Selector(ExecutorSelector::HostCpu))
        );
        assert!("gpu".parse::<DeviceRequest>().is_err());
    }

    /// The automatic rule over the live topology: a usable device of the
    /// first backend (in the fixed order) that has one, discrete when that
    /// backend has a usable discrete GPU. The host CPU is always usable, so
    /// automatic selection always succeeds.
    #[test]
    fn automatic_selection_takes_a_usable_device_of_the_first_usable_backend() {
        let catalog = seismic::Inventory::discover(&[], seismic::ProgramStore::user()).unwrap();
        let topology = catalog.topology();
        let usable = |backend| {
            topology.executors().iter().filter(move |device| {
                device.backend() == backend
                    && automatic_candidate(device)
                    && unusable_reason(device).is_none()
            })
        };
        let backend = AUTOMATIC_BACKEND_ORDER
            .into_iter()
            .find(|&backend| usable(backend).next().is_some())
            .expect("the host CPU is usable");
        let selected = select(&topology, ExecutionPath::Native, DeviceRequest::Automatic).unwrap();
        assert!(usable(backend).any(|device| device.selector() == selected.selector()));
        if usable(backend).any(|device| device.kind() == ExecutorKind::DiscreteGpu) {
            assert_eq!(selected.kind(), ExecutorKind::DiscreteGpu);
        }
    }

    /// A Ryzen iGPU enumerated before an RTX 4070, both on Vulkan, and no
    /// CUDA: automatic and Vulkan requests both take the discrete GPU.
    #[test]
    fn a_usable_discrete_gpu_comes_before_an_integrated_gpu_enumerated_first() {
        let topology = seismic::fixtures::recorded::ryzen_igpu_and_rtx4070();
        let vulkan = topology
            .executors()
            .iter()
            .filter(|device| device.backend() == BackendName::Vulkan)
            .map(|device| device.kind())
            .collect::<Vec<_>>();
        assert_eq!(
            vulkan,
            [ExecutorKind::IntegratedGpu, ExecutorKind::DiscreteGpu],
            "the iGPU is enumerated first"
        );
        assert!(
            topology
                .executors()
                .iter()
                .all(|device| device.backend() != BackendName::Cuda),
            "CUDA has no device"
        );
        for request in [
            DeviceRequest::Automatic,
            DeviceRequest::Backend(BackendName::Vulkan),
        ] {
            let selected = select(&topology, ExecutionPath::Native, request).unwrap();
            assert_eq!(selected.backend(), BackendName::Vulkan, "{request}");
            assert_eq!(selected.kind(), ExecutorKind::DiscreteGpu, "{request}");
            assert_eq!(selected.name(), "NVIDIA GeForce RTX 4070", "{request}");
        }
    }

    /// The integrated GPU stays selectable: by its exact selector.
    #[test]
    fn an_integrated_gpu_is_selected_by_its_exact_selector() {
        let topology = seismic::fixtures::recorded::ryzen_igpu_and_rtx4070();
        let igpu = topology
            .executors()
            .iter()
            .find(|device| device.kind() == ExecutorKind::IntegratedGpu)
            .unwrap();
        let selected = select(
            &topology,
            ExecutionPath::Native,
            DeviceRequest::Selector(igpu.selector()),
        )
        .unwrap();
        assert_eq!(selected.selector(), igpu.selector());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn automatic_selection_prefers_metal_on_apple_silicon() {
        let catalog = seismic::Inventory::discover(&[], seismic::ProgramStore::user()).unwrap();
        let selected = select(
            &catalog.topology(),
            ExecutionPath::Native,
            DeviceRequest::Automatic,
        )
        .unwrap();
        assert_eq!(selected.backend(), BackendName::Metal);
    }

    /// A software Vulkan device is never an automatic candidate.
    #[test]
    fn automatic_selection_leaves_software_vulkan_devices_out() {
        let catalog = seismic::Inventory::discover(&[], seismic::ProgramStore::user()).unwrap();
        let topology = catalog.topology();
        for device in topology
            .executors()
            .iter()
            .filter(|device| device.backend() == BackendName::Vulkan)
        {
            assert_eq!(automatic_candidate(device), is_gpu(device.kind()));
        }
    }

    /// Vulkan is not built on macOS.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_vulkan_request_is_refused_with_the_missing_runtime() {
        let catalog = seismic::Inventory::discover(&[], seismic::ProgramStore::user()).unwrap();
        let request: DeviceRequest = "vulkan".parse().unwrap();
        assert_eq!(
            select(&catalog.topology(), ExecutionPath::Native, request),
            Err(SelectionError::NoCandidate {
                path: ExecutionPath::Native,
                request: DeviceRequest::Backend(BackendName::Vulkan),
                evidence: vec!["vulkan: this build has no Vulkan runtime".into()],
            })
        );
    }

    #[test]
    fn explicit_backend_and_selector_requests_select_exactly_that_device() {
        let catalog = seismic::Inventory::discover(&[], seismic::ProgramStore::user()).unwrap();
        let topology = catalog.topology();
        for device in topology
            .executors()
            .iter()
            .filter(|device| unusable_reason(device).is_none())
        {
            let selected = select(
                &topology,
                ExecutionPath::Native,
                DeviceRequest::Selector(device.selector()),
            )
            .unwrap();
            assert_eq!(selected.selector(), device.selector());
            let by_backend = select(
                &topology,
                ExecutionPath::Native,
                DeviceRequest::Backend(device.backend()),
            )
            .unwrap();
            assert_eq!(by_backend.backend(), device.backend());
        }
        let missing = ExecutorSelector::Metal { registry_id: 0 };
        assert!(matches!(
            select(
                &topology,
                ExecutionPath::Native,
                DeviceRequest::Selector(missing)
            ),
            Err(SelectionError::NoCandidate { .. })
        ));
    }

    /// When CUDA admission fails at discovery (for example NVRTC unavailable,
    /// driver too old for PTX forward-compatibility, or unsupported
    /// architecture), automatic selection falls back cleanly to Vulkan on the
    /// same GPU (both discrete and unified-memory), while explicit `cuda`
    /// requests fail with CUDA's typed admission reason and healthy CUDA
    /// setups continue selecting CUDA.
    #[test]
    fn automatic_selection_falls_back_from_unadmitted_cuda_to_vulkan() {
        let reason = "NVIDIA GPU: architecture sm_110 is not supported by the loaded NVRTC";

        for (label, mut reports, expected_kind) in [
            ("discrete rtx3090", seismic::fixtures::rtx3090(), ExecutorKind::DiscreteGpu),
            ("unified gb10", seismic::fixtures::gb10(), ExecutorKind::IntegratedGpu),
        ] {
            // Healthy CUDA still wins over Vulkan.
            let healthy = seismic::fixtures::topology(&reports);
            let selected = select(&healthy, ExecutionPath::Native, DeviceRequest::Automatic)
                .expect("healthy CUDA selects");
            assert_eq!(selected.backend(), BackendName::Cuda, "{label}: healthy CUDA must win");

            // When CUDA admission fails, automatic selection falls back to Vulkan.
            reports.cuda[0].admission = Err(reason.to_owned());
            let fallback = seismic::fixtures::topology(&reports);
            seismic::fixtures::assert_consistent(&fallback);

            let auto = select(&fallback, ExecutionPath::Native, DeviceRequest::Automatic)
                .expect("automatic selection must fall back to Vulkan");
            assert_eq!(auto.backend(), BackendName::Vulkan, "{label}: expected Vulkan fallback");
            assert_eq!(auto.kind(), expected_kind, "{label}: preserved GPU kind");

            // Explicit CUDA request is NOT silently redirected to Vulkan; it
            // surfaces CUDA's exact typed unavailability reason.
            let cuda_err = select(
                &fallback,
                ExecutionPath::Native,
                DeviceRequest::Backend(BackendName::Cuda),
            )
            .unwrap_err();
            assert!(
                matches!(&cuda_err, SelectionError::NoCandidate { evidence, .. } if evidence.iter().any(|item| item.contains(reason))),
                "{label}: explicit CUDA request must report typed reason, got {cuda_err:?}"
            );
        }
    }

    /// Issue #458: when a ZLUDA shim exposes an AMD GPU as a CUDA device whose
    /// driver rejects CUDA graphs (`CUDA_ERROR_NOT_SUPPORTED` 801 on
    /// `cuGraphAddKernelNode_v2`), discovery rejects CUDA admission and
    /// `DeviceRequest::Automatic` falls back cleanly to the Vulkan GPU while an
    /// explicit `cuda` request surfaces the exact graph-support error.
    #[test]
    fn automatic_selection_falls_back_from_zluda_without_cuda_graphs_to_vulkan() {
        let reason = "AMD Radeon 780M Graphics [ZLUDA]: CUDA driver does not support required \
                      CUDA graph operations (CUDA kernel graph node: operation not supported (801))";
        let mut reports = seismic::fixtures::gb10();
        reports.cuda[0].name = "AMD Radeon 780M Graphics [ZLUDA]".into();
        reports.cuda[0].uuid = [0; 16];
        reports.cuda[0].admission = Err(reason.to_owned());
        reports.vulkan[0].name = "AMD Radeon 780M Graphics".into();

        let topology = seismic::fixtures::topology(&reports);
        seismic::fixtures::assert_consistent(&topology);

        let auto = select(&topology, ExecutionPath::Native, DeviceRequest::Automatic)
            .expect("automatic selection must skip ZLUDA and select Vulkan");
        assert_eq!(auto.backend(), BackendName::Vulkan);
        assert_eq!(auto.name(), "AMD Radeon 780M Graphics");

        let explicit_cuda = select(
            &topology,
            ExecutionPath::Native,
            DeviceRequest::Backend(BackendName::Cuda),
        )
        .unwrap_err();
        assert!(
            matches!(
                &explicit_cuda,
                SelectionError::NoCandidate { evidence, .. }
                    if evidence.iter().any(|item| item.contains("801") && item.contains("CUDA graph operations"))
            ),
            "explicit CUDA request must report ZLUDA graph error, got {explicit_cuda:?}"
        );
    }
}
