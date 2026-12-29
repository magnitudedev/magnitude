//! Backend-neutral model inventory contracts.

use std::path::PathBuf;

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use serde::{Deserialize, Serialize};

pub use schema::{
    ContentIdentity, DeviceSelectionMode, DownloadFailure, DownloadStage, ExecutionBackend,
    HardwareAccessPath, HardwareBackendDiagnostic, HardwareDeviceId, HardwareDeviceKind,
    HardwareDeviceMemory, HardwareDeviceSelection, HardwareDiagnosticSource, HardwareExecutor,
    HardwareExecutorAvailability, HardwareFormFactor, HardwareGrant, HardwareHostRam,
    HardwareInterconnect, HardwareMachineIdentity, HardwareMemoryLimits, HardwarePhysicalDevice,
    HardwarePhysicalDeviceId, HardwareReportedBy, HardwareSnapshot, HardwareStore,
    HardwareStoreMemoryLimit, HardwareTransferPath, HardwareVolume, HardwareVolumeRole,
    HuggingFaceAccess,
    HuggingFaceBaseRelation, HuggingFaceCredential, HuggingFaceModelBase,
    HuggingFaceModelSearchRequest, HuggingFaceModelSearchResult, HuggingFaceModelSearchResults,
    HuggingFaceRecommendedVersion, HuggingFaceRepositoryCheck, HuggingFaceRepositoryCheckRequest,
    HuggingFaceRepositoryFile, HuggingFaceRepositoryRequest, HuggingFaceRepositorySnapshot,
    MemoryDomainId, SetHardwareDevicesRequest,
};

/// The inventory contract types, in a module of their own for the lint their
/// derived schemas need.
mod schema {
    #![cfg_attr(
        feature = "openapi",
        allow(
            clippy::large_stack_frames,
            reason = "utoipa's derived `ToSchema::schema` builds a whole type's schema in one generated frame, which this module cannot split; it runs only as the OpenAPI document is built"
        )
    )]

    use super::*;

    /// Stable identity of one store, a place bytes live: `system` for host RAM, otherwise the
    /// store's own identity (a device's memory by its physical device).
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(transparent)]
    pub struct MemoryDomainId(pub(super) String);

    /// Stable cross-process identity of one execution device: the serialized Seismic device
    /// selector (for example `metal:<registry-id>`, `cuda:<uuid>`, `vulkan:<uuid>`, `host-cpu`).
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(transparent)]
    pub struct HardwareDeviceId(pub(super) String);

    /// Stable cross-process identity of one piece of hardware: the serialized Seismic physical
    /// identity (`host`, `registry:<id>` or `uuid:<uuid>`), which every executor viewing it shares.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(transparent)]
    pub struct HardwarePhysicalDeviceId(pub(super) String);

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
    pub enum ContentIdentity {
        Sha256 { value: String },
        GitOid { value: String },
        Xet { value: String },
        FileIdentity { value: String },
        Unknown,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum DownloadStage {
        Queued,
        Resolving,
        CheckingSpace,
        Downloading,
        Verifying,
        Publishing,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum HardwareDeviceKind {
        Cpu,
        Gpu,
        IntegratedGpu,
        Accelerator,
        Unknown,
    }

    /// One backend's handle on a physical device.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwareExecutor {
        pub id: HardwareDeviceId,
        pub backend: ExecutionBackend,
        pub name: String,
        pub description: String,
        /// The access paths device storage is allocated from, in order.
        pub device_placement: Vec<u32>,
        /// The access paths upload storage is allocated from, in order.
        pub upload_placement: Vec<u32>,
        pub availability: HardwareExecutorAvailability,
    }

    /// Whether an executor can run: with its device placement's stable fit, or
    /// the reason it cannot.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
    pub enum HardwareExecutorAvailability {
        Available { stable_capacity_bytes: u64 },
        Unavailable { reason: String },
    }

    /// An execution backend compiled into the inference engine.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum ExecutionBackend {
        Cpu,
        Metal,
        Cuda,
        Vulkan,
    }

    /// One piece of hardware, with every executor that views it.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwarePhysicalDevice {
        pub id: HardwarePhysicalDeviceId,
        pub kind: HardwareDeviceKind,
        pub executors: Vec<HardwareExecutor>,
    }

    /// Configured memory limit for one store (host RAM / unified memory, or a GPU's VRAM).
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HardwareStoreMemoryLimit {
        /// Hard ceiling on bytes Magnitude itself may hold in this store.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub max_bytes: Option<u64>,
        /// Minimum bytes kept free in this store for OS / other workloads.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub reserve_bytes: Option<u64>,
    }

    impl HardwareStoreMemoryLimit {
        #[must_use]
        pub const fn is_empty(self) -> bool {
            self.max_bytes.is_none() && self.reserve_bytes.is_none()
        }
    }

    /// Configured RAM and VRAM limits across the inference host's memory stores.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HardwareMemoryLimits {
        /// System RAM (or unified memory on Apple Silicon / APUs).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub host: Option<HardwareStoreMemoryLimit>,
        /// Default limit for discrete GPUs unless overridden in `devices`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub vram: Option<HardwareStoreMemoryLimit>,
        /// Per-physical-GPU overrides keyed by backend-independent physical ID
        /// (`uuid:...` / `registry:...`). Replaces `vram` for that GPU.
        #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
        pub devices: std::collections::BTreeMap<String, HardwareStoreMemoryLimit>,
    }

    /// A place bytes live, and what the service plans against in it.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwareStore {
        pub id: MemoryDomainId,
        pub total_capacity_bytes: u64,
        /// The interface that reported the capacity.
        pub capacity_basis: HardwareReportedBy,
        /// The capacity within OS/cgroup process limits and configured memory limits.
        pub allocation_capacity_bytes: u64,
        /// True when an OS, cgroup, or job limit caps this store below physical
        /// `total_capacity_bytes` (independent of user-configured limits).
        #[serde(default)]
        pub os_limited: bool,
        /// OS/cgroup-capped store capacity when `os_limited` is true (before
        /// applying user-configured memory limits).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub os_capacity_bytes: Option<u64>,
        /// Active user-configured limit governing this store, when any.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub configured_limit: Option<HardwareStoreMemoryLimit>,
    }

    /// Host RAM, memory the OS manages, with what the OS reports of it.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwareHostRam {
        pub store: HardwareStore,
        /// What the OS can give this process within its binding scope (the
        /// host, or the limit that binds): free pages above its target, clean
        /// file cache and reclaimable cold pages.
        pub current_free_bytes: u64,
    }

    /// What the service keeps on a volume.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum HardwareVolumeRole {
        ModelStore,
        KernelCache,
    }

    /// A volume, with the space the OS reports available to this process and what the service
    /// keeps on it.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwareVolume {
        pub store: HardwareStore,
        pub current_free_bytes: u64,
        pub roles: Vec<HardwareVolumeRole>,
    }

    /// Memory the OS does not manage, owned by one physical device. Its headroom
    /// is what opened executors leave, which only a resident worker reads.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwareDeviceMemory {
        pub physical_device_id: HardwarePhysicalDeviceId,
        pub store: HardwareStore,
        pub current_free_bytes: Option<u64>,
    }

    /// The interface, and the figure of it, a reported value comes from.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum HardwareReportedBy {
        LinuxMemTotal,
        MacOsMemsize,
        WindowsTotalPhys,
        LinuxMemAvailable,
        MachMovablePages,
        MacOsFreePages,
        WindowsPhysicalAndCommit,
        CpuAddressSpace,
        MetalMaxBufferLength,
        MetalRecommendedWorkingSet,
        MetalWorkingSetUnallocated,
        CudaTotalMemory,
        CudaUsableMemory,
        CudaFree,
        VulkanHeap,
        VulkanHeapBudget,
        VulkanHeaps,
        VulkanHeapsBeyondDedicated,
        VulkanMaxAllocation,
        CudaTotalBeyondDedicated,
        MetalWorkingSetBeyondDedicated,
        DxgiDedicatedMemory,
        LinuxSysfsCache,
        MacOsSysctlCache,
        WindowsProcessorCache,
        CudaL2Cache,
        FilesystemSize,
        FilesystemAvailable,
    }

    /// An executor reading and writing a store directly, under its grant.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwareAccessPath {
        /// Index in this snapshot's access paths; placements reference this index.
        pub id: u32,
        pub executor: HardwareDeviceId,
        pub store: MemoryDomainId,
        pub grant: Option<HardwareGrant>,
    }

    /// What an executor's driver lets this process place along one path.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwareGrant {
        pub bytes: u64,
        /// The interface that reported the grant.
        pub basis: HardwareReportedBy,
        /// What is left of the grant, where a reading without an opened
        /// executor reports it.
        pub remaining_bytes: Option<u64>,
    }

    /// Physical GPU-to-GPU interconnect fabric.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum HardwareInterconnect {
        NvLink,
        PcieP2p,
        Pcie,
    }

    /// How the inference service chooses which GPUs to serve models on.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum DeviceSelectionMode {
        #[default]
        Automatic,
        Custom,
    }

    /// Current active device selection on the inference host.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HardwareDeviceSelection {
        pub mode: DeviceSelectionMode,
        pub device_ids: Vec<HardwareDeviceId>,
    }

    /// Request to update the inference host's active GPU selection without restarting.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct SetHardwareDevicesRequest {
        pub mode: DeviceSelectionMode,
        #[serde(default)]
        pub device_ids: Vec<HardwareDeviceId>,
    }

    /// Bytes moved between two stores by an executor's copy mechanism.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwareTransferPath {
        pub from: MemoryDomainId,
        pub to: MemoryDomainId,
        pub executor: HardwareDeviceId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub interconnect: Option<HardwareInterconnect>,
    }

    /// The machine's maker and model, as its firmware names them; a snapshot has none where its
    /// firmware does not name both.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwareMachineIdentity {
        pub manufacturer: String,
        pub model: String,
        pub family: Option<String>,
        pub version: Option<String>,
    }

    /// The machine's enclosure, from its firmware's chassis type.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum HardwareFormFactor {
        Portable,
        Desktop,
        AllInOne,
        MiniPc,
        Server,
        Unknown,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwareSnapshot {
        pub captured_at: u64,
        pub platform: String,
        pub architecture: String,
        /// What people call the machine: macOS's marketing name, elsewhere its model.
        #[serde(default)]
        pub system_product_name: Option<String>,
        pub machine_identity: Option<HardwareMachineIdentity>,
        pub form_factor: HardwareFormFactor,
        pub cpu_model: Option<String>,
        /// The chip's cores of every kind, as the host's processor topology reports them, whatever
        /// this process may run on: what identifies the chip's variant. A virtual machine's are its
        /// hypervisor's virtual cores.
        pub chip_cores: usize,
        /// The host's logical CPUs (hardware threads) in that topology: a VM's vCPUs.
        pub logical_cpus: usize,
        /// The cores the engine's CPU pool runs on: the performance cores this process may run
        /// on, under its CPU quota, one thread each.
        pub cpu_pool_cores: usize,
        /// Engine build identity: engine version plus kernel bundle identity.
        pub native_build: String,
        /// Backends that discovery could not enumerate on this machine, with the engine's own reason,
        /// for example an absent driver or a backend this build lacks. Empty when every backend
        /// enumerated.
        #[serde(default)]
        pub backend_diagnostics: Vec<HardwareBackendDiagnostic>,
        pub topology_fingerprint: String,
        pub physical_devices: Vec<HardwarePhysicalDevice>,
        /// The primary serving device (rank 0 for multi-GPU selection).
        pub selected_executor: HardwareDeviceId,
        /// All active serving devices in rank order (`[selected_executor]` for single-device,
        /// all participating GPUs for multi-GPU selection).
        #[serde(default)]
        pub selected_executors: Vec<HardwareDeviceId>,
        /// Whether the service automatically pools compatible GPUs or uses a custom subset.
        #[serde(default)]
        pub device_selection_mode: DeviceSelectionMode,
        /// Strongest GPU-to-GPU interconnect across the active GPUs when multiple GPUs are selected.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub interconnect: Option<HardwareInterconnect>,
        /// Memory the OS manages; every machine has it.
        pub host_ram: HardwareHostRam,
        pub device_memory: Vec<HardwareDeviceMemory>,
        /// The filesystems of the model store and the kernel cache, each tagged with its roles.
        pub volumes: Vec<HardwareVolume>,
        pub access_paths: Vec<HardwareAccessPath>,
        pub transfer_paths: Vec<HardwareTransferPath>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    pub struct HardwareBackendDiagnostic {
        pub source: HardwareDiagnosticSource,
        pub message: String,
    }

    /// What a discovery diagnostic is about: one backend's enumeration, the OS's
    /// adapter interface (DXGI), or the host's memory limits.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
    pub enum HardwareDiagnosticSource {
        Backend { backend: ExecutionBackend },
        Adapters,
        Host,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HuggingFaceModelSearchRequest {
        pub query: String,
        pub limit: u32,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub cursor: Option<String>,
    }

    /// How a repository derives from its base model, as the Hub's `baseModels` states it; `unknown`
    /// when only its GGUF names the base.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "snake_case")]
    pub enum HuggingFaceBaseRelation {
        Quantized,
        Finetune,
        Merge,
        Adapter,
        Unknown,
    }

    /// The model a repository derives from.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HuggingFaceModelBase {
        pub repository: String,
        pub relation: HuggingFaceBaseRelation,
    }

    /// A repository's recommended version, chosen and assessed as candidate inspection chooses and
    /// assesses it. `download_bytes` is what adding it downloads, its projector included; zero when it
    /// is already on this computer.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HuggingFaceRecommendedVersion {
        pub label: String,
        pub model_id: crate::models::ModelId,
        pub size_bytes: u64,
        pub download_bytes: u64,
        pub assessment: crate::models::ModelAssessment,
    }

    /// One repository as the Hub lists it, before any of its files is read. `architecture` is the
    /// Hub's, from the GGUF it describes the repository by. `developer` is told by the repository's
    /// name. `version_count` is how many GGUFs the repository's file list offers (split shards counted
    /// once, projectors excluded), approximate since drafters are not told apart. `base` is the Hub's
    /// `baseModels`. What the repository holds on this machine is its check
    /// (`HuggingFaceRepositoryCheck`).
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HuggingFaceModelSearchResult {
        pub repository: String,
        pub commit: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub last_modified: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub downloads: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub likes: Option<u64>,
        pub gated: bool,
        pub private: bool,
        pub tags: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub architecture: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub developer: Option<crate::models::ModelDeveloper>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false, minimum = 1))]
        pub version_count: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub base: Option<HuggingFaceModelBase>,
    }

    /// A listed repository to check: what the search listed it as. `architecture` is the Hub's,
    /// which decides only when the repository's model file can't be read; `restricted` is whether the
    /// listing is gated or private, so its reads are kept for the credential that made them;
    /// `background` marks idle prewarming checks that must yield to interactive and catalog work.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HuggingFaceRepositoryCheckRequest {
        pub repository: String,
        pub commit: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub architecture: Option<String>,
        pub restricted: bool,
        #[serde(default)]
        pub background: bool,
    }

    /// What a listed repository holds on this machine, from its model file's header and the version
    /// candidate inspection would recommend. `NotAModel` is a repository of drafters or projectors
    /// alone: nothing in it is offered. For a `Model`, `unsupported` is empty when the engine runs it;
    /// `architecture` is its header's, absent when the header couldn't be read; `variant_of` is the
    /// catalog model whose shape fingerprint it has; `base` is the Hub's `baseModels`, else its model
    /// file's `general.base_model.*`; `recommended` is the version inspection recommends, absent when
    /// the versions couldn't be assessed in time.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase", deny_unknown_fields)]
    pub enum HuggingFaceRepositoryCheck {
        NotAModel,
        #[serde(rename_all = "camelCase")]
        Model {
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            architecture: Option<String>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            variant_of: Option<crate::models::ModelId>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            developer: Option<crate::models::ModelDeveloper>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            base: Option<HuggingFaceModelBase>,
            unsupported: Vec<crate::models::UnsupportedReason>,
            #[serde(default, skip_serializing_if = "Option::is_none")]
            #[cfg_attr(feature = "openapi", schema(nullable = false))]
            recommended: Option<HuggingFaceRecommendedVersion>,
        },
    }

    /// One page of the Hub's results, most downloaded first; catalog repositories excluded. `next_cursor` requests the page after it, absent on the last.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HuggingFaceModelSearchResults {
        pub results: Vec<HuggingFaceModelSearchResult>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub next_cursor: Option<String>,
    }

    /// The Hugging Face token presented on every later Hub request; without one, Hub requests are
    /// anonymous. It is write-only: no response carries it.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HuggingFaceCredential {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub token: Option<String>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HuggingFaceRepositoryRequest {
        pub repository: String,
        pub revision: String,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HuggingFaceRepositoryFile {
        #[cfg_attr(feature = "openapi", schema(value_type = String))]
        pub path: PathBuf,
        pub size_bytes: u64,
        pub content: ContentIdentity,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(rename_all = "camelCase", deny_unknown_fields)]
    pub struct HuggingFaceRepositorySnapshot {
        pub repository: String,
        pub commit: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub last_modified: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub downloads: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub likes: Option<u64>,
        pub gated: bool,
        pub private: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub license: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "openapi", schema(nullable = false))]
        pub license_url: Option<String>,
        pub base_models: Vec<String>,
        pub tags: Vec<String>,
        pub gguf_files: Vec<HuggingFaceRepositoryFile>,
    }

    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
    #[serde(tag = "_tag", rename_all = "PascalCase")]
    pub enum DownloadFailure {
        Interrupted,
        #[serde(rename_all = "camelCase")]
        InsufficientDiskSpace {
            required_bytes: u64,
            available_bytes: u64,
        },
        #[serde(rename_all = "camelCase")]
        SourceUnavailable,
        NetworkUnavailable,
        ProxyAuthenticationRequired,
        LocalStorageFailure,
        CorruptDownload,
        #[serde(rename_all = "camelCase")]
        HuggingFaceAccessRequired {
            access: HuggingFaceAccess,
        },
        /// The model source refused access for a non-gated reason (such as a regional
        /// restriction), carrying the source's refusal message.
        #[serde(rename_all = "camelCase")]
        SourceAccessRefused {
            message: String,
        },
        #[serde(rename_all = "camelCase")]
        Internal {
            message: String,
        },
    }

    /// What Hugging Face needs before it serves a refused repository's files: a signed-in account
    /// (no token, or one it rejected), or that the signed-in account accept the repository's terms.
    #[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    pub enum HuggingFaceAccess {
        SignIn,
        AcceptTerms,
    }
}

impl MemoryDomainId {
    const SYSTEM: &'static str = "system";

    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    #[must_use]
    pub fn system() -> Self {
        Self(Self::SYSTEM.to_owned())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }

    #[must_use]
    pub fn is_system(&self) -> bool {
        self.0 == Self::SYSTEM
    }
}

impl std::fmt::Display for MemoryDomainId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}

impl HardwareDeviceId {
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for HardwareDeviceId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}

impl HardwarePhysicalDeviceId {
    #[must_use]
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for HardwarePhysicalDeviceId {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.0.fmt(formatter)
    }
}

/// Source-scoped identity of one runnable model at one local location.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct InventoryEntryId(pub String);

/// Content-derived identity shared by equivalent models at different locations.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ContentId(pub String);

impl InventoryEntryId {
    pub fn parse(value: impl Into<String>) -> Result<Self, InventoryError> {
        let value = value.into();
        validate_prefixed_digest(&value, "mdl_")?;
        Ok(Self(value))
    }
}

impl ContentId {
    pub fn parse(value: impl Into<String>) -> Result<Self, InventoryError> {
        let value = value.into();
        validate_prefixed_digest(&value, "content_")?;
        Ok(Self(value))
    }
}

fn validate_prefixed_digest(value: &str, prefix: &str) -> Result<(), InventoryError> {
    let Some(digest) = value.strip_prefix(prefix) else {
        return Err(InventoryError::InvalidId(value.to_owned()));
    };
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return Err(InventoryError::InvalidId(value.to_owned()));
    }
    Ok(())
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ComponentRole {
    Weights,
    Shard,
    Projector,
    Auxiliary,
    Draft,
    Mtp,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelComponent {
    pub path: PathBuf,
    pub role: ComponentRole,
    pub size_bytes: u64,
    pub content: ContentIdentity,
    pub shard_index: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relationship: Option<ComponentRelationship>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ComponentRelationship {
    ProjectorFor {
        projector: PathBuf,
        model: PathBuf,
    },
    DraftFor {
        draft: PathBuf,
        model: PathBuf,
        method: crate::models::SpeculativeMethod,
    },
    MtpFor {
        mtp: PathBuf,
        model: PathBuf,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum Integrity {
    Verified { method: String },
    Unverified { reason: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelSource {
    HuggingFace {
        repository: String,
        requested_revision: String,
        commit: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        metadata: Option<Box<HubMetadata>>,
    },
    Local {
        declared_by: LocalDeclaration,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LocalDeclaration {
    Configuration,
    Discovery,
    ActiveProcess,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
pub struct HubMetadata {
    pub access: Option<String>,
    pub author: Option<String>,
    pub license: Option<String>,
    pub pipeline_tag: Option<String>,
    pub library_name: Option<String>,
    pub tags: Vec<String>,
    pub downloads: Option<u64>,
    pub likes: Option<u64>,
    pub last_modified: Option<String>,
}

/// Where an observed model's files are. `External` is a read-only location other than the Hugging
/// Face cache, or an imported file; its component paths are relative to `root`, which bounds them.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelLocation {
    MagnitudeCache {
        components: Vec<ModelComponent>,
        total_bytes: u64,
        integrity: Integrity,
    },
    HuggingFaceCache {
        owner: HubCacheOwner,
        cache_root: PathBuf,
        repository: String,
        commit: String,
        components: Vec<ModelComponent>,
        total_bytes: u64,
        integrity: Integrity,
    },
    Directory {
        source_id: String,
        root: PathBuf,
        components: Vec<ModelComponent>,
        total_bytes: u64,
        integrity: Integrity,
    },
    File {
        path: PathBuf,
        component: ModelComponent,
        integrity: Integrity,
    },
    External {
        origin: ExternalOrigin,
        root: PathBuf,
        components: Vec<ModelComponent>,
        total_bytes: u64,
        integrity: Integrity,
    },
}

/// The application whose cache holds a Hugging Face hub layout: the shared Hugging Face cache, or
/// llama.cpp's own cache, which current llama.cpp writes in the same layout under `LLAMA_CACHE`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HubCacheOwner {
    HuggingFace,
    LlamaCpp,
}

/// Which read-only location an external file was observed in, with the Hugging Face file it is
/// known to be when the location's layout or manifest says so.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExternalOrigin {
    LmStudio { hub: Option<HubFile> },
    LlamaCpp { hub: Option<HubFile> },
    Ollama { name: String, hub: Option<HubFile> },
    Folder,
}

/// A repository-relative GGUF file on the Hugging Face Hub.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct HubFile {
    pub repository: String,
    pub selector: String,
}

impl ModelLocation {
    pub fn components(&self) -> &[ModelComponent] {
        match self {
            Self::MagnitudeCache { components, .. }
            | Self::HuggingFaceCache { components, .. }
            | Self::Directory { components, .. }
            | Self::External { components, .. } => components,
            Self::File { component, .. } => std::slice::from_ref(component),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelAvailability {
    Downloading {
        operation_id: String,
        stage: DownloadStage,
        completed_bytes: u64,
        total_bytes: u64,
        current_component: Option<PathBuf>,
        started_at: u64,
        updated_at: u64,
    },
    Interrupted {
        completed_bytes: u64,
        total_bytes: u64,
        resumable: bool,
        failure: DownloadFailure,
        updated_at: u64,
    },
    Available {
        ready_at: u64,
    },
    InvalidArtifact {
        detected_at: u64,
        code: String,
        message: String,
    },
    IncompatibleArtifact {
        detected_at: u64,
        code: String,
        message: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
// This is a wire contract: introducing a nested payload solely to equalize in-memory variant
// sizes would make the serialized shape less direct for every API consumer.
#[allow(clippy::large_enum_variant)]
pub enum InventoryProperties {
    Pending,
    Unavailable {
        reason: String,
    },
    Inspected {
        architecture: Option<String>,
        quantization: Option<String>,
        quantization_name: Option<String>,
        parameter_count: Option<u64>,
        active_parameter_count: Option<u64>,
        training_context_length: Option<u32>,
        nextn_predict_layers: Option<u32>,
        tokenizer: Option<String>,
        base_models: Vec<String>,
        evidence_fingerprint: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPreviewSource {
    pub repository: String,
    pub revision: String,
    /// Ordered shard paths for the primary GGUF component (1 element for an unsplit GGUF).
    pub shards: Vec<PathBuf>,
    pub additional_components: Vec<ModelPreviewComponentSource>,
}

impl ModelPreviewSource {
    #[must_use]
    pub fn primary_gguf(&self) -> Option<&std::path::Path> {
        self.shards.first().map(PathBuf::as_path)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelPreviewComponentSource {
    pub path: PathBuf,
    pub role: ModelPreviewComponentRole,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelPreviewComponentRole {
    Projector,
    Draft {
        method: crate::models::SpeculativeMethod,
    },
    Mtp,
}

impl ModelPreviewComponentRole {
    #[must_use]
    pub fn component_role(&self) -> ComponentRole {
        match self {
            Self::Projector => ComponentRole::Projector,
            Self::Draft { .. } => ComponentRole::Draft,
            Self::Mtp => ComponentRole::Mtp,
        }
    }
}

impl HuggingFaceRepositoryCheck {
    /// Whether the check found what the repository is: not a model, or a model that doesn't run
    /// or whose recommended version was found. An incomplete check is one whose reads or
    /// assessments failed or ran out of time.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        match self {
            Self::NotAModel => true,
            Self::Model { unsupported, recommended, .. } => !unsupported.is_empty() || recommended.is_some(),
        }
    }
}

impl std::fmt::Debug for HuggingFaceCredential {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("HuggingFaceCredential")
            .field("token", &self.token.as_ref().map(|_| "***"))
            .finish()
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InventoryModel {
    pub id: InventoryEntryId,
    pub content_id: ContentId,
    pub created: u64,
    pub name: String,
    pub supported_parameters: Vec<String>,
    pub availability: ModelAvailability,
    pub source: ModelSource,
    pub location: ModelLocation,
    pub properties: InventoryProperties,
    pub operations: Vec<ModelOperation>,
    pub updated_at: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedModel {
    pub model: InventoryModel,
    pub components: Vec<ResolvedComponent>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedComponent {
    pub path: PathBuf,
    pub role: ComponentRole,
    pub shard_index: Option<u32>,
    pub relationship: Option<ComponentRelationship>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelOperation {
    Load,
    Unload,
    Delete,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ModelDownloadEvent {
    Resolving {
        operation_id: String,
        repository: String,
        revision: String,
    },
    CheckingSpace {
        operation_id: String,
        model_id: InventoryEntryId,
        required_bytes: u64,
        available_bytes: u64,
        completed_bytes: u64,
        total_bytes: u64,
    },
    Progress {
        operation_id: String,
        model_id: InventoryEntryId,
        stage: DownloadStage,
        completed_bytes: u64,
        total_bytes: u64,
        file: DownloadFileProgress,
        bytes_per_second: Option<f64>,
        resumed_from_bytes: u64,
    },
    Ready {
        operation_id: String,
        model: Box<InventoryModel>,
    },
    Cancelled {
        operation_id: String,
        model_id: Option<InventoryEntryId>,
        completed_bytes: u64,
        total_bytes: u64,
    },
    Failed {
        operation_id: String,
        model_id: Option<InventoryEntryId>,
        error: DownloadFailure,
        completed_bytes: u64,
        total_bytes: u64,
        resumable: bool,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DownloadFileProgress {
    pub path: PathBuf,
    pub completed_bytes: u64,
    pub total_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DeletePlan {
    pub model_id: InventoryEntryId,
    pub supported: bool,
    pub reason: Option<String>,
    pub reclaimable_bytes: u64,
    pub retained_shared_bytes: u64,
    pub paths: Vec<PathBuf>,
}

pub type DownloadEventStream = BoxStream<'static, ModelDownloadEvent>;

/// Model inventory boundary consumed by the HTTP API and server composition root.
pub trait ModelInventory: Send + Sync + 'static {
    fn list(&self) -> BoxFuture<'_, Result<Vec<InventoryModel>, InventoryError>>;
    fn get(&self, id: &InventoryEntryId) -> BoxFuture<'_, Result<InventoryModel, InventoryError>>;
    fn plan_delete(
        &self,
        id: &InventoryEntryId,
    ) -> BoxFuture<'_, Result<DeletePlan, InventoryError>>;
    fn resolve_ready(
        &self,
        id: &InventoryEntryId,
    ) -> BoxFuture<'_, Result<ResolvedModel, InventoryError>>;
}

pub trait HardwareProvider: Send + Sync + 'static {
    fn snapshot(&self) -> BoxFuture<'_, Result<HardwareSnapshot, InventoryError>>;
}

/// Manages the active GPU selection of a running inference service.
pub trait HardwareDeviceController: Send + Sync + 'static {
    fn current(&self) -> BoxFuture<'_, Result<HardwareDeviceSelection, InventoryError>>;
    fn set_devices(
        &self,
        request: SetHardwareDevicesRequest,
    ) -> BoxFuture<'_, Result<HardwareDeviceSelection, InventoryError>>;
}

/// Manages the configured RAM and VRAM limits of a running inference service.
pub trait HardwareMemoryLimitsController: Send + Sync + 'static {
    fn current(&self) -> BoxFuture<'_, Result<HardwareMemoryLimits, InventoryError>>;
    fn set_memory_limits(
        &self,
        request: HardwareMemoryLimits,
    ) -> BoxFuture<'_, Result<HardwareMemoryLimits, InventoryError>>;
}

/// Active Magnitude-owned model store root directory on the inference host.
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelStoreLocation {
    pub root: String,
}

/// Request to switch the running inference service's model store root directory without restarting.
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct SetModelStoreRequest {
    pub root: String,
}

/// Active idle-unload timeout for resident models on the inference host.
/// `None` disables automatic idle unloading.
#[cfg_attr(feature = "openapi", derive(utoipa::ToSchema))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ModelIdleTimeout {
    #[cfg_attr(
        feature = "openapi",
        schema(value_type = Option<u16>, minimum = 1, maximum = 65535, required = true)
    )]
    pub minutes: Option<std::num::NonZeroU16>,
}

/// Manages the idle-unload timeout of a running inference service without restarting.
pub trait ModelIdleTimeoutController: Send + Sync + 'static {
    fn current(&self) -> BoxFuture<'_, Result<ModelIdleTimeout, InventoryError>>;
    fn set_idle_timeout(
        &self,
        timeout: ModelIdleTimeout,
    ) -> BoxFuture<'_, Result<ModelIdleTimeout, InventoryError>>;
}

/// Manages the active model store root of a running inference service.
pub trait ModelStoreController: Send + Sync + 'static {
    fn current(&self) -> BoxFuture<'_, Result<ModelStoreLocation, InventoryError>>;
    fn set_root(
        &self,
        request: SetModelStoreRequest,
    ) -> BoxFuture<'_, Result<ModelStoreLocation, InventoryError>>;
}

/// Live Hugging Face search and resolution. Resolved commits are immutable snapshots for a
/// subsequent preview or download, not catalog pins.
pub trait HuggingFaceModelCatalog: Send + Sync + 'static {
    fn search(
        &self,
        request: HuggingFaceModelSearchRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceModelSearchResults, InventoryError>>;

    /// What a repository the search listed holds on this machine.
    fn check(
        &self,
        request: HuggingFaceRepositoryCheckRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceRepositoryCheck, InventoryError>>;

    fn resolve(
        &self,
        request: HuggingFaceRepositoryRequest,
    ) -> BoxFuture<'_, Result<HuggingFaceRepositorySnapshot, InventoryError>>;

    /// Replaces the token presented on every later Hub request. An empty token is invalid.
    fn configure_credential(
        &self,
        credential: HuggingFaceCredential,
    ) -> BoxFuture<'_, Result<(), InventoryError>>;
}

#[derive(Debug, thiserror::Error)]
pub enum InventoryError {
    #[error("invalid model id: {0}")]
    InvalidId(String),
    #[error("invalid model request: {0}")]
    InvalidRequest(String),
    #[error("model not found: {0}")]
    NotFound(String),
    #[error("model is not ready: {0}")]
    NotReady(String),
    #[error("model is busy: {0}")]
    Busy(String),
    #[error("model is loaded: {0}")]
    Loaded(String),
    #[error("deletion is unsafe: {0}")]
    DeletionUnsafe(String),
    #[error("model source does not support this operation: {0}")]
    Unsupported(String),
    /// The model's assessment says it cannot fit this machine's memory.
    #[error("{0}")]
    DoesNotFit(String),
    /// The engine cannot run the model, for these reasons.
    #[error("{message}")]
    ModelUnsupported {
        message: String,
        reasons: Vec<crate::models::UnsupportedReason>,
    },
    #[error("inventory I/O failed: {0}")]
    Io(String),
    #[error("upstream model service failed: {0}")]
    Upstream(String),
    #[error("model integrity check failed: {0}")]
    Integrity(String),
    #[error("model artifacts changed during inspection: {0}")]
    ConcurrentMutation(String),
    #[error("{message}")]
    ModelOperation {
        code: String,
        message: String,
        retryable: bool,
    },
    #[error("internal inventory failure: {0}")]
    Internal(String),
}

impl InventoryError {
    /// Whether a failure may not recur: the Hub or the disk failed to answer, or something was busy,
    /// rather than an answer that something isn't there or can't be used.
    #[must_use]
    pub fn transient(&self) -> bool {
        match self {
            Self::Upstream(_)
            | Self::Io(_)
            | Self::NotReady(_)
            | Self::Busy(_)
            | Self::ConcurrentMutation(_) => true,
            Self::ModelOperation { retryable, .. } => *retryable,
            _ => false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ids_require_the_exact_versioned_prefix_and_lowercase_digest() {
        let digest = "a".repeat(64);
        assert!(InventoryEntryId::parse(format!("mdl_{digest}")).is_ok());
        assert!(ContentId::parse(format!("content_{digest}")).is_ok());
        assert!(InventoryEntryId::parse(format!("content_{digest}")).is_err());
        assert!(InventoryEntryId::parse(format!("mdl_{}", "A".repeat(64))).is_err());
        assert!(InventoryEntryId::parse("mdl_short").is_err());
    }
}
