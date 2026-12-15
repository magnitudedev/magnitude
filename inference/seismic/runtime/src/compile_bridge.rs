use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, LazyLock, RwLock};

use seismic_codegen::cpu::{CompiledCpuKernel, CpuIsa, CpuSimdEmitter, CpuTarget};
use seismic_codegen::lower::{
    lower_scheduled_kernel_with_scratch, LaunchScratchBinding, LoweringContext,
};
use seismic_codegen::msl::MslEmitter;
use seismic_codegen::ptx::{PtxEmitter, PtxTarget};
use seismic_codegen::spirv::{SpirvEmitter, SpirvTarget};
use seismic_codegen::DirectLaunchAbi;
use seismic_lang::device::{BackendFloor, DeviceProperties, DeviceValues};
use seismic_lang::registry::BackendName;
use seismic_loop_ir::{
    LoopProgram, SymExpr, TensorDecl,
    TensorId, ValId,
};
use seismic_measure::{
    MemoryHierarchyProbe, PipeKind, PipeThroughputProbe, StoreKey,
    SubmissionQuantumProbe,
};
use seismic_native_target::{Compile, ProgramEntry, ProgramSource, ProgramStatistic, Toolchain};
use seismic_operand::recipe::{
    ExecutionModeEdge, ExecutionModeKind, FloatControlCapabilities, FloatControlsIndependence,
    FloatWidthControlCapabilities, MatrixAtomScope, MatrixAtomSpec, MatrixElem,
    MatrixLayoutTransparency, MatrixScaleSupport, PackedDotSignMode,
    PackedDotSpec, StorageCapabilities, SubgroupContract, SubgroupOps,
};
use seismic_operand::{
    BackendTarget, CpuArchKind, DeviceCapabilities, DevicePhysics, DeviceSpec,
    DialectVersionFloor, HardExecutionLimits, MemoryBackingKind, MemoryLevelSpec,
    OnChipHierarchySpec, PhysicalIdentity, TargetCapabilities,
};
use seismic_schedule::scratch::{LaunchLocalSmemLayout, ProgramScratchWorkspacePlan};
use seismic_schedule::{
    plan_program_scratch_workspace_with_smem_cap, CompiledArtifact,
    ProgramScratchWorkspaceError,
    ScheduledKernel, StepNodeId,
};
use seismic_topology::Executor;
use sha2::{Digest, Sha256};

use crate::api::device::DeviceInner;
use crate::artifacts::ArtifactKey;
use crate::backends::OpenedKind;
use crate::compile_cache::{SEISMIC_COMPILER_BUILD_ID, SEISMIC_CPU_BIN_NAMESPACE};
use crate::formation::ProgramFormer;
use crate::native::NativeArtifactIdentity;

/// Only deterministic launch rejections remove a candidate. A failed
/// driver query leaves its legality unknown and aborts the search.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DriverFormationError {
    Rejected(RejectedLaunch),
    Query { entry: String, launch: usize, detail: String },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RejectedLaunch {
    pub entry: String,
    pub launch: usize,
    pub detail: String,
}

impl fmt::Display for RejectedLaunch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} launch {} rejected: {}", self.entry, self.launch, self.detail)
    }
}

impl fmt::Display for DriverFormationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Rejected(reason) => reason.fmt(f),
            Self::Query { entry, launch, detail } => write!(f, "{entry} launch {launch} driver query failed: {detail}"),
        }
    }
}

impl std::error::Error for DriverFormationError {}

/// Device formation and native code emission errors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompileBridgeError {
    Driver(DriverFormationError),
    /// The scheduled [`StepGraph`](seismic_schedule::StepGraph) contained no
    /// executable `StepNode::Kernel` launches.
    EmptyStepGraph { entry_name: String },
    /// The target backend configuration has no supported floor-ISA emitter.
    UnsupportedTarget { detail: String },
    /// Floor-ISA lowering in `seismic-codegen` failed.
    Codegen {
        entry_name: String,
        kernel_index: usize,
        detail: String,
    },
    /// Backend program formation through [`ProgramFormer`] failed (driver
    /// compiler / pipeline creation error).
    Formation {
        entry_name: String,
        detail: String,
    },
    /// A [`DispatchGrid::Indirect`] referenced a command tensor that cannot be
    /// bound to an entry parameter or dedicated indirect scratch buffer.
    UnsupportedIndirectGrid {
        entry_name: String,
        command_tensor: TensorId,
        producer_step: StepNodeId,
        detail: String,
    },
    /// The execution route cannot honor a required protocol node in the
    /// scheduled `StepGraph` (fail closed rather than silently dropping it).
    UnsupportedProtocolNode {
        entry_name: String,
        step_node: StepNodeId,
        kind: &'static str,
    },
    /// Schema/program ABI parameter mismatch or unresolved symbolic host expression
    /// (fail closed rather than silently breaking or defaulting to `1`).
    AbiMismatch {
        entry_name: String,
        detail: String,
    },
}

impl fmt::Display for CompileBridgeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Driver(error) => error.fmt(f),
            Self::EmptyStepGraph { entry_name } => write!(
                f,
                "scheduled StepGraph for `{entry_name}` contains zero kernel launches"
            ),
            Self::UnsupportedTarget { detail } => write!(f, "unsupported target: {detail}"),
            Self::Codegen {
                entry_name,
                kernel_index,
                detail,
            } => write!(
                f,
                "codegen failed for `{entry_name}` kernel[{kernel_index}]: {detail}"
            ),
            Self::Formation { entry_name, detail } => write!(
                f,
                "program formation failed for `{entry_name}`: {detail}"
            ),
            Self::UnsupportedIndirectGrid {
                entry_name,
                command_tensor,
                producer_step,
                detail,
            } => write!(
                f,
                "unsupported indirect dispatch grid for `{entry_name}` (command_tensor={command_tensor:?}, producer_step={producer_step:?}): {detail}"
            ),
            Self::UnsupportedProtocolNode {
                entry_name,
                step_node,
                kind,
            } => write!(
                f,
                "execution route for `{entry_name}` cannot honor protocol step {step_node:?} ({kind})"
            ),
            Self::AbiMismatch { entry_name, detail } => write!(
                f,
                "ABI mismatch for `{entry_name}`: {detail}"
            ),
        }
    }
}

impl std::error::Error for CompileBridgeError {}

/// Lowered C11 + SIMD source for one CPU kernel launch.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct CpuKernelCSource {
    pub c_entry_name: String,
    pub c_source: String,
}

/// A compiled program and entry for each launch in schedule order. Formation
/// resolves every entry before returning a route to the execution runtime.
pub(crate) struct Launches<P>(Vec<(Arc<Compile<P>>, usize)>);

impl<P> Clone for Launches<P> {
    fn clone(&self) -> Self { Self(self.0.clone()) }
}

impl<P> Launches<P> {
    fn same_loads(&self, other: &Self) -> bool {
        self.0.len() == other.0.len() && self.0.iter().zip(&other.0).all(
            |((a, i), (b, j))| i == j && Arc::ptr_eq(a, b),
        )
    }

    pub(crate) fn formed(&self, ordinal: usize) -> Option<(&P, usize, &ProgramEntry)> {
        self.0.get(ordinal).map(|(program, entry)| {
            (program.program(), *entry, &program.entries()[*entry])
        })
    }
}

/// The target of the final formation step travels with each worker job.
/// Inspection has no device, program store, or driver to invoke.
#[derive(Clone, Copy)]
pub(crate) enum FormationTarget<'a> {
    Opened(&'a Arc<DeviceInner>),
    Inspection,
}

/// Compiled handles retained for both direct execution and graph replay.
#[derive(Clone)]
pub(crate) enum FormedCompiledRoute {
    /// Source and ABI inspection only. This route owns no executable handles.
    Inspection,
    #[cfg(target_os = "macos")]
    Metal {
        opened: Arc<crate::backends::MetalOpened>,
        launches: Launches<Vec<seismic_metal::DirectPipeline>>,
    },
    Cuda {
        opened: Arc<crate::backends::CudaOpened>,
        launches: Launches<seismic_cuda::direct::DirectModule>,
        reports: Arc<[seismic_schedule::planner::FormedKernelResources]>,
    },
    #[cfg(not(target_os = "macos"))]
    Vulkan {
        opened: Arc<crate::backends::VulkanOpened>,
        launches: Launches<seismic_vulkan::formation::DirectModule>,
    },
    Cpu {
        opened: Arc<crate::backends::CpuOpened>,
        launches: Vec<Arc<CompiledCpuKernel>>,
    },
}

impl FormedCompiledRoute {
    /// Graph captures retain loaded functions. A second load of identical
    /// material can resolve to a different driver object or resource report.
    pub(crate) fn same_loads(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Cuda { opened: a, launches: x, reports: p },
             Self::Cuda { opened: b, launches: y, reports: q }) =>
                Arc::ptr_eq(a, b) && x.same_loads(y) && p == q,
            #[cfg(target_os = "macos")]
            (Self::Metal { opened: a, launches: x }, Self::Metal { opened: b, launches: y }) =>
                Arc::ptr_eq(a, b) && x.same_loads(y),
            #[cfg(not(target_os = "macos"))]
            (Self::Vulkan { opened: a, launches: x }, Self::Vulkan { opened: b, launches: y }) =>
                Arc::ptr_eq(a, b) && x.same_loads(y),
            (Self::Cpu { opened: a, launches: x }, Self::Cpu { opened: b, launches: y }) =>
                Arc::ptr_eq(a, b) && x.len() == y.len() && x.iter().zip(y).all(|(x, y)| Arc::ptr_eq(x, y)),
            _ => false,
        }
    }

    pub(crate) fn cuda_reports(&self) -> Option<&Arc<[seismic_schedule::planner::FormedKernelResources]>> {
        match self {
            Self::Cuda { reports, .. } => Some(reports),
            Self::Inspection | Self::Cpu { .. } => None,
            #[cfg(target_os = "macos")]
            Self::Metal { .. } => None,
            #[cfg(not(target_os = "macos"))]
            Self::Vulkan { .. } => None,
        }
    }
}

pub(crate) fn loaded_shared_bytes(
    device: &DeviceSpec,
    block: [u32; 3],
    dynamic: u32,
    function: seismic_cuda::direct::FunctionResources,
) -> Result<u32, String> {
    let threads = block.into_iter().try_fold(1u32, u32::checked_mul)
        .ok_or_else(|| "block size overflow".to_owned())?;
    if u64::from(threads) > function.max_threads_per_block {
        return Err(format!(
            "loaded function admits {} threads per block, requested {threads}",
            function.max_threads_per_block,
        ));
    }
    let fixed = u32::try_from(function.static_shared_bytes)
        .map_err(|_| "static shared bytes exceed launch ABI".to_owned())?;
    // Check one CTA. Grid and binding obligations are discharged separately
    // when the actual direct or device-generated dimensions are available.
    device.check_launch_limits(&seismic_operand::LaunchResourceRequest {
        local_size: block,
        static_smem_bytes_per_cta: fixed,
        dynamic_smem_bytes_per_cta: dynamic,
        regs_per_thread: seismic_operand::RegisterDemand::ProvenPhysical(function.registers_per_thread),
        ..Default::default()
    }).map_err(|err| format!("loaded function violates launch limits: {err:?}"))?;
    fixed.checked_add(dynamic).ok_or_else(|| "shared bytes exceed launch ABI".to_owned())
}

fn cuda_function_reports(
    device: &DeviceSpec,
    opened: &crate::backends::CudaOpened,
    launches: &Launches<seismic_cuda::direct::DirectModule>,
    lowered: &[LoweredKernelSource],
    name: &str,
) -> Result<Arc<[seismic_schedule::planner::FormedKernelResources]>, DriverFormationError> {
    use seismic_schedule::planner::{BarrierEmission, FormedKernelResources};
    let limits = device.limits().residency.reported().expect("CUDA supplies per-SM limits");
    let warp = device.capabilities().subgroup.effective_unpinned_fixed_width()
        .expect("CUDA supplies a fixed warp width");
    let mut reports = Vec::with_capacity(lowered.len());
    for (i, source) in lowered.iter().enumerate() {
        let reject = |detail| DriverFormationError::Rejected(RejectedLaunch {
            entry: name.to_owned(), launch: i, detail,
        });
        let query = |detail| DriverFormationError::Query { entry: name.to_owned(), launch: i, detail };
        let (module, entry, _) = launches.formed(i).expect("one CUDA function per lowered launch");
        let block = source.source.entries[0].group_size.expect("CUDA emission declares its block");
        let function = module.resources(entry);
        let dynamic = source.dynamic_smem_bytes;
        let shared = loaded_shared_bytes(device, block, dynamic, function).map_err(reject)?;
        let threads = block.into_iter().try_fold(1u32, u32::checked_mul).expect("checked block size");
        let active = module.active_blocks(opened.service(), entry, u64::from(threads), u64::from(dynamic))
            .map_err(|error| query(error.to_string()))?;
        if active == 0 {
            return Err(reject("no resident block".into()));
        }
        let max_blocks_per_sm = std::num::NonZeroU32::try_from(
            u32::try_from(active).map_err(|_| query("active blocks exceed driver ABI".into()))?,
        ).expect("nonzero driver report");
        if max_blocks_per_sm.get() > limits.max_ctas_per_sm
            || u64::from(threads.div_ceil(warp)) * active > u64::from(limits.max_warps_per_sm)
        {
            return Err(query(format!("{active} active blocks exceed device limits for {threads} threads")));
        }
        reports.push(FormedKernelResources {
            emission: source.barrier_sites.map_or(BarrierEmission::Opaque, BarrierEmission::Generated),
            block_threads: threads,
            registers_per_thread: function.registers_per_thread,
            local_bytes_per_thread: function.local_bytes_per_thread,
            static_shared_bytes: shared - dynamic,
            dynamic_shared_bytes: dynamic,
            max_blocks_per_sm,
        });
    }
    Ok(reports.into())
}

fn form_sources_for_entry<T: Toolchain + Sync>(
    former: &ProgramFormer<T>,
    sources: &[ProgramSource],
    entry_name: &str,
) -> Result<(Launches<T::Program>, Vec<ArtifactKey>, Vec<Vec<ProgramStatistic>>, String), CompileBridgeError>
where
    T::Program: Send + Sync,
{
    let formed = former.form(sources).map_err(|err| CompileBridgeError::Formation {
        entry_name: entry_name.to_string(),
        detail: err.to_string(),
    })?;
    let mut keys = Vec::with_capacity(sources.len());
    let mut stats = Vec::with_capacity(sources.len());
    let mut launches = Vec::with_capacity(sources.len());
    for (source, formed) in sources.iter().zip(formed) {
        let (program, index) = formed.entry(&source.entries[0]);
        keys.push(formed.key().clone());
        stats.push(T::statistics(program.program(), index).to_vec());
        launches.push((Arc::clone(program), index));
    }
    Ok((Launches(launches), keys, stats, former.toolchain().identity().material.clone()))
}

/// Derive the canonical [`BackendName`] directly from a validated [`DeviceSpec`]'s
/// [`DialectVersionFloor`].
pub(crate) fn backend_name_from_device_spec(spec: &DeviceSpec) -> BackendName {
    match spec.dialect_floor() {
        DialectVersionFloor::CudaPtx { .. } => BackendName::Cuda,
        DialectVersionFloor::MetalMsl { .. } => BackendName::Metal,
        DialectVersionFloor::VulkanSpirv { .. } => BackendName::Vulkan,
        DialectVersionFloor::CpuIsa { .. } => BackendName::Cpu,
    }
}

/// A material may contain several functions. Bind each launch to the
/// selected entry and lowering contract before folding the ordered list.
fn launch_key(material: &ArtifactKey, entry: &ProgramEntry, lowered: &[u8; 32]) -> ArtifactKey {
    let entry = crate::formation::entry_key(material, entry);
    ArtifactKey::of(&[b"seismic-launch-v2", entry.as_str().as_bytes(), lowered])
}

/// Form executable kernels on an opened device, or derive stable identities
/// from the same emitted sources for inspection without invoking a toolchain.
pub(crate) fn form_lowered_kernels_for_device(
    target: FormationTarget<'_>,
    lowered_kernels: &[LoweredKernelSource],
    entry_name: &str,
    device_spec: &DeviceSpec,
    authored: bool,
) -> Result<
    (
        FormedCompiledRoute,
        Vec<ArtifactKey>,
        Vec<Vec<ProgramStatistic>>,
        NativeArtifactIdentity,
    ),
    CompileBridgeError,
> {
    if lowered_kernels.is_empty() {
        return Err(CompileBridgeError::EmptyStepGraph {
            entry_name: entry_name.to_string(),
        });
    }
    let mut digest = Sha256::new();
    let FormationTarget::Opened(device) = target else {
        let backend = backend_name_from_device_spec(device_spec);
        let material = ArtifactKey::of(&[b"seismic-inspection", backend.as_str().as_bytes()]);
        let mut keys = Vec::with_capacity(lowered_kernels.len());
        for (kernel_index, kernel) in lowered_kernels.iter().enumerate() {
            let valid_source = match (backend, &kernel.payload) {
                (BackendName::Cuda | BackendName::Metal, ProgramPayload::Text(text)) => {
                    !text.is_empty()
                }
                (BackendName::Vulkan, ProgramPayload::SpirvWords(words)) => !words.is_empty(),
                (BackendName::Cpu, ProgramPayload::Text(_)) => kernel
                    .cpu_c_source
                    .as_ref()
                    .is_some_and(|source| !source.c_source.is_empty()),
                _ => false,
            };
            if !valid_source {
                return Err(CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail: format!("missing or invalid {} inspection payload", backend.as_str()),
                });
            }
            // The lowering digest covers the emitted bytes, subgroup size and
            // math flags. Never reinterpret SPIR-V words or hash a host handle.
            let key = launch_key(&material, &kernel.source.entries[0], &kernel.source_digest);
            digest.update(key.as_str());
            keys.push(key);
        }
        let identity = NativeArtifactIdentity(format!(
            "{};{};{};inspection",
            backend.as_str(),
            entry_name,
            crate::telemetry::hex(&digest.finalize()),
        ));
        return Ok((
            FormedCompiledRoute::Inspection,
            keys,
            vec![Vec::new(); lowered_kernels.len()],
            identity,
        ));
    };
    let sources: Vec<ProgramSource> = lowered_kernels.iter().map(|k| k.source.clone()).collect();
    let (route, launch_keys, launch_stats, toolchain_id, backend_name) = match &device.kind {
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(opened) => {
            let former = device.programs.metal();
            let (launches, keys, stats, toolchain) =
                form_sources_for_entry(former, &sources, entry_name)?;
            (
                FormedCompiledRoute::Metal {
                    opened: opened.clone(),
                    launches,
                },
                keys,
                stats,
                toolchain,
                BackendName::Metal,
            )
        }
        OpenedKind::Cuda(opened) => {
            let (launches, keys, stats, identity) = if authored {
                form_sources_for_entry(device.programs.cuda(), &sources, entry_name)?
            } else {
                form_sources_for_entry(device.programs.cuda_ptx(), &sources, entry_name)?
            };
            let toolchain = format!("{identity};driver {}", opened.info().driver_api.0);
            (
                FormedCompiledRoute::Cuda {
                    reports: cuda_function_reports(device_spec, opened, &launches, lowered_kernels, entry_name)
                        .map_err(CompileBridgeError::Driver)?,
                    opened: opened.clone(),
                    launches,
                },
                keys,
                stats,
                toolchain,
                BackendName::Cuda,
            )
        }
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => {
            for k in lowered_kernels {
                if let ProgramPayload::SpirvWords(words) = &k.payload {
                    register_spirv_words(words, k.subgroup_mode);
                }
            }
            let former = device.programs.vulkan_spirv();
            let (launches, keys, stats, toolchain) =
                form_sources_for_entry(former, &sources, entry_name)?;
            (
                FormedCompiledRoute::Vulkan {
                    opened: opened.clone(),
                    launches,
                },
                keys,
                stats,
                toolchain,
                BackendName::Vulkan,
            )
        }
        OpenedKind::Cpu(opened) => {
            let isa = cpu_isa_from_device_spec(device_spec)?;
            let cpu_c_sources: Vec<CpuKernelCSource> = lowered_kernels
                .iter()
                .enumerate()
                .map(|(idx, k)| {
                    k.cpu_c_source.clone().ok_or_else(|| CompileBridgeError::Codegen {
                        entry_name: entry_name.to_string(),
                        kernel_index: idx,
                        detail: "CPU LoweredKernelSource missing cpu_c_source".to_string(),
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (cpu_kernels, metrics) = form_cpu_kernels_with_store(
                &device.artifacts,
                isa,
                &cpu_c_sources,
                entry_name,
            )?;
            if metrics.formed.programs != 0 {
                let crate::backends::DevicePrograms::Cpu { formed } = &device.programs else {
                    unreachable!("CPU device has CPU program storage");
                };
                let mut tally = formed.lock().expect("CPU formation tally lock poisoned");
                *tally = [*tally, metrics.formed].into_iter().sum();
            }
            let mut keys = Vec::with_capacity(cpu_kernels.len());
            let mut stats = Vec::with_capacity(cpu_kernels.len());
            let isa_tag = cpu_kernels
                .first()
                .map(|k| k.isa().target_str())
                .unwrap_or("cpu");
            for (idx, kernel) in cpu_kernels.iter().enumerate() {
                let c_digest = kernel.c_source_digest();
                keys.push(cpu_binary_artifact_key(kernel.isa(), &cpu_c_sources[idx].c_entry_name, c_digest));
                stats.push(Vec::new());
            }
            let toolchain = format!("cpu;{};{}", std::env::consts::ARCH, isa_tag);
            (
                FormedCompiledRoute::Cpu {
                    opened: opened.clone(),
                    launches: cpu_kernels,
                },
                keys,
                stats,
                toolchain,
                BackendName::Cpu,
            )
        }
    };

    let mut launch_keys = launch_keys;
    assert_eq!(launch_keys.len(), lowered_kernels.len());
    for (material, kernel) in launch_keys.iter_mut().zip(lowered_kernels) {
        *material = launch_key(material, &kernel.source.entries[0], &kernel.source_digest);
        digest.update(material.as_str());
    }
    let artifact_identity = NativeArtifactIdentity(format!(
        "{};{};{};{}",
        backend_name.as_str(),
        entry_name,
        crate::telemetry::hex(&digest.finalize()),
        toolchain_id,
    ));
    Ok((route, launch_keys, launch_stats, artifact_identity))
}

fn cpu_isa_from_device_spec(spec: &DeviceSpec) -> Result<CpuIsa, CompileBridgeError> {
    CpuTarget::from_device_spec(spec)
        .map(|target| target.isa)
        .map_err(|detail| CompileBridgeError::UnsupportedTarget { detail })
}

/// Metrics returned by [`form_cpu_kernels_with_store`] describing how each
/// kernel launch was hydrated (in-memory weak cache, persistent disk binary
/// cache via `dlopen`, or cold `cc` compilation).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct CpuBinaryFormMetrics {
    in_memory_hits: usize,
    formed: crate::formation::FormedPrograms,
}

fn cpu_binary_artifact_key(isa: CpuIsa, c_entry_name: &str, c_digest: &[u8; 32]) -> ArtifactKey {
    ArtifactKey::of(&[
        b"seismic-cpu-bin-v1",
        std::env::consts::ARCH.as_bytes(),
        std::env::consts::OS.as_bytes(),
        isa.target_str().as_bytes(),
        SEISMIC_COMPILER_BUILD_ID.as_bytes(),
        c_entry_name.as_bytes(),
        c_digest,
    ])
}

/// Hydrate natively compiled CPU kernels for `cpu_c_sources` backed by
/// persistent [`seismic_native_target::ArtifactStore`] caching of compiled
/// `.so`/`.dylib` artifacts.
///
/// Resolution order per launch:
/// 1. Process-wide weak `CompiledCpuKernel` cache (zero disk I/O, zero `cc`).
/// 2. Persistent `ArtifactStore` under [`SEISMIC_CPU_BIN_NAMESPACE`] ->
///    `dlopen` cached `.so`/`.dylib` bytes directly (zero `cc`).
/// 3. Cold `cc` compilation -> persist `.so`/`.dylib` bytes to `store` -> `dlopen`.
fn form_cpu_kernels_with_store(
    store: &Arc<crate::artifacts::ProgramStore>,
    isa: CpuIsa,
    cpu_c_sources: &[CpuKernelCSource],
    entry_name: &str,
) -> Result<(Vec<Arc<CompiledCpuKernel>>, CpuBinaryFormMetrics), CompileBridgeError> {
    use crate::formation::{store_binary, stored_binary, FormedPrograms};
    let form_one = |src: &CpuKernelCSource| -> Result<(Arc<CompiledCpuKernel>, FormedPrograms), CompileBridgeError> {
        let c_digest: [u8; 32] = Sha256::digest(src.c_source.as_bytes()).into();
        if let Some(cached) = CompiledCpuKernel::lookup_cached(isa, &src.c_entry_name, c_digest) {
            crate::host_trace::event("cpu_binary", "live", || src.c_entry_name.clone());
            return Ok((cached, FormedPrograms::default()));
        }

        let bin_key = cpu_binary_artifact_key(isa, &src.c_entry_name, &c_digest);
        // Coalesce cold compilations of the same source on this device.
        // The previous claimant may have filled either cache while we waited.
        let claim = store.claim(std::slice::from_ref(&bin_key));
        claim.settled();
        if let Some(cached) = CompiledCpuKernel::lookup_cached(isa, &src.c_entry_name, c_digest) {
            crate::host_trace::event("cpu_binary", "live", || src.c_entry_name.clone());
            return Ok((cached, FormedPrograms::default()));
        }
        let started = std::time::Instant::now();
        let mut metrics = FormedPrograms { programs: 1, ..Default::default() };
        let symbol = ProgramEntry::named(src.c_entry_name.clone());
        if let Some(dylib_bytes) = stored_binary(store, SEISMIC_CPU_BIN_NAMESPACE, &bin_key, &symbol) {
            if let Ok(loaded) = CompiledCpuKernel::load_from_shared_lib_bytes(
                isa,
                src.c_entry_name.clone(),
                c_digest,
                &dylib_bytes,
            ) {
                metrics.seconds = started.elapsed().as_secs_f64();
                crate::host_trace::event("cpu_binary", "loaded", || src.c_entry_name.clone());
                return Ok((loaded, metrics));
            }
            metrics.load_misses = 1;
        }

        crate::host_trace::event("cpu_binary", "compile", || format!("{}: {}", src.c_entry_name,
            if metrics.load_misses == 0 { "no verified binary" } else { "loader declined binary" }));
        let _compiler = crate::host_trace::phase(crate::host_trace::Phase::Compile);
        let (dylib_bytes, compiled_digest) = CompiledCpuKernel::compile_to_shared_lib_bytes(
            isa,
            &src.c_entry_name,
            &src.c_source,
        )
        .map_err(|detail| CompileBridgeError::Formation {
            entry_name: entry_name.to_string(),
            detail,
        })?;
        debug_assert_eq!(compiled_digest, c_digest);

        let loaded = CompiledCpuKernel::load_from_shared_lib_bytes(
            isa,
            src.c_entry_name.clone(),
            c_digest,
            &dylib_bytes,
        )
        .map_err(|detail| CompileBridgeError::Formation {
            entry_name: entry_name.to_string(),
            detail,
        })?;
        store_binary(store, SEISMIC_CPU_BIN_NAMESPACE, &bin_key, &symbol, &dylib_bytes);
        metrics.seconds = started.elapsed().as_secs_f64();
        metrics.compiles = 1;
        Ok((loaded, metrics))
    };

    let formed = if cpu_c_sources.len() <= 1 {
        cpu_c_sources
            .iter()
            .map(form_one)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        seismic_threads::pool::par_for_results(cpu_c_sources, form_one)?
    };

    let formed_programs: FormedPrograms = formed.iter().map(|(_, metrics)| *metrics).sum();
    let metrics = CpuBinaryFormMetrics {
        in_memory_hits: formed.len() - formed_programs.programs,
        formed: formed_programs,
    };
    Ok((formed.into_iter().map(|(kernel, _)| kernel).collect(), metrics))
}

#[cfg(any(not(target_os = "macos"), feature = "coverage", test))]
fn vulkan_matrix_elem(component: seismic_vulkan::CoopMatComponent) -> MatrixElem {
    match component {
        seismic_vulkan::CoopMatComponent::F16 => MatrixElem::F16,
        seismic_vulkan::CoopMatComponent::BF16 => MatrixElem::BF16,
        seismic_vulkan::CoopMatComponent::F32 => MatrixElem::F32,
        seismic_vulkan::CoopMatComponent::S8 => MatrixElem::S8,
        seismic_vulkan::CoopMatComponent::U8 => MatrixElem::U8,
        seismic_vulkan::CoopMatComponent::S32 => MatrixElem::S32,
        seismic_vulkan::CoopMatComponent::U32 => MatrixElem::U32,
    }
}

#[cfg(any(not(target_os = "macos"), feature = "coverage", test))]
fn map_vulkan_float_independence(
    ind: seismic_vulkan::VulkanFloatControlsIndependence,
) -> FloatControlsIndependence {
    match ind {
        seismic_vulkan::VulkanFloatControlsIndependence::None => FloatControlsIndependence::None,
        seismic_vulkan::VulkanFloatControlsIndependence::Bits32Only => {
            FloatControlsIndependence::Bits32Only
        }
        seismic_vulkan::VulkanFloatControlsIndependence::All => FloatControlsIndependence::All,
    }
}

#[cfg(target_os = "macos")]
fn map_metal_dtype_to_matrix_elem(dtype: seismic_lang::types::DType) -> Option<MatrixElem> {
    match dtype {
        seismic_lang::types::DType::F16 => Some(MatrixElem::F16),
        seismic_lang::types::DType::BF16 => Some(MatrixElem::BF16),
        seismic_lang::types::DType::F32 => Some(MatrixElem::F32),
        _ => None,
    }
}

pub use seismic_cpu::native::amx::CpuAmxSupport;

fn build_on_chip_hierarchy(
    backend: BackendName,
    max_smem_bytes_per_cta: u32,
    max_smem_bytes_per_sm: u32,
    reported_l2_bytes: u64,
    num_domains: u32,
    host_numa_node: seismic_topology::HostNode,
    hardware_profile: Option<&crate::hardware_profile::HardwareProfile>,
) -> OnChipHierarchySpec {
    let mut memory_levels = Vec::with_capacity(3);
    let is_cpu = backend == BackendName::Cpu;
    if !is_cpu && max_smem_bytes_per_cta > 0 {
        // Metal and Vulkan expose a workgroup limit, not a register file,
        // bank geometry, or a shared register/workgroup capacity.
        let reported_sram = backend == BackendName::Cuda;
        memory_levels.push(MemoryLevelSpec {
            role: seismic_operand::MemoryLevelRole::Workgroup,
            level_name: "smem".to_owned(),
            backing: if reported_sram {
                MemoryBackingKind::Dedicated
            } else {
                MemoryBackingKind::Opaque
            },
            capacity_bytes: reported_sram.then_some(u64::from(max_smem_bytes_per_sm)),
            shared_pool_id: None,
        });
    } else {
        let l1_cap = hardware_profile.and_then(|h| (h.l1d_bytes > 0).then_some(h.l1d_bytes));
        memory_levels.push(MemoryLevelSpec {
            role: seismic_operand::MemoryLevelRole::L1,
            level_name: "l1".to_owned(),
            backing: MemoryBackingKind::CacheBacked,
            capacity_bytes: l1_cap,
            shared_pool_id: None,
        });
    }

    let l2_capacity_bytes = (reported_l2_bytes > 0).then_some(reported_l2_bytes);
    memory_levels.push(MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::L2,
        level_name: "l2".to_owned(),
        backing: MemoryBackingKind::CacheBacked,
        capacity_bytes: l2_capacity_bytes,
        shared_pool_id: None,
    });
    memory_levels.push(MemoryLevelSpec {
        role: seismic_operand::MemoryLevelRole::Dram,
        level_name: "dram".to_owned(),
        backing: MemoryBackingKind::Dedicated,
        capacity_bytes: None,
        shared_pool_id: None,
    });

    OnChipHierarchySpec {
        memory_levels,
        shared_pools: Vec::new(),
        host_numa_node,
        execution_domain_ids: (0..num_domains.max(1)).collect(),
    }
}

/// Intersect Metal hardware combinations (A, B, accumulator) with MSL
/// legality. Offline targets declare the same combinations a probe yields.
pub fn metal_simdgroup_atoms(
    msl_version: (u16, u16),
    has_bf16: bool,
    combinations: impl IntoIterator<Item = (MatrixElem, MatrixElem, MatrixElem)>,
) -> Vec<MatrixAtomSpec> {
    // Canonicalize the capability set independently of probe order.
    // The planner owns instruction choice and accumulator legality.
    let combinations = combinations.into_iter().collect::<std::collections::BTreeSet<_>>();
    let mut msl_8x8x8_atoms: Vec<MatrixAtomSpec> = Vec::new();
    for (a, b, acc) in combinations {
        if !has_bf16
            && (a == MatrixElem::BF16 || b == MatrixElem::BF16 || acc == MatrixElem::BF16)
        {
            continue;
        }
        let atom = MatrixAtomSpec {
            m: 8,
            n: 8,
            k: 8,
            a,
            b,
            acc,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        // Intersect probed hardware matrix combinations with the single-owner
        // MSL codegen matrix-atom contract (zero duplicated tuple tables).
        // Note: 8x8x8 `simdgroup_matrix` atoms are validated against the Metal 3.x
        // simdgroup_matrix contract (Metal 4 NAX 32x32x32 atoms are added separately
        // above and validated under Metal4_0).
        let simdgroup_msl_version = if msl_version >= (3, 2) {
            seismic_codegen::msl::MslVersion::Metal3_2
        } else {
            seismic_codegen::msl::MslVersion::Metal3_1
        };
        if seismic_codegen::msl::validate_matrix_atom(simdgroup_msl_version, &atom).is_err() {
            continue;
        }
        msl_8x8x8_atoms.push(atom);
    }
    msl_8x8x8_atoms
}

fn cuda_matrix_atoms(sm: u16, driver: (u8, u8), has_nvfp4_mma: bool) -> Vec<MatrixAtomSpec> {
    let target = PtxTarget::from_sm_code(sm).with_driver_max_ptx(driver.0, driver.1);
    seismic_operand::recipe::cuda_matrix_candidates(sm, sm >= 80, has_nvfp4_mma)
        .into_iter()
        .filter(|atom| seismic_codegen::ptx::validate_matrix_atom(target, atom).is_ok())
        .collect()
}

#[test]
fn cuda_discovery_respects_instruction_shape_and_driver_limits() {
    let volta = cuda_matrix_atoms(70, (6, 4), false);
    assert_eq!(volta.len(), 1);
    assert_eq!((volta[0].m, volta[0].n, volta[0].k), (8, 8, 4));
    assert!(cuda_matrix_atoms(70, (6, 3), false).is_empty());
    let turing = cuda_matrix_atoms(75, (6, 5), false);
    assert_eq!((turing[0].m, turing[0].n, turing[0].k), (16, 8, 8));
    let older_driver = cuda_matrix_atoms(120, (8, 6), true);
    assert!(older_driver.iter().all(|a| a.scale_support == MatrixScaleSupport::None));
    assert!(cuda_matrix_atoms(120, (8, 7), true).iter().any(|a| a.a == MatrixElem::NvFp4));
}

fn cuda_packed_dots(sm_arch: u16) -> Vec<PackedDotSpec> {
    if sm_arch >= 61 {
        vec![PackedDotSpec {
            lanes_per_acc: 4,
            input_bits: 8,
            intermediate_bits: 32,
            acc_bits: 32,
            saturates_intermediate: false,
            saturates_acc: false,
            packed_4x8_input: true,
            hardware_accelerated: true,
            sign_modes: vec![
                PackedDotSignMode::SignedSigned,
                PackedDotSignMode::UnsignedUnsigned,
                PackedDotSignMode::MixedSignedness,
            ],
        }]
    } else {
        Vec::new()
    }
}

fn cuda_storage_and_float_controls(sm_arch: u16) -> (StorageCapabilities, FloatControlCapabilities) {
    let has_native_f16 = sm_arch >= 53;
    let storage = StorageCapabilities {
        storage_buffer_16bit: true,
        storage_buffer_8bit: true,
        push_constant_16bit: false,
        workgroup_16bit: true,
        workgroup_explicit_layout_16bit: false,
        workgroup_8bit: true,
        buffer_device_address: true,
        descriptor_only_fallback: false,
        native_shared_load_width_bytes: 16,
        device_coherent_memory: true,
        shader_int8: true,
        shader_int16: true,
        shader_float16: has_native_f16,
        shader_int64: true,
        buffer_int64_atomics: true,
        workgroup_int64_atomics: true,
        shader_fma_float16: has_native_f16,
        shader_fma_float32: true,
        shader_fma_float64: true,
        max_storage_buffer_range: u64::from(u32::MAX),
        min_storage_buffer_offset_alignment: u32::try_from(seismic_cuda::ALLOCATION_ALIGNMENT)
            .unwrap_or(256),
    };
    let float_controls = FloatControlCapabilities {
        f16: if has_native_f16 {
            FloatWidthControlCapabilities {
                denorm_preserve: true,
                denorm_flush_to_zero: true,
                signed_zero_inf_nan_preserve: true,
                rounding_mode_rte: true,
                rounding_mode_rtz: true,
            }
        } else {
            FloatWidthControlCapabilities::default()
        },
        f32: FloatWidthControlCapabilities {
            denorm_preserve: true,
            denorm_flush_to_zero: true,
            signed_zero_inf_nan_preserve: true,
            rounding_mode_rte: true,
            rounding_mode_rtz: true,
        },
        f64: FloatWidthControlCapabilities {
            denorm_preserve: true,
            denorm_flush_to_zero: false,
            signed_zero_inf_nan_preserve: true,
            rounding_mode_rte: true,
            rounding_mode_rtz: true,
        },
        denorm_behavior_independence: FloatControlsIndependence::All,
        rounding_mode_independence: FloatControlsIndependence::All,
    };
    (storage, float_controls)
}

fn metal_storage_and_float_controls(
    msl_version: (u16, u16),
    min_buffer_alignment_bytes: u32,
) -> (StorageCapabilities, FloatControlCapabilities) {
    let storage = StorageCapabilities {
        storage_buffer_16bit: true,
        storage_buffer_8bit: true,
        push_constant_16bit: false,
        workgroup_16bit: true,
        workgroup_explicit_layout_16bit: false,
        workgroup_8bit: true,
        buffer_device_address: true,
        descriptor_only_fallback: false,
        native_shared_load_width_bytes: 16,
        device_coherent_memory: msl_version >= (3, 2),
        shader_int8: true,
        shader_int16: true,
        shader_float16: true,
        shader_int64: true,
        buffer_int64_atomics: msl_version >= (2, 4),
        workgroup_int64_atomics: false,
        shader_fma_float16: true,
        shader_fma_float32: true,
        shader_fma_float64: false,
        max_storage_buffer_range: u64::from(u32::MAX),
        min_storage_buffer_offset_alignment: min_buffer_alignment_bytes.max(1),
    };
    let float_controls = FloatControlCapabilities {
        f16: FloatWidthControlCapabilities {
            denorm_preserve: true,
            denorm_flush_to_zero: false,
            signed_zero_inf_nan_preserve: true,
            rounding_mode_rte: true,
            rounding_mode_rtz: false,
        },
        f32: FloatWidthControlCapabilities {
            denorm_preserve: true,
            denorm_flush_to_zero: false,
            signed_zero_inf_nan_preserve: true,
            rounding_mode_rte: true,
            rounding_mode_rtz: false,
        },
        f64: FloatWidthControlCapabilities::default(),
        denorm_behavior_independence: FloatControlsIndependence::None,
        rounding_mode_independence: FloatControlsIndependence::None,
    };
    (storage, float_controls)
}

/// Authoritative backend discovery inputs captured from an opened device (or
/// explicit hardware discovery profile) for single-owner [`DeviceSpec`]
/// construction — zero intermediate mirror bags.
#[derive(Clone, Debug)]
pub enum OpenedDeviceBackendDiscovery<'a> {
    Cuda {
        info: &'a seismic_cuda::CudaDeviceInfo,
    },
    #[cfg(target_os = "macos")]
    Metal {
        info: &'a seismic_metal::MetalDeviceInfo,
    },
    #[cfg(any(not(target_os = "macos"), feature = "coverage", test))]
    Vulkan {
        info: &'a seismic_vulkan::DeviceInfo,
        props: Option<&'a DeviceProperties>,
    },
    Cpu {
        info: &'a seismic_codegen::cpu::CpuDeviceInfo,
        props: Option<&'a DeviceProperties>,
        has_sme2: bool,
        amx: CpuAmxSupport,
    },
}

/// Populate single-owner [`DevicePhysics`] [`seismic_measure::MeasuredCeilings`]
/// calibration from empirically probed [`HardwareProfile`](crate::hardware_profile::HardwareProfile)
/// measurements without fabricating peak bandwidth from another memory tier,
/// conflating achieved times with peak bounds, or inventing unmeasured sample
/// dispersion (`rel_iqr`).
pub fn attach_measured_hardware_profile(
    physics: &mut DevicePhysics,
    hp: &crate::hardware_profile::HardwareProfile,
) {
    let spec = physics.spec();
    let exec_key = spec.default_executor_key();
    let dram_store_key = spec.default_store_key();
    let l2_store_key = StoreKey::new(format!("l2-cache:{}", spec.device_id()));
    let descriptor = format!("hardware_profile:{exec_key}");

    // Retain the exact probe regime in the fingerprint and the measured
    // dispersion in the store. A sustained rate cannot establish a peak.
    if let Some(stream) = hp.stream.and_then(|s| s.external_tier()) {
        let mut tier = MemoryHierarchyProbe::from_measured_bandwidth(
            stream.nominal_gb_s(),
            stream.relative_iqr(),
            None,
            &format!("{descriptor}:{}", stream.operation()),
        )
        .expect("validated sustained stream evidence");
        if let Some(ns) = hp.sparse_chase_latency_ns() {
            let fp = seismic_measure::probes::probe_fingerprint(
                "memory_hierarchy_sparse_chase_ns",
                &descriptor,
                1,
            );
            let measured: seismic_measure::Measured<seismic_measure::Nanoseconds> =
                serde_json::from_value(serde_json::json!({
                    "value": ns,
                    "rel_iqr": serde_json::Value::Null,
                    "fingerprint": fp,
                }))
                .expect("validated sparse chase latency");
            tier.unloaded_latency_ns = Some(measured);
            tier.validate().expect("validated external tier with latency");
        }
        physics
            .record_memory_tier_physics(dram_store_key, tier)
            .expect("validated external tier");
    }

    // L2 / SLC is a distinct memory tier from DRAM: record it strictly on its
    // own L2 store key, never as DRAM's `peak_bw_gbs`.
    if let Some(rate) = hp.l2_bw_gb_s {
        let l2_descriptor = format!("{descriptor}:l2");
        if let Ok(l2_tier) =
            MemoryHierarchyProbe::from_measured_bandwidth(rate, None, None, &l2_descriptor)
        {
            let _ = physics.record_memory_tier_physics(l2_store_key, l2_tier);
        }
    }

    let mut rates: Vec<(PipeKind, f64)> = Vec::new();
    if hp.vec_fp32_tflops.is_finite() && hp.vec_fp32_tflops > 0.0 {
        rates.push((PipeKind::ScalarF32Fma, hp.vec_fp32_tflops * 1e3));
    }
    rates.extend(
        hp.matrix
            .rates_gops()
            .map(|(key, rate)| (PipeKind::Matrix(key), rate)),
    );
    if !rates.is_empty() {
        if let Ok(pipe_map) = PipeThroughputProbe::from_measured_rates(&rates, None, &descriptor) {
            physics.record_pipe_rates(exec_key.clone(), pipe_map);
        }
    }

    if hp.launch_overhead_us.is_finite() && hp.launch_overhead_us >= 0.0 {
        if let Ok(sub) = SubmissionQuantumProbe::from_measured_timings(
            hp.launch_overhead_us,
            None,
            None,
            &descriptor,
        ) {
            physics.record_submission_physics(exec_key, sub);
        }
    }
}

/// Single-owner authoritative [`DeviceSpec`] constructor from real backend
/// discovery facts (`CudaDeviceInfo` / `MetalDeviceInfo` / `seismic_vulkan::DeviceInfo` /
/// `CpuDeviceInfo`) and optional static cache capacities from
/// [`HardwareProfile`](crate::hardware_profile::HardwareProfile).
///
/// Never attaches empirical rates or [`seismic_measure::MeasuredCeilings`] onto
/// [`DeviceSpec`] (all empirical rates live exclusively in [`DevicePhysics`]).
pub fn build_device_spec_from_discovery(
    physical_identity: PhysicalIdentity,
    host_numa_node: seismic_topology::HostNode,
    discovery: &OpenedDeviceBackendDiscovery<'_>,
    hardware_profile: Option<&crate::hardware_profile::HardwareProfile>,
) -> Result<DeviceSpec, String> {
    if let Some(hp) = hardware_profile {
        hp.validate()?;
    }
    let limit = |name: &str, raw: u64| {
        u32::try_from(raw)
            .ok()
            .filter(|&value| value != 0)
            .ok_or_else(|| format!("invalid reported {name}: {raw}"))
    };
    let spec = match discovery {
        OpenedDeviceBackendDiscovery::Cuda { info } => {
            let props = &info.properties;
            let max_threads = limit("CUDA threads per block", props.max_group_threads.get())?;
            let max_local_size = info.max_block_dim.map(|v| v.min(max_threads));
            let max_smem = limit("CUDA shared bytes per block", props.shared_bytes_per_group.get())?;
            let max_smem_per_sm = limit("CUDA shared bytes per SM", props.shared_bytes_per_unit.get())?;
            let max_static_smem = info.max_static_shared_memory_per_block;
            let reserved_smem = info.reserved_shared_memory_per_block;
            let warp_size = limit("CUDA warp size", props.subgroup_width.get())?;
            let threads_per_unit = limit("CUDA threads per SM", props.threads_per_unit.get())?;
            let max_ctas_per_sm = info.max_blocks_per_multiprocessor
                .filter(|&value| value != 0)
                .ok_or("missing CUDA resident block limit")?;
            let max_warps_per_sm = threads_per_unit / warp_size;
            let max_regs_per_thread = limit("CUDA registers per thread", props.registers_per_thread.get())?;
            let num_sms = limit("CUDA SM count", props.units.get())?;
            let reported_l2 = props.l2_bytes.get();
            let sm_arch = info
                .compute_capability
                .major
                .saturating_mul(10)
                .saturating_add(info.compute_capability.minor);
            let has_nvfp4_mma = sm_arch >= 120 && props.fp4_mma.holds();
            let (storage, float_controls) = cuda_storage_and_float_controls(sm_arch);
            let capabilities = DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(warp_size),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: cuda_matrix_atoms(sm_arch, info.driver_max_ptx, has_nvfp4_mma),
                packed_dots: cuda_packed_dots(sm_arch),
                storage,
                float_controls,
                execution_mode_edges: Vec::new(),
            };
            let limits = HardExecutionLimits {
                max_threads_per_cta: max_threads,
                max_local_size,
                residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
                    max_ctas_per_sm,
                    max_warps_per_sm,
                    max_regs_per_thread,
                    max_regs_per_sm: info.max_registers_per_multiprocessor,
                    reg_alloc_granularity: 8,
                }),
                max_smem_bytes_per_cta: max_smem,
                max_static_smem_bytes_per_cta: max_static_smem,
                reserved_smem_bytes_per_cta: reserved_smem,
                max_param_bytes: limit("CUDA parameter bytes", info.kernel_parameter_bytes)?,
                max_grid_dim: [
                    limit("CUDA grid x", props.max_grid_x.get())?,
                    limit("CUDA grid y", props.max_grid_y.get())?,
                    limit("CUDA grid z", props.max_grid_z.get())?,
                ],
                min_buffer_alignment_bytes: u32::try_from(seismic_cuda::ALLOCATION_ALIGNMENT)
                    .unwrap_or(256)
                    .max(1),
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: Some(max_threads.div_ceil(warp_size).max(1)),
            };
            let dialect_floor = DialectVersionFloor::CudaPtx {
                sm_arch,
                ptx_major: u16::from(info.driver_max_ptx.0),
                ptx_minor: u16::from(info.driver_max_ptx.1),
            };
            let hierarchy = build_on_chip_hierarchy(
                BackendName::Cuda,
                max_smem,
                max_smem_per_sm,
                reported_l2,
                num_sms,
                host_numa_node,
                hardware_profile,
            );
            DeviceSpec::try_new(physical_identity, capabilities, limits, dialect_floor, hierarchy)
                .map_err(|e| format!("invalid CUDA DeviceSpec derived from backend discovery: {e}"))
        }
        #[cfg(target_os = "macos")]
        OpenedDeviceBackendDiscovery::Metal { info } => {
            let gpu_family = u32::from(info.apple_gpu_family());
            let msl_version = match info.language() {
                seismic_metal::device_info::LanguageVersion::V4_1 => (4, 1),
                seismic_metal::device_info::LanguageVersion::V4_0 => (4, 0),
                seismic_metal::device_info::LanguageVersion::V3_2 => (3, 2),
                seismic_metal::device_info::LanguageVersion::V3_1 => (3, 1),
                seismic_metal::device_info::LanguageVersion::V3_0 => (3, 0),
                seismic_metal::device_info::LanguageVersion::V2_4 => (2, 4),
                seismic_metal::device_info::LanguageVersion::V2_3 => (2, 3),
            };
            let props = info.properties();
            let width = limit("Metal SIMD-group width", props.subgroup_width.get())?;
            if width != 32 {
                return Err(format!("MSL lowering requires SIMD-group width 32, reported {width}"));
            }
            let max_threads = limit("Metal threads per group", info.max_total_threads_per_threadgroup())?;
            let [x, y, z] = info.max_threads_per_threadgroup();
            let max_local_size = [
                limit("Metal group x", x)?.min(max_threads),
                limit("Metal group y", y)?.min(max_threads),
                limit("Metal group z", z)?.min(max_threads),
            ];
            let max_smem = limit("Metal threadgroup memory", props.shared_bytes_per_group.get())?;
            let max_smem_per_sm = limit("Metal shared bytes per unit", props.shared_bytes_per_unit.get())?;
            let min_align = limit("Metal buffer alignment", info.buffer_alignment)?;
            let grid_max = limit("Metal grid index", seismic_metal::device_info::MSL_GRID_INDEX_MAX)?;
            let has_bf16 = info.bfloat_arithmetic();
            use seismic_metal::device_info::{TensorElement, TensorScope};
            let mut matrix_atoms = Vec::new();
            for geometry in info.tensor_geometries() {
                let (input, acc) = match geometry.element {
                    TensorElement::Half => (MatrixElem::F16, MatrixElem::F32),
                    TensorElement::Bfloat => (MatrixElem::BF16, MatrixElem::F32),
                    TensorElement::SignedByte => (MatrixElem::S8, MatrixElem::S32),
                };
                let scope = match geometry.scope {
                    TensorScope::Simdgroup => MatrixAtomScope::Subgroup,
                    TensorScope::Threadgroup(simdgroups) => MatrixAtomScope::Threadgroup { simdgroups },
                };
                matrix_atoms.push(MatrixAtomSpec {
                    m: 32,
                    n: 32,
                    k: 32,
                    a: input,
                    b: input,
                    acc,
                    scope,
                    required_subgroup_size: Some(width),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::OpaqueCooperative,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                });
            }
            let combinations = info.matrix_combinations().iter().filter_map(|c| {
                Some((
                    map_metal_dtype_to_matrix_elem(c.left)?,
                    map_metal_dtype_to_matrix_elem(c.right)?,
                    map_metal_dtype_to_matrix_elem(c.accumulator)?,
                ))
            });
            matrix_atoms.extend(metal_simdgroup_atoms(msl_version, has_bf16, combinations));
            let (storage, float_controls) = metal_storage_and_float_controls(msl_version, min_align);
            let capabilities = DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms,
                packed_dots: Vec::new(),
                storage,
                float_controls,
                execution_mode_edges: Vec::new(),
            };
            let limits = HardExecutionLimits {
                max_threads_per_cta: max_threads,
                max_local_size,
                residency: seismic_operand::ResidencyLimits::CompilerManaged,
                max_smem_bytes_per_cta: max_smem,
                max_static_smem_bytes_per_cta: max_smem,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: seismic_metal::device_info::MAX_SET_BYTES_LENGTH,
                max_grid_dim: [grid_max, grid_max, grid_max],
                min_buffer_alignment_bytes: min_align,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: Some(max_threads.div_ceil(width)),
            };
            let dialect_floor = DialectVersionFloor::MetalMsl {
                gpu_family,
                msl_major: msl_version.0,
                msl_minor: msl_version.1,
            };
            let num_sms = limit("Metal GPU core count", props.units.get())?;
            let hierarchy = build_on_chip_hierarchy(
                BackendName::Metal,
                max_smem,
                max_smem_per_sm,
                0,
                num_sms,
                host_numa_node,
                hardware_profile,
            );
            DeviceSpec::try_new(physical_identity, capabilities, limits, dialect_floor, hierarchy)
                .map_err(|e| format!("invalid Metal DeviceSpec derived from backend discovery: {e}"))
        }
        #[cfg(any(not(target_os = "macos"), feature = "coverage", test))]
        OpenedDeviceBackendDiscovery::Vulkan { info, props } => {
            let vk_major = ((info.api_version >> 22) & 0x7f) as u16;
            let vk_minor = ((info.api_version >> 12) & 0x3ff) as u16;
            let (spirv_major, spirv_minor) = if (vk_major, vk_minor) >= (1, 3) {
                (1, 6)
            } else {
                (1, 5)
            };
            let vk_props = match props {
                Some(DeviceProperties::Vulkan(p)) => Some(p),
                _ => None,
            };
            let raw = info.subgroups();
            let subgroup = raw.contract();
            let subgroup_ops = SubgroupOps::from(raw);
            subgroup.min_width().ok_or("invalid Vulkan subgroup range")?;
            let matrix_atoms = vulkan_matrix_atoms_from_discovery(
                info.cooperative_matrix_tuples(),
                &subgroup,
                vk_props,
            );
            let mut packed_dots = Vec::new();
            if info.integer_dot.supported {
                let mut sign_modes = Vec::new();
                if info.integer_dot.packed_4x8_signed_accelerated {
                    sign_modes.push(PackedDotSignMode::SignedSigned);
                }
                if info.integer_dot.packed_4x8_unsigned_accelerated {
                    sign_modes.push(PackedDotSignMode::UnsignedUnsigned);
                }
                if info.integer_dot.packed_4x8_mixed_signedness_accelerated {
                    sign_modes.push(PackedDotSignMode::MixedSignedness);
                }
                if !sign_modes.is_empty() {
                    packed_dots.push(PackedDotSpec {
                        lanes_per_acc: 4,
                        input_bits: 8,
                        intermediate_bits: 32,
                        acc_bits: 32,
                        saturates_intermediate: false,
                        saturates_acc: false,
                        packed_4x8_input: true,
                        hardware_accelerated: true,
                        sign_modes,
                    });
                }
                let mut sat_sign_modes = Vec::new();
                if info.integer_dot.packed_4x8_signed_acc_sat_accelerated {
                    sat_sign_modes.push(PackedDotSignMode::SignedSigned);
                }
                if info.integer_dot.packed_4x8_unsigned_acc_sat_accelerated {
                    sat_sign_modes.push(PackedDotSignMode::UnsignedUnsigned);
                }
                if info.integer_dot.packed_4x8_mixed_acc_sat_accelerated {
                    sat_sign_modes.push(PackedDotSignMode::MixedSignedness);
                }
                if !sat_sign_modes.is_empty() {
                    packed_dots.push(PackedDotSpec {
                        lanes_per_acc: 4,
                        input_bits: 8,
                        intermediate_bits: 32,
                        acc_bits: 32,
                        saturates_intermediate: false,
                        saturates_acc: true,
                        packed_4x8_input: true,
                        hardware_accelerated: true,
                        sign_modes: sat_sign_modes,
                    });
                }
            }
            let fma = info.shader_fma();
            let workgroup_16bit = info.storage.supports_native_workgroup_u16()
                || info.storage.supports_native_workgroup_f16();
            let workgroup_8bit = info.storage.workgroup_explicit_layout
                && info.storage.workgroup_explicit_layout_8bit
                && info.storage.shader_int8;
            let min_align = u32::try_from(info.storage.min_storage_buffer_offset_alignment)
                .unwrap_or(u32::MAX)
                .max(1);
            let storage = StorageCapabilities {
                storage_buffer_16bit: info.storage.storage_buffer_16bit_access && workgroup_16bit,
                storage_buffer_8bit: info.storage.storage_buffer_8bit_access && info.storage.shader_int8,
                push_constant_16bit: info.storage.storage_push_constant_16 && workgroup_16bit,
                workgroup_16bit,
                workgroup_explicit_layout_16bit: info.storage.supports_explicit_workgroup_16bit(),
                workgroup_8bit,
                buffer_device_address: info.storage.supports_bda(),
                descriptor_only_fallback: info.storage.requires_descriptor_only_fallback(),
                native_shared_load_width_bytes: if info.storage.workgroup_explicit_layout_scalar {
                    16
                } else {
                    4
                },
                device_coherent_memory: info.storage.vulkan_memory_model_device_scope,
                shader_int8: info.storage.shader_int8,
                shader_int16: info.storage.shader_int16,
                shader_float16: info.storage.shader_float16,
                shader_int64: info.storage.shader_int64,
                buffer_int64_atomics: info.storage.supports_buffer_int64_atomics(),
                workgroup_int64_atomics: info.storage.supports_shared_int64_atomics(),
                shader_fma_float16: fma.float16,
                shader_fma_float32: fma.float32,
                shader_fma_float64: fma.float64,
                max_storage_buffer_range: info.storage.max_storage_buffer_range,
                min_storage_buffer_offset_alignment: min_align,
            };
            let raw_float_controls = FloatControlCapabilities {
                f16: FloatWidthControlCapabilities {
                    denorm_preserve: info.float_controls.f16.denorm_preserve,
                    denorm_flush_to_zero: info.float_controls.f16.denorm_flush_to_zero,
                    signed_zero_inf_nan_preserve: info.float_controls.f16.signed_zero_inf_nan_preserve,
                    rounding_mode_rte: info.float_controls.f16.rounding_mode_rte,
                    rounding_mode_rtz: info.float_controls.f16.rounding_mode_rtz,
                },
                f32: FloatWidthControlCapabilities {
                    denorm_preserve: info.float_controls.f32.denorm_preserve,
                    denorm_flush_to_zero: info.float_controls.f32.denorm_flush_to_zero,
                    signed_zero_inf_nan_preserve: info.float_controls.f32.signed_zero_inf_nan_preserve,
                    rounding_mode_rte: info.float_controls.f32.rounding_mode_rte,
                    rounding_mode_rtz: info.float_controls.f32.rounding_mode_rtz,
                },
                f64: FloatWidthControlCapabilities {
                    denorm_preserve: info.float_controls.f64.denorm_preserve,
                    denorm_flush_to_zero: info.float_controls.f64.denorm_flush_to_zero,
                    signed_zero_inf_nan_preserve: info.float_controls.f64.signed_zero_inf_nan_preserve,
                    rounding_mode_rte: info.float_controls.f64.rounding_mode_rte,
                    rounding_mode_rtz: info.float_controls.f64.rounding_mode_rtz,
                },
                denorm_behavior_independence: map_vulkan_float_independence(
                    info.float_controls.denorm_behavior_independence,
                ),
                rounding_mode_independence: map_vulkan_float_independence(
                    info.float_controls.rounding_mode_independence,
                ),
            };
            let float_controls =
                apply_vulkan_float_control_probes(raw_float_controls, vk_props);
            let max_threads = vk_props
                .map(|p| nonzero_or_u32(p.max_group_threads.get(), info.limits.max_group_invocations.max(1)))
                .unwrap_or_else(|| info.limits.max_group_invocations.max(1));
            let max_local_size = [
                u32::try_from(info.limits.max_group_size[0]).unwrap_or(max_threads).min(max_threads).max(1),
                u32::try_from(info.limits.max_group_size[1]).unwrap_or(max_threads).min(max_threads).max(1),
                u32::try_from(info.limits.max_group_size[2]).unwrap_or(max_threads).min(max_threads).max(1),
            ];
            let max_smem = vk_props
                .map(|p| nonzero_or_u32(p.shared_bytes_per_group.get(), info.limits.max_shared_memory_bytes))
                .unwrap_or(info.limits.max_shared_memory_bytes);
            let max_smem_per_sm = vk_props
                .map(|p| nonzero_or_u32(p.shared_bytes_per_unit.get(), max_smem))
                .unwrap_or(max_smem);
            let num_sms = vk_props.map(|p| clamp_u32(p.units.get(), 1)).unwrap_or(1);
            let capabilities = DeviceCapabilities {
                subgroup,
                subgroup_ops,
                matrix_atoms,
                packed_dots,
                storage,
                float_controls,
                execution_mode_edges: Vec::new(),
            };
            let limits = HardExecutionLimits {
                max_threads_per_cta: max_threads,
                max_local_size,
                residency: seismic_operand::ResidencyLimits::CompilerManaged,
                max_smem_bytes_per_cta: max_smem,
                max_static_smem_bytes_per_cta: max_smem,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: info.limits.max_push_constants_size,
                max_grid_dim: [
                    u32::try_from(info.limits.max_group_count[0]).unwrap_or(u32::MAX).max(1),
                    u32::try_from(info.limits.max_group_count[1]).unwrap_or(u32::MAX).max(1),
                    u32::try_from(info.limits.max_group_count[2]).unwrap_or(u32::MAX).max(1),
                ],
                min_buffer_alignment_bytes: min_align,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: (raw.max_compute_workgroup_subgroups > 0)
                    .then_some(raw.max_compute_workgroup_subgroups),
            };
            let dialect_floor = DialectVersionFloor::VulkanSpirv {
                api_major: vk_major,
                api_minor: vk_minor,
                spirv_major,
                spirv_minor,
            };
            let hierarchy = build_on_chip_hierarchy(
                BackendName::Vulkan,
                max_smem,
                max_smem_per_sm,
                0,
                num_sms,
                host_numa_node,
                hardware_profile,
            );
            DeviceSpec::try_new(physical_identity, capabilities, limits, dialect_floor, hierarchy)
                .map_err(|e| format!("invalid Vulkan DeviceSpec derived from backend discovery: {e}"))
        }
        OpenedDeviceBackendDiscovery::Cpu {
            info,
            props,
            has_sme2,
            amx,
        } => {
            let CpuTarget {
                arch,
                simd_lanes,
                max_threads_per_cta,
                native_f16_fma: has_native_f16,
                packed_dots,
                mut matrix_atoms,
                ..
            } = CpuTarget::from_probe(info)?;
            let eff_sme2 = arch == CpuArchKind::Aarch64 && *has_sme2;
            let eff_amx = arch == CpuArchKind::X86_64 && amx.any_usable();
            let storage = StorageCapabilities {
                storage_buffer_16bit: true,
                storage_buffer_8bit: true,
                push_constant_16bit: false,
                workgroup_16bit: true,
                workgroup_explicit_layout_16bit: false,
                workgroup_8bit: true,
                buffer_device_address: true,
                descriptor_only_fallback: false,
                native_shared_load_width_bytes: 16,
                device_coherent_memory: true,
                shader_int8: true,
                shader_int16: true,
                shader_float16: has_native_f16,
                shader_int64: true,
                buffer_int64_atomics: true,
                workgroup_int64_atomics: true,
                shader_fma_float16: has_native_f16,
                shader_fma_float32: true,
                shader_fma_float64: true,
                max_storage_buffer_range: u64::from(u32::MAX),
                min_storage_buffer_offset_alignment: std::mem::align_of::<f32>() as u32,
            };
            let ieee_rte = FloatWidthControlCapabilities {
                denorm_preserve: true,
                denorm_flush_to_zero: false,
                signed_zero_inf_nan_preserve: true,
                rounding_mode_rte: true,
                rounding_mode_rtz: false,
            };
            let float_controls = FloatControlCapabilities {
                f16: if has_native_f16 {
                    ieee_rte
                } else {
                    FloatWidthControlCapabilities::default()
                },
                f32: ieee_rte,
                f64: ieee_rte,
                denorm_behavior_independence: FloatControlsIndependence::None,
                rounding_mode_independence: FloatControlsIndependence::None,
            };
            let mut execution_mode_edges = Vec::new();
            if eff_sme2 {
                // Discovery establishes the mode only. The streaming vector
                // length and executable streaming kernels need independent
                // evidence before publishing a concrete matrix atom.
                execution_mode_edges.push(ExecutionModeEdge {
                    kind: ExecutionModeKind::StreamingMatrix,
                    enter_cost_ns: 0,
                    exit_cost_ns: 0,
                    clobbers_vector_regs: true,
                    cluster_shared_unit: true,
                });
            }
            if eff_amx {
                let edge_idx = u16::try_from(execution_mode_edges.len())
                    .expect("execution_mode_edges fits in u16");
                execution_mode_edges.push(ExecutionModeEdge {
                    kind: ExecutionModeKind::TileConfig,
                    enter_cost_ns: 0,
                    exit_cost_ns: 0,
                    clobbers_vector_regs: false,
                    cluster_shared_unit: false,
                });
                let mk_amx = |k, a, b, acc| MatrixAtomSpec {
                    m: 16,
                    n: 16,
                    k,
                    a,
                    b,
                    acc,
                    scope: MatrixAtomScope::Thread,
                    required_subgroup_size: None,
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::ExplicitLaneMap,
                    saturating_accumulation: false,
                    mode_edge_index: Some(edge_idx),
                    loader_a: None,
                    loader_b: None,
                };
                if amx.int8 {
                    matrix_atoms.push(mk_amx(
                        64,
                        MatrixElem::S8,
                        MatrixElem::S8,
                        MatrixElem::S32,
                    ));
                }
                if amx.bf16 {
                    matrix_atoms.push(mk_amx(
                        32,
                        MatrixElem::BF16,
                        MatrixElem::BF16,
                        MatrixElem::F32,
                    ));
                }
                if amx.fp16 {
                    matrix_atoms.push(mk_amx(
                        32,
                        MatrixElem::F16,
                        MatrixElem::F16,
                        MatrixElem::F32,
                    ));
                }
            }
            let cpu_props = match props {
                Some(DeviceProperties::Cpu(p)) => Some(p),
                _ => None,
            };
            let units = cpu_props.map(|p| clamp_u32(p.units.get(), 1)).unwrap_or(1);
            // Workers divide the grid. Each executes a block in one or more
            // packets, with the backend's block limit even on a single core.
            let capabilities = DeviceCapabilities {
                subgroup: SubgroupContract::NoSubgroup,
                subgroup_ops: SubgroupOps::NONE,
                matrix_atoms,
                packed_dots,
                storage,
                float_controls,
                execution_mode_edges,
            };
            let limits = HardExecutionLimits {
                max_threads_per_cta,
                max_local_size: [max_threads_per_cta, 1, 1],
                residency: seismic_operand::ResidencyLimits::Cpu,
                max_smem_bytes_per_cta: 64 * 1024,
                max_static_smem_bytes_per_cta: 64 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [u32::MAX, u32::MAX, u32::MAX],
                min_buffer_alignment_bytes: std::mem::align_of::<f32>() as u32,
                supports_in_dispatch_host_poll: true,
                max_subgroups_per_cta: None,
            };
            let dialect_floor = DialectVersionFloor::CpuIsa { arch, simd_lanes };
            let hierarchy = build_on_chip_hierarchy(
                BackendName::Cpu,
                64 * 1024,
                64 * 1024,
                0,
                units,
                host_numa_node,
                hardware_profile,
            );
            DeviceSpec::try_new(physical_identity, capabilities, limits, dialect_floor, hierarchy)
                .map_err(|e| format!("invalid CPU DeviceSpec derived from backend discovery: {e}"))
        }
    }?;
    Ok(spec)
}

pub(crate) fn device_spec_from_opened_parts(
    physical_identity: PhysicalIdentity,
    host_numa_node: seismic_topology::HostNode,
    cache: seismic_topology::CacheSize,
    _executor: &Executor,
    kind: &OpenedKind,
    _vulkan_props: &DeviceProperties,
    hardware_profile: Option<&crate::hardware_profile::HardwareProfile>,
) -> Result<DeviceSpec, String> {
    let mut spec = match kind {
        OpenedKind::Cuda(opened) => build_device_spec_from_discovery(
            physical_identity,
            host_numa_node,
            &OpenedDeviceBackendDiscovery::Cuda {
                info: opened.info(),
            },
            hardware_profile,
        ),
        #[cfg(target_os = "macos")]
        OpenedKind::Metal(opened) => build_device_spec_from_discovery(
            physical_identity,
            host_numa_node,
            &OpenedDeviceBackendDiscovery::Metal {
                info: opened.info(),
            },
            hardware_profile,
        ),
        #[cfg(not(target_os = "macos"))]
        OpenedKind::Vulkan(opened) => build_device_spec_from_discovery(
            physical_identity,
            host_numa_node,
            &OpenedDeviceBackendDiscovery::Vulkan {
                info: opened.service().info(),
                props: Some(_vulkan_props),
            },
            hardware_profile,
        ),
        OpenedKind::Cpu(opened) => {
            let pool = opened.executor();
            let props = DeviceProperties::Cpu(*pool.properties());
            host_cpu_spec(
                physical_identity, host_numa_node, Some(&props), hardware_profile,
                pool.instructions(), pool.sibling_owners(),
            )
        }
    }?;
    // Populate L2 capacity strictly from hardware/OS discovery (`DeviceSpec` single owner)
    // whenever backend properties omitted it (e.g. CPU sysctl/sysfs or topology cache report).
    let discovered_l2 = if matches!(kind, OpenedKind::Cpu(_)) {
        crate::hardware_profile::query_cpu_l2_bytes()
            .filter(|&b| b > 0)
            .or_else(|| (cache.bytes > 0).then_some(cache.bytes))
    } else {
        (cache.bytes > 0).then_some(cache.bytes)
    };
    if spec.reported_l2_capacity_bytes().is_none() {
        if let Some(l2_bytes) = discovered_l2 {
            let mut hierarchy = spec.hierarchy().clone();
            if let Some(l2_level) = hierarchy
                .memory_levels
                .iter_mut()
                .find(|l| l.role == seismic_operand::MemoryLevelRole::L2)
            {
                l2_level.capacity_bytes = Some(l2_bytes);
                spec = spec
                    .with_hierarchy(hierarchy)
                    .map_err(|e| format!("failed to attach discovered L2 capacity: {e}"))?;
            }
        }
    }
    Ok(spec)
}

/// Project the backend's instruction permissions onto the code generator's
/// explicit target vocabulary. Worker counts never select a vector packet.
fn cpu_info(
    instructions: seismic_cpu::Instructions,
    physical_cores: usize,
    logical_cores: usize,
) -> seismic_codegen::cpu::CpuDeviceInfo {
    use seismic_codegen::cpu::CpuDeviceInfo;
    match instructions {
        seismic_cpu::Instructions::X86 { avx2, avx512f, vnni, fp16, bf16, .. } => CpuDeviceInfo {
            arch: "x86_64",
            physical_cores,
            logical_cores,
            isa: CpuDeviceInfo::select_x86_isa(vnni, avx512f, avx2),
            has_avx2: avx2,
            has_avx512f: avx512f,
            has_avx512vnni: vnni,
            has_avx512fp16: fp16,
            has_avx512bf16: bf16,
            ..Default::default()
        },
        seismic_cpu::Instructions::Arm { neon, dotprod, i8mm, fp16, .. } => CpuDeviceInfo {
            arch: "aarch64",
            physical_cores,
            logical_cores,
            isa: CpuDeviceInfo::select_aarch64_isa(neon, dotprod, i8mm),
            has_neon: neon,
            has_neon_dotprod: dotprod,
            has_neon_i8mm: i8mm,
            has_neon_fp16: fp16,
            ..Default::default()
        },
    }
}

/// Local CPU for offline compiler diagnostics. Live dispatch uses its opened pool.
pub fn cpu_device_info() -> seismic_codegen::cpu::CpuDeviceInfo {
    let processors = seismic_discovery::unplaced_processors();
    let physical = processors.cores().map_or(0, |count| count.get());
    cpu_info(seismic_cpu::Instructions::host(), physical, processors.quota().get())
}

fn host_cpu_spec(
    physical_identity: PhysicalIdentity,
    host_numa_node: seismic_topology::HostNode,
    props: Option<&DeviceProperties>,
    hardware_profile: Option<&crate::hardware_profile::HardwareProfile>,
    instructions: seismic_cpu::Instructions,
    siblings: &[u32],
) -> Result<DeviceSpec, String> {
    let (has_sme2, amx) = match instructions {
        seismic_cpu::Instructions::X86 { amx, .. } => (false, amx),
        seismic_cpu::Instructions::Arm { sme2, .. } => (sme2, CpuAmxSupport::NONE),
    };
    let physical = match props {
        Some(DeviceProperties::Cpu(cpu)) => cpu.units.get() as usize,
        _ => 0,
    };
    // Keep the inventory in CpuDeviceInfo. Only the physical prefix runs
    // calibration, so it is the only placement authorized for this target.
    // A sibling mapping requires its own simultaneous-service evidence.
    build_device_spec_from_discovery(
        physical_identity,
        host_numa_node,
        &OpenedDeviceBackendDiscovery::Cpu {
            info: &cpu_info(instructions, physical, physical + siblings.len()),
            props,
            has_sme2,
            amx,
        },
        hardware_profile,
    )
}

/// Estimate a discovered local executor before opening. The CPU is this host.
/// Fixed offline presets supply their own ISA facts instead.
pub fn device_spec_from_topology(executor: &Executor) -> DeviceSpec {
    let props = executor.properties();
    match executor.backend() {
        BackendName::Cuda => cuda_device_spec_from_props(
            props,
            Some(
                executor
                    .cuda_compute_capability()
                    .expect("CUDA executor carries discovered compute capability"),
            ),
        ),
        BackendName::Metal => metal_device_spec_from_props_with_family(
            props,
            executor.forms_tensor_operations(),
            executor.metal_gpu_family(),
        ),
        BackendName::Vulkan => vulkan_device_spec_from_props(props),
        BackendName::Cpu => host_cpu_spec(
            PhysicalIdentity::Registry(0),
            seismic_topology::HostNode::Node(0),
            props.as_ref(),
            None,
            seismic_cpu::Instructions::host(),
            &[],
        )
        .expect("the discovered local CPU has a supported architecture"),
    }
}

/// Build an offline/floor CUDA [`DeviceSpec`] from optional [`DeviceProperties`]
/// and optional `(major, minor)` compute capability.
pub fn cuda_device_spec_from_props(
    props: Option<DeviceProperties>,
    compute_capability: Option<(u16, u16)>,
) -> DeviceSpec {
    let floor = BackendFloor(BackendName::Cuda);
    let (
        raw_max_threads,
        raw_threads_per_unit,
        raw_subgroup_width,
        raw_max_smem,
        raw_max_smem_per_sm,
        raw_regs_per_thread,
        raw_regs_per_block,
        reported_fp4_mma,
        raw_grid_x,
        raw_grid_y,
        raw_grid_z,
        raw_units,
    ) = match &props {
        Some(DeviceProperties::Cuda(p)) => (
            p.max_group_threads.get(),
            p.threads_per_unit.get(),
            p.subgroup_width.get(),
            p.shared_bytes_per_group.get(),
            p.shared_bytes_per_unit.get(),
            p.registers_per_thread.get(),
            p.registers_per_group.get(),
            p.fp4_mma.holds(),
            p.max_grid_x.get(),
            p.max_grid_y.get(),
            p.max_grid_z.get(),
            p.units.get(),
        ),
        _ => (
            floor.value("max_group_threads"),
            floor.value("threads_per_unit"),
            floor.value("subgroup_width"),
            floor.value("shared_bytes_per_group"),
            floor.value("shared_bytes_per_unit"),
            floor.value("registers_per_thread"),
            floor.value("registers_per_group"),
            floor.value("fp4_mma") != 0,
            floor.value("max_grid_x"),
            floor.value("max_grid_y"),
            floor.value("max_grid_z"),
            floor.value("units"),
        ),
    };
    let max_threads = nonzero_or_u32(raw_max_threads, 1024);
    let threads_per_unit = nonzero_or_u32(raw_threads_per_unit, max_threads);
    let subgroup_width = nonzero_or_u32(raw_subgroup_width, 32);
    let max_ctas_per_sm = (threads_per_unit / 64).clamp(1, 32);
    let max_smem = nonzero_or_u32(raw_max_smem, 4096);
    let max_smem_per_sm = nonzero_or_u32(raw_max_smem_per_sm, max_smem).max(max_smem);
    let max_regs_per_block = nonzero_or_u32(raw_regs_per_block, 65_536);
    let max_regs_per_thread = nonzero_or_u32(raw_regs_per_thread, 255).min(max_regs_per_block);
    let (major, minor) = compute_capability.expect(
        "CUDA DeviceSpec requires explicit compute_capability (major, minor); silent SM80 downgrade is forbidden",
    );
    let sm_arch = major.saturating_mul(10).saturating_add(minor);
    let has_nvfp4_mma = sm_arch >= 120 && reported_fp4_mma;
    let (ptx_major, ptx_minor) = PtxTarget::from_sm_code(sm_arch).baseline_ptx_version();
    let (storage, float_controls) = cuda_storage_and_float_controls(sm_arch);
    let limits = HardExecutionLimits {
        max_threads_per_cta: max_threads,
        max_local_size: [max_threads, max_threads, max_threads.min(64).max(1)],
        residency: seismic_operand::ResidencyLimits::Reported(seismic_operand::ReportedResidency {
            max_ctas_per_sm,
            max_warps_per_sm: (threads_per_unit / subgroup_width).clamp(1, 64),
            max_regs_per_thread,
            // Offline floor only. A legal block must fit in one SM. Live
            // targets query the full register file independently.
            max_regs_per_sm: max_regs_per_block,
            reg_alloc_granularity: 8,
        }),
        max_smem_bytes_per_cta: max_smem,
        max_static_smem_bytes_per_cta: max_smem.min(49_152),
        reserved_smem_bytes_per_cta: 0,
        max_param_bytes: 4096,
        max_grid_dim: [
            nonzero_or_u32(raw_grid_x, 1),
            nonzero_or_u32(raw_grid_y, 1),
            nonzero_or_u32(raw_grid_z, 1),
        ],
        min_buffer_alignment_bytes: 256,
        supports_in_dispatch_host_poll: true,
        max_subgroups_per_cta: Some(max_threads.div_ceil(subgroup_width).max(1)),
    };
    let hierarchy = build_on_chip_hierarchy(
        BackendName::Cuda,
        max_smem,
        max_smem_per_sm,
        0,
        nonzero_or_u32(raw_units, 1),
        seismic_topology::HostNode::Node(0),
        None,
    );
    DeviceSpec::try_new(
        PhysicalIdentity::Registry(0),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(subgroup_width),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms: cuda_matrix_atoms(sm_arch, (ptx_major, ptx_minor), has_nvfp4_mma),
            packed_dots: cuda_packed_dots(sm_arch),
            storage,
            float_controls,
            execution_mode_edges: Vec::new(),
        },
        limits,
        DialectVersionFloor::CudaPtx {
            sm_arch,
            ptx_major: u16::from(ptx_major),
            ptx_minor: u16::from(ptx_minor),
        },
        hierarchy,
    )
    .expect("valid CUDA floor DeviceSpec")
}

/// Build an offline/floor Metal [`DeviceSpec`] from optional [`DeviceProperties`].
pub fn metal_device_spec_from_props(
    props: Option<DeviceProperties>,
    forms_tensor_operations: bool,
) -> DeviceSpec {
    metal_device_spec_from_props_with_family(props, forms_tensor_operations, None)
}

/// Build an offline/floor Metal [`DeviceSpec`] from optional [`DeviceProperties`]
/// and an optional discovered Apple Silicon GPU family generation (`8`, `9`, `10`).
pub fn metal_device_spec_from_props_with_family(
    props: Option<DeviceProperties>,
    forms_tensor_operations: bool,
    discovered_family: Option<u8>,
) -> DeviceSpec {
    let floor = BackendFloor(BackendName::Metal);
    let (
        raw_max_threads,
        raw_subgroup_width,
        raw_max_smem,
        raw_max_smem_per_sm,
        reported_tensor_ops,
        raw_grid_x,
        raw_grid_y,
        raw_grid_z,
        raw_units,
    ) = match &props {
        Some(DeviceProperties::Metal(p)) => (
            p.max_group_threads.get(),
            p.subgroup_width.get(),
            p.shared_bytes_per_group.get(),
            p.shared_bytes_per_unit.get(),
            p.tensor_ops.holds(),
            p.max_grid_x.get(),
            p.max_grid_y.get(),
            p.max_grid_z.get(),
            p.units.get(),
        ),
        _ => (
            floor.value("max_group_threads"),
            floor.value("subgroup_width"),
            floor.value("shared_bytes_per_group"),
            floor.value("shared_bytes_per_unit"),
            floor.value("tensor_ops") != 0,
            floor.value("max_grid_x"),
            floor.value("max_grid_y"),
            floor.value("max_grid_z"),
            floor.value("units"),
        ),
    };
    let max_threads = nonzero_or_u32(raw_max_threads, 1024);
    let subgroup_width = nonzero_or_u32(raw_subgroup_width, 32);
    let max_smem = nonzero_or_u32(raw_max_smem, 32_768);
    let max_smem_per_sm = nonzero_or_u32(raw_max_smem_per_sm, max_smem).max(max_smem);
    let has_tensor_ops = reported_tensor_ops || forms_tensor_operations;
    let gpu_family = if has_tensor_ops {
        discovered_family.unwrap_or(10).max(10)
    } else {
        discovered_family.unwrap_or(8)
    };
    let msl_version = if gpu_family >= 10 { (4, 0) } else { (3, 2) };
    let has_bf16 = gpu_family >= 9;
    let mut matrix_atoms = Vec::new();
    if has_tensor_ops {
        let mut nax_scopes = vec![MatrixAtomScope::Subgroup];
        for sg in [2u8, 4u8] {
            if max_threads >= u32::from(sg) * subgroup_width {
                nax_scopes.push(MatrixAtomScope::Threadgroup {
                    simdgroups: std::num::NonZeroU8::new(sg).unwrap(),
                });
            }
        }
        for (a, b, acc) in [
            (MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
            (MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32),
            (MatrixElem::S8, MatrixElem::S8, MatrixElem::S32),
        ] {
            if a == MatrixElem::BF16 && !has_bf16 {
                continue;
            }
            for &scope in &nax_scopes {
                matrix_atoms.push(MatrixAtomSpec {
                    m: 32,
                    n: 32,
                    k: 32,
                    a,
                    b,
                    acc,
                    scope,
                    required_subgroup_size: Some(subgroup_width),
                    scale_support: MatrixScaleSupport::None,
                    layout: MatrixLayoutTransparency::OpaqueCooperative,
                    saturating_accumulation: false,
                    mode_edge_index: None,
                    loader_a: None,
                    loader_b: None,
                });
            }
        }
    }
    for (a, b, acc) in [
        (MatrixElem::F16, MatrixElem::F16, MatrixElem::F32),
        (MatrixElem::F32, MatrixElem::F32, MatrixElem::F32),
    ] {
        matrix_atoms.push(MatrixAtomSpec {
            m: 8,
            n: 8,
            k: 8,
            a,
            b,
            acc,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        });
    }
    if has_bf16 {
        matrix_atoms.push(MatrixAtomSpec {
            m: 8,
            n: 8,
            k: 8,
            a: MatrixElem::BF16,
            b: MatrixElem::BF16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        });
    }
    let (storage, float_controls) = metal_storage_and_float_controls(msl_version, 16);
    let limits = HardExecutionLimits {
        max_threads_per_cta: max_threads,
        max_local_size: [max_threads, max_threads, max_threads],
        residency: seismic_operand::ResidencyLimits::CompilerManaged,
        max_smem_bytes_per_cta: max_smem,
        max_static_smem_bytes_per_cta: max_smem,
        reserved_smem_bytes_per_cta: 0,
        max_param_bytes: 4096,
        max_grid_dim: [
            nonzero_or_u32(raw_grid_x, 1),
            nonzero_or_u32(raw_grid_y, 1),
            nonzero_or_u32(raw_grid_z, 1),
        ],
        min_buffer_alignment_bytes: 16,
        supports_in_dispatch_host_poll: true,
        max_subgroups_per_cta: Some(max_threads.div_ceil(subgroup_width).max(1)),
    };
    let hierarchy = build_on_chip_hierarchy(
        BackendName::Metal,
        max_smem,
        max_smem_per_sm,
        0,
        nonzero_or_u32(raw_units, 1),
        seismic_topology::HostNode::Node(0),
        None,
    );
    DeviceSpec::try_new(
        PhysicalIdentity::Registry(0),
        DeviceCapabilities {
            subgroup: SubgroupContract::GuaranteedFixed(subgroup_width),
            subgroup_ops: SubgroupOps::FULL,
            matrix_atoms,
            packed_dots: Vec::new(),
            storage,
            float_controls,
            execution_mode_edges: Vec::new(),
        },
        limits,
        DialectVersionFloor::MetalMsl {
            gpu_family: u32::from(gpu_family),
            msl_major: msl_version.0,
            msl_minor: msl_version.1,
        },
        hierarchy,
    )
    .expect("valid Metal floor DeviceSpec")
}

/// Build an offline/floor Vulkan [`DeviceSpec`] from optional [`DeviceProperties`].
pub fn vulkan_device_spec_from_props(props: Option<DeviceProperties>) -> DeviceSpec {
    let floor = BackendFloor(BackendName::Vulkan);
    let (
        raw_subgroup,
        raw_max_threads,
        raw_max_smem,
        raw_max_smem_per_sm,
        has_mixed_dot,
        has_fma_32,
        has_float16,
        props_has_coop_mat,
        raw_grid_x,
        raw_grid_y,
        raw_grid_z,
        raw_units,
    ) = match &props {
        Some(DeviceProperties::Vulkan(p)) => (
            p.subgroup_width,
            p.max_group_threads.get(),
            p.shared_bytes_per_group.get(),
            p.shared_bytes_per_unit.get(),
            p.mixed_dot.holds(),
            p.fma_32.holds(),
            p.float16.holds(),
            p.matrix.holds(),
            p.max_grid_x.get(),
            p.max_grid_y.get(),
            p.max_grid_z.get(),
            p.units.get(),
        ),
        _ => (
            {
                let width = floor.value("subgroup_width") as u32;
                seismic_lang::device::VulkanSubgroupCapabilities {
                    default_subgroup_size: width,
                    min_subgroup_size: width,
                    max_subgroup_size: width,
                    compute_full_subgroups: true,
                    basic: true,
                    vote: true,
                    ballot: true,
                    shuffle: true,
                    arithmetic: true,
                    ..Default::default()
                }
            },
            floor.value("max_group_threads"),
            floor.value("shared_bytes_per_group"),
            floor.value("shared_bytes_per_unit"),
            floor.value("mixed_dot") != 0,
            floor.value("fma_32") != 0,
            true,
            floor.value("matrix") != 0,
            floor.value("max_grid_x"),
            floor.value("max_grid_y"),
            floor.value("max_grid_z"),
            floor.value("units"),
        ),
    };
    let subgroup = raw_subgroup.contract();
    let subgroup_width = subgroup.fixed_width_or_scalar();
    let max_threads = nonzero_or_u32(raw_max_threads, 1024);
    let max_smem = nonzero_or_u32(raw_max_smem, 16_384);
    let max_smem_per_sm = nonzero_or_u32(raw_max_smem_per_sm, max_smem).max(max_smem);
    let matrix_atoms = if props_has_coop_mat && has_float16
        && subgroup_width == seismic_lang::device::VULKAN_MATRIX_PROBE_WIDTH
        && subgroup.supports_require_full_subgroups()
    {
        vec![MatrixAtomSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(subgroup_width),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        }]
    } else {
        Vec::new()
    };
    let packed_dots = if has_mixed_dot {
        vec![PackedDotSpec {
            lanes_per_acc: 4,
            input_bits: 8,
            intermediate_bits: 32,
            acc_bits: 32,
            saturates_intermediate: false,
            saturates_acc: false,
            packed_4x8_input: true,
            hardware_accelerated: true,
            sign_modes: vec![
                PackedDotSignMode::SignedSigned,
                PackedDotSignMode::UnsignedUnsigned,
                PackedDotSignMode::MixedSignedness,
            ],
        }]
    } else {
        Vec::new()
    };
    let storage = StorageCapabilities {
        storage_buffer_16bit: has_float16,
        storage_buffer_8bit: true,
        push_constant_16bit: false,
        workgroup_16bit: true,
        workgroup_explicit_layout_16bit: true,
        workgroup_8bit: true,
        buffer_device_address: true,
        descriptor_only_fallback: false,
        native_shared_load_width_bytes: 16,
        device_coherent_memory: true,
        shader_int8: true,
        shader_int16: true,
        shader_float16: has_float16,
        shader_int64: true,
        buffer_int64_atomics: true,
        workgroup_int64_atomics: false,
        shader_fma_float16: false,
        shader_fma_float32: has_fma_32,
        shader_fma_float64: false,
        max_storage_buffer_range: u64::from(u32::MAX),
        min_storage_buffer_offset_alignment: 16,
    };
    let limits = HardExecutionLimits {
        max_threads_per_cta: max_threads,
        max_local_size: [max_threads, max_threads, max_threads.min(64).max(1)],
        residency: seismic_operand::ResidencyLimits::CompilerManaged,
        max_smem_bytes_per_cta: max_smem,
        max_static_smem_bytes_per_cta: max_smem,
        reserved_smem_bytes_per_cta: 0,
        max_param_bytes: 128,
        max_grid_dim: [
            nonzero_or_u32(raw_grid_x, 65_535),
            nonzero_or_u32(raw_grid_y, 65_535),
            nonzero_or_u32(raw_grid_z, 65_535),
        ],
        min_buffer_alignment_bytes: 16,
        supports_in_dispatch_host_poll: false,
        max_subgroups_per_cta: (raw_subgroup.max_compute_workgroup_subgroups > 0)
            .then_some(raw_subgroup.max_compute_workgroup_subgroups),
    };
    let hierarchy = build_on_chip_hierarchy(
        BackendName::Vulkan,
        max_smem,
        max_smem_per_sm,
        0,
        nonzero_or_u32(raw_units, 1),
        seismic_topology::HostNode::Node(0),
        None,
    );
    DeviceSpec::try_new(
        PhysicalIdentity::Registry(0),
        DeviceCapabilities {
            subgroup,
            subgroup_ops: SubgroupOps::from(&raw_subgroup),
            matrix_atoms,
            packed_dots,
            storage,
            float_controls: FloatControlCapabilities::default(),
            execution_mode_edges: Vec::new(),
        },
        limits,
        DialectVersionFloor::VulkanSpirv {
            api_major: 1,
            api_minor: 3,
            spirv_major: 1,
            spirv_minor: 6,
        },
        hierarchy,
    )
    .expect("valid Vulkan floor DeviceSpec")
}

/// Deterministic inspection fixture for the x86-64 architectural baseline.
/// The supplied properties describe resources. They cannot grant optional
/// instructions, OS tile state or features of the inspecting computer.
pub fn x86_64_baseline_device_spec(props: Option<DeviceProperties>) -> DeviceSpec {
    let info = seismic_codegen::cpu::CpuDeviceInfo {
        arch: "x86_64",
        ..Default::default()
    };
    build_device_spec_from_discovery(
        PhysicalIdentity::Registry(0),
        seismic_topology::HostNode::Node(0),
        &OpenedDeviceBackendDiscovery::Cpu {
            info: &info,
            props: props.as_ref(),
            has_sme2: false,
            amx: CpuAmxSupport::NONE,
        },
        None,
    )
    .expect("valid x86-64 baseline")
}

pub(crate) fn backend_target_from_device_spec(device: &DeviceSpec) -> BackendTarget {
    let caps = device.capabilities();
    let has_bf16 = caps
        .matrix_atoms
        .iter()
        .any(|a| a.a == MatrixElem::BF16 || a.b == MatrixElem::BF16);
    match device.dialect_floor() {
        DialectVersionFloor::CudaPtx { sm_arch, .. } => BackendTarget::Cuda {
            sm_arch,
            has_nvfp4_mma: caps
                .matrix_atoms
                .iter()
                .any(|a| a.a == MatrixElem::NvFp4 || a.b == MatrixElem::NvFp4),
            has_dp4a: !caps.packed_dots.is_empty(),
            has_bf16,
        },
        DialectVersionFloor::MetalMsl { gpu_family, .. } => BackendTarget::Metal {
            gpu_family,
            has_simdgroup_matrix: !caps.matrix_atoms.is_empty(),
            has_nax_int8: caps
                .matrix_atoms
                .iter()
                .any(|a| a.a == MatrixElem::S8 && a.b == MatrixElem::S8),
            has_bf16,
        },
        DialectVersionFloor::VulkanSpirv { .. } => BackendTarget::Vulkan {
            subgroup_size: caps.subgroup.fixed_width_or_scalar(),
            has_coop_mat: !caps.matrix_atoms.is_empty(),
            has_int8_coop_mat: caps
                .matrix_atoms
                .iter()
                .any(|a| a.a == MatrixElem::S8 && a.b == MatrixElem::S8),
            has_int_dot: !caps.packed_dots.is_empty(),
            has_bf16,
        },
        DialectVersionFloor::CpuIsa { arch, simd_lanes } => BackendTarget::Cpu {
            // The operand planner uses this flag to require streaming mode.
            // A standalone mode edge or non-streaming NEON atom is insufficient.
            has_sme2: arch == CpuArchKind::Aarch64
                && caps.matrix_atoms.iter().any(|atom| {
                    atom.mode_edge_index
                        .and_then(|index| caps.execution_mode_edges.get(usize::from(index)))
                        .is_some_and(|edge| edge.kind == ExecutionModeKind::StreamingMatrix)
                }),
            has_neon_sdot: arch == CpuArchKind::Aarch64
                && CpuTarget::supports_direct_dot(&caps.packed_dots, PackedDotSignMode::SignedSigned),
            has_avx512_vnni: arch == CpuArchKind::X86_64
                && simd_lanes == 16
                && CpuTarget::supports_direct_dot(&caps.packed_dots, PackedDotSignMode::MixedSignedness),
        },
    }
}

pub(crate) fn target_capabilities_from_device_spec(
    device: &DeviceSpec,
    batch_m: u32,
) -> TargetCapabilities {
    let caps = device.capabilities();
    TargetCapabilities {
        backend: backend_target_from_device_spec(device),
        batch_m,
        subgroup: caps.subgroup.clone(),
        subgroup_ops: caps.subgroup_ops,
        matrix_atoms: caps.matrix_atoms.clone(),
        packed_dots: caps.packed_dots.clone(),
        storage: caps.storage,
        execution_mode_edges: caps.execution_mode_edges.clone(),
    }
}

/// Single-owner scratch workspace and per-launch placement result derived
/// directly from [`ProgramScratchWorkspacePlan`] and per-launch
/// [`LaunchLocalSmemLayout`]s.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArtifactScratchWorkspace {
    /// Complete single-owner program scratch workspace plan.
    pub workspace_plan: ProgramScratchWorkspacePlan,
    /// Whether a bound `scratch_workspace` buffer is required at
    /// `workspace_buffer_ordinal`.
    pub workspace_allocated: bool,
    /// ABI buffer ordinal assigned to `scratch_workspace`, if allocated.
    pub workspace_buffer_ordinal: Option<usize>,
    /// Exact total byte size of `scratch_workspace` (`Const(0)` when not allocated).
    pub workspace_total_bytes: SymExpr,
    /// Executable per-launch [`LaunchLocalSmemLayout`]s aligned 1:1 with `kernels`.
    pub launch_local_layouts: Vec<LaunchLocalSmemLayout>,
}

/// Derive `scratch_workspace` byte offsets, total workspace bytes, per-CTA
/// privatization, and per-launch [`LaunchLocalSmemLayout`]s directly from
/// `seismic_schedule::plan_program_scratch_workspace_with_smem_cap` (100% single
/// owner — zero independent scratch offset arithmetic or `ScopeTree` discovery
/// in runtime).
pub fn plan_scratch_workspace_from_artifact(
    program: &LoopProgram,
    artifact: &CompiledArtifact,
    kernels: &[&ScheduledKernel],
    packed_scratch_decls: &[&TensorDecl],
    indirect_command_tensors: &HashSet<TensorId>,
    workspace_ord: usize,
    ctx: &mut LoweringContext,
) -> Result<ArtifactScratchWorkspace, CompileBridgeError> {
    let kernel_refs = seismic_schedule::scratch::collect_all_kernel_refs(program, kernels);
    plan_scratch_workspace_from_artifact_with_refs(
        program,
        artifact,
        kernels,
        packed_scratch_decls,
        indirect_command_tensors,
        &kernel_refs,
        workspace_ord,
        ctx,
    )
}

#[allow(clippy::too_many_arguments)]
fn plan_scratch_workspace_from_artifact_with_refs(
    program: &LoopProgram,
    artifact: &CompiledArtifact,
    kernels: &[&ScheduledKernel],
    packed_scratch_decls: &[&TensorDecl],
    indirect_command_tensors: &HashSet<TensorId>,
    kernel_refs: &[(HashSet<ValId>, HashSet<TensorId>)],
    workspace_ord: usize,
    ctx: &mut LoweringContext,
) -> Result<ArtifactScratchWorkspace, CompileBridgeError> {
    let plans = artifact.dag_scratch_plans();
    let device = artifact.target();
    let smem_cap_per_cta = device
        .limits()
        .max_smem_bytes_per_cta
        .saturating_sub(device.limits().reserved_smem_bytes_per_cta);
    let supports_shared_u16 = device.capabilities().storage.workgroup_16bit;
    let ws_plan = plan_program_scratch_workspace_with_smem_cap(
        program,
        plans,
        kernels,
        packed_scratch_decls,
        indirect_command_tensors,
        kernel_refs,
        smem_cap_per_cta,
        supports_shared_u16,
    )
    .map_err(|err| match err {
        ProgramScratchWorkspaceError::UnboundedIndirectCtaScratch {
            command_tensor,
            producer_step,
            detail,
            ..
        } => CompileBridgeError::UnsupportedIndirectGrid {
            entry_name: String::new(),
            command_tensor,
            producer_step,
            detail,
        },
        ProgramScratchWorkspaceError::MissingScheduledKernel { launch_idx, detail } => {
            CompileBridgeError::Codegen {
                entry_name: String::new(),
                kernel_index: launch_idx,
                detail,
            }
        }
        ProgramScratchWorkspaceError::InvalidParallelAxis { detail, .. } => {
            CompileBridgeError::Codegen {
                entry_name: String::new(),
                kernel_index: 0,
                detail,
            }
        }
    })?;

    let workspace_buffer_ordinal = ws_plan.workspace_allocated.then_some(workspace_ord);
    ctx.abi.workspace_buffer_ordinal = workspace_buffer_ordinal;
    ctx.abi.workspace_plan = Some(ws_plan.clone());
    ctx.abi.dag_scratch_plans = plans.to_vec();

    for &tid in &ws_plan.dag_global_tensors {
        ctx.abi.tensor_ordinals.insert(tid, workspace_ord);
        ctx.abi.tensor_origin_aligned_16b.insert(tid);
    }

    for alloc in &ws_plan.intra_stage_allocations {
        ctx.abi.tensor_ordinals.insert(alloc.tensor, workspace_ord);
        ctx.abi.tensor_origin_aligned_16b.insert(alloc.tensor);
    }

    let launch_local_layouts: Vec<LaunchLocalSmemLayout> = kernels
        .iter()
        .map(|k| k.local_layout().cloned().unwrap_or_default())
        .collect();
    let workspace_allocated = ws_plan.workspace_allocated;
    let workspace_total_bytes = ws_plan.total_workspace_bytes.clone();

    Ok(ArtifactScratchWorkspace {
        workspace_plan: ws_plan,
        workspace_allocated,
        workspace_buffer_ordinal,
        workspace_total_bytes,
        launch_local_layouts,
    })
}

/// Typed lowered kernel payload distinguishing source-text backends (CUDA PTX,
/// Metal MSL, CPU SIMD) from binary SPIR-V word streams (zero hex-text wire format).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProgramPayload {
    Text(String),
    SpirvWords(Vec<u32>),
}

impl ProgramPayload {
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(s) => Some(s.as_str()),
            Self::SpirvWords(_) => None,
        }
    }

    pub fn as_spirv_words(&self) -> Option<&[u32]> {
        match self {
            Self::SpirvWords(w) => Some(w.as_slice()),
            Self::Text(_) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct LoweredKernelSource {
    /// Static GPU emission evidence. Authored programs and opaque replay
    /// images were not visited by the emitter and have no such witness.
    pub barrier_sites: Option<seismic_codegen::BarrierSites>,
    pub payload: ProgramPayload,
    pub source: ProgramSource,
    pub spirv_words: Option<Vec<u32>>,
    pub cpu_c_source: Option<CpuKernelCSource>,
    pub static_smem_bytes: u32,
    pub dynamic_smem_bytes: u32,
    /// Propagated from [`seismic_codegen::ptx::PtxModule::disable_fmad`].
    /// Exact PTX carries explicit rounding on individual operations. The
    /// offline assembler also receives `--fmad=false`.
    pub disable_fmad: bool,
    /// Propagated from [`seismic_codegen::msl::MslModule::require_safe_math`].
    /// When `true` (`AdmitContract::Exact`), Metal pipeline compilation must
    /// enforce `MTLMathModeSafe` (`fastMathEnabled = NO`).
    pub require_safe_math: bool,
    /// Vulkan compute stage contract, shared by lowering, replay and formation.
    pub subgroup_mode: seismic_lang::device::SubgroupStageMode,
    /// Precomputed immutable SHA-256 digest of the emitted lowered code +
    /// backend launch flags, computed ONCE at lower time and reused in
    /// `CompiledStepPlan::prepare()` without re-hashing kernel sources.
    pub source_digest: [u8; 32],
    pub used_origin_aligned_16b: HashSet<TensorId>,
}

#[cfg(test)]
static LOWERED_SOURCE_HASH_COUNT: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
pub(crate) fn lowered_source_hash_count() -> u64 {
    LOWERED_SOURCE_HASH_COUNT.load(std::sync::atomic::Ordering::Relaxed)
}

impl LoweredKernelSource {
    /// Compute the immutable SHA-256 digest of one lowered kernel's emitted
    /// payload, optional SPIR-V / CPU C source, and backend compilation flags.
    pub(crate) fn compute_source_digest(
        payload: &ProgramPayload,
        spirv_words: Option<&[u32]>,
        cpu_c_source: Option<&CpuKernelCSource>,
        dynamic_smem_bytes: u32,
        disable_fmad: bool,
        require_safe_math: bool,
        subgroup_mode: seismic_lang::device::SubgroupStageMode,
    ) -> [u8; 32] {
        #[cfg(test)]
        LOWERED_SOURCE_HASH_COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut h = Sha256::new();
        h.update(b"seismic.lowered_source_digest.v2\0");
        match payload {
            ProgramPayload::Text(src) => {
                h.update([0u8]);
                h.update((src.len() as u64).to_le_bytes());
                h.update(src.as_bytes());
            }
            ProgramPayload::SpirvWords(words) => {
                h.update([1u8]);
                h.update((words.len() as u64).to_le_bytes());
                for &w in words {
                    h.update(w.to_le_bytes());
                }
            }
        }
        match spirv_words {
            None => h.update([0u8]),
            Some(words) => {
                h.update([1u8]);
                h.update((words.len() as u64).to_le_bytes());
                for &w in words {
                    h.update(w.to_le_bytes());
                }
            }
        }
        match cpu_c_source {
            None => h.update([0u8]),
            Some(c) => {
                h.update([1u8]);
                h.update((c.c_entry_name.len() as u64).to_le_bytes());
                h.update(c.c_entry_name.as_bytes());
                h.update((c.c_source.len() as u64).to_le_bytes());
                h.update(c.c_source.as_bytes());
            }
        }
        h.update(dynamic_smem_bytes.to_le_bytes());
        h.update([u8::from(disable_fmad), u8::from(require_safe_math)]);
        h.update(subgroup_mode.cache_key());
        h.finalize().into()
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn lower_kernel_to_source(
    device: &DeviceSpec,
    kernel: &ScheduledKernel,
    ctx: &LoweringContext,
    launch_local_layout: Option<&LaunchLocalSmemLayout>,
    direct_abi: DirectLaunchAbi,
    symbol: &str,
    entry_name: &str,
    kernel_index: usize,
) -> Result<LoweredKernelSource, CompileBridgeError> {
    let entry = ProgramEntry {
        symbol: symbol.to_string(),
        group_size: Some(kernel.block()),
        constants: Vec::new(),
    };
    let launch_scratch: Option<LaunchScratchBinding<'_>> =
        if let Some(workspace_plan) = ctx.abi.workspace_plan.as_ref() {
            Some(LaunchScratchBinding::from_workspace_plan(
                kernel_index,
                ctx.abi.workspace_buffer_ordinal,
                workspace_plan,
                &ctx.abi.dag_scratch_plans,
                launch_local_layout,
            ))
        } else if let Some(dag_plan) = ctx
            .abi
            .dag_scratch_plans
            .get(kernel_index)
            .or_else(|| ctx.abi.dag_scratch_plans.first())
        {
            Some(LaunchScratchBinding::from_dag_plan(
                kernel_index,
                ctx.abi.workspace_buffer_ordinal,
                dag_plan,
                None,
                launch_local_layout,
            ))
        } else {
            launch_local_layout.map(|local| LaunchScratchBinding {
                launch_idx: kernel_index,
                workspace_buffer_ordinal: ctx.abi.workspace_buffer_ordinal,
                workspace_plan: None,
                dag_plan: None,
                workspace_spec: None,
                local_smem_layout: Some(local),
            })
        };

    // Bidirectional verification between emitted `MatrixSites` and this
    // physical kernel's realized `ComputeDemand`:
    // - Forward: every demanded realized `(atom, exact_math)` must be emitted.
    // - Reverse: every emitted `(atom, exact_math)` must be authorized by
    //   demand (matching `MatrixAtomSpec` by value so aliased capability
    //   indices match cleanly, allowing unresolved `Proposed` to authorize
    //   either exact mode on its atom, and rejecting unexpected matrix
    //   emission when demand has no matrix atoms).
    let verify_matrix = |sites: &seismic_codegen::MatrixSites| {
        if let Some(alt) = kernel.resolved_alternative() {
            verify_matrix_sites_against_demand(
                entry_name,
                kernel_index,
                device,
                &alt.physical_spec.compute,
                sites,
            )?;
        }
        Ok(())
    };

    match device.dialect_floor() {
        DialectVersionFloor::CudaPtx { .. } => {
            let ptx_target = PtxTarget::from_device_spec(device)
                .map_err(|detail| CompileBridgeError::UnsupportedTarget { detail })?;
            let emitter = PtxEmitter::new(ptx_target, symbol, direct_abi);
            let report =
                lower_scheduled_kernel_with_scratch(&emitter, kernel, ctx, launch_scratch)
                    .map_err(|detail| CompileBridgeError::Codegen {
                        entry_name: entry_name.to_string(),
                        kernel_index,
                        detail,
                    })?;
            let module = emitter
                .try_finish_module()
                .map_err(|detail| CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail,
                })?;
            verify_matrix(&module.matrix_sites)?;
            let payload = ProgramPayload::Text(module.ptx.clone());
            let source_digest = LoweredKernelSource::compute_source_digest(
                &payload,
                None,
                None,
                module.signature.dynamic_smem_bytes,
                module.disable_fmad,
                false,
                Default::default(),
            );
            Ok(LoweredKernelSource {
                barrier_sites: Some(module.barrier_sites),
                payload,
                source: ProgramSource {
                    text: module.ptx,
                    entries: vec![entry],
                },
                spirv_words: None,
                cpu_c_source: None,
                static_smem_bytes: module.signature.static_smem_bytes,
                dynamic_smem_bytes: module.signature.dynamic_smem_bytes,
                disable_fmad: module.disable_fmad,
                require_safe_math: false,
                subgroup_mode: Default::default(),
                source_digest,
                used_origin_aligned_16b: report.used_origin_aligned_16b,
            })
        }
        DialectVersionFloor::MetalMsl { .. } => {
            let emitter = MslEmitter::from_device_spec(device, symbol, direct_abi)
                .map_err(|detail| CompileBridgeError::UnsupportedTarget { detail })?;
            let report =
                lower_scheduled_kernel_with_scratch(&emitter, kernel, ctx, launch_scratch)
                    .map_err(|detail| CompileBridgeError::Codegen {
                        entry_name: entry_name.to_string(),
                        kernel_index,
                        detail,
                    })?;
            let module = emitter
                .try_finish_module()
                .map_err(|detail| CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail,
                })?;
            // MslEmitter always declares a static `threadgroup uint8_t smem_arena[N];`
            // inside the kernel body; passing nonzero `threadgroup_bytes` at launch
            // would double-allocate threadgroup memory.
            verify_matrix(&module.matrix_sites)?;
            let payload = ProgramPayload::Text(module.msl.clone());
            let source_digest = LoweredKernelSource::compute_source_digest(
                &payload,
                None,
                None,
                0,
                false,
                module.require_safe_math,
                Default::default(),
            );
            Ok(LoweredKernelSource {
                barrier_sites: Some(module.barrier_sites),
                payload,
                source: ProgramSource {
                    text: module.msl,
                    entries: vec![entry],
                },
                spirv_words: None,
                cpu_c_source: None,
                static_smem_bytes: 0,
                dynamic_smem_bytes: 0,
                disable_fmad: false,
                require_safe_math: module.require_safe_math,
                subgroup_mode: Default::default(),
                source_digest,
                used_origin_aligned_16b: report.used_origin_aligned_16b,
            })
        }
        DialectVersionFloor::VulkanSpirv { .. } => {
            let selected_sg = kernel.budget().required_subgroup_size;
            let spirv_target =
                SpirvTarget::from_device_spec_with_subgroup_size(device, selected_sg)
                    .map_err(|detail| CompileBridgeError::UnsupportedTarget { detail })?;
            // `seismic_vulkan::formation::DirectModule` binds SPIR-V entry point `c"main"`.
            let emitter = SpirvEmitter::new(spirv_target, "main", direct_abi);
            let report =
                lower_scheduled_kernel_with_scratch(&emitter, kernel, ctx, launch_scratch)
                    .map_err(|detail| CompileBridgeError::Codegen {
                        entry_name: entry_name.to_string(),
                        kernel_index,
                        detail,
                    })?;
            let module = emitter.try_finish().map_err(|detail| CompileBridgeError::Codegen {
                entry_name: entry_name.to_string(),
                kernel_index,
                detail,
            })?;
            // Only opened Vulkan formation registers driver inputs. Lowering
            // and inspection need the same content key without retaining words
            // in the process-wide driver registry.
            let content_key =
                spirv_words_content_key(&module.words, module.subgroup_mode);
            verify_matrix(&module.matrix_sites)?;
            let payload = ProgramPayload::SpirvWords(module.words.clone());
            let source_digest = LoweredKernelSource::compute_source_digest(
                &payload,
                Some(&module.words),
                None,
                0,
                false,
                false,
                module.subgroup_mode,
            );
            // SpirvEmitter always declares static `Workgroup` storage arrays.
            Ok(LoweredKernelSource {
                barrier_sites: Some(module.barrier_sites),
                payload,
                source: ProgramSource {
                    text: content_key,
                    entries: vec![entry],
                },
                spirv_words: Some(module.words),
                cpu_c_source: None,
                static_smem_bytes: 0,
                dynamic_smem_bytes: 0,
                disable_fmad: false,
                require_safe_math: false,
                subgroup_mode: module.subgroup_mode,
                source_digest,
                used_origin_aligned_16b: report.used_origin_aligned_16b,
            })
        }
        DialectVersionFloor::CpuIsa { .. } => {
            let cpu_target = CpuTarget::from_device_spec(device)
                .map_err(|detail| CompileBridgeError::UnsupportedTarget { detail })?;
            let has_assembly = cpu_target.has_assembly_renderer();
            let emitter = CpuSimdEmitter::with_target(
                cpu_target.with_dot_overflow_policy(
                    seismic_codegen::cpu::PackedDotOverflowPolicy::SafeWidenOrSplit,
                ),
                symbol,
            );
            let report =
                lower_scheduled_kernel_with_scratch(&emitter, kernel, ctx, launch_scratch)
                    .map_err(|detail| CompileBridgeError::Codegen {
                        entry_name: entry_name.to_string(),
                        kernel_index,
                        detail,
                    })?;
            let codegen_error = |detail| CompileBridgeError::Codegen {
                entry_name: entry_name.to_string(),
                kernel_index,
                detail,
            };
            let c_source = emitter.try_finish_c_source().map_err(codegen_error)?;
            let text = if has_assembly {
                emitter.try_finish().map_err(codegen_error)?
            } else {
                c_source.clone()
            };
            let cpu_c_source = Some(CpuKernelCSource {
                c_entry_name: emitter.c_entry_name(),
                c_source,
            });
            let payload = ProgramPayload::Text(text.clone());
            let source_digest = LoweredKernelSource::compute_source_digest(
                &payload,
                None,
                cpu_c_source.as_ref(),
                0,
                false,
                false,
                Default::default(),
            );
            Ok(LoweredKernelSource {
                barrier_sites: None,
                payload,
                source: ProgramSource {
                    text,
                    entries: vec![entry],
                },
                spirv_words: None,
                cpu_c_source,
                static_smem_bytes: 0,
                dynamic_smem_bytes: 0,
                disable_fmad: false,
                require_safe_math: false,
                subgroup_mode: Default::default(),
                source_digest,
                used_origin_aligned_16b: report.used_origin_aligned_16b,
            })
        }
    }
}

/// Process-scoped registry keyed by a digest of SPIR-V words and stage
/// contract. ProgramSource carries the key instead of hex-encoded words.
static SPIRV_WORD_REGISTRY: LazyLock<RwLock<HashMap<String, (Arc<[u32]>, seismic_lang::device::SubgroupStageMode)>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

pub(crate) fn spirv_words_content_key(words: &[u32], subgroup_mode: seismic_lang::device::SubgroupStageMode) -> String {
    let mut digest = Sha256::new();
    digest.update(b"seismic-spirv-binary-v2\0");
    for &w in words {
        digest.update(w.to_le_bytes());
    }
    digest.update(subgroup_mode.cache_key());
    format!("spirv-sha256:{}", crate::telemetry::hex(&digest.finalize()))
}

pub(crate) fn register_spirv_words(
    words: &[u32],
    subgroup_mode: seismic_lang::device::SubgroupStageMode,
) -> String {
    let key = spirv_words_content_key(words, subgroup_mode);
    if let Ok(guard) = SPIRV_WORD_REGISTRY.read() {
        if guard.contains_key(&key) {
            return key;
        }
    }
    if let Ok(mut guard) = SPIRV_WORD_REGISTRY.write() {
        guard
            .entry(key.clone())
            .or_insert_with(|| (Arc::from(words), subgroup_mode));
    }
    key
}

pub(crate) fn lookup_spirv_module(content_key: &str) -> Result<(Arc<[u32]>, seismic_lang::device::SubgroupStageMode), String> {
    if !content_key.starts_with("spirv-sha256:") {
        return Err(format!(
            "expected binary SPIR-V content key `spirv-sha256:<hex>`, got `{}`",
            &content_key[..content_key.len().min(32)]
        ));
    }
    let guard = SPIRV_WORD_REGISTRY
        .read()
        .map_err(|_| "SPIR-V binary registry lock poisoned".to_string())?;
    guard
        .get(content_key)
        .cloned()
        .ok_or_else(|| format!("binary SPIR-V module not registered for content key `{content_key}`"))
}

fn sanitize_entry_symbol(name: &str) -> String {
    let mut out = String::with_capacity(name.len().max(1));
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() || out.as_bytes()[0].is_ascii_digit() {
        out.insert(0, '_');
    }
    out
}

fn clamp_u32(val: u64, min: u32) -> u32 {
    u32::try_from(val).unwrap_or(u32::MAX).max(min)
}

/// Convert a positive property count to `u32`, falling back to `default` ONLY
/// when evidence is absent (`0`). Preserves supplied caps strictly below `default`.
fn nonzero_or_u32(val: u64, default: u32) -> u32 {
    if val == 0 {
        default
    } else {
        u32::try_from(val).unwrap_or(u32::MAX)
    }
}

/// Device opening and discovery share one list of enabled operations. The
/// attention probe certifies only the exact non-saturating operation at width 32.
#[cfg(any(not(target_os = "macos"), feature = "coverage", test))]
fn vulkan_matrix_atoms_from_discovery(
    tuples: &[seismic_vulkan::CoopMatTuple],
    subgroup: &SubgroupContract,
    vk_props: Option<&seismic_lang::device::vulkan::Properties>,
) -> Vec<MatrixAtomSpec> {
    tuples
        .iter()
        .filter_map(|t| {
            let required_subgroup_size = if *t == seismic_vulkan::CoopMatTuple::F16_PROBE {
                if !vk_props.is_some_and(|p| p.matrix.holds()) {
                    return None;
                }
                Some(seismic_lang::device::VULKAN_MATRIX_PROBE_WIDTH)
            } else {
                subgroup.effective_unpinned_fixed_width()
            };
            Some(MatrixAtomSpec {
                m: t.m,
                n: t.n,
                k: t.k,
                a: vulkan_matrix_elem(t.a),
                b: vulkan_matrix_elem(t.b),
                acc: vulkan_matrix_elem(t.acc),
                scope: MatrixAtomScope::Subgroup,
                required_subgroup_size,
                scale_support: MatrixScaleSupport::None,
                layout: MatrixLayoutTransparency::OpaqueCooperative,
                saturating_accumulation: t.saturating_accumulation,
                mode_edge_index: None,
                loader_a: None,
                loader_b: None,
            })
        })
        .collect()
}

/// Intersect raw Vulkan v12 `FloatControlCapabilities` with runtime probes:
/// `f32.rounding_mode_rte` requires `vulkan::Properties::rounding_rte_32`
/// (which incorporates the `rte_32_division` runtime probe) so a failed/unrun
/// probe can never reappear as supported.
#[cfg(any(not(target_os = "macos"), feature = "coverage", test))]
fn apply_vulkan_float_control_probes(
    mut raw: FloatControlCapabilities,
    vk_props: Option<&seismic_lang::device::vulkan::Properties>,
) -> FloatControlCapabilities {
    raw.f32.rounding_mode_rte =
        raw.f32.rounding_mode_rte && vk_props.is_some_and(|p| p.rounding_rte_32.holds());
    raw
}

#[cfg(test)]
#[test]
fn live_probe_is_self_consistent() {
    use seismic_codegen::cpu::CpuDeviceInfo;
    let info = cpu_device_info();
    assert!(
        info.physical_cores >= 1 && info.physical_cores <= info.logical_cores,
        "physical_cores ({}) must be in 1..={}",
        info.physical_cores,
        info.logical_cores
    );
    assert!(info.logical_cores >= 1);
    #[cfg(target_arch = "x86_64")]
    assert_eq!(
        info.isa,
        CpuDeviceInfo::select_x86_isa(info.has_avx512vnni, info.has_avx512f, info.has_avx2)
    );
    #[cfg(target_arch = "aarch64")]
    assert_eq!(
        info.isa,
        CpuDeviceInfo::select_aarch64_isa(
            info.has_neon,
            info.has_neon_dotprod,
            info.has_neon_i8mm,
        )
    );
}

#[cfg(all(test, unix))]
mod cpu_disk_cache_tests {
    use super::*;
    use seismic_native_target::MemoryStore;

    #[test]
    fn cpu_binary_disk_cache_hydrates_without_invoking_cc() {
        let store = Arc::new(crate::artifacts::ProgramStore::new(Arc::new(MemoryStore::default())));
        let isa = if cfg!(target_arch = "aarch64") {
            CpuIsa::ArmNeonSdot
        } else {
            CpuIsa::X86Avx512Vnni
        };
        let entry = "warm_load_floor_test_add1";
        let c_source = format!(
            "#include <stdint.h>\n\
             void {entry}(const uint64_t* bufs, const uint64_t* words, uint32_t cx, uint32_t cy, uint32_t cz, uint32_t bx) {{\n\
                 (void)words; (void)cx; (void)cy; (void)cz; (void)bx;\n\
                 uint32_t* out = (uint32_t*)(uintptr_t)bufs[0];\n\
                 out[0] = 42u;\n\
             }}\n\
             void {entry}__grid(const uint64_t* bufs, const uint64_t* words, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t wid, uint32_t nw, uint64_t* next_tile) {{\n\
                 (void)gx; (void)gy; (void)gz; (void)wid; (void)nw; (void)next_tile;\n\
                 {entry}(bufs, words, 0, 0, 0, bx);\n\
             }}\n"
        );
        let sources = vec![CpuKernelCSource {
            c_entry_name: entry.to_string(),
            c_source,
        }];

        // Cold load: invokes `cc` once and persists `.dylib`/`.so` bytes to `store`.
        let (cold_kernels, cold_metrics) =
            form_cpu_kernels_with_store(&store, isa, &sources, entry).expect("cold compile succeeds");
        assert_eq!(cold_metrics.formed.compiles, 1);
        assert_eq!(cold_metrics.formed.programs, 1);
        assert_eq!(cold_metrics.in_memory_hits, 0);

        // In-process warm load while Arc is alive: hits weak cache (zero disk, zero `cc`).
        let (_mem_kernels, mem_metrics) =
            form_cpu_kernels_with_store(&store, isa, &sources, entry).expect("in-memory hit");
        assert_eq!(mem_metrics.in_memory_hits, 1);
        assert_eq!(mem_metrics.formed.programs, 0);
        assert_eq!(mem_metrics.formed.compiles, 0);

        // Drop all live Arcs so weak cache evicts, simulating a fresh process warm start.
        drop(cold_kernels);
        drop(_mem_kernels);

        // Warm load from persistent ArtifactStore: `dlopen`s cached binary with ZERO `cc` invocations!
        let (warm_kernels, warm_metrics) =
            form_cpu_kernels_with_store(&store, isa, &sources, entry).expect("disk binary hit");
        assert_eq!(warm_metrics.in_memory_hits, 0);
        assert_eq!(warm_metrics.formed.programs, 1);
        assert_eq!(warm_metrics.formed.compiles, 0);

        // Execute the hydrated native binary to verify symbols and machine code are live.
        let mut out_val = 0u32;
        let bufs = [(&mut out_val as *mut u32) as u64];
        unsafe {
            warm_kernels[0].call(&bufs, &[], [0, 0, 0], 1);
        }
        assert_eq!(out_val, 42);
    }

    #[test]
    fn vulkan_feature_tuple_reconciles_target_caps_spirv_flags_and_cache_identity() {
        use seismic_codegen::{KernelMeta, PdlPolicy, SimtBuilder};

        // Helper: scan raw SPIR-V binary words for an instruction opcode (and optional
        // first operand, e.g. OpCapability = 17 with WorkgroupMemoryExplicitLayout16BitAccessKHR = 4429).
        let spirv_has_op = |words: &[u32], target_op: u16, operand0: Option<u32>| -> bool {
            let mut idx = 5usize; // skip 5-word SPIR-V header
            while idx < words.len() {
                let hdr = words[idx];
                let wc = (hdr >> 16) as usize;
                let op = (hdr & 0xffff) as u16;
                if wc == 0 || idx + wc > words.len() {
                    break;
                }
                if op == target_op {
                    match operand0 {
                        Some(expected) => {
                            if wc >= 2 && words[idx + 1] == expected {
                                return true;
                            }
                        }
                        None => return true,
                    }
                }
                idx += wc;
            }
            false
        };

        let f16_16x16x16 = MatrixAtomSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MatrixElem::F16,
            b: MatrixElem::F16,
            acc: MatrixElem::F32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let s8_8x16x32_sat = MatrixAtomSpec {
            m: 8,
            n: 16,
            k: 32,
            a: MatrixElem::S8,
            b: MatrixElem::S8,
            acc: MatrixElem::S32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: true,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };
        let u8_16x8x16 = MatrixAtomSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MatrixElem::U8,
            b: MatrixElem::U8,
            acc: MatrixElem::U32,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support: MatrixScaleSupport::None,
            layout: MatrixLayoutTransparency::OpaqueCooperative,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        };

        use seismic_codegen::spirv::SpirvCapFlags;
        // 1. Positive DeviceSpec (Vulkan 1.3 + explicit 16-bit workgroup layout + full integer dot + non-16x16x16 coopmat).
        let base_vk = vulkan_device_spec_from_props(None);
        let (_, mut pos_caps, mut pos_limits, floor, hierarchy) = base_vk.into_parts();
        pos_limits.max_smem_bytes_per_cta = 65_536;
        pos_limits.max_static_smem_bytes_per_cta = 65_536;
        pos_caps.subgroup = SubgroupContract::Explicit {
            fixed_width: None,
            min_width: 16,
            max_width: 64,
            requestable_sizes: vec![16, 32, 64],
            can_pin_size_at_pipeline_creation: true,
            allows_varying_subgroup_size: true,
            supports_require_full_subgroups: true,
            uniform_control_flow: true,
            maximal_reconvergence: true,
        };
        pos_caps.subgroup_ops = SubgroupOps::FULL;
        pos_caps.matrix_atoms = vec![
            f16_16x16x16.clone(),
            s8_8x16x32_sat.clone(),
            u8_16x8x16.clone(),
        ];
        pos_caps.packed_dots = vec![PackedDotSpec {
            lanes_per_acc: 4,
            input_bits: 8,
            intermediate_bits: 32,
            acc_bits: 32,
            saturates_intermediate: false,
            saturates_acc: false,
            packed_4x8_input: true,
            hardware_accelerated: true,
            sign_modes: vec![
                PackedDotSignMode::SignedSigned,
                PackedDotSignMode::UnsignedUnsigned,
                PackedDotSignMode::MixedSignedness,
            ],
        }];
        pos_caps.storage.workgroup_explicit_layout_16bit = true;
        pos_caps.storage.buffer_device_address = true;
        pos_caps.storage.descriptor_only_fallback = false;
        let pos_spec = DeviceSpec::try_new(
            PhysicalIdentity::Registry(1),
            pos_caps.clone(),
            pos_limits.clone(),
            floor,
            hierarchy.clone(),
        )
        .expect("pos_spec");

        // 2. Negative standalone DeviceSpec: explicit workgroup 16-bit layout disabled,
        //    mixed-sign 4x8 dot disabled, BDA disabled.
        let mut neg_caps = pos_caps.clone();
        neg_caps.storage.workgroup_explicit_layout_16bit = false;
        neg_caps.storage.buffer_device_address = false;
        neg_caps.storage.descriptor_only_fallback = true;
        neg_caps.packed_dots.clear();
        let neg_spec = DeviceSpec::try_new(
            PhysicalIdentity::Registry(1),
            neg_caps,
            pos_limits.clone(),
            floor,
            hierarchy.clone(),
        )
        .expect("neg_spec");

        // 3. Partial dot tuple (e.g. RDNA2/3: OpSDot accelerated, OpSUDot NOT accelerated).
        let mut sdot_caps = pos_caps;
        sdot_caps.packed_dots = vec![PackedDotSpec {
            lanes_per_acc: 4,
            input_bits: 8,
            intermediate_bits: 32,
            acc_bits: 32,
            saturates_intermediate: false,
            saturates_acc: false,
            packed_4x8_input: true,
            hardware_accelerated: true,
            sign_modes: vec![
                PackedDotSignMode::SignedSigned,
                PackedDotSignMode::UnsignedUnsigned,
            ],
        }];
        let sdot_spec = DeviceSpec::try_new(
            PhysicalIdentity::Registry(1),
            sdot_caps,
            pos_limits,
            floor,
            hierarchy,
        )
        .expect("sdot_spec");

        // Verify direct DeviceSpec -> SpirvTarget single-owner derivation.
        let pos_spv = SpirvTarget::from_device_spec(&pos_spec).expect("pos DeviceSpec -> SpirvTarget");
        assert!(pos_spv.caps().contains(SpirvCapFlags::WORKGROUP_EXPLICIT_LAYOUT_16BIT));
        assert!(pos_spv.caps().contains(SpirvCapFlags::DOT_4X8));
        assert!(pos_spv.caps().contains(SpirvCapFlags::DOT_4X8_MIXED_SIGN));
        assert!(pos_spv.caps().contains(SpirvCapFlags::BDA));
        assert!(pos_spv.caps().contains(SpirvCapFlags::COOP_MAT_KHR));

        let neg_spv = SpirvTarget::from_device_spec(&neg_spec).expect("neg DeviceSpec -> SpirvTarget");
        assert!(!neg_spv.caps().contains(SpirvCapFlags::WORKGROUP_EXPLICIT_LAYOUT_16BIT));
        assert!(!neg_spv.caps().contains(SpirvCapFlags::DOT_4X8));
        assert!(!neg_spv.caps().contains(SpirvCapFlags::DOT_4X8_MIXED_SIGN));
        assert!(!neg_spv.caps().contains(SpirvCapFlags::BDA));

        let sdot_spv =
            SpirvTarget::from_device_spec(&sdot_spec).expect("sdot DeviceSpec -> SpirvTarget");
        assert!(sdot_spv.caps().contains(SpirvCapFlags::DOT_4X8));
        assert!(!sdot_spv.caps().contains(SpirvCapFlags::DOT_4X8_MIXED_SIGN));
        {
            let em = SpirvEmitter::new(sdot_spv, "main", DirectLaunchAbi::new(0, 0));
            em.set_kernel_meta(KernelMeta {
                block_threads: 32,
                min_ctas_per_sm: 1,
                required_min_ctas_per_sm: 0,
                required_subgroup_size: Some(32),
                max_smem_bytes: 0,
                pdl_policy: PdlPolicy::default(),
            });
            let a = em.const_u32(0);
            let b = em.const_u32(0);
            let acc = em.const_s32(0);
            assert!(
                em.sdot_4x8_packed(a, b, acc).is_ok(),
                "OpSDot must succeed when DOT_4X8 is enabled"
            );
            let err = em
                .sudot_4x8_packed(a, b, acc)
                .expect_err("OpSUDot must fail closed when DOT_4X8_MIXED_SIGN is disabled");
            assert!(
                err.contains("OpSUDot") || err.contains("DOT_4X8_MIXED_SIGN"),
                "unexpected OpSUDot error: {err}"
            );
        }

        const OP_CAPABILITY: u16 = 17;
        const CAP_WORKGROUP_EXPLICIT_LAYOUT_16BIT: u32 = 4430;
        const CAP_PHYSICAL_STORAGE_BUFFER_ADDRESSES: u32 = 5345;

        // Direct emitter proof: mixed 16-bit + 32-bit Workgroup SMEM emits
        // WorkgroupMemoryExplicitLayout16BitAccessKHR (4430) with zero atomic RMW
        // on `pos_spv`, and fails closed citing `WORKGROUP_EXPLICIT_LAYOUT_16BIT`
        // on `neg_spv`.
        {
            let emit_mixed_smem = |target: SpirvTarget| -> Result<Vec<u32>, String> {
                let em = SpirvEmitter::new(target, "mixed_smem", DirectLaunchAbi::new(0, 0));
                em.set_kernel_meta(KernelMeta {
                    block_threads: 32,
                    min_ctas_per_sm: 1,
                    required_min_ctas_per_sm: 0,
                    required_subgroup_size: Some(32),
                    max_smem_bytes: 64,
                    pdl_policy: PdlPolicy::default(),
                });
                let base = em.shared_alloc("mix", 16, 64);
                em.st_shared_u32(base, em.const_u32(0x1234_5678));
                let v16 = em.cvt_f32_to_f16(em.const_f32(1.0));
                em.st_shared_u16(base, v16)?;
                em.try_finish().map(|m| m.words)
            };
            let pos_mixed_words = emit_mixed_smem(pos_spv)
                .expect("pos_spv must allow mixed 16/32 Workgroup SMEM");
            assert!(
                !spirv_has_op(&pos_mixed_words, 240, None)
                    && !spirv_has_op(&pos_mixed_words, 241, None),
                "pos_spv mixed 16/32 SMEM must emit ZERO OpAtomicAnd (240) / OpAtomicOr (241)"
            );
            assert!(
                spirv_has_op(
                    &pos_mixed_words,
                    OP_CAPABILITY,
                    Some(CAP_WORKGROUP_EXPLICIT_LAYOUT_16BIT)
                ),
                "pos_spv mixed 16/32 Workgroup SMEM must emit WorkgroupMemoryExplicitLayout16BitAccessKHR (4430)"
            );
            let neg_mixed_err = emit_mixed_smem(neg_spv)
                .expect_err("neg_spv must reject mixed 16/32 Workgroup SMEM");
            assert!(
                neg_mixed_err.contains("WORKGROUP_EXPLICIT_LAYOUT_16BIT"),
                "neg_spv mixed 16/32 SMEM must fail closed citing WORKGROUP_EXPLICIT_LAYOUT_16BIT, got: {neg_mixed_err}"
            );
        }

    }

    #[test]
    fn device_spec_builders_only_read_declared_backend_properties() {
        use seismic_lang::device::{cpu, cuda, metal, vulkan, PropertyKind};

        struct StubCuda;
        impl cuda::Queries for StubCuda {
            fn multiprocessor_count(&self) -> Option<u64> { Some(80) }
            fn warp_size(&self) -> Option<u64> { Some(32) }
            fn max_threads_per_block(&self) -> Option<u64> { Some(1024) }
            fn max_threads_per_multiprocessor(&self) -> Option<u64> { Some(1536) }
            fn max_shared_memory_per_block_optin(&self) -> Option<u64> { Some(101_376) }
            fn max_shared_memory_per_multiprocessor(&self) -> Option<u64> { Some(102_400) }
            fn max_grid_dim_x(&self) -> Option<u64> { Some((1 << 31) - 1) }
            fn max_grid_dim_y(&self) -> Option<u64> { Some(65_535) }
            fn max_grid_dim_z(&self) -> Option<u64> { Some(65_535) }
            fn l2_cache_size(&self) -> Option<u64> { Some(48 * 1024 * 1024) }
            fn cooperative_launch(&self) -> Option<bool> { Some(true) }
            fn fp4_mma(&self) -> Option<bool> { Some(true) }
            fn max_registers_per_thread(&self) -> Option<u64> { Some(255) }
            fn max_registers_per_block(&self) -> Option<u64> { Some(65_536) }
        }

        struct StubMetal;
        impl metal::Queries for StubMetal {
            fn max_threadgroup_memory_length(&self) -> Option<u64> { Some(32_768) }
            fn gpu_cores(&self) -> Option<u64> { Some(16) }
            fn thread_execution_width(&self) -> Option<u64> { Some(32) }
            fn max_threads_per_threadgroup(&self) -> Option<u64> { Some(1024) }
            fn max_grid_dim(&self) -> Option<u64> { Some(u64::from(u32::MAX)) }
            fn apple10_family(&self) -> Option<bool> { Some(false) }
            fn tensor_matmul_forms(&self) -> Option<bool> { Some(false) }
        }

        struct StubVulkan;
        impl vulkan::Queries for StubVulkan {
            fn amd_compute_units(&self) -> Option<u64> { None }
            fn nv_shader_sm_count(&self) -> Option<u64> { Some(48) }
            fn fallback_units(&self) -> Option<u64> { Some(1) }
            fn subgroups(&self) -> Option<seismic_lang::device::VulkanSubgroupCapabilities> {
                Some(seismic_lang::device::VulkanSubgroupCapabilities {
                    default_subgroup_size: 32,
                    min_subgroup_size: 32,
                    max_subgroup_size: 32,
                    compute_full_subgroups: true,
                    basic: true,
                    vote: true,
                    ballot: true,
                    shuffle: true,
                    arithmetic: true,
                    uniform_control_flow: true,
                    maximal_reconvergence: true,
                    ..Default::default()
                })
            }
            fn max_compute_work_group_invocations(&self) -> Option<u64> { Some(1024) }
            fn max_compute_shared_memory_size(&self) -> Option<u64> { Some(49_152) }
            fn max_compute_work_group_count_x(&self) -> Option<u64> { Some(65_535) }
            fn max_compute_work_group_count_y(&self) -> Option<u64> { Some(65_535) }
            fn max_compute_work_group_count_z(&self) -> Option<u64> { Some(65_535) }
            fn shader_float16(&self) -> Option<bool> { Some(true) }
            fn shader_rounding_mode_rte_float16(&self) -> Option<bool> { Some(true) }
            fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> { Some(true) }
            fn cooperative_matrix(&self) -> Option<bool> { Some(false) }
            fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> { Some(false) }
            fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> { Some(true) }
            fn shader_buffer_float32_atomic_add(&self) -> Option<bool> { Some(true) }
            fn shader_shared_int64_atomics(&self) -> Option<bool> { Some(true) }
            fn shader_denorm_preserve_float32(&self) -> Option<bool> { Some(true) }
            fn shader_fma_float32(&self) -> Option<bool> { Some(true) }
            fn shader_rounding_mode_rte_float32(&self) -> Option<bool> { Some(true) }
        }

        struct StubCpu;
        impl cpu::Queries for StubCpu {
            fn worker_cores(&self) -> Option<u64> { Some(8) }
            fn bf16_tiles(&self) -> Option<bool> { Some(false) }
        }

        let cuda_props = cuda::describe(&StubCuda, &cuda::Probed::default()).expect("cuda props");
        let metal_props = metal::describe(&StubMetal, &metal::Probed::default()).expect("metal props");
        let vulkan_props = vulkan::describe(&StubVulkan, &vulkan::Probed::default()).expect("vulkan props");
        let cpu_props = cpu::describe(&StubCpu, &cpu::Probed::default()).expect("cpu props");

        // 1. Every declared property in each backend's NAMES is readable with the matching
        //    DeviceValues accessor on both real Properties and BackendFloor.
        let checks: &[(BackendName, &dyn DeviceValues, &[(&str, PropertyKind)])] = &[
            (BackendName::Cuda, &cuda_props, cuda::NAMES),
            (BackendName::Metal, &metal_props, metal::NAMES),
            (BackendName::Vulkan, &vulkan_props, vulkan::NAMES),
            (BackendName::Cpu, &cpu_props, cpu::NAMES),
        ];
        for &(backend, props, names) in checks {
            let floor = BackendFloor(backend);
            for &(name, kind) in names {
                match kind {
                    PropertyKind::Count | PropertyKind::Support => {
                        let _ = props.value(name);
                        let _ = floor.value(name);
                    }
                    PropertyKind::Measured => {
                        let _ = props.measured(name);
                        let _ = floor.measured(name);
                    }
                }
            }
        }

        // 2. Every *_device_spec_from_props builder succeeds with both None (BackendFloor)
        //    and Some(real DeviceProperties) without panicking on unknown property names.
        let cuda_floor = cuda_device_spec_from_props(None, Some((9, 0)));
        let cuda_real = cuda_device_spec_from_props(Some(DeviceProperties::Cuda(cuda_props)), Some((12, 0)));
        assert_eq!(cuda_real.limits().max_smem_bytes_per_cta, 101_376);
        assert!(cuda_floor.limits().max_smem_bytes_per_cta >= 4096);

        let metal_floor = metal_device_spec_from_props(None, false);
        let metal_real = metal_device_spec_from_props(Some(DeviceProperties::Metal(metal_props)), false);
        assert_eq!(metal_real.limits().max_smem_bytes_per_cta, 32_768);
        assert_eq!(metal_floor.limits().max_smem_bytes_per_cta, 32_768);

        let vulkan_floor = vulkan_device_spec_from_props(None);
        let vulkan_real = vulkan_device_spec_from_props(Some(DeviceProperties::Vulkan(vulkan_props)));
        assert_eq!(vulkan_real.limits().max_smem_bytes_per_cta, 49_152);
        assert!(vulkan_floor.limits().max_smem_bytes_per_cta >= 16_384);
        for spec in [&metal_floor, &metal_real, &vulkan_floor, &vulkan_real] {
            assert_eq!(spec.limits().residency, seismic_operand::ResidencyLimits::CompilerManaged);
            assert!(spec.hierarchy().shared_pools.is_empty());
            let workgroup = spec.hierarchy().memory_levels.iter()
                .find(|level| level.role == seismic_operand::MemoryLevelRole::Workgroup)
                .unwrap();
            assert_eq!(workgroup.backing, MemoryBackingKind::Opaque);
            assert_eq!(workgroup.capacity_bytes, None);
        }

        let cpu_floor = x86_64_baseline_device_spec(None);
        let cpu_real = x86_64_baseline_device_spec(Some(DeviceProperties::Cpu(cpu_props)));
        assert_eq!(cpu_floor.limits().max_threads_per_cta, cpu_real.limits().max_threads_per_cta);
        assert_eq!(cpu_real.hierarchy().execution_domain_ids.len(), 8);
        for cpu in [&cpu_floor, &cpu_real] {
            assert_eq!(cpu.limits().residency, seismic_operand::ResidencyLimits::Cpu);
            assert!(matches!(cpu.dialect_floor(), DialectVersionFloor::CpuIsa { arch: CpuArchKind::X86_64, .. }));
            assert!(cpu.capabilities().packed_dots.is_empty());
            assert!(cpu.capabilities().matrix_atoms.is_empty());
            assert!(cpu.capabilities().execution_mode_edges.is_empty());
        }

        // 3. Discovery-based DeviceSpec builder succeeds with real CUDA and CPU properties.
        let cuda_info = seismic_cuda::CudaDeviceInfo {
            device_ordinal: 0,
            compute_capability: seismic_cuda::ComputeCapability { major: 12, minor: 0 },
            driver_api: seismic_cuda::DriverApiVersion(12_080),
            driver_max_ptx: (8, 7),
            ptx: seismic_cuda::PtxTarget::BASELINE,
            tensor_memory: seismic_cuda::TensorMemory::Unavailable,
            properties: cuda_props,
            codegen_registers_per_thread: 255,
            global_memory_bytes: 24 * 1024 * 1024 * 1024,
            kernel_parameter_bytes: 32_764,
            max_blocks_per_multiprocessor: Some(16),
            max_registers_per_multiprocessor: 98_304,
            max_block_dim: [1024, 1024, 64],
            max_static_shared_memory_per_block: 49_152,
            reserved_shared_memory_per_block: 1024,
        };
        let cuda_disc = build_device_spec_from_discovery(
            PhysicalIdentity::Registry(0),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cuda { info: &cuda_info },
            None,
        )
        .expect("CUDA discovery DeviceSpec");
        assert_eq!(cuda_disc.limits().max_smem_bytes_per_cta, 101_376);
        let residency = cuda_disc.limits().residency.reported().unwrap();
        assert_eq!(residency.max_ctas_per_sm, 16);
        assert_eq!(residency.max_warps_per_sm, 48);
        assert_eq!(residency.max_regs_per_thread, 255);
        assert_eq!(residency.max_regs_per_sm, 98_304, "SM register capacity is independent of the block limit");
        let missing = seismic_cuda::CudaDeviceInfo { max_blocks_per_multiprocessor: None, ..cuda_info };
        assert!(build_device_spec_from_discovery(
            PhysicalIdentity::Registry(0),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cuda { info: &missing },
            None,
        ).is_err());
        assert!(
            cuda_disc.hierarchy().shared_pools.is_empty(),
            "CUDA per-block registers_per_group must not be conflated into a per-SM shared pool"
        );
    }

    #[test]
    fn vulkan_negative_matrix_evidence_scopes_strictly_to_f16_16x16x16() {
        use seismic_lang::device::{vulkan, ProbeResult, Probes};

        struct VkQueries {
            has_f16_16: bool,
        }
        impl vulkan::Queries for VkQueries {
            fn amd_compute_units(&self) -> Option<u64> { None }
            fn nv_shader_sm_count(&self) -> Option<u64> { Some(32) }
            fn fallback_units(&self) -> Option<u64> { Some(1) }
            fn subgroups(&self) -> Option<seismic_lang::device::VulkanSubgroupCapabilities> {
                Some(seismic_lang::device::VulkanSubgroupCapabilities {
                    default_subgroup_size: 32,
                    min_subgroup_size: 32,
                    max_subgroup_size: 32,
                    compute_full_subgroups: true,
                    basic: true,
                    vote: true,
                    ballot: true,
                    shuffle: true,
                    arithmetic: true,
                    uniform_control_flow: true,
                    maximal_reconvergence: true,
                    ..Default::default()
                })
            }
            fn max_compute_work_group_invocations(&self) -> Option<u64> { Some(1024) }
            fn max_compute_shared_memory_size(&self) -> Option<u64> { Some(49_152) }
            fn max_compute_work_group_count_x(&self) -> Option<u64> { Some(65_535) }
            fn max_compute_work_group_count_y(&self) -> Option<u64> { Some(65_535) }
            fn max_compute_work_group_count_z(&self) -> Option<u64> { Some(65_535) }
            fn shader_float16(&self) -> Option<bool> { Some(true) }
            fn shader_rounding_mode_rte_float16(&self) -> Option<bool> { Some(true) }
            fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> { Some(true) }
            fn cooperative_matrix(&self) -> Option<bool> { Some(true) }
            fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> { Some(self.has_f16_16) }
            fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> { Some(true) }
            fn shader_buffer_float32_atomic_add(&self) -> Option<bool> { Some(true) }
            fn shader_shared_int64_atomics(&self) -> Option<bool> { Some(true) }
            fn shader_denorm_preserve_float32(&self) -> Option<bool> { Some(true) }
            fn shader_fma_float32(&self) -> Option<bool> { Some(true) }
            fn shader_rounding_mode_rte_float32(&self) -> Option<bool> { Some(true) }
        }

        use seismic_vulkan::{CoopMatComponent, CoopMatTuple};
        let subgroup = SubgroupContract::GuaranteedFixed(32);
        let f16_16 = CoopMatTuple::F16_PROBE;
        let distinct_f16 = CoopMatTuple { m: 8, k: 32, ..f16_16 };
        let distinct_s8 = CoopMatTuple {
            k: 32,
            a: CoopMatComponent::S8,
            b: CoopMatComponent::S8,
            acc: CoopMatComponent::S32,
            saturating_accumulation: true,
            ..f16_16
        };
        let tuples = [f16_16, distinct_f16, distinct_s8];
        let unprobed = vulkan_matrix_atoms_from_discovery(&tuples, &subgroup, None);
        assert_eq!(unprobed.len(), 2);
        assert!(unprobed.iter().all(|t| t.required_subgroup_size == Some(32)));
        assert!(unprobed.iter().any(|t| t.a == MatrixElem::S8 && t.saturating_accumulation));

        let mut passed = vulkan::Probed::default();
        passed.record("cooperative_matrix_f16", ProbeResult::Answer(1)).unwrap();
        let props_passed = vulkan::describe(&VkQueries { has_f16_16: true }, &passed).unwrap();
        let variable = SubgroupContract::Explicit {
            fixed_width: None,
            min_width: 32,
            max_width: 64,
            requestable_sizes: vec![32, 64],
            can_pin_size_at_pipeline_creation: true,
            allows_varying_subgroup_size: true,
            supports_require_full_subgroups: true,
            uniform_control_flow: true,
            maximal_reconvergence: false,
        };
        let enabled = vulkan_matrix_atoms_from_discovery(&tuples, &variable, Some(&props_passed));
        assert_eq!(enabled.len(), 3);
        assert_eq!(enabled[0].required_subgroup_size, Some(32));
        assert_eq!(enabled[1].required_subgroup_size, None);

        // (a) Device has no F16 16x16x16 tuple (`matrix == false`) but advertises distinct usable atoms.
        let props_no_f16_16 =
            vulkan::describe(&VkQueries { has_f16_16: false }, &vulkan::Probed::default())
                .expect("vk props");
        assert!(!props_no_f16_16.matrix.holds());
        let atoms_a = vulkan_matrix_atoms_from_discovery(
            &[distinct_f16, distinct_s8],
            &subgroup,
            Some(&props_no_f16_16),
        );
        assert_eq!(atoms_a.len(), 2, "distinct atoms must be retained when F16 16x16x16 is absent");
        assert!(atoms_a.iter().any(|a| (a.m, a.n, a.k) == (8, 16, 32) && a.a == MatrixElem::F16));
        assert!(atoms_a.iter().any(|a| (a.m, a.n, a.k) == (16, 16, 32) && a.a == MatrixElem::S8));

        // (b) Device advertises F16 16x16x16 + distinct atoms, and the F16 16x16x16 probe fails.
        let mut failed_probe = vulkan::Probed::default();
        failed_probe
            .record("cooperative_matrix_f16", ProbeResult::Answer(0))
            .expect("record failed coop mat probe");
        let props_failed =
            vulkan::describe(&VkQueries { has_f16_16: true }, &failed_probe).expect("vk props");
        assert!(!props_failed.matrix.holds());
        let atoms_b = vulkan_matrix_atoms_from_discovery(
            &tuples,
            &subgroup,
            Some(&props_failed),
        );
        assert_eq!(atoms_b.len(), 2, "only the failed F16 16x16x16 tuple may be removed");
        assert!(
            !atoms_b.iter().any(|a| (a.m, a.n, a.k) == (16, 16, 16) && a.a == MatrixElem::F16),
            "failed F16 16x16x16 tuple must be excluded"
        );
        assert!(atoms_b.iter().any(|a| (a.m, a.n, a.k) == (8, 16, 32) && a.a == MatrixElem::F16));
        assert!(atoms_b.iter().any(|a| (a.m, a.n, a.k) == (16, 16, 32) && a.a == MatrixElem::S8));
    }

    #[test]
    fn vulkan_offline_spec_preserves_low_real_caps_without_inflation() {
        use seismic_lang::device::vulkan;

        struct LowCapVulkan;
        impl vulkan::Queries for LowCapVulkan {
            fn amd_compute_units(&self) -> Option<u64> { None }
            fn nv_shader_sm_count(&self) -> Option<u64> { Some(4) }
            fn fallback_units(&self) -> Option<u64> { Some(1) }
            fn subgroups(&self) -> Option<seismic_lang::device::VulkanSubgroupCapabilities> {
                Some(seismic_lang::device::VulkanSubgroupCapabilities {
                    default_subgroup_size: 32,
                    min_subgroup_size: 32,
                    max_subgroup_size: 32,
                    compute_full_subgroups: true,
                    basic: true,
                    vote: true,
                    ballot: true,
                    shuffle: true,
                    arithmetic: true,
                    uniform_control_flow: true,
                    maximal_reconvergence: false,
                    ..Default::default()
                })
            }
            fn max_compute_work_group_invocations(&self) -> Option<u64> { Some(256) }
            fn max_compute_shared_memory_size(&self) -> Option<u64> { Some(8_192) }
            fn max_compute_work_group_count_x(&self) -> Option<u64> { Some(4_096) }
            fn max_compute_work_group_count_y(&self) -> Option<u64> { Some(2_048) }
            fn max_compute_work_group_count_z(&self) -> Option<u64> { Some(1_024) }
            fn shader_float16(&self) -> Option<bool> { Some(true) }
            fn shader_rounding_mode_rte_float16(&self) -> Option<bool> { Some(true) }
            fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> { Some(true) }
            fn cooperative_matrix(&self) -> Option<bool> { Some(false) }
            fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> { Some(false) }
            fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> { Some(false) }
            fn shader_buffer_float32_atomic_add(&self) -> Option<bool> { Some(false) }
            fn shader_shared_int64_atomics(&self) -> Option<bool> { Some(false) }
            fn shader_denorm_preserve_float32(&self) -> Option<bool> { Some(true) }
            fn shader_fma_float32(&self) -> Option<bool> { Some(true) }
            fn shader_rounding_mode_rte_float32(&self) -> Option<bool> { Some(true) }
        }

        let props =
            vulkan::describe(&LowCapVulkan, &vulkan::Probed::default()).expect("low cap vk props");
        let spec = vulkan_device_spec_from_props(Some(DeviceProperties::Vulkan(props)));
        assert_eq!(spec.limits().max_threads_per_cta, 256, "256-thread cap must not inflate to 1024");
        assert_eq!(spec.limits().max_smem_bytes_per_cta, 8_192, "8 KiB SMEM cap must not inflate to 16 KiB");
        assert_eq!(spec.limits().max_grid_dim, [4_096, 2_048, 1_024], "grid caps must not inflate to 65535");
    }

    #[test]
    fn vulkan_float_controls_intersects_raw_v12_rte_32_with_probe() {
        use seismic_lang::device::{vulkan, ProbeResult, Probes};

        struct RteVulkan;
        impl vulkan::Queries for RteVulkan {
            fn amd_compute_units(&self) -> Option<u64> { None }
            fn nv_shader_sm_count(&self) -> Option<u64> { Some(32) }
            fn fallback_units(&self) -> Option<u64> { Some(1) }
            fn subgroups(&self) -> Option<seismic_lang::device::VulkanSubgroupCapabilities> {
                Some(seismic_lang::device::VulkanSubgroupCapabilities {
                    default_subgroup_size: 32,
                    min_subgroup_size: 32,
                    max_subgroup_size: 32,
                    compute_full_subgroups: true,
                    basic: true,
                    vote: true,
                    ballot: true,
                    shuffle: true,
                    arithmetic: true,
                    uniform_control_flow: true,
                    maximal_reconvergence: true,
                    ..Default::default()
                })
            }
            fn max_compute_work_group_invocations(&self) -> Option<u64> { Some(1024) }
            fn max_compute_shared_memory_size(&self) -> Option<u64> { Some(49_152) }
            fn max_compute_work_group_count_x(&self) -> Option<u64> { Some(65_535) }
            fn max_compute_work_group_count_y(&self) -> Option<u64> { Some(65_535) }
            fn max_compute_work_group_count_z(&self) -> Option<u64> { Some(65_535) }
            fn shader_float16(&self) -> Option<bool> { Some(true) }
            fn shader_rounding_mode_rte_float16(&self) -> Option<bool> { Some(true) }
            fn shader_signed_zero_inf_nan_preserve_float16(&self) -> Option<bool> { Some(true) }
            fn cooperative_matrix(&self) -> Option<bool> { Some(false) }
            fn cooperative_matrix_f16_16x16x16(&self) -> Option<bool> { Some(false) }
            fn integer_dot_product_4x8_mixed_signedness_accelerated(&self) -> Option<bool> { Some(false) }
            fn shader_buffer_float32_atomic_add(&self) -> Option<bool> { Some(false) }
            fn shader_shared_int64_atomics(&self) -> Option<bool> { Some(false) }
            fn shader_denorm_preserve_float32(&self) -> Option<bool> { Some(true) }
            fn shader_fma_float32(&self) -> Option<bool> { Some(true) }
            fn shader_rounding_mode_rte_float32(&self) -> Option<bool> { Some(true) }
        }

        let mut raw = FloatControlCapabilities::default();
        raw.f32.rounding_mode_rte = true;

        // Failed probe (e.g. NVIDIA 580 FDiv trap) must suppress raw v12 advertisement.
        let mut failed = vulkan::Probed::default();
        failed
            .record("rte_32_division", ProbeResult::Answer(0))
            .expect("record failed rte_32_division");
        let props_failed = vulkan::describe(&RteVulkan, &failed).expect("vk props");
        assert!(!props_failed.rounding_rte_32.holds());
        let fc_failed = apply_vulkan_float_control_probes(raw.clone(), Some(&props_failed));
        assert!(
            !fc_failed.f32.rounding_mode_rte,
            "raw_v12_rte_32=true + failed rte_32_division probe must yield rounding_mode_rte=false"
        );

        // Unrun probe also fails closed.
        let props_unrun = vulkan::describe(&RteVulkan, &vulkan::Probed::default()).expect("vk props");
        let fc_unrun = apply_vulkan_float_control_probes(raw.clone(), Some(&props_unrun));
        assert!(!fc_unrun.f32.rounding_mode_rte);

        // Passing probe permits rounding_mode_rte.
        let mut passed = vulkan::Probed::default();
        passed
            .record("rte_32_division", ProbeResult::Answer(1))
            .expect("record passing rte_32_division");
        let props_passed = vulkan::describe(&RteVulkan, &passed).expect("vk props");
        let fc_passed = apply_vulkan_float_control_probes(raw, Some(&props_passed));
        assert!(fc_passed.f32.rounding_mode_rte);
    }

    #[test]
    fn audit3_remote_backend_traps_invariants() {
        // 1. Vulkan Explicit subgroup contract with preferred 32 first (min_width=8, max_width=32)
        // must agree on 32 (not min_width=8), and fixed_width=Some(64) must agree on 64.
        let vk_req32 = SubgroupContract::Explicit {
            fixed_width: None,
            min_width: 8,
            max_width: 32,
            requestable_sizes: vec![32, 8, 16],
            can_pin_size_at_pipeline_creation: true,
            allows_varying_subgroup_size: true,
            supports_require_full_subgroups: true,
            uniform_control_flow: true,
            maximal_reconvergence: false,
        };
        assert_eq!(vk_req32.fixed_width_or_scalar(), 32);

        let base_vk = vulkan_device_spec_from_props(None);
        let (id, mut caps, limits, floor, hierarchy) = base_vk.into_parts();
        caps.subgroup = vk_req32;
        let vk_spec = DeviceSpec::try_new(id, caps, limits, floor, hierarchy).expect("vk spec");
        match backend_target_from_device_spec(&vk_spec) {
            BackendTarget::Vulkan { subgroup_size, .. } => assert_eq!(subgroup_size, 32),
            other => panic!("expected Vulkan BackendTarget, got {other:?}"),
        }

        let vk_fixed64 = SubgroupContract::Explicit {
            fixed_width: Some(64),
            min_width: 64,
            max_width: 64,
            requestable_sizes: Vec::new(),
            can_pin_size_at_pipeline_creation: false,
            allows_varying_subgroup_size: false,
            supports_require_full_subgroups: true,
            uniform_control_flow: true,
            maximal_reconvergence: false,
        };
        assert_eq!(vk_fixed64.fixed_width_or_scalar(), 64);

        // 2. Metal floor S8 x S8 -> S32 atom shape matches opened Metal discovery (32x32x32).
        let metal_floor = metal_device_spec_from_props(None, true);
        let s8_atom = metal_floor
            .capabilities()
            .matrix_atoms
            .iter()
            .find(|a| a.a == MatrixElem::S8 && a.b == MatrixElem::S8 && a.acc == MatrixElem::S32)
            .expect("Metal floor with tensor ops must advertise S8xS8->S32 atom");
        assert_eq!((s8_atom.m, s8_atom.n, s8_atom.k), (32, 32, 32));

        // 3. Discovery retains CPU workers and native per-worker SIMD independently.
        let cpu_info = seismic_codegen::cpu::CpuDeviceInfo {
            arch: "aarch64",
            has_neon: true,
            has_neon_dotprod: true,
            ..Default::default()
        };
        struct ManyCoreCpu;
        impl seismic_lang::device::cpu::Queries for ManyCoreCpu {
            fn worker_cores(&self) -> Option<u64> {
                Some(64)
            }
            fn bf16_tiles(&self) -> Option<bool> {
                Some(false)
            }
        }
        let cpu_props = DeviceProperties::Cpu(
            seismic_lang::device::cpu::describe(
                &ManyCoreCpu,
                &seismic_lang::device::cpu::Probed::default(),
            )
            .expect("cpu props"),
        );
        let cpu_spec = build_device_spec_from_discovery(
            PhysicalIdentity::Registry(0),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cpu {
                info: &cpu_info,
                props: Some(&cpu_props),
                has_sme2: false,
                amx: CpuAmxSupport::NONE,
            },
            None,
        )
        .expect("64-core ARM64 CPU DeviceSpec must build cleanly");
        assert_eq!(CpuTarget::from_device_spec(&cpu_spec).unwrap().simd_lanes, 4);
        assert_eq!(cpu_spec.limits().max_threads_per_cta, CpuTarget::from_probe(&cpu_info).unwrap().max_threads_per_cta);
        assert_eq!(cpu_spec.hierarchy().execution_domain_ids.len(), 64);
        assert_eq!(cpu_spec.capabilities().subgroup, SubgroupContract::NoSubgroup);
        assert_eq!(
            backend_target_from_device_spec(&cpu_spec),
            BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: true,
                has_avx512_vnni: false,
            }
        );

        // 4. x86_64 AVX-512 VNNI classification via the single authoritative backend_target_from_device_spec.
        let x86_spec = build_device_spec_from_discovery(
            PhysicalIdentity::Registry(1),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cpu {
                info: &seismic_codegen::cpu::CpuDeviceInfo {
                    arch: "x86_64",
                    has_avx512f: true,
                    has_avx512vnni: true,
                    ..Default::default()
                },
                props: Some(&cpu_props),
                has_sme2: false,
                amx: CpuAmxSupport::NONE,
            },
            None,
        )
        .expect("x86_64 cpu spec");
        assert_eq!(
            backend_target_from_device_spec(&x86_spec),
            BackendTarget::Cpu {
                has_sme2: false,
                has_neon_sdot: false,
                has_avx512_vnni: true,
            }
        );
    }

    #[test]
    fn vulkan_non_preferred_32_64_subgroup_winner_reaches_spirv_target_and_cache_key() {
        // RDNA3-like Vulkan DeviceSpec: preferred effective_sg = 32, pinnable = [32, 64].
        let base_vk = vulkan_device_spec_from_props(None);
        let (_, mut caps, limits, floor, hierarchy) = base_vk.into_parts();
        caps.subgroup = SubgroupContract::Explicit {
            fixed_width: None,
            min_width: 32,
            max_width: 64,
            requestable_sizes: vec![32, 64],
            can_pin_size_at_pipeline_creation: true,
            allows_varying_subgroup_size: true,
            supports_require_full_subgroups: true,
            uniform_control_flow: true,
            maximal_reconvergence: false,
        };
        let rdna3_spec = DeviceSpec::try_new(
            PhysicalIdentity::Registry(77),
            caps,
            limits,
            floor,
            hierarchy,
        )
        .expect("rdna3 Vulkan DeviceSpec");

        // Default preferred width is 32.
        let default_target =
            SpirvTarget::from_device_spec(&rdna3_spec).expect("default SpirvTarget");
        assert_eq!(default_target.subgroup_size, 32);

        // Forcing non-preferred 64 winner reaches SpirvTarget cleanly.
        let wave64_target =
            SpirvTarget::from_device_spec_with_subgroup_size(&rdna3_spec, Some(64))
                .expect("RDNA3 non-preferred Wave64 SpirvTarget must succeed");
        assert_eq!(wave64_target.subgroup_size, 64);

        // Reject unsupported width (e.g. 16 on [32, 64]).
        assert!(
            SpirvTarget::from_device_spec_with_subgroup_size(&rdna3_spec, Some(16)).is_err(),
            "unsupported subgroup size 16 on RDNA3 [32, 64] must fail closed"
        );

        // Cache identity + registry distinguish 32 vs 64 even for identical SPIR-V words.
        let dummy_words = [0x0723_0203u32, 0x0001_0600, 0, 1, 0];
        use seismic_lang::device::SubgroupStageMode::{DeviceDefault, Pinned, Varying};
        let pin = |size| Pinned { size, require_full_subgroups: true };
        let key_32 = register_spirv_words(&dummy_words, pin(32));
        let variants = [
            DeviceDefault,
            Varying { require_full_subgroups: false },
            Varying { require_full_subgroups: true },
            Pinned { size: 32, require_full_subgroups: false },
            pin(32),
        ];
        let keys: std::collections::HashSet<_> = variants.iter()
            .map(|&mode| register_spirv_words(&dummy_words, mode)).collect();
        assert_eq!(keys.len(), variants.len());
        let key_64 = register_spirv_words(&dummy_words, pin(64));
        assert_ne!(
            key_32, key_64,
            "Vulkan SPIR-V cache keys must distinguish Wave32 vs Wave64 winners"
        );
        let (_, sg_32) = lookup_spirv_module(&key_32).expect("lookup 32");
        let (_, sg_64) = lookup_spirv_module(&key_64).expect("lookup 64");
        assert_eq!(sg_32, pin(32));
        assert_eq!(sg_64, pin(64));
    }

    #[test]
    fn attach_measured_hardware_profile_records_only_qualified_stream_evidence() {
        use seismic_measure::{CalibrationError, MeasuredCeilings};

        let hp = crate::hardware_profile::HardwareProfile {
            stream: crate::hardware_profile::StreamMeasurement::from_reported_cache(
                128 << 20, 32 << 20, [390.0, 400.0, 420.0, 430.0, 450.0],
            ),
            working_set_reads: Vec::new(),
            launch_trials: Vec::new(),
            traversal_trials: Vec::new(),
            vector_samples: Vec::new(),
            l2_bw_gb_s: Some(1_850.0),
            vec_fp32_tflops: 32.0,
            matrix: crate::hardware_profile::MatrixMeasurements::fixture(256.0, Some(384.0)),
            launch_overhead_us: 6.5,
            l1d_bytes: 0,
        };
        let cpu_info = cpu_device_info();
        let spec = build_device_spec_from_discovery(
            PhysicalIdentity::Registry(99),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cpu {
                info: &cpu_info,
                props: None,
                has_sme2: false,
                amx: CpuAmxSupport::NONE,
            },
            Some(&hp),
        )
        .expect("CPU DeviceSpec with HardwareProfile");

        let dram_store = spec.default_store_key();
        let l2_store = StoreKey::new(format!("l2-cache:{}", spec.device_id()));
        let exec_key = spec.default_executor_key();

        let level = spec
            .hierarchy()
            .memory_levels
            .iter()
            .find(|l| l.role == seismic_operand::MemoryLevelRole::Dram)
            .unwrap();
        assert_eq!(level.capacity_bytes, None);

        let mut physics = spec
            .calibrate_fixture(|_| Ok(1.0))
            .expect("fixture DevicePhysics");
        attach_measured_hardware_profile(&mut physics, &hp);

        // DRAM store has sustained BW only and dispersion from the actual passes.
        let dram = physics
            .memory_tier_physics(&dram_store)
            .expect("DRAM store tier recorded");
        assert!((dram.sustained_bw_gbs.get().get() - 420.0).abs() < 1e-9);
        assert_eq!(dram.sustained_bw_gbs.rel_iqr(), Some(30.0f32 / 420.0));
        assert_eq!(dram.peak_bw_gbs, None);
        assert_eq!(
            physics.store_peak_bw_gbs(&dram_store),
            Err(CalibrationError::MissingStorePeakBandwidth(
                dram_store.clone()
            ))
        );

        // L2 is recorded on its own distinct store tier, also with unmeasured peak & rel_iqr.
        let l2 = physics
            .memory_tier_physics(&l2_store)
            .expect("L2 store tier recorded separately");
        assert!((l2.sustained_bw_gbs.get().get() - 1_850.0).abs() < 1e-9);
        assert_eq!(l2.sustained_bw_gbs.rel_iqr(), None);
        assert_eq!(l2.peak_bw_gbs, None);

        // Pipe rates and submission timings preserve unmeasured rel_iqr = None.
        let pipes = physics.pipe_rates(&exec_key).expect("pipe rates recorded");
        let fp32 = pipes
            .rates_gops
            .get(&PipeKind::ScalarF32Fma)
            .expect("fp32 pipe recorded");
        assert!((fp32.get().get() - 32_000.0).abs() < 1e-9);
        assert_eq!(fp32.rel_iqr(), None);

        // No change of matrix shape or precision on attachment.
        let matrix_rate = |n, k, input, acc| {
            pipes
                .rates_gops
                .get(&PipeKind::Matrix(seismic_measure::MatrixKey::new(
                    16, n, k, input, input, acc,
                )))
                .map(|r| r.get().get())
        };
        assert_eq!(matrix_rate(8, 16, "bf16", "f32"), Some(256_000.0));
        assert_eq!(matrix_rate(8, 32, "i8", "i32"), Some(384_000.0));
        assert_eq!(matrix_rate(16, 16, "f16", "f32"), None);
        assert_eq!(matrix_rate(16, 32, "i8", "i32"), None);

        let sub = physics
            .submission_physics(&exec_key)
            .expect("submission physics recorded");
        assert!((sub.dispatch_boundary_us.get().get() - 6.5).abs() < 1e-9);
        assert_eq!(sub.dispatch_boundary_us.rel_iqr(), None);
        assert!(sub.cmdbuf_commit_us.is_none());

        let mut absent = spec
            .calibrate_fixture(|_| Ok(1.0))
            .expect("fixture DevicePhysics for absent stream");
        attach_measured_hardware_profile(
            &mut absent,
            &crate::hardware_profile::HardwareProfile { stream: None, ..hp },
        );
        assert!(absent.memory_tier_physics(&dram_store).is_none());
        assert!(absent.memory_tier_physics(&l2_store).is_some());
    }

    #[test]
    fn cpu_host_placement_uses_calibrated_participant_prefix() {
        struct Pair;
        impl seismic_lang::device::cpu::Queries for Pair {
            fn worker_cores(&self) -> Option<u64> { Some(2) }
            fn bf16_tiles(&self) -> Option<bool> { Some(false) }
        }
        let props = DeviceProperties::Cpu(
            seismic_lang::device::cpu::describe(&Pair, &Default::default()).unwrap(),
        );
        let instructions = seismic_cpu::Instructions::X86 {
            avx2: true, avx512f: true, vnni: true, fp16: false, bf16: true, amx: CpuAmxSupport::NONE,
        };
        let spec = host_cpu_spec(
            PhysicalIdentity::Registry(0), seismic_topology::HostNode::Node(0),
            Some(&props), None, instructions, &[0, 1],
        ).unwrap();
        assert!(spec.cpu_sibling_owners().is_empty());
        let plan = seismic_schedule::planner::CpuWorkPlan::bind(&spec, 17);
        assert_eq!(plan.participants(), 2);
        assert_eq!(plan.range(0), 0..9);
        assert_eq!(plan.range(1), 9..17);
    }

    #[test]
    fn cpu_permissions_survive_discovery_without_implicit_extensions() {
        use seismic_codegen::cpu::CpuDeviceInfo;
        let discover = |info: CpuDeviceInfo| {
            build_device_spec_from_discovery(
                PhysicalIdentity::Registry(19),
                seismic_topology::HostNode::Node(0),
                &OpenedDeviceBackendDiscovery::Cpu {
                    info: &info,
                    props: None,
                    has_sme2: true,
                    amx: CpuAmxSupport::NONE,
                },
                None,
            ).unwrap()
        };
        let arm = CpuDeviceInfo {
            arch: "aarch64",
            has_neon: true,
            ..Default::default()
        };
        let dot = discover(CpuDeviceInfo {
            has_neon_dotprod: true,
            ..arm
        });
        let target = CpuTarget::from_device_spec(&dot).unwrap();
        assert!(target.has_arm_sme() && target.has_arm_sdot());
        assert_eq!(target.simd_lanes, 4);
        assert!(!target.has_arm_usdot() && !target.native_f16_fma);
        assert!(target.matrix_atoms.is_empty());
        assert_eq!(backend_target_from_device_spec(&dot), BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: true,
            has_avx512_vnni: false,
        });
        let mm = discover(CpuDeviceInfo {
            has_neon_i8mm: true,
            has_neon_fp16: true,
            ..arm
        });
        let target = CpuTarget::from_device_spec(&mm).unwrap();
        assert!(target.has_arm_usdot() && !target.has_arm_smmla());
        assert!(!target.has_arm_bfmmla() && target.native_f16_fma);
        assert_eq!(backend_target_from_device_spec(&mm), BackendTarget::Cpu {
            has_sme2: false,
            has_neon_sdot: false,
            has_avx512_vnni: false,
        });
        let vnni = discover(CpuDeviceInfo {
            arch: "x86_64",
            has_avx512f: true,
            has_avx512vnni: true,
            ..Default::default()
        });
        let target = CpuTarget::from_device_spec(&vnni).unwrap();
        assert!(target.has_x86_vnni_u8s8() && !target.has_x86_vnni_s8s8());
        assert!(!target.has_x86_avx512_bf16() && !target.has_x86_avx512_fp16());
    }

    #[test]
    fn cpu_discovery_wires_x86_amx_atoms_and_tile_config_when_permitted() {
        use seismic_codegen::cpu::{CpuDeviceInfo, CpuTarget};

        let x86_info = CpuDeviceInfo {
            arch: "x86_64",
            isa: None,
            logical_cores: 32,
            physical_cores: 16,
            has_avx512vnni: true,
            has_avx512f: true,
            has_avx2: true,
            has_neon: false,
            has_neon_dotprod: false,
            has_neon_i8mm: false,
            ..Default::default()
        };

        // 1. x86-64 with OS tile permission + AMX INT8/BF16/FP16 -> TileConfig edge + all 3 atoms
        //    -> CpuTarget::from_device_spec advertises has_x86_amx() and has_x86_amx_atom(...) for all 3.
        let full_amx = CpuAmxSupport {
            os_tile_perm: true,
            int8: true,
            bf16: true,
            fp16: true,
        };
        let amx_spec = build_device_spec_from_discovery(
            PhysicalIdentity::Registry(101),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cpu {
                info: &x86_info,
                props: None,
                has_sme2: false,
                amx: full_amx,
            },
            None,
        )
        .expect("x86-64 AMX DeviceSpec");
        let edges = &amx_spec.capabilities().execution_mode_edges;
        assert_eq!(edges.len(), 1);
        assert_eq!(edges[0].kind, ExecutionModeKind::TileConfig);
        assert!(!edges[0].clobbers_vector_regs);
        assert!(!edges[0].cluster_shared_unit);
        let atoms = &amx_spec.capabilities().matrix_atoms;
        assert_eq!(atoms.len(), 3);
        assert!(atoms.iter().any(|a| {
            (a.m, a.n, a.k) == (16, 16, 64)
                && (a.a, a.b, a.acc) == (MatrixElem::S8, MatrixElem::S8, MatrixElem::S32)
                && a.mode_edge_index == Some(0)
        }));
        assert!(atoms.iter().any(|a| {
            (a.m, a.n, a.k) == (16, 16, 32)
                && (a.a, a.b, a.acc) == (MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32)
                && a.mode_edge_index == Some(0)
        }));
        assert!(atoms.iter().any(|a| {
            (a.m, a.n, a.k) == (16, 16, 32)
                && (a.a, a.b, a.acc) == (MatrixElem::F16, MatrixElem::F16, MatrixElem::F32)
                && a.mode_edge_index == Some(0)
        }));
        let target = CpuTarget::from_device_spec(&amx_spec).expect("CpuTarget from AMX DeviceSpec");
        assert!(target.has_x86_amx());
        assert!(target.has_x86_amx_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32));
        assert!(target.has_x86_amx_atom(MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32));
        assert!(target.has_x86_amx_atom(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32));

        // 2. Partial AMX (Sapphire Rapids: INT8 + BF16, no FP16) -> only S8 + BF16 atoms advertised.
        let spr_spec = build_device_spec_from_discovery(
            PhysicalIdentity::Registry(102),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cpu {
                info: &x86_info,
                props: None,
                has_sme2: false,
                amx: CpuAmxSupport {
                    os_tile_perm: true,
                    int8: true,
                    bf16: true,
                    fp16: false,
                },
            },
            None,
        )
        .expect("SPR AMX DeviceSpec");
        let spr_target = CpuTarget::from_device_spec(&spr_spec).expect("CpuTarget from SPR spec");
        assert!(spr_target.has_x86_amx());
        assert!(spr_target.has_x86_amx_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32));
        assert!(spr_target.has_x86_amx_atom(MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32));
        assert!(!spr_target.has_x86_amx_atom(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32));

        // 3. Hardware flags set without OS tile permission -> ZERO AMX atoms and ZERO TileConfig.
        let no_perm_spec = build_device_spec_from_discovery(
            PhysicalIdentity::Registry(103),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cpu {
                info: &x86_info,
                props: None,
                has_sme2: false,
                amx: CpuAmxSupport {
                    os_tile_perm: false,
                    int8: true,
                    bf16: true,
                    fp16: true,
                },
            },
            None,
        )
        .expect("x86-64 without OS AMX perm");
        assert!(no_perm_spec.capabilities().execution_mode_edges.is_empty());
        assert!(no_perm_spec.capabilities().matrix_atoms.is_empty());
        let no_perm_target = CpuTarget::from_device_spec(&no_perm_spec).expect("CpuTarget");
        assert!(!no_perm_target.has_x86_amx());
        assert!(!no_perm_target.has_x86_amx_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32));

        // 4. OS tile permission without any AMX atom flags -> ZERO AMX atoms and ZERO TileConfig.
        let no_atoms_spec = build_device_spec_from_discovery(
            PhysicalIdentity::Registry(104),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cpu {
                info: &x86_info,
                props: None,
                has_sme2: false,
                amx: CpuAmxSupport {
                    os_tile_perm: true,
                    int8: false,
                    bf16: false,
                    fp16: false,
                },
            },
            None,
        )
        .expect("x86-64 with tile perm but no AMX atoms");
        assert!(no_atoms_spec.capabilities().execution_mode_edges.is_empty());
        assert!(no_atoms_spec.capabilities().matrix_atoms.is_empty());

        // 5. x86-64 without AMX -> ZERO AMX atoms and ZERO TileConfig.
        let no_amx_spec = build_device_spec_from_discovery(
            PhysicalIdentity::Registry(105),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cpu {
                info: &x86_info,
                props: None,
                has_sme2: false,
                amx: CpuAmxSupport::NONE,
            },
            None,
        )
        .expect("x86-64 without AMX");
        assert!(no_amx_spec.capabilities().execution_mode_edges.is_empty());
        assert!(no_amx_spec.capabilities().matrix_atoms.is_empty());
        let no_amx_target = CpuTarget::from_device_spec(&no_amx_spec).expect("CpuTarget");
        assert!(!no_amx_target.has_x86_amx());
        assert!(!no_amx_target.has_x86_amx_atom(MatrixElem::S8, MatrixElem::S8, MatrixElem::S32));
        assert!(!no_amx_target.has_x86_amx_atom(MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32));
        assert!(!no_amx_target.has_x86_amx_atom(MatrixElem::F16, MatrixElem::F16, MatrixElem::F32));

        // 6. Non-x86-64 (AArch64) with AMX mistakenly set -> ZERO AMX atoms and ZERO TileConfig.
        let arm_info = CpuDeviceInfo {
            arch: "aarch64",
            isa: None,
            logical_cores: 16,
            physical_cores: 8,
            has_avx512vnni: false,
            has_avx512f: false,
            has_avx2: false,
            has_neon: true,
            has_neon_dotprod: true,
            has_neon_i8mm: false,
            ..Default::default()
        };
        let arm_spec = build_device_spec_from_discovery(
            PhysicalIdentity::Registry(106),
            seismic_topology::HostNode::Node(0),
            &OpenedDeviceBackendDiscovery::Cpu {
                info: &arm_info,
                props: None,
                has_sme2: false,
                amx: full_amx,
            },
            None,
        )
        .expect("AArch64 ignoring AMX flags");
        assert!(arm_spec.capabilities().execution_mode_edges.is_empty());
        assert!(arm_spec.capabilities().matrix_atoms.is_empty());
    }
}


#[test]
fn graph_reuse_requires_same_loaded_program_and_entry_at_every_occurrence() {
    let load = || Arc::new(Compile::new(vec![ProgramEntry::named("a"), ProgramEntry::named("b")], ()));
    let first = load();
    let second = load();
    let order = |module: &Arc<Compile<()>>, a, b| Launches(vec![(module.clone(), a), (module.clone(), b)]);
    let cached = order(&first, 0, 1);
    assert!(cached.same_loads(&cached.clone()));
    assert!(!cached.same_loads(&order(&second, 0, 1)));
    assert!(!cached.same_loads(&order(&first, 1, 0)));
    assert!(!cached.same_loads(&order(&first, 0, 0)));
    assert!(!cached.same_loads(&Launches(vec![(first, 0)])));
}


#[test]
fn launch_keys_bind_each_backend_entry_and_lowering_contract() {
    use seismic_lang::device::SubgroupStageMode;
    let text = ProgramPayload::Text("shared".into());
    let spirv = ProgramPayload::SpirvWords(vec![0x0723_0203, 1]);
    let cpu = CpuKernelCSource { c_entry_name: "entry".into(), c_source: "void entry(){}".into() };
    let sample = |payload, code, shared, fmad, safe, subgroup| {
        LoweredKernelSource::compute_source_digest(payload, None, code, shared, fmad, safe, subgroup)
    };
    let default = SubgroupStageMode::DeviceDefault;
    let pinned = SubgroupStageMode::Pinned { size: 32, require_full_subgroups: false };
    for (backend, source, code, strict) in [
        ("cuda", &text, None, sample(&text, None, 0, true, false, default)),
        ("metal", &text, None, sample(&text, None, 0, false, true, default)),
        ("vulkan", &spirv, None, sample(&spirv, None, 0, false, false, pinned)),
        ("cpu", &text, Some(&cpu), sample(&text, None, 0, false, false, default)),
    ] {
        let producer = ArtifactKey::of(&[backend.as_bytes()]);
        let entry = ProgramEntry::named("entry");
        let lowered = sample(source, code, 0, false, false, default);
        let expected = launch_key(&producer, &entry, &lowered);
        assert_ne!(expected, launch_key(&producer, &entry, &strict));
        assert_ne!(expected, launch_key(&producer, &entry, &sample(source, code, 1, false, false, default)));
        let mut changed = entry.clone();
        changed.constants.push(0);
        assert_ne!(expected, launch_key(&producer, &changed, &lowered));
        changed = entry.clone();
        changed.group_size = Some([1, 1, 1]);
        assert_ne!(expected, launch_key(&producer, &changed, &lowered));
    }
}

/// Bidirectional check between one physical kernel's emitted [`MatrixSites`]
/// and its own realized [`ComputeDemand`].
fn verify_matrix_sites_against_demand(
    entry_name: &str,
    kernel_index: usize,
    device: &DeviceSpec,
    demand: &seismic_schedule::planner::ComputeDemand,
    sites: &seismic_codegen::MatrixSites,
) -> Result<(), CompileBridgeError> {
    let caps_atoms = &device.capabilities().matrix_atoms;
    let demand_atoms = demand.matrix_atoms();

    // Forward: every demanded realized `(atom, mode)` must be emitted.
    for &(instruction, _) in demand_atoms {
        let Some(atom) = caps_atoms.get(instruction.index()) else {
            return Err(CompileBridgeError::Codegen {
                entry_name: entry_name.to_string(),
                kernel_index,
                detail: format!(
                    "demanded matrix atom index {} out of range (device has {} atoms)",
                    instruction.index(),
                    caps_atoms.len()
                ),
            });
        };
        if let Some(exact) = instruction.exact_math() {
            if !sites.contains(atom, exact) {
                return Err(CompileBridgeError::Codegen {
                    entry_name: entry_name.to_string(),
                    kernel_index,
                    detail: format!(
                        "resolved matrix {atom:?} exact={exact} was not emitted in {sites:?}"
                    ),
                });
            }
        }
    }

    // Reverse: every emitted `(atom, exact)` must ALWAYS be authorized by
    // `demand.matrix_atoms()`, even when `unpriced_residual_ops > 0.0` (an
    // unrelated unpriced scalar residual must never authorize an unexpected
    // matrix atom in emitted code).
    for (emitted_atom, emitted_exact) in sites.entries() {
        let authorized = demand_atoms.iter().any(|&(instruction, _)| {
            caps_atoms.get(instruction.index()) == Some(emitted_atom)
                && instruction
                    .exact_math()
                    .is_none_or(|req_exact| req_exact == *emitted_exact)
        });
        if !authorized {
            return Err(CompileBridgeError::Codegen {
                entry_name: entry_name.to_string(),
                kernel_index,
                detail: format!(
                    "unexpected emitted matrix {emitted_atom:?} exact={emitted_exact} not authorized by compute demand {demand:?}"
                ),
            });
        }
    }

    Ok(())
}

#[cfg(test)]
mod matrix_site_verification_tests {
    use super::*;
    use seismic_codegen::MatrixSites;
    use seismic_operand::recipe::{
        MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, StorageCapabilities,
        SubgroupContract, SubgroupOps,
    };
    use seismic_operand::{
        DeviceCapabilities, DialectVersionFloor, HardExecutionLimits, OnChipHierarchySpec,
        PhysicalIdentity,
    };
    use seismic_schedule::planner::{ComputeDemand, MatrixInstruction};

    fn test_device_with_atoms(atoms: Vec<MatrixAtomSpec>) -> DeviceSpec {
        DeviceSpec::try_new(
            PhysicalIdentity::Uuid([0xAB; 16]),
            DeviceCapabilities {
                subgroup: SubgroupContract::GuaranteedFixed(32),
                subgroup_ops: SubgroupOps::FULL,
                matrix_atoms: atoms,
                packed_dots: Vec::new(),
                storage: StorageCapabilities::default(),
                float_controls: Default::default(),
                execution_mode_edges: Vec::new(),
            },
            HardExecutionLimits {
                max_threads_per_cta: 1024,
                max_local_size: [1024, 1024, 64],
                residency: seismic_operand::ResidencyLimits::CompilerManaged,
                max_smem_bytes_per_cta: 96 * 1024,
                max_static_smem_bytes_per_cta: 96 * 1024,
                reserved_smem_bytes_per_cta: 0,
                max_param_bytes: 4096,
                max_grid_dim: [65535, 65535, 65535],
                min_buffer_alignment_bytes: 256,
                supports_in_dispatch_host_poll: false,
                max_subgroups_per_cta: None,
            },
            DialectVersionFloor::CudaPtx {
                sm_arch: 120,
                ptx_major: 8,
                ptx_minor: 7,
            },
            OnChipHierarchySpec::default(),
        )
        .expect("valid test DeviceSpec")
    }

    fn atom(a: MatrixElem, acc: MatrixElem, k: u32) -> MatrixAtomSpec {
        MatrixAtomSpec::new_dense(
            16,
            8,
            k,
            a,
            a,
            acc,
            MatrixAtomScope::Subgroup,
            Some(32),
            MatrixLayoutTransparency::ExplicitLaneMap,
        )
    }

    #[test]
    fn verify_matrix_sites_bidirectional_covers_all_six_mjjgpk_cases() {
        let a = atom(MatrixElem::F16, MatrixElem::F32, 16);
        let b = atom(MatrixElem::BF16, MatrixElem::F32, 16);
        let c = atom(MatrixElem::S8, MatrixElem::S32, 32);
        // Include an alias of `a` at index 3 to verify alias invariance.
        let device = test_device_with_atoms(vec![a.clone(), b.clone(), c.clone(), a.clone()]);

        let mut demand_ab = ComputeDemand::default_matrix(0, 1e6);
        demand_ab.add_matrix(MatrixInstruction::default_mode(1), 2e6);
        demand_ab.add_vector_fp32(1e4); // fused epilogue must not interfere

        // 1. Emitted A + B succeeds when A + B are demanded (regardless of emission order).
        let mut sites_ab = MatrixSites::new();
        sites_ab.record(&b, false);
        sites_ab.record(&a, false);
        verify_matrix_sites_against_demand("fused_ab", 0, &device, &demand_ab, &sites_ab)
            .expect("emitted A+B must match demanded A+B");

        // Alias index 3 (equal MatrixAtomSpec to index 0) also matches emitted A cleanly.
        let mut demand_alias_ab = ComputeDemand::default_matrix(3, 1e6);
        demand_alias_ab.add_matrix(MatrixInstruction::default_mode(1), 2e6);
        verify_matrix_sites_against_demand("alias_ab", 0, &device, &demand_alias_ab, &sites_ab)
            .expect("aliased capability index with identical MatrixAtomSpec must match");

        // Unresolved Proposed(0) authorizes either exact mode on atom A, but never atom C.
        let demand_proposed_a = ComputeDemand::proposed_matrix(0, 1e6);
        let mut sites_a_exact = MatrixSites::new();
        sites_a_exact.record(&a, true);
        verify_matrix_sites_against_demand("prop_a", 0, &device, &demand_proposed_a, &sites_a_exact)
            .expect("Proposed atom authorizes its own atom before mode binding");
        let mut sites_c = MatrixSites::new();
        sites_c.record(&c, false);
        assert!(
            verify_matrix_sites_against_demand("prop_a_bad_c", 0, &device, &demand_proposed_a, &sites_c)
                .is_err(),
            "Proposed(A) must reject unauthorized emission of C"
        );

        // 2. Missing B (only A emitted when A + B demanded) fails closed.
        let mut sites_only_a = MatrixSites::new();
        sites_only_a.record(&a, false);
        assert!(
            verify_matrix_sites_against_demand("missing_b", 0, &device, &demand_ab, &sites_only_a)
                .is_err(),
            "missing B must fail closed"
        );

        // 3. Extra C (A + B + C emitted when A + B demanded) fails closed.
        let mut sites_abc = sites_ab.clone();
        sites_abc.record(&c, false);
        assert!(
            verify_matrix_sites_against_demand("extra_c", 0, &device, &demand_ab, &sites_abc)
                .is_err(),
            "extra unauthorized C must fail closed"
        );

        // 4. Wrong mode (`exact_math` mismatch on B) fails closed.
        let mut sites_wrong_mode = MatrixSites::new();
        sites_wrong_mode.record(&a, false);
        sites_wrong_mode.record(&b, true);
        assert!(
            verify_matrix_sites_against_demand("wrong_mode", 0, &device, &demand_ab, &sites_wrong_mode)
                .is_err(),
            "exact_math mismatch on B must fail closed"
        );

        // 5. Empty / VectorFp32-only demand rejects unexpected matrix emission (and accepts empty sites).
        let empty_demand = ComputeDemand::zero();
        let vec_demand = ComputeDemand::vector_fp32(4096.0);
        verify_matrix_sites_against_demand("empty_ok", 0, &device, &empty_demand, &MatrixSites::new())
            .expect("empty demand with zero matrix sites succeeds");
        assert!(
            verify_matrix_sites_against_demand("empty_bad", 0, &device, &empty_demand, &sites_only_a)
                .is_err(),
            "empty demand must reject unexpected matrix emission"
        );
        assert!(
            verify_matrix_sites_against_demand("vec_bad", 0, &device, &vec_demand, &sites_only_a)
                .is_err(),
            "VectorFp32-only demand must reject unexpected matrix emission"
        );

        // 6. Multi-phase isolation: kernel 0 demands/emits A, kernel 1 demands/emits B independently;
        //    swapping either kernel's sites fails closed without cross-contamination.
        let demand_k0 = ComputeDemand::default_matrix(0, 1e6);
        let demand_k1 = ComputeDemand::default_matrix(1, 2e6);
        let mut sites_k0 = MatrixSites::new();
        sites_k0.record(&a, false);
        let mut sites_k1 = MatrixSites::new();
        sites_k1.record(&b, false);
        verify_matrix_sites_against_demand("multi_launch", 0, &device, &demand_k0, &sites_k0)
            .expect("kernel 0 matches A");
        verify_matrix_sites_against_demand("multi_launch", 1, &device, &demand_k1, &sites_k1)
            .expect("kernel 1 matches B");
        assert!(
            verify_matrix_sites_against_demand("multi_launch", 0, &device, &demand_k0, &sites_k1)
                .is_err(),
            "kernel 0 must reject kernel 1's sites"
        );
        assert!(
            verify_matrix_sites_against_demand("multi_launch", 1, &device, &demand_k1, &sites_k0)
                .is_err(),
            "kernel 1 must reject kernel 0's sites"
        );
        assert!(
            verify_matrix_sites_against_demand("multi_launch", 0, &device, &demand_k0, &sites_ab)
                .is_err(),
            "kernel 0 must reject combined A+B sites"
        );

        // 7. Unrelated unpriced_residual_ops > 0 MUST NEVER authorize an unexpected extra matrix atom (`m26uyt`).
        let mut demand_a_plus_residual = ComputeDemand::default_matrix(0, 1e6);
        demand_a_plus_residual.add_unpriced_residual(5e5);
        let mut sites_ac = MatrixSites::new();
        sites_ac.record(&a, false);
        sites_ac.record(&c, false);
        verify_matrix_sites_against_demand(
            "residual_a_ok",
            0,
            &device,
            &demand_a_plus_residual,
            &sites_only_a,
        )
        .expect("authorized A with unrelated scalar residual must pass");
        assert!(
            verify_matrix_sites_against_demand(
                "residual_extra_c",
                0,
                &device,
                &demand_a_plus_residual,
                &sites_ac,
            )
            .is_err(),
            "unrelated unpriced_residual_ops > 0 must NOT authorize unexpected extra matrix C"
        );
        let residual_only = ComputeDemand::unpriced_residual(5e5);
        assert!(
            verify_matrix_sites_against_demand(
                "residual_only_rejects_a",
                0,
                &device,
                &residual_only,
                &sites_only_a,
            )
            .is_err(),
            "unpriced_residual-only demand must reject unexpected matrix emission"
        );
    }
}
