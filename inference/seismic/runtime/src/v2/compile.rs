//! Single end-to-end Seismic v2 compiler entry point in `seismic-runtime`:
//!
//! `seismic_lang::v2` (parse → check → monomorphize)
//!   → `seismic_loop_ir::v2` (lift_monomorphized_entry_v2 → verify_program_v2 → lower_program_v2_to_loop_ir)
//!   → `seismic_schedule::schedule_program_v2_full` (ONE production `CompiledArtifact` / `TilePipelineSpec` / `DagScratchPlan` pipeline)
//!   → `compile_bridge::lower_kernel_to_source` (ONE production 4-backend emitter: PTX / MSL / SPIR-V / CPU SIMD)
//!   → sealed [`PreparedKernelV2`] (with mandatory `CompiledArtifact`, `LoweredKernelSource`s,
//!     device-scoped `ValidatedIndexCache`, single-owner `BindObligation`s, `ProtocolGraphV2`, and `ChannelAbiV2`).
//!
//! Zero competing second codegen backend and zero fabricated default device profiles.

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::{Arc, LazyLock, RwLock};

use seismic_codegen::lower::LoweringContext;
use seismic_lang::device::DeviceProperties;
use seismic_lang::precision::PrecisionContract;
use seismic_lang::registry::BackendName;
use seismic_lang::types::DType;
use seismic_lang::v2::{
    check_module, monomorphize_entry, parse_module, CheckError, MonomorphError, ParseError,
    StagedBindings,
};
use seismic_loop_ir::v2::lift::{lift_monomorphized_entry_v2, LiftV2Error};
use seismic_loop_ir::{RegionParam, TensorDecl, TensorId, TensorRole};
use seismic_native_target::ProgramStatistic;
use seismic_operand::{BackendTarget, TargetCapabilities};
use seismic_schedule::{
    schedule_program_v2_full, DispatchGrid, ScheduleError, ScheduleProgramOptions,
    ScheduledKernel, StepNode, TargetContext, TargetPhysics,
};
use sha2::{Digest, Sha256};

use crate::artifacts::ArtifactKey;
use crate::compile_bridge::{
    form_lowered_kernels_for_device, hash_precision_contract, hash_schedule_flags,
    lower_kernel_to_source, plan_scratch_workspace_from_artifact, target_from_opened_parts,
    BackendCodegenFloor, CompileBridgeError, FormedCompiledRoute, LoweredKernelSource,
    FOUR_LAYER_COMPILER_ABI_VERSION, FOUR_LAYER_COMPILER_BUILD_ID,
};
use crate::hardware_profile::HardwareProfile;
use crate::native::NativeArtifactIdentity;

use super::{PreparedKernelV2, ValidatedIndexCache};

/// Authoritative opened-device hardware & measured physics profile for Seismic v2
/// scheduling and 4-target codegen.
///
/// Built directly from an opened device's [`DeviceProperties`], measured
/// [`HardwareProfile`], [`TargetPhysics`], and [`BackendCodegenFloor`] — never
/// synthesized from a bare [`BackendName`] inside codegen — and carries the
/// single device-scoped [`ValidatedIndexCache`] shared across all artifacts
/// compiled for this device.
#[derive(Clone, Debug)]
pub struct DeviceProfile {
    backend: BackendName,
    target_ctx: TargetContext,
    caps: TargetCapabilities,
    physics: TargetPhysics,
    hardware_profile: Option<HardwareProfile>,
    codegen_floor: BackendCodegenFloor,
    index_cache: Arc<ValidatedIndexCache>,
}

fn validate_target_caps(
    backend: BackendName,
    caps: &TargetCapabilities,
) -> Result<(), CompileV2Error> {
    match (backend, caps.backend) {
        (BackendName::Cuda, BackendTarget::Cuda { sm_arch, .. }) => {
            if sm_arch < 70 {
                return Err(CompileV2Error::UnsupportedTarget {
                    backend,
                    reason: format!(
                        "unsupported CUDA SM architecture sm_{sm_arch} (minimum sm_70)"
                    ),
                });
            }
            Ok(())
        }
        (BackendName::Metal, BackendTarget::Metal { gpu_family, .. }) => {
            if gpu_family < 7 {
                return Err(CompileV2Error::UnsupportedTarget {
                    backend,
                    reason: format!(
                        "unsupported Metal GPU family {gpu_family} (minimum Apple7)"
                    ),
                });
            }
            Ok(())
        }
        (
            BackendName::Vulkan,
            BackendTarget::Vulkan { subgroup_size, .. },
        ) => {
            if subgroup_size == 0 || !subgroup_size.is_power_of_two() {
                return Err(CompileV2Error::UnsupportedTarget {
                    backend,
                    reason: format!(
                        "invalid Vulkan subgroup_size {subgroup_size} (must be a non-zero power of two)"
                    ),
                });
            }
            Ok(())
        }
        (
            BackendName::Cpu,
            BackendTarget::Cpu {
                has_sme2,
                has_neon_sdot,
                has_avx512_vnni,
            },
        ) => {
            if has_avx512_vnni && (has_sme2 || has_neon_sdot) {
                return Err(CompileV2Error::UnsupportedTarget {
                    backend,
                    reason: "contradictory CPU capabilities: both x86 AVX-512 VNNI and ARM NEON/SME2 reported".to_owned(),
                });
            }
            if !has_avx512_vnni && !has_sme2 && !has_neon_sdot {
                return Err(CompileV2Error::UnsupportedTarget {
                    backend,
                    reason: "unsupported CPU ISA: requires x86_64 AVX-512 VNNI or AArch64 NEON SDOT/SME2 (refusing ARM NEON fallback)".to_owned(),
                });
            }
            Ok(())
        }
        (backend, backend_target) => Err(CompileV2Error::UnsupportedTarget {
            backend,
            reason: format!("backend {backend:?} does not match capabilities {backend_target:?}"),
        }),
    }
}

impl DeviceProfile {
    /// Fallibly construct a [`DeviceProfile`] directly from an opened runtime device
    /// (`DeviceInner`), capturing its measured [`HardwareProfile`], [`TargetPhysics`],
    /// opened [`TargetContext`] / [`TargetCapabilities`], and device-scoped
    /// [`ValidatedIndexCache`].
    pub fn try_from_opened_device_with_cache(
        device: &crate::api::device::DeviceInner,
        index_cache: Arc<ValidatedIndexCache>,
    ) -> Result<Self, CompileV2Error> {
        let props = device.properties();
        let physics = device.target_physics().clone();
        let hw = *device.hardware_profile();
        let backend = match props {
            DeviceProperties::Cuda(_) => BackendName::Cuda,
            DeviceProperties::Metal(_) => BackendName::Metal,
            DeviceProperties::Vulkan(_) => BackendName::Vulkan,
            DeviceProperties::Cpu(_) => BackendName::Cpu,
        };
        let (target_ctx, caps) =
            target_from_opened_parts(device.info(), &device.kind, props, 64);
        let codegen_floor =
            BackendCodegenFloor::from_opened_kind(&device.kind, props, &target_ctx, &caps);
        let mut profile = Self::try_from_measured_profile_with_cache(
            backend,
            target_ctx,
            caps,
            physics,
            Some(hw),
            index_cache,
        )?;
        profile.codegen_floor = codegen_floor;
        Ok(profile)
    }

    /// Fallibly construct a [`DeviceProfile`] directly from an opened runtime device.
    pub fn try_from_opened_device(
        device: &crate::api::device::DeviceInner,
    ) -> Result<Self, CompileV2Error> {
        Self::try_from_opened_device_with_cache(device, Arc::new(ValidatedIndexCache::new()))
    }

    /// Construct a [`DeviceProfile`] directly from an opened runtime device
    /// (`DeviceInner`), panicking if the opened device's target capabilities are
    /// unsupported or inconsistent.
    pub fn from_opened_device(device: &crate::api::device::DeviceInner) -> Self {
        Self::try_from_opened_device(device)
            .expect("opened device must have a supported Seismic v2 target profile")
    }

    /// Fallibly construct a [`DeviceProfile`] from explicit opened-device
    /// [`TargetContext`], [`TargetCapabilities`], measured [`TargetPhysics`], and
    /// a shared device-scoped [`ValidatedIndexCache`].
    pub fn try_from_measured_profile_with_cache(
        backend: BackendName,
        target_ctx: TargetContext,
        caps: TargetCapabilities,
        physics: TargetPhysics,
        hardware_profile: Option<HardwareProfile>,
        index_cache: Arc<ValidatedIndexCache>,
    ) -> Result<Self, CompileV2Error> {
        validate_target_caps(backend, &caps)?;
        let codegen_floor = BackendCodegenFloor::from_target_and_caps(&target_ctx, &caps, false);
        Ok(Self {
            backend,
            target_ctx,
            caps,
            physics,
            hardware_profile,
            codegen_floor,
            index_cache,
        })
    }

    /// Fallibly construct a [`DeviceProfile`] from explicit opened-device
    /// [`TargetContext`], [`TargetCapabilities`], and measured [`TargetPhysics`].
    pub fn try_from_measured_profile(
        backend: BackendName,
        target_ctx: TargetContext,
        caps: TargetCapabilities,
        physics: TargetPhysics,
        hardware_profile: Option<HardwareProfile>,
    ) -> Result<Self, CompileV2Error> {
        Self::try_from_measured_profile_with_cache(
            backend,
            target_ctx,
            caps,
            physics,
            hardware_profile,
            Arc::new(ValidatedIndexCache::new()),
        )
    }

    /// Construct a [`DeviceProfile`] from explicit opened-device [`TargetContext`],
    /// [`TargetCapabilities`], and measured [`TargetPhysics`], panicking on
    /// unsupported or mismatched target capabilities.
    pub fn from_measured_profile(
        backend: BackendName,
        target_ctx: TargetContext,
        caps: TargetCapabilities,
        physics: TargetPhysics,
        hardware_profile: Option<HardwareProfile>,
    ) -> Self {
        Self::try_from_measured_profile(backend, target_ctx, caps, physics, hardware_profile)
            .expect("measured device profile must be a supported Seismic v2 target")
    }

    /// Attach an explicit device-scoped [`ValidatedIndexCache`] shared across all
    /// kernels compiled with this [`DeviceProfile`].
    pub fn with_index_cache(mut self, index_cache: Arc<ValidatedIndexCache>) -> Self {
        self.index_cache = index_cache;
        self
    }

    /// Shared device-scoped [`ValidatedIndexCache`] used by all kernels compiled
    /// against this [`DeviceProfile`].
    pub fn index_cache(&self) -> &Arc<ValidatedIndexCache> {
        &self.index_cache
    }

    pub fn backend(&self) -> BackendName {
        self.backend
    }

    pub fn target_ctx(&self) -> &TargetContext {
        &self.target_ctx
    }

    pub fn capabilities(&self) -> TargetCapabilities {
        self.caps
    }

    pub fn physics(&self) -> &TargetPhysics {
        &self.physics
    }

    /// Attach an explicit [`BackendCodegenFloor`] overriding driver/API ceilings
    /// (e.g., offline floor-matrix testing against `sm_70 / PTX 6.0`, `Metal 3.1`,
    /// or `Vulkan 1.2 / SPIR-V 1.5`).
    pub fn with_codegen_floor(mut self, codegen_floor: BackendCodegenFloor) -> Self {
        self.codegen_floor = codegen_floor;
        self
    }

    pub fn codegen_floor(&self) -> BackendCodegenFloor {
        self.codegen_floor
    }

    pub fn hardware_profile(&self) -> Option<&HardwareProfile> {
        self.hardware_profile.as_ref()
    }
}

/// Fail-closed error returned by [`compile_v2_for_device`] and [`compile_v2_for_device_with_options`].
#[derive(Clone, Debug)]
pub enum CompileV2Error {
    UnsupportedTarget {
        backend: BackendName,
        reason: String,
    },
    Parse(ParseError),
    Check(CheckError),
    Monomorph(MonomorphError),
    Lift(LiftV2Error),
    Schedule(ScheduleError),
    Codegen(CompileBridgeError),
}

impl fmt::Display for CompileV2Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedTarget { backend, reason } => {
                write!(f, "v2 unsupported target for {backend:?}: {reason}")
            }
            Self::Parse(e) => write!(f, "v2 parse error: {e:?}"),
            Self::Check(e) => write!(f, "v2 typecheck failed: {e:?}"),
            Self::Monomorph(e) => write!(f, "v2 monomorphization error: {e:?}"),
            Self::Lift(e) => write!(f, "v2 IR lift error: {e}"),
            Self::Schedule(e) => write!(f, "v2 schedule error: {e}"),
            Self::Codegen(e) => write!(f, "v2 production codegen error: {e}"),
        }
    }
}

impl std::error::Error for CompileV2Error {}

/// Deterministic SHA-256 compile cache key for Seismic v2 compilation, hashing
/// compiler build/ABI identity, source text, entry name, canonicalized
/// [`StagedBindings`] (`spec.stable_digest()`), precision contract, target
/// capabilities, codegen floor ceilings, and schedule options.
pub fn v2_compile_cache_key(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: &PrecisionContract,
    device_profile: &DeviceProfile,
    options: &ScheduleProgramOptions,
) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"seismic-v2-compile-cache-v1\0");
    h.update(FOUR_LAYER_COMPILER_BUILD_ID.as_bytes());
    h.update(FOUR_LAYER_COMPILER_ABI_VERSION.to_le_bytes());
    h.update((source.len() as u64).to_le_bytes());
    h.update(source.as_bytes());
    h.update((entry_name.len() as u64).to_le_bytes());
    h.update(entry_name.as_bytes());
    h.update(spec.stable_digest());
    hash_precision_contract(&mut h, precision);
    h.update(hash_schedule_flags(options));
    h.update(device_profile.backend().as_str().as_bytes());
    let caps_bytes = postcard::to_stdvec(&device_profile.capabilities()).unwrap_or_default();
    h.update((caps_bytes.len() as u64).to_le_bytes());
    h.update(&caps_bytes);
    let floor_bytes = postcard::to_stdvec(&device_profile.codegen_floor()).unwrap_or_default();
    h.update((floor_bytes.len() as u64).to_le_bytes());
    h.update(&floor_bytes);
    let target_ctx = device_profile.target_ctx();
    h.update(target_ctx.max_threads_per_cta.to_le_bytes());
    h.update(target_ctx.max_ctas_per_sm.to_le_bytes());
    h.update(target_ctx.max_smem_bytes_per_cta.to_le_bytes());
    h.update(target_ctx.max_smem_bytes_per_sm.to_le_bytes());
    h.update(target_ctx.supported_subgroup_sizes[0].to_le_bytes());
    h.update(target_ctx.supported_subgroup_sizes[1].to_le_bytes());
    h.update((target_ctx.supported_mmas.len() as u64).to_le_bytes());
    for mma in &target_ctx.supported_mmas {
        if let Ok(bytes) = postcard::to_stdvec(mma) {
            h.update(&bytes);
        }
    }
    h.finalize().into()
}

struct CachedV2CompiledBody {
    artifact: Arc<seismic_schedule::CompiledArtifact>,
    lowered_kernels: Vec<LoweredKernelSource>,
    bind_obligations: Vec<super::BindObligation>,
    protocol_graph: seismic_schedule::v2::ProtocolGraphV2,
    channel_abis: Vec<(seismic_loop_ir::v2::RingId, super::ChannelAbiV2)>,
}

static V2_COMPILE_CACHE: LazyLock<RwLock<HashMap<[u8; 32], Arc<CachedV2CompiledBody>>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

/// Formed, runnable Seismic v2 kernel produced by compiling through
/// [`compile_v2_for_device_with_options`] and forming every lowered kernel
/// through the opened device's [`crate::formation::ProgramFormer`] (or
/// persistent CPU binary store).
pub struct FormedKernelV2 {
    prepared: PreparedKernelV2,
    route: FormedCompiledRoute,
    launch_keys: Vec<ArtifactKey>,
    launch_stats: Vec<Vec<ProgramStatistic>>,
    artifact_identity: NativeArtifactIdentity,
}

impl FormedKernelV2 {
    pub fn prepared(&self) -> &PreparedKernelV2 {
        &self.prepared
    }

    pub fn route(&self) -> &FormedCompiledRoute {
        &self.route
    }

    pub fn launch_keys(&self) -> &[ArtifactKey] {
        &self.launch_keys
    }

    pub fn launch_stats(&self) -> &[Vec<ProgramStatistic>] {
        &self.launch_stats
    }

    pub fn artifact_identity(&self) -> &NativeArtifactIdentity {
        &self.artifact_identity
    }
}

/// Compile and form a Seismic v2 kernel directly through an opened device's
/// [`DeviceProfile`], unified compile cache (keyed by [`StagedBindings`]), and
/// [`crate::formation::ProgramFormer`].
pub fn form_v2_for_device(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
) -> Result<FormedKernelV2, CompileV2Error> {
    let profile = DeviceProfile::try_from_opened_device(device)?;
    let options = ScheduleProgramOptions::for_physics(profile.physics().clone())
        .with_precision(precision.clone());
    form_v2_for_device_with_options(device, source, entry_name, spec, precision, &profile, &options)
}

/// Compile and form a Seismic v2 kernel with explicit [`DeviceProfile`] and
/// [`ScheduleProgramOptions`] through `device`'s [`crate::formation::ProgramFormer`].
pub fn form_v2_for_device_with_options(
    device: &Arc<crate::api::device::DeviceInner>,
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    device_profile: &DeviceProfile,
    options: &ScheduleProgramOptions,
) -> Result<FormedKernelV2, CompileV2Error> {
    let prepared = compile_v2_for_device_with_options(
        source,
        entry_name,
        spec,
        precision,
        device_profile,
        options,
    )?;
    let (route, launch_keys, launch_stats, artifact_identity) = form_lowered_kernels_for_device(
        device,
        prepared.lowered_kernels(),
        prepared.entry_name(),
        device_profile.capabilities().backend,
    )
    .map_err(CompileV2Error::Codegen)?;
    Ok(FormedKernelV2 {
        prepared,
        route,
        launch_keys,
        launch_stats,
        artifact_identity,
    })
}

/// Single end-to-end Seismic v2 compilation entry point from source text directly to
/// a sealed [`PreparedKernelV2`] using the real opened device's [`DeviceProfile`]
/// and our ONE production `CompiledArtifact` + `compile_bridge::lower_kernel_to_source` pipeline.
pub fn compile_v2_for_device(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    device_profile: &DeviceProfile,
) -> Result<PreparedKernelV2, CompileV2Error> {
    let options = ScheduleProgramOptions::for_physics(device_profile.physics().clone())
        .with_precision(precision.clone());
    compile_v2_for_device_with_options(source, entry_name, spec, precision, device_profile, &options)
}

/// End-to-end Seismic v2 compilation entry point with explicit production
/// [`ScheduleProgramOptions`] driven by the real opened device's [`DeviceProfile`].
pub fn compile_v2_for_device_with_options(
    source: &str,
    entry_name: &str,
    spec: &StagedBindings,
    precision: PrecisionContract,
    device_profile: &DeviceProfile,
    options: &ScheduleProgramOptions,
) -> Result<PreparedKernelV2, CompileV2Error> {
    let cache_key =
        v2_compile_cache_key(source, entry_name, spec, &precision, device_profile, options);
    if let Ok(guard) = V2_COMPILE_CACHE.read() {
        if let Some(cached) = guard.get(&cache_key) {
            return Ok(PreparedKernelV2::from_compiled(
                entry_name.to_string(),
                spec.clone(),
                precision,
                device_profile.backend(),
                Arc::clone(&cached.artifact),
                cached.lowered_kernels.clone(),
                cached.bind_obligations.clone(),
                cached.protocol_graph.clone(),
                cached.channel_abis.clone(),
                Arc::clone(device_profile.index_cache()),
            ));
        }
    }

    // 1. Parse & typecheck v2 module.
    let ast = parse_module(source).map_err(CompileV2Error::Parse)?;
    let checked = check_module(source, &ast).map_err(CompileV2Error::Check)?;

    // 2. Monomorphize entry for the staged bindings & caller precision contract.
    let mono = monomorphize_entry(&checked, entry_name, spec.clone(), precision.clone())
        .map_err(CompileV2Error::Monomorph)?;

    // 3. Direct AST -> `LoopProgramV2` lift (preserving `BindObligation`s and `Ring` ABIs).
    let lifted = lift_monomorphized_entry_v2(&mono).map_err(CompileV2Error::Lift)?;
    let channel_abis: Vec<_> = lifted
        .program
        .rings
        .iter()
        .map(|(id, decl)| (*id, decl.abi.clone()))
        .collect();

    // 4. Direct v2 scheduling into our ONE production `CompiledArtifact` pipeline.
    let mut effective_options = options.clone();
    if precision.is_exact() || lifted.program.exact_floors.whole_entry {
        effective_options.precision = PrecisionContract::Exact;
    } else {
        effective_options.precision = precision.clone();
    }
    let caps = device_profile.capabilities();
    let (artifact, lowered_ir, protocol_graph) = schedule_program_v2_full(
        &lifted.program,
        device_profile.target_ctx(),
        caps,
        &effective_options,
    )
    .map_err(CompileV2Error::Schedule)?;
    let artifact = Arc::new(artifact);

    // 5. Collect scheduled kernels and populate production `LoweringContext` + `DagScratchPlan`
    //    workspace layout, then lower every kernel via our ONE production 4-backend emitter
    //    (`compile_bridge::lower_kernel_to_source`).
    let mut kernels: Vec<&ScheduledKernel> = Vec::new();
    let mut indirect_command_tensors: HashSet<TensorId> = HashSet::new();
    for node in artifact.step_graph().nodes() {
        if let StepNode::Kernel(kernel) = node {
            if let DispatchGrid::Indirect { command_tensor, .. } = kernel.grid() {
                indirect_command_tensors.insert(*command_tensor);
            }
            kernels.push(kernel);
        }
    }

    let mut lowering_ctx = LoweringContext::default().with_program(&lowered_ir.program);
    lowering_ctx.policy = lowering_ctx.policy.clone().resolve_for_precision(
        effective_options.precision.clone(),
        caps.backend,
        device_profile.target_ctx().supports_in_dispatch_host_poll,
    );

    // Assign deterministic buffer ordinals for non-scratch tensors and word offsets
    // for scalar parameters, symbolic tensor extents, and slab row divisors.
    let mut next_buf_ord = 0usize;
    let mut next_word = 0usize;
    let mut packed_scratch_decls: Vec<&TensorDecl> = Vec::new();
    for decl in &lowered_ir.program.tensors {
        if decl.role == TensorRole::Scratch {
            packed_scratch_decls.push(decl);
        } else {
            lowering_ctx.abi.tensor_ordinals.insert(decl.id, next_buf_ord);
            next_buf_ord += 1;
        }
        for axis in 0..decl.view.extents.len() {
            lowering_ctx.abi.extent_params.insert((decl.id, axis), next_word);
            next_word += 1;
        }
        if decl.view.slab.is_some() {
            lowering_ctx.abi.slab_rows_words.insert(decl.id, next_word);
            next_word += 1;
        }
    }
    for param in &lowered_ir.program.params {
        if let RegionParam::Scalar(vid, dtype) = *param {
            lowering_ctx.abi.param_words.insert(vid, next_word);
            next_word += if matches!(dtype, DType::U64) { 2 } else { 1 };
        }
    }

    let scratch_ws = plan_scratch_workspace_from_artifact(
        &lowered_ir.program,
        &artifact,
        &kernels,
        &packed_scratch_decls,
        &indirect_command_tensors,
        next_buf_ord,
        &mut lowering_ctx,
    )
    .map_err(CompileV2Error::Codegen)?;

    let mut extra_buf_ord =
        next_buf_ord + usize::from(scratch_ws.workspace_buffer_ordinal.is_some());
    for decl in &packed_scratch_decls {
        if !lowering_ctx.abi.tensor_ordinals.contains_key(&decl.id) {
            lowering_ctx.abi.tensor_ordinals.insert(decl.id, extra_buf_ord);
            extra_buf_ord += 1;
        }
    }

    let direct_abi = lowering_ctx.abi.direct_launch_abi();
    let codegen_floor = device_profile.codegen_floor();
    let mut lowered_kernels: Vec<LoweredKernelSource> = Vec::with_capacity(kernels.len());
    for (idx, kernel) in kernels.iter().enumerate() {
        let symbol = if idx == 0 {
            entry_name.to_string()
        } else {
            format!("{entry_name}_k{idx}")
        };
        let lowered = lower_kernel_to_source(
            caps.backend,
            codegen_floor,
            kernel,
            &lowering_ctx,
            scratch_ws.launch_scratch_layouts.get(idx),
            direct_abi,
            &symbol,
            entry_name,
            idx,
        )
        .map_err(CompileV2Error::Codegen)?;
        lowered_kernels.push(lowered);
    }

    // 6. Store in unified in-process v2 compile cache and seal into `PreparedKernelV2`
    //    sharing the device-scoped `ValidatedIndexCache`.
    let cached = Arc::new(CachedV2CompiledBody {
        artifact: Arc::clone(&artifact),
        lowered_kernels: lowered_kernels.clone(),
        bind_obligations: lifted.bind_obligations.clone(),
        protocol_graph: protocol_graph.clone(),
        channel_abis: channel_abis.clone(),
    });
    if let Ok(mut guard) = V2_COMPILE_CACHE.write() {
        guard.insert(cache_key, cached);
    }
    Ok(PreparedKernelV2::from_compiled(
        entry_name.to_string(),
        spec.clone(),
        precision,
        device_profile.backend(),
        artifact,
        lowered_kernels,
        lifted.bind_obligations,
        protocol_graph,
        channel_abis,
        Arc::clone(device_profile.index_cache()),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_bridge::{
        cpu_target_from_props_with_features, cuda_target_from_props, vulkan_target_from_props,
        CpuHostFeatures,
    };

    #[test]
    fn x86_64_without_avx512_vnni_fails_closed_and_never_emits_arm_neon() {
        let x86_no_avx512 = CpuHostFeatures {
            is_aarch64: false,
            has_sme2: false,
            has_neon_sdot: false,
            has_avx512_vnni: false,
            simd_f32_lanes: 8, // AVX2 only
        };
        let (target_ctx, caps) = cpu_target_from_props_with_features(None, x86_no_avx512, 64);
        let res = DeviceProfile::try_from_measured_profile(
            BackendName::Cpu,
            target_ctx,
            caps,
            TargetPhysics::reference_for_tests(),
            None,
        );
        assert!(
            matches!(
                res,
                Err(CompileV2Error::UnsupportedTarget {
                    backend: BackendName::Cpu,
                    ..
                })
            ),
            "x86_64 without AVX-512 VNNI MUST fail closed instead of falling back to ArmNeonSdot, got: {res:?}"
        );
    }

    #[test]
    fn rejects_mismatched_backend_and_unsupported_gpu_targets() {
        let (cuda_ctx, cuda_caps) = cuda_target_from_props(None, Some((12, 0)), true, 64);
        assert!(matches!(
            DeviceProfile::try_from_measured_profile(
                BackendName::Cpu,
                cuda_ctx.clone(),
                cuda_caps,
                TargetPhysics::reference_for_tests(),
                None,
            ),
            Err(CompileV2Error::UnsupportedTarget {
                backend: BackendName::Cpu,
                ..
            })
        ));

        // sm_70 (Volta) is the locked CUDA semantic floor and MUST be accepted.
        let mut sm70_caps = cuda_caps;
        sm70_caps.backend = BackendTarget::Cuda {
            sm_arch: 70,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: false,
        };
        assert!(
            DeviceProfile::try_from_measured_profile(
                BackendName::Cuda,
                cuda_ctx.clone(),
                sm70_caps,
                TargetPhysics::reference_for_tests(),
                None,
            )
            .is_ok(),
            "CUDA sm_70 (Volta semantic floor) must be accepted"
        );

        // sm_61 (Pascal) is below the locked sm_70 floor and MUST be rejected.
        let mut sm61_caps = cuda_caps;
        sm61_caps.backend = BackendTarget::Cuda {
            sm_arch: 61,
            has_nvfp4_mma: false,
            has_dp4a: true,
            has_bf16: false,
        };
        assert!(matches!(
            DeviceProfile::try_from_measured_profile(
                BackendName::Cuda,
                cuda_ctx,
                sm61_caps,
                TargetPhysics::reference_for_tests(),
                None,
            ),
            Err(CompileV2Error::UnsupportedTarget {
                backend: BackendName::Cuda,
                ..
            })
        ));

        let (vk_ctx, mut vk_caps) = vulkan_target_from_props(None, None, 64);
        vk_caps.backend = BackendTarget::Vulkan {
            subgroup_size: 0,
            has_coop_mat: false,
            has_int8_coop_mat: false,
            has_int_dot: false,
            has_bf16: false,
        };
        assert!(matches!(
            DeviceProfile::try_from_measured_profile(
                BackendName::Vulkan,
                vk_ctx,
                vk_caps,
                TargetPhysics::reference_for_tests(),
                None,
            ),
            Err(CompileV2Error::UnsupportedTarget {
                backend: BackendName::Vulkan,
                ..
            })
        ));
    }

    #[test]
    fn two_compiled_artifacts_share_one_device_scoped_validated_index_cache() {
        let (target_ctx, caps) = cuda_target_from_props(None, Some((12, 0)), true, 64);
        let shared_cache = Arc::new(ValidatedIndexCache::new());
        let profile = DeviceProfile::try_from_measured_profile_with_cache(
            BackendName::Cuda,
            target_ctx,
            caps,
            TargetPhysics::reference_for_tests(),
            None,
            Arc::clone(&shared_cache),
        )
        .expect("valid CUDA profile");

        let source = r#"
fn add_one<dim M>(
    x: &[M] f32,
    out: &mut [M] f32,
) {
    par for i in 0..M {
        out[i] = x[i] + 1.0f32;
    }
}
"#;
        let k1 = compile_v2_for_device(
            source,
            "add_one",
            &StagedBindings::default(),
            PrecisionContract::Exact,
            &profile,
        )
        .expect("compile k1");
        let k2 = compile_v2_for_device(
            source,
            "add_one",
            &StagedBindings::default(),
            PrecisionContract::Exact,
            &profile,
        )
        .expect("compile k2");

        assert!(Arc::ptr_eq(k1.index_cache(), &shared_cache));
        assert!(Arc::ptr_eq(k1.index_cache(), k2.index_cache()));
        assert!(!k1.lowered_kernels().is_empty());
        assert!(k1.lowered_kernels()[0].source.text.contains(".entry"));
    }
}
