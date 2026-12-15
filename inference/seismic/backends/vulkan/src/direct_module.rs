//! Direct Vulkan pipeline creation. Fresh and cache-loaded modules resolve
//! subgroup requirements against the same compute-stage contract.

use crate::device::Device;
use seismic_lang::device::VulkanSubgroupCapabilities;
use ash::vk;
use seismic_native_target::{NativeCompilationError, ProgramEntry, ProgramStatistic, StatisticValue};

pub use seismic_lang::device::SubgroupStageMode;

/// Resolve semantic requirements to the minimum Vulkan stage controls.
/// Vulkan's "Subgroup Size" and "Full Subgroups" rules depend on the
/// module's SPIR-V version, independently of the device API version.
fn resolve_stage_subgroup_config(
    symbol: &str,
    threads: [u32; 3],
    reads_subgroups: bool,
    mode: SubgroupStageMode,
    caps: &VulkanSubgroupCapabilities,
    spirv_16: bool,
) -> Result<(vk::PipelineShaderStageCreateFlags, Option<u32>), NativeCompilationError> {
    use vk::PipelineShaderStageCreateFlags as Flags;
    let contract = caps.contract();
    let mut flags = Flags::empty();
    let (pin, divisor, full) = match mode {
        SubgroupStageMode::DeviceDefault if !reads_subgroups => return Ok((flags, None)),
        // A raw shader with no declared width-independence must have a
        // known width. A preferred pin cannot stand in for a device default.
        SubgroupStageMode::DeviceDefault => {
            let width = contract.effective_unpinned_fixed_width()
                .or_else(|| (!spirv_16).then_some(caps.default_subgroup_size))
                .filter(|w| w.is_power_of_two())
                .ok_or_else(|| toolchain(format!("`{symbol}` lacks a fixed subgroup contract")))?;
            (None, width, true)
        }
        SubgroupStageMode::Varying { require_full_subgroups } => {
            if !spirv_16 {
                if !caps.subgroup_size_control {
                    return Err(toolchain(format!("`{symbol}` cannot request varying subgroups")));
                }
                flags |= Flags::ALLOW_VARYING_SUBGROUP_SIZE;
            }
            (None, caps.max_subgroup_size, require_full_subgroups)
        }
        SubgroupStageMode::Pinned { size, require_full_subgroups } => {
            let pin = contract.launch_pin(Some(size))
                .map_err(|e| toolchain(format!("`{symbol}`: {e}")))?;
            if pin.is_some() {
                let total = threads.into_iter().try_fold(1u32, u32::checked_mul);
                if !total.is_some_and(|n| caps.satisfies_max_workgroup_subgroups(size, n)) {
                    return Err(toolchain(format!(
                        "`{symbol}` workgroup {threads:?} at width {size} exceeds maxComputeWorkgroupSubgroups ({})",
                        caps.max_compute_workgroup_subgroups
                    )));
                }
            }
            (pin, size, require_full_subgroups)
        }
    };
    if full {
        if !divisor.is_power_of_two() || threads[0] == 0 || !threads[0].is_multiple_of(divisor) {
            return Err(toolchain(format!(
                "`{symbol}` requires full subgroups: local_x={} must be divisible by {divisor}", threads[0]
            )));
        }
        if !spirv_16 {
            if !caps.compute_full_subgroups {
                return Err(toolchain(format!("`{symbol}` cannot require full subgroups before SPIR-V 1.6")));
            }
            flags |= Flags::REQUIRE_FULL_SUBGROUPS;
        }
    }
    Ok((flags, pin))
}

/// Opt-in environment variable that enables `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR`
/// on Vulkan compute pipelines (used by tuning/evaluation spill checks).
///
/// Pipeline statistics are never read during model loading, assessment, or
/// inference, and enabling `CAPTURE_STATISTICS_KHR` unconditionally triggers
/// an AMDVLK/LLPC access violation (`0xC0000005`) inside `vkCreateComputePipelines`
/// on large packed compute modules (Issue #355).
pub const PIPELINE_STATISTICS_ENV: &str = "MAGNITUDE_PIPELINE_STATISTICS";

/// One decision for the lifetime of a logical device. The artifact key,
/// compilation and cache loading must agree even if the environment changes.
#[derive(Clone, Copy)]
pub(crate) struct PipelineOptions(vk::PipelineCreateFlags);

impl PipelineOptions {
    pub(crate) fn opened(has_executables: bool) -> Self {
        Self::select(has_executables, std::env::var_os(PIPELINE_STATISTICS_ENV).is_some())
    }

    pub(crate) fn select(has_executables: bool, capture_statistics: bool) -> Self {
        // One formed pipeline can execute a whole grid or a workgroup
        // subrange. Keep the capability in both cache identity and loading.
        let mut flags = vk::PipelineCreateFlags::DISPATCH_BASE;
        if has_executables && capture_statistics {
            flags |= vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR;
        }
        Self(flags)
    }

    pub(crate) fn compile_flags(self) -> vk::PipelineCreateFlags {
        self.0
    }

    pub(crate) fn load_flags(self) -> vk::PipelineCreateFlags {
        self.0 | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
    }
}

fn toolchain(error: impl std::fmt::Display) -> NativeCompilationError {
    NativeCompilationError::ToolchainFailure(error.to_string())
}

/// Pre-validated SPIR-V module + emitter-recorded metadata for zero-rewriting
/// pipeline creation (no post-emit `seal::fma_khr` or `uniformity::reads_subgroups`).
#[derive(Clone, Copy, Debug)]
pub struct DirectSpirvEntry<'a> {
    pub words: &'a [u32],
    pub entry: &'a ProgramEntry,
    pub reads_subgroups: bool,
    /// Subgroup size control mode for pipeline creation (explicitly pinning an
    /// alternate width such as 32 vs 64 on RDNA3/4 when requested, or falling
    /// back to [`SubgroupStageMode::DeviceDefault`]).
    pub subgroup_mode: SubgroupStageMode,
}

/// Resolve `(threads, stage_flags, required_subgroup_size)` for one
/// [`DirectSpirvEntry`] against the device's [`VulkanSubgroupCapabilities`].
///
/// Used directly by [`DirectModule::create`] and exposed for unit testing
/// non-preferred subgroup width propagation (e.g. Wave32 vs Wave64 on RDNA3)
/// without requiring live Vulkan hardware.
pub fn resolve_entry_pipeline_subgroup_spec(
    entry: &DirectSpirvEntry<'_>,
    caps: &VulkanSubgroupCapabilities,
) -> Result<([u32; 3], vk::PipelineShaderStageCreateFlags, Option<u32>), NativeCompilationError> {
    let threads = entry.entry.group_size.ok_or_else(|| {
        NativeCompilationError::MalformedToolchainOutput(format!(
            "`{}` carries no workgroup size", entry.entry.symbol
        ))
    })?;
    let (stage_flags, required_subgroup_size) = resolve_stage_subgroup_config(
        &entry.entry.symbol,
        threads,
        entry.reads_subgroups,
        entry.subgroup_mode,
        caps,
        entry.words.get(1).is_some_and(|&version| version >= 0x0001_0600),
    )?;
    Ok((threads, stage_flags, required_subgroup_size))
}

/// Inspect a SPIR-V binary for subgroup capability, builtin, instruction, or
/// subgroup-scoped barrier usage.
///
/// Used by [`DirectModule::compile`] and [`DirectModule::load`] so neither path
/// infers `reads_subgroups` from workgroup-size divisibility (which would hide
/// genuine workgroup/subgroup contract mismatches).
pub fn spirv_reads_subgroups(words: &[u32]) -> Result<bool, NativeCompilationError> {
    const SPIRV_MAGIC: u32 = 0x0723_0203;
    const OP_CAPABILITY: u32 = 17;
    const OP_TYPE_INT: u32 = 21;
    const OP_CONSTANT: u32 = 43;
    const OP_DECORATE: u32 = 71;
    const OP_CONTROL_BARRIER: u32 = 224;
    const OP_MEMORY_BARRIER: u32 = 225;
    const OP_TYPE_COOPERATIVE_MATRIX_KHR: u32 = 4456;
    const DECORATION_BUILT_IN: u32 = 11;
    const SCOPE_SUBGROUP: u32 = 3;

    if words.len() < 5 || words[0] != SPIRV_MAGIC {
        return Err(NativeCompilationError::MalformedToolchainOutput(
            "SPIR-V module has missing or invalid header".to_owned(),
        ));
    }

    let mut int32_type_ids: Vec<u32> = Vec::new();
    let mut subgroup_scope_const_ids: Vec<u32> = Vec::new();
    let mut i = 5usize;
    while i < words.len() {
        let header = words[i];
        let word_count = (header >> 16) as usize;
        let opcode = header & 0xFFFF;
        if word_count == 0 || i + word_count > words.len() {
            return Err(NativeCompilationError::MalformedToolchainOutput(format!(
                "SPIR-V instruction at word {i} has invalid length {word_count} (module len {})",
                words.len()
            )));
        }
        match opcode {
            OP_CAPABILITY if word_count >= 2 => {
                let cap = words[i + 1];
                if matches!(
                    cap,
                    61..=68        // GroupNonUniform..GroupNonUniformQuad
                        | 4423     // SubgroupBallotKHR
                        | 4431     // SubgroupVoteKHR
                        | 5297     // GroupNonUniformPartitionedNV
                        | 5568..=5570 // SubgroupShuffle/BufferBlockIO/ImageBlockIO INTEL
                        | 6022     // CooperativeMatrixKHR
                        | 6026     // GroupNonUniformRotateKHR
                ) {
                    return Ok(true);
                }
            }
            OP_DECORATE if word_count >= 4 && words[i + 2] == DECORATION_BUILT_IN => {
                let builtin = words[i + 3];
                if matches!(
                    builtin,
                    36..=41        // SubgroupSize..SubgroupLocalInvocationId
                        | 4416..=4420 // SubgroupEqMask..SubgroupLtMask
                ) {
                    return Ok(true);
                }
            }
            // OpGroupNonUniformElect (333) .. OpGroupNonUniformQuadSwap (366),
            // OpGroupNonUniformRotateKHR (4431), OpTypeCooperativeMatrixKHR (4456).
            333..=366 | 4431 | OP_TYPE_COOPERATIVE_MATRIX_KHR => {
                return Ok(true);
            }
            OP_TYPE_INT if word_count >= 4 && words[i + 2] == 32 => {
                int32_type_ids.push(words[i + 1]);
            }
            OP_CONSTANT if word_count == 4 && words[i + 3] == SCOPE_SUBGROUP => {
                if int32_type_ids.contains(&words[i + 1]) {
                    subgroup_scope_const_ids.push(words[i + 2]);
                }
            }
            OP_CONTROL_BARRIER if word_count >= 4 => {
                let exec_scope = words[i + 1];
                let mem_scope = words[i + 2];
                if subgroup_scope_const_ids.contains(&exec_scope)
                    || subgroup_scope_const_ids.contains(&mem_scope)
                {
                    return Ok(true);
                }
            }
            OP_MEMORY_BARRIER if word_count >= 3 => {
                let mem_scope = words[i + 1];
                if subgroup_scope_const_ids.contains(&mem_scope) {
                    return Ok(true);
                }
            }
            _ => {}
        }
        i += word_count;
    }
    Ok(false)
}

/// Shared owner of a [`DirectModule`]'s compiled `vk::Pipeline` handles.
/// Retained by [`DirectModule`], [`crate::direct::DirectGraph`], and in-flight
/// [`crate::direct::DirectBatch`] / [`crate::device::Retired`] submissions so
/// `vkDestroyPipeline` never runs while a recorded graph or GPU submission may
/// still execute one of its pipelines.
pub(crate) struct PipelineOwner {
    device: Device,
    pipelines: Vec<vk::Pipeline>,
}

impl Drop for PipelineOwner {
    fn drop(&mut self) {
        if !self.device.inner.is_lost() {
            for pipeline in &self.pipelines {
                unsafe { self.device.inner.device.destroy_pipeline(*pipeline, None) };
            }
        }
    }
}

/// The pipelines of one specialization, one per launch in order.
pub struct DirectModule {
    pipelines: std::sync::Arc<PipelineOwner>,
    /// Each pipeline's executables' statistics, as the driver names them;
    /// empty where the device reports none (`DeviceInfo::pipeline_statistics`).
    /// Read once every pipeline is held ([`DirectModule::read_statistics`]).
    statistics: Vec<Vec<ProgramStatistic>>,
}

impl DirectModule {
    /// Compile pipelines from pre-validated SPIR-V modules paired with their
    /// emitter-recorded `reads_subgroups` metadata (zero post-emit SPIR-V
    /// rewriting or re-parsing). Pipeline statistics are captured and read
    /// only when opted into ([`PIPELINE_STATISTICS_ENV`]).
    pub fn compile_entries(
        device: &Device,
        entries: &[DirectSpirvEntry<'_>],
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        Self::compile_entries_with_flags(device, entries, device.inner.pipeline_options.compile_flags())
    }

    fn compile_entries_with_flags(
        device: &Device,
        entries: &[DirectSpirvEntry<'_>],
        flags: vk::PipelineCreateFlags,
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        let (mut module, data) = Self::created(
            device,
            entries,
            &[],
            flags,
            |vulkan, cache| {
                crate::instance::enumerate_bounded::<usize, u8>(
                    "vkGetPipelineCacheData",
                    |count, data| unsafe {
                        (vulkan.fp_v1_0().get_pipeline_cache_data)(
                            vulkan.handle(),
                            cache,
                            count,
                            data.cast(),
                        )
                    },
                )
                .map_err(|error| toolchain(format!("vkGetPipelineCacheData failed: {error}")))
            },
        )?
        .expect("a creation that may compile never reports that it would have to");
        if flags.contains(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR) {
            module.read_statistics()?;
        }
        Ok((module, data))
    }

    /// The pipelines of `entries`, each from its sealed SPIR-V with its
    /// constants (the workgroup size, ids 0..3, then the rest), as the
    /// driver compiled them, and their pipeline cache data, which
    /// [`DirectModule::load`] may create them from without compiling. A
    /// pipeline-creation failure is a toolchain failure. Pipeline statistics
    /// are captured and read only when opted into ([`PIPELINE_STATISTICS_ENV`]).
    pub fn compile(
        device: &Device,
        entries: &[(&[u32], &ProgramEntry)],
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        let wrapped = entries
            .iter()
            .map(|&(words, entry)| {
                Ok(DirectSpirvEntry {
                    words,
                    entry,
                    reads_subgroups: spirv_reads_subgroups(words)?,
                    subgroup_mode: SubgroupStageMode::DeviceDefault,
                })
            })
            .collect::<Result<Vec<_>, NativeCompilationError>>()?;
        Self::compile_entries(device, &wrapped)
    }

    /// Like [`Self::compile_entries`], but unconditionally captures pipeline executable
    /// statistics when the device supports `VK_KHR_pipeline_executable_properties`.
    /// Used by the register-file device probes (`probe::registers`).
    pub(crate) fn compile_with_statistics(
        device: &Device,
        entries: &[DirectSpirvEntry<'_>],
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        Self::compile_entries_with_flags(
            device,
            entries,
            PipelineOptions::select(device.inner.executables.is_some(), true).compile_flags(),
        )
    }

    /// Hydrate pipelines from pre-validated SPIR-V modules paired with their
    /// emitter-recorded `reads_subgroups` metadata without compiling.
    pub fn load_entries(
        device: &Device,
        entries: &[DirectSpirvEntry<'_>],
        pipelines: &[u8],
    ) -> Result<Option<Self>, NativeCompilationError> {
        let flags = device.inner.pipeline_options.load_flags();
        let Some((mut module, ())) = Self::created(
            device,
            entries,
            pipelines,
            flags,
            |_, _| Ok(()),
        )?
        else {
            return Ok(None);
        };
        if flags.contains(vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR) {
            module.read_statistics()?;
        }
        Ok(Some(module))
    }

    /// The pipelines of `entries` from `pipelines`, the data
    /// [`DirectModule::compile`] made of them on this device and driver,
    /// or `None` where the driver does not serve one of them from it
    /// without compiling (`FAIL_ON_PIPELINE_COMPILE_REQUIRED`): the
    /// pipeline cache is a hint the driver may decline, so a declined load
    /// is a miss, never a failure.
    pub(crate) fn load(
        device: &Device,
        entries: &[(&[u32], &ProgramEntry)],
        pipelines: &[u8],
    ) -> Result<Option<Self>, NativeCompilationError> {
        let wrapped = entries
            .iter()
            .map(|&(words, entry)| {
                Ok(DirectSpirvEntry {
                    words,
                    entry,
                    reads_subgroups: spirv_reads_subgroups(words)?,
                    subgroup_mode: SubgroupStageMode::DeviceDefault,
                })
            })
            .collect::<Result<Vec<_>, NativeCompilationError>>()?;
        Self::load_entries(device, &wrapped, pipelines)
    }

    /// The pipelines of `entries`, created in a cache that starts as
    /// `kept`, with `after` run against the cache before it is destroyed
    /// (only [`DirectModule::compile`] reads the serialized cache data back);
    /// `None` where `flags` forbid compiling and a pipeline would need it.
    fn created<T>(
        device: &Device,
        entries: &[DirectSpirvEntry<'_>],
        kept: &[u8],
        flags: vk::PipelineCreateFlags,
        after: impl FnOnce(&ash::Device, vk::PipelineCache) -> Result<T, NativeCompilationError>,
    ) -> Result<Option<(Self, T)>, NativeCompilationError> {
        let mut module = Self {
            pipelines: std::sync::Arc::new(PipelineOwner {
                device: device.clone(),
                pipelines: Vec::with_capacity(entries.len()),
            }),
            statistics: Vec::new(),
        };
        let vulkan = &device.inner.device;
        let cache = unsafe {
            vulkan.create_pipeline_cache(
                &vk::PipelineCacheCreateInfo::default().initial_data(kept),
                None,
            )
        }
        .map_err(|error| toolchain(format!("vkCreatePipelineCache failed: {error}")))?;
        let created = module
            .create(cache, entries, flags)
            .and_then(|served| served.then(|| after(vulkan, cache)).transpose());
        unsafe { vulkan.destroy_pipeline_cache(cache, None) };
        Ok(created?.map(|value| (module, value)))
    }

    /// Create every pipeline of `entries` in a single batched
    /// `vkCreateComputePipelines` call so drivers (e.g. RADV/Mesa) can fan
    /// out compilation across their internal worker pool with one pipeline
    /// cache lock acquisition; returns `false`, with any created non-null
    /// pipelines held for the module to destroy, when `flags` forbid
    /// compiling and any pipeline would need it.
    fn create(
        &mut self,
        cache: vk::PipelineCache,
        entries: &[DirectSpirvEntry<'_>],
        flags: vk::PipelineCreateFlags,
    ) -> Result<bool, NativeCompilationError> {
        if entries.is_empty() {
            return Ok(true);
        }
        struct ShaderModules<'a> {
            device: &'a ash::Device,
            modules: Vec<vk::ShaderModule>,
        }
        impl Drop for ShaderModules<'_> {
            fn drop(&mut self) {
                for module in self.modules.drain(..) {
                    unsafe { self.device.destroy_shader_module(module, None) };
                }
            }
        }
        struct PreparedPipeline {
            shader: vk::ShaderModule,
            stage_flags: vk::PipelineShaderStageCreateFlags,
            required_subgroup_size: Option<u32>,
            map_entries: Vec<vk::SpecializationMapEntry>,
            data: Vec<u8>,
        }
        let inner = &self.pipelines.device.inner;
        let vulkan = &inner.device;
        let info = self.pipelines.device.info();
        let subgroup_caps = info.subgroups();
        let create_flags = flags;
        let mut shaders = ShaderModules {
            device: vulkan,
            modules: Vec::with_capacity(entries.len()),
        };
        let mut prepared = Vec::with_capacity(entries.len());
        for spirv_entry in entries {
            let DirectSpirvEntry { words, entry, .. } = spirv_entry;
            let (threads, stage_flags, required_subgroup_size) =
                resolve_entry_pipeline_subgroup_spec(spirv_entry, subgroup_caps)?;
            let shader = unsafe {
                vulkan.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)
            }
            .map_err(|error| {
                toolchain(format!(
                    "vkCreateShaderModule of `{}` failed: {error}",
                    entry.symbol
                ))
            })?;
            shaders.modules.push(shader);
            let values = threads.iter().chain(&entry.constants).collect::<Vec<_>>();
            let map_entries = (0..values.len() as u32)
                .map(|id| vk::SpecializationMapEntry {
                    constant_id: id,
                    offset: id * 4,
                    size: 4,
                })
                .collect::<Vec<_>>();
            let data = values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect::<Vec<u8>>();
            prepared.push(PreparedPipeline {
                shader,
                stage_flags,
                required_subgroup_size,
                map_entries,
                data,
            });
        }
        let specializations = prepared
            .iter()
            .map(|item| {
                vk::SpecializationInfo::default()
                    .map_entries(&item.map_entries)
                    .data(&item.data)
            })
            .collect::<Vec<_>>();
        let mut subgroups = prepared
            .iter()
            .map(|item| {
                item.required_subgroup_size.map(|size| {
                    vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                        .required_subgroup_size(size)
                })
            })
            .collect::<Vec<_>>();
        let infos = prepared
            .iter()
            .zip(specializations.iter())
            .zip(subgroups.iter_mut())
            .map(|((item, specialization), subgroup)| {
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .flags(item.stage_flags)
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(item.shader)
                    .name(c"main")
                    .specialization_info(specialization);
                let stage = if let Some(request) = subgroup {
                    stage.push_next(request)
                } else {
                    stage
                };
                vk::ComputePipelineCreateInfo::default()
                    .flags(create_flags)
                    .stage(stage)
                    .layout(inner.layout)
            })
            .collect::<Vec<_>>();
        let created = {
            let _creating = crate::device::creating_pipelines();
            unsafe { vulkan.create_compute_pipelines(cache, &infos, None) }
        };
        drop(shaders);
        let owner = std::sync::Arc::get_mut(&mut self.pipelines)
            .expect("DirectModule pipelines are unshared during creation");
        // `PIPELINE_COMPILE_REQUIRED` is a success code: any pipeline
        // returned with it is null, and nothing was compiled. Any non-null
        // pipelines returned alongside a partial failure are kept in `owner`
        // so `Drop` destroys them cleanly.
        match created {
            Ok(pipelines) => {
                let all_valid = pipelines.iter().all(|&pipeline| pipeline != vk::Pipeline::null());
                owner
                    .pipelines
                    .extend(pipelines.into_iter().filter(|&pipeline| pipeline != vk::Pipeline::null()));
                Ok(all_valid)
            }
            Err((pipelines, vk::Result::PIPELINE_COMPILE_REQUIRED)) => {
                owner
                    .pipelines
                    .extend(pipelines.into_iter().filter(|&pipeline| pipeline != vk::Pipeline::null()));
                Ok(false)
            }
            Err((pipelines, error)) => {
                owner
                    .pipelines
                    .extend(pipelines.into_iter().filter(|&pipeline| pipeline != vk::Pipeline::null()));
                let symbols = entries
                    .iter()
                    .map(|item| item.entry.symbol.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                Err(toolchain(format!(
                    "vkCreateComputePipelines of [{symbols}] failed: {error}"
                )))
            }
        }
    }

    pub(crate) fn pipeline_handle(&self, launch: usize) -> vk::Pipeline {
        self.pipelines.pipelines[launch]
    }

    pub(crate) fn owner(&self) -> std::sync::Arc<PipelineOwner> {
        std::sync::Arc::clone(&self.pipelines)
    }

    /// The statistics of launch `launch`'s pipeline, as the driver reports
    /// them; empty when statistics capture was not enabled
    /// ([`PIPELINE_STATISTICS_ENV`]).
    pub fn statistics(&self, launch: usize) -> &[ProgramStatistic] {
        self.statistics.get(launch).map_or(&[], Vec::as_slice)
    }

    /// Read every pipeline's statistics. The module holds its pipelines
    /// first, so a failure to read them destroys them with it.
    fn read_statistics(&mut self) -> Result<(), NativeCompilationError> {
        self.statistics = self
            .pipelines
            .pipelines
            .iter()
            .map(|pipeline| self.statistics_of(*pipeline))
            .collect::<Result<_, _>>()?;
        Ok(())
    }

    /// Every statistic of every executable of `pipeline`, named and
    /// described as the driver reports it (an executable's name prefixes
    /// the statistic's where the pipeline has more than one); none where
    /// the device reports no statistics.
    ///
    /// The NVIDIA proprietary driver (595, RTX 3090) reports "Register
    /// Count", "Binary Size", "Stack Size", "Local Memory Size" and "Shared
    /// Memory Size". Two of them are not values: "Local Memory Size" reads
    /// 2^36 for every pipeline (a sentinel) and "Stack Size" reads 0 for
    /// every pipeline. Its spill signal is "Register Count" at the 255
    /// ceiling: the projection GEMM's 64x64 sub-tiles reach it, with binaries
    /// 2-3x larger, and run 6-7x slower than the best tile.
    fn statistics_of(
        &self,
        pipeline: vk::Pipeline,
    ) -> Result<Vec<ProgramStatistic>, NativeCompilationError> {
        let Some(executables) = &self.pipelines.device.inner.executables else {
            return Ok(Vec::new());
        };
        let failed = |error| toolchain(format!("pipeline executable statistics: {error}"));
        let text = |raw: Result<&std::ffi::CStr, _>| {
            raw.expect("the driver null-terminates a pipeline executable's text")
                .to_string_lossy()
                .into_owned()
        };
        let pipeline_info = vk::PipelineInfoKHR::default().pipeline(pipeline);
        let properties = crate::instance::enumerate_bounded::<
            u32,
            vk::PipelineExecutablePropertiesKHR<'static>,
        >(
            "vkGetPipelineExecutablePropertiesKHR",
            |count, data| unsafe {
                (executables.fp().get_pipeline_executable_properties_khr)(
                    executables.device(),
                    &pipeline_info,
                    count,
                    data,
                )
            },
        )
        .map_err(failed)?;
        let several = properties.len() > 1;
        let mut statistics = Vec::new();
        for (index, executable) in properties.iter().enumerate() {
            let prefix = if several {
                format!("{}: ", text(executable.name_as_c_str()))
            } else {
                String::new()
            };
            let index = u32::try_from(index).expect("a pipeline's executables are counted in u32");
            let info = vk::PipelineExecutableInfoKHR::default()
                .pipeline(pipeline)
                .executable_index(index);
            let executable_stats = crate::instance::enumerate_bounded::<
                u32,
                vk::PipelineExecutableStatisticKHR<'static>,
            >(
                "vkGetPipelineExecutableStatisticsKHR",
                |count, data| unsafe {
                    (executables.fp().get_pipeline_executable_statistics_khr)(
                        executables.device(),
                        &info,
                        count,
                        data,
                    )
                },
            )
            .map_err(failed)?;
            for statistic in executable_stats {
                // SAFETY: `format` names the union's member the driver wrote.
                let value = unsafe {
                    match statistic.format {
                        vk::PipelineExecutableStatisticFormatKHR::BOOL32 => {
                            StatisticValue::Bool(statistic.value.b32 == vk::TRUE)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::INT64 => {
                            StatisticValue::Int(statistic.value.i64)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::UINT64 => {
                            StatisticValue::Uint(statistic.value.u64)
                        }
                        vk::PipelineExecutableStatisticFormatKHR::FLOAT64 => {
                            StatisticValue::Float(statistic.value.f64)
                        }
                        other => panic!(
                            "the driver reported pipeline statistic format {other:?}, which the extension does not define"
                        ),
                    }
                };
                statistics.push(ProgramStatistic {
                    name: format!("{prefix}{}", text(statistic.name_as_c_str())),
                    description: text(statistic.description_as_c_str()),
                    value,
                });
            }
        }
        Ok(statistics)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry_with_group(x: u32) -> ProgramEntry {
        ProgramEntry {
            symbol: "test_kernel".to_owned(),
            group_size: Some([x, 1, 1]),
            constants: Vec::new(),
        }
    }

    fn launch_size(
        entry: &ProgramEntry,
        reads_subgroups: bool,
        fixed: Option<u32>,
    ) -> Result<[u32; 3], NativeCompilationError> {
        let caps = VulkanSubgroupCapabilities {
            min_subgroup_size: fixed.unwrap_or(32),
            max_subgroup_size: fixed.unwrap_or(64),
            compute_full_subgroups: true,
            ..Default::default()
        };
        let shader = DirectSpirvEntry {
            words: &[],
            entry,
            reads_subgroups,
            subgroup_mode: SubgroupStageMode::DeviceDefault,
        };
        resolve_entry_pipeline_subgroup_spec(&shader, &caps).map(|(threads, _, _)| threads)
    }

    #[test]
    fn launch_size_requires_an_actual_width_for_subgroup_readers() {
        let e32 = entry_with_group(32);
        let e64 = entry_with_group(64);
        let e16 = entry_with_group(16);

        // RDNA3 / fixed-32 device (`required_subgroup_size = Some(32)`): admits block_x = 32.
        assert_eq!(launch_size(&e32, true, Some(32)).unwrap(), [32, 1, 1]);
        assert_eq!(launch_size(&e64, true, Some(32)).unwrap(), [64, 1, 1]);
        assert!(launch_size(&e16, true, Some(32)).is_err());

        // Even X=64 cannot establish a width on an unpinnable 32..64 device.
        assert!(launch_size(&e32, true, Some(64)).is_err());
        assert_eq!(launch_size(&e64, true, Some(64)).unwrap(), [64, 1, 1]);
        assert!(launch_size(&e32, true, None).is_err());
        assert!(launch_size(&e64, true, None).is_err());

        // Kernels that do not read subgroups accept any workgroup X extent.
        assert_eq!(launch_size(&e16, false, Some(32)).unwrap(), [16, 1, 1]);
        assert_eq!(launch_size(&e32, false, None).unwrap(), [32, 1, 1]);
    }

    fn minimal_spirv(body: &[u32]) -> Vec<u32> {
        let mut words = vec![0x0723_0203, 0x0001_0600, 0, 16, 0];
        words.extend_from_slice(body);
        words
    }

    #[test]
    fn spirv_reads_subgroups_detects_actual_usage_not_workgroup_divisibility() {
        // 1. Plain shader (only Capability Shader = 1) does NOT read subgroups, even if
        //    workgroup X is divisible by 32.
        let plain = minimal_spirv(&[(2 << 16) | 17, 1]);
        assert!(!spirv_reads_subgroups(&plain).unwrap());

        // 2. Shader with Capability GroupNonUniformShuffle (65) DOES read subgroups,
        //    so a non-multiple workgroup X (16 vs subgroup 32) is rejected by `launch_size`!
        let shuffle_cap = minimal_spirv(&[(2 << 16) | 17, 1, (2 << 16) | 17, 65]);
        let reads = spirv_reads_subgroups(&shuffle_cap).unwrap();
        assert!(reads);
        assert!(
            launch_size(&entry_with_group(16), reads, Some(32)).is_err(),
            "subgroup-reading shader with X=16 must not be hidden by divisibility inference"
        );

        // 3. BuiltIn SubgroupLocalInvocationId (41) decoration is detected.
        let builtin_sg = minimal_spirv(&[(4 << 16) | 71, 5, 11, 41]);
        assert!(spirv_reads_subgroups(&builtin_sg).unwrap());

        // 4. OpControlBarrier with Scope::Subgroup (3) is detected, whereas
        //    Scope::Workgroup (2) is not.
        let barrier_wg = minimal_spirv(&[
            (4 << 16) | 21, 1, 32, 0, // OpTypeInt %1 32 0
            (4 << 16) | 43, 1, 2, 2,  // OpConstant %1 %2 = 2 (Workgroup)
            (4 << 16) | 224, 2, 2, 2, // OpControlBarrier %2 %2 %2
        ]);
        assert!(!spirv_reads_subgroups(&barrier_wg).unwrap());

        let barrier_sg = minimal_spirv(&[
            (4 << 16) | 21, 1, 32, 0, // OpTypeInt %1 32 0
            (4 << 16) | 43, 1, 2, 3,  // OpConstant %1 %2 = 3 (Subgroup)
            (4 << 16) | 224, 2, 2, 2, // OpControlBarrier %2 %2 %2
        ]);
        assert!(spirv_reads_subgroups(&barrier_sg).unwrap());

        // 5. Malformed SPIR-V fails closed.
        assert!(spirv_reads_subgroups(&[0xDEAD_BEEF, 0, 0, 0, 0]).is_err());
        assert!(spirv_reads_subgroups(&[0x0723_0203, 0, 0, 0, 0, (4 << 16) | 17]).is_err());
    }

    #[test]
    fn spirv_reads_subgroups_detects_cooperative_matrix_khr() {
        let minimal_spirv = |body: &[u32]| -> Vec<u32> {
            let mut words = vec![0x0723_0203, 0x0001_0500, 0, 64, 0];
            words.extend_from_slice(body);
            words
        };

        // OpCapability CooperativeMatrixKHR (6022) implies subgroup-scoped execution.
        let cap_coopmat = minimal_spirv(&[(2 << 16) | 17, 6022]);
        assert!(
            spirv_reads_subgroups(&cap_coopmat).unwrap(),
            "OpCapability CooperativeMatrixKHR (6022) must set spirv_reads_subgroups"
        );

        // OpTypeCooperativeMatrixKHR (4456) implies subgroup-scoped execution.
        let ty_coopmat = minimal_spirv(&[(7 << 16) | 4456, 10, 1, 2, 3, 4, 5]);
        assert!(
            spirv_reads_subgroups(&ty_coopmat).unwrap(),
            "OpTypeCooperativeMatrixKHR (4456) must set spirv_reads_subgroups"
        );
    }

    #[test]
    fn subgroup_independent_stage_needs_no_size_control() {
        let caps = VulkanSubgroupCapabilities {
            min_subgroup_size: 16,
            max_subgroup_size: 64,
            ..Default::default()
        };
        let resolve = |reads| resolve_stage_subgroup_config(
            "varying", [13, 1, 1], reads, SubgroupStageMode::DeviceDefault, &caps, false,
        );
        assert_eq!(resolve(false).unwrap(), (vk::PipelineShaderStageCreateFlags::empty(), None));
        assert!(resolve(true).is_err());
    }

    #[test]
    fn resolve_stage_subgroup_config_supports_non_32_pinned_and_enforces_vuid() {
        let xe_caps = VulkanSubgroupCapabilities {
            default_subgroup_size: 16,
            min_subgroup_size: 8,
            max_subgroup_size: 32,
            max_compute_workgroup_subgroups: 32,
            subgroup_size_control: true,
            required_subgroup_size_in_compute: true,
            compute_full_subgroups: true,
            basic: true,
            vote: true,
            ballot: true,
            shuffle: true,
            arithmetic: true,
            quad: true,
            ..Default::default()
        };

        // A fixed width request goes through the feature and workgroup checks.
        let default = |caps: &VulkanSubgroupCapabilities, threads| {
            resolve_stage_subgroup_config(
                "default_kernel", threads, true, SubgroupStageMode::Pinned { size: 32, require_full_subgroups: true }, caps, false,
            )
        };
        let no_full = VulkanSubgroupCapabilities { compute_full_subgroups: false, ..xe_caps };
        let no_pin = VulkanSubgroupCapabilities {
            required_subgroup_size_in_compute: false,
            ..xe_caps
        };
        assert!(default(&xe_caps, [16, 4, 1]).is_err());
        assert!(default(&xe_caps, [32, 33, 1]).is_err());
        assert!(default(&no_full, [32, 1, 1]).is_err());
        assert!(default(&no_pin, [32, 1, 1]).is_err());
        assert_eq!(default(&xe_caps, [32, 1, 1]).unwrap().1, Some(32));
        let fixed = VulkanSubgroupCapabilities {
            min_subgroup_size: 32,
            max_subgroup_size: 32,
            subgroup_size_control: false,
            ..xe_caps
        };
        let (flags, size) = resolve_stage_subgroup_config(
            "fixed_kernel", [32, 1, 1], true, SubgroupStageMode::DeviceDefault, &fixed, false,
        ).unwrap();
        assert_eq!(flags, vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS);
        assert_eq!(size, None);

        // Legacy default is 16 even though 32 is preferred. SPIR-V 1.6
        // gives no such default on a variable device.
        let resolve = |mode, x, modern| resolve_stage_subgroup_config(
            "versioned", [x, 1, 1], true, mode, &xe_caps, modern,
        );
        assert_eq!(resolve(SubgroupStageMode::DeviceDefault, 16, false).unwrap().1, None);
        assert!(resolve(SubgroupStageMode::DeviceDefault, 32, true).is_err());
        let varying = |full| SubgroupStageMode::Varying { require_full_subgroups: full };
        assert_eq!(resolve(varying(false), 13, true).unwrap(), (vk::PipelineShaderStageCreateFlags::empty(), None));
        assert!(resolve(varying(true), 16, true).is_err());
        assert_eq!(resolve(varying(true), 32, true).unwrap(), (vk::PipelineShaderStageCreateFlags::empty(), None));
        let pin = SubgroupStageMode::Pinned { size: 16, require_full_subgroups: true };
        assert_eq!(resolve_stage_subgroup_config("aligned", [16, 1, 1], true, pin, &no_full, true).unwrap(),
                   (vk::PipelineShaderStageCreateFlags::empty(), Some(16)));
        assert!(resolve_stage_subgroup_config("partial", [8, 2, 1], true, pin, &no_full, true).is_err());

        // Pinning subgroup size 16 with local_x=16, local_y=4 (64 threads = 4 subgroups <= 32).
        let (flags, req) = resolve_stage_subgroup_config(
            "xe_kernel",
            [16, 4, 1],
            true,
            SubgroupStageMode::Pinned {
                size: 16,
                require_full_subgroups: true,
            },
            &xe_caps,
            false,
        )
        .unwrap();
        assert_eq!(
            flags,
            vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
        );
        assert_eq!(req, Some(16));

        // R1.1 VUID counterexample: local_x=16, local_y=8 (W=128) with pinned size 32 fails!
        assert!(resolve_stage_subgroup_config(
            "bad_x_dim",
            [16, 8, 1],
            true,
            SubgroupStageMode::Pinned {
                size: 32,
                require_full_subgroups: true,
            },
            &xe_caps,
            false,
        )
        .is_err());

        // Exceeding max_compute_workgroup_subgroups (512 / 8 = 64 > 32) fails!
        assert!(resolve_stage_subgroup_config(
            "too_many_subgroups",
            [512, 1, 1],
            true,
            SubgroupStageMode::Pinned {
                size: 8,
                require_full_subgroups: true,
            },
            &xe_caps,
            false,
        )
        .is_err());

        // Varying sets ALLOW_VARYING_SUBGROUP_SIZE without pinning.
        let (var_flags, var_req) = resolve_stage_subgroup_config(
            "varying_kernel",
            [64, 1, 1],
            true,
            SubgroupStageMode::Varying { require_full_subgroups: true },
            &xe_caps,
            false,
        )
        .unwrap();
        assert_eq!(
            var_flags,
            vk::PipelineShaderStageCreateFlags::ALLOW_VARYING_SUBGROUP_SIZE
                | vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
        );
        assert_eq!(var_req, None);
        assert!(resolve_stage_subgroup_config(
            "unavailable_full_subgroups", [64, 1, 1], true, SubgroupStageMode::Varying { require_full_subgroups: true }, &no_full, false,
        ).is_err());
    }

    /// Regression for Issue #355: `CAPTURE_STATISTICS_KHR` must be opt-in
    /// (`MAGNITUDE_PIPELINE_STATISTICS`) so normal model loads and assessments
    /// never trigger the AMDVLK/LLPC `0xC0000005` crash inside
    /// `vkCreateComputePipelines`, while explicit capture (probes / opt-in)
    /// sets the flag when the device supports executable properties.
    #[test]
    fn pipeline_statistics_capture_is_opt_in() {
        assert_eq!(
            PipelineOptions::select(true, false).compile_flags(),
            vk::PipelineCreateFlags::DISPATCH_BASE,
            "default pipeline creation must not set CAPTURE_STATISTICS_KHR"
        );
        assert_eq!(
            PipelineOptions::select(false, true).compile_flags(),
            vk::PipelineCreateFlags::DISPATCH_BASE,
            "devices without executable properties must not set CAPTURE_STATISTICS_KHR"
        );
        assert_eq!(
            PipelineOptions::select(true, true).compile_flags(),
            vk::PipelineCreateFlags::DISPATCH_BASE | vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR,
            "explicit opt-in on capable devices must set CAPTURE_STATISTICS_KHR"
        );
        assert_eq!(
            PipelineOptions::select(false, false).compile_flags(),
            vk::PipelineCreateFlags::DISPATCH_BASE
        );
    }

    #[test]
    fn direct_module_creation_spec_propagates_non_preferred_32_64_subgroup_winner() {
        let rdna3_caps = VulkanSubgroupCapabilities {
            default_subgroup_size: 32,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            max_compute_workgroup_subgroups: 32,
            subgroup_size_control: true,
            compute_full_subgroups: true,
            required_subgroup_size_in_compute: true,
            basic: true,
            vote: true,
            ballot: true,
            shuffle: true,
            arithmetic: true,
            quad: true,
            ..Default::default()
        };
        let entry_64 = ProgramEntry {
            symbol: "rdna3_wave64_winner".to_string(),
            group_size: Some([128, 1, 1]),
            constants: Vec::new(),
        };
        let mut legacy = minimal_spirv(&[]);
        legacy[1] = 0x0001_0500;
        let direct_64 = DirectSpirvEntry {
            words: &legacy,
            entry: &entry_64,
            reads_subgroups: true,
            subgroup_mode: SubgroupStageMode::Pinned { size: 64, require_full_subgroups: true },
        };
        // Device default is 32, but selected winner is 64: DirectModule creation spec MUST pin 64!
        let (threads_64, flags_64, req_64) =
            resolve_entry_pipeline_subgroup_spec(&direct_64, &rdna3_caps)
                .expect("RDNA3 Wave64 non-preferred winner must resolve cleanly");
        assert_eq!(threads_64, [128, 1, 1]);
        assert_eq!(
            flags_64,
            vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
        );
        assert_eq!(req_64, Some(64));

        // A Wave64 pin is still required in 1.6, but full participation
        // follows from aligned X, even without the legacy feature bit.
        let modern = minimal_spirv(&[]);
        let modern_caps = VulkanSubgroupCapabilities { compute_full_subgroups: false, ..rdna3_caps };
        let implicit = DirectSpirvEntry { words: &modern, ..direct_64 };
        assert_eq!(
            resolve_entry_pipeline_subgroup_spec(&implicit, &modern_caps).unwrap(),
            ([128, 1, 1], vk::PipelineShaderStageCreateFlags::empty(), Some(64)),
        );
        let short_x = entry_with_group(32);
        assert!(resolve_entry_pipeline_subgroup_spec(
            &DirectSpirvEntry { entry: &short_x, ..implicit }, &modern_caps,
        ).is_err());
        let varying = DirectSpirvEntry {
            entry: &short_x,
            subgroup_mode: SubgroupStageMode::Varying { require_full_subgroups: true },
            ..direct_64
        };
        assert!(resolve_entry_pipeline_subgroup_spec(&varying, &rdna3_caps).is_err());

        // Converse: device default is 64, selected winner is 32: MUST pin 32!
        let rdna3_wave64_default = VulkanSubgroupCapabilities {
            default_subgroup_size: 64,
            ..rdna3_caps
        };
        let entry_32 = ProgramEntry {
            symbol: "rdna3_wave32_winner".to_string(),
            group_size: Some([64, 1, 1]),
            constants: Vec::new(),
        };
        let direct_32 = DirectSpirvEntry {
            words: &legacy,
            entry: &entry_32,
            reads_subgroups: true,
            subgroup_mode: SubgroupStageMode::Pinned { size: 32, require_full_subgroups: true },
        };
        let (threads_32, flags_32, req_32) =
            resolve_entry_pipeline_subgroup_spec(&direct_32, &rdna3_wave64_default)
                .expect("RDNA3 Wave32 non-preferred winner must resolve cleanly");
        assert_eq!(threads_32, [64, 1, 1]);
        assert_eq!(
            flags_32,
            vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
        );
        assert_eq!(req_32, Some(32));
    }
}
