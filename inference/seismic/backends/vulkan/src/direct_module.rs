//! Direct compute pipeline creation from validated SPIR-V modules: one compute
//! pipeline per entry with its workgroup size and group-memory views as
//! specialization constants, full subgroups where the emitter recorded
//! `reads_subgroups`, a required subgroup size of 32 where the device takes
//! one, and a pipeline cache of its own, whose data is the program's artifact
//! ([`DirectModule::compile`]).
//!
//! Zero post-emit SPIR-V binary rewriting or re-parsing: `OpFmaKHR` and
//! `reads_subgroups` metadata are emitted directly by `seismic-codegen`'s
//! `SpirvEmitter` on the first pass.

use crate::device::Device;
use crate::device_info::SUBGROUP_WIDTH;
use ash::vk;
use seismic_native_target::{NativeCompilationError, ProgramEntry, ProgramStatistic, StatisticValue};

/// The lanes of the widest hardware subgroup a device runs a kernel with
/// (GCN's fixed 64).
pub(crate) const WIDEST_SUBGROUP: u32 = 64;

/// What every pipeline on `device` is created with besides what its
/// operation adds: statistics capture, where the device reports statistics.
/// A driver may key a pipeline's cache data by it, so a load creates its
/// pipelines with it as their compile did, and it is part of the formation
/// identity, so no load meets data created without it.
pub(crate) fn created_with(device: &Device) -> vk::PipelineCreateFlags {
    if device.inner.executables.is_some() {
        vk::PipelineCreateFlags::CAPTURE_STATISTICS_KHR
    } else {
        vk::PipelineCreateFlags::empty()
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
}

/// The workgroup size of `entry`, whose module reads its subgroups where
/// `reads_subgroups`. A pipeline that reads its subgroups requires them
/// full, so none is ever partial: its X extent is a whole number of
/// hardware subgroups on every device, the widest included, so it forms
/// alike everywhere. One that does not cannot tell how its invocations are
/// grouped, and takes any X extent.
pub(crate) fn launch_size(
    entry: &ProgramEntry,
    reads_subgroups: bool,
) -> Result<[u32; 3], NativeCompilationError> {
    let threads = entry.group_size.ok_or_else(|| {
        NativeCompilationError::MalformedToolchainOutput(format!(
            "`{}` carries no workgroup size",
            entry.symbol
        ))
    })?;
    if reads_subgroups && threads[0] % WIDEST_SUBGROUP != 0 {
        return Err(toolchain(format!(
            "ERROR: `{}` violates the Vulkan kernel contract: it reads its subgroups, and its workgroup X extent {} is not a multiple of {WIDEST_SUBGROUP}, the widest hardware subgroup",
            entry.symbol, threads[0]
        )));
    }
    Ok(threads)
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
    /// rewriting or re-parsing).
    pub fn compile_entries(
        device: &Device,
        entries: &[DirectSpirvEntry<'_>],
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        let (mut module, data) = Self::created(
            device,
            entries,
            &[],
            vk::PipelineCreateFlags::empty(),
            |vulkan, cache| {
                unsafe { vulkan.get_pipeline_cache_data(cache) }
                    .map_err(|error| toolchain(format!("vkGetPipelineCacheData failed: {error}")))
            },
        )?
        .expect("a creation that may compile never reports that it would have to");
        module.read_statistics()?;
        Ok((module, data))
    }

    /// The pipelines of `entries`, each from its sealed SPIR-V with its
    /// constants (the workgroup size, ids 0..3, then the rest), as the
    /// driver compiled them, and their pipeline cache data, which
    /// [`DirectModule::load`] may create them from without compiling. A
    /// pipeline-creation failure is a toolchain failure. Every pipeline's
    /// statistics are read from the driver, here and on a load alike, so
    /// the artifact carries none.
    pub fn compile(
        device: &Device,
        entries: &[(&[u32], &ProgramEntry)],
    ) -> Result<(Self, Vec<u8>), NativeCompilationError> {
        let wrapped = entries
            .iter()
            .map(|&(words, entry)| DirectSpirvEntry {
                words,
                entry,
                reads_subgroups: entry
                    .group_size
                    .is_some_and(|threads| threads[0] % WIDEST_SUBGROUP == 0),
            })
            .collect::<Vec<_>>();
        Self::compile_entries(device, &wrapped)
    }

    /// Hydrate pipelines from pre-validated SPIR-V modules paired with their
    /// emitter-recorded `reads_subgroups` metadata without compiling.
    pub fn load_entries(
        device: &Device,
        entries: &[DirectSpirvEntry<'_>],
        pipelines: &[u8],
    ) -> Result<Option<Self>, NativeCompilationError> {
        let Some((mut module, ())) = Self::created(
            device,
            entries,
            pipelines,
            vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED,
            |_, _| Ok(()),
        )?
        else {
            return Ok(None);
        };
        module.read_statistics()?;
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
            .map(|&(words, entry)| DirectSpirvEntry {
                words,
                entry,
                reads_subgroups: entry
                    .group_size
                    .is_some_and(|threads| threads[0] % WIDEST_SUBGROUP == 0),
            })
            .collect::<Vec<_>>();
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
            full: bool,
            map_entries: Vec<vk::SpecializationMapEntry>,
            data: Vec<u8>,
        }
        let inner = &self.pipelines.device.inner;
        let vulkan = &inner.device;
        let requires_subgroup_size = self.pipelines.device.info().requires_subgroup_size();
        let create_flags = flags | created_with(&self.pipelines.device);
        let mut shaders = ShaderModules {
            device: vulkan,
            modules: Vec::with_capacity(entries.len()),
        };
        let mut prepared = Vec::with_capacity(entries.len());
        for DirectSpirvEntry {
            words,
            entry,
            reads_subgroups,
        } in entries
        {
            let full = *reads_subgroups;
            let threads = launch_size(entry, full)?;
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
                full,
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
        let mut subgroups = (0..prepared.len())
            .map(|_| {
                vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                    .required_subgroup_size(SUBGROUP_WIDTH)
            })
            .collect::<Vec<_>>();
        let infos = prepared
            .iter()
            .zip(specializations.iter())
            .zip(subgroups.iter_mut())
            .map(|((item, specialization), subgroup)| {
                let stage = vk::PipelineShaderStageCreateInfo::default()
                    .flags(if item.full {
                        vk::PipelineShaderStageCreateFlags::REQUIRE_FULL_SUBGROUPS
                    } else {
                        vk::PipelineShaderStageCreateFlags::empty()
                    })
                    .stage(vk::ShaderStageFlags::COMPUTE)
                    .module(item.shader)
                    .name(c"main")
                    .specialization_info(specialization);
                let stage = if requires_subgroup_size {
                    stage.push_next(subgroup)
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
    /// them.
    pub fn statistics(&self, launch: usize) -> &[ProgramStatistic] {
        &self.statistics[launch]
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
        let properties = unsafe {
            executables.get_pipeline_executable_properties(
                &vk::PipelineInfoKHR::default().pipeline(pipeline),
            )
        }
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
            for statistic in unsafe { executables.get_pipeline_executable_statistics(&info) }
                .map_err(failed)?
            {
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
