//! Vulkan's program toolchain.
//!
//! Each artifact contains SPIR-V for its entries and the driver's pipeline
//! cache data. Compilation and loading use the same creation flags chosen
//! when the logical device opened. If statistics are enabled, the driver
//! supplies them for the actual pipelines created on either path.

use crate::device::Device;
use crate::direct_module::{DirectSpirvEntry, SubgroupStageMode};
use crate::formation::{self, DirectModule};
use seismic_native_target::{
    Artifact, Declined, NativeCompilationError, ProgramEntry, ProgramSource, ProgramStatistic,
    Toolchain, ToolchainIdentity,
};

/// This build's formation code ([`build.rs`](../build.rs)). Part of every
/// stored artifact's key, independent of tuning.
pub const FORMATION_BUILD: &str = env!("SEISMIC_FORMATION_BUILD");

pub struct VulkanToolchain {
    device: Device,
    identity: ToolchainIdentity,
}

impl VulkanToolchain {
    pub fn new(device: Device) -> Self {
        let identity = ToolchainIdentity {
            namespace: "vulkan",
            material: formation::identity(&device),
            stored: format!("build {FORMATION_BUILD}"),
        };
        Self { device, identity }
    }
}

/// The complete stage choice used to create this entry's pipeline.
#[derive(Debug, PartialEq, Eq)]
struct StoredModule {
    symbol: String,
    words: Vec<u32>,
    subgroup_mode: SubgroupStageMode,
}

pub struct SpirvPipelines {
    modules: Vec<StoredModule>,
    pipelines: Vec<u8>,
}

impl SpirvPipelines {
    /// Snapshot the same entries passed to DirectModule::compile_entries.
    pub fn new(entries: &[DirectSpirvEntry<'_>], pipelines: Vec<u8>) -> Self {
        let modules = entries
            .iter()
            .map(|entry| StoredModule {
                symbol: entry.entry.symbol.clone(),
                words: entry.words.to_vec(),
                subgroup_mode: entry.subgroup_mode,
            })
            .collect();
        Self { modules, pipelines }
    }

    /// The driver's serialized `VkPipelineCache` data held by this artifact.
    pub fn pipelines(&self) -> &[u8] {
        &self.pipelines
    }

    /// Its bytes, as [`Artifact::decode`] reads them: the pipeline cache
    /// data, length-prefixed, then the modules with stage choices ([`pack`]).
    pub fn encode(&self) -> Vec<u8> {
        let length = u32::try_from(self.pipelines.len()).expect("pipeline cache data fits u32");
        let mut bytes = length.to_le_bytes().to_vec();
        bytes.extend_from_slice(&self.pipelines);
        bytes.extend(pack(&self.modules));
        bytes
    }

    /// Hydrate `entries` from this artifact's SPIR-V modules and pipeline cache
    /// data on `device` without compiling (`FAIL_ON_PIPELINE_COMPILE_REQUIRED`).
    /// Declines as a cache miss if any entry is absent or the driver rejects
    /// the stored pipeline cache header/UUID.
    pub fn load(
        &self,
        device: &Device,
        entries: &[ProgramEntry],
    ) -> Result<DirectModule, Declined> {
        let held = entries
            .iter()
            .map(|entry| {
                let module = self
                    .modules
                    .iter()
                    .find(|module| module.symbol == entry.symbol)
                    .ok_or_else(|| {
                        Declined(format!("the Vulkan artifact holds no `{}`", entry.symbol))
                    })?;
                let words = module.words.as_slice();
                let reads_subgroups =
                    crate::direct_module::spirv_reads_subgroups(words).map_err(|e| {
                        Declined(format!(
                            "failed to inspect stored SPIR-V for `{}`: {e}",
                            entry.symbol
                        ))
                    })?;
                Ok(DirectSpirvEntry {
                    words,
                    entry,
                    reads_subgroups,
                    subgroup_mode: module.subgroup_mode,
                })
            })
            .collect::<Result<Vec<_>, Declined>>()?;
        DirectModule::load_entries(device, &held, &self.pipelines)?.ok_or_else(|| {
            Declined(
                "the driver does not create a pipeline from the stored cache data without compiling"
                    .into(),
            )
        })
    }
}

impl Artifact for SpirvPipelines {
    const ENCODING: u32 = 4;

    fn decode(bytes: &[u8], _: Option<seismic_native_target::HeldFile>) -> Option<Self> {
        let length = u32::from_le_bytes(bytes.get(..4)?.try_into().ok()?) as usize;
        let end = 4usize.checked_add(length)?;
        Some(Self {
            pipelines: bytes.get(4..end)?.to_vec(),
            modules: unpack(bytes.get(end..)?)?,
        })
    }
}

/// Preserve the same stage contract that was hashed at lowering.
fn pack(modules: &[StoredModule]) -> Vec<u8> {
    let mut bytes = Vec::new();
    for StoredModule {
        symbol,
        words,
        subgroup_mode,
    } in modules
    {
        bytes.extend_from_slice(
            &u32::try_from(symbol.len())
                .expect("symbol fits u32")
                .to_le_bytes(),
        );
        bytes.extend_from_slice(symbol.as_bytes());
        bytes.extend_from_slice(&subgroup_mode.cache_key());
        bytes.extend_from_slice(
            &u32::try_from(words.len())
                .expect("word count fits u32")
                .to_le_bytes(),
        );
        bytes.extend(words.iter().flat_map(|word| word.to_le_bytes()));
    }
    bytes
}

fn unpack(mut bytes: &[u8]) -> Option<Vec<StoredModule>> {
    fn word(bytes: &mut &[u8]) -> Option<u32> {
        let raw: [u8; 4] = bytes.get(..4)?.try_into().ok()?;
        *bytes = bytes.get(4..)?;
        Some(u32::from_le_bytes(raw))
    }
    let mut modules = Vec::new();
    while !bytes.is_empty() {
        let symbol_length = word(&mut bytes)? as usize;
        let symbol = std::str::from_utf8(bytes.get(..symbol_length)?)
            .ok()?
            .to_owned();
        bytes = bytes.get(symbol_length..)?;
        let subgroup_mode = SubgroupStageMode::from_cache_key(bytes.get(..5)?.try_into().ok()?)?;
        bytes = bytes.get(5..)?;
        let length = (word(&mut bytes)? as usize).checked_mul(4)?;
        let words = bytes
            .get(..length)?
            .chunks_exact(4)
            .map(|word| u32::from_le_bytes(word.try_into().expect("four bytes")))
            .collect();
        bytes = bytes.get(length..)?;
        modules.push(StoredModule {
            symbol,
            words,
            subgroup_mode,
        });
    }
    Some(modules)
}

impl Toolchain for VulkanToolchain {
    type Artifact = SpirvPipelines;
    type Program = DirectModule;
    /// The artifact itself: the compile made it.
    type Pending = SpirvPipelines;

    fn identity(&self) -> &ToolchainIdentity {
        &self.identity
    }

    fn compile(
        &self,
        _source: &ProgramSource,
    ) -> Result<(SpirvPipelines, DirectModule), NativeCompilationError> {
        Err(NativeCompilationError::ToolchainFailure(
            "legacy GLSL frontend removed; compile SPIR-V directly via DirectModule::compile_entries"
                .into(),
        ))
    }

    fn artifact(&self, artifact: SpirvPipelines) -> Result<Vec<u8>, NativeCompilationError> {
        Ok(artifact.encode())
    }

    /// An artifact without a requested entry, or whose pipeline cache data
    /// the driver would have to compile past, is declined: a miss,
    /// compiled again.
    fn load(
        &self,
        artifact: &SpirvPipelines,
        entries: &[ProgramEntry],
    ) -> Result<DirectModule, Declined> {
        artifact.load(&self.device, entries)
    }

    fn statistics(program: &DirectModule, entry: usize) -> &[ProgramStatistic] {
        program.statistics(entry)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A program compiled once loads from its artifact in another
    /// toolchain on the same device without compiling: its pipelines are
    /// created with `FAIL_ON_PIPELINE_COMPILE_REQUIRED`, so the load either
    /// holds every pipeline or is declined for the driver's own reason
    /// (it would compile), never for the artifact's.
    #[test]
    fn a_program_loads_from_its_artifact_or_misses() {
        for description in crate::test_devices() {
            let open = || {
                Device::open(
                    description.info.uuid,
                    crate::unbounded_stores(&description.info),
                    &Default::default(),
                )
                .expect("a device meeting the floor opens")
            };
            let entry = ProgramEntry {
                symbol: "main".into(),
                group_size: Some([64, 1, 1]),
                constants: Vec::new(),
            };
            let words = crate::graph_cost::empty_compute_spirv();
            let (_, pipelines) = DirectModule::compile(&open(), &[(words.as_slice(), &entry)])
                .expect("the program compiles");
            let bytes = SpirvPipelines::new(
                &[DirectSpirvEntry {
                    words: &words,
                    entry: &entry,
                    reads_subgroups: false,
                    subgroup_mode: SubgroupStageMode::DeviceDefault,
                }],
                pipelines,
            )
            .encode();
            let artifact = SpirvPipelines::decode(&bytes, None).expect("the artifact decodes");
            if let Err(declined) = VulkanToolchain::new(open()).load(&artifact, &[entry]) {
                assert!(
                    declined.0.contains("without compiling"),
                    "a load is served or the driver declines its data: {declined}"
                );
            }
        }
    }

    #[test]
    fn packed_modules_keep_their_symbols_and_stage_choices() {
        use SubgroupStageMode::*;
        let modes = [
            DeviceDefault,
            Varying { require_full_subgroups: false },
            Varying { require_full_subgroups: true },
            Pinned {
                size: 32,
                require_full_subgroups: false,
            },
            Pinned {
                size: 64,
                require_full_subgroups: true,
            },
        ];
        for data in [&b""[..], b"a", b"abcd", b"abcdefg"] {
            let modules = modes
                .into_iter()
                .enumerate()
                .map(|(i, subgroup_mode)| StoredModule {
                    symbol: format!("stage{i}"),
                    words: vec![i as u32, 7, 8],
                    subgroup_mode,
                })
                .collect();
            let artifact = SpirvPipelines {
                modules,
                pipelines: data.to_vec(),
            };
            let encoded = artifact.encode();
            let decoded = SpirvPipelines::decode(&encoded, None).unwrap();
            assert_eq!(decoded.pipelines(), data);
            assert_eq!(decoded.modules, artifact.modules);
            assert!(SpirvPipelines::decode(&encoded[..3], None).is_none());
            assert!(SpirvPipelines::decode(&encoded[..encoded.len() - 1], None).is_none());
        }
    }

    #[test]
    fn malformed_stage_is_a_cache_miss() {
        assert_eq!(unpack(&[0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0, 0]), None);
        assert_eq!(unpack(&[0, 0, 0, 0, 4, 32, 0, 0, 0, 0, 0, 0, 0]), None);
        for invalid in [0, 3, 33] {
            assert_eq!(unpack(&[0, 0, 0, 0, 2, invalid, 0, 0, 0, 0, 0, 0, 0]), None);
        }
    }
}
