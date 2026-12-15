//! Offline toolchain evidence for an already selected launch. The inspection
//! borrows the exact image in dispatch order. No executable or issue rights
//! are created, and no scheduler or emitter runs here.

use super::{ArtifactKey, listed};
use crate::compile_bridge::{LoweredKernelSource, ProgramPayload};
use crate::compile_cache::SEISMIC_COMPILER_BUILD_ID;
use crate::inspection::Launch;
use anyhow::{Context, Result, bail, ensure};
use seismic_codegen::{msl::MslVersion, ptx::PtxTarget};
use seismic_operand::{DeviceSpec, DialectVersionFloor};
use std::process::Command;

/// A toolchain and its target. Pricing measurements and the device serial
/// number do not change whether this compiler accepts the image.
pub struct Validator {
    compiler: Compiler,
    target: Vec<u8>,
    version: String,
}

enum Compiler {
    Vulkan,
    Cuda { architecture: String, sm: u32 },
    Metal { standard: &'static str },
    Cpu { cc: String },
}

/// A ledger lookup and a validation always refer to the same selected image.
pub struct Validation<'a> {
    compiler: &'a Compiler,
    launch: Launch<'a>,
    key: ArtifactKey,
}

impl Validator {
    pub fn open(device: &DeviceSpec) -> Result<Self, String> {
        let (compiler, version) = Compiler::open(device).map_err(|error| format!("{error:#}"))?;
        Ok(Self {
            compiler,
            target: device.legality_digest_bytes(),
            version,
        })
    }

    /// Refuse a different target before consulting the ledger. Even on a
    /// cache hit the launch comes from the current preparation.
    pub fn prepare<'a>(&'a self, launch: Launch<'a>) -> Result<Validation<'a>, String> {
        if launch.target().legality_digest_bytes() != self.target {
            return Err("selected launch and validation target differ".into());
        }
        let authored = launch.is_authored();
        let source = launch.source();
        let nvrtc;
        let version = match (&self.compiler, authored) {
            (Compiler::Cuda { sm, .. }, true) => {
                let formation = seismic_cuda::nvrtc::formation(*sm).map_err(|e| e.to_string())?;
                nvrtc = seismic_cuda::toolchain::material(&formation);
                &nvrtc
            }
            _ => &self.version,
        };
        let key = validation_key(
            &self.target,
            version,
            authored,
            &source.source_digest,
            &listed(&source.source.entries),
        );
        Ok(Validation {
            compiler: &self.compiler,
            launch,
            key,
        })
    }
}

// The lowerer's digest includes arithmetic flags, dynamic shared memory
// and required subgroup width. Entry names, geometry and constants are
// additionally scoped exactly as in the opened device's program store.
fn validation_key(
    target: &[u8],
    version: &str,
    authored: bool,
    digest: &[u8; 32],
    entries: &str,
) -> ArtifactKey {
    ArtifactKey::of(&[
        b"seismic.offline.formation.v1",
        SEISMIC_COMPILER_BUILD_ID.as_bytes(),
        target,
        version.as_bytes(),
        &[u8::from(authored)],
        digest,
        entries.as_bytes(),
    ])
}

impl Validation<'_> {
    /// Content identity of this validation. Identical launches may reuse a
    /// successful check at different positions without reordering the visit.
    pub fn key(&self) -> &ArtifactKey {
        &self.key
    }

    /// On success return the identity whose acceptance may be recorded.
    pub fn validate(&self) -> Result<&ArtifactKey, String> {
        self.compiler
            .validate(self.launch.source(), self.launch.is_authored())
            .map_err(|error| format!("{error:#}"))?;
        Ok(&self.key)
    }
}

impl Compiler {
    fn open(device: &DeviceSpec) -> Result<(Self, String)> {
        Ok(match device.dialect_floor() {
            DialectVersionFloor::VulkanSpirv { .. } => {
                let version = seismic_vulkan::formation::validator_identity()
                    .map_err(anyhow::Error::msg)?;
                (Self::Vulkan, version)
            }
            DialectVersionFloor::CudaPtx { sm_arch, .. } => {
                let architecture = PtxTarget::from_device_spec(device)
                    .map_err(anyhow::Error::msg)?
                    .target_str(true);
                let version = checked(Command::new("ptxas").arg("--version"))?;
                (
                    Self::Cuda {
                        architecture,
                        sm: sm_arch.into(),
                    },
                    version,
                )
            }
            DialectVersionFloor::MetalMsl { .. } => {
                let standard = MslVersion::from_device_spec(device)
                    .map_err(anyhow::Error::msg)?
                    .std_flag();
                let version =
                    checked(Command::new("xcrun").args(["-sdk", "macosx", "metal", "--version"]))?;
                (Self::Metal { standard }, version)
            }
            DialectVersionFloor::CpuIsa { .. } => {
                let cc = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
                let version = checked(Command::new(&cc).arg("--version"))?;
                (Self::Cpu { cc }, version)
            }
        })
    }

    fn validate(&self, launch: &LoweredKernelSource, authored: bool) -> Result<()> {
        match (self, &launch.payload) {
            (Self::Vulkan, ProgramPayload::SpirvWords(words)) => {
                seismic_vulkan::formation::validate(words).map_err(anyhow::Error::msg)
            }
            (Self::Cuda { sm, .. }, ProgramPayload::Text(_)) if authored => {
                // The native route submits CUDA source to NVRTC, never to ptxas.
                seismic_cuda::toolchain::form_program(&launch.source, *sm)
                    .map(|_| ())
                    .map_err(|e| anyhow::anyhow!("{e}"))
            }
            (Self::Cuda { architecture, .. }, ProgramPayload::Text(ptx)) => {
                let mut command = Command::new("ptxas");
                command.arg(format!("--gpu-name={architecture}"));
                if launch.disable_fmad {
                    command.arg("--fmad=false");
                }
                compile(command, "ptx", ptx)
            }
            (Self::Metal { standard }, ProgramPayload::Text(msl)) => {
                let mut command = Command::new("xcrun");
                command
                    .args(["-sdk", "macosx", "metal", "-c"])
                    .arg(standard);
                if launch.require_safe_math {
                    command.arg("-fno-fast-math");
                }
                compile(command, "metal", msl)
            }
            (Self::Cpu { cc }, payload) => {
                let c_source = if let Some(cpu) = launch.cpu_c_source.as_ref() {
                    cpu.c_source.as_str()
                } else if let ProgramPayload::Text(text) = payload {
                    text.as_str()
                } else {
                    bail!("CPU launch missing C11 source payload");
                };
                let directory = tempfile::tempdir()?;
                let path = directory.path().join("program.c");
                std::fs::write(&path, c_source)?;
                let mut command = Command::new(cc);
                command
                    .args([
                        "-std=c11",
                        "-fsyntax-only",
                        "-Werror=implicit-function-declaration",
                    ])
                    .arg(path);
                checked(&mut command)?;
                Ok(())
            }
            _ => bail!("emitted code has the wrong format for the target"),
        }
    }
}

fn checked(command: &mut Command) -> Result<String> {
    let output = command
        .output()
        .with_context(|| format!("running {command:?}"))?;
    let log = format!(
        "{}{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    ensure!(
        output.status.success(),
        "{command:?} exited with {}: {log}",
        output.status
    );
    Ok(log)
}

fn compile(mut command: Command, extension: &str, source: &str) -> Result<()> {
    let directory = tempfile::tempdir()?;
    let path = directory.path().join(format!("program.{extension}"));
    std::fs::write(&path, source)?;
    checked(
        command
            .arg(path)
            .arg("-o")
            .arg(directory.path().join("program.o")),
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validation_borrows_the_selected_image_and_declines_another_target() {
        use crate::compile_bridge::{metal_device_spec_from_props, vulkan_device_spec_from_props};
        use crate::execution::compile_for_device;
        use seismic_lang::precision::PrecisionContract;
        use seismic_lang::program::StagedBindings;

        let prepare = |target| {
            compile_for_device(
                "fn add_one(x: &[64] f32, y: &mut [64] f32) {
                    par for i in 0..64 { y[i] = x[i] + 1.0; }
                }",
                "add_one",
                &StagedBindings::default(),
                PrecisionContract::Exact,
                target,
            )
            .unwrap()
        };
        let vulkan = vulkan_device_spec_from_props(None);
        let validator = Validator::open(&vulkan).unwrap();
        let prepared = prepare(&vulkan);
        assert_eq!(prepared.launches().len(), 1);
        let launch = prepared.launches().next().unwrap();
        assert_eq!(launch.ordinal(), 0);
        let image = &prepared.lowered_kernels()[0];
        assert!(std::ptr::eq(launch.source(), image));
        assert_eq!(launch.spirv_words(), image.payload.as_spirv_words());
        let check = validator.prepare(launch).unwrap();
        assert_eq!(check.validate().unwrap(), check.key());
        let metal = metal_device_spec_from_props(None, false);
        let other = prepare(&metal);
        let wrong = other.launches().next().unwrap();
        assert_eq!(
            validator.prepare(wrong).err().as_deref(),
            Some("selected launch and validation target differ")
        );
    }

    #[test]
    fn formation_requires_the_same_toolchain_target_and_lowering() {
        let key = validation_key(b"sm86", "ptxas A", false, &[0; 32], "kernel");
        assert_eq!(
            key,
            validation_key(b"sm86", "ptxas A", false, &[0; 32], "kernel")
        );
        assert_ne!(
            key,
            validation_key(b"sm86", "ptxas B", false, &[0; 32], "kernel")
        );
        assert_ne!(
            key,
            validation_key(b"sm120", "ptxas A", false, &[0; 32], "kernel")
        );
        assert_ne!(
            key,
            validation_key(b"sm86", "ptxas A", false, &[1; 32], "kernel")
        );
        assert_ne!(
            key,
            validation_key(b"sm86", "ptxas A", true, &[0; 32], "kernel")
        );
        assert_ne!(
            key,
            validation_key(b"sm86", "ptxas A", false, &[0; 32], "other")
        );
    }
}
