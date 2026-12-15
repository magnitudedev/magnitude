//! Vulkan SPIR-V formation identity, validation, and direct compute pipeline
//! creation ([`DirectModule`]).
//!
//! Kernels arrive as pre-validated SPIR-V binaries emitted directly by
//! `seismic-codegen`'s `SpirvEmitter` (or the probe emitters in `crate::probe`)
//! with zero `glslang` dependency and zero post-emit SPIR-V binary rewriting.

use crate::device::Device;
use crate::direct_module::PipelineOptions;
pub use crate::direct_module::{DirectModule, PIPELINE_STATISTICS_ENV};
pub(crate) use crate::direct_module::PipelineOwner;
#[cfg(feature = "spirv-val")]
use spirv_tools::val::Validator;

/// Buffer-reference block names used by Vulkan argument ABI bindings.
pub const ARGUMENT_BLOCK: &str = "seismic_argument_block_t";
pub const INPUT_BLOCK: &str = "seismic_input_block_t";
pub const ADDRESS_TABLE_BLOCK: &str = "seismic_address_table_block_t";

/// Backend material shared by every toolchain that forms pipelines on this
/// logical device. The load-only flag disallows compilation of a cache miss.
pub fn identity(device: &Device) -> String {
    material(
        &device.info().formation_identity(device.properties()),
        device.inner.pipeline_options,
    )
}

fn material(device_identity: &str, options: PipelineOptions) -> String {
    format!(
        "{};{device_identity};create {}",
        compiler(),
        options.compile_flags().as_raw()
    )
}

#[test]
fn pipeline_statistics_identity_tracks_only_effective_compile_flags() {
    use ash::vk::PipelineCreateFlags as Flags;
    let off = PipelineOptions::select(true, false);
    let on = PipelineOptions::select(true, true);
    let unsupported = PipelineOptions::select(false, true);
    assert_ne!(material("driver", off), material("driver", on));
    assert_eq!(material("driver", off), material("driver", unsupported));
    for options in [off, on, unsupported] {
        assert_eq!(
            options.load_flags(),
            options.compile_flags() | Flags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
        );
        assert!(!options.compile_flags().contains(Flags::FAIL_ON_PIPELINE_COMPILE_REQUIRED));
        assert_ne!(material("driver", options), material("other driver", options));
    }
}

/// Probe and graph-cost modules run on every supported device (Vulkan 1.2+).
pub(crate) const PROBE_SPIRV_VERSION: u32 = 0x0001_0500;

/// The compiler identity for direct SPIR-V formation on Vulkan.
pub fn compiler() -> String {
    "vulkan;direct-spirv;spirv 1.5/1.6".to_owned()
}

/// Whether `module` targets the minimum Vulkan 1.2 probe environment (SPIR-V <= 1.5).
pub fn is_vulkan_1_2(module: &[u32]) -> bool {
    module.get(1).is_some_and(|&v| v <= PROBE_SPIRV_VERSION)
}

/// Identity of the active SPIR-V validator route and validation rules.
/// Distinct routes (`embedded-spirv-tools` vs external `cli-spirv-val`) never
/// share cached validation acceptance keys.
pub fn validator_identity() -> Result<String, String> {
    #[cfg(feature = "spirv-val")]
    {
        Ok(format!(
            "embedded-spirv-tools=0.13.3;scalar-block-layout;{}",
            compiler()
        ))
    }
    #[cfg(not(feature = "spirv-val"))]
    {
        let output = std::process::Command::new("spirv-val")
            .arg("--version")
            .output()
            .map_err(|e| format!("running `spirv-val --version`: {e}"))?;
        if !output.status.success() {
            return Err(format!(
                "`spirv-val --version` exited with {}: {}{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            ));
        }
        let first_line = String::from_utf8_lossy(&output.stdout)
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_owned();
        Ok(format!(
            "cli-spirv-val;scalar-block-layout;{};{}",
            compiler(),
            first_line
        ))
    }
}

#[cfg(feature = "spirv-val")]
fn validator_options() -> spirv_tools::val::ValidatorOptions {
    spirv_tools::val::ValidatorOptions {
        scalar_block_layout: true,
        ..Default::default()
    }
}

/// Validate against the minimum supported Vulkan environment for this module.
pub fn validate(module: &[u32]) -> Result<(), String> {
    #[cfg(feature = "spirv-val")]
    {
        let target = if is_vulkan_1_2(module) {
            spirv_tools::TargetEnv::Vulkan_1_2
        } else {
            spirv_tools::TargetEnv::Vulkan_1_3
        };
        spirv_tools::val::create(Some(target))
            .validate(module, Some(validator_options()))
            .map_err(|error| error.to_string())
    }
    #[cfg(not(feature = "spirv-val"))]
    {
        use std::io::Write;
        use std::process::{Command, Stdio};

        let env = if is_vulkan_1_2(module) {
            "vulkan1.2"
        } else {
            "vulkan1.3"
        };
        let mut child = Command::new("spirv-val")
            .args(["--scalar-block-layout", "--target-env", env, "-"])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| format!("spawning `spirv-val`: {e}"))?;
        let mut bytes = Vec::with_capacity(module.len() * 4);
        for &word in module {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&bytes);
        }
        let output = child
            .wait_with_output()
            .map_err(|e| format!("waiting for `spirv-val`: {e}"))?;
        if output.status.success() {
            Ok(())
        } else {
            Err(format!(
                "`spirv-val --target-env {env}` exited with {}: {}{}",
                output.status,
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr),
            ))
        }
    }
}
