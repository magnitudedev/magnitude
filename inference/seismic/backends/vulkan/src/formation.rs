//! Vulkan SPIR-V formation identity, validation, and direct compute pipeline
//! creation ([`DirectModule`]).
//!
//! Kernels arrive as pre-validated SPIR-V 1.6 binaries emitted directly by
//! `seismic-codegen`'s `SpirvEmitter` (or the probe emitters in `crate::probe`)
//! with zero `glslang` dependency and zero post-emit SPIR-V binary rewriting.

use crate::device::Device;
use crate::direct_module::created_with;
pub use crate::direct_module::DirectModule;
pub(crate) use crate::direct_module::PipelineOwner;
use spirv_tools::val::Validator;

/// Buffer-reference block names used by Vulkan argument ABI bindings.
pub const ARGUMENT_BLOCK: &str = "seismic_argument_block_t";
pub const INPUT_BLOCK: &str = "seismic_input_block_t";
pub const ADDRESS_TABLE_BLOCK: &str = "seismic_address_table_block_t";

/// Everything besides the source that determines a formed module: the
/// compiler identity, the device info, and what every pipeline on the device
/// is created with ([`created_with`]).
pub(crate) fn formation(device: &Device) -> String {
    format!(
        "{};{};create {}",
        compiler(),
        device.info().formation_identity(device.properties()),
        created_with(device).as_raw()
    )
}

/// The compiler identity for direct SPIR-V 1.6 formation on Vulkan.
pub fn compiler() -> String {
    "vulkan;direct-spirv;spirv 1.6".to_owned()
}

fn target() -> spirv_tools::TargetEnv {
    spirv_tools::TargetEnv::Vulkan_1_3
}

fn validator_options() -> spirv_tools::val::ValidatorOptions {
    spirv_tools::val::ValidatorOptions {
        scalar_block_layout: true,
        ..Default::default()
    }
}

/// SPIRV-Tools validation for the Vulkan 1.3 environment.
pub fn validate(module: &[u32]) -> Result<(), String> {
    spirv_tools::val::create(Some(target()))
        .validate(module, Some(validator_options()))
        .map_err(|error| error.to_string())
}
