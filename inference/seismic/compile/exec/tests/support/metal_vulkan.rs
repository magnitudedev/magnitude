#![allow(
    dead_code,
    unused_imports,
    reason = "each hardware experiment exercises only its own device subset"
)]
#[path = "common.rs"]
mod common;
pub use common::*;
#[path = "abi.rs"]
pub mod abi;
#[path = "driver.rs"]
pub mod driver;
pub use abi::{BindArgs, BoundTensorMap, CarveoutPolicy, L2PersistPolicy, LaunchPlan, PtxParam};
#[path = "metal_runner.rs"]
mod metal_runner;
#[path = "vulkan_runner.rs"]
pub mod vulkan_runner;
pub use metal_runner::{apple_silicon_floor_spec, MetalDeviceInfo};
#[cfg(target_os = "macos")]
pub use metal_runner::{
    MetalBindArgs, MetalDirectRunner, MetalGraphDispatch, MetalLoadedKernel, UmaPageAlignedBuffer,
};
pub use vulkan_runner::{
    pack_direct_launch_arg_words, vulkan_floor_spec, VulkanBuffer, VulkanDeviceInfo,
    VulkanDirectRunner, VulkanLoadedKernel, VulkanPushConstants, VulkanRecordedDispatch,
};
