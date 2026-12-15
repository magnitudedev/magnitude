//! Runtime for compiled Seismic programs.
//!
//! [`devices`] opens execution resources. [`api`] exposes devices and tensors.
//! [`execution`] forms typed entries, binds their inputs and outputs, and owns
//! direct dispatch, step plans, and completion. [`native`] supplies the queue,
//! transfer, timeline, and tracing primitives those paths share. [`memory`]
//! and [`pool`] own accounting, backing storage, and slab allocation.

#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]
#![cfg_attr(
    test,
    allow(
        clippy::large_stack_frames,
        reason = "libtest's generated main holds a description of each of the crate's tests in its one frame"
    )
)]

pub mod api;
pub mod inspection;
pub mod host_trace;
pub mod group;
pub mod observation;
pub use seismic_cpu::native as cpu;
pub use seismic_operand::{
    CalibrationFailure, CalibrationRecord, DevicePhysics, DialectVersionFloor,
    MatrixLayoutTransparency,
};
pub use seismic_cuda::{BatchOpKind, DirectExternalOp};

/// Live headroom reading of a discrete device's non-device-local host-tier
/// heap (Vulkan GTT / WDDM shared heap, or Windows WDDM CUDA DXGI non-local
/// segment), keeping submission headroom free:
/// - `available`: additional bytes admissible before reaching `budget - reserve`.
/// - `excess`: bytes by which live usage exceeds `budget - reserve` (`0` when
///   within budget; nonzero when external budget tightened below live usage).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HostTierHeadroom {
    pub available: u64,
    pub excess: u64,
}

/// Live local VRAM budget and remaining headroom for a discrete device store
/// (Windows WDDM CUDA `DXGI_MEMORY_SEGMENT_GROUP_LOCAL` bounded by
/// `cuMemGetInfo`, or Windows WDDM Vulkan `VK_EXT_memory_budget` over
/// `DEVICE_LOCAL` heaps):
/// - `budget`: the process's live local VRAM budget in bytes.
/// - `left`: remaining unallocated headroom below `budget` in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceLocalHeadroom {
    pub budget: u64,
    pub left: u64,
}
/// What the process's large-page host backing came to (the host pages of
/// host ranges whose granules are whole large pages, backed in them or not),
/// and the time their backing took by phase.
pub use seismic_memory::{large_page_backing, LargePageBacking};
pub mod artifacts;
pub mod compile_bridge;
pub mod compile_cache;
pub mod devices;
pub mod floor;
pub mod hardware_profile;

mod backends;
mod completion;
mod storage;
pub mod formation;
mod layout;
pub mod memory;
pub mod native;
pub mod pool;
pub mod probes;
pub mod execution;
pub mod operational;
mod telemetry;
