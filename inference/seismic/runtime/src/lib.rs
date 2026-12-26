//! Generic device, tensor, and prepared-kernel machinery over the frozen
//! backend contracts (spec §2.3, §12, §24.1 R9). No planning lives here.
//!
//! The public surface is [`devices`] (opened execution resources over
//! seismic-discovery's inventory) and [`api`] (the opened device, the
//! tensor, and the call driver) which the public `seismic` crate composes.
//! Everything else is private:
//!
//! - [`memory`]: the embedder's ledger handles a device charges every byte it
//!   takes to, and which store each contract and kind lies in.
//! - [`pool`]: a device's granule pools and the slab stores over them.
//! - `driver`: the backend-generic opened device, preparation cache, and the
//!   narrow primitive that issues one already-admitted node.
//! - `native`: the explicitly selected authored-native route: formation,
//!   graphs, asynchronous submission, measurement and tuning.
//! - `workflow`: pure descriptor binding followed by graph-wide atomic
//!   resource admission.
//! - `execution`: consuming submission and completion ownership for an
//!   already-admitted run, including closed-output decoding.
//! - `backends`: the closed sum over backends, the one place backend crates
//!   are named.
//! - `layout`: the canonical dense layout of a representation.
//! - `telemetry`: OpenTelemetry spans and metrics at the public boundaries.
//!
//! Runtime duties: bind dependency-closed workflows before allocation, retain
//! their admitted resources through completion, evaluate chosen
//! guards/durations/layout/geometry, submit owned
//! asynchronous work, report data checks and external failures, and emit
//! telemetry. It never infers placement, matches
//! value kinds, reconciles joins, clamps copies, validates geometry against
//! limits, chooses an alternative after a failure, compiles on call, or
//! interprets the portable body.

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
pub use backends::unmeasured_graph_cost;
pub use seismic_cuda::{BatchOpKind, DirectExternalOp};
pub use seismic_native_target::library::harden_process_dll_search;

/// Quiesce any active GPU command queues before terminating the process via
/// `libc::_exit`. On macOS, closes every Metal hold queue and drains every
/// live `MTLCommandQueue` so no command buffer is still executing on AGX when
/// the process exits; a no-op on other platforms.
pub fn quiesce_for_process_exit() {
    #[cfg(target_os = "macos")]
    seismic_metal::quiesce_for_process_exit();
}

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
pub mod devices;

mod backends;
mod completion;
mod driver;
mod execution;
pub mod formation;
mod layout;
pub mod memory;
pub mod native;
pub mod pool;
pub mod probes;
mod resources;
#[cfg_attr(not(feature = "telemetry"), path = "telemetry_noop.rs")]
mod telemetry;
