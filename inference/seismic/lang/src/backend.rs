//! Compiler targets and execution properties shared across the engine.

use crate::registry::Layout;

/// Backends are a closed set.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub enum BackendName {
    Cpu,
    Metal,
    Cuda,
    Vulkan,
}

impl BackendName {
    pub const ALL: [BackendName; 4] = [
        BackendName::Cpu,
        BackendName::Metal,
        BackendName::Cuda,
        BackendName::Vulkan,
    ];

    pub fn parse(name: &str) -> Option<BackendName> {
        match name {
            "cpu" => Some(BackendName::Cpu),
            "metal" => Some(BackendName::Metal),
            "cuda" => Some(BackendName::Cuda),
            "vulkan" => Some(BackendName::Vulkan),
            _ => None,
        }
    }

    /// Whether this backend streams MoE experts (every GPU backend; CPU keeps
    /// weights in host memory and streams none).
    pub const fn streams_experts(self) -> bool {
        !matches!(self, BackendName::Cpu)
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            BackendName::Cpu => "cpu",
            BackendName::Metal => "metal",
            BackendName::Cuda => "cuda",
            BackendName::Vulkan => "vulkan",
        }
    }

    /// The row layout this backend's native kernels read resident packed
    /// weights in: Metal `rows32`, CUDA `mma16`, Vulkan `rows16`, the CPU
    /// `rows8`.
    pub const fn resident_layout(self) -> Layout {
        match self {
            BackendName::Cpu => Layout::Rows8,
            BackendName::Metal => Layout::Rows32,
            BackendName::Cuda => Layout::Mma16,
            BackendName::Vulkan => Layout::Rows16,
        }
    }

    /// Whether a running kernel can observe host publication on its
    /// channel. Vulkan requires a submission boundary for host visibility.
    pub const fn parks_in_kernels(self) -> bool {
        match self {
            BackendName::Cpu | BackendName::Metal | BackendName::Cuda => true,
            BackendName::Vulkan => false,
        }
    }

    /// Whether a recorded graph is updated to another run's storage in
    /// queue order beside its launches in flight, so one graph serves every
    /// run of its shape: Vulkan rewrites argument blocks on the queue, and a
    /// Metal schedule binds nothing. CUDA sets a graph's parameters on the
    /// host, which waits behind its launches in flight, so a CUDA graph is
    /// updated only once idle and every run in flight keeps its own.
    pub const fn graphs_update_in_flight(self) -> bool {
        match self {
            BackendName::Cuda => false,
            BackendName::Cpu | BackendName::Metal | BackendName::Vulkan => true,
        }
    }

    /// Whether transfers may overlap compute. Vulkan also requires the
    /// selected device to expose a second queue.
    pub const fn fills_beside_compute(self) -> bool {
        match self {
            BackendName::Cuda | BackendName::Vulkan => true,
            BackendName::Cpu | BackendName::Metal => false,
        }
    }

    /// Whether a transfer engine can land tier records in bank storage
    /// while compute accesses other records under the bank protocol.
    pub const fn supports_async_tier_dma(self) -> bool {
        match self {
            BackendName::Cuda | BackendName::Vulkan => true,
            BackendName::Cpu | BackendName::Metal => false,
        }
    }

    /// Whether a sampled run can time device spans with CUDA events or
    /// Vulkan timestamps.
    pub const fn times_spans(self) -> bool {
        match self {
            BackendName::Cuda | BackendName::Vulkan => true,
            BackendName::Cpu | BackendName::Metal => false,
        }
    }
}
