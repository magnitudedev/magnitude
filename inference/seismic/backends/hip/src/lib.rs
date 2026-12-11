//! Native AMD HIP driver and runtime compiler. Loading the engine does not load ROCm.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

mod api;
mod device;
mod queue;
mod rtc;

pub use device::{discover, Device};
pub use queue::{Buffer, Kernel, Module, Queue};
pub use rtc::{compile, compile_module, ArtifactStore};
pub fn compiler_available() -> Result<(), String> {
    api::Rtc::get().map(|_| ())
}
