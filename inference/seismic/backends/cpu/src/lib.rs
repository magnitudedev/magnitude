//! The CPU backend: host buffers and the worker pool.

mod arithmetic;
pub use arithmetic::{VectorProbe, VectorProduct};
mod buffer;
mod executor;
mod instructions;
pub use instructions::Instructions;
mod open;
mod peak;
pub use peak::{CpuProbe, PeakOperand, PEAK_CHAINS};
mod profile;
pub mod topology;
mod workers;

pub use seismic_native_cpu as native;
pub use buffer::{Buffer, WritableBuffer};
pub use executor::{Device, Executor};
pub use open::{open_caller, open_host, open_reported, OpenedCpu};
pub use profile::{SimdTier, MAX_ALLOCATION_BYTES, SCRATCH_ALIGNMENT};
pub use workers::{on_caller_thread, NativeStep, NativeSteps, Workers};
