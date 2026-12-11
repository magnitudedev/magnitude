//! The CPU backend: host buffers and the worker pool.

mod buffer;
mod executor;
mod open;
mod profile;
pub mod topology;
mod workers;

pub use buffer::{Buffer, WritableBuffer};
pub use executor::{Device, Executor};
pub use open::{open_host, OpenedCpu};
pub use profile::{SimdTier, MAX_ALLOCATION_BYTES, SCRATCH_ALIGNMENT};
pub use workers::{NativeStep, NativeSteps, Workers};
