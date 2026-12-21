//! The inference engine library: host resolution, read-only load preview,
//! the numerical worker and its protocol, and the typed outcomes of each.
//! Common crates own artifacts, model families, execution, generation,
//! scheduling, chat, and templates; this crate binds them.
#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

#[cfg(feature = "executor")]
pub mod assessment;
#[cfg(feature = "executor")]
pub mod census;
pub mod chat;
#[cfg(feature = "executor")]
pub mod composition;
pub mod error;
#[cfg(feature = "executor")]
mod execution;
#[cfg(feature = "executor")]
pub use execution::{
    build_native_domain, load_mesh_domain, load_native_domain, load_sharded_mesh_executor,
    request_load_points, search_sharded_mesh, LoadAttempt, MeshLoadedDomain, MeshRuntime,
};
pub mod families;
#[cfg(feature = "executor")]
pub mod fingerprint;
#[cfg(feature = "executor")]
pub mod generation;
pub mod host;
#[cfg(feature = "executor")]
pub mod inputs;
#[cfg(feature = "executor")]
pub mod invocation;
#[cfg(feature = "executor")]
pub mod options;
#[cfg(feature = "executor")]
pub mod planning;
#[cfg(feature = "executor")]
pub mod preview;
pub mod telemetry;
#[cfg(feature = "executor")]
pub mod worker;
