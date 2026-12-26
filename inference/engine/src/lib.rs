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

macro_rules! cfg_executor {
    ($($item:item)*) => {
        $(#[cfg(feature = "executor")] $item)*
    };
}

pub mod chat;
pub mod error;
pub mod families;
pub mod host;
pub mod telemetry;

cfg_executor! {
    pub mod assessment;
    pub mod census;
    pub mod composition;
    mod execution;
    pub use execution::{
        build_native_domain, load_mesh_domain, load_native_domain, load_sharded_mesh_executor,
        request_load_points, search_sharded_mesh, LoadAttempt, MeshLoadedDomain, MeshRuntime,
    };
    pub mod fingerprint;
    pub mod generation;
    pub mod inputs;
    pub mod invocation;
    pub mod options;
    pub mod planning;
    pub mod preview;
    pub mod worker;
}
