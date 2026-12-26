//! Immutable target descriptions and native artifact formation contracts.
//!
//! This crate deliberately has no compiler, estimator, solver, executor, or
//! concrete-backend dependency.  A target family describes types.  A
//! [`DeviceDescription`] contains immutable facts.  A [`NativeCompiler`]
//! consumes closed IR using an explicit live context and produces a candidate
//! which can only become a [`NativeKernel`] after reflection is reconciled.

mod description;
mod error;
mod gate;
pub mod library;
mod native;
pub mod process;
mod program;
mod store;
pub mod workers;

pub use description::{
    CompatibilityIdentity, DeviceDescription, DeviceDescriptionIdentity, DeviceDescriptionParts,
    NativeNumericalModeIdentity, NumericalEnvironmentIdentity, TargetFamily,
};
pub use error::{NativeCompilationError, TargetDescriptionError, ToolchainUnavailable};
pub use gate::{AnsweredBy, GateOpening, ParkAnswer};
pub use native::{
    form_native_kernel, reconcile_native_kernel, ClusterPortability, NativeArtifactMetrics,
    NativeClusterDomain, NativeCompiler, NativeFormation, NativeKernel, NativeKernelCandidate,
    NativeKernelDescription, NativeKernelIdentity, NativeKernelReflection, NativeLaunchDomain,
    NativeResourceUsage, NativeResources,
};
pub use program::{
    Artifact, Compile, Declined, Formed, LaunchProgram, ProgramEntry, ProgramSource, ProgramStatistic, Programs,
    StatisticValue, Toolchain, ToolchainIdentity,
};
pub use store::{probe_artifact_key, ArtifactKey, ArtifactStore, HeldFile, MemoryStore, PROBES};
