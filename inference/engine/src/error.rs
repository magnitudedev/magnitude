//! Typed outcomes of every public engine operation (integration spec §4.4).
//!
//! Lower crates keep their own precise errors; this module is where they are
//! classified into the distinctions a host must act on. Every value here is
//! serializable, so a cause and its retry meaning survive the worker boundary.

use magnitude_executor::platform::{
    DeviceRequest, MemoryPolicyError, PlatformError, SelectionError,
};
use magnitude_executor::{CatalogError, CatalogFailure, GraphError, PlanError};
pub use magnitude_artifacts::{UnsupportedReason, WeightTypeCount};
use magnitude_family_contracts::FamilyError;
use seismic::ResolveError as SeismicResolveError;
use seismic::StoreIdentity;
use serde::{Deserialize, Serialize};
use std::fmt;

/// Why a loaded model stopped serving.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum UnloadCause {
    /// Headroom ran out after every release
    /// (engine memory policy): the engine unloaded itself.
    MemoryPressure,
    /// The host asked the worker to shut down.
    Shutdown,
    /// The device or its driver failed during execution.
    DeviceLost { reason: String },
    /// An engine invariant failed; the worker cannot continue.
    Internal { reason: String },
}

impl fmt::Display for UnloadCause {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MemoryPressure => formatter.write_str("memory pressure"),
            Self::Shutdown => formatter.write_str("shutdown"),
            Self::DeviceLost { reason } => write!(formatter, "device lost: {reason}"),
            Self::Internal { reason } => write!(formatter, "internal failure: {reason}"),
        }
    }
}

/// Model material that cannot be read or is corrupt.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArtifactError {
    /// A package component is absent or unreadable.
    Missing { path: String, reason: String },
    /// A component was read but is not valid model material.
    Invalid { reason: String },
}

impl ArtifactError {
    pub(crate) fn from_artifacts(error: magnitude_artifacts::Error, path: &std::path::Path) -> Self {
        match error {
            magnitude_artifacts::Error::Io(error) => Self::Missing {
                path: path.display().to_string(),
                reason: error.to_string(),
            },
            other => Self::Invalid {
                reason: other.to_string(),
            },
        }
    }
}

impl fmt::Display for ArtifactError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Missing { path, reason } => write!(formatter, "artifact {path} is missing: {reason}"),
            Self::Invalid { reason } => write!(formatter, "artifact is invalid: {reason}"),
        }
    }
}

/// Material this engine cannot execute here, with every cause the engine
/// names and the developer text describing the refusal. `reasons` is never
/// empty. Never retryable.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnsupportedModel {
    pub reasons: Vec<UnsupportedReason>,
    pub detail: String,
}

impl UnsupportedModel {
    pub fn new(reasons: Vec<UnsupportedReason>, detail: impl Into<String>) -> Self {
        let detail = detail.into();
        debug_assert!(!reasons.is_empty(), "a refusal names no reason: {detail}");
        Self { reasons, detail }
    }

    pub fn reason(reason: UnsupportedReason, detail: impl Into<String>) -> Self {
        Self::new(vec![reason], detail)
    }

    /// Material whose header does not describe a model the engine can
    /// build.
    pub fn unreadable(detail: impl Into<String>) -> Self {
        Self::reason(UnsupportedReason::Unreadable, detail)
    }

    /// A drafter or projector that disagrees with the target it is bound
    /// to.
    pub fn mismatch(detail: impl Into<String>) -> Self {
        let detail = detail.into();
        Self::reason(
            UnsupportedReason::TargetMismatch {
                detail: detail.clone(),
            },
            detail,
        )
    }

    /// The refusals of independent checks as one: every distinct reason in
    /// order, and every detail. `None` when nothing was refused.
    pub fn union(refusals: Vec<Self>) -> Option<Self> {
        if refusals.is_empty() {
            return None;
        }
        let mut reasons = Vec::new();
        let mut details = Vec::with_capacity(refusals.len());
        for refusal in refusals {
            for reason in refusal.reasons {
                if !reasons.contains(&reason) {
                    reasons.push(reason);
                }
            }
            details.push(refusal.detail);
        }
        Some(Self::new(reasons, details.join("; ")))
    }
}

impl UnsupportedModel {
    /// Chat templates the engine cannot read or render.
    pub fn chat_template(detail: impl Into<String>) -> Self {
        Self::reason(UnsupportedReason::ChatTemplate, detail)
    }
}

impl From<magnitude_chat::TokenizerError> for UnsupportedModel {
    fn from(error: magnitude_chat::TokenizerError) -> Self {
        let detail = error.to_string();
        match error {
            magnitude_chat::TokenizerError::Unsupported(reasons) => Self::new(reasons, detail),
            magnitude_chat::TokenizerError::Invalid(_) => Self::unreadable(detail),
        }
    }
}

impl From<FamilyError> for UnsupportedModel {
    fn from(error: FamilyError) -> Self {
        Self::new(error.reasons, error.detail)
    }
}

impl fmt::Display for UnsupportedModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.detail)
    }
}

/// A device request that no longer resolves to exactly one usable device.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeviceSelectionError {
    /// No usable device matches the request; `evidence` lists why each
    /// candidate (and each backend without candidates) is unusable.
    Unavailable {
        request: DeviceRequest,
        evidence: Vec<String>,
    },
}

impl fmt::Display for DeviceSelectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unavailable { request, evidence } => write!(
                formatter,
                "no usable device matches `{request}`: {}",
                evidence.join("; ")
            ),
        }
    }
}

impl From<SelectionError> for DeviceSelectionError {
    fn from(error: SelectionError) -> Self {
        match error {
            SelectionError::NoCandidate { request, evidence, .. } => {
                Self::Unavailable { request, evidence }
            }
        }
    }
}

impl From<SeismicResolveError> for DeviceSelectionError {
    fn from(error: SeismicResolveError) -> Self {
        match error {
            SeismicResolveError::Missing(selector) => Self::Unavailable {
                request: DeviceRequest::Selector(selector),
                evidence: vec![format!("device {selector} is not present")],
            },
        }
    }
}

/// A memory claim that could not be satisfied after the release order.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct InsufficientMemory {
    pub required: u64,
    pub available: u64,
}

impl fmt::Display for InsufficientMemory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.required == 0 {
            return formatter.write_str("insufficient memory");
        }
        write!(
            formatter,
            "{} bytes are required but {} are available",
            self.required, self.available
        )
    }
}

/// `EngineConfiguration::resolve`: device-free host resolution.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ResolveError {
    /// A configuration control is malformed or outside the model's domain
    /// (served context, method, proposal width, service limits).
    InvalidConfiguration { reason: String },
    Artifact(ArtifactError),
    Unsupported(UnsupportedModel),
}

impl fmt::Display for ResolveError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfiguration { reason } => {
                write!(formatter, "invalid engine configuration: {reason}")
            }
            Self::Artifact(error) => error.fmt(formatter),
            Self::Unsupported(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for ResolveError {}

/// A weight bound (a cap or a device room) below what the load's weights need with its expert bank at its floor: a bound
/// the caller set that no machine meets and no wait clears, so it is never retried, unlike a
/// memory shortage.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightBoundBelowWeights {
    pub bound: magnitude_executor::WeightBound,
    pub needed: u64,
}

impl fmt::Display for WeightBoundBelowWeights {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} is below the {} bytes the load's weights need with its expert bank at its floor",
            self.bound, self.needed
        )
    }
}

pub use magnitude_executor::assessment::PendingPrices;

/// `ResolvedEngineConfiguration::preview`: read-only planning.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PreviewError {
    Unsupported(UnsupportedModel),
    Device(DeviceSelectionError),
    /// A required memory observation failed (Blind). Retryable.
    MemoryObservationUnavailable { reason: String },
    /// The live memory budget cannot hold even the minimum required plan in `store`.
    InsufficientMemory {
        store: StoreIdentity,
        memory: InsufficientMemory,
    },
    /// The weight bound is below the load's least weights. Never retryable.
    WeightBound(WeightBoundBelowWeights),
    /// The plan prices its holdings on this machine's standing figures, which the measurement
    /// job has not stored yet. Retryable once it has.
    PricesPending {
        reason: String,
        pending: PendingPrices,
    },
    /// The plan requires this machine's standing measurements (for example to price a streamed
    /// model larger than device memory), but those measurements could not be obtained.
    PricesUnavailable { reason: String },
    Internal { reason: String },
}

impl fmt::Display for PreviewError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported(error) => error.fmt(formatter),
            Self::Device(error) => error.fmt(formatter),
            Self::InsufficientMemory { store, memory } => {
                write!(formatter, "insufficient memory in {store}: {memory}")
            }
            Self::WeightBound(error) => error.fmt(formatter),
            Self::MemoryObservationUnavailable { reason } => {
                write!(formatter, "memory observation unavailable: {reason}")
            }
            Self::PricesPending { reason, .. } => write!(formatter, "the plan's prices are pending: {reason}"),
            Self::PricesUnavailable { reason } => {
                write!(formatter, "the plan's prices are unavailable: {reason}")
            }
            Self::Internal { reason } => write!(formatter, "internal preview failure: {reason}"),
        }
    }
}

impl From<PreviewError> for LoadError {
    fn from(error: PreviewError) -> Self {
        match error {
            PreviewError::Unsupported(error) => Self::Unsupported(error),
            PreviewError::Device(error) => Self::Device(error),
            PreviewError::MemoryObservationUnavailable { reason } => {
                Self::MemoryObservationUnavailable { reason }
            }
            PreviewError::InsufficientMemory { store, memory } => Self::InsufficientMemory {
                purpose: "execution planning".into(),
                store,
                memory,
            },
            PreviewError::WeightBound(bound) => Self::WeightBound(bound),
            PreviewError::PricesPending { reason, pending } => {
                Self::PricesPending { reason, pending }
            }
            PreviewError::PricesUnavailable { reason } => Self::PricesUnavailable { reason },
            PreviewError::Internal { reason } => Self::Internal { reason },
        }
    }
}

impl std::error::Error for PreviewError {}

/// Constructing a ready engine: worker startup, device resolution, planning,
/// program preparation, allocation and weight import.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum LoadError {
    Artifact(ArtifactError),
    Unsupported(UnsupportedModel),
    Device(DeviceSelectionError),
    /// A startup allocation was not admitted in `store`, one of the stores
    /// the executor's placement charges. Retryable once memory frees.
    InsufficientMemory {
        purpose: String,
        store: StoreIdentity,
        memory: InsufficientMemory,
    },
    MemoryObservationUnavailable { reason: String },
    DeviceLost { reason: String },
    /// The worker ended, or broke the protocol, before it was ready.
    WorkerLost { reason: String },
    /// A configuration control is malformed.
    Configuration { reason: String },
    /// The weight bound is below the load's least weights. Never retryable.
    WeightBound(WeightBoundBelowWeights),
    /// The plan prices its holdings on this machine's standing figures, which the measurement
    /// job has not stored yet. Retryable once it has.
    PricesPending {
        reason: String,
        pending: PendingPrices,
    },
    /// The plan requires this machine's standing measurements, which could not be obtained.
    PricesUnavailable { reason: String },
    Internal { reason: String },
}

impl LoadError {
    pub fn retryable(&self) -> bool {
        matches!(
            self,
            Self::InsufficientMemory { .. }
                | Self::MemoryObservationUnavailable { .. }
                | Self::DeviceLost { .. }
                | Self::WorkerLost { .. }
                | Self::PricesPending { .. }
        )
    }
}

impl fmt::Display for LoadError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Artifact(error) => error.fmt(formatter),
            Self::Unsupported(error) => error.fmt(formatter),
            Self::Device(error) => error.fmt(formatter),
            Self::InsufficientMemory {
                purpose,
                store,
                memory,
            } => write!(formatter, "{purpose} in {store}: {memory}"),
            Self::MemoryObservationUnavailable { reason } => {
                write!(formatter, "memory observation unavailable: {reason}")
            }
            Self::DeviceLost { reason } => write!(formatter, "device lost: {reason}"),
            Self::WorkerLost { reason } => write!(formatter, "worker lost during load: {reason}"),
            Self::Configuration { reason } => write!(formatter, "invalid engine configuration: {reason}"),
            Self::WeightBound(error) => error.fmt(formatter),
            Self::PricesPending { reason, .. } => write!(formatter, "the plan's prices are pending: {reason}"),
            Self::PricesUnavailable { reason } => {
                write!(formatter, "the plan's prices are unavailable: {reason}")
            }
            Self::Internal { reason } => write!(formatter, "internal load failure: {reason}"),
        }
    }
}

impl std::error::Error for LoadError {}

impl From<ResolveError> for LoadError {
    fn from(error: ResolveError) -> Self {
        match error {
            ResolveError::InvalidConfiguration { reason } => Self::Configuration { reason },
            ResolveError::Artifact(error) => Self::Artifact(error),
            ResolveError::Unsupported(error) => Self::Unsupported(error),
        }
    }
}

/// One request's outcome other than normal completion. Exactly one terminal
/// outcome reaches the host per admitted request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum RequestError {
    /// Malformed or unsupported request controls.
    InvalidRequest { reason: String },
    /// The prepared input exceeds the loaded context.
    ContextLengthExceeded { required: u64, limit: u64 },
    /// A claim could not be satisfied after the release order. Retryable.
    InsufficientMemory(InsufficientMemory),
    /// The request's context needs more memory than the loaded model can
    /// ever give it, with nothing else left to free: not retryable as is.
    ContextExceedsMemory(InsufficientMemory),
    /// A required memory observation failed (Blind). Retryable.
    MemoryObservationUnavailable { reason: String },
    /// The model is no longer loaded.
    ModelUnloaded { cause: UnloadCause },
    /// The device cannot provision another request's numerical state. Retryable.
    Overloaded,
    /// The device or driver failed during execution.
    DeviceLost { reason: String },
    /// Weights the request's steps read from the model file during
    /// execution (a streamed table's rows) could not be read. Other
    /// requests continue. Retryable.
    WeightReadFailed { reason: String },
    /// The caller cancelled.
    Cancelled,
    /// The worker ended before the request's terminal outcome.
    WorkerLost { reason: String },
    /// An engine invariant failed.
    Internal { reason: String },
}

impl RequestError {
    pub fn retryable(&self) -> bool {
        matches!(
            self,
            Self::InsufficientMemory(_)
                | Self::MemoryObservationUnavailable { .. }
                | Self::ModelUnloaded {
                    cause: UnloadCause::MemoryPressure
                }
                | Self::Overloaded
                | Self::DeviceLost { .. }
                | Self::WeightReadFailed { .. }
                | Self::WorkerLost { .. }
        )
    }

    pub(crate) fn internal(reason: impl Into<String>) -> Self {
        Self::Internal {
            reason: reason.into(),
        }
    }
}

impl fmt::Display for RequestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRequest { reason } => write!(formatter, "invalid request: {reason}"),
            Self::ContextLengthExceeded { required, limit } => write!(
                formatter,
                "the input requires {required} tokens but the loaded context is {limit}"
            ),
            Self::InsufficientMemory(memory) => memory.fmt(formatter),
            Self::ContextExceedsMemory(memory) => write!(
                formatter,
                "the request's context needs {} bytes of memory, past the {} the loaded model can give it",
                memory.required, memory.available
            ),
            Self::MemoryObservationUnavailable { reason } => {
                write!(formatter, "memory observation unavailable: {reason}")
            }
            Self::ModelUnloaded { cause } => write!(formatter, "model unloaded: {cause}"),
            Self::Overloaded => formatter.write_str("the engine's request capacity is exhausted"),
            Self::DeviceLost { reason } => write!(formatter, "device lost: {reason}"),
            Self::WeightReadFailed { reason } => {
                write!(formatter, "model weights could not be read: {reason}")
            }
            Self::Cancelled => formatter.write_str("request cancelled"),
            Self::WorkerLost { reason } => write!(formatter, "worker lost: {reason}"),
            Self::Internal { reason } => write!(formatter, "internal engine failure: {reason}"),
        }
    }
}

impl std::error::Error for RequestError {}

impl From<magnitude_scheduler::owner::AdmissionError> for RequestError {
    fn from(error: magnitude_scheduler::owner::AdmissionError) -> Self {
        use magnitude_scheduler::{owner::AdmissionError, publication::ModelUnloadCause};
        match error {
            AdmissionError::ModelUnloaded {
                cause: ModelUnloadCause::MemoryPressure,
            } => Self::ModelUnloaded {
                cause: UnloadCause::MemoryPressure,
            },
            AdmissionError::Refused(error) => error.into(),
        }
    }
}

impl From<magnitude_scheduler::publication::RequestError> for RequestError {
    fn from(error: magnitude_scheduler::publication::RequestError) -> Self {
        use magnitude_executor::DeviceError;
        use magnitude_scheduler::publication::{
            CapacityResource, ModelUnloadCause, RequestError as Scheduled,
        };
        match error {
            Scheduled::Input(reason) => Self::InvalidRequest { reason },
            Scheduled::State(magnitude_state::Error::Capacity {
                required,
                available_bytes,
            }) => Self::InsufficientMemory(InsufficientMemory {
                required,
                available: available_bytes,
            }),
            Scheduled::State(error) => Self::internal(error.to_string()),
            Scheduled::Capacity(capacity) => match capacity.resource {
                CapacityResource::Execution(resource) => match resource.measure() {
                    magnitude_executor::ResourceMeasure::Bytes => {
                        Self::InsufficientMemory(InsufficientMemory {
                            required: capacity.required,
                            available: capacity.available,
                        })
                    }
                    magnitude_executor::ResourceMeasure::Count { .. } => Self::Overloaded,
                },
                CapacityResource::LiveSequence
                | CapacityResource::SubmittedSuccessor
                | CapacityResource::BranchCheckpoint
                | CapacityResource::RetainedPrefix
                | CapacityResource::RetainedMethodFeature
                | CapacityResource::RetainedMediaFeature => Self::Overloaded,
            },
            Scheduled::ContextExceedsMemory { required, available } => {
                Self::ContextExceedsMemory(InsufficientMemory { required, available })
            }
            Scheduled::Device(DeviceError::Lost(reason)) => Self::DeviceLost { reason },
            Scheduled::Device(error) => Self::DeviceLost {
                reason: error.to_string(),
            },
            Scheduled::Invariant(error) => Self::internal(error.to_string()),
            Scheduled::WeightRead(error) => Self::WeightReadFailed {
                reason: error.detail,
            },
            Scheduled::WorkerClosed => Self::WorkerLost {
                reason: "the execution owner closed the request's stream".into(),
            },
            Scheduled::ModelUnloaded {
                cause: ModelUnloadCause::MemoryPressure,
            } => Self::ModelUnloaded {
                cause: UnloadCause::MemoryPressure,
            },
        }
    }
}

/// Why an execution owner stopped: the classified failure it terminated
/// every live request with. A device failure keeps its meaning (as it does
/// for those requests); anything else is an engine invariant.
impl From<&magnitude_scheduler::publication::RequestError> for UnloadCause {
    fn from(error: &magnitude_scheduler::publication::RequestError) -> Self {
        use magnitude_executor::DeviceError;
        use magnitude_scheduler::publication::RequestError as Scheduled;
        match error {
            Scheduled::Device(DeviceError::Lost(reason)) => Self::DeviceLost {
                reason: reason.clone(),
            },
            Scheduled::Device(error) => Self::DeviceLost {
                reason: error.to_string(),
            },
            other => Self::Internal {
                reason: other.to_string(),
            },
        }
    }
}

/// The persistent store identity where `executor` places its device-only
/// allocations (`StoreIdentity::DeviceMemory` on discrete GPUs,
/// `StoreIdentity::HostRam` on unified/CPU executors).
pub(crate) fn device_allocation_store(
    topology: &seismic::DeviceTopology,
    executor: &seismic::Executor,
) -> StoreIdentity {
    if magnitude_executor::platform::is_unified_host(topology, executor) {
        return StoreIdentity::HostRam;
    }
    executor
        .paths(seismic::Contract::DeviceOnly)
        .first()
        .and_then(|id| topology.access_path(*id))
        .and_then(|path| topology.store_identity(path.store()))
        .unwrap_or(StoreIdentity::HostRam)
}

/// Planner rejections of a recognized, validated definition on a known
/// `(topology, executor)`: preserves the exact limiting store identity
/// (`StoreIdentity::HostRam` for host staging / unified memory, or
/// `StoreIdentity::DeviceMemory` for discrete GPU VRAM).
pub(crate) fn classify_plan_on(
    error: PlanError,
    topology: &seismic::DeviceTopology,
    executor: &seismic::Executor,
) -> PlanOutcome {
    classify_plan_for(
        error,
        executor.backend(),
        device_allocation_store(topology, executor),
    )
}

/// Planner rejections of a recognized, validated definition are properties
/// of the material on this execution path: a form, operator, scale or
/// layout the backend's planner does not execute. The others are arithmetic
/// or resource failures of the engine itself.
pub(crate) fn classify_plan(error: PlanError, backend: seismic::BackendName) -> PlanOutcome {
    classify_plan_for(error, backend, StoreIdentity::HostRam)
}

pub(crate) fn classify_plan_for(
    error: PlanError,
    backend: seismic::BackendName,
    device_store: StoreIdentity,
) -> PlanOutcome {
    let unsupported = |detail: &dyn fmt::Display| {
        PlanOutcome::Unsupported(UnsupportedModel::reason(
            UnsupportedReason::Backend {
                backend: backend.as_str().to_owned(),
            },
            format!("unsupported on the {} backend: {detail}", backend.as_str()),
        ))
    };
    match error {
        PlanError::Unsupported(feature) => unsupported(&feature),
        error @ (PlanError::InvalidDefinition(_)
        | PlanError::Topology(_)
        | PlanError::UnsupportedOperator { .. }
        | PlanError::Deferred(_)
        | PlanError::UnportedScale(_)
        | PlanError::Unstreamed(_)) => unsupported(&error),
        PlanError::WeightBound { bound, needed } => PlanOutcome::WeightBound(WeightBoundBelowWeights { bound, needed }),
        PlanError::Pending(pending) => PlanOutcome::PricesPending(pending),
        PlanError::Unavailable(reason) => PlanOutcome::PricesUnavailable(reason),
        PlanError::KernelDomain(violation) => PlanOutcome::Unsupported(kernel_domain(
            violation.backend.as_str(),
            violation.entry,
            violation.elements,
            violation.statics,
        )),
        PlanError::Resource(capacity)
            if matches!(
                capacity.resource,
                magnitude_executor::ResourceKind::DeviceMemory
                    | magnitude_executor::ResourceKind::HostStaging
            ) =>
        {
            let store = match capacity.resource {
                magnitude_executor::ResourceKind::HostStaging => StoreIdentity::HostRam,
                magnitude_executor::ResourceKind::DeviceMemory => device_store,
                _ => unreachable!("matched DeviceMemory or HostStaging"),
            };
            PlanOutcome::InsufficientMemory {
                store,
                memory: InsufficientMemory {
                    required: capacity.required,
                    available: capacity.available,
                },
            }
        }
        error @ (PlanError::Arithmetic(_)
        | PlanError::ResourcePlanning(_)
        | PlanError::Resource(_)) => PlanOutcome::Internal(error.to_string()),
    }
}

/// A graph construction failure: a kernel call outside its kernel's domain
/// is a property of the model on this backend; any other failure is an
/// engine defect.
pub(crate) fn classify_graph(error: GraphError) -> PlanOutcome {
    match error {
        GraphError::KernelDomain(violation) => PlanOutcome::Unsupported(kernel_domain(
            violation.backend.as_str(),
            violation.entry,
            violation.elements,
            violation.statics,
        )),
        GraphError::Invalid(reason) => PlanOutcome::Internal(reason),
    }
}

/// A program preparation failure: the load-side twin of [`classify_graph`],
/// classifying a kernel call outside its kernel's domain as the same value.
pub(crate) fn classify_catalog(error: CatalogError) -> PlanOutcome {
    match error.failure {
        CatalogFailure::KernelDomain {
            entry,
            elements,
            statics,
        } => PlanOutcome::Unsupported(kernel_domain(
            error.backend.as_str(),
            entry,
            elements,
            statics,
        )),
        // A load that stops unprepared is taken as its own outcome before
        // any failure is classified; one that reaches here was not asked for.
        CatalogFailure::Preparation { .. }
        | CatalogFailure::Tuning { .. }
        | CatalogFailure::Qualification { .. }
        | CatalogFailure::Unprepared { .. } => PlanOutcome::Internal(error.to_string()),
    }
}

/// A kernel call of the model's program with statics or bound elements outside
/// the kernel's domain on the backend: no configuration executes them.
fn kernel_domain(
    backend: &str,
    entry: &str,
    elements: Vec<(String, String)>,
    statics: Vec<(String, u64)>,
) -> UnsupportedModel {
    let reason = UnsupportedReason::KernelDomain {
        backend: backend.to_owned(),
        entry: entry.to_owned(),
        elements,
        statics,
    };
    let detail = format!("no admissible configuration for {reason}");
    UnsupportedModel::reason(reason, detail)
}

pub(crate) enum PlanOutcome {
    Unsupported(UnsupportedModel),
    /// The live memory budget cannot hold the planned form in `store`.
    InsufficientMemory {
        store: StoreIdentity,
        memory: InsufficientMemory,
    },
    /// The caller's weight bound is below the load's least weights: no
    /// property of the model or the backend.
    WeightBound(WeightBoundBelowWeights),
    PricesPending(PendingPrices),
    PricesUnavailable(String),
    Internal(String),
}

/// Classify a platform failure during device selection or opening.
pub(crate) enum PlatformOutcome {
    Device(DeviceSelectionError),
    MemoryObservationUnavailable(String),
    Unsupported(UnsupportedModel),
    DeviceLost(String),
    Internal(String),
}

pub(crate) fn classify_platform(error: PlatformError) -> PlatformOutcome {
    match error {
        PlatformError::Selection(error) => PlatformOutcome::Device(error.into()),
        PlatformError::Resolve(error) => PlatformOutcome::Device(error.into()),
        PlatformError::Memory(MemoryPolicyError::Observation(error)) => {
            PlatformOutcome::MemoryObservationUnavailable(error.to_string())
        }
        PlatformError::Policy { path, outcome } => {
            PlatformOutcome::Unsupported(UnsupportedModel::reason(
                UnsupportedReason::Backend {
                    backend: path.to_string(),
                },
                format!("unsupported on the {path} backend: {outcome}"),
            ))
        }
        PlatformError::Open(seismic::OpenError::Backend(seismic::TargetError::DeviceLost(reason))) => {
            PlatformOutcome::DeviceLost(reason)
        }
        error @ (PlatformError::Memory(_)
        | PlatformError::Open(_)
        | PlatformError::Qualification(_)
        | PlatformError::Records(_)) => PlatformOutcome::Internal(error.to_string()),
    }
}

impl From<PlatformOutcome> for PreviewError {
    fn from(outcome: PlatformOutcome) -> Self {
        match outcome {
            PlatformOutcome::Device(error) => Self::Device(error),
            PlatformOutcome::MemoryObservationUnavailable(reason) => {
                Self::MemoryObservationUnavailable { reason }
            }
            PlatformOutcome::Unsupported(error) => Self::Unsupported(error),
            PlatformOutcome::DeviceLost(reason) | PlatformOutcome::Internal(reason) => {
                Self::Internal { reason }
            }
        }
    }
}

impl From<PlatformOutcome> for LoadError {
    fn from(outcome: PlatformOutcome) -> Self {
        match outcome {
            PlatformOutcome::Device(error) => Self::Device(error),
            PlatformOutcome::MemoryObservationUnavailable(reason) => {
                Self::MemoryObservationUnavailable { reason }
            }
            PlatformOutcome::Unsupported(error) => Self::Unsupported(error),
            PlatformOutcome::DeviceLost(reason) => Self::DeviceLost { reason },
            PlatformOutcome::Internal(reason) => Self::Internal { reason },
        }
    }
}

impl From<PlanOutcome> for PreviewError {
    fn from(outcome: PlanOutcome) -> Self {
        match outcome {
            PlanOutcome::Unsupported(error) => Self::Unsupported(error),
            PlanOutcome::InsufficientMemory { store, memory } => {
                Self::InsufficientMemory { store, memory }
            }
            PlanOutcome::WeightBound(error) => Self::WeightBound(error),
            PlanOutcome::PricesPending(pending) => Self::PricesPending {
                reason: pending.to_string(),
                pending,
            },
            PlanOutcome::PricesUnavailable(reason) => Self::PricesUnavailable { reason },
            PlanOutcome::Internal(reason) => Self::Internal { reason },
        }
    }
}

impl From<PlanOutcome> for LoadError {
    fn from(outcome: PlanOutcome) -> Self {
        match outcome {
            PlanOutcome::Unsupported(error) => Self::Unsupported(error),
            PlanOutcome::InsufficientMemory { store, memory } => Self::InsufficientMemory {
                purpose: "execution planning".into(),
                store,
                memory,
            },
            PlanOutcome::WeightBound(error) => Self::WeightBound(error),
            PlanOutcome::PricesPending(pending) => Self::PricesPending {
                reason: pending.to_string(),
                pending,
            },
            PlanOutcome::PricesUnavailable(reason) => Self::PricesUnavailable { reason },
            PlanOutcome::Internal(reason) => Self::Internal { reason },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_executor::{DeviceError, InvariantError};
    use magnitude_scheduler::{owner::AdmissionError, publication::RequestError as Scheduled};

    /// A weight bound below the load's least weights reaches preview and load as the typed,
    /// never-retried refusal it is, both numbers kept, not a memory shortage or a string.
    #[test]
    fn a_weight_cap_below_the_least_weights_stays_typed_and_unretried() {
        let cap = || PlanError::WeightBound { bound: magnitude_executor::WeightBound::Cap(2_100_000_000), needed: 2_130_136_892 };
        let typed = WeightBoundBelowWeights { bound: magnitude_executor::WeightBound::Cap(2_100_000_000), needed: 2_130_136_892 };
        let preview = PreviewError::from(classify_plan(cap(), seismic::BackendName::Metal));
        assert_eq!(preview, PreviewError::WeightBound(typed));
        let load = LoadError::from(classify_plan(cap(), seismic::BackendName::Metal));
        assert_eq!(load, LoadError::WeightBound(typed));
        assert!(!load.retryable());
        assert!(load.to_string().contains("2100000000") && load.to_string().contains("2130136892"));
    }

    /// A `PlanError::Resource` on device or host memory surfaces as typed
    /// `InsufficientMemory` in both preview and load, preserving which store
    /// ran short (`HostRam` vs discrete `DeviceMemory`), never hardcoding
    /// `HostRam` or collapsing to `Internal` / `Unsupported`.
    #[test]
    fn memory_capacity_plan_error_classifies_as_insufficient_memory() {
        let discrete_vram = StoreIdentity::DeviceMemory(seismic::PhysicalIdentity::Uuid([7; 16]));
        for (resource, backend, device_store, expected_store) in [
            (
                magnitude_executor::ResourceKind::DeviceMemory,
                seismic::BackendName::Metal,
                StoreIdentity::HostRam,
                StoreIdentity::HostRam,
            ),
            (
                magnitude_executor::ResourceKind::DeviceMemory,
                seismic::BackendName::Cuda,
                discrete_vram.clone(),
                discrete_vram.clone(),
            ),
            (
                magnitude_executor::ResourceKind::HostStaging,
                seismic::BackendName::Cuda,
                discrete_vram,
                StoreIdentity::HostRam,
            ),
        ] {
            let cap = PlanError::Resource(magnitude_executor::CapacityError::new(
                resource,
                10_000,
                4_000,
            ));
            let expected = InsufficientMemory { required: 10_000, available: 4_000 };
            let preview = PreviewError::from(classify_plan_for(cap.clone(), backend, device_store.clone()));
            assert_eq!(
                preview,
                PreviewError::InsufficientMemory {
                    store: expected_store.clone(),
                    memory: expected,
                }
            );
            let load_from_preview = LoadError::from(preview);
            assert_eq!(
                load_from_preview,
                LoadError::InsufficientMemory {
                    purpose: "execution planning".into(),
                    store: expected_store.clone(),
                    memory: expected,
                }
            );
            let load = LoadError::from(classify_plan_for(cap, backend, device_store));
            assert_eq!(
                load,
                LoadError::InsufficientMemory {
                    purpose: "execution planning".into(),
                    store: expected_store,
                    memory: expected,
                }
            );
        }
    }

    /// Issue #904: unified-host GPUs with a DXGI/DRM dedicated carve-out on
    /// `DeviceOnly` Path 0 (Windows Intel Arc iGPU 128 MiB compatibility
    /// carve-out, Adreno X2-90, AMD APUs, RTX Spark N1X) must report
    /// `StoreIdentity::HostRam` ("system memory") rather than
    /// `StoreIdentity::DeviceMemory` ("GPU memory (VRAM)"), while discrete GPUs
    /// continue reporting `StoreIdentity::DeviceMemory`.
    #[test]
    fn device_allocation_store_maps_unified_carveout_igpus_to_host_ram_and_keeps_discrete_vram() {
        use seismic::fixtures::recorded;

        let cap = || {
            PlanError::Resource(magnitude_executor::CapacityError::new(
                magnitude_executor::ResourceKind::DeviceMemory,
                5_300_000_000,
                4_300_000_000,
            ))
        };

        for (name, topology, backend) in [
            ("lunar_lake_windows", recorded::lunar_lake_windows(), seismic::BackendName::Vulkan),
            ("adreno_x2_90_windows", seismic::fixtures::topology(&seismic::fixtures::adreno_x2_90_windows()), seismic::BackendName::Vulkan),
            ("ryzen_7530u_windows", recorded::ryzen_7530u_windows(), seismic::BackendName::Vulkan),
            ("radeon_780m_windows", recorded::radeon_780m_windows(), seismic::BackendName::Vulkan),
            ("strix_halo_windows", recorded::strix_halo_windows(), seismic::BackendName::Vulkan),
            ("rtx_spark_n1x_windows", recorded::rtx_spark_n1x_windows(), seismic::BackendName::Cuda),
        ] {
            let executor = topology
                .executors()
                .iter()
                .find(|exec| exec.backend() == backend)
                .unwrap_or_else(|| panic!("{name} has {backend:?} executor"));
            assert_eq!(
                device_allocation_store(&topology, executor),
                StoreIdentity::HostRam,
                "{name}: unified GPU with dedicated carve-out must report HostRam, not DeviceMemory"
            );
            assert!(
                matches!(
                    classify_plan_on(cap(), &topology, executor),
                    PlanOutcome::InsufficientMemory {
                        store: StoreIdentity::HostRam,
                        memory: InsufficientMemory { required: 5_300_000_000, available: 4_300_000_000 },
                    }
                ),
                "{name}: classify_plan_on must report HostRam on unified GPU shortage"
            );
        }

        let discrete = recorded::rtx3090();
        for backend in [seismic::BackendName::Cuda, seismic::BackendName::Vulkan] {
            let executor = discrete
                .executors()
                .iter()
                .find(|exec| exec.backend() == backend)
                .unwrap_or_else(|| panic!("rtx3090 has {backend:?} executor"));
            assert!(
                matches!(
                    device_allocation_store(&discrete, executor),
                    StoreIdentity::DeviceMemory(_)
                ),
                "discrete rtx3090 {backend:?} must report DeviceMemory"
            );
            assert!(
                matches!(
                    classify_plan_on(cap(), &discrete, executor),
                    PlanOutcome::InsufficientMemory {
                        store: StoreIdentity::DeviceMemory(_),
                        ..
                    }
                ),
                "discrete rtx3090 {backend:?} classify_plan_on must preserve DeviceMemory"
            );
        }
    }

    /// A failed execution owner keeps its classified failure: a device loss
    /// behind it unloads the model and refuses later admissions as device
    /// loss, not as an engine invariant.
    #[test]
    fn owner_failures_keep_device_loss() {
        let lost = Scheduled::Device(DeviceError::Lost("command buffer error".into()));
        assert_eq!(
            UnloadCause::from(&lost),
            UnloadCause::DeviceLost {
                reason: "command buffer error".into()
            }
        );
        assert_eq!(
            RequestError::from(AdmissionError::Refused(lost)),
            RequestError::DeviceLost {
                reason: "command buffer error".into()
            }
        );
        let execution = Scheduled::Device(DeviceError::Execution("fault".into()));
        assert!(matches!(
            UnloadCause::from(&execution),
            UnloadCause::DeviceLost { .. }
        ));
        let invariant = Scheduled::Invariant(InvariantError {
            context: "service worker",
            detail: "broken".into(),
        });
        assert_eq!(
            UnloadCause::from(&invariant),
            UnloadCause::Internal {
                reason: "service worker: broken".into()
            }
        );

        // A device-memory capacity refusal from submission (`AllocationCapacity`)
        // must surface as `InsufficientMemory`, never `DeviceLost`.
        let capacity = Scheduled::Capacity(magnitude_scheduler::publication::ServiceCapacityError {
            resource: magnitude_scheduler::publication::CapacityResource::Execution(
                magnitude_executor::ResourceKind::DeviceMemory,
            ),
            required: 40_370_176,
            available: 34_000_000,
        });
        assert_eq!(
            RequestError::from(capacity),
            RequestError::InsufficientMemory(InsufficientMemory {
                required: 40_370_176,
                available: 34_000_000,
            })
        );
    }

    /// Unavailable standing measurements surface as typed `PricesUnavailable`
    /// carrying the underlying measurement failure reason, never opaque `Internal`.
    #[test]
    fn unavailable_prices_surface_as_typed_non_retryable_error() {
        let reason = "measuring it ended 2 measurement jobs (last failure: hung after 250s)";
        let preview = PreviewError::from(classify_plan(
            PlanError::Unavailable(reason.into()),
            seismic::BackendName::Cuda,
        ));
        assert_eq!(
            preview,
            PreviewError::PricesUnavailable {
                reason: reason.into()
            }
        );
        assert!(preview.to_string().contains(reason), "{preview}");
        let load = LoadError::from(preview);
        assert_eq!(
            load,
            LoadError::PricesUnavailable {
                reason: reason.into()
            }
        );
        assert!(!load.retryable());
        assert!(load.to_string().contains(reason), "{load}");
    }

    /// A `TargetError::DeviceLost` while opening a Vulkan device (e.g.
    /// unrecovered post-TDR `vkQueueSubmit2: The logical device has been lost`)
    /// surfaces as retryable `LoadError::DeviceLost`, never opaque `Internal`.
    #[test]
    fn platform_open_device_lost_surfaces_as_retryable_device_lost() {
        let reason = "opening the Vulkan device failed: device lost: vkQueueSubmit2: The logical device has been lost.";
        let error = LoadError::from(classify_platform(PlatformError::Open(
            seismic::OpenError::Backend(seismic::TargetError::DeviceLost(reason.into())),
        )));
        assert_eq!(
            error,
            LoadError::DeviceLost {
                reason: reason.into()
            }
        );
        assert!(error.retryable());
    }

    /// Regression for #516: non-byte execution capacities (`Output`, `Workspace`,
    /// `StateRows`, `RecurrentBanks`, `Feature`) must classify as `Overloaded`,
    /// never as `InsufficientMemory` (which formats counts as `"bytes"`).
    #[test]
    fn non_byte_execution_capacity_never_formats_as_bytes() {
        use magnitude_executor::ResourceKind;
        use magnitude_scheduler::publication::{CapacityResource, ServiceCapacityError};

        for resource in [
            ResourceKind::Output,
            ResourceKind::Workspace,
            ResourceKind::StateRows,
            ResourceKind::RecurrentBanks,
            ResourceKind::Feature,
        ] {
            let scheduled = Scheduled::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(resource),
                required: 2,
                available: 1,
            });
            let error = RequestError::from(scheduled);
            assert_eq!(
                error,
                RequestError::Overloaded,
                "{resource:?} capacity refusal must map to Overloaded, not InsufficientMemory (got: {error})"
            );
            assert!(
                !error.to_string().contains("bytes"),
                "{resource:?} display must never claim bytes: {error}"
            );
        }

        // Byte-measured memory capacities still surface as `InsufficientMemory`.
        for resource in [
            ResourceKind::DeviceMemory,
            ResourceKind::HostStaging,
            ResourceKind::RequestState,
        ] {
            let scheduled = Scheduled::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(resource),
                required: 12_701_536_596,
                available: 10_595_991_552,
            });
            assert_eq!(
                RequestError::from(scheduled),
                RequestError::InsufficientMemory(InsufficientMemory {
                    required: 12_701_536_596,
                    available: 10_595_991_552,
                })
            );
        }

        // Unsized byte-measured memory refusals (`required == 0`) must still
        // map to `InsufficientMemory` (formatting as `"insufficient memory"`,
        // never `"0 bytes"` and never `"request capacity is exhausted"` / `Overloaded`).
        for resource in [
            ResourceKind::DeviceMemory,
            ResourceKind::HostStaging,
            ResourceKind::RequestState,
        ] {
            let unsized_cap = Scheduled::Capacity(ServiceCapacityError {
                resource: CapacityResource::Execution(resource),
                required: 0,
                available: 0,
            });
            let error = RequestError::from(unsized_cap);
            assert_eq!(
                error,
                RequestError::InsufficientMemory(InsufficientMemory {
                    required: 0,
                    available: 0,
                }),
                "unsized {resource:?} refusal must map to InsufficientMemory, not Overloaded (got: {error})"
            );
            assert_eq!(error.to_string(), "insufficient memory");
            assert!(error.retryable());
        }

        // Unsized state memory capacity refusal (`required == 0`) also maps to
        // `InsufficientMemory`, never `Overloaded`.
        let unsized_state = Scheduled::State(magnitude_state::Error::Capacity {
            required: 0,
            available_bytes: 0,
        });
        let state_err = RequestError::from(unsized_state);
        assert_eq!(
            state_err,
            RequestError::InsufficientMemory(InsufficientMemory {
                required: 0,
                available: 0,
            })
        );
        assert_eq!(state_err.to_string(), "insufficient memory");
        assert!(state_err.retryable());
    }
}
