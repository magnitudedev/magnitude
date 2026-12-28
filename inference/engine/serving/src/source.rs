//! What protocol handlers need from the models they serve (integration spec
//! §8.2). Handlers are router-independent: they name a model and receive
//! either a generation binding (which may load the model and holds its
//! release guard) or its host chat semantics (which never lease or load).
//! The CLI serves one in-process engine; the service resolves canonical models,
//! ensures instances and leases them. Tests serve scripted models.
use crate::error::ServingError;
use crate::sampling::SamplingDefaults;
use futures_util::future::BoxFuture;
use magnitude_chat::{
    output::{Completion, OutputEvent, Progress, TimingSnapshot},
    ChatInput, GenerationRequest,
};
use magnitude_engine::chat::{AppliedTemplate, ModelProperties};
use serde::Serialize;
use std::sync::Arc;
use utoipa::ToSchema;
use tokio::sync::mpsc;

/// Where a model load is. The service's model instance status names the same stages.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum ModelLoadStage {
    /// Waiting for memory admission.
    Queued,
    /// Resolving, planning and opening the device.
    Preparing,
    /// Compiling baseline kernels for the device; only a cold load enters it.
    Compiling,
    /// Tuning kernels for the device; only a load that tunes enters it.
    Optimizing,
    /// Loading/qualifying compiled programs and planning execution graphs.
    Initializing,
    LoadingWeights,
    /// State allocation, warm-up and readiness verification.
    Finalizing,
}

/// Selected optional tuning work, not a fixed sequence of global phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, ToSchema)]
#[serde(rename_all = "snake_case")]
pub enum KernelTuningOperation {
    Discovery,
    Form,
    Measure,
    Promote,
    Confirm,
}

#[derive(Debug, Clone, PartialEq, Serialize, ToSchema)]
pub struct KernelTuningWork {
    pub entry: String,
    pub operation: KernelTuningOperation,
}

/// Exact stage observations; budget time is not configuration completion.
#[derive(Debug, Clone, PartialEq, Serialize, ToSchema)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ModelLoadDetails {
    Compiling {
        compiled_programs: u64,
        total_programs: u64,
    },
    Tuning {
        elapsed_ms: u64,
        budget_ms: u64,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        work: Option<KernelTuningWork>,
        measured_configurations: u64,
        formed_programs: u64,
    },
    Weights {
        completed_bytes: u64,
        total_bytes: u64,
    },
}

/// A model load's stage and completed fraction in `[0, 1]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelLoadProgress {
    pub stage: ModelLoadStage,
    pub fraction: f32,
    pub details: Option<ModelLoadDetails>,
}

/// Observes model loading.
pub type LoadProgress = Arc<dyn Fn(ModelLoadProgress) + Send + Sync>;

/// How a caller names the model it wants to reach.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelLookup<'a> {
    /// Inference protocol request: explicit canonical/legacy model IDs resolve
    /// strictly; omitted, empty, or non-canonical names resolve to the active
    /// model (currently loaded/loading, or sole servable installed model).
    Inference(Option<&'a str>),
    /// Explicit identity lookup (properties, template application): must match
    /// a canonical or legacy model ID strictly and never fall back.
    Exact(&'a str),
}

/// One bound model generation paired with the canonical model ID serving it
/// and its configured per-model sampling defaults.
pub struct BoundInvocation {
    pub model: String,
    pub invocation: Box<dyn ModelInvocation>,
    pub sampling_defaults: SamplingDefaults,
}

/// Normalize a protocol `model` field: trim whitespace and treat empty values as omitted.
pub(crate) fn normalize_model(model: Option<String>) -> Option<String> {
    model.and_then(|value| {
        let trimmed = value.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_owned())
    })
}

/// The models a router serves.
pub trait ServedModels: Send + Sync + 'static {
    /// Bind a generation to the model `model` names (or the active model when
    /// omitted or non-canonical), loading it if the source manages residency.
    /// The binding is to one exact model generation and releases its guard when
    /// the returned invocation (and every generation it started) ends.
    fn invoke(
        &self,
        model: Option<&str>,
        progress: Option<LoadProgress>,
    ) -> BoxFuture<'_, Result<BoundInvocation, ServingError>>;

    /// The model's host chat semantics for operations that never lease or
    /// load: counting, template application, properties.
    fn host(&self, lookup: ModelLookup<'_>) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>>;
}

/// One bound model generation.
pub trait ModelInvocation: Send {
    /// Start generating. Dropping the returned stream cancels the request.
    fn generate(self: Box<Self>, request: GenerationRequest) -> GenerationStream;
}

/// Chat semantics that run on the host alone, with the same rendering and
/// tokenization as generation.
pub trait HostChat: Send + Sync {
    /// Input tokens the rendered request occupies, including expanded media.
    fn count(&self, input: &ChatInput) -> Result<u64, ServingError>;
    fn apply_template(&self, input: &ChatInput) -> Result<AppliedTemplate, ServingError>;
    fn properties(&self) -> Result<ModelProperties, ServingError>;
}

/// A request's lifecycle as the engine reports it. `Admitted` precedes all
/// output; exactly one of `Completed` and `Failed` ends the stream.
#[derive(Clone, Debug)]
pub enum GenerationEvent {
    Progress(Progress),
    Admitted {
        prompt_tokens: u64,
    },
    Output {
        event: OutputEvent,
        snapshot: Option<TimingSnapshot>,
    },
    Completed(Completion),
    Failed(ServingError),
}

/// The receiving end of one generation. Dropping it cancels the request.
pub struct GenerationStream {
    events: mpsc::Receiver<GenerationEvent>,
}

impl GenerationStream {
    pub fn new(events: mpsc::Receiver<GenerationEvent>) -> Self {
        Self { events }
    }

    /// The next event; `None` only after a terminal event.
    pub async fn next(&mut self) -> Option<GenerationEvent> {
        self.events.recv().await
    }
}
