//! The one implementation of the inference protocols: OpenAI Chat
//! Completions, OpenAI Responses (HTTP, SSE and WebSocket) and Anthropic
//! Messages with `count_tokens` (integration spec §8.2). Handlers are
//! router-independent and reach models only through [`ServedModels`]; the
//! service and the standalone engine each mount [`router`] with their own
//! source.
#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

pub mod anthropic;
pub mod chat;
pub mod engine;
pub mod error;
mod media;
pub mod mongrelkv;
pub mod properties;
pub mod responses;
pub mod sampling;
pub mod source;
mod wire;
#[cfg(test)]
mod tests;

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// Maximum silence between protocol events on a committed stream.
///
/// Transport-level SSE comments (`:\n\n`) are discarded by OpenAI and
/// Anthropic SDK parsers and WebSockets have no SSE layer, so clients with
/// application-level chunk watchdogs (such as Codex at 300 s or Hermes at
/// 900 s) drop a long prefill or compaction unless a valid protocol event
/// arrives periodically.
pub(crate) const STREAM_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(30);

use axum::Router;
use axum::body::Body;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::HeaderMap;
use axum::middleware::{self, Next};
use axum::response::Response;
use axum::routing::{get, post};
use futures_util::StreamExt;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

pub use error::{ApiError, ApiErrorBody, ErrorResponse, ModelUnavailable, ServingError};
pub use media::MAX_HTTP_BODY_BYTES;
pub use mongrelkv::MongrelKvRequest;
pub use sampling::{PreparedGenerationRequest, SamplingDefaults};
pub use source::{
    BoundInvocation, GenerationEvent, GenerationStream, HostChat, LoadProgress, ModelInvocation,
    ModelLoadProgress, ModelLoadStage, ModelLookup, ServedModels,
};

/// Protocol handler state: the model source, response identities, MongrelKV
/// policy, and shutdown signal.
#[derive(Clone)]
pub struct Serving {
    models: Arc<dyn ServedModels>,
    next_id: Arc<AtomicU64>,
    shutdown: Option<tokio::sync::watch::Receiver<bool>>,
    mongrel_kv: Arc<magnitude_engine::mongrelkv::MongrelKvConfig>,
}

impl Serving {
    pub fn new(models: Arc<dyn ServedModels>) -> Self {
        Self {
            models,
            next_id: Arc::new(AtomicU64::new(1)),
            shutdown: None,
            mongrel_kv: Arc::new(magnitude_engine::mongrelkv::MongrelKvConfig::disabled()),
        }
    }

    #[must_use]
    pub fn with_shutdown(mut self, shutdown: tokio::sync::watch::Receiver<bool>) -> Self {
        self.shutdown = Some(shutdown);
        self
    }

    #[must_use]
    pub fn with_mongrel_kv(
        mut self,
        config: magnitude_engine::mongrelkv::MongrelKvConfig,
    ) -> Self {
        self.mongrel_kv = Arc::new(config);
        self
    }

    pub fn mongrel_kv(&self) -> &magnitude_engine::mongrelkv::MongrelKvConfig {
        &self.mongrel_kv
    }

    pub(crate) fn next_id(&self, prefix: &str) -> String {
        format!("{prefix}{}", self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    pub(crate) fn shutdown(&self) -> Option<tokio::sync::watch::Receiver<bool>> {
        self.shutdown.clone()
    }

    pub(crate) fn is_shutting_down(&self) -> bool {
        is_shutdown(&self.shutdown)
    }
}

pub(crate) fn is_shutdown(shutdown: &Option<tokio::sync::watch::Receiver<bool>>) -> bool {
    shutdown.as_ref().is_some_and(|receiver| *receiver.borrow())
}

pub(crate) async fn shutdown_triggered(
    shutdown: &mut Option<tokio::sync::watch::Receiver<bool>>,
) {
    match shutdown {
        Some(receiver) => {
            let _ = receiver.wait_for(|shutdown| *shutdown).await;
        }
        None => std::future::pending().await,
    }
}

pub(crate) fn until_shutdown<S: futures_util::Stream + Send + 'static>(
    stream: S,
    shutdown: Option<tokio::sync::watch::Receiver<bool>>,
) -> impl futures_util::Stream<Item = S::Item> + Send + 'static {
    futures_util::stream::unfold(
        (Box::pin(stream), shutdown),
        |(mut stream, mut shutdown)| async move {
            tokio::select! {
                biased;
                () = shutdown_triggered(&mut shutdown) => None,
                item = futures_util::StreamExt::next(&mut stream) => {
                    item.map(|item| (item, (stream, shutdown)))
                }
            }
        },
    )
}

pub(crate) async fn or_shutdown<F, T>(
    mut shutdown: Option<tokio::sync::watch::Receiver<bool>>,
    future: F,
) -> Result<T, ApiError>
where
    F: std::future::Future<Output = T>,
{
    tokio::select! {
        biased;
        () = shutdown_triggered(&mut shutdown) => Err(ApiError::shutting_down()),
        output = future => Ok(output),
    }
}

/// The most protocol requests admitted at once, across the inference routes
/// [`router`] gates.
///
/// Each admitted request can buffer a body of up to
/// [`MAX_HTTP_BODY_BYTES`] and then hold a prepared context while it waits
/// for, and runs on, the engine. Without a bound, every local agent that
/// fires at once multiplies that memory until the machine, not the engine's
/// own capacity, refuses the work. Sixteen concurrent requests is well past
/// what one local model can decode usefully at once, and it caps worst-case
/// buffered bodies at 16 x 32 MiB; a request beyond it is shed before its
/// body is read, with the retryable overload refusal harnesses already
/// retry on, instead of queueing in memory.
pub const MAX_CONCURRENT_INFERENCE_REQUESTS: usize = 16;

/// Admit one protocol request, or shed it as overloaded.
///
/// The permit is held until the response body is dropped, not merely until
/// the handler returns: a streaming handler returns as soon as its task is
/// spawned, while the request it prepared stays live for the whole stream.
/// A WebSocket upgrade claims the permit into its socket task instead, so the
/// connection keeps counting against the bound until the socket closes.
async fn admission_gate(
    State(admission): State<Arc<Semaphore>>,
    mut request: Request,
    next: Next,
) -> Response {
    let Ok(permit) = admission.try_acquire_owned() else {
        if request.uri().path().starts_with("/anthropic/") {
            return anthropic::admission_overloaded();
        }
        return ApiError::overloaded().response();
    };
    let claimable = ClaimablePermit::new(permit);
    request.extensions_mut().insert(claimable.clone());
    let response = next.run(request).await;
    match claimable.take() {
        Some(permit) => hold_permit(response, permit),
        None => response,
    }
}

/// Keep `permit` alive for as long as `response`'s body is being read.
fn hold_permit(response: Response, permit: OwnedSemaphorePermit) -> Response {
    let (parts, body) = response.into_parts();
    let stream = body.into_data_stream().map(move |chunk| {
        let _held = &permit;
        chunk
    });
    Response::from_parts(parts, Body::from_stream(stream))
}

/// An admission permit the handler may claim for a lifetime longer than the
/// HTTP response body — used by the Responses WebSocket upgrade so the permit
/// drops when the socket closes, not when the 101 response is sent.
#[derive(Clone)]
pub(crate) struct ClaimablePermit {
    inner: Arc<std::sync::Mutex<Option<OwnedSemaphorePermit>>>,
}

impl ClaimablePermit {
    fn new(permit: OwnedSemaphorePermit) -> Self {
        Self {
            inner: Arc::new(std::sync::Mutex::new(Some(permit))),
        }
    }

    pub(crate) fn take(&self) -> Option<OwnedSemaphorePermit> {
        self.inner
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take()
    }
}

/// Every protocol route at its published path.
///
/// Inference-bound routes share the admission semaphore. Read-only model
/// metadata (`/api/v1/models/{id}/properties`) is mounted beside them without
/// that gate: it never buffers a generation body or holds a prepared context.
pub fn router(serving: Serving) -> Router {
    let admission = Arc::new(Semaphore::new(MAX_CONCURRENT_INFERENCE_REQUESTS));
    let gated = Router::new()
        .route("/v1/chat/completions", post(chat::chat_completions))
        .route(
            "/v1/responses",
            get(responses::responses_websocket).post(responses::responses),
        )
        .route("/anthropic/v1/messages", post(anthropic::anthropic_messages))
        .route(
            "/anthropic/v1/messages/count_tokens",
            post(anthropic::anthropic_count_tokens),
        )
        .route("/api/v1/chat/templates/apply", post(chat::apply_template))
        .route_layer(middleware::from_fn_with_state(admission, admission_gate));
    Router::new()
        .route("/api/v1/models/{model_id}/properties", post(properties::props))
        .merge(gated)
        .layer(DefaultBodyLimit::max(MAX_HTTP_BODY_BYTES))
        .with_state(serving)
}

pub(crate) fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

/// `Magnitude-Include-Progress: true` asks for loading and inference progress.
pub(crate) fn include_progress(headers: &HeaderMap) -> bool {
    headers
        .get("Magnitude-Include-Progress")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("true"))
}

pub(crate) fn with_request_id(mut response: Response, request_id: &str) -> Response {
    if let Ok(value) = request_id.parse() {
        response.headers_mut().insert("x-request-id", value);
    }
    response
}
