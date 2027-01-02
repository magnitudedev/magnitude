//! Protocol parity fixtures, ported from the llama-based service's API tests
//! and run against a scripted model source.
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::body::Body;
use axum::http::{Request, StatusCode};
use futures_util::future::BoxFuture;
use http_body_util::BodyExt;
use magnitude_chat::output::{
    Completion, GenerationTimings, OutputEvent, Progress, Termination, TimingSnapshot, TokenUsage,
};
use magnitude_chat::reasoning::{EffortDomain, EffortMapping, ReasoningProfile};
use magnitude_chat::request::{
    Entry, OutputFormat, PromptCache, SamplingControls, ToolCall, UserPart,
};
use magnitude_chat::{
    ChatError, ChatInput, EndOfGeneration, GenerationRequest, ReasoningIntent, TokenId, ToolChoice,
};
use magnitude_engine::chat::{AppliedTemplate, ModelProperties};
use magnitude_engine::error::RequestError;
use serde_json::{Value, json};
use tokio::sync::mpsc;
use tower::ServiceExt;

use crate::chat::{
    ChatCompletionRequest, ChatDelivery, StreamPlan, adapt_request, validate_request,
};
use crate::error::{ModelUnavailable, ServingError};
use crate::source::{
    BoundInvocation, GenerationEvent, GenerationStream, HostChat, LoadProgress, ModelInvocation,
    ModelLoadProgress, ModelLoadStage, ModelLookup, ServedModels,
};
use crate::{
    MAX_CONCURRENT_INFERENCE_REQUESTS, STREAM_KEEPALIVE_INTERVAL, SamplingDefaults, Serving,
    anthropic, responses, router,
};

// ---------------------------------------------------------------------------
// Scripted model source

#[derive(Clone)]
struct Script {
    /// The admitted prompt size, or the refusal before admission.
    admission: Result<u64, ServingError>,
    progress: Vec<Progress>,
    output: Vec<(OutputEvent, Option<TimingSnapshot>)>,
    /// `None` completes normally; `Some` fails after the scripted output.
    failure: Option<ServingError>,
    /// Simulated prefill duration after admission, ticking `Progress::Prefill`
    /// every 200 ms just like `chat::session` before the first output token.
    prefill_duration: Duration,
    /// Holds the stream open after output until the consumer goes away.
    hang: bool,
    /// Leading prompt tokens the completion reports as restored from cache.
    cached_input_tokens: u64,
    /// `None` derives the termination from the output.
    termination: Option<Termination>,
}

impl Script {
    fn text(text: &str) -> Self {
        Self::output(vec![OutputEvent::TextDelta(text.into())])
    }

    fn output(events: Vec<OutputEvent>) -> Self {
        Self::timed(events.into_iter().map(|event| (event, None)).collect())
    }

    fn timed(output: Vec<(OutputEvent, Option<TimingSnapshot>)>) -> Self {
        Self {
            admission: Ok(11),
            progress: Vec::new(),
            output,
            failure: None,
            prefill_duration: Duration::ZERO,
            hang: false,
            cached_input_tokens: 0,
            termination: None,
        }
    }

    fn refused(error: ServingError) -> Self {
        Self {
            admission: Err(error),
            ..Self::text("unused")
        }
    }
}

fn completion(script: &Script) -> Completion {
    let tools = script
        .output
        .iter()
        .any(|(event, _)| matches!(event, OutputEvent::ToolCallFinished { .. }));
    Completion {
        usage: TokenUsage {
            input_tokens: 11,
            cached_input_tokens: script.cached_input_tokens,
            output_tokens: 7,
            reasoning_output_tokens: 1,
        },
        termination: script.termination.clone().unwrap_or(if tools {
            Termination::ToolCalls
        } else {
            Termination::Natural
        }),
        timings: GenerationTimings {
            prompt_ms: 2.0,
            decode_ms: 3.0,
            time_to_first_token_ms: 4.0,
            sampler_ms: 0.5,
            parser_ms: 0.25,
            draft_tokens: 0,
            accepted_draft_tokens: 0,
        },
    }
}

#[derive(Default)]
struct Observed {
    invocations: AtomicUsize,
    requests: Mutex<Vec<(String, GenerationRequest)>>,
    counted: Mutex<Vec<ChatInput>>,
    /// Set when a consumer dropped a live generation.
    cancelled: AtomicBool,
    /// Set when a pending model binding was dropped.
    binding_dropped: AtomicBool,
}

struct Scripted {
    script: Script,
    /// The model name the source serves.
    model: &'static str,
    /// Binding never completes (models a load in progress).
    pending: bool,
    binding_failure: Option<ServingError>,
    sampling_defaults: SamplingDefaults,
    observed: Arc<Observed>,
}

impl Scripted {
    fn new(script: Script) -> Self {
        Self {
            script,
            model: "test-model",
            pending: false,
            binding_failure: None,
            sampling_defaults: SamplingDefaults::default(),
            observed: Arc::default(),
        }
    }

    fn with_sampling_defaults(mut self, sampling_defaults: SamplingDefaults) -> Self {
        self.sampling_defaults = sampling_defaults;
        self
    }
}

struct ScriptedInvocation {
    script: Script,
    model: String,
    observed: Arc<Observed>,
}

impl ModelInvocation for ScriptedInvocation {
    fn generate(self: Box<Self>, request: GenerationRequest) -> GenerationStream {
        self.observed
            .requests
            .lock()
            .unwrap()
            .push((self.model.clone(), request));
        let (sender, receiver) = mpsc::channel(4);
        let script = self.script;
        let observed = self.observed;
        tokio::spawn(async move {
            let send = |event| {
                let sender = sender.clone();
                async move { sender.send(event).await.is_ok() }
            };
            for progress in &script.progress {
                if !send(GenerationEvent::Progress(*progress)).await {
                    return;
                }
            }
            let prompt_tokens = match script.admission {
                Ok(prompt_tokens) => prompt_tokens,
                Err(error) => {
                    send(GenerationEvent::Failed(error)).await;
                    return;
                }
            };
            if !send(GenerationEvent::Admitted { prompt_tokens }).await {
                return;
            }
            if !script.prefill_duration.is_zero() {
                let tick = Duration::from_millis(200);
                let prefill_start = tokio::time::Instant::now();
                let mut step = 0_u64;
                while prefill_start.elapsed() < script.prefill_duration {
                    tokio::time::sleep(tick).await;
                    step += 1;
                    let completed_tokens = step.min(prompt_tokens.saturating_sub(1));
                    if !send(GenerationEvent::Progress(Progress::Prefill {
                        completed_tokens,
                        total_tokens: prompt_tokens,
                        cached_tokens: 0,
                    }))
                    .await
                    {
                        observed.cancelled.store(true, Ordering::Release);
                        return;
                    }
                }
            }
            if !matches!(script.output.first(), Some((OutputEvent::Started, _)))
                && !send(GenerationEvent::Output {
                    event: OutputEvent::Started,
                    snapshot: None,
                })
                .await
            {
                return;
            }
            for (event, snapshot) in script.output.iter().cloned() {
                if !send(GenerationEvent::Output { event, snapshot }).await {
                    observed.cancelled.store(true, Ordering::Release);
                    return;
                }
            }
            if script.hang {
                sender.closed().await;
                observed.cancelled.store(true, Ordering::Release);
                return;
            }
            send(match script.failure.clone() {
                Some(error) => GenerationEvent::Failed(error),
                None => GenerationEvent::Completed(completion(&script)),
            })
            .await;
        });
        GenerationStream::new(receiver)
    }
}

/// Sets its flag when a pending binding future is dropped.
struct DropFlag(Arc<Observed>);

impl Drop for DropFlag {
    fn drop(&mut self) {
        self.0.binding_dropped.store(true, Ordering::Release);
    }
}

impl ServedModels for Scripted {
    fn invoke(
        &self,
        model: Option<&str>,
        progress: Option<LoadProgress>,
    ) -> BoxFuture<'_, Result<BoundInvocation, ServingError>> {
        let model = model.map(str::to_owned);
        Box::pin(async move {
            self.observed.invocations.fetch_add(1, Ordering::Relaxed);
            if model.as_deref() != Some(self.model) {
                let name = model.as_deref().unwrap_or("<omitted>");
                return Err(ServingError::Model(ModelUnavailable::NotFound(format!(
                    "model `{name}` is not served"
                ))));
            }
            if let Some(progress) = progress {
                progress(ModelLoadProgress {
                    stage: ModelLoadStage::LoadingWeights,
                    fraction: 0.5,
                    details: None,
                });
            }
            if self.pending {
                let _flag = DropFlag(self.observed.clone());
                std::future::pending::<()>().await;
            }
            if let Some(error) = &self.binding_failure {
                return Err(error.clone());
            }
            let resolved = self.model.to_owned();
            Ok(BoundInvocation {
                model: resolved.clone(),
                invocation: Box::new(ScriptedInvocation {
                    script: self.script.clone(),
                    model: resolved,
                    observed: self.observed.clone(),
                }) as Box<dyn ModelInvocation>,
                sampling_defaults: self.sampling_defaults,
            })
        })
    }

    fn host(
        &self,
        lookup: ModelLookup<'_>,
    ) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>> {
        let requested = match lookup {
            ModelLookup::Inference(model) => model,
            ModelLookup::Exact(model) => Some(model),
        };
        let result = if requested == Some(self.model) {
            Ok(Arc::new(ScriptedHost {
                observed: self.observed.clone(),
            }) as Arc<dyn HostChat>)
        } else {
            let name = requested.unwrap_or("<omitted>");
            Err(ServingError::Model(ModelUnavailable::NotFound(format!(
                "model `{name}` is not installed"
            ))))
        };
        Box::pin(std::future::ready(result))
    }
}

struct ScriptedHost {
    observed: Arc<Observed>,
}

fn toggle_profile() -> ReasoningProfile {
    ReasoningProfile {
        detector: magnitude_chat::reasoning::DETECTOR.into(),
        template_identity: "fixture".into(),
        option_context: "{}".into(),
        default_effort: Some("high".into()),
        mappings: [("none", false), ("high", true)]
            .into_iter()
            .map(|(effort, enabled)| EffortMapping {
                effort: effort.into(),
                controls: [("enable_thinking".to_owned(), json!(enabled))]
                    .into_iter()
                    .collect(),
                aliases: Vec::new(),
            })
            .collect(),
        baseline_shapes: vec![true],
        effort_domain: EffortDomain::Closed,
        supports_reasoning_output: Some(true),
        supports_preserve_reasoning: false,
    }
}

impl HostChat for ScriptedHost {
    fn count(&self, input: &ChatInput) -> Result<u64, ServingError> {
        self.observed.counted.lock().unwrap().push(input.clone());
        Ok(input.conversation.entries().len() as u64)
    }

    fn apply_template(&self, _input: &ChatInput) -> Result<AppliedTemplate, ServingError> {
        Ok(AppliedTemplate {
            prompt: "prompt".into(),
            generation_prompt: "<think>\n".into(),
            grammar: String::new(),
            preserved_tokens: Vec::new(),
            additional_stops: vec!["<|im_end|>".into()],
            supports_thinking: true,
            thinking_start_tag: Some("<think>".into()),
            thinking_end_tag: Some("</think>".into()),
            template_fingerprint: "fingerprint".into(),
        })
    }

    fn properties(&self) -> Result<ModelProperties, ServingError> {
        Ok(ModelProperties {
            model_path: "/models/test.gguf".into(),
            model_size_bytes: 42,
            name: Some("Test".into()),
            architecture: Some("qwen35".into()),
            context_tokens: 4096,
            training_context_tokens: 262_144,
            vision: false,
            chat_template: "{{ messages }}".into(),
            template_fingerprint: "fingerprint".into(),
            template_capabilities: [
                "supports_string_content",
                "supports_typed_content",
                "supports_tools",
                "supports_tool_calls",
                "supports_parallel_tool_calls",
                "supports_system_role",
                "supports_preserve_reasoning",
                "supports_reasoning_effort",
                "supports_object_arguments",
            ]
            .into_iter()
            .map(|name| (name.to_owned(), true))
            .collect(),
            tools: true,
            structured_output: true,
            reasoning: toggle_profile(),
        })
    }
}

fn app(source: Scripted) -> axum::Router {
    router(Serving::new(Arc::new(source)))
}

struct Reply {
    status: StatusCode,
    headers: axum::http::HeaderMap,
    body: String,
}

async fn send(app: axum::Router, path: &str, headers: &[(&str, &str)], body: Value) -> Reply {
    let mut request = Request::post(path).header("content-type", "application/json");
    for (name, value) in headers {
        request = request.header(*name, *value);
    }
    let response = app
        .oneshot(request.body(Body::from(body.to_string())).unwrap())
        .await
        .unwrap();
    let status = response.status();
    let headers = response.headers().clone();
    let body = response.into_body().collect().await.unwrap().to_bytes();
    Reply {
        status,
        headers,
        body: String::from_utf8(body.to_vec()).unwrap(),
    }
}

async fn post_chat(source: Scripted, request: Value) -> (StatusCode, String) {
    let reply = send(app(source), "/v1/chat/completions", &[], request).await;
    (reply.status, reply.body)
}

const ANTHROPIC: &[(&str, &str)] = &[("anthropic-version", "2023-06-01")];
const PROGRESS: &[(&str, &str)] = &[("Magnitude-Include-Progress", "true")];

fn minimal_request() -> Value {
    json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true
    })
}

fn request_from_json(value: Value) -> ChatCompletionRequest {
    serde_json::from_value(value).expect("request must decode")
}

fn chat_request(value: Value) -> Result<GenerationRequest, crate::ApiError> {
    adapt_request(request_from_json(value))
        .map(|adapted| adapted.request.into_generation_request(SamplingDefaults::default()))
}

fn stream_json(body: &str) -> Vec<Value> {
    body.lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|data| *data != "[DONE]")
        .map(|data| serde_json::from_str(data).expect("SSE data must be JSON"))
        .collect()
}

fn snapshot(generated_tokens: u64, decode_ms: f64) -> TimingSnapshot {
    TimingSnapshot {
        cached_prompt_tokens: 0,
        prompt_tokens: 11,
        generated_tokens,
        timings: GenerationTimings {
            prompt_ms: 2.0,
            decode_ms,
            ..GenerationTimings::default()
        },
    }
}

fn context_overflow() -> ServingError {
    ServingError::Chat(ChatError::ContextLengthExceeded {
        prompt_tokens: 1,
        context_tokens: 1,
    })
}

// ---------------------------------------------------------------------------
// Request adaptation

#[test]
fn equivalent_wire_dialects_construct_equal_canonical_requests() {
    let chat = chat_request(json!({
        "model": "test-model",
        "messages": [
            { "role": "system", "content": "be concise" },
            { "role": "user", "content": "hello" }
        ],
        "max_tokens": 16,
        "temperature": 1.0,
        "top_p": 1.0,
        "seed": 0
    }))
    .unwrap();
    let responses = responses::adapt(
        serde_json::from_value(json!({
            "model": "test-model",
            "instructions": "be concise",
            "input": "hello",
            "max_output_tokens": 16,
            "temperature": 1.0,
            "top_p": 1.0,
            "seed": 0
        }))
        .unwrap(),
    )
    .unwrap()
    .request
    .into_generation_request(SamplingDefaults::default());
    let anthropic = anthropic::adapt(
        serde_json::from_value(json!({
            "model": "test-model",
            "system": "be concise",
            "messages": [{ "role": "user", "content": "hello" }],
            "max_tokens": 16,
            "temperature": 1.0,
            "top_p": 1.0,
            "seed": 0
        }))
        .unwrap(),
    )
    .unwrap()
    .request
    .into_generation_request(SamplingDefaults::default());
    assert_eq!(chat, responses);
    assert_eq!(responses, anthropic);
}

#[test]
fn openai_adapters_do_not_invent_output_token_limits() {
    let chat = chat_request(minimal_request()).unwrap();
    assert_eq!(chat.controls.max_output_tokens, None);
    let responses = responses::adapt(
        serde_json::from_value(json!({ "model": "test-model", "input": "hello" })).unwrap(),
    )
    .unwrap()
    .request
    .into_generation_request(SamplingDefaults::default());
    assert_eq!(responses.controls.max_output_tokens, None);
}

#[test]
fn compatibility_requests_ignore_unknown_object_fields_recursively() {
    assert!(serde_json::from_value::<ChatCompletionRequest>(json!({
        "model": "test-model",
        "messages": [{
            "role": "user",
            "content": [{
                "type": "image_url",
                "image_url": { "url": "data:image/png;base64,AA==", "future_image_option": true },
                "future_content_option": true
            }],
            "future_message_option": true
        }],
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {"type": "object"},
                "future_function_option": true
            },
            "future_tool_option": true
        }],
        "tool_choice": {
            "type": "function",
            "function": {"name": "lookup", "future_choice_name_option": true},
            "future_choice_option": true
        },
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer",
                "schema": {"type": "object"},
                "future_schema_option": true
            },
            "future_format_option": true
        },
        "stream_options": {"include_usage": true, "future_stream_option": true},
        "preserve_thinking": true
    }))
    .is_ok());
    assert!(serde_json::from_value::<responses::ResponseCreateRequest>(json!({
        "model": "test-model",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [{ "type": "input_text", "text": "hello", "future_content_option": true }],
            "future_message_option": true
        }],
        "tools": [{
            "type": "function",
            "name": "lookup",
            "parameters": {"type": "object"},
            "future_tool_option": true
        }],
        "tool_choice": { "type": "function", "name": "lookup", "future_choice_option": true },
        "reasoning": {"effort": "high", "future_reasoning_option": true},
        "text": {
            "format": {"type": "text", "future_format_option": true},
            "future_text_option": true
        },
        "future_request_option": true
    }))
    .is_ok());
    assert!(serde_json::from_value::<anthropic::MessagesRequest>(json!({
        "model": "test-model",
        "system": [{ "type": "text", "text": "system", "future_system_option": true }],
        "messages": [{
            "role": "user",
            "content": [{
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": "AA==",
                    "future_source_option": true
                },
                "future_content_option": true
            }],
            "future_message_option": true
        }],
        "max_tokens": 16,
        "tools": [{
            "name": "lookup",
            "input_schema": {"type": "object"},
            "future_tool_option": true
        }],
        "tool_choice": {"type": "auto", "future_choice_option": true},
        "thinking": { "type": "enabled", "budget_tokens": 8, "future_thinking_option": true },
        "future_request_option": true
    }))
    .is_ok());
}

#[test]
fn compatibility_requests_keep_known_shapes_strict() {
    assert!(serde_json::from_value::<ChatCompletionRequest>(json!({
        "model": "test-model",
        "messages": [{"role": "future_role", "content": "hello"}]
    }))
    .is_err());
    assert!(serde_json::from_value::<responses::ResponseContentPart>(json!({
        "type": "future_content",
        "text": "hello"
    }))
    .is_err());
    assert!(serde_json::from_value::<anthropic::ContentBlock>(json!({
        "type": "future_content",
        "text": "hello"
    }))
    .is_err());
    assert!(serde_json::from_value::<ChatCompletionRequest>(json!({
        "model": "test-model",
        "messages": [{"role": "user", "content": "hello"}],
        "stream_options": {"include_usage": "yes"}
    }))
    .is_err());
}

#[test]
fn chat_accepts_disabled_store_but_rejects_persistence() {
    assert!(chat_request(json!({
        "model": "test-model",
        "messages": [{ "role": "user", "content": "hello" }],
        "store": false
    }))
    .is_ok());
    let error = chat_request(json!({
        "model": "test-model",
        "messages": [{ "role": "user", "content": "hello" }],
        "store": true
    }))
    .unwrap_err();
    assert_eq!(
        error.body.message,
        "store is not supported by this local runtime"
    );
}

fn assistant(request: &GenerationRequest, index: usize) -> &magnitude_chat::request::AssistantTurn {
    match &request.input.conversation.entries()[index] {
        Entry::Assistant(turn) => turn,
        Entry::User(_) => panic!("entry {index} must be an assistant turn"),
    }
}

fn user(request: &GenerationRequest, index: usize) -> &[UserPart] {
    match &request.input.conversation.entries()[index] {
        Entry::User(parts) => parts,
        Entry::Assistant(_) => panic!("entry {index} must be a user entry"),
    }
}

// OpenCode records a step that failed before producing anything as an empty
// assistant message and replays it on every later turn.
#[test]
fn chat_skips_empty_assistant_messages_in_history() {
    let request = chat_request(json!({
        "model": "test-model",
        "messages": [
            { "role": "user", "content": "read notes.txt" },
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "read the file first",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "read", "arguments": "{\"path\":\"notes.txt\"}" }
                }]
            },
            { "role": "tool", "tool_call_id": "call_1", "content": "secret PERIWINKLE" },
            { "role": "assistant", "content": "" },
            { "role": "assistant", "content": null },
            { "role": "assistant", "content": "The secret word is PERIWINKLE." },
            { "role": "user", "content": "and again?" }
        ]
    }))
    .unwrap();
    let entries = request.input.conversation.entries();
    assert!(entries.iter().all(|entry| match entry {
        Entry::Assistant(turn) => turn.text.is_some() || turn.reasoning.is_some() || !turn.tool_calls.is_empty(),
        Entry::User(_) => true,
    }));
    assert_eq!(
        assistant(&request, 1).tool_calls[0].result,
        vec![magnitude_chat::request::ToolResultPart::Text("secret PERIWINKLE".into())]
    );
}

#[test]
fn chat_accepts_empty_assistant_content_when_tool_calls_are_present() {
    let request = chat_request(json!({
        "model": "test-model",
        "messages": [
            { "role": "user", "content": "look this up" },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "lookup", "arguments": "{\"q\":\"x\"}" }
                }]
            },
            { "role": "tool", "tool_call_id": "call_1", "name": "lookup", "content": "result" },
            { "role": "user", "content": "continue" }
        ]
    }))
    .unwrap();
    let turn = assistant(&request, 1);
    assert!(turn.text.is_none());
    assert_eq!(turn.tool_calls.len(), 1);
}

// Results sent out of call order pair with their calls by id and render in
// call order, the order GLM's template restores by id.
#[test]
fn chat_renders_tool_results_in_call_order() {
    let request = chat_request(json!({
        "model": "test-model",
        "messages": [
            { "role": "user", "content": "weather and search" },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    { "id": "call_b", "type": "function",
                      "function": { "name": "get_weather", "arguments": "{\"city\":\"Paris\"}" } },
                    { "id": "call_A", "type": "function",
                      "function": { "name": "search", "arguments": "{\"query\":\"x\"}" } }
                ]
            },
            { "role": "tool", "tool_call_id": "call_A", "content": "found" },
            { "role": "tool", "tool_call_id": "call_b", "content": "sunny" }
        ]
    }))
    .unwrap();
    let rendered = request.input.render(0, None).unwrap().request.messages;
    let results = rendered
        .iter()
        .filter(|message| message["role"] == "tool")
        .map(|message| (message["tool_call_id"].clone(), message["content"].clone()))
        .collect::<Vec<_>>();
    assert_eq!(
        results,
        [
            (json!("call_b"), json!("sunny")),
            (json!("call_A"), json!("found")),
        ]
    );
}

#[test]
fn chat_normalizes_permitted_empty_content_without_placeholder_text() {
    let request = chat_request(json!({
        "model": "test-model",
        "messages": [
            { "role": "system", "content": "" },
            { "role": "user", "content": "" },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "lookup", "arguments": "{}" }
                }]
            },
            { "role": "tool", "tool_call_id": "call_1", "content": "" }
        ]
    }))
    .unwrap();
    assert!(request.input.conversation.system().is_none());
    assert!(user(&request, 0).is_empty());
    let turn = assistant(&request, 1);
    assert!(turn.text.is_none());
    assert!(turn.reasoning.is_none());
    assert!(turn.tool_calls[0].result.is_empty());
}

#[test]
fn chat_combines_leading_system_and_developer_instructions() {
    let request = chat_request(json!({
        "model": "test-model",
        "messages": [
            { "role": "system", "content": "system" },
            { "role": "developer", "content": "developer" },
            { "role": "user", "content": "hello" }
        ]
    }))
    .unwrap();
    assert_eq!(
        request.input.conversation.system(),
        Some("system\ndeveloper")
    );
}

fn responses_request(value: Value) -> Result<GenerationRequest, crate::ApiError> {
    responses::adapt(serde_json::from_value(value).expect("request must decode"))
        .map(|adapted| adapted.request.into_generation_request(SamplingDefaults::default()))
}

fn anthropic_request(value: Value) -> Result<GenerationRequest, crate::ApiError> {
    anthropic::adapt(serde_json::from_value(value).expect("request must decode"))
        .map(|adapted| adapted.request.into_generation_request(SamplingDefaults::default()))
}

#[test]
fn responses_normalizes_permitted_empty_content_without_placeholder_text() {
    let request = responses_request(json!({
        "model": "test-model",
        "instructions": "",
        "input": [
            { "type": "message", "role": "user", "content": "" },
            { "type": "message", "role": "assistant", "content": "" },
            { "type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}" },
            { "type": "function_call_output", "id": "out_1", "call_id": "call_1", "output": "" }
        ]
    }))
    .unwrap();
    assert!(request.input.conversation.system().is_none());
    assert!(user(&request, 0).is_empty());
    assert!(assistant(&request, 1).text.is_none());
    assert!(assistant(&request, 1).tool_calls.is_empty());
    assert!(assistant(&request, 2).tool_calls[0].result.is_empty());
}

#[test]
fn responses_accepts_easy_messages_and_replayed_output_messages() {
    let request = responses_request(json!({
        "model": "test-model",
        "prompt_cache_key": "session-1",
        "input": [
            { "role": "developer", "content": "be concise" },
            { "type": "message", "role": "user", "content": "hello" },
            {
                "type": "reasoning",
                "id": "rs_1",
                "summary": [{ "type": "summary_text", "text": "brief thought" }]
            },
            {
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "hi", "annotations": [] }]
            },
            { "role": "user", "content": "again" }
        ]
    }))
    .unwrap();
    assert_eq!(request.input.conversation.system(), Some("be concise"));
    assert_eq!(request.input.conversation.entries().len(), 3);
    assert_eq!(
        assistant(&request, 1).reasoning.as_deref(),
        Some("brief thought")
    );
}

#[test]
fn responses_retains_non_function_tools_without_executing_them() {
    let request = responses_request(json!({
        "model": "test-model",
        "input": "hello",
        "reasoning": { "effort": "medium", "summary": "auto" },
        "include": ["reasoning.encrypted_content"],
        "client_metadata": { "turn_id": "turn-1" },
        "tools": [
            {
                "type": "function",
                "name": "exec_command",
                "description": "Run a command",
                "parameters": { "type": "object" },
                "strict": false
            },
            {
                "type": "namespace",
                "name": "mcp__example",
                "description": "Example remote tools",
                "tools": [{ "type": "function", "name": "remote_action", "parameters": { "type": "object" } }]
            },
            { "type": "web_search", "external_web_access": true },
            { "type": "file_search", "vector_store_ids": ["vs_1"] }
        ]
    }))
    .unwrap();
    let definitions = request.input.tools.definitions();
    assert_eq!(definitions.len(), 1);
    assert_eq!(definitions[0].name, "exec_command");
}

#[test]
fn responses_rejects_malformed_function_tools_instead_of_demoting_them() {
    let error = responses_request(json!({
        "model": "test-model",
        "input": "hello",
        "tools": [{ "type": "function" }]
    }))
    .unwrap_err();
    assert_eq!(error.body.message, "malformed function tool declaration");
}

fn full_output() -> (magnitude_chat::output::Output, Completion) {
    (
        magnitude_chat::output::Output {
            reasoning: Some("brief thought".into()),
            text: Some("calling a tool".into()),
            tool_calls: vec![ToolCall {
                id: "call_1".into(),
                name: "lookup".into(),
                arguments: serde_json::Map::new(),
            }],
        },
        Completion {
            usage: TokenUsage::default(),
            termination: Termination::ToolCalls,
            timings: GenerationTimings::default(),
        },
    )
}

// Replay closure: everything each protocol's projection emits must parse back
// through that protocol's input path, because clients resend emitted output
// verbatim as later history.
#[test]
fn responses_output_items_replay_as_input() {
    let (output, completion) = full_output();
    let projection = responses::adapt(
        serde_json::from_value(json!({ "model": "test-model", "input": "hi" })).unwrap(),
    )
    .unwrap()
    .projection;
    let emitted = serde_json::to_value(
        responses::from_result(
            "resp_test",
            1,
            "test-model",
            &projection,
            &output,
            &completion,
        )
        .unwrap(),
    )
    .unwrap();
    let mut input = emitted["output"].as_array().unwrap().clone();
    input.push(json!({ "type": "function_call_output", "call_id": "call_1", "output": "result" }));
    input.push(json!({ "role": "user", "content": "continue" }));
    let request = responses_request(json!({ "model": "test-model", "input": input })).unwrap();
    assert_eq!(request.input.conversation.entries().len(), 3);
    assert_eq!(
        assistant(&request, 0).reasoning.as_deref(),
        Some("brief thought")
    );
}

// Codex re-serializes our reasoning item with explicit nulls for the fields
// we omit, and adds its own metadata to every item.
#[test]
fn responses_accepts_codex_replayed_items_with_null_fields() {
    let metadata = json!({ "turn_id": "turn-1" });
    let request = responses_request(json!({
        "model": "test-model",
        "input": [
            {
                "type": "message",
                "role": "developer",
                "content": [{ "type": "input_text", "text": "be concise" }]
            },
            {
                "type": "message",
                "id": "msg_1",
                "role": "user",
                "content": [{ "type": "input_text", "text": "read notes.txt" }],
                "internal_chat_message_metadata_passthrough": metadata
            },
            {
                "type": "reasoning",
                "id": "rs_icn_1",
                "summary": [{ "type": "summary_text", "text": "read the file first" }],
                "content": null,
                "encrypted_content": null,
                "internal_chat_message_metadata_passthrough": metadata
            },
            {
                "type": "function_call",
                "id": "fc_call_1",
                "name": "exec_command",
                "arguments": "{\"cmd\":\"cat notes.txt\"}",
                "call_id": "call_1",
                "internal_chat_message_metadata_passthrough": metadata
            },
            {
                "type": "function_call_output",
                "id": "fco_1",
                "call_id": "call_1",
                "output": "secret PERIWINKLE",
                "internal_chat_message_metadata_passthrough": metadata
            },
            {
                "type": "reasoning",
                "id": "rs_icn_2",
                "summary": null,
                "content": null
            }
        ]
    }))
    .unwrap();
    assert_eq!(
        assistant(&request, 1).reasoning.as_deref(),
        Some("read the file first")
    );
    assert_eq!(
        assistant(&request, 1).tool_calls[0].result,
        vec![magnitude_chat::request::ToolResultPart::Text("secret PERIWINKLE".into())]
    );
}

#[test]
fn anthropic_output_blocks_replay_as_input() {
    let (output, completion) = full_output();
    let response = anthropic::message("msg_test", "test-model", &output, &completion);
    let content = serde_json::to_value(&response.content).unwrap();
    let request = anthropic_request(json!({
        "model": "test-model",
        "max_tokens": 16,
        "messages": [
            { "role": "user", "content": "hello" },
            { "role": "assistant", "content": content },
            { "role": "user", "content": [
                { "type": "tool_result", "tool_use_id": "call_1", "content": "result" }
            ] }
        ]
    }))
    .unwrap();
    assert_eq!(request.input.conversation.entries().len(), 2);
    assert_eq!(
        assistant(&request, 1).reasoning.as_deref(),
        Some("brief thought")
    );
    assert_eq!(assistant(&request, 1).tool_calls.len(), 1);
}

#[test]
fn chat_output_message_replays_as_input() {
    let (output, completion) = full_output();
    let response = serde_json::to_value(crate::chat::chat_completion_response(
        "chatcmpl_test".into(),
        1,
        "test-model".into(),
        output,
        &completion,
    ))
    .unwrap();
    let message = response["choices"][0]["message"].clone();
    let request = chat_request(json!({
        "model": "test-model",
        "messages": [
            { "role": "user", "content": "hello" },
            message,
            { "role": "tool", "tool_call_id": "call_1", "content": "result" },
            { "role": "user", "content": "continue" }
        ]
    }))
    .unwrap();
    assert_eq!(
        assistant(&request, 1).reasoning.as_deref(),
        Some("brief thought")
    );
    assert_eq!(assistant(&request, 1).tool_calls.len(), 1);
}

#[test]
fn anthropic_maps_omitted_tool_result_content_to_an_empty_result() {
    let request = anthropic_request(json!({
        "model": "test-model",
        "max_tokens": 16,
        "output_config": { "effort": "high" },
        "system": [{ "type": "text", "text": "be concise", "cache_control": { "type": "ephemeral" } }],
        "messages": [
            { "role": "user", "content": [{
                "type": "text", "text": "look this up", "cache_control": { "type": "ephemeral" }
            }] },
            { "role": "assistant", "content": [{
                "type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}
            }] },
            { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "toolu_1" }] }
        ]
    }))
    .unwrap();
    assert!(assistant(&request, 1).tool_calls[0].result.is_empty());
}

#[test]
fn anthropic_thinking_maps_to_reasoning_intent_and_hard_budget() {
    let request = |thinking: Value, effort: Option<&str>| {
        let mut value = json!({
            "model": "test-model",
            "max_tokens": 16,
            "thinking": thinking,
            "messages": [{ "role": "user", "content": "hello" }]
        });
        if let Some(effort) = effort {
            value["output_config"] = json!({ "effort": effort });
        }
        anthropic_request(value)
    };
    let enabled = request(json!({"type": "enabled", "budget_tokens": 64}), None).unwrap();
    assert_eq!(enabled.input.reasoning, ReasoningIntent::Enabled);
    assert_eq!(enabled.controls.reasoning_budget.map(|b| b.get()), Some(64));
    let effort = request(json!({"type": "enabled", "budget_tokens": 8}), Some("low")).unwrap();
    assert_eq!(
        effort.input.reasoning,
        ReasoningIntent::Effort {
            effort: "low".into()
        }
    );
    assert_eq!(effort.controls.reasoning_budget.map(|b| b.get()), Some(8));
    let disabled = request(json!({"type": "disabled"}), None).unwrap();
    assert_eq!(disabled.input.reasoning, ReasoningIntent::Disabled);
    let adaptive = request(json!({"type": "adaptive"}), None).unwrap();
    assert_eq!(adaptive.input.reasoning, ReasoningIntent::ModelDefault);
    assert!(adaptive.controls.reasoning_budget.is_none());
    assert!(request(json!({"type": "disabled"}), Some("high")).is_err());
    assert!(request(json!({"type": "adaptive"}), Some("none")).is_err());
    assert!(request(json!({"type": "enabled", "budget_tokens": 0}), None).is_err());
}

#[test]
fn anthropic_maps_system_role_messages_to_positioned_user_entries() {
    let request = anthropic_request(json!({
        "model": "test-model",
        "max_tokens": 16,
        "system": "base instructions",
        "messages": [
            { "role": "user", "content": "hello" },
            { "role": "system", "content": [{ "type": "text", "text": "runtime instructions" }] },
            { "role": "assistant", "content": "hi" }
        ]
    }))
    .unwrap();
    assert_eq!(request.input.conversation.system(), Some("base instructions"));
    assert_eq!(request.input.conversation.entries().len(), 3);
    assert_eq!(
        user(&request, 1),
        [UserPart::Text("runtime instructions".into())]
    );
}

fn anthropic_system(system: Value) -> Option<String> {
    anthropic_request(json!({
        "model": "test-model",
        "max_tokens": 16,
        "system": system,
        "messages": [{ "role": "user", "content": "hello" }]
    }))
    .unwrap()
    .input
    .conversation
    .system()
    .map(str::to_owned)
}

#[test]
fn anthropic_strips_claude_code_attribution_before_model_context() {
    assert_eq!(
        anthropic_system(json!(
            "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;You are Claude Code."
        ))
        .as_deref(),
        Some("You are Claude Code.")
    );
    assert_eq!(
        anthropic_system(json!([
            { "type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.181; cc_entrypoint=cli; cch=a5145;" },
            { "type": "text", "text": "You are Claude Code." }
        ]))
        .as_deref(),
        Some("You are Claude Code.")
    );
    assert_eq!(
        anthropic_system(json!("x-anthropic-billing-header: cch=a5145;")),
        None
    );
}

#[test]
fn anthropic_attribution_stripping_is_nonce_invariant_and_idempotent() {
    let system = |cch: &str| {
        anthropic_system(json!(format!(
            "x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch={cch};You are Claude Code."
        )))
    };
    let first = system("a5145");
    assert_eq!(first, system("0beef"));
    assert_eq!(anthropic_system(json!(first.clone().unwrap())), first);
}

#[test]
fn anthropic_attribution_recognition_is_strictly_positional() {
    assert_eq!(
        anthropic_system(json!([
            { "type": "text", "text": "Real instructions." },
            { "type": "text", "text": "x-anthropic-billing-header: cch=a5145;" }
        ]))
        .as_deref(),
        Some("Real instructions.\nx-anthropic-billing-header: cch=a5145;")
    );
    let mention = "Mention of x-anthropic-billing-header: cch=a5145; in prose.";
    assert_eq!(anthropic_system(json!(mention)).as_deref(), Some(mention));
    let malformed = "x-anthropic-billing-header: cc_version=2.1.101; no stamp";
    assert_eq!(anthropic_system(json!(malformed)).as_deref(), Some(malformed));
}

#[test]
fn anthropic_accepts_claude_code_artifact_patterns_and_skips_server_tools() {
    let request = anthropic_request(json!({
        "model": "test-model",
        "max_tokens": 16,
        "messages": [{ "role": "user", "content": "hi" }],
        "tools": [
            { "type": "web_search_20250305", "name": "web_search", "max_uses": 5 },
            { "type": "web_fetch_20250910", "name": "web_fetch" },
            { "type": "code_execution_20250522", "name": "code_execution" },
            { "type": "bash_20250124", "name": "bash" },
            { "type": "text_editor_20250728", "name": "str_replace_based_edit_tool" },
            {
                "name": "Artifact",
                "description": "Create or update an artifact",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "file_paths": {
                            "type": "array",
                            "items": { "type": "string", "pattern": r"^[^\0]*$" }
                        }
                    }
                }
            },
            {
                "type": "custom",
                "name": "ArtifactData",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "pattern": r"^(?!\.\.?(?:\/|$))[A-Za-z0-9_\-.~:@+]{1,200}$"
                        }
                    }
                }
            }
        ]
    }))
    .unwrap();
    let definitions = request.input.tools.definitions();
    let names: Vec<&str> = definitions.iter().map(|tool| tool.name.as_str()).collect();
    assert_eq!(names, ["Artifact", "ArtifactData"]);
    assert!(definitions[0]
        .parameters
        .violations(&json!({ "file_paths": ["README.md"] }))
        .is_empty());
    assert!(!definitions[0]
        .parameters
        .violations(&json!({ "file_paths": ["bad\u{0000}path"] }))
        .is_empty());

    // A request declaring only server tools adapts cleanly with no executable definitions.
    for tool_choice in [None, Some(json!({ "type": "auto" }))] {
        let mut body = json!({
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [{ "type": "web_search_20250305", "name": "web_search" }]
        });
        if let Some(choice) = tool_choice {
            body["tool_choice"] = choice;
        }
        let server_only = anthropic_request(body).unwrap();
        assert!(server_only.input.tools.definitions().is_empty());
    }

    // `count_tokens` shares `Tool` deserialization with Messages.
    assert!(serde_json::from_value::<anthropic::CountTokensRequest>(json!({
        "model": "test-model",
        "messages": [{ "role": "user", "content": "hi" }],
        "tools": [
            { "type": "web_search_20250305", "name": "web_search" },
            { "name": "Read", "input_schema": { "type": "object" } }
        ]
    }))
    .is_ok());
}

#[test]
fn anthropic_rejects_malformed_custom_tools_and_names_offending_schema_tool() {
    for (tool, expected) in [
        (json!({ "name": "broken" }), "malformed custom tool declaration"),
        (
            json!({ "type": "custom", "name": "broken" }),
            "malformed custom tool declaration",
        ),
        (
            json!({ "type": null, "name": "broken" }),
            "malformed custom tool declaration",
        ),
        (
            json!({ "type": "custom", "input_schema": { "type": "object" } }),
            "malformed custom tool declaration",
        ),
        (json!({ "type": "" }), "tool declaration type must not be empty"),
        (json!({ "type": 42 }), "tool declaration type must be a string"),
        (json!("not-an-object"), "tool declaration must be an object"),
    ] {
        let error = anthropic_request(json!({
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [tool]
        }))
        .unwrap_err();
        assert_eq!(error.body.message, expected);
    }

    let schema_error = anthropic_request(json!({
        "model": "test-model",
        "max_tokens": 16,
        "messages": [{ "role": "user", "content": "hi" }],
        "tools": [{ "name": "BrokenTool", "input_schema": { "type": "integr" } }]
    }))
    .unwrap_err();
    assert!(
        schema_error.body.message.starts_with("tool `BrokenTool`: invalid JSON schema"),
        "unexpected error message: {}",
        schema_error.body.message
    );
}

// Replay closure: an empty generation is emitted as an empty assistant turn in
// each protocol's native shape, so that shape must replay, as nothing.
#[test]
fn empty_assistant_turns_replay_as_nothing() {
    for content in [Value::Null, json!("")] {
        let request = chat_request(json!({
            "model": "test-model",
            "messages": [
                { "role": "user", "content": "hi" },
                { "role": "assistant", "content": content },
                { "role": "user", "content": "again" }
            ]
        }))
        .unwrap();
        assert!(request
            .input
            .conversation
            .entries()
            .iter()
            .all(|entry| matches!(entry, Entry::User(_))));
    }
    let request = anthropic_request(json!({
        "model": "test-model",
        "max_tokens": 16,
        "messages": [
            { "role": "user", "content": "hi" },
            { "role": "assistant", "content": [] },
            { "role": "user", "content": "again" }
        ]
    }))
    .unwrap();
    assert!(request
        .input
        .conversation
        .entries()
        .iter()
        .all(|entry| matches!(entry, Entry::User(_))));
}

#[test]
fn empty_canonical_output_uses_each_protocols_native_empty_shape() {
    let output = magnitude_chat::output::Output::default();
    let completion = Completion {
        usage: TokenUsage::default(),
        termination: Termination::Natural,
        timings: GenerationTimings::default(),
    };
    let chat = serde_json::to_value(crate::chat::chat_completion_response(
        "chatcmpl_test".into(),
        1,
        "test-model".into(),
        output.clone(),
        &completion,
    ))
    .unwrap();
    assert!(chat["choices"][0]["message"]["content"].is_null());
    assert!(chat["choices"][0]["message"].get("tool_calls").is_none());
    let projection = responses::adapt(
        serde_json::from_value(json!({ "model": "test-model", "input": "hi" })).unwrap(),
    )
    .unwrap()
    .projection;
    let responses = serde_json::to_value(
        responses::from_result(
            "resp_test",
            1,
            "test-model",
            &projection,
            &output,
            &completion,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(responses["output"], json!([]));
    let anthropic =
        serde_json::to_value(anthropic::message("msg_test", "test-model", &output, &completion))
            .unwrap();
    assert_eq!(anthropic["content"], json!([]));
}

#[test]
fn maps_the_complete_chat_request_contract() {
    let adapted = adapt_request(request_from_json(json!({
        "model": "test-model",
        "messages": [
            {"role": "system", "content": "system"},
            {"role": "user", "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
            ]},
            {
                "role": "assistant",
                "content": null,
                "reasoning_content": "because",
                "tool_calls": [{
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call-1", "content": "result"}
        ],
        "tools": [
            {"type": "function", "function": {
                "name": "lookup",
                "description": "Look something up",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
                "strict": true
            }},
            {"type": "function", "function": { "name": "other", "parameters": {"type": "object"} }}
        ],
        "tool_choice": {
            "type": "allowed_tools",
            "allowed_tools": {
                "mode": "required",
                "tools": [{"type": "function", "function": {"name": "lookup"}}]
            }
        },
        "parallel_tool_calls": false,
        "reasoning_effort": "high",
        "thinking_budget_tokens": 64,
        "response_format": {
            "type": "json_schema",
            "json_schema": { "name": "answer", "strict": true, "schema": {"type": "object", "required": ["ok"]} }
        },
        "chat_template_kwargs": {"custom": 7},
        "stop": ["END", "STOP"],
        "max_completion_tokens": 99,
        "temperature": 0.25,
        "top_p": 0.75,
        "top_k": 20,
        "seed": 9,
        "stream": true,
        "stream_options": {"include_usage": true},
        "cache_prompt": false,
        "ignore_eos": true,
        "timings_per_token": true
    })))
    .unwrap();
    assert_eq!(
        adapted.delivery,
        ChatDelivery::Stream(StreamPlan {
            include_progress: false,
            timings_per_token: true,
            include_usage: true,
        })
    );
    let request = adapted
        .request
        .into_generation_request(SamplingDefaults::default());
    assert_eq!(request.input.conversation.system(), Some("system"));
    assert_eq!(request.input.conversation.entries().len(), 2);
    assert!(matches!(
        user(&request, 0),
        [UserPart::Text(text), UserPart::Image(image)]
            if text == "look" && image.media_type == "image/png"
    ));
    let turn = assistant(&request, 1);
    assert_eq!(turn.reasoning.as_deref(), Some("because"));
    assert_eq!(turn.tool_calls[0].call.name, "lookup");
    assert_eq!(turn.tool_calls[0].call.id, "call-1");
    assert_eq!(request.input.tools.definitions().len(), 2);
    assert_eq!(
        request.input.tools.choice(),
        &ToolChoice::Allowed {
            names: vec!["lookup".into()],
            required: true
        }
    );
    assert!(!request.input.tools.parallel());
    assert_eq!(
        request.input.reasoning,
        ReasoningIntent::Effort {
            effort: "high".into()
        }
    );
    assert_eq!(request.controls.reasoning_budget.map(|b| b.get()), Some(64));
    assert_eq!(request.input.template_arguments["custom"], json!(7));
    assert!(matches!(
        &request.input.output,
        OutputFormat::JsonSchema { name, schema }
            if name == "answer" && schema.source()["type"] == "object"
    ));
    assert_eq!(request.controls.stops, ["END", "STOP"]);
    assert_eq!(request.controls.max_output_tokens.map(|n| n.get()), Some(99));
    assert_eq!(request.controls.sampling.temperature, 0.25);
    assert_eq!(request.controls.sampling.top_p, 0.75);
    assert_eq!(request.controls.sampling.top_k, 20);
    assert_eq!(request.controls.sampling.seed, 9);
    assert_eq!(request.controls.prompt_cache, PromptCache::Disabled);
    assert_eq!(request.controls.end_of_generation, EndOfGeneration::Suppress);
}

#[test]
fn preserves_model_defaults_when_optional_controls_are_omitted() {
    let adapted = adapt_request(request_from_json(minimal_request())).unwrap();
    assert_eq!(
        adapted.delivery,
        ChatDelivery::Stream(StreamPlan {
            include_progress: false,
            timings_per_token: false,
            include_usage: false,
        })
    );
    let request = adapted
        .request
        .into_generation_request(SamplingDefaults::default());
    assert_eq!(request.input.tools.choice(), &ToolChoice::Auto);
    assert!(request.input.tools.parallel());
    assert_eq!(request.input.reasoning, ReasoningIntent::ModelDefault);
    assert!(request.controls.reasoning_budget.is_none());
    assert_eq!(request.input.output, OutputFormat::Text);
    assert!(request.input.template_arguments.is_empty());
    assert!(request.controls.stops.is_empty());
    assert_eq!(
        request.controls.prompt_cache,
        PromptCache::Allowed { partition: None }
    );
    assert_eq!(request.controls.end_of_generation, EndOfGeneration::Stop);
    assert_eq!(request.controls.sampling.temperature, 1.0);
    assert_eq!(request.controls.sampling.top_p, 0.95);
    assert_eq!(request.controls.sampling.top_k, 20);
}

// Every protocol partitions its prompt cache by `cache_salt`, rejects an
// empty or overlong salt, and shares globally without one.
#[test]
fn every_protocol_partitions_the_prompt_cache_by_cache_salt() {
    let with = |mut body: Value, fields: Value| {
        let fields = fields.as_object().unwrap().clone();
        body.as_object_mut().unwrap().extend(fields);
        body
    };
    let user = json!([{"role": "user", "content": "hi"}]);
    let chat = |fields: Value| {
        let body = with(json!({"model": "m", "messages": user}), fields);
        chat_request(body).map(|request| request.controls.prompt_cache)
    };
    let responses = |fields: Value| {
        let body = with(json!({"model": "m", "input": "hi"}), fields);
        responses_request(body).map(|request| request.controls.prompt_cache)
    };
    let anthropic = |fields: Value| {
        let body = with(
            json!({"model": "m", "max_tokens": 16, "messages": user}),
            fields,
        );
        anthropic_request(body).map(|request| request.controls.prompt_cache)
    };
    let salted = |salt: &str| PromptCache::Allowed {
        partition: Some(salt.into()),
    };
    for adapt in [
        &chat as &dyn Fn(Value) -> Result<PromptCache, crate::ApiError>,
        &responses,
        &anthropic,
    ] {
        let unsalted = PromptCache::Allowed { partition: None };
        assert_eq!(adapt(json!({})).unwrap(), unsalted);
        let salt = json!({"cache_salt": "salt-a"});
        assert_eq!(adapt(salt).unwrap(), salted("salt-a"));
        assert!(adapt(json!({"cache_salt": ""})).is_err());
        // The bound counts characters, not bytes or UTF-16 units.
        assert!(adapt(json!({"cache_salt": "é".repeat(1024)})).is_ok());
        assert!(adapt(json!({"cache_salt": "😀".repeat(1024)})).is_ok());
        assert!(adapt(json!({"cache_salt": "é".repeat(1025)})).is_err());
    }
    // A request that does not cache its prompt shares nothing, salted or not.
    let uncached = json!({"cache_prompt": false, "cache_salt": "salt-a"});
    assert_eq!(chat(uncached).unwrap(), PromptCache::Disabled);
}

// Every protocol samples with the same defaults, and each keeps the fields
// its request sets.
#[test]
fn every_protocol_samples_with_the_same_defaults() {
    let chat = |fields: Value| {
        let mut body = json!({
            "model": "test-model",
            "messages": [{ "role": "user", "content": "hello" }]
        });
        body.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        chat_request(body).unwrap().controls.sampling
    };
    let responses = |fields: Value| {
        let mut body = json!({ "model": "test-model", "input": "hello" });
        body.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        responses::adapt(serde_json::from_value(body).unwrap())
            .unwrap()
            .request
            .into_generation_request(SamplingDefaults::default())
            .controls
            .sampling
    };
    let anthropic = |fields: Value| {
        let mut body = json!({
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{ "role": "user", "content": "hello" }]
        });
        body.as_object_mut().unwrap().extend(fields.as_object().unwrap().clone());
        anthropic::adapt(serde_json::from_value(body).unwrap())
            .unwrap()
            .request
            .into_generation_request(SamplingDefaults::default())
            .controls
            .sampling
    };
    for sampled in [
        &chat as &dyn Fn(Value) -> SamplingControls,
        &responses,
        &anthropic,
    ] {
        let defaults = sampled(json!({}));
        assert_eq!(
            (defaults.temperature, defaults.top_p, defaults.top_k),
            (1.0, 0.95, 20)
        );
        let set = sampled(json!({ "temperature": 0.5, "top_p": 0.75 }));
        assert_eq!((set.temperature, set.top_p, set.top_k), (0.5, 0.75, 20));
    }
    assert_eq!(chat(json!({ "top_k": 5 })).top_k, 5);
    assert_eq!(anthropic(json!({ "top_k": 5 })).top_k, 5);
}

// Without a caller seed, identical requests sample anew instead of repeating
// the same draws; a caller seed is kept, in every protocol.
#[test]
fn an_omitted_seed_is_fresh_per_request_and_an_explicit_seed_is_kept() {
    let chat = |seed: Option<i64>| {
        let mut body = json!({
            "model": "test-model",
            "messages": [{ "role": "user", "content": "hello" }]
        });
        if let Some(seed) = seed {
            body["seed"] = json!(seed);
        }
        chat_request(body).unwrap().controls.sampling.seed
    };
    let responses = |seed: Option<i64>| {
        let mut body = json!({ "model": "test-model", "input": "hello" });
        if let Some(seed) = seed {
            body["seed"] = json!(seed);
        }
        responses::adapt(serde_json::from_value(body).unwrap())
            .unwrap()
            .request
            .into_generation_request(SamplingDefaults::default())
            .controls
            .sampling
            .seed
    };
    let anthropic = |seed: Option<i64>| {
        let mut body = json!({
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{ "role": "user", "content": "hello" }]
        });
        if let Some(seed) = seed {
            body["seed"] = json!(seed);
        }
        anthropic::adapt(serde_json::from_value(body).unwrap())
            .unwrap()
            .request
            .into_generation_request(SamplingDefaults::default())
            .controls
            .sampling
            .seed
    };
    for seeded in [&chat as &dyn Fn(Option<i64>) -> u64, &responses, &anthropic] {
        assert_ne!(seeded(None), seeded(None));
        assert_ne!(seeded(Some(-1)), seeded(Some(-1)));
        assert_eq!(seeded(Some(7)), 7);
        assert_eq!(seeded(Some(7)), seeded(Some(7)));
        assert_eq!(seeded(Some(5_000_000_000)), 5_000_000_000);
    }
}

#[test]
fn rejects_network_image_urls_before_the_executor() {
    let mut request = minimal_request();
    request["messages"] = json!([{
        "role": "user",
        "content": [{ "type": "image_url", "image_url": {"url": "https://example.invalid/image.png"} }]
    }]);
    let error = chat_request(request).unwrap_err();
    assert!(error.body.message.contains("network URLs are not supported"));
}

#[test]
fn rejects_partial_or_separated_tool_exchanges_before_model_admission() {
    let call = json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"}
        }]
    });
    for messages in [
        json!([{"role": "user", "content": "find it"}, call.clone()]),
        json!([
            {"role": "user", "content": "find it"},
            call,
            {"role": "user", "content": "interrupt"},
            {"role": "tool", "tool_call_id": "call-1", "content": "result"}
        ]),
    ] {
        let mut request = minimal_request();
        request["messages"] = messages;
        let error = chat_request(request).unwrap_err();
        assert!(error.body.message.contains("no immediately following result"));
    }
}

#[test]
fn history_preservation_does_not_conflict_with_reasoning_effort() {
    let mut request = minimal_request();
    request["reasoning_effort"] = json!("high");
    request["chat_template_kwargs"] = json!({"preserve_thinking": false});
    let request = chat_request(request).unwrap();
    assert_eq!(
        request.input.reasoning,
        ReasoningIntent::Effort {
            effort: "high".into()
        }
    );
    assert_eq!(
        request.input.template_arguments["preserve_thinking"],
        json!(false)
    );
}

#[test]
fn timing_control_accepts_tolerant_boolean_semantics() {
    for value in [
        Value::Null,
        json!(false),
        json!("true"),
        json!(1),
        json!({"enabled": true}),
    ] {
        let mut request = minimal_request();
        request["timings_per_token"] = value;
        assert_eq!(
            validate_request(request_from_json(request)).unwrap().delivery,
            ChatDelivery::Stream(StreamPlan {
                include_progress: false,
                timings_per_token: false,
                include_usage: false,
            })
        );
    }
    let mut request = minimal_request();
    request["timings_per_token"] = json!(true);
    assert_eq!(
        validate_request(request_from_json(request)).unwrap().delivery,
        ChatDelivery::Stream(StreamPlan {
            include_progress: false,
            timings_per_token: true,
            include_usage: false,
        })
    );
}

#[test]
fn maps_grammar_response_format() {
    let mut request = minimal_request();
    request["response_format"] = json!({ "type": "grammar", "grammar": "root ::= \"yes\" | \"no\"" });
    assert_eq!(
        chat_request(request).unwrap().input.output,
        OutputFormat::Grammar("root ::= \"yes\" | \"no\"".into())
    );
}

#[test]
fn rejects_conflicting_or_lossy_request_controls() {
    let error = |patch: Value| {
        let mut request = minimal_request();
        for (key, value) in patch.as_object().unwrap() {
            request[key] = value.clone();
        }
        chat_request(request).unwrap_err().body.message
    };
    assert!(error(json!({"reasoning_effort": "none", "thinking_budget_tokens": 10}))
        .contains("reasoning is disabled"));
    assert!(error(json!({"chat_template_kwargs": {"enable_thinking": false}, "thinking_budget_tokens": 10}))
        .contains("disable reasoning"));
    assert!(error(json!({"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": true}}))
        .contains("conflicts"));
    assert!(error(json!({
        "tools": [{"type": "function", "function": { "name": "known", "parameters": {"type": "object"} }}],
        "tool_choice": { "type": "function", "function": {"name": "missing"} }
    }))
    .contains("undefined tool"));
    assert!(error(json!({"response_format": { "type": "json_schema", "json_schema": {"name": "bad", "schema": 42} }}))
        .contains("JSON Schema"));
    assert!(error(json!({"response_format": {"type": "grammar", "grammar": ""}}))
        .contains("grammar must not be empty"));
    assert!(error(json!({"stop": ["END", "END"]})).contains("duplicate stop"));
    assert!(error(json!({"n": 2})).contains("n = 1"));
    assert!(error(json!({"top_p": 0})).contains("top_p"));
    assert!(error(json!({"reasoning_effort": "ultra"})).contains("reasoning_effort"));
}

#[test]
fn logit_bias_minus_hundred_suppresses_the_token() {
    let suppressed = |patch: Value| {
        let mut request = minimal_request();
        request["logit_bias"] = patch;
        chat_request(request).unwrap().controls.suppressed_tokens
    };
    assert!(chat_request(minimal_request()).unwrap().controls.suppressed_tokens.is_empty());
    assert_eq!(
        suppressed(json!({"5": -100, "7": -100.0})),
        BTreeSet::from([TokenId(5), TokenId(7)])
    );
}

#[test]
fn logit_bias_rejects_what_it_cannot_enforce() {
    let error = |bias: Value| {
        let mut request = minimal_request();
        request["logit_bias"] = bias;
        chat_request(request).unwrap_err().body.message
    };
    assert!(error(json!({"abc": -100})).contains("not a token id"));
    assert!(error(json!({"-3": -100})).contains("not a token id"));
    assert!(error(json!({"5": -50})).contains("only supports -100"));
    assert!(error(json!({"5": 100})).contains("only supports -100"));
}

#[test]
fn normalizes_disabled_aliases_to_the_none_effort() {
    let mut request = minimal_request();
    request["reasoning_effort"] = json!("off");
    assert_eq!(
        chat_request(request).unwrap().input.reasoning,
        ReasoningIntent::Effort {
            effort: "none".into()
        }
    );
}

#[test]
fn chat_reasoning_object_and_enable_thinking_share_single_reasoning_intent() {
    let adapt = |patch: Value| {
        let mut body = json!({
            "model": "test-model",
            "messages": [{ "role": "user", "content": "hi" }]
        });
        for (key, value) in patch.as_object().unwrap() {
            body[key] = value.clone();
        }
        chat_request(body)
    };

    // Valid reasoning object & enable_thinking combinations.
    let effort_none = adapt(json!({"reasoning": {"effort": "none"}})).unwrap();
    assert_eq!(
        effort_none.input.reasoning,
        ReasoningIntent::Effort {
            effort: "none".into()
        }
    );
    assert_eq!(effort_none.controls.reasoning_budget, None);

    let effort_budget =
        adapt(json!({"reasoning": {"effort": "extra-high", "max_tokens": 128}})).unwrap();
    assert_eq!(
        effort_budget.input.reasoning,
        ReasoningIntent::Effort {
            effort: "xhigh".into()
        }
    );
    assert_eq!(
        effort_budget.controls.reasoning_budget.map(|b| b.get()),
        Some(128)
    );

    let disabled = adapt(json!({"reasoning": {"enabled": false}})).unwrap();
    assert_eq!(disabled.input.reasoning, ReasoningIntent::Disabled);

    let disabled_with_none =
        adapt(json!({"reasoning": {"enabled": false, "effort": "none"}})).unwrap();
    assert_eq!(
        disabled_with_none.input.reasoning,
        ReasoningIntent::Effort {
            effort: "none".into()
        }
    );

    let enabled = adapt(json!({"reasoning": {"enabled": true, "max_tokens": 64}})).unwrap();
    assert_eq!(enabled.input.reasoning, ReasoningIntent::Enabled);
    assert_eq!(enabled.controls.reasoning_budget.map(|b| b.get()), Some(64));

    let enabled_effort =
        adapt(json!({"reasoning": {"enabled": true, "effort": "low"}})).unwrap();
    assert_eq!(
        enabled_effort.input.reasoning,
        ReasoningIntent::Effort {
            effort: "low".into()
        }
    );

    let qoder_off = adapt(json!({"enable_thinking": false})).unwrap();
    assert_eq!(qoder_off.input.reasoning, ReasoningIntent::Disabled);

    let agreeing_off = adapt(json!({
        "enable_thinking": false,
        "chat_template_kwargs": {"enable_thinking": false}
    }))
    .unwrap();
    assert_eq!(agreeing_off.input.reasoning, ReasoningIntent::Disabled);
    assert!(!agreeing_off.input.template_arguments.contains_key("enable_thinking"));

    let agreeing_on = adapt(json!({
        "enable_thinking": true,
        "chat_template_kwargs": {"enable_thinking": true}
    }))
    .unwrap();
    assert_eq!(agreeing_on.input.reasoning, ReasoningIntent::Enabled);
    assert!(!agreeing_on.input.template_arguments.contains_key("enable_thinking"));

    let qoder_on = adapt(json!({"enable_thinking": true, "thinking_budget_tokens": 32})).unwrap();
    assert_eq!(qoder_on.input.reasoning, ReasoningIntent::Enabled);
    assert_eq!(qoder_on.controls.reasoning_budget.map(|b| b.get()), Some(32));

    let empty_reasoning = adapt(json!({"reasoning": {}})).unwrap();
    assert_eq!(empty_reasoning.input.reasoning, ReasoningIntent::ModelDefault);

    // Conflicting & invalid combinations.
    for invalid in [
        json!({"reasoning_effort": "high", "reasoning": {"effort": "high"}}),
        json!({"enable_thinking": false, "reasoning": {"enabled": false}}),
        json!({"enable_thinking": true, "reasoning_effort": "high"}),
        json!({"thinking_budget_tokens": 64, "reasoning": {"max_tokens": 64}}),
        json!({"reasoning": {"effort": "high"}, "chat_template_kwargs": {"enable_thinking": true}}),
        json!({"enable_thinking": false, "chat_template_kwargs": {"enable_thinking": true}}),
        json!({"enable_thinking": true, "chat_template_kwargs": {"enable_thinking": false}}),
        json!({"enable_thinking": false, "chat_template_kwargs": {"enable_thinking": "no"}}),
        json!({"enable_thinking": false, "chat_template_kwargs": {"thinking": false}}),
        json!({"reasoning": {"enabled": false, "effort": "high"}}),
        json!({"reasoning": {"enabled": false, "max_tokens": 64}}),
        json!({"reasoning": {"enabled": false}, "thinking_budget_tokens": 64}),
        json!({"reasoning": {"enabled": true, "effort": "none"}}),
        json!({"reasoning": {"effort": "none", "max_tokens": 64}}),
        json!({"enable_thinking": false, "thinking_budget_tokens": 64}),
        json!({"reasoning": {"max_tokens": 0}}),
    ] {
        assert!(
            adapt(invalid.clone()).is_err(),
            "conflicting reasoning payload must be rejected: {invalid}"
        );
    }
}

#[test]
fn chat_accepts_qoder_and_go_sdk_compat_payload() {
    let adapted = adapt_request(request_from_json(json!({
        "model": "test-model",
        "stream": null,
        "n": null,
        "cache_prompt": null,
        "enable_thinking": false,
        "seed": -1,
        "messages": [
            {
                "role": "system",
                "content": [
                    { "type": "text", "text": "You are Qoder. " },
                    { "type": "text", "text": "Be precise." }
                ]
            },
            {
                "role": "developer",
                "content": [{ "type": "text", "text": "Follow workspace rules." }]
            },
            { "role": "user", "content": "ping the server" },
            {
                "role": "assistant",
                "content": [
                    { "type": "text", "text": "Calling ping." },
                    { "type": "refusal", "refusal": " (no external network)" }
                ],
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "ping", "arguments": "{}" }
                }]
            },
            { "role": "tool", "tool_call_id": "call_1", "content": null },
            {
                "role": "developer",
                "content": [{ "type": "text", "text": "Mid-turn reminder." }]
            },
            {
                "role": "assistant",
                "content": "Done.",
                "tool_calls": null
            },
            { "role": "user", "content": "thanks" }
        ],
        "tools": [
            {
                "type": "function",
                "function": { "name": "ping" }
            },
            {
                "type": "function",
                "function": {
                    "name": "list_files",
                    "parameters": {
                        "type": "object",
                        "properties": null,
                        "required": null
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "noop",
                    "parameters": null
                }
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "reply",
                "schema": { "type": "object", "required": null },
                "strict": null
            }
        }
    })))
    .unwrap();

    assert_eq!(adapted.delivery, ChatDelivery::Complete);
    let request = adapted
        .request
        .into_generation_request(SamplingDefaults::default());
    assert_eq!(request.input.reasoning, ReasoningIntent::Disabled);
    assert_eq!(
        request.controls.prompt_cache,
        PromptCache::Allowed { partition: None }
    );
    assert_eq!(
        request.input.conversation.system(),
        Some("You are Qoder. Be precise.\nFollow workspace rules.")
    );
    assert_eq!(request.input.conversation.entries().len(), 5);
    let first_assistant = assistant(&request, 1);
    assert_eq!(
        first_assistant.text.as_deref(),
        Some("Calling ping. (no external network)")
    );
    assert!(first_assistant.tool_calls[0].result.is_empty());
    assert_eq!(
        user(&request, 2),
        [UserPart::Text("Mid-turn reminder.".into())]
    );
    assert_eq!(assistant(&request, 3).text.as_deref(), Some("Done."));
    assert_eq!(request.input.tools.definitions().len(), 3);
    assert!(request.input.tools.definitions()[0]
        .parameters
        .source()
        .is_empty());
    assert!(request.input.tools.definitions()[2]
        .parameters
        .source()
        .is_empty());
}

#[test]
fn chat_validates_content_parts_by_role_and_rejects_bad_tool_parameters() {
    // System, developer, and assistant reject image_url parts.
    for role in ["system", "developer", "assistant"] {
        let error = chat_request(json!({
            "model": "test-model",
            "messages": [
                {
                    "role": role,
                    "content": [{ "type": "image_url", "image_url": { "url": "data:image/png;base64,AA==" } }]
                },
                { "role": "user", "content": "hi" }
            ]
        }))
        .unwrap_err();
        assert!(error.body.message.contains("images are not valid"), "{role}: {}", error.body.message);
    }

    // Refusal parts are rejected outside assistant messages.
    for role in ["system", "developer", "user"] {
        let error = chat_request(json!({
            "model": "test-model",
            "messages": [
                {
                    "role": role,
                    "content": [{ "type": "refusal", "refusal": "nope" }]
                },
                { "role": "user", "content": "hi" }
            ]
        }))
        .unwrap_err();
        assert!(error.body.message.contains("refusal"), "{role}: {}", error.body.message);
    }

    // Non-object tool parameters are still rejected.
    let error = chat_request(json!({
        "model": "test-model",
        "messages": [{ "role": "user", "content": "hi" }],
        "tools": [{ "type": "function", "function": { "name": "bad", "parameters": "not-an-object" } }]
    }))
    .unwrap_err();
    assert!(error.body.message.contains("JSON Schema object"));
}

#[test]
fn responses_accepts_optional_parameters_nullable_defaults_text_without_format_and_mid_developer() {
    let adapted = responses::adapt(
        serde_json::from_value(json!({
            "model": "test-model",
            "stream": null,
            "text": { "verbosity": "low" },
            "tools": [
                { "type": "function", "name": "ping" },
                { "type": "function", "name": "reset", "parameters": null }
            ],
            "input": [
                { "role": "user", "content": "start" },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{ "type": "output_text", "text": "ok", "annotations": null }]
                },
                { "role": "developer", "content": "mid-turn rule" },
                { "role": "user", "content": "continue" }
            ]
        }))
        .unwrap(),
    )
    .unwrap();
    let request = adapted
        .request
        .into_generation_request(SamplingDefaults::default());
    assert_eq!(request.input.output, OutputFormat::Text);
    assert_eq!(request.input.tools.definitions().len(), 2);
    assert!(request.input.tools.definitions()[0]
        .parameters
        .source()
        .is_empty());
    assert_eq!(request.input.conversation.entries().len(), 4);
    assert_eq!(
        user(&request, 2),
        [UserPart::Text("mid-turn rule".into())]
    );

    // Explicit null format and null strict on json_schema also work.
    let null_format = responses_request(json!({
        "model": "test-model",
        "text": { "format": null },
        "input": "hi"
    }))
    .unwrap();
    assert_eq!(null_format.input.output, OutputFormat::Text);

    let null_strict = responses_request(json!({
        "model": "test-model",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "ans",
                "schema": { "type": "object", "required": null },
                "strict": null
            }
        },
        "input": "hi"
    }))
    .unwrap();
    assert!(matches!(null_strict.input.output, OutputFormat::JsonSchema { .. }));

    // Non-object parameters on Responses function tool are rejected.
    assert!(responses_request(json!({
        "model": "test-model",
        "input": "hi",
        "tools": [{ "type": "function", "name": "bad", "parameters": 42 }]
    }))
    .is_err());
}

#[test]
fn anthropic_accepts_empty_system_nullable_defaults_and_empty_text_blocks() {
    for system in [json!(""), json!([]), json!([{ "type": "text", "text": "" }])] {
        let request = anthropic_request(json!({
            "model": "test-model",
            "max_tokens": 16,
            "system": system,
            "stop_sequences": null,
            "stream": null,
            "tools": null,
            "tool_choice": { "type": "auto", "disable_parallel_tool_use": null },
            "messages": [
                { "role": "user", "content": [{ "type": "text", "text": "" }, { "type": "text", "text": "hello" }] },
                { "role": "assistant", "content": [{ "type": "text", "text": "" }] },
                { "role": "assistant", "content": [
                    { "type": "thinking", "thinking": "" },
                    { "type": "tool_use", "id": "toolu_1", "name": "ping", "input": {} }
                ] },
                { "role": "user", "content": [
                    { "type": "tool_result", "tool_use_id": "toolu_1", "content": "", "is_error": null },
                    { "type": "text", "text": "" }
                ] }
            ]
        }))
        .unwrap();
        assert!(request.input.conversation.system().is_none());
        assert_eq!(request.input.conversation.entries().len(), 2);
        assert_eq!(user(&request, 0), [UserPart::Text("hello".into())]);
        let turn = assistant(&request, 1);
        assert!(turn.reasoning.is_none());
        assert!(turn.tool_calls[0].result.is_empty());
    }
}

// ---------------------------------------------------------------------------
// HTTP behavior

#[tokio::test]
async fn request_bodies_larger_than_the_axum_default_limit_reach_the_handler() {
    let oversized = "x".repeat(3 * 1024 * 1024);
    assert!(oversized.len() < crate::MAX_HTTP_BODY_BYTES);
    let (status, _) = post_chat(
        Scripted::new(Script::text("hello")),
        json!({ "model": "test-model", "messages": [{ "role": "user", "content": oversized }] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
}

#[tokio::test]
async fn fake_model_serves_openai_compatible_sse() {
    let reply = send(
        app(Scripted::new(Script::text("hello world"))),
        "/v1/chat/completions",
        &[],
        minimal_request(),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.headers["content-type"], "text/event-stream");
    assert!(reply.headers.contains_key("x-request-id"));
    assert!(reply.body.contains("chat.completion.chunk"));
    assert!(reply.body.contains("data: [DONE]"));
}

#[tokio::test]
async fn chat_defaults_to_one_non_streaming_completion() {
    let reply = send(
        app(Scripted::new(Script::text("hello world"))),
        "/v1/chat/completions",
        &[],
        json!({ "model": "test-model", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.headers["content-type"], "application/json");
    let body: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(body["object"], "chat.completion");
    assert_eq!(body["choices"][0]["message"]["role"], "assistant");
    assert_eq!(body["choices"][0]["message"]["content"], "hello world");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], 11);
    assert_eq!(body["usage"]["completion_tokens"], 7);
    assert_eq!(body["timings"]["predicted_n"], 7);
}

#[tokio::test]
async fn streams_cumulative_timings_on_group_terminal_deltas() {
    let script = Script::timed(vec![
        (OutputEvent::ReasoningDelta("buffered group prefix".into()), None),
        (
            OutputEvent::TextDelta("first group end".into()),
            Some(snapshot(1, 0.001)),
        ),
        (
            OutputEvent::TextDelta("second group".into()),
            Some(snapshot(2, 4.0)),
        ),
    ]);
    let mut request = minimal_request();
    request["timings_per_token"] = json!(true);
    let (status, body) = post_chat(Scripted::new(script), request).await;
    assert_eq!(status, StatusCode::OK);
    let chunks = stream_json(&body);
    assert_eq!(chunks.len(), 5);
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(chunks[0].get("timings").is_none());
    assert_eq!(
        chunks[1]["choices"][0]["delta"]["reasoning_content"],
        "buffered group prefix"
    );
    assert!(chunks[1].get("timings").is_none());
    assert_eq!(chunks[2]["timings"]["predicted_n"], 1);
    assert_eq!(chunks[2]["timings"]["predicted_ms"], 0.001);
    assert_eq!(chunks[3]["timings"]["predicted_n"], 2);
    assert_eq!(chunks[3]["timings"]["predicted_ms"], 4.0);
    let terminal = &chunks[4];
    assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
    assert_eq!(terminal["timings"]["predicted_n"], 7);
    let fields = terminal["timings"]
        .as_object()
        .unwrap()
        .keys()
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    assert_eq!(
        fields,
        BTreeSet::from([
            "cache_n",
            "parser_ms",
            "predicted_ms",
            "predicted_n",
            "predicted_per_second",
            "predicted_per_token_ms",
            "prompt_ms",
            "prompt_n",
            "prompt_per_second",
            "prompt_per_token_ms",
            "sampler_ms",
            "time_to_first_token_ms",
        ])
    );
    assert_eq!(terminal["timings"]["cache_n"], 0);
    assert_eq!(terminal["timings"]["prompt_n"], 11);
    assert_eq!(terminal["timings"]["prompt_per_second"], 5_500.0);
    assert_eq!(terminal["timings"]["time_to_first_token_ms"], 4.0);
}

#[tokio::test]
async fn first_sample_without_semantic_delta_attaches_timing_to_role() {
    let script = Script::timed(vec![(OutputEvent::Started, Some(snapshot(1, 0.001)))]);
    let mut request = minimal_request();
    request["timings_per_token"] = json!(true);
    request["stream_options"] = json!({"include_usage": true});
    let (status, body) = post_chat(Scripted::new(script), request).await;
    assert_eq!(status, StatusCode::OK);
    let chunks = stream_json(&body);
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert!(chunks[0]["choices"][0]["delta"]["content"].is_null());
    assert_eq!(chunks[0]["timings"]["predicted_n"], 1);
    assert_eq!(chunks[1]["choices"][0]["finish_reason"], "stop");
    assert!(chunks[1].get("timings").is_none());
    assert_eq!(chunks[2]["choices"], json!([]));
    assert_eq!(chunks[2]["timings"]["predicted_n"], 7);
}

#[tokio::test]
async fn start_timing_is_kept_when_per_token_timings_are_off() {
    let script = Script::timed(vec![(OutputEvent::Started, Some(snapshot(1, 0.001)))]);
    let (_, body) = post_chat(Scripted::new(script), minimal_request()).await;
    let chunks = stream_json(&body);
    assert_eq!(chunks[0]["timings"]["predicted_n"], 1);
    assert_eq!(chunks[1]["timings"]["predicted_n"], 7);

    let script = Script::timed(vec![(
        OutputEvent::TextDelta("answer".into()),
        Some(snapshot(1, 0.5)),
    )]);
    let (_, body) = post_chat(Scripted::new(script), minimal_request()).await;
    let chunks = stream_json(&body);
    assert!(chunks[0].get("timings").is_none());
    assert!(chunks[1].get("timings").is_none());
    assert_eq!(chunks[2]["timings"]["predicted_n"], 7);
}

fn tool_call_output() -> Vec<OutputEvent> {
    vec![
        OutputEvent::ReasoningDelta("thought".into()),
        OutputEvent::TextDelta("answer".into()),
        OutputEvent::ToolCallStarted {
            index: 0,
            id: "call-1".into(),
            name: "lookup".into(),
        },
        OutputEvent::ToolInputDelta {
            index: 0,
            fragment: "{}".into(),
        },
        OutputEvent::ToolCallFinished { index: 0 },
    ]
}

#[tokio::test]
async fn streams_reasoning_content_tool_calls_finish_usage_and_timings() {
    let mut request = minimal_request();
    request["stream_options"] = json!({"include_usage": true});
    let (status, body) =
        post_chat(Scripted::new(Script::output(tool_call_output())), request).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("data: [DONE]"));
    let chunks = stream_json(&body);
    assert_eq!(chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(chunks[1]["choices"][0]["delta"]["reasoning_content"], "thought");
    assert_eq!(chunks[2]["choices"][0]["delta"]["content"], "answer");
    assert_eq!(chunks[3]["choices"][0]["delta"]["tool_calls"][0]["id"], "call-1");
    assert_eq!(
        chunks[3]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"],
        "lookup"
    );
    assert_eq!(chunks[5]["choices"][0]["finish_reason"], "tool_calls");
    assert!(chunks[5].get("timings").is_none());
    assert_eq!(chunks[6]["choices"], json!([]));
    assert_eq!(chunks[6]["usage"]["prompt_tokens"], 11);
    assert_eq!(chunks[6]["usage"]["completion_tokens"], 7);
    assert_eq!(chunks[6]["usage"]["total_tokens"], 18);
    assert_eq!(chunks[6]["timings"]["prompt_ms"], 2.0);
    assert_eq!(chunks[6]["timings"]["predicted_per_second"], 6_000.0 / 3.0);
    assert_eq!(chunks[6]["timings"]["predicted_per_token_ms"], 3.0 / 6.0);
}

#[tokio::test]
async fn non_streaming_chat_assembles_tool_calls_from_the_same_events() {
    let (status, body) = post_chat(
        Scripted::new(Script::output(tool_call_output())),
        json!({ "model": "test-model", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK);
    let body: Value = serde_json::from_str(&body).unwrap();
    let message = &body["choices"][0]["message"];
    assert_eq!(message["reasoning_content"], "thought");
    assert_eq!(message["content"], "answer");
    assert_eq!(message["tool_calls"][0]["function"]["arguments"], "{}");
    assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
}

#[tokio::test]
async fn failure_after_commit_is_an_explicit_stream_error_without_success_sentinel() {
    let mut script = Script::text("partial");
    script.failure = Some(ServingError::Request(RequestError::DeviceLost {
        reason: "scripted failure".into(),
    }));
    let (status, body) = post_chat(Scripted::new(script), minimal_request()).await;
    assert_eq!(status, StatusCode::OK);
    assert!(body.contains("event: error"));
    assert!(!body.contains("data: [DONE]"));
    let error = stream_json(&body).pop().unwrap();
    assert_eq!(error["error"]["type"], "server_error");
    assert_eq!(error["error"]["code"], "device_lost");
    assert!(error["error"]["message"]
        .as_str()
        .unwrap()
        .contains("scripted failure"));
}

#[tokio::test]
async fn streaming_context_overflow_uses_protocol_native_http_errors() {
    let (status, body) = post_chat(Scripted::new(Script::refused(context_overflow())), minimal_request()).await;
    assert_eq!(status, StatusCode::BAD_REQUEST);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap(),
        json!({
            "error": {
                "message": "prompt is too long: 1 tokens leave no generation capacity in a 1-token context",
                "type": "invalid_request_error",
                "param": "messages",
                "code": "context_length_exceeded"
            }
        })
    );

    let reply = send(
        app(Scripted::new(Script::refused(context_overflow()))),
        "/v1/responses",
        &[],
        json!({ "model": "test-model", "input": "hi", "stream": true }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    let body: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(body["error"]["code"], "context_length_exceeded");
    assert_eq!(body["error"]["param"], "input");

    let reply = send(
        app(Scripted::new(Script::refused(context_overflow()))),
        "/anthropic/v1/messages",
        ANTHROPIC,
        json!({
            "model": "test-model",
            "max_tokens": 32,
            "stream": true,
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    let body: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(
        body["error"]["message"],
        "prompt is too long: 1 tokens leave no generation capacity in a 1-token context"
    );
    assert!(body["request_id"].as_str().is_some());
    assert!(reply.headers.contains_key("request-id"));
}

#[tokio::test]
async fn engine_admission_refusals_map_to_integration_error_codes() {
    for (error, status, code) in [
        (RequestError::Overloaded, StatusCode::SERVICE_UNAVAILABLE, "overloaded"),
        (
            RequestError::InsufficientMemory(magnitude_engine::error::InsufficientMemory {
                required: 2,
                available: 1,
            }),
            StatusCode::SERVICE_UNAVAILABLE,
            "insufficient_memory",
        ),
    ] {
        let (reply_status, body) = post_chat(
            Scripted::new(Script::refused(ServingError::Request(error))),
            minimal_request(),
        )
        .await;
        assert_eq!(reply_status, status);
        let body: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(body["error"]["code"], code);
    }
}

#[tokio::test]
async fn explicit_progress_streams_report_context_overflow_in_stream() {
    let reply = send(
        app(Scripted::new(Script::refused(context_overflow()))),
        "/v1/chat/completions",
        PROGRESS,
        minimal_request(),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.body.contains("event: error"));
    assert!(reply.body.contains("context_length_exceeded"));
    assert!(!reply.body.contains("data: [DONE]"));

    let reply = send(
        app(Scripted::new(Script::refused(context_overflow()))),
        "/v1/responses",
        PROGRESS,
        json!({ "model": "test-model", "input": "hi", "stream": true }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.body.contains("response.failed"));
    assert!(reply.body.contains("context_length_exceeded"));
}

#[tokio::test]
async fn chat_progress_is_present_only_when_explicitly_requested() {
    let script = || {
        let mut script = Script::text("hello");
        script.progress = vec![Progress::Preparing, Progress::Queued];
        script
    };
    let (status, body) = post_chat(Scripted::new(script()), minimal_request()).await;
    assert_eq!(status, StatusCode::OK);
    assert!(stream_json(&body)
        .iter()
        .all(|chunk| chunk.get("progress").is_none()));

    let reply = send(
        app(Scripted::new(script())),
        "/v1/chat/completions",
        PROGRESS,
        minimal_request(),
    )
    .await;
    let chunks = stream_json(&reply.body);
    assert!(chunks.iter().any(|chunk| chunk["progress"]
        == json!({ "phase": "model_loading", "stage": "loading_weights", "fraction": 0.5 })));
    assert!(chunks
        .iter()
        .any(|chunk| chunk["progress"]["phase"] == "queued" && chunk["choices"] == json!([])));
}

#[tokio::test]
async fn responses_progress_reports_loading_and_queue_events() {
    let mut script = Script::text("hello");
    script.progress = vec![Progress::Queued];
    let reply = send(
        app(Scripted::new(script)),
        "/v1/responses",
        PROGRESS,
        json!({ "model": "test-model", "input": "hi", "stream": true }),
    )
    .await;
    // The same loading progress as Chat Completions.
    assert!(reply
        .body
        .contains(r#""progress":{"phase":"model_loading","stage":"loading_weights","fraction":0.5}"#));
    assert!(reply.body.contains("\"phase\":\"queued\""));
    assert!(reply.body.contains("event: response.completed"));
}

#[tokio::test]
async fn every_local_protocol_forwards_a_normalized_reasoning_effort() {
    let source = Scripted::new(Script::text("hello"));
    let observed = source.observed.clone();
    let app = app(source);
    let (status, _) = {
        let reply = send(
            app.clone(),
            "/v1/chat/completions",
            &[],
            json!({ "model": "test-model", "reasoning_effort": "extra-high", "messages": [{ "role": "user", "content": "hi" }] }),
        )
        .await;
        (reply.status, reply.body)
    };
    assert_eq!(status, StatusCode::OK);
    let reply = send(
        app.clone(),
        "/v1/responses",
        &[],
        json!({ "model": "test-model", "reasoning": { "effort": "medium" }, "input": "hi" }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    let reply = send(
        app,
        "/anthropic/v1/messages",
        ANTHROPIC,
        json!({
            "model": "test-model",
            "max_tokens": 32,
            "output_config": { "effort": "medium" },
            "messages": [{ "role": "user", "content": "hi" }]
        }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    let requests = observed.requests.lock().unwrap();
    let efforts = requests
        .iter()
        .map(|(_, request)| request.input.reasoning.clone())
        .collect::<Vec<_>>();
    assert_eq!(
        efforts,
        [
            ReasoningIntent::Effort { effort: "xhigh".into() },
            ReasoningIntent::Effort { effort: "medium".into() },
            ReasoningIntent::Effort { effort: "medium".into() },
        ]
    );
}

#[tokio::test]
async fn responses_stream_uses_the_same_model_pipeline() {
    let reply = send(
        app(Scripted::new(Script::text("hello"))),
        "/v1/responses",
        &[],
        json!({ "model": "test-model", "input": "hi", "stream": true }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    assert!(reply.body.contains("event: response.created"));
    assert!(reply.body.contains("event: response.in_progress"));
    assert!(reply.body.contains("event: response.output_text.delta"));
    assert!(reply.body.contains("event: response.completed"));
    assert!(reply.body.contains("\"sequence_number\":0"));
}

#[tokio::test]
async fn responses_supports_typed_non_streaming_requests() {
    let reply = send(
        app(Scripted::new(Script::text("hello"))),
        "/v1/responses",
        &[],
        json!({
            "model": "test-model",
            "instructions": "answer precisely",
            "max_output_tokens": 17,
            "temperature": 0.2,
            "top_p": 0.8,
            "parallel_tool_calls": false,
            "metadata": { "trace": "test" },
            "tools": [{
                "type": "function",
                "name": "lookup",
                "description": "Look up a value",
                "parameters": { "type": "object" },
                "strict": true
            }],
            "tool_choice": "required",
            "input": [{ "type": "message", "role": "user", "content": [{ "type": "input_text", "text": "hi" }] }]
        }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    let body: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(body["object"], "response");
    assert_eq!(body["status"], "completed");
    assert_eq!(body["output"][0]["content"][0]["text"], "hello");
    assert_eq!(body["usage"]["output_tokens"], 7);
    assert_eq!(body["usage"]["output_tokens_details"]["reasoning_tokens"], 1);
    assert_eq!(body["instructions"], "answer precisely");
    assert_eq!(body["max_output_tokens"], 17);
    assert_eq!(body["temperature"], 0.2);
    assert_eq!(body["top_p"], 0.8);
    assert_eq!(body["parallel_tool_calls"], false);
    assert_eq!(body["tool_choice"], "required");
    assert_eq!(body["tools"][0]["name"], "lookup");
    assert_eq!(body["metadata"]["trace"], "test");
}

#[tokio::test]
async fn responses_streams_reasoning_and_function_call_items() {
    let reply = send(
        app(Scripted::new(Script::output(tool_call_output()))),
        "/v1/responses",
        &[],
        json!({ "model": "test-model", "input": "hi", "stream": true }),
    )
    .await;
    let events = stream_json(&reply.body);
    let kinds = events
        .iter()
        .map(|event| event["type"].as_str().unwrap().to_owned())
        .collect::<Vec<_>>();
    for expected in [
        "response.reasoning_summary_text.delta",
        "response.output_text.delta",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.completed",
    ] {
        assert!(kinds.iter().any(|kind| kind == expected), "{expected} in {kinds:?}");
    }
    let completed = events.last().unwrap();
    let items = completed["response"]["output"].as_array().unwrap();
    assert_eq!(
        items.iter().map(|item| item["type"].clone()).collect::<Vec<_>>(),
        [json!("reasoning"), json!("message"), json!("function_call")]
    );
    let sequence = events
        .iter()
        .map(|event| event["sequence_number"].as_u64().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(sequence, (0..sequence.len() as u64).collect::<Vec<_>>());
}

async fn start_response(script: Script) -> responses::ResponseStream {
    let request = serde_json::from_value(json!({ "model": "test-model", "input": "hi", "stream": true }))
        .expect("request must decode");
    responses::start_response_stream(
        Serving::new(Arc::new(Scripted::new(script))),
        &axum::http::HeaderMap::new(),
        request,
    )
    .await
    .unwrap_or_else(|error| panic!("{}", error.body.message))
}

/// Items conclude in `output_index` order even when a message follows a tool
/// call, and the concluded output is exactly the response's `output`.
#[tokio::test]
async fn responses_conclude_items_in_output_order() {
    let mut stream = start_response(Script::output(vec![
        OutputEvent::ToolCallStarted {
            index: 0,
            id: "call-1".into(),
            name: "lookup".into(),
        },
        OutputEvent::ToolInputDelta {
            index: 0,
            fragment: "{}".into(),
        },
        OutputEvent::ToolCallFinished { index: 0 },
        OutputEvent::TextDelta("after".into()),
    ]))
    .await;
    let mut done = Vec::new();
    let mut output = Value::Null;
    while let Some(event) = stream.events.recv().await {
        match event["type"].as_str().unwrap() {
            "response.output_item.done" => {
                done.push((event["output_index"].clone(), event["item"].clone()));
            }
            "response.completed" => output = event["response"]["output"].clone(),
            _ => {}
        }
    }
    assert_eq!(
        done.iter().map(|(index, _)| index.clone()).collect::<Vec<_>>(),
        [json!(0), json!(1)]
    );
    assert_eq!(
        Value::Array(done.into_iter().map(|(_, item)| item).collect()),
        output
    );
    assert_eq!(output[0]["type"], "function_call");
    assert_eq!(Value::Array(stream.concluded.await.unwrap()), output);
}

/// Long cold prefills (> 900 s) emit ignored internal `Progress::Prefill` ticks
/// every 200 ms while producing no tokens. Standard OpenAI Chat Completions
/// clients ignore SSE comments (`:\n\n`) and time out (e.g. Hermes at 900 s)
/// unless valid `chat.completion.chunk` data frames arrive periodically.
#[tokio::test(start_paused = true)]
async fn a_silent_chat_stream_keeps_emitting_keepalive_chunks_past_900s() {
    let mut script = Script::text("hello");
    script.admission = Ok(100_000);
    script.prefill_duration = Duration::from_secs(960);

    let response = app(Scripted::new(script))
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(minimal_request().to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let mut body = response.into_body();
    let mut buffer = String::new();
    let mut last_data_at = tokio::time::Instant::now();
    let mut keepalives = 0_usize;
    let mut chunks = Vec::new();
    let mut saw_done = false;

    while let Some(frame) = body.frame().await {
        let bytes = frame.unwrap().into_data().unwrap();
        buffer.push_str(std::str::from_utf8(&bytes).unwrap());
        while let Some(newline) = buffer.find('\n') {
            let line = buffer[..newline].trim_end_matches('\r').to_owned();
            buffer.drain(..=newline);
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            let gap = last_data_at.elapsed();
            assert!(
                gap <= STREAM_KEEPALIVE_INTERVAL + Duration::from_secs(1),
                "chat stream emitted no data chunk for {gap:?}"
            );
            last_data_at = tokio::time::Instant::now();
            if payload == "[DONE]" {
                saw_done = true;
                continue;
            }
            let chunk: Value = serde_json::from_str(payload).unwrap();
            assert_eq!(chunk["object"], "chat.completion.chunk");
            if chunk["choices"] == json!([]) {
                assert!(chunk.get("progress").is_none());
                assert!(chunk.get("usage").is_none());
                assert!(chunk.get("timings").is_none());
                keepalives += 1;
            }
            chunks.push(chunk);
        }
    }

    assert!(saw_done);
    assert!(
        keepalives >= 30,
        "expected periodic keepalive chunks across 960 s prefill, got {keepalives}"
    );
    let content_chunks: Vec<&Value> = chunks
        .iter()
        .filter(|chunk| chunk["choices"] != json!([]))
        .collect();
    assert_eq!(content_chunks[0]["choices"][0]["delta"]["role"], "assistant");
    assert_eq!(content_chunks[1]["choices"][0]["delta"]["content"], "hello");
    assert_eq!(content_chunks[2]["choices"][0]["finish_reason"], "stop");
}

/// Long cold prefills on Anthropic Messages emit standard `event: ping`
/// keepalives even while internal `Progress::Prefill` events tick every 200 ms.
#[tokio::test(start_paused = true)]
async fn a_silent_anthropic_stream_keeps_emitting_ping_events_past_900s() {
    let mut script = Script::text("hello");
    script.admission = Ok(100_000);
    script.prefill_duration = Duration::from_secs(960);

    let request = json!({
        "model": "test-model",
        "max_tokens": 32,
        "stream": true,
        "messages": [{ "role": "user", "content": "hi" }]
    });
    let response = app(Scripted::new(script))
        .oneshot(
            Request::post("/anthropic/v1/messages")
                .header("content-type", "application/json")
                .header("anthropic-version", "2023-06-01")
                .body(Body::from(request.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);

    let mut body = response.into_body();
    let mut buffer = String::new();
    let mut last_event_name: Option<String> = None;
    let mut last_data_at = tokio::time::Instant::now();
    let mut pings = 0_usize;
    let mut events = Vec::new();

    while let Some(frame) = body.frame().await {
        let bytes = frame.unwrap().into_data().unwrap();
        buffer.push_str(std::str::from_utf8(&bytes).unwrap());
        while let Some(newline) = buffer.find('\n') {
            let line = buffer[..newline].trim_end_matches('\r').to_owned();
            buffer.drain(..=newline);
            if let Some(name) = line.strip_prefix("event: ") {
                last_event_name = Some(name.to_owned());
                continue;
            }
            let Some(payload) = line.strip_prefix("data: ") else {
                continue;
            };
            let gap = last_data_at.elapsed();
            assert!(
                gap <= STREAM_KEEPALIVE_INTERVAL + Duration::from_secs(1),
                "anthropic stream emitted no data event for {gap:?}"
            );
            last_data_at = tokio::time::Instant::now();
            let event: Value = serde_json::from_str(payload).unwrap();
            if event["type"] == "ping" {
                assert_eq!(last_event_name.as_deref(), Some("ping"));
                pings += 1;
            }
            events.push(event);
        }
    }

    assert!(
        pings >= 30,
        "expected periodic Anthropic ping events across 960 s prefill, got {pings}"
    );
    assert_eq!(events.first().unwrap()["type"], "message_start");
    assert_eq!(events.last().unwrap()["type"], "message_stop");
    assert!(events.iter().any(|event| {
        event["type"] == "content_block_delta" && event["delta"]["text"] == "hello"
    }));
}

/// Clients such as Codex abandon a Responses stream (SSE or WebSocket) after
/// minutes without a protocol event. Long prefills with ignored internal
/// progress ticks and silent compactions must both keep reporting
/// `response.in_progress` with monotonic sequence numbers.
#[tokio::test(start_paused = true)]
async fn a_silent_response_stream_keeps_reporting_in_progress() {
    for input in [
        json!("hi"),
        json!([{ "role": "user", "content": "hi" }, { "type": "compaction_trigger" }]),
    ] {
        let mut script = Script::text("partial");
        script.admission = Ok(100_000);
        script.prefill_duration = Duration::from_secs(960);
        script.hang = true;
        let request = serde_json::from_value(
            json!({ "model": "test-model", "input": input, "stream": true }),
        )
        .expect("request must decode");
        let mut stream = responses::start_response_stream(
            Serving::new(Arc::new(Scripted::new(script))),
            &axum::http::HeaderMap::new(),
            request,
        )
        .await
        .unwrap_or_else(|error| panic!("{}", error.body.message));
        let started = tokio::time::Instant::now();
        let mut reports = 0_usize;
        let mut expected_sequence = 0_u64;
        while started.elapsed() < Duration::from_secs(960) {
            let event = tokio::time::timeout(
                STREAM_KEEPALIVE_INTERVAL + Duration::from_secs(1),
                stream.events.recv(),
            )
            .await
            .unwrap_or_else(|_| panic!("the stream went silent past keepalive interval: {input}"))
            .expect("the stream stays open");
            assert_eq!(event["sequence_number"], json!(expected_sequence));
            expected_sequence += 1;
            reports += usize::from(event["type"] == "response.in_progress");
        }
        assert!(reports >= 30, "expected >= 30 in_progress reports, got {reports}");
    }
}

#[tokio::test]
async fn a_failed_response_concludes_nothing() {
    let mut script = Script::text("partial");
    script.failure = Some(ServingError::Request(RequestError::DeviceLost {
        reason: "scripted failure".into(),
    }));
    let mut stream = start_response(script).await;
    let mut last = Value::Null;
    while let Some(event) = stream.events.recv().await {
        last = event;
    }
    assert_eq!(last["type"], "response.failed");
    assert!(stream.concluded.await.is_err());
}

#[tokio::test]
async fn anthropic_messages_echoes_the_gateway_alias_without_leaking_it_to_inference() {
    let source = Scripted::new(Script::text("hello"));
    let observed = source.observed.clone();
    let reply = send(
        app(source),
        "/anthropic/v1/messages",
        &[
            ("anthropic-version", "2023-06-01"),
            ("Magnitude-Gateway-Model", "anthropic-local/test-model"),
        ],
        json!({ "model": "test-model", "max_tokens": 32, "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    let body: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(body["type"], "message");
    assert_eq!(body["model"], "anthropic-local/test-model");
    assert_eq!(body["content"][0]["text"], "hello");
    assert_eq!(body["stop_reason"], "end_turn");
    assert_eq!(observed.requests.lock().unwrap()[0].0, "test-model");
}

#[tokio::test]
async fn anthropic_count_tokens_is_host_only() {
    let source = Scripted::new(Script::text("unused"));
    let observed = source.observed.clone();
    let reply = send(
        app(source),
        "/anthropic/v1/messages/count_tokens",
        ANTHROPIC,
        // The endpoint takes no generation controls: no `max_tokens`.
        json!({ "model": "test-model", "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(
        serde_json::from_str::<Value>(&reply.body).unwrap(),
        json!({ "input_tokens": 1 })
    );
    assert_eq!(observed.invocations.load(Ordering::Relaxed), 0);
    assert_eq!(observed.counted.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn anthropic_accepts_any_protocol_version_or_none() {
    for headers in [&[("anthropic-version", "2026-10-21")][..], &[]] {
        let reply = send(
            app(Scripted::new(Script::text("hello"))),
            "/anthropic/v1/messages",
            headers,
            json!({ "model": "test-model", "max_tokens": 32, "messages": [{ "role": "user", "content": "hi" }] }),
        )
        .await;
        assert_eq!(reply.status, StatusCode::OK);
    }
}

#[tokio::test]
async fn anthropic_stream_follows_message_and_content_block_lifecycle() {
    let reply = send(
        app(Scripted::new(Script::output(tool_call_output()))),
        "/anthropic/v1/messages",
        ANTHROPIC,
        json!({ "model": "test-model", "max_tokens": 32, "stream": true, "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    let body = reply.body;
    let start = body.find("event: message_start").unwrap();
    let block = body.find("event: content_block_start").unwrap();
    let delta = body.find("event: content_block_delta").unwrap();
    let stop = body.find("event: content_block_stop").unwrap();
    let message_stop = body.find("event: message_stop").unwrap();
    assert!(start < block && block < delta && delta < stop && stop < message_stop);
    assert!(body.contains("\"input_tokens\":11"));
    assert!(body.contains("\"thinking_delta\""));
    assert!(body.contains("\"signature_delta\""));
    assert!(body.contains("\"input_json_delta\""));
    assert!(body.contains("\"stop_reason\":\"tool_use\""));
}

/// Anthropic streams one content block at a time: a block stops before the
/// next one starts. The official TypeScript SDK's `MessageStream` reports the
/// last started block on every `content_block_stop`, so blocks left open
/// until the end reach its `contentBlock` listeners as the last block repeated.
#[tokio::test]
async fn anthropic_stream_stops_each_content_block_before_the_next_starts() {
    let reply = send(
        app(Scripted::new(Script::output(tool_call_output()))),
        "/anthropic/v1/messages",
        ANTHROPIC,
        json!({ "model": "test-model", "max_tokens": 32, "stream": true, "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    let lifecycle = stream_json(&reply.body)
        .into_iter()
        .filter_map(|event| {
            let index = &event["index"];
            match event["type"].as_str()? {
                "content_block_start" => Some(format!("start {index}")),
                "content_block_delta" => {
                    Some(format!("{} {index}", event["delta"]["type"].as_str()?))
                }
                "content_block_stop" => Some(format!("stop {index}")),
                _ => None,
            }
        })
        .collect::<Vec<_>>();
    assert_eq!(
        lifecycle,
        [
            "start 0",
            "thinking_delta 0",
            "signature_delta 0",
            "stop 0",
            "start 1",
            "text_delta 1",
            "stop 1",
            "start 2",
            "input_json_delta 2",
            "stop 2",
        ],
        "{}",
        reply.body
    );
}

fn cache_hit() -> Scripted {
    Scripted::new(Script {
        cached_input_tokens: 8,
        ..Script::text("hello")
    })
}

/// Anthropic prompt usage parts are disjoint: 11 prompt tokens with an
/// 8-token cache hit are 3 uncached input plus 8 cache reads.
fn cache_hit_usage() -> Value {
    json!({
        "input_tokens": 3,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 8,
        "output_tokens": 7
    })
}

#[tokio::test]
async fn anthropic_message_usage_counts_cache_reads_once() {
    let reply = send(
        app(cache_hit()),
        "/anthropic/v1/messages",
        ANTHROPIC,
        json!({ "model": "test-model", "max_tokens": 32, "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    let body = serde_json::from_str::<Value>(&reply.body).unwrap();
    assert_eq!(body["usage"], cache_hit_usage());
}

#[tokio::test]
async fn anthropic_stream_message_delta_carries_cumulative_usage() {
    let reply = send(
        app(cache_hit()),
        "/anthropic/v1/messages",
        ANTHROPIC,
        json!({ "model": "test-model", "max_tokens": 32, "stream": true, "messages": [{ "role": "user", "content": "hi" }] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    let events = stream_json(&reply.body);
    let message_delta = events
        .iter()
        .find(|event| event["type"] == "message_delta")
        .unwrap();
    assert_eq!(message_delta["usage"], cache_hit_usage());
}

#[tokio::test]
async fn unknown_models_are_not_found_on_every_protocol() {
    let reply = send(
        app(Scripted::new(Script::text("hello"))),
        "/v1/chat/completions",
        &[],
        json!({ "model": "other", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND);
    assert!(reply.body.contains("model_not_found"));
    let reply = send(
        app(Scripted::new(Script::text("hello"))),
        "/anthropic/v1/messages",
        ANTHROPIC,
        json!({ "model": "other", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND);
    assert!(reply.body.contains("not_found_error"));
}

#[tokio::test]
async fn invalid_chat_is_rejected_before_model_binding() {
    let source = Scripted::new(Script::text("hello"));
    let observed = source.observed.clone();
    let reply = send(
        app(source),
        "/v1/chat/completions",
        &[],
        json!({ "model": "test-model", "messages": [{"role": "assistant", "content": null}], "stream": true }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::BAD_REQUEST);
    assert_eq!(observed.invocations.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn progress_chat_reports_binding_failure_in_stream() {
    let mut source = Scripted::new(Script::text("unused"));
    source.binding_failure = Some(ServingError::Model(ModelUnavailable::InstanceStopped));
    let reply = send(app(source), "/v1/chat/completions", PROGRESS, minimal_request()).await;
    assert_eq!(reply.status, StatusCode::OK);
    let error = stream_json(&reply.body).pop().unwrap();
    assert_eq!(error["error"]["type"], "model_error");
    assert_eq!(error["error"]["code"], "model_instance_stopped");
}

#[tokio::test]
async fn ordinary_stream_waits_for_model_binding_before_opening() {
    let mut source = Scripted::new(Script::text("ready"));
    source.pending = true;
    let observed = source.observed.clone();
    let mut response = Box::pin(app(source).oneshot(
        Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(minimal_request().to_string()))
            .unwrap(),
    ));
    assert!(tokio::time::timeout(Duration::from_millis(10), &mut response)
        .await
        .is_err());
    drop(response);
    tokio::time::timeout(Duration::from_secs(1), async {
        while !observed.binding_dropped.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("dropping the pending HTTP request cancels the model binding");
}

#[tokio::test]
async fn progress_stream_opens_before_pending_model_binding_finishes() {
    let mut source = Scripted::new(Script::text("ready"));
    source.pending = true;
    let observed = source.observed.clone();
    let response = tokio::time::timeout(
        Duration::from_secs(1),
        app(source).oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .header("Magnitude-Include-Progress", "true")
                .body(Body::from(minimal_request().to_string()))
                .unwrap(),
        ),
    )
    .await
    .expect("progress response opens before the model is bound")
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    tokio::task::yield_now().await;
    drop(response);
    tokio::time::timeout(Duration::from_secs(1), async {
        while !observed.binding_dropped.load(Ordering::Acquire) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("dropping the open stream cancels its pending binding");
}

#[tokio::test]
async fn dropping_a_committed_stream_cancels_the_generation() {
    let mut script = Script::text("first");
    script.hang = true;
    let source = Scripted::new(script);
    let observed = source.observed.clone();
    let response = app(source)
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(minimal_request().to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    body.frame().await.unwrap().unwrap();
    drop(body);
    tokio::time::timeout(Duration::from_secs(1), async {
        while !observed.cancelled.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("a disconnected client cancels its generation");
}

#[tokio::test]
async fn template_application_and_properties_are_host_only() {
    let source = Scripted::new(Script::text("unused"));
    let observed = source.observed.clone();
    let app = app(source);
    let reply = send(
        app.clone(),
        "/api/v1/chat/templates/apply",
        &[],
        json!({ "model": "test-model", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    let body: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(body["prompt"], "prompt");
    assert_eq!(body["grammar_lazy"], false);
    assert_eq!(body["thinking_end_tag"], "</think>");
    assert_eq!(body["template_fingerprint"], "fingerprint");

    let reply = send(app, "/api/v1/models/test-model/properties", &[], json!({})).await;
    assert_eq!(reply.status, StatusCode::OK);
    let body: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(body["default_generation_settings"]["n_ctx"], 4096);
    assert_eq!(body["training_context_tokens"], 262_144);
    assert_eq!(body["reasoning"]["reasoning_efforts"], json!(["none", "high"]));
    assert_eq!(body["reasoning"]["default_reasoning_effort"], "high");
    assert_eq!(body["template_capabilities"]["enable_thinking"], true);
    assert!(body.get("execution").is_none());
    assert_eq!(observed.invocations.load(Ordering::Relaxed), 0);
}

/// Generation that stopped at `max_tokens` inside a call's arguments: one
/// complete call, then one cut off mid-arguments.
fn cut_off_tool_call() -> Script {
    let mut script = Script::output(vec![
        OutputEvent::TextDelta("writing".into()),
        OutputEvent::ToolCallStarted {
            index: 0,
            id: "call-1".into(),
            name: "lookup".into(),
        },
        OutputEvent::ToolInputDelta {
            index: 0,
            fragment: "{}".into(),
        },
        OutputEvent::ToolCallFinished { index: 0 },
        OutputEvent::ToolCallStarted {
            index: 1,
            id: "call-2".into(),
            name: "write_file".into(),
        },
        OutputEvent::ToolInputDelta {
            index: 1,
            fragment: "{\"path\":\"story.txt\",\"content\":\"Once".into(),
        },
    ]);
    script.termination = Some(Termination::OutputLimit);
    script
}

/// A call cut off by the output limit once failed the non-streaming
/// response with a 500 while the stream reported `tool_calls`. Both modes now
/// end with a length termination, and the complete response holds only the
/// calls that completed.
#[tokio::test]
async fn chat_ends_a_call_cut_off_by_the_output_limit_with_length_in_both_modes() {
    let (status, body) = post_chat(
        Scripted::new(cut_off_tool_call()),
        json!({ "model": "test-model", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let body: Value = serde_json::from_str(&body).unwrap();
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"], "length");
    assert_eq!(choice["message"]["content"], "writing");
    let calls = choice["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "call-1");

    let (status, body) = post_chat(Scripted::new(cut_off_tool_call()), minimal_request()).await;
    assert_eq!(status, StatusCode::OK);
    let chunks = stream_json(&body);
    let finishes = chunks
        .iter()
        .filter_map(|chunk| chunk["choices"][0]["finish_reason"].as_str())
        .collect::<Vec<_>>();
    assert_eq!(finishes, ["length"]);
}

#[tokio::test]
async fn anthropic_ends_a_call_cut_off_by_the_output_limit_with_max_tokens_in_both_modes() {
    let request = json!({
        "model": "test-model", "max_tokens": 32,
        "messages": [{ "role": "user", "content": "hi" }]
    });
    let reply = send(
        app(Scripted::new(cut_off_tool_call())),
        "/anthropic/v1/messages",
        ANTHROPIC,
        request.clone(),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let body: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(body["stop_reason"], "max_tokens");
    let kinds = body["content"]
        .as_array()
        .unwrap()
        .iter()
        .map(|block| block["type"].as_str().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(kinds, ["text", "tool_use"]);
    assert_eq!(body["content"][1]["id"], "call-1");

    let mut streaming = request;
    streaming["stream"] = json!(true);
    let reply = send(
        app(Scripted::new(cut_off_tool_call())),
        "/anthropic/v1/messages",
        ANTHROPIC,
        streaming,
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK);
    assert_eq!(reply.body.matches("event: content_block_start").count(), 3);
    assert_eq!(reply.body.matches("event: content_block_stop").count(), 3);
    assert!(reply.body.contains("\"stop_reason\":\"max_tokens\""));
    assert!(!reply.body.contains("\"stop_reason\":\"tool_use\""));
}

#[tokio::test]
async fn responses_end_a_call_cut_off_by_the_output_limit_incomplete_in_both_modes() {
    let reply = send(
        app(Scripted::new(cut_off_tool_call())),
        "/v1/responses",
        &[],
        json!({ "model": "test-model", "input": "hi" }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let complete: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(complete["status"], "incomplete");
    assert_eq!(complete["incomplete_details"]["reason"], "max_output_tokens");
    let types = |output: &Value| {
        output
            .as_array()
            .unwrap()
            .iter()
            .map(|item| item["type"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(types(&complete["output"]), ["message", "function_call"]);
    assert_eq!(complete["output"][1]["call_id"], "call-1");

    let mut stream = start_response(cut_off_tool_call()).await;
    let mut done = Vec::new();
    let mut terminal = Value::Null;
    while let Some(event) = stream.events.recv().await {
        match event["type"].as_str().unwrap() {
            "response.output_item.done" => done.push(event["item"].clone()),
            "response.function_call_arguments.done" => {
                assert_eq!(event["output_index"], 1, "only the complete call is done");
            }
            "response.incomplete" => terminal = event["response"].clone(),
            "response.completed" => panic!("a cut-off response is incomplete"),
            _ => {}
        }
    }
    assert_eq!(
        done.iter()
            .map(|item| (item["type"].as_str().unwrap(), item["status"].as_str().unwrap()))
            .collect::<Vec<_>>(),
        [
            ("message", "completed"),
            ("function_call", "completed"),
            ("function_call", "incomplete"),
        ]
    );
    assert_eq!(terminal["incomplete_details"]["reason"], "max_output_tokens");
    assert_eq!(types(&terminal["output"]), types(&complete["output"]));
    assert_eq!(
        Value::Array(stream.concluded.await.unwrap()),
        terminal["output"]
    );
}

// Replay closure for streams: clients resend a cut-off call with the partial
// arguments they received.
#[tokio::test]
async fn a_streamed_call_cut_off_by_the_output_limit_replays_as_input() {
    let expected = [
        json!({}),
        json!({ "INVALID_JSON": "{\"path\":\"story.txt\",\"content\":\"Once" }),
    ];
    let replayed = |request: &GenerationRequest, index: usize| {
        assistant(request, index)
            .tool_calls
            .iter()
            .map(|exchange| Value::Object(exchange.call.arguments.clone()))
            .collect::<Vec<_>>()
    };

    let (status, body) = post_chat(Scripted::new(cut_off_tool_call()), minimal_request()).await;
    assert_eq!(status, StatusCode::OK, "{body}");
    let mut arguments = [String::new(), String::new()];
    for chunk in stream_json(&body) {
        let call = &chunk["choices"][0]["delta"]["tool_calls"][0];
        if let Some(fragment) = call["function"]["arguments"].as_str() {
            arguments[call["index"].as_u64().unwrap() as usize].push_str(fragment);
        }
    }
    let request = chat_request(json!({
        "model": "test-model",
        "messages": [
            { "role": "user", "content": "hi" },
            {
                "role": "assistant",
                "content": "writing",
                "tool_calls": [
                    { "id": "call-1", "type": "function",
                      "function": { "name": "lookup", "arguments": arguments[0] } },
                    { "id": "call-2", "type": "function",
                      "function": { "name": "write_file", "arguments": arguments[1] } }
                ]
            },
            { "role": "tool", "tool_call_id": "call-1", "content": "found" },
            { "role": "tool", "tool_call_id": "call-2", "content": "arguments are not valid JSON" }
        ]
    }))
    .unwrap_or_else(|error| panic!("{}", error.body.message));
    assert_eq!(replayed(&request, 1), expected);

    let mut stream = start_response(cut_off_tool_call()).await;
    let mut input = Vec::new();
    while let Some(event) = stream.events.recv().await {
        if event["type"] == "response.output_item.done" {
            input.push(event["item"].clone());
        }
    }
    input.push(json!({ "type": "function_call_output", "call_id": "call-1", "output": "found" }));
    input.push(json!({
        "type": "function_call_output", "call_id": "call-2", "output": "arguments are not valid JSON"
    }));
    let request = responses_request(json!({ "model": "test-model", "input": input }))
        .unwrap_or_else(|error| panic!("{}", error.body.message));
    assert_eq!(replayed(&request, 1), expected);
}

#[test]
fn replayed_arguments_are_always_an_object() {
    for (text, expected) in [
        ("{\"q\":\"x\"}", json!({ "q": "x" })),
        ("", json!({})),
        (" \n", json!({})),
        ("{\"q\":", json!({ "INVALID_JSON": "{\"q\":" })),
        ("[1]", json!({ "INVALID_JSON": "[1]" })),
        ("null", json!({ "INVALID_JSON": "null" })),
    ] {
        assert_eq!(
            Value::Object(crate::chat::replayed_arguments(text)),
            expected,
            "{text:?}"
        );
    }
}

/// A model source that resolves omitted or non-canonical model names to its canonical model ID
/// for inference requests while keeping `ModelLookup::Exact` strict.
struct ResolvingSource {
    canonical: String,
    script: Script,
    observed: Arc<Observed>,
}

impl ResolvingSource {
    fn new(canonical: &str, script: Script) -> Self {
        Self {
            canonical: canonical.to_owned(),
            script,
            observed: Arc::default(),
        }
    }
}

impl ServedModels for ResolvingSource {
    fn invoke(
        &self,
        model: Option<&str>,
        _progress: Option<LoadProgress>,
    ) -> BoxFuture<'_, Result<BoundInvocation, ServingError>> {
        let requested = model.map(str::to_owned);
        Box::pin(async move {
            if let Some(raw) = requested.as_deref() {
                if raw != self.canonical
                    && (raw.starts_with("hf:") || raw.starts_with("local:"))
                {
                    return Err(ServingError::Model(ModelUnavailable::NotFound(format!(
                        "Model '{raw}' is not installed. Currently loaded: {}.",
                        self.canonical
                    ))));
                }
            }
            Ok(BoundInvocation {
                model: self.canonical.clone(),
                invocation: Box::new(ScriptedInvocation {
                    script: self.script.clone(),
                    model: self.canonical.clone(),
                    observed: self.observed.clone(),
                }) as Box<dyn ModelInvocation>,
                sampling_defaults: SamplingDefaults::default(),
            })
        })
    }

    fn host(
        &self,
        lookup: ModelLookup<'_>,
    ) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>> {
        let result = match lookup {
            ModelLookup::Exact(model) if model != self.canonical => {
                Err(ServingError::Model(ModelUnavailable::NotFound(format!(
                    "model not found: {model}"
                ))))
            }
            ModelLookup::Inference(Some(raw))
                if raw != self.canonical
                    && (raw.starts_with("hf:") || raw.starts_with("local:")) =>
            {
                Err(ServingError::Model(ModelUnavailable::NotFound(format!(
                    "Model '{raw}' is not installed. Currently loaded: {}.",
                    self.canonical
                ))))
            }
            _ => Ok(Arc::new(ScriptedHost {
                observed: self.observed.clone(),
            }) as Arc<dyn HostChat>),
        };
        Box::pin(std::future::ready(result))
    }
}

#[tokio::test]
async fn omitted_and_aliased_models_echo_resolved_canonical_id_across_protocols() {
    let canonical = "hf:unsloth/Qwen3.5-0.8B-GGUF/Qwen3.5-0.8B-Q4_K_M.gguf";
    let app = || router(Serving::new(Arc::new(ResolvingSource::new(canonical, Script::text("ok")))));

    // Chat completions: omitted model, empty model, generic alias.
    for body in [
        json!({ "messages": [{"role": "user", "content": "hi"}] }),
        json!({ "model": "", "messages": [{"role": "user", "content": "hi"}] }),
        json!({ "model": "local-model", "messages": [{"role": "user", "content": "hi"}] }),
    ] {
        let reply = send(app(), "/v1/chat/completions", &[], body).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
        let parsed: Value = serde_json::from_str(&reply.body).unwrap();
        assert_eq!(parsed["model"], canonical);
    }

    // Responses (non-streaming and SSE): omitted model and generic alias.
    for (body, stream) in [
        (json!({ "input": "hi" }), false),
        (json!({ "model": "auto", "input": "hi", "stream": true }), true),
    ] {
        let reply = send(app(), "/v1/responses", &[], body).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
        if stream {
            let events = stream_json(&reply.body);
            let completed = events.iter().find(|e| e["type"] == "response.completed").unwrap();
            assert_eq!(completed["response"]["model"], canonical);
        } else {
            let parsed: Value = serde_json::from_str(&reply.body).unwrap();
            assert_eq!(parsed["model"], canonical);
        }
    }

    // Anthropic messages: omitted model and third-party Claude name echo canonical model,
    // while Magnitude-Gateway-Model still takes precedence when set by the gateway proxy.
    for body in [
        json!({ "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}] }),
        json!({ "model": "claude-sonnet-4-5", "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}] }),
    ] {
        let reply = send(app(), "/anthropic/v1/messages", ANTHROPIC, body).await;
        assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
        let parsed: Value = serde_json::from_str(&reply.body).unwrap();
        assert_eq!(parsed["model"], canonical);
    }
    let gateway_override = format!("anthropic-local/{canonical}");
    let reply = send(
        app(),
        "/anthropic/v1/messages",
        &[
            ("anthropic-version", "2023-06-01"),
            ("Magnitude-Gateway-Model", &gateway_override),
        ],
        json!({ "model": canonical, "max_tokens": 8, "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);
    let parsed: Value = serde_json::from_str(&reply.body).unwrap();
    assert_eq!(parsed["model"], gateway_override);

    // Anthropic count_tokens accepts omitted and aliased models.
    let reply = send(
        app(),
        "/anthropic/v1/messages/count_tokens",
        ANTHROPIC,
        json!({ "model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);

    // Internal explicit endpoints remain strict (`Exact`).
    let reply = send(
        app(),
        "/api/v1/chat/templates/apply",
        &[],
        json!({ "model": "local-model", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND, "{}", reply.body);

    // Explicit `hf:` miss does not silently fall back.
    let reply = send(
        app(),
        "/v1/chat/completions",
        &[],
        json!({ "model": "hf:missing/repo/file.gguf", "messages": [{"role": "user", "content": "hi"}] }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::NOT_FOUND, "{}", reply.body);
    assert!(reply.body.contains("Currently loaded:"), "{}", reply.body);
}

#[tokio::test]
async fn shutdown_ends_committed_chat_stream_and_cancels_generation() {
    let mut script = Script::text("first");
    script.hang = true;
    let source = Scripted::new(script);
    let observed = source.observed.clone();
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let response = router(Serving::new(Arc::new(source)).with_shutdown(shutdown_rx))
        .oneshot(
            Request::post("/v1/chat/completions")
                .header("content-type", "application/json")
                .body(Body::from(minimal_request().to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    body.frame().await.unwrap().unwrap();
    shutdown_tx.send_replace(true);
    tokio::time::timeout(Duration::from_secs(1), async {
        while body.frame().await.is_some() {}
    })
    .await
    .expect("shutdown ends the chat SSE stream");
    tokio::time::timeout(Duration::from_secs(1), async {
        while !observed.cancelled.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("shutdown cancels the underlying chat generation");
}

/// Admission is bounded across the protocol routes: once
/// [`MAX_CONCURRENT_INFERENCE_REQUESTS`] streams are live, the next request
/// is shed before its body is read with the retryable overload refusal, and
/// dropping a live stream frees its slot again.
#[tokio::test]
async fn inference_admission_sheds_beyond_the_concurrency_bound() {
    let mut script = Script::text("held");
    script.hang = true;
    let app = app(Scripted::new(script));
    let request = || {
        Request::post("/v1/chat/completions")
            .header("content-type", "application/json")
            .body(Body::from(minimal_request().to_string()))
            .unwrap()
    };
    let mut held = Vec::new();
    for _ in 0..MAX_CONCURRENT_INFERENCE_REQUESTS {
        let response = app.clone().oneshot(request()).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        held.push(response);
    }
    let shed = send(app.clone(), "/v1/chat/completions", &[], minimal_request()).await;
    assert_eq!(shed.status, StatusCode::SERVICE_UNAVAILABLE, "{}", shed.body);
    assert_eq!(shed.headers[axum::http::header::RETRY_AFTER], "1");
    assert!(shed.body.contains("\"code\":\"overloaded\""), "{}", shed.body);
    drop(held);
    let admitted = app.oneshot(request()).await.unwrap();
    assert_eq!(admitted.status(), StatusCode::OK);
}

/// Anthropic routes shed with Anthropic's overloaded_error envelope (HTTP 529),
/// not the OpenAI-shaped body the shared ApiError uses for other protocols.
#[tokio::test]
async fn anthropic_admission_overload_uses_overloaded_error_envelope() {
    let mut script = Script::text("held");
    script.hang = true;
    let app = app(Scripted::new(script));
    let mut held = Vec::new();
    for _ in 0..MAX_CONCURRENT_INFERENCE_REQUESTS {
        let response = app
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(minimal_request().to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        held.push(response);
    }
    let messages = send(
        app.clone(),
        "/anthropic/v1/messages",
        ANTHROPIC,
        json!({
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(messages.status.as_u16(), 529, "{}", messages.body);
    assert_eq!(messages.headers[axum::http::header::RETRY_AFTER], "1");
    let body: Value = serde_json::from_str(&messages.body).unwrap();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "overloaded_error");
    assert!(
        body["error"]["message"]
            .as_str()
            .unwrap()
            .contains("overloaded")
    );
    assert!(body["request_id"].as_str().unwrap().starts_with("req_icn_"));
    assert!(
        body.get("code").is_none(),
        "OpenAI error fields must not appear: {body}"
    );

    let count = send(
        app,
        "/anthropic/v1/messages/count_tokens",
        ANTHROPIC,
        json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}]
        }),
    )
    .await;
    assert_eq!(count.status.as_u16(), 529, "{}", count.body);
    let body: Value = serde_json::from_str(&count.body).unwrap();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "overloaded_error");
    drop(held);
}

/// Model properties is read-only metadata and must stay available when the
/// inference admission bound is saturated.
#[tokio::test]
async fn model_properties_are_not_gated_by_inference_admission() {
    let mut script = Script::text("held");
    script.hang = true;
    let app = app(Scripted::new(script));
    let mut held = Vec::new();
    for _ in 0..MAX_CONCURRENT_INFERENCE_REQUESTS {
        let response = app
            .clone()
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(minimal_request().to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        held.push(response);
    }
    let shed = send(app.clone(), "/v1/chat/completions", &[], minimal_request()).await;
    assert_eq!(shed.status, StatusCode::SERVICE_UNAVAILABLE, "{}", shed.body);

    let props = send(app, "/api/v1/models/test-model/properties", &[], json!({})).await;
    assert_eq!(props.status, StatusCode::OK, "{}", props.body);
    let body: Value = serde_json::from_str(&props.body).unwrap();
    assert_eq!(body["default_generation_settings"]["n_ctx"], 4096);
    drop(held);
}

/// A Responses WebSocket keeps its admission permit until the socket closes,
/// so open connections count against the bound the same way hanging streams do.
#[tokio::test]
async fn websocket_admission_holds_permit_until_socket_closes() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = app(Scripted::new(Script::text("ok")));
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    let mut sockets = Vec::new();
    for _ in 0..MAX_CONCURRENT_INFERENCE_REQUESTS {
        let (ws, response) =
            tokio_tungstenite::connect_async(format!("ws://{addr}/v1/responses"))
                .await
                .expect("websocket upgrade");
        assert_eq!(response.status(), StatusCode::SWITCHING_PROTOCOLS);
        sockets.push(ws);
    }

    let shed = raw_http_post(addr, "/v1/chat/completions", &minimal_request().to_string()).await;
    assert!(
        shed.starts_with("HTTP/1.1 503"),
        "open websockets must occupy admission slots: {shed}"
    );
    assert!(shed.contains("\"code\":\"overloaded\""), "{shed}");

    let mut closing = sockets.pop().expect("one socket to close");
    closing.send(Message::Close(None)).await.unwrap();
    while let Some(frame) = closing.next().await {
        if matches!(frame, Ok(Message::Close(_)) | Err(_)) {
            break;
        }
    }
    drop(closing);

    let mut admitted = None;
    for _ in 0..50 {
        let reply = raw_http_post(addr, "/v1/chat/completions", &minimal_request().to_string()).await;
        if reply.starts_with("HTTP/1.1 200") {
            admitted = Some(reply);
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert!(
        admitted.is_some(),
        "closing a websocket must free its admission permit"
    );
    drop(sockets);
}

async fn raw_http_post(addr: std::net::SocketAddr, path: &str, body: &str) -> String {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let request = format!(
        "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).await.unwrap();
    let mut reply = Vec::new();
    stream.read_to_end(&mut reply).await.unwrap();
    String::from_utf8(reply).unwrap()
}

#[tokio::test]
async fn shutdown_ends_committed_responses_stream_and_cancels_generation() {
    let mut script = Script::text("first");
    script.hang = true;
    let source = Scripted::new(script);
    let observed = source.observed.clone();
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let response = router(Serving::new(Arc::new(source)).with_shutdown(shutdown_rx))
        .oneshot(
            Request::post("/v1/responses")
                .header("content-type", "application/json")
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "input": "hi",
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    body.frame().await.unwrap().unwrap();
    shutdown_tx.send_replace(true);
    tokio::time::timeout(Duration::from_secs(1), async {
        while body.frame().await.is_some() {}
    })
    .await
    .expect("shutdown ends the responses SSE stream");
    tokio::time::timeout(Duration::from_secs(1), async {
        while !observed.cancelled.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("shutdown cancels the underlying responses generation");
}

#[tokio::test]
async fn shutdown_ends_committed_anthropic_stream_and_cancels_generation() {
    let mut script = Script::text("first");
    script.hang = true;
    let source = Scripted::new(script);
    let observed = source.observed.clone();
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let response = router(Serving::new(Arc::new(source)).with_shutdown(shutdown_rx))
        .oneshot(
            Request::post("/anthropic/v1/messages")
                .header("content-type", "application/json")
                .header(ANTHROPIC[0].0, ANTHROPIC[0].1)
                .body(Body::from(
                    json!({
                        "model": "test-model",
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": "hi"}],
                        "stream": true
                    })
                    .to_string(),
                ))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    body.frame().await.unwrap().unwrap();
    shutdown_tx.send_replace(true);
    tokio::time::timeout(Duration::from_secs(1), async {
        while body.frame().await.is_some() {}
    })
    .await
    .expect("shutdown ends the Anthropic SSE stream");
    tokio::time::timeout(Duration::from_secs(1), async {
        while !observed.cancelled.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("shutdown cancels the underlying Anthropic generation");
}

#[tokio::test]
async fn shutdown_cancels_inflight_non_streaming_request_with_503() {
    let mut script = Script::text("first");
    script.hang = true;
    let source = Scripted::new(script);
    let observed = source.observed.clone();
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let serving_router = router(Serving::new(Arc::new(source)).with_shutdown(shutdown_rx));
    let handle = tokio::spawn(async move {
        serving_router
            .oneshot(
                Request::post("/v1/chat/completions")
                    .header("content-type", "application/json")
                    .body(Body::from(
                        json!({
                            "model": "test-model",
                            "messages": [{"role": "user", "content": "hi"}],
                            "stream": false
                        })
                        .to_string(),
                    ))
                    .unwrap(),
            )
            .await
            .unwrap()
    });
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            let started = !observed.requests.lock().unwrap().is_empty();
            if started {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("request should reach generation before shutdown");
    shutdown_tx.send_replace(true);
    let response = tokio::time::timeout(Duration::from_secs(1), handle)
        .await
        .expect("shutdown ends in-flight non-streaming request")
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(response.headers().get("retry-after").is_none());
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["error"]["code"], "server_shutting_down");
    tokio::time::timeout(Duration::from_secs(1), async {
        while !observed.cancelled.load(Ordering::Acquire) {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("shutdown cancels the underlying generation");
}

// ---------------------------------------------------------------------------
// Issue #520 end-to-end HTTP test backed by a real synthetic Qwen3.5 vision HostArtifacts

mod issue_520_qwen_vision_http {
    use super::*;
    use magnitude_engine::{
        chat::{InputBound, apply_template, count_tokens, model_properties, prepare},
        host::HostArtifacts,
        options::{PackageOptions, ProjectorSelection},
    };
    use std::path::PathBuf;

    struct TempFile(PathBuf);
    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    enum GgufVal {
        Str(String),
        Bool(bool),
        U64(u64),
        F64(f64),
        StrArr(Vec<String>),
        U64Arr(Vec<u64>),
        F64Arr(Vec<f64>),
        BoolArr(Vec<bool>),
    }

    fn write_gguf(metadata: &[(&str, GgufVal)], tensors: &[(&str, Vec<u64>)]) -> Vec<u8> {
        fn push_str(out: &mut Vec<u8>, s: &str) {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        let mut out = b"GGUF".to_vec();
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(metadata.len() as u64).to_le_bytes());
        for (k, v) in metadata {
            push_str(&mut out, k);
            match v {
                GgufVal::Str(s) => {
                    out.extend_from_slice(&8u32.to_le_bytes());
                    push_str(&mut out, s);
                }
                GgufVal::Bool(b) => {
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.push(u8::from(*b));
                }
                GgufVal::U64(n) => {
                    out.extend_from_slice(&10u32.to_le_bytes());
                    out.extend_from_slice(&n.to_le_bytes());
                }
                GgufVal::F64(f) => {
                    out.extend_from_slice(&12u32.to_le_bytes());
                    out.extend_from_slice(&f.to_le_bytes());
                }
                GgufVal::StrArr(items) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&8u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for s in items {
                        push_str(&mut out, s);
                    }
                }
                GgufVal::U64Arr(items) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&10u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for n in items {
                        out.extend_from_slice(&n.to_le_bytes());
                    }
                }
                GgufVal::F64Arr(items) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&12u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for f in items {
                        out.extend_from_slice(&f.to_le_bytes());
                    }
                }
                GgufVal::BoolArr(items) => {
                    out.extend_from_slice(&9u32.to_le_bytes());
                    out.extend_from_slice(&7u32.to_le_bytes());
                    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
                    for b in items {
                        out.push(u8::from(*b));
                    }
                }
            }
        }
        let mut offset = 0u64;
        for (name, shape) in tensors {
            push_str(&mut out, name);
            out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
            for dim in shape.iter().rev() {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes()); // F32
            out.extend_from_slice(&offset.to_le_bytes());
            let nbytes = shape.iter().product::<u64>() * 4;
            offset = (offset + nbytes).div_ceil(32) * 32;
        }
        out.resize(out.len().div_ceil(32) * 32 + offset as usize, 0);
        out
    }

    fn synthetic_qwen35_vision_host() -> Arc<HostArtifacts> {
        synthetic_qwen35_host_with_template(
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}",
        )
    }

    fn synthetic_qwen35_host_with_template(template: &str) -> Arc<HostArtifacts> {
        let mut alphabet: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
        let mut codes: Vec<u32> = alphabet.iter().map(|&b| u32::from(b)).collect();
        let mut next = 256;
        for b in 0..=255 {
            if !alphabet.contains(&b) {
                alphabet.push(b);
                codes.push(next);
                next += 1;
            }
        }
        let mut pieces = vec![String::new(); 256];
        for (b, code) in alphabet.into_iter().zip(codes) {
            pieces[b as usize] = char::from_u32(code).unwrap().to_string();
        }
        let specials = [
            "<|im_start|>",
            "<|im_end|>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
        ];
        for s in specials {
            pieces.push(s.into());
        }
        let vocab = pieces.len() as u64;
        let token_types: Vec<u64> = (0..vocab).map(|i| if i >= 256 { 3 } else { 1 }).collect();
        let target_meta = vec![
            ("general.architecture", GgufVal::Str("qwen35".into())),
            ("qwen35.block_count", GgufVal::U64(2)),
            ("qwen35.full_attention_interval", GgufVal::U64(2)),
            ("qwen35.embedding_length", GgufVal::U64(8)),
            ("qwen35.feed_forward_length", GgufVal::U64(12)),
            ("qwen35.context_length", GgufVal::U64(512)),
            ("qwen35.attention.head_count", GgufVal::U64(2)),
            ("qwen35.attention.head_count_kv", GgufVal::U64(1)),
            ("qwen35.attention.key_length", GgufVal::U64(4)),
            ("qwen35.attention.value_length", GgufVal::U64(4)),
            ("qwen35.rope.dimension_count", GgufVal::U64(4)),
            ("qwen35.ssm.conv_kernel", GgufVal::U64(3)),
            ("qwen35.ssm.group_count", GgufVal::U64(1)),
            ("qwen35.ssm.time_step_rank", GgufVal::U64(2)),
            ("qwen35.ssm.state_size", GgufVal::U64(4)),
            ("qwen35.ssm.inner_size", GgufVal::U64(8)),
            ("qwen35.rope.freq_base", GgufVal::F64(10000.0)),
            ("qwen35.attention.layer_norm_rms_epsilon", GgufVal::F64(1e-6)),
            ("qwen35.rope.dimension_sections", GgufVal::U64Arr(vec![1, 1, 0, 0])),
            ("tokenizer.ggml.model", GgufVal::Str("gpt2".into())),
            ("tokenizer.ggml.pre", GgufVal::Str("qwen35".into())),
            ("tokenizer.ggml.tokens", GgufVal::StrArr(pieces)),
            ("tokenizer.ggml.token_type", GgufVal::U64Arr(token_types)),
            ("tokenizer.ggml.merges", GgufVal::StrArr(Vec::new())),
            ("tokenizer.ggml.eos_token_id", GgufVal::U64(257)),
            ("tokenizer.chat_template", GgufVal::Str(template.into())),
        ];
        let target_tensors = vec![
            ("token_embd.weight", vec![vocab, 8]),
            ("output_norm.weight", vec![8]),
            ("blk.0.attn_norm.weight", vec![8]),
            ("blk.0.post_attention_norm.weight", vec![8]),
            ("blk.0.attn_qkv.weight", vec![16, 8]),
            ("blk.0.attn_gate.weight", vec![8, 8]),
            ("blk.0.ssm_alpha.weight", vec![2, 8]),
            ("blk.0.ssm_beta.weight", vec![2, 8]),
            ("blk.0.ssm_conv1d.weight", vec![16, 3]),
            ("blk.0.ssm_a", vec![2]),
            ("blk.0.ssm_dt.bias", vec![2]),
            ("blk.0.ssm_norm.weight", vec![4]),
            ("blk.0.ssm_out.weight", vec![8, 8]),
            ("blk.0.ffn_gate.weight", vec![12, 8]),
            ("blk.0.ffn_up.weight", vec![12, 8]),
            ("blk.0.ffn_down.weight", vec![8, 12]),
            ("blk.1.attn_norm.weight", vec![8]),
            ("blk.1.post_attention_norm.weight", vec![8]),
            ("blk.1.attn_q.weight", vec![16, 8]),
            ("blk.1.attn_k.weight", vec![4, 8]),
            ("blk.1.attn_v.weight", vec![4, 8]),
            ("blk.1.attn_q_norm.weight", vec![4]),
            ("blk.1.attn_k_norm.weight", vec![4]),
            ("blk.1.attn_output.weight", vec![8, 8]),
            ("blk.1.ffn_gate.weight", vec![12, 8]),
            ("blk.1.ffn_up.weight", vec![12, 8]),
            ("blk.1.ffn_down.weight", vec![8, 12]),
        ];
        let proj_meta = vec![
            ("general.architecture", GgufVal::Str("clip".into())),
            ("general.type", GgufVal::Str("mmproj".into())),
            ("clip.has_vision_encoder", GgufVal::Bool(true)),
            ("clip.projector_type", GgufVal::Str("qwen3vl_merger".into())),
            ("clip.vision.block_count", GgufVal::U64(1)),
            ("clip.vision.embedding_length", GgufVal::U64(4)),
            ("clip.vision.feed_forward_length", GgufVal::U64(8)),
            ("clip.vision.attention.head_count", GgufVal::U64(1)),
            ("clip.vision.patch_size", GgufVal::U64(2)),
            ("clip.vision.spatial_merge_size", GgufVal::U64(2)),
            ("clip.vision.image_size", GgufVal::U64(4)),
            ("clip.vision.image_min_pixels", GgufVal::U64(16)),
            ("clip.vision.image_max_pixels", GgufVal::U64(64)),
            ("clip.vision.projection_dim", GgufVal::U64(8)),
            ("clip.vision.attention.layer_norm_epsilon", GgufVal::F64(1e-6)),
            ("clip.use_gelu", GgufVal::Bool(true)),
            ("clip.vision.image_mean", GgufVal::F64Arr(vec![0.5; 3])),
            ("clip.vision.image_std", GgufVal::F64Arr(vec![0.5; 3])),
            ("clip.vision.is_deepstack_layers", GgufVal::BoolArr(vec![false])),
        ];
        let proj_tensors = vec![
            ("v.patch_embd.weight", vec![4, 3, 2, 2]),
            ("v.patch_embd.weight.1", vec![4, 3, 2, 2]),
            ("v.patch_embd.bias", vec![4]),
            ("v.position_embd.weight", vec![4, 4]),
            ("v.blk.0.ln1.weight", vec![4]),
            ("v.blk.0.ln1.bias", vec![4]),
            ("v.blk.0.attn_qkv.weight", vec![12, 4]),
            ("v.blk.0.attn_qkv.bias", vec![12]),
            ("v.blk.0.attn_out.weight", vec![4, 4]),
            ("v.blk.0.attn_out.bias", vec![4]),
            ("v.blk.0.ln2.weight", vec![4]),
            ("v.blk.0.ln2.bias", vec![4]),
            ("v.blk.0.ffn_up.weight", vec![8, 4]),
            ("v.blk.0.ffn_up.bias", vec![8]),
            ("v.blk.0.ffn_down.weight", vec![4, 8]),
            ("v.blk.0.ffn_down.bias", vec![4]),
            ("v.post_ln.weight", vec![4]),
            ("v.post_ln.bias", vec![4]),
            ("mm.0.weight", vec![16, 16]),
            ("mm.0.bias", vec![16]),
            ("mm.2.weight", vec![8, 16]),
            ("mm.2.bias", vec![8]),
        ];
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let target_path = TempFile(
            std::env::temp_dir().join(format!("issue520-qwen-{}-{stamp}.gguf", std::process::id())),
        );
        let proj_path = TempFile(
            std::env::temp_dir().join(format!("issue520-proj-{}-{stamp}.gguf", std::process::id())),
        );
        std::fs::write(&target_path.0, write_gguf(&target_meta, &target_tensors)).unwrap();
        std::fs::write(&proj_path.0, write_gguf(&proj_meta, &proj_tensors)).unwrap();
        Arc::new(
            HostArtifacts::open(&PackageOptions::single(
                target_path.0.clone(),
                ProjectorSelection::Explicit(proj_path.0.clone()),
                None,
            ))
            .expect("synthetic Qwen3.5 vision host opens cleanly"),
        )
    }

    struct HostBackedSource {
        model: &'static str,
        host: Arc<HostArtifacts>,
    }

    struct HostBackedInvocation {
        host: Arc<HostArtifacts>,
    }

    impl ModelInvocation for HostBackedInvocation {
        fn generate(self: Box<Self>, request: GenerationRequest) -> GenerationStream {
            let host = self.host;
            let (sender, receiver) = mpsc::channel(8);
            tokio::spawn(async move {
                match prepare(&host, &request.input, InputBound::Served) {
                    Ok(prepared) => {
                        let prompt_tokens = prepared.input.tokens().len() as u64;
                        let _ = sender
                            .send(GenerationEvent::Admitted { prompt_tokens })
                            .await;
                        let _ = sender
                            .send(GenerationEvent::Output {
                                event: OutputEvent::Started,
                                snapshot: None,
                            })
                            .await;
                        let _ = sender
                            .send(GenerationEvent::Output {
                                event: OutputEvent::TextDelta("explained".into()),
                                snapshot: None,
                            })
                            .await;
                        let _ = sender
                            .send(GenerationEvent::Completed(completion(&Script::text("explained"))))
                            .await;
                    }
                    Err(error) => {
                        let _ = sender
                            .send(GenerationEvent::Failed(ServingError::Chat(error)))
                            .await;
                    }
                }
            });
            GenerationStream::new(receiver)
        }
    }

    impl HostChat for HostBackedSource {
        fn count(&self, input: &ChatInput) -> Result<u64, ServingError> {
            count_tokens(&self.host, input).map_err(ServingError::Chat)
        }
        fn apply_template(&self, input: &ChatInput) -> Result<AppliedTemplate, ServingError> {
            apply_template(&self.host, input).map_err(ServingError::Chat)
        }
        fn properties(&self) -> Result<ModelProperties, ServingError> {
            model_properties(&self.host).map_err(ServingError::Chat)
        }
    }

    impl ServedModels for HostBackedSource {
        fn invoke(
            &self,
            model: Option<&str>,
            _progress: Option<LoadProgress>,
        ) -> BoxFuture<'_, Result<BoundInvocation, ServingError>> {
            let ok = model.is_none() || model == Some(self.model);
            let res = if ok {
                Ok(BoundInvocation {
                    model: self.model.to_owned(),
                    invocation: Box::new(HostBackedInvocation {
                        host: Arc::clone(&self.host),
                    }) as Box<dyn ModelInvocation>,
                    sampling_defaults: SamplingDefaults::default(),
                })
            } else {
                Err(ServingError::Model(ModelUnavailable::NotFound("missing".into())))
            };
            Box::pin(std::future::ready(res))
        }

        fn host(
            &self,
            _lookup: ModelLookup<'_>,
        ) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>> {
            Box::pin(std::future::ready(Ok(Arc::new(HostBackedSource {
                model: self.model,
                host: Arc::clone(&self.host),
            }) as Arc<dyn HostChat>)))
        }
    }

    const PNG_4X4_DATA_URL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAQAAAAECAIAAAAmkwkpAAAAEElEQVR4nGNocDgARwzEcQBsUhgBBV9MnwAAAABJRU5ErkJggg==";

    #[tokio::test]
    async fn issue_520_literal_qwen_vision_tokens_and_mixed_image_succeed_across_http_endpoints() {
        let host = synthetic_qwen35_vision_host();
        assert!(host.media_placeholder().is_some(), "vision projector must be bound");
        let app = || {
            router(Serving::new(Arc::new(HostBackedSource {
                model: "qwen35-vl",
                host: Arc::clone(&host),
            })))
        };

        // 1. Exact Issue #520 payload + standalone <|image_pad|> across all HTTP endpoints.
        for content in [
            "Explain this literal text briefly: <|vision_start|><|image_pad|><|vision_end|>.",
            "<|image_pad|>",
        ] {
            let reply = send(
                app(),
                "/v1/chat/completions",
                &[],
                json!({
                    "model": "qwen35-vl",
                    "messages": [{"role": "user", "content": content}],
                    "max_tokens": 32
                }),
            )
            .await;
            assert_eq!(reply.status, StatusCode::OK, "chat/completions failed for {content:?}: {}", reply.body);

            let reply = send(
                app(),
                "/v1/responses",
                &[],
                json!({
                    "model": "qwen35-vl",
                    "input": content
                }),
            )
            .await;
            assert_eq!(reply.status, StatusCode::OK, "responses failed for {content:?}: {}", reply.body);

            let reply = send(
                app(),
                "/anthropic/v1/messages/count_tokens",
                ANTHROPIC,
                json!({
                    "model": "qwen35-vl",
                    "messages": [{"role": "user", "content": content}]
                }),
            )
            .await;
            assert_eq!(reply.status, StatusCode::OK, "count_tokens failed for {content:?}: {}", reply.body);

            let reply = send(
                app(),
                "/api/v1/chat/templates/apply",
                &[],
                json!({
                    "model": "qwen35-vl",
                    "messages": [{"role": "user", "content": content}]
                }),
            )
            .await;
            assert_eq!(reply.status, StatusCode::OK, "apply_template failed for {content:?}: {}", reply.body);
        }

        // 2. Mixed 1-image + literal vision markers both before and after the real image!
        let mixed_messages = json!([{
            "role": "user",
            "content": [
                {"type": "text", "text": "Literal before: <|vision_start|><|image_pad|><|vision_end|> "},
                {"type": "image_url", "image_url": {"url": PNG_4X4_DATA_URL}},
                {"type": "text", "text": " Literal after: <|image_pad|> and <|vision_start|><|image_pad|><|vision_end|>."}
            ]
        }]);
        let reply = send(
            app(),
            "/v1/chat/completions",
            &[],
            json!({
                "model": "qwen35-vl",
                "messages": mixed_messages,
                "max_tokens": 32
            }),
        )
        .await;
        assert_eq!(reply.status, StatusCode::OK, "mixed image + literal failed: {}", reply.body);

        let reply = send(
            app(),
            "/api/v1/chat/templates/apply",
            &[],
            json!({
                "model": "qwen35-vl",
                "messages": mixed_messages
            }),
        )
        .await;
        assert_eq!(reply.status, StatusCode::OK, "mixed apply_template failed: {}", reply.body);
        let applied: Value = serde_json::from_str(&reply.body).unwrap();
        let prompt = applied["prompt"].as_str().unwrap();
        assert_eq!(
            prompt.matches("<|vision_start|><|image_pad|><|vision_end|>").count(),
            3,
            "prompt must restore real placeholder and never leak internal sentinel: {prompt}"
        );
        assert!(
            !prompt.contains("MAGNITUDE_MEDIA"),
            "internal sentinel leaked into apply_template prompt: {prompt}"
        );
    }

    #[tokio::test]
    async fn issue_644_tools_and_response_format_work_across_chat_completions_and_responses() {
        let host = synthetic_qwen35_host_with_template(include_str!(
            "../../templates/tests/assets/Qwen3.5-4B.jinja"
        ));
        let app = || {
            router(Serving::new(Arc::new(HostBackedSource {
                model: "qwen35-vl",
                host: Arc::clone(&host),
            })))
        };

        let chat_tools = json!([{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }]);
        let json_schema_format = json!({
            "type": "json_schema",
            "json_schema": {
                "name": "weather_report",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"summary": {"type": "string"}},
                    "required": ["summary"],
                    "additionalProperties": false
                }
            }
        });
        let json_object_format = json!({ "type": "json_object" });

        // 1. /v1/chat/completions with tools + json_schema across auto / required / none.
        for tool_choice in ["auto", "required", "none"] {
            let reply = send(
                app(),
                "/v1/chat/completions",
                &[],
                json!({
                    "model": "qwen35-vl",
                    "messages": [{"role": "user", "content": "Weather in Paris?"}],
                    "tools": chat_tools,
                    "tool_choice": tool_choice,
                    "response_format": json_schema_format,
                    "max_tokens": 32
                }),
            )
            .await;
            assert_eq!(
                reply.status,
                StatusCode::OK,
                "chat/completions tools + json_schema (tool_choice={tool_choice}) failed: {}",
                reply.body
            );
        }

        // 2. /v1/chat/completions with tools + json_object.
        let reply = send(
            app(),
            "/v1/chat/completions",
            &[],
            json!({
                "model": "qwen35-vl",
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": chat_tools,
                "response_format": json_object_format,
                "max_tokens": 32
            }),
        )
        .await;
        assert_eq!(
            reply.status,
            StatusCode::OK,
            "chat/completions tools + json_object failed: {}",
            reply.body
        );

        // 3. /v1/chat/completions with tools + raw GBNF grammar remains rejected.
        let reply = send(
            app(),
            "/v1/chat/completions",
            &[],
            json!({
                "model": "qwen35-vl",
                "messages": [{"role": "user", "content": "Weather in Paris?"}],
                "tools": chat_tools,
                "response_format": { "type": "grammar", "grammar": "root ::= \"yes\"" },
                "max_tokens": 32
            }),
        )
        .await;
        assert_eq!(
            reply.status,
            StatusCode::BAD_REQUEST,
            "chat/completions tools + raw grammar must be rejected: {}",
            reply.body
        );

        // 4. /v1/responses with tools + text.format = json_schema and json_object.
        let responses_tools = json!([{
            "type": "function",
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }]);
        for text_format in [
            json!({
                "type": "json_schema",
                "name": "weather_report",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {"summary": {"type": "string"}},
                    "required": ["summary"],
                    "additionalProperties": false
                }
            }),
            json!({ "type": "json_object" }),
        ] {
            let reply = send(
                app(),
                "/v1/responses",
                &[],
                json!({
                    "model": "qwen35-vl",
                    "input": "Weather in Paris?",
                    "tools": responses_tools,
                    "text": { "format": text_format }
                }),
            )
            .await;
            assert_eq!(
                reply.status,
                StatusCode::OK,
                "/v1/responses tools + {text_format} failed: {}",
                reply.body
            );
        }
    }

    #[tokio::test]
    async fn mongrel_kv_http_api_security_isolation_and_http_400_fail_closed() {
        let conformance = (|| {
            if let Some(env_dir) = std::env::var_os("MONGRELKV_CONFORMANCE_DIR") {
                let p = std::path::PathBuf::from(env_dir);
                if p.join("vectors.json").is_file() {
                    return std::fs::canonicalize(p).expect("canonicalize MONGRELKV_CONFORMANCE_DIR");
                }
            }
            let rel = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../../../mongrelkv/conformance");
            if rel.join("vectors.json").is_file() {
                return std::fs::canonicalize(rel).expect("canonicalize conformance dir");
            }
            let cargo_home = std::env::var_os("CARGO_HOME")
                .map(std::path::PathBuf::from)
                .or_else(|| {
                    std::env::var_os("HOME").map(|h| std::path::PathBuf::from(h).join(".cargo"))
                });
            if let Some(home) = cargo_home {
                if let Ok(repos) = std::fs::read_dir(home.join("git/checkouts")) {
                    for repo in repos.flatten() {
                        if !repo.file_name().to_string_lossy().starts_with("mongrelkv-") {
                            continue;
                        }
                        if let Ok(revs) = std::fs::read_dir(repo.path()) {
                            for rev in revs.flatten() {
                                let cand = rev.path().join("conformance");
                                if cand.join("vectors.json").is_file() {
                                    return std::fs::canonicalize(cand)
                                        .expect("canonicalize cargo checkout conformance dir");
                                }
                            }
                        }
                    }
                }
            }
            panic!(
                "MongrelKV conformance fixtures missing at {} and Cargo git checkouts (set MONGRELKV_CONFORMANCE_DIR)",
                rel.display()
            );
        })();
        assert!(
            conformance.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv").is_file(),
            "MongrelKV conformance fixtures missing at {}",
            conformance.display()
        );
        let valid_page = conformance.join("positive/mkkv_v2_mixed_l23q8_restq4.mkkv");
        let bad_magic = conformance.join("negative/bad_magic.bin");
        let corrupt_crc = conformance.join("negative/mkkv_corrupt_crc32.mkkv");

        // 1. Standard requests attempting to spoof `"mongrelkv:"` cache_salt MUST be escaped
        //    to `"standard:mongrelkv:..."` across all 3 protocols.
        let chat_spoof = chat_request(json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "cache_salt": "mongrelkv:deadbeef"
        }))
        .unwrap();
        assert_eq!(
            chat_spoof.controls.prompt_cache,
            PromptCache::Allowed {
                partition: Some("standard:mongrelkv:deadbeef".into())
            }
        );
        assert!(chat_spoof.controls.mongrel_kv.is_none());

        let resp_spoof = responses_request(json!({
            "model": "m",
            "input": "hi",
            "cache_salt": "mongrelkv:deadbeef"
        }))
        .unwrap();
        assert_eq!(
            resp_spoof.controls.prompt_cache,
            PromptCache::Allowed {
                partition: Some("standard:mongrelkv:deadbeef".into())
            }
        );

        let anth_spoof = anthropic_request(json!({
            "model": "m",
            "max_tokens": 16,
            "messages": [{"role": "user", "content": "hi"}],
            "cache_salt": "mongrelkv:deadbeef"
        }))
        .unwrap();
        assert_eq!(
            anth_spoof.controls.prompt_cache,
            PromptCache::Allowed {
                partition: Some("standard:mongrelkv:deadbeef".into())
            }
        );

        // 2. Disabled by default: returns HTTP 400 without invoking the model!
        let disabled_source = Arc::new(Scripted::new(Script::text("ok")));
        let disabled_app = router(Serving::new(disabled_source.clone()));
        let disabled_reply = send(
            disabled_app,
            "/v1/chat/completions",
            &[],
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hi"}],
                "mongrel_kv": {
                    "page_path": valid_page.to_str().unwrap()
                }
            }),
        )
        .await;
        assert_eq!(disabled_reply.status, StatusCode::BAD_REQUEST);
        assert_eq!(
            disabled_source.observed.invocations.load(Ordering::Relaxed),
            0,
            "disabled MongrelKV must reject before invoking model"
        );

        // 3. Enabled with confined allowlist directory (`--enable-mongrel-kv-dir`).
        let mut cfg = magnitude_engine::mongrelkv::MongrelKvConfig::disabled();
        cfg.allowed_page_dirs = vec![conformance.clone()];
        let enabled_source = Arc::new(Scripted::new(Script::text("hydrated-answer")));
        let make_app = || {
            router(Serving::new(enabled_source.clone()).with_mongrel_kv(cfg.clone()))
        };

        // 3a. Valid disk page succeeds with HTTP 200 and attaches isolated salt + pinned payload!
        let ok_reply = send(
            make_app(),
            "/v1/chat/completions",
            &[],
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "question"}],
                "mongrel_kv": {
                    "page_path": valid_page.to_str().unwrap(),
                    "tenant_id": "tenant-1"
                }
            }),
        )
        .await;
        assert_eq!(ok_reply.status, StatusCode::OK, "body: {}", ok_reply.body);
        {
            let reqs = enabled_source.observed.requests.lock().unwrap();
            assert_eq!(reqs.len(), 1);
            let payload = reqs[0]
                .1
                .controls
                .mongrel_kv
                .as_ref()
                .expect("verified MongrelKV payload forwarded");
            assert_eq!(payload.n_tokens, 4);
            assert_eq!(payload.format_tag, magnitude_engine::mongrelkv::FORMAT_TAG_MKKV);
            assert!(payload.isolation_salt.starts_with("mongrelkv:"));
            assert_eq!(
                reqs[0].1.controls.prompt_cache,
                PromptCache::Allowed {
                    partition: Some(payload.isolation_salt.clone())
                }
            );
        }

        // 3b. Path traversal (`..`), bad magic, corrupt CRC32, enable_thinking=true, and
        //     disallowed inline base64 ALL return HTTP 400!
        let bad_cases = vec![
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "q"}],
                "mongrel_kv": { "page_path": "../etc/passwd" }
            }),
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "q"}],
                "mongrel_kv": { "page_path": bad_magic.to_str().unwrap() }
            }),
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "q"}],
                "mongrel_kv": {
                    "page_path": corrupt_crc.to_str().unwrap(),
                    "expected_crc32": 1280629799u32
                }
            }),
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "q"}],
                "enable_thinking": true,
                "mongrel_kv": { "page_path": valid_page.to_str().unwrap() }
            }),
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "q"}],
                "mongrel_kv": { "page_base64": "TUtLVg==" }
            }),
        ];
        for (idx, body) in bad_cases.into_iter().enumerate() {
            let reply = send(make_app(), "/v1/chat/completions", &[], body).await;
            assert_eq!(
                reply.status,
                StatusCode::BAD_REQUEST,
                "bad case {idx} must return HTTP 400, got {}: {}",
                reply.status,
                reply.body
            );
        }
        assert_eq!(
            enabled_source.observed.requests.lock().unwrap().len(),
            1,
            "none of the invalid requests may reach the model"
        );

        // 4. Inline base64 succeeds when explicitly enabled and returns HTTP 400 on bad base64.
        use base64::Engine as _;
        let raw_bytes = std::fs::read(&valid_page).unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&raw_bytes);
        let mut inline_cfg = magnitude_engine::mongrelkv::MongrelKvConfig::disabled();
        inline_cfg.allow_inline_pages = true;
        let inline_source = Arc::new(Scripted::new(Script::text("inline-ok")));
        let inline_ok = send(
            router(Serving::new(inline_source.clone()).with_mongrel_kv(inline_cfg.clone())),
            "/v1/responses",
            &[],
            json!({
                "model": "test-model",
                "input": "hello",
                "mongrel_kv": { "page_base64": b64 }
            }),
        )
        .await;
        assert_eq!(inline_ok.status, StatusCode::OK, "body: {}", inline_ok.body);
        assert_eq!(inline_source.observed.requests.lock().unwrap().len(), 1);

        let inline_bad = send(
            router(Serving::new(inline_source.clone()).with_mongrel_kv(inline_cfg.clone())),
            "/anthropic/v1/messages",
            &[],
            json!({
                "model": "test-model",
                "max_tokens": 16,
                "messages": [{"role": "user", "content": "hello"}],
                "mongrel_kv": { "page_base64": "!!!not-base64!!!" }
            }),
        )
        .await;
        assert_eq!(inline_bad.status, StatusCode::BAD_REQUEST);

        // 5. Unsigned inline manifest_json without a server HMAC key MUST fail closed (HTTP 400),
        //    and conflicting HTTP request system prompt vs mongrel_kv.system_prompt_sha256 MUST fail closed.
        let unsigned_manifest_reply = send(
            router(Serving::new(inline_source.clone()).with_mongrel_kv(inline_cfg.clone())),
            "/v1/chat/completions",
            &[],
            json!({
                "model": "test-model",
                "messages": [{"role": "user", "content": "hello"}],
                "mongrel_kv": {
                    "page_base64": b64,
                    "manifest_json": "{}"
                }
            }),
        )
        .await;
        assert_eq!(unsigned_manifest_reply.status, StatusCode::BAD_REQUEST);

        let sys_conflict_reply = send(
            router(Serving::new(inline_source.clone()).with_mongrel_kv(inline_cfg.clone())),
            "/v1/chat/completions",
            &[],
            json!({
                "model": "test-model",
                "messages": [
                    {"role": "system", "content": "actual system prompt"},
                    {"role": "user", "content": "hello"}
                ],
                "mongrel_kv": {
                    "page_base64": b64,
                    "system_prompt_sha256": "0000000000000000000000000000000000000000000000000000000000000000"
                }
            }),
        )
        .await;
        assert_eq!(sys_conflict_reply.status, StatusCode::BAD_REQUEST);

        // 6. Multimodal image attachments + MongrelKV MUST fail closed pre-stream (HTTP 400).
        let tiny_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=";
        let multimodal_reply = send(
            router(Serving::new(inline_source.clone()).with_mongrel_kv(inline_cfg.clone())),
            "/v1/chat/completions",
            &[],
            json!({
                "model": "test-model",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe"},
                        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{tiny_png_b64}")}}
                    ]
                }],
                "mongrel_kv": { "page_base64": b64 }
            }),
        )
        .await;
        assert_eq!(multimodal_reply.status, StatusCode::BAD_REQUEST);
        assert_eq!(inline_source.observed.requests.lock().unwrap().len(), 1);

        // 7. [P0-1] Force `ReasoningIntent::Disabled` + `reasoning_budget = None` on all 3
        //    endpoints when `mongrel_kv` is attached, and fail closed HTTP 400 on every
        //    thinking/reasoning/budget/adaptive/chat_template_kwargs bypass vector!
        {
            let check_src = Arc::new(Scripted::new(Script::text("no-think")));
            let make_inline_app = || {
                router(Serving::new(check_src.clone()).with_mongrel_kv(inline_cfg.clone()))
            };
            // All 3 endpoints must explicitly force ReasoningIntent::Disabled (never ModelDefault).
            for (endpoint, body) in [
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/responses",
                    json!({
                        "model": "test-model",
                        "input": "q",
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/anthropic/v1/messages",
                    json!({
                        "model": "test-model",
                        "max_tokens": 16,
                        "messages": [{"role": "user", "content": "q"}],
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
            ] {
                let r = send(make_inline_app(), endpoint, &[], body).await;
                assert_eq!(r.status, StatusCode::OK, "{endpoint}: {}", r.body);
            }
            {
                let reqs = check_src.observed.requests.lock().unwrap();
                assert_eq!(reqs.len(), 3);
                for (i, (_, gen_req)) in reqs.iter().enumerate() {
                    assert_eq!(
                        gen_req.input.reasoning,
                        ReasoningIntent::Disabled,
                        "endpoint {i} must force ReasoningIntent::Disabled (not ModelDefault)"
                    );
                    assert_eq!(
                        gen_req.controls.reasoning_budget, None,
                        "endpoint {i} must clear reasoning_budget"
                    );
                }
            }

            // Adversarial thinking/reasoning/budget bypasses across all 3 endpoints -> HTTP 400!
            let thinking_bypasses = vec![
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "chat_template_kwargs": {"enable_thinking": true},
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "chat_template_kwargs": {"thinking": true},
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "chat_template_kwargs": {"thinking_mode": "thinking"},
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "chat_template_kwargs": {"reasoning_effort": "high"},
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "thinking_budget_tokens": 1024,
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "reasoning": {"max_tokens": 1024},
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/responses",
                    json!({
                        "model": "test-model",
                        "input": "q",
                        "reasoning": {"effort": "high"},
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/responses",
                    json!({
                        "model": "test-model",
                        "input": "q",
                        "reasoning": {"summary": "auto"},
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/anthropic/v1/messages",
                    json!({
                        "model": "test-model",
                        "max_tokens": 16,
                        "thinking": {"type": "adaptive"},
                        "messages": [{"role": "user", "content": "q"}],
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/anthropic/v1/messages",
                    json!({
                        "model": "test-model",
                        "max_tokens": 16,
                        "thinking": {"type": "enabled", "budget_tokens": 1024},
                        "messages": [{"role": "user", "content": "q"}],
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/anthropic/v1/messages",
                    json!({
                        "model": "test-model",
                        "max_tokens": 16,
                        "output_config": {"effort": "high"},
                        "messages": [{"role": "user", "content": "q"}],
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "chat_template_kwargs": { "budget_tokens": 512 },
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "chat_template_kwargs": { "preserve_thinking": true },
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "chat_template_kwargs": { "output_config": {"effort": "high"} },
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "mongrel_kv": { "page_base64": b64, "tenant_id": "tenant\u{0000}spoof" }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "mongrel_kv": { "page_base64": b64, "base_fingerprint": "fp\u{0000}spoof" }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "cache_salt": "salt\u{0000}spoof",
                        "messages": [{"role": "user", "content": "q"}]
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "reasoning": {},
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/responses",
                    json!({
                        "model": "test-model",
                        "input": "q",
                        "reasoning": {},
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "chat_template_kwargs": { "clear_thinking": false },
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "chat_template_kwargs": { "reasoning": {} },
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "chat_template_kwargs": { "effort_name": "high" },
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
                (
                    "/v1/chat/completions",
                    json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": "q"}],
                        "chat_template_kwargs": { "reasoning_budget_tokens": 128 },
                        "mongrel_kv": { "page_base64": b64 }
                    }),
                ),
            ];
            for (idx, (endpoint, body)) in thinking_bypasses.into_iter().enumerate() {
                let r = send(make_inline_app(), endpoint, &[], body).await;
                assert_eq!(
                    r.status,
                    StatusCode::BAD_REQUEST,
                    "thinking bypass {idx} on {endpoint} must fail closed HTTP 400, got {}: {}",
                    r.status,
                    r.body
                );
            }
            assert_eq!(
                check_src.observed.requests.lock().unwrap().len(),
                3,
                "no thinking bypass request may reach the model"
            );
        }

        // 8. [P0-2] Omitting a system message MUST hash `""` (never skip manifest
        //    `system_prompt_sha256` comparison or trust a caller-spoofed digest!).
        {
            let bound_page = conformance.join("security/bound_page.mkkv");
            let bound_manifest_str =
                std::fs::read_to_string(conformance.join("security/bound_page.manifest.json"))
                    .unwrap();
            let bound_manifest: Value = serde_json::from_str(&bound_manifest_str).unwrap();
            let manifest_sys_sha = bound_manifest["system_prompt_sha256"]
                .as_str()
                .unwrap()
                .to_owned();

            // 8a. Server has NO expected_system_prompt_sha256 configured, but the signed
            //     page's manifest binds a non-empty system prompt -> omitting system message
            //     must hash "" != manifest_sys_sha and fail closed HTTP 400!
            let mut bound_cfg = magnitude_engine::mongrelkv::MongrelKvConfig::disabled();
            bound_cfg.allowed_page_dirs = vec![conformance.clone()];
            bound_cfg.security_policy.manifest_hmac_key =
                Some(b"mongrelkv-conformance-bundle-key".to_vec());
            let bound_src = Arc::new(Scripted::new(Script::text("bound-ok")));
            let r_omit = send(
                router(Serving::new(bound_src.clone()).with_mongrel_kv(bound_cfg.clone())),
                "/v1/chat/completions",
                &[],
                json!({
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "user only without system prompt"}],
                    "mongrel_kv": {
                        "page_path": bound_page.to_str().unwrap()
                    }
                }),
            )
            .await;
            assert_eq!(
                r_omit.status,
                StatusCode::BAD_REQUEST,
                "omitting system message against system-prompt-bound manifest must fail closed: {}",
                r_omit.body
            );

            // 8b. Even when server pins expected_system_prompt_sha256 = manifest_sys_sha,
            //     a caller with NO system message spoofing mongrel_kv.system_prompt_sha256
            //     MUST fail closed HTTP 400!
            bound_cfg.security_policy.expected_system_prompt_sha256 =
                Some(manifest_sys_sha.clone());
            bound_cfg.security_policy.require_system_prompt_sha256 = true;
            let r_spoof = send(
                router(Serving::new(bound_src.clone()).with_mongrel_kv(bound_cfg)),
                "/v1/chat/completions",
                &[],
                json!({
                    "model": "test-model",
                    "messages": [{"role": "user", "content": "spoofed digest without system message"}],
                    "mongrel_kv": {
                        "page_path": bound_page.to_str().unwrap(),
                        "system_prompt_sha256": manifest_sys_sha
                    }
                }),
            )
            .await;
            assert_eq!(
                r_spoof.status,
                StatusCode::BAD_REQUEST,
                "spoofed mongrel_kv.system_prompt_sha256 with omitted system message must fail closed: {}",
                r_spoof.body
            );
            assert_eq!(bound_src.observed.requests.lock().unwrap().len(), 0);
        }
    }
}

#[tokio::test]
async fn per_model_sampling_defaults_apply_across_all_protocols_with_request_override_precedence() {
    use futures_util::{SinkExt, StreamExt};
    use tokio_tungstenite::tungstenite::Message;

    let defaults = SamplingDefaults {
        temperature: Some(0.6),
        top_p: Some(0.85),
        top_k: Some(40),
        min_p: Some(0.05),
        repetition_penalty: Some(1.15),
        presence_penalty: Some(0.4),
        frequency_penalty: Some(-0.2),
    };
    let source = Scripted::new(Script::text("ok")).with_sampling_defaults(defaults);
    let observed = source.observed.clone();
    let router = app(source);

    // 1. /v1/chat/completions (non-stream) — inherits all per-model defaults.
    let reply = send(
        router.clone(),
        "/v1/chat/completions",
        &[],
        json!({
            "model": "test-model",
            "messages": [{ "role": "user", "content": "hello" }]
        }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);

    // 2. /v1/chat/completions (stream with progress + explicit temperature override).
    let reply = send(
        router.clone(),
        "/v1/chat/completions",
        &[("Magnitude-Include-Progress", "true")],
        json!({
            "model": "test-model",
            "stream": true,
            "temperature": 0.2,
            "messages": [{ "role": "user", "content": "hello" }]
        }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);

    // 3. /anthropic/v1/messages (non-stream) — inherits repetition_penalty, min_p, etc.
    let reply = send(
        router.clone(),
        "/anthropic/v1/messages",
        &[],
        json!({
            "model": "test-model",
            "max_tokens": 16,
            "messages": [{ "role": "user", "content": "hello" }]
        }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);

    // 4. /anthropic/v1/messages with explicit top_k override.
    let reply = send(
        router.clone(),
        "/anthropic/v1/messages",
        &[],
        json!({
            "model": "test-model",
            "max_tokens": 16,
            "top_k": 7,
            "messages": [{ "role": "user", "content": "hello" }]
        }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);

    // 5. /v1/responses (HTTP non-stream) — inherits all defaults including repetition_penalty.
    let reply = send(
        router.clone(),
        "/v1/responses",
        &[],
        json!({
            "model": "test-model",
            "input": "hello"
        }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);

    // 6. /v1/responses (HTTP SSE with explicit top_p override).
    let reply = send(
        router.clone(),
        "/v1/responses",
        &[],
        json!({
            "model": "test-model",
            "stream": true,
            "top_p": 0.5,
            "input": "hello"
        }),
    )
    .await;
    assert_eq!(reply.status, StatusCode::OK, "{}", reply.body);

    // 7. /v1/responses (WebSocket) — inherits per-model defaults.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let ws_router = router.clone();
    tokio::spawn(async move {
        axum::serve(listener, ws_router).await.unwrap();
    });
    let (mut ws, _) = tokio_tungstenite::connect_async(format!("ws://{addr}/v1/responses"))
        .await
        .expect("websocket upgrade");
    ws.send(Message::Text(
        json!({
            "type": "response.create",
            "model": "test-model",
            "input": "hello ws"
        })
        .to_string()
        .into(),
    ))
    .await
    .unwrap();
    while let Some(Ok(Message::Text(text))) = ws.next().await {
        let event: Value = serde_json::from_str(&text).unwrap();
        if event["type"] == "response.completed" {
            break;
        }
    }
    let _ = ws.close(None).await;

    let requests = observed.requests.lock().unwrap();
    assert_eq!(requests.len(), 7);

    let assert_all_defaults = |sampling: &SamplingControls| {
        assert_eq!(sampling.temperature, 0.6);
        assert_eq!(sampling.top_p, 0.85);
        assert_eq!(sampling.top_k, 40);
        assert_eq!(sampling.min_p, 0.05);
        assert_eq!(sampling.repetition_penalty, 1.15);
        assert_eq!(sampling.presence_penalty, 0.4);
        assert_eq!(sampling.frequency_penalty, -0.2);
    };

    // 1. Chat non-stream
    assert_all_defaults(&requests[0].1.controls.sampling);
    // 2. Chat stream with explicit temperature=0.2, others from model defaults
    assert_eq!(requests[1].1.controls.sampling.temperature, 0.2);
    assert_eq!(requests[1].1.controls.sampling.repetition_penalty, 1.15);
    assert_eq!(requests[1].1.controls.sampling.top_p, 0.85);
    // 3. Anthropic non-stream
    assert_all_defaults(&requests[2].1.controls.sampling);
    // 4. Anthropic with explicit top_k=7
    assert_eq!(requests[3].1.controls.sampling.top_k, 7);
    assert_eq!(requests[3].1.controls.sampling.temperature, 0.6);
    assert_eq!(requests[3].1.controls.sampling.repetition_penalty, 1.15);
    // 5. Responses HTTP non-stream
    assert_all_defaults(&requests[4].1.controls.sampling);
    // 6. Responses HTTP SSE with explicit top_p=0.5
    assert_eq!(requests[5].1.controls.sampling.top_p, 0.5);
    assert_eq!(requests[5].1.controls.sampling.temperature, 0.6);
    assert_eq!(requests[5].1.controls.sampling.repetition_penalty, 1.15);
    // 7. Responses WebSocket
    assert_all_defaults(&requests[6].1.controls.sampling);
}

#[tokio::test]
async fn invalid_sampling_parameters_return_400_before_invoking_model() {
    let source = Scripted::new(Script::text("ok")).with_sampling_defaults(SamplingDefaults {
        temperature: Some(0.7),
        ..SamplingDefaults::default()
    });
    let observed = source.observed.clone();
    let router = app(source);

    let cases = [
        (
            "/v1/chat/completions",
            json!({
                "model": "test-model",
                "temperature": 3.0,
                "messages": [{ "role": "user", "content": "hi" }]
            }),
        ),
        (
            "/v1/chat/completions",
            json!({
                "model": "test-model",
                "repetition_penalty": 0.0,
                "messages": [{ "role": "user", "content": "hi" }]
            }),
        ),
        (
            "/anthropic/v1/messages",
            json!({
                "model": "test-model",
                "max_tokens": 16,
                "top_p": 0.0,
                "messages": [{ "role": "user", "content": "hi" }]
            }),
        ),
        (
            "/v1/responses",
            json!({
                "model": "test-model",
                "temperature": -0.5,
                "input": "hi"
            }),
        ),
    ];

    for (path, body) in cases {
        let reply = send(router.clone(), path, &[], body).await;
        assert_eq!(
            reply.status,
            StatusCode::BAD_REQUEST,
            "{path} should return 400: {}",
            reply.body
        );
    }
    assert_eq!(
        observed.invocations.load(Ordering::Relaxed),
        0,
        "invalid sampling parameters must fail before model invoke/load"
    );
}
