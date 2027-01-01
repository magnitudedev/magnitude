//! OpenAI Chat Completions (stream and non-stream) and chat template
//! application.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::convert::Infallible;
use std::num::NonZeroU32;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use magnitude_chat::output::{
    Completion, OutputEvent, OutputJournal, Progress, Termination, TimingSnapshot, TokenLogprob,
    TokenLogprobs,
};
use magnitude_chat::request::{
    AssistantTurn, Conversation, Entry, OutputFormat, PromptCache, ToolCall, ToolDefinition,
    ToolExchange, ToolResultPart, Tools, UserPart,
};
use magnitude_chat::schema::JsonSchema;
use magnitude_chat::{
    ChatInput, EndOfGeneration, ReasoningIntent, TOP_LOGPROBS, TokenId, ToolChoice,
    reasoning::normalize_effort,
};
use serde::{Deserialize, Deserializer, Serialize};
use serde_json::{Map, Value as JsonValue};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use utoipa::openapi::Ref;
use utoipa::openapi::schema::{AnyOfBuilder, ObjectBuilder, SchemaType, Type};
use utoipa::{PartialSchema, ToSchema};

use crate::error::{ApiError, ApiErrorBody, ErrorResponse, ServingError};
use crate::sampling::{
    PreparedGenerationRequest, SamplingRequest, ValidatedSamplingRequest, validate_sampling,
};
use crate::source::{
    GenerationEvent, GenerationStream, LoadProgress, ModelLoadDetails, ModelLoadProgress,
    ModelLoadStage, ModelLookup, normalize_model,
};
use magnitude_engine::chat::AppliedTemplate;
use crate::{
    STREAM_KEEPALIVE_INTERVAL, Serving, include_progress, media, or_shutdown, shutdown_triggered,
    unix_timestamp, until_shutdown, wire, with_request_id,
};

fn deserialize_bool_or_false<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: Deserializer<'de>,
{
    Ok(JsonValue::deserialize(deserializer)?
        .as_bool()
        .unwrap_or(false))
}

pub use schema::{
    AllowedToolRequest, AllowedToolsChoiceRequest, AllowedToolsModeRequest, AllowedToolsRequest,
    AllowedToolsType, ApplyTemplateRequest, ApplyTemplateResponse, ChatCompletionChoice,
    ChatCompletionChunk, ChatCompletionMessage, ChatCompletionProgress, ChatCompletionRequest,
    ChatCompletionResponse, ChatContentPartRequest, ChatContentRequest, ChatMessageRequest,
    ChatReasoningRequest, ChatToolCallRequest, ChatToolRequest, ChoiceLogprobs, ChunkChoice,
    ChunkDelta, ChunkFunctionDelta, ChunkToolCall, CompletionFunctionCall, CompletionToolCall,
    CountResponse, FunctionDefinitionRequest, FunctionNameRequest, FunctionToolChoiceRequest,
    FunctionType, GrammarTriggerResponse, ImageUrlRequest, JsonSchemaRequest,
    NamedFunctionCallRequest, PromptTokensDetails, ReasoningEffortRequest, ResponseFormatRequest,
    StopRequest, StreamOptions, Timings, TokenLogprobResponse, ToolChoiceModeRequest,
    ToolChoiceRequest, TopLogprobResponse, Usage,
};

/// The Chat Completions wire types, in a module of their own for the lint
/// their derived schemas need.
mod schema {
    #![allow(
        clippy::large_stack_frames,
        reason = "utoipa's derived `ToSchema::schema` builds a whole type's schema in one generated frame, which this module cannot split; it runs only as the OpenAPI document is built"
    )]

    use super::*;

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ApplyTemplateRequest {
        #[schema(nullable = false)]
        pub model: Option<String>,
        pub messages: Vec<ChatMessageRequest>,
        #[schema(nullable = false)]
        pub tools: Option<Vec<ChatToolRequest>>,
        #[schema(nullable = false)]
        pub tool_choice: Option<ToolChoiceRequest>,
        #[schema(nullable = false)]
        pub parallel_tool_calls: Option<bool>,
        #[schema(nullable = false)]
        pub response_format: Option<ResponseFormatRequest>,
        #[schema(nullable = false)]
        pub chat_template_kwargs: Option<BTreeMap<String, JsonValue>>,
    }

    #[derive(Debug, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ApplyTemplateResponse {
        pub prompt: String,
        pub generation_prompt: String,
        pub grammar: String,
        pub grammar_lazy: bool,
        pub grammar_triggers: Vec<GrammarTriggerResponse>,
        pub preserved_tokens: Vec<String>,
        pub additional_stops: Vec<String>,
        pub supports_thinking: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub thinking_start_tag: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub thinking_end_tag: Option<String>,
        pub template_fingerprint: String,
    }

    /// Lazy grammar triggers. The engine's grammars are never lazy, so responses
    /// carry none; the shape remains part of the published contract.
    #[derive(Debug, Serialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
    pub enum GrammarTriggerResponse {
        Token { value: String, token: i32 },
        Word { value: String },
        Pattern { value: String },
        PatternFull { value: String },
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ChatCompletionRequest {
        #[schema(nullable = false)]
        pub model: Option<String>,
        pub messages: Vec<ChatMessageRequest>,
        #[schema(nullable = false)]
        pub max_tokens: Option<u32>,
        #[schema(nullable = false)]
        pub max_completion_tokens: Option<u32>,
        #[schema(nullable = false)]
        pub temperature: Option<f32>,
        #[schema(nullable = false)]
        pub top_p: Option<f32>,
        /// Keep the `top_k` most likely tokens; 0 disables the filter.
        #[schema(nullable = false)]
        pub top_k: Option<u32>,
        #[schema(nullable = false)]
        pub min_p: Option<f32>,
        #[schema(nullable = false)]
        pub repetition_penalty: Option<f32>,
        #[schema(nullable = false)]
        pub presence_penalty: Option<f32>,
        #[schema(nullable = false)]
        pub frequency_penalty: Option<f32>,
        #[schema(nullable = false)]
        pub seed: Option<i64>,
        /// Token ids the model never selects, mapped to `-100`. No other bias
        /// value is supported.
        #[schema(nullable = false)]
        pub logit_bias: Option<BTreeMap<String, f32>>,
        /// Only one choice is generated.
        #[serde(default = "wire::one", deserialize_with = "wire::null_as_one")]
        #[schema(default = 1)]
        pub n: u32,
        #[schema(nullable = false)]
        pub tools: Option<Vec<ChatToolRequest>>,
        #[schema(nullable = false)]
        pub tool_choice: Option<ToolChoiceRequest>,
        #[schema(nullable = false)]
        pub parallel_tool_calls: Option<bool>,
        #[schema(nullable = false)]
        pub store: Option<bool>,
        #[schema(nullable = false)]
        pub reasoning: Option<ChatReasoningRequest>,
        #[schema(nullable = false)]
        pub reasoning_effort: Option<ReasoningEffortRequest>,
        #[schema(nullable = false)]
        pub enable_thinking: Option<bool>,
        #[schema(nullable = false)]
        pub thinking_budget_tokens: Option<u32>,
        #[schema(nullable = false)]
        pub response_format: Option<ResponseFormatRequest>,
        #[schema(nullable = false)]
        pub chat_template_kwargs: Option<BTreeMap<String, JsonValue>>,
        #[schema(nullable = false)]
        pub stop: Option<StopRequest>,
        #[serde(default, deserialize_with = "wire::null_as_default")]
        pub stream: bool,
        #[schema(nullable = false)]
        pub stream_options: Option<StreamOptions>,
        #[serde(default = "wire::default_true", deserialize_with = "wire::null_as_true")]
        #[schema(default = true)]
        pub cache_prompt: bool,
        /// Confines prefix-cache sharing to requests with the same salt, as
        /// vLLM's and SGLang's `cache_salt`. At most 1024 characters
        /// (Unicode scalar values).
        #[schema(nullable = false, min_length = 1)]
        pub cache_salt: Option<String>,
        #[serde(default, deserialize_with = "deserialize_bool_or_false")]
        #[schema(default = false)]
        pub ignore_eos: bool,
        #[serde(default, deserialize_with = "deserialize_bool_or_false")]
        #[schema(default = false)]
        pub timings_per_token: bool,
        #[serde(default, deserialize_with = "wire::null_as_default")]
        #[schema(default = false)]
        pub logprobs: bool,
        #[schema(nullable = false)]
        pub top_logprobs: Option<u8>,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "role", rename_all = "lowercase")]
    pub enum ChatMessageRequest {
        System {
            content: ChatContentRequest,
        },
        Developer {
            content: ChatContentRequest,
        },
        User {
            content: ChatContentRequest,
        },
        Assistant {
            #[serde(default)]
            #[schema(schema_with = nullable_chat_content)]
            content: Option<ChatContentRequest>,
            #[serde(default)]
            #[schema(nullable = false)]
            reasoning_content: Option<String>,
            #[serde(default, deserialize_with = "wire::null_as_default")]
            tool_calls: Vec<ChatToolCallRequest>,
        },
        Tool {
            tool_call_id: String,
            #[serde(default)]
            #[schema(schema_with = nullable_chat_content)]
            content: Option<ChatContentRequest>,
            #[schema(nullable = false)]
            #[allow(dead_code)]
            name: Option<String>,
        },
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(untagged)]
    pub enum ChatContentRequest {
        Text(String),
        Parts(Vec<ChatContentPartRequest>),
    }

    fn nullable_chat_content() -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
        AnyOfBuilder::new()
            .item(Ref::from_schema_name(ChatContentRequest::name()))
            .item(ObjectBuilder::new().schema_type(SchemaType::Type(Type::Null)))
            .into()
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum ChatContentPartRequest {
        Text { text: String },
        Refusal { refusal: String },
        ImageUrl { image_url: ImageUrlRequest },
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ImageUrlRequest {
        pub url: String,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ChatToolCallRequest {
        pub id: String,
        #[allow(dead_code)]
        pub r#type: FunctionType,
        pub function: NamedFunctionCallRequest,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct NamedFunctionCallRequest {
        pub name: String,
        pub arguments: String,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ChatToolRequest {
        #[allow(dead_code)]
        pub r#type: FunctionType,
        pub function: FunctionDefinitionRequest,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct FunctionDefinitionRequest {
        pub name: String,
        #[schema(nullable = false)]
        pub description: Option<String>,
        #[serde(default)]
        #[schema(nullable = false)]
        pub parameters: Option<JsonValue>,
        #[schema(nullable = false)]
        #[allow(dead_code)]
        pub strict: Option<bool>,
    }

    #[derive(Debug, Clone, Copy, Deserialize, ToSchema)]
    #[serde(rename_all = "lowercase")]
    pub enum FunctionType {
        Function,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(untagged)]
    pub enum ToolChoiceRequest {
        Mode(ToolChoiceModeRequest),
        Function(FunctionToolChoiceRequest),
        AllowedTools(AllowedToolsChoiceRequest),
    }

    #[derive(Debug, Clone, Copy, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum ToolChoiceModeRequest {
        None,
        Auto,
        Required,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct FunctionToolChoiceRequest {
        #[allow(dead_code)]
        pub r#type: FunctionType,
        pub function: FunctionNameRequest,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct FunctionNameRequest {
        pub name: String,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct AllowedToolsChoiceRequest {
        #[allow(dead_code)]
        pub r#type: AllowedToolsType,
        pub allowed_tools: AllowedToolsRequest,
    }

    #[derive(Debug, Clone, Copy, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum AllowedToolsType {
        AllowedTools,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct AllowedToolsRequest {
        pub mode: AllowedToolsModeRequest,
        pub tools: Vec<AllowedToolRequest>,
    }

    #[derive(Debug, Clone, Copy, Deserialize, ToSchema)]
    #[serde(rename_all = "lowercase")]
    pub enum AllowedToolsModeRequest {
        Auto,
        Required,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct AllowedToolRequest {
        #[allow(dead_code)]
        pub r#type: FunctionType,
        pub function: FunctionNameRequest,
    }

    #[derive(Debug, Clone, Deserialize, ToSchema)]
    #[serde(transparent)]
    pub struct ReasoningEffortRequest(pub String);

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ChatReasoningRequest {
        #[schema(nullable = false)]
        pub effort: Option<ReasoningEffortRequest>,
        #[schema(nullable = false)]
        pub enabled: Option<bool>,
        #[schema(nullable = false)]
        pub max_tokens: Option<u32>,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum ResponseFormatRequest {
        Text,
        JsonObject,
        Grammar { grammar: String },
        JsonSchema { json_schema: JsonSchemaRequest },
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct JsonSchemaRequest {
        pub name: String,
        pub schema: JsonValue,
        #[serde(default, deserialize_with = "wire::null_as_default")]
        pub strict: bool,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(untagged)]
    pub enum StopRequest {
        One(String),
        Many(Vec<String>),
    }

    #[derive(Debug, Default, Deserialize, ToSchema)]
    pub struct StreamOptions {
        #[schema(nullable = false)]
        pub include_usage: Option<bool>,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ChatCompletionChunk {
        pub id: String,
        pub object: &'static str,
        pub created: u64,
        pub model: String,
        pub choices: Vec<ChunkChoice>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub progress: Option<ChatCompletionProgress>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub usage: Option<Usage>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub timings: Option<Timings>,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(tag = "phase", rename_all = "snake_case")]
    pub enum ChatCompletionProgress {
        ModelLoading {
            stage: ModelLoadStage,
            fraction: f32,
            #[serde(skip_serializing_if = "Option::is_none")]
            #[schema(nullable = false)]
            details: Option<ModelLoadDetails>,
        },
        Queued,
        Preparing,
        Prefill {
            completed_tokens: u64,
            total_tokens: u64,
            cached_tokens: u64,
        },
        Generating,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ChunkChoice {
        pub index: u32,
        pub delta: ChunkDelta,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub logprobs: Option<ChoiceLogprobs>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub finish_reason: Option<String>,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ChoiceLogprobs {
        pub content: Vec<TokenLogprobResponse>,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct TokenLogprobResponse {
        pub token: String,
        pub logprob: f32,
        pub bytes: Vec<u8>,
        pub top_logprobs: Vec<TopLogprobResponse>,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct TopLogprobResponse {
        pub token: String,
        pub logprob: f32,
        pub bytes: Vec<u8>,
    }

    #[derive(Debug, Clone, Default, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ChunkDelta {
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub role: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub content: Option<Option<String>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub reasoning_content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub tool_calls: Option<Vec<ChunkToolCall>>,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ChunkToolCall {
        pub index: u32,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub id: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub r#type: Option<&'static str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub function: Option<ChunkFunctionDelta>,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ChunkFunctionDelta {
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub name: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub arguments: Option<String>,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ChatCompletionResponse {
        pub id: String,
        pub object: &'static str,
        pub created: u64,
        pub model: String,
        pub choices: Vec<ChatCompletionChoice>,
        pub usage: Usage,
        pub timings: Timings,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ChatCompletionChoice {
        pub index: u32,
        pub message: ChatCompletionMessage,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub logprobs: Option<ChoiceLogprobs>,
        pub finish_reason: String,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct ChatCompletionMessage {
        pub role: &'static str,
        pub content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub reasoning_content: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub tool_calls: Option<Vec<CompletionToolCall>>,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct CompletionToolCall {
        pub id: String,
        pub r#type: &'static str,
        pub function: CompletionFunctionCall,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct CompletionFunctionCall {
        pub name: String,
        pub arguments: String,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct Usage {
        pub prompt_tokens: u64,
        pub completion_tokens: u64,
        pub total_tokens: u64,
        pub prompt_tokens_details: PromptTokensDetails,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct PromptTokensDetails {
        pub cached_tokens: u64,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    #[serde(deny_unknown_fields)]
    pub struct Timings {
        pub cache_n: u64,
        pub prompt_n: u64,
        pub prompt_ms: f64,
        pub time_to_first_token_ms: f64,
        pub prompt_per_token_ms: f64,
        pub prompt_per_second: f64,
        pub predicted_n: u64,
        pub predicted_ms: f64,
        pub predicted_per_token_ms: f64,
        pub predicted_per_second: f64,
        /// Time spent inside the sampler for this request.
        pub sampler_ms: f64,
        /// Time spent incrementally parsing generated chat output for this request.
        pub parser_ms: f64,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub draft_n: Option<u64>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub draft_n_accepted: Option<u64>,
    }

    /// Input tokens a Chat Completions request occupies.
    #[derive(Debug, Serialize, ToSchema)]
    pub struct CountResponse {
        pub prompt_tokens: u64,
    }
}

impl ReasoningEffortRequest {
    /// The normalized public effort this spelling names.
    pub(crate) fn normalize(&self) -> Result<&'static str, ApiError> {
        normalize_effort(&self.0).ok_or_else(|| {
            ApiError::invalid(format!("unsupported reasoning_effort spelling: {}", self.0))
        })
    }
}

/// The data payload of a Chat Completions SSE frame. Successful frames are
/// chunks; a failure after HTTP commitment is the standard OpenAI error
/// envelope carried by an `error` SSE event.
#[derive(Debug, Clone, Serialize)]
#[serde(untagged)]
pub enum ChatCompletionStreamEvent {
    Chunk(ChatCompletionChunk),
    Error(ErrorResponse),
}

impl PartialSchema for ChatCompletionStreamEvent {
    fn schema() -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
        AnyOfBuilder::new()
            .item(Ref::from_schema_name(ChatCompletionChunk::name()))
            .item(Ref::from_schema_name(ErrorResponse::name()))
            .description(Some(
                "A successful Chat Completions chunk or a post-commit OpenAI error envelope.",
            ))
            .into()
    }
}

impl ToSchema for ChatCompletionStreamEvent {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        schemas.push((
            ChatCompletionChunk::name().into_owned(),
            ChatCompletionChunk::schema(),
        ));
        ChatCompletionChunk::schemas(schemas);
        schemas.push((ErrorResponse::name().into_owned(), ErrorResponse::schema()));
        ErrorResponse::schemas(schemas);
    }
}

impl ChatCompletionProgress {
    /// Model loading progress, as every streaming protocol reports it.
    pub(crate) fn model_loading(load: ModelLoadProgress) -> Self {
        Self::ModelLoading {
            stage: load.stage,
            fraction: load.fraction.clamp(0.0, 1.0),
            details: load.details,
        }
    }
}

pub(crate) fn chat_finish_reason(termination: &Termination) -> &'static str {
    match termination {
        Termination::Natural | Termination::StopSequence(_) => "stop",
        Termination::OutputLimit => "length",
        Termination::ToolCalls => "tool_calls",
    }
}

pub(crate) fn usage_values(completion: &Completion) -> Usage {
    let usage = completion.usage;
    Usage {
        prompt_tokens: usage.input_tokens,
        completion_tokens: usage.output_tokens,
        total_tokens: usage.input_tokens.saturating_add(usage.output_tokens),
        prompt_tokens_details: PromptTokensDetails {
            cached_tokens: usage.cached_input_tokens,
        },
    }
}

pub(crate) fn timing_values(snapshot: &TimingSnapshot) -> Timings {
    let prompt_n = snapshot
        .prompt_tokens
        .saturating_sub(snapshot.cached_prompt_tokens);
    let timings = &snapshot.timings;
    let (prompt_per_token_ms, prompt_per_second) = throughput(prompt_n, timings.prompt_ms);
    // Decode produces every token after the first, which the prompt's pass produces.
    let (predicted_per_token_ms, predicted_per_second) =
        throughput(snapshot.generated_tokens.saturating_sub(1), timings.decode_ms);
    Timings {
        cache_n: snapshot.cached_prompt_tokens,
        prompt_n,
        prompt_ms: timings.prompt_ms,
        time_to_first_token_ms: timings.time_to_first_token_ms,
        prompt_per_token_ms,
        prompt_per_second,
        predicted_n: snapshot.generated_tokens,
        predicted_ms: timings.decode_ms,
        predicted_per_token_ms,
        predicted_per_second,
        sampler_ms: timings.sampler_ms,
        parser_ms: timings.parser_ms,
        draft_n: (timings.draft_tokens > 0).then_some(timings.draft_tokens),
        draft_n_accepted: (timings.draft_tokens > 0).then_some(timings.accepted_draft_tokens),
    }
}

/// `tokens` produced in `elapsed_ms` as milliseconds a token and tokens a second, each the other's
/// inverse; both zero where nothing was produced or no time passed.
fn throughput(tokens: u64, elapsed_ms: f64) -> (f64, f64) {
    if tokens == 0 || elapsed_ms <= 0.0 {
        (0.0, 0.0)
    } else {
        (elapsed_ms / tokens as f64, 1_000.0 * tokens as f64 / elapsed_ms)
    }
}

/// Collect a generation's terminal result and aggregate output. Output events
/// before admission and failures of the stream contract are errors.
pub(crate) async fn collect(
    mut stream: GenerationStream,
) -> Result<(magnitude_chat::output::Output, Completion), ServingError> {
    let mut journal = OutputJournal::default();
    loop {
        match stream.next().await {
            Some(GenerationEvent::Progress(_) | GenerationEvent::Admitted { .. }) => {}
            Some(GenerationEvent::Output { event, .. }) => {
                journal.push(&event).map_err(ServingError::Output)?
            }
            Some(GenerationEvent::Completed(completion)) => {
                let output = journal
                    .finish(&completion.termination)
                    .map_err(ServingError::Output)?;
                return Ok((output, completion));
            }
            Some(GenerationEvent::Failed(error)) => return Err(error),
            None => return Err(ended_without_outcome()),
        }
    }
}

pub(crate) fn ended_without_outcome() -> ServingError {
    ServingError::Internal("generation ended without a terminal outcome".into())
}

/// Wait for admission, keeping every event observed on the way. A failure
/// before admission is the request's HTTP error.
pub(crate) async fn admitted(
    stream: &mut GenerationStream,
) -> Result<(u64, Vec<GenerationEvent>), ServingError> {
    let mut before = Vec::new();
    loop {
        match stream.next().await {
            Some(GenerationEvent::Admitted { prompt_tokens }) => return Ok((prompt_tokens, before)),
            Some(GenerationEvent::Failed(error)) => return Err(error),
            Some(event @ GenerationEvent::Progress(_)) => before.push(event),
            Some(_) => {
                return Err(ServingError::Internal(
                    "generation produced output before admission".into(),
                ));
            }
            None => return Err(ended_without_outcome()),
        }
    }
}

pub(crate) fn chat_completion_response(
    id: String,
    created: u64,
    model: String,
    output: magnitude_chat::output::Output,
    completion: &Completion,
    logprobs: bool,
) -> ChatCompletionResponse {
    let tool_calls = (!output.tool_calls.is_empty()).then(|| {
        output
            .tool_calls
            .iter()
            .map(|call| CompletionToolCall {
                id: call.id.clone(),
                r#type: "function",
                function: CompletionFunctionCall {
                    name: call.name.clone(),
                    arguments: serde_json::to_string(&call.arguments)
                        .expect("a JSON object serializes"),
                },
            })
            .collect()
    });
    ChatCompletionResponse {
        id,
        object: "chat.completion",
        created,
        model,
        choices: vec![ChatCompletionChoice {
            index: 0,
            message: ChatCompletionMessage {
                role: "assistant",
                content: output.text,
                reasoning_content: output.reasoning,
                tool_calls,
            },
            logprobs: logprobs.then(|| choice_logprobs(output.logprobs)),
            finish_reason: chat_finish_reason(&completion.termination).to_owned(),
        }],
        usage: usage_values(completion),
        timings: timing_values(&completion.snapshot()),
    }
}

fn choice_logprobs(tokens: Vec<TokenLogprobs>) -> ChoiceLogprobs {
    ChoiceLogprobs {
        content: logprob_entries(tokens),
    }
}

pub(crate) fn logprob_entries(tokens: Vec<TokenLogprobs>) -> Vec<TokenLogprobResponse> {
    let text = |token: &TokenLogprob| String::from_utf8_lossy(&token.bytes).into_owned();
    tokens
        .into_iter()
        .map(|token| TokenLogprobResponse {
            token: text(&token.selected),
            logprob: token.selected.logprob,
            top_logprobs: token
                .top
                .into_iter()
                .map(|top| TopLogprobResponse {
                    token: text(&top),
                    logprob: top.logprob,
                    bytes: top.bytes,
                })
                .collect(),
            bytes: token.selected.bytes,
        })
        .collect()
}

pub(crate) fn requested_logprobs(
    requested: bool,
    top: Option<u8>,
    switch: &str,
) -> Result<Option<usize>, ApiError> {
    match (requested, top) {
        (false, Some(_)) => Err(ApiError::invalid(format!("top_logprobs requires {switch}"))),
        (false, None) => Ok(None),
        (true, top) => match usize::from(top.unwrap_or(0)) {
            top if top > TOP_LOGPROBS => Err(ApiError::invalid(format!(
                "top_logprobs must be at most {TOP_LOGPROBS}"
            ))),
            top => Ok(Some(top)),
        },
    }
}

fn chunk(id: &str, created: u64, model: &str) -> ChatCompletionChunk {
    ChatCompletionChunk {
        id: id.into(),
        object: "chat.completion.chunk",
        created,
        model: model.into(),
        choices: Vec::new(),
        progress: None,
        usage: None,
        timings: None,
    }
}

fn choice_chunk(
    id: &str,
    created: u64,
    model: &str,
    delta: ChunkDelta,
    finish_reason: Option<String>,
    timings: Option<Timings>,
) -> ChatCompletionChunk {
    ChatCompletionChunk {
        choices: vec![ChunkChoice {
            index: 0,
            delta,
            logprobs: None,
            finish_reason,
        }],
        timings,
        ..chunk(id, created, model)
    }
}

pub(crate) fn progress_value(progress: Progress) -> ChatCompletionProgress {
    match progress {
        Progress::Preparing => ChatCompletionProgress::Preparing,
        Progress::Queued => ChatCompletionProgress::Queued,
        Progress::Prefill {
            completed_tokens,
            total_tokens,
            cached_tokens,
        } => ChatCompletionProgress::Prefill {
            completed_tokens,
            total_tokens,
            cached_tokens,
        },
        Progress::Generating => ChatCompletionProgress::Generating,
    }
}

pub(crate) fn output_delta(event: OutputEvent) -> Result<Option<ChunkDelta>, ServingError> {
    let index = |index: usize| {
        u32::try_from(index).map_err(|_| {
            ServingError::Internal("tool-call index exceeds the HTTP protocol range".into())
        })
    };
    Ok(Some(match event {
        OutputEvent::Started => ChunkDelta {
            role: Some("assistant".into()),
            content: Some(None),
            ..ChunkDelta::default()
        },
        OutputEvent::TextDelta(text) => ChunkDelta {
            content: Some(Some(text)),
            ..ChunkDelta::default()
        },
        OutputEvent::ReasoningDelta(text) => ChunkDelta {
            reasoning_content: Some(text),
            ..ChunkDelta::default()
        },
        OutputEvent::ToolCallStarted { index: call, id, name } => ChunkDelta {
            tool_calls: Some(vec![ChunkToolCall {
                index: index(call)?,
                r#type: Some("function"),
                id: Some(id),
                function: Some(ChunkFunctionDelta {
                    name: Some(name),
                    arguments: None,
                }),
            }]),
            ..ChunkDelta::default()
        },
        OutputEvent::ToolInputDelta { index: call, fragment } => ChunkDelta {
            tool_calls: Some(vec![ChunkToolCall {
                index: index(call)?,
                r#type: None,
                id: None,
                function: Some(ChunkFunctionDelta {
                    name: None,
                    arguments: Some(fragment),
                }),
            }]),
            ..ChunkDelta::default()
        },
        OutputEvent::ToolCallFinished { .. } | OutputEvent::Logprobs(_) => return Ok(None),
    }))
}

type SseSender = mpsc::Sender<Result<Event, Infallible>>;

async fn emit(sender: &SseSender, event: &ChatCompletionStreamEvent) -> bool {
    let kind_error = matches!(event, ChatCompletionStreamEvent::Error(_));
    let Ok(data) = serde_json::to_string(event) else {
        return false;
    };
    let mut frame = Event::default().data(data);
    if kind_error {
        frame = frame.event("error");
    }
    sender.send(Ok(frame)).await.is_ok()
}

async fn emit_chunk(sender: &SseSender, chunk: ChatCompletionChunk) -> bool {
    emit(sender, &ChatCompletionStreamEvent::Chunk(chunk)).await
}

async fn emit_error(sender: &SseSender, error: ApiErrorBody) {
    emit(sender, &ChatCompletionStreamEvent::Error(ErrorResponse { error })).await;
}

pub(crate) fn validate_apply_template_request(
    request: ApplyTemplateRequest,
) -> Result<ChatInput, ApiError> {
    let validated = validate_request(ChatCompletionRequest {
        model: request.model,
        messages: request.messages,
        max_tokens: None,
        max_completion_tokens: None,
        temperature: None,
        top_p: None,
        top_k: None,
        min_p: None,
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        seed: None,
        logit_bias: None,
        n: 1,
        tools: request.tools,
        tool_choice: request.tool_choice,
        parallel_tool_calls: request.parallel_tool_calls,
        store: None,
        reasoning: None,
        reasoning_effort: None,
        enable_thinking: None,
        thinking_budget_tokens: None,
        response_format: request.response_format,
        chat_template_kwargs: request.chat_template_kwargs,
        stop: None,
        stream: true,
        stream_options: None,
        cache_prompt: true,
        cache_salt: None,
        ignore_eos: false,
        timings_per_token: false,
        logprobs: false,
        top_logprobs: None,
    })?;
    Ok(finalize_request(validated)?.input)
}

pub(crate) fn apply_template_response(prepared: AppliedTemplate) -> ApplyTemplateResponse {
    ApplyTemplateResponse {
        prompt: prepared.prompt,
        generation_prompt: prepared.generation_prompt,
        grammar: prepared.grammar,
        grammar_lazy: false,
        grammar_triggers: Vec::new(),
        preserved_tokens: prepared.preserved_tokens,
        additional_stops: prepared.additional_stops,
        supports_thinking: prepared.supports_thinking,
        thinking_start_tag: prepared.thinking_start_tag,
        thinking_end_tag: prepared.thinking_end_tag,
        template_fingerprint: prepared.template_fingerprint,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChatDelivery {
    Complete,
    Stream(StreamPlan),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct StreamPlan {
    pub(crate) include_progress: bool,
    pub(crate) timings_per_token: bool,
    pub(crate) include_usage: bool,
}

impl ChatDelivery {
    fn with_progress(self, include_progress: bool) -> Self {
        match self {
            Self::Complete => Self::Complete,
            Self::Stream(plan) => Self::Stream(StreamPlan {
                include_progress,
                ..plan
            }),
        }
    }
}

pub(crate) struct ValidatedChatRequest {
    pub(crate) model: Option<String>,
    conversation: Conversation,
    tools: Vec<ToolDefinition>,
    tool_choice: ToolChoice,
    parallel_tool_calls: bool,
    reasoning: Option<ChatReasoningRequest>,
    reasoning_effort: Option<ReasoningEffortRequest>,
    enable_thinking: Option<bool>,
    thinking_budget_tokens: Option<u32>,
    response_format: OutputFormat,
    template_args: BTreeMap<String, JsonValue>,
    stop: Vec<String>,
    max_tokens: Option<NonZeroU32>,
    sampling: ValidatedSamplingRequest,
    suppressed_tokens: BTreeSet<TokenId>,
    prompt_cache: PromptCache,
    ignore_eos: bool,
    logprobs: Option<usize>,
    pub(crate) delivery: ChatDelivery,
}

pub(crate) struct AdaptedChatRequest {
    pub(crate) model: Option<String>,
    pub(crate) request: PreparedGenerationRequest,
    pub(crate) delivery: ChatDelivery,
}

pub(crate) fn adapt_request(request: ChatCompletionRequest) -> Result<AdaptedChatRequest, ApiError> {
    let validated = validate_request(request)?;
    let model = normalize_model(validated.model.clone());
    let delivery = validated.delivery;
    let request = finalize_request(validated)?;
    Ok(AdaptedChatRequest {
        model,
        request,
        delivery,
    })
}

/// Convert a completion request to the host input shared by rendering and counting.
pub fn chat_input(request: ChatCompletionRequest) -> Result<ChatInput, ApiError> {
    Ok(adapt_request(request)?.request.input)
}

pub(crate) fn validate_request(
    request: ChatCompletionRequest,
) -> Result<ValidatedChatRequest, ApiError> {
    if request.store == Some(true) {
        return Err(ApiError::invalid(
            "store is not supported by this local runtime",
        ));
    }
    if request.n != 1 {
        return Err(ApiError::invalid("only one choice (n = 1) is supported"));
    }
    if request.messages.is_empty() {
        return Err(ApiError::invalid("messages must not be empty"));
    }
    if request.max_tokens.is_some() && request.max_completion_tokens.is_some() {
        return Err(ApiError::invalid(
            "max_tokens and max_completion_tokens cannot both be set",
        ));
    }
    let max_tokens = request
        .max_completion_tokens
        .or(request.max_tokens)
        .map(|value| {
            NonZeroU32::new(value)
                .ok_or_else(|| ApiError::invalid("max tokens must be greater than zero"))
        })
        .transpose()?;
    let sampling = validate_sampling(SamplingRequest {
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        min_p: request.min_p,
        repetition_penalty: request.repetition_penalty,
        presence_penalty: request.presence_penalty,
        frequency_penalty: request.frequency_penalty,
        seed: request.seed,
    })?;
    let suppressed_tokens = suppressed_tokens(request.logit_bias.unwrap_or_default())?;
    // A request that does not cache its prompt shares nothing, so its salt
    // is moot once validated.
    let partition = cache_salt(request.cache_salt)?;
    let prompt_cache = if request.cache_prompt {
        PromptCache::Allowed { partition }
    } else {
        PromptCache::Disabled
    };
    let conversation = chat_context(request.messages)?;
    let (tools, tool_names) = tools(request.tools.unwrap_or_default())?;
    let tool_choice = tool_choice(request.tool_choice, &tool_names)?;
    let template_args = request.chat_template_kwargs.unwrap_or_default();
    if template_args.keys().any(String::is_empty) {
        return Err(ApiError::invalid(
            "chat_template_kwargs keys must not be empty",
        ));
    }
    let response_format = response_format(request.response_format)?;
    let stop = stops(request.stop)?;
    let logprobs = requested_logprobs(request.logprobs, request.top_logprobs, "logprobs")?;
    let delivery = if request.stream {
        ChatDelivery::Stream(StreamPlan {
            include_progress: false,
            timings_per_token: request.timings_per_token,
            include_usage: request
                .stream_options
                .and_then(|options| options.include_usage)
                .unwrap_or(false),
        })
    } else {
        ChatDelivery::Complete
    };
    Ok(ValidatedChatRequest {
        model: request.model,
        conversation,
        tools,
        tool_choice,
        parallel_tool_calls: request.parallel_tool_calls.unwrap_or(true),
        reasoning: request.reasoning,
        reasoning_effort: request.reasoning_effort,
        enable_thinking: request.enable_thinking,
        thinking_budget_tokens: request.thinking_budget_tokens,
        response_format,
        template_args,
        stop,
        max_tokens,
        sampling,
        suppressed_tokens,
        prompt_cache,
        ignore_eos: request.ignore_eos,
        logprobs,
        delivery,
    })
}

/// The tokens a `logit_bias` map forbids. Only `-100` is supported: it is the
/// one bias that excludes a token outright.
fn suppressed_tokens(logit_bias: BTreeMap<String, f32>) -> Result<BTreeSet<TokenId>, ApiError> {
    logit_bias
        .into_iter()
        .map(|(key, bias)| {
            let token = key.parse().map(TokenId).map_err(|_| {
                ApiError::invalid(format!("logit_bias key {key:?} is not a token id"))
            })?;
            if bias != -100.0 {
                return Err(ApiError::invalid(format!(
                    "logit_bias only supports -100, got {bias} for token {key}"
                )));
            }
            Ok(token)
        })
        .collect()
}

pub(crate) fn finalize_request(
    mut validated: ValidatedChatRequest,
) -> Result<PreparedGenerationRequest, ApiError> {
    let (reasoning, budget) = reasoning_intent(
        validated.reasoning_effort,
        validated.reasoning,
        validated.enable_thinking,
        validated.thinking_budget_tokens,
        &mut validated.template_args,
    )?;
    let tools = Tools::new(
        validated.tools,
        validated.tool_choice,
        validated.parallel_tool_calls,
    )
    .map_err(|error| ApiError::invalid(error.to_string()))?;
    let template_arguments = std::mem::take(&mut validated.template_args)
        .into_iter()
        .collect::<Map<_, _>>();
    Ok(PreparedGenerationRequest {
        input: ChatInput {
            conversation: validated.conversation,
            tools,
            reasoning,
            output: validated.response_format,
            template_arguments,
        },
        max_output_tokens: validated.max_tokens,
        sampling: validated.sampling,
        stops: validated.stop,
        end_of_generation: if validated.ignore_eos {
            EndOfGeneration::Suppress
        } else {
            EndOfGeneration::Stop
        },
        reasoning_budget: budget,
        suppressed_tokens: validated.suppressed_tokens,
        prompt_cache: validated.prompt_cache,
        logprobs: validated.logprobs,
    })
}

fn take_leading_instruction(
    messages: &mut VecDeque<ChatMessageRequest>,
) -> Option<ChatContentRequest> {
    match messages.pop_front()? {
        ChatMessageRequest::System { content } | ChatMessageRequest::Developer { content } => {
            Some(content)
        }
        other => {
            messages.push_front(other);
            None
        }
    }
}

fn take_tool_result(
    messages: &mut VecDeque<ChatMessageRequest>,
) -> Option<(String, Option<ChatContentRequest>)> {
    match messages.pop_front()? {
        ChatMessageRequest::Tool {
            tool_call_id,
            content,
            name: _,
        } => Some((tool_call_id, content)),
        other => {
            messages.push_front(other);
            None
        }
    }
}

fn chat_context(messages: Vec<ChatMessageRequest>) -> Result<Conversation, ApiError> {
    let mut messages = VecDeque::from(messages);
    let mut instructions = Vec::new();
    while let Some(content) = take_leading_instruction(&mut messages) {
        let text = text_content(content, false)?;
        if !text.is_empty() {
            instructions.push(text);
        }
    }
    let system = (!instructions.is_empty()).then(|| instructions.join("\n"));
    let mut entries = Vec::new();
    while let Some(message) = messages.pop_front() {
        match message {
            // Mid-conversation system/developer messages cannot live in the
            // single leading system prompt, so project them into user entries
            // at their original position (matching Anthropic and Responses).
            ChatMessageRequest::System { content } | ChatMessageRequest::Developer { content } => {
                let text = text_content(content, false)?;
                if !text.is_empty() {
                    entries.push(Entry::User(vec![UserPart::Text(text)]));
                }
            }
            ChatMessageRequest::User { content } => {
                entries.push(Entry::User(user_content(content)?));
            }
            ChatMessageRequest::Tool { .. } => {
                return Err(ApiError::invalid(
                    "tool results must immediately follow the assistant tool calls they complete",
                ));
            }
            ChatMessageRequest::Assistant {
                content,
                reasoning_content,
                tool_calls,
            } => {
                let reasoning = reasoning_content.filter(|value| !value.is_empty());
                let text = content
                    .map(|content| text_content(content, true))
                    .transpose()?
                    .filter(|value| !value.is_empty());
                // An assistant turn with nothing in it (a client's record of a
                // step that failed before any output) contributes nothing.
                if text.is_none() && reasoning.is_none() && tool_calls.is_empty() {
                    continue;
                }
                let exchanges = if tool_calls.is_empty() {
                    Vec::new()
                } else {
                    let calls = canonical_tool_calls(tool_calls)?;
                    let mut results = BTreeMap::new();
                    while let Some((tool_call_id, content)) = take_tool_result(&mut messages) {
                        require_non_empty(&tool_call_id, "tool_call_id")?;
                        if results
                            .insert(tool_call_id.clone(), tool_result(content)?)
                            .is_some()
                        {
                            return Err(ApiError::invalid(format!(
                                "duplicate tool result for call: {tool_call_id}"
                            )));
                        }
                    }
                    let mut exchanges = Vec::with_capacity(calls.len());
                    for call in calls {
                        let result = results.remove(&call.id).ok_or_else(|| {
                            ApiError::invalid(format!(
                                "assistant tool call {} has no immediately following result",
                                call.id
                            ))
                        })?;
                        exchanges.push(ToolExchange { call, result });
                    }
                    if let Some(unmatched) = results.keys().next() {
                        return Err(ApiError::invalid(format!(
                            "tool result {unmatched} does not match an assistant tool call"
                        )));
                    }
                    exchanges
                };
                entries.push(Entry::Assistant(AssistantTurn {
                    reasoning,
                    text,
                    tool_calls: exchanges,
                }));
            }
        }
    }
    Conversation::new(system, entries).map_err(|error| ApiError::invalid(error.to_string()))
}

fn canonical_tool_calls(calls: Vec<ChatToolCallRequest>) -> Result<Vec<ToolCall>, ApiError> {
    let mut ids = BTreeSet::new();
    calls
        .into_iter()
        .map(|call| {
            require_non_empty(&call.id, "tool call id")?;
            require_non_empty(&call.function.name, "tool call function name")?;
            if !ids.insert(call.id.clone()) {
                return Err(ApiError::invalid(format!(
                    "duplicate assistant tool-call id: {}",
                    call.id
                )));
            }
            Ok(ToolCall {
                id: call.id,
                name: call.function.name,
                arguments: replayed_arguments(&call.function.arguments),
            })
        })
        .collect()
}

/// A replayed call's arguments as the object templates render. The model wrote
/// the text, so it need not be one: a stream publishes the partial arguments of
/// a call the output limit cut off, and refusing them would fail every later
/// request of that conversation. Other text is kept whole under one key, so the
/// model still reads what it wrote.
pub(crate) fn replayed_arguments(text: &str) -> Map<String, JsonValue> {
    if text.trim().is_empty() {
        return Map::new();
    }
    serde_json::from_str(text)
        .unwrap_or_else(|_| Map::from_iter([("INVALID_JSON".to_owned(), text.into())]))
}

fn text_content(content: ChatContentRequest, allow_refusal: bool) -> Result<String, ApiError> {
    match content {
        ChatContentRequest::Text(text) => Ok(text),
        ChatContentRequest::Parts(parts) => {
            let mut text = String::new();
            for part in parts {
                match part {
                    ChatContentPartRequest::Text { text: part } => text.push_str(&part),
                    ChatContentPartRequest::Refusal { refusal } if allow_refusal => {
                        text.push_str(&refusal);
                    }
                    ChatContentPartRequest::Refusal { .. } => {
                        return Err(ApiError::invalid(
                            "refusal parts are only valid in assistant messages",
                        ));
                    }
                    ChatContentPartRequest::ImageUrl { .. } => {
                        return Err(ApiError::invalid(
                            "images are not valid in system, developer, or assistant message content",
                        ));
                    }
                }
            }
            Ok(text)
        }
    }
}

fn user_content(content: ChatContentRequest) -> Result<Vec<UserPart>, ApiError> {
    let mut values = Vec::new();
    match content {
        ChatContentRequest::Text(text) => {
            if !text.is_empty() {
                values.push(UserPart::Text(text));
            }
        }
        ChatContentRequest::Parts(parts) => {
            for part in parts {
                match part {
                    ChatContentPartRequest::Text { text } => {
                        if !text.is_empty() {
                            values.push(UserPart::Text(text));
                        }
                    }
                    ChatContentPartRequest::ImageUrl { image_url } => {
                        values.push(UserPart::Image(decoded_image(image_url)?));
                    }
                    ChatContentPartRequest::Refusal { .. } => {
                        return Err(ApiError::invalid(
                            "refusal parts are only valid in assistant messages",
                        ));
                    }
                }
            }
        }
    }
    Ok(values)
}

fn tool_result(content: Option<ChatContentRequest>) -> Result<Vec<ToolResultPart>, ApiError> {
    let Some(content) = content else {
        return Ok(Vec::new());
    };
    let mut values = Vec::new();
    match content {
        ChatContentRequest::Text(text) => {
            if !text.is_empty() {
                values.push(ToolResultPart::Text(text));
            }
        }
        ChatContentRequest::Parts(parts) => {
            for part in parts {
                match part {
                    ChatContentPartRequest::Text { text } => {
                        if !text.is_empty() {
                            values.push(ToolResultPart::Text(text));
                        }
                    }
                    ChatContentPartRequest::ImageUrl { image_url } => {
                        values.push(ToolResultPart::Image(decoded_image(image_url)?));
                    }
                    ChatContentPartRequest::Refusal { .. } => {
                        return Err(ApiError::invalid(
                            "refusal parts are only valid in assistant messages",
                        ));
                    }
                }
            }
        }
    }
    Ok(values)
}

fn decoded_image(
    image_url: ImageUrlRequest,
) -> Result<magnitude_chat::request::ImageInput, ApiError> {
    require_non_empty(&image_url.url, "image_url.url")?;
    media::image(&image_url.url).map_err(|error| ApiError::invalid(error.to_string()))
}

fn tools(requests: Vec<ChatToolRequest>) -> Result<(Vec<ToolDefinition>, BTreeSet<String>), ApiError> {
    let mut names = BTreeSet::new();
    let tools = requests
        .into_iter()
        .map(|tool| {
            let ChatToolRequest {
                r#type: _,
                function,
            } = tool;
            require_non_empty(&function.name, "tool function name")?;
            if !names.insert(function.name.clone()) {
                return Err(ApiError::invalid(format!(
                    "duplicate tool function name: {}",
                    function.name
                )));
            }
            let parameters = match function.parameters {
                None | Some(JsonValue::Null) => Map::new(),
                Some(JsonValue::Object(parameters)) => parameters,
                Some(_) => {
                    return Err(ApiError::invalid(
                        "tool function parameters must be a JSON Schema object",
                    ));
                }
            };
            Ok(ToolDefinition {
                name: function.name,
                description: function.description,
                parameters: JsonSchema::new(parameters)
                    .map_err(|error| ApiError::invalid(error.to_string()))?,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    Ok((tools, names))
}

fn tool_choice(
    request: Option<ToolChoiceRequest>,
    tool_names: &BTreeSet<String>,
) -> Result<ToolChoice, ApiError> {
    Ok(match request {
        None | Some(ToolChoiceRequest::Mode(ToolChoiceModeRequest::Auto)) => ToolChoice::Auto,
        Some(ToolChoiceRequest::Mode(ToolChoiceModeRequest::None)) => ToolChoice::None,
        Some(ToolChoiceRequest::Mode(ToolChoiceModeRequest::Required)) => {
            if tool_names.is_empty() {
                return Err(ApiError::invalid("tool_choice required requires tools"));
            }
            ToolChoice::Required
        }
        Some(ToolChoiceRequest::Function(request)) => {
            require_non_empty(&request.function.name, "tool_choice function name")?;
            require_known_tool(&request.function.name, tool_names)?;
            ToolChoice::Named(request.function.name)
        }
        Some(ToolChoiceRequest::AllowedTools(request)) => {
            if request.allowed_tools.tools.is_empty() {
                return Err(ApiError::invalid(
                    "tool_choice allowed_tools requires at least one tool",
                ));
            }
            let mut selected = BTreeSet::new();
            let names = request
                .allowed_tools
                .tools
                .into_iter()
                .map(|tool| {
                    require_non_empty(&tool.function.name, "allowed tool name")?;
                    require_known_tool(&tool.function.name, tool_names)?;
                    if !selected.insert(tool.function.name.clone()) {
                        return Err(ApiError::invalid(format!(
                            "duplicate allowed tool name: {}",
                            tool.function.name
                        )));
                    }
                    Ok(tool.function.name)
                })
                .collect::<Result<Vec<_>, _>>()?;
            ToolChoice::Allowed {
                names,
                required: matches!(
                    request.allowed_tools.mode,
                    AllowedToolsModeRequest::Required
                ),
            }
        }
    })
}

/// Raw template controls that select reasoning. A normalized effort and these
/// controls are mutually exclusive.
const RAW_REASONING_CONTROLS: &[&str] = &[
    "enable_thinking",
    "thinking",
    "thinking_mode",
    "reasoning_effort",
    "thinking_budget",
];

fn reasoning_intent(
    reasoning_effort: Option<ReasoningEffortRequest>,
    reasoning: Option<ChatReasoningRequest>,
    enable_thinking: Option<bool>,
    thinking_budget_tokens: Option<u32>,
    template_args: &mut BTreeMap<String, JsonValue>,
) -> Result<(ReasoningIntent, Option<NonZeroU32>), ApiError> {
    if reasoning_effort.is_some() && reasoning.is_some() {
        return Err(ApiError::invalid(
            "reasoning_effort and reasoning cannot both be set",
        ));
    }
    if enable_thinking.is_some() && (reasoning.is_some() || reasoning_effort.is_some()) {
        return Err(ApiError::invalid(
            "enable_thinking cannot be combined with reasoning or reasoning_effort",
        ));
    }
    if let Some(et) = enable_thinking {
        let other_raw_reasoning = template_args
            .keys()
            .any(|key| key != "enable_thinking" && RAW_REASONING_CONTROLS.contains(&key.as_str()));
        if other_raw_reasoning {
            return Err(ApiError::invalid(
                "enable_thinking conflicts with reasoning controls in chat_template_kwargs",
            ));
        }
        if let Some(raw_value) = template_args.get("enable_thinking") {
            if raw_value == &JsonValue::Bool(et) {
                // Both controls agree on the exact boolean value; let
                // `ReasoningIntent` be the single owner of `enable_thinking`.
                template_args.remove("enable_thinking");
            } else {
                return Err(ApiError::invalid(
                    "enable_thinking conflicts with reasoning controls in chat_template_kwargs",
                ));
            }
        }
    }
    let raw_reasoning_controls = template_args
        .keys()
        .any(|key| RAW_REASONING_CONTROLS.contains(&key.as_str()));
    if raw_reasoning_controls {
        if reasoning_effort.is_some() {
            return Err(ApiError::invalid(
                "reasoning_effort conflicts with reasoning controls in chat_template_kwargs",
            ));
        }
        if reasoning.is_some() {
            return Err(ApiError::invalid(
                "reasoning conflicts with reasoning controls in chat_template_kwargs",
            ));
        }
    }
    let (reasoning_obj_effort, reasoning_obj_enabled, reasoning_obj_max_tokens) = match reasoning {
        Some(ChatReasoningRequest {
            effort,
            enabled,
            max_tokens,
        }) => (effort, enabled, max_tokens),
        None => (None, None, None),
    };
    if thinking_budget_tokens.is_some() && reasoning_obj_max_tokens.is_some() {
        return Err(ApiError::invalid(
            "thinking_budget_tokens and reasoning.max_tokens cannot both be set",
        ));
    }
    let budget = match (thinking_budget_tokens, reasoning_obj_max_tokens) {
        (Some(value), None) => Some(
            NonZeroU32::new(value)
                .ok_or_else(|| ApiError::invalid("thinking_budget_tokens must be positive"))?,
        ),
        (None, Some(value)) => Some(
            NonZeroU32::new(value)
                .ok_or_else(|| ApiError::invalid("reasoning.max_tokens must be positive"))?,
        ),
        (None, None) => None,
        (Some(_), Some(_)) => unreachable!("checked above"),
    };
    let effort = reasoning_effort
        .or(reasoning_obj_effort)
        .map(|value| value.normalize())
        .transpose()?;
    let enabled = enable_thinking.or(reasoning_obj_enabled);
    match (enabled, effort) {
        (Some(false), Some(e)) if e != "none" => {
            return Err(ApiError::invalid(
                "reasoning.enabled false conflicts with reasoning.effort",
            ));
        }
        (Some(true), Some("none")) => {
            return Err(ApiError::invalid(
                "reasoning.enabled true conflicts with reasoning.effort none",
            ));
        }
        _ => {}
    }
    let explicitly_disabled_by_api = enabled == Some(false) || effort == Some("none");
    if budget.is_some() && explicitly_disabled_by_api {
        return Err(ApiError::invalid(
            "reasoning budget cannot be used when reasoning is disabled",
        ));
    }
    let intent = match (effort, enabled) {
        (Some(effort), _) => ReasoningIntent::Effort {
            effort: effort.into(),
        },
        (None, Some(false)) => ReasoningIntent::Disabled,
        (None, Some(true)) => ReasoningIntent::Enabled,
        (None, None) => {
            let raw_disabled = matches!(
                template_args
                    .get("enable_thinking")
                    .or_else(|| template_args.get("thinking")),
                Some(JsonValue::Bool(false))
            ) || matches!(
                template_args
                    .get("thinking_mode")
                    .and_then(JsonValue::as_str),
                Some("chat" | "disabled")
            ) || template_args
                .get("reasoning_effort")
                .and_then(JsonValue::as_str)
                .and_then(normalize_effort)
                == Some("none");
            if budget.is_some() && raw_disabled {
                return Err(ApiError::invalid(
                    "thinking_budget_tokens cannot be used when raw template controls disable reasoning",
                ));
            }
            ReasoningIntent::ModelDefault
        }
    };
    Ok((intent, budget))
}

fn response_format(request: Option<ResponseFormatRequest>) -> Result<OutputFormat, ApiError> {
    match request.unwrap_or(ResponseFormatRequest::Text) {
        ResponseFormatRequest::Text => Ok(OutputFormat::Text),
        ResponseFormatRequest::JsonObject => Ok(OutputFormat::JsonObject),
        ResponseFormatRequest::Grammar { grammar } => {
            require_non_empty(&grammar, "response_format grammar")?;
            Ok(OutputFormat::Grammar(grammar))
        }
        ResponseFormatRequest::JsonSchema { json_schema } => {
            require_non_empty(&json_schema.name, "response_format json_schema name")?;
            let JsonValue::Object(schema) = json_schema.schema else {
                return Err(ApiError::invalid(
                    "response_format JSON Schema must be a JSON object",
                ));
            };
            // Output is constrained best effort whether or not it is strict.
            Ok(OutputFormat::JsonSchema {
                name: json_schema.name,
                schema: JsonSchema::new(schema)
                    .map_err(|error| ApiError::invalid(error.to_string()))?,
            })
        }
    }
}

fn stops(request: Option<StopRequest>) -> Result<Vec<String>, ApiError> {
    let values = match request {
        None => Vec::new(),
        Some(StopRequest::One(stop)) => vec![stop],
        Some(StopRequest::Many(stops)) => stops,
    };
    let mut seen = BTreeSet::new();
    values
        .into_iter()
        .map(|stop| {
            require_non_empty(&stop, "stop sequence")?;
            if !seen.insert(stop.clone()) {
                return Err(ApiError::invalid(format!(
                    "duplicate stop sequence: {stop}"
                )));
            }
            Ok(stop)
        })
        .collect()
}

fn require_known_tool(name: &str, tool_names: &BTreeSet<String>) -> Result<(), ApiError> {
    if tool_names.contains(name) {
        Ok(())
    } else {
        Err(ApiError::invalid(format!(
            "tool_choice references undefined tool: {name}"
        )))
    }
}

/// The longest `cache_salt` accepted.
const MAX_CACHE_SALT_CHARS: usize = 1024;

/// A request's validated `cache_salt`, the partition its prompt cache is
/// shared within: when given, a non-empty string of at most
/// [`MAX_CACHE_SALT_CHARS`] characters. Every protocol validates it here.
pub(crate) fn cache_salt(salt: Option<String>) -> Result<Option<String>, ApiError> {
    if let Some(salt) = &salt {
        require_non_empty(salt, "cache_salt")?;
        if salt.chars().count() > MAX_CACHE_SALT_CHARS {
            return Err(ApiError::invalid(format!(
                "cache_salt must be at most {MAX_CACHE_SALT_CHARS} characters"
            )));
        }
    }
    Ok(salt)
}

pub(crate) fn require_non_empty(value: &str, field: &str) -> Result<(), ApiError> {
    if value.is_empty() {
        Err(ApiError::invalid(format!("{field} must not be empty")))
    } else {
        Ok(())
    }
}

#[utoipa::path(post, path = "/v1/chat/completions", operation_id = "createChatCompletion", tag = "chat",
    request_body = ChatCompletionRequest,
    params(
        ("Magnitude-Include-Progress" = Option<bool>, Header, nullable = false, description = "Include Magnitude loading and inference progress events")
    ),
    responses(
        (status = 200, description = "OpenAI-compatible completion or event stream", content(
            (ChatCompletionResponse = "application/json"),
            (String = "text/event-stream")
        )),
        (status = 400, description = "Invalid request", body = ErrorResponse),
        (status = 404, description = "Requested model is unavailable", body = ErrorResponse),
        (status = 409, description = "Runtime model cannot be admitted", body = ErrorResponse),
        (status = 422, description = "Runtime target failed validation", body = ErrorResponse),
        (status = 500, description = "Runtime load or inference failed", body = ErrorResponse),
        (status = 503, description = "Memory or request capacity is temporarily unavailable", body = ErrorResponse)
    )
)]
#[tracing::instrument(
    name = "serving.chat_completions",
    skip_all,
    fields(completion.id = tracing::field::Empty, model.id = tracing::field::Empty),
    err(Debug)
)]
pub async fn chat_completions(
    State(state): State<Serving>,
    headers: HeaderMap,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = payload.map_err(ApiError::from_json_rejection)?;
    let adapted = adapt_request(request)?;
    let id = state.next_id("chatcmpl-icn-");
    let created = unix_timestamp();
    let span = tracing::Span::current();
    span.record("completion.id", id.as_str());
    if let Some(model) = adapted.model.as_deref() {
        span.record("model.id", model);
    }
    match adapted.delivery.with_progress(include_progress(&headers)) {
        ChatDelivery::Stream(plan) if plan.include_progress => {
            if state.is_shutting_down() {
                return Err(ApiError::shutting_down());
            }
            // The stream commits before the model is bound so loading progress
            // reaches the client; every later failure is an in-stream error.
            let (sender, receiver) = mpsc::channel::<Result<Event, Infallible>>(16);
            let progress_sender = sender.clone();
            let progress_id = id.clone();
            let progress_model = adapted.model.clone().unwrap_or_default();
            let progress: LoadProgress = std::sync::Arc::new(move |load| {
                let chunk = ChatCompletionChunk {
                    progress: Some(ChatCompletionProgress::model_loading(load)),
                    ..chunk(&progress_id, created, &progress_model)
                };
                if let Ok(data) = serde_json::to_string(&chunk) {
                    let _ = progress_sender.try_send(Ok(Event::default().data(data)));
                }
            });
            let stream_id = id.clone();
            let sse_shutdown = state.shutdown();
            let mut task_shutdown = state.shutdown();
            tokio::spawn(async move {
                let bound = tokio::select! {
                    biased;
                    () = shutdown_triggered(&mut task_shutdown) => return,
                    result = state.models.invoke(adapted.model.as_deref(), Some(progress)) => result,
                    () = sender.closed() => return,
                };
                match bound {
                    Ok(bound) => {
                        let frame = Frame {
                            id: stream_id,
                            created,
                            model: bound.model,
                        };
                        let stream = bound
                            .invocation
                            .generate(adapted.request.into_generation_request(bound.sampling_defaults));
                        stream_chat(stream, Vec::new(), frame, sender, plan, task_shutdown).await;
                    }
                    Err(error) => emit_error(&sender, ApiError::from(error).body).await,
                }
            });
            let response = Sse::new(until_shutdown(ReceiverStream::new(receiver), sse_shutdown))
                .keep_alive(KeepAlive::default())
                .into_response();
            Ok(with_request_id(response, &id))
        }
        delivery => {
            let bound = or_shutdown(
                state.shutdown(),
                state.models.invoke(adapted.model.as_deref(), None),
            )
            .await?
            .map_err(|error| ApiError::from(error).with_param("model"))?;
            span.record("model.id", bound.model.as_str());
            let logprobs = adapted.request.logprobs.is_some();
            let mut stream = bound
                .invocation
                .generate(adapted.request.into_generation_request(bound.sampling_defaults));
            match delivery {
                ChatDelivery::Complete => {
                    let (output, completion) = or_shutdown(state.shutdown(), collect(stream))
                        .await?
                        .map_err(|error| ApiError::from(error).with_param("messages"))?;
                    let response = Json(chat_completion_response(
                        id.clone(),
                        created,
                        bound.model,
                        output,
                        &completion,
                        logprobs,
                    ))
                    .into_response();
                    Ok(with_request_id(response, &id))
                }
                ChatDelivery::Stream(plan) => {
                    // An ordinary stream commits only once the engine admitted the request,
                    // so preparation and admission failures keep their HTTP status.
                    let (_, before) = or_shutdown(state.shutdown(), admitted(&mut stream))
                        .await?
                        .map_err(|error| ApiError::from(error).with_param("messages"))?;
                    let (sender, receiver) = mpsc::channel::<Result<Event, Infallible>>(16);
                    let frame = Frame {
                        id: id.clone(),
                        created,
                        model: bound.model,
                    };
                    let sse_shutdown = state.shutdown();
                    let task_shutdown = state.shutdown();
                    tokio::spawn(stream_chat(
                        stream,
                        before,
                        frame,
                        sender,
                        plan,
                        task_shutdown,
                    ));
                    let response =
                        Sse::new(until_shutdown(ReceiverStream::new(receiver), sse_shutdown))
                            .keep_alive(KeepAlive::default())
                            .into_response();
                    Ok(with_request_id(response, &id))
                }
            }
        }
    }
}

struct Frame {
    id: String,
    created: u64,
    model: String,
}

/// Frame one generation as Chat Completions chunks. A disconnected client
/// or server shutdown drops the stream, which cancels the request.
async fn stream_chat(
    mut stream: GenerationStream,
    before: Vec<GenerationEvent>,
    frame: Frame,
    sender: SseSender,
    plan: StreamPlan,
    mut shutdown: Option<tokio::sync::watch::Receiver<bool>>,
) {
    let Frame { id, created, model } = frame;
    let mut pending = before.into_iter();
    let mut last_sent = tokio::time::Instant::now();
    loop {
        let event = match pending.next() {
            Some(event) => Some(event),
            None => tokio::select! {
                biased;
                () = shutdown_triggered(&mut shutdown) => return,
                () = tokio::time::sleep_until(last_sent + STREAM_KEEPALIVE_INTERVAL) => {
                    if !emit_chunk(&sender, chunk(&id, created, &model)).await {
                        return;
                    }
                    last_sent = tokio::time::Instant::now();
                    continue;
                }
                event = stream.next() => event,
                () = sender.closed() => return,
            },
        };
        let chunk = match event {
            Some(GenerationEvent::Progress(progress)) => {
                if !plan.include_progress {
                    continue;
                }
                ChatCompletionChunk {
                    progress: Some(progress_value(progress)),
                    ..chunk(&id, created, &model)
                }
            }
            Some(GenerationEvent::Admitted { .. }) => continue,
            Some(GenerationEvent::Output { event, snapshot }) => {
                let keep_timings = plan.timings_per_token || event == OutputEvent::Started;
                let timings = keep_timings
                    .then_some(snapshot)
                    .flatten()
                    .map(|snapshot| timing_values(&snapshot));
                match event {
                    OutputEvent::Logprobs(token) => ChatCompletionChunk {
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta::default(),
                            logprobs: Some(choice_logprobs(vec![token])),
                            finish_reason: None,
                        }],
                        timings,
                        ..chunk(&id, created, &model)
                    },
                    event => match output_delta(event) {
                        Ok(Some(delta)) => choice_chunk(&id, created, &model, delta, None, timings),
                        Ok(None) => continue,
                        Err(error) => {
                            emit_error(&sender, ApiError::from(error).body).await;
                            return;
                        }
                    },
                }
            }
            Some(GenerationEvent::Completed(completion)) => {
                let reason = chat_finish_reason(&completion.termination);
                tracing::info!(
                    completion.id = %id,
                    model.id = %model,
                    finish.reason = reason,
                    input.tokens = completion.usage.input_tokens,
                    output.tokens = completion.usage.output_tokens,
                    prompt.ms = completion.timings.prompt_ms,
                    decode.ms = completion.timings.decode_ms,
                    "chat completion finished"
                );
                let timings = timing_values(&completion.snapshot());
                let terminal_timings = (!plan.include_usage).then(|| timings.clone());
                if !emit_chunk(
                    &sender,
                    choice_chunk(
                        &id,
                        created,
                        &model,
                        ChunkDelta::default(),
                        Some(reason.into()),
                        terminal_timings,
                    ),
                )
                .await
                {
                    return;
                }
                if plan.include_usage
                    && !emit_chunk(
                        &sender,
                        ChatCompletionChunk {
                            usage: Some(usage_values(&completion)),
                            timings: Some(timings),
                            ..chunk(&id, created, &model)
                        },
                    )
                    .await
                {
                    return;
                }
                let _ = sender.send(Ok(Event::default().data("[DONE]"))).await;
                return;
            }
            Some(GenerationEvent::Failed(error)) => {
                tracing::error!(error = %error, "chat completion failed");
                emit_error(&sender, ApiError::from(error).body).await;
                return;
            }
            None => {
                emit_error(&sender, ApiError::from(ended_without_outcome()).body).await;
                return;
            }
        };
        if !emit_chunk(&sender, chunk).await {
            return;
        }
        last_sent = tokio::time::Instant::now();
    }
}

/// Count a Chat Completions request's input tokens with the same rendering
/// and tokenization as generation. Host-only: the model is never bound.
pub async fn count_chat_tokens(
    State(state): State<Serving>,
    payload: Result<Json<ChatCompletionRequest>, JsonRejection>,
) -> Result<Json<CountResponse>, ApiError> {
    let Json(request) = payload.map_err(ApiError::from_json_rejection)?;
    let adapted = adapt_request(request)?;
    let host = state
        .models
        .host(ModelLookup::Inference(adapted.model.as_deref()))
        .await
        .map_err(ApiError::from)?;
    let input = adapted.request.input;
    let prompt_tokens = magnitude_service_utils::blocking::run(move || host.count(&input))
        .await
        .map_err(ApiError::from)?;
    Ok(Json(CountResponse { prompt_tokens }))
}

#[utoipa::path(post, path = "/api/v1/chat/templates/apply", operation_id = "applyChatTemplate", tag = "chat",
    request_body = ApplyTemplateRequest,
    responses(
        (status = 200, description = "Prepared native chat prompt and constraints", body = ApplyTemplateResponse),
        (status = 400, description = "Invalid request", body = ErrorResponse),
        (status = 404, description = "Model is not installed", body = ErrorResponse),
        (status = 409, description = "Installed model cannot be resolved for serving", body = ErrorResponse),
        (status = 422, description = "Installed model failed integrity validation", body = ErrorResponse),
        (status = 500, description = "Template preparation failed", body = ErrorResponse)
    )
)]
#[tracing::instrument(
    name = "serving.apply_template",
    skip_all,
    fields(model.id = tracing::field::Empty),
    err(Debug)
)]
pub async fn apply_template(
    State(state): State<Serving>,
    payload: Result<Json<ApplyTemplateRequest>, JsonRejection>,
) -> Result<Json<ApplyTemplateResponse>, ApiError> {
    let Json(request) = payload.map_err(ApiError::from_json_rejection)?;
    let model = request
        .model
        .clone()
        .filter(|model| !model.is_empty())
        .ok_or_else(|| ApiError::invalid("model is required"))?;
    tracing::Span::current().record("model.id", model.as_str());
    let input = validate_apply_template_request(request)?;
    let host = state
        .models
        .host(ModelLookup::Exact(&model))
        .await
        .map_err(ApiError::from)?;
    let applied = magnitude_service_utils::blocking::run(move || host.apply_template(&input))
        .await
        .map_err(ApiError::from)?;
    Ok(Json(apply_template_response(applied)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    use axum::http::header::{CONTENT_TYPE, HeaderName, HeaderValue};
    use axum::http::StatusCode;
    use futures_util::future::BoxFuture;
    use http_body_util::BodyExt;
    use magnitude_chat::GenerationRequest;
    use magnitude_chat::output::{GenerationTimings, TokenUsage};

    use crate::source::{BoundInvocation, HostChat, ModelInvocation, ModelLookup, ServedModels};

    struct NonStreamingInvocation;

    impl ModelInvocation for NonStreamingInvocation {
        fn generate(self: Box<Self>, _request: GenerationRequest) -> GenerationStream {
            let (tx, rx) = mpsc::channel(4);
            tokio::spawn(async move {
                let _ = tx.send(GenerationEvent::Admitted { prompt_tokens: 3 }).await;
                let _ = tx
                    .send(GenerationEvent::Output {
                        event: OutputEvent::Started,
                        snapshot: None,
                    })
                    .await;
                let _ = tx
                    .send(GenerationEvent::Output {
                        event: OutputEvent::TextDelta("hello".into()),
                        snapshot: None,
                    })
                    .await;
                let _ = tx
                    .send(GenerationEvent::Completed(Completion {
                        usage: TokenUsage {
                            input_tokens: 3,
                            cached_input_tokens: 0,
                            output_tokens: 1,
                            reasoning_output_tokens: 0,
                        },
                        termination: Termination::Natural,
                        timings: GenerationTimings {
                            prompt_ms: 1.0,
                            decode_ms: 1.0,
                            time_to_first_token_ms: 1.0,
                            sampler_ms: 0.0,
                            parser_ms: 0.0,
                            draft_tokens: 0,
                            accepted_draft_tokens: 0,
                        },
                    }))
                    .await;
            });
            GenerationStream::new(rx)
        }
    }

    struct AssertNoProgressSource;

    impl ServedModels for AssertNoProgressSource {
        fn invoke(
            &self,
            model: Option<&str>,
            progress: Option<LoadProgress>,
        ) -> BoxFuture<'_, Result<BoundInvocation, ServingError>> {
            assert!(
                progress.is_none(),
                "non-streaming chat completion must not attach a load-progress callback"
            );
            let model = model.unwrap_or("test-model").to_owned();
            Box::pin(async move {
                Ok(BoundInvocation {
                    model,
                    invocation: Box::new(NonStreamingInvocation) as Box<dyn ModelInvocation>,
                    sampling_defaults: crate::SamplingDefaults::default(),
                })
            })
        }

        fn host(
            &self,
            _lookup: ModelLookup<'_>,
        ) -> BoxFuture<'_, Result<Arc<dyn HostChat>, ServingError>> {
            Box::pin(async { Err(ServingError::Internal("unused".into())) })
        }
    }

    #[tokio::test]
    async fn non_streaming_chat_with_progress_header_returns_json() {
        let state = Serving::new(Arc::new(AssertNoProgressSource));
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_static("magnitude-include-progress"),
            HeaderValue::from_static("true"),
        );
        let request: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": false,
        }))
        .expect("request must decode");

        let response = chat_completions(State(state), headers, Ok(Json(request)))
            .await
            .expect("non-streaming request must succeed");

        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|value| value.to_str().ok()),
            Some("application/json")
        );
        let body = response
            .into_body()
            .collect()
            .await
            .expect("body must collect")
            .to_bytes();
        let json: JsonValue = serde_json::from_slice(&body).expect("body must be JSON");
        assert_eq!(json["choices"][0]["message"]["content"], "hello");
    }
}
