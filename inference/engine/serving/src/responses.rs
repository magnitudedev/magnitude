//! OpenAI Responses over HTTP (JSON and SSE) and WebSocket. The WebSocket
//! keeps per-connection logical history: `generate: false` warms a request
//! without generating, and `previous_response_id` continues from the most
//! recent concluded response's input and output with new input.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::convert::Infallible;
use std::future::{Future, ready};
use std::num::NonZeroU32;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use axum::Json;
use axum::body::Bytes;
use axum::extract::{Extension, State};
use axum::extract::rejection::JsonRejection;
use axum::extract::ws::{CloseFrame, Message, WebSocket, WebSocketUpgrade, close_code};
use axum::http::HeaderMap;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64_STANDARD;
use futures_util::{SinkExt, Stream, StreamExt};
use futures_util::stream::SplitSink;
use magnitude_chat::output::{
    Completion, Output, OutputEvent, Progress, Termination, TextLogprobs, TokenLogprobs,
};
use magnitude_chat::request::{
    AssistantTurn, Conversation, Entry, OutputFormat, PromptCache, ToolCall, ToolDefinition,
    ToolExchange, ToolResultPart, Tools, UserPart,
};
use magnitude_chat::schema::JsonSchema;
use magnitude_chat::{ChatInput, EndOfGeneration, ReasoningIntent, ToolChoice};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::{mpsc, oneshot};
use utoipa::openapi::Ref;
use utoipa::openapi::schema::AnyOfBuilder;
use utoipa::{PartialSchema, ToSchema};

use crate::chat::{
    ChatCompletionProgress, ReasoningEffortRequest, TokenLogprobResponse, admitted, collect,
    ended_without_outcome, logprob_entries,
    progress_value,
};
use crate::error::{ApiError, ApiErrorBody, ErrorResponse, ServingError};
use crate::sampling::{PreparedGenerationRequest, SamplingRequest, validate_sampling};
use crate::source::{GenerationEvent, GenerationStream, LoadProgress, ModelLoadProgress};
use crate::{
    STREAM_KEEPALIVE_INTERVAL, Serving, include_progress, is_shutdown, media, or_shutdown,
    shutdown_triggered, unix_timestamp, until_shutdown, wire, with_request_id,
};

pub use schema::{
    FunctionCallOutput, FunctionCallOutputPart, IncompleteDetails, ResponseCompactionInput,
    ResponseCompactionInputType, ResponseCompactionTrigger, ResponseCompactionTriggerType,
    ResponseConfigurationUpdate, ResponseConfigurationUpdateType, ResponseContentPart,
    ResponseCreateRequest, ResponseError, ResponseFunctionCall, ResponseFunctionCallOutput,
    ResponseFunctionCallOutputType, ResponseFunctionCallType, ResponseFunctionChoice,
    ResponseFunctionTool, ResponseFunctionType, ResponseInput, ResponseInputMessage,
    ResponseInputTokenDetails, ResponseMessageContent, ResponseMessageType, ResponseObject,
    ResponseOutputContent, ResponseOutputItem, ResponseOutputTokenDetails, ResponseReasoning,
    ResponseReasoningInput, ResponseReasoningInputContent, ResponseReasoningInputType,
    ResponseReasoningResult, ResponseRole, ResponseStreamEvent, ResponseSummaryPart, ResponseText,
    ResponseTextFormat, ResponseTextFormatResult, ResponseTextResult, ResponseToolChoice,
    ResponseToolChoiceMode, ResponseUsage,
};

const LOCAL_COMPACTION_PREFIX: &str = "mag_cmp_v1:";

const INCLUDE_LOGPROBS: &str = "message.output_text.logprobs";

const COMPACTION_SUMMARIZATION_PROMPT: &str = "\
You are performing a context checkpoint compaction so the assistant can continue this session cleanly in a fresh context window. \
Write a concise, information-dense handoff summary of the conversation so far. Preserve:\n\
- The user's overarching goal, instructions, and preferences.\n\
- Exact file paths, symbols, constants, identifiers, values, and code facts already discovered.\n\
- Work completed, tool results, and key decisions made.\n\
- Any remaining tasks or open questions.\n\
Output only the handoff summary, without meta-commentary or tool calls.";

fn encode_compaction_summary(summary: &str) -> String {
    format!(
        "{LOCAL_COMPACTION_PREFIX}{}",
        BASE64_STANDARD.encode(summary.as_bytes())
    )
}

fn decode_compaction_summary(encrypted_content: &str) -> Option<String> {
    let payload = encrypted_content.strip_prefix(LOCAL_COMPACTION_PREFIX)?;
    let bytes = BASE64_STANDARD.decode(payload).ok()?;
    String::from_utf8(bytes).ok()
}

/// The Responses wire types, in a module of their own for the lint their
/// derived schemas need.
mod schema {
    #![allow(
        clippy::large_stack_frames,
        reason = "utoipa's derived `ToSchema::schema` builds a whole type's schema in one generated frame, which this module cannot split; it runs only as the OpenAPI document is built"
    )]

    use super::*;

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ResponseCreateRequest {
        #[serde(default)]
        #[schema(nullable = false)]
        pub model: Option<String>,
        pub input: ResponseInput,
        pub instructions: Option<String>,
        pub max_output_tokens: Option<u32>,
        pub temperature: Option<f32>,
        pub top_p: Option<f32>,
        pub seed: Option<i64>,
        pub tools: Option<Vec<ResponseTool>>,
        #[schema(value_type = Object, nullable = false)]
        pub tool_choice: Option<ResponseToolChoice>,
        pub parallel_tool_calls: Option<bool>,
        pub reasoning: Option<ResponseReasoning>,
        pub text: Option<ResponseText>,
        #[serde(default, deserialize_with = "wire::null_as_default")]
        pub stream: bool,
        pub store: Option<bool>,
        pub metadata: Option<Map<String, Value>>,
        pub include: Option<Vec<String>>,
        pub top_logprobs: Option<u8>,
        pub client_metadata: Option<Map<String, Value>>,
        pub previous_response_id: Option<String>,
        pub prompt_cache_key: Option<String>,
        pub truncation: Option<String>,
        /// Confines prefix-cache sharing to requests with the same salt, as
        /// vLLM's and SGLang's `cache_salt`. At most 1024 characters
        /// (Unicode scalar values).
        #[schema(nullable = false, min_length = 1)]
        pub cache_salt: Option<String>,
    }

    #[derive(Debug, Clone, Serialize, Deserialize, ToSchema)]
    pub struct ResponseStreamEvent {
        pub r#type: String,
        pub sequence_number: u64,
        #[serde(flatten)]
        pub data: BTreeMap<String, Value>,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct ResponseObject {
        pub id: String,
        pub object: &'static str,
        pub created_at: u64,
        pub status: String,
        pub error: Option<ResponseError>,
        pub incomplete_details: Option<IncompleteDetails>,
        pub instructions: Option<String>,
        pub max_output_tokens: Option<u32>,
        pub model: String,
        pub output: Vec<ResponseOutputItem>,
        pub parallel_tool_calls: bool,
        pub previous_response_id: Option<String>,
        pub reasoning: ResponseReasoningResult,
        pub store: bool,
        pub temperature: Option<f32>,
        pub text: ResponseTextResult,
        pub tool_choice: Value,
        pub tools: Vec<Value>,
        pub top_p: Option<f32>,
        pub truncation: String,
        pub usage: ResponseUsage,
        pub metadata: Map<String, Value>,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct ResponseError {
        pub message: String,
        pub r#type: String,
        pub code: String,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct IncompleteDetails {
        pub reason: &'static str,
    }

    #[derive(Debug, Serialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum ResponseOutputItem {
        Reasoning {
            id: String,
            status: &'static str,
            summary: Vec<ResponseSummaryPart>,
        },
        Message {
            id: String,
            status: &'static str,
            role: &'static str,
            content: Vec<ResponseOutputContent>,
        },
        FunctionCall {
            id: String,
            status: &'static str,
            call_id: String,
            name: String,
            arguments: String,
        },
        Compaction {
            id: String,
            encrypted_content: String,
        },
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct ResponseSummaryPart {
        pub r#type: &'static str,
        pub text: String,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct ResponseOutputContent {
        pub r#type: &'static str,
        pub text: String,
        pub annotations: Vec<Value>,
        #[serde(skip_serializing_if = "Option::is_none")]
        #[schema(nullable = false)]
        pub logprobs: Option<Vec<TokenLogprobResponse>>,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct ResponseReasoningResult {
        pub effort: Option<String>,
        pub summary: Option<String>,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    pub struct ResponseTextResult {
        pub format: ResponseTextFormatResult,
    }

    #[derive(Debug, Clone, Serialize, ToSchema)]
    pub struct ResponseTextFormatResult {
        pub r#type: &'static str,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub name: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub schema: Option<Map<String, Value>>,
        #[serde(skip_serializing_if = "Option::is_none")]
        pub strict: Option<bool>,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct ResponseUsage {
        pub input_tokens: u64,
        pub input_tokens_details: ResponseInputTokenDetails,
        pub output_tokens: u64,
        pub output_tokens_details: ResponseOutputTokenDetails,
        pub total_tokens: u64,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct ResponseInputTokenDetails {
        pub cached_tokens: u64,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct ResponseOutputTokenDetails {
        pub reasoning_tokens: u64,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(untagged)]
    pub enum ResponseInput {
        Text(String),
        Items(Vec<ResponseInputItem>),
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ResponseInputMessage {
        #[serde(default)]
        pub r#type: Option<ResponseMessageType>,
        #[serde(default)]
        pub id: Option<String>,
        #[serde(default)]
        pub status: Option<String>,
        #[serde(default)]
        pub phase: Option<String>,
        pub role: ResponseRole,
        pub content: ResponseMessageContent,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ResponseReasoningInput {
        pub r#type: ResponseReasoningInputType,
        #[serde(default)]
        pub id: Option<String>,
        #[serde(default)]
        pub status: Option<String>,
        #[serde(default, deserialize_with = "wire::null_as_default")]
        pub content: Vec<ResponseReasoningInputContent>,
        #[serde(default, deserialize_with = "wire::null_as_default")]
        pub summary: Vec<ResponseReasoningInputContent>,
        #[serde(default)]
        pub encrypted_content: Option<String>,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum ResponseReasoningInputContent {
        ReasoningText { text: String },
        SummaryText { text: String },
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ResponseFunctionCall {
        pub r#type: ResponseFunctionCallType,
        #[serde(default)]
        pub id: Option<String>,
        #[serde(default)]
        pub status: Option<String>,
        pub call_id: String,
        pub name: String,
        pub arguments: String,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ResponseFunctionCallOutput {
        pub r#type: ResponseFunctionCallOutputType,
        #[serde(default)]
        pub id: Option<String>,
        #[serde(default)]
        pub status: Option<String>,
        pub call_id: String,
        pub output: FunctionCallOutput,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum ResponseMessageType {
        Message,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum ResponseReasoningInputType {
        Reasoning,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum ResponseFunctionCallType {
        FunctionCall,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum ResponseFunctionCallOutputType {
        FunctionCallOutput,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum ResponseCompactionInputType {
        #[serde(alias = "compaction_summary")]
        Compaction,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ResponseCompactionInput {
        pub r#type: ResponseCompactionInputType,
        #[serde(default)]
        pub id: Option<String>,
        pub encrypted_content: String,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum ResponseCompactionTriggerType {
        CompactionTrigger,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ResponseCompactionTrigger {
        pub r#type: ResponseCompactionTriggerType,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum ResponseConfigurationUpdateType {
        ConfigurationUpdate,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ResponseConfigurationUpdate {
        pub r#type: ResponseConfigurationUpdateType,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(untagged)]
    pub enum FunctionCallOutput {
        Text(String),
        Parts(Vec<FunctionCallOutputPart>),
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum FunctionCallOutputPart {
        InputText { text: String },
        InputImage { image_url: String },
    }

    #[derive(Debug, Clone, Copy, Deserialize, ToSchema)]
    #[serde(rename_all = "lowercase")]
    pub enum ResponseRole {
        User,
        Assistant,
        System,
        Developer,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(untagged)]
    pub enum ResponseMessageContent {
        Text(String),
        Parts(Vec<ResponseContentPart>),
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum ResponseContentPart {
        InputText {
            text: String,
        },
        OutputText {
            text: String,
            #[serde(default, deserialize_with = "wire::null_as_default")]
            annotations: Vec<Value>,
        },
        InputImage {
            image_url: String,
        },
    }

    #[derive(Debug, Serialize, Deserialize, ToSchema)]
    pub struct ResponseFunctionTool {
        pub r#type: ResponseFunctionType,
        pub name: String,
        pub description: Option<String>,
        #[serde(default)]
        pub parameters: Option<Value>,
        pub strict: Option<bool>,
    }

    #[derive(Debug, Clone, Copy, Serialize, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum ResponseFunctionType {
        Function,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(untagged)]
    pub enum ResponseToolChoice {
        Mode(ResponseToolChoiceMode),
        Function(ResponseFunctionChoice),
    }

    #[derive(Debug, Clone, Copy, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum ResponseToolChoiceMode {
        None,
        Auto,
        Required,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum ResponseFunctionChoice {
        Function { name: String },
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ResponseReasoning {
        pub effort: Option<ReasoningEffortRequest>,
        pub summary: Option<String>,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct ResponseText {
        #[serde(default, deserialize_with = "wire::null_as_default")]
        pub format: ResponseTextFormat,
    }

    #[derive(Debug, Default, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum ResponseTextFormat {
        #[default]
        Text,
        JsonObject,
        JsonSchema {
            name: String,
            schema: Map<String, Value>,
            #[serde(default, deserialize_with = "wire::null_as_default")]
            strict: bool,
        },
    }
}

// One constructor per output item kind, shared by the non-streaming response
// and the streaming projection. Both paths must emit identical item shapes:
// clients replay emitted items verbatim as later input, and the replay
// closure test exercises these exact constructors.
pub(crate) fn reasoning_item(
    id: String,
    status: &'static str,
    text: Option<String>,
) -> ResponseOutputItem {
    ResponseOutputItem::Reasoning {
        id,
        status,
        summary: text
            .map(|text| {
                vec![ResponseSummaryPart {
                    r#type: "summary_text",
                    text,
                }]
            })
            .unwrap_or_default(),
    }
}

pub(crate) fn message_item(
    id: String,
    status: &'static str,
    text: Option<String>,
    logprobs: Option<Vec<TokenLogprobs>>,
) -> ResponseOutputItem {
    ResponseOutputItem::Message {
        id,
        status,
        role: "assistant",
        content: text
            .map(|text| vec![output_text(text, logprobs)])
            .unwrap_or_default(),
    }
}

fn output_text(text: String, logprobs: Option<Vec<TokenLogprobs>>) -> ResponseOutputContent {
    ResponseOutputContent {
        r#type: "output_text",
        text,
        annotations: Vec::new(),
        logprobs: logprobs.map(logprob_entries),
    }
}

pub(crate) fn function_call_item(
    id: String,
    status: &'static str,
    call_id: String,
    name: String,
    arguments: String,
) -> ResponseOutputItem {
    ResponseOutputItem::FunctionCall {
        id,
        status,
        call_id,
        name,
        arguments,
    }
}

pub(crate) fn compaction_item(id: String, summary: &str) -> ResponseOutputItem {
    ResponseOutputItem::Compaction {
        id,
        encrypted_content: encode_compaction_summary(summary),
    }
}

fn arguments(call: &ToolCall) -> String {
    serde_json::to_string(&call.arguments).expect("a JSON object serializes")
}

fn response_suffix(id: &str) -> &str {
    id.strip_prefix("resp_").unwrap_or(id)
}

enum CompactionOutcome<'a> {
    Completed { summary: &'a str },
    IncompleteMaxOutputTokens,
    EmptySummary,
}

/// Single-owner conclusion policy for `compaction_trigger` responses, shared by
/// non-streaming [`from_result`] and streaming [`StreamProjector::finish`].
///
/// - `Termination::OutputLimit` is always incomplete (whether truncated mid-summary or
///   inside reasoning) and must never emit a `compaction` item.
/// - Reasoning (`<think>`) is never substituted for missing summary text.
/// - A natural stop with no non-whitespace summary text is a server failure rather than
///   an empty `"mag_cmp_v1:"` compaction item.
fn conclude_compaction<'a>(
    text: Option<&'a str>,
    completion: &Completion,
) -> CompactionOutcome<'a> {
    if completion.termination == Termination::OutputLimit {
        return CompactionOutcome::IncompleteMaxOutputTokens;
    }
    match text.filter(|text| !text.trim().is_empty()) {
        Some(summary) => CompactionOutcome::Completed { summary },
        None => CompactionOutcome::EmptySummary,
    }
}

fn empty_compaction_summary_error() -> ApiError {
    ApiError::server("compaction produced no summary text").with_code("empty_compaction_summary")
}

pub fn from_result(
    id: &str,
    created_at: u64,
    model: &str,
    projection: &ResponseProjection,
    output: &Output,
    completion: &Completion,
) -> Result<ResponseObject, ApiError> {
    let suffix = response_suffix(id);
    let mut items = Vec::new();
    let incomplete = if projection.compaction {
        match conclude_compaction(output.text.as_deref(), completion) {
            CompactionOutcome::Completed { summary } => {
                items.push(compaction_item(format!("cmp_{suffix}"), summary));
                false
            }
            CompactionOutcome::IncompleteMaxOutputTokens => true,
            CompactionOutcome::EmptySummary => return Err(empty_compaction_summary_error()),
        }
    } else {
        if let Some(reasoning) = &output.reasoning {
            items.push(reasoning_item(
                format!("rs_{suffix}"),
                "completed",
                Some(reasoning.clone()),
            ));
        }
        if let Some(text) = &output.text {
            items.push(message_item(
                format!("msg_{suffix}"),
                "completed",
                Some(text.clone()),
                projection.logprobs.then(|| output.text_logprobs.clone()),
            ));
        }
        items.extend(output.tool_calls.iter().map(|call| {
            function_call_item(
                format!("fc_{}", call.id),
                "completed",
                call.id.clone(),
                call.name.clone(),
                arguments(call),
            )
        }));
        completion.termination == Termination::OutputLimit
    };
    let usage = completion.usage;
    Ok(ResponseObject {
        id: id.to_owned(),
        object: "response",
        created_at,
        status: if incomplete { "incomplete" } else { "completed" }.to_owned(),
        error: None,
        incomplete_details: incomplete.then_some(IncompleteDetails {
            reason: "max_output_tokens",
        }),
        instructions: projection.instructions.clone(),
        max_output_tokens: projection.max_output_tokens,
        model: model.to_owned(),
        output: items,
        parallel_tool_calls: projection.parallel_tool_calls,
        previous_response_id: projection.previous_response_id.clone(),
        reasoning: ResponseReasoningResult {
            effort: projection.reasoning_effort.clone(),
            summary: projection.reasoning_summary.clone(),
        },
        store: projection.store,
        temperature: projection.temperature,
        text: projection.text.clone(),
        tool_choice: projection.tool_choice.clone(),
        tools: projection.tools.clone(),
        top_p: projection.top_p,
        truncation: projection.truncation.clone(),
        usage: ResponseUsage {
            input_tokens: usage.input_tokens,
            input_tokens_details: ResponseInputTokenDetails {
                cached_tokens: usage.cached_input_tokens,
            },
            output_tokens: usage.output_tokens,
            output_tokens_details: ResponseOutputTokenDetails {
                reasoning_tokens: usage.reasoning_output_tokens,
            },
            total_tokens: usage.input_tokens.saturating_add(usage.output_tokens),
        },
        metadata: projection.metadata.clone(),
    })
}

/// Request fields echoed on every response object.
#[derive(Clone)]
pub struct ResponseProjection {
    instructions: Option<String>,
    max_output_tokens: Option<u32>,
    parallel_tool_calls: bool,
    previous_response_id: Option<String>,
    reasoning_effort: Option<String>,
    reasoning_summary: Option<String>,
    store: bool,
    temperature: Option<f32>,
    text: ResponseTextResult,
    tool_choice: Value,
    tools: Vec<Value>,
    top_p: Option<f32>,
    truncation: String,
    metadata: Map<String, Value>,
    compaction: bool,
    logprobs: bool,
}

macro_rules! json_object {
    ($($key:literal : $value:expr),* $(,)?) => {{
        let mut map = Map::new();
        $(
            map.insert($key.to_owned(), serde_json::json!($value));
        )*
        map
    }};
}

enum ToolCallStatus {
    InProgress,
    Completed,
}

struct ProjectedText {
    output_index: usize,
    text: String,
}

struct ProjectedToolCall {
    output_index: usize,
    call_index: usize,
    item_id: String,
    call_id: String,
    name: String,
    arguments: String,
    status: ToolCallStatus,
}

enum ProjectedItem {
    Reasoning { text: String },
    Message { text: String },
    ToolCall(ProjectedToolCall),
}

pub(crate) struct StreamProjector {
    id: String,
    message_id: String,
    created_at: u64,
    model: String,
    sender: mpsc::Sender<Map<String, Value>>,
    next_output_index: usize,
    reasoning: Option<ProjectedText>,
    message: Option<ProjectedText>,
    tool_calls: Vec<ProjectedToolCall>,
    projection: ResponseProjection,
    concluded: oneshot::Sender<Vec<Value>>,
    last_sent: tokio::time::Instant,
    text_logprobs: TextLogprobs,
    message_logprobs: Vec<TokenLogprobs>,
}

/// The stream consumer is gone; the generation is dropped (cancelled).
struct Disconnected;

impl StreamProjector {
    pub(crate) fn new(
        id: String,
        created_at: u64,
        model: String,
        sender: mpsc::Sender<Map<String, Value>>,
        projection: ResponseProjection,
        concluded: oneshot::Sender<Vec<Value>>,
    ) -> Self {
        let message_id = format!("msg_{}", response_suffix(&id));
        Self {
            id,
            message_id,
            created_at,
            model,
            sender,
            next_output_index: 0,
            reasoning: None,
            message: None,
            tool_calls: Vec::new(),
            projection,
            concluded,
            last_sent: tokio::time::Instant::now(),
            text_logprobs: TextLogprobs::default(),
            message_logprobs: Vec::new(),
        }
    }

    fn with_logprobs(&self, mut data: Map<String, Value>, logprobs: &[TokenLogprobs]) -> Map<String, Value> {
        if self.projection.logprobs {
            data.insert(
                "logprobs".into(),
                serde_json::to_value(logprob_entries(logprobs.to_vec()))
                    .expect("log-probabilities are serializable"),
            );
        }
        data
    }

    pub(crate) fn set_model(&mut self, model: String) {
        self.model = model;
    }

    fn next_output_index(&mut self) -> usize {
        let index = self.next_output_index;
        self.next_output_index += 1;
        index
    }

    fn tool_call_mut(&mut self, index: usize) -> Result<&mut ProjectedToolCall, ProjectionError> {
        self.tool_calls
            .iter_mut()
            .find(|call| call.call_index == index)
            .ok_or_else(tool_event_before_start)
    }

    fn base(&self, status: &'static str, output: Value) -> Value {
        response_base(
            &self.id,
            self.created_at,
            &self.model,
            &self.projection,
            status,
            output,
        )
    }

    async fn send(
        &mut self,
        event_type: &'static str,
        mut data: Map<String, Value>,
    ) -> Result<(), Disconnected> {
        data.insert("type".into(), Value::String(event_type.into()));
        self.sender.send(data).await.map_err(|_| Disconnected)?;
        self.last_sent = tokio::time::Instant::now();
        Ok(())
    }

    async fn silent(&self) {
        tokio::time::sleep_until(self.last_sent + STREAM_KEEPALIVE_INTERVAL).await;
    }

    async fn created(&mut self) -> Result<(), Disconnected> {
        self.send(
            "response.created",
            json_object! { "response": self.base("in_progress", Value::Array(Vec::new())) },
        )
        .await
    }

    async fn in_progress(&mut self) -> Result<(), Disconnected> {
        self.send(
            "response.in_progress",
            json_object! { "response": self.base("in_progress", Value::Array(Vec::new())) },
        )
        .await
    }

    async fn progress(&mut self, progress: Progress) -> Result<(), Disconnected> {
        self.send(
            "response.magnitude_progress",
            json_object! { "response_id": self.id, "progress": progress_value(progress) },
        )
        .await
    }

    async fn observe(&mut self, event: OutputEvent) -> Result<(), ProjectionError> {
        let delta_logprobs = self.text_logprobs.observe(&event);
        if self.projection.compaction {
            match event {
                OutputEvent::TextDelta(text) => match &mut self.message {
                    Some(message) => message.text.push_str(&text),
                    None => {
                        self.message = Some(ProjectedText {
                            output_index: 0,
                            text,
                        });
                    }
                },
                OutputEvent::Started
                | OutputEvent::ReasoningDelta(_)
                | OutputEvent::ToolCallStarted { .. }
                | OutputEvent::ToolInputDelta { .. }
                | OutputEvent::ToolCallFinished { .. }
                | OutputEvent::Logprobs(_) => {}
            }
            return Ok(());
        }
        match event {
            OutputEvent::Started | OutputEvent::Logprobs(_) => {}
            OutputEvent::ToolCallFinished { index } => {
                self.tool_call_mut(index)?.status = ToolCallStatus::Completed;
            }
            OutputEvent::ReasoningDelta(text) => {
                let output_index = match &mut self.reasoning {
                    Some(reasoning) => {
                        reasoning.text.push_str(&text);
                        reasoning.output_index
                    }
                    None => {
                        let output_index = self.next_output_index();
                        self.reasoning = Some(ProjectedText {
                            output_index,
                            text: text.clone(),
                        });
                        let item = reasoning_item(self.reasoning_id(), "in_progress", None);
                        self.send(
                            "response.output_item.added",
                            json_object! { "output_index": output_index, "item": item },
                        )
                        .await?;
                        output_index
                    }
                };
                self.send(
                    "response.reasoning_summary_text.delta",
                    json_object! {
                        "item_id": self.reasoning_id(),
                        "output_index": output_index,
                        "summary_index": 0,
                        "delta": text,
                    },
                )
                .await?;
            }
            OutputEvent::TextDelta(text) => {
                let output_index = match &mut self.message {
                    Some(message) => {
                        message.text.push_str(&text);
                        message.output_index
                    }
                    None => {
                        let output_index = self.next_output_index();
                        self.message = Some(ProjectedText {
                            output_index,
                            text: text.clone(),
                        });
                        let item = message_item(self.message_id.clone(), "in_progress", None, None);
                        self.send(
                            "response.output_item.added",
                            json_object! { "output_index": output_index, "item": item },
                        )
                        .await?;
                        self.send(
                            "response.content_part.added",
                            json_object! {
                                "item_id": self.message_id,
                                "output_index": output_index,
                                "content_index": 0,
                                "part": output_text(
                                    String::new(),
                                    self.projection.logprobs.then(Vec::new),
                                ),
                            },
                        )
                        .await?;
                        output_index
                    }
                };
                let delta = self.with_logprobs(
                    json_object! {
                        "item_id": self.message_id,
                        "output_index": output_index,
                        "content_index": 0,
                        "delta": text,
                    },
                    &delta_logprobs,
                );
                self.message_logprobs.extend(delta_logprobs);
                self.send("response.output_text.delta", delta).await?;
            }
            OutputEvent::ToolCallStarted { index, id, name } => {
                let output_index = self.next_output_index();
                let item_id = format!("fc_{id}");
                self.tool_calls.push(ProjectedToolCall {
                    output_index,
                    call_index: index,
                    item_id: item_id.clone(),
                    call_id: id.clone(),
                    name: name.clone(),
                    arguments: String::new(),
                    status: ToolCallStatus::InProgress,
                });
                let item = function_call_item(item_id, "in_progress", id, name, String::new());
                self.send(
                    "response.output_item.added",
                    json_object! { "output_index": output_index, "item": item },
                )
                .await?;
            }
            OutputEvent::ToolInputDelta { index, fragment } => {
                let call = self.tool_call_mut(index)?;
                call.arguments.push_str(&fragment);
                let output_index = call.output_index;
                let item_id = call.item_id.clone();
                self.send(
                    "response.function_call_arguments.delta",
                    json_object! {
                        "item_id": item_id,
                        "output_index": output_index,
                        "delta": fragment,
                    },
                )
                .await?;
            }
        }
        Ok(())
    }

    /// Close every output item in `output_index` order, so the order a client
    /// observes items concluding is the order of the response's `output`. A
    /// call the output limit cut off concludes `incomplete` and, as in a
    /// complete response, is not part of `output`.
    async fn finish(mut self, completion: &Completion) -> Result<(), Disconnected> {
        if self.projection.compaction {
            let text = self.message.take().map(|m| m.text);
            self.reasoning = None;
            match conclude_compaction(text.as_deref(), completion) {
                CompactionOutcome::Completed { summary } => {
                    let item =
                        serde_json::to_value(compaction_item(self.compaction_id(), summary))
                            .expect("compaction output item is serializable");
                    self.send(
                        "response.output_item.added",
                        json_object! { "output_index": 0, "item": item },
                    )
                    .await?;
                    self.send(
                        "response.output_item.done",
                        json_object! { "output_index": 0, "item": item },
                    )
                    .await?;
                    let items = vec![item];
                    let mut completed = self.base("completed", Value::Array(items.clone()));
                    completed["usage"] = usage_value(completion);
                    self.send(
                        "response.completed",
                        json_object! { "response": completed },
                    )
                    .await?;
                    let _ = self.concluded.send(items);
                }
                CompactionOutcome::IncompleteMaxOutputTokens => {
                    let mut incomplete = self.base("incomplete", Value::Array(Vec::new()));
                    incomplete["incomplete_details"] =
                        serde_json::json!({ "reason": "max_output_tokens" });
                    incomplete["usage"] = usage_value(completion);
                    self.send(
                        "response.incomplete",
                        json_object! { "response": incomplete },
                    )
                    .await?;
                }
                CompactionOutcome::EmptySummary => {
                    let error = empty_compaction_summary_error();
                    self.fail(&error.body).await;
                }
            }
            return Ok(());
        }
        let tool_calls = std::mem::take(&mut self.tool_calls);
        let mut projected = Vec::with_capacity(
            usize::from(self.reasoning.is_some())
                + usize::from(self.message.is_some())
                + tool_calls.len(),
        );
        if let Some(reasoning) = self.reasoning.take() {
            projected.push((
                reasoning.output_index,
                ProjectedItem::Reasoning {
                    text: reasoning.text,
                },
            ));
        }
        if let Some(message) = self.message.take() {
            projected.push((
                message.output_index,
                ProjectedItem::Message { text: message.text },
            ));
        }
        projected.extend(
            tool_calls
                .into_iter()
                .map(|call| (call.output_index, ProjectedItem::ToolCall(call))),
        );
        projected.sort_unstable_by_key(|(output_index, _)| *output_index);

        let mut items = Vec::with_capacity(projected.len());
        for (index, projected) in projected {
            let (item, include) = match projected {
                ProjectedItem::Reasoning { text } => {
                    let item_id = self.reasoning_id();
                    self.send(
                        "response.reasoning_summary_text.done",
                        json_object! {
                            "item_id": item_id,
                            "output_index": index,
                            "summary_index": 0,
                            "text": text,
                        },
                    )
                    .await?;
                    let item = serde_json::to_value(reasoning_item(
                        item_id,
                        "completed",
                        Some(text),
                    ))
                    .expect("output item is serializable");
                    (item, true)
                }
                ProjectedItem::Message { text } => {
                    let logprobs = std::mem::take(&mut self.message_logprobs);
                    let done = self.with_logprobs(
                        json_object! {
                            "item_id": self.message_id,
                            "output_index": index,
                            "content_index": 0,
                            "text": text,
                        },
                        &logprobs,
                    );
                    self.send("response.output_text.done", done).await?;
                    let item = serde_json::to_value(message_item(
                        self.message_id.clone(),
                        "completed",
                        Some(text),
                        self.projection.logprobs.then_some(logprobs),
                    ))
                    .expect("output item is serializable");
                    self.send(
                        "response.content_part.done",
                        json_object! {
                            "item_id": self.message_id,
                            "output_index": index,
                            "content_index": 0,
                            "part": item["content"][0],
                        },
                    )
                    .await?;
                    (item, true)
                }
                ProjectedItem::ToolCall(ProjectedToolCall {
                    item_id,
                    call_id,
                    name,
                    arguments,
                    status,
                    ..
                }) => {
                    let (wire_status, include) = match status {
                        ToolCallStatus::Completed => {
                            self.send(
                                "response.function_call_arguments.done",
                                json_object! {
                                    "item_id": item_id,
                                    "output_index": index,
                                    "arguments": arguments,
                                },
                            )
                            .await?;
                            ("completed", true)
                        }
                        ToolCallStatus::InProgress => ("incomplete", false),
                    };
                    let item = serde_json::to_value(function_call_item(
                        item_id,
                        wire_status,
                        call_id,
                        name,
                        arguments,
                    ))
                    .expect("output item is serializable");
                    (item, include)
                }
            };
            self.send(
                "response.output_item.done",
                json_object! { "output_index": index, "item": item },
            )
            .await?;
            if include {
                items.push(item);
            }
        }
        let output = Value::Array(items.clone());
        let incomplete = completion.termination == Termination::OutputLimit;
        let mut completed = self.base(
            if incomplete { "incomplete" } else { "completed" },
            output,
        );
        if incomplete {
            completed["incomplete_details"] = serde_json::json!({ "reason": "max_output_tokens" });
        }
        completed["usage"] = usage_value(completion);
        self.send(
            if incomplete {
                "response.incomplete"
            } else {
                "response.completed"
            },
            json_object! { "response": completed },
        )
        .await?;
        let _ = self.concluded.send(items);
        Ok(())
    }

    async fn fail(&mut self, error: &ApiErrorBody) {
        let mut response = self.base("failed", Value::Array(Vec::new()));
        response["error"] = serde_json::to_value(error).expect("error body serializes");
        let _ = self
            .send("response.failed", json_object! { "response": response })
            .await;
    }

    fn reasoning_id(&self) -> String {
        format!("rs_{}", response_suffix(&self.id))
    }

    fn compaction_id(&self) -> String {
        format!("cmp_{}", response_suffix(&self.id))
    }
}

fn tool_event_before_start() -> ProjectionError {
    ProjectionError::Failed(ServingError::Internal(
        "tool event arrived before tool start".into(),
    ))
}

enum ProjectionError {
    Disconnected,
    Failed(ServingError),
}

impl From<Disconnected> for ProjectionError {
    fn from(_: Disconnected) -> Self {
        Self::Disconnected
    }
}

fn send_loading_progress(
    sender: &mpsc::Sender<Map<String, Value>>,
    response_id: &str,
    load: ModelLoadProgress,
) {
    let data = json_object! {
        "type": "response.magnitude_progress",
        "response_id": response_id,
        "progress": ChatCompletionProgress::model_loading(load),
    };
    let _ = sender.try_send(data);
}

fn usage_value(completion: &Completion) -> Value {
    let usage = completion.usage;
    serde_json::json!({
        "input_tokens": usage.input_tokens,
        "input_tokens_details": { "cached_tokens": usage.cached_input_tokens },
        "output_tokens": usage.output_tokens,
        "output_tokens_details": { "reasoning_tokens": usage.reasoning_output_tokens },
        "total_tokens": usage.input_tokens.saturating_add(usage.output_tokens),
    })
}

fn response_base(
    id: &str,
    created_at: u64,
    model: &str,
    projection: &ResponseProjection,
    status: &str,
    output: Value,
) -> Value {
    serde_json::json!({
        "id": id, "object": "response", "created_at": created_at, "status": status,
        "error": null, "incomplete_details": null, "instructions": projection.instructions,
        "max_output_tokens": projection.max_output_tokens, "model": model, "output": output,
        "parallel_tool_calls": projection.parallel_tool_calls,
        "previous_response_id": projection.previous_response_id,
        "reasoning": { "effort": projection.reasoning_effort, "summary": projection.reasoning_summary },
        "store": projection.store, "temperature": projection.temperature, "text": projection.text,
        "tool_choice": projection.tool_choice, "tools": projection.tools, "top_p": projection.top_p,
        "truncation": projection.truncation, "usage": null, "metadata": projection.metadata,
    })
}

// Untagged because the protocol's shorthand message form carries no `type`
// discriminator; variants are matched by shape, and each explicit `type`
// field is a single-literal enum so a present tag is still verified.
// Replay closure invariant: every item `ResponseOutputItem` can emit must
// parse here, because clients replay our output verbatim as later input, or
// re-serialized with explicit nulls for the fields we omit.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum ResponseInputItem {
    Message(ResponseInputMessage),
    Reasoning(ResponseReasoningInput),
    FunctionCall(ResponseFunctionCall),
    FunctionCallOutput(ResponseFunctionCallOutput),
    Compaction(ResponseCompactionInput),
    CompactionTrigger(ResponseCompactionTrigger),
    ConfigurationUpdate(ResponseConfigurationUpdate),
}

impl PartialSchema for ResponseInputItem {
    fn schema() -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
        AnyOfBuilder::new()
            .item(Ref::from_schema_name(ResponseInputMessage::name()))
            .item(Ref::from_schema_name(ResponseReasoningInput::name()))
            .item(Ref::from_schema_name(ResponseFunctionCall::name()))
            .item(Ref::from_schema_name(ResponseFunctionCallOutput::name()))
            .item(Ref::from_schema_name(ResponseCompactionInput::name()))
            .item(Ref::from_schema_name(ResponseCompactionTrigger::name()))
            .item(Ref::from_schema_name(ResponseConfigurationUpdate::name()))
            .into()
    }
}

impl ToSchema for ResponseInputItem {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        for (name, schema) in [
            (ResponseInputMessage::name(), ResponseInputMessage::schema()),
            (
                ResponseReasoningInput::name(),
                ResponseReasoningInput::schema(),
            ),
            (ResponseFunctionCall::name(), ResponseFunctionCall::schema()),
            (
                ResponseFunctionCallOutput::name(),
                ResponseFunctionCallOutput::schema(),
            ),
            (
                ResponseCompactionInput::name(),
                ResponseCompactionInput::schema(),
            ),
            (
                ResponseCompactionTrigger::name(),
                ResponseCompactionTrigger::schema(),
            ),
            (
                ResponseConfigurationUpdate::name(),
                ResponseConfigurationUpdate::schema(),
            ),
        ] {
            schemas.push((name.into_owned(), schema));
        }
        ResponseInputMessage::schemas(schemas);
        ResponseReasoningInput::schemas(schemas);
        ResponseFunctionCall::schemas(schemas);
        ResponseFunctionCallOutput::schemas(schemas);
        ResponseCompactionInput::schemas(schemas);
        ResponseCompactionTrigger::schemas(schemas);
        ResponseConfigurationUpdate::schemas(schemas);
    }
}

// Function declarations are the executable semantic core and stay strictly
// typed. Every other declaration (namespace, web_search, and any future
// hosted tool type) is opaque by policy: never locally executable, retained
// verbatim only for response projection, so its shape is deliberately not
// modeled and new hosted tool types require no adapter change.
#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum ResponseTool {
    Function(ResponseFunctionTool),
    Other(Value),
}

impl PartialSchema for ResponseTool {
    fn schema() -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
        AnyOfBuilder::new()
            .item(Ref::from_schema_name(ResponseFunctionTool::name()))
            .item(utoipa::openapi::schema::ObjectBuilder::new())
            .into()
    }
}

impl ToSchema for ResponseTool {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        schemas.push((
            ResponseFunctionTool::name().into_owned(),
            ResponseFunctionTool::schema(),
        ));
        ResponseFunctionTool::schemas(schemas);
    }
}

pub struct AdaptedResponseRequest {
    pub model: Option<String>,
    pub request: PreparedGenerationRequest,
    pub projection: ResponseProjection,
}

fn invalid(error: magnitude_chat::ChatError) -> ApiError {
    ApiError::invalid(error.to_string())
}

pub fn adapt(request: ResponseCreateRequest) -> Result<AdaptedResponseRequest, ApiError> {
    let mut projection = response_projection(&request);
    let model = crate::source::normalize_model(request.model);
    if request.store == Some(true) {
        return Err(ApiError::invalid(
            "store is not supported by this local runtime",
        ));
    }
    if request.previous_response_id.is_some() {
        return Err(ApiError::invalid(
            "previous_response_id is not supported; submit the full input history",
        ));
    }
    if request
        .truncation
        .as_deref()
        .is_some_and(|value| value != "disabled")
    {
        return Err(ApiError::invalid("automatic truncation is not supported"));
    }
    let partition = crate::chat::cache_salt(request.cache_salt)?;
    let logprobs = crate::chat::requested_logprobs(
        projection.logprobs,
        request.top_logprobs,
        INCLUDE_LOGPROBS,
    )?;
    let (conversation, compaction) = context(request.instructions, request.input)?;
    projection.compaction = compaction;
    let mut definitions = Vec::new();
    for tool in request.tools.unwrap_or_default() {
        match tool {
            ResponseTool::Function(function) => {
                let parameters = match function.parameters {
                    None | Some(Value::Null) => Map::new(),
                    Some(Value::Object(parameters)) => parameters,
                    Some(_) => {
                        return Err(ApiError::invalid(
                            "tool function parameters must be a JSON Schema object",
                        ));
                    }
                };
                definitions.push(ToolDefinition {
                    name: function.name,
                    description: function.description,
                    parameters: JsonSchema::new(parameters).map_err(invalid)?,
                });
            }
            // Opaque declarations are projection-only. The one guard: a
            // function-typed declaration that failed strict parsing must stay
            // a request error, never a silent demotion to non-executable.
            ResponseTool::Other(value) => match value.get("type").and_then(Value::as_str) {
                Some("function") => {
                    return Err(ApiError::invalid("malformed function tool declaration"));
                }
                Some(_) => {}
                None => return Err(ApiError::invalid("tool declarations require a type")),
            },
        }
    }
    let choice = match request.tool_choice {
        None | Some(ResponseToolChoice::Mode(ResponseToolChoiceMode::Auto)) => ToolChoice::Auto,
        Some(ResponseToolChoice::Mode(ResponseToolChoiceMode::None)) => ToolChoice::None,
        Some(ResponseToolChoice::Mode(ResponseToolChoiceMode::Required)) => ToolChoice::Required,
        Some(ResponseToolChoice::Function(ResponseFunctionChoice::Function { name })) => {
            ToolChoice::Named(name)
        }
    };
    // Compaction requests must summarize conversation history in plain text,
    // never invoke tools. Dropping tool declarations also frees prompt tokens
    // when compaction fires near the context window limit.
    let tools = if compaction {
        Tools::new(Vec::new(), ToolChoice::None, false).map_err(invalid)?
    } else {
        Tools::new(
            definitions,
            choice,
            request.parallel_tool_calls.unwrap_or(true),
        )
        .map_err(invalid)?
    };
    let reasoning = match request.reasoning.and_then(|value| value.effort) {
        Some(effort) => ReasoningIntent::Effort {
            effort: effort.normalize()?.into(),
        },
        None => ReasoningIntent::ModelDefault,
    };
    let output = if compaction {
        OutputFormat::Text
    } else {
        match request.text.map(|value| value.format) {
            None | Some(ResponseTextFormat::Text) => OutputFormat::Text,
            Some(ResponseTextFormat::JsonObject) => OutputFormat::JsonObject,
            // Output is constrained best effort whether or not it is strict.
            Some(ResponseTextFormat::JsonSchema { name, schema, .. }) => OutputFormat::JsonSchema {
                name,
                schema: JsonSchema::new(schema).map_err(invalid)?,
            },
        }
    };
    let max_output_tokens = request
        .max_output_tokens
        .map(|value| {
            NonZeroU32::new(value)
                .ok_or_else(|| ApiError::invalid("max_output_tokens must be positive"))
        })
        .transpose()?;
    let sampling = validate_sampling(SamplingRequest {
        temperature: request.temperature,
        top_p: request.top_p,
        seed: request.seed,
        ..SamplingRequest::default()
    })?;
    Ok(AdaptedResponseRequest {
        model,
        request: PreparedGenerationRequest {
            input: ChatInput {
                conversation,
                tools,
                reasoning,
                output,
                template_arguments: Map::new(),
            },
            max_output_tokens,
            sampling,
            stops: Vec::new(),
            end_of_generation: EndOfGeneration::Stop,
            reasoning_budget: None,
            suppressed_tokens: BTreeSet::new(),
            prompt_cache: PromptCache::Allowed { partition },
            logprobs,
        },
        projection,
    })
}

fn response_projection(request: &ResponseCreateRequest) -> ResponseProjection {
    let tool_choice = match request.tool_choice.as_ref() {
        None | Some(ResponseToolChoice::Mode(ResponseToolChoiceMode::Auto)) => {
            Value::String("auto".into())
        }
        Some(ResponseToolChoice::Mode(ResponseToolChoiceMode::None)) => {
            Value::String("none".into())
        }
        Some(ResponseToolChoice::Mode(ResponseToolChoiceMode::Required)) => {
            Value::String("required".into())
        }
        Some(ResponseToolChoice::Function(ResponseFunctionChoice::Function { name })) => {
            serde_json::json!({ "type": "function", "name": name })
        }
    };
    let tools = request
        .tools
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|tool| serde_json::to_value(tool).expect("response tool is serializable"))
        .collect();
    let format = match request.text.as_ref().map(|text| &text.format) {
        Some(ResponseTextFormat::JsonObject) => ResponseTextFormatResult {
            r#type: "json_object",
            name: None,
            schema: None,
            strict: None,
        },
        Some(ResponseTextFormat::JsonSchema {
            name,
            schema,
            strict,
        }) => ResponseTextFormatResult {
            r#type: "json_schema",
            name: Some(name.clone()),
            schema: Some(schema.clone()),
            strict: Some(*strict),
        },
        None | Some(ResponseTextFormat::Text) => ResponseTextFormatResult {
            r#type: "text",
            name: None,
            schema: None,
            strict: None,
        },
    };
    ResponseProjection {
        instructions: request.instructions.clone(),
        max_output_tokens: request.max_output_tokens,
        parallel_tool_calls: request.parallel_tool_calls.unwrap_or(true),
        previous_response_id: request.previous_response_id.clone(),
        reasoning_effort: request
            .reasoning
            .as_ref()
            .and_then(|value| value.effort.as_ref())
            .map(|value| value.0.clone()),
        reasoning_summary: request
            .reasoning
            .as_ref()
            .and_then(|value| value.summary.clone()),
        store: request.store.unwrap_or(false),
        temperature: request.temperature,
        text: ResponseTextResult { format },
        tool_choice,
        tools,
        top_p: request.top_p,
        truncation: request
            .truncation
            .clone()
            .unwrap_or_else(|| "disabled".into()),
        metadata: request.metadata.clone().unwrap_or_default(),
        compaction: false,
        logprobs: includes_logprobs(request),
    }
}

fn includes_logprobs(request: &ResponseCreateRequest) -> bool {
    request
        .include
        .as_deref()
        .unwrap_or_default()
        .iter()
        .any(|include| include == INCLUDE_LOGPROBS)
}

fn joined(parts: &mut Vec<String>) -> Option<String> {
    let text = std::mem::take(parts).join("\n");
    (!text.is_empty()).then_some(text)
}

fn context(
    instructions: Option<String>,
    input: ResponseInput,
) -> Result<(Conversation, bool), ApiError> {
    let mut system = instructions
        .into_iter()
        .filter(|value| !value.is_empty())
        .collect::<Vec<_>>();
    let items = match input {
        ResponseInput::Text(text) => vec![ResponseInputItem::Message(ResponseInputMessage {
            r#type: None,
            id: None,
            status: None,
            phase: None,
            role: ResponseRole::User,
            content: ResponseMessageContent::Text(text),
        })],
        ResponseInput::Items(items) => items,
    };
    let mut compaction = false;
    let mut entries = Vec::new();
    let mut pending_reasoning = Vec::new();
    let mut index = 0;
    while index < items.len() {
        match &items[index] {
            ResponseInputItem::Message(ResponseInputMessage { role, content, .. }) => match role {
                ResponseRole::System | ResponseRole::Developer => {
                    let text = text_content(content)?;
                    if !text.is_empty() {
                        if entries.is_empty() && pending_reasoning.is_empty() {
                            system.push(text);
                        } else {
                            if !pending_reasoning.is_empty() {
                                entries.push(Entry::Assistant(AssistantTurn {
                                    reasoning: joined(&mut pending_reasoning),
                                    text: None,
                                    tool_calls: Vec::new(),
                                }));
                            }
                            entries.push(Entry::User(vec![UserPart::Text(text)]));
                        }
                    }
                }
                ResponseRole::User => {
                    if !pending_reasoning.is_empty() {
                        entries.push(Entry::Assistant(AssistantTurn {
                            reasoning: joined(&mut pending_reasoning),
                            text: None,
                            tool_calls: Vec::new(),
                        }));
                    }
                    entries.push(Entry::User(user_content(content)?));
                }
                ResponseRole::Assistant => {
                    let text = text_content(content)?;
                    entries.push(Entry::Assistant(AssistantTurn {
                        reasoning: joined(&mut pending_reasoning),
                        text: (!text.is_empty()).then_some(text),
                        tool_calls: Vec::new(),
                    }));
                }
            },
            ResponseInputItem::Reasoning(reasoning) => {
                let text = reasoning_input_text(reasoning);
                if !text.is_empty() {
                    pending_reasoning.push(text);
                }
            }
            ResponseInputItem::Compaction(item) => {
                if let Some(summary) = decode_compaction_summary(&item.encrypted_content)
                    && !summary.trim().is_empty()
                {
                    if !pending_reasoning.is_empty() {
                        entries.push(Entry::Assistant(AssistantTurn {
                            reasoning: joined(&mut pending_reasoning),
                            text: None,
                            tool_calls: Vec::new(),
                        }));
                    }
                    entries.push(Entry::User(vec![UserPart::Text(format!(
                        "<conversation_summary>\n{summary}\n</conversation_summary>"
                    ))]));
                }
            }
            ResponseInputItem::CompactionTrigger(_) => {
                compaction = true;
            }
            ResponseInputItem::ConfigurationUpdate(_) => {}
            ResponseInputItem::FunctionCall(_) => {
                let mut calls = Vec::new();
                let mut call_ids = BTreeSet::new();
                while let Some(ResponseInputItem::FunctionCall(ResponseFunctionCall {
                    call_id,
                    name,
                    arguments,
                    ..
                })) = items.get(index)
                {
                    let arguments = crate::chat::replayed_arguments(arguments);
                    crate::chat::require_non_empty(call_id, "function_call call_id")?;
                    crate::chat::require_non_empty(name, "function_call name")?;
                    if !call_ids.insert(call_id.as_str()) {
                        return Err(ApiError::invalid(format!(
                            "duplicate function_call call_id: {call_id}",
                        )));
                    }
                    calls.push(ToolCall {
                        id: call_id.clone(),
                        name: name.clone(),
                        arguments,
                    });
                    index += 1;
                }
                let mut results = BTreeMap::new();
                while let Some(ResponseInputItem::FunctionCallOutput(
                    ResponseFunctionCallOutput {
                        call_id, output, ..
                    },
                )) = items.get(index)
                {
                    if results
                        .insert(call_id.clone(), function_output(output)?)
                        .is_some()
                    {
                        return Err(ApiError::invalid(format!(
                            "duplicate function_call_output for {call_id}",
                        )));
                    }
                    index += 1;
                }
                let exchanges = calls
                    .into_iter()
                    .map(|call| {
                        let result = results.remove(&call.id).ok_or_else(|| {
                            ApiError::invalid(format!(
                                "function_call {} has no following output",
                                call.id,
                            ))
                        })?;
                        Ok(ToolExchange { call, result })
                    })
                    .collect::<Result<Vec<_>, ApiError>>()?;
                if let Some(id) = results.keys().next() {
                    return Err(ApiError::invalid(format!(
                        "function_call_output {id} has no matching call",
                    )));
                }
                entries.push(Entry::Assistant(AssistantTurn {
                    reasoning: joined(&mut pending_reasoning),
                    text: None,
                    tool_calls: exchanges,
                }));
                continue;
            }
            ResponseInputItem::FunctionCallOutput(ResponseFunctionCallOutput {
                call_id, ..
            }) => {
                return Err(ApiError::invalid(format!(
                    "function_call_output {call_id} has no preceding function_call",
                )));
            }
        }
        index += 1;
    }
    if !pending_reasoning.is_empty() {
        entries.push(Entry::Assistant(AssistantTurn {
            reasoning: joined(&mut pending_reasoning),
            text: None,
            tool_calls: Vec::new(),
        }));
    }
    if compaction {
        entries.push(Entry::User(vec![UserPart::Text(
            COMPACTION_SUMMARIZATION_PROMPT.to_owned(),
        )]));
    }
    let system = (!system.is_empty()).then(|| system.join("\n"));
    if entries.is_empty() {
        return Err(ApiError::invalid("input must not be empty"));
    }
    Conversation::new(system, entries)
        .map(|conversation| (conversation, compaction))
        .map_err(invalid)
}

fn reasoning_input_text(reasoning: &ResponseReasoningInput) -> String {
    let parts = if reasoning.content.is_empty() {
        &reasoning.summary
    } else {
        &reasoning.content
    };
    parts
        .iter()
        .map(|part| match part {
            ResponseReasoningInputContent::ReasoningText { text }
            | ResponseReasoningInputContent::SummaryText { text } => text.as_str(),
        })
        .collect::<Vec<_>>()
        .concat()
}

fn text_content(content: &ResponseMessageContent) -> Result<String, ApiError> {
    match content {
        ResponseMessageContent::Text(text) => Ok(text.clone()),
        ResponseMessageContent::Parts(parts) => parts
            .iter()
            .map(|part| match part {
                ResponseContentPart::InputText { text }
                | ResponseContentPart::OutputText { text, .. } => Ok(text.as_str()),
                ResponseContentPart::InputImage { .. } => Err(ApiError::invalid(
                    "images are not valid in system or assistant message content",
                )),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(|parts| parts.concat()),
    }
}

fn image(url: &str) -> Result<magnitude_chat::request::ImageInput, ApiError> {
    media::image(url).map_err(|error| ApiError::invalid(error.to_string()))
}

fn user_content(content: &ResponseMessageContent) -> Result<Vec<UserPart>, ApiError> {
    let mut values = Vec::new();
    match content {
        ResponseMessageContent::Text(text) => {
            if !text.is_empty() {
                values.push(UserPart::Text(text.clone()));
            }
        }
        ResponseMessageContent::Parts(parts) => {
            for part in parts {
                match part {
                    ResponseContentPart::InputText { text }
                    | ResponseContentPart::OutputText { text, .. } => {
                        if !text.is_empty() {
                            values.push(UserPart::Text(text.clone()));
                        }
                    }
                    ResponseContentPart::InputImage { image_url } => {
                        values.push(UserPart::Image(image(image_url)?));
                    }
                }
            }
        }
    }
    Ok(values)
}

fn function_output(output: &FunctionCallOutput) -> Result<Vec<ToolResultPart>, ApiError> {
    let mut values = Vec::new();
    match output {
        FunctionCallOutput::Text(text) => {
            if !text.is_empty() {
                values.push(ToolResultPart::Text(text.clone()));
            }
        }
        FunctionCallOutput::Parts(parts) => {
            for part in parts {
                match part {
                    FunctionCallOutputPart::InputText { text } => {
                        if !text.is_empty() {
                            values.push(ToolResultPart::Text(text.clone()));
                        }
                    }
                    FunctionCallOutputPart::InputImage { image_url } => {
                        values.push(ToolResultPart::Image(image(image_url)?));
                    }
                }
            }
        }
    }
    Ok(values)
}

#[utoipa::path(post, path = "/v1/responses", operation_id = "createResponse", tag = "inference",
    request_body(content = ResponseCreateRequest, content_type = "application/json"),
    params(
        ("Magnitude-Include-Progress" = Option<bool>, Header, nullable = false, description = "Include Magnitude loading and inference progress events")
    ),
    responses(
        (status = 200, description = "OpenAI-compatible response or event stream", content(
            (ResponseObject = "application/json"),
            (String = "text/event-stream")
        )),
        (status = 400, description = "Invalid Responses request", body = ErrorResponse),
        (status = 404, description = "Requested model is unavailable", body = ErrorResponse),
        (status = 409, description = "Model unavailable", body = ErrorResponse),
        (status = 422, description = "Runtime target failed validation", body = ErrorResponse),
        (status = 500, description = "Inference failed", body = ErrorResponse),
        (status = 503, description = "Memory or request capacity is temporarily unavailable", body = ErrorResponse)
    )
)]
pub async fn responses(
    State(state): State<Serving>,
    headers: HeaderMap,
    payload: Result<Json<ResponseCreateRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let Json(request) = payload.map_err(ApiError::from_json_rejection)?;
    if request.stream {
        let sse_shutdown = state.shutdown();
        let stream = start_response_stream(state, &headers, request).await?;
        let request_id = stream.id;
        let receiver = stream.events.map(|value| {
            let event_type = value
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("message")
                .to_owned();
            Ok::<_, Infallible>(Event::default().event(event_type).data(value.to_string()))
        });
        let response = Sse::new(until_shutdown(receiver, sse_shutdown))
            .keep_alive(KeepAlive::default())
            .into_response();
        return Ok(with_request_id(response, &request_id));
    }
    let adapted = adapt(request)?;
    let id = state.next_id("resp_icn_");
    let created_at = unix_timestamp();
    let bound = or_shutdown(
        state.shutdown(),
        state.models.invoke(adapted.model.as_deref(), None),
    )
    .await?
    .map_err(|error| ApiError::from(error).with_param("model"))?;
    let (output, completion) = or_shutdown(
        state.shutdown(),
        collect(
            bound
                .invocation
                .generate(adapted.request.into_generation_request(bound.sampling_defaults)),
        ),
    )
    .await?
    .map_err(|error| ApiError::from(error).with_param("input"))?;
    let response = Json(from_result(
        &id,
        created_at,
        &bound.model,
        &adapted.projection,
        &output,
        &completion,
    )?)
    .into_response();
    Ok(with_request_id(response, &id))
}

/// Receives response stream events and stamps strictly monotonic, gap-free
/// `sequence_number` values at emission time.
pub(crate) struct ResponseEvents {
    receiver: mpsc::Receiver<Map<String, Value>>,
    next_sequence: u64,
}

impl ResponseEvents {
    fn new(receiver: mpsc::Receiver<Map<String, Value>>) -> Self {
        Self {
            receiver,
            next_sequence: 0,
        }
    }

    fn stamp(&mut self, mut data: Map<String, Value>) -> Value {
        let sequence_number = self.next_sequence;
        self.next_sequence += 1;
        data.insert("sequence_number".into(), Value::from(sequence_number));
        Value::Object(data)
    }

    pub(crate) async fn recv(&mut self) -> Option<Value> {
        self.receiver.recv().await.map(|data| self.stamp(data))
    }
}

impl Stream for ResponseEvents {
    type Item = Value;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        this.receiver
            .poll_recv(cx)
            .map(|item| item.map(|data| this.stamp(data)))
    }
}

/// A started streamed response.
pub(crate) struct ResponseStream {
    pub(crate) id: String,
    pub(crate) events: ResponseEvents,
    /// The response's output items, in `output` order, once it completes or
    /// is incomplete; closed without a value when it fails or is abandoned.
    pub(crate) concluded: oneshot::Receiver<Vec<Value>>,
}

/// Start a streamed response. Without progress, the stream opens only after
/// the model is bound and the request admitted, so those failures keep their
/// HTTP status; with progress it opens at once and reports them in-stream.
pub(crate) async fn start_response_stream(
    state: Serving,
    headers: &HeaderMap,
    request: ResponseCreateRequest,
) -> Result<ResponseStream, ApiError> {
    let adapted = adapt(request)?;
    let id = state.next_id("resp_icn_");
    let created_at = unix_timestamp();
    let include_progress = include_progress(headers);
    let (sender, events) = mpsc::channel::<Map<String, Value>>(32);
    let (concluded_sender, concluded) = oneshot::channel();
    let response = ResponseStream {
        id: id.clone(),
        events: ResponseEvents::new(events),
        concluded,
    };
    if include_progress {
        if state.is_shutting_down() {
            return Err(ApiError::shutting_down());
        }
        let mut projector = StreamProjector::new(
            id.clone(),
            created_at,
            adapted.model.clone().unwrap_or_else(|| "default".to_owned()),
            sender.clone(),
            adapted.projection,
            concluded_sender,
        );
        let progress_id = id.clone();
        let progress: LoadProgress = Arc::new(move |load| {
            send_loading_progress(&sender, &progress_id, load);
        });
        let mut shutdown = state.shutdown();
        tokio::spawn(async move {
            if projector.created().await.is_err() {
                return;
            }
            let bound = tokio::select! {
                biased;
                () = shutdown_triggered(&mut shutdown) => return,
                result = state.models.invoke(adapted.model.as_deref(), Some(progress)) => result,
                () = projector.sender.closed() => return,
            };
            match bound {
                Ok(bound) => {
                    projector.set_model(bound.model);
                    let stream = bound
                        .invocation
                        .generate(adapted.request.into_generation_request(bound.sampling_defaults));
                    project(stream, Vec::new(), projector, true, shutdown).await;
                }
                Err(error) => projector.fail(&ApiError::from(error).body).await,
            }
        });
        return Ok(response);
    }
    let bound = or_shutdown(
        state.shutdown(),
        state.models.invoke(adapted.model.as_deref(), None),
    )
    .await?
    .map_err(|error| ApiError::from(error).with_param("model"))?;
    let mut projector = StreamProjector::new(
        id.clone(),
        created_at,
        bound.model,
        sender,
        adapted.projection,
        concluded_sender,
    );
    let mut stream = bound
        .invocation
        .generate(adapted.request.into_generation_request(bound.sampling_defaults));
    let (_, before) = or_shutdown(state.shutdown(), admitted(&mut stream))
        .await?
        .map_err(|error| ApiError::from(error).with_param("input"))?;
    let shutdown = state.shutdown();
    tokio::spawn(async move {
        if projector.created().await.is_ok() {
            project(stream, before, projector, false, shutdown).await;
        }
    });
    Ok(response)
}

async fn project(
    mut stream: GenerationStream,
    before: Vec<GenerationEvent>,
    mut projector: StreamProjector,
    include_progress: bool,
    mut shutdown: Option<tokio::sync::watch::Receiver<bool>>,
) {
    if projector.in_progress().await.is_err() {
        return;
    }
    let mut pending = before.into_iter();
    loop {
        let event = match pending.next() {
            Some(event) => Some(event),
            None => tokio::select! {
                biased;
                () = shutdown_triggered(&mut shutdown) => return,
                () = projector.silent() => {
                    if projector.in_progress().await.is_err() {
                        return;
                    }
                    continue;
                }
                event = stream.next() => event,
                () = projector.sender.closed() => return,
            },
        };
        let result = match event {
            Some(GenerationEvent::Progress(progress)) => {
                if include_progress {
                    projector.progress(progress).await.map_err(ProjectionError::from)
                } else {
                    Ok(())
                }
            }
            Some(GenerationEvent::Admitted { .. }) => Ok(()),
            Some(GenerationEvent::Output { event, .. }) => projector.observe(event).await,
            Some(GenerationEvent::Completed(completion)) => {
                let _ = projector.finish(&completion).await;
                return;
            }
            Some(GenerationEvent::Failed(error)) => Err(ProjectionError::Failed(error)),
            None => Err(ProjectionError::Failed(ended_without_outcome())),
        };
        match result {
            Ok(()) => {}
            Err(ProjectionError::Disconnected) => return,
            Err(ProjectionError::Failed(error)) => {
                projector.fail(&ApiError::from(error).body).await;
                return;
            }
        }
    }
}

pub(crate) async fn responses_websocket(
    State(state): State<Serving>,
    headers: HeaderMap,
    upgrade: WebSocketUpgrade,
    Extension(claimable): Extension<crate::ClaimablePermit>,
) -> Response {
    // Claim the admission permit for the socket's lifetime. The 101 upgrade
    // response body ends immediately; without this, the middleware's body
    // hold would drop the permit and WebSocket traffic would bypass the cap.
    let permit = claimable.take();
    upgrade.on_upgrade(move |socket| async move {
        let _permit = permit;
        serve_responses_websocket(socket, state, headers).await;
    })
}

async fn send_websocket_value(socket: &mut SplitSink<WebSocket, Message>, value: Value) -> bool {
    socket
        .send(Message::Text(value.to_string().into()))
        .await
        .is_ok()
}

/// A request-level failure on the WebSocket: the request never became a
/// response, so it is framed like the HTTP error it would have been — its
/// status and the standard error object — rather than as an in-stream event.
/// Clients end the request on it; without `status` they keep waiting.
pub(crate) fn websocket_error_event(error: &ApiError, sequence_number: u64) -> Value {
    serde_json::json!({
        "type": "error",
        "status": error.status.as_u16(),
        "error": error.body,
        "sequence_number": sequence_number,
    })
}

async fn send_websocket_error(
    socket: &mut SplitSink<WebSocket, Message>,
    error: &ApiError,
) -> bool {
    send_websocket_value(socket, websocket_error_event(error, 0)).await
}

/// One WebSocket message resolved against the connection's history.
pub(crate) struct LogicalRequest {
    /// The full request: `previous_response_id` resolved into `input`.
    pub(crate) request: Value,
    /// The full input items, which this response's history entry extends.
    pub(crate) input: Vec<Value>,
    /// The predecessor this request continues, evicted if it fails.
    pub(crate) previous: Option<String>,
    /// `generate: false` requests are recorded, not run.
    pub(crate) generate: bool,
}

/// A connection's logical history: the most recent concluded response, as the
/// full input a follow-up naming it extends — the response's own logical input
/// followed by its output items, as the Responses API defines
/// `previous_response_id`. Nothing is persisted (`store: false`), so any other
/// predecessor is `previous_response_not_found`, and a continuation that fails
/// evicts the predecessor it named.
#[derive(Default)]
pub(crate) struct WebsocketHistory {
    latest: Option<(String, Vec<Value>)>,
}

impl WebsocketHistory {
    pub(crate) fn resolve(&self, mut request: Value) -> Result<LogicalRequest, ApiError> {
        let object = request
            .as_object_mut()
            .ok_or_else(|| ApiError::invalid("WebSocket message must be a JSON object"))?;
        if object.get("type").and_then(Value::as_str) != Some("response.create") {
            return Err(ApiError::invalid(
                "WebSocket message type must be response.create",
            ));
        }
        let generate = object.remove("generate").and_then(|value| value.as_bool()) != Some(false);
        object.remove("type");
        let (previous, mut input) = match object.remove("previous_response_id") {
            None | Some(Value::Null) => (None, Vec::new()),
            Some(Value::String(previous_id)) => match &self.latest {
                Some((id, input)) if *id == previous_id => (Some(previous_id), input.clone()),
                _ => return Err(previous_response_not_found(&previous_id)),
            },
            Some(_) => {
                return Err(ApiError::invalid("previous_response_id must be a string")
                    .with_param("previous_response_id"));
            }
        };
        input.extend(match object.remove("input") {
            Some(Value::Array(items)) => items,
            // The shorthand text input is one user message.
            Some(Value::String(text)) => {
                vec![serde_json::json!({ "role": "user", "content": text })]
            }
            _ => {
                return Err(
                    ApiError::invalid("input must be a string or an array of items")
                        .with_param("input"),
                );
            }
        });
        object.insert("input".to_owned(), Value::Array(input.clone()));
        object.insert("stream".to_owned(), Value::Bool(true));
        Ok(LogicalRequest {
            request,
            input,
            previous,
            generate,
        })
    }

    /// Record a concluded response: its logical input, then its output items.
    /// A compaction response replaces the connection's prior logical history
    /// with its compaction output so follow-up turns do not replay the
    /// pre-compaction history or re-fire `compaction_trigger`.
    pub(crate) fn record(&mut self, id: String, mut input: Vec<Value>, output: Vec<Value>) {
        if output
            .iter()
            .any(|item| item.get("type").and_then(Value::as_str) == Some("compaction"))
        {
            self.latest = Some((id, output));
            return;
        }
        // Defense-in-depth: never leave an unresolved `compaction_trigger` in `self.latest`
        // if the response did not produce a `compaction` item.
        if input
            .iter()
            .any(|item| item.get("type").and_then(Value::as_str) == Some("compaction_trigger"))
        {
            self.latest = None;
            return;
        }
        input.extend(output);
        self.latest = Some((id, input));
    }

    /// A continuation of `previous` failed: that state is no longer reusable.
    pub(crate) fn evict(&mut self, previous: Option<&str>) {
        if previous.is_some() && self.latest.as_ref().map(|(id, _)| id.as_str()) == previous {
            self.latest = None;
        }
    }
}

fn previous_response_not_found(id: &str) -> ApiError {
    ApiError::invalid(format!("Previous response with id '{id}' not found."))
        .with_param("previous_response_id")
        .with_code("previous_response_not_found")
}

fn warmup_events(id: &str) -> [Value; 2] {
    [
        serde_json::json!({
            "type": "response.created",
            "sequence_number": 0,
            "response": { "id": id, "status": "in_progress" },
        }),
        serde_json::json!({
            "type": "response.completed",
            "sequence_number": 1,
            "response": {
                "id": id,
                "status": "completed",
                "usage": {
                    "input_tokens": 0,
                    "input_tokens_details": null,
                    "output_tokens": 0,
                    "output_tokens_details": null,
                    "total_tokens": 0,
                }
            },
        }),
    ]
}

const WEBSOCKET_SHUTDOWN_CLOSE_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(1);

async fn close_websocket_for_shutdown(writer: &mut SplitSink<WebSocket, Message>) {
    let _ = tokio::time::timeout(
        WEBSOCKET_SHUTDOWN_CLOSE_TIMEOUT,
        writer.send(Message::Close(Some(CloseFrame {
            code: close_code::AWAY,
            reason: "server shutting down".into(),
        }))),
    )
    .await;
}

/// Process one turn at a time against its predecessor. Read control frames even
/// during model acquisition, admission and backpressured output.
async fn serve_responses_websocket(socket: WebSocket, state: Serving, headers: HeaderMap) {
    let (mut writer, reader) = socket.split();
    // Axum answers pings while the socket is polled. End input as soon as a
    // peer closes, even when other turn frames precede the close.
    let mut input = reader
        .take_while(|frame| ready(matches!(frame, Ok(message) if !matches!(message, Message::Close(_)))))
        .filter_map(|frame| ready(match frame {
            Ok(message @ (Message::Text(_) | Message::Binary(_))) => Some(message.into_data()),
            _ => None,
        }));
    let mut history = WebsocketHistory::default();
    let mut queued = QueuedTurns::default();
    let mut shutdown = state.shutdown();
    loop {
        let data = match queued.pop() {
            Some(data) => {
                if is_shutdown(&shutdown) {
                    close_websocket_for_shutdown(&mut writer).await;
                    return;
                }
                data
            }
            None => tokio::select! {
                biased;
                () = shutdown_triggered(&mut shutdown) => {
                    close_websocket_for_shutdown(&mut writer).await;
                    return;
                }
                next = input.next() => match next {
                    Some(data) => data,
                    None => return,
                },
            },
        };
        let turn = websocket_turn(&mut writer, &state, &headers, &mut history, data);
        match queued.serve(turn, &mut input, &mut shutdown).await {
            TurnEnd::Finished(true) => {}
            TurnEnd::Finished(false) | TurnEnd::Disconnected => return,
            TurnEnd::Shutdown => {
                close_websocket_for_shutdown(&mut writer).await;
                return;
            }
            TurnEnd::QueueFull => {
                let _ = writer.send(Message::Close(Some(CloseFrame {
                    code: close_code::SIZE,
                    reason: "queued requests exceed the connection's byte limit".into(),
                }))).await;
                return;
            }
        }
    }
}

#[derive(Default)]
struct QueuedTurns {
    data: VecDeque<Bytes>,
    bytes: usize,
}

enum TurnEnd {
    Finished(bool),
    Disconnected,
    Shutdown,
    QueueFull,
}

impl QueuedTurns {
    fn charge(data: &Bytes) -> usize {
        size_of::<Bytes>() + data.len()
    }

    fn pop(&mut self) -> Option<Bytes> {
        let data = self.data.pop_front()?;
        self.bytes -= Self::charge(&data);
        Some(data)
    }

    async fn serve(
        &mut self,
        turn: impl Future<Output = bool>,
        input: &mut (impl Stream<Item = Bytes> + Unpin),
        shutdown: &mut Option<tokio::sync::watch::Receiver<bool>>,
    ) -> TurnEnd {
        tokio::pin!(turn);
        loop {
            tokio::select! {
                biased;
                () = shutdown_triggered(shutdown) => return TurnEnd::Shutdown,
                finished = &mut turn => return TurnEnd::Finished(finished),
                frame = input.next() => match frame {
                    None => return TurnEnd::Disconnected,
                    Some(data) => {
                        let charge = Self::charge(&data);
                        if charge > crate::MAX_HTTP_BODY_BYTES - self.bytes {
                            return TurnEnd::QueueFull;
                        }
                        self.bytes += charge;
                        self.data.push_back(data);
                    }
                },
            }
        }
    }
}

async fn websocket_turn(
    socket: &mut SplitSink<WebSocket, Message>,
    state: &Serving,
    headers: &HeaderMap,
    history: &mut WebsocketHistory,
    data: Bytes,
) -> bool {
    let request = serde_json::from_slice::<Value>(&data);
    let request = match request {
        Ok(request) => request,
        Err(error) => {
            let error = ApiError::invalid(format!("Invalid JSON: {error}"));
            return send_websocket_error(socket, &error).await;
        }
    };
    let logical = match history.resolve(request) {
        Ok(logical) => logical,
        Err(error) => {
            return send_websocket_error(socket, &error).await;
        }
    };
    let request = serde_json::from_value::<ResponseCreateRequest>(logical.request)
        .map_err(|error| ApiError::invalid(error.to_string()));
    let previous = logical.previous.as_deref();
    if !logical.generate {
        // A warmup is refused exactly as its generation would be.
        if let Err(error) = request.and_then(adapt) {
            history.evict(previous);
            return send_websocket_error(socket, &error).await;
        }
        let id = state.next_id("resp_icn_");
        for event in warmup_events(&id) {
            if !send_websocket_value(socket, event).await {
                return false;
            }
        }
        history.record(id, logical.input, Vec::new());
        return true;
    }
    let started = match request {
        Ok(request) => start_response_stream(state.clone(), headers, request).await,
        Err(error) => Err(error),
    };
    let mut stream = match started {
        Ok(stream) => stream,
        Err(error) => {
            history.evict(previous);
            return send_websocket_error(socket, &error).await;
        }
    };
    while let Some(event) = stream.events.recv().await {
        if !send_websocket_value(socket, event).await {
            return false;
        }
    }
    match stream.concluded.await {
        Ok(output) => history.record(stream.id, logical.input, output),
        Err(_) => history.evict(previous),
    }
    true
}

#[cfg(test)]
mod websocket_tests {
    use super::*;

    #[tokio::test]
    async fn websocket_disconnect_drops_the_turn_even_with_queued_requests() {
        let (live, retired) = oneshot::channel::<()>();
        let turn = async move {
            let _live = live;
            std::future::pending::<bool>().await
        };
        let first = Bytes::from_static(b"first");
        let second = Bytes::from_static(b"second");
        let mut input = futures_util::stream::iter([first.clone(), second.clone()]);
        let mut queued = QueuedTurns::default();
        assert!(matches!(
            queued.serve(turn, &mut input, &mut None).await,
            TurnEnd::Disconnected
        ));
        assert!(retired.await.is_err());
        assert_eq!(queued.pop(), Some(first));
        assert_eq!(queued.pop(), Some(second));
        assert_eq!(queued.bytes, 0);
    }

    #[tokio::test]
    async fn websocket_shutdown_drops_the_turn_even_with_queued_requests() {
        let (live, retired) = oneshot::channel::<()>();
        let turn = async move {
            let _live = live;
            std::future::pending::<bool>().await
        };
        let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let mut shutdown = Some(shutdown_rx);
        let first = Bytes::from_static(b"first");
        let mut input = futures_util::stream::once(ready(first)).chain(futures_util::stream::pending());
        let mut queued = QueuedTurns::default();
        let trigger = tokio::spawn(async move {
            tokio::task::yield_now().await;
            shutdown_tx.send_replace(true);
        });
        assert!(matches!(
            queued.serve(turn, &mut input, &mut shutdown).await,
            TurnEnd::Shutdown
        ));
        trigger.await.unwrap();
        assert!(retired.await.is_err());
    }

    #[tokio::test]
    async fn websocket_queued_frames_share_the_request_byte_limit() {
        let frame = Bytes::from(vec![0; crate::MAX_HTTP_BODY_BYTES / 2]);
        let mut input = futures_util::stream::iter([frame.clone(), frame.clone()]);
        let mut queued = QueuedTurns::default();
        assert!(matches!(
            queued.serve(std::future::pending(), &mut input, &mut None).await,
            TurnEnd::QueueFull
        ));
        assert_eq!(queued.pop(), Some(frame));
        assert!(queued.pop().is_none());
        assert!(QueuedTurns::charge(&Bytes::new()) > 0);
    }

    fn tool() -> Value {
        serde_json::json!({
            "type": "function",
            "name": "shell",
            "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
        })
    }

    #[test]
    fn request_errors_carry_status_and_the_standard_error_object() {
        let error = ApiError::from(ServingError::Chat(
            magnitude_chat::ChatError::ContextLengthExceeded {
                prompt_tokens: 33,
                context_tokens: 32,
            },
        ))
        .with_param("input");
        assert_eq!(
            websocket_error_event(&error, 7),
            serde_json::json!({
                "type": "error",
                "status": 400,
                "error": {
                    "type": "invalid_request_error",
                    "code": "context_length_exceeded",
                    "message": "prompt is too long: 33 tokens leave no generation capacity in a 32-token context",
                    "param": "input",
                },
                "sequence_number": 7,
            })
        );
    }

    #[test]
    fn unknown_predecessor_is_previous_response_not_found() {
        let request = serde_json::json!({
            "type": "response.create",
            "model": "local-model",
            "input": [],
            "previous_response_id": "resp-missing",
        });
        let Err(error) = WebsocketHistory::default().resolve(request) else {
            panic!("an unknown predecessor must be refused");
        };
        assert_eq!(error.status.as_u16(), 400);
        assert_eq!(error.body.code, "previous_response_not_found");
        assert_eq!(error.body.param.as_deref(), Some("previous_response_id"));
    }

    #[test]
    fn warmup_is_retained_for_incremental_generation() {
        let mut history = WebsocketHistory::default();
        let warmup = history
            .resolve(serde_json::json!({
                "type": "response.create",
                "model": "local-model",
                "input": [{"role": "user", "content": "hello"}],
                "generate": false,
            }))
            .unwrap();
        assert!(!warmup.generate);
        history.record("warm-1".to_owned(), warmup.input, Vec::new());
        let logical = history
            .resolve(serde_json::json!({
                "type": "response.create",
                "model": "local-model",
                "input": [],
                "previous_response_id": "warm-1",
            }))
            .unwrap();
        assert!(logical.generate);
        assert!(logical.request.get("previous_response_id").is_none());
        assert_eq!(logical.input.len(), 1);
        assert_eq!(logical.request["input"].as_array().unwrap().len(), 1);
        assert_eq!(logical.request["stream"], Value::Bool(true));
    }

    fn continuation(previous: &str) -> Value {
        serde_json::json!({
            "type": "response.create",
            "model": "local-model",
            "input": [{"role": "user", "content": "next"}],
            "previous_response_id": previous,
        })
    }

    #[test]
    fn only_the_most_recent_response_is_a_predecessor() {
        let mut history = WebsocketHistory::default();
        let hello = vec![serde_json::json!({"role": "user", "content": "hello"})];
        history.record("resp-1".to_owned(), hello.clone(), Vec::new());
        history.record("resp-2".to_owned(), hello, Vec::new());
        let Err(error) = history.resolve(continuation("resp-1")) else {
            panic!("a superseded response is not retained");
        };
        assert_eq!(error.body.code, "previous_response_not_found");
        let logical = history.resolve(continuation("resp-2")).unwrap();
        assert_eq!(logical.previous.as_deref(), Some("resp-2"));
        assert_eq!(logical.input.len(), 2);
    }

    #[test]
    fn a_failed_continuation_evicts_its_predecessor() {
        let mut history = WebsocketHistory::default();
        let hello = vec![serde_json::json!({"role": "user", "content": "hello"})];
        history.record("resp-1".to_owned(), hello, Vec::new());
        history.evict(None);
        history.evict(Some("resp-0"));
        assert!(history.resolve(continuation("resp-1")).is_ok());
        history.evict(Some("resp-1"));
        let Err(error) = history.resolve(continuation("resp-1")) else {
            panic!("a failed continuation's predecessor is evicted");
        };
        assert_eq!(error.body.code, "previous_response_not_found");
    }

    #[test]
    fn text_input_is_one_user_message_in_history() {
        let logical = WebsocketHistory::default()
            .resolve(serde_json::json!({
                "type": "response.create",
                "model": "local-model",
                "input": "hello",
            }))
            .unwrap();
        assert_eq!(
            logical.input,
            vec![serde_json::json!({"role": "user", "content": "hello"})]
        );
    }

    /// A client continuing after a tool call sends only the tool result: the
    /// call itself was the predecessor's output, which history must carry.
    #[test]
    fn tool_result_follows_the_predecessors_emitted_call() {
        let mut history = WebsocketHistory::default();
        let first = history
            .resolve(serde_json::json!({
                "type": "response.create",
                "model": "local-model",
                "tools": [tool()],
                "input": [{"role": "user", "content": "list files"}],
            }))
            .unwrap();
        let output = [
            serde_json::to_value(reasoning_item(
                "rs_1".into(),
                "completed",
                Some("run ls".into()),
            )),
            serde_json::to_value(function_call_item(
                "fc_call-1".into(),
                "completed",
                "call-1".into(),
                "shell".into(),
                r#"{"command":"ls"}"#.into(),
            )),
        ]
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .unwrap();
        history.record("resp-1".to_owned(), first.input, output);

        let follow_up = history
            .resolve(serde_json::json!({
                "type": "response.create",
                "model": "local-model",
                "tools": [tool()],
                "input": [{"type": "function_call_output", "call_id": "call-1", "output": "a.txt"}],
                "previous_response_id": "resp-1",
            }))
            .unwrap();
        let types = follow_up
            .input
            .iter()
            .map(|item| item.get("type").and_then(Value::as_str))
            .collect::<Vec<_>>();
        assert_eq!(
            types,
            [
                None,
                Some("reasoning"),
                Some("function_call"),
                Some("function_call_output")
            ]
        );
        let request = serde_json::from_value::<ResponseCreateRequest>(follow_up.request).unwrap();
        let adapted = adapt(request).unwrap_or_else(|error| panic!("{}", error.body.message));
        let entries = adapted.request.input.conversation.entries();
        assert_eq!(entries.len(), 2);
        let Entry::Assistant(turn) = &entries[1] else {
            panic!("the tool exchange is an assistant turn");
        };
        assert_eq!(turn.reasoning.as_deref(), Some("run ls"));
        assert_eq!(turn.tool_calls.len(), 1);
        assert_eq!(turn.tool_calls[0].call.id, "call-1");
    }

    #[tokio::test]
    async fn sequence_numbers_stay_monotonic_and_gap_free_under_progress_backpressure() {
        use crate::source::ModelLoadStage;

        let load = |fraction| ModelLoadProgress {
            stage: ModelLoadStage::LoadingWeights,
            fraction,
            details: None,
        };

        // Channel capacity 2: 3 of 5 progress sends are dropped by try_send.
        let (tx, rx) = mpsc::channel(2);
        let mut events = ResponseEvents::new(rx);
        for step in 0..5 {
            send_loading_progress(&tx, "resp_icn_1", load(step as f32 / 5.0));
        }
        let first = events.recv().await.expect("first progress event");
        assert_eq!(first["sequence_number"], 0);
        tx.send(json_object! { "type": "response.in_progress" })
            .await
            .expect("send after draining one slot");
        drop(tx);

        let mut sequences = vec![first["sequence_number"].as_u64().unwrap()];
        while let Some(event) = events.recv().await {
            sequences.push(event["sequence_number"].as_u64().unwrap());
        }
        assert_eq!(sequences, vec![0, 1, 2]);

        // Stream polling (SSE path) assigns the same gap-free sequence numbers.
        let (tx, rx) = mpsc::channel(2);
        let events = ResponseEvents::new(rx);
        for step in 0..4 {
            send_loading_progress(&tx, "resp_icn_2", load(step as f32 / 4.0));
        }
        drop(tx);
        let streamed: Vec<u64> = events
            .map(|event| event["sequence_number"].as_u64().unwrap())
            .collect()
            .await;
        assert_eq!(streamed, vec![0, 1]);
    }

    #[test]
    fn context_rejects_duplicate_function_call_ids() {
        let request: ResponseCreateRequest = serde_json::from_value(serde_json::json!({
            "model": "local-model",
            "tools": [tool()],
            "input": [
                { "role": "user", "content": "run" },
                {
                    "type": "function_call",
                    "call_id": "call-dup",
                    "name": "shell",
                    "arguments": "{\"command\":\"ls\"}"
                },
                {
                    "type": "function_call",
                    "call_id": "call-dup",
                    "name": "shell",
                    "arguments": "{\"command\":\"pwd\"}"
                },
                {
                    "type": "function_call_output",
                    "call_id": "call-dup",
                    "output": "ok"
                }
            ]
        }))
        .unwrap();
        let Err(error) = adapt(request) else {
            panic!("duplicate function_call call_id must be rejected");
        };
        assert_eq!(error.status.as_u16(), 400);
        assert!(
            error.body.message.contains("duplicate function_call call_id"),
            "unexpected error: {}",
            error.body.message
        );
    }

    #[test]
    fn response_ids_without_standard_prefix_never_panic() {
        use magnitude_chat::output::{GenerationTimings, TokenUsage};

        let request: ResponseCreateRequest = serde_json::from_value(serde_json::json!({
            "model": "local-model",
            "input": "hello",
        }))
        .unwrap();
        let projection = response_projection(&request);
        let output = Output {
            reasoning: Some("think".into()),
            text: Some("answer".into()),
            tool_calls: Vec::new(),
            logprobs: Vec::new(),
            text_logprobs: Vec::new(),
        };
        let completion = Completion {
            usage: TokenUsage::default(),
            termination: Termination::Natural,
            timings: GenerationTimings::default(),
        };

        for (id, expected_suffix) in [
            ("resp_abc", "abc"),
            ("abc", "abc"),
            ("", ""),
            ("r€sp_1", "r€sp_1"),
        ] {
            assert_eq!(response_suffix(id), expected_suffix);

            let response = from_result(id, 0, "local-model", &projection, &output, &completion)
                .expect("non-compaction response succeeds");
            assert_eq!(response.output.len(), 2);
            let serialized = serde_json::to_value(&response.output).unwrap();
            assert_eq!(serialized[0]["id"], format!("rs_{expected_suffix}"));
            assert_eq!(serialized[1]["id"], format!("msg_{expected_suffix}"));

            let (tx, _rx) = mpsc::channel(1);
            let (concluded_tx, _concluded_rx) = oneshot::channel();
            let projector = StreamProjector::new(
                id.to_owned(),
                0,
                "local-model".into(),
                tx,
                projection.clone(),
                concluded_tx,
            );
            assert_eq!(projector.message_id, format!("msg_{expected_suffix}"));
            assert_eq!(projector.reasoning_id(), format!("rs_{expected_suffix}"));
        }
    }

    #[tokio::test]
    async fn compaction_trigger_emits_compaction_item_and_replays_cleanly() {
        use magnitude_chat::output::{GenerationTimings, TokenUsage};

        let request: ResponseCreateRequest = serde_json::from_value(serde_json::json!({
            "model": "local-model",
            "instructions": "Be helpful.",
            "tools": [tool()],
            "tool_choice": "required",
            "text": { "format": { "type": "json_object" } },
            "input": [
                { "role": "user", "content": "STAGE_NAME is ALPHA_42" },
                { "role": "assistant", "content": "Noted ALPHA_42." },
                { "role": "developer", "content": "<environment_context>cwd=/repo</environment_context>" },
                { "type": "configuration_update", "model": "local-model" },
                { "type": "compaction_trigger" }
            ]
        }))
        .unwrap();

        let adapted = adapt(request).unwrap_or_else(|error| panic!("{}", error.body.message));
        assert!(adapted.projection.compaction);
        assert!(adapted.request.input.tools.definitions().is_empty());
        assert_eq!(adapted.request.input.tools.choice(), &ToolChoice::None);
        assert_eq!(adapted.request.input.output, OutputFormat::Text);
        // user + assistant + mid-conversation developer + appended compaction prompt
        assert_eq!(adapted.request.input.conversation.entries().len(), 4);

        let output = Output {
            reasoning: Some("thinking".into()),
            text: Some("Session summary: STAGE_NAME is ALPHA_42.".into()),
            tool_calls: Vec::new(),
            logprobs: Vec::new(),
            text_logprobs: Vec::new(),
        };
        let completion = Completion {
            usage: TokenUsage::default(),
            termination: Termination::Natural,
            timings: GenerationTimings::default(),
        };

        // Non-streaming emits exactly one compaction item.
        let response = from_result(
            "resp_icn_99",
            0,
            "local-model",
            &adapted.projection,
            &output,
            &completion,
        )
        .expect("normal compaction succeeds");
        assert_eq!(response.status, "completed");
        assert_eq!(response.output.len(), 1);
        let emitted = serde_json::to_value(&response.output[0]).unwrap();
        assert_eq!(emitted["type"], "compaction");
        assert_eq!(emitted["id"], "cmp_icn_99");
        let encrypted = emitted["encrypted_content"].as_str().unwrap();
        assert!(encrypted.starts_with(LOCAL_COMPACTION_PREFIX));

        // Streaming suppresses text/reasoning deltas and emits added -> done -> completed.
        let (tx, rx) = mpsc::channel(16);
        let (concluded_tx, concluded_rx) = oneshot::channel();
        let mut projector = StreamProjector::new(
            "resp_icn_99".into(),
            0,
            "local-model".into(),
            tx,
            adapted.projection.clone(),
            concluded_tx,
        );
        assert!(projector.created().await.is_ok());
        assert!(projector.in_progress().await.is_ok());
        assert!(
            projector
                .observe(OutputEvent::ReasoningDelta("thinking".into()))
                .await
                .is_ok()
        );
        assert!(
            projector
                .observe(OutputEvent::TextDelta(
                    "Session summary: STAGE_NAME is ALPHA_42.".into(),
                ))
                .await
                .is_ok()
        );
        assert!(projector.finish(&completion).await.is_ok());
        let concluded = concluded_rx.await.unwrap();
        assert_eq!(concluded.len(), 1);
        assert_eq!(concluded[0]["type"], "compaction");

        let mut events = ResponseEvents::new(rx);
        let mut event_types = Vec::new();
        while let Some(event) = events.recv().await {
            event_types.push(event["type"].as_str().unwrap().to_owned());
        }
        assert_eq!(
            event_types,
            [
                "response.created",
                "response.in_progress",
                "response.output_item.added",
                "response.output_item.done",
                "response.completed",
            ]
        );

        // Replay closure: local compaction item + foreign opaque compaction item.
        let replay: ResponseCreateRequest = serde_json::from_value(serde_json::json!({
            "model": "local-model",
            "input": [
                emitted,
                { "type": "compaction_summary", "encrypted_content": "foreign_opaque_ciphertext" },
                { "role": "user", "content": "What was STAGE_NAME?" }
            ]
        }))
        .unwrap();
        let replayed = adapt(replay).unwrap_or_else(|error| panic!("{}", error.body.message));
        assert!(!replayed.projection.compaction);
        let entries = replayed.request.input.conversation.entries();
        assert_eq!(entries.len(), 2);
        let Entry::User(parts) = &entries[0] else {
            panic!("replayed compaction item must become a user summary entry");
        };
        assert!(matches!(
            parts.as_slice(),
            [UserPart::Text(text)]
                if text.contains("<conversation_summary>")
                    && text.contains("STAGE_NAME is ALPHA_42")
        ));

        // WebSocket history resets to the compaction output so follow-ups do not re-trigger.
        let mut history = WebsocketHistory::default();
        history.record(
            "resp_icn_99".into(),
            vec![
                serde_json::json!({ "role": "user", "content": "old turn" }),
                serde_json::json!({ "type": "compaction_trigger" }),
            ],
            concluded,
        );
        let next = history
            .resolve(serde_json::json!({
                "type": "response.create",
                "model": "local-model",
                "previous_response_id": "resp_icn_99",
                "input": [{ "role": "user", "content": "continue" }]
            }))
            .unwrap();
        assert_eq!(next.input.len(), 2);
        assert_eq!(next.input[0]["type"], "compaction");
        assert_eq!(next.input[1]["role"], "user");
    }

    fn compaction_projection() -> ResponseProjection {
        let request: ResponseCreateRequest = serde_json::from_value(serde_json::json!({
            "model": "local-model",
            "max_output_tokens": 32,
            "input": [
                { "role": "user", "content": "Remember token OMEGA_9." },
                { "type": "compaction_trigger" }
            ]
        }))
        .unwrap();
        let adapted = adapt(request).unwrap_or_else(|error| panic!("{}", error.body.message));
        assert!(adapted.projection.compaction);
        adapted.projection
    }

    #[tokio::test]
    async fn compaction_output_limit_mid_summary_returns_incomplete_with_empty_output() {
        use magnitude_chat::output::{GenerationTimings, TokenUsage};

        let projection = compaction_projection();
        let completion = Completion {
            usage: TokenUsage {
                input_tokens: 120,
                cached_input_tokens: 40,
                output_tokens: 32,
                reasoning_output_tokens: 12,
            },
            termination: Termination::OutputLimit,
            timings: GenerationTimings::default(),
        };
        let output = Output {
            reasoning: Some("thinking".into()),
            text: Some("Partial summary cut off mid-sent".into()),
            tool_calls: Vec::new(),
            logprobs: Vec::new(),
            text_logprobs: Vec::new(),
        };

        // Non-streaming: incomplete, empty output, accurate usage, no compaction item.
        let response = from_result(
            "resp_icn_trunc",
            0,
            "local-model",
            &projection,
            &output,
            &completion,
        )
        .expect("output limit returns incomplete response object");
        assert_eq!(response.status, "incomplete");
        assert_eq!(
            response.incomplete_details.as_ref().map(|d| d.reason),
            Some("max_output_tokens")
        );
        assert!(response.output.is_empty());
        assert_eq!(response.usage.input_tokens, 120);
        assert_eq!(response.usage.output_tokens, 32);
        assert_eq!(response.usage.output_tokens_details.reasoning_tokens, 12);

        // Streaming: response.incomplete, empty output, no compaction item, concluded dropped.
        let (tx, rx) = mpsc::channel(16);
        let (concluded_tx, concluded_rx) = oneshot::channel();
        let mut projector = StreamProjector::new(
            "resp_icn_trunc".into(),
            0,
            "local-model".into(),
            tx,
            projection,
            concluded_tx,
        );
        assert!(projector.created().await.is_ok());
        assert!(projector.in_progress().await.is_ok());
        assert!(
            projector
                .observe(OutputEvent::TextDelta("Partial summary cut off mid-sent".into()))
                .await
                .is_ok()
        );
        assert!(projector.finish(&completion).await.is_ok());
        assert!(
            concluded_rx.await.is_err(),
            "incomplete compaction must drop concluded sender"
        );

        let mut events = ResponseEvents::new(rx);
        let mut collected = Vec::new();
        while let Some(event) = events.recv().await {
            collected.push(event);
        }
        let types: Vec<&str> = collected
            .iter()
            .map(|e| e["type"].as_str().unwrap())
            .collect();
        assert_eq!(
            types,
            ["response.created", "response.in_progress", "response.incomplete"]
        );
        let last = collected.last().unwrap();
        assert_eq!(last["response"]["status"], "incomplete");
        assert_eq!(
            last["response"]["incomplete_details"]["reason"],
            "max_output_tokens"
        );
        assert_eq!(last["response"]["output"], serde_json::json!([]));
        assert_eq!(last["response"]["usage"]["output_tokens"], 32);
    }

    #[tokio::test]
    async fn compaction_output_limit_inside_think_never_leaks_cot() {
        use magnitude_chat::output::{GenerationTimings, TokenUsage};

        let projection = compaction_projection();
        let secret_cot = "INTERNAL_CHAIN_OF_THOUGHT_SECRET_42";
        let completion = Completion {
            usage: TokenUsage {
                input_tokens: 100,
                cached_input_tokens: 0,
                output_tokens: 32,
                reasoning_output_tokens: 32,
            },
            termination: Termination::OutputLimit,
            timings: GenerationTimings::default(),
        };
        let output = Output {
            reasoning: Some(secret_cot.into()),
            text: None,
            tool_calls: Vec::new(),
            logprobs: Vec::new(),
            text_logprobs: Vec::new(),
        };

        let response = from_result(
            "resp_icn_cot",
            0,
            "local-model",
            &projection,
            &output,
            &completion,
        )
        .expect("output limit inside think returns incomplete response object");
        assert_eq!(response.status, "incomplete");
        assert_eq!(
            response.incomplete_details.as_ref().map(|d| d.reason),
            Some("max_output_tokens")
        );
        assert!(response.output.is_empty());
        let wire = serde_json::to_string(&response).unwrap();
        assert!(!wire.contains(secret_cot));
        assert!(!wire.contains(LOCAL_COMPACTION_PREFIX));

        let (tx, rx) = mpsc::channel(16);
        let (concluded_tx, concluded_rx) = oneshot::channel();
        let mut projector = StreamProjector::new(
            "resp_icn_cot".into(),
            0,
            "local-model".into(),
            tx,
            projection,
            concluded_tx,
        );
        assert!(projector.created().await.is_ok());
        assert!(projector.in_progress().await.is_ok());
        assert!(
            projector
                .observe(OutputEvent::ReasoningDelta(secret_cot.into()))
                .await
                .is_ok()
        );
        assert!(projector.finish(&completion).await.is_ok());
        assert!(concluded_rx.await.is_err());

        let mut events = ResponseEvents::new(rx);
        let mut collected = Vec::new();
        while let Some(event) = events.recv().await {
            let serialized = event.to_string();
            assert!(!serialized.contains(secret_cot));
            assert!(!serialized.contains(LOCAL_COMPACTION_PREFIX));
            collected.push(event);
        }
        assert_eq!(collected.last().unwrap()["type"], "response.incomplete");
        assert_eq!(
            collected.last().unwrap()["response"]["output"],
            serde_json::json!([])
        );
    }

    #[tokio::test]
    async fn compaction_natural_without_summary_text_fails_with_empty_compaction_summary() {
        use magnitude_chat::output::{GenerationTimings, TokenUsage};

        let projection = compaction_projection();
        let completion = Completion {
            usage: TokenUsage::default(),
            termination: Termination::Natural,
            timings: GenerationTimings::default(),
        };

        for (label, text, reasoning) in [
            ("reasoning_only", None, Some("private thoughts".to_owned())),
            ("whitespace_only", Some("  \n\t ".to_owned()), Some("private thoughts".to_owned())),
            ("completely_empty", None, None),
        ] {
            let output = Output {
                reasoning: reasoning.clone(),
                text: text.clone(),
                tool_calls: Vec::new(),
                logprobs: Vec::new(),
                text_logprobs: Vec::new(),
            };
            let err = from_result(
                "resp_icn_empty",
                0,
                "local-model",
                &projection,
                &output,
                &completion,
            )
            .expect_err(&format!("{label}: must fail instead of emitting empty compaction"));
            assert_eq!(err.status.as_u16(), 500, "{label}");
            assert_eq!(err.body.code, "empty_compaction_summary", "{label}");

            let (tx, rx) = mpsc::channel(16);
            let (concluded_tx, concluded_rx) = oneshot::channel();
            let mut projector = StreamProjector::new(
                "resp_icn_empty".into(),
                0,
                "local-model".into(),
                tx,
                projection.clone(),
                concluded_tx,
            );
            assert!(projector.created().await.is_ok());
            assert!(projector.in_progress().await.is_ok());
            if let Some(r) = reasoning {
                assert!(projector.observe(OutputEvent::ReasoningDelta(r)).await.is_ok());
            }
            if let Some(t) = text {
                assert!(projector.observe(OutputEvent::TextDelta(t)).await.is_ok());
            }
            assert!(projector.finish(&completion).await.is_ok());
            assert!(
                concluded_rx.await.is_err(),
                "{label}: failed compaction must drop concluded sender"
            );

            let mut events = ResponseEvents::new(rx);
            let mut collected = Vec::new();
            while let Some(event) = events.recv().await {
                assert!(!event.to_string().contains(LOCAL_COMPACTION_PREFIX));
                collected.push(event);
            }
            let last = collected.last().unwrap();
            assert_eq!(last["type"], "response.failed", "{label}");
            assert_eq!(last["response"]["status"], "failed", "{label}");
            assert_eq!(
                last["response"]["error"]["code"], "empty_compaction_summary",
                "{label}"
            );
        }
    }

    #[test]
    fn websocket_history_stays_uncorrupted_after_incomplete_compaction() {
        let mut history = WebsocketHistory::default();
        let initial = history
            .resolve(serde_json::json!({
                "type": "response.create",
                "model": "local-model",
                "input": [{ "role": "user", "content": "hello" }]
            }))
            .unwrap();
        history.record(
            "resp-1".to_owned(),
            initial.input,
            vec![serde_json::json!({
                "type": "message",
                "id": "msg_1",
                "status": "completed",
                "role": "assistant",
                "content": [{ "type": "output_text", "text": "hi", "annotations": [] }]
            })],
        );

        // Simulated incomplete compaction on WS: `concluded` channel closes -> evict("resp-1").
        let compact = history
            .resolve(serde_json::json!({
                "type": "response.create",
                "model": "local-model",
                "previous_response_id": "resp-1",
                "input": [{ "type": "compaction_trigger" }]
            }))
            .unwrap();
        assert_eq!(compact.previous.as_deref(), Some("resp-1"));
        history.evict(compact.previous.as_deref());
        assert!(history.latest.is_none());

        // Defense-in-depth: even if `record()` is called with a `compaction_trigger` input and
        // non-compaction output (e.g. `generate: false` warmup), `self.latest` never retains an
        // unresolved `compaction_trigger`.
        history.record("resp-2".to_owned(), compact.input, Vec::new());
        assert!(history.latest.is_none());
        let Err(err) = history.resolve(serde_json::json!({
            "type": "response.create",
            "model": "local-model",
            "previous_response_id": "resp-2",
            "input": [{ "role": "user", "content": "follow up" }]
        })) else {
            panic!("unresolved compaction_trigger must never be recorded as reusable history");
        };
        assert_eq!(err.body.code, "previous_response_not_found");
    }

    #[tokio::test]
    async fn output_text_logprobs_cover_its_tokens_in_the_response_and_the_stream() {
        use magnitude_chat::output::{GenerationTimings, OutputJournal, TokenLogprob, TokenUsage};

        let token = |text: &str, logprob| TokenLogprobs {
            selected: TokenLogprob { bytes: text.as_bytes().to_vec(), logprob },
            top: vec![TokenLogprob { bytes: b"x".to_vec(), logprob: -3.0 }],
        };
        let events = [
            OutputEvent::Started,
            OutputEvent::Logprobs(token("think", -0.5)),
            OutputEvent::ReasoningDelta("think".into()),
            OutputEvent::Logprobs(token("an", -0.25)),
            OutputEvent::TextDelta("an".into()),
            OutputEvent::Logprobs(token("swer", -0.125)),
            OutputEvent::TextDelta("swer".into()),
        ];
        let request: ResponseCreateRequest = serde_json::from_value(serde_json::json!({
            "input": "hello",
            "include": [INCLUDE_LOGPROBS],
            "top_logprobs": 1,
        }))
        .unwrap();
        let adapted = adapt(request).unwrap_or_else(|error| panic!("{}", error.body.message));
        assert_eq!(adapted.request.logprobs, Some(1));
        let completion = Completion {
            usage: TokenUsage::default(),
            termination: Termination::Natural,
            timings: GenerationTimings::default(),
        };
        let expected = serde_json::json!([
            { "token": "an", "logprob": -0.25, "bytes": b"an", "top_logprobs": [{ "token": "x", "logprob": -3.0, "bytes": b"x" }] },
            { "token": "swer", "logprob": -0.125, "bytes": b"swer", "top_logprobs": [{ "token": "x", "logprob": -3.0, "bytes": b"x" }] },
        ]);

        let mut journal = OutputJournal::default();
        for event in &events {
            journal.push(event).unwrap();
        }
        let output = journal.finish(&Termination::Natural).unwrap();
        let response = from_result("resp_lp", 0, "local-model", &adapted.projection, &output, &completion)
            .expect("a natural end returns a response object");
        let response = serde_json::to_value(&response.output).unwrap();
        assert_eq!(response[1]["content"][0]["logprobs"], expected);

        let (tx, rx) = mpsc::channel(32);
        let (concluded_tx, concluded_rx) = oneshot::channel();
        let mut projector = StreamProjector::new(
            "resp_lp".into(),
            0,
            "local-model".into(),
            tx,
            adapted.projection.clone(),
            concluded_tx,
        );
        for event in events {
            assert!(projector.observe(event).await.is_ok());
        }
        assert!(projector.finish(&completion).await.is_ok());
        assert_eq!(concluded_rx.await.unwrap()[1]["content"][0]["logprobs"], expected);
        let mut stream = ResponseEvents::new(rx);
        let mut deltas = Vec::new();
        let mut done = None;
        while let Some(event) = stream.recv().await {
            match event["type"].as_str().unwrap() {
                "response.output_text.delta" => deltas.extend(event["logprobs"].as_array().unwrap().clone()),
                "response.output_text.done" => done = Some(event["logprobs"].clone()),
                _ => {}
            }
        }
        assert_eq!(Value::Array(deltas), expected);
        assert_eq!(done, Some(expected));
    }
}
