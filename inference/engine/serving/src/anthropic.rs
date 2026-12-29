//! Anthropic Messages (stream and non-stream) and `count_tokens`. Counting
//! renders exactly as generation does and never binds or loads a model.

use std::collections::{BTreeMap, BTreeSet};
use std::convert::Infallible;
use std::num::NonZeroU32;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use magnitude_chat::output::{Completion, Output, OutputEvent, Termination, TokenUsage};
use magnitude_chat::request::{
    AssistantTurn, Conversation, Entry, GenerationControls, OutputFormat, PromptCache, ToolCall,
    ToolDefinition, ToolExchange, ToolResultPart, Tools, UserPart,
};
use magnitude_chat::schema::JsonSchema;
use magnitude_chat::{ChatInput, EndOfGeneration, GenerationRequest, ReasoningIntent, ToolChoice};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use utoipa::openapi::Ref;
use utoipa::openapi::schema::AnyOfBuilder;
use utoipa::{PartialSchema, ToSchema};

use crate::chat::{ReasoningEffortRequest, admitted, collect, ended_without_outcome};
use crate::error::{ApiError, ServingError, insert_retry_after};
use crate::sampling::{SamplingRequest, sampling};
use crate::source::{GenerationEvent, GenerationStream};
use crate::{
    STREAM_KEEPALIVE_INTERVAL, Serving, media, or_shutdown, shutdown_triggered, until_shutdown,
    wire,
};

const LOCAL_THINKING_SIGNATURE: &str = "magnitude-local-v1";

pub use schema::{
    AnthropicToolChoice, Content, ContentBlock, CountTokensRequest, CountTokensResponse,
    CustomTool, CustomToolType, ErrorBody, ErrorEnvelope, ImageSource, Message, MessageResponse,
    MessagesRequest, OutputConfig, ResponseContentBlock, Role, SystemBlock, SystemPrompt, Thinking,
    ToolResultBlock, ToolResultContent, UsageResponse,
};

/// The Anthropic Messages wire types, in a module of their own for the lint
/// their derived schemas need.
mod schema {
    #![allow(
        clippy::large_stack_frames,
        reason = "utoipa's derived `ToSchema::schema` builds a whole type's schema in one generated frame, which this module cannot split; it runs only as the OpenAPI document is built"
    )]

    use super::*;

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct MessagesRequest {
        #[serde(default)]
        #[schema(nullable = false)]
        pub model: Option<String>,
        pub messages: Vec<Message>,
        #[serde(default)]
        #[schema(nullable = false)]
        pub system: Option<SystemPrompt>,
        pub max_tokens: u32,
        #[serde(default, deserialize_with = "wire::null_as_default")]
        pub stop_sequences: Vec<String>,
        #[serde(default, deserialize_with = "wire::null_as_default")]
        pub stream: bool,
        pub temperature: Option<f32>,
        pub top_p: Option<f32>,
        pub top_k: Option<u32>,
        pub seed: Option<i64>,
        #[serde(default, deserialize_with = "wire::null_as_default")]
        pub tools: Vec<Tool>,
        #[schema(nullable = false)]
        pub tool_choice: Option<AnthropicToolChoice>,
        #[schema(nullable = false)]
        pub thinking: Option<Thinking>,
        pub metadata: Option<Value>,
        pub output_config: Option<OutputConfig>,
        /// Confines prefix-cache sharing to requests with the same salt, as
        /// vLLM's and SGLang's `cache_salt`. At most 1024 characters
        /// (Unicode scalar values).
        #[schema(nullable = false, min_length = 1)]
        pub cache_salt: Option<String>,
        /// Optional MongrelKV binary memory page (`MKKV` v1/v2, `MHSP` v1/v2, `CHSP` v1/v2).
        #[serde(default)]
        #[schema(nullable = false)]
        pub mongrel_kv: Option<crate::mongrelkv::MongrelKvRequest>,
    }

    /// `count_tokens` takes only what renders the prompt; generation controls
    /// such as `max_tokens` belong to Messages alone.
    #[derive(Debug, Deserialize, ToSchema)]
    pub struct CountTokensRequest {
        #[serde(default)]
        #[schema(nullable = false)]
        pub model: Option<String>,
        pub messages: Vec<Message>,
        #[serde(default)]
        #[schema(nullable = false)]
        pub system: Option<SystemPrompt>,
        #[serde(default, deserialize_with = "wire::null_as_default")]
        pub tools: Vec<Tool>,
        #[schema(nullable = false)]
        pub tool_choice: Option<AnthropicToolChoice>,
        #[schema(nullable = false)]
        pub thinking: Option<Thinking>,
        pub output_config: Option<OutputConfig>,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct OutputConfig {
        #[schema(nullable = false)]
        pub effort: Option<ReasoningEffortRequest>,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(untagged)]
    pub enum SystemPrompt {
        Text(String),
        Blocks(Vec<SystemBlock>),
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum SystemBlock {
        Text {
            text: String,
            #[serde(default)]
            #[serde(rename = "cache_control")]
            _cache_control: Option<Value>,
        },
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct Message {
        pub role: Role,
        pub content: Content,
    }

    #[derive(Debug, Clone, Copy, Deserialize, ToSchema)]
    #[serde(rename_all = "lowercase")]
    pub enum Role {
        System,
        User,
        Assistant,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(untagged)]
    pub enum Content {
        Text(String),
        Blocks(Vec<ContentBlock>),
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum ContentBlock {
        Text {
            text: String,
            #[serde(default)]
            #[serde(rename = "cache_control")]
            _cache_control: Option<Value>,
        },
        Thinking {
            thinking: String,
            #[serde(default)]
            #[serde(rename = "signature")]
            _signature: Option<String>,
        },
        Image {
            source: ImageSource,
            #[serde(default)]
            #[serde(rename = "cache_control")]
            _cache_control: Option<Value>,
        },
        ToolUse {
            id: String,
            name: String,
            input: Map<String, Value>,
            #[serde(default)]
            #[serde(rename = "cache_control")]
            _cache_control: Option<Value>,
        },
        ToolResult {
            tool_use_id: String,
            #[schema(nullable = false)]
            content: Option<ToolResultContent>,
            #[serde(default, deserialize_with = "wire::null_as_default")]
            #[serde(rename = "is_error")]
            _is_error: bool,
            #[serde(default)]
            #[serde(rename = "cache_control")]
            _cache_control: Option<Value>,
        },
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum ImageSource {
        Base64 {
            media_type: String,
            data: String,
        },
        Url {
            #[serde(rename = "url")]
            _url: String,
        },
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(untagged)]
    pub enum ToolResultContent {
        Text(String),
        Blocks(Vec<ToolResultBlock>),
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum ToolResultBlock {
        Text {
            text: String,
            #[serde(default)]
            #[serde(rename = "cache_control")]
            _cache_control: Option<Value>,
        },
        Image {
            source: ImageSource,
            #[serde(default)]
            #[serde(rename = "cache_control")]
            _cache_control: Option<Value>,
        },
    }

    #[derive(Debug, Clone, Copy, Deserialize, ToSchema)]
    #[serde(rename_all = "snake_case")]
    pub enum CustomToolType {
        Custom,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    pub struct CustomTool {
        #[serde(default)]
        #[schema(nullable = false)]
        pub r#type: Option<CustomToolType>,
        pub name: String,
        pub description: Option<String>,
        pub input_schema: Map<String, Value>,
        #[serde(default)]
        #[serde(rename = "cache_control")]
        pub _cache_control: Option<Value>,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum AnthropicToolChoice {
        Auto {
            #[serde(default, deserialize_with = "wire::null_as_default")]
            disable_parallel_tool_use: bool,
        },
        Any {
            #[serde(default, deserialize_with = "wire::null_as_default")]
            disable_parallel_tool_use: bool,
        },
        Tool {
            name: String,
            #[serde(default, deserialize_with = "wire::null_as_default")]
            disable_parallel_tool_use: bool,
        },
        None,
    }

    #[derive(Debug, Deserialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum Thinking {
        /// Enables reasoning with a hard reasoning-token budget.
        Enabled { budget_tokens: u32 },
        Adaptive,
        Disabled,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct ErrorEnvelope {
        pub r#type: &'static str,
        pub error: ErrorBody,
        pub request_id: String,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct ErrorBody {
        pub r#type: &'static str,
        pub message: String,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct MessageResponse {
        pub id: String,
        pub r#type: &'static str,
        pub role: &'static str,
        pub model: String,
        pub content: Vec<ResponseContentBlock>,
        pub stop_reason: &'static str,
        pub stop_sequence: Option<String>,
        pub usage: UsageResponse,
    }

    #[derive(Debug, Serialize, ToSchema)]
    #[serde(tag = "type", rename_all = "snake_case")]
    pub enum ResponseContentBlock {
        Thinking {
            thinking: String,
            signature: &'static str,
        },
        Text {
            text: String,
        },
        ToolUse {
            id: String,
            name: String,
            input: Map<String, Value>,
        },
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct UsageResponse {
        pub input_tokens: u64,
        pub cache_creation_input_tokens: u64,
        pub cache_read_input_tokens: u64,
        pub output_tokens: u64,
    }

    #[derive(Debug, Serialize, ToSchema)]
    pub struct CountTokensResponse {
        pub input_tokens: u64,
    }
}

// Custom tool declarations are the executable semantic core and stay strictly
// typed. Every other declaration (Anthropic server tools such as web_search_*,
// web_fetch_*, code_execution_*, and versioned built-in tools without an
// input_schema) is opaque by policy: never locally executable, skipped during
// adaptation so new Anthropic tool types require no adapter change.
#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum Tool {
    Custom(CustomTool),
    Other(Value),
}

impl PartialSchema for Tool {
    fn schema() -> utoipa::openapi::RefOr<utoipa::openapi::schema::Schema> {
        AnyOfBuilder::new()
            .item(Ref::from_schema_name(CustomTool::name()))
            .item(utoipa::openapi::schema::ObjectBuilder::new())
            .into()
    }
}

impl ToSchema for Tool {
    fn schemas(
        schemas: &mut Vec<(
            String,
            utoipa::openapi::RefOr<utoipa::openapi::schema::Schema>,
        )>,
    ) {
        schemas.push((CustomTool::name().into_owned(), CustomTool::schema()));
        CustomTool::schemas(schemas);
    }
}

pub struct AdaptedRequest {
    pub model: Option<String>,
    pub request: GenerationRequest,
    pub stream: bool,
}

fn invalid(error: magnitude_chat::ChatError) -> ApiError {
    ApiError::invalid(error.to_string())
}

/// The model input a request renders, shared by Messages and `count_tokens`
/// so counting renders exactly as generation does.
struct AdaptedInput {
    model: Option<String>,
    input: ChatInput,
    reasoning_budget: Option<NonZeroU32>,
}

pub fn adapt(request: MessagesRequest) -> Result<AdaptedRequest, ApiError> {
    let disabled = magnitude_engine::mongrelkv::MongrelKvConfig::disabled();
    adapt_with_config(request, &disabled)
}

pub fn adapt_with_config(
    request: MessagesRequest,
    mongrel_kv_config: &magnitude_engine::mongrelkv::MongrelKvConfig,
) -> Result<AdaptedRequest, ApiError> {
    let adaptive_thinking = matches!(request.thinking, Some(Thinking::Adaptive));
    // A Messages request's prompt is exactly the `count_tokens` request.
    let mut adapted = adapt_input(CountTokensRequest {
        model: request.model,
        messages: request.messages,
        system: request.system,
        tools: request.tools,
        tool_choice: request.tool_choice,
        thinking: request.thinking,
        output_config: request.output_config,
    })?;
    let partition = crate::chat::cache_salt(request.cache_salt)?;
    let thinking_enabled = adaptive_thinking
        || adapted.reasoning_budget.is_some()
        || matches!(adapted.input.reasoning, ReasoningIntent::Enabled)
        || matches!(&adapted.input.reasoning, ReasoningIntent::Effort { effort } if effort.as_str() != "none");
    let (prompt_cache, mongrel_kv) = crate::mongrelkv::resolve_request(
        mongrel_kv_config,
        request.mongrel_kv,
        PromptCache::Allowed { partition },
        thinking_enabled,
        &adapted.input.conversation,
    )?;
    if mongrel_kv.is_some() {
        adapted.input.reasoning = ReasoningIntent::Disabled;
        adapted.reasoning_budget = None;
    }
    let max_tokens = NonZeroU32::new(request.max_tokens)
        .ok_or_else(|| ApiError::invalid("max_tokens must be greater than zero"))?;
    if request
        .metadata
        .as_ref()
        .is_some_and(|value| !value.is_object())
    {
        return Err(ApiError::invalid("metadata must be an object"));
    }
    for stop in &request.stop_sequences {
        crate::chat::require_non_empty(stop, "stop sequence")?;
    }
    let sampling = sampling(SamplingRequest {
        temperature: request.temperature,
        top_p: request.top_p,
        top_k: request.top_k,
        seed: request.seed,
        ..SamplingRequest::default()
    })?;
    Ok(AdaptedRequest {
        model: adapted.model,
        request: GenerationRequest {
            input: adapted.input,
            controls: GenerationControls {
                max_output_tokens: Some(max_tokens),
                sampling,
                stops: request.stop_sequences,
                end_of_generation: EndOfGeneration::Stop,
                reasoning_budget: adapted.reasoning_budget,
                suppressed_tokens: BTreeSet::new(),
                prompt_cache,
                mongrel_kv,
            },
        },
        stream: request.stream,
    })
}

fn adapt_input(request: CountTokensRequest) -> Result<AdaptedInput, ApiError> {
    let model = crate::source::normalize_model(request.model);
    if request.messages.is_empty() {
        return Err(ApiError::invalid("messages must not be empty"));
    }
    let conversation = context(request.system, request.messages)?;
    let mut definitions = Vec::new();
    for tool in request.tools {
        match tool {
            Tool::Custom(tool) => {
                let parameters = JsonSchema::new(tool.input_schema).map_err(|error| {
                    ApiError::invalid(format!("tool `{}`: {error}", tool.name))
                })?;
                definitions.push(ToolDefinition {
                    name: tool.name,
                    description: tool.description,
                    parameters,
                });
            }
            // Non-custom declarations (Anthropic server tools like web_search_*,
            // web_fetch_*, code_execution_* and versioned built-in tools without
            // input_schema) cannot execute locally and are skipped. Malformed
            // custom declarations (omitted/null/`"custom"` type that failed strict
            // parsing) stay a request error, never silently dropped.
            Tool::Other(value) => {
                let Some(object) = value.as_object() else {
                    return Err(ApiError::invalid("tool declaration must be an object"));
                };
                match object.get("type") {
                    None | Some(Value::Null) => {
                        return Err(ApiError::invalid("malformed custom tool declaration"));
                    }
                    Some(Value::String(kind)) if kind == "custom" => {
                        return Err(ApiError::invalid("malformed custom tool declaration"));
                    }
                    Some(Value::String(kind)) if kind.is_empty() => {
                        return Err(ApiError::invalid(
                            "tool declaration type must not be empty",
                        ));
                    }
                    Some(Value::String(kind)) => {
                        let tool_name = object.get("name").and_then(Value::as_str).unwrap_or("");
                        tracing::debug!(
                            tool.r#type = kind.as_str(),
                            tool.name = tool_name,
                            "skipping non-custom Anthropic tool declaration"
                        );
                    }
                    Some(_) => {
                        return Err(ApiError::invalid(
                            "tool declaration type must be a string",
                        ));
                    }
                }
            }
        }
    }
    let (choice, parallel) = match request.tool_choice {
        None => (ToolChoice::Auto, true),
        Some(AnthropicToolChoice::Auto {
            disable_parallel_tool_use,
        }) => (ToolChoice::Auto, !disable_parallel_tool_use),
        Some(AnthropicToolChoice::Any {
            disable_parallel_tool_use,
        }) => (ToolChoice::Required, !disable_parallel_tool_use),
        Some(AnthropicToolChoice::Tool {
            name,
            disable_parallel_tool_use,
        }) => (ToolChoice::Named(name), !disable_parallel_tool_use),
        Some(AnthropicToolChoice::None) => (ToolChoice::None, false),
    };
    let tools = Tools::new(definitions, choice, parallel).map_err(invalid)?;
    let effort = request
        .output_config
        .and_then(|config| config.effort)
        .map(|effort| effort.normalize())
        .transpose()?;
    if effort == Some("none") {
        return Err(ApiError::invalid(
            "output_config.effort must select an enabled reasoning behavior",
        ));
    }
    let budget = match request.thinking {
        Some(Thinking::Enabled { budget_tokens }) => Some(
            NonZeroU32::new(budget_tokens)
                .ok_or_else(|| ApiError::invalid("thinking budget_tokens must be positive"))?,
        ),
        Some(Thinking::Adaptive | Thinking::Disabled) | None => None,
    };
    let reasoning = match (request.thinking, effort) {
        (Some(Thinking::Disabled), Some(_)) => {
            return Err(ApiError::invalid(
                "output_config.effort cannot be used when thinking is disabled",
            ));
        }
        (Some(Thinking::Disabled), None) => ReasoningIntent::Disabled,
        (_, Some(effort)) => ReasoningIntent::Effort {
            effort: effort.into(),
        },
        (Some(Thinking::Enabled { .. }), None) => ReasoningIntent::Enabled,
        (Some(Thinking::Adaptive) | None, None) => ReasoningIntent::ModelDefault,
    };
    Ok(AdaptedInput {
        model,
        input: ChatInput {
            conversation,
            tools,
            reasoning,
            output: OutputFormat::Text,
            template_arguments: Map::new(),
        },
        reasoning_budget: budget,
    })
}

// Claude Code attribution projection. Claude Code prepends provider-reserved
// billing metadata as the leading system text,
// `x-anthropic-billing-header: …; cch=<stamp>;<optional real prompt>`, which
// api.anthropic.com strips before the model sees it. This adapter is the one
// place wire bytes become model-visible text, so it owns the same stripping:
// the per-request cch stamp would otherwise defeat prompt-prefix reuse and
// the metadata would become model-visible prompt content. Recognition is
// strict and positional: leading block, exact sentinel, `cch=` plus five
// bytes plus `;`. Everything else passes through byte-identical; an
// unrecognized sentinel shape is preserved with a diagnostic, never guessed
// at. Magnitude-launched Claude Code also sets
// CLAUDE_CODE_ATTRIBUTION_HEADER=0, so this projection covers only clients
// Magnitude did not launch.
const ATTRIBUTION_SENTINEL: &str = "x-anthropic-billing-header:";

fn project_system(mut blocks: Vec<String>) -> Vec<String> {
    let Some(first) = blocks.first_mut() else {
        return blocks;
    };
    match project_attribution(std::mem::take(first)) {
        Some(text) => *first = text,
        None => {
            blocks.remove(0);
        }
    }
    blocks
}

fn project_attribution(text: String) -> Option<String> {
    if !text.starts_with(ATTRIBUTION_SENTINEL) {
        return Some(text);
    }
    let Some(found) = text[ATTRIBUTION_SENTINEL.len()..].find("cch=") else {
        tracing::warn!("unrecognized Claude Code attribution shape; preserving system content");
        return Some(text);
    };
    let stamp_end = ATTRIBUTION_SENTINEL.len() + found + "cch=".len() + 5;
    if text.as_bytes().get(stamp_end) != Some(&b';') {
        tracing::warn!("unrecognized Claude Code attribution shape; preserving system content");
        return Some(text);
    }
    let suffix = &text[stamp_end + 1..];
    if suffix.is_empty() {
        None
    } else {
        Some(suffix.to_owned())
    }
}

fn context(system: Option<SystemPrompt>, messages: Vec<Message>) -> Result<Conversation, ApiError> {
    let system = match system {
        None => None,
        Some(system) => {
            let blocks: Vec<String> = match system {
                SystemPrompt::Text(text) => vec![text],
                SystemPrompt::Blocks(blocks) => blocks
                    .into_iter()
                    .map(|SystemBlock::Text { text, .. }| text)
                    .collect(),
            };
            let blocks = project_system(blocks)
                .into_iter()
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>();
            (!blocks.is_empty()).then(|| blocks.join("\n"))
        }
    };
    let mut entries = Vec::new();
    let mut messages = messages.into_iter().peekable();
    while let Some(message) = messages.next() {
        match message.role {
            Role::System => {
                let parts = system_role_content(message.content)?;
                if !parts.is_empty() {
                    entries.push(Entry::User(parts));
                }
            }
            Role::User => entries.push(Entry::User(user_content(message.content)?)),
            Role::Assistant => {
                let (reasoning, text, calls) = assistant_content(message.content)?;
                // An empty assistant turn (our empty output, or a client's
                // record of a step that failed first) contributes nothing.
                if reasoning.is_none() && text.is_none() && calls.is_empty() {
                    continue;
                }
                let (exchanges, trailing_user_content) = if calls.is_empty() {
                    (Vec::new(), Vec::new())
                } else {
                    let next = messages.next().ok_or_else(|| {
                        ApiError::invalid(
                            "assistant tool_use blocks require a following user tool_result message",
                        )
                    })?;
                    if !matches!(next.role, Role::User) {
                        return Err(ApiError::invalid(
                            "assistant tool_use blocks must be followed by user tool_result blocks",
                        ));
                    }
                    let (mut results, trailing_user_content) = tool_results(next.content)?;
                    let mut exchanges = Vec::with_capacity(calls.len());
                    for call in calls {
                        let result = results.remove(&call.id).ok_or_else(|| {
                            ApiError::invalid(format!(
                                "tool_use {} has no matching tool_result",
                                call.id
                            ))
                        })?;
                        exchanges.push(ToolExchange { call, result });
                    }
                    if let Some(tool_use_id) = results.keys().next() {
                        return Err(ApiError::invalid(format!(
                            "tool_result {tool_use_id} has no matching tool_use",
                        )));
                    }
                    (exchanges, trailing_user_content)
                };
                entries.push(Entry::Assistant(AssistantTurn {
                    reasoning,
                    text,
                    tool_calls: exchanges,
                }));
                if !trailing_user_content.is_empty() {
                    entries.push(Entry::User(trailing_user_content));
                }
            }
        }
    }
    Conversation::new(system, entries).map_err(invalid)
}

// System-role messages are the Anthropic protocol's mid-conversation operator
// channel; Claude Code uses it to surface text the user typed mid-turn. Local
// chat templates have no mid-sequence system turn and canonical context
// carries exactly one leading system prompt, so these become user entries at
// their original position, never part of the leading system prompt.
fn system_role_content(content: Content) -> Result<Vec<UserPart>, ApiError> {
    let mut values = Vec::new();
    for block in blocks(content) {
        match block {
            ContentBlock::Text { text, .. } => {
                if !text.is_empty() {
                    values.push(UserPart::Text(text));
                }
            }
            _ => {
                return Err(ApiError::invalid(
                    "system message content must contain only text",
                ));
            }
        }
    }
    Ok(values)
}

enum UserContentBlock {
    Text(String),
    Image(ImageSource),
    ToolResult {
        tool_use_id: String,
        content: Option<ToolResultContent>,
    },
}

impl UserContentBlock {
    fn parse(block: ContentBlock, invalid_message: &str) -> Result<Self, ApiError> {
        match block {
            ContentBlock::Text { text, .. } => Ok(Self::Text(text)),
            ContentBlock::Image { source, .. } => Ok(Self::Image(source)),
            ContentBlock::ToolResult {
                tool_use_id,
                content,
                ..
            } => Ok(Self::ToolResult {
                tool_use_id,
                content,
            }),
            ContentBlock::Thinking { .. } | ContentBlock::ToolUse { .. } => {
                Err(ApiError::invalid(invalid_message))
            }
        }
    }
}

fn user_content(content: Content) -> Result<Vec<UserPart>, ApiError> {
    let mut values = Vec::new();
    for block in blocks(content) {
        match UserContentBlock::parse(block, "invalid content block for a user message")? {
            UserContentBlock::Text(text) => {
                if !text.is_empty() {
                    values.push(UserPart::Text(text));
                }
            }
            UserContentBlock::Image(source) => values.push(UserPart::Image(image(source)?)),
            UserContentBlock::ToolResult { .. } => {
                return Err(ApiError::invalid(
                    "tool_result blocks require a preceding assistant tool_use message",
                ));
            }
        }
    }
    Ok(values)
}

type AssistantContent = (Option<String>, Option<String>, Vec<ToolCall>);

fn assistant_content(content: Content) -> Result<AssistantContent, ApiError> {
    let mut reasoning = Vec::new();
    let mut text = Vec::new();
    let mut calls = Vec::new();
    let mut ids = BTreeSet::new();
    for block in blocks(content) {
        match block {
            ContentBlock::Text { text: value, .. } => text.push(value),
            ContentBlock::Thinking { thinking, .. } => reasoning.push(thinking),
            ContentBlock::ToolUse {
                id, name, input, ..
            } => {
                crate::chat::require_non_empty(&id, "tool_use id")?;
                crate::chat::require_non_empty(&name, "tool_use name")?;
                if !ids.insert(id.clone()) {
                    return Err(ApiError::invalid(format!("duplicate tool_use id: {id}")));
                }
                calls.push(ToolCall {
                    id,
                    name,
                    arguments: input,
                });
            }
            ContentBlock::Image { .. } | ContentBlock::ToolResult { .. } => {
                return Err(ApiError::invalid(
                    "invalid content block for an assistant message",
                ));
            }
        }
    }
    Ok((joined(reasoning), joined(text), calls))
}

type ToolResults = (BTreeMap<String, Vec<ToolResultPart>>, Vec<UserPart>);

fn tool_results(content: Content) -> Result<ToolResults, ApiError> {
    let mut results = BTreeMap::new();
    let mut trailing_content = Vec::new();
    for block in blocks(content) {
        match UserContentBlock::parse(block, "invalid content block after tool_result blocks")? {
            UserContentBlock::ToolResult {
                tool_use_id,
                content,
            } => {
                if !trailing_content.is_empty() {
                    return Err(ApiError::invalid(
                        "tool_result blocks must precede other user content",
                    ));
                }
                let values = match content {
                    None => Vec::new(),
                    Some(ToolResultContent::Text(text)) => {
                        if text.is_empty() {
                            Vec::new()
                        } else {
                            vec![ToolResultPart::Text(text)]
                        }
                    }
                    Some(ToolResultContent::Blocks(blocks)) => {
                        let mut parts = Vec::new();
                        for block in blocks {
                            match block {
                                ToolResultBlock::Text { text, .. } => {
                                    if !text.is_empty() {
                                        parts.push(ToolResultPart::Text(text));
                                    }
                                }
                                ToolResultBlock::Image { source, .. } => {
                                    parts.push(ToolResultPart::Image(image(source)?));
                                }
                            }
                        }
                        parts
                    }
                };
                if results.insert(tool_use_id.clone(), values).is_some() {
                    return Err(ApiError::invalid(format!(
                        "duplicate tool_result for {tool_use_id}"
                    )));
                }
            }
            UserContentBlock::Text(text) => {
                if !text.is_empty() {
                    trailing_content.push(UserPart::Text(text));
                }
            }
            UserContentBlock::Image(source) => {
                trailing_content.push(UserPart::Image(image(source)?))
            }
        }
    }
    Ok((results, trailing_content))
}

fn blocks(content: Content) -> Vec<ContentBlock> {
    match content {
        Content::Text(text) => vec![ContentBlock::Text {
            text,
            _cache_control: None,
        }],
        Content::Blocks(blocks) => blocks,
    }
}

fn joined(values: Vec<String>) -> Option<String> {
    let text = values.concat();
    (!text.is_empty()).then_some(text)
}

fn image(source: ImageSource) -> Result<magnitude_chat::request::ImageInput, ApiError> {
    match source {
        ImageSource::Base64 { media_type, data } => {
            media::image(&format!("data:{media_type};base64,{data}"))
                .map_err(|error| ApiError::invalid(error.to_string()))
        }
        ImageSource::Url { .. } => Err(ApiError::invalid(
            "network image URLs are not supported; use a base64 image source",
        )),
    }
}

/// Anthropic reports prompt tokens as disjoint parts whose sum is the prompt:
/// `input_tokens` excludes the prefix restored from cache, which is
/// `cache_read_input_tokens`. Engine usage counts the whole prompt as input.
impl From<TokenUsage> for UsageResponse {
    fn from(usage: TokenUsage) -> Self {
        Self {
            input_tokens: usage
                .input_tokens
                .checked_sub(usage.cached_input_tokens)
                .expect("cached input tokens are a prefix of the prompt"),
            cache_creation_input_tokens: 0,
            cache_read_input_tokens: usage.cached_input_tokens,
            output_tokens: usage.output_tokens,
        }
    }
}

pub fn message(id: &str, model: &str, output: &Output, completion: &Completion) -> MessageResponse {
    let mut content = Vec::new();
    if let Some(reasoning) = &output.reasoning {
        content.push(ResponseContentBlock::Thinking {
            thinking: reasoning.clone(),
            signature: LOCAL_THINKING_SIGNATURE,
        });
    }
    if let Some(text) = &output.text {
        content.push(ResponseContentBlock::Text { text: text.clone() });
    }
    content.extend(
        output
            .tool_calls
            .iter()
            .map(|call| ResponseContentBlock::ToolUse {
                id: call.id.clone(),
                name: call.name.clone(),
                input: call.arguments.clone(),
            }),
    );
    let (stop_reason, stop_sequence) = stop(&completion.termination);
    MessageResponse {
        id: id.to_owned(),
        r#type: "message",
        role: "assistant",
        model: model.to_owned(),
        content,
        stop_reason,
        stop_sequence: stop_sequence.map(str::to_owned),
        usage: completion.usage.into(),
    }
}

fn stop(termination: &Termination) -> (&'static str, Option<&str>) {
    match termination {
        Termination::Natural => ("end_turn", None),
        Termination::StopSequence(sequence) => ("stop_sequence", Some(sequence.as_str())),
        Termination::OutputLimit => ("max_tokens", None),
        Termination::ToolCalls => ("tool_use", None),
    }
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum StreamEvent {
    MessageStart {
        message: StreamMessage,
    },
    ContentBlockStart {
        index: usize,
        content_block: StreamContentBlock,
    },
    ContentBlockDelta {
        index: usize,
        delta: StreamDelta,
    },
    ContentBlockStop {
        index: usize,
    },
    MessageDelta {
        delta: MessageDelta,
        usage: UsageResponse,
    },
    MessageStop,
    Ping,
    Error {
        error: StreamError,
        request_id: String,
    },
}

#[derive(Debug, Serialize)]
struct StreamMessage {
    id: String,
    r#type: &'static str,
    role: &'static str,
    model: String,
    content: Vec<ResponseContentBlock>,
    stop_reason: Option<&'static str>,
    stop_sequence: Option<String>,
    usage: UsageResponse,
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum StreamContentBlock {
    Thinking { thinking: String, signature: String },
    Text { text: String },
    ToolUse {
        id: String,
        name: String,
        input: Map<String, Value>,
    },
}

#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum StreamDelta {
    ThinkingDelta { thinking: String },
    SignatureDelta { signature: String },
    TextDelta { text: String },
    InputJsonDelta { partial_json: String },
}

#[derive(Debug, Serialize)]
struct MessageDelta {
    stop_reason: &'static str,
    stop_sequence: Option<String>,
}

#[derive(Debug, Serialize)]
struct StreamError {
    r#type: &'static str,
    message: String,
}

type SseSender = mpsc::Sender<Result<Event, Infallible>>;

/// The consumer disconnected; dropping the generation cancels it.
struct Disconnected;

#[derive(Clone, Copy, PartialEq, Eq)]
enum OpenBlock {
    Thinking,
    Text,
    ToolUse { tool_index: usize },
}

struct StreamProjector {
    id: String,
    model: String,
    request_id: String,
    sender: SseSender,
    /// Blocks started so far: the next block's index.
    started: usize,
    /// Started blocks not yet stopped, with their indices, in index order.
    open: Vec<(usize, OpenBlock)>,
    last_sent: tokio::time::Instant,
}

impl StreamProjector {
    async fn send(&mut self, event: &'static str, value: &StreamEvent) -> Result<(), Disconnected> {
        let data = serde_json::to_string(value).expect("stream events serialize");
        self.sender
            .send(Ok(Event::default().event(event).data(data)))
            .await
            .map_err(|_| Disconnected)?;
        self.last_sent = tokio::time::Instant::now();
        Ok(())
    }

    async fn silent(&self) {
        tokio::time::sleep_until(self.last_sent + STREAM_KEEPALIVE_INTERVAL).await;
    }

    async fn ping(&mut self) -> Result<(), Disconnected> {
        self.send("ping", &StreamEvent::Ping).await
    }

    async fn start(&mut self, input_tokens: u64) -> Result<(), Disconnected> {
        self.send(
            "message_start",
            &StreamEvent::MessageStart {
                message: StreamMessage {
                    id: self.id.clone(),
                    r#type: "message",
                    role: "assistant",
                    model: self.model.clone(),
                    content: Vec::new(),
                    stop_reason: None,
                    stop_sequence: None,
                    // Provisional: the prefix-cache hit is decided only when
                    // the request becomes resident, after admission, so the
                    // whole prompt counts as input until message_delta.
                    usage: TokenUsage {
                        input_tokens,
                        ..TokenUsage::default()
                    }
                    .into(),
                },
            },
        )
        .await
    }

    fn open_position(&self, kind: OpenBlock) -> Option<usize> {
        self.open.iter().position(|&(_, open)| open == kind)
    }

    fn block_index(&self, kind: OpenBlock) -> Option<usize> {
        self.open_position(kind)
            .map(|position| self.open[position].0)
    }

    async fn begin_block(
        &mut self,
        kind: OpenBlock,
        block: StreamContentBlock,
    ) -> Result<usize, Disconnected> {
        // Output never returns to an earlier phase, so reasoning and text are
        // over once a later block starts; a call stops when it finishes.
        while let Some(position) = self
            .open
            .iter()
            .position(|(_, open)| !matches!(open, OpenBlock::ToolUse { .. }))
        {
            self.stop_block(position).await?;
        }
        let index = self.started;
        self.send(
            "content_block_start",
            &StreamEvent::ContentBlockStart {
                index,
                content_block: block,
            },
        )
        .await?;
        self.started += 1;
        self.open.push((index, kind));
        Ok(index)
    }

    /// Stop the open block at `position`, a thinking block with its signature.
    async fn stop_block(&mut self, position: usize) -> Result<(), Disconnected> {
        let (index, kind) = self.open.remove(position);
        if kind == OpenBlock::Thinking {
            self.delta(
                index,
                StreamDelta::SignatureDelta {
                    signature: LOCAL_THINKING_SIGNATURE.to_owned(),
                },
            )
            .await?;
        }
        self.send(
            "content_block_stop",
            &StreamEvent::ContentBlockStop { index },
        )
        .await
    }

    async fn delta(&mut self, index: usize, delta: StreamDelta) -> Result<(), Disconnected> {
        self.send(
            "content_block_delta",
            &StreamEvent::ContentBlockDelta { index, delta },
        )
        .await
    }

    async fn observe(&mut self, event: OutputEvent) -> Result<(), ProjectionError> {
        match event {
            OutputEvent::Started => {}
            OutputEvent::ToolCallFinished { index } => {
                let position = self
                    .open_position(OpenBlock::ToolUse { tool_index: index })
                    .ok_or_else(|| {
                        ProjectionError::Failed(ServingError::Internal(
                            "tool call finished before tool start".into(),
                        ))
                    })?;
                self.stop_block(position).await?;
            }
            OutputEvent::ReasoningDelta(thinking) => {
                let index = match self.block_index(OpenBlock::Thinking) {
                    Some(index) => index,
                    None => {
                        self.begin_block(
                            OpenBlock::Thinking,
                            StreamContentBlock::Thinking {
                                thinking: String::new(),
                                signature: String::new(),
                            },
                        )
                        .await?
                    }
                };
                self.delta(index, StreamDelta::ThinkingDelta { thinking })
                    .await?;
            }
            OutputEvent::TextDelta(text) => {
                let index = match self.block_index(OpenBlock::Text) {
                    Some(index) => index,
                    None => {
                        self.begin_block(
                            OpenBlock::Text,
                            StreamContentBlock::Text {
                                text: String::new(),
                            },
                        )
                        .await?
                    }
                };
                self.delta(index, StreamDelta::TextDelta { text }).await?;
            }
            OutputEvent::ToolCallStarted { index, id, name } => {
                self.begin_block(
                    OpenBlock::ToolUse { tool_index: index },
                    StreamContentBlock::ToolUse {
                        id,
                        name,
                        input: Map::new(),
                    },
                )
                .await?;
            }
            OutputEvent::ToolInputDelta { index, fragment } => {
                let output_index = self
                    .block_index(OpenBlock::ToolUse { tool_index: index })
                    .ok_or_else(|| {
                        ProjectionError::Failed(ServingError::Internal(
                            "tool input arrived before tool start".into(),
                        ))
                    })?;
                self.delta(
                    output_index,
                    StreamDelta::InputJsonDelta {
                        partial_json: fragment,
                    },
                )
                .await?;
            }
        }
        Ok(())
    }

    async fn finish(&mut self, completion: &Completion) -> Result<(), Disconnected> {
        // The last block, and any call the output limit cut off.
        while !self.open.is_empty() {
            self.stop_block(0).await?;
        }
        let (stop_reason, stop_sequence) = stop(&completion.termination);
        self.send(
            "message_delta",
            &StreamEvent::MessageDelta {
                delta: MessageDelta {
                    stop_reason,
                    stop_sequence: stop_sequence.map(str::to_owned),
                },
                // Cumulative and authoritative: supersedes message_start's
                // provisional input numbers.
                usage: completion.usage.into(),
            },
        )
        .await?;
        self.send("message_stop", &StreamEvent::MessageStop).await
    }

    async fn fail(&mut self, error: ServingError) {
        let error = ApiError::from(error);
        let _ = self
            .send(
                "error",
                &StreamEvent::Error {
                    error: StreamError {
                        r#type: anthropic_error_type(&error),
                        message: error.body.message,
                    },
                    request_id: self.request_id.clone(),
                },
            )
            .await;
    }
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

async fn project(
    mut stream: GenerationStream,
    mut projector: StreamProjector,
    mut shutdown: Option<tokio::sync::watch::Receiver<bool>>,
) {
    loop {
        let event = tokio::select! {
            biased;
            () = shutdown_triggered(&mut shutdown) => return,
            () = projector.silent() => {
                if projector.ping().await.is_err() {
                    return;
                }
                continue;
            }
            event = stream.next() => event,
            () = projector.sender.closed() => return,
        };
        let result = match event {
            Some(GenerationEvent::Progress(_) | GenerationEvent::Admitted { .. }) => Ok(()),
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
                projector.fail(error).await;
                return;
            }
        }
    }
}

fn with_anthropic_request_id(mut response: Response, request_id: &str) -> Response {
    if let Ok(value) = request_id.parse() {
        response.headers_mut().insert("request-id", value);
    }
    response
}

/// Anthropic's overloaded refusal: HTTP 529 with `error.type = overloaded_error`.
/// See https://platform.claude.com/docs/en/api/errors.
fn anthropic_overloaded_status() -> StatusCode {
    StatusCode::from_u16(529).expect("529 is a valid HTTP status")
}

/// The Anthropic error type for a classified failure, before or during a stream. Claude Code
/// retries `overloaded_error` wherever it appears, including before a stream's first content.
fn anthropic_error_type(error: &ApiError) -> &'static str {
    if error.is_transient_unavailable() {
        return "overloaded_error";
    }
    match error.status.as_u16() {
        400 => "invalid_request_error",
        404 => "not_found_error",
        413 => "request_too_large",
        429 => "rate_limit_error",
        529 => "overloaded_error",
        _ => "api_error",
    }
}

fn anthropic_error_response(request_id: String, error: ApiError) -> Response {
    let error_type = anthropic_error_type(&error);
    let transient = error.is_transient_unavailable();
    // Anthropic publishes overloaded_error as HTTP 529, not 503.
    // Non-retryable 503s (such as server shutdown) remain HTTP 503 `api_error`.
    let status = if error_type == "overloaded_error" {
        anthropic_overloaded_status()
    } else {
        error.status
    };
    if status.is_client_error() {
        tracing::warn!(
            request_id = %request_id,
            status = status.as_u16(),
            error_type,
            message = %error.body.message,
            "anthropic request rejected"
        );
    } else if status.is_server_error() {
        tracing::error!(
            request_id = %request_id,
            status = status.as_u16(),
            error_type,
            message = %error.body.message,
            "anthropic request failed"
        );
    }
    let mut response = (
        status,
        Json(ErrorEnvelope {
            r#type: "error",
            error: ErrorBody {
                r#type: error_type,
                message: error.body.message,
            },
            request_id: request_id.clone(),
        }),
    )
        .into_response();
    if transient {
        insert_retry_after(&mut response);
    }
    with_anthropic_request_id(response, &request_id)
}

/// Admission shed on an Anthropic route: same envelope handlers use, with HTTP 529.
pub(crate) fn admission_overloaded() -> Response {
    anthropic_error_response(crate::error::next_http_request_id(), ApiError::overloaded())
}

#[utoipa::path(
    post,
    path = "/anthropic/v1/messages/count_tokens",
    operation_id = "countAnthropicMessageTokens",
    tag = "anthropic",
    request_body = CountTokensRequest,
    responses(
        (status = 200, description = "Anthropic-compatible input token count", body = CountTokensResponse),
        (status = 400, description = "Invalid Anthropic request", body = ErrorEnvelope),
        (status = 404, description = "Model is not installed", body = ErrorEnvelope),
        (status = 409, description = "Installed model cannot be resolved for serving", body = ErrorEnvelope),
        (status = 422, description = "Installed model failed integrity validation", body = ErrorEnvelope),
        (status = 500, description = "Token counting failed", body = ErrorEnvelope)
    )
)]
pub async fn anthropic_count_tokens(
    State(state): State<Serving>,
    payload: Result<Json<CountTokensRequest>, JsonRejection>,
) -> Response {
    let request_id = state.next_id("req_icn_");
    let result = async {
        let Json(request) = payload.map_err(ApiError::from_json_rejection)?;
        let adapted = adapt_input(request)?;
        let host = state
            .models
            .host(crate::source::ModelLookup::Inference(adapted.model.as_deref()))
            .await
            .map_err(ApiError::from)?;
        let input = adapted.input;
        let count = magnitude_service_utils::blocking::run(move || host.count(&input))
            .await
            .map_err(ApiError::from)?;
        Ok::<_, ApiError>(
            Json(CountTokensResponse {
                input_tokens: count,
            })
            .into_response(),
        )
    }
    .await;
    match result {
        Ok(response) => with_anthropic_request_id(response, &request_id),
        Err(error) => anthropic_error_response(request_id, error),
    }
}

#[utoipa::path(
    post,
    path = "/anthropic/v1/messages",
    operation_id = "createAnthropicMessage",
    tag = "anthropic",
    request_body = MessagesRequest,
    responses(
        (status = 200, description = "Anthropic-compatible message or event stream", body = MessageResponse),
        (status = 400, description = "Invalid Anthropic request", body = ErrorEnvelope),
        (status = 404, description = "Requested model is unavailable", body = ErrorEnvelope),
        (status = 409, description = "Model unavailable", body = ErrorEnvelope),
        (status = 500, description = "Inference failed", body = ErrorEnvelope),
        (status = 529, description = "Server is temporarily overloaded", body = ErrorEnvelope)
    )
)]
pub async fn anthropic_messages(
    State(state): State<Serving>,
    headers: HeaderMap,
    payload: Result<Json<MessagesRequest>, JsonRejection>,
) -> Response {
    let request_id = state.next_id("req_icn_");
    let request = match payload {
        Ok(Json(request)) => request,
        Err(error) => {
            return anthropic_error_response(request_id, ApiError::from_json_rejection(error));
        }
    };
    match messages(state, headers, request, request_id.clone()).await {
        Ok(response) => with_anthropic_request_id(response, &request_id),
        Err(error) => anthropic_error_response(request_id, error),
    }
}

async fn messages(
    state: Serving,
    headers: HeaderMap,
    request: MessagesRequest,
    request_id: String,
) -> Result<Response, ApiError> {
    let adapted = adapt_with_config(request, state.mongrel_kv())?;
    let bound = or_shutdown(
        state.shutdown(),
        state.models.invoke(adapted.model.as_deref(), None),
    )
    .await?
    .map_err(ApiError::from)?;
    let response_model = headers
        .get("Magnitude-Gateway-Model")
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .unwrap_or(bound.model);
    let id = state.next_id("msg_icn_");
    let mut stream = bound.invocation.generate(adapted.request);
    if !adapted.stream {
        let (output, completion) = or_shutdown(state.shutdown(), collect(stream))
            .await?
            .map_err(ApiError::from)?;
        return Ok(Json(message(&id, &response_model, &output, &completion)).into_response());
    }
    let (input_tokens, _) = or_shutdown(state.shutdown(), admitted(&mut stream))
        .await?
        .map_err(ApiError::from)?;
    let (sender, receiver) = mpsc::channel::<Result<Event, Infallible>>(32);
    let mut projector = StreamProjector {
        id,
        model: response_model,
        request_id,
        sender,
        started: 0,
        open: Vec::new(),
        last_sent: tokio::time::Instant::now(),
    };
    let sse_shutdown = state.shutdown();
    let task_shutdown = state.shutdown();
    tokio::spawn(async move {
        if projector.start(input_tokens).await.is_ok() {
            project(stream, projector, task_shutdown).await;
        }
    });
    Ok(
        Sse::new(until_shutdown(ReceiverStream::new(receiver), sse_shutdown))
            .keep_alive(KeepAlive::default())
            .into_response(),
    )
}
