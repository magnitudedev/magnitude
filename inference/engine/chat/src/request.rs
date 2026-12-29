//! Protocol-neutral chat requests. Chat Completions, Responses and Anthropic
//! Messages all adapt into these values; rendering them is the one path by
//! which a conversation becomes template input, so counting, template
//! application and generation see identical prompts.
use super::{schema::JsonSchema, ChatError, ChatRequest, MediaMarker, ReasoningIntent, ToolChoice};
use serde_json::{json, Map, Value};
use std::{collections::BTreeSet, num::NonZeroU32, sync::Arc};

/// Validated image bytes. Source policy (data URLs, size limits) is applied by
/// the protocol layer before a request reaches the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImageInput {
    pub media_type: String,
    pub bytes: Arc<[u8]>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UserPart {
    Text(String),
    Image(ImageInput),
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ToolResultPart {
    Text(String),
    Image(ImageInput),
}

/// An assistant tool call and the result the caller supplied for it.
#[derive(Clone, Debug, PartialEq)]
pub struct ToolExchange {
    pub call: ToolCall,
    pub result: Vec<ToolResultPart>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AssistantTurn {
    pub reasoning: Option<String>,
    pub text: Option<String>,
    pub tool_calls: Vec<ToolExchange>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Entry {
    User(Vec<UserPart>),
    Assistant(AssistantTurn),
}

/// One leading system prompt and a nonempty ordered history.
#[derive(Clone, Debug, PartialEq)]
pub struct Conversation {
    system: Option<String>,
    entries: Vec<Entry>,
}

impl Conversation {
    pub fn new(system: Option<String>, entries: Vec<Entry>) -> Result<Self, ChatError> {
        if entries.is_empty() {
            return Err(ChatError::InvalidRequest(
                "conversation entries must not be empty".into(),
            ));
        }
        if system.as_deref() == Some("") {
            return Err(ChatError::InvalidRequest(
                "system prompt must not be empty".into(),
            ));
        }
        Ok(Self { system, entries })
    }

    pub fn system(&self) -> Option<&str> {
        self.system.as_deref()
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToolDefinition {
    pub name: String,
    pub description: Option<String>,
    pub parameters: JsonSchema,
}

/// Offered tools and how the model may use them. Names are unique and every
/// selection names an offered tool.
#[derive(Clone, Debug, PartialEq)]
pub struct Tools {
    definitions: Vec<ToolDefinition>,
    choice: ToolChoice,
    parallel: bool,
}

impl Tools {
    pub fn new(
        definitions: Vec<ToolDefinition>,
        choice: ToolChoice,
        parallel: bool,
    ) -> Result<Self, ChatError> {
        let invalid = |message: String| Err(ChatError::InvalidRequest(message));
        let mut names = BTreeSet::new();
        for definition in &definitions {
            if definition.name.is_empty() {
                return invalid("tool function name must not be empty".into());
            }
            if !names.insert(definition.name.as_str()) {
                return invalid(format!("duplicate tool name: {}", definition.name));
            }
        }
        match &choice {
            ToolChoice::Required if definitions.is_empty() => {
                return invalid("required tool choice needs at least one tool definition".into());
            }
            ToolChoice::Named(name) if !names.contains(name.as_str()) => {
                return invalid(format!("tool choice references unknown tool: {name}"));
            }
            ToolChoice::Allowed { names: allowed, .. } => {
                if allowed.is_empty() {
                    return invalid("allowed tool choice must contain at least one tool".into());
                }
                let mut seen = BTreeSet::new();
                for name in allowed {
                    if !seen.insert(name.as_str()) {
                        return invalid(format!("duplicate allowed tool name: {name}"));
                    }
                    if !names.contains(name.as_str()) {
                        return invalid(format!("tool choice references unknown tool: {name}"));
                    }
                }
            }
            _ => {}
        }
        Ok(Self {
            definitions,
            choice,
            parallel,
        })
    }

    pub fn none() -> Self {
        Self {
            definitions: Vec::new(),
            choice: ToolChoice::None,
            parallel: false,
        }
    }

    pub fn definitions(&self) -> &[ToolDefinition] {
        &self.definitions
    }

    pub fn choice(&self) -> &ToolChoice {
        &self.choice
    }

    pub fn parallel(&self) -> bool {
        self.parallel
    }

    /// Whether the model may call a tool for this request.
    pub fn enabled(&self) -> bool {
        !self.definitions.is_empty() && self.choice != ToolChoice::None
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum OutputFormat {
    Text,
    JsonObject,
    /// Output constrained by a schema, best effort: exactly where the grammar
    /// can express the schema, loosened and reported where it cannot.
    JsonSchema {
        name: String,
        schema: JsonSchema,
    },
    /// A caller-supplied GBNF grammar.
    Grammar(String),
}

/// Everything that determines the rendered prompt. Counting, template
/// application and generation take exactly this value.
#[derive(Clone, Debug, PartialEq)]
pub struct ChatInput {
    pub conversation: Conversation,
    pub tools: Tools,
    pub reasoning: ReasoningIntent,
    pub output: OutputFormat,
    /// Caller template arguments (`chat_template_kwargs`).
    pub template_arguments: Map<String, Value>,
}

/// Rendered template input and the images its media markers stand for, in
/// prompt order.
pub struct RenderedInput {
    pub request: ChatRequest,
    pub images: Vec<ImageInput>,
}

impl ChatInput {
    /// Whether this conversation attaches at least one real image.
    fn has_images(&self) -> bool {
        self.conversation.entries().iter().any(|entry| match entry {
            Entry::User(parts) => parts.iter().any(|part| matches!(part, UserPart::Image(_))),
            Entry::Assistant(turn) => turn.tool_calls.iter().any(|exchange| {
                exchange
                    .result
                    .iter()
                    .any(|part| matches!(part, ToolResultPart::Image(_)))
            }),
        })
    }

    /// Whether `needle` occurs anywhere in the textual inputs of this request
    /// or in `placeholder`.
    fn contains_text(&self, placeholder: &str, needle: &str) -> bool {
        fn json_contains(value: &Value, needle: &str) -> bool {
            match value {
                Value::String(s) => s.contains(needle),
                Value::Array(items) => items.iter().any(|item| json_contains(item, needle)),
                Value::Object(map) => map
                    .iter()
                    .any(|(k, v)| k.contains(needle) || json_contains(v, needle)),
                _ => false,
            }
        }
        if placeholder.contains(needle)
            || self
                .conversation
                .system()
                .is_some_and(|s| s.contains(needle))
        {
            return true;
        }
        for entry in self.conversation.entries() {
            match entry {
                Entry::User(parts) => {
                    if parts
                        .iter()
                        .any(|part| matches!(part, UserPart::Text(text) if text.contains(needle)))
                    {
                        return true;
                    }
                }
                Entry::Assistant(turn) => {
                    if turn.reasoning.as_deref().is_some_and(|s| s.contains(needle))
                        || turn.text.as_deref().is_some_and(|s| s.contains(needle))
                    {
                        return true;
                    }
                    for exchange in &turn.tool_calls {
                        if exchange.call.id.contains(needle)
                            || exchange.call.name.contains(needle)
                            || exchange
                                .call
                                .arguments
                                .iter()
                                .any(|(k, v)| k.contains(needle) || json_contains(v, needle))
                            || exchange.result.iter().any(
                                |part| matches!(part, ToolResultPart::Text(text) if text.contains(needle)),
                            )
                        {
                            return true;
                        }
                    }
                }
            }
        }
        for tool in self.tools.definitions() {
            if tool.name.contains(needle)
                || tool
                    .description
                    .as_deref()
                    .is_some_and(|s| s.contains(needle))
                || tool
                    .parameters
                    .source()
                    .iter()
                    .any(|(k, v)| k.contains(needle) || json_contains(v, needle))
            {
                return true;
            }
        }
        match &self.output {
            OutputFormat::Text | OutputFormat::JsonObject => {}
            OutputFormat::JsonSchema { name, schema } => {
                if name.contains(needle)
                    || schema
                        .source()
                        .iter()
                        .any(|(k, v)| k.contains(needle) || json_contains(v, needle))
                {
                    return true;
                }
            }
            OutputFormat::Grammar(grammar) => {
                if grammar.contains(needle) {
                    return true;
                }
            }
        }
        self.template_arguments
            .iter()
            .any(|(k, v)| k.contains(needle) || json_contains(v, needle))
    }

    /// Pick a pure-ASCII sentinel absent from every string in this request and
    /// from `placeholder` itself, safe across Jinja `.strip()`, `tojson`, NFC,
    /// and Metaspace normalization.
    fn unique_media_sentinel(&self, placeholder: &str) -> String {
        for counter in 0u64.. {
            let candidate = format!("MAGNITUDE_MEDIA_MARKER_{counter}");
            if !self.contains_text(placeholder, &candidate) {
                return candidate;
            }
        }
        unreachable!("u64 sentinel space is inexhaustible")
    }

    /// Render into the template-level request. Attached images become an
    /// unforgeable out-of-band sentinel mapped back to the model's media
    /// placeholder during tokenization; a model without a placeholder rejects
    /// image input.
    pub fn render(
        &self,
        now: i64,
        media_placeholder: Option<&str>,
    ) -> Result<RenderedInput, ChatError> {
        let media_marker = if self.has_images() {
            let placeholder = media_placeholder.ok_or_else(|| {
                ChatError::InvalidRequest("the loaded model takes no image input".into())
            })?;
            Some(MediaMarker {
                sentinel: self.unique_media_sentinel(placeholder),
                placeholder: placeholder.to_owned(),
            })
        } else {
            None
        };
        let mut images = Vec::new();
        let mut media = |image: &ImageInput| -> Result<Value, ChatError> {
            let marker = media_marker
                .as_ref()
                .expect("media_marker is initialized whenever conversation contains images");
            images.push(image.clone());
            Ok(json!({"type": "media_marker", "text": marker.sentinel}))
        };
        let mut messages = Vec::new();
        if let Some(system) = self.conversation.system() {
            messages.push(json!({"role": "system", "content": system}));
        }
        for entry in self.conversation.entries() {
            match entry {
                Entry::User(parts) => {
                    let parts = parts
                        .iter()
                        .map(|part| match part {
                            UserPart::Text(text) => Ok(json!({"type": "text", "text": text})),
                            UserPart::Image(image) => media(image),
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    messages.push(json!({"role": "user", "content": content(parts)}));
                }
                Entry::Assistant(turn) => {
                    let mut message = json!({"role": "assistant", "content": turn.text});
                    if let Some(reasoning) = &turn.reasoning {
                        message["reasoning_content"] = json!(reasoning);
                    }
                    if !turn.tool_calls.is_empty() {
                        message["tool_calls"] = turn
                            .tool_calls
                            .iter()
                            .map(|exchange| {
                                json!({"id": exchange.call.id, "type": "function", "function": {
                                    "name": exchange.call.name,
                                    "arguments": exchange.call.arguments,
                                }})
                            })
                            .collect();
                    }
                    messages.push(message);
                    for exchange in &turn.tool_calls {
                        let parts = exchange
                            .result
                            .iter()
                            .map(|part| match part {
                                ToolResultPart::Text(text) => {
                                    Ok(json!({"type": "text", "text": text}))
                                }
                                ToolResultPart::Image(image) => media(image),
                            })
                            .collect::<Result<Vec<_>, _>>()?;
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": exchange.call.id,
                            "content": content(parts),
                        }));
                    }
                }
            }
        }
        let mut request = ChatRequest::new(messages, now);
        request.media_marker = media_marker;
        request.tools = self
            .tools
            .definitions()
            .iter()
            .map(|tool| {
                let mut function =
                    json!({"name": tool.name, "parameters": tool.parameters.source()});
                if let Some(description) = &tool.description {
                    function["description"] = json!(description);
                }
                json!({"type": "function", "function": function})
            })
            .collect();
        request.tool_choice = self.tools.choice().clone();
        request.parallel_tool_calls = self.tools.parallel();
        request.template_arguments = self.template_arguments.clone();
        request.reasoning = self.reasoning.clone();
        match &self.output {
            OutputFormat::Text => {}
            // JSON mode promises a JSON object. The template treats an empty
            // schema as no output format, so the object shape is explicit.
            OutputFormat::JsonObject => request.json_schema = Some(json!({"type": "object"})),
            OutputFormat::JsonSchema { schema, .. } => {
                request.json_schema = Some(Value::Object(schema.source().clone()))
            }
            OutputFormat::Grammar(grammar) => request.grammar = Some(grammar.clone()),
        }
        Ok(RenderedInput { request, images })
    }
}

/// Text-only content renders as a string; mixed or media content as parts.
fn content(parts: Vec<Value>) -> Value {
    match parts.as_slice() {
        [] => json!(""),
        [single] if single["type"] == "text" => single["text"].clone(),
        _ => Value::Array(parts),
    }
}

/// Numerical sampling controls; the engine validates their ranges.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SamplingControls {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

/// Whether the request's prompt may reuse and publish retained prefix state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PromptCache {
    /// Shared with requests of the same `partition` alone (a `cache_salt`),
    /// or with every unpartitioned request when `None`.
    Allowed {
        partition: Option<String>,
    },
    Disabled,
}

#[derive(Clone, Debug, PartialEq)]
pub struct GenerationControls {
    /// `None` generates until the served context is exhausted.
    pub max_output_tokens: Option<NonZeroU32>,
    pub sampling: SamplingControls,
    pub stops: Vec<String>,
    pub end_of_generation: magnitude_generation::EndOfGeneration,
    /// Hard cap on reasoning tokens, enforced by forcing reasoning closure.
    pub reasoning_budget: Option<NonZeroU32>,
    /// Tokens the request never selects, in addition to the tokenizer's own.
    pub suppressed_tokens: BTreeSet<magnitude_generation::TokenId>,
    pub prompt_cache: PromptCache,
    /// Optional verified & integrity-pinned MongrelKV binary page injection payload.
    pub mongrel_kv: Option<magnitude_generation::VerifiedMongrelKvPayload>,
}

/// A generation request: the rendered input plus how to generate from it.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationRequest {
    pub input: ChatInput,
    pub controls: GenerationControls,
}
