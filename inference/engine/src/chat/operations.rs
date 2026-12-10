//! Host-only chat operations over a model's [`HostArtifacts`] (integration
//! spec §8.5): request preparation, token counting, template application and
//! model properties. None of them leases an instance or loads a model, and all
//! of them render and tokenize exactly as generation does, so counts agree
//! with generation.
use crate::error::RequestError;
use crate::host::HostArtifacts;
use magnitude_chat::{
    reasoning::ReasoningProfile, request::RenderedInput, ChatError, ChatInput, PreparedChat,
    TemplateSelection,
};
use magnitude_family_contracts::PreparedModelInput;
use std::{collections::BTreeMap, time::SystemTime};

/// Which context bound input preparation checks against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputBound {
    /// The served context: requests that will generate.
    Served,
    /// The artifact's declared capability: host-only sizing, which never
    /// enlarges the served bound.
    Declared,
}

/// A request rendered, tokenized and interpreted by the model's family.
pub struct PreparedInput {
    pub chat: PreparedChat,
    pub input: PreparedModelInput,
    /// Input rows where a request that will generate retains prefix states
    /// for later requests, ascending: where requests differing only in the
    /// last message's content diverge from it (see
    /// [`PreparedChat::last_message_boundary`]), and where the
    /// conversation's next turn does (see
    /// [`PreparedChat::next_turn_boundary`]). Host-only sizing
    /// ([`InputBound::Declared`]) retains nothing and has none.
    pub cache_points: Vec<usize>,
    /// The input row opening the latest user turn, when distinct or present
    /// inside the prompt, so multi-step tool loops keep that pre-loop
    /// fallback checkpoint spared.
    pub user_branch: Option<usize>,
}

fn now() -> i64 {
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs() as i64)
}

fn input_error(error: RequestError) -> ChatError {
    match error {
        RequestError::InvalidRequest { reason } => ChatError::InvalidRequest(reason),
        other => ChatError::Internal(other.to_string()),
    }
}

/// Render `input` for the model and prepare its numerical input.
pub fn prepare(
    host: &HostArtifacts,
    input: &ChatInput,
    bound: InputBound,
) -> Result<PreparedInput, ChatError> {
    let RenderedInput {
        request,
        images,
        audios,
    } = input.render(now(), host.media_placeholder(), host.audio_placeholder())?;
    let selection = TemplateSelection::default();
    let chat = PreparedChat::prepare(host.templates(), host.tokenizer(), &request, &selection)?;
    if let Some(constraint) = chat.constraint() {
        crate::telemetry::span_grammar(&constraint.report);
    }
    let relaxations = &chat.native().description().relaxations;
    if !relaxations.is_empty() {
        crate::telemetry::span_relaxations(relaxations);
    }
    let tokens = chat.input().tokens.clone();
    let (input, cache_points, user_branch) = match bound {
        InputBound::Served => {
            let input = host.prepare_input(tokens, &images, &audios).map_err(input_error)?;
            let map_boundary = |boundary: usize| -> Result<usize, ChatError> {
                input.prompt_position_row(boundary).ok_or_else(|| {
                    ChatError::Internal(format!(
                        "message boundary {boundary} exceeds prepared source boundaries"
                    ))
                })
            };
            let last_is_user = request
                .messages
                .last()
                .and_then(|m| m.get("role"))
                .and_then(|r| r.as_str())
                == Some("user");
            let last_boundary = chat.last_message_boundary(host.templates(), &request, &selection);
            let user_boundary = if last_is_user {
                last_boundary
            } else {
                chat.last_user_turn_boundary(host.templates(), &request, &selection)
            };
            let next_boundary = chat.next_turn_boundary(host.templates(), &request, &selection);
            let user_branch = user_boundary.map(map_boundary).transpose()?;
            let mut cache_points = [last_boundary, user_boundary, next_boundary]
                .into_iter()
                .flatten()
                .map(map_boundary)
                .collect::<Result<Vec<_>, _>>()?;
            cache_points.sort_unstable();
            cache_points.dedup();
            (input, cache_points, user_branch)
        }
        InputBound::Declared => (
            host.prepare_count_input(tokens, &images, &audios).map_err(input_error)?,
            Vec::new(),
            None,
        ),
    };
    Ok(PreparedInput {
        chat,
        input,
        cache_points,
        user_branch,
    })
}

/// The model input tokens a request occupies, including expanded media.
pub fn count_tokens(host: &HostArtifacts, input: &ChatInput) -> Result<u64, ChatError> {
    let prepared = prepare(host, input, InputBound::Declared)?;
    Ok(prepared.input.tokens().len() as u64)
}

/// The prompt and output constraints a request prepares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AppliedTemplate {
    pub prompt: String,
    pub generation_prompt: String,
    pub grammar: String,
    pub preserved_tokens: Vec<String>,
    pub additional_stops: Vec<String>,
    pub supports_thinking: bool,
    pub thinking_start_tag: Option<String>,
    pub thinking_end_tag: Option<String>,
    pub template_fingerprint: String,
}

pub fn apply_template(host: &HostArtifacts, input: &ChatInput) -> Result<AppliedTemplate, ChatError> {
    let prepared = prepare(host, input, InputBound::Declared)?;
    let description = prepared.chat.native().description();
    let fingerprint = host.template_inspection().fingerprint.clone();
    let nonempty = |value: &str| (!value.is_empty()).then(|| value.to_owned());
    Ok(AppliedTemplate {
        prompt: description.prompt.clone(),
        generation_prompt: description.generation_prefix.clone(),
        grammar: prepared
            .chat
            .constraint()
            .map_or_else(String::new, |source| source.gbnf.clone()),
        preserved_tokens: description.preserved_tokens.clone(),
        additional_stops: description.additional_stops.clone(),
        supports_thinking: description.supports_thinking,
        thinking_start_tag: nonempty(&description.thinking_start),
        thinking_end_tag: description
            .thinking_ends
            .first()
            .and_then(|end| nonempty(end)),
        template_fingerprint: fingerprint,
    })
}

/// Model facts the service reports without loading the model.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelProperties {
    /// The GGUF the model was opened from (the first shard of a split GGUF).
    pub model_path: std::path::PathBuf,
    /// Bytes across every shard.
    pub model_size_bytes: u64,
    pub name: Option<String>,
    pub architecture: Option<String>,
    /// The served context bound.
    pub context_tokens: u64,
    /// The artifact's declared context capability.
    pub training_context_tokens: u64,
    pub vision: bool,
    pub audio: bool,
    pub chat_template: String,
    pub template_fingerprint: String,
    /// The native template's capability flags.
    pub template_capabilities: BTreeMap<String, bool>,
    /// A required tool call prepares with tool-call constraints.
    pub tools: bool,
    /// A JSON-schema request prepares with output constraints.
    pub structured_output: bool,
    pub reasoning: ReasoningProfile,
}

pub fn model_properties(host: &HostArtifacts) -> Result<ModelProperties, ChatError> {
    let inspection = host.template_inspection().clone();
    Ok(ModelProperties {
        model_path: host.model_path().to_path_buf(),
        model_size_bytes: host.model_size_bytes(),
        name: host.model_name().map(str::to_owned),
        architecture: host.model_architecture().map(str::to_owned),
        context_tokens: host.definition().decoder.context_limit,
        training_context_tokens: host.declared_context_limit(),
        vision: host.media_placeholder().is_some(),
        audio: host.audio_placeholder().is_some(),
        chat_template: host.templates().default_source().to_owned(),
        template_fingerprint: inspection.fingerprint,
        template_capabilities: host
            .templates()
            .capabilities()
            .map_err(ChatError::Internal)?,
        tools: inspection.tools,
        structured_output: inspection.structured_output,
        reasoning: inspection.reasoning,
    })
}
