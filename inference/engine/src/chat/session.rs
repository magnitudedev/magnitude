//! One chat generation on the host: prepare the request against the model's
//! host artifacts, admit it to the numerical worker, parse accepted tokens
//! into the semantic output stream, and report exactly one terminal outcome.
//! Dropping the event receiver cancels the request.
use super::operations::{prepare, InputBound, PreparedInput};
use crate::error::RequestError;
use crate::host::HostArtifacts;
use crate::invocation::Invocation;
use crate::worker::{protocol::RequestState, RequestEvent, RequestOptions};
use magnitude_chat::{
    conformance::OutputSchemas,
    generation::{generation_options, ModelLimits},
    output::{
        tool_call_id, Completion, GenerationTimings, OutputEvent, Progress, Termination,
        TimingSnapshot, TokenLogprob, TokenLogprobs, TokenUsage,
    },
    request::PromptCache,
    ByteBpeTokenizer, ChatError, Event, FinishReason, GenerationRequest, SpecialTokens,
    TerminalCause, TokenChatStream, TokenId,
};
use magnitude_generation::SelectionLogprobs;
use magnitude_scheduler::prefix_cache::PrefixRetention;
use std::{
    collections::BTreeMap,
    time::{Duration, Instant},
};
use tokio::sync::mpsc;

/// Per-request host bounds chosen by the serving composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionLimits {
    /// Output batches buffered for one request on each side of the worker.
    pub output_capacity: usize,
    /// Bound on parsed output bytes per request.
    pub max_output_bytes: usize,
}

/// Why a generation did not complete.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SessionError {
    /// The request could not be prepared for the model.
    Chat(ChatError),
    /// The engine refused or ended the request.
    Request(RequestError),
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Chat(error) => error.fmt(formatter),
            Self::Request(error) => error.fmt(formatter),
        }
    }
}

impl std::error::Error for SessionError {}

/// A generation's lifecycle. `Admitted` precedes all output; exactly one of
/// `Completed` and `Failed` is last.
#[derive(Debug)]
pub enum SessionEvent {
    Progress(Progress),
    Admitted {
        prompt_tokens: u64,
    },
    Output {
        event: OutputEvent,
        snapshot: Option<TimingSnapshot>,
    },
    Completed(Completion),
    Failed(SessionError),
}

/// How often scheduling progress is sampled before the first output token.
const PROGRESS_INTERVAL: Duration = Duration::from_millis(200);

/// The consumer is gone; the request is abandoned (cancelled on drop).
struct Abandoned;

struct Events {
    sender: mpsc::Sender<SessionEvent>,
}

impl Events {
    async fn send(&self, event: SessionEvent) -> Result<(), Abandoned> {
        self.sender.send(event).await.map_err(|_| Abandoned)
    }
}

/// Run one generation, publishing its lifecycle to `events`.
pub async fn generate(
    invocation: Invocation,
    request: GenerationRequest,
    limits: SessionLimits,
    events: mpsc::Sender<SessionEvent>,
) {
    let events = Events { sender: events };
    tokio::select! {
        biased;
        () = events.sender.closed() => {}
        _ = run(invocation, request, limits, &events) => {}
    }
}

async fn run(
    invocation: Invocation,
    request: GenerationRequest,
    limits: SessionLimits,
    events: &Events,
) -> Result<(), Abandoned> {
    let Invocation { host, engine, release } = invocation;
    let started = Instant::now();
    events.send(SessionEvent::Progress(Progress::Preparing)).await?;
    let prepared = {
        let host = host.clone();
        let input = request.input.clone();
        magnitude_service_utils::blocking::run(move || prepare(&host, &input, InputBound::Served)).await
    };
    let PreparedInput {
        chat,
        input,
        cache_points,
        user_branch,
    } = match prepared {
        Ok(prepared) => prepared,
        Err(error) => return events.send(SessionEvent::Failed(SessionError::Chat(error))).await,
    };
    let ready = engine.ready_info();
    let model_limits = ModelLimits {
        context_tokens: host.definition().decoder.context_limit as usize,
        vocabulary: host.definition().decoder.active_vocabulary() as usize,
        output_capacity: limits.output_capacity,
        forced_quantum: 0,
        method: ready.model.method.policy(),
        logprobs: ready.logprobs,
    };
    let prompt_tokens = input.tokens().len();
    let prepared = generation_options(
        &chat,
        prompt_tokens,
        &request.controls,
        host.tokenizer(),
        &model_limits,
    )
    .and_then(|options| {
        let parser = TokenChatStream::new(
            &chat,
            host.tokenizer(),
            request.controls.stops.clone(),
            limits.max_output_bytes,
        )
        .map_err(ChatError::Internal)?;
        Ok((options, parser))
    });
    let (options, mut parser) = match prepared {
        Ok(prepared) => prepared,
        Err(error) => return events.send(SessionEvent::Failed(SessionError::Chat(error))).await,
    };
    // Prompt formatting and tokenization finished; any remaining wait before
    // `Admitted` is awaiting worker admission / residency rather than prompt
    // preparation.
    events.send(SessionEvent::Progress(Progress::Queued)).await?;
    // Answered once it began: one that cannot begin is refused, before
    // anything of it is answered.
    let admission = engine.admit_with_lease(RequestOptions {
        input,
        options,
        constraint: chat.input().constraint.clone(),
        retention: match request.controls.prompt_cache {
            PromptCache::Allowed { partition } => PrefixRetention::Retain {
                cache_points,
                user_branch,
                partition,
            },
            PromptCache::Disabled => PrefixRetention::Transient,
        },
        output_capacity: limits.output_capacity,
    }, release).await;
    let mut admitted = match admission {
        Ok(admitted) => admitted,
        Err(error) => {
            return events
                .send(SessionEvent::Failed(SessionError::Request(error)))
                .await
        }
    };
    let admitted_at = Instant::now();
    events
        .send(SessionEvent::Admitted {
            prompt_tokens: prompt_tokens as u64,
        })
        .await?;

    let mut clock = Clock {
        started,
        admitted: admitted_at,
        first_output: None,
        prompt_tokens: prompt_tokens as u64,
        generated: 0,
        parser: Duration::ZERO,
    };
    let mut semantics = Semantics::new(OutputSchemas::new(&request.input, &chat));
    let mut prefill_reported = None;
    loop {
        let event = if clock.first_output.is_none() {
            let received = tokio::time::timeout(PROGRESS_INTERVAL, admitted.receive()).await;
            match received {
                Ok(event) => event,
                Err(_) => {
                    if let Some(progress) = admitted.status().await {
                        let completed = progress.resident_tokens.min(progress.prompt_tokens);
                        let running = matches!(
                            progress.state,
                            RequestState::Runnable | RequestState::AwaitingCompletion
                        );
                        if running && prefill_reported != Some(completed) {
                            prefill_reported = Some(completed);
                            events
                                .send(SessionEvent::Progress(Progress::Prefill {
                                    completed_tokens: completed as u64,
                                    total_tokens: progress.prompt_tokens as u64,
                                    cached_tokens: progress.cached_tokens as u64,
                                }))
                                .await?;
                        }
                    }
                    continue;
                }
            }
        } else {
            admitted.receive().await
        };
        let Some(event) = event else {
            return events
                .send(SessionEvent::Failed(SessionError::Request(
                    RequestError::WorkerLost {
                        reason: "the request stream ended without a terminal outcome".into(),
                    },
                )))
                .await;
        };
        match event {
            RequestEvent::Output(tokens) => {
                let mut produced = Vec::new();
                if clock.first_output.is_none() {
                    clock.first_output = Some(Instant::now());
                    events.send(SessionEvent::Progress(Progress::Generating)).await?;
                    produced.push(OutputEvent::Started);
                }
                let mut stopped = false;
                for token in &tokens {
                    clock.generated += 1;
                    if let (Some(top), Some(logprobs)) = (request.controls.logprobs, &token.logprobs) {
                        if !host.tokenizer().stop_tokens().contains(&token.token) {
                            match token_logprobs(host.tokenizer(), token.token, logprobs, top) {
                                Ok(logprobs) => produced.push(OutputEvent::Logprobs(logprobs)),
                                Err(error) => return fail_internal(events, error).await,
                            }
                        }
                    }
                    let parsing = Instant::now();
                    let parsed = parser.feed(token);
                    clock.parser += parsing.elapsed();
                    match parsed.and_then(|parsed| semantics.translate(parsed)) {
                        Ok(parsed) => produced.extend(parsed),
                        Err(error) => {
                            return fail_internal(events, error).await;
                        }
                    }
                    if parser.stopped() {
                        stopped = true;
                        break;
                    }
                }
                emit(events, produced, Some(clock.snapshot())).await?;
                if stopped {
                    // A caller or template stop string ended the output: drain
                    // the ordered stop for terminal usage.
                    let terminal = admitted.stop().await;
                    return finish(events, terminal, &mut parser, &mut semantics, &mut clock, &host)
                        .await;
                }
            }
            terminal => {
                return finish(
                    events,
                    Some(terminal),
                    &mut parser,
                    &mut semantics,
                    &mut clock,
                    &host,
                )
                .await;
            }
        }
    }
}

fn token_logprobs(
    tokenizer: &ByteBpeTokenizer,
    token: TokenId,
    logprobs: &SelectionLogprobs,
    top: usize,
) -> Result<TokenLogprobs, String> {
    let entry = |token, logprob| -> Result<TokenLogprob, String> {
        Ok(TokenLogprob {
            bytes: tokenizer.piece(token, false)?.to_vec(),
            logprob,
        })
    };
    Ok(TokenLogprobs {
        selected: entry(token, logprobs.selected)?,
        top: logprobs
            .top
            .iter()
            .take(top)
            .map(|&(token, logprob)| entry(token, logprob))
            .collect::<Result<_, _>>()?,
    })
}

async fn fail_internal(events: &Events, reason: String) -> Result<(), Abandoned> {
    events
        .send(SessionEvent::Failed(SessionError::Request(
            RequestError::Internal { reason },
        )))
        .await
}

async fn emit(
    events: &Events,
    produced: Vec<OutputEvent>,
    snapshot: Option<TimingSnapshot>,
) -> Result<(), Abandoned> {
    let last = produced.len().saturating_sub(1);
    for (index, event) in produced.into_iter().enumerate() {
        events
            .send(SessionEvent::Output {
                event,
                // Cumulative timing rides on the last event of each batch.
                snapshot: (index == last).then_some(snapshot).flatten(),
            })
            .await?;
    }
    Ok(())
}

async fn finish(
    events: &Events,
    terminal: Option<RequestEvent>,
    parser: &mut TokenChatStream<'_>,
    semantics: &mut Semantics,
    clock: &mut Clock,
    host: &HostArtifacts,
) -> Result<(), Abandoned> {
    let Some(terminal) = terminal else {
        return events
            .send(SessionEvent::Failed(SessionError::Request(
                RequestError::WorkerLost {
                    reason: "the request stream ended without a terminal outcome".into(),
                },
            )))
            .await;
    };
    let (finish, usage, timings) = match terminal {
        RequestEvent::Completed {
            finish,
            usage,
            method: _,
            timings,
        } => (finish, usage, timings),
        RequestEvent::Failed(error) => {
            return events
                .send(SessionEvent::Failed(SessionError::Request(error)))
                .await
        }
        RequestEvent::Output(_) => {
            return fail_internal(events, "output followed the terminal outcome".into()).await
        }
    };
    let mut produced = Vec::new();
    if clock.first_output.is_none() {
        clock.first_output = Some(Instant::now());
        produced.push(OutputEvent::Started);
    }
    if !parser.stopped() {
        let parsing = Instant::now();
        let parsed = parser.finish(finish);
        clock.parser += parsing.elapsed();
        match parsed.and_then(|parsed| semantics.translate(parsed)) {
            Ok(parsed) => produced.extend(parsed),
            Err(error) => return fail_internal(events, error).await,
        }
    }
    emit(events, produced, None).await?;
    let termination = termination(
        semantics.completed_calls,
        semantics.calls.len(),
        parser.matched_stop(),
        finish,
    );
    let reasoning_output_tokens = if semantics.reasoning.is_empty() {
        0
    } else {
        match host
            .tokenizer()
            .encode(&semantics.reasoning, SpecialTokens::Recognize)
        {
            Ok(tokens) => tokens.len() as u64,
            Err(error) => return fail_internal(events, error).await,
        }
    };
    let first_output = clock.first_output.expect("first output was recorded");
    events
        .send(SessionEvent::Completed(Completion {
            usage: TokenUsage {
                input_tokens: usage.prompt_tokens as u64,
                cached_input_tokens: usage.cached_tokens as u64,
                output_tokens: usage.completion_tokens as u64,
                reasoning_output_tokens,
            },
            termination,
            timings: GenerationTimings {
                prompt_ms: timings.prompt_ns as f64 / 1e6,
                decode_ms: timings.predicted_ns as f64 / 1e6,
                time_to_first_token_ms: millis(first_output - clock.started),
                sampler_ms: 0.0,
                parser_ms: millis(clock.parser),
                draft_tokens: usage.draft_n as u64,
                accepted_draft_tokens: usage.draft_n_accepted as u64,
            },
        }))
        .await
}

/// Output ends with tool calls only when every call it started completed. A
/// call cut off by a stop sequence or the output limit is incomplete: the turn
/// ended there, not with tool calls.
fn termination(
    completed_calls: usize,
    open_calls: usize,
    stop: Option<&str>,
    finish: FinishReason,
) -> Termination {
    if completed_calls > 0 && open_calls == 0 {
        Termination::ToolCalls
    } else if let Some(stop) = stop {
        Termination::StopSequence(stop.to_owned())
    } else {
        match finish {
            FinishReason::Length | FinishReason::Context => Termination::OutputLimit,
            FinishReason::Stop | FinishReason::Cancelled | FinishReason::Failed => {
                Termination::Natural
            }
        }
    }
}

fn millis(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1e3
}

/// Host-observed request timing for progressive snapshots.
struct Clock {
    started: Instant,
    admitted: Instant,
    first_output: Option<Instant>,
    prompt_tokens: u64,
    generated: u64,
    parser: Duration,
}

impl Clock {
    fn snapshot(&self) -> TimingSnapshot {
        let now = Instant::now();
        let first = self.first_output.unwrap_or(now);
        TimingSnapshot {
            cached_prompt_tokens: 0,
            prompt_tokens: self.prompt_tokens,
            generated_tokens: self.generated,
            timings: GenerationTimings {
                prompt_ms: millis(first - self.admitted),
                decode_ms: millis(now - first),
                time_to_first_token_ms: millis(first - self.started),
                sampler_ms: 0.0,
                parser_ms: millis(self.parser),
                draft_tokens: 0,
                accepted_draft_tokens: 0,
            },
        }
    }
}

/// Maps native parser events onto the semantic output stream, and checks each
/// completed value against its schema. Values are published as generated;
/// violations are reported.
struct Semantics {
    completed_calls: usize,
    reasoning: String,
    schemas: OutputSchemas,
    /// Open tool calls: name and arguments so far.
    calls: BTreeMap<u32, (String, String)>,
    /// Content, when it is JSON output with a schema.
    content: String,
}

impl Semantics {
    fn new(schemas: OutputSchemas) -> Self {
        Self {
            completed_calls: 0,
            reasoning: String::new(),
            schemas,
            calls: BTreeMap::new(),
            content: String::new(),
        }
    }

    fn translate(&mut self, events: Vec<Event>) -> Result<Vec<OutputEvent>, String> {
        let mut output = Vec::new();
        for event in events {
            match event {
                Event::Content { text } if !text.is_empty() => {
                    if self.schemas.constrains_output() {
                        self.content.push_str(&text);
                    }
                    output.push(OutputEvent::TextDelta(text));
                }
                Event::Reasoning { text } if !text.is_empty() => {
                    self.reasoning.push_str(&text);
                    output.push(OutputEvent::ReasoningDelta(text));
                }
                Event::Content { .. } | Event::Reasoning { .. } => {}
                Event::ToolStart { index, name, id } => {
                    self.calls.insert(index, (name.clone(), String::new()));
                    output.push(OutputEvent::ToolCallStarted {
                        index: index as usize,
                        id: tool_call_id(id)?,
                        name,
                    });
                }
                Event::ToolArguments { index, text } if !text.is_empty() => {
                    let (_, arguments) = self
                        .calls
                        .get_mut(&index)
                        .ok_or("tool arguments precede their call")?;
                    arguments.push_str(&text);
                    output.push(OutputEvent::ToolInputDelta {
                        index: index as usize,
                        fragment: text,
                    });
                }
                Event::ToolArguments { .. } => {}
                Event::ToolComplete { index } => {
                    let (name, arguments) = self
                        .calls
                        .remove(&index)
                        .ok_or("a tool call completed before it started")?;
                    self.completed_calls += 1;
                    crate::telemetry::span_nonconforming_output(
                        &format!("tool {name}"),
                        &self.schemas.tool_call(&name, &arguments),
                    );
                    output.push(OutputEvent::ToolCallFinished {
                        index: index as usize,
                    });
                }
                Event::Finish { cause } => {
                    // Output that stopped early is incomplete, not nonconforming.
                    // When tools are combined with a JSON output schema, a turn that
                    // emitted tool calls rather than a final JSON answer validates its
                    // calls above and leaves content empty.
                    if cause == TerminalCause::Natural
                        && self.completed_calls == 0
                        && self.calls.is_empty()
                    {
                        if let Some(conformance) = self.schemas.output(&self.content) {
                            crate::telemetry::span_nonconforming_output("output", &conformance);
                        }
                    }
                }
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generation stopped at `max_tokens` inside a call's arguments was once
    /// reported as a tool-call termination for a call that never completed.
    #[test]
    fn a_call_cut_off_inside_its_arguments_does_not_terminate_as_tool_calls() {
        for finish in [FinishReason::Length, FinishReason::Context] {
            assert_eq!(termination(0, 1, None, finish), Termination::OutputLimit);
            assert_eq!(termination(1, 1, None, finish), Termination::OutputLimit);
        }
        assert_eq!(
            termination(1, 1, Some("END"), FinishReason::Stop),
            Termination::StopSequence("END".into())
        );
    }

    #[test]
    fn completed_calls_terminate_as_tool_calls_however_generation_stopped() {
        for finish in [FinishReason::Stop, FinishReason::Length] {
            assert_eq!(termination(2, 0, None, finish), Termination::ToolCalls);
        }
        assert_eq!(
            termination(1, 0, Some("END"), FinishReason::Stop),
            Termination::ToolCalls
        );
        assert_eq!(termination(0, 0, None, FinishReason::Stop), Termination::Natural);
        assert_eq!(
            termination(0, 0, None, FinishReason::Length),
            Termination::OutputLimit
        );
    }

    #[test]
    fn semantics_tool_call_turn_with_json_schema_does_not_check_empty_content_as_output() {
        use magnitude_chat::{
            request::{
                ChatInput, Conversation, Entry, OutputFormat, ToolDefinition, Tools, UserPart,
            },
            schema::JsonSchema,
            BpeConfig, ByteBpeTokenizer, Normalization, PieceEncoding, PieceKind, PreparedChat,
            ReasoningIntent, Split, SplitBehavior, TemplateBundle, TemplateSelection,
            TemplateVariant, TokenId, ToolChoice,
        };
        use serde_json::{json, Value};
        use std::collections::BTreeSet;

        let mut bytes: Vec<u8> = (33..=126).chain(161..=172).chain(174..=255).collect();
        let mut alphabet: Vec<u32> = bytes.iter().map(|&byte| u32::from(byte)).collect();
        let mut next = 256u32;
        for byte in 0..=255u8 {
            if !bytes.contains(&byte) {
                bytes.push(byte);
                alphabet.push(next);
                next += 1;
            }
        }
        let mut pieces = vec![String::new(); 256];
        for (byte, code) in bytes.into_iter().zip(alphabet) {
            pieces[byte as usize] = char::from_u32(code).unwrap().to_string();
        }
        pieces.push("<|im_end|>".into());
        let mut kinds = vec![PieceKind::Normal; 256];
        kinds.push(PieceKind::Control);
        let tokenizer = ByteBpeTokenizer::new(BpeConfig {
            artifact_identity: "fixture".into(),
            pieces,
            kinds,
            merges: vec![],
            normalization: Normalization::None,
            splits: vec![Split {
                pattern: r".+|\s".into(),
                behavior: SplitBehavior::Isolated,
            }],
            encoding: PieceEncoding::ByteLevel,
            ignore_merges: false,
            implicit_bos: None,
            stop_tokens: BTreeSet::from([TokenId(256)]),
            suppressed_tokens: BTreeSet::new(),
        })
        .unwrap();
        let bundle = TemplateBundle::new(
            vec![TemplateVariant {
                name: "default".into(),
                source: include_str!("../../templates/tests/assets/Qwen-Qwen3-0.6B.jinja").into(),
                provenance: "test".into(),
            }],
            "default".into(),
            [("eos_token".into(), "<|im_end|>".into())].into(),
        )
        .unwrap();
        let Value::Object(tool_schema) = json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }) else {
            unreachable!()
        };
        let Value::Object(out_schema) = json!({
            "type": "object",
            "properties": {"answer": {"type": "string"}},
            "required": ["answer"]
        }) else {
            unreachable!()
        };
        let input = ChatInput {
            conversation: Conversation::new(
                None,
                vec![Entry::User(vec![UserPart::Text("Hi".into())])],
            )
            .unwrap(),
            tools: Tools::new(
                vec![ToolDefinition {
                    name: "get_weather".into(),
                    description: None,
                    parameters: JsonSchema::new(tool_schema).unwrap(),
                }],
                ToolChoice::Auto,
                true,
            )
            .unwrap(),
            reasoning: ReasoningIntent::ModelDefault,
            output: OutputFormat::JsonSchema {
                name: "answer".into(),
                schema: JsonSchema::new(out_schema).unwrap(),
            },
            template_arguments: Default::default(),
        };
        let rendered = input.render(946684800, None).unwrap();
        let prepared = PreparedChat::prepare(
            &bundle,
            &tokenizer,
            &rendered.request,
            &TemplateSelection::default(),
        )
        .unwrap();

        // Tool-call branch: completes a tool call and finishes naturally with empty content.
        let mut tool_sem = Semantics::new(OutputSchemas::new(&input, &prepared));
        let produced = tool_sem
            .translate(vec![
                Event::ToolStart {
                    index: 0,
                    name: "get_weather".into(),
                    id: None,
                },
                Event::ToolArguments {
                    index: 0,
                    text: r#"{"city":"Paris"}"#.into(),
                },
                Event::ToolComplete { index: 0 },
                Event::Finish {
                    cause: TerminalCause::Natural,
                },
            ])
            .unwrap();
        assert_eq!(tool_sem.completed_calls, 1);
        assert!(tool_sem.calls.is_empty());
        assert!(tool_sem.content.is_empty());
        assert_eq!(produced.len(), 3);

        // JSON-output branch: produces schema-valid JSON content with zero tool calls.
        let mut json_sem = Semantics::new(OutputSchemas::new(&input, &prepared));
        let produced = json_sem
            .translate(vec![
                Event::Content {
                    text: r#"{"answer":"sunny"}"#.into(),
                },
                Event::Finish {
                    cause: TerminalCause::Natural,
                },
            ])
            .unwrap();
        assert_eq!(json_sem.completed_calls, 0);
        assert_eq!(json_sem.content, r#"{"answer":"sunny"}"#);
        assert_eq!(produced.len(), 1);
    }
}
