//! Experimental chunked realtime audio over WebSocket.
//!
//! This is deliberately a narrow experimental protocol, not an OpenAI
//! Realtime implementation: each input message is one complete WAV chunk.
//! Chunks are transcribed concurrently and their token deltas stream back as
//! they are published. The same connection can submit text for synthesized
//! speech; Soprano emits its complete utterance as one audio event because its
//! Vocos decoder is whole-utterance by design. Work items can be cancelled
//! best-effort by item or all at once.

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::response::Response;
use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use magnitude_chat::output::OutputEvent;
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use std::collections::HashMap;

use crate::chat::{
    self, ChatCompletionRequest, ChatContentPartRequest, ChatContentRequest, ChatMessageRequest,
    InputAudioRequest,
};
use crate::{GenerationEvent, Serving};

const MAX_ACTIVE_WORK: usize = 4;

#[derive(Debug, Deserialize)]
pub struct RealtimeQuery {
    model: Option<String>,
    tts_model: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ClientEvent {
    /// One complete WAV chunk in base64. Chunking is the realtime boundary:
    /// the server does not reinterpret compressed or partial WAV frames.
    AudioChunk {
        data: String,
        format: String,
        model: Option<String>,
    },
    /// Synthesize one text utterance through a codec-token model.
    Speak {
        text: String,
        model: Option<String>,
    },
    /// Best-effort cancellation of one work item, or of every active item when
    /// `item` is absent. Events already queued by a finished item may still be
    /// delivered before its terminal event.
    Cancel { item: Option<u64> },
    Close,
}

enum WorkEvent {
    Event(Value),
    Finished(u64),
}

pub async fn audio_realtime_websocket(
    State(state): State<Serving>,
    Query(query): Query<RealtimeQuery>,
    upgrade: WebSocketUpgrade,
) -> Response {
    upgrade.on_upgrade(move |socket| serve(socket, state, query))
}

async fn send_json(
    socket: &mut futures_util::stream::SplitSink<WebSocket, Message>,
    value: Value,
) -> bool {
    socket
        .send(Message::Text(value.to_string().into()))
        .await
        .is_ok()
}

async fn serve(socket: WebSocket, state: Serving, query: RealtimeQuery) {
    let (mut writer, mut reader) = socket.split();
    let (events, mut receiver) = mpsc::channel::<WorkEvent>(64);
    let mut active = 0usize;
    let mut next_item = 1u64;
    let mut handles: HashMap<u64, JoinHandle<()>> = HashMap::new();
    if query.model.as_deref().is_none_or(str::is_empty) {
        let _ = send_json(
            &mut writer,
            json!({
                "type": "error",
                "error": "model query parameter is required",
            }),
        )
        .await;
        return;
    }
    let asr_model = query.model.unwrap_or_default();
    let tts_model = query.tts_model.unwrap_or_else(|| asr_model.clone());
    if !send_json(
        &mut writer,
        json!({
            "type": "session_started",
            "protocol": "magnitude.experimental.audio_realtime.v1",
            "max_active_work": MAX_ACTIVE_WORK,
        }),
    )
    .await
    {
        return;
    }
    loop {
        tokio::select! {
            frame = reader.next() => {
                let frame = match frame {
                    Some(Ok(frame)) => frame,
                    Some(Err(_)) | None => break,
                };
                match frame {
                    Message::Text(text) => {
                        let event = match serde_json::from_str::<ClientEvent>(&text) {
                            Ok(event) => event,
                            Err(error) => {
                                if !send_json(&mut writer, json!({
                                    "type": "error",
                                    "error": format!("invalid realtime event JSON: {error}"),
                                })).await {
                                    break;
                                }
                                continue;
                            }
                        };
                        if matches!(event, ClientEvent::Close) {
                            break;
                        }
                        if let ClientEvent::Cancel { item } = event {
                            let response = if let Some(item) = item {
                                if let Some(handle) = handles.remove(&item) {
                                    handle.abort();
                                    active = active.saturating_sub(1);
                                    json!({
                                        "type": "work_cancelled",
                                        "item": item,
                                    })
                                } else {
                                    json!({
                                        "type": "error",
                                        "error": "realtime work item is not active",
                                        "item": item,
                                    })
                                }
                            } else {
                                let count = handles.len();
                                for (_, handle) in handles.drain() {
                                    handle.abort();
                                }
                                active = 0;
                                json!({
                                    "type": "work_cancelled",
                                    "all": true,
                                    "cancelled": count,
                                })
                            };
                            if !send_json(&mut writer, response).await {
                                break;
                            }
                            continue;
                        }
                        if active >= MAX_ACTIVE_WORK {
                            if !send_json(&mut writer, json!({
                                "type": "error",
                                "error": "too much active realtime audio work",
                                "max_active_work": MAX_ACTIVE_WORK,
                            })).await {
                                break;
                            }
                            continue;
                        }
                        let id = next_item;
                        next_item += 1;
                        active += 1;
                        let handle = match event {
                            ClientEvent::AudioChunk { data, format, model } => {
                                let model = model.unwrap_or_else(|| asr_model.clone());
                                tokio::spawn(transcribe_chunk(
                                    state.clone(),
                                    model,
                                    id,
                                    data,
                                    format,
                                    events.clone(),
                                ))
                            }
                            ClientEvent::Speak { text, model } => {
                                let model = model.unwrap_or_else(|| tts_model.clone());
                                tokio::spawn(speak_text(
                                    state.clone(),
                                    model,
                                    id,
                                    text,
                                    events.clone(),
                                ))
                            }
                            ClientEvent::Cancel { .. } | ClientEvent::Close => unreachable!(),
                        };
                        handles.insert(id, handle);
                    }
                    Message::Binary(_) => {
                        if !send_json(&mut writer, json!({
                            "type": "error",
                            "error": "binary frames are not WAV chunks; send JSON audio_chunk events with base64 wav data",
                        })).await {
                            break;
                        }
                    }
                    Message::Close(_) => break,
                    Message::Ping(_) | Message::Pong(_) => {}
                }
            }
            work = receiver.recv() => {
                match work {
                    Some(WorkEvent::Event(event)) => {
                        if !send_json(&mut writer, event).await {
                            break;
                        }
                    }
                    Some(WorkEvent::Finished(item)) => {
                        if handles.remove(&item).is_some() {
                            active = active.saturating_sub(1);
                        }
                    }
                    None => break,
                }
            }
        }
    }
    for (_, handle) in handles {
        handle.abort();
    }
}

fn completion_request(
    model: String,
    content: ChatContentRequest,
    max_tokens: u32,
) -> ChatCompletionRequest {
    ChatCompletionRequest {
        model: Some(model),
        messages: vec![ChatMessageRequest::User { content }],
        max_tokens: Some(max_tokens),
        max_completion_tokens: None,
        temperature: Some(0.0),
        top_p: None,
        top_k: None,
        min_p: None,
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        seed: None,
        n: 1,
        tools: None,
        tool_choice: None,
        parallel_tool_calls: None,
        store: None,
        reasoning: None,
        reasoning_effort: None,
        enable_thinking: None,
        thinking_budget_tokens: None,
        response_format: None,
        chat_template_kwargs: None,
        stop: None,
        stream: false,
        stream_options: None,
        cache_prompt: false,
        cache_salt: None,
        ignore_eos: false,
        timings_per_token: false,
    }
}

async fn start_generation(
    state: &Serving,
    model: String,
    content: ChatContentRequest,
    max_tokens: u32,
) -> Result<crate::GenerationStream, String> {
    let adapted = chat::adapt_request(completion_request(model, content, max_tokens))
        .map_err(|error| error.body.message)?;
    let invocation = state
        .models
        .invoke(&adapted.model, None)
        .await
        .map_err(|error| format!("{error:?}"))?;
    Ok(invocation.generate(adapted.request))
}

async fn send_work(events: &mpsc::Sender<WorkEvent>, value: Value) -> bool {
    events.send(WorkEvent::Event(value)).await.is_ok()
}

async fn transcribe_chunk(
    state: Serving,
    model: String,
    chunk: u64,
    data: String,
    format: String,
    events: mpsc::Sender<WorkEvent>,
) {
    let _ = send_work(
        &events,
        json!({
            "type": "transcription_started",
            "chunk": chunk,
        }),
    )
    .await;
    let content = ChatContentRequest::Parts(vec![ChatContentPartRequest::InputAudio {
        input_audio: InputAudioRequest { data, format },
    }]);
    let mut stream = match start_generation(&state, model, content, 256).await {
        Ok(stream) => stream,
        Err(error) => {
            let _ = send_work(
                &events,
                json!({
                    "type": "transcription_error",
                    "chunk": chunk,
                    "error": error,
                }),
            )
            .await;
            let _ = events.send(WorkEvent::Finished(chunk)).await;
            return;
        }
    };
    let mut transcript = String::new();
    while let Some(event) = stream.next().await {
        match event {
            GenerationEvent::Output {
                event: OutputEvent::TextDelta(delta),
                ..
            } => {
                transcript.push_str(&delta);
                if !send_work(
                    &events,
                    json!({
                        "type": "transcription_delta",
                        "chunk": chunk,
                        "text": delta,
                    }),
                )
                .await
                {
                    break;
                }
            }
            GenerationEvent::Completed(completion) => {
                let _ = send_work(
                    &events,
                    json!({
                        "type": "transcription_completed",
                        "chunk": chunk,
                        "text": transcript,
                        "input_tokens": completion.usage.input_tokens,
                        "output_tokens": completion.usage.output_tokens,
                        "prompt_ms": completion.timings.prompt_ms,
                        "decode_ms": completion.timings.decode_ms,
                        "time_to_first_token_ms": completion.timings.time_to_first_token_ms,
                    }),
                )
                .await;
                break;
            }
            GenerationEvent::Failed(error) => {
                let _ = send_work(
                    &events,
                    json!({
                        "type": "transcription_error",
                        "chunk": chunk,
                        "error": error.to_string(),
                    }),
                )
                .await;
                break;
            }
            GenerationEvent::Progress(_) | GenerationEvent::Admitted { .. } => {}
            GenerationEvent::Output { .. } | GenerationEvent::Audio { .. } => {}
        }
    }
    let _ = events.send(WorkEvent::Finished(chunk)).await;
}

async fn speak_text(
    state: Serving,
    model: String,
    item: u64,
    text: String,
    events: mpsc::Sender<WorkEvent>,
) {
    let _ = send_work(
        &events,
        json!({
            "type": "speech_started",
            "item": item,
        }),
    )
    .await;
    if text.is_empty() {
        let _ = send_work(
            &events,
            json!({
                "type": "speech_error",
                "item": item,
                "error": "speak text must not be empty",
            }),
        )
        .await;
        let _ = events.send(WorkEvent::Finished(item)).await;
        return;
    }
    let mut stream =
        match start_generation(&state, model, ChatContentRequest::Text(text), 1024).await {
            Ok(stream) => stream,
            Err(error) => {
                let _ = send_work(
                    &events,
                    json!({
                        "type": "speech_error",
                        "item": item,
                        "error": error,
                    }),
                )
                .await;
                let _ = events.send(WorkEvent::Finished(item)).await;
                return;
            }
        };
    let mut audio_events = 0u64;
    while let Some(event) = stream.next().await {
        match event {
            GenerationEvent::Audio { wav } => {
                audio_events += 1;
                if !send_work(
                    &events,
                    json!({
                        "type": "speech_audio",
                        "item": item,
                        "data": base64::engine::general_purpose::STANDARD.encode(wav),
                        "format": "wav",
                        "sample_rate": 32000,
                    }),
                )
                .await
                {
                    break;
                }
            }
            GenerationEvent::Completed(completion) => {
                let _ = send_work(
                    &events,
                    json!({
                        "type": "speech_completed",
                        "item": item,
                        "audio_events": audio_events,
                        "input_tokens": completion.usage.input_tokens,
                        "output_tokens": completion.usage.output_tokens,
                        "prompt_ms": completion.timings.prompt_ms,
                        "decode_ms": completion.timings.decode_ms,
                        "time_to_first_token_ms": completion.timings.time_to_first_token_ms,
                    }),
                )
                .await;
                break;
            }
            GenerationEvent::Failed(error) => {
                let _ = send_work(
                    &events,
                    json!({
                        "type": "speech_error",
                        "item": item,
                        "error": error.to_string(),
                    }),
                )
                .await;
                break;
            }
            GenerationEvent::Progress(_)
            | GenerationEvent::Admitted { .. }
            | GenerationEvent::Output { .. } => {}
        }
    }
    let _ = events.send(WorkEvent::Finished(item)).await;
}
