//! Token-exact agreement with a model's own tokenizer and chat template.
//!
//! A reference holds a corpus encoded by the model's original `tokenizer.json`
//! and chat requests rendered by the model's own chat format, with their ids.
//! DeepSeek V4.1's and GLM-5.3-Flash's also hold assistant replies with tool
//! calls, as the model's own format writes them, which the engine must read
//! back.
//!
//! - DeepSeek V4.1's reference is committed and always runs:
//!   `tests/assets/deepseek41.json` beside the published GGUF's vocabulary,
//!   with the chat template the converter writes
//!   (`inference/conversion/src/magnitude_conversion/deepseek41.jinja`). It is
//!   written by `magnitude_references.deepseek41_chat` from the checkpoint's
//!   `tokenizer.json` and its encoding (`encoding/encoding.py`).
//! - Any other model's comes from `transformers` `apply_chat_template` over the
//!   GGUF's template, written by
//!   `inference/engine/chat/tests/support/tokenizer_reference.py`. GLM-5.3-Flash's
//!   is committed and always runs: `tests/assets/glm53.json` beside the
//!   vocabulary llama.cpp's converter writes from the checkpoint
//!   (`glm53.gguf.gz`), whose template it renders. Any other runs with
//!   `MAGNITUDE_TEST_GGUF=<name>.gguf.gz MAGNITUDE_TEST_REFERENCE=<name>.json
//!   cargo test -p magnitude-chat --test real_tokenizer -- --ignored`. The GGUF
//!   may be a complete file or the generator's gzipped vocabulary-only header.
use flate2::read::GzDecoder;
use magnitude_artifacts::{
    gguf::{inspect_header, read_header, Directory},
    TemplatePayload, TemplateSource, TokenizerPayload,
};
use magnitude_chat::{
    artifacts::{gguf_byte_bpe, gguf_templates},
    ByteBpeTokenizer, ChatRequest, Event, FinishReason, OutputToken, PreparedChat, SpecialTokens,
    TemplateBundle, TemplateSelection, TerminalCause, TokenChatStream, TokenId,
};
use magnitude_grammar::{CacheLimits, Vocabulary};
use serde::Deserialize;
use serde_json::{Map, Value};
use std::{io::Read, sync::Arc};

#[derive(Deserialize)]
struct Case {
    text: String,
    ids: Vec<u32>,
    /// The reference decoding of `ids`: the text after normalization.
    decoded: String,
}

#[derive(Deserialize)]
struct Render {
    name: String,
    messages: Vec<Value>,
    tools: Vec<Value>,
    /// The request's `chat_template_kwargs`.
    #[serde(default)]
    template_arguments: Map<String, Value>,
    text: String,
    ids: Vec<u32>,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
struct Call {
    name: String,
    arguments: Map<String, Value>,
}

/// An assistant reply, as the text the model writes after its request's
/// prompt (without the EOS generation drops), and what it was written from.
#[derive(Deserialize)]
struct Reply {
    name: String,
    messages: Vec<Value>,
    tools: Vec<Value>,
    template_arguments: Map<String, Value>,
    text: String,
    content: String,
    reasoning: String,
    calls: Vec<Call>,
}

#[derive(Deserialize)]
struct Reference {
    now: i64,
    corpus: Vec<Case>,
    renders: Vec<Render>,
    /// Only some references hold replies.
    #[serde(default)]
    replies: Vec<Reply>,
}

/// The header of a GGUF's gzipped vocabulary.
fn gunzipped_header(vocabulary: &[u8]) -> Directory {
    let mut header = Vec::new();
    GzDecoder::new(vocabulary).read_to_end(&mut header).unwrap();
    read_header(header).unwrap()
}

/// The tokenizer of a GGUF's header, and `templates` with its special tokens.
fn adapt(directory: &Directory, templates: &TemplatePayload) -> (ByteBpeTokenizer, TemplateBundle) {
    let tokenizer_payload = TokenizerPayload::from_directory(directory);
    let tokenizer =
        ByteBpeTokenizer::new(gguf_byte_bpe(&tokenizer_payload, "test".into()).unwrap()).unwrap();
    (tokenizer, gguf_templates(templates, &tokenizer_payload).unwrap())
}

fn load() -> (ByteBpeTokenizer, TemplateBundle, Reference) {
    let path = std::env::var("MAGNITUDE_TEST_GGUF").expect("MAGNITUDE_TEST_GGUF names a GGUF");
    let directory = if path.ends_with(".gz") {
        gunzipped_header(&std::fs::read(&path).unwrap())
    } else {
        inspect_header(&path).unwrap()
    };
    let (tokenizer, templates) =
        adapt(&directory, &TemplatePayload::from_directory(&directory, &path).unwrap());
    let reference = std::env::var("MAGNITUDE_TEST_REFERENCE")
        .expect("MAGNITUDE_TEST_REFERENCE names the reference JSON");
    let reference = serde_json::from_slice(&std::fs::read(reference).unwrap()).unwrap();
    (tokenizer, templates, reference)
}

/// The template DeepSeek V4.1 GGUFs carry, as the converter writes it.
const DEEPSEEK41_TEMPLATE: &str =
    include_str!("../../../conversion/src/magnitude_conversion/deepseek41.jinja");

/// The published GGUF's vocabulary and the reference, as
/// `magnitude_references.deepseek41_chat` writes them.
const DEEPSEEK41_VOCABULARY: &[u8] =
    include_bytes!("assets/DeepSeek-V4.1-Flash-1017-vocabulary.gguf.gz");
const DEEPSEEK41_REFERENCE: &str = include_str!("assets/deepseek41.json");

fn deepseek41() -> (ByteBpeTokenizer, TemplateBundle, Reference) {
    let (tokenizer, templates) = adapt(
        &gunzipped_header(DEEPSEEK41_VOCABULARY),
        &TemplatePayload {
            sources: vec![TemplateSource {
                name: "default".into(),
                source: DEEPSEEK41_TEMPLATE.into(),
                provenance: "magnitude-conversion deepseek41.jinja".into(),
            }],
        },
    );
    (tokenizer, templates, serde_json::from_str(DEEPSEEK41_REFERENCE).unwrap())
}

/// The vocabulary and chat template llama.cpp's converter writes from
/// GLM-5.3-Flash's checkpoint, and the reference, as `tokenizer_reference.py`
/// writes them.
const GLM53_VOCABULARY: &[u8] = include_bytes!("assets/glm53.gguf.gz");
const GLM53_REFERENCE: &str = include_str!("assets/glm53.json");

fn glm53() -> (ByteBpeTokenizer, TemplateBundle, Reference) {
    let directory = gunzipped_header(GLM53_VOCABULARY);
    let (tokenizer, templates) = adapt(
        &directory,
        &TemplatePayload::from_directory(&directory, "glm53.gguf.gz").unwrap(),
    );
    (tokenizer, templates, serde_json::from_str(GLM53_REFERENCE).unwrap())
}

fn ids(tokens: &[TokenId]) -> Vec<u32> {
    tokens.iter().map(|token| token.0).collect()
}

fn decode(tokenizer: &ByteBpeTokenizer, tokens: &[u32]) -> String {
    let mut decoder = tokenizer.decoder(false);
    let mut text = String::new();
    for token in tokens {
        text.push_str(&decoder.push(TokenId(*token)).unwrap());
    }
    text.push_str(&decoder.finish().unwrap());
    text
}

/// Every corpus text encodes to the reference ids, which decode back to the
/// reference text.
fn corpus_agrees(tokenizer: &ByteBpeTokenizer, reference: &Reference) {
    let mut failures = Vec::new();
    for case in &reference.corpus {
        let encoded = ids(&tokenizer
            .encode(&case.text, SpecialTokens::Recognize)
            .unwrap());
        if encoded != case.ids {
            failures.push(format!(
                "{:?}\n  engine    {encoded:?}\n  reference {:?}",
                case.text, case.ids
            ));
        }
        let decoded = decode(tokenizer, &case.ids);
        if decoded != case.decoded {
            failures.push(format!(
                "{:?} decodes as {decoded:?}, reference {:?}",
                case.text, case.decoded
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    eprintln!("{} texts agree", reference.corpus.len());
}

/// Every request renders the reference text, and its model input is the
/// reference tokenization of that text with the implicit BOS present exactly
/// once.
fn renders_agree(tokenizer: &ByteBpeTokenizer, templates: &TemplateBundle, reference: &Reference) {
    let mut failures = Vec::new();
    for render in &reference.renders {
        let mut request = ChatRequest::new(render.messages.clone(), reference.now);
        request.tools = render.tools.clone();
        request.template_arguments = render.template_arguments.clone();
        let prepared = match PreparedChat::prepare(
            templates,
            tokenizer,
            &request,
            &TemplateSelection::default(),
        ) {
            Ok(prepared) => prepared,
            Err(error) => {
                failures.push(format!("{}: {error}", render.name));
                continue;
            }
        };
        if prepared.prompt() != render.text {
            failures.push(format!(
                "{}: prompt differs\n--- engine\n{}\n--- reference\n{}",
                render.name,
                prepared.prompt(),
                render.text
            ));
            continue;
        }
        let mut expected = render.ids.clone();
        if let Some(bos) = tokenizer.implicit_bos() {
            if expected.first() != Some(&bos.0) {
                expected.insert(0, bos.0);
            }
            assert_ne!(expected.get(1), Some(&bos.0), "{}: double BOS", render.name);
        }
        let tokens = ids(&prepared.input().tokens);
        if tokens != expected {
            failures.push(format!(
                "{}: tokens differ\n  engine    {tokens:?}\n  reference {expected:?}",
                render.name
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    eprintln!("{} renders agree", reference.renders.len());
}

#[test]
#[ignore = "needs MAGNITUDE_TEST_GGUF and MAGNITUDE_TEST_REFERENCE"]
fn corpus_encodes_token_exactly_and_decodes_back() {
    let (tokenizer, _, reference) = load();
    corpus_agrees(&tokenizer, &reference);
}

#[test]
#[ignore = "needs MAGNITUDE_TEST_GGUF and MAGNITUDE_TEST_REFERENCE"]
fn chat_prompts_render_as_the_reference_and_begin_with_one_bos() {
    let (tokenizer, templates, reference) = load();
    renders_agree(&tokenizer, &templates, &reference);
}

#[test]
fn deepseek41_corpus_encodes_as_its_tokenizer_json() {
    let (tokenizer, _, reference) = deepseek41();
    assert_eq!(tokenizer.implicit_bos(), None);
    corpus_agrees(&tokenizer, &reference);
}

#[test]
fn deepseek41_requests_render_as_its_encoding() {
    let (tokenizer, templates, reference) = deepseek41();
    renders_agree(&tokenizer, &templates, &reference);
}

/// GLM's corpus encodes as its `tokenizer.json` with no implicit BOS, and its
/// turns end at its generation config's EOS identities: the end of text, the
/// user's turn and a tool's observation.
#[test]
fn glm53_corpus_encodes_as_its_tokenizer_json() {
    let (tokenizer, _, reference) = glm53();
    assert_eq!(tokenizer.implicit_bos(), None);
    assert_eq!(
        ids(&tokenizer.stop_tokens().iter().copied().collect::<Vec<_>>()),
        [154820, 154827, 154829]
    );
    corpus_agrees(&tokenizer, &reference);
}

#[test]
fn glm53_requests_render_as_its_template() {
    let (tokenizer, templates, reference) = glm53();
    renders_agree(&tokenizer, &templates, &reference);
}

/// An image in a user message and an image in a tool result both reach
/// GLM-5.3-Flash's prompt as its media marker, in place: the engine renders
/// images as `media_marker` parts, which the native normalization joins into
/// the message's string content, so the template's `visible_text` and
/// `tool_response` print them as text (its `image` and `image_url` types
/// never occur).
#[test]
fn glm53_images_in_user_messages_and_tool_results_reach_the_prompt() {
    use magnitude_chat::request::{
        AssistantTurn, ChatInput, Conversation, Entry, ImageInput, OutputFormat, ToolCall,
        ToolExchange, ToolResultPart, Tools, UserPart,
    };
    const MARKER: &str = "<|begin_of_image|><|image|><|end_of_image|>";
    let (tokenizer, templates, _) = glm53();
    let tokenizer = Arc::new(tokenizer);
    let image = || ImageInput {
        media_type: "image/png".into(),
        bytes: Arc::from(&b"\x89PNG"[..]),
    };
    let input = ChatInput {
        conversation: Conversation::new(
            None,
            vec![
                Entry::User(vec![
                    UserPart::Text("Look at this.".into()),
                    UserPart::Image(image()),
                ]),
                Entry::Assistant(AssistantTurn {
                    reasoning: None,
                    text: None,
                    tool_calls: vec![ToolExchange {
                        call: ToolCall {
                            id: "call_1".into(),
                            name: "screenshot".into(),
                            arguments: Map::new(),
                        },
                        result: vec![
                            ToolResultPart::Text("captured".into()),
                            ToolResultPart::Image(image()),
                        ],
                    }],
                }),
            ],
        )
        .unwrap(),
        tools: Tools::none(),
        reasoning: Default::default(),
        output: OutputFormat::Text,
        template_arguments: Map::new(),
    };
    let rendered = input.render(0, Some(MARKER)).unwrap();
    assert_eq!(rendered.images.len(), 2);
    let prepared = PreparedChat::prepare(
        &templates,
        &tokenizer,
        &rendered.request,
        &TemplateSelection::default(),
    )
    .unwrap();
    let prompt = prepared.prompt();
    assert!(prompt.contains(&format!("<|user|>Look at this.{MARKER}")), "{prompt}");
    assert!(
        prompt.contains(&format!("<tool_response>captured{MARKER}</tool_response>")),
        "{prompt}"
    );
    assert_eq!(prompt.matches(MARKER).count(), 2, "{prompt}");
}

/// Reasoning is on by default at the encoding's default effort, turns off
/// with `enable_thinking`, and takes exactly the encoding's named efforts.
#[test]
fn deepseek41_reasoning_is_the_encodings() {
    let (_, templates, _) = deepseek41();
    let inspection = templates.inspect().unwrap();
    let reasoning = &inspection.reasoning;
    let efforts = reasoning
        .mappings
        .iter()
        .map(|mapping| mapping.effort.as_str())
        .collect::<Vec<_>>();
    assert_eq!(efforts, ["none", "low", "high", "max"]);
    assert_eq!(reasoning.default_effort.as_deref(), Some("high"));
}

/// What the output parser reads from a reply.
#[derive(Debug, PartialEq)]
struct Parsed {
    content: String,
    reasoning: String,
    calls: Vec<Call>,
}

impl Reply {
    fn request(&self, now: i64) -> ChatRequest {
        let mut request = ChatRequest::new(self.messages.clone(), now);
        request.tools = self.tools.clone();
        request.template_arguments = self.template_arguments.clone();
        request
    }
}

/// `text` generated after `request`'s prompt: its tokens, then the stop
/// token `end`.
struct Generated {
    tokenizer: Arc<ByteBpeTokenizer>,
    prepared: PreparedChat,
    tokens: Vec<TokenId>,
}

impl Generated {
    fn new(
        tokenizer: &Arc<ByteBpeTokenizer>,
        templates: &TemplateBundle,
        request: &ChatRequest,
        text: &str,
        end: &str,
    ) -> Self {
        let prepared =
            PreparedChat::prepare(templates, tokenizer, request, &TemplateSelection::default())
                .unwrap();
        let mut tokens = tokenizer.encode(text, SpecialTokens::Recognize).unwrap();
        let eos = tokenizer.encode(end, SpecialTokens::Recognize).unwrap();
        assert!(eos.len() == 1 && tokenizer.stop_tokens().contains(&eos[0]));
        tokens.extend(eos);
        Self {
            tokenizer: tokenizer.clone(),
            prepared,
            tokens,
        }
    }

    /// Whether the request's grammar admits the tokens and ends with them.
    fn admitted(&self) -> Result<(), String> {
        let plan = self
            .prepared
            .input()
            .constraint
            .clone()
            .expect("a request with tools or JSON output is constrained");
        let mut vocabulary = Vocabulary::new(
            self.tokenizer.clone(),
            self.tokenizer.vocabulary(),
            CacheLimits {
                entries: 0,
                bytes: 0,
            },
        )
        .unwrap();
        vocabulary
            .bind(&plan.grammar, &plan.prefix)
            .unwrap()
            .advance(&self.tokens)
            .map(|_| ())
            .map_err(|error| error.to_string())
    }

    /// The output parser's reading, each token published in turn as
    /// generation publishes it, the stop token ending the output.
    fn parsed(&self) -> Result<Parsed, String> {
        let mut stream = TokenChatStream::new(&self.prepared, &self.tokenizer, Vec::new(), 1 << 20)?;
        let mut events = Vec::new();
        for (index, token) in self.tokens[..self.tokens.len() - 1].iter().enumerate() {
            events.extend(stream.feed(&OutputToken {
                index,
                token: *token,
                logprobs: None,
            })?);
        }
        events.extend(stream.finish(FinishReason::Stop)?);
        let mut parsed = Parsed {
            content: String::new(),
            reasoning: String::new(),
            calls: Vec::new(),
        };
        // A call is read once it completes: its name and its argument text.
        let mut started = Vec::<(String, String)>::new();
        for event in events {
            match event {
                Event::Content { text } => parsed.content.push_str(&text),
                Event::Reasoning { text } => parsed.reasoning.push_str(&text),
                Event::ToolStart { index, name, .. } => {
                    assert_eq!(index as usize, started.len());
                    started.push((name, String::new()));
                }
                Event::ToolArguments { index, text } => started[index as usize].1.push_str(&text),
                Event::ToolComplete { index } => {
                    assert_eq!(index as usize, parsed.calls.len());
                    let (name, text) = &started[index as usize];
                    parsed.calls.push(Call {
                        name: name.clone(),
                        arguments: serde_json::from_str(text)
                            .map_err(|error| format!("call {index} arguments {text:?}: {error}"))?,
                    });
                }
                Event::Finish { cause } => assert_eq!(cause, TerminalCause::Natural),
            }
        }
        if parsed.calls.len() != started.len() {
            return Err(format!("{} of {} calls completed", parsed.calls.len(), started.len()));
        }
        Ok(parsed)
    }
}

/// The stop token DeepSeek V4.1's replies end with.
const DEEPSEEK41_END: &str = "<｜end▁of▁sentence｜>";

/// Every reply the model's format writes, ended by the stop token `end`, is
/// admitted by its request's grammar and reads back as the reasoning, content
/// and calls (names, and arguments as JSON) it was written from.
fn replies_read_back(
    tokenizer: ByteBpeTokenizer,
    templates: &TemplateBundle,
    reference: &Reference,
    end: &str,
) {
    let tokenizer = Arc::new(tokenizer);
    assert!(!reference.replies.is_empty());
    let mut failures = Vec::new();
    for reply in &reference.replies {
        let generated = Generated::new(
            &tokenizer,
            templates,
            &reply.request(reference.now),
            &reply.text,
            end,
        );
        if let Err(error) = generated.admitted() {
            failures.push(format!("{}: {error}", reply.name));
        }
        let expected = Parsed {
            content: reply.content.clone(),
            reasoning: reply.reasoning.clone(),
            calls: reply.calls.clone(),
        };
        match generated.parsed() {
            Ok(parsed) if parsed == expected => {}
            Ok(parsed) => failures.push(format!(
                "{}: parsed\n  engine    {parsed:?}\n  reference {expected:?}",
                reply.name
            )),
            Err(error) => failures.push(format!("{}: {error}", reply.name)),
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    eprintln!("{} replies read back", reference.replies.len());
}

#[test]
fn deepseek41_replies_read_back_as_their_calls() {
    let (tokenizer, templates, reference) = deepseek41();
    replies_read_back(tokenizer, &templates, &reference, DEEPSEEK41_END);
}

/// GLM's tool calls, as its release template writes them (string values raw,
/// every other value JSON, a call without arguments as its bare name), read
/// back through the generic tagged-argument format, published token by token.
/// Its turn ends at the end of text, one of its generation config's EOS.
#[test]
fn glm53_replies_read_back_as_their_calls() {
    let (tokenizer, templates, reference) = glm53();
    replies_read_back(tokenizer, &templates, &reference, "<|endoftext|>");
}

/// A parameter without its `string` attribute is not V4.1's format (the
/// encoding's own reader refuses it, encoding.py:927-929): the grammar never
/// writes it, and the parser refuses it.
#[test]
fn deepseek41_refuses_a_parameter_without_its_string_attribute() {
    let (tokenizer, templates, reference) = deepseek41();
    let tokenizer = Arc::new(tokenizer);
    let reply = reference
        .replies
        .iter()
        .find(|reply| reply.name == "single_call")
        .unwrap();
    let malformed = reply.text.replacen(" string=\"true\"", "", 1);
    assert_ne!(malformed, reply.text);
    let generated = Generated::new(
        &tokenizer,
        &templates,
        &reply.request(reference.now),
        &malformed,
        DEEPSEEK41_END,
    );
    assert_eq!(
        generated.admitted(),
        Err("grammar violation: the tokens violate the grammar".into())
    );
    assert_eq!(
        generated.parsed(),
        Err("Output does not match its prepared parser".into())
    );
}

/// JSON output follows the convention of llama.cpp's DeepSeek handler, which
/// V4.1 shares from v0.9.0: the value in a ```json fence. The encoding has no
/// reply form for a response format (encoding.py:604-629 only states the
/// schema), so the fence is the engine's, and the parser reads the value
/// inside it as the content.
#[test]
fn deepseek41_reads_fenced_json_output() {
    let (tokenizer, templates, reference) = deepseek41();
    let tokenizer = Arc::new(tokenizer);
    let user = reference
        .renders
        .iter()
        .find(|render| render.name == "user")
        .unwrap();
    let mut request = ChatRequest::new(user.messages.clone(), reference.now);
    request.json_schema = Some(serde_json::json!({
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"]
    }));
    let generated = Generated::new(
        &tokenizer,
        &templates,
        &request,
        "Two plus two.</think>```json\n{\"answer\": 4}\n```",
        DEEPSEEK41_END,
    );
    generated.admitted().unwrap();
    let parsed = generated.parsed().unwrap();
    assert_eq!(parsed.reasoning, "Two plus two.");
    assert!(parsed.calls.is_empty());
    assert_eq!(
        serde_json::from_str::<Value>(&parsed.content).unwrap(),
        serde_json::json!({"answer": 4})
    );
}

/// GLM-5.3-Flash's template unconditionally opens `<think>` without inspecting
/// `enable_thinking`. Closing the open reasoning block when `enable_thinking`
/// is false lets GLM-5.3-Flash advertise `none` alongside its native efforts,
/// prefill `<|assistant|><think></think>`, and parse/constrain plain text,
/// tool-call, and JSON-schema replies with zero reasoning.
#[test]
fn glm53_disables_thinking_by_closing_open_think_block() {
    use magnitude_chat::reasoning::ReasoningIntent;
    let (tokenizer, templates, reference) = glm53();
    let tokenizer = Arc::new(tokenizer);

    let inspection = templates.inspect().unwrap();
    let reasoning = &inspection.reasoning;
    let efforts = reasoning
        .mappings
        .iter()
        .map(|mapping| mapping.effort.as_str())
        .collect::<Vec<_>>();
    assert_eq!(efforts, ["none", "low", "high", "max"]);
    assert_eq!(reasoning.default_effort.as_deref(), Some("max"));

    // Both `chat_template_kwargs: {"enable_thinking": false}` and
    // `ReasoningIntent::Disabled` close `<|assistant|><think></think>`.
    let mut raw_disabled = ChatRequest::new(
        vec![serde_json::json!({"role": "user", "content": "Say hello."})],
        reference.now,
    );
    raw_disabled
        .template_arguments
        .insert("enable_thinking".into(), serde_json::json!(false));
    let raw_prepared = PreparedChat::prepare(
        &templates,
        &tokenizer,
        &raw_disabled,
        &TemplateSelection::default(),
    )
    .unwrap();
    assert!(raw_prepared.prompt().ends_with("<|assistant|><think></think>"));

    let mut intent_disabled = ChatRequest::new(
        vec![serde_json::json!({"role": "user", "content": "Say hello."})],
        reference.now,
    );
    intent_disabled.reasoning = ReasoningIntent::Disabled;
    let intent_prepared = PreparedChat::prepare(
        &templates,
        &tokenizer,
        &intent_disabled,
        &TemplateSelection::default(),
    )
    .unwrap();
    assert_eq!(raw_prepared.prompt(), intent_prepared.prompt());

    // Plain content reply parses with zero reasoning.
    let plain = Generated::new(
        &tokenizer,
        &templates,
        &raw_disabled,
        "Hello!",
        "<|endoftext|>",
    );
    let parsed_plain = plain.parsed().unwrap();
    assert_eq!(parsed_plain.reasoning, "");
    assert_eq!(parsed_plain.content, "Hello!");
    assert!(parsed_plain.calls.is_empty());

    // Required tool call with thinking disabled: grammar admits the direct call
    // and parser extracts it with zero reasoning.
    let mut tool_req = raw_disabled.clone();
    tool_req.tools = vec![serde_json::json!({
        "type": "function",
        "function": {
            "name": "weather",
            "description": "Get weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    })];
    tool_req.tool_choice = magnitude_chat::ToolChoice::Required;
    let tool_gen = Generated::new(
        &tokenizer,
        &templates,
        &tool_req,
        "<tool_call>weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call>",
        "<|endoftext|>",
    );
    tool_gen.admitted().unwrap();
    let parsed_tool = tool_gen.parsed().unwrap();
    assert_eq!(parsed_tool.reasoning, "");
    assert_eq!(parsed_tool.content, "");
    assert_eq!(parsed_tool.calls.len(), 1);
    assert_eq!(parsed_tool.calls[0].name, "weather");
    assert_eq!(
        Value::Object(parsed_tool.calls[0].arguments.clone()),
        serde_json::json!({"city": "Paris"})
    );
}

/// Regression test for #512: GLM-5.3-Flash with Hermes's 3-tool deferred
/// bridge (`tool_search`, `tool_describe`, `tool_call` with a recursive
/// `"arguments": {"type": "object"}` parameter) must certify with zero
/// character-level lexemes and bind over GLM-5.3-Flash's real 154,880-token
/// vocabulary without hitting llguidance's 50,000-item mask limit.
#[test]
fn glm53_hermes_deferred_tools_bind_without_character_lexemes() {
    let (tokenizer, templates, reference) = glm53();
    let tokenizer = Arc::new(tokenizer);

    let hermes_tools = vec![
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "tool_search",
                "description": "Search available deferred tools by keyword or capability.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "Search query"},
                        "limit": {"type": "integer", "description": "Max results"}
                    },
                    "required": ["query"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "tool_describe",
                "description": "Fetch the full parameter schema for a deferred tool.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Tool name"}
                    },
                    "required": ["name"]
                }
            }
        }),
        serde_json::json!({
            "type": "function",
            "function": {
                "name": "tool_call",
                "description": "Invoke a deferred tool by name with a JSON arguments object.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string", "description": "Tool name"},
                        "arguments": {"type": "object", "description": "Arguments object"}
                    },
                    "required": ["name", "arguments"]
                }
            }
        }),
    ];

    let mut request = ChatRequest::new(
        vec![serde_json::json!({"role": "user", "content": "Say OK or invoke a deferred tool."})],
        reference.now,
    );
    request.tools = hermes_tools;
    request.parallel_tool_calls = true;

    let prepared = PreparedChat::prepare(
        &templates,
        &tokenizer,
        &request,
        &TemplateSelection::default(),
    )
    .unwrap();
    assert_eq!(
        prepared.constraint().unwrap().report.character_lexemes,
        0,
        "GLM-5.3-Flash recursive tool grammar degraded to character lexemes"
    );

    let plan = prepared.input().constraint.clone().unwrap();
    let mut vocabulary = Vocabulary::new(
        tokenizer.clone(),
        tokenizer.vocabulary(),
        CacheLimits {
            entries: 0,
            bytes: 0,
        },
    )
    .unwrap();
    // Binding over GLM-5.3-Flash's full 154,880-token vocabulary computes the
    // initial token mask; previously this failed with `Too many items (limit 50000; mask)`.
    vocabulary.bind(&plan.grammar, &plan.prefix).unwrap();

    // 1. Plain reply after closing the pre-opened `<think>` block.
    let plain = Generated::new(
        &tokenizer,
        &templates,
        &request,
        "No tool needed.</think>OK.",
        "<|endoftext|>",
    );
    plain.admitted().unwrap();
    let parsed_plain = plain.parsed().unwrap();
    assert_eq!(parsed_plain.reasoning, "No tool needed.");
    assert_eq!(parsed_plain.content, "OK.");
    assert!(parsed_plain.calls.is_empty());

    // 2. Tool call with a deeply nested recursive `arguments` object.
    let call = Generated::new(
        &tokenizer,
        &templates,
        &request,
        "Call the deferred tool.</think><tool_call>tool_call<arg_key>name</arg_key><arg_value>read_file</arg_value><arg_key>arguments</arg_key><arg_value>{\"path\": \"README.md\", \"options\": {\"range\": [1, 20], \"meta\": {\"encoding\": \"utf-8\"}}}</arg_value></tool_call>",
        "<|endoftext|>",
    );
    call.admitted().unwrap();
    let parsed_call = call.parsed().unwrap();
    assert_eq!(parsed_call.reasoning, "Call the deferred tool.");
    assert_eq!(parsed_call.content, "");
    assert_eq!(parsed_call.calls.len(), 1);
    assert_eq!(parsed_call.calls[0].name, "tool_call");
    assert_eq!(
        Value::Object(parsed_call.calls[0].arguments.clone()),
        serde_json::json!({
            "name": "read_file",
            "arguments": {
                "path": "README.md",
                "options": {"range": [1, 20], "meta": {"encoding": "utf-8"}}
            }
        })
    );

    // 3. Unclosed reasoning ending directly at EOS (no call required).
    let unclosed = Generated::new(
        &tokenizer,
        &templates,
        &request,
        "Still thinking about which tool to pick",
        "<|endoftext|>",
    );
    unclosed.admitted().unwrap();
    let parsed_unclosed = unclosed.parsed().unwrap();
    assert_eq!(parsed_unclosed.reasoning, "Still thinking about which tool to pick");
    assert_eq!(parsed_unclosed.content, "");
    assert!(parsed_unclosed.calls.is_empty());
}

/// Regression test for #996: unconstrained nested JSON value schemas (all four
/// equivalent spellings of "any JSON value") and overlapping regular-vs-recursive
/// `anyOf` branches (`anyOf([closed_obj, open_obj])`) in a single tool must
/// certify without blasting root preambles into single-character rules and bind
/// cleanly against a 154k-token real BPE vocabulary (`glm53.gguf.gz`) on both
/// `mistralai-NemoChonk.jinja` and `Qwen-Qwen3-0.6B.jinja`.
#[test]
fn unconstrained_and_overlapping_anyof_tool_binds_on_real_bpe_vocab() {
    const NEMOCHONK_TEMPLATE: &str =
        include_str!("../../templates/tests/assets/mistralai-NemoChonk.jinja");
    const QWEN3_TEMPLATE: &str =
        include_str!("../../templates/tests/assets/Qwen-Qwen3-0.6B.jinja");

    let directory = gunzipped_header(GLM53_VOCABULARY);
    let tokenizer_payload = TokenizerPayload::from_directory(&directory);
    let tokenizer = Arc::new(
        ByteBpeTokenizer::new(gguf_byte_bpe(&tokenizer_payload, "glm53".into()).unwrap()).unwrap(),
    );
    let make_bundle = |name: &str, source: &str| {
        gguf_templates(
            &TemplatePayload {
                sources: vec![TemplateSource {
                    name: "default".into(),
                    source: source.into(),
                    provenance: name.into(),
                }],
            },
            &tokenizer_payload,
        )
        .unwrap()
    };
    let nemochonk = make_bundle("mistralai-NemoChonk.jinja", NEMOCHONK_TEMPLATE);
    let qwen3 = make_bundle("Qwen-Qwen3-0.6B.jinja", QWEN3_TEMPLATE);

    let subschemas: [(&str, Value, bool); 5] = [
        (
            "anyof_empty_null",
            serde_json::json!({"anyOf": [{}, {"type": "null"}]}),
            true,
        ),
        ("empty_schema", serde_json::json!({}), true),
        (
            "type_all_six",
            serde_json::json!({
                "type": ["null", "boolean", "number", "string", "array", "object"]
            }),
            true,
        ),
        (
            "anyof_six_branches",
            serde_json::json!({
                "anyOf": [
                    {"type": "null"},
                    {"type": "boolean"},
                    {"type": "number"},
                    {"type": "string"},
                    {"type": "array"},
                    {"type": "object"}
                ]
            }),
            true,
        ),
        (
            "anyof_closed_and_open_obj",
            serde_json::json!({
                "anyOf": [
                    {
                        "type": "object",
                        "properties": {"a": {"type": "string"}},
                        "required": ["a"],
                        "additionalProperties": false
                    },
                    {"type": "object"}
                ]
            }),
            false,
        ),
    ];

    let mut vocabulary = Vocabulary::new(
        tokenizer.clone(),
        tokenizer.vocabulary(),
        CacheLimits {
            entries: 0,
            bytes: 0,
        },
    )
    .unwrap();

    for (template_name, bundle, is_nemochonk) in [
        ("NemoChonk", &nemochonk, true),
        ("Qwen3", &qwen3, false),
    ] {
        for (label, value_schema, accepts_scalars) in &subschemas {
            let mut request = ChatRequest::new(
                vec![serde_json::json!({"role": "user", "content": "Invoke probe_0."})],
                946684800,
            );
            request.tools = vec![serde_json::json!({
                "type": "function",
                "function": {
                    "name": "probe_0",
                    "description": "Issue #996 probe tool",
                    "parameters": {
                        "type": "object",
                        "properties": {"x": value_schema},
                        "required": ["x"],
                        "additionalProperties": false
                    }
                }
            })];
            request.parallel_tool_calls = true;

            let prepared = PreparedChat::prepare(
                bundle,
                &tokenizer,
                &request,
                &TemplateSelection::default(),
            )
            .unwrap_or_else(|e| panic!("{template_name}/{label}: prepare failed: {e}"));
            let plan = prepared
                .input()
                .constraint
                .clone()
                .unwrap_or_else(|| panic!("{template_name}/{label}: missing constraint"));
            let report = &prepared.constraint().unwrap().report;
            if *accepts_scalars {
                assert_eq!(
                    report.character_lexemes,
                    0,
                    "{template_name}/{label}: degraded to character lexemes: {report:?}"
                );
            } else {
                assert!(
                    report.earley_rules < 32,
                    "{template_name}/{label}: exploded earley rules: {report:?}"
                );
            }

            // Binding over the full 154,880-token vocabulary computes the row-0 mask;
            // previously this failed with `Too many items (limit 50000; mask)`.
            let initial = vocabulary
                .bind(&plan.grammar, &plan.prefix)
                .unwrap_or_else(|e| panic!("{template_name}/{label}: bind failed: {e}"));

            let check_admits = |text: &str, expected: bool| {
                let mut toks = tokenizer
                    .encode(text, SpecialTokens::Recognize)
                    .unwrap();
                let eos = tokenizer
                    .encode("<|endoftext|>", SpecialTokens::Recognize)
                    .unwrap();
                toks.extend(eos);
                let ok = initial.fork().advance(&toks).is_ok();
                assert_eq!(
                    ok, expected,
                    "{template_name}/{label}: expected admitted={expected} for {text:?}"
                );
            };

            let (valid_nested, valid_scalar, invalid_missing_x, invalid_scalar) = if is_nemochonk {
                (
                    r#"[THINK]plan[/THINK][TOOL_CALLS]probe_0[ARGS]{"x": {"a": "ok", "nested": [1, {"k": true}]}}"#,
                    r#"[TOOL_CALLS]probe_0[ARGS]{"x": null}"#,
                    r#"[TOOL_CALLS]probe_0[ARGS]{}"#,
                    r#"[TOOL_CALLS]probe_0[ARGS]{"x": 42}"#,
                )
            } else {
                (
                    "<think>\nplan\n</think>\n<tool_call>\n{\"name\": \"probe_0\", \"arguments\": {\"x\": {\"a\": \"ok\", \"nested\": [1, {\"k\": true}]}}}\n</tool_call>",
                    "<tool_call>\n{\"name\": \"probe_0\", \"arguments\": {\"x\": null}}\n</tool_call>",
                    "<tool_call>\n{\"name\": \"probe_0\", \"arguments\": {}}\n</tool_call>",
                    "<tool_call>\n{\"name\": \"probe_0\", \"arguments\": {\"x\": 42}}\n</tool_call>",
                )
            };

            check_admits(valid_nested, true);
            check_admits(valid_scalar, *accepts_scalars);
            check_admits(invalid_missing_x, false);
            check_admits(invalid_scalar, *accepts_scalars);
        }
    }
}
