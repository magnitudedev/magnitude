//! Each in-scope family's own chat template (the catalog GGUF's
//! `tokenizer.chat_template`) renders a tool request, and its parser recovers
//! reasoning and tool calls from output written in the model's format.
use magnitude_templates::{
    Event, Relaxation, RelaxationReason, RelaxationSubject, Request, SpecialTokens, Template,
    TerminalCause,
};
use serde_json::{json, Value};

const ERGO: &str = include_str!("assets/Ergo.jinja");
const GEMMA4: &str = include_str!("assets/gemma-4-12B-it.jinja");
const INKLING2: &str = include_str!("assets/Inkling-2-Mini.jinja");
const LFM25: &str = include_str!("assets/LFM2.5-2.6B.jinja");
const LFM25_MOE: &str = include_str!("assets/LFM2.5-8B-A1B.jinja");
const LFM25_SMALL_THINKING: &str = include_str!("assets/LFM2.5-1.2B-Thinking.jinja");
const LFM25_SMALL_INSTRUCT: &str = include_str!("assets/LFM2.5-1.2B-Instruct.jinja");
const LFM25_TBRILLIANCE: &str = include_str!("assets/LFM2.5-8B-A1B-Q3.8-TBrilliance.jinja");
const LFM3: &str = include_str!("assets/LFM3-1.7B.jinja");
const LAGUNA: &str = include_str!("assets/Laguna-S-2.1.jinja");
const MINICPM5: &str = include_str!("assets/MiniCPM5-2B.jinja");
const MUSE: &str = include_str!("assets/Muse-Glimmer-30B.jinja");
const MUSE_1_5: &str = include_str!("assets/Muse-Glimmer-1.5-30B.jinja");
const NEMOTRON: &str = include_str!("assets/NVIDIA-Nemotron-3.5-Lightning-30B-A3B.jinja");

fn special(bos: &str, eos: &str) -> SpecialTokens {
    [
        ("bos_token".to_string(), bos.to_string()),
        ("eos_token".to_string(), eos.to_string()),
    ]
    .into()
}

fn request(enable_thinking: bool) -> Request {
    let mut request = Request::new(
        vec![json!({"role":"user","content":"Weather in Paris, and a note?"})],
        946684800,
    );
    if enable_thinking {
        request
            .template_arguments
            .insert("enable_thinking".into(), json!(true));
    }
    request.tools = vec![json!({"type":"function","function":{
        "name":"get_weather","description":"Get the weather and file a note",
        "parameters":{"type":"object","properties":{
            "city":{"type":"string"},
            "note":{"type":"string"}
        },"required":["city","note"]}
    }})];
    request
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Transcript {
    content: String,
    reasoning: String,
    calls: Vec<(String, String)>,
}

fn parse(
    prepared: &magnitude_templates::PreparedRequest,
    output: &str,
) -> Result<Transcript, magnitude_templates::Error> {
    let mut stream = prepared.stream(1 << 16)?;
    let mut events = Vec::new();
    // Byte-at-a-time feeding exercises every incremental split.
    for byte in output.as_bytes().chunks(1) {
        events.extend(stream.feed(byte)?);
    }
    events.extend(stream.finish(TerminalCause::Natural)?);
    let mut transcript = Transcript::default();
    for event in events {
        match event {
            Event::Content { text } => transcript.content.push_str(&text),
            Event::Reasoning { text } => transcript.reasoning.push_str(&text),
            Event::ToolStart { name, .. } => transcript.calls.push((name, String::new())),
            Event::ToolArguments { index, text } => {
                transcript.calls[index as usize].1.push_str(&text)
            }
            Event::ToolComplete { .. } | Event::Finish { .. } => {}
        }
    }
    Ok(transcript)
}

struct Family {
    name: &'static str,
    source: &'static str,
    special: SpecialTokens,
    /// Reasoning is off by default and on with `enable_thinking`.
    enable_thinking: bool,
    /// Text the rendered generation prompt ends with.
    generation_prompt: &'static str,
    /// A completion in the model's own format: reasoning, then one call of
    /// `get_weather` with a multi-line `note`.
    output: &'static str,
    reasoning: &'static str,
}

fn families() -> Vec<Family> {
    vec![
        Family {
            name: "ergo",
            source: ERGO,
            special: special("<bos>", "<ctrl100>"),
            enable_thinking: true,
            generation_prompt: "\nAssistant<ctrl0><ctrl1>",
            output: "The user wants weather.<ctrl2><ctrl3>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"note\":\"first line\\nsecond <line> & more\"}}<ctrl4><ctrl100>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "gemma4",
            source: GEMMA4,
            special: special("<bos>", "<eos>"),
            enable_thinking: true,
            generation_prompt: "<|turn>model\n",
            output: "<|channel>thought\nThe user wants weather.<channel|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,note:<|\"|>first line\nsecond <line> & more<|\"|>}<tool_call|>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "inkling2",
            source: INKLING2,
            special: special("", "<|content_model_end_sampling|>"),
            enable_thinking: false,
            generation_prompt: "",
            output: "<|message_model|><|content_thinking|>The user wants weather.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"note\":\"first line\\nsecond <line> & more\"}}<|end_message|><|content_model_end_sampling|>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "lfm2.5",
            source: LFM25,
            special: special("<|startoftext|>", "<|im_end|>"),
            enable_thinking: false,
            generation_prompt: "<|im_start|>assistant\n<think>",
            output: "The user wants weather.</think><|tool_call_start|>[get_weather(city='Paris', note='first line\\nsecond <line> & more')]<|tool_call_end|>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "lfm2.5-moe",
            source: LFM25_MOE,
            special: special("<|startoftext|>", "<|im_end|>"),
            enable_thinking: false,
            generation_prompt: "<|im_start|>assistant\n",
            output: "<think>The user wants weather.</think><|tool_call_start|>[get_weather(city='Paris', note='first line\\nsecond <line> & more')]<|tool_call_end|>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "lfm2.5-1.2b-thinking",
            source: LFM25_SMALL_THINKING,
            special: special("<|startoftext|>", "<|im_end|>"),
            enable_thinking: false,
            generation_prompt: "<|im_start|>assistant\n",
            output: "<think>The user wants weather.</think><|tool_call_start|>[get_weather(city='Paris', note='first line\\nsecond <line> & more')]<|tool_call_end|>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "lfm2.5-1.2b-instruct",
            source: LFM25_SMALL_INSTRUCT,
            special: special("<|startoftext|>", "<|im_end|>"),
            enable_thinking: false,
            generation_prompt: "<|im_start|>assistant\n",
            output: "<think>The user wants weather.</think><|tool_call_start|>[get_weather(city='Paris', note='first line\\nsecond <line> & more')]<|tool_call_end|>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "lfm2.5-moe-tbrilliance",
            source: LFM25_TBRILLIANCE,
            special: special("<|startoftext|>", "<|im_end|>"),
            enable_thinking: false,
            generation_prompt: "<|im_start|>assistant\n<think>\n",
            output: "The user wants weather.</think><|tool_call_start|>[get_weather(city='Paris', note='first line\\nsecond <line> & more')]<|tool_call_end|>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "laguna",
            source: LAGUNA,
            special: special("〈|EOS|〉", "〈|EOS|〉"),
            enable_thinking: false,
            generation_prompt: "<assistant><think>",
            output: "The user wants weather.</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>note</arg_key><arg_value>first line\nsecond <line> & more</arg_value></tool_call>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "minicpm5",
            source: MINICPM5,
            special: special("<s>", "</s>"),
            enable_thinking: false,
            generation_prompt: "<|im_start|>assistant\n<think>\n",
            output: "The user wants weather.\n</think>\n\n<function name=\"get_weather\"><param name=\"city\">Paris</param><param name=\"note\"><![CDATA[first line\nsecond <line> & more]]></param></function>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "muse-glimmer",
            source: MUSE,
            special: special("<|begin_of_text|>", "<|end_of_text|>"),
            enable_thinking: false,
            generation_prompt: "<|start|>assistant",
            output: " to=self<|message|>The user wants weather.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"note\">first line\nsecond <line> & more</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "muse-glimmer-1.5",
            source: MUSE_1_5,
            special: special("<|begin_of_text|>", "<|end_of_text|>"),
            enable_thinking: false,
            generation_prompt: "<|start|>assistant",
            output: " to=self<|message|>The user wants weather.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"note\">first line\nsecond <line> & more</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            reasoning: "The user wants weather.",
        },
        Family {
            name: "nemotron-h",
            source: NEMOTRON,
            special: special("<s>", "<|im_end|>"),
            enable_thinking: false,
            generation_prompt: "<|im_start|>assistant\n<think>\n",
            output: "The user wants weather.\n</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=note>\nfirst line\nsecond <line> & more\n</parameter>\n</function>\n</tool_call>\n",
            reasoning: "The user wants weather.",
        },
    ]
}

/// Gemma 4 argument dictionaries follow the function's schema: keys in the
/// template's case-insensitive `dictsort` order, nested objects, arrays,
/// enums, integers and nullable values.
const GEMMA4_SCHEMA_TOOL: &str = r#"{"type":"function","function":{
    "name":"forecast","description":"Forecast",
    "parameters":{"type":"object","properties":{
        "units":{"type":"string","enum":["metric","imperial"]},
        "city":{"type":"string"},
        "Days":{"type":"integer"},
        "tags":{"type":"array","items":{"type":"string"}},
        "options":{"type":"object","properties":{
            "verbose":{"type":"boolean"},
            "limit":{"anyOf":[{"type":"integer"},{"type":"null"}]}
        },"required":["verbose"]}
    },"required":["city","units"]}
}}"#;

#[test]
fn gemma4_arguments_follow_the_function_schema() {
    let template = Template::new(GEMMA4, &special("<bos>", "<eos>")).unwrap();
    let mut request = request(false);
    request.tools = vec![serde_json::from_str(GEMMA4_SCHEMA_TOOL).unwrap()];
    let prepared = template.prepare(&request).unwrap();
    assert!(!prepared.description().grammar.is_empty());
    for (arguments, expected) in [
        (
            "{city:<|\"|>Paris<|\"|>,Days:3,options:{limit:null,verbose:true},tags:[<|\"|>a<|\"|>,<|\"|>b\nc<|\"|>],units:<|\"|>metric<|\"|>}",
            json!({"city":"Paris","Days":3,"options":{"limit":null,"verbose":true},"tags":["a","b\nc"],"units":"metric"}),
        ),
        (
            "{city:<|\"|>Oslo<|\"|>,options:{limit:12,verbose:false},units:<|\"|>imperial<|\"|>}",
            json!({"city":"Oslo","options":{"limit":12,"verbose":false},"units":"imperial"}),
        ),
        (
            "{city:<|\"|>Oslo<|\"|>,units:<|\"|>metric<|\"|>}",
            json!({"city":"Oslo","units":"metric"}),
        ),
    ] {
        let output = format!("<|tool_call>call:forecast{arguments}<tool_call|>");
        let transcript = parse(&prepared, &output).unwrap();
        assert_eq!(transcript.calls.len(), 1, "{output}");
        assert_eq!(transcript.calls[0].0, "forecast");
        assert_eq!(
            serde_json::from_str::<Value>(&transcript.calls[0].1).unwrap(),
            expected,
            "{output}"
        );
    }
    // Keys out of order, a missing required key, an undeclared key and values
    // outside their schema do not parse.
    for arguments in [
        "{units:<|\"|>metric<|\"|>,city:<|\"|>Oslo<|\"|>}",
        "{city:<|\"|>Oslo<|\"|>}",
        "{city:<|\"|>Oslo<|\"|>,units:<|\"|>metric<|\"|>,zone:1}",
        "{city:<|\"|>Oslo<|\"|>,units:<|\"|>kelvin<|\"|>}",
        "{city:<|\"|>Oslo<|\"|>,Days:2.5,units:<|\"|>metric<|\"|>}",
        "{city:3,units:<|\"|>metric<|\"|>}",
    ] {
        let output = format!("<|tool_call>call:forecast{arguments}<tool_call|>");
        let parsed = parse(&prepared, &output);
        assert!(
            parsed
                .as_ref()
                .map_or(true, |transcript| transcript.calls.is_empty()),
            "{output} parsed as {parsed:?}"
        );
    }
    assert!(prepared.description().relaxations.is_empty());
    // Constraints the dictionary syntax cannot carry are loosened and recorded.
    for (parameters, path, keyword, reason) in [
        (
            json!({"type":"object","properties":{"city":{"type":"string","pattern":"^[A-Z]"}}}),
            "#/properties/city",
            "pattern",
            RelaxationReason::Unenforced,
        ),
        (
            json!({"type":"object","properties":{"days":{"type":"integer","minimum":1}}}),
            "#/properties/days",
            "minimum",
            RelaxationReason::Unenforced,
        ),
        (
            json!({"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":true}),
            "#",
            "additionalProperties",
            RelaxationReason::Unenforced,
        ),
        (
            json!({"type":"object","properties":{"a":{"enum":["x", "x<|\"|>y"]}}}),
            "#/properties/a",
            "enum",
            RelaxationReason::Unrepresentable,
        ),
    ] {
        request.tools =
            vec![json!({"type":"function","function":{"name":"f","parameters":parameters}})];
        let prepared = template.prepare(&request).unwrap();
        assert!(!prepared.description().grammar.is_empty());
        assert_eq!(
            prepared.description().relaxations,
            vec![Relaxation {
                subject: RelaxationSubject::Tool { name: "f".into() },
                path: path.into(),
                keyword: keyword.into(),
                reason,
            }],
            "{parameters}"
        );
    }
}

#[test]
fn gemma4_string_pattern_escapes_del_and_handles_raw_unsupported_patterns() {
    let template = Template::new(GEMMA4, &special("<bos>", "<eos>")).unwrap();

    // 1. Literal \x7f (DEL) must be escaped as \u007F inside double-quoted GBNF literals,
    //    never emitted as a raw 0x7F byte.
    let mut del_request = request(false);
    del_request.tools = vec![json!({
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {
                "type": "object",
                "properties": {
                    "s": {"type": "string", "pattern": "^a\\x7fb$"}
                },
                "required": ["s"]
            }
        }
    })];
    let del_prepared = template.prepare(&del_request).unwrap();
    let del_grammar = &del_prepared.description().grammar;
    assert!(
        !del_grammar.contains('\x7f'),
        "grammar must not contain raw DEL byte: {del_grammar:?}"
    );
    assert!(
        del_grammar.contains("\\u007F"),
        "grammar should escape DEL as \\u007F: {del_grammar:?}"
    );
    assert!(del_prepared.description().relaxations.is_empty());

    // 2. A pattern accepted by JSON-text lowering whose raw-text translation throws
    //    `unsupported_pattern` (e.g. negated full codepoint class matching nothing)
    //    as well as unsupported lookaheads and invalid regexes must fall back cleanly
    //    to `gemma4-string` with a recorded `pattern` relaxation rather than failing.
    for pattern in [
        "^[^\\u0000-\\u{10FFFF}]$",
        "^(?=foo)bar$",
        "^[unclosed",
    ] {
        let mut req = request(false);
        req.tools = vec![json!({
            "type": "function",
            "function": {
                "name": "f",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "s": {"type": "string", "pattern": pattern}
                    }
                }
            }
        })];
        let prepared = template
            .prepare(&req)
            .unwrap_or_else(|e| panic!("pattern {pattern:?} must not fail prepare: {e}"));
        assert!(!prepared.description().grammar.is_empty());
        assert_eq!(
            prepared.description().relaxations,
            vec![Relaxation {
                subject: RelaxationSubject::Tool { name: "f".into() },
                path: "#/properties/s".into(),
                keyword: "pattern".into(),
                reason: RelaxationReason::Unenforced,
            }],
            "pattern {pattern:?}"
        );
    }
}

#[test]
fn family_templates_render_tools_and_parse_reasoning_and_calls() {
    let mut failures = Vec::new();
    for family in families() {
        let template = Template::new(family.source, &family.special).unwrap();
        let prepared = match template.prepare(&request(family.enable_thinking)) {
            Ok(prepared) => prepared,
            Err(error) => {
                failures.push(format!("{}: {error}", family.name));
                continue;
            }
        };
        let description = prepared.description();
        if !description.prompt.ends_with(family.generation_prompt)
            || !description.prompt.contains("get_weather")
        {
            failures.push(format!(
                "{}: prompt {:?} (format {})",
                family.name, description.prompt, description.format
            ));
            continue;
        }
        let transcript = match parse(&prepared, family.output) {
            Ok(transcript) => transcript,
            Err(error) => {
                failures.push(format!(
                    "{} (format {}): {error}",
                    family.name, description.format
                ));
                continue;
            }
        };
        let arguments = transcript
            .calls
            .first()
            .and_then(|(_, arguments)| serde_json::from_str::<Value>(arguments).ok());
        if transcript.reasoning.trim() != family.reasoning
            || transcript.calls.len() != 1
            || transcript.calls[0].0 != "get_weather"
            || arguments
                != Some(json!({"city": "Paris", "note": "first line\nsecond <line> & more"}))
            || !transcript.content.trim().is_empty()
        {
            failures.push(format!(
                "{} (format {}): {transcript:?}",
                family.name, description.format
            ));
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// LFM2.5 1.2B leaves opening the reasoning block to the model; the block it
/// writes is reasoning, and a reply without one is content.
#[test]
fn lfm2_5_small_parses_reasoning_the_model_opens() {
    let template = Template::new(
        LFM25_SMALL_THINKING,
        &special("<|startoftext|>", "<|im_end|>"),
    )
    .unwrap();
    let prepared = template
        .prepare(&Request::new(
            vec![json!({"role":"user","content":"Hi"})],
            946684800,
        ))
        .unwrap();
    assert!(prepared
        .description()
        .prompt
        .ends_with("<|im_start|>assistant\n"));
    let thought = parse(&prepared, "<think>x</think>y").unwrap();
    assert_eq!(
        (thought.reasoning.as_str(), thought.content.as_str()),
        ("x", "y")
    );
    let plain = parse(&prepared, "y").unwrap();
    assert_eq!(
        (plain.reasoning.as_str(), plain.content.as_str()),
        ("", "y")
    );
}

/// Muse Glimmer's template has no reasoning switch: disabled reasoning writes
/// strength none and opens the answer to the user, and the reply is content.
#[test]
fn muse_glimmer_disabled_reasoning_opens_the_answer() {
    let template = Template::new(MUSE, &special("<|begin_of_text|>", "<|end_of_text|>")).unwrap();
    let conversation = || {
        Request::new(
            vec![
                json!({"role":"system","content":"Be brief."}),
                json!({"role":"user","content":"Say hello."}),
            ],
            946684800,
        )
    };
    let default = template.prepare(&conversation()).unwrap();
    assert!(default.description().prompt.contains("Reasoning strength: high."));
    assert!(default.description().prompt.ends_with("<|eot|><|start|>assistant"));

    let mut request = conversation();
    request
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let disabled = template.prepare(&request).unwrap();
    let description = disabled.description();
    assert!(description.prompt.contains("Be brief.\n\nReasoning strength: none.\n\n"));
    assert!(description
        .prompt
        .ends_with("<|eot|><|start|>assistant to=user<|message|>"));
    assert_eq!(
        description.generation_prefix,
        "<|start|>assistant to=user<|message|>"
    );
    assert_eq!(
        parse(&disabled, "Hello.").unwrap(),
        Transcript {
            content: "Hello.".into(),
            ..Default::default()
        }
    );

    // A strength the request names is kept.
    request
        .template_arguments
        .insert("reasoning_effort".into(), json!("low"));
    let named = template.prepare(&request).unwrap();
    assert!(named.description().prompt.contains("Reasoning strength: low."));
    assert!(named
        .description()
        .prompt
        .ends_with("<|start|>assistant to=user<|message|>"));

    // With callable tools the recipient stays the model's choice.
    let mut tools = self::request(false);
    tools
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let prepared = template.prepare(&tools).unwrap();
    assert!(prepared.description().prompt.contains("Reasoning strength: none."));
    assert!(prepared.description().prompt.ends_with("<|start|>assistant"));
}

/// Muse Glimmer 1.5 replaces `reasoning_strength` with a closed
/// `reasoning_effort` domain (`low`, `medium`, `high`, `xhigh`) and adds a
/// `to=commentary` recipient for user-visible pre-tool updates.
#[test]
fn muse_glimmer_1_5_reasoning_effort_and_commentary() {
    let template = Template::new(MUSE_1_5, &special("<|begin_of_text|>", "<|end_of_text|>")).unwrap();
    let conversation = || {
        Request::new(
            vec![
                json!({"role":"system","content":"Be brief."}),
                json!({"role":"user","content":"Say hello."}),
            ],
            946684800,
        )
    };
    let default = template.prepare(&conversation()).unwrap();
    assert!(default.description().prompt.contains("Reasoning strength: 512."));
    assert!(default.description().prompt.ends_with("<|eot|><|start|>assistant"));

    // Disabled reasoning drops effort to low (8) and opens to=user without crashing.
    let mut request = conversation();
    request
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let disabled = template.prepare(&request).unwrap();
    assert!(disabled.description().prompt.contains("Reasoning strength: 8."));
    assert!(disabled
        .description()
        .prompt
        .ends_with("<|eot|><|start|>assistant to=user<|message|>"));
    assert_eq!(
        parse(&disabled, "Hello.").unwrap(),
        Transcript {
            content: "Hello.".into(),
            ..Default::default()
        }
    );

    // Explicit reasoning_effort overrides the disabled default.
    request
        .template_arguments
        .insert("reasoning_effort".into(), json!("medium"));
    let named = template.prepare(&request).unwrap();
    assert!(named.description().prompt.contains("Reasoning strength: 32."));

    // Tool turns accept to=commentary between to=self and tool calls, publishing
    // commentary as user-visible content while keeping to=self as reasoning.
    let mut tools = self::request(false);
    tools
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let prepared = template.prepare(&tools).unwrap();
    assert!(prepared.description().prompt.contains("Reasoning strength: 8."));
    assert!(prepared.description().prompt.ends_with("<|start|>assistant"));
    let parsed = parse(
        &prepared,
        " to=self<|message|>Need Paris weather.<|eom|><|start|>assistant to=commentary<|message|>Checking Paris weather now.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"note\">urgent</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
    )
    .unwrap();
    assert_eq!(parsed.reasoning, "Need Paris weather.");
    assert_eq!(parsed.content, "Checking Paris weather now.");
    assert_eq!(parsed.calls.len(), 1);
    assert_eq!(parsed.calls[0].0, "get_weather");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&parsed.calls[0].1).unwrap(),
        json!({"city": "Paris", "note": "urgent"})
    );

    // Unclosed commentary at end of output keeps its content.
    let truncated = parse(
        &prepared,
        " to=commentary<|message|>Working on it...",
    )
    .unwrap();
    assert_eq!(truncated.reasoning, "");
    assert_eq!(truncated.content, "Working on it...");
    assert!(truncated.calls.is_empty());
}

/// A generic autoparser template whose generation prompt unconditionally opens
/// a tag-based reasoning block (without reading `enable_thinking`) closes the
/// empty block when `enable_thinking` is explicitly false, and parses replies
/// with zero reasoning for plain content, tool calls, and JSON schema output.
#[test]
fn autoparser_closes_unconditionally_opened_reasoning_when_disabled() {
    const OPEN_THINK_TEMPLATE: &str = r#"{%- for m in messages -%}
{%- if m.role == 'user' -%}<|user|>{{ m.content }}
{%- elif m.role == 'assistant' -%}<|assistant|>{%- if m.reasoning_content is defined -%}<think>{{ m.reasoning_content }}</think>{%- else -%}<think></think>{%- endif -%}{{ m.content or '' }}
{%- if m.tool_calls -%}{%- for tc in m.tool_calls -%}<tool_call>{{ tc.function.name }}<arg_key>city</arg_key><arg_value>{{ tc.function.arguments.city }}</arg_value></tool_call>{%- endfor -%}{%- endif -%}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|assistant|><think>{%- endif -%}"#;

    let template = Template::new(OPEN_THINK_TEMPLATE, &Default::default()).unwrap();
    let base = || {
        Request::new(
            vec![json!({"role":"user","content":"Say hello."})],
            946684800,
        )
    };

    // Default (thinking enabled): prompt opens <think>.
    let enabled = template.prepare(&base()).unwrap();
    assert!(enabled.description().prompt.ends_with("<|assistant|><think>"));
    assert_eq!(enabled.description().generation_prefix, "<|assistant|><think>");
    assert_eq!(
        parse(&enabled, "Plan.</think>Hello.").unwrap(),
        Transcript {
            reasoning: "Plan.".into(),
            content: "Hello.".into(),
            ..Default::default()
        }
    );

    // Explicitly disabled: autoparser closes <think></think> and disables reasoning extraction.
    let mut disabled_req = base();
    disabled_req
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let disabled = template.prepare(&disabled_req).unwrap();
    let desc = disabled.description();
    assert!(desc.prompt.ends_with("<|assistant|><think></think>"));
    assert_eq!(desc.generation_prefix, "<|assistant|><think></think>");
    assert_eq!(
        parse(&disabled, "  Hello.").unwrap(),
        Transcript {
            content: "  Hello.".into(),
            ..Default::default()
        }
    );

    // JSON schema with thinking disabled: grammar starts at the closed prefix.
    let mut schema_req = disabled_req.clone();
    schema_req.json_schema = Some(json!({
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"]
    }));
    let schema_prepared = template.prepare(&schema_req).unwrap();
    assert_eq!(
        schema_prepared.description().grammar_initial_prefix,
        "<|assistant|><think></think>"
    );
    assert_eq!(
        parse(&schema_prepared, "{\"answer\": 42}").unwrap(),
        Transcript {
            content: "{\"answer\": 42}".into(),
            ..Default::default()
        }
    );
}

/// LFM3 1.7B uses XML `<tool_call><function=...><parameter=...>` tool calls
/// (the Qwen3-Coder specialized handler) and closes `<think></think>` when
/// `enable_thinking` is false. Verify that disabled thinking matches the closed
/// prefix literally with reasoning extraction disabled across plain text, tool
/// calls, and JSON schema, that an unconditionally opened Qwen3-Coder template
/// closes its open `<think>`, and that an LFM2 template closing `<think></think>`
/// also disables reasoning extraction cleanly.
#[test]
fn lfm3_and_lfm2_closed_prefix_disable_reasoning_extraction() {
    let lfm3 = Template::new(LFM3, &special("<|startoftext|>", "<|im_end|>")).unwrap();
    let base = || {
        Request::new(
            vec![json!({"role":"user","content":"What is 2 + 2?"})],
            946684800,
        )
    };

    // Default (thinking enabled): opens `<think>` and parses reasoning + content.
    let enabled = lfm3.prepare(&base()).unwrap();
    assert!(enabled
        .description()
        .prompt
        .ends_with("<|im_start|>assistant\n<think>"));
    assert_eq!(
        enabled.description().generation_prefix,
        "<|im_start|>assistant\n<think>"
    );
    assert_eq!(
        parse(&enabled, "2 + 2 = 4.</think>4").unwrap(),
        Transcript {
            reasoning: "2 + 2 = 4.".into(),
            content: "4".into(),
            ..Default::default()
        }
    );

    // Disabled thinking (`reasoning_effort: none` -> `enable_thinking: false`):
    // renders `<think></think>`, disables reasoning extraction, and preserves leading whitespace.
    let mut disabled_req = base();
    disabled_req
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let disabled = lfm3.prepare(&disabled_req).unwrap();
    let desc = disabled.description();
    assert!(desc.prompt.ends_with("<|im_start|>assistant\n<think></think>"));
    assert_eq!(desc.generation_prefix, "<|im_start|>assistant\n<think></think>");
    assert_eq!(
        parse(&disabled, "  4").unwrap(),
        Transcript {
            content: "  4".into(),
            ..Default::default()
        }
    );

    // JSON schema with thinking disabled: grammar starts at the closed prefix with no `<think>` rule.
    let mut schema_req = disabled_req.clone();
    schema_req.json_schema = Some(json!({
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"]
    }));
    let schema_prepared = lfm3.prepare(&schema_req).unwrap();
    assert_eq!(
        schema_prepared.description().grammar_initial_prefix,
        "<|im_start|>assistant\n<think></think>"
    );
    assert!(
        !schema_prepared.description().grammar.contains("reasoning-text"),
        "disabled-thinking JSON schema grammar must not contain reasoning rules"
    );
    assert_eq!(
        parse(&schema_prepared, "{\"answer\": 4}").unwrap(),
        Transcript {
            content: "{\"answer\": 4}".into(),
            ..Default::default()
        }
    );

    // Tool calls with thinking disabled: grammar starts at the closed prefix with no `<think>` rule.
    let mut tool_req = self::request(false);
    tool_req
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let tool_prepared = lfm3.prepare(&tool_req).unwrap();
    assert_eq!(
        tool_prepared.description().grammar_initial_prefix,
        "<|im_start|>assistant\n<think></think>"
    );
    assert!(
        !tool_prepared.description().grammar.contains("reasoning-text"),
        "disabled-thinking tool grammar must not contain reasoning rules"
    );
    assert_eq!(
        parse(
            &tool_prepared,
            "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=note>\nclear\n</parameter>\n</function>\n</tool_call>"
        )
        .unwrap(),
        Transcript {
            calls: vec![(
                "get_weather".into(),
                "{\"city\":\"Paris\",\"note\":\"clear\"}".into(),
            )],
            ..Default::default()
        }
    );

    // An unconditionally opened Qwen3-Coder template closes `<think>` when disabled.
    const OPEN_QWEN3_CODER: &str = r#"{%- for m in messages -%}
<|im_start|>{{ m.role }}
{{ m.content or '' }}
{%- if m.tool_calls -%}{%- for tc in m.tool_calls -%}<tool_call>
<function={{ tc.function.name }}>
<parameter=city>
{{ tc.function.arguments.city }}
</parameter>
</function>
</tool_call>{%- endfor -%}{%- endif -%}<|im_end|>
{%- endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
<think>{%- endif -%}"#;
    let open_qwen = Template::new(OPEN_QWEN3_CODER, &Default::default()).unwrap();
    let open_disabled = open_qwen.prepare(&disabled_req).unwrap();
    assert!(open_disabled
        .description()
        .prompt
        .ends_with("<|im_start|>assistant\n<think></think>"));
    assert_eq!(
        parse(&open_disabled, "Direct answer.").unwrap(),
        Transcript {
            content: "Direct answer.".into(),
            ..Default::default()
        }
    );

    // An LFM2 template that closes `<think></think>` on `enable_thinking=false`
    // disables reasoning extraction and starts JSON schema directly after the closed block.
    const TOGGLE_LFM2: &str = r#"{%- if tools -%}<|im_start|>system
<|tool_list_start|>[{{ tools | map('tojson') | join(', ') }}]<|tool_list_end|><|im_end|>
{%- endif -%}
{%- for m in messages -%}<|im_start|>{{ m.role }}
{{ m.content or '' }}<|im_end|>
{%- endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
{% if enable_thinking is defined and enable_thinking is false -%}<think></think>{%- else -%}<think>{%- endif -%}{%- endif -%}"#;
    let toggle_lfm2 = Template::new(TOGGLE_LFM2, &Default::default()).unwrap();
    let lfm2_disabled = toggle_lfm2.prepare(&disabled_req).unwrap();
    assert_eq!(
        lfm2_disabled.description().generation_prefix,
        "<|im_start|>assistant\n<think></think>"
    );
    assert_eq!(
        parse(&lfm2_disabled, "Direct answer.").unwrap(),
        Transcript {
            content: "Direct answer.".into(),
            ..Default::default()
        }
    );
    let lfm2_schema = toggle_lfm2.prepare(&schema_req).unwrap();
    assert_eq!(
        lfm2_schema.description().grammar_initial_prefix,
        "<|im_start|>assistant\n<think></think>"
    );
    assert!(
        !lfm2_schema.description().grammar.contains("reasoning-block"),
        "disabled-thinking LFM2 schema grammar must not contain reasoning-block"
    );
    assert_eq!(
        parse(&lfm2_schema, "{\"answer\": 4}").unwrap(),
        Transcript {
            content: "{\"answer\": 4}".into(),
            ..Default::default()
        }
    );
}

#[test]
fn inkling2_supports_reasoning_tools_disabled_thinking_and_media_markers() {
    let template = Template::new(INKLING2, &special("", "<|content_model_end_sampling|>")).unwrap();

    // 1. Default chat: separates reasoning and final text, strips EOS marker.
    let chat_req = Request::new(
        vec![json!({"role":"user","content":"What is 2+2?"})],
        946684800,
    );
    let chat_prepared = template.prepare(&chat_req).unwrap();
    assert_eq!(
        parse(
            &chat_prepared,
            "<|message_model|><|content_thinking|>2+2 is 4.<|end_message|><|message_model|><|content_text|>4<|end_message|><|content_model_end_sampling|>"
        )
        .unwrap(),
        Transcript {
            reasoning: "2+2 is 4.".into(),
            content: "4".into(),
            ..Default::default()
        }
    );

    // 2. Disabled thinking sets reasoning_effort=none (0) and prefills <|message_model|><|content_text|>.
    let mut disabled_req = Request::new(
        vec![json!({"role":"user","content":"Say hi"})],
        946684800,
    );
    disabled_req
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let disabled_prepared = template.prepare(&disabled_req).unwrap();
    assert!(disabled_prepared
        .description()
        .prompt
        .contains("Thinking effort level: 0<|end_message|>"));
    assert_eq!(
        disabled_prepared.description().generation_prefix,
        "<|message_model|><|content_text|>"
    );
    assert!(disabled_prepared
        .description()
        .additional_stops
        .contains(&"<|end_message|>".to_string()));
    assert_eq!(
        parse(&disabled_prepared, "Hi!").unwrap(),
        Transcript {
            content: "Hi!".into(),
            ..Default::default()
        }
    );
    assert_eq!(
        parse(&disabled_prepared, "Hi!<|end_message|><|content_model_end_sampling|>").unwrap(),
        Transcript {
            content: "Hi!".into(),
            ..Default::default()
        }
    );

    // 3. Multimodal user message: internal media_marker converts into Inkling 2's image message.
    let img_req = Request::new(
        vec![json!({
            "role": "user",
            "content": [
                {"type": "media_marker", "text": "<|content_image|><|unused_200054|><|end_message|>"},
                {"type": "text", "text": "What color is this?"}
            ]
        })],
        946684800,
    );
    let img_prepared = template.prepare(&img_req).unwrap();
    assert!(img_prepared
        .description()
        .prompt
        .contains("<|message_user|><|content_image|><|unused_200054|><|end_message|><|message_user|><|content_text|>What color is this?<|end_message|>"));

    // 3b. Plain user text containing literal Inkling 2 image placeholder tokens must
    // stay inside <|content_text|> and must NOT be hijacked into an image message.
    let literal_text = "Explain <|content_image|><|unused_200054|><|end_message|> literally.";
    let literal_req = Request::new(
        vec![json!({"role": "user", "content": literal_text})],
        946684800,
    );
    let literal_prepared = template.prepare(&literal_req).unwrap();
    assert!(
        literal_prepared
            .description()
            .prompt
            .contains(&format!("<|message_user|><|content_text|>{literal_text}<|end_message|>")),
        "literal text was hijacked: {}",
        literal_prepared.description().prompt
    );
    assert!(
        !literal_prepared
            .description()
            .prompt
            .contains("<|message_user|><|content_image|>"),
        "plain user text must not become an image message: {}",
        literal_prepared.description().prompt
    );

    // 3c. Mixed real image (custom sentinel media_marker) + literal Inkling 2 image
    // placeholder text (including mask-collision text) emits the sentinel ONLY at the
    // real image position and preserves literal placeholder text verbatim.
    let sentinel = "MAGNITUDE_MEDIA_MARKER_0";
    let mixed_req = Request::new(
        vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Before <|content_image|><|unused_200054|><|end_message|> and __INKLING2_IMG_MASK_0__"},
                {"type": "media_marker", "text": sentinel},
                {"type": "text", "text": "After <|content_image|><|unused_200054|><|end_message|>"}
            ]
        })],
        946684800,
    );
    let mixed_prepared = template.prepare(&mixed_req).unwrap();
    let mixed_prompt = &mixed_prepared.description().prompt;
    assert_eq!(
        mixed_prompt.matches(sentinel).count(),
        1,
        "sentinel must appear exactly once for the real image: {mixed_prompt}"
    );
    assert!(
        mixed_prompt.contains(
            "<|message_user|><|content_text|>Before <|content_image|><|unused_200054|><|end_message|> and __INKLING2_IMG_MASK_0__<|end_message|><|message_user|>MAGNITUDE_MEDIA_MARKER_0<|message_user|><|content_text|>After <|content_image|><|unused_200054|><|end_message|><|end_message|>"
        ),
        "unexpected mixed prompt: {mixed_prompt}"
    );

    // 4. Multi-turn tool history with string arguments parses to JSON objects cleanly.
    let mut history_req = request(false);
    history_req.messages = vec![
        json!({"role":"user","content":"Weather in Paris?"}),
        json!({
            "role":"assistant",
            "content":"",
            "tool_calls":[{
                "id":"call_1",
                "type":"function",
                "function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"note\":\"ok\"}"}
            }]
        }),
        json!({"role":"tool","tool_call_id":"call_1","content":"20C sunny"}),
    ];
    let history_prepared = template.prepare(&history_req).unwrap();
    assert!(history_prepared
        .description()
        .prompt
        .contains("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"note\":\"ok\"}}<|end_message|>"));
    assert!(history_prepared
        .description()
        .prompt
        .contains("<|message_tool|>get_weather<|content_text|>20C sunny<|end_message|>"));
}

#[test]
fn ergo_template_rendering_and_parsing() {
    let template = Template::new(ERGO, &special("<bos>", "<ctrl100>")).unwrap();

    // 1. Default system prompt, user turn, and thinking generation prompt.
    let chat_req = Request::new(
        vec![json!({"role":"user","content":"What is 2+2?"})],
        946684800,
    );
    let chat_prepared = template.prepare(&chat_req).unwrap();
    let chat_desc = chat_prepared.description();
    assert!(chat_desc
        .prompt
        .starts_with("System<ctrl0>You are Ergo, a model built by Amazon."));
    assert!(chat_desc
        .prompt
        .ends_with("<ctrl100>\nUser<ctrl0>What is 2+2?<ctrl100>\nAssistant<ctrl0><ctrl1>"));
    assert_eq!(chat_desc.generation_prefix, "\nAssistant<ctrl0><ctrl1>");
    assert!(chat_desc.supports_thinking);
    assert_eq!(chat_desc.thinking_start, "<ctrl1>");
    assert_eq!(chat_desc.thinking_ends, vec!["<ctrl2>"]);
    assert!(chat_desc.additional_stops.contains(&"<ctrl100>".to_string()));
    assert!(chat_desc.additional_stops.contains(&"<eos>".to_string()));

    // Full + byte-at-a-time streaming parse of reasoning + content + <ctrl100>.
    assert_eq!(
        parse(&chat_prepared, "2+2 is 4.<ctrl2>The answer is 4.<ctrl100>").unwrap(),
        Transcript {
            reasoning: "2+2 is 4.".into(),
            content: "The answer is 4.".into(),
            ..Default::default()
        }
    );

    // Unclosed reasoning (truncated before <ctrl2>).
    assert_eq!(
        parse(&chat_prepared, "Still thinking about 2+2").unwrap(),
        Transcript {
            reasoning: "Still thinking about 2+2".into(),
            ..Default::default()
        }
    );

    // 2. Disabled thinking: generation prompt ends with <ctrl1><ctrl2>, no reasoning emitted.
    let mut disabled_req = Request::new(
        vec![json!({"role":"user","content":"Say hi"})],
        946684800,
    );
    disabled_req
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let disabled_prepared = template.prepare(&disabled_req).unwrap();
    assert_eq!(
        disabled_prepared.description().generation_prefix,
        "\nAssistant<ctrl0><ctrl1><ctrl2>"
    );
    assert!(disabled_prepared
        .description()
        .prompt
        .ends_with("\nAssistant<ctrl0><ctrl1><ctrl2>"));
    assert_eq!(
        parse(&disabled_prepared, "Hi there!<ctrl100>").unwrap(),
        Transcript {
            content: "Hi there!".into(),
            ..Default::default()
        }
    );

    // 3. Tools + reasoning + content + multiple parallel tool calls (streaming byte-at-a-time).
    let mut tools_req = request(true);
    tools_req.tools.push(json!({"type":"function","function":{
        "name":"get_time","description":"Get current time",
        "parameters":{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}
    }}));
    let tools_prepared = template.prepare(&tools_req).unwrap();
    assert!(tools_prepared
        .description()
        .prompt
        .contains("The tool definition is:\n\n```json\n"));
    let multi_output = concat!(
        "Need weather and time.<ctrl2>",
        "Checking both now.",
        "<ctrl3>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"note\":\"warm\"}}<ctrl4>",
        "<ctrl3>{\"name\":\"get_time\",\"arguments\":{\"tz\":\"Europe/Paris\"}}<ctrl4>",
        "<ctrl100>"
    );
    let parsed_multi = parse(&tools_prepared, multi_output).unwrap();
    assert_eq!(parsed_multi.reasoning, "Need weather and time.");
    assert_eq!(parsed_multi.content, "Checking both now.");
    assert_eq!(parsed_multi.calls.len(), 2);
    assert_eq!(parsed_multi.calls[0].0, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed_multi.calls[0].1).unwrap(),
        json!({"city": "Paris", "note": "warm"})
    );
    assert_eq!(parsed_multi.calls[1].0, "get_time");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed_multi.calls[1].1).unwrap(),
        json!({"tz": "Europe/Paris"})
    );

    // 4. Disabled thinking with tools.
    let mut tools_no_think = request(false);
    tools_no_think
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let tools_no_think_prepared = template.prepare(&tools_no_think).unwrap();
    let parsed_no_think = parse(
        &tools_no_think_prepared,
        "<ctrl3>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Lyon\",\"note\":\"ok\"}}<ctrl4><ctrl100>",
    )
    .unwrap();
    assert_eq!(parsed_no_think.reasoning, "");
    assert_eq!(parsed_no_think.content, "");
    assert_eq!(parsed_no_think.calls.len(), 1);
    assert_eq!(parsed_no_think.calls[0].0, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed_no_think.calls[0].1).unwrap(),
        json!({"city": "Lyon", "note": "ok"})
    );

    // 5. Multi-turn with custom system prompt, assistant tool call, and CodeExecutor tool result.
    let mut history_req = request(true);
    history_req.messages = vec![
        json!({"role":"system","content":"Be concise."}),
        json!({"role":"user","content":"Weather in Paris?"}),
        json!({
            "role":"assistant",
            "reasoning_content":"I should call get_weather.",
            "content":"",
            "tool_calls":[{
                "id":"call_1",
                "type":"function",
                "function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"note\":\"ok\"}"}
            }]
        }),
        json!({"role":"tool","tool_call_id":"call_1","content":"20C sunny"}),
    ];
    let history_prepared = template.prepare(&history_req).unwrap();
    let prompt = &history_prepared.description().prompt;
    assert!(prompt.starts_with("System<ctrl0>Be concise.\nThe tool definition is:"));
    assert!(prompt.contains(
        "\nAssistant<ctrl0><ctrl1>I should call get_weather.<ctrl2><ctrl3>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"note\":\"ok\"}}<ctrl4><ctrl100>"
    ));
    assert!(prompt.contains("\nCodeExecutor<ctrl0>20C sunny<ctrl100>\nAssistant<ctrl0><ctrl1>"));
}

/// Multimodal DeepSeek-V4.1 templates (those carrying `<｜deepseek_image｜>`)
/// preserve typed `media_marker` parts as `{"type": "image"}` so the template
/// joins image and text parts with `"\n\n"` (matching upstream `chat_template.jinja`)
/// while rewriting custom runtime sentinels back ONLY at real image slots and
/// leaving literal `<｜deepseek_image｜>` text verbatim.
#[test]
fn deepseek41_multimodal_renders_double_newline_and_custom_markers() {
    let source = r#"{%- set IMG = "<｜deepseek_image｜>" -%}
{%- macro joined_text(content) -%}
    {%- if content is string -%}{{- content -}}
    {%- elif content is iterable -%}
        {%- set ns = namespace(parts=[]) -%}
        {%- for p in content -%}
            {%- if p.type == "text" -%}{%- set ns.parts = ns.parts + [p.text] -%}
            {%- elif p.type in ["image", "image_url"] -%}{%- set ns.parts = ns.parts + [IMG] -%}
            {%- endif -%}
        {%- endfor -%}
        {{- ns.parts | join("\n\n") -}}
    {%- endif -%}
{%- endmacro -%}
{{- "<｜begin▁of▁sentence｜>" -}}
{%- for m in messages -%}
    {%- if m.role == "user" -%}
        {{- "<｜User｜>" ~ joined_text(m.content) -}}
    {%- elif m.role == "assistant" -%}
        {{- "<｜Assistant｜>" ~ joined_text(m.content) ~ "<｜end▁of▁sentence｜>" -}}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- "<｜Assistant｜><think>\n" -}}{%- endif -%}
{#- <｜DSML｜ calls> -#}"#;

    let template = Template::new(
        source,
        &special("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"),
    )
    .unwrap();

    // 1. Default image marker + text joined with "\n\n".
    let req = Request::new(
        vec![json!({
            "role": "user",
            "content": [
                {"type": "media_marker", "text": "<｜deepseek_image｜>"},
                {"type": "text", "text": "Describe this"}
            ]
        })],
        946684800,
    );
    let prepared = template.prepare(&req).unwrap();
    let prompt = &prepared.description().prompt;
    assert_eq!(
        prompt,
        "<｜begin▁of▁sentence｜><｜User｜><｜deepseek_image｜>\n\nDescribe this<｜Assistant｜><think>\n",
        "multimodal DeepSeek-V4.1 must separate image and text with \\n\\n"
    );

    // 2. Custom sentinel marker + literal `<｜deepseek_image｜>` in text.
    let sentinel = "MAGNITUDE_MEDIA_MARKER_0";
    let mixed_req = Request::new(
        vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Before <｜deepseek_image｜> and __TEMPLATE_IMG_MASK_0__"},
                {"type": "media_marker", "text": sentinel},
                {"type": "text", "text": "After <｜deepseek_image｜>"}
            ]
        })],
        946684800,
    );
    let mixed_prepared = template.prepare(&mixed_req).unwrap();
    let mixed_prompt = &mixed_prepared.description().prompt;
    assert_eq!(
        mixed_prompt.matches(sentinel).count(),
        1,
        "custom sentinel must appear exactly once: {mixed_prompt}"
    );
    assert_eq!(
        mixed_prompt,
        "<｜begin▁of▁sentence｜><｜User｜>Before <｜deepseek_image｜> and __TEMPLATE_IMG_MASK_0__\n\nMAGNITUDE_MEDIA_MARKER_0\n\nAfter <｜deepseek_image｜><｜Assistant｜><think>\n",
        "literal image placeholder must remain verbatim while real image uses sentinel"
    );
}

#[test]
fn tools_and_json_schema_compose_across_all_families_byte_by_byte() {
    use magnitude_templates::ToolChoice;

    const COHERE2MOE: &str = include_str!("assets/synthetic-cohere2moe.jinja");
    const DEEPSEEK: &str = include_str!("assets/DeepSeek-V3.2.jinja");
    const GPT_OSS: &str = include_str!("assets/synthetic-gpt-oss.jinja");
    const KIMI_K2: &str = include_str!("assets/Kimi-K2-Thinking.jinja");
    const KIMI_K3: &str = include_str!("assets/synthetic-kimi-k3.jinja");
    const LLAMA32: &str = include_str!("assets/Llama-3.2-3B-Instruct.jinja");
    const MINIMAX_M3: &str = include_str!("assets/synthetic-minimax-m3.jinja");
    const MINISTRAL3: &str = include_str!("assets/synthetic-ministral3.jinja");
    const QWEN3: &str = include_str!("assets/Qwen-Qwen3-0.6B.jinja");
    const QWEN35: &str = include_str!("assets/Qwen3.5-4B.jinja");

    const FUNCTIONARY_V32: &str = r#"{%- for m in messages -%}<|start_header_id|>{{ m.role }}<|end_header_id|>

{%- if m.role == "assistant" -%}>>>all
{{ m.content or '' }}{%- else -%}{{ m.content }}{%- endif -%}<|eot_id|>{%- endfor -%}{%- if add_generation_prompt -%}<|start_header_id|>assistant<|end_header_id|>

>>>{%- endif -%}{# >>>${recipient} #}"#;

    const GIGACHAT_V3: &str = r#"{%- for m in messages -%}{{ m.role }}<|role_sep|>
{{ m.content or '' }}<|message_sep|>

{%- endfor -%}{%- if add_generation_prompt -%}assistant<|role_sep|>
{% endif %}"#;

    struct Case {
        name: &'static str,
        source: &'static str,
        special: SpecialTokens,
        enable_thinking: Option<bool>,
        tool_output: &'static str,
        json_output: &'static str,
        expected_reasoning: &'static str,
    }

    let cases = vec![
        Case {
            name: "cohere2moe",
            source: COHERE2MOE,
            special: special("", "<|END_OF_TURN_TOKEN|>"),
            enable_thinking: None,
            tool_output: "Need tool.<|END_THINKING|><|START_ACTION|>[{\"tool_call_id\":\"0\",\"tool_name\":\"get_weather\",\"parameters\":{\"city\":\"Paris\",\"note\":\"ok\"}}]<|END_ACTION|><|END_OF_TURN_TOKEN|>",
            json_output: "Direct answer.<|END_THINKING|><|START_TEXT|>{\"answer\":\"sunny\"}<|END_TEXT|><|END_OF_TURN_TOKEN|>",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "qwen3.5",
            source: QWEN35,
            special: special("", "<|im_end|>"),
            enable_thinking: Some(true),
            tool_output: "Need tool.\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=note>\nok\n</parameter>\n</function>\n</tool_call>",
            json_output: "Direct answer.\n</think>\n\n{\"answer\":\"sunny\"}",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "deepseek",
            source: DEEPSEEK,
            special: special("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"),
            enable_thinking: Some(true),
            tool_output: "Need tool.</think>\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n<｜DSML｜parameter name=\"note\" string=\"true\">ok</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
            json_output: "Direct answer.</think>\n\n```json\n{\"answer\":\"sunny\"}\n```",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "gemma4",
            source: GEMMA4,
            special: special("<bos>", "<eos>"),
            enable_thinking: Some(true),
            tool_output: "<|channel>thought\nNeed tool.<channel|><|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,note:<|\"|>ok<|\"|>}<tool_call|>",
            json_output: "<|channel>thought\nDirect answer.<channel|>```json\n{\"answer\":\"sunny\"}\n```",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "gpt-oss",
            source: GPT_OSS,
            special: special("", "<|return|>"),
            enable_thinking: None,
            tool_output: "<|channel|>analysis<|message|>Need tool.<|end|><|start|>assistant<|channel|>commentary to=functions.get_weather<|message|>{\"city\":\"Paris\",\"note\":\"ok\"}",
            json_output: "<|channel|>analysis<|message|>Direct answer.<|end|><|start|>assistant<|channel|>final<|message|>{\"answer\":\"sunny\"}",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "ministral3",
            source: MINISTRAL3,
            special: special("<s>", "</s>"),
            enable_thinking: None,
            tool_output: "[THINK]Need tool.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\",\"note\":\"ok\"}",
            json_output: "[THINK]Direct answer.[/THINK]```json\n{\"answer\":\"sunny\"}\n```",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "minimax-m3",
            source: MINIMAX_M3,
            special: special("]~!b[", "[e~["),
            enable_thinking: None,
            tool_output: "<mm:think>Need tool.</mm:think>]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"get_weather\">]<]minimax[>[<city>Paris]<]minimax[>[</city>]<]minimax[>[<note>ok]<]minimax[>[</note>]<]minimax[>[</invoke>]<]minimax[>[</tool_call>",
            json_output: "<mm:think>Direct answer.</mm:think>```json\n{\"answer\":\"sunny\"}\n```",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "ergo",
            source: ERGO,
            special: special("<bos>", "<ctrl100>"),
            enable_thinking: Some(true),
            tool_output: "Need tool.<ctrl2><ctrl3>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"note\":\"ok\"}}<ctrl4><ctrl100>",
            json_output: "Direct answer.<ctrl2>{\"answer\":\"sunny\"}<ctrl100>",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "inkling2",
            source: INKLING2,
            special: special("", "<|content_model_end_sampling|>"),
            enable_thinking: None,
            tool_output: "<|message_model|><|content_thinking|>Need tool.<|end_message|><|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":{\"city\":\"Paris\",\"note\":\"ok\"}}<|end_message|><|content_model_end_sampling|>",
            json_output: "<|message_model|><|content_thinking|>Direct answer.<|end_message|><|message_model|><|content_text|>{\"answer\":\"sunny\"}<|end_message|><|content_model_end_sampling|>",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "lfm2.5",
            source: LFM25,
            special: special("<|startoftext|>", "<|im_end|>"),
            enable_thinking: None,
            tool_output: "Need tool.</think><|tool_call_start|>[get_weather(city='Paris', note='ok')]<|tool_call_end|>",
            json_output: "Direct answer.</think>{\"answer\":\"sunny\"}",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "minicpm5",
            source: MINICPM5,
            special: special("<s>", "</s>"),
            enable_thinking: None,
            tool_output: "Need tool.\n</think>\n\n<function name=\"get_weather\"><param name=\"city\">Paris</param><param name=\"note\">ok</param></function>",
            json_output: "Direct answer.\n</think>\n\n{\"answer\":\"sunny\"}",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "muse-glimmer",
            source: MUSE,
            special: special("<|begin_of_text|>", "<|end_of_text|>"),
            enable_thinking: None,
            tool_output: " to=self<|message|>Need tool.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"note\">ok</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            json_output: " to=self<|message|>Direct answer.<|eom|><|start|>assistant to=user<|message|>{\"answer\":\"sunny\"}",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "muse-glimmer-1.5",
            source: MUSE_1_5,
            special: special("<|begin_of_text|>", "<|end_of_text|>"),
            enable_thinking: None,
            tool_output: " to=self<|message|>Need tool.<|eom|><|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n<atem:parameter name=\"note\">ok</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            json_output: " to=self<|message|>Direct answer.<|eom|><|start|>assistant to=user<|message|>{\"answer\":\"sunny\"}",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "kimi-k2",
            source: KIMI_K2,
            special: special("", "<|im_end|>"),
            enable_thinking: None,
            tool_output: "<think>Need tool.</think><|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\":\"Paris\",\"note\":\"ok\"}<|tool_call_end|><|tool_calls_section_end|>",
            json_output: "<think>Direct answer.</think>{\"answer\":\"sunny\"}",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "kimi-k3",
            source: KIMI_K3,
            special: special("", "<|end_of_msg|>"),
            enable_thinking: None,
            tool_output: "Need tool.<|close|>think<|sep|><|open|>tools<|sep|><|open|>call tool=\"get_weather\" index=\"0\"<|sep|><|open|>argument key=\"city\" type=\"string\"<|sep|>Paris<|close|>argument<|sep|><|open|>argument key=\"note\" type=\"string\"<|sep|>ok<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>",
            json_output: "Direct answer.<|close|>think<|sep|><|open|>response<|sep|>{\"answer\":\"sunny\"}<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "functionary-v3.2",
            source: FUNCTIONARY_V32,
            special: special("<|begin_of_text|>", "<|eot_id|>"),
            enable_thinking: None,
            tool_output: "get_weather\n{\"city\":\"Paris\",\"note\":\"ok\"}",
            json_output: "all\n{\"answer\":\"sunny\"}",
            expected_reasoning: "",
        },
        Case {
            name: "gigachat-v3",
            source: GIGACHAT_V3,
            special: special("", "<|message_sep|>"),
            enable_thinking: None,
            tool_output: "<|message_sep|>\n\nfunction call<|role_sep|>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"note\":\"ok\"}}",
            json_output: "{\"answer\":\"sunny\"}",
            expected_reasoning: "",
        },
        Case {
            name: "autoparser-qwen3",
            source: QWEN3,
            special: special("", "<|im_end|>"),
            enable_thinking: None,
            tool_output: "<think>\nNeed tool.\n</think>\n\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"note\":\"ok\"}}\n</tool_call>",
            json_output: "<think>\nDirect answer.\n</think>\n\n{\"answer\":\"sunny\"}",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "autoparser-laguna",
            source: LAGUNA,
            special: special("〈|EOS|〉", "〈|EOS|〉"),
            enable_thinking: Some(true),
            tool_output: "Need tool.</think><tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>note</arg_key><arg_value>ok</arg_value></tool_call>",
            json_output: "Direct answer.</think>{\"answer\":\"sunny\"}",
            expected_reasoning: "Direct answer.",
        },
        Case {
            name: "autoparser-llama32-bare-json",
            source: LLAMA32,
            special: special("<|begin_of_text|>", "<|eot_id|>"),
            enable_thinking: None,
            tool_output: "{\"name\":\"get_weather\",\"parameters\":{\"city\":\"Paris\",\"note\":\"ok\"}}",
            json_output: "```json\n{\"answer\":\"sunny\"}\n```",
            expected_reasoning: "",
        },
    ];

    let schema = json!({
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": false
    });

    for case in cases {
        let template = Template::new(case.source, &case.special)
            .unwrap_or_else(|e| panic!("{}: template init failed: {e}", case.name));

        let build_req = |choice: ToolChoice, json_schema: Value| {
            let mut req = request(false);
            if let Some(thinking) = case.enable_thinking {
                req.template_arguments
                    .insert("enable_thinking".into(), json!(thinking));
            }
            req.tool_choice = choice;
            req.json_schema = Some(json_schema);
            req
        };

        // 1. AUTO + json_schema: accepts BOTH tool-call path and JSON-output path byte-by-byte.
        let auto_prep = template
            .prepare(&build_req(ToolChoice::Auto, schema.clone()))
            .unwrap_or_else(|e| panic!("{}: AUTO prepare failed: {e}", case.name));
        assert!(
            !auto_prep.description().grammar.is_empty(),
            "{}: AUTO + json_schema must produce a grammar",
            case.name
        );

        let tool_tx = parse(&auto_prep, case.tool_output)
            .unwrap_or_else(|e| panic!("{}: AUTO tool path failed: {e}", case.name));
        assert_eq!(tool_tx.calls.len(), 1, "{}: {tool_tx:?}", case.name);
        assert_eq!(tool_tx.calls[0].0, "get_weather", "{}", case.name);
        assert_eq!(
            serde_json::from_str::<Value>(&tool_tx.calls[0].1).unwrap(),
            json!({"city": "Paris", "note": "ok"}),
            "{}",
            case.name
        );
        assert!(
            tool_tx.content.trim().is_empty(),
            "{}: unexpected content on tool path: {tool_tx:?}",
            case.name
        );

        let json_tx = parse(&auto_prep, case.json_output)
            .unwrap_or_else(|e| panic!("{}: AUTO json path failed: {e}", case.name));
        assert!(json_tx.calls.is_empty(), "{}: {json_tx:?}", case.name);
        assert_eq!(
            json_tx.reasoning.trim(),
            case.expected_reasoning,
            "{}: {json_tx:?}",
            case.name
        );
        assert_eq!(
            serde_json::from_str::<Value>(json_tx.content.trim()).unwrap(),
            json!({"answer": "sunny"}),
            "{}: {json_tx:?}",
            case.name
        );

        // 2. REQUIRED + json_schema: accepts tool call, rejects JSON-only output.
        let req_prep = template
            .prepare(&build_req(ToolChoice::Required, schema.clone()))
            .unwrap_or_else(|e| panic!("{}: REQUIRED prepare failed: {e}", case.name));
        assert!(!req_prep.description().grammar.is_empty(), "{}", case.name);
        let req_tx = parse(&req_prep, case.tool_output)
            .unwrap_or_else(|e| panic!("{}: REQUIRED tool path failed: {e}", case.name));
        assert_eq!(req_tx.calls.len(), 1, "{}: {req_tx:?}", case.name);
        assert!(
            parse(&req_prep, case.json_output).is_err(),
            "{}: REQUIRED + json_schema must reject JSON-only output",
            case.name
        );

        // 3. NONE + json_schema: accepts JSON output, rejects tool call.
        let none_prep = template
            .prepare(&build_req(ToolChoice::None, schema.clone()))
            .unwrap_or_else(|e| panic!("{}: NONE prepare failed: {e}", case.name));
        assert!(!none_prep.description().grammar.is_empty(), "{}", case.name);
        let none_tx = parse(&none_prep, case.json_output)
            .unwrap_or_else(|e| panic!("{}: NONE json path failed: {e}", case.name));
        assert!(none_tx.calls.is_empty(), "{}: {none_tx:?}", case.name);
        assert_eq!(
            serde_json::from_str::<Value>(none_tx.content.trim()).unwrap(),
            json!({"answer": "sunny"}),
            "{}: {none_tx:?}",
            case.name
        );

        // 4. Empty schema `{}` is consistently treated as a valid response format.
        let empty_prep = template
            .prepare(&build_req(ToolChoice::Auto, json!({})))
            .unwrap_or_else(|e| panic!("{}: empty schema prepare failed: {e}", case.name));
        assert!(
            !empty_prep.description().grammar.is_empty(),
            "{}: empty schema {{}} must produce a grammar",
            case.name
        );
        let empty_tx = parse(&empty_prep, case.json_output)
            .unwrap_or_else(|e| panic!("{}: empty schema json path failed: {e}", case.name));
        assert_eq!(
            serde_json::from_str::<Value>(empty_tx.content.trim()).unwrap(),
            json!({"answer": "sunny"}),
            "{}",
            case.name
        );
    }
}

#[test]
fn tools_and_json_schema_handle_thinking_modes_and_interrupted_thoughts() {
    use magnitude_templates::ToolChoice;

    const QWEN35: &str = include_str!("assets/Qwen3.5-4B.jinja");
    let schema = json!({
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"]
    });

    // 1. Qwen3.5 closed-in-prefix (enable_thinking = false) + tools + json_schema.
    let qwen = Template::new(QWEN35, &special("", "<|im_end|>")).unwrap();
    let mut off_req = request(false);
    off_req
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    off_req.json_schema = Some(schema.clone());
    let off_prep = qwen.prepare(&off_req).unwrap();
    assert!(off_prep.description().generation_prefix.ends_with("</think>\n\n"));
    let json_tx = parse(&off_prep, r#"{"answer":"ok"}"#).unwrap();
    assert_eq!(json_tx.reasoning, "");
    assert_eq!(json_tx.content, r#"{"answer":"ok"}"#);
    assert!(json_tx.calls.is_empty());
    let tool_tx = parse(
        &off_prep,
        "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=note>\nhi\n</parameter>\n</function>\n</tool_call>",
    )
    .unwrap();
    assert_eq!(tool_tx.reasoning, "");
    assert_eq!(tool_tx.calls.len(), 1);

    // 2. Qwen3.5 implicit close of reasoning directly at `<tool_call>` with json_schema.
    let mut on_req = request(true);
    on_req.json_schema = Some(schema.clone());
    let on_prep = qwen.prepare(&on_req).unwrap();
    let implicit_tx = parse(
        &on_prep,
        "Calling now<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=note>\nhi\n</parameter>\n</function>\n</tool_call>",
    )
    .unwrap();
    assert_eq!(implicit_tx.reasoning.trim(), "Calling now");
    assert_eq!(implicit_tx.calls.len(), 1);

    // 3. Gemma 4 interrupted thought after a tool response + tools + json_schema.
    let gemma = Template::new(GEMMA4, &special("<bos>", "<eos>")).unwrap();
    let mut gemma_req = request(true);
    gemma_req.messages = vec![
        json!({"role": "user", "content": "Weather in Paris?"}),
        json!({"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": "get_weather", "arguments": {"city": "Paris", "note": "first"}}
        }]}),
        json!({"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\":18}"}),
    ];
    gemma_req.json_schema = Some(schema.clone());
    let gemma_prep = gemma.prepare(&gemma_req).unwrap();
    assert!(
        gemma_prep
            .description()
            .generation_prefix
            .ends_with("<|channel>thought\n"),
        "expected open thought after tool response, got {:?}",
        gemma_prep.description().generation_prefix
    );
    let interrupted = parse(
        &gemma_prep,
        "Need another check<|tool_call>call:get_weather{city:<|\"|>Lyon<|\"|>,note:<|\"|>second<|\"|>}<tool_call|>",
    )
    .unwrap();
    assert_eq!(interrupted.reasoning.trim(), "Need another check");
    assert_eq!(interrupted.calls.len(), 1);
    assert_eq!(
        serde_json::from_str::<Value>(&interrupted.calls[0].1).unwrap(),
        json!({"city": "Lyon", "note": "second"})
    );
    let answered = parse(
        &gemma_prep,
        "Done thinking.<channel|>```json\n{\"answer\":\"18C\"}\n```",
    )
    .unwrap();
    assert_eq!(answered.reasoning.trim(), "Done thinking.");
    assert_eq!(answered.content.trim(), r#"{"answer":"18C"}"#);
    assert!(answered.calls.is_empty());

    // 4. Gemma 4 with enable_thinking = false + tools + json_schema.
    let mut gemma_off = request(false);
    gemma_off
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    gemma_off.json_schema = Some(schema.clone());
    let gemma_off_prep = gemma.prepare(&gemma_off).unwrap();
    assert!(gemma_off_prep
        .description()
        .generation_prefix
        .ends_with("<|channel>thought\n<channel|>"));
    let gemma_off_json = parse(&gemma_off_prep, "```json\n{\"answer\":\"ok\"}\n```").unwrap();
    assert_eq!(gemma_off_json.reasoning, "");
    assert_eq!(gemma_off_json.content.trim(), r#"{"answer":"ok"}"#);

    // 5. DeepSeek V4 additional_context: response_format injected for AUTO/NONE, omitted for REQUIRED.
    let dsv4_source = r#"{%- set dsml_token = "｜DSML｜" -%}
{%- for m in messages -%}{{ m.role }}: {{ m.content }}{%- endfor -%}
{%- if response_format is defined -%}[HAS_RESPONSE_FORMAT]{%- endif -%}
{%- if tools is defined and tools -%}[HAS_TOOLS]{%- endif -%}
{%- if add_generation_prompt -%}<｜Assistant｜><think>{%- endif -%}
{#- <｜DSML｜tool_calls> -#}"#;
    let dsv4 = Template::new(
        dsv4_source,
        &special("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"),
    )
    .unwrap();
    let mut dsv4_auto = request(true);
    dsv4_auto.json_schema = Some(schema.clone());
    let auto_prompt = dsv4.prepare(&dsv4_auto).unwrap().description().prompt.clone();
    assert!(auto_prompt.contains("[HAS_RESPONSE_FORMAT]"), "{auto_prompt}");
    assert!(auto_prompt.contains("[HAS_TOOLS]"), "{auto_prompt}");

    let mut dsv4_req = request(true);
    dsv4_req.tool_choice = ToolChoice::Required;
    dsv4_req.json_schema = Some(schema);
    let req_prompt = dsv4.prepare(&dsv4_req).unwrap().description().prompt.clone();
    assert!(!req_prompt.contains("[HAS_RESPONSE_FORMAT]"), "{req_prompt}");
    assert!(req_prompt.contains("[HAS_TOOLS]"), "{req_prompt}");
}

#[test]
fn mistral_v15_disabled_thinking_uses_low_model_effort() {
    let source = include_str!("assets/mistralai-NemoChonk.jinja");
    let template = Template::new(source, &special("<s>", "</s>")).unwrap();
    let mut req = Request::new(vec![json!({"role": "user", "content": "Say hello."})], 0);
    req.template_arguments
        .insert("enable_thinking".into(), json!(false));

    let prepared = template.prepare(&req).unwrap();
    let prompt = &prepared.description().prompt;
    let (_, settings) = prompt.split_once("[MODEL_SETTINGS]").unwrap();
    let (settings, _) = settings.split_once("[/MODEL_SETTINGS]").unwrap();
    let settings: Value = serde_json::from_str(settings).unwrap();
    assert_eq!(settings["reasoning_effort"], "low", "{prompt}");
}

#[test]
fn mistral_v15_disabled_thinking_keeps_generated_thought_out_of_content() {
    let source = include_str!("assets/mistralai-NemoChonk.jinja");
    let template = Template::new(source, &special("<s>", "</s>")).unwrap();
    let mut req = Request::new(vec![json!({"role": "user", "content": "Say hello."})], 0);
    req.template_arguments
        .insert("enable_thinking".into(), json!(false));
    let prepared = template.prepare(&req).unwrap();
    assert_eq!(
        parse(&prepared, "[THINK]SYNTHETIC SENTINEL[/THINK]Hello!").unwrap(),
        Transcript {
            content: "Hello!".into(),
            ..Default::default()
        }
    );
    assert!(prepared.description().prompt.ends_with("[/INST]"));
    assert_eq!(
        parse(&prepared, "[THINK]Unclosed").unwrap(),
        Transcript::default()
    );

    // Changing the setting must not reuse the disabled output parser.
    req.template_arguments.remove("enable_thinking");
    req.template_arguments
        .insert("reasoning_effort".into(), json!("low"));
    let enabled = template.prepare(&req).unwrap();
    assert_eq!(
        parse(&enabled, "[THINK]SYNTHETIC SENTINEL[/THINK]Hello!").unwrap(),
        Transcript {
            content: "Hello!".into(),
            reasoning: "SYNTHETIC SENTINEL".into(),
            ..Default::default()
        }
    );
}

#[test]
fn mistral_v15_model_settings_reasoning_effort_tools_json_schema_and_images() {
    const MISTRAL_V15: &str = include_str!("assets/mistralai-NemoChonk.jinja");
    let template = Template::new(MISTRAL_V15, &special("<s>", "</s>")).unwrap();

    // 1. Default reasoning_effort is "high"; low/high/max render cleanly; invalid effort errors.
    let req_default = Request::new(
        vec![
            json!({"role": "system", "content": "Be brief."}),
            json!({"role": "user", "content": "Hi"}),
        ],
        1_700_000_000,
    );
    let prep_default = template.prepare(&req_default).unwrap();
    let desc = prep_default.description();
    assert!(
        desc.prompt.contains(r#"[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]"#)
            || desc.prompt.contains(r#"[MODEL_SETTINGS]{"reasoning_effort":"high"}[/MODEL_SETTINGS]"#),
        "expected default high effort in MODEL_SETTINGS, got: {}",
        desc.prompt
    );
    assert!(desc.preserved_tokens.contains(&"[MODEL_SETTINGS]".to_string()));
    assert!(desc.preserved_tokens.contains(&"[/MODEL_SETTINGS]".to_string()));
    assert!(desc.supports_thinking);
    assert_eq!(desc.thinking_start, "[THINK]");

    for effort in ["low", "high", "max"] {
        let mut req = req_default.clone();
        req.template_arguments
            .insert("reasoning_effort".into(), json!(effort));
        let prompt = template.prepare(&req).unwrap().description().prompt.clone();
        assert!(
            prompt.contains(&format!("\"reasoning_effort\":\"{effort}\""))
                || prompt.contains(&format!("\"reasoning_effort\": \"{effort}\"")),
            "expected {effort} in {prompt}"
        );
    }
    let mut bad_req = req_default.clone();
    bad_req
        .template_arguments
        .insert("reasoning_effort".into(), json!("medium"));
    assert!(template.prepare(&bad_req).is_err());

    // 2. Standalone json_schema: injected into [MODEL_SETTINGS], parses raw JSON after [THINK].
    let schema = json!({
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"],
        "additionalProperties": false
    });
    let mut json_req = req_default.clone();
    json_req.json_schema = Some(schema.clone());
    let json_prep = template.prepare(&json_req).unwrap();
    assert!(
        json_prep.description().prompt.contains("json_schema"),
        "expected json_schema inside [MODEL_SETTINGS]: {}",
        json_prep.description().prompt
    );
    let parsed_json = parse(
        &json_prep,
        "[THINK]Reasoning here.[/THINK]{\"answer\":\"42\"}",
    )
    .unwrap();
    assert_eq!(parsed_json.reasoning, "Reasoning here.");
    assert_eq!(parsed_json.content.trim(), r#"{"answer":"42"}"#);
    assert!(parsed_json.calls.is_empty());

    // 3. Tool calls + thinking + AUTO json_schema composition (and REQUIRED omits json_schema from MODEL_SETTINGS).
    let tools = vec![json!({
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather lookup",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }
    })];
    let mut tool_req = req_default.clone();
    tool_req.tools = tools.clone();
    tool_req.json_schema = Some(schema.clone());
    let tool_prep = template.prepare(&tool_req).unwrap();
    assert!(tool_prep.description().prompt.contains("[AVAILABLE_TOOLS]"));
    assert!(tool_prep.description().prompt.contains("json_schema"));
    let parsed_call = parse(
        &tool_prep,
        "[THINK]Need weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\"}",
    )
    .unwrap();
    assert_eq!(parsed_call.reasoning, "Need weather.");
    assert_eq!(parsed_call.calls.len(), 1);
    assert_eq!(parsed_call.calls[0].0, "get_weather");
    assert_eq!(
        serde_json::from_str::<Value>(&parsed_call.calls[0].1).unwrap(),
        json!({"city": "Paris"})
    );

    let mut req_required = tool_req.clone();
    req_required.tool_choice = magnitude_templates::ToolChoice::Required;
    let req_prep = template.prepare(&req_required).unwrap();
    assert!(!req_prep.description().prompt.contains("json_schema"));

    // 4. Image media_marker rewriting ([IMG] and [IMG][IMG_END]).
    for marker in ["[IMG]", "[IMG][IMG_END]"] {
        let img_req = Request::new(
            vec![json!({
                "role": "user",
                "content": [
                    {"type": "media_marker", "text": marker},
                    {"type": "text", "text": "Describe this."}
                ]
            })],
            1_700_000_000,
        );
        let img_prompt = template.prepare(&img_req).unwrap().description().prompt.clone();
        assert!(
            img_prompt.contains(&format!("[INST]{marker}Describe this.[/INST]")),
            "expected {marker} in prompt: {img_prompt}"
        );
    }

    // 5. Literal `[IMG]` inside `json_schema` (both object keys and descriptions
    //    in `[MODEL_SETTINGS]`) and user text must NOT steal an image marker.
    let sentinel = "<|mag_media_0|>";
    let mut collision_req = Request::new(
        vec![json!({
            "role": "user",
            "content": [
                {"type": "text", "text": "Literal [IMG] in text before image: "},
                {"type": "media_marker", "text": sentinel},
                {"type": "text", "text": " done."}
            ]
        })],
        1_700_000_000,
    );
    collision_req.json_schema = Some(json!({
        "type": "object",
        "properties": {
            "caption_[IMG]": {
                "type": "string",
                "description": "Must preserve literal [IMG] in MODEL_SETTINGS"
            }
        },
        "required": ["caption_[IMG]"]
    }));
    let collision_prompt = template
        .prepare(&collision_req)
        .unwrap()
        .description()
        .prompt
        .clone();
    assert_eq!(
        collision_prompt.matches(sentinel).count(),
        1,
        "sentinel must appear exactly once: {collision_prompt}"
    );
    assert!(
        collision_prompt.contains("caption_[IMG]")
            && collision_prompt.contains("Must preserve literal [IMG] in MODEL_SETTINGS"),
        "literal [IMG] in json_schema key/description must survive intact: {collision_prompt}"
    );
    assert!(
        collision_prompt.contains(&format!(
            "[INST]Literal [IMG] in text before image: {sentinel} done.[/INST]"
        )),
        "sentinel must bind strictly to the image slot, not earlier literal [IMG]: {collision_prompt}"
    );

    // 5. NemoChonk starts a normal assistant turn even at the lowest effort.
    let mut no_think_req = Request::new(
        vec![json!({"role": "user", "content": "Say hello."})],
        1_700_000_000,
    );
    no_think_req
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let no_think_chat = template.prepare(&no_think_req).unwrap();
    let no_think_desc = no_think_chat.description();
    assert!(
        no_think_desc.prompt.ends_with("[/INST]"),
        "unexpected assistant prefix when enable_thinking=false: {}",
        no_think_desc.prompt
    );
    assert!(no_think_desc.generation_prefix.is_empty());
    let parsed = parse(&no_think_chat, "Hello!").unwrap();
    assert_eq!(parsed.reasoning, "");
    assert_eq!(parsed.content, "Hello!");
}

/// When `enable_thinking` is explicitly `false` (closing reasoning in the
/// generation prompt), models frequently still emit a stray leading closing
/// tag (e.g. `</think>`, `[/THINK]`, `<ctrl2>`, `<channel|>`, or a custom
/// `<|end_of_thought|>`). Every affected parser must cleanly consume an
/// optional leading stray closing tag (with optional surrounding whitespace)
/// across whole, chunked, and byte-by-byte streaming without:
/// - leaking the stray tag into `content` or `reasoning`,
/// - retracting published output on partial prefixes (`</th` -> `e`),
/// - stripping leading whitespace from normal replies with no stray tag,
/// - stripping mid-content literal mentions of the closing tag, or
/// - altering normal `enable_thinking: true` reasoning extraction.
#[test]
fn disabled_thinking_consumes_stray_leading_close_tag_across_parsers() {
    const QWEN3: &str = include_str!("assets/Qwen-Qwen3-0.6B.jinja");
    const QWEN35: &str = include_str!("assets/Qwen3.5-4B.jinja");
    const DEEPSEEK: &str = include_str!("assets/DeepSeek-V3.2.jinja");
    const DEEPSEEK41: &str =
        include_str!("../../../conversion/src/magnitude_conversion/deepseek41.jinja");
    const MINIMAX_M3: &str = include_str!("assets/synthetic-minimax-m3.jinja");
    const MISTRAL_V15: &str = include_str!("assets/mistralai-NemoChonk.jinja");
    const MINISTRAL3: &str = include_str!("assets/synthetic-ministral3.jinja");

    const CUSTOM_END_THOUGHT_AUTOPARSER: &str = r#"{%- for m in messages -%}
{%- if m.role == 'user' -%}<|user|>{{ m.content }}
{%- elif m.role == 'assistant' -%}<|assistant|>{%- if m.reasoning_content is defined -%}<|thought|>{{ m.reasoning_content }}<|end_of_thought|>{%- else -%}<|thought|><|end_of_thought|>{%- endif -%}{{ m.content or '' }}
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|assistant|><|thought|>{%- if enable_thinking is defined and enable_thinking is false -%}<|end_of_thought|>{%- endif -%}{%- endif -%}"#;

    const TOGGLE_LFM2: &str = r#"{%- if tools -%}<|im_start|>system
<|tool_list_start|>[{{ tools | map('tojson') | join(', ') }}]<|tool_list_end|><|im_end|>
{%- endif -%}
{%- for m in messages -%}<|im_start|>{{ m.role }}
{{ m.content or '' }}<|im_end|>
{%- endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
{% if enable_thinking is defined and enable_thinking is false -%}<think></think>{%- else -%}<think>{%- endif -%}{%- endif -%}"#;

    const TOGGLE_KIMI_K2: &str = r#"{%- for m in messages -%}
{%- if m.role == 'user' -%}<|im_user|>user<|im_middle|>{{ m.content or '' }}<|im_end|>
{%- elif m.role == 'assistant' -%}<|im_assistant|>assistant<|im_middle|><think>{{ m.get('reasoning_content', '') }}</think>{{ m.content or '' }}{%- if m.get('tool_calls') -%}<|tool_calls_section_begin|>{%- for tc in m.tool_calls -%}<|tool_call_begin|>functions.{{ tc.function.name }}:{{ loop.index0 }}<|tool_call_argument_begin|>{{ tc.function.arguments | tojson }}<|tool_call_end|>{%- endfor -%}<|tool_calls_section_end|>{%- endif -%}<|im_end|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|im_assistant|>assistant<|im_middle|>{%- if enable_thinking is defined and enable_thinking is false -%}<think></think>{%- endif -%}{%- endif -%}"#;

    let parse_chunks = |prepared: &magnitude_templates::PreparedRequest,
                        chunks: &[&str]|
     -> Result<Transcript, magnitude_templates::Error> {
        let mut stream = prepared.stream(1 << 16)?;
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(stream.feed(chunk.as_bytes())?);
        }
        events.extend(stream.finish(TerminalCause::Natural)?);
        let mut transcript = Transcript::default();
        for event in events {
            match event {
                Event::Content { text } => transcript.content.push_str(&text),
                Event::Reasoning { text } => transcript.reasoning.push_str(&text),
                Event::ToolStart { name, .. } => transcript.calls.push((name, String::new())),
                Event::ToolArguments { index, text } => {
                    transcript.calls[index as usize].1.push_str(&text)
                }
                Event::ToolComplete { .. } | Event::Finish { .. } => {}
            }
        }
        Ok(transcript)
    };

    let chat_req = |enable_thinking: bool| {
        let mut req = Request::new(
            vec![json!({"role": "user", "content": "Say hello."})],
            1_700_000_000,
        );
        req.template_arguments
            .insert("enable_thinking".into(), json!(enable_thinking));
        req
    };

    struct ParserCase {
        name: &'static str,
        source: &'static str,
        special: (&'static str, &'static str),
        close_tag: &'static str,
        suffix: &'static str,
        enabled_output: &'static str,
        check_mid_content: bool,
    }

    let cases = [
        ParserCase {
            name: "qwen3-coder (Qwen3.5)",
            source: QWEN35,
            special: ("<|im_start|>", "<|im_end|>"),
            close_tag: "</think>",
            suffix: "",
            enabled_output: "Plan.</think>\n\nHello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "qwen3-coder (LFM3)",
            source: LFM3,
            special: ("<|startoftext|>", "<|im_end|>"),
            close_tag: "</think>",
            suffix: "",
            enabled_output: "Plan.</think>Hello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "autoparser (Qwen3)",
            source: QWEN3,
            special: ("<|im_start|>", "<|im_end|>"),
            close_tag: "</think>",
            suffix: "",
            enabled_output: "<think>\nPlan.</think>\n\nHello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "autoparser (Laguna bare close)",
            source: LAGUNA,
            special: ("〈|EOS|〉", "〈|EOS|〉"),
            close_tag: "</think>",
            suffix: "",
            enabled_output: "Plan.</think>Hello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "autoparser (custom <|end_of_thought|>)",
            source: CUSTOM_END_THOUGHT_AUTOPARSER,
            special: ("", ""),
            close_tag: "<|end_of_thought|>",
            suffix: "",
            enabled_output: "Plan.<|end_of_thought|>Hello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "ergo",
            source: ERGO,
            special: ("<bos>", "<ctrl100>"),
            close_tag: "<ctrl2>",
            suffix: "<ctrl100>",
            enabled_output: "Plan.<ctrl2>Hello.<ctrl100>",
            check_mid_content: true,
        },
        ParserCase {
            name: "ministral3 (NemoChonk)",
            source: MISTRAL_V15,
            special: ("<s>", "</s>"),
            close_tag: "[/THINK]",
            suffix: "",
            enabled_output: "[THINK]Plan.[/THINK]Hello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "ministral3 (synthetic)",
            source: MINISTRAL3,
            special: ("<s>", "</s>"),
            close_tag: "[/THINK]",
            suffix: "",
            enabled_output: "[THINK]Plan.[/THINK]Hello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "lfm2",
            source: TOGGLE_LFM2,
            special: ("<|startoftext|>", "<|im_end|>"),
            close_tag: "</think>",
            suffix: "",
            enabled_output: "Plan.</think>Hello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "minicpm5",
            source: MINICPM5,
            special: ("<s>", "</s>"),
            close_tag: "</think>",
            suffix: "",
            enabled_output: "Plan.</think>\n\nHello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "deepseek v3.2",
            source: DEEPSEEK,
            special: ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"),
            close_tag: "</think>",
            suffix: "",
            enabled_output: "Plan.</think>Hello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "deepseek v4.1",
            source: DEEPSEEK41,
            special: ("<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"),
            close_tag: "</think>",
            suffix: "",
            enabled_output: "Plan.</think>Hello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "gemma4",
            source: GEMMA4,
            special: ("<bos>", "<eos>"),
            close_tag: "<channel|>",
            suffix: "",
            enabled_output: "<|channel>thought\nPlan.<channel|>Hello.",
            // Gemma 4 intentionally stops content at any unmatched `<channel|>`.
            check_mid_content: false,
        },
        ParserCase {
            name: "minimax-m3",
            source: MINIMAX_M3,
            special: ("]~!b[", "[e~["),
            close_tag: "</mm:think>",
            suffix: "",
            enabled_output: "<mm:think>Plan.</mm:think>Hello.",
            check_mid_content: true,
        },
        ParserCase {
            name: "kimi-k2",
            source: TOGGLE_KIMI_K2,
            special: ("[BOS]", "[EOS]"),
            close_tag: "</think>",
            suffix: "",
            enabled_output: "<think>Plan.</think>Hello.",
            check_mid_content: true,
        },
    ];

    for case in &cases {
        let template = Template::new(case.source, &special(case.special.0, case.special.1))
            .unwrap_or_else(|e| panic!("{}: template init failed: {e}", case.name));
        let disabled = template
            .prepare(&chat_req(false))
            .unwrap_or_else(|e| panic!("{}: prepare(false) failed: {e}", case.name));
        let tag = case.close_tag;
        let sfx = case.suffix;

        // 1. Leading stray closing tag variants: bare, trailing newlines, leading newline, both.
        for variant in [
            format!("{tag}Hello.{sfx}"),
            format!("{tag}\n\nHello.{sfx}"),
            format!("\n{tag}Hello.{sfx}"),
            format!("  \n{tag}\n\nHello.{sfx}"),
        ] {
            let parsed_bytes = parse(&disabled, &variant)
                .unwrap_or_else(|e| panic!("{}: byte-parse({variant:?}) failed: {e}", case.name));
            assert_eq!(
                parsed_bytes,
                Transcript {
                    content: "Hello.".into(),
                    ..Default::default()
                },
                "{}: byte-parse({variant:?})",
                case.name
            );
            let parsed_whole = parse_chunks(&disabled, &[variant.as_str()])
                .unwrap_or_else(|e| panic!("{}: whole-parse({variant:?}) failed: {e}", case.name));
            assert_eq!(parsed_whole, parsed_bytes, "{}: whole vs byte", case.name);
        }

        // 2. Chunked streaming across the closing tag boundary (e.g. "</th" + "ink>" + "\nHello.").
        let split = tag.len() / 2;
        let (head, tail) = tag.split_at(split);
        let tail_hello = format!("Hello.{sfx}");
        let chunked = parse_chunks(&disabled, &[head, tail, "\n", &tail_hello])
            .unwrap_or_else(|e| panic!("{}: chunked stray parse failed: {e}", case.name));
        assert_eq!(
            chunked,
            Transcript {
                content: "Hello.".into(),
                ..Default::default()
            },
            "{}: chunked stray parse",
            case.name
        );

        // 3. Normal output with no stray tag, including leading whitespace and false-positive prefix.
        let normal = format!("Hello world.{sfx}");
        assert_eq!(
            parse(&disabled, &normal).unwrap(),
            Transcript {
                content: "Hello world.".into(),
                ..Default::default()
            },
            "{}: normal output",
            case.name
        );

        let spaced = format!("  Hello.{sfx}");
        assert_eq!(
            parse(&disabled, &spaced).unwrap(),
            Transcript {
                content: "  Hello.".into(),
                ..Default::default()
            },
            "{}: leading whitespace preserved without stray tag",
            case.name
        );

        let false_pos = format!("{head}X end.{sfx}");
        let expected_fp = format!("{head}X end.");
        assert_eq!(
            parse(&disabled, &false_pos).unwrap(),
            Transcript {
                content: expected_fp.clone(),
                ..Default::default()
            },
            "{}: false-positive prefix preserved monotonically",
            case.name
        );
        let fp_tail = format!("X end.{sfx}");
        assert_eq!(
            parse_chunks(&disabled, &["\n", head, &fp_tail]).unwrap(),
            Transcript {
                content: format!("\n{expected_fp}"),
                ..Default::default()
            },
            "{}: leading whitespace + false-positive prefix preserved",
            case.name
        );

        // 4. Mid-content literal mention MUST NOT be stripped.
        if case.check_mid_content {
            let mid = format!("The token {tag} closes reasoning.{sfx}");
            let expected_mid = format!("The token {tag} closes reasoning.");
            assert_eq!(
                parse(&disabled, &mid).unwrap(),
                Transcript {
                    content: expected_mid.clone(),
                    ..Default::default()
                },
                "{}: mid-content closing tag must not be stripped",
                case.name
            );
            let leading_and_mid = format!("{tag}\n{mid}");
            assert_eq!(
                parse(&disabled, &leading_and_mid).unwrap(),
                Transcript {
                    content: expected_mid,
                    ..Default::default()
                },
                "{}: leading stray stripped while mid-content preserved",
                case.name
            );
        }

        // 5. `enable_thinking: true` preserves normal reasoning extraction.
        let enabled = template
            .prepare(&chat_req(true))
            .unwrap_or_else(|e| panic!("{}: prepare(true) failed: {e}", case.name));
        let parsed_enabled = parse(&enabled, case.enabled_output)
            .unwrap_or_else(|e| panic!("{}: enabled parse failed: {e}", case.name));
        assert_eq!(
            parsed_enabled,
            Transcript {
                reasoning: "Plan.".into(),
                content: "Hello.".into(),
                ..Default::default()
            },
            "{}: enable_thinking=true reasoning extraction",
            case.name
        );
    }

    // 6. Stray closing tag before JSON schema and tool calls when thinking is disabled.
    let schema = json!({
        "type": "object",
        "properties": {"answer": {"type": "integer"}},
        "required": ["answer"]
    });

    // Qwen3-Coder (LFM3): stray `</think>` before JSON schema and tool calls.
    let lfm3 = Template::new(LFM3, &special("<|startoftext|>", "<|im_end|>")).unwrap();
    let mut lfm3_schema_req = chat_req(false);
    lfm3_schema_req.json_schema = Some(schema.clone());
    let lfm3_schema = lfm3.prepare(&lfm3_schema_req).unwrap();
    assert_eq!(
        parse(&lfm3_schema, "</think>\n{\"answer\": 4}").unwrap(),
        Transcript {
            content: "{\"answer\": 4}".into(),
            ..Default::default()
        }
    );
    let mut lfm3_tool_req = request(false);
    lfm3_tool_req
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let lfm3_tool = lfm3.prepare(&lfm3_tool_req).unwrap();
    assert_eq!(
        parse(
            &lfm3_tool,
            "</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=note>\nclear\n</parameter>\n</function>\n</tool_call>"
        )
        .unwrap(),
        Transcript {
            calls: vec![(
                "get_weather".into(),
                "{\"city\":\"Paris\",\"note\":\"clear\"}".into(),
            )],
            ..Default::default()
        }
    );

    // Ministral 3 (NemoChonk): stray `[/THINK]` before JSON schema and tool calls.
    let mistral = Template::new(MISTRAL_V15, &special("<s>", "</s>")).unwrap();
    let mut mistral_schema_req = chat_req(false);
    mistral_schema_req.json_schema = Some(schema.clone());
    let mistral_schema = mistral.prepare(&mistral_schema_req).unwrap();
    assert_eq!(
        parse(&mistral_schema, "[/THINK]\n{\"answer\": 42}").unwrap(),
        Transcript {
            content: "{\"answer\": 42}".into(),
            ..Default::default()
        }
    );
    assert_eq!(
        parse(&mistral_schema, "[THINK]SYNTHETIC SENTINEL[/THINK]{\"answer\": 42}").unwrap(),
        Transcript {
            content: "{\"answer\": 42}".into(),
            ..Default::default()
        }
    );
    let mut mistral_tool_req = request(false);
    mistral_tool_req
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let mistral_tool = mistral.prepare(&mistral_tool_req).unwrap();
    assert_eq!(
        parse(
            &mistral_tool,
            "[/THINK]\n[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Paris\",\"note\":\"ok\"}"
        )
        .unwrap(),
        Transcript {
            calls: vec![(
                "get_weather".into(),
                "{\"city\":\"Paris\",\"note\":\"ok\"}".into(),
            )],
            ..Default::default()
        }
    );

    // LFM2: stray `</think>` before JSON schema and tool calls.
    let lfm2 = Template::new(TOGGLE_LFM2, &Default::default()).unwrap();
    let mut lfm2_schema_req = chat_req(false);
    lfm2_schema_req.json_schema = Some(schema.clone());
    let lfm2_schema = lfm2.prepare(&lfm2_schema_req).unwrap();
    assert_eq!(
        parse(&lfm2_schema, "</think>\n{\"answer\": 7}").unwrap(),
        Transcript {
            content: "{\"answer\": 7}".into(),
            ..Default::default()
        }
    );
    let mut lfm2_tool_req = request(false);
    lfm2_tool_req
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let lfm2_tool = lfm2.prepare(&lfm2_tool_req).unwrap();
    assert_eq!(
        parse(
            &lfm2_tool,
            "</think>\n<|tool_call_start|>[get_weather(city=\"Paris\", note=\"ok\")]<|tool_call_end|>"
        )
        .unwrap(),
        Transcript {
            calls: vec![(
                "get_weather".into(),
                "{\"city\":\"Paris\",\"note\":\"ok\"}".into(),
            )],
            ..Default::default()
        }
    );

    // Kimi-K2: stray `</think>` before JSON schema and tool calls.
    let kimi = Template::new(TOGGLE_KIMI_K2, &special("[BOS]", "[EOS]")).unwrap();
    let mut kimi_schema_req = chat_req(false);
    kimi_schema_req.json_schema = Some(schema);
    let kimi_schema = kimi.prepare(&kimi_schema_req).unwrap();
    assert_eq!(
        parse(&kimi_schema, "</think>\n{\"answer\": 9}").unwrap(),
        Transcript {
            content: "{\"answer\": 9}".into(),
            ..Default::default()
        }
    );
    let mut kimi_tool_req = request(false);
    kimi_tool_req
        .template_arguments
        .insert("enable_thinking".into(), json!(false));
    let kimi_tool = kimi.prepare(&kimi_tool_req).unwrap();
    assert_eq!(
        parse(
            &kimi_tool,
            "</think>\n<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\":\"Paris\",\"note\":\"ok\"}<|tool_call_end|><|tool_calls_section_end|>"
        )
        .unwrap(),
        Transcript {
            calls: vec![(
                "get_weather".into(),
                "{\"city\":\"Paris\",\"note\":\"ok\"}".into(),
            )],
            ..Default::default()
        }
    );
}
