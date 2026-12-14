//! Tool-call text reads one way in MiniCPM5 and LFM2.5 when a free-form
//! argument makes the tool grammar recursive, so text before a call, the
//! arguments and the call itself are separate lexemes. Where two lexemes read
//! the same text, certification renders them one character at a time, and over
//! a real vocabulary the first mask of Claude Code's or Oh My Pi's tool set then
//! exceeded the matcher's item limit, refusing every request (the captured
//! sets bind in `real_vocabulary`).
mod support;

use magnitude_chat::{
    ChatRequest, PreparedChat, SpecialTokens, TemplateSelection, TokenId, ToolChoice,
};
use serde_json::{json, Value};
use support::{bundle, byte_tokenizer, vocabulary};

const MINICPM5: &str = include_str!("../../templates/tests/assets/MiniCPM5-2B.jinja");
const LFM25: &str = include_str!("../../templates/tests/assets/LFM2.5-2.6B.jinja");

fn request(tools: Vec<Value>, choice: ToolChoice) -> ChatRequest {
    let mut request = ChatRequest::new(
        vec![json!({"role": "user", "content": "Read notes.txt"})],
        946684800,
    );
    request.tools = tools;
    request.tool_choice = choice;
    request.parallel_tool_calls = true;
    request
}

/// The MiniCPM5 template without its `enable_thinking` branch, so its
/// generation prompt leaves opening a reasoning block to the model, as a
/// MiniCPM5-format template that ignores the toggle does.
fn minicpm5_model_opens_reasoning() -> String {
    let start = MINICPM5.find("    {%- if enable_thinking is defined %}").unwrap();
    let tail = "        {%- endif %}\n    {%- endif %}\n";
    let end = start + MINICPM5[start..].find(tail).unwrap() + tail.len();
    let source = format!("{}{}", &MINICPM5[..start], &MINICPM5[end..]);
    assert!(!source.contains("enable_thinking"));
    source
}

/// Whether the constraint of a MiniCPM5-format `source` under `choice`, with a
/// tool taking a string and a free-form argument, admits `output` and then the
/// end of the turn.
fn minicpm5_admits(source: &str, choice: ToolChoice, output: &str) -> bool {
    let tokenizer = byte_tokenizer("<|im_end|>");
    let bundle = bundle(source, "<s>", "<|im_end|>");
    let tools = vec![json!({"type": "function", "function": {
        "name": "write", "description": "",
        "parameters": {"type": "object", "properties": {
            "content": {"type": "string"},
            "args": {}
        }}
    }})];
    let prepared = PreparedChat::prepare(
        &bundle,
        &tokenizer,
        &request(tools, choice),
        &TemplateSelection::default(),
    )
    .unwrap();
    assert_eq!(prepared.constraint().unwrap().report.character_lexemes, 0);
    let plan = prepared.input().constraint.clone().unwrap();
    let state = vocabulary(&tokenizer)
        .bind(&plan.grammar, &plan.prefix)
        .unwrap();
    let mut tokens = tokenizer.encode(output, SpecialTokens::Recognize).unwrap();
    tokens.push(TokenId(256));
    state.advance(&tokens).is_ok()
}

/// A MiniCPM5 string argument is CDATA exactly when it opens with
/// `<![CDATA[`, as the parser reads it; otherwise it ends at the first
/// `</param>`. A value that opens CDATA and never closes it is refused rather
/// than read as raw text.
#[test]
fn minicpm5_string_arguments_read_raw_or_cdata_one_way() {
    let call = |content: &str| {
        format!(
            "Write it.\n</think>\n\n<function name=\"write\"><param name=\"content\">{content}</param>\n\
             <param name=\"args\">{{\"a\": [1, {{\"b\": null}}]}}</param>\n</function>"
        )
    };
    for content in [
        "plain <b>text</b>",
        "<![CDATA[x</param>y]]>",
        "<![CDATA",
        "<!-- note -->",
        "",
    ] {
        assert!(
            minicpm5_admits(MINICPM5, ToolChoice::Auto, &call(content)),
            "{content}"
        );
    }
    assert!(!minicpm5_admits(
        MINICPM5,
        ToolChoice::Auto,
        &call("<![CDATA[unclosed")
    ));
}

/// Text that opens with `<think>` is reasoning, so content no reasoning
/// precedes never opens with it; content after reasoning, or text that only
/// resembles the tag, is unaffected. Reasoning that never closes ends the
/// output as reasoning, as no call is required here.
#[test]
fn minicpm5_content_never_opens_reasoning_it_does_not_close() {
    let source = minicpm5_model_opens_reasoning();
    for output in [
        "Hello!",
        "<thinker> said hi",
        "<think>\nNo tool needed.\n</think>\n\nHello!",
        "<think>\nShow it.\n</think>\n\n<think> is a tag.",
    ] {
        assert!(minicpm5_admits(&source, ToolChoice::Auto, output), "{output}");
    }
    assert!(minicpm5_admits(&source, ToolChoice::Auto, "<think>never closed"));
}

/// LFM2.5's Python-style values own no whitespace after them: the separators
/// around them do, so a dictionary or list followed by a separator reads one
/// way.
#[test]
fn lfm2_python_values_leave_whitespace_to_their_separators() {
    let tokenizer = byte_tokenizer("<|im_end|>");
    let bundle = bundle(LFM25, "<|startoftext|>", "<|im_end|>");
    let tools = vec![json!({"type": "function", "function": {
        "name": "run", "description": "",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"},
            "options": {}
        }}
    }})];
    let prepared = PreparedChat::prepare(
        &bundle,
        &tokenizer,
        &request(tools, ToolChoice::Auto),
        &TemplateSelection::default(),
    )
    .unwrap();
    assert_eq!(prepared.constraint().unwrap().report.character_lexemes, 0);
    let plan = prepared.input().constraint.clone().unwrap();
    let mut vocabulary = vocabulary(&tokenizer);
    let mut admits = |call: &str| {
        let state = vocabulary.bind(&plan.grammar, &plan.prefix).unwrap();
        let mut tokens = tokenizer
            .encode(
                &format!("Run it.</think><|tool_call_start|>[{call}]<|tool_call_end|>"),
                SpecialTokens::Recognize,
            )
            .unwrap();
        tokens.push(TokenId(256));
        state.advance(&tokens).is_ok()
    };
    for call in [
        "run(command=\"ls\", options={\"a\": [1, 2], \"b\": {}})",
        "run(options=[{'x': True} , None], command='ls')",
        "run( options={ \"a\" : [ 1 , 2 ] } )",
    ] {
        assert!(admits(call), "{call}");
    }
    assert!(!admits("run(options={\"a\": 1} , command=\"ls\")"));
}

const LAGUNA: &str = include_str!("../../templates/tests/assets/Laguna-S-2.1.jinja");
const QWEN3: &str = include_str!("../../templates/tests/assets/Qwen-Qwen3-0.6B.jinja");
const MINISTRAL3: &str = include_str!("../../templates/tests/assets/synthetic-ministral3.jinja");
const MINIMAX_M3: &str = include_str!("../../templates/tests/assets/synthetic-minimax-m3.jinja");
const DEEPSEEK: &str = include_str!("../../templates/tests/assets/DeepSeek-V3.2.jinja");

/// Recursive tool schema matching Hermes's deferred-tool bridge (`tool_search`,
/// `tool_describe`, `tool_call` with `"arguments": {"type": "object"}`).
fn recursive_object_tools() -> Vec<Value> {
    vec![
        json!({"type": "function", "function": {
            "name": "tool_search", "description": "Search tools",
            "parameters": {"type": "object", "properties": {
                "query": {"type": "string"}
            }, "required": ["query"]}
        }}),
        json!({"type": "function", "function": {
            "name": "tool_call", "description": "Invoke tool",
            "parameters": {"type": "object", "properties": {
                "name": {"type": "string"},
                "arguments": {"type": "object"}
            }, "required": ["name", "arguments"]}
        }}),
    ]
}

fn prepare_and_admit(
    source: &str,
    bos: &str,
    eos: &str,
    choice: ToolChoice,
    enable_thinking: Option<bool>,
    admitted: &[&str],
    rejected: &[&str],
) {
    let tokenizer = byte_tokenizer(eos);
    let bundle = bundle(source, bos, eos);
    let mut req = request(recursive_object_tools(), choice);
    if let Some(thinking) = enable_thinking {
        req.template_arguments
            .insert("enable_thinking".into(), json!(thinking));
    }
    let prepared = PreparedChat::prepare(
        &bundle,
        &tokenizer,
        &req,
        &TemplateSelection::default(),
    )
    .unwrap();
    assert_eq!(
        prepared.constraint().unwrap().report.character_lexemes,
        0,
        "grammar degraded to character lexemes:\n{:?}",
        prepared.input().constraint.as_ref().unwrap().grammar
    );
    let plan = prepared.input().constraint.clone().unwrap();
    let mut vocab = vocabulary(&tokenizer);
    let mut check = |output: &str| {
        let state = vocab.bind(&plan.grammar, &plan.prefix).unwrap();
        let mut tokens = tokenizer.encode(output, SpecialTokens::Recognize).unwrap();
        tokens.push(TokenId(256));
        state.advance(&tokens).is_ok()
    };
    for output in admitted {
        assert!(check(output), "expected grammar to admit: {output:?}");
    }
    for output in rejected {
        assert!(!check(output), "expected grammar to reject: {output:?}");
    }
}

/// Autoparser (Laguna-S-2.1, tagged arguments) certifies with zero character
/// lexemes both when `enable_thinking` opens `<think>` in the prompt and when
/// thinking is disabled (`</think>` in prompt).
#[test]
fn laguna_autoparser_recursive_tool_has_zero_character_lexemes() {
    prepare_and_admit(
        LAGUNA,
        "〈|EOS|〉",
        "〈|EOS|〉",
        ToolChoice::Auto,
        Some(true),
        &[
            "Plan.</think>OK.",
            "Call.</think><tool_call>tool_call<arg_key>name</arg_key><arg_value>ls</arg_value><arg_key>arguments</arg_key><arg_value>{\"a\": {\"b\": 1}}</arg_value></tool_call>",
            "Unclosed reasoning",
        ],
        &[],
    );
    prepare_and_admit(
        LAGUNA,
        "〈|EOS|〉",
        "〈|EOS|〉",
        ToolChoice::Required,
        Some(true),
        &[
            "Call.</think><tool_call>tool_call<arg_key>name</arg_key><arg_value>ls</arg_value><arg_key>arguments</arg_key><arg_value>{\"a\": {\"b\": 1}}</arg_value></tool_call>",
        ],
        &[
            // Required call with prompt-opened `<think>` cannot skip `</think>`.
            "Unclosed<tool_call>tool_call<arg_key>name</arg_key><arg_value>ls</arg_value><arg_key>arguments</arg_key><arg_value>{}</arg_value></tool_call>",
        ],
    );
    prepare_and_admit(
        LAGUNA,
        "〈|EOS|〉",
        "〈|EOS|〉",
        ToolChoice::Auto,
        Some(false),
        &[
            "OK.",
            "<tool_call>tool_call<arg_key>name</arg_key><arg_value>ls</arg_value><arg_key>arguments</arg_key><arg_value>{\"a\": {\"b\": 1}}</arg_value></tool_call>",
        ],
        &[],
    );
}

/// Autoparser (Qwen3 JSON-native tools, model chooses whether to open `<think>`)
/// certifies with zero character lexemes on recursive object schemas.
#[test]
fn qwen3_autoparser_recursive_tool_has_zero_character_lexemes() {
    prepare_and_admit(
        QWEN3,
        "",
        "<|im_end|>",
        ToolChoice::Auto,
        None,
        &[
            "Plain reply.",
            "<think>\nPlan.\n</think>\n\nPlain reply.",
            "<think>\nCall.\n</think>\n\n<tool_call>\n{\"name\": \"tool_call\", \"arguments\": {\"name\": \"ls\", \"arguments\": {\"nested\": {\"x\": 1}}}}\n</tool_call>",
            "<think>\nUnclosed reasoning",
        ],
        &[],
    );
}

/// Ministral 3 certifies with zero character lexemes on recursive object
/// schemas: unthought content never opens `[THINK]`, while `[THINK]` reasoning
/// may close before content/calls or end unclosed.
#[test]
fn ministral3_recursive_tool_has_zero_character_lexemes() {
    prepare_and_admit(
        MINISTRAL3,
        "<s>",
        "</s>",
        ToolChoice::Auto,
        None,
        &[
            "OK.",
            "[THINK]Check it.[/THINK]OK.",
            "[THINK]Check it.[/THINK][TOOL_CALLS]tool_call[ARGS]{\"name\": \"ls\", \"arguments\": {\"nested\": {\"a\": 1}}}",
            "[THINK]Still thinking",
        ],
        &[],
    );
}

/// MiniMax-M3 certifies with zero character lexemes both when the model opens
/// `<mm:think>` itself and when the generation prompt opens `<mm:think>`.
#[test]
fn minimax_m3_recursive_tool_has_zero_character_lexemes() {
    let call = "]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"tool_call\">]<]minimax[>[<name>ls]<]minimax[>[</name>]<]minimax[>[<arguments>{\"nested\": {\"k\": 1}}]<]minimax[>[</arguments>]<]minimax[>[</invoke>]<]minimax[>[</tool_call>";
    // Model-opened reasoning (`GEN_PROMPT` ends with `]~b]ai\n`).
    prepare_and_admit(
        MINIMAX_M3,
        "]~!b[",
        "[e~[",
        ToolChoice::Auto,
        None,
        &[
            "OK.",
            "<mm:think>Plan.</mm:think>OK.",
            &format!("<mm:think>Plan.</mm:think>{call}"),
            "<mm:think>Still thinking",
        ],
        &[],
    );
    // Disabled thinking (`enable_thinking = false`, `extract_reasoning = true`).
    prepare_and_admit(
        MINIMAX_M3,
        "]~!b[",
        "[e~[",
        ToolChoice::Auto,
        Some(false),
        &["OK.", &format!("</mm:think>{call}")],
        &[],
    );
    // Prompt-opened reasoning (`GEN_PROMPT` ends with `]~b]ai\n<mm:think>`).
    let opened_minimax = format!("{MINIMAX_M3}{}", "{%- if add_generation_prompt -%}<mm:think>{%- endif -%}");
    prepare_and_admit(
        &opened_minimax,
        "]~!b[",
        "[e~[",
        ToolChoice::Auto,
        Some(true),
        &[
            "Plan.</mm:think>OK.",
            &format!("Plan.</mm:think>{call}"),
            "Still thinking",
        ],
        &[],
    );
}

/// DeepSeek certifies with zero character lexemes when `!opened` (both when
/// `enable_thinking` is false on V3.2 and when the model opens `<think>` itself).
#[test]
fn deepseek_unopened_recursive_tool_has_zero_character_lexemes() {
    let call = "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"tool_call\">\n<｜DSML｜parameter name=\"name\" string=\"true\">ls</｜DSML｜parameter>\n<｜DSML｜parameter name=\"arguments\" string=\"false\">{\"nested\": {\"k\": 1}}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>";
    // DeepSeek V3.2 with `enable_thinking = false` (`!opened`, `!thinking`).
    prepare_and_admit(
        DEEPSEEK,
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        ToolChoice::Auto,
        Some(false),
        &["OK.", call],
        &[],
    );
    // DeepSeek V3.2 template modified so the generation prompt does not open
    // `<think>` even when thinking is enabled (`!opened && thinking`).
    let model_opens = DEEPSEEK.replace(
        "{%- if thinking -%}\n      {{- thinking_start_token -}}",
        "{%- if false -%}\n      {{- thinking_start_token -}}",
    ).replace(
        "{{- thinking_start_token + thinking_end_token -}}",
        "{{- '' -}}",
    );
    assert_ne!(model_opens, DEEPSEEK);
    prepare_and_admit(
        &model_opens,
        "<｜begin▁of▁sentence｜>",
        "<｜end▁of▁sentence｜>",
        ToolChoice::Auto,
        Some(true),
        &[
            "OK.",
            "<think>Plan.</think>OK.",
            &format!("<think>Plan.</think>\n\n{call}"),
            "<think>Still thinking",
        ],
        &[],
    );
}

/// Autoparser delimiter-only reasoning (`reasoning.start` empty, only `</think>`
/// closes reasoning) certifies with zero character lexemes on recursive object
/// schemas in both Auto and Required modes.
#[test]
fn delimiter_only_autoparser_recursive_tool_has_zero_character_lexemes() {
    const DELIMITER_ONLY: &str = r#"{%- for message in messages -%}
{%- if message.role == "user" -%}
<|user|>{{ message.content }}<|end|>
{%- elif message.role == "assistant" -%}
<|assistant|>{%- if message.reasoning_content is defined and message.reasoning_content -%}{{ message.reasoning_content }}</think>{%- endif -%}{{ message.content or '' }}{%- for call in message.tool_calls or [] -%}<tool_call>{"name": "{{ call.function.name }}", "arguments": {{ call.function.arguments | tojson }}}</tool_call>{%- endfor -%}<|end|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}"#;

    prepare_and_admit(
        DELIMITER_ONLY,
        "<|bos|>",
        "<|end|>",
        ToolChoice::Auto,
        None,
        &[
            "Plan.</think>OK.",
            "Call.</think><tool_call>{\"name\": \"tool_call\", \"arguments\": {\"name\": \"ls\", \"arguments\": {\"a\": {\"b\": 1}}}}</tool_call>",
            "Still thinking without closing",
        ],
        &[],
    );
    prepare_and_admit(
        DELIMITER_ONLY,
        "<|bos|>",
        "<|end|>",
        ToolChoice::Required,
        None,
        &[
            "Call.</think><tool_call>{\"name\": \"tool_call\", \"arguments\": {\"name\": \"ls\", \"arguments\": {\"a\": {\"b\": 1}}}}</tool_call>",
        ],
        &[
            "Unclosed<tool_call>{\"name\": \"tool_call\", \"arguments\": {\"name\": \"ls\", \"arguments\": {}}}</tool_call>",
        ],
    );
}
