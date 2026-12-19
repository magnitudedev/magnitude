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

/// Combining recursive tool schemas with `json_schema` (including recursive
/// schemas and `json_object`) certifies with zero character lexemes across
/// every format builder, admits both tool calls and valid JSON under `Auto`,
/// admits only tool calls under `Required`, and rejects free-text preambles
/// and unclosed reasoning.
#[test]
fn tools_and_json_schema_have_zero_character_lexemes_across_families() {
    const COHERE2MOE: &str = include_str!("../../templates/tests/assets/synthetic-cohere2moe.jinja");
    const ERGO: &str = include_str!("../../templates/tests/assets/Ergo.jinja");
    const GEMMA4: &str = include_str!("../../templates/tests/assets/gemma-4-12B-it.jinja");
    const GPT_OSS: &str = include_str!("../../templates/tests/assets/synthetic-gpt-oss.jinja");
    const INKLING2: &str = include_str!("../../templates/tests/assets/Inkling-2-Mini.jinja");
    const KIMI_K2: &str = include_str!("../../templates/tests/assets/Kimi-K2-Thinking.jinja");
    const KIMI_K3: &str = include_str!("../../templates/tests/assets/synthetic-kimi-k3.jinja");
    const LLAMA32: &str = include_str!("../../templates/tests/assets/Llama-3.2-3B-Instruct.jinja");
    const MUSE: &str = include_str!("../../templates/tests/assets/Muse-Glimmer-30B.jinja");
    const MUSE_1_5: &str = include_str!("../../templates/tests/assets/Muse-Glimmer-1.5-30B.jinja");
    const QWEN35: &str = include_str!("../../templates/tests/assets/Qwen3.5-4B.jinja");

    const FUNCTIONARY_V32: &str = r#"{%- for m in messages -%}<|start_header_id|>{{ m.role }}<|end_header_id|>

{%- if m.role == "assistant" -%}>>>all
{{ m.content or '' }}{%- else -%}{{ m.content }}{%- endif -%}<|eot_id|>{%- endfor -%}{%- if add_generation_prompt -%}<|start_header_id|>assistant<|end_header_id|>

>>>{%- endif -%}{# >>>${recipient} #}"#;

    const GIGACHAT_V3: &str = r#"{%- for m in messages -%}{{ m.role }}<|role_sep|>
{{ m.content or '' }}<|message_sep|>

{%- endfor -%}{%- if add_generation_prompt -%}assistant<|role_sep|>
{% endif %}"#;

    let recursive_output_schema = json!({
        "type": "object",
        "properties": {
            "answer": {"type": "string"},
            "meta": {"type": "object"}
        },
        "required": ["answer", "meta"],
        "additionalProperties": false
    });
    let json_object_schema = json!({"type": "object"});

    struct Case {
        name: &'static str,
        source: &'static str,
        bos: &'static str,
        eos: &'static str,
        enable_thinking: Option<bool>,
        tool_out: &'static str,
        json_out: &'static str,
        rejected_auto: &'static [&'static str],
    }

    let cases = [
        Case {
            name: "cohere2moe",
            source: COHERE2MOE,
            bos: "",
            eos: "<|END_OF_TURN_TOKEN|>",
            enable_thinking: None,
            tool_out: "Plan.<|END_THINKING|><|START_ACTION|>[{\"tool_call_id\":\"0\",\"tool_name\":\"tool_call\",\"parameters\":{\"name\":\"ls\",\"arguments\":{\"nested\":{\"k\":1}}}}]<|END_ACTION|>",
            json_out: "Plan.<|END_THINKING|><|START_TEXT|>{\"answer\":\"ok\",\"meta\":{\"a\":1}}<|END_TEXT|>",
            rejected_auto: &["Still thinking", "Plan.<|END_THINKING|><|START_TEXT|>not json<|END_TEXT|>"],
        },
        Case {
            name: "qwen3.5",
            source: QWEN35,
            bos: "",
            eos: "<|im_end|>",
            enable_thinking: Some(true),
            tool_out: "Plan.\n</think>\n\n<tool_call>\n<function=tool_call>\n<parameter=name>\nls\n</parameter>\n<parameter=arguments>\n{\"nested\": {\"k\": 1}}\n</parameter>\n</function>\n</tool_call>",
            json_out: "Plan.\n</think>\n\n{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &["Still thinking", "Plan.\n</think>\n\nSure!<tool_call>\n<function=tool_call>\n<parameter=name>\nls\n</parameter>\n<parameter=arguments>\n{}\n</parameter>\n</function>\n</tool_call>"],
        },
        Case {
            name: "qwen3.5-thinking-off",
            source: QWEN35,
            bos: "",
            eos: "<|im_end|>",
            enable_thinking: Some(false),
            tool_out: "<tool_call>\n<function=tool_call>\n<parameter=name>\nls\n</parameter>\n<parameter=arguments>\n{\"nested\": {\"k\": 1}}\n</parameter>\n</function>\n</tool_call>",
            json_out: "{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &["plain prose"],
        },
        Case {
            name: "deepseek",
            source: DEEPSEEK,
            bos: "<｜begin▁of▁sentence｜>",
            eos: "<｜end▁of▁sentence｜>",
            enable_thinking: Some(true),
            tool_out: "Plan.</think>\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"tool_call\">\n<｜DSML｜parameter name=\"name\" string=\"true\">ls</｜DSML｜parameter>\n<｜DSML｜parameter name=\"arguments\" string=\"false\">{\"nested\":{\"k\":1}}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
            json_out: "Plan.</think>\n\n```json\n{\"answer\":\"ok\",\"meta\":{\"a\":1}}\n```",
            rejected_auto: &["Still thinking", "Plan.</think>plain prose"],
        },
        Case {
            name: "deepseek-thinking-off",
            source: DEEPSEEK,
            bos: "<｜begin▁of▁sentence｜>",
            eos: "<｜end▁of▁sentence｜>",
            enable_thinking: Some(false),
            tool_out: "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"tool_call\">\n<｜DSML｜parameter name=\"name\" string=\"true\">ls</｜DSML｜parameter>\n<｜DSML｜parameter name=\"arguments\" string=\"false\">{\"nested\":{\"k\":1}}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>",
            json_out: "```json\n{\"answer\":\"ok\",\"meta\":{\"a\":1}}\n```",
            rejected_auto: &["plain prose"],
        },
        Case {
            name: "gemma4",
            source: GEMMA4,
            bos: "<bos>",
            eos: "<eos>",
            enable_thinking: Some(true),
            tool_out: "<|channel>thought\nPlan.<channel|><|tool_call>call:tool_call{arguments:{nested:{k:1}},name:<|\"|>ls<|\"|>}<tool_call|>",
            json_out: "<|channel>thought\nPlan.<channel|>```json\n{\"answer\":\"ok\",\"meta\":{\"a\":1}}\n```",
            rejected_auto: &["<|channel>thought\nStill thinking", "<|channel>thought\nPlan.<channel|>plain prose"],
        },
        Case {
            name: "gpt-oss",
            source: GPT_OSS,
            bos: "",
            eos: "<|return|>",
            enable_thinking: None,
            tool_out: "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant<|channel|>commentary to=functions.tool_call<|message|>{\"name\":\"ls\",\"arguments\":{\"nested\":{\"k\":1}}}",
            json_out: "<|channel|>analysis<|message|>Plan.<|end|><|start|>assistant<|channel|>final<|message|>{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &["<|channel|>analysis<|message|>Still thinking", "<|channel|>commentary<|message|>preamble<|end|><|start|>assistant<|channel|>final<|message|>{\"answer\":\"ok\"}"],
        },
        Case {
            name: "ministral3",
            source: MINISTRAL3,
            bos: "<s>",
            eos: "</s>",
            enable_thinking: None,
            tool_out: "[THINK]Plan.[/THINK][TOOL_CALLS]tool_call[ARGS]{\"name\":\"ls\",\"arguments\":{\"nested\":{\"k\":1}}}",
            json_out: "[THINK]Plan.[/THINK]```json\n{\"answer\":\"ok\",\"meta\":{\"a\":1}}\n```",
            rejected_auto: &["[THINK]Still thinking", "plain prose"],
        },
        Case {
            name: "minimax-m3",
            source: MINIMAX_M3,
            bos: "]~!b[",
            eos: "[e~[",
            enable_thinking: None,
            tool_out: "<mm:think>Plan.</mm:think>]<]minimax[>[<tool_call>]<]minimax[>[<invoke name=\"tool_call\">]<]minimax[>[<name>ls]<]minimax[>[</name>]<]minimax[>[<arguments>{\"nested\":{\"k\":1}}]<]minimax[>[</arguments>]<]minimax[>[</invoke>]<]minimax[>[</tool_call>",
            json_out: "<mm:think>Plan.</mm:think>```json\n{\"answer\":\"ok\",\"meta\":{\"a\":1}}\n```",
            rejected_auto: &["<mm:think>Still thinking", "plain prose"],
        },
        Case {
            name: "ergo",
            source: ERGO,
            bos: "<bos>",
            eos: "<ctrl100>",
            enable_thinking: Some(true),
            tool_out: "Plan.<ctrl2><ctrl3>{\"name\":\"tool_call\",\"arguments\":{\"name\":\"ls\",\"arguments\":{\"nested\":{\"k\":1}}}}<ctrl4>",
            json_out: "Plan.<ctrl2>{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &["Still thinking", "Plan.<ctrl2>plain prose"],
        },
        Case {
            name: "inkling2",
            source: INKLING2,
            bos: "",
            eos: "<|content_model_end_sampling|>",
            enable_thinking: None,
            tool_out: "<|message_model|><|content_thinking|>Plan.<|end_message|><|message_model|>tool_call<|content_invoke_tool_json|>{\"name\":\"tool_call\",\"args\":{\"name\":\"ls\",\"arguments\":{\"nested\":{\"k\":1}}}}<|end_message|>",
            json_out: "<|message_model|><|content_thinking|>Plan.<|end_message|><|message_model|><|content_text|>{\"answer\":\"ok\",\"meta\":{\"a\":1}}<|end_message|>",
            rejected_auto: &["<|message_model|><|content_thinking|>Still thinking", "<|message_model|><|content_text|>plain prose<|end_message|>"],
        },
        Case {
            name: "lfm2.5",
            source: LFM25,
            bos: "<|startoftext|>",
            eos: "<|im_end|>",
            enable_thinking: None,
            tool_out: "Plan.</think><|tool_call_start|>[tool_call(name='ls', arguments={'nested': {'k': 1}})]<|tool_call_end|>",
            json_out: "Plan.</think>{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &["Still thinking", "Plan.</think>plain prose"],
        },
        Case {
            name: "minicpm5",
            source: MINICPM5,
            bos: "<s>",
            eos: "<|im_end|>",
            enable_thinking: None,
            tool_out: "Plan.\n</think>\n\n<function name=\"tool_call\"><param name=\"name\">ls</param><param name=\"arguments\">{\"nested\":{\"k\":1}}</param></function>",
            json_out: "Plan.\n</think>\n\n{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &["Still thinking", "Plan.\n</think>\n\nplain prose"],
        },
        Case {
            name: "muse-glimmer",
            source: MUSE,
            bos: "<|begin_of_text|>",
            eos: "<|end_of_text|>",
            enable_thinking: None,
            tool_out: " to=self<|message|>Plan.<|eom|><|start|>assistant to=tool_call<|message|><atem:function_calls>\n<atem:invoke name=\"tool_call\">\n<atem:parameter name=\"name\">ls</atem:parameter>\n<atem:parameter name=\"arguments\">{\"nested\":{\"k\":1}}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            json_out: " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &[" to=self<|message|>Still thinking", " to=user<|message|>plain prose"],
        },
        Case {
            name: "muse-glimmer-1.5",
            source: MUSE_1_5,
            bos: "<|begin_of_text|>",
            eos: "<|end_of_text|>",
            enable_thinking: None,
            tool_out: " to=self<|message|>Plan.<|eom|><|start|>assistant to=tool_call<|message|><atem:function_calls>\n<atem:invoke name=\"tool_call\">\n<atem:parameter name=\"name\">ls</atem:parameter>\n<atem:parameter name=\"arguments\">{\"nested\":{\"k\":1}}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>",
            json_out: " to=self<|message|>Plan.<|eom|><|start|>assistant to=user<|message|>{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &[" to=self<|message|>Still thinking", " to=user<|message|>plain prose"],
        },
        Case {
            name: "kimi-k2",
            source: KIMI_K2,
            bos: "",
            eos: "<|im_end|>",
            enable_thinking: None,
            tool_out: "<think>Plan.</think><|tool_calls_section_begin|><|tool_call_begin|>functions.tool_call:0<|tool_call_argument_begin|>{\"name\":\"ls\",\"arguments\":{\"nested\":{\"k\":1}}}<|tool_call_end|><|tool_calls_section_end|>",
            json_out: "<think>Plan.</think>{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &["<think>Still thinking", "plain prose"],
        },
        Case {
            name: "kimi-k3",
            source: KIMI_K3,
            bos: "",
            eos: "<|end_of_msg|>",
            enable_thinking: None,
            tool_out: "Plan.<|close|>think<|sep|><|open|>tools<|sep|><|open|>call tool=\"tool_call\" index=\"0\"<|sep|><|open|>argument key=\"name\" type=\"string\"<|sep|>ls<|close|>argument<|sep|><|open|>argument key=\"arguments\" type=\"object\"<|sep|>{\"nested\":{\"k\":1}}<|close|>argument<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|>",
            json_out: "Plan.<|close|>think<|sep|><|open|>response<|sep|>{\"answer\":\"ok\",\"meta\":{\"a\":1}}<|close|>response<|sep|><|close|>message<|sep|>",
            rejected_auto: &["Still thinking", "Plan.<|close|>think<|sep|><|open|>response<|sep|>plain prose<|close|>response<|sep|>"],
        },
        Case {
            name: "functionary-v3.2",
            source: FUNCTIONARY_V32,
            bos: "<|begin_of_text|>",
            eos: "<|eot_id|>",
            enable_thinking: None,
            tool_out: "tool_call\n{\"name\":\"ls\",\"arguments\":{\"nested\":{\"k\":1}}}",
            json_out: "all\n{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &["all\nplain prose"],
        },
        Case {
            name: "gigachat-v3",
            source: GIGACHAT_V3,
            bos: "",
            eos: "<|endoftext|>",
            enable_thinking: None,
            tool_out: "<|message_sep|>\n\nfunction call<|role_sep|>\n{\"name\":\"tool_call\",\"arguments\":{\"name\":\"ls\",\"arguments\":{\"nested\":{\"k\":1}}}}",
            json_out: "{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &["plain prose"],
        },
        Case {
            name: "autoparser-qwen3",
            source: QWEN3,
            bos: "",
            eos: "<|im_end|>",
            enable_thinking: None,
            tool_out: "<think>\nPlan.\n</think>\n\n<tool_call>\n{\"name\":\"tool_call\",\"arguments\":{\"name\":\"ls\",\"arguments\":{\"nested\":{\"k\":1}}}}\n</tool_call>",
            json_out: "<think>\nPlan.\n</think>\n\n{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &["<think>\nStill thinking", "plain prose"],
        },
        Case {
            name: "autoparser-laguna",
            source: LAGUNA,
            bos: "〈|EOS|〉",
            eos: "〈|EOS|〉",
            enable_thinking: Some(true),
            tool_out: "Plan.</think><tool_call>tool_call<arg_key>name</arg_key><arg_value>ls</arg_value><arg_key>arguments</arg_key><arg_value>{\"nested\":{\"k\":1}}</arg_value></tool_call>",
            json_out: "Plan.</think>{\"answer\":\"ok\",\"meta\":{\"a\":1}}",
            rejected_auto: &["Still thinking", "Plan.</think>plain prose"],
        },
        Case {
            name: "autoparser-llama32",
            source: LLAMA32,
            bos: "<|begin_of_text|>",
            eos: "<|eot_id|>",
            enable_thinking: None,
            tool_out: "{\"name\":\"tool_call\",\"parameters\":{\"name\":\"ls\",\"arguments\":{\"nested\":{\"k\":1}}}}",
            json_out: "```json\n{\"answer\":\"ok\",\"meta\":{\"a\":1}}\n```",
            rejected_auto: &["plain prose"],
        },
    ];

    let mut failures = Vec::new();
    for case in cases {
        let tokenizer = byte_tokenizer(case.eos);
        let b = bundle(case.source, case.bos, case.eos);
        let mut vocab = vocabulary(&tokenizer);

        for (schema_name, schema) in [
            ("recursive_schema", &recursive_output_schema),
            ("json_object", &json_object_schema),
        ] {
            for choice in [ToolChoice::Auto, ToolChoice::Required, ToolChoice::None] {
                let mut req = request(recursive_object_tools(), choice.clone());
                req.json_schema = Some(schema.clone());
                if let Some(thinking) = case.enable_thinking {
                    req.template_arguments
                        .insert("enable_thinking".into(), json!(thinking));
                }
                let prepared = match PreparedChat::prepare(
                    &b,
                    &tokenizer,
                    &req,
                    &TemplateSelection::default(),
                ) {
                    Ok(p) => p,
                    Err(e) => {
                        failures.push(format!("{} ({schema_name}, {choice:?}): prepare failed: {e}", case.name));
                        continue;
                    }
                };
                let char_lex = prepared.constraint().unwrap().report.character_lexemes;
                if char_lex != 0 {
                    failures.push(format!(
                        "{} ({schema_name}, {choice:?}): character_lexemes={char_lex}",
                        case.name
                    ));
                    continue;
                }
                let plan = prepared.input().constraint.clone().unwrap();
                let mut check = |output: &str| {
                    let state = vocab.bind(&plan.grammar, &plan.prefix).unwrap();
                    let mut tokens = tokenizer.encode(output, SpecialTokens::Recognize).unwrap();
                    tokens.push(TokenId(256));
                    state.advance(&tokens).is_ok()
                };
                match choice {
                    ToolChoice::Auto => {
                        if !check(case.tool_out) {
                            failures.push(format!("{} ({schema_name}, Auto) rejected tool call", case.name));
                        }
                        if !check(case.json_out) {
                            failures.push(format!("{} ({schema_name}, Auto) rejected JSON output", case.name));
                        }
                        for bad in case.rejected_auto {
                            if check(bad) {
                                failures.push(format!("{} ({schema_name}, Auto) admitted invalid output: {bad:?}", case.name));
                            }
                        }
                    }
                    ToolChoice::Required => {
                        if !check(case.tool_out) {
                            failures.push(format!("{} ({schema_name}, Required) rejected tool call", case.name));
                        }
                        if check(case.json_out) {
                            failures.push(format!("{} ({schema_name}, Required) admitted JSON-only output", case.name));
                        }
                    }
                    ToolChoice::None => {
                        if !check(case.json_out) {
                            failures.push(format!("{} ({schema_name}, None) rejected JSON output", case.name));
                        }
                        if schema_name == "recursive_schema" && check(case.tool_out) {
                            failures.push(format!("{} ({schema_name}, None) admitted tool call", case.name));
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
    assert!(failures.is_empty(), "failures:\n{}", failures.join("\n"));
}

/// A template without tool support must reject `ToolChoice::Required` even when
/// `json_schema` is also supplied, rather than silently emitting a
/// `response_format`-only grammar.
#[test]
fn required_tool_choice_with_json_schema_fails_on_non_tool_template() {
    let source = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}";
    let tokenizer = byte_tokenizer("<|end|>");
    let b = bundle(source, "<|bos|>", "<|end|>");
    let mut req = request(recursive_object_tools(), ToolChoice::Required);
    req.json_schema = Some(json!({
        "type": "object",
        "properties": {"answer": {"type": "string"}},
        "required": ["answer"]
    }));
    let err = PreparedChat::prepare(&b, &tokenizer, &req, &TemplateSelection::default())
        .err()
        .expect("non-tool template must reject ToolChoice::Required even with json_schema");
    assert!(
        err.to_string().contains("required output constraints"),
        "unexpected error: {err}"
    );
}

#[test]
fn muse_glimmer_1_5_commentary_before_tool_call_is_unambiguous() {
    const MUSE_1_5: &str = include_str!("../../templates/tests/assets/Muse-Glimmer-1.5-30B.jinja");
    let tokenizer = byte_tokenizer("<|end_of_text|>");
    let b = bundle(MUSE_1_5, "<|begin_of_text|>", "<|end_of_text|>");
    let mut vocab = vocabulary(&tokenizer);
    let req = request(recursive_object_tools(), ToolChoice::Auto);
    let prepared = PreparedChat::prepare(&b, &tokenizer, &req, &TemplateSelection::default())
        .expect("Muse Glimmer 1.5 tool prompt prepares cleanly");
    assert_eq!(prepared.constraint().unwrap().report.character_lexemes, 0);
    let plan = prepared.input().constraint.clone().unwrap();
    let state = vocab.bind(&plan.grammar, &plan.prefix).unwrap();
    let output = " to=self<|message|>Plan.<|eom|><|start|>assistant to=commentary<|message|>Running ls now.<|eom|><|start|>assistant to=tool_call<|message|><atem:function_calls>\n<atem:invoke name=\"tool_call\">\n<atem:parameter name=\"name\">ls</atem:parameter>\n<atem:parameter name=\"arguments\">{\"nested\":{\"k\":1}}</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
    let mut tokens = tokenizer.encode(output, SpecialTokens::Recognize).unwrap();
    tokens.push(TokenId(256));
    assert!(
        state.advance(&tokens).is_ok(),
        "Muse Glimmer 1.5 tool grammar must accept to=commentary before tool call"
    );
}
