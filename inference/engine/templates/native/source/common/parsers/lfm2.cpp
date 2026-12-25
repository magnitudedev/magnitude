#include "parsers.h"

// LFM2 format detection: template uses <|tool_list_start|>[...]<|tool_list_end|> around the tool list
// and <|tool_call_start|>[...]<|tool_call_end|> around each tool call
bool is_lfm2_template(const std::string & src) {
    return src.find("<|tool_list_start|>") != std::string::npos &&
           src.find("<|tool_list_end|>")   != std::string::npos;
}

// LFM2/LFM2.5 parser. Tool calls are almost Python-style and parallel-capable
// (except dotted names and JSON literals true/false/null).
// Always wrapped in <|tool_call_start|>[name(args)]<|tool_call_end|> with optional <think> reasoning.
// tool_list_tokens preserves LFM2 system tool-list markers.
common_chat_params common_chat_params_init_lfm2(const common_chat_template &          tmpl,
                                                       const autoparser::generation_params & inputs,
                                                       bool tool_list_tokens) {
    common_chat_params data;

    const std::string TOOL_CALL_START = "<|tool_call_start|>";
    const std::string TOOL_CALL_END   = "<|tool_call_end|>";
    const std::string TOOL_LIST_START = "<|tool_list_start|>";
    const std::string TOOL_LIST_END   = "<|tool_list_end|>";
    const std::string THINK_START     = "<think>";
    const std::string THINK_END       = "</think>";
    const std::string GEN_PROMPT      = "<|im_start|>assistant\n";
    const std::string UNTHOUGHT_TEXT  = "unthought-content";

    // Copy reasoning to the "thinking" field the template expects
    auto adjusted_messages = json::array();
    for (auto msg : inputs.messages) {
        if (msg.contains("reasoning_content") && msg.at("reasoning_content").is_string()) {
            msg["thinking"] = msg.at("reasoning_content");
        }
        adjusted_messages.push_back(msg);
    }

    auto rendered          = common_chat_template_render_prompt(tmpl, inputs, adjusted_messages);
    data.prompt            = std::move(rendered.prompt);
    data.generation_prompt = std::move(rendered.generation_prompt);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.preserved_tokens  = { TOOL_CALL_START, TOOL_CALL_END };
    if (tool_list_tokens) {
        data.preserved_tokens.push_back(TOOL_LIST_START);
        data.preserved_tokens.push_back(TOOL_LIST_END);
    }

    // A template that opens a <think> block, or strips a closing </think> from
    // history, serves models that write reasoning blocks; LFM2.5 1.2B leaves
    // opening the block to the model. Only a template with neither tag is not
    // a reasoning template.
    auto supports_reasoning = tmpl.source().find(THINK_START) != std::string::npos ||
                              tmpl.source().find(THINK_END) != std::string::npos;
    data.supports_thinking  = supports_reasoning;
    if (supports_reasoning) {
        data.thinking_start_tag = THINK_START;
        data.thinking_end_tags  = {THINK_END};
        data.preserved_tokens.insert(data.preserved_tokens.end(), { THINK_START, THINK_END });
    }

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = has_json_schema(inputs);
    auto has_tool_calls      = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto require_tools       = has_tool_calls && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    auto extract_reasoning   = supports_reasoning && inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || has_tool_calls;

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = GEN_PROMPT;
        if (supports_reasoning) {
            data.generation_prompt += THINK_START + msg.reasoning_content;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += THINK_END;
            }
        }
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += msg.render_content();
        }

        data.prompt += data.generation_prompt;
    }

    const bool reasoning_disabled = inputs.enable_thinking.has_value() && !*inputs.enable_thinking;
    const auto think_pos = data.generation_prompt.rfind(THINK_START);
    const bool reasoning_closed_in_prefix =
        supports_reasoning && reasoning_disabled && !inputs.has_continuation() &&
        think_pos != std::string::npos &&
        data.generation_prompt.find(THINK_END, think_pos + THINK_START.size()) != std::string::npos;
    const bool thinking_opened =
        supports_reasoning && !reasoning_closed_in_prefix &&
        think_pos != std::string::npos &&
        data.generation_prompt.find(THINK_END, think_pos + THINK_START.size()) == std::string::npos;
    const bool parse_reasoning = extract_reasoning && !reasoning_closed_in_prefix;
    const std::string parser_prefix = reasoning_closed_in_prefix ? data.generation_prompt : GEN_PROMPT;
    const std::string parser_key    = reasoning_closed_in_prefix ? data.generation_prompt : "";

    common_chat_apply_cached_parser(tmpl, inputs, parser_key, data, [&](common_chat_params & data) {
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(parser_prefix);
        if (supports_reasoning && reasoning_disabled && !inputs.has_continuation() &&
            extract_reasoning && !thinking_opened) {
            generation_prompt = generation_prompt + p.stray_reasoning_close(THINK_END);
        }
        auto end = p.end();

        auto reasoning      = p.eps();
        auto reasoning_text = p.eps();
        if (parse_reasoning) {
            reasoning_text = p.reasoning(p.until(THINK_END));
            reasoning      = p.optional(p.rule("reasoning-block", THINK_START + reasoning_text + THINK_END));
        }

        auto response_format = p.eps();
        if (has_response_format) {
            response_format = p.rule("response-format",
                p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
        }

        if (!has_tool_calls) {
            if (has_response_format) {
                return generation_prompt + reasoning + p.space() + response_format + end;
            }
            return generation_prompt + reasoning + p.content(p.rest()) + end;
        }
        auto tool_calls = p.rule("tool-calls",
            p.trigger_rule("tool-call",
                p.literal(TOOL_CALL_START) +
                p.python_style_tool_calls(inputs.tools, inputs.parallel_tool_calls, /* allow_json_literals = */ true) +
                p.literal(TOOL_CALL_END)
            )
        );

        if (has_response_format && !require_tools) {
            return generation_prompt + reasoning + p.space() + (tool_calls | response_format) + end;
        }

        // The whole completion is constrained: under auto, a turn may end without a call.
        if (!require_tools) {
            tool_calls = p.optional(tool_calls);
        }

        auto content = p.text_before_calls(p.rule("content-text", p.content(p.until(TOOL_CALL_START))), inputs.tool_choice);
        auto preamble = reasoning + content;
        if (parse_reasoning && !require_tools) {
            // Text beginning with <think> reads as reasoning whenever it can, so
            // content that no reasoning precedes never begins with it.
            preamble = p.gbnf(preamble, "(reasoning-block content-text | " + UNTHOUGHT_TEXT + ")");
            // Reasoning that never closes ends with the output. It is read
            // first: the parser's content would otherwise take its <think>.
            auto unclosed = THINK_START + reasoning_text + end;
            return generation_prompt + (unclosed | (preamble + tool_calls)) + end;
        }

        return generation_prompt + preamble + tool_calls + end;
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = false;  // Enforce the whole completion, including trigger bytes.
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
            if (!has_response_format && has_tool_calls && !require_tools && parse_reasoning) {
                unopened_text_grammar(builder, UNTHOUGHT_TEXT, THINK_START, TOOL_CALL_START, false);
            }
        });

        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, TOOL_CALL_START }
        };
    }
    });

    return data;
}
