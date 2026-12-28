#include "parsers.h"

static const std::string MINICPM5_RAW_VALUE      = "raw-param-value";
static const std::string MINICPM5_UNTHOUGHT_TEXT = "unthought-content";

// MiniCPM5 format:
// - Reasoning: <think>{reasoning}</think> (optional)
// - Tool calls: <function name="foo"><param name="bar">value</param></function>
common_chat_params common_chat_params_init_minicpm5(const common_chat_template &          tmpl,
                                                           const autoparser::generation_params & inputs) {
    common_chat_params data;

    auto rendered          = common_chat_template_render_prompt(tmpl, inputs);
    data.prompt            = std::move(rendered.prompt);
    data.generation_prompt = std::move(rendered.generation_prompt);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;
    data.preserved_tokens  = {
        "<function",
        "<param",
        "</function>",
        "</param>",
        "<think>",
        "</think>",
    };

    data.thinking_start_tag = "<think>";
    data.thinking_end_tags  = {"</think>"};

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|im_start|>assistant"             },
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>user\n<tool_response>" },
        { COMMON_CHAT_ROLE_USER,      "<|im_start|>user"                  },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|im_start|>system"                },
    };

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = has_json_schema(inputs);
    auto has_tool_calls      = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto require_tools       = has_tool_calls && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || has_tool_calls;

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = "<|im_start|>assistant\n<think>\n" + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += "\n</think>\n\n" + msg.render_content();
        }

        data.prompt += data.generation_prompt;
    }

    const bool reasoning_disabled = inputs.enable_thinking.has_value() && !*inputs.enable_thinking;
    const auto think_pos = data.generation_prompt.rfind("<think>");
    const bool reasoning_closed_in_prefix =
        reasoning_disabled && !inputs.has_continuation() &&
        think_pos != std::string::npos &&
        data.generation_prompt.find("</think>", think_pos + 7) != std::string::npos;
    const bool parse_reasoning = extract_reasoning && !reasoning_closed_in_prefix;
    const std::string parser_prefix = reasoning_closed_in_prefix ? data.generation_prompt : "<|im_start|>assistant\n";
    const std::string parser_key    = reasoning_closed_in_prefix ? data.generation_prompt : "";

    common_chat_apply_cached_parser(tmpl, inputs, parser_key, data, [&](common_chat_params & data) {
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(parser_prefix);
        if (reasoning_closed_in_prefix && extract_reasoning) {
            generation_prompt = generation_prompt + p.stray_reasoning_close("</think>");
        }

        auto reasoning      = p.eps();
        auto reasoning_text = p.eps();
        if (parse_reasoning) {
            reasoning_text = p.reasoning(p.until("</think>"));
            reasoning      = p.optional(p.rule("reasoning-block", ("<think>" << (reasoning_text + "</think>")) + p.space()));
        }

        auto response_format = p.eps();
        if (has_response_format) {
            response_format = p.rule("response-format-block",
                p.content(p.schema(p.json(), "response-format", inputs.json_schema)));
        }

        // Standalone response format parser
        if (has_response_format && !has_tool_calls) {
            return generation_prompt + reasoning + response_format + p.end();
        }

        if (has_tool_calls) {
            // CDATA lets a value carry characters that would otherwise close the tag (e.g.
            // </param>); capture the inner text only, excluding the CDATA markers.
            auto string_value = p.choice({
                p.literal("<![CDATA[") + p.ac(p.tool_arg_string_value(p.until("]]>")) + p.literal("]]>"), "]]>") + p.tool_arg_close(p.literal("</param>")),
                p.gbnf(p.negate(p.literal("<![CDATA[")) + p.ac(p.tool_arg_string_value(p.until("</param>")) + p.tool_arg_close(p.literal("</param>")), "</param>"),
                       MINICPM5_RAW_VALUE)
            });

            auto tool_choice = p.choice();
            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");

                std::vector<common_peg_parser> arg_rules;
                foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & prop, const common_chat_schema_document_ptr & doc) {
                    auto value_parser = p.eps();
                    if (prop.schema->may_be_string()) {
                        templates_raw_string_argument(name, *prop.schema);
                        value_parser = string_value;
                    } else {
                        value_parser = p.tool_arg_json_value(
                                p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index) + "-schema", doc, *prop.schema)
                            ) + p.tool_arg_close(p.literal("</param>"));
                    }

                    arg_rules.push_back(p.tool_arg(
                        p.tool_arg_open(p.literal("<param name=\"") + p.tool_arg_name(p.literal(prop.name)) + p.literal("\">")) +
                        value_parser
                    ));
                });

                auto args = p.eps();
                if (!arg_rules.empty()) {
                    args = p.zero_or_more(p.choice(arg_rules) + p.space());
                }

                // Each argument owns the whitespace after it, so none precedes the
                // close: two adjacent optional spaces would read the same text many ways.
                auto tool_parser = p.tool(
                    p.tool_open(p.literal("<function name=\"") + p.tool_name(p.literal(name)) + p.literal("\">"))
                    << p.tool_args(args)
                    + p.tool_close(p.literal("</function>")));

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), tool_parser);
            });

            auto max_calls  = inputs.parallel_tool_calls ? -1 : 1;
            auto tool_calls = p.trigger_rule("tool-call", p.repeat(tool_choice + p.space(), 1, max_calls));
            if (has_response_format && !require_tools) {
                return generation_prompt + reasoning + (tool_calls | response_format) + p.end();
            }
            // The whole completion is constrained: under auto, a turn may end without a call.
            if (!require_tools) {
                tool_calls = p.optional(tool_calls);
            }

            auto content = p.text_before_calls(p.rule("content-text", p.content(p.until("<function"))), inputs.tool_choice);
            auto preamble = reasoning + content;
            if (parse_reasoning && !require_tools) {
                // Text beginning with <think> reads as reasoning whenever it can, so
                // content that no reasoning precedes never begins with it.
                preamble = p.gbnf(preamble, "(reasoning-block content-text | " + MINICPM5_UNTHOUGHT_TEXT + ")");
                // Reasoning that never closes ends with the output. It is read
                // first: the parser's content would otherwise take its <think>.
                auto unclosed = ("<think>" << reasoning_text) + p.end();
                return generation_prompt + (unclosed | (preamble + tool_calls)) + p.end();
            }

            return generation_prompt + preamble + tool_calls + p.end();
        }

        return generation_prompt + reasoning + p.content(p.rest()) + p.end();
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = false;  // Enforce the whole completion, including trigger bytes.
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
            if (has_tool_calls) {
                unopened_text_grammar(builder, MINICPM5_RAW_VALUE, "<![CDATA[", "</param>", true);
                if (!has_response_format && parse_reasoning && !require_tools) {
                    unopened_text_grammar(builder, MINICPM5_UNTHOUGHT_TEXT, "<think>", "<function", false);
                }
            }
        });

        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "<function" },
        };
    }
    });

    return data;
}
