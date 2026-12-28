#include "parsers.h"

static const std::string MINISTRAL3_UNTHOUGHT_TEXT = "unthought-content";

common_chat_params common_chat_params_init_ministral_3(const common_chat_template &    tmpl,
                                                              const autoparser::generation_params & inputs) {
    common_chat_params data;

    // Build up messages to follow the format: https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512/blob/main/chat_template.jinja
    auto adjusted_messages = json::array();
    for (const auto & msg : inputs.messages) {
        auto role = msg.value("role", "");
        if (role != "system" && role != "assistant") {
            // Only adjust system and assistant messages. Interestingly, the system message may contain thinking.
            adjusted_messages.push_back(msg);
            continue;
        }

        auto content = json::array();

        // If message contains `reasoning_content`, add it as a block of type `thinking`
        if (msg.contains("reasoning_content") && msg.at("reasoning_content").is_string()) {
            content.push_back({
                { "type",     "thinking"                                     },
                { "thinking", msg.at("reasoning_content").get<std::string>() },
            });
        }

        // If message contains `content`, add it as a block of type `text`
        if (msg.contains("content")) {
            if (msg.at("content").is_string()) {
                content.push_back({
                    { "type", "text"                               },
                    { "text", msg.at("content").get<std::string>() },
                });
            } else if (msg.at("content").is_array()) {
                auto blocks = msg.at("content");
                content.insert(blocks);
            }
        }

        auto adjusted       = msg;
        adjusted["content"] = content;
        adjusted.erase("reasoning_content");
        adjusted_messages.push_back(adjusted);
    }

    const bool is_v15         = tmpl.source().find("[MODEL_SETTINGS]") != std::string::npos;
    const bool has_img_marker = tmpl.source().find("[IMG]") != std::string::npos;
    auto has_tools            = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format  = has_json_schema(inputs);
    auto has_tool_calls       = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto require_tools        = has_tool_calls && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    auto extract_reasoning    = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar      = has_response_format || has_tool_calls;
    const bool reasoning_disabled = inputs.enable_thinking.has_value() && !*inputs.enable_thinking;
    const bool v15_low_with_hidden_reasoning = is_v15 && reasoning_disabled && !inputs.has_continuation();

    std::optional<json> additional_context;
    if (is_v15 && has_response_format && !require_tools) {
        additional_context = json{ { "json_schema", inputs.json_schema } };
    }
    // NemoChonk's template accepts low/high/max, not the API's "none".
    // Low is best effort: a generated thinking block must still be parsed.
    if (v15_low_with_hidden_reasoning && !inputs.extra_context.contains("reasoning_effort")) {
        if (!additional_context) {
            additional_context = json::object();
        }
        (*additional_context)["reasoning_effort"] = "low";
    }

    data.supports_thinking  = true;
    data.thinking_start_tag = "[THINK]";
    data.thinking_end_tags  = {"[/THINK]"};
    auto rendered = has_img_marker
        ? common_chat_render_with_image_markers(
              tmpl, inputs, std::move(adjusted_messages), "[IMG]", additional_context, true)
        : common_chat_template_render_prompt(
              tmpl, inputs, /* messages_override = */ adjusted_messages, std::nullopt, additional_context);
    data.prompt            = std::move(rendered.prompt);
    data.generation_prompt = std::move(rendered.generation_prompt);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.preserved_tokens  = {
        "[THINK]",
        "[/THINK]",
        "[TOOL_CALLS]",
        "[ARGS]",
    };
    if (is_v15) {
        data.preserved_tokens.push_back("[MODEL_SETTINGS]");
        data.preserved_tokens.push_back("[/MODEL_SETTINGS]");
    }

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = "[THINK]" + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += "[/THINK]" + msg.render_content();
        }

        data.prompt += data.generation_prompt;
    }

    // Older Ministral models retain the empty thinking prefix. On v15 it can
    // make the model omit the opening tag while still generating a thought.
    const bool reasoning_closed_in_prefix = !is_v15 && reasoning_disabled && !inputs.has_continuation();
    if (reasoning_closed_in_prefix) {
        data.generation_prompt += "[THINK][/THINK]";
        data.prompt            += "[THINK][/THINK]";
    }
    const bool parse_reasoning = extract_reasoning && !reasoning_closed_in_prefix;
    const std::string parser_key = reasoning_closed_in_prefix ? data.generation_prompt : "";

    common_chat_apply_cached_parser(tmpl, inputs, parser_key, data, [&](common_chat_params & data) {
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = reasoning_closed_in_prefix
            ? p.literal(data.generation_prompt)
            : p.eps();
        if ((reasoning_closed_in_prefix || v15_low_with_hidden_reasoning) && extract_reasoning) {
            generation_prompt = generation_prompt + p.stray_reasoning_close("[/THINK]");
        }
        auto reasoning_text    = p.eps();
        auto reasoning         = p.eps();
        if (parse_reasoning) {
            reasoning_text = p.until("[/THINK]");
            if (!v15_low_with_hidden_reasoning) {
                reasoning_text = p.reasoning(reasoning_text);
            }
            reasoning      = p.optional(p.rule("reasoning-block", ("[THINK]" + reasoning_text + "[/THINK]") + p.space()));
        }

        auto response_format = p.eps();
        if (has_response_format) {
            if (is_v15) {
                // Mistral v15 passes json_schema in [MODEL_SETTINGS] and emits raw JSON.
                response_format = p.rule("response-format-block",
                    p.content(p.schema(p.json(), "response-format", inputs.json_schema)));
            } else {
                // Ministral wants to emit json surrounded by code fences
                response_format = p.rule("response-format-block",
                    p.literal("```json") << p.content(p.schema(p.json(), "response-format", inputs.json_schema)) << p.literal("```"));
            }
        }

        // Standalone response format parser
        if (has_response_format && !has_tool_calls) {
            return generation_prompt + reasoning + (parse_reasoning ? p.eps() : p.space()) + response_format + p.end();
        }

        // Tool call parser (optionally composed with response_format under AUTO)
        if (has_tool_calls) {
            auto tool_choice = p.choice();
            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");
                const auto   schema   = common_chat_tool_parameters(function);

                tool_choice |=
                    p.rule("tool-" + std::to_string(tool_index), p.tool_open(p.tool_name(p.literal(name)) + "[ARGS]") +
                                               p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", schema)));
            });

            auto max_calls  = inputs.parallel_tool_calls ? -1 : 1;
            if (has_response_format && !require_tools) {
                auto required_calls = p.trigger_rule("tool-call", p.repeat("[TOOL_CALLS]" + tool_choice, 1, max_calls));
                return generation_prompt + reasoning + (parse_reasoning ? p.eps() : p.space()) + (required_calls | response_format) + p.end();
            }

            auto min_calls  = require_tools ? 1 : 0;
            auto tool_calls = p.trigger_rule("tool-call", p.repeat("[TOOL_CALLS]" + tool_choice, min_calls, max_calls));

            auto content  = p.text_before_calls(p.rule("content-text", p.content(p.until("[TOOL_CALLS]"))), inputs.tool_choice);
            auto preamble = reasoning + content;
            if (parse_reasoning && min_calls == 0) {
                // Text beginning with [THINK] reads as reasoning whenever it can, so
                // content that no reasoning precedes never begins with it.
                preamble = p.gbnf(preamble, "(reasoning-block content-text | " + MINISTRAL3_UNTHOUGHT_TEXT + ")");
                // Reasoning that never closes ends with the output. It is read
                // first: content beginning with [THINK] would take it.
                return generation_prompt + (("[THINK]" + reasoning_text + p.end()) | (preamble + tool_calls)) + p.end();
            }
            return generation_prompt + preamble + tool_calls + p.end();
        }

        // Content only parser
        include_grammar = false;
        if (reasoning_closed_in_prefix) {
            return generation_prompt + p.content(p.rest()) + p.end();
        }
        if (v15_low_with_hidden_reasoning && parse_reasoning) {
            // A reply that ends inside an opened thought has no answer text.
            return generation_prompt + (("[THINK]" + reasoning_text + p.end()) |
                                        (reasoning + p.content(p.rest()) + p.end()));
        }
        return generation_prompt + (reasoning << p.content(p.rest()));
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = false;  // Enforce the whole completion, including trigger bytes.

        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
            if (!has_response_format && has_tool_calls && !require_tools && parse_reasoning) {
                unopened_text_grammar(builder, MINISTRAL3_UNTHOUGHT_TEXT, "[THINK]", "[TOOL_CALLS]", false);
            }
        });

        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "[TOOL_CALLS]" }
        };
    }
    });

    return data;
}
