#include "parsers.h"

static const std::string DEEPSEEK_UNTHOUGHT_TEXT = "unthought-content";

// The DeepSeek V4 reference implementation renders consecutive tool results into a single
// user block, ordered by the tool call order of the preceding assistant message (matched
// by tool call id) rather than by the order they appear in the conversation.
static json deepseek_v4_sort_tool_results(const json & messages) {
    json adjusted = messages;
    std::map<std::string, size_t> call_order;

    for (size_t i = 0; i < adjusted.size();) {
        const auto & msg  = adjusted[i];
        const auto   role = msg.value("role", "");

        if (role == "assistant" && msg.contains("tool_calls") &&
                msg.at("tool_calls").is_array() && !msg.at("tool_calls").empty()) {
            call_order.clear();
            const auto & tool_calls = msg.at("tool_calls");
            for (size_t idx = 0; idx < tool_calls.size(); idx++) {
                auto id = tool_calls[idx].value("id", "");
                if (!id.empty()) {
                    call_order[id] = idx;
                }
            }
            i++;
            continue;
        }

        if (role != "user" && role != "tool") {
            i++;
            continue;
        }

        // collect a maximal run of user/tool messages - they render into one user block
        std::vector<size_t> tool_positions;
        size_t run_end = i;
        for (; run_end < adjusted.size(); run_end++) {
            const auto r = adjusted[run_end].value("role", "");
            if (r == "tool") {
                tool_positions.push_back(run_end);
            } else if (r != "user") {
                break;
            }
        }

        if (tool_positions.size() > 1 && !call_order.empty()) {
            std::vector<json> results;
            results.reserve(tool_positions.size());
            for (auto pos : tool_positions) {
                results.push_back(adjusted[pos]);
            }
            std::stable_sort(results.begin(), results.end(), [&](const json & a, const json & b) {
                const auto order = [&](const json & m) {
                    auto it = call_order.find(m.value("tool_call_id", ""));
                    return it == call_order.end() ? (size_t) 0 : it->second;
                };
                return order(a) < order(b);
            });
            for (size_t k = 0; k < tool_positions.size(); k++) {
                adjusted[tool_positions[k]] = std::move(results[k]);
            }
        }

        i = run_end;
    }

    return adjusted;
}

common_chat_params common_chat_params_init_deepseek_v3_2(const common_chat_template &    tmpl,
                                                                 const autoparser::generation_params & inputs) {
    common_chat_params data;

    // V4 uses the same DSML markup as V3.2, but names the tool call block "tool_calls"
    // instead of "function_calls", renders tool results in tool call order and its
    // non-thinking generation prompt ends with a bare </think> instead of an empty
    // <think></think> pair.
    const bool is_v4 = tmpl.source().find("function_calls") == std::string::npos;
    // V4.1: DSML tag names carry a leading space, e.g. <｜DSML｜ calls>
    const bool is_v41 = is_v4 && tmpl.source().find("｜DSML｜ calls>") != std::string::npos;

    std::optional<json> adjusted_messages;
    if (is_v4) {
        adjusted_messages = deepseek_v4_sort_tool_results(inputs.messages);
    }

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = has_json_schema(inputs);
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    bool has_tool_calls      = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    bool require_tools       = has_tool_calls && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    auto include_grammar     = has_response_format || has_tool_calls;

    std::optional<json> additional_context;
    if (is_v4 && has_response_format && !require_tools) {
        additional_context = json{ { "response_format", inputs.json_schema } };
    }

    const std::string DSML         = "｜DSML｜";
    const std::string THINK_START  = "<think>";
    const std::string THINK_END    = "</think>";
    const std::string TAG_SP       = is_v41 ? " " : "";
    const std::string TC_BLOCK     = is_v41 ? "calls" : is_v4 ? "tool_calls" : "function_calls";
    const std::string FC_START     = "<" + DSML + TAG_SP + TC_BLOCK + ">";
    const std::string FC_END       = "</" + DSML + TAG_SP + TC_BLOCK + ">";
    const std::string INVOKE_START = "<" + DSML + TAG_SP + "invoke";
    const std::string INVOKE_END   = "</" + DSML + TAG_SP + "invoke>";
    const std::string PARAM_START  = "<" + DSML + TAG_SP + "parameter";
    const std::string PARAM_END    = "</" + DSML + TAG_SP + "parameter>";
    const std::string TC_SEPARATOR = "\n\n";

    const std::string IMG_PLACEHOLDER = "<｜deepseek_image｜>";
    const bool has_deepseek_image = tmpl.source().find(IMG_PLACEHOLDER) != std::string::npos;
    auto rendered = has_deepseek_image
        ? common_chat_render_with_image_markers(
              tmpl,
              inputs,
              adjusted_messages.has_value() ? std::move(*adjusted_messages) : inputs.messages,
              IMG_PLACEHOLDER,
              additional_context)
        : common_chat_template_render_prompt(
              tmpl, inputs, adjusted_messages, std::nullopt, additional_context);
    data.prompt = std::move(rendered.prompt);
    data.generation_prompt = std::move(rendered.generation_prompt);
    // The reply opens as the template renders it, before any reasoning tag:
    // `<｜Assistant｜>` after a user turn, `\n\n` after tool results.
    const std::string opener = data.generation_prompt.substr(0,
        std::min(data.generation_prompt.find(THINK_START), data.generation_prompt.find(THINK_END)));
    data.format             = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking  = true;
    data.thinking_start_tag = THINK_START;
    data.thinking_end_tags  = {THINK_END, FC_START};
    data.preserved_tokens   = {
        DSML,
        THINK_START,
        THINK_END,
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        if (is_v4 && msg.reasoning_content.empty()) {
            data.generation_prompt = opener + THINK_END;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += msg.render_content();
            }
        } else {
            data.generation_prompt = opener + THINK_START + msg.reasoning_content;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += THINK_END + msg.render_content();
            }
        }

        data.prompt += data.generation_prompt;
    }

    const bool thinking = extract_reasoning && inputs.enable_thinking.value_or(true);
    const bool opened   = thinking &&
        data.generation_prompt.compare(opener.size(), THINK_START.size(), THINK_START) == 0;

    std::string parser_key_prompt = opener;
    parser_key_prompt.push_back('\0');
    parser_key_prompt.push_back(opened ? '1' : '0');

    common_chat_apply_cached_parser(tmpl, inputs, parser_key_prompt, data, [&](common_chat_params & data) {
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(opener);
        auto end               = p.end();

        // build tool call section first since we might need it in reasoning
        auto tool_choice = p.choice();
        if (has_tool_calls) {
            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");

                std::vector<common_peg_parser> required_parsers;
                std::vector<common_peg_parser> optional_parsers;
                foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
                    bool is_string = param.schema->may_be_string();
                    if (is_string) {
                        templates_raw_string_argument(name, *param.schema);
                    }

                    auto arg = p.tool_arg(
                        p.tool_arg_open(p.literal(PARAM_START + " name=\"") + p.tool_arg_name(p.literal(param.name)) +
                                        p.literal("\" string=\"" + std::string(is_string ? "true" : "false") + "\">")) +
                        (is_string ?
                             p.tool_arg_string_value(p.until(PARAM_END)) :
                             p.tool_arg_json_value(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index) + "-schema",
                                                            doc, *param.schema))) +
                        p.tool_arg_close(p.literal(PARAM_END)));

                    auto named_arg = p.rule("tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index), arg);
                    if (param.required) {
                        required_parsers.push_back(named_arg);
                    } else {
                        optional_parsers.push_back(named_arg);
                    }
                });

                common_peg_parser args_seq = p.eps();
                for (size_t i = 0; i < required_parsers.size(); i++) {
                    if (i > 0) {
                        args_seq = args_seq + p.space();
                    }
                    args_seq = args_seq + required_parsers[i];
                }

                if (!optional_parsers.empty()) {
                    common_peg_parser any_opt = p.choice();
                    for (const auto & opt : optional_parsers) {
                        any_opt |= opt;
                    }
                    args_seq = args_seq + p.repeat(p.space() + any_opt, 0, -1);
                }

                common_peg_parser invoke_body = args_seq;
                auto              func_parser = p.tool(p.tool_open(p.literal(INVOKE_START + " name=\"") +
                                                                   p.tool_name(p.literal(name)) + p.literal("\">\n")) +
                                                       invoke_body + p.space() + p.tool_close(p.literal(INVOKE_END)));

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), func_parser);
            });
        }

        common_peg_parser tool_calls = p.eps();
        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call",
                p.literal(FC_START) + p.space() + tool_choice +
                p.zero_or_more(p.space() + tool_choice) + p.space() + p.literal(FC_END));
        } else {
            tool_calls = p.trigger_rule("tool-call",
                p.literal(FC_START) + p.space() + tool_choice + p.space() + p.literal(FC_END));
        }

        auto reasoning = p.eps();
        auto obligatory_tool_calls = tool_calls;

        if (!require_tools) {
            tool_calls = p.optional(tool_calls);
        }

        // Reasoning the generation prompt opens is only reasoning: it ends at
        // `</think>`, or at the calls block, which it may open directly.
        auto thought_text = p.eps();
        if (thinking) {
            thought_text = p.reasoning(p.until(THINK_END));
            reasoning    = p.optional(p.rule("reasoning-block", THINK_START + thought_text + THINK_END));
        } else if (extract_reasoning) {
            // Thinking disabled but reasoning extraction requested: the generation prompt
            // contains an empty <think></think> pair (V3.2) or a bare </think> (V4) that
            // must still be consumed, followed by an optional stray </think> from the model.
            reasoning = is_v4
                ? p.optional(p.literal(THINK_END))
                : p.optional(p.rule("reasoning-block", p.literal(THINK_START) + p.until(THINK_END) + p.literal(THINK_END)));
            if (!inputs.has_continuation()) {
                reasoning = reasoning + p.stray_reasoning_close(THINK_END);
            }
        }

        if (has_response_format && !require_tools) {
            auto response_format = p.rule("response-format",
                p.literal("```json") + p.space() +
                p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)) +
                p.space() + p.literal("```"));
            if (!has_tool_calls) {
                auto rf_reasoning = opened
                    ? p.rule("reasoning-block", THINK_START + thought_text + THINK_END)
                    : reasoning;
                return generation_prompt + rf_reasoning + p.space() + response_format + end;
            }
            if (opened) {
                auto reasoning_text  = p.reasoning(p.until_one_of({ TC_SEPARATOR + FC_START, FC_START, THINK_END }));
                auto after_reasoning = (THINK_END + p.space() + (obligatory_tool_calls | response_format))
                                     | (p.optional(p.literal(TC_SEPARATOR)) + obligatory_tool_calls);
                return generation_prompt + THINK_START + reasoning_text + after_reasoning + end;
            }
            return generation_prompt + reasoning + p.space() + (obligatory_tool_calls | response_format) + end;
        }

        if (!has_tool_calls) {
            return generation_prompt + reasoning + p.content(p.rest()) + end;
        }

        // Content may begin with anything, `<think>` included: the reasoning
        // before it, if any, has closed. In PEG, `p.space()` consumes the `\n\n`
        // separator before `FC_START` so it is excluded from `content`; in GBNF,
        // `until` already matches all whitespace before `FC_START`, so emitting a
        // trailing `space` would only create an ambiguous whitespace DFA state.
        auto content_before_tools = p.text_before_calls(
            p.rule("content-text", p.content(p.until_one_of({ TC_SEPARATOR + FC_START, FC_START })) + p.gbnf(p.space(), "")),
            inputs.tool_choice);
        if (opened) {
            // The end of output also ends the reasoning when no call is
            // required; as the last alternative, nothing follows it in the
            // grammar.
            auto reasoning_text = p.reasoning(p.until_one_of({ TC_SEPARATOR + FC_START, FC_START, THINK_END }));
            auto after_reasoning = (THINK_END + content_before_tools + tool_calls) | (p.gbnf(p.space(), "") + obligatory_tool_calls);
            if (!require_tools) {
                after_reasoning |= end;
            }
            return generation_prompt + THINK_START + reasoning_text + after_reasoning + end;
        }
        if ((thinking || (extract_reasoning && !is_v4)) && !require_tools) {
            // Text beginning with `<think>` reads as reasoning whenever it can, so
            // content that no reasoning precedes never begins with it.
            auto preamble = p.gbnf(
                reasoning + content_before_tools,
                "(reasoning-block content-text | " + DEEPSEEK_UNTHOUGHT_TEXT + ")");
            if (thinking) {
                // Reasoning the model opens and never closes ends with the output.
                // It is read first: content beginning with `<think>` would take it.
                auto unclosed = THINK_START + thought_text + end;
                return generation_prompt + (unclosed | (preamble + tool_calls)) + end;
            }
            return generation_prompt + preamble + tool_calls + end;
        }
        return generation_prompt + reasoning + content_before_tools + tool_calls + end;
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = false;  // Enforce the whole completion, including trigger bytes.
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
            if (!has_response_format && has_tool_calls && !opened &&
                (thinking || (extract_reasoning && !is_v4)) && !require_tools) {
                unopened_text_grammar(builder, DEEPSEEK_UNTHOUGHT_TEXT, THINK_START, FC_START, false);
            }
        });

        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, FC_START },
        };
    }
    });

    return data;
}
