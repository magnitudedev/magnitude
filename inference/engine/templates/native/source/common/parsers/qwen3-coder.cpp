#include "parsers.h"

common_chat_params common_chat_params_init_qwen3_coder(const common_chat_template &          tmpl,
                                                              const autoparser::generation_params & inputs) {
    common_chat_params data;

    const std::string GEN_PREFIX = "<|im_start|>assistant\n";

    auto rendered          = common_chat_template_render_prompt(tmpl, inputs);
    data.prompt            = std::move(rendered.prompt);
    data.generation_prompt = std::move(rendered.generation_prompt);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;

    auto supports_reasoning = tmpl.source().find("<think>") != std::string::npos;

    data.supports_thinking = supports_reasoning;
    data.preserved_tokens  = {
        "<tool_call>",
        "</tool_call>",
    };

    auto is_qwen3_coder  = !supports_reasoning;

    if (supports_reasoning) {
        data.thinking_start_tag = "<think>";
        // Support both </think> and <tool_call> as reasoning end sequences.
        // <function= is omitted, as it is a workaround for Qwen3-Coder which is not a thinking model
        data.thinking_end_tags = { "</think>", "<tool_call>" };
        data.preserved_tokens.insert(data.preserved_tokens.end(), { "<think>", "</think>" });
    }

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|im_start|>assistant"             },
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>user\n<tool_response>" }, // Qwen3-Coder, Qwen3.5, Nemotron Nano 3
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>tool_response"         }, // StepFun-3.5-Flash
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>tool\n"                }, // Qwen4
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

        // Compact reasoning: "<think>" + reasoning + "</think>" + content with no separators (Qwen4),
        // unlike "<think>\n...\n</think>\n\n" of Qwen3.5. The template shows it when thinking is off.
        bool compact_think = false;
        if (supports_reasoning) {
            autoparser::generation_params probe;
            probe.messages              = json::array({ { { "role", "user" }, { "content", "x" } } });
            probe.add_generation_prompt = true;
            probe.enable_thinking       = false;
            try {
                compact_think = string_ends_with(
                    common_chat_template_render_prompt(tmpl, probe).generation_prompt,
                    "<think></think>");
            } catch (const std::exception &) {
                // a template that cannot render without thinking keeps the default layout
            }
        }

        data.generation_prompt = GEN_PREFIX;
        if (supports_reasoning) {
            data.generation_prompt += (compact_think ? "<think>" : "<think>\n") + msg.reasoning_content;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += compact_think ? "</think>" : "\n</think>\n\n";
            }
        }
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += msg.render_content();
        }

        data.prompt += data.generation_prompt;
    }

    const bool reasoning_disabled = inputs.enable_thinking.has_value() && !*inputs.enable_thinking;
    if (supports_reasoning && reasoning_disabled && !inputs.has_continuation()) {
        const auto pos = data.generation_prompt.rfind("<think>");
        if (pos != std::string::npos &&
            data.generation_prompt.find("</think>", pos + 7) == std::string::npos &&
            trim_whitespace(data.generation_prompt.substr(pos + 7)).empty()) {
            data.generation_prompt += "</think>";
            data.prompt            += "</think>";
        }
    }

    const auto think_pos = data.generation_prompt.rfind("<think>");
    const bool reasoning_closed_in_prefix =
        supports_reasoning && reasoning_disabled && !inputs.has_continuation() &&
        think_pos != std::string::npos &&
        data.generation_prompt.find("</think>", think_pos + 7) != std::string::npos;
    const bool thinking_opened =
        supports_reasoning && !reasoning_closed_in_prefix &&
        think_pos != std::string::npos &&
        data.generation_prompt.find("</think>", think_pos + 7) == std::string::npos;
    const bool parse_reasoning = supports_reasoning && extract_reasoning && !reasoning_closed_in_prefix;
    const std::string parser_prefix = reasoning_closed_in_prefix ? data.generation_prompt : GEN_PREFIX;
    const std::string parser_key    = reasoning_closed_in_prefix ? data.generation_prompt : (thinking_opened ? "<think>" : "");

    common_chat_apply_cached_parser(tmpl, inputs, parser_key, data, [&](common_chat_params & data) {
    std::vector<std::string> tool_call_starts = { "<tool_call>" };

    if (is_qwen3_coder) {
        // Match complete <function=name> opener for Qwen3-Coder models that occasionally omit the
        // starting <tool_call>. The model may hallucinate a tool name, but it is preferable over
        // constraining on <function which may occur in valid content generation, e.g. #include <functional>
        foreach_function(inputs.tools, [&](size_t, const json & tool) {
            const std::string name = tool.at("function").at("name");
            tool_call_starts.push_back("<function=" + name + ">");
        });
    }

    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(parser_prefix);
        if (supports_reasoning && reasoning_disabled && !inputs.has_continuation() &&
            extract_reasoning && !thinking_opened) {
            generation_prompt = generation_prompt + p.stray_reasoning_close("</think>");
        }

        auto reasoning = p.eps();
        if (parse_reasoning) {
            // Reasoning closes with </think>, at a tool call, or with the output.
            reasoning = p.optional("<think>" + p.space() +
                                   p.rule("reasoning-text", p.reasoning(p.until_one_of({ "</think>", "<tool_call>" }))) +
                                   (p.literal("</think>") | p.peek(p.literal("<tool_call>")) | p.end()));
        }

        // Standalone response format parser (no callable tools). Without tool calls,
        // only </think> closes reasoning: an implicit close before a tool call has no
        // GBNF form here and would let reasoning run into the response.
        if (has_response_format && !has_tool_calls) {
            if (reasoning_closed_in_prefix) {
                return generation_prompt << p.content(p.schema(p.json(), "response-format", inputs.json_schema));
            }
            auto response_reasoning = p.eps();
            if (parse_reasoning) {
                auto closed_think  = "<think>" + p.space() + p.reasoning(p.until("</think>")) + "</think>";
                response_reasoning = thinking_opened ? closed_think : p.optional(closed_think);
            }
            return generation_prompt + (response_reasoning << p.content(p.schema(p.json(), "response-format", inputs.json_schema)));
        }

        // Tool call parser (optionally composed with response_format under AUTO)
        if (has_tool_calls) {
            auto arg_close  = p.tool_arg_close(p.literal("\n</parameter>\n"));
            auto arg_string = p.rule("xml-arg-string",
                p.ac(p.tool_arg_string_value(p.until("\n</parameter>\n")) + arg_close, "\n</parameter>\n"));

            auto tool_choice = p.choice();
            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");

                std::vector<common_peg_parser> required_args;
                std::vector<common_peg_parser> optional_args;

                foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
                    auto rule_name = "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index);

                    auto arg_open = p.tool_arg_open("<parameter=" + p.tool_arg_name(p.literal(param.name)) + ">\n");

                    auto types = param.schema->value_types();
                    // Raw text enforces strings drawn from listed values
                    // (enum, const); other string constraints are recorded.
                    auto raw_values = templates_raw_string_values(name, *param.schema, "\n</parameter>\n");
                    auto raw_value  = p.choice();
                    if (raw_values) {
                        for (const auto & value : *raw_values) {
                            // Each value carries the close, so an ordered choice
                            // never commits to a value that prefixes another.
                            raw_value |= p.tool_arg_string_value(p.literal(value)) + arg_close;
                        }
                    }

                    auto arg_value = p.eps();
                    if (!types.has(common_chat_schema::TYPE_STRING) || (raw_values && raw_values->empty())) {
                        arg_value = p.tool_arg_json_value(p.schema(p.json(), rule_name + "-schema", doc, *param.schema)) + arg_close;
                    } else if (raw_values && types.is_only(common_chat_schema::TYPE_STRING)) {
                        arg_value = raw_value;
                    } else if (raw_values) {
                        // JSON alternatives are tried first to type the value;
                        // listed strings may also be written raw.
                        arg_value = p.atomic(p.tool_arg_json_value(p.schema(p.json(), rule_name + "-schema", doc, *param.schema)) + arg_close) |
                                    raw_value;
                    } else if (types.is_only(common_chat_schema::TYPE_STRING)) {
                        arg_value = arg_string;
                    } else {
                        // The string alternative accepts any text, so the grammar only keeps the raw string
                        // rule. The parser still tries the JSON alternatives first to type the value,
                        // so structured and numeric values follow only their JSON type.
                        if (types.has(common_chat_schema::TYPE_OBJECT) || types.has(common_chat_schema::TYPE_ARRAY) ||
                            types.has(common_chat_schema::TYPE_NUMBER) || types.has(common_chat_schema::TYPE_INTEGER)) {
                            templates_native::relax(name, *param.schema, "type", common_chat_schema_relaxation::REASON_UNENFORCED);
                        }
                        auto json_value = p.choice();
                        if (types.has(common_chat_schema::TYPE_OBJECT)) {
                            json_value |= p.json_object();
                        }
                        if (types.has(common_chat_schema::TYPE_ARRAY)) {
                            json_value |= p.json_array();
                        }
                        if (types.has(common_chat_schema::TYPE_NUMBER) || types.has(common_chat_schema::TYPE_INTEGER)) {
                            json_value |= p.json_number();
                        }
                        if (types.has(common_chat_schema::TYPE_BOOLEAN)) {
                            json_value |= p.json_bool();
                        }
                        if (types.has(common_chat_schema::TYPE_NULL)) {
                            json_value |= p.json_null();
                        }
                        arg_value = p.gbnf(p.atomic(p.tool_arg_json_value(json_value) + arg_close) | arg_string, "xml-arg-string");
                    }

                    auto arg_rule = p.rule(rule_name, p.tool_arg(arg_open + arg_value));

                    (param.required ? required_args : optional_args).push_back(arg_rule);
                });

                // Accept required arguments in any order, as Qwen does not always adhere to the
                // order provided.
                auto args = p.permute("tool-" + std::to_string(tool_index) + "-args", required_args);
                if (!optional_args.empty()) {
                    args = args + p.zero_or_more(p.choice(optional_args));
                }

                auto func = p.tool(p.tool_open("<function=" + p.tool_name(p.literal(name)) + ">\n") +
                                   p.tool_args(args) +
                                   p.tool_close(p.literal("</function>\n")));

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), func);
            });

            auto min_calls = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? 1 : 0;

            auto tool_call_body = tool_choice + "</tool_call>" + p.space();
            auto tool_call      = p.rule("tool-call", "<tool_call>\n" + tool_call_body);

            // Qwen3-Coder models may occasionally omit the <tool_call> token.
            auto tool_call_first = is_qwen3_coder ?
                p.rule("tool-call-first", p.optional(p.literal("<tool_call>\n")) + tool_call_body) :
                tool_call;

            auto calls      = p.rule("tool-calls", inputs.parallel_tool_calls ? tool_call_first + p.zero_or_more(tool_call) : tool_call_first);

            if (has_response_format && !require_tools) {
                auto calls_root      = p.trigger_rule("tool-call-root", calls);
                auto response_format = p.rule("response-format",
                    p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
                if (reasoning_closed_in_prefix || !parse_reasoning) {
                    return generation_prompt << (calls_root | response_format);
                }
                auto think_body   = "<think>" + p.space() +
                                    p.rule("reasoning-text", p.reasoning(p.until_one_of({ "</think>", "<tool_call>" })));
                auto after_closed = p.space() + (calls_root | response_format);
                auto thought      = think_body + ((p.literal("</think>") + after_closed) |
                                                  (p.peek(p.literal("<tool_call>")) + calls_root));
                auto body         = thinking_opened ? thought : (thought | after_closed);
                std::string think             = "\"<think>\" reasoning-text";
                std::string after_closed_gbnf = "space (tool-call-root | response-format)";
                std::string with_think        = think + " (\"</think>\" " + after_closed_gbnf + " | tool-call-root)";
                std::string grammar           = thinking_opened ? with_think : "(" + with_think + " | " + after_closed_gbnf + ")";
                return generation_prompt + p.gbnf(body, grammar);
            }

            auto tool_calls = p.trigger_rule("tool-call-root", p.repeat(calls, min_calls, 1));
            auto content    = p.rule("content-text", p.content(p.until_one_of(tool_call_starts)));

            // `content` is a greedy `until_one_of` scanner (matching all whitespace)
            // and under `REQUIRED`, `text_before_calls` is already `p.space()`. Never
            // append a redundant trailing `space` before `tool_calls`: it creates an
            // ambiguous whitespace DFA state that defeats llguidance's bias cache and
            // vocabulary slicer on every whitespace/content transition.
            auto body = reasoning_closed_in_prefix
                ? (p.text_before_calls(content, inputs.tool_choice) + tool_calls)
                : ((reasoning << p.text_before_calls(content, inputs.tool_choice)) + tool_calls);
            if (parse_reasoning) {
                // GBNF has no lookahead. Reasoning closed implicitly by a tool
                // call is exactly reasoning followed directly by the calls;
                // rendering the peek as empty would let reasoning run into
                // content and split a tool-call opener across both. Every
                // way to reach the first call shares one path into the calls.
                // Neither `reasoning-text` nor `content-text` needs surrounding
                // `space` in GBNF: both already match all whitespace, and
                // trailing `space` creates a whitespace DFA state that defeats
                // llguidance's bias cache and vocabulary slicer.
                std::string think         = "\"<think>\" reasoning-text";
                std::string closed        = think + " \"</think>\"";
                std::string text          = min_calls == 0 ? " content-text" : " space";
                std::string before_calls  = think + " (\"</think>\"" + text + ")?";
                std::string without_calls = closed + text;
                // Reasoning the generation prompt opens is only reasoning:
                // content follows only its close. Otherwise it may be skipped.
                if (!thinking_opened) {
                    before_calls += " |" + text;
                    without_calls = "(" + closed + ")?" + text;
                }
                std::string grammar = "((" + before_calls + ") tool-calls";
                if (min_calls == 0) {
                    // Without a required call, the output may also end in
                    // reasoning that never closes.
                    grammar += " | " + without_calls + " | " + think;
                }
                body = p.gbnf(body, grammar + ")");
            }
            return generation_prompt + body;
        }

        // Content only parser
        if (reasoning_closed_in_prefix) {
            return generation_prompt + p.content(p.rest());
        }
        return generation_prompt + (reasoning << p.content(p.rest()));
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = false;  // Enforce the whole completion, including trigger bytes.

        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
        });

        if (data.grammar_lazy) {
            for (const auto & start : tool_call_starts) {
                data.grammar_triggers.push_back({ COMMON_GRAMMAR_TRIGGER_TYPE_WORD, start });
            }
        }
    }
    });

    return data;
}
