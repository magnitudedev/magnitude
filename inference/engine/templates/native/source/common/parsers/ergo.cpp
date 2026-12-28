#include "parsers.h"

// Amazon Ergo format:
//
// Each turn is `Role<ctrl0>...<ctrl100>` joined by `\n`, where Role is one of
// System, User, Assistant, CodeExecutor.
//
// An assistant turn has the structure:
//   Assistant<ctrl0><ctrl1>{reasoning}<ctrl2>{content}(<ctrl3>{"name":"...","arguments":{...}}<ctrl4>)*<ctrl100>
//
// The generation prompt ends with `\nAssistant<ctrl0><ctrl1>` when thinking is
// enabled (default), or `\nAssistant<ctrl0><ctrl1><ctrl2>` when
// `enable_thinking` is false.
common_chat_params common_chat_params_init_ergo(const common_chat_template &          tmpl,
                                                const autoparser::generation_params & inputs) {
    common_chat_params data;

    const std::string ROLE_END    = "<ctrl0>";
    const std::string THINK_START = "<ctrl1>";
    const std::string THINK_END   = "<ctrl2>";
    const std::string TOOL_START  = "<ctrl3>";
    const std::string TOOL_END    = "<ctrl4>";
    const std::string TURN_END    = "<ctrl100>";
    const std::string BOS         = "<bos>";
    const std::string EOS         = "<eos>";

    const std::string GEN_PREFIX  = "\nAssistant" + ROLE_END;

    auto rendered           = common_chat_template_render_prompt(tmpl, inputs);
    data.prompt             = std::move(rendered.prompt);
    data.generation_prompt  = std::move(rendered.generation_prompt);
    data.format             = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking  = true;
    data.thinking_start_tag = THINK_START;
    data.thinking_end_tags  = { THINK_END };
    data.additional_stops   = { TURN_END, EOS };

    data.preserved_tokens = {
        ROLE_END, THINK_START, THINK_END,
        TOOL_START, TOOL_END, TURN_END,
        BOS, EOS,
    };

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "Assistant" + ROLE_END    },
        { COMMON_CHAT_ROLE_USER,      "User" + ROLE_END         },
        { COMMON_CHAT_ROLE_SYSTEM,    "System" + ROLE_END       },
        { COMMON_CHAT_ROLE_TOOL,      "CodeExecutor" + ROLE_END },
    };

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = has_json_schema(inputs);
    auto has_tool_calls      = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto require_tools       = has_tool_calls && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || has_tool_calls;

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = GEN_PREFIX + THINK_START + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += THINK_END + msg.render_content();
        }

        data.prompt += data.generation_prompt;
    }

    const bool reasoning_disabled = inputs.enable_thinking.has_value() && !*inputs.enable_thinking;
    const bool reasoning_closed_in_prefix =
        reasoning_disabled && !inputs.has_continuation() &&
        string_ends_with(data.generation_prompt, THINK_START + THINK_END);
    const std::string parser_prefix = reasoning_closed_in_prefix ? data.generation_prompt : GEN_PREFIX;
    const std::string parser_key    = reasoning_closed_in_prefix ? data.generation_prompt : "";

    common_chat_apply_cached_parser(tmpl, inputs, parser_key, data, [&](common_chat_params & data) {
        auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
            auto generation_prompt = p.literal(parser_prefix);
            if (reasoning_closed_in_prefix && extract_reasoning) {
                generation_prompt = generation_prompt + p.stray_reasoning_close(THINK_END);
            }
            auto end_turn          = p.optional(p.literal(TURN_END) | p.literal(EOS)) + p.end();

            auto wrap_with_reasoning = [&](const common_peg_parser & body, bool allow_unclosed) {
                if (reasoning_closed_in_prefix) {
                    return generation_prompt + body + end_turn;
                }
                auto reasoning_text = extract_reasoning
                    ? p.reasoning(p.until(THINK_END))
                    : p.content(p.until(THINK_END));
                auto thinking = extract_reasoning
                    ? p.rule("thinking", p.literal(THINK_START) + reasoning_text + p.literal(THINK_END))
                    : p.rule("thinking", p.content(p.literal(THINK_START) + p.until(THINK_END) + p.literal(THINK_END)));
                if (allow_unclosed) {
                    auto unclosed = extract_reasoning
                        ? p.literal(THINK_START) + reasoning_text + p.end()
                        : p.content(p.literal(THINK_START) + p.until(THINK_END)) + p.end();
                    return generation_prompt + ((thinking + body + end_turn) | unclosed);
                }
                return generation_prompt + thinking + body + end_turn;
            };

            auto response_json = p.eps();
            if (has_response_format) {
                response_json = p.rule("response-format",
                    p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)) +
                    p.space());
            }

            if (has_response_format && !has_tool_calls) {
                return wrap_with_reasoning(p.space() + response_json, /* allow_unclosed = */ false);
            }

            if (has_tool_calls) {
                auto tool_choice = p.choice();
                foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                    const auto &      function = tool.at("function");
                    const std::string name     = function.at("name");
                    const auto        params   = common_chat_tool_parameters(function);

                    auto tool_parser = p.tool(
                        p.tool_open(
                            p.literal(TOOL_START) + p.space() +
                            p.literal("{") + p.space() +
                            p.literal("\"name\"") + p.space() + p.literal(":") + p.space() +
                            p.atomic(p.literal("\"") + p.tool_name(p.literal(name)) + p.literal("\"")) +
                            p.space() + p.literal(",") + p.space() +
                            p.literal("\"arguments\"") + p.space() + p.literal(":") + p.space()) +
                        p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", params)) +
                        p.tool_close(p.space() + p.literal("}") + p.space() + p.literal(TOOL_END)));

                    tool_choice |= p.rule("tool-" + std::to_string(tool_index), tool_parser);
                });

                const int max_calls = inputs.parallel_tool_calls ? -1 : 1;
                if (has_response_format && !require_tools) {
                    auto required_calls = p.trigger_rule("tool-call",
                        p.repeat(tool_choice + p.space(), 1, max_calls));
                    return wrap_with_reasoning(p.space() + (required_calls | response_json), /* allow_unclosed = */ false);
                }

                const int min_calls = require_tools ? 1 : 0;
                auto tool_calls     = p.trigger_rule("tool-call",
                    p.repeat(tool_choice + p.space(), min_calls, max_calls));
                auto content        = p.rule("content-text",
                    p.content(p.until_one_of({ TOOL_START, TURN_END, EOS })));
                auto body           = p.text_before_calls(content, inputs.tool_choice) + tool_calls;

                return wrap_with_reasoning(body, /* allow_unclosed = */ min_calls == 0);
            }

            auto content = p.content(p.until_one_of({ TURN_END, EOS }));
            return wrap_with_reasoning(content, /* allow_unclosed = */ true);
        });

        data.parser = parser.save();

        if (include_grammar) {
            data.grammar_lazy = false;
            data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
                parser.build_grammar(builder, data.grammar_lazy);
            });
            data.grammar_triggers = {
                { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, TOOL_START },
            };
        }
    });

    return data;
}
