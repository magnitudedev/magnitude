#include "parsers.h"

common_chat_params common_chat_params_init_gigachat_v3(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) {

    common_chat_params data;

    auto rendered          = common_chat_template_render_prompt(tmpl, inputs);
    data.prompt            = std::move(rendered.prompt);
    data.generation_prompt = std::move(rendered.generation_prompt);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = false;
    data.preserved_tokens  = {
        "<|message_sep|>\n\n",
        "<|role_sep|>\n",
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;
        data.generation_prompt = "assistant<|role_sep|>\n" + msg.render_content();
        data.prompt += data.generation_prompt;
    }

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = has_json_schema(inputs);
    auto has_tool_calls      = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto require_tools       = has_tool_calls && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    auto include_grammar     = has_response_format || has_tool_calls;
    const auto *tool_call_start_prefix = "<|message_sep|>\n\nfunction call<|role_sep|>\n";

    common_chat_apply_cached_parser(tmpl, inputs, "", data, [&](common_chat_params & data) {
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto response_format = p.eps();
        if (has_response_format) {
            response_format = p.rule("response-format",
                p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
        }

        auto ret = p.eps();
        if (has_tool_calls) {
            // Build a choice of all available tools
            auto tool_choice = p.choice();
            for (size_t i = 0; i < inputs.tools.size(); i++) {
                const auto & tool = inputs.tools[i];
                const auto & function = tool.at("function");
                std::string name = function.at("name");
                const auto  schema = common_chat_tool_parameters(function);

                auto tool_name = p.json_member("name", "\"" + p.tool_name(p.literal(name)) + "\"");
                auto tool_args = p.json_member("arguments", p.tool_args(p.schema(p.json(), "tool-" + std::to_string(i) + "-schema", schema)));

                auto tool_open = p.tool_open(p.literal("{") << tool_name);

                tool_choice |= p.rule("tool-" + std::to_string(i), tool_open << "," << tool_args << "}");
            }

            // Define the tool call structure
            auto max_calls = 1; // parallel toolcalls are not supported
            auto tool_call = p.rule("tool-call", p.literal(tool_call_start_prefix) + tool_choice);
            if (require_tools) {
                auto tool_calls = p.trigger_rule("tool-call-root", p.repeat(tool_call, /* min = */ 1, /* max = */ max_calls));
                ret = p.space() + tool_calls + p.end();
            } else if (has_response_format) {
                auto tool_calls = p.trigger_rule("tool-call-root", p.repeat(tool_call, /* min = */ 1, /* max = */ max_calls));
                ret = p.space() + (tool_calls | response_format) + p.end();
            } else {
                auto tool_calls = p.trigger_rule("tool-call-root", p.repeat(tool_call, /* min = */ 0, /* max = */ max_calls));
                ret = p.text_before_calls(p.content(p.until("<|message_sep|>\n\n")), inputs.tool_choice) + tool_calls;
            }
        } else if (has_response_format) {
            ret = p.space() + response_format + p.end();
        } else {
            // Content only parser
            include_grammar = false;
            ret = p.content(p.rest());
        }

        return p.literal("assistant<|role_sep|>\n") + ret;
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = false;  // Enforce the whole completion, including trigger bytes.

        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
        });

        data.grammar_triggers = {
            {COMMON_GRAMMAR_TRIGGER_TYPE_WORD, tool_call_start_prefix}
        };
    }
    });
    return data;
}
