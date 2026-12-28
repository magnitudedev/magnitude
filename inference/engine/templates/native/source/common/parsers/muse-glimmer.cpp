#include "parsers.h"

#include <algorithm>

// An assistant turn is rendered as one or more messages, each
// "<|start|>assistant to=<recipient><|message|>{content}{END}" where END is
// <|eom|> (more messages follow) or <|eot|> (end of turn):
//   - chain-of-thought: to=self, terminated by <|eom|>
//   - user commentary:  to=commentary, terminated by <|eom|> (Muse Glimmer 1.5)
//   - tool call:        to=<tool_name>, terminated by <|eom|> or <|eot|>
//   - final answer:     to=user, terminated by <|eot|>
// The generation prompt is just "<|start|>assistant"; the model emits its own
// " to=...<|message|>".
common_chat_params common_chat_params_init_muse_glimmer(const common_chat_template &          tmpl,
                                                               const autoparser::generation_params & inputs) {
    common_chat_params data;

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = has_json_schema(inputs);
    auto has_tool_calls      = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto require_tools       = has_tool_calls && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    // Constrained grammar whenever tools or JSON output are active.
    auto include_grammar     = has_response_format || has_tool_calls;

    // The template has no reasoning switch. Its two controls are the reasoning
    // strength/effort written into the system message and the recipient the
    // model itself chooses after "<|start|>assistant" (to=self reasons,
    // to=user answers). Disabled reasoning lowers the effort unless the request
    // names one (Muse Glimmer 1.0 accepts reasoning_strength="none"; 1.5 rejects
    // values outside {low, medium, high, xhigh}, so use "low"), and opens the
    // answer to the user. With callable tools the recipient stays the model's
    // choice, because a tool call is addressed the same way.
    auto reasoning_disabled = inputs.enable_thinking.has_value() && !*inputs.enable_thinking;
    auto names_strength     = inputs.extra_context.is_object() &&
                              (inputs.extra_context.contains("reasoning_effort") ||
                               inputs.extra_context.contains("reasoning_strength"));
    auto uses_effort        = std::find(tmpl.reasoning_identifiers.begin(),
                                        tmpl.reasoning_identifiers.end(),
                                        "reasoning_effort") != tmpl.reasoning_identifiers.end();
    std::optional<json> additional_context;
    if (reasoning_disabled && !names_strength) {
        additional_context = uses_effort
            ? json{ { "reasoning_effort", "low" } }
            : json{ { "reasoning_strength", "none" } };
    }

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs, std::nullopt, std::nullopt, additional_context);
    data.generation_prompt = "<|start|>assistant";
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;

    data.preserved_tokens = {
        "<|start|>", "<|message|>", "<|eom|>", "<|eot|>",
        // ATEM tool-call markup emitted on " to=<tool>" turns.
        "<atem:function_calls>", "<atem:invoke", "<atem:parameter", "</atem:parameter>",
        "</atem:invoke>", "</atem:function_calls>",
    };

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|start|>assistant" },
        { COMMON_CHAT_ROLE_USER,      "<|start|>user"      },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|start|>system"    },
        { COMMON_CHAT_ROLE_TOOL,      "<|start|>tool"      },
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = "<|start|>assistant to=self<|message|>" + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += "<|eom|><|start|>assistant to=user<|message|>" + msg.render_content();
        }

        data.prompt += data.generation_prompt;
    } else if (reasoning_disabled && !has_tool_calls) {
        const std::string recipient = " to=user<|message|>";
        data.generation_prompt += recipient;
        data.prompt            += recipient;
    }

    auto extract_reasoning = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    common_chat_apply_cached_parser(tmpl, inputs, "", data, [&](common_chat_params & data) {
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto start = p.rule("start", p.literal("<|start|>assistant"));

        if (!extract_reasoning && !include_grammar) {
            return start + p.content(p.rest());
        }

        auto analysis_text = extract_reasoning ? p.reasoning(p.until("<|eom|>")) : p.content(p.until("<|eom|>"));
        p.rule("analysis", p.literal(" to=self<|message|>") + analysis_text + p.literal("<|eom|>"));
        auto analysis = p.ref("analysis");

        p.rule("commentary", p.literal(" to=commentary<|message|>") + p.content(p.until("<|eom|>")) + p.literal("<|eom|>"));
        auto commentary = p.ref("commentary");

        auto recipient  = p.optional(p.literal(" to=user"));
        auto final_msg  = p.rule("final", recipient + p.literal("<|message|>") +
                                              p.content(p.until_one_of({ "<|eot|>", "<|eom|>" })));

        auto response_format = p.eps();
        if (has_response_format) {
            response_format = p.rule("response-format",
                recipient + p.literal("<|message|>") +
                p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
        }

        if (has_response_format && !has_tool_calls) {
            return p.zero_or_more(start + analysis) + start + response_format + p.end();
        }

        if (has_tool_calls) {
            auto string_value = p.ac(
                p.tool_arg_string_value(p.until("</atem:parameter>")) + p.tool_arg_close(p.literal("</atem:parameter>")),
                "</atem:parameter>");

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
                                p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index) + "-schema", doc, *prop.schema))
                            + p.tool_arg_close(p.literal("</atem:parameter>"));
                    }

                    arg_rules.push_back(p.tool_arg(
                        p.tool_arg_open(p.literal("<atem:parameter name=\"") + p.tool_arg_name(p.literal(prop.name)) + p.literal("\">")) +
                        value_parser));
                });

                auto args = p.eps();
                if (!arg_rules.empty()) {
                    args = p.zero_or_more(p.choice(arg_rules) + p.space());
                }

                // The template addresses each tool call to `to=<name>` (distinct from
                // `to=self` analysis and `to=user` answers). Keep permissive `until`
                // in PEG parsing while spelling the exact recipient in GBNF so tool
                // calls never overlap `to=self` or `to=user` in the grammar.
                // Each argument owns the whitespace after it, so none precedes the
                // close: adjacent optional spaces would read the same text many ways.
                auto recipient_open = p.gbnf(
                    p.literal(" to=") + p.until("<|message|>"),
                    json(" to=" + name).dump());
                auto tool_parser = p.tool(
                    p.tool_open(recipient_open +
                                p.literal("<|message|><atem:function_calls>") + p.space() +
                                p.literal("<atem:invoke name=\"") + p.tool_name(p.literal(name)) + p.literal("\">") + p.space()) +
                    p.tool_args(args) +
                    p.tool_close(p.literal("</atem:invoke>") + p.space() + p.literal("</atem:function_calls>")));

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), tool_parser);
            });

            auto tool_calls = inputs.parallel_tool_calls
                ? p.trigger_rule("tool-call", tool_choice + p.zero_or_more(p.literal("<|eom|>") + start + tool_choice))
                : p.trigger_rule("tool-call", tool_choice);


            if (require_tools) {
                return p.zero_or_more(start + analysis) + start + tool_calls;
            }
            if (has_response_format) {
                return p.zero_or_more(start + analysis) + start + (tool_calls | response_format) + p.end();
            }
            auto trailing_calls = p.optional(p.literal("<|eom|>") + start + tool_calls);
            // An analysis or commentary that never closes ends with the output;
            // as the last alternatives, nothing follows them in the grammar.
            auto unclosed_analysis   = p.literal(" to=self<|message|>") + analysis_text + p.end();
            auto unclosed_commentary = p.literal(" to=commentary<|message|>") + p.content(p.until("<|eom|>")) + p.end();
            return p.zero_or_more(start + (analysis | commentary)) + start +
                   (tool_calls | (final_msg + trailing_calls) | unclosed_analysis | unclosed_commentary);
        }

        return p.zero_or_more(start + (analysis | commentary)) + start + final_msg;
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = false;  // Enforce the whole completion, including trigger bytes.
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
        });
        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN,
              "<\\|start\\|>assistant( to=(?!self<\\|message\\|>)(?!user<\\|message\\|>)(?!commentary<\\|message\\|>)[^<]*?<\\|message\\|>)" },
        };
    }
    });

    return data;
}
