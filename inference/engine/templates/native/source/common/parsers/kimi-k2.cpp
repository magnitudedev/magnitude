#include "parsers.h"

// Kimi K2 Thinking - uses unique tool call ID format: functions.<name>:<index>
// The ID contains both the function name and an incrementing counter
common_chat_params common_chat_params_init_kimi_k2(const common_chat_template &    tmpl,
                                                          const autoparser::generation_params & inputs) {
    common_chat_params data;

    auto rendered          = common_chat_template_render_prompt(tmpl, inputs);
    data.prompt            = std::move(rendered.prompt);
    data.generation_prompt = std::move(rendered.generation_prompt);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;
    data.preserved_tokens  = {
        "<|tool_calls_section_begin|>",
        "<|tool_calls_section_end|>",
        "<|tool_call_begin|>",
        "<|tool_call_argument_begin|>",
        "<|tool_call_end|>",
        "<think>",
        "</think>",
    };

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = has_json_schema(inputs);
    auto has_tool_calls      = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    auto require_tools       = has_tool_calls && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || has_tool_calls;

    const std::string SECTION_BEGIN = "<|tool_calls_section_begin|>";
    const std::string SECTION_END   = "<|tool_calls_section_end|>";
    const std::string CALL_BEGIN    = "<|tool_call_begin|>";
    const std::string ARGS_BEGIN    = "<|tool_call_argument_begin|>";
    const std::string CALL_END      = "<|tool_call_end|>";

    const std::string THINK_START = "<think>";
    const std::string THINK_END   = "</think>";
    const std::string GEN_PROMPT  = "<|im_assistant|>assistant<|im_middle|>";

    data.thinking_start_tag = THINK_START;
    data.thinking_end_tags  = {THINK_END};

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = GEN_PROMPT + THINK_START + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += THINK_END + msg.render_content();
        }

        data.prompt += data.generation_prompt;
    }

    const bool reasoning_disabled = inputs.enable_thinking.has_value() && !*inputs.enable_thinking;
    const auto think_pos = data.generation_prompt.rfind(THINK_START);
    const bool reasoning_closed_in_prefix =
        reasoning_disabled && !inputs.has_continuation() &&
        think_pos != std::string::npos &&
        data.generation_prompt.find(THINK_END, think_pos + THINK_START.size()) != std::string::npos;
    const bool parse_reasoning = extract_reasoning && !reasoning_closed_in_prefix;
    const std::string parser_prefix = reasoning_closed_in_prefix ? data.generation_prompt : GEN_PROMPT;
    const std::string parser_key    = reasoning_closed_in_prefix ? data.generation_prompt : "";

    common_chat_apply_cached_parser(tmpl, inputs, parser_key, data, [&](common_chat_params & data) {
    auto parser = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        // Kimi K2 Thinking format:
        // - Reasoning: <think>{reasoning}</think>
        // - Content: text after reasoning
        // - Tool calls section:
        //   <|tool_calls_section_begin|>
        //   <|tool_call_begin|>functions.<name>:<index><|tool_call_argument_begin|>{json_args}<|tool_call_end|>
        //   ...
        //   <|tool_calls_section_end|>
        // The ID format is: functions.<function_name>:<counter> where counter is 0, 1, 2, ...

        // Tool call markers
        auto end = p.end();

        // Note: this model is CRAZY. It can diverge from its supposed tool calling pattern in so many ways it's not funny.
        // For example, it can call tools at the end of reasoning without closing reasoning...
        auto reasoning = parse_reasoning ? p.optional(THINK_START + p.reasoning(
            p.until_one_of({ THINK_END, "<|tool_calls_section_begin|>", "<|tool_call_begin|>" })) +
            p.optional(p.literal(THINK_END))) : p.eps();
        auto generation_prompt = p.literal(parser_prefix);
        if (reasoning_closed_in_prefix && extract_reasoning) {
            generation_prompt = generation_prompt + p.stray_reasoning_close(THINK_END);
        }


        auto response_format = p.eps();
        if (has_response_format) {
            response_format = p.rule("response-format",
                p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
        }

        // Content / response-format only parser (no callable tools)
        if (!has_tool_calls) {
            if (has_response_format) {
                auto closed_reasoning = parse_reasoning
                    ? p.optional(p.rule("reasoning-block", THINK_START + p.reasoning(p.until(THINK_END)) + THINK_END))
                    : p.eps();
                return generation_prompt + closed_reasoning + p.space() + response_format + end;
            }
            return generation_prompt + reasoning + p.content(p.rest()) + end;
        }

        // Build tool call parsers for each available function
        // The ID format is: functions.<name>:<index>
        // We need to match: functions.<name>:<digits>
        auto tool_choice = p.choice();
        foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
            const auto & function = tool.at("function");
            std::string  name     = function.at("name");
            const auto   schema   = common_chat_tool_parameters(function);

            // Match: functions.<name>:<digits>
            // Capture the full call id (functions.<name>:<digits>) using tool_id tag
            auto tool_id = p.tool_id(p.literal("functions.") + p.tool_name(p.literal(name)) + p.literal(":") + p.chars("[0-9]", 1, -1));
            auto tool_parser = p.tool(
                p.tool_open(tool_id + p.literal(ARGS_BEGIN)) +
                p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", schema)) +
                p.tool_close(p.optional((p.literal(CALL_END))))
            );

            tool_choice |= p.rule("tool-" + std::to_string(tool_index), tool_parser);
        });

        // Tool calls section: <|tool_calls_section_begin|> tool_calls <|tool_calls_section_end|>
        auto max_calls  = inputs.parallel_tool_calls ? -1 : 1;
        auto section_end = p.optional(p.literal(SECTION_END));
        if (has_response_format && !require_tools) {
            auto required_calls = p.trigger_rule("tool-call", p.choice({
                p.literal(SECTION_BEGIN) + p.repeat(CALL_BEGIN + tool_choice, 1, max_calls) + section_end,
                p.repeat(CALL_BEGIN + tool_choice, 1, max_calls) + section_end,
            }));
            auto body = p.space() + (required_calls | response_format);
            if (!parse_reasoning) {
                return generation_prompt + body + end;
            }
            auto after_thought = (THINK_END + body) | required_calls;
            auto thought = THINK_START + p.reasoning(p.until_one_of({ THINK_END, SECTION_BEGIN, CALL_BEGIN })) + after_thought;
            return generation_prompt + (thought | body) + end;
        }

        auto min_calls  = require_tools ? 1 : 0;
        // Use trigger_rule so grammar generator knows where to start generating rules
        auto tool_calls = p.rule("tool-calls",
            p.optional(p.literal(SECTION_BEGIN)) +
            p.trigger_rule("tool-call", p.repeat(CALL_BEGIN + tool_choice, min_calls, max_calls) + section_end)
        );

        auto content_before_tools =
            p.text_before_calls(p.content(p.until_one_of({ SECTION_BEGIN, CALL_BEGIN })), inputs.tool_choice);
        if (!parse_reasoning) {
            return generation_prompt + content_before_tools + tool_calls + end;
        }

        // Reasoning closes with </think>, or runs into calls that begin with
        // their opener, or, when no call is required, ends the output. An
        // optional </think> would let reasoning end anywhere in the grammar
        // and content begin within a call opener; the end of output is the
        // last alternative, so nothing follows it in the grammar either.
        auto opened_calls = p.rule("opened-tool-calls", p.choice({
            p.literal(SECTION_BEGIN) + p.repeat(CALL_BEGIN + tool_choice, min_calls, max_calls) + section_end,
            p.repeat(CALL_BEGIN + tool_choice, std::max(min_calls, 1), max_calls) + section_end,
        }));
        auto after_thought = (THINK_END + content_before_tools + tool_calls) | opened_calls;
        if (min_calls == 0) {
            after_thought |= end;
        }
        auto thought = THINK_START + p.reasoning(p.until_one_of({ THINK_END, SECTION_BEGIN, CALL_BEGIN })) + after_thought;
        return generation_prompt + (thought | (content_before_tools + tool_calls)) + end;
    });

    data.parser = parser.save();

    if (include_grammar) {
        data.grammar_lazy = false;  // Enforce the whole completion, including trigger bytes.
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
        });

        data.grammar_triggers = {
            { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "<|tool_call_begin|>" }
        };
    }
    });

    return data;
}
