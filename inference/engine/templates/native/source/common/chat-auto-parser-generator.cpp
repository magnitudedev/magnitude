#include "chat-auto-parser-helpers.h"
#include "chat-auto-parser.h"
#include "chat-peg-parser.h"
#include "chat.h"
#include "templates-support.h"
#include "json-schema-to-grammar.h"
#include "templates-log.h"
#include "parsers/parsers.h"
#include "peg-parser.h"

#include <stdexcept>
#include <string>

using json = common_json;

namespace autoparser {

parser_build_context::parser_build_context(common_chat_peg_builder & p, const generation_params & inputs) :
    p(p),
    inputs(inputs),
    reasoning_parser(p.eps()) {}

// A tool turn: reasoning, then the text and calls that follow it.
// - When reasoning is already open (the generation prompt left the opener
//   unclosed, or the format is delimiter-only with no opening tag), closed
//   reasoning is mandatory before content and tool calls.
// - When the model chooses whether to open reasoning, unwrapped content on the
//   no-reasoning path must not begin with the reasoning opener, or it collides
//   with reasoning in GBNF (which has no ordered choice).
// - Without a required call the output may also end in reasoning that never
//   closes; that reading is tried first in PEG.
static common_peg_parser tool_turn(const parser_build_context & ctx,
                                   const common_peg_parser &    content_parser,
                                   const std::string &          trigger_marker,
                                   bool                         plain_content,
                                   const common_peg_parser &    tool_calls) {
    auto &     p             = ctx.p;
    const bool require_tools = ctx.inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;

    if (ctx.response_format.has_value()) {
        // AUTO tools + response_format: reasoning (closed if opened, optional otherwise)
        // followed by either >= 1 tool calls or the JSON response format, with no
        // free-text preamble and no unclosed reasoning.
        auto reasoning_part = (ctx.reasoning_opened && ctx.closed_reasoning_parser)
            ? *ctx.closed_reasoning_parser
            : ctx.reasoning_parser;
        return reasoning_part + p.space() + (tool_calls | *ctx.response_format) + p.end();
    }

    if (!ctx.closed_reasoning_parser) {
        auto content = p.text_before_calls(content_parser, ctx.inputs.tool_choice);
        return content + tool_calls + p.end();
    }

    if (ctx.reasoning_opened) {
        auto content = p.text_before_calls(content_parser, ctx.inputs.tool_choice);
        auto turn    = *ctx.closed_reasoning_parser + content + tool_calls + p.end();
        if (ctx.unclosed_reasoning_parser && !require_tools) {
            return *ctx.unclosed_reasoning_parser | turn;
        }
        return turn;
    }

    if (require_tools) {
        return ctx.reasoning_parser + p.space() + tool_calls + p.end();
    }

    auto content_rule = p.rule("content-text", content_parser);
    auto preamble     = ctx.reasoning_parser + content_rule;
    const std::string reasoning_start = ctx.reasoning ? trim_whitespace(ctx.reasoning->start) : std::string();
    if (plain_content && !reasoning_start.empty() && !trigger_marker.empty()) {
        static const std::string UNTHOUGHT_TEXT = "unthought-content";
        preamble = p.gbnf(preamble, "(reasoning-block content-text | " + UNTHOUGHT_TEXT + ")");
        if (ctx.unopened_rules) {
            ctx.unopened_rules->push_back({ UNTHOUGHT_TEXT, reasoning_start, trigger_marker });
        }
    }
    auto turn = preamble + tool_calls + p.end();
    if (ctx.unclosed_reasoning_parser) {
        return *ctx.unclosed_reasoning_parser | turn;
    }
    return turn;
}

common_chat_params peg_generator::generate_parser(const common_chat_template &    tmpl,
                                                  const struct generation_params & inputs) {
    // Run differential analysis to extract template structure
    struct autoparser autoparser;
    autoparser.analyze_template(tmpl);
    return generate_parser(tmpl, inputs, autoparser);
}

common_chat_params peg_generator::generate_parser(const common_chat_template &    tmpl,
                                                  const struct generation_params & inputs,
                                                  const autoparser &              autoparser) {
    // Create the result structure
    common_chat_params data;
    auto rendered          = common_chat_template_render_prompt(tmpl, inputs);
    data.prompt            = std::move(rendered.prompt);
    data.generation_prompt = std::move(rendered.generation_prompt);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.preserved_tokens  = autoparser.preserved_tokens;
    data.additional_stops.insert(data.additional_stops.end(),
        autoparser.additional_stops.begin(), autoparser.additional_stops.end());

    // If the caller explicitly disabled thinking, yet the template's generation
    // prompt still leaves a tag-based reasoning block open (e.g. ends with
    // "<think>" without a closing "</think>"), close the empty reasoning block
    // so the model begins directly at the answer.
    const bool reasoning_disabled = inputs.enable_thinking.has_value() && !*inputs.enable_thinking;
    if (reasoning_disabled && !inputs.has_continuation() &&
        autoparser.reasoning.mode != reasoning_mode::NONE &&
        !autoparser.reasoning.start.empty() && !autoparser.reasoning.end.empty()) {
        const std::string start = trim_whitespace(autoparser.reasoning.start);
        const std::string end   = trim_whitespace(autoparser.reasoning.end);
        if (!start.empty() && !end.empty()) {
            const auto pos = data.generation_prompt.rfind(start);
            if (pos != std::string::npos &&
                data.generation_prompt.find(end, pos + start.size()) == std::string::npos &&
                trim_whitespace(data.generation_prompt.substr(pos + start.size())).empty()) {
                data.generation_prompt += end;
                data.prompt            += end;
            }
        }
    }

    std::string parser_generation_prompt = data.generation_prompt;

    if (inputs.continue_final_message != COMMON_CHAT_CONTINUATION_NONE && !inputs.continue_msg.empty()) {
        // Build up generation prompt manually
        const auto & msg = inputs.continue_msg;

        if (!autoparser.reasoning.start.empty()) {
            data.generation_prompt = data.generation_prompt.substr(0, data.generation_prompt.find(autoparser.reasoning.start));
            data.generation_prompt += autoparser.reasoning.start + msg.reasoning_content;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += autoparser.reasoning.end;
            }
        }

        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += msg.render_content();
        }

        data.prompt += data.generation_prompt;
    }

    common_chat_apply_cached_parser(tmpl, inputs, parser_generation_prompt, data, [&](common_chat_params & data) {
    std::vector<unopened_text_rule> unopened_rules;
    auto parser = autoparser.build_parser(inputs, parser_generation_prompt, &unopened_rules);
    data.parser = parser.save();

    // Build grammar when tools or response_format are active.
    // A required tool choice on a template without tool support must not fall back
    // to a response_format-only grammar.
    bool has_tool_calls =
        autoparser.tools.format.mode != tool_format::NONE &&
        autoparser.jinja_caps.supports_tool_calls &&
        inputs.tools.is_array() && !inputs.tools.empty() &&
        inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    std::string trigger_marker = !autoparser.tools.format.section_start.empty() ? autoparser.tools.format.section_start :
                                                                                  autoparser.tools.format.per_call_start;

    bool require_tools       = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    bool has_response_format = has_json_schema(inputs);
    bool include_grammar     = !(require_tools && !has_tool_calls) && (
        has_response_format ||
        (has_tool_calls && ((inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO && !trigger_marker.empty()) ||
                            require_tools)));

    if (include_grammar) {
        data.grammar_lazy = false;  // Enforce the whole completion, including trigger bytes.
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            parser.build_grammar(builder, data.grammar_lazy);
            for (const auto & rule : unopened_rules) {
                unopened_text_grammar(builder, rule.name, rule.open, rule.close, false);
            }
        });

        // Set grammar triggers based on tool section markers (fall back to per-call markers)
        if (data.grammar_lazy) {
            data.grammar_triggers = {
                { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, trigger_marker }
            };
            if (autoparser.tools.format.openai_wrapper_trigger) {
                // model emits the OpenAI function wrapper, trigger on it
                data.grammar_triggers.push_back({ COMMON_GRAMMAR_TRIGGER_TYPE_WORD, "{\"type\": \"function\"," });
            }
        }
    }
    });

    return data;
}

common_peg_arena autoparser::build_parser(const generation_params &         inputs,
                                          const std::string &               generation_prompt,
                                          std::vector<unopened_text_rule> * unopened_rules) const {
    if (!analysis_complete) {
        throw std::invalid_argument("Cannot call build_parser on autoparser without performing analysis first, call analyze_template(...)");
    }
    return build_chat_peg_parser([&](common_chat_peg_builder & p) {
        parser_build_context ctx(p, inputs);
        bool                 extract_reasoning = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

        const std::string reasoning_start = trim_whitespace(reasoning.start);
        const std::string reasoning_end   = trim_whitespace(reasoning.end);
        const bool reasoning_disabled = inputs.enable_thinking.has_value() && !*inputs.enable_thinking;
        const bool reasoning_closed_in_prefix =
            reasoning_disabled && !inputs.has_continuation() &&
            reasoning.mode != reasoning_mode::NONE &&
            !reasoning_end.empty() &&
            [&]() {
                if (!reasoning_start.empty()) {
                    const auto pos = generation_prompt.rfind(reasoning_start);
                    if (pos != std::string::npos) {
                        return generation_prompt.find(reasoning_end, pos + reasoning_start.size()) != std::string::npos;
                    }
                }
                return generation_prompt.find(reasoning_end) != std::string::npos;
            }();

        ctx.extracting_reasoning = extract_reasoning && reasoning.mode != reasoning_mode::NONE && !reasoning_closed_in_prefix;
        ctx.reasoning_opened     = ctx.extracting_reasoning && !reasoning_end.empty() &&
            (reasoning_start.empty() ||
             [&]() {
                 const auto pos = generation_prompt.rfind(reasoning_start);
                 return pos != std::string::npos &&
                        generation_prompt.find(reasoning_end, pos + reasoning_start.size()) == std::string::npos;
             }());
        ctx.unopened_rules       = unopened_rules;
        ctx.content              = &content;
        ctx.reasoning            = &reasoning;

        // Tools render into the prompt either way; without a tool format the reply reads as content.
        bool has_tool_calls      = inputs.tools.is_array() && !inputs.tools.empty() &&
                                   tools.format.mode != tool_format::NONE &&
                                   jinja_caps.supports_tool_calls &&
                                   inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
        bool require_tools       = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;
        bool has_response_format = has_json_schema(inputs);
        bool pure_content        = reasoning.mode == reasoning_mode::NONE || reasoning_closed_in_prefix;
        bool is_tool_turn        = false;

        ctx.trim_reasoning_end = has_response_format || (has_tool_calls && require_tools);

        // Build reasoning parser
        ctx.reasoning_parser = reasoning.build_parser(ctx);

        auto parser = p.eps();

        if (has_tool_calls) {
            if (has_response_format && !require_tools) {
                auto rf_value = p.rule("response-format",
                    p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
                auto fenced_rf = p.literal("```json") + p.space() + rf_value + p.space() + p.literal("```") + p.space();
                auto plain_rf  = rf_value + p.space();
                const std::string trigger_marker = !tools.format.section_start.empty()
                    ? tools.format.section_start
                    : tools.format.per_call_start;
                if (tools.format.mode == tool_format::JSON_NATIVE && trigger_marker.empty()) {
                    // Bare-JSON tool calls open with '{' or '[' just like plain JSON output;
                    // fence the response_format branch so the two branches have disjoint
                    // prefixes in GBNF and never retract published output while streaming.
                    ctx.response_format = fenced_rf;
                } else if (trigger_marker.rfind("```", 0) == 0) {
                    ctx.response_format = plain_rf;
                } else {
                    ctx.response_format = fenced_rf | plain_rf;
                }
            }
            parser = tools.build_parser(ctx);
            pure_content = false;
            is_tool_turn = true;
        } else if (has_response_format && !require_tools) {
            auto response_format = p.rule("response-format", p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));
            auto reasoning_part  = ctx.reasoning_opened && ctx.closed_reasoning_parser
                ? *ctx.closed_reasoning_parser : ctx.reasoning_parser;
            parser = reasoning_part + p.space() + p.choice({
                p.literal("```json") + p.space() + response_format + p.space() + p.literal("```") + p.space(),
                response_format + p.space()
            }) + p.end();
            pure_content = false;
            is_tool_turn = true;
        } else {
            parser = content.build_parser(ctx);
        }
        const std::string prefix_delimiter = reasoning_closed_in_prefix ? std::string() : reasoning_start;
        auto prefix = p.prefix(generation_prompt, prefix_delimiter);
        if (reasoning_disabled && !inputs.has_continuation() && extract_reasoning &&
            !ctx.reasoning_opened && reasoning.mode != reasoning_mode::NONE && !reasoning_end.empty()) {
            prefix = prefix + p.stray_reasoning_close(reasoning_end);
        }
        // Tool turns join directly with `+`: inserting `space` before a choice between
        // reasoning and `unthought-content` would let whitespace-prefixed openers read two ways.
        return (pure_content || is_tool_turn)
            ? prefix + parser
            : prefix << parser;
    });
}

common_peg_parser analyze_reasoning::build_parser(parser_build_context & ctx) const {
    auto & p = ctx.p;

    if (!ctx.extracting_reasoning) {
        return p.eps();
    }

    if (mode == reasoning_mode::TAG_BASED || mode == reasoning_mode::TOOLS_ONLY) {
        if (!end.empty()) {
            const std::string trimmed_end = trim_whitespace(end);
            auto text      = p.reasoning(p.until(trimmed_end));
            auto close_tag = ctx.trim_reasoning_end ? p.literal(trimmed_end) : p.optspace(end);
            const std::string trimmed_start = trim_whitespace(start);
            if (!trimmed_start.empty()) {
                // Keep any optional trailing whitespace from `start`, never leading
                // whitespace: leading whitespace before the opener would let
                // `unthought-content` and reasoning match the same text.
                std::string start_no_leading = start;
                while (!start_no_leading.empty() &&
                       std::isspace(static_cast<unsigned char>(start_no_leading.front()))) {
                    start_no_leading.erase(start_no_leading.begin());
                }
                auto open   = p.optspace(start_no_leading);
                auto closed = p.rule("reasoning-block", open + text + close_tag);
                ctx.closed_reasoning_parser   = closed;
                ctx.unclosed_reasoning_parser = open + text + p.end();
                return p.optional(closed);
            }
            // Delimiter-style (empty start)
            auto closed = p.rule("reasoning-block", text + close_tag);
            ctx.closed_reasoning_parser   = closed;
            ctx.unclosed_reasoning_parser = text + p.end();
            return p.optional(closed);
        }
    }

    return p.eps();
}

common_peg_parser analyze_content::build_parser(parser_build_context & ctx) const {
    auto & p = ctx.p;

    if (is_always_wrapped()) {
        if (ctx.extracting_reasoning) {
            return ctx.reasoning_parser + start + p.content(p.until(end)) + end + p.end();
        }
        return p.content(p.until(start)) + start + p.content(p.until(end)) + end + p.end();
    }
    return ctx.reasoning_parser + p.content(p.rest()) + p.end();
}

common_peg_parser analyze_content::build_optional_wrapped(parser_build_context & ctx) const {
    auto & p = ctx.p;

    if (is_always_wrapped()) {
        return p.optional(start + p.content(p.until(end)) + end);
    }
    return p.eps();
}

common_peg_parser analyze_tools::build_parser(parser_build_context & ctx) const {
    switch (format.mode) {
        case tool_format::JSON_NATIVE:
            return build_tool_parser_json_native(ctx);
        case tool_format::TAG_WITH_JSON:
            return build_tool_parser_tag_json(ctx);
        case tool_format::TAG_WITH_TAGGED:
            return build_tool_parser_tag_tagged(ctx);
        default:
            LOG_ERR("[ERROR] Template seems to support tool calls, but failed to determine tool format. Tool calling will not work properly. "
                "Check for a fixed template for your model in the models/templates directory of your llama.cpp installation or "
                "report an issue at https://github.com/ggml-org/llama.cpp/issues\n");
            return ctx.p.eps();
    }
}

common_peg_parser analyze_tools::build_tool_parser_json_native(parser_build_context & ctx) const {
    auto &       p           = ctx.p;
    const auto & inputs      = ctx.inputs;

    // Build effective field names with dot notation if function_field is set
    std::string name_field = format.name_field;
    std::string args_field = format.args_field;

    if (!format.function_field.empty() && format.function_field != "function" &&
        name_field.find('.') == std::string::npos) {
        name_field = format.function_field + "." + name_field;
        args_field = format.function_field + "." + args_field;
    }

    const bool require_call = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED || ctx.response_format.has_value();
    auto tools_parser = p.eps();
    if (format.section_start.empty() && !format.per_call_start.empty()) {
        auto single_tool_parser = p.standard_json_tools(
            format.per_call_start, format.per_call_end, inputs.tools, inputs.parallel_tool_calls,
            true, name_field, args_field, format.tools_array_wrapped,
            format.fun_name_is_key, format.id_field, format.gen_id_field, format.parameter_order, format.openai_wrapper_trigger);
        // Repetition must contain a non-nullable call. An optional child inside
        // one_or_more fails at EOF and accidentally requires tools for auto.
        auto calls = inputs.parallel_tool_calls ? p.one_or_more(single_tool_parser + p.space())
                                                : single_tool_parser + p.space();
        tools_parser = p.trigger_rule("tool-calls", require_call ? calls : p.optional(calls));
    } else {
        tools_parser = p.standard_json_tools(
            format.section_start, format.section_end, inputs.tools, inputs.parallel_tool_calls,
            require_call, name_field, args_field, format.tools_array_wrapped,
            format.fun_name_is_key, format.id_field, format.gen_id_field, format.parameter_order, format.openai_wrapper_trigger);
    }

    std::string tool_start = "{";
    if (!format.section_start.empty()) {
        tool_start = format.section_start;
    } else if (!format.per_call_start.empty()) {
        tool_start = format.per_call_start;
    }

    // Handle content wrappers if present
    const bool wrapped_content = ctx.content && ctx.content->is_always_wrapped();
    auto       content         = wrapped_content ? ctx.content->build_optional_wrapped(ctx)
                                                 : p.content(p.until(tool_start));
    return tool_turn(ctx, content, tool_start, !wrapped_content, tools_parser);
}

common_peg_parser analyze_tools::build_func_parser(common_chat_peg_builder & p, const std::string & name,
                                                    const common_peg_parser & call_id_section, bool have_call_id,
                                                    const common_peg_parser & args,
                                                    std::optional<common_peg_parser> atomic_peek) const {
    // The function probe omits IDs. Its apparent suffix can therefore be the
    // delimiter already owned by the subsequently discovered call-ID section.
    const auto name_suffix = have_call_id && function.name_suffix == call_id.suffix
        ? std::string() : function.name_suffix;
    auto              open           = p.tool_open(function.name_prefix + p.tool_name(p.literal(name)) + name_suffix);
    bool              matched_atomic = false;
    common_peg_parser func_parser    = p.eps();

    if (!function.args_separator.empty()) {
        open = open + p.space() + p.literal(function.args_separator);
    }

    if (!name_suffix.empty()) {
        func_parser    = open + call_id_section + p.space() + args;
        matched_atomic = true;
    } else if (have_call_id) {
        func_parser    = p.atomic(open + call_id_section) + p.space() + args;
        matched_atomic = true;
    } else if (atomic_peek.has_value()) {
        func_parser    = p.atomic(open + call_id_section + p.space() + *atomic_peek) + args;
        matched_atomic = true;
    } else {
        func_parser = open + call_id_section + p.space() + args;
    }

    if (!function.close.empty()) {
        func_parser = func_parser + p.space() + p.tool_close(p.literal(function.close));
    } else if (!format.per_call_end.empty()) {
        // When there's no func_close but there is a per_call_end marker, use peek() to ensure
        // we only emit tool_close when we can actually see the closing marker. This prevents
        // premature closing during partial parsing when we've seen e.g. "</" which could be
        // either "</tool_call>" (end) or "<arg_key>" prefix that failed to match.
        // Laguna (v4): the model may emit whitespace between the last </arg_value> and
        // </tool_call> even though the template renders them tight. Tolerate optional
        // leading space in the close lookahead so the tool call still closes.
        auto close_peek = arguments.tolerate_intertag_whitespace
                              ? p.peek(p.space() + p.literal(format.per_call_end))
                              : p.peek(p.literal(format.per_call_end));
        func_parser = func_parser + p.tool_close(close_peek);
    } else {
        func_parser = func_parser + p.tool_close(p.space());  // force this to process tool closing callbacks in mapper
    }
    if (!matched_atomic) {
        func_parser = p.atomic(func_parser);
    }
    return func_parser;
}

common_peg_parser analyze_tools::build_tool_parser_tag_json(parser_build_context & ctx) const {
    auto &       p           = ctx.p;
    const auto & inputs      = ctx.inputs;

    common_peg_parser tool_choice = p.choice();

    foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
        const auto & func   = tool.at("function");
        std::string  name   = func.at("name");
        const auto   schema = common_chat_tool_parameters(func);

        // Build call_id parser based on position (if supported)
        bool have_call_id = false;
        common_peg_parser call_id_section = p.eps();
        if (call_id.pos == call_id_position::BETWEEN_FUNC_AND_ARGS && !call_id.prefix.empty() &&
            (!call_id.suffix.empty() || !arguments.start.empty())) {
            if (!call_id.suffix.empty()) {
                call_id_section = p.optional(call_id.prefix + p.tool_id(p.until(call_id.suffix))) + call_id.suffix;
            } else {
                call_id_section = p.optional(call_id.prefix + p.tool_id(p.until(arguments.start)));
            }
            have_call_id = true;
        }
        auto args_parser = p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", schema));
        if (!arguments.start.empty()) {
            args_parser = p.literal(arguments.start) + args_parser;
        }
        if (!arguments.end.empty()) {
            args_parser = args_parser + p.literal(arguments.end);
        }

        auto atomic_peek = !arguments.start.empty() ? std::optional(p.peek(p.literal(arguments.start))) : std::nullopt;
        auto func_parser = build_func_parser(p, name, call_id_section, have_call_id, args_parser, atomic_peek);
        tool_choice |= p.rule("tool-" + std::to_string(tool_index), func_parser);
    });

    common_peg_parser tool_calls = p.eps();

    if (!format.per_call_start.empty()) {
        auto wrapped_call = format.per_call_start + tool_choice + format.per_call_end;
        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call", wrapped_call + p.zero_or_more(p.space() + wrapped_call));
        } else {
            tool_calls = p.trigger_rule("tool-call", wrapped_call);
        }
        if (!format.section_start.empty()) {
            tool_calls = p.trigger_rule("tool-calls",
                                        p.literal(format.section_start) + p.space() + tool_calls + p.space() +
                                            (format.section_end.empty() ? p.end() : p.literal(format.section_end)));
        }
    } else {
        std::string separator = ", ";  // Default
        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call", format.section_start + tool_choice +
                                                         p.zero_or_more(separator + tool_choice) + format.section_end);
        } else {
            tool_calls = p.trigger_rule("tool-call", format.section_start + tool_choice + format.section_end);
        }
    }

    return build_tagged_turn(ctx, tool_calls);
}

common_peg_parser analyze_tools::build_tagged_turn(parser_build_context & ctx, common_peg_parser tool_calls) const {
    auto &       p      = ctx.p;
    const auto & inputs = ctx.inputs;

    if (inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_REQUIRED && !ctx.response_format.has_value()) {
        tool_calls = p.optional(tool_calls);
    }

    std::string trigger_marker       = !format.section_start.empty() ? format.section_start : format.per_call_start;
    auto        content_before_tools = trigger_marker.empty() ? p.eps() : p.content(p.until(trigger_marker));
    return tool_turn(ctx, content_before_tools, trigger_marker, !trigger_marker.empty(), tool_calls);
}

common_peg_parser analyze_tools::build_tool_parser_tag_tagged(parser_build_context & ctx) const {
    auto &       p           = ctx.p;
    const auto & inputs      = ctx.inputs;

    auto until_suffix = p.rule("until-suffix", p.until(arguments.value_suffix));

    common_peg_parser tool_choice = p.choice();

    foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
        const auto & func = tool.at("function");
        std::string  name = func.at("name");

        // Build parser for each argument, separating required and optional
        std::vector<common_peg_parser> required_parsers;
        std::vector<common_peg_parser> optional_parsers;
        foreach_parameter(func, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
            if (param.schema->may_be_string()) {
                templates_raw_string_argument(name, *param.schema);
            }
            auto arg =
                p.tool_arg(p.tool_arg_open(arguments.name_prefix + p.tool_arg_name(p.literal(param.name)) +
                                           arguments.name_suffix) +
                           arguments.value_prefix +
                           (param.schema->may_be_string() ?
                                p.ac(p.tool_arg_string_value(until_suffix) +
                                    p.tool_arg_close(p.literal(arguments.value_suffix)), arguments.value_suffix) :
                                (p.tool_arg_json_value(p.schema(
                                    p.json(), "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index) + "-schema", doc, *param.schema)) +
                                    p.tool_arg_close(p.literal(arguments.value_suffix)))));

            auto named_arg = p.rule("tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index), arg);
            if (param.required) {
                required_parsers.push_back(named_arg);
            } else {
                optional_parsers.push_back(named_arg);
            }
        });

        // Build required arg sequence in definition order
        common_peg_parser args_seq = p.eps();
        for (size_t i = 0; i < required_parsers.size(); i++) {
            if (i > 0) {
                args_seq = args_seq + p.space();
            }
            args_seq = args_seq + required_parsers[i];
        }

        // Build optional args with flexible ordering
        if (!optional_parsers.empty()) {
            common_peg_parser any_opt = p.choice();
            for (const auto & opt : optional_parsers) {
                any_opt |= opt;
            }
            args_seq = args_seq + p.repeat(p.space() + any_opt, 0, -1);
        }

        if (!arguments.start.empty()) {
            args_seq = p.literal(arguments.start) + args_seq;
        }
        if (!arguments.end.empty()) {
            args_seq = args_seq + p.literal(arguments.end);
        }

        // Build call_id parser based on position (if supported)
        common_peg_parser call_id_section = p.eps();
        bool have_call_id = false;
        if (call_id.pos == call_id_position::BETWEEN_FUNC_AND_ARGS && !call_id.prefix.empty() &&
            (!call_id.suffix.empty() || !arguments.start.empty())) {
            have_call_id = true;
            if (!call_id.suffix.empty()) {
                call_id_section = p.optional(call_id.prefix + p.tool_id(p.until(call_id.suffix)) + call_id.suffix);
            } else {
                call_id_section = p.optional(call_id.prefix + p.tool_id(p.until(arguments.start)));
            }
        }

        // Only peek for an arg tag when there are required args that must follow.
        // When all args are optional, the model may emit no arg tags at all (#20650).
        auto atomic_peek = (!arguments.name_prefix.empty() && !required_parsers.empty()) ?
            std::optional(p.peek(p.literal(arguments.name_prefix))) : std::nullopt;
        auto func_parser = build_func_parser(p, name, call_id_section, have_call_id, args_seq, atomic_peek);
        tool_choice |= p.rule("tool-" + std::to_string(tool_index), func_parser);
    });

    common_peg_parser tool_calls = p.eps();

    if (!format.per_call_start.empty()) {
        auto wrapped_call = format.per_call_start + p.space() + tool_choice + p.space() + format.per_call_end;
        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call", wrapped_call + p.zero_or_more(p.space() + wrapped_call) + p.space());
        } else {
            tool_calls = p.trigger_rule("tool-call", wrapped_call + p.space());
        }
        if (!format.section_start.empty()) {
            tool_calls = p.trigger_rule("tool-calls",
                                        p.literal(format.section_start) + p.space() + tool_calls + p.space() +
                                            (format.section_end.empty() ? p.end() : p.literal(format.section_end) + p.space()));
        }
    } else {
        std::string separator = ", ";  // Default

        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call", format.section_start + p.space() + tool_choice +
                                                         p.zero_or_more(separator + tool_choice) + p.space() +
                                                         format.section_end);
        } else {
            tool_calls = p.trigger_rule(
                "tool-call", format.section_start + p.space() + tool_choice + p.space() + format.section_end);
        }
    }

    return build_tagged_turn(ctx, tool_calls);
}

}  // namespace autoparser
