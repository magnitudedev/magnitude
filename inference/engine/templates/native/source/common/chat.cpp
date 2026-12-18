#include "chat.h"

#include "chat-auto-parser-helpers.h"
#include "chat-auto-parser.h"
#include "chat-peg-parser.h"
#include "templates-support.h"
#include "templates-support.h"
#include "json-schema-to-grammar.h"
#include "json.h"
#include "templates-log.h"
#include "parsers/parsers.h"

#include "jinja/value.h"
#include "jinja/runtime.h"
#include "jinja/caps.h"
#include "peg-parser.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <functional>
#include <iomanip>
#include <map>

#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using json = common_json;

static json safe_args_parse(const std::string & to_parse) {
    std::string stripped = to_parse;
    if (to_parse.at(0) == '"' && to_parse.at(to_parse.length() - 1) == '"') {
        stripped = to_parse.substr(1, to_parse.length() - 1);
    }
    try {
        return json::parse(stripped);
    } catch (const common_json_error & e) {
        return stripped;
    }
}

static std::string string_diff(const std::string & last, const std::string & current) {
    if (last.empty()) {
        return current;
    }
    if (!string_starts_with(current, last)) {
        if (string_starts_with(last, current)) {
            // This happens if the last generation ended on a partial stop word (not erased),
            // and the current ended on a stop word (erased).
            return "";
        }
        throw std::runtime_error("Invalid diff: '" + last + "' not found at start of '" + current + "'");
    }
    return current.substr(last.size());
}

static bool has_content_or_tool_calls(const common_chat_msg & msg) {
    return !msg.content.empty() || !msg.tool_calls.empty();
}

std::string common_chat_msg::render_content(const std::string & delimiter) const {
    if (!content.empty() && !content_parts.empty()) {
        throw std::runtime_error("Cannot specify both content and content_parts");
    }
    if (!content.empty()) {
        return content;
    }

    std::string text;
    for (const auto & part : content_parts) {
        if (part.type == "text") {
            if (!text.empty()) {
                text += delimiter;
            }
            text += part.text;
        }
    }
    return text;
}

common_chat_role common_chat_role_from_string(const std::string & role) {
    if (role == "system")    { return COMMON_CHAT_ROLE_SYSTEM;    }
    if (role == "assistant") { return COMMON_CHAT_ROLE_ASSISTANT; }
    if (role == "user")      { return COMMON_CHAT_ROLE_USER;      }
    if (role == "tool")      { return COMMON_CHAT_ROLE_TOOL;      }
    return COMMON_CHAT_ROLE_UNKNOWN;
}

const char * common_chat_role_to_string(common_chat_role role) {
    switch (role) {
        case COMMON_CHAT_ROLE_SYSTEM:    return "system";
        case COMMON_CHAT_ROLE_ASSISTANT: return "assistant";
        case COMMON_CHAT_ROLE_USER:      return "user";
        case COMMON_CHAT_ROLE_TOOL:      return "tool";
        case COMMON_CHAT_ROLE_UNKNOWN:   return "";
    }
    return "";
}

json common_chat_msg_delimiters::to_json() const {
    json result = json::array();
    for (const auto & d : delimiters) {
        result.push_back({
            { "role",      common_chat_role_to_string(d.role) },
            { "delimiter", d.delimiter                        },
        });
    }
    return result;
}

common_chat_msg_delimiters common_chat_msg_delimiters_parse(const json & delimiters) {
    common_chat_msg_delimiters result;

    if (!delimiters.is_array()) {
        return result;
    }

    result.delimiters.reserve(delimiters.size());
    for (const auto & d : delimiters) {
        if (!d.is_object()) {
            continue;
        }
        result.delimiters.push_back({
            common_chat_role_from_string(d.value("role", std::string())),
            d.value("delimiter", std::string()),
        });
    }

    return result;
}

json common_chat_msg::to_json_oaicompat(bool concat_typed_text) const {
    if (!content.empty() && !content_parts.empty()) {
        throw std::runtime_error("Cannot specify both content and content_parts");
    }
    json jmsg {
        {"role", role},
    };
    if (!content.empty()) {
        jmsg["content"] = content;
    } else if (!content_parts.empty()) {
        if (concat_typed_text || contains_media()) {
            std::string text;
            bool last_was_media_marker = false;
            // join parts with newline, do not add newline before or after media markers
            for (const auto & part : content_parts) {
                bool add_new_line = true;
                if (part.type == "text") {
                    add_new_line = !last_was_media_marker && !text.empty();
                    last_was_media_marker = false;
                } else if (part.type == "media_marker") {
                    add_new_line = false;
                    last_was_media_marker = true;
                } else {
                    LOG_WRN("Ignoring content part type: %s\n", part.type.c_str());
                    continue;
                }

                if (add_new_line) {
                    text += '\n';
                }

                text += part.text;
            }
            jmsg["content"] = text;
        } else {
            auto & parts = jmsg["content"] = json::array();
            for (const auto & part : content_parts) {
                parts.push_back({
                    {"type", part.type},
                    {"text", part.text},
                });
            }
        }
    } else {
        jmsg["content"] = "";
    }
    if (!reasoning_content.empty()) {
        jmsg["reasoning_content"] = reasoning_content;
    }
    if (!tool_name.empty()) {
        jmsg["name"] = tool_name;
    }
    if (!tool_call_id.empty()) {
        jmsg["tool_call_id"] = tool_call_id;
    }
    if (!tool_calls.empty()) {
        jmsg["tool_calls"] = json::array();
        auto & jtool_calls = jmsg["tool_calls"];
        for (const auto & tool_call : tool_calls) {
            json tc {
                {"type", "function"},
                {"function", {
                    {"name", tool_call.name},
                    {"arguments", json(tool_call.arguments)},
                }},
            };
            if (!tool_call.id.empty()) {
                tc["id"] = tool_call.id;
            }
            // Some templates generate and require an id (sometimes in a very specific format, e.g. Mistral Nemo).
            // We only generate a random id for the ones that don't generate one by themselves
            // (they also won't get to see it as their template likely doesn't use it, so it's all for the client)
            // {"id", tc.id.empty() ? gen_tool_call_id() : tc.id},
            jtool_calls.push_back(tc);
        }
    }

    return jmsg;
}

std::vector<common_chat_msg_diff> common_chat_msg_diff::compute_diffs(const common_chat_msg & msg_prv,
                                                                      const common_chat_msg & msg_new) {
    std::vector<common_chat_msg_diff> diffs;
    if (msg_new.tool_calls.size() > msg_prv.tool_calls.size()) {
        diffs.reserve(msg_new.tool_calls.size() - msg_prv.tool_calls.size() + 3);
    } else {
        diffs.reserve(3);
    }

    // TODO: these can become expensive for long messages - how to optimize?
    if (msg_prv.reasoning_content != msg_new.reasoning_content) {
        auto & diff                  = diffs.emplace_back();
        diff.reasoning_content_delta = string_diff(msg_prv.reasoning_content, msg_new.reasoning_content);
    }
    if (msg_prv.content != msg_new.content) {
        auto & diff        = diffs.emplace_back();
        diff.content_delta = string_diff(msg_prv.content, msg_new.content);
    }

    if (msg_new.tool_calls.size() < msg_prv.tool_calls.size()) {
        std::string err = "Invalid diff: now finding less tool calls!\n";
        err += "  Previous (" + std::to_string(msg_prv.tool_calls.size()) + "):\n";
        for (const auto & tc : msg_prv.tool_calls) {
            err += "    - name: '" + tc.name + "', args: '" + tc.arguments + "'\n";
        }
        err += "  Current (" + std::to_string(msg_new.tool_calls.size()) + "):\n";
        for (const auto & tc : msg_new.tool_calls) {
            err += "    - name: '" + tc.name + "', args: '" + tc.arguments + "'\n";
        }
        err += "  Current msg text content:\n" + msg_new.content + "\n";
        throw std::runtime_error(err);
    }

    if (!msg_prv.tool_calls.empty()) {
        const auto   idx  = msg_prv.tool_calls.size() - 1;
        const auto & pref = msg_prv.tool_calls[idx];
        const auto & newf = msg_new.tool_calls[idx];
        // Allow tool name to change during incremental parsing:
        // - empty -> non-empty (initial discovery)
        // - prefix -> longer string (name grows as more input is parsed)
        if (pref.name != newf.name && !pref.name.empty() && !newf.name.empty()) {
            // Check if one is a prefix of the other (for incremental parsing where names grow or shrink)
            bool is_prefix = (newf.name.rfind(pref.name, 0) == 0);
            if (!is_prefix) {
                LOG_ERR("Tool call mismatch: prev='%s' new='%s'\n", pref.name.c_str(), newf.name.c_str());
                throw std::runtime_error("Invalid diff: tool call mismatch!");
            }
        }
        const auto args_diff = string_diff(pref.arguments, newf.arguments);
        if (!args_diff.empty() || pref.id != newf.id || pref.name != newf.name) {
            auto & diff          = diffs.emplace_back();
            diff.tool_call_index = idx;
            if (pref.id != newf.id || pref.name != newf.name) {
                diff.tool_call_delta.id   = newf.id;
                diff.tool_call_delta.name = newf.name;
            }
            diff.tool_call_delta.arguments = args_diff;
        }
    }
    for (size_t idx = msg_prv.tool_calls.size(); idx < msg_new.tool_calls.size(); ++idx) {
        auto & diff          = diffs.emplace_back();
        diff.tool_call_index = idx;
        diff.tool_call_delta = msg_new.tool_calls[idx];
    }

    return diffs;
}

using chat_template_caps = jinja::caps;

common_chat_template::~common_chat_template() = default;

struct common_chat_templates {
    bool add_bos;
    bool add_eos;
    bool has_explicit_template;  // Model had builtin template or template overridden was specified.
    std::unique_ptr<common_chat_template> template_default;  // always set (defaults to chatml)
    std::unique_ptr<common_chat_template> template_tool_use;
};

common_chat_tool_choice common_chat_tool_choice_parse_oaicompat(const std::string & tool_choice) {
    if (tool_choice == "auto") {
        return COMMON_CHAT_TOOL_CHOICE_AUTO;
    }
    if (tool_choice == "none") {
        return COMMON_CHAT_TOOL_CHOICE_NONE;
    }
    if (tool_choice == "required") {
        return COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    }
    throw std::invalid_argument("Invalid tool_choice: " + tool_choice);
}

bool common_chat_templates_support_enable_thinking(const common_chat_templates * chat_templates) {
    common_chat_templates_inputs inputs;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    common_chat_msg msg;
    msg.role    = "user";
    msg.content = "test";
    inputs.messages = { msg };
    inputs.enable_thinking = true;
    inputs.add_generation_prompt = true;
    inputs.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;

    auto params = common_chat_templates_apply(chat_templates, inputs);
    return params.supports_thinking;
}

std::vector<common_chat_msg> common_chat_msgs_parse_oaicompat(const json & messages) {
    std::vector<common_chat_msg> msgs;

    try {
        if (!messages.is_array()) {
            throw std::invalid_argument("Expected 'messages' to be an array, got " + messages.dump());
        }

        for (const auto & message : messages) {
            if (!message.is_object()) {
                throw std::invalid_argument("Expected 'message' to be an object, got " + message.dump());
            }

            common_chat_msg msg;
            if (!message.contains("role")) {
                throw std::invalid_argument("Missing 'role' in message: " + message.dump());
            }
            msg.role = message.at("role");

            auto has_content    = message.contains("content");
            auto has_tool_calls = message.contains("tool_calls");
            if (has_content) {
                const auto & content = message.at("content");
                if (content.is_string()) {
                    msg.content = content;
                } else if (content.is_array()) {
                    for (const auto & part : content) {
                        if (!part.contains("type")) {
                            throw std::invalid_argument("Missing content part type: " + part.dump());
                        }
                        const auto & type = part.at("type");
                        if (type != "text" && type != "media_marker") {
                            throw std::invalid_argument("Unsupported content part type: " + type.dump());
                        }
                        common_chat_msg_content_part msg_part;
                        msg_part.type = type;
                        msg_part.text = part.at("text");
                        msg.content_parts.push_back(msg_part);
                    }
                } else if (!content.is_null()) {
                    throw std::invalid_argument("Invalid 'content' type: expected string or array, got " +
                                                content.dump() +
                                                " (ref: https://github.com/ggml-org/llama.cpp/issues/8367)");
                }
            }
            if (has_tool_calls) {
                for (const auto & tool_call : message.at("tool_calls")) {
                    common_chat_tool_call tc;
                    if (!tool_call.contains("type")) {
                        throw std::invalid_argument("Missing tool call type: " + tool_call.dump());
                    }
                    const auto & type = tool_call.at("type");
                    if (type != "function") {
                        throw std::invalid_argument("Unsupported tool call type: " + tool_call.dump());
                    }
                    if (!tool_call.contains("function")) {
                        throw std::invalid_argument("Missing tool call function: " + tool_call.dump());
                    }
                    const auto & fc = tool_call.at("function");
                    if (!fc.contains("name")) {
                        throw std::invalid_argument("Missing tool call name: " + tool_call.dump());
                    }
                    tc.name           = fc.at("name");
                    const auto & args = fc.at("arguments");
                    if (args.is_string()) {
                        tc.arguments = args;
                    } else {
                        tc.arguments = args.dump();
                    }
                    if (tool_call.contains("id")) {
                        tc.id = tool_call.at("id");
                    }
                    msg.tool_calls.push_back(tc);
                }
            }
            if (!has_content && !has_tool_calls) {
                throw std::invalid_argument(
                    "Expected 'content' or 'tool_calls' (ref: https://github.com/ggml-org/llama.cpp/issues/8367 & "
                    "https://github.com/ggml-org/llama.cpp/issues/12279)");
            }
            if (message.contains("reasoning_content")) {
                msg.reasoning_content = message.at("reasoning_content");
            }
            if (message.contains("name")) {
                msg.tool_name = message.at("name");
            }
            if (message.contains("tool_call_id")) {
                msg.tool_call_id = message.at("tool_call_id");
            }

            msgs.push_back(msg);
        }
    } catch (const std::exception & e) {
        // @ngxson : disable otherwise it's bloating the API response
        // printf("%s\n", std::string("; messages = ") + messages.dump(2));
        throw std::runtime_error("Failed to parse messages: " + std::string(e.what()));
    }

    return msgs;
}

struct messages_inp_normalizer {
    const jinja::caps & caps;

    messages_inp_normalizer(const jinja::caps & c) : caps(c) {}

    // handle supports_string_content / supports_typed_content
    // if string=true and array=false, convert array to string
    // if string=false and array=true, convert string to array
    // if both are true, do nothing
    json normalize(const json & messages) {
        bool only_string = caps.supports_string_content && !caps.supports_typed_content;
        bool only_typed  = !caps.supports_string_content && caps.supports_typed_content;
        if ((!only_string && !only_typed) || !messages.is_array()) {
            return messages;
        }
        json normalized = json::array();
        for (const auto & msg : messages) {
            json copy = msg;
            if (copy.contains("content")) {
                json & it = copy.at("content");
                if (only_typed && it.is_string()) {
                    it = json::array({
                        json{
                            {"type", "text"},
                            {"text", it.get<std::string>()},
                        }
                    });
                } else if (only_string && it.is_array()) {
                    it = concat_content_parts(it);
                }
            }
            normalized.push_back(std::move(copy));
        }
        return normalized;
    }

    // join parts with newline, do not add newline before or after media markers
    static std::string concat_content_parts(const json & parts) {
        std::string text;
        bool last_was_media_marker = false;
        for (const auto & part : parts) {
            std::string type = part.value("type", "");
            bool add_new_line = true;
            if (type == "text") {
                add_new_line = !last_was_media_marker && !text.empty();
                last_was_media_marker = false;
            } else if (type == "media_marker") {
                add_new_line = false;
                last_was_media_marker = true;
            } else {
                LOG_WRN("Ignoring content part type: %s\n", type.c_str());
                continue;
            }

            if (add_new_line) {
                text += '\n';
            }

            text += part.value("text", "");
        }
        return text;
    }
};

static json msg_to_json_preserving_media(const common_chat_msg & msg) {
    if (!msg.content.empty() && !msg.content_parts.empty()) {
        throw std::runtime_error("Cannot specify both content and content_parts");
    }
    json jmsg = msg.to_json_oaicompat(/* concat_typed_text= */ false);
    if (!msg.content_parts.empty() && msg.contains_media()) {
        auto & parts = jmsg["content"] = json::array();
        for (const auto & part : msg.content_parts) {
            parts.push_back({
                {"type", part.type},
                {"text", part.text},
            });
        }
    }
    return jmsg;
}

static json render_message_to_json(
        const std::vector<common_chat_msg> & msgs,
        const jinja::caps & c,
        bool preserve_media_parts = false) {
    if (!c.supports_string_content && !c.supports_typed_content) {
        LOG_WRN("%s: Neither string content nor typed content is supported by the template. This is unexpected and may lead to issues.\n", __func__);
    }

    json messages = json::array();
    for (const auto & msg : msgs) {
        messages.push_back(preserve_media_parts
            ? msg_to_json_preserving_media(msg)
            : msg.to_json_oaicompat(/* concat_typed_text= */ false));
    }
    if (preserve_media_parts) {
        return messages;
    }
    return messages_inp_normalizer(c).normalize(messages);
}

// DEPRECATED: only used in tests
json common_chat_msgs_to_json_oaicompat(const std::vector<common_chat_msg> & msgs, bool concat_typed_text) {
    jinja::caps c;
    c.supports_string_content = true;
    c.supports_typed_content = !concat_typed_text;
    return render_message_to_json(msgs, c);
}

json common_chat_tools_to_json_oaicompat(const std::vector<common_chat_tool> & tools) {
    if (tools.empty()) {
        return json();
    }

    auto result = json::array();
    for (const auto & tool : tools) {
        result.push_back({
            { "type",     "function" },
            { "function", {
                { "name", tool.name },
                { "description", tool.description },
                { "parameters", json::parse(tool.parameters) },
            }},
        });
    }
    return result;
}

json common_chat_tool_parameters(const json & function) {
    if (function.contains("parameters")) {
        const auto & params = function.at("parameters");
        if (!params.is_null() && !(params.is_object() && params.empty())) {
            return params;
        }
    }
    return json{{"type", "object"}, {"properties", json::object()}};
}

std::vector<common_chat_tool> common_chat_tools_parse_oaicompat(const json & tools) {
    std::vector<common_chat_tool> result;

    try {
        if (!tools.is_null()) {
            if (!tools.is_array()) {
                throw std::invalid_argument("Expected 'tools' to be an array, got " + tools.dump());
            }
            for (const auto & tool : tools) {
                if (!tool.contains("type")) {
                    throw std::invalid_argument("Missing tool type: " + tool.dump());
                }
                const auto & type = tool.at("type");
                if (!type.is_string() || type != "function") {
                    throw std::invalid_argument("Unsupported tool type: " + tool.dump());
                }
                if (!tool.contains("function")) {
                    throw std::invalid_argument("Missing tool function: " + tool.dump());
                }

                const auto & function = tool.at("function");
                result.push_back({
                    /* .name = */ function.at("name"),
                    /* .description = */ function.value("description", ""),
                    /* .parameters = */ function.value("parameters", json::object()).dump(),
                });
            }
        }
    } catch (const std::exception & e) {
        throw std::runtime_error("Failed to parse tools: " + std::string(e.what()) + "; tools = " + tools.dump(2));
    }

    return result;
}

common_chat_continuation common_chat_continuation_parse(const common_json & value) {
    if (value.is_boolean() && value.get<bool>()) {
        return COMMON_CHAT_CONTINUATION_AUTO;
    }
    if (value.is_string()) {
        auto value_str = value.get<std::string>();
        if (value_str == "reasoning_content") {
            return COMMON_CHAT_CONTINUATION_REASONING;
        }
        if (value_str == "content") {
            return COMMON_CHAT_CONTINUATION_CONTENT;
        }
    }
    return COMMON_CHAT_CONTINUATION_NONE;
}

bool common_chat_verify_template(const std::string & tmpl, bool use_jinja) {
    if (use_jinja) {
        try {
            common_chat_msg msg;
            msg.role    = "user";
            msg.content = "test";

            auto tmpls = common_chat_templates_init(tmpl);

            common_chat_templates_inputs inputs;
            inputs.messages = { msg };

            common_chat_templates_apply(tmpls.get(), inputs);
            return true;
        } catch (const std::exception & e) {
            LOG_ERR("%s: failed to apply template: %s\n", __func__, e.what());
            return false;
        }
    }
    return false; // Only authored Jinja templates are supported.

}

std::string common_chat_format_single(const struct common_chat_templates * tmpls,
                                      const std::vector<common_chat_msg> & past_msg,
                                      const common_chat_msg &              new_msg,
                                      bool                                 add_ass,
                                      bool                                 use_jinja) {
    common_chat_templates_inputs inputs;
    inputs.use_jinja = use_jinja;
    inputs.add_bos   = tmpls->add_bos;
    inputs.add_eos   = tmpls->add_eos;

    std::string fmt_past_msg;
    if (!past_msg.empty()) {
        inputs.messages              = past_msg;
        inputs.add_generation_prompt = false;
        fmt_past_msg                 = common_chat_templates_apply(tmpls, inputs).prompt;
    }
    std::ostringstream ss;
    // if the past_msg ends with a newline, we must preserve it in the formatted version
    if (add_ass && !fmt_past_msg.empty() && fmt_past_msg.back() == '\n') {
        ss << "\n";
    };
    // format chat with new_msg
    inputs.messages.push_back(new_msg);
    inputs.add_generation_prompt = add_ass;
    auto fmt_new_msg             = common_chat_templates_apply(tmpls, inputs).prompt;
    // get the diff part
    ss << fmt_new_msg.substr(fmt_past_msg.size(), fmt_new_msg.size() - fmt_past_msg.size());
    return ss.str();
}

std::string common_chat_format_example(const struct common_chat_templates *       tmpls,
                                       bool                                       use_jinja,
                                       const std::map<std::string, std::string> & chat_template_kwargs) {
    common_chat_templates_inputs inputs;
    inputs.use_jinja            = use_jinja;
    inputs.add_bos              = tmpls->add_bos;
    inputs.add_eos              = tmpls->add_eos;
    inputs.chat_template_kwargs = chat_template_kwargs;
    auto add_simple_msg         = [&](auto role, auto content) {
        common_chat_msg msg;
        msg.role    = role;
        msg.content = content;
        inputs.messages.push_back(msg);
    };
    add_simple_msg("system", "You are a helpful assistant");
    add_simple_msg("user", "Hello");
    add_simple_msg("assistant", "Hi there");
    add_simple_msg("user", "How are you?");
    return common_chat_templates_apply(tmpls, inputs).prompt;
}

#define CHATML_TEMPLATE_SRC                                                               \
    "{%- for message in messages -%}\n"                                                   \
    "  {{- '<|im_start|>' + message.role + '\n' + message.content + '<|im_end|>\n' -}}\n" \
    "{%- endfor -%}\n"                                                                    \
    "{%- if add_generation_prompt -%}\n"                                                  \
    "  {{- '<|im_start|>assistant\n' -}}\n"                                               \
    "{%- endif -%}"

void common_chat_templates_free(struct common_chat_templates * tmpls) {
    delete tmpls;
}

bool common_chat_templates_was_explicit(const struct common_chat_templates * tmpls) {
    return tmpls->has_explicit_template;
}

common_chat_prompt_preset common_chat_get_asr_prompt(const common_chat_templates * chat_templates) {
    common_chat_prompt_preset asr_preset;
    asr_preset.system = "";
    asr_preset.user   = "Transcribe audio to text";

    if (chat_templates && chat_templates->template_default && is_lfm2_template(chat_templates->template_default->source())) {
        asr_preset.system = "Perform ASR.";
        asr_preset.user   = "";
    }

    return asr_preset;
}

std::string common_chat_templates_source(const struct common_chat_templates * tmpls, const std::string & variant) {
    if (!variant.empty()) {
        if (variant == "tool_use") {
            if (tmpls->template_tool_use) {
                return tmpls->template_tool_use->source();
            }
            return "";
        }
        LOG_DBG("%s: unknown template variant: %s\n", __func__, variant.c_str());
    }
    return tmpls->template_default->source();
}

common_chat_templates_ptr common_chat_templates_init(const std::string & source,
                                                     const std::string & bos_token,
                                                     const std::string & eos_token) {
    if (source.empty()) {
        throw std::invalid_argument("Template source must not be empty");
    }
    common_chat_templates_ptr tmpls(new common_chat_templates());
    tmpls->has_explicit_template = true;
    tmpls->add_bos = false;
    tmpls->add_eos = false;
    tmpls->template_default = std::make_unique<common_chat_template>(source, bos_token, eos_token);
    return tmpls;
}

const char * common_chat_format_name(common_chat_format format) {
    switch (format) {
        case COMMON_CHAT_FORMAT_CONTENT_ONLY:
            return "Content-only";
        case COMMON_CHAT_FORMAT_PEG_SIMPLE:
            return "peg-simple";
        case COMMON_CHAT_FORMAT_PEG_NATIVE:
            return "peg-native";
        case COMMON_CHAT_FORMAT_PEG_GEMMA4:
            return "peg-gemma4";
        case COMMON_CHAT_FORMAT_PEG_MINIMAX_M3:
            return "peg-minimax-m3";
        default:
            throw std::runtime_error("Unknown chat format");
    }
}

const char * common_reasoning_format_name(common_reasoning_format format) {
    switch (format) {
        case COMMON_REASONING_FORMAT_NONE:
            return "none";
        case COMMON_REASONING_FORMAT_AUTO:
            return "auto";
        case COMMON_REASONING_FORMAT_DEEPSEEK:
            return "deepseek";
        case COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY:
            return "deepseek-legacy";
        default:
            throw std::runtime_error("Unknown reasoning format");
    }
}

common_reasoning_format common_reasoning_format_from_name(const std::string & format) {
    if (format == "none") {
        return COMMON_REASONING_FORMAT_NONE;
    }
    if (format == "auto") {
        return COMMON_REASONING_FORMAT_AUTO;
    }
    if (format == "deepseek") {
        return COMMON_REASONING_FORMAT_DEEPSEEK;
    }
    if (format == "deepseek-legacy") {
        return COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY;
    }
    throw std::runtime_error("Unknown reasoning format: " + format);
}

std::string common_chat_template_direct_apply_impl(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    const std::optional<json> & messages_override,
    const std::optional<json> & tools_override,
    const std::optional<json> & additional_context) {
    jinja::context ctx(tmpl.source());
    ctx.current_time = std::chrono::system_clock::to_time_t(inputs.now);

    // messages_override is already built for this template, do not touch its content parts
    json inp = json{
        {"messages", messages_override.has_value()
            ? *messages_override
            : messages_inp_normalizer(tmpl.original_caps()).normalize(inputs.messages)},
        {"bos_token", tmpl.bos_token()},
        {"eos_token", tmpl.eos_token()},
    };
    if (inputs.enable_thinking.has_value()) {
        inp["enable_thinking"] = *inputs.enable_thinking;
    }
    if (tools_override.has_value() || !inputs.tools.empty()) {
        inp["tools"] = tools_override.has_value() ? *tools_override : inputs.tools;
    }
    if (inputs.extra_context.is_object()) {
        // TODO: do we need to merge, or replacing is fine?
        for (const auto & [k, v] : inputs.extra_context.items()) {
            inp[k] = v;
        }
    }
    if (additional_context.has_value()) {
        // TODO: merge properly instead of overwriting (matching old behavior)
        for (const auto & [k, v] : additional_context->items()) {
            inp[k] = v;
        }
    }
    if (inputs.add_generation_prompt) {
        inp["add_generation_prompt"] = true;
    }
    if (inp.contains("preserve_reasoning") && inp["preserve_reasoning"].is_boolean()) {
        bool enabled = inp["preserve_reasoning"].get<bool>();
        jinja::caps_apply_preserve_reasoning(ctx, enabled);
    }
    if (inp.contains("reasoning_effort") && inp["reasoning_effort"].is_string() && !inp["reasoning_effort"].empty()) {
        std::string reasoning_effort = inp["reasoning_effort"].get<std::string>();
        jinja::caps_apply_reasoning_effort(ctx, reasoning_effort);
    }

    jinja::global_from_json(ctx, inp, inputs.mark_input);

    // render
    ++templates_native::renders;
    jinja::runtime runtime(ctx);
    const jinja::value results = runtime.execute(tmpl.prog);
    auto parts = jinja::runtime::gather_string_parts(results);

    std::string result = parts->as_string().str();

    // TODO: improve this later
    if (inputs.add_bos && string_starts_with(result, tmpl.bos_token())) {
        result = result.substr(tmpl.bos_token().size());
    }
    if (inputs.add_eos && string_ends_with(result, tmpl.eos_token())) {
        result = result.substr(0, result.size() - tmpl.eos_token().size());
    }
    return result;
}

std::string common_chat_template_direct_apply(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs) {
    return common_chat_template_direct_apply_impl(tmpl, inputs, std::nullopt, std::nullopt, std::nullopt);
}

common_chat_rendered_prompt common_chat_template_render_prompt(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    const std::optional<json> & messages_override,
    const std::optional<json> & tools_override,
    const std::optional<json> & additional_context) {

    std::string prompt = common_chat_template_direct_apply_impl(tmpl, inputs, messages_override, tools_override, additional_context);
    // These parameters differ from `inputs` only in add_generation_prompt and
    // the continuation, which rendering does not read, so the prompt is the
    // comparison's render on its own side and only the other side renders.
    autoparser::generation_params params = inputs;
    params.add_generation_prompt = !inputs.add_generation_prompt;
    params.continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
    std::string other = common_chat_template_direct_apply_impl(tmpl, params, messages_override, tools_override, additional_context);
    const std::string & no_gen_prompt = inputs.add_generation_prompt ? other : prompt;
    const std::string & gen_prompt    = inputs.add_generation_prompt ? prompt : other;

    size_t prefix_len = 0;
    size_t min_size = std::min(no_gen_prompt.size(), gen_prompt.size());
    while (prefix_len < min_size && no_gen_prompt[prefix_len] == gen_prompt[prefix_len]) {
        prefix_len++;
    }
    std::string generation_prompt = gen_prompt.substr(prefix_len);
    return { std::move(prompt), std::move(generation_prompt) };
}

common_chat_rendered_prompt common_chat_render_with_image_markers(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    json adjusted_messages,
    const std::string & img_placeholder,
    const std::optional<json> & additional_context,
    bool render_generation_prompt) {
    std::vector<std::string> media_markers;
    if (adjusted_messages.is_array()) {
        for (auto & msg : adjusted_messages) {
            const std::string role = msg.value("role", "");
            if ((role == "user" || role == "tool") && msg.contains("content") && msg.at("content").is_array()) {
                auto parts = json::array();
                for (const auto & part : msg.at("content")) {
                    if (part.is_object() && part.value("type", "") == "media_marker") {
                        media_markers.push_back(part.value("text", img_placeholder));
                        parts.push_back(json{ { "type", "image" } });
                    } else {
                        parts.push_back(part);
                    }
                }
                msg["content"] = std::move(parts);
            }
        }
    }

    auto render_once = [&](const autoparser::generation_params & render_inputs,
                           const std::optional<json> & tools_override,
                           const std::optional<json> & additional_override) -> common_chat_rendered_prompt {
        if (render_generation_prompt) {
            return common_chat_template_render_prompt(
                tmpl, render_inputs, adjusted_messages, tools_override, additional_override);
        }
        return {
            common_chat_template_direct_apply_impl(
                tmpl, render_inputs, adjusted_messages, tools_override, additional_override),
            "",
        };
    };

    bool has_custom_markers = false;
    for (const auto & marker : media_markers) {
        if (marker != img_placeholder) {
            has_custom_markers = true;
            break;
        }
    }
    if (!has_custom_markers) {
        return render_once(inputs, std::nullopt, additional_context);
    }

    auto replace_all = [](std::string & s, const std::string & from, const std::string & to) {
        if (from.empty()) {
            return;
        }
        size_t pos = 0;
        while ((pos = s.find(from, pos)) != std::string::npos) {
            s.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    std::function<bool(const json &, const std::string &)> json_contains_substr =
        [&](const json & value, const std::string & needle) -> bool {
            if (value.is_string()) {
                return value.get<std::string>().find(needle) != std::string::npos;
            }
            if (value.is_array()) {
                for (const auto & item : value) {
                    if (json_contains_substr(item, needle)) {
                        return true;
                    }
                }
            } else if (value.is_object()) {
                for (const auto & [k, v] : value.items()) {
                    if (k.find(needle) != std::string::npos || json_contains_substr(v, needle)) {
                        return true;
                    }
                }
            }
            return false;
        };
    std::function<void(json &, const std::string &, const std::string &)> mask_json_strings =
        [&](json & value, const std::string & from, const std::string & to) {
            if (value.is_string()) {
                std::string s = value.get<std::string>();
                if (s.find(from) != std::string::npos) {
                    replace_all(s, from, to);
                    value = std::move(s);
                }
            } else if (value.is_array()) {
                for (auto & item : value) {
                    mask_json_strings(item, from, to);
                }
            } else if (value.is_object()) {
                bool any_key_changed = false;
                for (auto [k, v] : value.items()) {
                    if (k.find(from) != std::string::npos) {
                        any_key_changed = true;
                    }
                    mask_json_strings(v, from, to);
                }
                if (any_key_changed) {
                    json rebuilt = json::object();
                    for (auto [k, v] : value.items()) {
                        std::string nk = k;
                        replace_all(nk, from, to);
                        rebuilt[std::move(nk)] = std::move(v);
                    }
                    value = std::move(rebuilt);
                }
            }
        };

    std::string mask;
    for (size_t counter = 0;; ++counter) {
        mask = "__TEMPLATE_IMG_MASK_" + std::to_string(counter) + "__";
        bool collides = json_contains_substr(adjusted_messages, mask)
            || json_contains_substr(inputs.tools, mask)
            || json_contains_substr(inputs.extra_context, mask)
            || (additional_context.has_value() && json_contains_substr(*additional_context, mask));
        for (const auto & marker : media_markers) {
            if (marker.find(mask) != std::string::npos) {
                collides = true;
                break;
            }
        }
        if (!collides) {
            break;
        }
    }

    mask_json_strings(adjusted_messages, img_placeholder, mask);
    std::optional<json> masked_tools;
    if (!inputs.tools.empty()) {
        masked_tools = inputs.tools;
        mask_json_strings(*masked_tools, img_placeholder, mask);
    }
    std::optional<json> masked_additional = additional_context;
    if (masked_additional.has_value()) {
        mask_json_strings(*masked_additional, img_placeholder, mask);
    }
    autoparser::generation_params masked_inputs = inputs;
    if (!masked_inputs.extra_context.is_null()) {
        mask_json_strings(masked_inputs.extra_context, img_placeholder, mask);
    }

    auto rendered = render_once(masked_inputs, masked_tools, masked_additional);
    std::string rewritten;
    rewritten.reserve(rendered.prompt.size());
    size_t pos = 0;
    size_t marker_idx = 0;
    while (pos < rendered.prompt.size()) {
        size_t found = rendered.prompt.find(img_placeholder, pos);
        if (found == std::string::npos) {
            rewritten.append(rendered.prompt, pos, std::string::npos);
            break;
        }
        if (marker_idx >= media_markers.size()) {
            throw std::runtime_error(
                "Rendered prompt contains more image placeholders than media markers");
        }
        rewritten.append(rendered.prompt, pos, found - pos);
        rewritten.append(media_markers[marker_idx++]);
        pos = found + img_placeholder.size();
    }
    if (marker_idx != media_markers.size()) {
        throw std::runtime_error(
            "Rendered prompt contains fewer image placeholders than media markers");
    }
    replace_all(rewritten, mask, img_placeholder);
    replace_all(rendered.generation_prompt, mask, img_placeholder);
    rendered.prompt = std::move(rewritten);
    return rendered;
}

namespace workaround {

static void map_developer_role_to_system(json & messages) {
    for (auto & message : messages) {
        if (message.contains("role")) {
            if (message["role"] == "developer") {
                message["role"] = "system";
            }
        }
    }
}


// if first message is system and template does not support it, merge it with next message
static void system_message_not_supported(json & messages) {
    if (!messages.empty() && messages.front().at("role") == "system") {
        if (messages.size() > 1) {
            LOG_DBG("Merging system prompt into next message\n");
            auto & first_msg = messages.front();
            auto & second_msg = messages[1];
            second_msg["content"] = first_msg.at("content").get<std::string>()
                + "\n" + second_msg.at("content").get<std::string>();
            messages.erase(0);
        } else {
            LOG_WRN("Removing system prompt due to template not supporting system role\n");
            messages.erase(0);
        }
    }
}

static void requires_non_null_content(json & messages) {
    TEMPLATES_ASSERT(messages.is_array());
    for (auto & message : messages) {
        if (message.contains("tool_calls") && !message.contains("content")) {
            message["content"] = "";
        }
    }
}

static void func_args_not_string(json & messages) {
    TEMPLATES_ASSERT(messages.is_array());
    for (auto & message : messages) {
        if (message.contains("tool_calls")) {
            for (auto & tool_call : message["tool_calls"]) {
                if (tool_call.contains("function") && tool_call["function"].contains("arguments")) {
                    auto & args = tool_call["function"]["arguments"];
                    if (args.is_string()) {
                        try {
                            args = json::parse(args.get<std::string>());
                        } catch (const std::exception & e) {
                            throw std::runtime_error("Failed to parse tool call arguments as JSON: " + std::string(e.what()));
                        }
                    }
                }
            }
        }
    }
}

// Trim leading/trailing whitespace from message contents before rendering. This
// has to run on the messages (not on the rendered JSON) because templates with
// string-only content caps concatenate typed content parts into a single string
// during rendering, after which the per-part whitespace can no longer be reached.
// Both the plain string content and the text of typed content parts are trimmed.
static void trim_all_content(std::vector<common_chat_msg> & messages) {
    for (auto & message : messages) {
        message.content           = trim_whitespace(message.content);
        message.reasoning_content = trim_whitespace(message.reasoning_content);
        for (auto & part : message.content_parts) {
            if (part.type == "text") {
                part.text = trim_whitespace(part.text);
            }
        }
    }
}

}

static json common_chat_extra_context(const std::chrono::system_clock::time_point & now) {
    static constexpr const char * MONTHS[12] = {
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    };
    auto time = std::chrono::system_clock::to_time_t(now);
    std::tm local_time{};
    if (!templates_utc_calendar(time, local_time)) { throw std::invalid_argument("Timestamp outside UTC calendar range"); }
    const char * month = (local_time.tm_mon >= 0 && local_time.tm_mon < 12) ? MONTHS[local_time.tm_mon] : "Jan";
    const int year = local_time.tm_year + 1900;
    char datetime_buf[32];
    char date_buf[32];
    std::snprintf(datetime_buf, sizeof(datetime_buf), "%s %02d %04d", month, local_time.tm_mday, year);
    std::snprintf(date_buf, sizeof(date_buf), "%02d %s %04d", local_time.tm_mday, month, year);
    json ctx = json::object();
    ctx["datetime"] = std::string(datetime_buf);
    ctx["date_string"] = std::string(date_buf);
    return ctx;
}

enum class specialized_handler {
    none,
    ministral_3,
    gpt_oss,
    muse_glimmer,
    inkling2,
    ergo,
    functionary_v3_2,
    kimi_k2,
    kimi_k3,
    cohere2moe,
    lfm2,
    lfm2_5,
    gigachat_v3,
    minimax_m3,
    deepseek_v3_2,
    gemma4,
    minicpm5,
    qwen3_coder,
};

static specialized_handler match_specialized_handler(const std::string & src) {
    // Ministral/Mistral Large 3 - uses special reasoning structure fixes, can't use autoparser
    // Note: Mistral Small 3.2 uses [CALL_ID] which Ministral doesn't have, so we can distinguish them
    if (src.find("[SYSTEM_PROMPT]") != std::string::npos && src.find("[TOOL_CALLS]") != std::string::npos &&
        src.find("[ARGS]") != std::string::npos && src.find("[CALL_ID]") == std::string::npos) {
        return specialized_handler::ministral_3;
    }

    // GPT-OSS - has unique channel-based structure that needs dedicated handler
    if (src.find("<|channel|>") != std::string::npos) {
        return specialized_handler::gpt_oss;
    }

    // Muse Glimmer format using " to=<recipient>" recipients and <|eom|>/<|eot|> message terminators.
    if (src.find("<atem:function_calls>") != std::string::npos && src.find("<|eom|>") != std::string::npos) {
        return specialized_handler::muse_glimmer;
    }

    // Inkling 2 format using <|message_model|>, <|content_invoke_tool_json|>, and <|end_message|>.
    if (src.find("<|message_model|>") != std::string::npos &&
        src.find("<|content_invoke_tool_json|>") != std::string::npos &&
        src.find("<|end_message|>") != std::string::npos) {
        return specialized_handler::inkling2;
    }

    // Amazon Ergo format using <ctrl0>..<ctrl4> and <ctrl100> delimiters.
    if (src.find("<ctrl0>") != std::string::npos &&
        src.find("<ctrl1>") != std::string::npos &&
        src.find("<ctrl2>") != std::string::npos &&
        src.find("<ctrl3>") != std::string::npos &&
        src.find("<ctrl4>") != std::string::npos &&
        src.find("<ctrl100>") != std::string::npos) {
        return specialized_handler::ergo;
    }

    // Functionary v3.2 - uses recipient-based format with >>>recipient\n{content}
    // Detection: template has ">>>all" for content and ">>>" prefix for tool calls
    if (src.find(">>>all") != std::string::npos && src.find(">>>${recipient}") != std::string::npos) {
        return specialized_handler::functionary_v3_2;
    }

    // Kimi K2 Thinking - uses unique tool call ID format: functions.<name>:<index>
    // Detection: template has "<|tool_calls_section_begin|>" and "functions." prefix in tool call IDs
    if (src.find("<|tool_calls_section_begin|>") != std::string::npos &&
        src.find("<|tool_call_begin|>") != std::string::npos) {
        return specialized_handler::kimi_k2;
    }

    // Kimi K3 - the <|open|>/<|close|>/<|end_of_msg|> markers are unique to it
    if (src.find("<|open|>") != std::string::npos && src.find("<|close|>") != std::string::npos &&
        src.find("<|end_of_msg|>") != std::string::npos) {
        return specialized_handler::kimi_k3;
    }

    // Cohere2 MoE / North Code - marker-wrapped format with <|START_TEXT|> content and
    // <|START_ACTION|> JSON tool calls. <|START_TEXT|> is unique to this template (the older
    // Command-R templates use <|START_RESPONSE|>).
    if (src.find("<|START_TEXT|>") != std::string::npos &&
        src.find("<|START_ACTION|>") != std::string::npos) {
        return specialized_handler::cohere2moe;
    }

    if (is_lfm2_template(src)) {
        return specialized_handler::lfm2;
    }

    // LFM2.5 format detection: the template lists tools without tool-list tokens and either writes calls as
    // <|tool_call_start|>[name(args)]<|tool_call_end|>, the markup the handler parses, or leaves calls to the
    // model behind a "List of tools: [" literal (LFM2.5 1.2B). Finetunes that spell the list
    // "List of tools: " + tools | tojson are recognized by their call markup.
    if (src.find("<|tool_list_start|>") == std::string::npos &&
        ((src.find("<|tool_call_start|>[") != std::string::npos &&
          src.find("]<|tool_call_end|>") != std::string::npos) ||
         src.find("List of tools: [") != std::string::npos)) {
        return specialized_handler::lfm2_5;
    }

    // GigaChatV3 format detection
    if (src.find("<|role_sep|>") != std::string::npos &&
        src.find("<|message_sep|>") != std::string::npos &&
        src.find("<|function_call|>") == std::string::npos) {
        return specialized_handler::gigachat_v3;
    }

    // MiniMax-M3: the namespace token "]<]minimax[>[" collides with the autoparser's
    // markup delimiters, so detect the template and use a dedicated parser.
    if (src.find("]<]minimax[>[") != std::string::npos &&
        src.find("<tool_call>") != std::string::npos &&
        src.find("<invoke name=") != std::string::npos) {
        return specialized_handler::minimax_m3;
    }

    // DeepSeek V3.2/V4 format detection: template defines dsml_token and uses it for tool calls.
    // The template source contains the token as a variable assignment, not as a literal in markup.
    // V3.2 names the tool call block "function_calls", V4 names it "tool_calls".
    // V4.1 tag names have a leading space and its template does not name the dsml_token variable.
    if ((src.find("dsml_token") != std::string::npos &&
         src.find("DSML") != std::string::npos &&
         (src.find("function_calls") != std::string::npos ||
          src.find("tool_calls") != std::string::npos)) ||
        src.find("｜DSML｜ calls>") != std::string::npos) {
        return specialized_handler::deepseek_v3_2;
    }

    // Gemma4 format detection
    if (src.find("'<|tool_call>call:'") != std::string::npos) {
        return specialized_handler::gemma4;
    }

    // MiniCPM5 - XML tool calls with <function name="..."><param name="...">...</param></function>
    if (src.find("Tool usage guidelines:") != std::string::npos &&
        src.find("<function name=\"") != std::string::npos &&
        src.find("<param name=\"") != std::string::npos) {
        return specialized_handler::minicpm5;
    }

    // Qwen3-Coder XML tool calls, also used by Nemotron Nano 3, Qwen3.5 and StepFun-3.5-Flash
    if (src.find("<tool_call>") != std::string::npos &&
        src.find("<function=") != std::string::npos &&
        src.find("<parameter=") != std::string::npos) {
        return specialized_handler::qwen3_coder;
    }

    return specialized_handler::none;
}

static std::vector<std::string> specialized_handler_context_variables(specialized_handler handler) {
    switch (handler) {
        case specialized_handler::muse_glimmer:
            return { "enable_thinking", "reasoning_effort", "reasoning_strength" };
        case specialized_handler::inkling2:
            return { "enable_thinking", "reasoning_effort" };
        case specialized_handler::deepseek_v3_2:
        case specialized_handler::ergo:
        case specialized_handler::minimax_m3:
        case specialized_handler::qwen3_coder:
        case specialized_handler::none:
            return { "enable_thinking" };
        case specialized_handler::ministral_3:
            return { "reasoning_effort" };
        case specialized_handler::gpt_oss:
        case specialized_handler::functionary_v3_2:
        case specialized_handler::kimi_k2:
        case specialized_handler::kimi_k3:
        case specialized_handler::cohere2moe:
        case specialized_handler::lfm2:
        case specialized_handler::lfm2_5:
        case specialized_handler::gigachat_v3:
        case specialized_handler::gemma4:
        case specialized_handler::minicpm5:
            return {};
    }
    return {};
}

std::optional<common_chat_params> common_chat_try_specialized_template(
        const common_chat_template &          tmpl,
        const std::string &                   src,
        autoparser::generation_params & params) {
    switch (match_specialized_handler(src)) {
        case specialized_handler::ministral_3:
            LOG_DBG("Using specialized template: Ministral/Magistral Large 3\n");
            return common_chat_params_init_ministral_3(tmpl, params);
        case specialized_handler::gpt_oss:
            LOG_DBG("Using specialized template: GPT-OSS\n");
            return common_chat_params_init_gpt_oss(tmpl, params);
        case specialized_handler::muse_glimmer:
            LOG_DBG("Using specialized template: Muse Glimmer\n");
            return common_chat_params_init_muse_glimmer(tmpl, params);
        case specialized_handler::inkling2:
            LOG_DBG("Using specialized template: Inkling 2\n");
            return common_chat_params_init_inkling2(tmpl, params);
        case specialized_handler::ergo:
            LOG_DBG("Using specialized template: Ergo\n");
            return common_chat_params_init_ergo(tmpl, params);
        case specialized_handler::functionary_v3_2:
            LOG_DBG("Using specialized template: Functionary v3.2\n");
            return common_chat_params_init_functionary_v3_2(tmpl, params);
        case specialized_handler::kimi_k2:
            LOG_DBG("Using specialized template: Kimi K2 Thinking\n");
            return common_chat_params_init_kimi_k2(tmpl, params);
        case specialized_handler::kimi_k3:
            LOG_DBG("Using specialized template: Kimi K3\n");
            return common_chat_params_init_kimi_k3(tmpl, params);
        case specialized_handler::cohere2moe:
            LOG_DBG("Using specialized template: Cohere2 MoE\n");
            return common_chat_params_init_cohere2moe(tmpl, params);
        case specialized_handler::lfm2:
            LOG_DBG("Using specialized template: LFM2\n");
            return common_chat_params_init_lfm2(tmpl, params, /* tool_list_tokens = */ true);
        case specialized_handler::lfm2_5:
            LOG_DBG("Using specialized template: LFM2.5\n");
            return common_chat_params_init_lfm2(tmpl, params, /* tool_list_tokens = */ false);
        case specialized_handler::gigachat_v3:
            LOG_DBG("Using specialized template: GigaChatV3\n");
            return common_chat_params_init_gigachat_v3(tmpl, params);
        case specialized_handler::minimax_m3:
            LOG_DBG("Using specialized template: MiniMax-M3\n");
            return common_chat_params_init_minimax_m3(tmpl, params);
        case specialized_handler::deepseek_v3_2:
            LOG_DBG("Using specialized template: DeepSeek V3.2/V4/V4.1\n");
            return common_chat_params_init_deepseek_v3_2(tmpl, params);
        case specialized_handler::gemma4:
            if (src.find("{#- OpenAI Chat Completions:") == std::string::npos) {
                // apply workarounds if using the older gemma4 templates
                LOG_WRN("%s: detected an outdated gemma4 chat template, applying compatibility workarounds. "
                        "Consider updating to the official template.\n", __func__);
                workaround::convert_tool_responses_gemma4(params.messages);
            }
            return common_chat_params_init_gemma4(tmpl, params);
        case specialized_handler::minicpm5:
            LOG_DBG("Using specialized template: MiniCPM5\n");
            return common_chat_params_init_minicpm5(tmpl, params);
        case specialized_handler::qwen3_coder:
            LOG_DBG("Using specialized template: Qwen3-Coder\n");
            return common_chat_params_init_qwen3_coder(tmpl, params);
        case specialized_handler::none:
            return std::nullopt;
    }
    return std::nullopt;
}

static common_chat_params common_chat_templates_apply_jinja(const struct common_chat_templates *        tmpls,
                                                            const struct common_chat_templates_inputs & inputs) {
    autoparser::generation_params params;
    params.tools = common_chat_tools_to_json_oaicompat(inputs.tools);
    const auto & tmpl =
        params.tools.is_array() && tmpls->template_tool_use ? *tmpls->template_tool_use : *tmpls->template_default;
    const auto & src             = tmpl.source();
    const auto & caps            = tmpl.original_caps();
    std::vector<common_chat_msg>        trimmed_messages;
    const std::vector<common_chat_msg> * messages_to_render = &inputs.messages;
    if (src.find("You have access to the following functions in JSONSchema format") != std::string::npos) {
        // StepFun: trim message contents (including typed content parts) before rendering,
        // otherwise leftover whitespace drives the model into reasoning loops (issue #24181)
        trimmed_messages   = inputs.messages;
        workaround::trim_all_content(trimmed_messages);
        messages_to_render = &trimmed_messages;
    }
    const auto matched_handler = match_specialized_handler(src);
    const bool preserve_media_parts = !inputs.force_pure_content && (
        matched_handler == specialized_handler::inkling2 ||
        (matched_handler == specialized_handler::deepseek_v3_2 &&
         src.find("<｜deepseek_image｜>") != std::string::npos) ||
        (matched_handler == specialized_handler::ministral_3 &&
         src.find("[IMG]") != std::string::npos)
    );
    params.messages              = render_message_to_json(*messages_to_render, tmpl.original_caps(), preserve_media_parts);
    params.tool_choice           = inputs.tool_choice;
    params.reasoning_format      = inputs.reasoning_format;
    params.enable_thinking       = inputs.enable_thinking;
    params.grammar               = inputs.grammar;
    params.now                   = inputs.now;
    params.add_generation_prompt = inputs.add_generation_prompt;
    params.add_bos               = tmpls->add_bos;
    params.add_eos               = tmpls->add_eos;

    params.continue_final_message = inputs.continue_final_message;
    if (params.continue_final_message != COMMON_CHAT_CONTINUATION_NONE) {
        params.add_generation_prompt = false;

        if (!inputs.messages.empty()) {
            // Render messages[:-1] and store continuation message separately
            params.continue_msg = inputs.messages.back();
            params.messages.erase(params.messages.size() - 1);
        }

        if (params.continue_final_message == COMMON_CHAT_CONTINUATION_AUTO && !inputs.messages.empty()) {
            // Resolve based on message content
            params.continue_final_message = COMMON_CHAT_CONTINUATION_CONTENT;
            if (!params.continue_msg.reasoning_content.empty() &&
                params.continue_msg.content.empty() &&
                params.continue_msg.content_parts.empty()) {
                params.continue_final_message = COMMON_CHAT_CONTINUATION_REASONING;
            }
        }
    }

    if (src.find("<|channel|>") == std::string::npos) {
        // map developer to system for all models except for GPT-OSS
        workaround::map_developer_role_to_system(params.messages);
    }

    if (!tmpl.original_caps().supports_system_role) {
        workaround::system_message_not_supported(params.messages);
    }

    if (tmpl.original_caps().supports_tool_calls) {
        // some templates will require the content field in tool call messages
        // to still be non-null, this puts an empty string everywhere where the
        // content field is null
        workaround::requires_non_null_content(params.messages);
    }

    if (tmpl.original_caps().supports_object_arguments) {
        workaround::func_args_not_string(params.messages);
    }

    params.extra_context = common_chat_extra_context(inputs.now);
    for (auto el : inputs.chat_template_kwargs) {
        params.extra_context[el.first] = json::parse(el.second);
    }

    if (!inputs.json_schema.empty()) {
        params.json_schema = json::parse(inputs.json_schema);
    }

    params.parallel_tool_calls = inputs.parallel_tool_calls;

    if (params.tools.is_array()) {
        if (params.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE && !params.grammar.empty()) {
            throw std::runtime_error("Cannot specify grammar with tools");
        }
        if (caps.supports_tool_calls && !caps.supports_tools) {
            LOG_WRN(
                "Template supports tool calls but does not natively describe tools. The fallback behaviour used may "
                "produce bad results, inspect prompt w/ --verbose & consider overriding the template.\n");
        }
    }

    if (inputs.force_pure_content) {
        LOG_WRN("Forcing pure content template, will not render reasoning or tools separately.");
        // Create the result structure
        common_chat_params data;
        auto params_copy               = params;
        params_copy.reasoning_format   = COMMON_REASONING_FORMAT_NONE;
        auto rendered                  = common_chat_template_render_prompt(tmpl, params_copy);
        data.prompt                    = std::move(rendered.prompt);
        data.generation_prompt         = std::move(rendered.generation_prompt);
        data.format                    = COMMON_CHAT_FORMAT_PEG_NATIVE;
        auto parser                    = build_chat_peg_parser([&data](common_chat_peg_builder &p) {
            return p.literal(data.generation_prompt) << p.content(p.rest());
        });
        data.parser                    = parser.save();
        return data;
    }

    if (auto result = common_chat_try_specialized_template(tmpl, src, params)) {
        return *result;
    }

    try {
        LOG_DBG("%s: using differential autoparser\n", __func__);
        std::shared_ptr<autoparser::autoparser> cached;
        {
            std::lock_guard<std::mutex> lock(*tmpl.cached_autoparser_mutex);
            if (!tmpl.cached_autoparser) {
                auto analyzed = std::make_shared<autoparser::autoparser>();
                analyzed->analyze_template(tmpl);
                tmpl.cached_autoparser = std::move(analyzed);
            }
            cached = tmpl.cached_autoparser;
        }
        const auto & autoparser = *cached;
        auto auto_params = autoparser::peg_generator::generate_parser(tmpl, params, autoparser);

        common_chat_msg_delimiters delimiters;
        if (!autoparser.assistant_start.empty()) {
            delimiters.add(COMMON_CHAT_ROLE_ASSISTANT, autoparser.assistant_start);
        }
        if (!autoparser.user_start.empty()) {
            delimiters.add(COMMON_CHAT_ROLE_USER, autoparser.user_start);
        }

        auto_params.message_delimiters = std::move(delimiters);

        auto_params.supports_thinking = autoparser.reasoning.mode != autoparser::reasoning_mode::NONE;
        if (auto_params.supports_thinking) {
            auto_params.thinking_start_tag = trim_whitespace(autoparser.reasoning.start);
            auto end_tag = trim_whitespace(autoparser.reasoning.end);
            if (!end_tag.empty()) {
                auto_params.thinking_end_tags = {std::move(end_tag)};
            }
        }
        return auto_params;
    } catch (const std::exception & e) {
        throw std::invalid_argument(std::string("Unable to generate parser for this template. Automatic parser generation failed: ") + e.what());
    }
}

common_chat_params common_chat_templates_apply(const struct common_chat_templates *        tmpls,
                                               const struct common_chat_templates_inputs & inputs) {
    TEMPLATES_ASSERT(tmpls != nullptr);
    if (!inputs.use_jinja) { throw std::invalid_argument("Only Jinja templates are supported"); }
    return common_chat_templates_apply_jinja(tmpls, inputs);
}

common_chat_msg common_chat_parse(const std::string &               input,
                                  bool                              is_partial,
                                  const common_chat_parser_params & params) {
    return common_chat_peg_parse(params.parser, input, is_partial, params);
}

common_chat_msg common_chat_peg_parse(const common_peg_arena &          src_parser,
                                      const std::string &               input,
                                      bool                              is_partial,
                                      const common_chat_parser_params & params) {
    const common_peg_arena & parser = src_parser.empty() ?
        build_chat_peg_parser([](common_chat_peg_builder & p) { return p.content(p.rest()) + p.end(); }) :
        src_parser;

    if (src_parser.empty()) {
        LOG_DBG("No parser definition detected, assuming pure content parser.");
    }

    const std::string effective_input = params.generation_prompt.empty()
        ? input
        : params.generation_prompt + input;

    //LOG_DBG("Parsing PEG input with format %s: %s\n", common_chat_format_name(params.format), effective_input.c_str());

    common_peg_parse_flags flags = COMMON_PEG_PARSE_FLAG_LENIENT;
    if (params.debug) {
        flags |= COMMON_PEG_PARSE_FLAG_DEBUG;
    }

    common_peg_parse_context ctx(effective_input, flags);
    auto result = parser.parse(ctx);

    if (result.fail()) {
        // During partial parsing, return partial results if any AST nodes were captured
        // This allows streaming to work correctly for formats like FUNC_MARKDOWN_CODE_BLOCK
        if (is_partial && result.end > 0) {
            // Try to extract any partial results from what was successfully parsed
            common_chat_msg msg;
            msg.role = "assistant";
            std::unique_ptr<common_chat_peg_mapper> mapper;
            if (params.format == COMMON_CHAT_FORMAT_PEG_GEMMA4) {
                mapper = std::make_unique<common_chat_peg_gemma4_mapper>(msg);
            } else if (params.format == COMMON_CHAT_FORMAT_PEG_MINIMAX_M3) {
                mapper = std::make_unique<common_chat_peg_minimax_m3_mapper>(msg);
            } else {
                mapper = std::make_unique<common_chat_peg_mapper>(msg);
            }
            mapper->from_ast(ctx.ast, result);

            if (ctx.is_debug()) {
                fprintf(stderr, "\nAST for partial parse (fail):\n%s\n", ctx.ast.dump().c_str());
                fflush(stderr);
            }
            return msg;
        }
        LOG_WRN("%s: unparsed %s output: %s\n", __func__, common_chat_format_name(params.format), effective_input.substr(result.end).c_str());
        LOG_DBG("%s: full %s output triggering error:\n=== BEGIN ===\n%s\n=== END ===\n", __func__, common_chat_format_name(params.format), effective_input.c_str());
        throw std::runtime_error(std::string("The model produced output that does not match the expected ") + common_chat_format_name(params.format) + " format");
    }

    common_chat_msg msg;
    msg.role = "assistant";

    std::unique_ptr<common_chat_peg_mapper> mapper;
    if (params.format == COMMON_CHAT_FORMAT_PEG_GEMMA4) {
        mapper = std::make_unique<common_chat_peg_gemma4_mapper>(msg);
    } else if (params.format == COMMON_CHAT_FORMAT_PEG_MINIMAX_M3) {
        mapper = std::make_unique<common_chat_peg_minimax_m3_mapper>(msg);
    } else {
        mapper = std::make_unique<common_chat_peg_mapper>(msg);
    }
    mapper->from_ast(ctx.ast, result);

    if (ctx.is_debug()) {
        fprintf(stderr, "\nAST for %s parse:\n%s\n", is_partial ? "partial" : "full", ctx.ast.dump().c_str());
        fflush(stderr);
    }

    if (!is_partial) {
        LOG_DBG("Parsed message: %s\n", common_chat_msgs_to_json_oaicompat({ msg }).at(0).dump().c_str());
    }
    return msg;
}

std::map<std::string, bool> common_chat_templates_get_caps(const common_chat_templates * chat_templates) {
    TEMPLATES_ASSERT(chat_templates != nullptr);
    TEMPLATES_ASSERT(chat_templates->template_default != nullptr);
    if (chat_templates->template_tool_use != nullptr) {
        // take the more expressive template when available
        return chat_templates->template_tool_use->caps.to_map();
    }
    return chat_templates->template_default->caps.to_map();
}

std::vector<std::string> common_chat_templates_handler_context_variables(const common_chat_templates * chat_templates) {
    TEMPLATES_ASSERT(chat_templates != nullptr);
    TEMPLATES_ASSERT(chat_templates->template_default != nullptr);
    auto vars = specialized_handler_context_variables(match_specialized_handler(chat_templates->template_default->source()));
    if (chat_templates->template_tool_use != nullptr) {
        for (auto & var : specialized_handler_context_variables(match_specialized_handler(chat_templates->template_tool_use->source()))) {
            if (std::find(vars.begin(), vars.end(), var) == vars.end()) {
                vars.push_back(std::move(var));
            }
        }
    }
    return vars;
}

common_chat_preserve_flags common_chat_templates_preserve_flags(const common_chat_templates * chat_templates) {
    TEMPLATES_ASSERT(chat_templates != nullptr);
    TEMPLATES_ASSERT(chat_templates->template_default != nullptr);
    auto flags = chat_templates->template_default->preserve_flags;
    if (flags.reads_preserve_thinking) {
        // Probe whether `preserve_thinking = true` with `enable_thinking = false`
        // preserves the thinking-OFF prefix for an assistant turn without reasoning.
        // Templates like Laguna-S-2.1 emit `</think>` on generation prompt when
        // `enable_thinking = false` but `<think></think>` in history when
        // `preserve_thinking = true`, breaking prefix preservation on OFF->OFF turns.
        try {
            const auto & tmpl = *chat_templates->template_default;
            auto render_pair = [&](bool preserve) -> bool {
                auto render_msgs = [&](json messages) -> std::string {
                    jinja::context ctx(tmpl.source());
                    ctx.current_time = 946684800;
                    json inp = json::object();
                    inp["messages"] = messages_inp_normalizer(tmpl.original_caps()).normalize(messages);
                    inp["tools"] = json::array();
                    inp["bos_token"] = tmpl.bos_token();
                    inp["eos_token"] = tmpl.eos_token();
                    inp["add_generation_prompt"] = true;
                    inp["enable_thinking"] = false;
                    inp["preserve_thinking"] = preserve;
                    jinja::global_from_json(ctx, inp, false);
                    jinja::runtime runtime(ctx);
                    auto results = runtime.execute(tmpl.prog);
                    return jinja::runtime::gather_string_parts(results)->as_string().str();
                };
                const std::string s1 = render_msgs(json::array({json{{"role", "user"}, {"content", "a"}}}));
                const std::string s2 = render_msgs(json::array({
                    json{{"role", "user"}, {"content", "a"}},
                    json{{"role", "assistant"}, {"content", "b"}},
                    json{{"role", "user"}, {"content", "c"}},
                }));
                return s2.size() >= s1.size() && s2.compare(0, s1.size(), s1) == 0;
            };
            const bool true_preserves = render_pair(true);
            const bool false_preserves = render_pair(false);
            if (!true_preserves && false_preserves) {
                flags.preserve_thinking_safe_when_disabled = false;
            }
        } catch (...) {
            // Keep safe default if probe fails on an exotic template.
        }
    }
    return flags;
}

std::vector<std::string> common_chat_templates_reasoning_identifiers(const common_chat_templates * chat_templates) {
    TEMPLATES_ASSERT(chat_templates != nullptr);
    TEMPLATES_ASSERT(chat_templates->template_default != nullptr);
    auto vars = chat_templates->template_default->reasoning_identifiers;
    if (chat_templates->template_tool_use != nullptr) {
        for (const auto & var : chat_templates->template_tool_use->reasoning_identifiers) {
            if (std::find(vars.begin(), vars.end(), var) == vars.end()) {
                vars.push_back(var);
            }
        }
    }
    return vars;
}

const common_chat_template & common_chat_templates_get_default(const common_chat_templates * templates) {
    if (!templates || !templates->template_default) { throw std::invalid_argument("Invalid template"); }
    return *templates->template_default;
}
