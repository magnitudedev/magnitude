#pragma once

#include "chat.h"
#include "chat-auto-parser.h"
#include "chat-auto-parser-helpers.h"
#include "chat-peg-parser.h"
#include "templates-support.h"
#include "templates-support.h"
#include "json-schema-to-grammar.h"
#include "json.h"

#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

using json = common_json;

// Whether a JSON Schema response format was supplied (including an empty `{}` schema,
// which is a valid JSON Schema matching any JSON value).
inline bool has_json_schema(const autoparser::generation_params & inputs) {
    return inputs.json_schema.is_object();
}

// iterate over the function tools of an OpenAI-style tools array, passing each tool with its index in the array
void foreach_function(const json & tools, const std::function<void(size_t, const json &)> & fn);

// iterate over the parameters of a function tool, passing each parameter with its index and the document that owns it
void foreach_parameter(const json & function, const std::function<void(size_t, const common_chat_schema_property &, const common_chat_schema_document_ptr &)> & fn);

// render a template; the override arguments let a parser feed in messages, tools or context it has rewritten
std::string common_chat_template_direct_apply_impl(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    const std::optional<json> & messages_override = std::nullopt,
    const std::optional<json> & tools_override = std::nullopt,
    const std::optional<json> & additional_context = std::nullopt);

// the prompt a template renders, and its generation prompt: the suffix the template appends when
// add_generation_prompt is set. The prompt is one of the generation prompt's two renders, rendered once.
struct common_chat_rendered_prompt {
    std::string prompt;
    std::string generation_prompt;
};
common_chat_rendered_prompt common_chat_template_render_prompt(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    const std::optional<json> & messages_override = std::nullopt,
    const std::optional<json> & tools_override = std::nullopt,
    const std::optional<json> & additional_context = std::nullopt);

// Convert typed `media_marker` parts in `user` and `tool` array content into
// `{"type": "image"}`, render the template, and rewrite each template-emitted
// `img_placeholder` back to the caller's marker (masking any literal
// `img_placeholder` in message or tool strings so it remains verbatim).
common_chat_rendered_prompt common_chat_render_with_image_markers(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    json adjusted_messages,
    const std::string & img_placeholder,
    const std::optional<json> & additional_context = std::nullopt,
    bool render_generation_prompt = true);

// Build or reuse the cached PEG parser, GBNF grammar, and recorded relaxations/diagnostics
// for `tmpl` when all parser- and grammar-affecting inputs match.
void common_chat_apply_cached_parser(
    const common_chat_template &                       tmpl,
    const autoparser::generation_params &              inputs,
    const std::string &                                parser_generation_prompt,
    common_chat_params &                               data,
    const std::function<void(common_chat_params &)> &  build);

// Adds rule `name`: text that does not begin with `open` and either contains
// no `close` (`including` false) or ends at its first `close`, inclusive. A
// parser reads text beginning with `open` another way (an opened value, or
// reasoning) by ordered choice or a negative lookahead, neither of which GBNF
// can express; without this the same text reads two ways, which greedy lexing
// cannot decide.
void unopened_text_grammar(const common_grammar_builder & builder,
                           const std::string &            name,
                           const std::string &            open,
                           const std::string &            close,
                           bool                           including);

bool is_lfm2_template(const std::string & src);

namespace workaround {

void convert_tool_responses_gemma4(json & messages);

}

common_chat_params common_chat_params_init_cohere2moe(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_deepseek_v3_2(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_ergo(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_functionary_v3_2(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_gemma4(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_gigachat_v3(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_gpt_oss(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_inkling2(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_kimi_k2(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_kimi_k3(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

// tool_list_tokens preserves the LFM2 system tool-list markers; LFM2.5 renders without them
common_chat_params common_chat_params_init_lfm2(const common_chat_template & tmpl, const autoparser::generation_params & inputs, bool tool_list_tokens);

common_chat_params common_chat_params_init_minicpm5(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_minimax_m3(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_ministral_3(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_muse_glimmer(const common_chat_template & tmpl, const autoparser::generation_params & inputs);

common_chat_params common_chat_params_init_qwen3_coder(const common_chat_template & tmpl, const autoparser::generation_params & inputs);
