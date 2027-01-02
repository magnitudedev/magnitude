# Native template extraction

This directory owns the C++ template renderer and semantic-output parser linked into
`magnitude-templates`. Cargo compiles the explicit translation-unit list in `build.rs`; building
the crate does not run CMake, Python, `patch`, or consult another Magnitude source tree.

`source/` is the required subset of the patched extraction produced from llama.cpp revision
`930e2fa5995789efbf249a8bf61325bb626e417b`. The original file hashes and upstream repository are
recorded in `provenance/manifest.json`, and `provenance/patches/` records the ordered transformations
applied to those sources. `LICENSE.llama.cpp` is the upstream license. `src/` and `include/` are
Magnitude's owned C ABI boundary. Model-template fixtures used to verify the generic API live under
`tests/assets/`; they are test inputs, not runtime configuration or numerical-model dependencies.

The series has no patch 0009: it once defaulted `additionalProperties` to allowed for objects that
list `properties`, and was withdrawn to keep the upstream converter semantics the previous service
enforced (an object listing properties is closed unless the schema explicitly allows more).

Patch 0019 makes schema lowering total: every valid JSON Schema lowers, and keywords a grammar
cannot enforce are loosened and recorded instead of rejected. It supersedes the rejections patches
0008 and 0010 introduced. It also restricts string grammars to valid JSON string text.

Patch 0020 makes the Gemma 4 tool grammar read one way: the text before the calls is the scan alone
(the parser's `message*` has no GBNF lookahead and overlaps it), or only a thought when a call is
required, and a dictionary key never starts with the whitespace its separator owns. Patch 0021
makes a required tool choice follow reasoning directly in every other format, with no content
before the call, and makes Qwen3-Coder-format grammars read reasoning the generation prompt opens
only as reasoning, so it closes before the turn ends.

Patch 0022 gives Muse Glimmer a way to disable reasoning. Its template has no switch: the system
message carries a reasoning strength and the model chooses its recipient after `<|start|>assistant`.
With `enable_thinking` false the strength is none unless the request names one, and the reply is
opened to the user (` to=user<|message|>`); with callable tools the recipient stays the model's choice.

Patch 0023 makes MiniCPM5 and LFM2 tool-call text read one way when a free-form argument makes
the tool grammar recursive. Text the parser reads another way by ordered choice or negative
lookahead (a MiniCPM5 value opening `<![CDATA[`, text opening `<think>` before content) has an exact
GBNF form instead of being dropped, so content that no reasoning precedes never opens with the
reasoning tag, and reasoning the LFM2.5 prompt opens closes before the turn ends. Whitespace has one
owner: a MiniCPM5 argument owns the whitespace after it, and Python-style values leave whitespace to
their separators.

Patch 0024 makes the key grammar of an object's additional properties valid JSON string text: it
spells keys other than the listed properties as escaped JSON text, never as raw characters a JSON
string cannot hold.

Patch 0025 makes the LFM2 handler report reasoning, and parse emitted `<think>` blocks, exactly
when the template names a reasoning block: it opens `<think>`, or it strips a closing `</think>`
from history as LFM2.5 1.2B does while leaving the opening tag to the model. A template with
neither tag declares no thinking support, no reasoning markers and no reasoning continuation, and
reasoning detection classifies it as non-reasoning rather than fixed reasoning.

Patch 0026 makes every template's tool format yield a grammar the compiler accepts, or no tool
support. LFM2.5 templates are recognized by their `<|tool_call_start|>[...]<|tool_call_end|>` call
markup, so finetunes that write `"List of tools: " + tools | tojson` keep the LFM2.5 handler, or by
the `"List of tools: ["` literal of a template that leaves calls to the model, as LFM2.5 1.2B does. A format the generic analysis cannot
separate from its probe calls (a marker holding a probe name or value, or a tagged argument value
with no closing marker) is no tool format: tools render into the prompt, the reply reads as content,
and no tool grammar is built. A rule matching only the empty string is spelled `""`, since a bare
trailing `|` continues the alternation onto the next rule.

Patch 0027 makes a lenient (streaming) parse decide nothing at the end of its input, so the stream's
published output is monotonic for every handler at once. A parser that reaches the end of the input
before it can decide needs more input: `until` at a partial delimiter (upstream succeeded there, so
the next parser read the delimiter's bytes, and Kimi K2 published `<|` in reasoning as content),
`end`, and `space`, `chars` and repetitions that could continue. The text before the undecided point
is still read; strict parses are unchanged.

Patch 0028 makes a loop item cost its body. Upstream copied the whole enclosing scope for every item
of every loop (a scope only a loop filter reads), copied the table of builtins on every name lookup
and builtin call, and compared string keys by concatenating them. Templates that scan the rest of
the conversation for each message (Gemma 4) run a number of items quadratic in its length, so these
costs multiplied with it. Rendered output is unchanged.

Patch 0029 renders the prompt once. Upstream rendered the conversation three times per
preparation: the prompt, then the conversation without and with the generation prompt to find the
generation prompt. Those two renders differ from the prompt's only in `add_generation_prompt` and
the continuation, and rendering does not read the continuation, so one of them is the prompt
itself. Every family takes both from `common_chat_template_render_prompt`, which renders the other
side alone. Prompts and generation prompts are unchanged. A preparation describes how many renders
it made.

Patch 0030 reads DeepSeek V4.1's tool calls, as upstream's `74bca3950` (llama.cpp v0.9.0) does: a
template that writes `｜DSML｜ calls>` selects the DeepSeek handler, whose call block, invoke and
parameter tags are then V4.1's, each name after a space (`<｜DSML｜ calls>`). Only its parsing is
ported; its other V4.1 parts serve request fields the extraction never receives. For V4.1, as for V4, a
JSON-schema reply is the value in a ```` ```json ```` fence.

Patch 0031 completes the comparison filters as Jinja defines them: `unique` keeps each item whose
key is new, in order; `sort`, `dictsort`, `min`, `max` and `unique` compare a string by its lower
case unless `case_sensitive` (upstream ignored the argument and always compared exactly), take the
key from `attribute` where Jinja does, and sorts are stable in either direction.

Patch 0032 gives each iteration of a loop body its own scope, as Jinja does: an assignment in the
body is undone when its iteration ends, so the next iteration sees the value from before the loop
(upstream carried it over). The undo costs only the iteration's own assignments, never the scope's
size.

Patch 0033 makes a Gemma 4 call opener close the thought it interrupts when tools are callable. The
tool grammar ends the text before the calls at the first `<|tool_call>`, inside a thought or not, and
a reply to a tool result starts inside the thought its generation prompt opens. The parser read
such a thought on to the next `<channel|>`: it streamed the call as reasoning, and when the call's
arguments held `<channel|>`, read the rest of them as content and a later call opener in them as a
call, then retracted that call; a thought that never closed lost its calls instead. The thought now
ends at `<channel|>` or a call opener, as Qwen3-Coder's reasoning does, so the parser reads the
grammar's text before the calls one way.

Patch 0034 opens a DeepSeek reply as its template renders it. The template opens a reply to the
user with `<｜Assistant｜>` and a reply to tool results with `\n\n`, each followed by the reasoning
tag; the handler expected `<｜Assistant｜>` in both, so every reply to tool results failed on its
first byte. The handler now takes the opener from the rendered generation prompt, before its
reasoning tag, and a continued reply opens the same way.

Patch 0035 makes DeepSeek's tool grammar and parser read the same text. With tools, the parser
read reasoning the generation prompt opens as optional, and refused content beginning with
`<think>` by lookahead, which has no GBNF form: the grammar admitted reasoning closed by `</think>`
and content beginning with `<think>`, or reasoning skipped and the prompt's `<think>` read as
content, which the parser then refused or read again as reasoning. Reasoning the generation
prompt opens is now only reasoning, ending at `</think>` or at the calls block, as Qwen3-Coder's
does, and content may begin with anything.

Patch 0036 makes Kimi K2's tool grammar and parser read the same text. Its reasoning ends at
`</think>` or at a call opener, and the closing `</think>` was optional, so the grammar let
reasoning end anywhere and content take the rest: a call opener split between them was admitted
without a call after it, and the parser, reading the whole opener, refused the text. Reasoning now
closes with `</think>`, followed by content and calls, or runs directly into calls that begin with
their opener.

Patch 0037 makes the end of output end reasoning in every tool grammar and parser, unless a call is
required. Most tool grammars refused the end of output inside reasoning, so a model that stopped
there was made to keep reasoning; Kimi K2's grammar admitted it until patch 0036. The stream
publishes reasoning as it arrives, but the parsers read reasoning only once it closed, so a strict
reading of the whole output took it as content (Kimi K2, DeepSeek, Qwen3-Coder, LFM2, MiniCPM5,
MiniMax-M3, Ministral 3, generic formats), as untagged text (Gemma 4, Muse Glimmer, GPT-OSS) or
refused it (Cohere2 MoE), and only the stream's end-of-output fallback kept the published reading.
Reasoning that never closes is now read to the end of output as reasoning, with no content and no
calls, and the grammar admits that end as its last alternative, so no text follows it. Where content
may begin with the reasoning tag, or the turn needs a body after reasoning (DeepSeek reasoning the
model opens, LFM2, MiniCPM5, MiniMax-M3, Ministral 3, Cohere2 MoE, generic formats), that reading is
tried first. Kimi K3 already read and admitted it, and Functionary v3.2 and GigaChat v3 have no
reasoning. Chat turns, which have no grammar, still rely on the stream: it also keeps the published
reading when output ends between sections (after a closed GPT-OSS or Muse Glimmer analysis, after
Cohere2 MoE reasoning with no text) or inside constrained output a stop string cut short.

Patch 0038 completes the Jinja2 and HuggingFace `transformers` chat-template features missing from
upstream. It adds the standard global builtins (`dict`, `zip`, `enumerate`, `len`, `str`, `int`,
`float`, `bool`, `list`, `min`, `max`, `sum`, `abs`, `round`, `sorted`, `reversed`, `any`, `all`),
separates filter dispatch from member lookup on objects so filters such as `default` and `length`
never shadow dict keys like `param.default`, implements `tojson(sort_keys=...)`, `from_json`,
distinct `select`/`reject` vs `selectattr`/`rejectattr`, the `le` test, `is iterable` on dicts,
`sum`/`list`/`replace(..., count)`/`str.join`, dict/string/list methods (`update`, `pop`,
`setdefault`, `copy`, `clear`, `find`, `rfind`, `splitlines`, `removeprefix`, `removesuffix`,
`count`, tuple `startswith`/`endswith`, whitespace `split`/`rsplit`, negative string indexing,
`extend`, `insert`, `remove`, `index`), `{% do ... %}` (`jinja2.ext.do`), and `{% for ch in str %}`.

Patch 0039 closes an open tag-based reasoning block in the differential autoparser when
`enable_thinking` is explicitly false. Templates that unconditionally open a reasoning tag in
`add_generation_prompt` without inspecting `enable_thinking` (such as GLM-5.3-Flash, which always
ends with `<|assistant|><think>` while rendering non-thinking history turns as `<think></think>`)
now append the closing reasoning tag (`</think>`) to `prompt` and `generation_prompt` when
`enable_thinking` is false. When `enable_thinking` is false and the reasoning block is already
closed in `generation_prompt`, the parser matches the entire closed prefix literally with reasoning
extraction disabled so no whitespace inside the empty block leaks into `reasoning_content` and
constrained grammars begin directly after the closed block. The generic autoparser declares
`enable_thinking` in `handler_context_variables` so pruned and unpruned reasoning discovery agree.

Patch 0040 brings the same thinking-disabled behavior to the Qwen3-Coder (used by LFM3, Qwen3.5,
Qwen3.6, and Nemotron) and LFM2 specialized handlers. In `qwen3-coder.cpp`, an unclosed `<think>`
left at the end of `generation_prompt` when `enable_thinking` is false is closed with `</think>`,
`thinking_opened` checks for an unclosed `<think>` rather than any `<think>` substring (which
previously misfired on closed `<think></think>` prefixes), and when `enable_thinking` is false with
a closed `<think>...</think>` prefix, both `qwen3-coder.cpp` and `lfm2.cpp` match the closed
`generation_prompt` literally with reasoning extraction disabled so plain text, tool-call, and
JSON-schema replies start directly after the closed block with zero `<think>` rules in the grammar.
`specialized_handler::qwen3_coder` declares `enable_thinking` in `handler_context_variables` so
pruned and unpruned reasoning discovery agree.

Patch 0041 ports Qwen4's chat format from upstream llama.cpp PR #33626 to `qwen3-coder.cpp`:
`<|im_start|>tool\n` is recognized as a tool-turn delimiter, and assistant continuations detect
Qwen4's compact `<think>...</think>` layout (no newlines around the tags) by probing
`enable_thinking = false` only when `inputs.has_continuation()` is set.

Patch 0042 hardens the vendored Jinja lexer, parser, runtime, and value operations against
denial-of-service crashes from crafted `tokenizer.chat_template` strings (#482): enforces a
128-level recursion limit (`JINJA_RECURSIVE_LIMIT`) across parser descent, left-leaning AST
chains, runtime execution (including recursive macros and `{% call %}`/`caller()`), string
gathering, JSON serialization, `from_json`, string/repr conversion, hashing/equality, and stats
marking; guards integer division/modulo by zero (`is divisibleby`, `/`, `%`), `INT64_MIN % -1`,
and signed integer overflow traps (`-`, `abs`, `slice`, `range`, float-to-int conversions);
replaces `assert()` in AST node validation (`chk_type` and `mk_stmt`) with catchable exceptions;
adds iterative O(1)-stack `value_t` destruction for deeply nested values; and bounds per-render
execution steps, output bytes, `tojson`/`indent` widths, and collection sizes (with tighter
budgets during `caps_get` model-inspection probes).

Patch 0043 makes reasoning-and-content tool preambles unambiguous across the differential autoparser
and the Ministral 3, MiniMax-M3, and DeepSeek specialized handlers (#512). When a tool has a
recursive schema (such as `"arguments": {"type": "object"}`), an optional reasoning block followed by
unguarded `until(tool_marker)` lets content without reasoning begin with the reasoning opener and
overrun unclosed or closed reasoning in GBNF, degrading the grammar to character-level Earley rules
that can exceed llguidance's item limit over large vocabularies (e.g. GLM-5.3-Flash). When the
generation prompt already leaves the reasoning opener unclosed (or the format is delimiter-only with
no opening tag), closed reasoning is now mandatory before content and tool calls; when the model
chooses whether to open reasoning, unwrapped content on the no-reasoning path is guarded with
`unopened_text_grammar` and tool turns join directly without inserting leading `space` before the
reasoning/content choice. `unopened_text_grammar` now decodes UTF-8 codepoints instead of raw bytes
so multi-byte delimiters (such as DeepSeek's `<｜DSML｜...>`) emit valid Unicode GBNF character
classes.

Patch 0044 preserves typed `media_marker` content parts for the Inkling 2 specialized handler in
`common/chat.cpp` (`render_message_to_json` / `msg_to_json_preserving_media`) instead of flattening
them into plain strings, and deletes the string-splitting fallback in `common/parsers/inkling2.cpp`
that hijacked plain user text containing literal `<|content_image|><|unused_200054|><|end_message|>`
into `{"type": "image"}` (#520). When typed `media_marker` parts carry custom out-of-band sentinels,
`inkling2.cpp` masks literal image placeholders inside text/tool strings across template rendering,
substitutes each template-emitted image placeholder with its sentinel in prompt order, and unmasks
literal text verbatim.

Patch 0045 composes `response_format` (`json_schema` and `json_object`) with `tools` across all 17
C++ format builders (the 16 specialized handlers and the generic differential autoparser) (#644).
Under `tool_choice == NONE` (or without tools), turns remain `reasoning? + response_format`; under
`tool_choice == REQUIRED`, turns require `reasoning? + tool_calls(1+)` with no `response_format`,
free-text preamble, or unclosed reasoning (and the autoparser leaves `grammar` empty instead of
falling back to a `response_format`-only grammar when the template lacks tool support); under
`tool_choice == AUTO` with a JSON output schema, turns compose `reasoning? + (tool_calls(1+) |
response_format)` with no free-text preamble or unclosed reasoning, preserving zero character
lexemes and monotonic byte-by-byte streaming. It adds standalone and composed `response_format`
support to the five handlers that previously lacked it (`muse-glimmer.cpp`, `kimi-k2.cpp`,
`kimi-k3.cpp`, `functionary-v3-2.cpp`, `gigachat-v3.cpp`), standardizes `has_json_schema(inputs)`
in `common/parsers/parsers.h` so empty `{}` schemas are handled uniformly, fences the
`response_format` branch for bare-JSON `JSON_NATIVE` autoparser templates (`trigger_marker.empty()`)
to eliminate GBNF overlap and streaming retraction, omits redundant leading `space` in
`standard_json_tools` when `section_start` is empty and redundant adjacent `space`/recipient
wildcards in `muse-glimmer.cpp`, aligns Gemma 4's `REQUIRED` PEG parser with its GBNF, and gates
DeepSeek V4/V4.1 `response_format` Jinja context injection on `!require_tools`.

Patch 0046 removes redundant trailing/surrounding `space` around greedy `until`/`until_one_of`
scanners in `qwen3-coder.cpp`, `deepseek.cpp`, `gigachat-v3.cpp`, and `minicpm5.cpp`, and filters
subsumed superstring delimiters in `gbnf_excluding_grammar` (`common/peg-parser.cpp`). Appending
`space` after a scanner that already matches all whitespace (or keeping a superstring delimiter
starting with `\n\n` alongside its suffix) creates an ambiguous whitespace DFA state that defeats
llguidance's `bias_cache` and `SlicedBiasComputer` on every whitespace/content transition.

Patch 0047 adds Mistral 5 ("NemoChonk", Tekken v15) detection, `enable_thinking: false` handling,
and media-marker masking in `common/chat.cpp` and `common/parsers/ministral3.cpp`. Templates
carrying `[MODEL_SETTINGS]` and `[CALL_ID]` route through the Ministral 3 parser with
`MODEL_SETTINGS` JSON-schema injection, closed-prefix `[THINK][/THINK]` prefill with reasoning
extraction disabled when `enable_thinking` is explicitly `false`, and recursive key+value `[IMG]`
masking across `messages`, `tools`, `additional_context`, and `extra_context` with exact
placeholder-count verification so literal `[IMG]` text inside user messages or `json_schema`
definitions cannot collide with typed image placeholders.

Patch 0048 writes a float as Python does, as upstream's `77390baa1` and `ad10e73c0` (llama.cpp PRs
#30362 and #33820) do: the shortest digits that read back as the same value, with `.0` on a whole
number, in `tojson`, the `string` filter, `{{ x }}`, `~` and `join`. The extracted revision wrote six
significant digits in `tojson` and `string` (`126.9779692` became `126.978`, `1234567.89` became
`1.23457e+06`, `2.0` became `2`) and six decimals in output (`1.5e-07` became `0.0`), so a float in
a tool definition or in the arguments of a tool call in the history reached the model as another
number.

Patch 0049 updates `common/parsers/muse-glimmer.cpp` for Muse Glimmer 1.5. Its template introduces
a `to=commentary<|message|>...<|eom|>` recipient for user-visible intermediate updates before or
between tool calls (parsed as `content` alongside `to=self` reasoning, admitted in the tool
grammar, and excluded from tool grammar triggers alongside `self` and `user`), and replaces
`reasoning_strength` with a closed `reasoning_effort` domain (`low`, `medium`, `high`, `xhigh`)
that rejects `"none"`, so disabling reasoning on a template reading `reasoning_effort` passes
`"low"` instead of `reasoning_strength="none"` while still opening ` to=user<|message|>` when no
tools are callable.

Patch 0050 lists `enable_thinking` among the Ministral 3 handler's context variables beside
`reasoning_effort`. Patch 0047 handles `enable_thinking: false` in the handler, not in the template,
so reasoning inspection never probed the switch on a template such as Mistral 5's, and a request
to disable reasoning was refused as unsupported.

Patch 0053 makes the Gemma 4 tool grammar enforce a string argument's `format` (`date`, `time`,
`date-time`, `uuid`) and `pattern`. Gemma 4 writes strings unescaped between `<|"|>` delimiters, so
the pattern translation takes the spelling of characters as a parameter: JSON text as before, or the
value itself. A pattern that admits every character of the delimiter could admit the delimiter, and
stays loosened and recorded as before.

Patch 0051 implements `map` with a filter name, as upstream's `59695669f` (llama.cpp PR #24033)
does: `types | map('upper')` applies the named filter to each item, with the arguments after the
name as the filter's own. The extracted revision implemented only `map(attribute=...)` and refused
the filter form (`map: filter-mapping not implemented`), so a template using it did not render.
Gemma 4's writes the item types of an array parameter with `map('upper')` when a tool lists several
(`"items": {"type": ["string", "null"]}`), and every request carrying such a tool failed. The
keyword-argument validation the same upstream commit adds to other filters is not ported.

Patch 0052 makes `trim`, `strip`, `lstrip` and `rstrip` remove Unicode whitespace and read the
characters to remove as code points, as upstream's `b9073e548` (llama.cpp PR #33461) does. The
extracted revision tested each byte with `isspace`, so a template that trims message text kept an
ideographic space (U+3000), a no-break space (U+00A0) or a line separator (U+2028) at the edge of a
message where Jinja2 removes it, and `strip` with a multi-byte character removed bytes that other
characters share and left text that is not UTF-8. Whitespace is what Python's `str.isspace`
accepts. The `chars=none` handling and argument validation the same upstream commit adds in
`common/jinja/value.cpp` are not ported.

Patch 0054 ports llama.cpp `5de733437bc5` to the extracted parsers, including the local
Ergo and Inkling variants. PEG rule names use tool and parameter indices because sanitizing
names such as `list-databases` and `list_databases` gives the same identifier. The grammar
still matches the original names in calls.

Patch 0055 hardens `_raw_pattern_text` (Patch 0053) and `foreach_function` (Patch 0054): `_raw_pattern_text`
escapes ASCII DEL (`0x7F`) in double-quoted GBNF literals and catches `unsupported_pattern` / `invalid_pattern`
to return `std::nullopt` rather than throwing out of Gemma 4 grammar construction, and `foreach_function`
returns early when `tools` is not a JSON array instead of indexing a non-array JSON value.

Patch 0056 scales the Jinja execution step budget (`exec_state::scale_step_budget`) from the
2,000,000 base limit up to a 100,000,000 hard ceiling based on input array length and total JSON
nodes via `global_from_json` (#873, #878), so templates with quadratic message/tool scans (Muse
Glimmer 1.5, Inkling 2, DeepSeek V3.2, Gemma 4) render long agent tool-call histories cleanly while
empty/small inputs remain tightly bounded at 2M, capability probes stay pinned at 200K via
`set_fixed_max_steps`, and runaway loops still hit the safety ceiling cleanly. It also routes
`range()` through `exec_state::check_step` and streamlines `for_statement::execute_impl` to avoid
per-loop environment map copies, per-item `std::function` closures, and eager 9-key `loop` object
allocations unless `loop` is read.

Patch 0057 adds a shared `common_chat_peg_builder::stray_reasoning_close` combinator
(`gbnf(optional(space() + literal(trimmed) + space()), "")`) and threads it across all
thinking-capable parsers (`chat-auto-parser-generator.cpp`, `qwen3-coder.cpp`, `ergo.cpp`,
`ministral3.cpp`, `lfm2.cpp`, `minicpm5.cpp`, `deepseek.cpp`, `gemma4.cpp`, `minimax-m3.cpp`,
`kimi-k2.cpp`) so that when `enable_thinking` is explicitly `false` (and not continuing an
existing message), an optional stray leading closing tag (such as `</think>`, `[/THINK]`,
`<ctrl2>`, `</mm:think>`, `<channel|>`, or a template-specific tag like `<|end_of_thought|>`)
is cleanly consumed without leaking into `content` or `reasoning`, while remaining monotonic
across byte-by-byte streaming, emitting nothing in GBNF, and preserving normal leading
whitespace, mid-content literal mentions, and `enable_thinking: true` reasoning extraction.
It also includes `has_continuation` in `parser_cache_key` (`parsers.cpp`), detects bare
closing tags (such as Laguna's `<assistant></think>`) as `reasoning_closed_in_prefix` in the
generic autoparser, matches `data.generation_prompt` literally in `ministral3.cpp` when
`reasoning_closed_in_prefix` is set, and adds `reasoning_closed_in_prefix` handling to
`minicpm5.cpp` and `gemma4.cpp`.

Patch 0058 bounds cumulative non-trivial `common_chat_schema_builder::intersect` work in
`common/json-schema.cpp` (`MAX_INTERSECT_STEPS = 1024`, `MAX_INTERSECT_BRANCHES = 64`) and
guards `anyOf` distribution before cloning children past the budget (#892). Pathological
`allOf` × `anyOf` products and diamond `$ref` DAGs record an `allOf` `REASON_UNENFORCED`
relaxation and soundly keep one side (a superset of the intersection) instead of expanding
exponentially in memory or emitting multi-megabyte GBNFs.

Patch 0059 gates `stray_reasoning_close` strictly on `reasoning_closed_in_prefix && extract_reasoning`
in `lfm2.cpp`, `kimi-k2.cpp`, `qwen3-coder.cpp`, and `chat-auto-parser-generator.cpp` (adding
`reasoning_closed_in_prefix` / `parse_reasoning` handling to `kimi-k2.cpp` and removing the unused
`thinking_opened` local in `lfm2.cpp`), matching `ergo.cpp`, `gemma4.cpp`, `minicpm5.cpp`, and
`ministral3.cpp`. Templates that ignore `enable_thinking` and leave `<think>` to the model (such as
`LFM2.5-1.2B-Thinking` and `Kimi-K2-Thinking`) no longer mutate the compiled parser on
`enable_thinking: false` (#918).

Patch 0060 aligns `parse_class` in `common/json-schema-to-grammar.cpp` with ECMA-262 Annex B
`CharacterRangeOrUnion` when `-` is adjacent to a character class shorthand escape (`\d`, `\w`,
`\s`) so native GBNF grammar construction agrees with `inference/engine/chat/src/schema.rs` (#920).
When a class shorthand escape is followed by `-` and another atom before `]`, `parse_class` now
consumes `-` and the right atom as literal union members rather than letting the right atom start a
subsequent range (such as `[\d-a-f]` or `[\w--f]`), and when a single atom is followed by `-` and a
class shorthand escape (such as `[a-\d]` or `[0-\d]`), it emits both operands and literal `-` as
union members instead of throwing `Unsupported`.

Patch 0061 adds `parse_numeric_negation_expression` to `common/jinja/parser.cpp` so unary `-` is
accepted at the start of any operand expression, including when the lexer classifies `-` after a
keyword such as `else` or `not` as `additive_binary_operator` (as in NemoChonk's
`... if condition else -1`) (#955). It reuses the existing `unary_expression` numeric negation
evaluator and `depth_guard`.

Patch 0062 gates synthetic `[THINK][/THINK]` prefix closing in `common/parsers/ministral3.cpp` on
`!is_v15` so Mistral v15 (NemoChonk) templates — whose `[MODEL_SETTINGS]` block declares an explicit
closed `reasoning_effort` domain (`low`, `high`, `max`) without a disabled mode — no longer
synthesize a fake `enable_thinking: false` `[THINK][/THINK]` prefill or mutate the compiled parser
when `enable_thinking` is false, while older Ministral 3 templates (`!is_v15`) keep their existing
behavior.

Patch 0063 collapses `KIND_ANY_OF` directly to `KIND_ANY` in `common_chat_schema_builder::settle()`
(`common/json-schema.cpp`) whenever any settled alternative is `KIND_ANY` (`ANY ∪ X = ANY`),
avoiding redundant overlapping `value | null` GBNF alternations for unconstrained optional schemas
such as `{"anyOf": [{}, {"type": "null"}]}` (#996).

Patch 0064 makes a Gemma 4 reply constrained by a JSON schema or a required call start directly after
the thought its generation prompt closes. Patch 0057 matched the closed prefix as the start of the
reply and left the optional thought after it, so with `enable_thinking: false` the grammar admitted a
second, unconstrained thought. The parser and the grammar now read none there.

Patch 0065 gives each definition a `$ref` names its own grammar rule. The converter named the rule
by the reference's text and reused any rule of that name, but one converter serves every tool of a
request, and a `$defs` name is only unique in its own schema: of two tools that each define
`#/$defs/Item`, one was held to the other's arguments. Within one schema, names that differ only in
characters a rule name cannot hold (`天气` and `城市`, `A_B` and `A B`) collided the same way.
Equivalent definitions still share their rules: those that write the same grammar and whose
references lead to equivalent definitions, also when they refer to themselves or to each other.

To refresh the extraction, use the provenance record and patch series in a maintainer workflow,
then check in the resulting patched sources. Source preparation is deliberately not part of a
consumer build.
