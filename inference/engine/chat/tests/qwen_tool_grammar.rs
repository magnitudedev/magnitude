//! Qwen4 / Qwen3-Coder tool-calling grammars for OpenCode-sized toolsets with
//! nested and recursive schemas must compile in bounded time and memory and
//! enforce valid and invalid tool calls accurately.
mod support;

use magnitude_chat::{
    ByteBpeTokenizer, ChatRequest, Event, FinishReason, OutputToken, PreparedChat, ReasoningIntent,
    SpecialTokens, TemplateBundle, TemplateSelection, TokenChatStream, TokenId, ToolChoice,
};
use magnitude_generation::Constraint;
use magnitude_grammar::{CacheLimits, Grammar, GrammarConstraint, TokenTable, Vocabulary};
use serde_json::{json, Value};
use std::{collections::BTreeSet, sync::Arc};
use support::{byte_tokenizer, vocabulary};

const QWEN4: &str = include_str!("../../templates/tests/assets/qwen4-35b-a3b.jinja");

/// Realistic OpenCode-sized toolset (18 tools) with nested/recursive object
/// and array schemas and 1-4 required parameters per tool.
const OPENCODE_TOOLS_JSON: &str = r#"[
  {
    "name": "bash",
    "parameters": {
      "type": "object",
      "properties": {
        "command": {"type": "string"},
        "description": {"type": "string"},
        "timeout": {"type": "integer"},
        "workdir": {"type": "string"}
      },
      "required": ["command", "description"],
      "additionalProperties": false
    }
  },
  {
    "name": "read",
    "parameters": {
      "type": "object",
      "properties": {
        "filePath": {"type": "string"},
        "offset": {"type": "integer"},
        "limit": {"type": "integer"}
      },
      "required": ["filePath"],
      "additionalProperties": false
    }
  },
  {
    "name": "write",
    "parameters": {
      "type": "object",
      "properties": {
        "filePath": {"type": "string"},
        "content": {"type": "string"}
      },
      "required": ["filePath", "content"],
      "additionalProperties": false
    }
  },
  {
    "name": "edit",
    "parameters": {
      "type": "object",
      "properties": {
        "filePath": {"type": "string"},
        "oldString": {"type": "string"},
        "newString": {"type": "string"},
        "replaceAll": {"type": "boolean"}
      },
      "required": ["filePath", "oldString", "newString"],
      "additionalProperties": false
    }
  },
  {
    "name": "grep",
    "parameters": {
      "type": "object",
      "properties": {
        "pattern": {"type": "string"},
        "path": {"type": "string"},
        "include": {"type": "string"}
      },
      "required": ["pattern"],
      "additionalProperties": false
    }
  },
  {
    "name": "glob",
    "parameters": {
      "type": "object",
      "properties": {
        "pattern": {"type": "string"},
        "path": {"type": "string"}
      },
      "required": ["pattern"],
      "additionalProperties": false
    }
  },
  {
    "name": "webfetch",
    "parameters": {
      "type": "object",
      "properties": {
        "url": {"type": "string"},
        "format": {"type": "string", "enum": ["markdown", "text", "html"]},
        "timeout": {"type": "integer"}
      },
      "required": ["url", "format"],
      "additionalProperties": false
    }
  },
  {
    "name": "todowrite",
    "parameters": {
      "type": "object",
      "properties": {
        "todos": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "id": {"type": "string"},
              "content": {"type": "string"},
              "status": {"type": "string", "enum": ["pending", "in_progress", "completed", "cancelled"]},
              "priority": {"type": "string", "enum": ["high", "medium", "low"]}
            },
            "required": ["id", "content", "status", "priority"],
            "additionalProperties": false
          }
        }
      },
      "required": ["todos"],
      "additionalProperties": false
    }
  },
  {
    "name": "question",
    "parameters": {
      "type": "object",
      "properties": {
        "questions": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "question": {"type": "string"},
              "header": {"type": "string"},
              "options": {
                "type": "array",
                "items": {
                  "type": "object",
                  "properties": {
                    "label": {"type": "string"},
                    "description": {"type": "string"}
                  },
                  "required": ["label", "description"],
                  "additionalProperties": false
                }
              },
              "multiple": {"type": "boolean"}
            },
            "required": ["question", "header", "options"],
            "additionalProperties": false
          }
        }
      },
      "required": ["questions"],
      "additionalProperties": false
    }
  },
  {
    "name": "task",
    "parameters": {
      "type": "object",
      "properties": {
        "description": {"type": "string"},
        "prompt": {"type": "string"},
        "subagent_type": {"type": "string"},
        "task_id": {"type": "string"},
        "command": {"type": "string"}
      },
      "required": ["description", "prompt", "subagent_type"],
      "additionalProperties": false
    }
  },
  {
    "name": "searxng",
    "parameters": {
      "type": "object",
      "properties": {
        "query": {"type": "string"},
        "categories": {"type": "array", "items": {"type": "string"}},
        "engines": {"type": "array", "items": {"type": "string"}},
        "language": {"type": "string"},
        "pageno": {"type": "integer"},
        "time_range": {"type": "string", "enum": ["day", "month", "year"]}
      },
      "required": ["query"],
      "additionalProperties": false
    }
  },
  {
    "name": "apply_patch",
    "parameters": {
      "type": "object",
      "properties": {
        "patchText": {"type": "string"}
      },
      "required": ["patchText"],
      "additionalProperties": false
    }
  },
  {
    "name": "lsp",
    "parameters": {
      "type": "object",
      "properties": {
        "operation": {
          "type": "string",
          "enum": [
            "goToDefinition",
            "findReferences",
            "hover",
            "documentSymbol",
            "workspaceSymbol",
            "goToImplementation"
          ]
        },
        "filePath": {"type": "string"},
        "line": {"type": "integer"},
        "character": {"type": "integer"}
      },
      "required": ["operation", "filePath", "line", "character"],
      "additionalProperties": false
    }
  },
  {
    "name": "batch",
    "parameters": {
      "type": "object",
      "properties": {
        "tool_calls": {
          "type": "array",
          "items": {
            "type": "object",
            "properties": {
              "tool": {"type": "string"},
              "parameters": {"type": "object"}
            },
            "required": ["tool", "parameters"],
            "additionalProperties": false
          }
        }
      },
      "required": ["tool_calls"],
      "additionalProperties": false
    }
  },
  {
    "name": "skill",
    "parameters": {
      "type": "object",
      "properties": {
        "name": {"type": "string"}
      },
      "required": ["name"],
      "additionalProperties": false
    }
  },
  {
    "name": "websearch",
    "parameters": {
      "type": "object",
      "properties": {
        "query": {"type": "string"},
        "numResults": {"type": "integer"},
        "livecrawl": {"type": "string", "enum": ["fallback", "preferred"]},
        "type": {"type": "string", "enum": ["auto", "fast", "deep"]},
        "contextMaxCharacters": {"type": "integer"}
      },
      "required": ["query"],
      "additionalProperties": false
    }
  },
  {
    "name": "codesearch",
    "parameters": {
      "type": "object",
      "properties": {
        "query": {"type": "string"},
        "tokensNum": {"type": "integer"}
      },
      "required": ["query"],
      "additionalProperties": false
    }
  },
  {
    "name": "mcp_query",
    "parameters": {
      "type": "object",
      "properties": {
        "action": {"type": "string", "enum": ["get", "list", "mutate"]},
        "resource": {"type": "string"},
        "filter": {"type": "object"},
        "options": {
          "type": "object",
          "properties": {
            "tags": {"type": "array", "items": {"type": "string"}},
            "extra": {}
          }
        }
      },
      "required": ["action", "resource", "filter"],
      "additionalProperties": false
    }
  }
]"#;

fn qwen4() -> TemplateBundle {
    support::bundle(QWEN4, "<|endoftext|>", "<|im_end|>")
}

fn tool(name: &str, parameters: Value) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": name,
            "description": format!("Tool {name}"),
            "parameters": parameters,
        }
    })
}

fn opencode_tools() -> Vec<Value> {
    let entries: Vec<Value> = serde_json::from_str(OPENCODE_TOOLS_JSON).unwrap();
    entries
        .into_iter()
        .map(|entry| {
            let name = entry["name"].as_str().unwrap().to_owned();
            tool(&name, entry["parameters"].clone())
        })
        .collect()
}

#[test]
fn qwen4_opencode_toolset_compiles_bounded_and_enforces_calls() {
    let tokenizer = byte_tokenizer("<|im_end|>");
    let bundle = qwen4();
    let mut request = ChatRequest::new(
        vec![json!({"role": "user", "content": "Inspect the repo and run tests."})],
        946684800,
    );
    request.tools = opencode_tools();
    request.tool_choice = ToolChoice::Auto;
    request.parallel_tool_calls = true;

    let prepared =
        PreparedChat::prepare(&bundle, &tokenizer, &request, &TemplateSelection::default())
            .unwrap();
    let report = &prepared.constraint().expect("tools produce a constraint").report;
    assert_eq!(report.character_lexemes, 0, "{report:?}");
    assert_eq!(report.exhausted_questions, 0, "{report:?}");

    let plan = prepared.input().constraint.as_ref().unwrap();
    let mut vocab = vocabulary(&tokenizer);
    let mut accepts = |output: &str| {
        let state = vocab.bind(&plan.grammar, &plan.prefix).unwrap();
        let mut tokens = tokenizer.encode(output, SpecialTokens::Recognize).unwrap();
        tokens.push(TokenId(256));
        state.advance(&tokens).is_ok()
    };

    // Valid plain text after reasoning.
    assert!(accepts("Let me answer directly.</think>All set."));

    // Valid single tool call with any-order required parameters.
    assert!(accepts(
        "Need to edit file.</think><tool_call>\n<function=edit>\n<parameter=newString>\nb\n</parameter>\n<parameter=filePath>\nsrc/lib.rs\n</parameter>\n<parameter=oldString>\na\n</parameter>\n</function>\n</tool_call>"
    ));

    // Valid parallel tool calls including nested recursive JSON object parameter.
    assert!(accepts(
        "Batching.</think><tool_call>\n<function=batch>\n<parameter=tool_calls>\n[{\"tool\":\"read\",\"parameters\":{\"filePath\":\"a.rs\",\"nested\":{\"k\":[1,true,null]}}}]\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=read>\n<parameter=filePath>\nCargo.toml\n</parameter>\n</function>\n</tool_call>"
    ));

    // Invalid: unknown tool name must be rejected.
    assert!(!accepts(
        "Trying unknown.</think><tool_call>\n<function=nonexistent>\n<parameter=x>\n1\n</parameter>\n</function>\n</tool_call>"
    ));

    // Invalid: missing required parameter must be rejected.
    assert!(!accepts(
        "Missing param.</think><tool_call>\n<function=edit>\n<parameter=filePath>\nsrc/lib.rs\n</parameter>\n</function>\n</tool_call>"
    ));
}

/// Regression test for Issue #374: adding multiple high-arity (6 required
/// parameters, including recursive free-form schemas) tools forces unflattening
/// of the any-order parameter lattice and previously triggered an unbounded
/// Cartesian product OOM in `certify::simultaneity()` and fuel exhaustion in
/// `Plan::build()`. Compilation must stay bounded in time and memory and fall
/// back cleanly to a lexical grammar.
#[test]
fn qwen4_heavy_recursive_lattice_toolset_stays_bounded() {
    let tokenizer = byte_tokenizer("<|im_end|>");
    let bundle = qwen4();
    let mut heavy = opencode_tools();
    let workflow_schema: Value = serde_json::from_str(
        r#"{
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["create", "update", "delete", "query"]},
                "workspace": {"type": "string"},
                "target": {"type": "string"},
                "config": {"type": "object"},
                "payload": {},
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "key": {"type": "string"},
                            "value": {}
                        },
                        "required": ["key"]
                    }
                },
                "dryRun": {"type": "boolean"}
            },
            "required": ["action", "workspace", "target", "config", "payload", "items"]
        }"#,
    )
    .unwrap();
    for i in 0..2 {
        heavy.push(tool(&format!("mcp_workflow_{i}"), workflow_schema.clone()));
    }
    let mut request = ChatRequest::new(
        vec![json!({"role": "user", "content": "Run workflow."})],
        946684800,
    );
    request.tools = heavy;
    request.tool_choice = ToolChoice::Auto;
    request.parallel_tool_calls = true;

    let prepared =
        PreparedChat::prepare(&bundle, &tokenizer, &request, &TemplateSelection::default())
            .unwrap();
    let report = &prepared.constraint().expect("tools produce a constraint").report;
    assert_eq!(report.character_lexemes, 0, "{report:?}");
    assert_eq!(report.exhausted_questions, 0, "{report:?}");

    let plan = prepared.input().constraint.as_ref().unwrap();
    let mut vocab = vocabulary(&tokenizer);
    let mut accepts = |output: &str| {
        let state = vocab.bind(&plan.grammar, &plan.prefix).unwrap();
        let mut tokens = tokenizer.encode(output, SpecialTokens::Recognize).unwrap();
        tokens.push(TokenId(256));
        state.advance(&tokens).is_ok()
    };
    assert!(accepts(
        "Running.</think><tool_call>\n<function=mcp_workflow_0>\n<parameter=action>\ncreate\n</parameter>\n<parameter=workspace>\nmain\n</parameter>\n<parameter=target>\napp\n</parameter>\n<parameter=config>\n{\"a\":1}\n</parameter>\n<parameter=payload>\n[1,{\"b\":true}]\n</parameter>\n<parameter=items>\n[{\"key\":\"k\",\"value\":null}]\n</parameter>\n</function>\n</tool_call>"
    ));
    assert!(!accepts(
        "Bad enum.</think><tool_call>\n<function=mcp_workflow_0>\n<parameter=action>\ninvalid\n</parameter>\n<parameter=workspace>\nmain\n</parameter>\n<parameter=target>\napp\n</parameter>\n<parameter=config>\n{}\n</parameter>\n<parameter=payload>\n{}\n</parameter>\n<parameter=items>\n[]\n</parameter>\n</function>\n</tool_call>"
    ));
}

/// 4-tool set matching the Qwen4 tool-grammar benchmark (all regular schemas,
/// so the whole completion grammar compiles to a single terminal lexeme).
fn four_regular_tools() -> Vec<Value> {
    vec![
        tool(
            "read_file",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"}
                },
                "required": ["path"]
            }),
        ),
        tool(
            "write_file",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["path", "content"]
            }),
        ),
        tool(
            "edit_file",
            json!({
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"}
                },
                "required": ["path", "old_text", "new_text"]
            }),
        ),
        tool(
            "bash",
            json!({
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                    "timeout": {"type": "integer"}
                },
                "required": ["command"]
            }),
        ),
    ]
}

/// BPE-like vocabulary (2,000+ multi-byte tokens plus all 256 raw bytes and
/// chat tags) so full-trie fallback (>4,000 nodes) is sharply separated from
/// sliced mask computation (<400 nodes) and bias-cache hits (0 nodes).
struct BpeLikeTable {
    bytes: Vec<Vec<u8>>,
    stops: BTreeSet<TokenId>,
}

impl BpeLikeTable {
    fn new() -> Arc<Self> {
        let mut bytes: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
        for extra in [
            b"<|im_start|>".as_slice(),
            b"assistant\n",
            b"<think>",
            b"</think>",
            b"<tool_call>",
            b"</tool_call>",
            b"\n\n",
            b"\n  ",
            b"\n    ",
            b"\n        ",
            b"    ",
            b"def ",
            b"merge_sort",
            b"return ",
            b"while ",
            b"if ",
            b"  \"name\": ",
            b"  \"year\": ",
            b"  },\n  {\n",
            b"\"Python\"",
        ] {
            bytes.push(extra.to_vec());
        }
        for i in 0..2000u32 {
            bytes.push(format!(" tok{i}").into_bytes());
        }
        let stop = TokenId(bytes.len() as u32);
        bytes.push(b"<|im_end|>".to_vec());
        Arc::new(Self {
            bytes,
            stops: BTreeSet::from([stop]),
        })
    }

    /// Greedy longest-match encoding into multi-byte tokens (with single-byte fallback)
    /// so tests exercise realistic multi-byte whitespace/code/tag tokens.
    fn greedy_encode(&self, text: &str) -> Vec<TokenId> {
        let raw = text.as_bytes();
        let mut out = Vec::new();
        let mut pos = 0;
        while pos < raw.len() {
            let mut best = (TokenId(raw[pos] as u32), 1usize);
            for (id, tok) in self.bytes.iter().enumerate() {
                if self.stops.contains(&TokenId(id as u32)) {
                    continue;
                }
                if tok.len() > best.1 && raw[pos..].starts_with(tok) {
                    best = (TokenId(id as u32), tok.len());
                }
            }
            out.push(best.0);
            pos += best.1;
        }
        out
    }

    fn stop_token(&self) -> TokenId {
        *self.stops.iter().next().unwrap()
    }
}

fn decode_byte_tokens(tokens: &[TokenId]) -> String {
    String::from_utf8(tokens.iter().map(|t| t.0 as u8).collect()).unwrap()
}

fn bind_bpe_constraint(
    bpe_table: &Arc<BpeLikeTable>,
    grammar: &Grammar,
    prefix: &str,
) -> GrammarConstraint {
    let mut bpe_vocab = Vocabulary::new(
        bpe_table.clone(),
        bpe_table.len(),
        CacheLimits {
            entries: 0,
            bytes: 0,
        },
    )
    .unwrap();
    let bpe_prefix = bpe_table.greedy_encode(prefix);
    bpe_vocab.bind(grammar, &bpe_prefix).unwrap()
}

impl TokenTable for BpeLikeTable {
    fn len(&self) -> usize {
        self.bytes.len()
    }
    fn bytes(&self, token: TokenId) -> Option<&[u8]> {
        self.bytes.get(token.0 as usize).map(Vec::as_slice)
    }
    fn stop_tokens(&self) -> &BTreeSet<TokenId> {
        &self.stops
    }
    fn is_special(&self, token: TokenId) -> bool {
        self.bytes(token)
            .is_some_and(|text| text.len() > 1 && text.starts_with(b"<") && text.ends_with(b">"))
    }
    fn encode(&self, text: &str) -> Result<Vec<TokenId>, String> {
        Ok(self.greedy_encode(text))
    }
}

/// reasoning=low + tool_choice=auto (both regular 4-tool and recursive OpenCode toolsets):
/// After `</think>`, Python code with newlines, indentation, and `<` must NEVER fall back
/// to full-trie walks on whitespace or normal code tokens, and whitespace<->code transitions
/// must hit llguidance's bias_cache.
#[test]
fn qwen4_reasoning_low_auto_tools_avoid_full_trie_walks() {
    let byte_tok = byte_tokenizer("<|im_end|>");
    let bpe_table = BpeLikeTable::new();
    let bundle = qwen4();

    let python_after_think = "\n\ndef merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    left = merge_sort(arr[:mid])\n    right = merge_sort(arr[mid:])\n    out = []\n    i = j = 0\n    while i < len(left) and j < len(right):\n        if left[i] <= right[j]:\n            out.append(left[i])\n            i += 1\n        else:\n            out.append(right[j])\n            j += 1\n    return out + left[i:] + right[j:]\n";
    let full_python_output = format!("Quick plan.\n</think>{python_after_think}");

    for (label, tools) in [
        ("four_regular_tools", four_regular_tools()),
        ("opencode_recursive_tools", opencode_tools()),
    ] {
        let mut req = ChatRequest::new(
            vec![json!({"role": "user", "content": "Write merge sort in Python"})],
            946684800,
        );
        req.tools = tools;
        req.tool_choice = ToolChoice::Auto;
        req.parallel_tool_calls = true;
        req.reasoning = ReasoningIntent::Effort {
            effort: "low".into(),
        };

        let prepared =
            PreparedChat::prepare(&bundle, &byte_tok, &req, &TemplateSelection::default()).unwrap();
        let report = &prepared.constraint().unwrap().report;
        assert_eq!(report.character_lexemes, 0, "{label}: {report:?}");
        assert_eq!(report.exhausted_questions, 0, "{label}: {report:?}");

        let plan = prepared.input().constraint.as_ref().unwrap();
        let prefix_str = decode_byte_tokens(&plan.prefix);
        let mut state = bind_bpe_constraint(&bpe_table, &plan.grammar, &prefix_str);

        // Walk through reasoning and closing tag, then inspect every single step after `</think>`.
        let think_toks = bpe_table.greedy_encode("Quick plan.\n</think>");
        state = state.advance(&think_toks).unwrap();
        let _ = Constraint::mask(&state).unwrap();
        let after_think_stats = state.last_step_stats().unwrap();
        assert!(
            after_think_stats.slices_applied >= 1 && after_think_stats.trie_nodes_walked < 400,
            "{label}: first mask after </think> fell back to full trie: {after_think_stats:?}\nlark tail:\n{}",
            plan.grammar.lark().lines().rev().take(35).collect::<Vec<_>>().into_iter().rev().collect::<Vec<_>>().join("\n")
        );

        let body_toks = bpe_table.greedy_encode(python_after_think);
        let mut cache_hits = 0usize;
        let mut non_lt_steps = 0usize;
        for &tok in &body_toks {
            let tok_bytes = bpe_table.bytes(tok).unwrap();
            let ends_with_lt = tok_bytes.ends_with(b"<");
            state = state.advance(&[tok]).unwrap();
            let _ = Constraint::mask(&state).unwrap();
            let stats = state.last_step_stats().unwrap();
            if !ends_with_lt {
                non_lt_steps += 1;
                if stats.trie_nodes_walked == 0 {
                    cache_hits += 1;
                } else {
                    assert!(
                        stats.slices_applied >= 1 && stats.trie_nodes_walked < 400,
                        "{label}: full-trie fallback after token {:?}: {stats:?}",
                        String::from_utf8_lossy(tok_bytes)
                    );
                }
            }
        }
        assert!(
            cache_hits * 100 >= non_lt_steps * 85,
            "{label}: expected high bias_cache hit rate across Python whitespace/code transitions, got {cache_hits}/{non_lt_steps}"
        );
        // Must accept stop token at end of Python response.
        assert!(
            state.advance(&[bpe_table.stop_token()]).is_ok(),
            "{label}: rejected stop after Python"
        );

        // Verify parsed output splits reasoning & content cleanly.
        let (reasoning, content, calls) = parse_output(&prepared, &byte_tok, &full_python_output);
        assert_eq!(reasoning, "Quick plan.\n");
        assert!(content.starts_with("def merge_sort(arr):"), "{content:?}");
        assert!(calls.is_empty());
    }
}

/// reasoning=none + tool_choice=auto: pretty-printed JSON with frequent whitespace
/// tokens must NEVER fall back to full-trie walks and must hit bias_cache across all
/// whitespace transitions.
#[test]
fn qwen4_reasoning_none_auto_tools_hit_bias_cache_on_json() {
    let byte_tok = byte_tokenizer("<|im_end|>");
    let bpe_table = BpeLikeTable::new();
    let bundle = qwen4();

    let pretty_json = "[\n  {\n    \"name\": \"Python\",\n    \"year\": 1991\n  },\n  {\n    \"name\": \"Rust\",\n    \"year\": 2015\n  }\n]";
    let mut json_req = ChatRequest::new(
        vec![json!({"role": "user", "content": "Output a JSON array."})],
        946684800,
    );
    json_req.tools = four_regular_tools();
    json_req.tool_choice = ToolChoice::Auto;
    json_req.parallel_tool_calls = true;
    json_req.reasoning = ReasoningIntent::Disabled;

    let json_prepared =
        PreparedChat::prepare(&bundle, &byte_tok, &json_req, &TemplateSelection::default())
            .unwrap();
    let json_plan = json_prepared.input().constraint.as_ref().unwrap();
    let json_prefix_str = decode_byte_tokens(&json_plan.prefix);
    assert!(
        json_prefix_str.ends_with("<think></think>"),
        "expected closed empty think in prefix, got {json_prefix_str:?}"
    );
    let mut json_state = bind_bpe_constraint(&bpe_table, &json_plan.grammar, &json_prefix_str);
    let json_toks = bpe_table.greedy_encode(pretty_json);
    let mut json_cache_hits = 0usize;
    for &tok in &json_toks {
        json_state = json_state.advance(&[tok]).unwrap();
        let _ = Constraint::mask(&json_state).unwrap();
        let stats = json_state.last_step_stats().unwrap();
        if stats.trie_nodes_walked == 0 {
            json_cache_hits += 1;
        } else {
            assert!(
                stats.slices_applied >= 1 && stats.trie_nodes_walked < 400,
                "reasoning=none pretty JSON full-trie fallback after token {:?}: {stats:?}",
                String::from_utf8_lossy(bpe_table.bytes(tok).unwrap())
            );
        }
    }
    assert_eq!(
        json_cache_hits,
        json_toks.len(),
        "every token of pretty-printed JSON (no `<`) should hit bias_cache"
    );
    assert!(json_state.advance(&[bpe_table.stop_token()]).is_ok());
}

/// tool_choice=required (both reasoning=low and reasoning=none):
/// must reject free text before `<tool_call>`, accept valid calls, and parse them.
#[test]
fn qwen4_tool_choice_required_rejects_free_text_and_parses_calls() {
    let byte_tok = byte_tokenizer("<|im_end|>");
    let bundle = qwen4();

    for (reasoning, prefix_body, bad_body) in [
        (
            ReasoningIntent::Effort {
                effort: "low".into(),
            },
            "Calling bash.</think>\n<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>",
            "Calling bash.</think>I will run ls now.<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
        ),
        (
            ReasoningIntent::Disabled,
            "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n</function>\n</tool_call>",
            "Here you go:<tool_call>\n<function=bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
        ),
    ] {
        let mut req = ChatRequest::new(
            vec![json!({"role": "user", "content": "List files."})],
            946684800,
        );
        req.tools = four_regular_tools();
        req.tool_choice = ToolChoice::Required;
        req.reasoning = reasoning.clone();
        let prepared =
            PreparedChat::prepare(&bundle, &byte_tok, &req, &TemplateSelection::default()).unwrap();
        let plan = prepared.input().constraint.as_ref().unwrap();
        let mut vocab = vocabulary(&byte_tok);

        let mut good = byte_tok
            .encode(prefix_body, SpecialTokens::Recognize)
            .unwrap();
        good.push(TokenId(256));
        assert!(
            vocab.bind(&plan.grammar, &plan.prefix).unwrap().advance(&good).is_ok(),
            "required call rejected for {reasoning:?}"
        );

        let mut bad = byte_tok
            .encode(bad_body, SpecialTokens::Recognize)
            .unwrap();
        bad.push(TokenId(256));
        assert!(
            vocab.bind(&plan.grammar, &plan.prefix).unwrap().advance(&bad).is_err(),
            "required mode accepted free text before call for {reasoning:?}"
        );

        let (_, _, calls) = parse_output(&prepared, &byte_tok, prefix_body);
        assert_eq!(calls.len(), 1, "{reasoning:?}");
        assert_eq!(calls[0].0, "bash");
        assert_eq!(
            serde_json::from_str::<Value>(&calls[0].1).unwrap(),
            json!({"command": "ls -la"})
        );
    }
}

/// Verify `<parameter=content>` XML string argument (`write_file`) accepts
/// multi-line Python code, parses cleanly, and hits bias_cache on non-newline tokens.
#[test]
fn qwen4_xml_string_parameter_hits_bias_cache_and_parses_multiline_code() {
    let byte_tok = byte_tokenizer("<|im_end|>");
    let bpe_table = BpeLikeTable::new();
    let bundle = qwen4();

    let mut req = ChatRequest::new(
        vec![json!({"role": "user", "content": "Write merge_sort.py"})],
        946684800,
    );
    req.tools = four_regular_tools();
    req.tool_choice = ToolChoice::Auto;
    req.reasoning = ReasoningIntent::Effort {
        effort: "low".into(),
    };
    let prepared =
        PreparedChat::prepare(&bundle, &byte_tok, &req, &TemplateSelection::default()).unwrap();
    let plan = prepared.input().constraint.as_ref().unwrap();
    let prefix_str = decode_byte_tokens(&plan.prefix);
    let mut state = bind_bpe_constraint(&bpe_table, &plan.grammar, &prefix_str);

    let call_open = "Plan.</think><tool_call>\n<function=write_file>\n<parameter=path>\nmerge_sort.py\n</parameter>\n<parameter=content>\n";
    let arg_code = "def merge_sort(arr):\n    if len(arr) <= 1:\n        return arr\n    mid = len(arr) // 2\n    return merge_sort(arr[:mid])";
    let call_close = "\n</parameter>\n</function>\n</tool_call>";
    state = state.advance(&bpe_table.greedy_encode(call_open)).unwrap();
    let arg_toks = bpe_table.greedy_encode(arg_code);
    let mut cached = 0usize;
    for &tok in &arg_toks {
        state = state.advance(&[tok]).unwrap();
        let _ = Constraint::mask(&state).unwrap();
        if state.last_step_stats().unwrap().trie_nodes_walked == 0 {
            cached += 1;
        }
    }
    assert!(
        cached * 100 >= arg_toks.len() * 80,
        "expected high bias_cache hit rate inside xml-arg-string, got {cached}/{}",
        arg_toks.len()
    );
    state = state.advance(&bpe_table.greedy_encode(call_close)).unwrap();
    assert!(state.advance(&[bpe_table.stop_token()]).is_ok());

    let full_call = format!("{call_open}{arg_code}{call_close}");
    let (reasoning, content, calls) = parse_output(&prepared, &byte_tok, &full_call);
    assert_eq!(reasoning, "Plan.");
    assert!(content.is_empty());
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].0, "write_file");
    assert_eq!(
        serde_json::from_str::<Value>(&calls[0].1).unwrap(),
        json!({"path": "merge_sort.py", "content": arg_code})
    );
}

fn check_qwen_calls(tools: Vec<Value>, calls: &[(&str, &str, Value)]) {
    let source = include_str!("../../templates/tests/assets/Qwen3.5-4B.jinja");
    let bundle = support::bundle(source, "<|endoftext|>", "<|im_end|>");
    let tokenizer = byte_tokenizer("<|im_end|>");
    let mut req = ChatRequest::new(vec![json!({"role":"user","content":"Hello"})], 946684800);
    req.tools = tools;
    req.reasoning = ReasoningIntent::Disabled;
    let prepared =
        PreparedChat::prepare(&bundle, &tokenizer, &req, &TemplateSelection::default()).unwrap();
    let plan = prepared.input().constraint.as_ref().unwrap();
    let mut vocab = vocabulary(&tokenizer);
    for (name, params, expected) in calls {
        let output = format!("<tool_call>\n<function={name}>\n{params}</function>\n</tool_call>");
        let mut tokens = tokenizer.encode(&output, SpecialTokens::Recognize).unwrap();
        tokens.push(TokenId(256));
        let mut state = vocab.bind(&plan.grammar, &plan.prefix).unwrap();
        for token in tokens {
            let mask = state.mask().unwrap();
            let id = token.0 as usize;
            assert_ne!(mask[id / 32] & (1 << (id % 32)), 0, "{output} at {id}");
            state = state.advance(&[token]).unwrap();
        }

        let (_, _, parsed) = parse_output(&prepared, &tokenizer, &output);
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].0, *name);
        assert_eq!(
            &serde_json::from_str::<Value>(&parsed[0].1).unwrap(),
            expected
        );
    }

    let unknown = "<tool_call>\n<function=unknown>\n</function>\n</tool_call>";
    let tokens = tokenizer.encode(unknown, SpecialTokens::Recognize).unwrap();
    let state = vocab.bind(&plan.grammar, &plan.prefix).unwrap();
    assert!(state.advance(&tokens).is_err());
}

#[test]
fn qwen_keeps_call_distinct_from_the_tool_call_rule() {
    check_qwen_calls(
        vec![
            tool("open_session", json!({"type":"object","properties":{}})),
            tool("call", json!({"type":"object","properties":{}})),
        ],
        &[("open_session", "", json!({})), ("call", "", json!({}))],
    );
}

#[test]
fn qwen_keeps_tools_that_differ_only_by_punctuation() {
    check_qwen_calls(
        vec![
            tool(
                "list-databases",
                json!({
                    "type":"object","properties":{"connectionId":{"type":"string"}},"required":["connectionId"]
                }),
            ),
            tool("list_databases", json!({"type":"object","properties":{}})),
        ],
        &[
            (
                "list-databases",
                "<parameter=connectionId>\norders\n</parameter>\n",
                json!({"connectionId":"orders"}),
            ),
            ("list_databases", "", json!({})),
        ],
    );
}

#[test]
fn qwen_keeps_distinct_non_ascii_parameters() {
    check_qwen_calls(
        vec![tool(
            "route",
            json!({
                "type":"object","properties":{"出发站":{"type":"string"},"到达站":{"type":"string"}},
                "required":["出发站","到达站"]
            }),
        )],
        &[(
            "route",
            "<parameter=出发站>\nA\n</parameter>\n<parameter=到达站>\nB\n</parameter>\n",
            json!({"出发站":"A","到达站":"B"}),
        )],
    );
}

#[test]
fn qwen_reads_each_tools_references_in_its_own_schema() {
    let order = json!({
        "type":"object","properties":{"item":{"$ref":"#/$defs/Item"}},"required":["item"],
        "$defs":{"Item":{"type":"object","properties":{"sku":{"type":"string"}},"required":["sku"]}}
    });
    // The same name, with another shape that refers to itself.
    let task = json!({
        "type":"object","properties":{"item":{"$ref":"#/$defs/Item"}},"required":["item"],
        "$defs":{"Item":{
            "type":"object",
            "properties":{
                "title":{"type":"string"},
                "subtasks":{"type":"array","items":{"$ref":"#/$defs/Item"}}
            },
            "required":["title"]
        }}
    });
    check_qwen_calls(
        vec![tool("create_order", order), tool("create_task", task)],
        &[
            (
                "create_order",
                "<parameter=item>\n{\"sku\": \"A1\"}\n</parameter>\n",
                json!({"item":{"sku":"A1"}}),
            ),
            (
                "create_task",
                "<parameter=item>\n{\"title\": \"a\", \"subtasks\": [{\"title\": \"b\"}]}\n</parameter>\n",
                json!({"item":{"title":"a","subtasks":[{"title":"b"}]}}),
            ),
        ],
    );
}

/// Two recursive definitions may agree everywhere but in a definition their cycle
/// leads to; each tool is still held to its own.
#[test]
fn qwen_keeps_recursive_definitions_that_differ_inside_their_cycle() {
    let tree = |leaf: &str| {
        json!({
            "type":"object","properties":{"node":{"$ref":"#/$defs/Node"}},"required":["node"],
            "$defs":{
                "Node":{"type":"object","properties":{"link":{"$ref":"#/$defs/Link"}}},
                "Link":{"type":"object","properties":{
                    "node":{"$ref":"#/$defs/Node"},"leaf":{"$ref":"#/$defs/Leaf"}
                }},
                "Leaf":{"type":leaf}
            }
        })
    };
    let bundle = qwen4();
    let tokenizer = byte_tokenizer("<|im_end|>");
    let mut request = ChatRequest::new(vec![json!({"role":"user","content":"Hello"})], 946684800);
    request.tools = vec![
        tool("count", tree("integer")),
        tool("label", tree("string")),
        tool("count_again", tree("integer")),
    ];
    request.reasoning = ReasoningIntent::Disabled;
    let prepared =
        PreparedChat::prepare(&bundle, &tokenizer, &request, &TemplateSelection::default())
            .unwrap();
    let plan = prepared.input().constraint.as_ref().unwrap();
    let mut vocab = vocabulary(&tokenizer);
    for (name, own, other) in [
        ("count", "1", "\"a\""),
        ("label", "\"a\"", "1"),
        ("count_again", "1", "\"a\""),
    ] {
        for (leaf, admitted) in [(own, true), (other, false)] {
            for node in [
                format!("{{\"link\": {{\"leaf\": {leaf}}}}}"),
                format!("{{\"link\": {{\"node\": {{\"link\": {{\"leaf\": {leaf}}}}}}}}}"),
            ] {
                let output = format!(
                    "<tool_call>\n<function={name}>\n<parameter=node>\n{node}\n</parameter>\n</function>\n</tool_call>"
                );
                let mut tokens = tokenizer.encode(&output, SpecialTokens::Recognize).unwrap();
                tokens.push(TokenId(256));
                let state = vocab.bind(&plan.grammar, &plan.prefix).unwrap();
                assert_eq!(state.advance(&tokens).is_ok(), admitted, "{output}");
            }
        }
    }
}

fn parse_output(
    prepared: &PreparedChat,
    tokenizer: &ByteBpeTokenizer,
    text: &str,
) -> (String, String, Vec<(String, String)>) {
    let mut stream = TokenChatStream::new(prepared, tokenizer, vec![], 1 << 16).unwrap();
    let tokens = tokenizer.encode(text, SpecialTokens::Recognize).unwrap();
    let mut events = Vec::new();
    for (index, token) in tokens.into_iter().enumerate() {
        events.extend(stream.feed(&OutputToken { index, token }).unwrap());
    }
    events.extend(stream.finish(FinishReason::Stop).unwrap());
    let mut reasoning = String::new();
    let mut content = String::new();
    let mut calls: Vec<(String, String)> = Vec::new();
    for event in events {
        match event {
            Event::Reasoning { text } => reasoning.push_str(&text),
            Event::Content { text } => content.push_str(&text),
            Event::ToolStart { name, .. } => calls.push((name, String::new())),
            Event::ToolArguments { index, text } => calls[index as usize].1.push_str(&text),
            Event::ToolComplete { .. } | Event::Finish { .. } => {}
        }
    }
    (reasoning, content, calls)
}
