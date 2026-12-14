//! Qwen4 / Qwen3-Coder tool-calling grammars for OpenCode-sized toolsets with
//! nested and recursive schemas must compile in bounded time and memory and
//! enforce valid and invalid tool calls accurately.
mod support;

use magnitude_chat::{
    ChatRequest, PreparedChat, SpecialTokens, TemplateBundle, TemplateSelection, TokenId,
    ToolChoice,
};
use serde_json::{json, Value};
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
