//! Regression tests for #897: Muse-Glimmer-1.5 tool-call grammars with large
//! nested schemas (open objects, bounded arrays with optional recursive object
//! fields, and 50+-tool agent toolsets) must compile without character-level
//! degradation, bind well below llguidance's 2,000-item Earley row limit, and
//! accurately enforce valid and invalid completions.
mod support;

use magnitude_chat::{
    ChatRequest, PreparedChat, ReasoningIntent, SpecialTokens, TemplateSelection, TokenId,
    ToolChoice,
};
use serde_json::{json, Value};

const MUSE_1_5: &str = include_str!("../../templates/tests/assets/Muse-Glimmer-1.5-30B.jinja");
const QWEN4: &str = include_str!("../../templates/tests/assets/qwen4-35b-a3b.jinja");

/// Mirrors the four-tool repro from #897 (`automations`, `ls`, `agents_wait`,
/// `ask_user`) whose open-object properties (`additionalProperties: true`) and
/// bounded nested arrays (`minItems`/`maxItems` with optional `type: object`
/// fields) previously generated 2,280 Earley items at row 0 on Muse-Glimmer-1.5
/// and failed binding against llguidance's 2,000-item row limit.
const ISSUE_897_TOOLS_JSON: &str = r#"[
  {
    "type": "function",
    "function": {
      "name": "automations",
      "description": "Schedule saved reminders and recurring work.",
      "parameters": {
        "type": "object",
        "required": ["action"],
        "properties": {
          "action": {
            "type": "string",
            "enum": ["status", "list", "get", "plan", "add", "update", "remove", "run", "runs"]
          },
          "timeoutMs": { "type": "integer", "minimum": 1 },
          "names": {
            "type": "array",
            "items": { "type": "string", "minLength": 1, "maxLength": 200 },
            "minItems": 1,
            "maxItems": 24
          },
          "includeDisabled": { "type": "boolean" },
          "job": {
            "type": "object",
            "properties": {
              "name": { "type": "string" },
              "enabled": { "type": "boolean" },
              "schedule": {
                "type": "object",
                "properties": {
                  "kind": { "type": "string", "enum": ["at", "every", "cron", "stream", "event"] },
                  "at": { "type": "string" },
                  "everyMs": { "type": "integer", "minimum": 1 },
                  "expr": { "type": "string" },
                  "tz": { "type": "string" },
                  "options": { "type": "object" }
                },
                "additionalProperties": true
              },
              "delivery": {
                "type": "object",
                "properties": {
                  "mode": { "type": "string", "enum": ["none", "announce", "webhook"] },
                  "channel": { "type": "string" },
                  "to": { "type": "string" },
                  "completionDestination": {
                    "anyOf": [
                      {
                        "type": "object",
                        "properties": {
                          "channel": { "type": "string" },
                          "to": { "type": "string" },
                          "accountId": { "type": "string" },
                          "threadId": { "type": "string" }
                        },
                        "additionalProperties": true
                      },
                      { "type": "null" }
                    ]
                  },
                  "failureDestination": {
                    "anyOf": [
                      {
                        "type": "object",
                        "properties": {
                          "channel": { "type": "string" },
                          "to": { "type": "string" },
                          "accountId": { "type": "string" },
                          "threadId": { "type": "string" }
                        },
                        "additionalProperties": true
                      },
                      { "type": "null" }
                    ]
                  }
                },
                "additionalProperties": true
              },
              "failureAlert": {
                "anyOf": [
                  {
                    "type": "object",
                    "properties": {
                      "after": { "type": "integer", "minimum": 1 },
                      "cooldownMs": { "type": "integer", "minimum": 0 },
                      "channel": { "type": "string" },
                      "to": { "type": "string" }
                    },
                    "additionalProperties": true
                  },
                  { "type": "boolean" },
                  { "type": "null" }
                ]
              }
            }
          }
        }
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "ls",
      "description": "List directory entries.",
      "parameters": {
        "type": "object",
        "properties": {
          "path": { "type": "string" },
          "limit": { "type": "integer", "minimum": 1 },
          "after": { "type": "string" }
        }
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "agents_wait",
      "description": "Wait for spawned agents.",
      "parameters": {
        "type": "object",
        "required": ["ids"],
        "properties": {
          "ids": { "type": "array", "items": { "type": "string" }, "minItems": 1 },
          "timeoutSeconds": { "type": "integer", "minimum": 1 },
          "awaitResults": { "type": "boolean" }
        }
      }
    }
  },
  {
    "type": "function",
    "function": {
      "name": "ask_user",
      "description": "Ask structured follow-up questions.",
      "parameters": {
        "type": "object",
        "required": ["questions"],
        "properties": {
          "questions": {
            "type": "array",
            "minItems": 1,
            "maxItems": 3,
            "items": {
              "type": "object",
              "required": ["id", "header", "question", "options"],
              "properties": {
                "id": { "type": "string", "pattern": "^[a-z][a-z0-9_]*$" },
                "header": { "type": "string", "minLength": 1 },
                "question": { "type": "string", "minLength": 1 },
                "options": {
                  "type": "array",
                  "minItems": 2,
                  "maxItems": 4,
                  "items": {
                    "type": "object",
                    "required": ["label"],
                    "properties": {
                      "label": { "type": "string", "minLength": 1 },
                      "description": { "type": "string" },
                      "value": { "type": "string" },
                      "thumbnail": { "type": "string" },
                      "resourceUri": { "type": "string" },
                      "preview": {
                        "anyOf": [
                          {
                            "type": "object",
                            "required": ["type", "name"],
                            "properties": {
                              "type": { "const": "mcp_app_tool" },
                              "name": { "type": "string", "minLength": 1 },
                              "arguments": { "type": "object" }
                            },
                            "additionalProperties": false
                          },
                          {
                            "type": "object",
                            "required": ["type", "uri", "name"],
                            "properties": {
                              "type": { "const": "resource_link" },
                              "uri": { "type": "string", "minLength": 1 },
                              "name": { "type": "string", "minLength": 1 },
                              "description": { "type": "string" }
                            },
                            "additionalProperties": false
                          }
                        ]
                      }
                    },
                    "additionalProperties": false
                  }
                },
                "multiSelect": { "type": "boolean" }
              },
              "additionalProperties": false
            }
          },
          "timeoutSeconds": { "type": "integer", "minimum": 1 }
        }
      }
    }
  }
]"#;

fn issue_897_tools() -> Vec<Value> {
    serde_json::from_str(ISSUE_897_TOOLS_JSON).expect("valid fixture JSON")
}

fn accepts(
    tokenizer: &magnitude_chat::ByteBpeTokenizer,
    vocab: &mut magnitude_grammar::Vocabulary,
    prepared: &PreparedChat,
    completion: &str,
) -> Result<(), String> {
    let plan = prepared
        .input()
        .constraint
        .as_ref()
        .expect("tool request must have output constraint");
    let state = vocab
        .bind(&plan.grammar, &plan.prefix)
        .map_err(|e| format!("bind failed: {e}"))?;
    let mut tokens = tokenizer
        .encode(completion, SpecialTokens::Recognize)
        .map_err(|e| format!("encode failed: {e}"))?;
    tokens.push(TokenId(256));
    state
        .advance(&tokens)
        .map(|_| ())
        .map_err(|e| format!("advance failed: {e}"))
}

#[test]
fn muse_glimmer_1_5_and_qwen4_bind_large_nested_tool_schemas() {
    let mut request = ChatRequest::new(
        vec![json!({"role": "user", "content": "Say OK only."})],
        946684800,
    );
    request.tools = issue_897_tools();
    request.tool_choice = ToolChoice::Auto;
    request.reasoning = ReasoningIntent::Disabled;

    for (name, tmpl, bos, eos) in [
        ("Muse-Glimmer-1.5", MUSE_1_5, "<|begin_of_text|>", "<|end_of_text|>"),
        ("Qwen4", QWEN4, "", "<|im_end|>"),
    ] {
        let tokenizer = support::byte_tokenizer(eos);
        let bundle = support::bundle(tmpl, bos, eos);
        let mut vocab = support::vocabulary(&tokenizer);
        let prepared = PreparedChat::prepare(
            &bundle,
            &tokenizer,
            &request,
            &TemplateSelection::default(),
        )
        .unwrap_or_else(|e| panic!("{name} prepare failed: {e}"));
        let report = &prepared.constraint().expect("constraint source").report;
        assert_eq!(report.character_lexemes, 0, "{name}: {report:?}");
        assert_eq!(report.exhausted_questions, 0, "{name}: {report:?}");
        let plan = prepared.input().constraint.as_ref().expect("constraint plan");
        vocab
            .bind(&plan.grammar, &plan.prefix)
            .unwrap_or_else(|e| panic!("{name} bind failed: {e}"));
    }

    // Verify end-to-end acceptance and rejection on Muse-Glimmer-1.5 across
    // direct answers, commentary, nested object arguments, bounded array
    // schemas, and parallel tool calls.
    let tokenizer = support::byte_tokenizer("<|end_of_text|>");
    let bundle = support::bundle(MUSE_1_5, "<|begin_of_text|>", "<|end_of_text|>");
    let mut vocab = support::vocabulary(&tokenizer);
    let prepared = PreparedChat::prepare(
        &bundle,
        &tokenizer,
        &request,
        &TemplateSelection::default(),
    )
    .unwrap();

    let valid = [
        " to=user<|message|>OK",
        concat!(
            " to=self<|message|>Need to list and schedule.<|eom|>",
            "<|start|>assistant to=commentary<|message|>Scheduling now.<|eom|>",
            "<|start|>assistant to=automations<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"automations\">\n",
            "<atem:parameter name=\"action\">add</atem:parameter>\n",
            "<atem:parameter name=\"job\">{\"name\":\"Digest\",\"schedule\":{\"kind\":\"event\",\"options\":{\"nested\":{\"ok\":true}}},\"delivery\":{\"mode\":\"announce\",\"extra\":\"v\"}}</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>"
        ),
        concat!(
            " to=ask_user<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"ask_user\">\n",
            "<atem:parameter name=\"questions\">[{\"id\":\"q1\",\"header\":\"Mode\",\"question\":\"Pick\",\"options\":[{\"label\":\"A\",\"preview\":{\"type\":\"mcp_app_tool\",\"name\":\"run\",\"arguments\":{\"x\":[1,2]}}},{\"label\":\"B\"}]}]</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>",
            "<|eom|><|start|>assistant to=ls<|message|>",
            "<atem:function_calls>\n<atem:invoke name=\"ls\">\n",
            "<atem:parameter name=\"path\">/tmp</atem:parameter>\n",
            "</atem:invoke>\n</atem:function_calls>"
        ),
    ];
    for completion in valid {
        accepts(&tokenizer, &mut vocab, &prepared, completion)
            .unwrap_or_else(|e| panic!("Muse-Glimmer-1.5 rejected valid completion {completion:?}: {e}"));
    }

    let invalid = [
        // Unknown tool recipient
        " to=nonexistent<|message|><atem:function_calls><atem:invoke name=\"nonexistent\"></atem:invoke></atem:function_calls>",
        // Malformed JSON in non-string parameter `job`
        " to=automations<|message|><atem:function_calls><atem:invoke name=\"automations\"><atem:parameter name=\"job\">{bad</atem:parameter></atem:invoke></atem:function_calls>",
        // `ask_user` options violates minItems=2
        " to=ask_user<|message|><atem:function_calls><atem:invoke name=\"ask_user\"><atem:parameter name=\"questions\">[{\"id\":\"q1\",\"header\":\"H\",\"question\":\"Q\",\"options\":[{\"label\":\"OnlyOne\"}]}]</atem:parameter></atem:invoke></atem:function_calls>",
    ];
    for completion in invalid {
        assert!(
            accepts(&tokenizer, &mut vocab, &prepared, completion).is_err(),
            "Muse-Glimmer-1.5 must reject invalid completion {completion:?}"
        );
    }
}

#[test]
fn muse_glimmer_1_5_binds_51_tool_agent_toolset() {
    let mut tools = issue_897_tools();
    for idx in 0..47 {
        tools.push(json!({
            "type": "function",
            "function": {
                "name": format!("tool_extra_{idx:02}"),
                "description": format!("Extra agent tool {idx}."),
                "parameters": {
                    "type": "object",
                    "required": ["input"],
                    "properties": {
                        "input": { "type": "string" },
                        "metadata": { "type": "object" },
                        "limit": { "type": "integer", "minimum": 1, "maximum": 100 }
                    }
                }
            }
        }));
    }
    assert_eq!(tools.len(), 51);

    let mut request = ChatRequest::new(
        vec![json!({"role": "user", "content": "Say OK only."})],
        946684800,
    );
    request.tools = tools;
    request.tool_choice = ToolChoice::Auto;
    request.reasoning = ReasoningIntent::Disabled;

    let tokenizer = support::byte_tokenizer("<|end_of_text|>");
    let bundle = support::bundle(MUSE_1_5, "<|begin_of_text|>", "<|end_of_text|>");
    let mut vocab = support::vocabulary(&tokenizer);
    let prepared = PreparedChat::prepare(
        &bundle,
        &tokenizer,
        &request,
        &TemplateSelection::default(),
    )
    .expect("51-tool Muse-Glimmer-1.5 prepare must succeed");

    let report = &prepared.constraint().expect("constraint source").report;
    assert_eq!(report.character_lexemes, 0, "{report:?}");
    assert_eq!(report.exhausted_questions, 0, "{report:?}");

    accepts(&tokenizer, &mut vocab, &prepared, " to=user<|message|>OK")
        .expect("51-tool Muse-Glimmer-1.5 grammar must bind and accept direct reply");
    accepts(
        &tokenizer,
        &mut vocab,
        &prepared,
        " to=tool_extra_46<|message|><atem:function_calls><atem:invoke name=\"tool_extra_46\"><atem:parameter name=\"input\">hi</atem:parameter><atem:parameter name=\"metadata\">{\"a\":1}</atem:parameter></atem:invoke></atem:function_calls>",
    )
    .expect("51-tool Muse-Glimmer-1.5 grammar must accept extra tool call with object arg");
}
