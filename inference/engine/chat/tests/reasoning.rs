use magnitude_chat::reasoning::{
    inspect_reasoning, inspect_reasoning_unpruned, normalize_effort, EffortDomain, EffortMapping,
    ReasoningError, ReasoningIntent, ReasoningProfile, DETECTOR,
};
use magnitude_chat::{TemplateBundle, TemplateVariant};
use magnitude_templates::Template;
use serde_json::json;
use std::collections::BTreeMap;

fn fixtures() -> BTreeMap<String, String> {
    serde_json::from_str(include_str!("assets/reasoning-fixtures.json")).unwrap()
}

fn profile_of(name: &str) -> ReasoningProfile {
    let source = &fixtures()[name];
    let template = Template::new(source, &Default::default()).unwrap();
    inspect_reasoning(&template, source, &Default::default()).unwrap()
}

#[test]
fn behavioral_reasoning_discovery_preserves_the_fourteen_classifications() {
    let expected = [
        ("BASIC", &["none"][..]),
        ("TOGGLE", &["none", "high"]),
        ("FIXED", &["high"]),
        ("THINKING_BOOL", &["none", "high"]),
        ("THINKING_MODE", &["none", "adaptive", "high"]),
        ("EFFORT_TOGGLE", &["none", "high"]),
        ("EFFORT_NONE_MATCHES_LOW", &["none", "low", "high"]),
        ("CLOSED_EFFORT", &["none", "low", "medium", "high"]),
        ("QWEN_3_8_EFFORT", &["none", "low", "medium", "xhigh"]),
        ("REVERSE_EFFORT_ALIAS", &["low", "medium", "high"]),
        ("ONE_ENABLED_EFFORT_BEHAVIOR", &["none", "max"]),
        ("SHARED_FALLBACK_EFFORT", &["none", "low", "high"]),
        ("NAMED_SHARED_FALLBACK_EFFORT", &["none", "high", "max"]),
        ("OPEN_EFFORT", &["none", "high"]),
    ];
    for (name, efforts) in expected {
        let profile = profile_of(name);
        assert_eq!(
            profile
                .mappings
                .iter()
                .map(|mapping| mapping.effort.as_str())
                .collect::<Vec<_>>(),
            efforts,
            "classification changed for {name}"
        );
        let default = profile.resolve(&ReasoningIntent::ModelDefault).unwrap();
        assert!(default.controls.is_empty(), "the default renders as the template does");
        let encoded = serde_json::to_vec(&profile).unwrap();
        assert_eq!(
            serde_json::from_slice::<ReasoningProfile>(&encoded).unwrap(),
            profile
        );
    }
}

fn effort(value: &str) -> ReasoningIntent {
    ReasoningIntent::Effort {
        effort: value.into(),
    }
}

#[test]
fn recognized_effort_alias_resolves_without_inventing_a_level() {
    let profile = profile_of("QWEN_3_8_EFFORT");
    assert_eq!(profile.default_effort.as_deref(), Some("xhigh"));
    assert_eq!(
        profile.resolve(&effort("high")).unwrap(),
        profile.resolve(&effort("xhigh")).unwrap()
    );
    assert!(!profile
        .mappings
        .iter()
        .any(|mapping| mapping.effort == "high"));
}

/// A synthetic profile whose mappings all render distinctly.
fn synthetic(efforts: &[&str], default: &str) -> ReasoningProfile {
    ReasoningProfile {
        detector: DETECTOR.into(),
        template_identity: "fixture".into(),
        option_context: "{}".into(),
        default_effort: Some(default.into()),
        mappings: efforts
            .iter()
            .map(|effort| EffortMapping {
                effort: (*effort).into(),
                controls: BTreeMap::from([("reasoning_effort".into(), json!(effort))]),
                aliases: Vec::new(),
            })
            .collect(),
        baseline_shapes: vec![true],
        effort_domain: EffortDomain::Closed,
        supports_reasoning_output: Some(true),
        supports_preserve_reasoning: false,
    }
}

#[test]
fn exact_efforts_are_preserved_and_unsupported_ordinals_round_up_then_clamp() {
    for (efforts, default, requested, expected) in [
        (vec!["low", "xhigh"], "low", "low", "low"),
        (vec!["low", "xhigh"], "low", "medium", "xhigh"),
        (vec!["low", "medium", "xhigh"], "medium", "high", "xhigh"),
        (vec!["low", "high"], "high", "xhigh", "high"),
        (vec!["low", "xhigh"], "xhigh", "max", "xhigh"),
        (vec!["high"], "high", "medium", "high"),
        (vec!["adaptive"], "adaptive", "medium", "adaptive"),
        (vec!["none", "low", "high"], "high", "extra-high", "high"),
    ] {
        let resolved = synthetic(&efforts, default)
            .resolve(&effort(requested))
            .unwrap();
        assert_eq!(
            resolved.effort.as_deref(),
            Some(expected),
            "{requested} over {efforts:?}"
        );
        assert_eq!(resolved.controls["reasoning_effort"], json!(expected));
    }
}

#[test]
fn named_modes_fall_back_to_the_enabled_default() {
    let resolved = synthetic(&["none", "low", "high"], "high")
        .resolve(&effort("adaptive"))
        .unwrap();
    assert_eq!(resolved.effort.as_deref(), Some("high"));
    // A disabled default is not an enabled fallback.
    let resolved = synthetic(&["none", "low", "high"], "none")
        .resolve(&effort("adaptive"))
        .unwrap();
    assert_eq!(resolved.effort.as_deref(), Some("low"));
    let resolved = synthetic(&["none", "medium"], "none")
        .resolve(&ReasoningIntent::Enabled)
        .unwrap();
    assert_eq!(resolved.effort.as_deref(), Some("medium"));
}

#[test]
fn unsupported_disable_is_an_error() {
    let profile = synthetic(&["low", "high"], "high");
    for intent in [effort("none"), effort("off"), ReasoningIntent::Disabled] {
        assert!(
            matches!(
                profile.resolve(&intent),
                Err(ReasoningError::CannotDisable { .. })
            ),
            "{intent:?}"
        );
    }
    let fixed = profile_of("FIXED");
    assert!(fixed.resolve(&ReasoningIntent::Disabled).is_err());
    let toggle = profile_of("TOGGLE");
    assert_eq!(
        toggle.resolve(&ReasoningIntent::Disabled).unwrap().controls,
        BTreeMap::from([("enable_thinking".into(), json!(false))])
    );
}

#[test]
fn a_model_without_enabled_reasoning_cannot_enable_it() {
    let basic = profile_of("BASIC");
    assert!(matches!(
        basic.resolve(&ReasoningIntent::Enabled),
        Err(ReasoningError::NoEnabledEffort { .. })
    ));
    assert!(matches!(
        basic.resolve(&effort("high")),
        Err(ReasoningError::UnsupportedEffort { .. })
    ));
}

/// Real LFM2.5 templates are fixed reasoning: 2.6B opens `<think>` in its
/// generation prompt, while the 1.2B Thinking and Instruct finetunes share one
/// byte-identical template that leaves the block to the model and strips
/// `</think>` from history.
#[test]
fn lfm2_5_templates_are_fixed_reasoning() {
    for name in ["LFM2_5_THINKING", "LFM2_5_1_2B_THINKING", "LFM2_5_INSTRUCT"] {
        let profile = profile_of(name);
        assert_eq!(
            profile
                .mappings
                .iter()
                .map(|mapping| mapping.effort.as_str())
                .collect::<Vec<_>>(),
            ["high"],
            "{name}"
        );
        assert_eq!(profile.default_effort.as_deref(), Some("high"), "{name}");
        assert_eq!(profile.supports_reasoning_output, Some(true), "{name}");
        assert!(
            matches!(
                profile.resolve(&effort("none")),
                Err(ReasoningError::CannotDisable { .. })
            ),
            "{name}"
        );
    }
    assert_eq!(
        fixtures()["LFM2_5_1_2B_THINKING"],
        fixtures()["LFM2_5_INSTRUCT"]
    );
}

/// The real Llama 3.2 1B Instruct template (bartowski/LM Studio GGUF) has no
/// reasoning control, so it is the single disabled option `none`.
#[test]
fn llama_3_2_instruct_normalizes_to_none() {
    let profile = profile_of("LLAMA_3_2_INSTRUCT");
    assert_eq!(
        profile
            .mappings
            .iter()
            .map(|mapping| mapping.effort.as_str())
            .collect::<Vec<_>>(),
        ["none"]
    );
    assert_eq!(profile.default_effort.as_deref(), Some("none"));
    assert_eq!(profile.supports_reasoning_output, None);
    let disabled = profile.resolve(&effort("none")).unwrap();
    assert_eq!(disabled.effort.as_deref(), Some("none"));
    assert!(disabled.controls.is_empty());
    assert!(matches!(
        profile.resolve(&effort("high")),
        Err(ReasoningError::UnsupportedEffort { .. })
    ));
}

#[test]
fn disabled_and_extra_high_spellings_normalize() {
    for spelling in ["none", "off", "no_think", "disabled"] {
        assert_eq!(normalize_effort(spelling), Some("none"));
    }
    for spelling in ["xhigh", "extra_high", "extra-high", "very_high"] {
        assert_eq!(normalize_effort(spelling), Some("xhigh"));
    }
    assert_eq!(normalize_effort("adaptive"), Some("adaptive"));
    assert_eq!(normalize_effort("ultra"), None);
}

fn asset_profile(source: &str) -> ReasoningProfile {
    let template = Template::new(source, &Default::default()).unwrap();
    inspect_reasoning(&template, source, &Default::default()).unwrap()
}

/// Turning reasoning off counts only when the generation prompt no longer
/// leaves the reply inside a reasoning block. The DavidAU LFM2.5 8B-A1B
/// TBrilliance template swaps its system prompt for `enable_thinking=false`
/// and for `reasoning_effort="off"` but always ends by opening `<think>`, so
/// it keeps its native efforts and cannot be disabled. Qwen 3.5 closes the
/// block empty when reasoning is off, which does disable it.
#[test]
fn an_off_setting_that_still_opens_reasoning_does_not_disable_it() {
    let tbrilliance = asset_profile(include_str!(
        "../../templates/tests/assets/LFM2.5-8B-A1B-Q3.8-TBrilliance.jinja"
    ));
    assert_eq!(
        tbrilliance
            .mappings
            .iter()
            .map(|mapping| mapping.effort.as_str())
            .collect::<Vec<_>>(),
        ["low", "medium", "high"]
    );
    assert_eq!(tbrilliance.default_effort.as_deref(), Some("high"));
    for intent in [effort("none"), ReasoningIntent::Disabled] {
        assert!(
            matches!(
                tbrilliance.resolve(&intent),
                Err(ReasoningError::CannotDisable { .. })
            ),
            "{intent:?}"
        );
    }
    let qwen = asset_profile(include_str!("../../templates/tests/assets/Qwen3.5-4B.jinja"));
    assert_eq!(
        qwen.resolve(&ReasoningIntent::Disabled).unwrap().controls,
        BTreeMap::from([("enable_thinking".into(), json!(false))])
    );
}

#[test]
fn muse_glimmer_reasoning_can_be_disabled() {
    let source = include_str!("../../templates/tests/assets/Muse-Glimmer-30B.jinja");
    let template = Template::new(source, &Default::default()).unwrap();
    let profile = inspect_reasoning(&template, source, &Default::default()).unwrap();
    assert_eq!(
        profile
            .mappings
            .iter()
            .map(|mapping| mapping.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "high"]
    );
    assert_eq!(profile.default_effort.as_deref(), Some("high"));
    let disabled = profile.resolve(&ReasoningIntent::Disabled).unwrap();
    assert_eq!(
        disabled.controls,
        BTreeMap::from([("enable_thinking".to_string(), json!(false))])
    );
}

#[test]
fn muse_glimmer_1_5_reasoning_efforts_and_disable() {
    let source = include_str!("../../templates/tests/assets/Muse-Glimmer-1.5-30B.jinja");
    let template = Template::new(source, &Default::default()).unwrap();
    let profile = inspect_reasoning(&template, source, &Default::default()).unwrap();
    assert_eq!(
        profile
            .mappings
            .iter()
            .map(|mapping| mapping.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "low", "medium", "high", "xhigh"]
    );
    assert_eq!(profile.default_effort.as_deref(), Some("xhigh"));
    let disabled = profile.resolve(&ReasoningIntent::Disabled).unwrap();
    assert_eq!(
        disabled.controls,
        BTreeMap::from([("enable_thinking".to_string(), json!(false))])
    );
    let medium = profile
        .resolve(&ReasoningIntent::Effort {
            effort: "medium".into(),
        })
        .unwrap();
    assert_eq!(
        medium.controls,
        BTreeMap::from([
            ("enable_thinking".to_string(), json!(true)),
            ("reasoning_effort".to_string(), json!("medium")),
        ])
    );
}

/// The renderer enables thinking unless the caller turns it off, so a toggle's
/// enabled side is the default even when a template's own Jinja falls back to
/// disabled, as the real Gemma 4 template does with `default(false)`.
#[test]
fn an_omitted_effort_selects_the_enabled_side_of_a_toggle() {
    let gemma = asset_profile(include_str!(
        "../../templates/tests/assets/gemma-4-12B-it.jinja"
    ));
    assert_eq!(
        gemma
            .mappings
            .iter()
            .map(|mapping| mapping.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "high"]
    );
    assert_eq!(gemma.default_effort.as_deref(), Some("high"));
    assert_eq!(
        gemma.resolve(&ReasoningIntent::Disabled).unwrap().controls,
        BTreeMap::from([("enable_thinking".into(), json!(false))])
    );
    for (name, default) in [
        ("BASIC", Some("none")),
        ("TOGGLE", Some("high")),
        ("FIXED", Some("high")),
        ("THINKING_BOOL", Some("none")),
        ("THINKING_MODE", Some("adaptive")),
        ("EFFORT_TOGGLE", Some("high")),
        ("EFFORT_NONE_MATCHES_LOW", Some("high")),
        ("CLOSED_EFFORT", Some("high")),
        ("QWEN_3_8_EFFORT", Some("xhigh")),
        ("REVERSE_EFFORT_ALIAS", Some("high")),
        ("ONE_ENABLED_EFFORT_BEHAVIOR", Some("max")),
        ("SHARED_FALLBACK_EFFORT", Some("high")),
        ("NAMED_SHARED_FALLBACK_EFFORT", Some("max")),
        ("UNNAMED_DEFAULT_EFFORT", None),
        ("OPEN_EFFORT", Some("high")),
    ] {
        assert_eq!(profile_of(name).default_effort.as_deref(), default, "{name}");
    }
}

/// A template whose omitted control renders as no single effort cannot be
/// published with a default, so inspecting it is an assessment failure rather
/// than a capability without one.
#[test]
fn a_template_without_a_unique_default_effort_fails_inspection() {
    let inspect = |name: &str| {
        TemplateBundle::new(
            vec![TemplateVariant {
                name: "default".into(),
                source: fixtures()[name].clone(),
                provenance: "fixture".into(),
            }],
            "default".into(),
            Default::default(),
        )
        .unwrap()
        .inspect()
    };
    assert!(inspect("UNNAMED_DEFAULT_EFFORT").is_err());
    assert_eq!(
        inspect("TOGGLE").unwrap().reasoning.default_effort.as_deref(),
        Some("high")
    );
}

#[test]
fn pruned_and_unpruned_reasoning_inspection_are_identical() {
    let assert_parity = |label: &str, source: &str| {
        let template = Template::new(source, &Default::default())
            .unwrap_or_else(|e| panic!("failed to parse template {label}: {e}"));
        let pruned = inspect_reasoning(&template, source, &Default::default());
        let unpruned = inspect_reasoning_unpruned(&template, &Default::default());
        assert_eq!(
            pruned, unpruned,
            "pruned and unpruned reasoning inspection diverged for {label}"
        );
    };

    for (name, source) in fixtures() {
        assert_parity(&format!("fixture:{name}"), &source);
    }

    const ASSETS: &[(&str, &str)] = &[
        (
            "Cyber-Tiel-Coder-35B-A3B.jinja",
            include_str!("../../templates/tests/assets/Cyber-Tiel-Coder-35B-A3B.jinja"),
        ),
        (
            "DeepSeek-V3.2.jinja",
            include_str!("../../templates/tests/assets/DeepSeek-V3.2.jinja"),
        ),
        (
            "Kimi-K2-Thinking.jinja",
            include_str!("../../templates/tests/assets/Kimi-K2-Thinking.jinja"),
        ),
        (
            "LFM2.5-1.2B-Instruct.jinja",
            include_str!("../../templates/tests/assets/LFM2.5-1.2B-Instruct.jinja"),
        ),
        (
            "LFM2.5-1.2B-Thinking.jinja",
            include_str!("../../templates/tests/assets/LFM2.5-1.2B-Thinking.jinja"),
        ),
        (
            "LFM2.5-2.6B.jinja",
            include_str!("../../templates/tests/assets/LFM2.5-2.6B.jinja"),
        ),
        (
            "LFM2.5-8B-A1B-Q3.8-TBrilliance.jinja",
            include_str!("../../templates/tests/assets/LFM2.5-8B-A1B-Q3.8-TBrilliance.jinja"),
        ),
        (
            "LFM2.5-8B-A1B.jinja",
            include_str!("../../templates/tests/assets/LFM2.5-8B-A1B.jinja"),
        ),
        (
            "LFM3-1.7B.jinja",
            include_str!("../../templates/tests/assets/LFM3-1.7B.jinja"),
        ),
        (
            "Laguna-S-2.1.jinja",
            include_str!("../../templates/tests/assets/Laguna-S-2.1.jinja"),
        ),
        (
            "Llama-3.2-3B-Instruct.jinja",
            include_str!("../../templates/tests/assets/Llama-3.2-3B-Instruct.jinja"),
        ),
        (
            "MiniCPM5-2B.jinja",
            include_str!("../../templates/tests/assets/MiniCPM5-2B.jinja"),
        ),
        (
            "Muse-Glimmer-30B.jinja",
            include_str!("../../templates/tests/assets/Muse-Glimmer-30B.jinja"),
        ),
        (
            "Muse-Glimmer-1.5-30B.jinja",
            include_str!("../../templates/tests/assets/Muse-Glimmer-1.5-30B.jinja"),
        ),
        (
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B.jinja",
            include_str!("../../templates/tests/assets/NVIDIA-Nemotron-3.5-Lightning-30B-A3B.jinja"),
        ),
        (
            "Qwen-Qwen3-0.6B.jinja",
            include_str!("../../templates/tests/assets/Qwen-Qwen3-0.6B.jinja"),
        ),
        (
            "Qwen3.5-4B.jinja",
            include_str!("../../templates/tests/assets/Qwen3.5-4B.jinja"),
        ),
        (
            "Qwen3.6-35B-A3B.jinja",
            include_str!("../../templates/tests/assets/Qwen3.6-35B-A3B.jinja"),
        ),
        (
            "gemma-4-12B-it.jinja",
            include_str!("../../templates/tests/assets/gemma-4-12B-it.jinja"),
        ),
        (
            "synthetic-cohere2moe.jinja",
            include_str!("../../templates/tests/assets/synthetic-cohere2moe.jinja"),
        ),
        (
            "synthetic-gpt-oss.jinja",
            include_str!("../../templates/tests/assets/synthetic-gpt-oss.jinja"),
        ),
        (
            "synthetic-kimi-k3.jinja",
            include_str!("../../templates/tests/assets/synthetic-kimi-k3.jinja"),
        ),
        (
            "synthetic-minimax-m3.jinja",
            include_str!("../../templates/tests/assets/synthetic-minimax-m3.jinja"),
        ),
        (
            "mistralai-NemoChonk.jinja",
            include_str!("../../templates/tests/assets/mistralai-NemoChonk.jinja"),
        ),
        (
            "synthetic-ministral3.jinja",
            include_str!("../../templates/tests/assets/synthetic-ministral3.jinja"),
        ),
        (
            "qwen4-35b-a3b.jinja",
            include_str!("../../templates/tests/assets/qwen4-35b-a3b.jinja"),
        ),
    ];
    for &(label, source) in ASSETS {
        assert_parity(&format!("asset:{label}"), source);
    }

    let mut header = Vec::new();
    std::io::Read::read_to_end(
        &mut flate2::read::GzDecoder::new(&include_bytes!("assets/glm53.gguf.gz")[..]),
        &mut header,
    )
    .unwrap();
    let directory = magnitude_artifacts::gguf::read_header(header).unwrap();
    let payload =
        magnitude_artifacts::TemplatePayload::from_directory(&directory, "glm53.gguf.gz").unwrap();
    assert!(!payload.sources.is_empty());
    for item in &payload.sources {
        assert_parity(&format!("gguf:glm53:{}", item.name), &item.source);
    }
}

/// LFM3 1.7B exposes `none` (via `enable_thinking: false`, rendering
/// `<think></think>`) alongside its default `high` reasoning mode.
#[test]
fn lfm3_exposes_none_and_high_reasoning_efforts() {
    let profile = asset_profile(include_str!("../../templates/tests/assets/LFM3-1.7B.jinja"));
    assert_eq!(
        profile
            .mappings
            .iter()
            .map(|mapping| mapping.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "high"]
    );
    assert_eq!(profile.default_effort.as_deref(), Some("high"));
    assert_eq!(profile.supports_reasoning_output, Some(true));
    assert_eq!(
        profile.resolve(&effort("none")).unwrap().controls,
        BTreeMap::from([("enable_thinking".into(), json!(false))])
    );
    assert_eq!(
        profile.resolve(&ReasoningIntent::Disabled).unwrap().controls,
        BTreeMap::from([("enable_thinking".into(), json!(false))])
    );
}

/// Qwen4 exposes `none` (via `enable_thinking: false`, rendering compact
/// `<think></think>`), `low`, `high` (default), and `xhigh`, with a closed
/// effort domain.
#[test]
fn qwen4_exposes_none_low_high_xhigh_reasoning_efforts() {
    let profile = asset_profile(include_str!(
        "../../templates/tests/assets/qwen4-35b-a3b.jinja"
    ));
    assert_eq!(
        profile
            .mappings
            .iter()
            .map(|mapping| mapping.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "low", "high", "xhigh"]
    );
    assert_eq!(profile.default_effort.as_deref(), Some("high"));
    assert_eq!(profile.effort_domain, EffortDomain::Closed);
    assert_eq!(profile.supports_reasoning_output, Some(true));
    assert_eq!(
        profile.resolve(&effort("off")).unwrap().effort.as_deref(),
        Some("none")
    );
    assert_eq!(
        profile.resolve(&ReasoningIntent::Disabled).unwrap().controls,
        BTreeMap::from([("enable_thinking".into(), json!(false))])
    );
}

/// Mistral v15 (NemoChonk) declares a closed `reasoning_effort` domain
/// (`low`, `high`, `max`) in `[MODEL_SETTINGS]` with default `high` and does
/// not support disabling reasoning (returning `CannotDisable`), while older
/// Ministral 3 (`!is_v15`) keeps its `none` / `high` toggle.
#[test]
fn nemochonk_exposes_closed_efforts_and_cannot_disable() {
    let source = include_str!("../../templates/tests/assets/mistralai-NemoChonk.jinja");
    let template = Template::new(source, &Default::default()).unwrap();
    let pruned = inspect_reasoning(&template, source, &Default::default()).unwrap();
    let unpruned = inspect_reasoning_unpruned(&template, &Default::default()).unwrap();
    assert_eq!(pruned, unpruned, "NemoChonk pruned vs unpruned diverged");

    assert_eq!(
        pruned
            .mappings
            .iter()
            .map(|mapping| mapping.effort.as_str())
            .collect::<Vec<_>>(),
        ["low", "high", "max"]
    );
    assert_eq!(pruned.default_effort.as_deref(), Some("high"));
    assert_eq!(pruned.effort_domain, EffortDomain::Closed);
    assert_eq!(pruned.supports_reasoning_output, Some(true));

    let expected_supported = vec!["low".to_string(), "high".to_string(), "max".to_string()];
    for intent in [ReasoningIntent::Disabled, effort("none"), effort("off")] {
        assert_eq!(
            pruned.resolve(&intent),
            Err(ReasoningError::CannotDisable {
                supported: expected_supported.clone(),
            }),
            "{intent:?}"
        );
    }

    let default = pruned.resolve(&ReasoningIntent::ModelDefault).unwrap();
    assert_eq!(default.effort.as_deref(), Some("high"));
    assert!(default.controls.is_empty());

    let low = pruned.resolve(&effort("low")).unwrap();
    assert_eq!(low.effort.as_deref(), Some("low"));
    assert_eq!(
        low.controls,
        BTreeMap::from([("reasoning_effort".into(), json!("low"))])
    );

    let max = pruned.resolve(&effort("max")).unwrap();
    assert_eq!(max.effort.as_deref(), Some("max"));
    assert_eq!(
        max.controls,
        BTreeMap::from([("reasoning_effort".into(), json!("max"))])
    );

    // Unsupported intermediate effort rounds up to `high`.
    assert_eq!(
        pruned.resolve(&effort("medium")).unwrap().effort.as_deref(),
        Some("high")
    );

    // Older Ministral 3 (`!is_v15`) keeps its `none` / `high` toggle.
    let legacy = asset_profile(include_str!(
        "../../templates/tests/assets/synthetic-ministral3.jinja"
    ));
    assert_eq!(
        legacy
            .mappings
            .iter()
            .map(|mapping| mapping.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "high"]
    );
    assert_eq!(
        legacy.resolve(&ReasoningIntent::Disabled).unwrap().controls,
        BTreeMap::from([("enable_thinking".into(), json!(false))])
    );
}

/// Templates that leave `<think>` to the model and ignore `enable_thinking`
/// (never closing reasoning in the generation prefix) must not gain a synthetic
/// `none` mode from stray-close-tag parsing across `lfm2`, `kimi-k2`,
/// `qwen3-coder`, and generic `autoparser`.
#[test]
fn ignored_enable_thinking_never_hallucinates_none_mode() {
    const FIXED_QWEN3_CODER: &str = r#"{%- for m in messages -%}
{%- if m.role == 'assistant' -%}<|im_start|>assistant
{%- if m.reasoning_content is defined -%}<think>{{ m.reasoning_content }}</think>{%- endif -%}{{ m.content or '' }}{%- if m.tool_calls -%}{% for tc in m.tool_calls %}<tool_call>
<function={{ tc.function.name }}>
{% for k, v in tc.function.arguments.items() %}<parameter={{ k }}>
{{ v }}
</parameter>
{% endfor %}</function>
</tool_call>{% endfor %}{%- endif -%}<|im_end|>
{%- else -%}<|im_start|>{{ m.role }}
{{ m.content or '' }}<|im_end|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|im_start|>assistant
{%- endif -%}"#;

    const FIXED_AUTOPARSER: &str = r#"{%- for m in messages -%}
{%- if m.role == 'assistant' -%}<|assistant|>{%- if m.reasoning_content is defined -%}<think>{{ m.reasoning_content }}</think>{%- endif -%}{{ m.content or '' }}<|end|>
{%- else -%}<|{{ m.role }}|>{{ m.content or '' }}<|end|>
{%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}<|assistant|>{%- endif -%}"#;

    for (label, source) in [
        (
            "Kimi-K2-Thinking",
            include_str!("../../templates/tests/assets/Kimi-K2-Thinking.jinja"),
        ),
        (
            "LFM2.5-1.2B-Thinking",
            include_str!("../../templates/tests/assets/LFM2.5-1.2B-Thinking.jinja"),
        ),
        ("fixed-qwen3-coder", FIXED_QWEN3_CODER),
        ("fixed-autoparser", FIXED_AUTOPARSER),
    ] {
        let template = Template::new(source, &Default::default()).unwrap();
        let pruned = inspect_reasoning(&template, source, &Default::default()).unwrap();
        let unpruned = inspect_reasoning_unpruned(&template, &Default::default()).unwrap();
        assert_eq!(pruned, unpruned, "{label}: pruned vs unpruned");
        assert_eq!(
            pruned
                .mappings
                .iter()
                .map(|m| m.effort.as_str())
                .collect::<Vec<_>>(),
            ["high"],
            "{label}: must remain fixed reasoning"
        );
        assert!(
            matches!(
                pruned.resolve(&ReasoningIntent::Disabled),
                Err(ReasoningError::CannotDisable { .. })
            ),
            "{label}: cannot disable"
        );
    }
}

/// Real Qwen-Sharp template (`qwen3.8-froggeric-v22.5.0`, embedded in
/// `peculiar-ragdoll/Cyber-Tiel-Coder-35B-A3B-GGUF-MTP`): `none`/`off` disable
/// thinking, `minimal`/`low` map to `low`, `high`/`xhigh`/`max` map to `xhigh`,
/// and `medium` (also the `else` fallback and default) emits no extra prompt
/// text. Discovery must recognize `medium` as the default effort rather than
/// rejecting the template.
#[test]
fn sharp_silent_fallback_default_reasoning_efforts() {
    let source = include_str!("../../templates/tests/assets/Cyber-Tiel-Coder-35B-A3B.jinja");
    let bundle = TemplateBundle::new(
        vec![TemplateVariant {
            name: "default".into(),
            source: source.into(),
            provenance: "test".into(),
        }],
        "default".into(),
        Default::default(),
    )
    .unwrap();
    let inspection = bundle.inspect().unwrap();
    let profile = &inspection.reasoning;
    assert_eq!(
        profile
            .mappings
            .iter()
            .map(|mapping| mapping.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "low", "medium", "xhigh"]
    );
    assert_eq!(profile.default_effort.as_deref(), Some("medium"));
    assert_eq!(profile.effort_domain, EffortDomain::SharedFallback);
    assert_eq!(profile.supports_reasoning_output, Some(true));
    assert_eq!(
        profile.resolve(&ReasoningIntent::ModelDefault).unwrap().controls,
        BTreeMap::new()
    );
    assert_eq!(
        profile.resolve(&ReasoningIntent::Disabled).unwrap().controls,
        BTreeMap::from([("enable_thinking".into(), json!(false))])
    );
    assert_eq!(
        profile.resolve(&ReasoningIntent::Enabled).unwrap().effort.as_deref(),
        Some("medium")
    );
    assert_eq!(
        profile.resolve(&effort("minimal")).unwrap().effort.as_deref(),
        Some("low")
    );
    assert_eq!(
        profile.resolve(&effort("low")).unwrap().effort.as_deref(),
        Some("low")
    );
    assert_eq!(
        profile.resolve(&effort("medium")).unwrap().controls,
        BTreeMap::from([
            ("enable_thinking".into(), json!(true)),
            ("reasoning_effort".into(), json!("medium")),
        ])
    );
    for high_spelling in ["high", "xhigh", "max"] {
        assert_eq!(
            profile
                .resolve(&effort(high_spelling))
                .unwrap()
                .effort
                .as_deref(),
            Some("xhigh"),
            "{high_spelling}"
        );
    }
}

#[test]
fn silent_shared_fallback_default_handles_unique_and_interior_and_rejects_ambiguous() {
    let inspect_bundle = |source: &str| {
        let template = Template::new(source, &Default::default()).unwrap();
        let pruned = inspect_reasoning(&template, source, &Default::default()).unwrap();
        let unpruned = inspect_reasoning_unpruned(&template, &Default::default()).unwrap();
        assert_eq!(pruned, unpruned, "pruned and unpruned diverged");
        let inspected = TemplateBundle::new(
            vec![TemplateVariant {
                name: "default".into(),
                source: source.into(),
                provenance: "test".into(),
            }],
            "default".into(),
            Default::default(),
        )
        .unwrap()
        .inspect();
        (pruned, inspected)
    };

    // Minimal Sharp-style template: only `medium` falls into the silent `else`.
    let sharp_minimal = "{% set effort = reasoning_effort|default('medium') %}{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}{% if enable_thinking %}<think>{% if effort in ('minimal', 'low') %}[low]{% elif effort in ('high', 'xhigh', 'max') %}[xhigh]{% endif %}{% endif %}assistant:";
    let (profile, inspected) = inspect_bundle(sharp_minimal);
    assert!(inspected.is_ok());
    assert_eq!(
        profile
            .mappings
            .iter()
            .map(|m| m.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "low", "medium", "xhigh"]
    );
    assert_eq!(profile.default_effort.as_deref(), Some("medium"));
    assert_eq!(profile.effort_domain, EffortDomain::SharedFallback);

    // Classic 3-tier template without `minimal`/`xhigh`/`max` aliases: `medium`
    // is the unique interior fallback between `low` and `high`.
    let three_tier = "{% set effort = reasoning_effort|default('medium') %}{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}{% if enable_thinking %}<think>{% if effort == 'low' %}[low]{% elif effort == 'high' %}[high]{% endif %}{% endif %}assistant:";
    let (profile, inspected) = inspect_bundle(three_tier);
    assert!(inspected.is_ok());
    assert_eq!(
        profile
            .mappings
            .iter()
            .map(|m| m.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "low", "medium", "high"]
    );
    assert_eq!(profile.default_effort.as_deref(), Some("medium"));
    // Outer fallback spellings must not alias to `medium`; they round/clamp normally.
    assert_eq!(
        profile.resolve(&effort("minimal")).unwrap().effort.as_deref(),
        Some("low")
    );
    assert_eq!(
        profile.resolve(&effort("xhigh")).unwrap().effort.as_deref(),
        Some("high")
    );
    assert_eq!(
        profile.resolve(&effort("max")).unwrap().effort.as_deref(),
        Some("high")
    );

    // 4-tier template where `high` is the unique interior silent fallback between
    // `low`/`medium` and `xhigh`.
    let four_tier_silent_high = "{% set effort = reasoning_effort|default('high') %}{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}{% if enable_thinking %}<think>{% if effort == 'low' %}[low]{% elif effort == 'medium' %}[medium]{% elif effort == 'xhigh' %}[xhigh]{% endif %}{% endif %}assistant:";
    let (profile, inspected) = inspect_bundle(four_tier_silent_high);
    assert!(inspected.is_ok());
    assert_eq!(
        profile
            .mappings
            .iter()
            .map(|m| m.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "low", "medium", "high", "xhigh"]
    );
    assert_eq!(profile.default_effort.as_deref(), Some("high"));

    // Disabled silent fallback: no `enable_thinking` toggle, `low`/`high` emit
    // `<think>`, and omitted/invalid/`none` emit no thinking markers.
    let silent_disabled = "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}{% if reasoning_effort == 'low' %}<think>[low]{% elif reasoning_effort == 'high' %}<think>[high]{% endif %}assistant:";
    let (profile, inspected) = inspect_bundle(silent_disabled);
    assert!(inspected.is_ok());
    assert_eq!(
        profile
            .mappings
            .iter()
            .map(|m| m.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "low", "high"]
    );
    assert_eq!(profile.default_effort.as_deref(), Some("none"));

    // Toggle defaulting to disabled (`thinking` falsy) with silent `medium` when enabled.
    let disabled_toggle_silent_medium = "{% set effort = reasoning_effort|default('medium') %}{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}{% if thinking %}<think>{% if effort == 'low' %}[low]{% elif effort == 'high' %}[high]{% endif %}{% endif %}assistant:";
    let (profile, inspected) = inspect_bundle(disabled_toggle_silent_medium);
    assert!(inspected.is_ok());
    assert_eq!(
        profile
            .mappings
            .iter()
            .map(|m| m.effort.as_str())
            .collect::<Vec<_>>(),
        ["none", "low", "medium", "high"]
    );
    assert_eq!(profile.default_effort.as_deref(), Some("none"));

    // Ambiguous silent fallbacks must remain rejected rather than guessing.
    let ambiguous_two_interior = "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}{% if enable_thinking %}<think>{% if reasoning_effort == 'low' %}[low]{% elif reasoning_effort == 'xhigh' %}[xhigh]{% endif %}{% endif %}assistant:";
    let (profile, inspected) = inspect_bundle(ambiguous_two_interior);
    assert_eq!(profile.default_effort, None);
    assert!(inspected.is_err());

    let ambiguous_outer = "{% for message in messages %}{{ message['role'] }}: {{ message['content'] }}\n{% endfor %}{% if enable_thinking %}<think>{% if reasoning_effort == 'low' %}[low]{% elif reasoning_effort == 'medium' %}[medium]{% endif %}{% endif %}assistant:";
    let (profile, inspected) = inspect_bundle(ambiguous_outer);
    assert_eq!(profile.default_effort, None);
    assert!(inspected.is_err());
}
