//! Self-contained interpretation tests for `DFlash2DraftModel` (matching
//! `incoai/Inkling-2-Mini-DFlash2` geometry, `selector_softcap_mode`, and
//! `TapPoint::Exit` at `target_layers = [5, 23, 41, 48]`).

use magnitude_artifacts::{
    gguf::{ByteOrder, Directory, Encoding, Metadata, Scalar, TensorDescriptor, Value},
    ArtifactIdentity, PackageIdentity, TokenId,
};
use magnitude_family_contracts::{
    BlockAttention, BlockLayout, DraftDefinition, DraftEmbedding, DraftFusion, DraftMask,
    DraftMethod, DraftVariant, ModelDefinition, ModelFamily, SelectorSoftcapMode, SublayerIndex,
    TapPoint,
};
use magnitude_family_dflash::{inspect, Error};
use magnitude_family_llama::LlamaFamily;

fn kv_str(name: &str, v: &str) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Scalar(Scalar::String(v.into())),
    }
}

fn kv_u32(name: &str, v: u32) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Scalar(Scalar::Unsigned(u64::from(v))),
    }
}

fn kv_f32(name: &str, v: f32) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Scalar(Scalar::Float(f64::from(v))),
    }
}

fn kv_bool(name: &str, v: bool) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Scalar(Scalar::Bool(v)),
    }
}

fn tensor(name: &str, shape: &[u64]) -> TensorDescriptor {
    TensorDescriptor {
        name: name.into(),
        shape: shape.to_vec(),
        encoding: Encoding::BF16,
        offset: 0,
        nbytes: 0,
    }
}

fn synthetic_target_48(hidden: u64, vocab: u64) -> ModelDefinition {
    let layers = 48u64;
    let heads = 18u64;
    let kv_heads = 2u64;
    let head_dim = 128u64;
    let inter = 6912u64;
    let metadata = vec![
        kv_str("general.architecture", "llama"),
        kv_u32("llama.block_count", layers as u32),
        kv_u32("llama.context_length", 1_048_576),
        kv_u32("llama.embedding_length", hidden as u32),
        kv_u32("llama.feed_forward_length", inter as u32),
        kv_u32("llama.attention.head_count", heads as u32),
        kv_u32("llama.attention.head_count_kv", kv_heads as u32),
        kv_u32("llama.attention.key_length", head_dim as u32),
        kv_u32("llama.attention.value_length", head_dim as u32),
        kv_f32("llama.attention.layer_norm_rms_epsilon", 1e-6),
        kv_u32("llama.rope.dimension_count", head_dim as u32),
        kv_f32("llama.rope.freq_base", 10_000.0),
        kv_u32("llama.vocab_size", vocab as u32),
    ];
    let mut tensors = vec![
        tensor("token_embd.weight", &[vocab, hidden]),
        tensor("output_norm.weight", &[hidden]),
        tensor("output.weight", &[vocab, hidden]),
    ];
    for i in 0..layers {
        tensors.extend([
            tensor(&format!("blk.{i}.attn_norm.weight"), &[hidden]),
            tensor(&format!("blk.{i}.ffn_norm.weight"), &[hidden]),
            tensor(&format!("blk.{i}.attn_q.weight"), &[heads * head_dim, hidden]),
            tensor(&format!("blk.{i}.attn_k.weight"), &[kv_heads * head_dim, hidden]),
            tensor(&format!("blk.{i}.attn_v.weight"), &[kv_heads * head_dim, hidden]),
            tensor(&format!("blk.{i}.attn_output.weight"), &[hidden, heads * head_dim]),
            tensor(&format!("blk.{i}.ffn_gate.weight"), &[inter, hidden]),
            tensor(&format!("blk.{i}.ffn_up.weight"), &[inter, hidden]),
            tensor(&format!("blk.{i}.ffn_down.weight"), &[hidden, inter]),
        ]);
    }
    let dir = Directory {
        version: 3,
        byte_order: ByteOrder::Little,
        alignment: 32,
        data_offset: 0,
        metadata,
        tensors,
    };
    LlamaFamily
        .inspect(
            &dir,
            None,
            PackageIdentity {
                target: ArtifactIdentity([2; 32]),
                projector: None,
            },
        )
        .expect("synthetic 48-layer target inspects")
}

fn inkling2_mini_dflash2_directory(softcap_mode: Option<&str>) -> Directory {
    let h = 2304u64;
    let inter = 6912u64;
    let heads = 32u64;
    let kv_heads = 8u64;
    let head_dim = 128u64;
    let layers = 5u64;
    let vocab = 201_024u64;
    let conv_kernel = 2u64;
    let conv_group = 16u64;
    let conv_proj_rows = 2 * conv_kernel * (h / conv_group);
    let rank = 256u64;
    let top_k = 16u64;
    let target_layers = vec![5u64, 23, 41, 48];

    let mut metadata = vec![
        kv_str("general.architecture", "dflash"),
        kv_u32("dflash.block_count", layers as u32),
        kv_u32("dflash.context_length", 1_048_576),
        kv_u32("dflash.embedding_length", h as u32),
        kv_u32("dflash.feed_forward_length", inter as u32),
        kv_u32("dflash.attention.head_count", heads as u32),
        kv_u32("dflash.attention.head_count_kv", kv_heads as u32),
        kv_u32("dflash.attention.key_length", head_dim as u32),
        kv_u32("dflash.attention.value_length", head_dim as u32),
        kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6),
        kv_bool("dflash.attention.causal", false),
        kv_u32("dflash.attention.sliding_window", 2048),
        Metadata {
            name: "dflash.attention.sliding_window_pattern".into(),
            value: Value::Array(vec![true; layers as usize].into()),
        },
        kv_u32("dflash.rope.dimension_count", head_dim as u32),
        kv_f32("dflash.rope.freq_base", 10_000.0),
        kv_u32("dflash.block_size", 8),
        Metadata {
            name: "dflash.target_layers".into(),
            value: Value::Array(target_layers.clone().into()),
        },
        kv_u32("dflash.vocab_size", vocab as u32),
        kv_u32("dflash.conv_kernel_size", conv_kernel as u32),
        kv_u32("dflash.conv_group_size", conv_group as u32),
        kv_u32("dflash.selector_rank", rank as u32),
        kv_u32("dflash.selector_top_k", top_k as u32),
        kv_f32("dflash.final_logit_softcapping", 30.0),
        kv_u32("tokenizer.ggml.mask_token_id", 200_056),
    ];
    if let Some(mode) = softcap_mode {
        metadata.push(kv_str("dflash.selector_softcap_mode", mode));
    }

    let mut tensors = vec![
        tensor("fc.weight", &[h, target_layers.len() as u64 * h]),
        tensor("enc.output_norm.weight", &[h]),
        tensor("output_norm.weight", &[h]),
        tensor("selector_hidden.weight", &[rank, h]),
        tensor("selector_predecessor.weight", &[vocab, rank]),
        tensor("selector_successor.weight", &[vocab, rank]),
    ];
    for i in 0..layers {
        tensors.extend([
            tensor(&format!("blk.{i}.attn_norm.weight"), &[h]),
            tensor(&format!("blk.{i}.ffn_norm.weight"), &[h]),
            tensor(&format!("blk.{i}.attn_q.weight"), &[heads * head_dim, h]),
            tensor(&format!("blk.{i}.attn_k.weight"), &[kv_heads * head_dim, h]),
            tensor(&format!("blk.{i}.attn_v.weight"), &[kv_heads * head_dim, h]),
            tensor(&format!("blk.{i}.attn_output.weight"), &[h, heads * head_dim]),
            tensor(&format!("blk.{i}.attn_q_norm.weight"), &[head_dim]),
            tensor(&format!("blk.{i}.attn_k_norm.weight"), &[head_dim]),
            tensor(&format!("blk.{i}.ffn_gate.weight"), &[inter, h]),
            tensor(&format!("blk.{i}.ffn_up.weight"), &[inter, h]),
            tensor(&format!("blk.{i}.ffn_down.weight"), &[h, inter]),
            tensor(&format!("blk.{i}.attn_conv_base"), &[2, conv_kernel, h]),
            tensor(&format!("blk.{i}.attn_conv_proj.weight"), &[conv_proj_rows, h]),
            tensor(&format!("blk.{i}.ffn_conv_base"), &[2, conv_kernel, h]),
            tensor(&format!("blk.{i}.ffn_conv_proj.weight"), &[conv_proj_rows, h]),
        ]);
    }
    Directory {
        version: 3,
        byte_order: ByteOrder::Little,
        alignment: 32,
        data_offset: 0,
        metadata,
        tensors,
    }
}

#[test]
fn inkling2_mini_dflash2_binds_with_after_correction_and_exit_tap() {
    let target = synthetic_target_48(2304, 201_024);
    let dir = inkling2_mini_dflash2_directory(Some("after_correction"));
    let draft: DraftDefinition = inspect(&dir, &target, &|layer| {
        LlamaFamily.layer_entry(&target, layer)
    })
    .expect("Inkling-2-Mini-DFlash2 binds");

    assert_eq!(draft.method.variant(), DraftVariant::DFlash2);
    assert_eq!(draft.blocks.len(), 5);
    assert_eq!(draft.block_size, 8);
    assert_eq!(draft.layout, BlockLayout::MaskSlots);
    assert_eq!(draft.mask, DraftMask::Token(TokenId(200_056)));
    assert_eq!(draft.logit_softcap, Some(30.0));
    assert_eq!(draft.embedding, DraftEmbedding::Target);
    assert_eq!(draft.block_attention, vec![BlockAttention::Bidirectional; 5]);
    assert!(matches!(draft.fusion, DraftFusion::Linear { .. }));
    assert_eq!(
        draft.taps,
        vec![
            TapPoint::Sublayer(SublayerIndex { block: 5, sublayer: 0 }),
            TapPoint::Sublayer(SublayerIndex { block: 23, sublayer: 0 }),
            TapPoint::Sublayer(SublayerIndex { block: 41, sublayer: 0 }),
            TapPoint::Exit,
        ]
    );
    let DraftMethod::DFlash2 { selector } = &draft.method else {
        panic!("expected DFlash2");
    };
    assert_eq!(selector.rank, 256);
    assert_eq!(selector.top_k, 16);
    assert_eq!(selector.softcap_mode, SelectorSoftcapMode::AfterCorrection);
}

#[test]
fn inkling2_mini_dflash2_softcap_mode_defaults_and_validates() {
    let target = synthetic_target_48(2304, 201_024);
    let bind = |mode: Option<&str>| {
        let dir = inkling2_mini_dflash2_directory(mode);
        inspect(&dir, &target, &|layer| {
            LlamaFamily.layer_entry(&target, layer)
        })
    };

    let DraftMethod::DFlash2 { selector } = bind(None).unwrap().method else {
        panic!("expected DFlash2");
    };
    assert_eq!(selector.softcap_mode, SelectorSoftcapMode::BeforeCorrection);

    let DraftMethod::DFlash2 { selector } = bind(Some("before_correction")).unwrap().method else {
        panic!("expected DFlash2");
    };
    assert_eq!(selector.softcap_mode, SelectorSoftcapMode::BeforeCorrection);

    assert!(matches!(
        bind(Some("during_correction")),
        Err(Error::Metadata { key, .. }) if key == "dflash.selector_softcap_mode"
    ));
}
