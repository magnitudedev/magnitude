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
    let head_dim = 128u64;
    let heads = hidden / head_dim;
    let kv_heads = 2u64;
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

fn elastic_dflash2_directory(
    hidden: u64,
    inter: u64,
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    input_basis: Option<&str>,
    trellis_encoding: Encoding,
    trellis_on_codebook: bool,
) -> Directory {
    let layers = 2u64;
    let vocab = 8192u64;
    let conv_kernel = 2u64;
    let conv_group = 16u64;
    let conv_proj_rows = 2 * conv_kernel * (hidden / conv_group);
    let rank = 256u64;
    let top_k = 16u64;
    let target_layers = vec![1u64, 2, 3, 4, 5];

    let mut metadata = vec![
        kv_str("general.architecture", "dflash"),
        kv_u32("dflash.block_count", layers as u32),
        kv_u32("dflash.context_length", 32_768),
        kv_u32("dflash.embedding_length", hidden as u32),
        kv_u32("dflash.feed_forward_length", inter as u32),
        kv_u32("dflash.attention.head_count", heads as u32),
        kv_u32("dflash.attention.head_count_kv", kv_heads as u32),
        kv_u32("dflash.attention.key_length", head_dim as u32),
        kv_u32("dflash.attention.value_length", head_dim as u32),
        kv_f32("dflash.attention.layer_norm_rms_epsilon", 1e-6),
        kv_bool("dflash.attention.causal", false),
        kv_u32("dflash.rope.dimension_count", head_dim as u32),
        kv_f32("dflash.rope.freq_base", 10_000.0),
        kv_u32("dflash.block_size", 16),
        Metadata {
            name: "dflash.target_layers".into(),
            value: Value::Array(target_layers.clone().into()),
        },
        kv_u32("dflash.vocab_size", vocab as u32),
        kv_u32("dflash.conv_kernel_size", conv_kernel as u32),
        kv_u32("dflash.conv_group_size", conv_group as u32),
        kv_u32("dflash.selector_rank", rank as u32),
        kv_u32("dflash.selector_top_k", top_k as u32),
        kv_u32("tokenizer.ggml.mask_token_id", 8000),
    ];
    if let Some(basis) = input_basis {
        metadata.push(kv_u32("magnitude.input_basis.version", 1));
        metadata.push(kv_str("magnitude.input_basis.kind", basis));
    }

    let typed = |name: &str, shape: &[u64], encoding: Encoding| TensorDescriptor {
        name: name.into(),
        shape: shape.to_vec(),
        encoding,
        offset: 0,
        nbytes: 0,
    };
    let codebook_enc = if trellis_on_codebook {
        trellis_encoding
    } else {
        Encoding::Iq4Nl
    };
    let mut tensors = vec![
        typed("fc.weight", &[hidden, target_layers.len() as u64 * hidden], trellis_encoding),
        tensor("enc.output_norm.weight", &[hidden]),
        tensor("output_norm.weight", &[hidden]),
        typed("selector_hidden.weight", &[rank, hidden], Encoding::Q8_0),
        typed("selector_predecessor.weight", &[vocab, rank], codebook_enc),
        typed("selector_successor.weight", &[vocab, rank], Encoding::Iq4Nl),
    ];
    for i in 0..layers {
        tensors.extend([
            tensor(&format!("blk.{i}.attn_norm.weight"), &[hidden]),
            tensor(&format!("blk.{i}.ffn_norm.weight"), &[hidden]),
            typed(&format!("blk.{i}.attn_q.weight"), &[heads * head_dim, hidden], trellis_encoding),
            typed(&format!("blk.{i}.attn_k.weight"), &[kv_heads * head_dim, hidden], trellis_encoding),
            typed(&format!("blk.{i}.attn_v.weight"), &[kv_heads * head_dim, hidden], trellis_encoding),
            typed(&format!("blk.{i}.attn_output.weight"), &[hidden, heads * head_dim], trellis_encoding),
            tensor(&format!("blk.{i}.attn_q_norm.weight"), &[head_dim]),
            tensor(&format!("blk.{i}.attn_k_norm.weight"), &[head_dim]),
            typed(&format!("blk.{i}.ffn_gate.weight"), &[inter, hidden], trellis_encoding),
            typed(&format!("blk.{i}.ffn_up.weight"), &[inter, hidden], trellis_encoding),
            typed(&format!("blk.{i}.ffn_down.weight"), &[hidden, inter], trellis_encoding),
            tensor(&format!("blk.{i}.attn_conv_base"), &[2, conv_kernel, hidden]),
            typed(&format!("blk.{i}.attn_conv_proj.weight"), &[conv_proj_rows, hidden], Encoding::BF16),
            tensor(&format!("blk.{i}.ffn_conv_base"), &[2, conv_kernel, hidden]),
            typed(&format!("blk.{i}.ffn_conv_proj.weight"), &[conv_proj_rows, hidden], Encoding::BF16),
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
fn dflash2_rht256_accepts_trellis_backbone_with_unrotated_selector_and_conv_proj() {
    use magnitude_family_contracts::InputBasis;

    let target = synthetic_target_48(2048, 8192);
    for encoding in [Encoding::Elastic4, Encoding::Elastic6] {
        let dir = elastic_dflash2_directory(
            2048,
            6144,
            16,
            4,
            128,
            Some("rht256"),
            encoding,
            false,
        );
        let draft = inspect(&dir, &target, &|layer| {
            LlamaFamily.layer_entry(&target, layer)
        })
        .unwrap_or_else(|e| panic!("Elastic DFlash2 ({encoding:?}) with rht256 failed: {e}"));
        assert_eq!(draft.input_basis, Some(InputBasis::Rht256 { seed: 0x5248_5432 }));
        assert_eq!(draft.method.variant(), DraftVariant::DFlash2);
    }
}

#[test]
fn dflash2_rht256_legality_rejects_missing_basis_unaligned_k_and_non_matrix_trellis() {
    // 1. Trellis backbone without `magnitude.input_basis` must be rejected.
    let target = synthetic_target_48(2048, 8192);
    let missing_basis = elastic_dflash2_directory(
        2048,
        6144,
        16,
        4,
        128,
        None,
        Encoding::Elastic4,
        false,
    );
    let err = inspect(&missing_basis, &target, &|layer| {
        LlamaFamily.layer_entry(&target, layer)
    })
    .expect_err("trellis weights without magnitude.input_basis must fail");
    assert!(
        err.to_string().contains("input_basis"),
        "expected input_basis error, got: {err}"
    );

    // 2. Trellis weight with K % 256 != 0 (inter = 384) must be rejected.
    let unaligned_k = elastic_dflash2_directory(
        2048,
        384,
        16,
        4,
        128,
        Some("rht256"),
        Encoding::Elastic4,
        false,
    );
    let err = inspect(&unaligned_k, &target, &|layer| {
        LlamaFamily.layer_entry(&target, layer)
    })
    .expect_err("trellis weight with K % 256 != 0 must fail");
    assert!(
        err.to_string().contains("256"),
        "expected K % 256 error, got: {err}"
    );

    // 3. Trellis encoding on a selector codebook (non-projection) must be rejected.
    let trellis_codebook = elastic_dflash2_directory(
        2048,
        6144,
        16,
        4,
        128,
        Some("rht256"),
        Encoding::Elastic4,
        true,
    );
    let err = inspect(&trellis_codebook, &target, &|layer| {
        LlamaFamily.layer_entry(&target, layer)
    })
    .expect_err("trellis encoding on selector_predecessor codebook must fail");
    assert!(
        err.to_string().contains("selector_predecessor.weight"),
        "expected selector_predecessor error, got: {err}"
    );
}

#[test]
fn dflash_logit_scale_accepts_unit_and_rejects_non_unit_explicitly() {
    let target = synthetic_target_48(2304, 201_024);
    let with_logit_scale = |scale: f32| {
        let mut dir = inkling2_mini_dflash2_directory(Some("after_correction"));
        dir.metadata.push(kv_f32("dflash.logit_scale", scale));
        inspect(&dir, &target, &|layer| LlamaFamily.layer_entry(&target, layer))
    };

    with_logit_scale(1.0).expect("dflash.logit_scale = 1.0 must inspect cleanly (#1006)");

    for non_unit in [0.5, 2.0] {
        let err = with_logit_scale(non_unit).expect_err("non-unit logit_scale must be refused");
        assert!(
            matches!(err, magnitude_family_dflash::Error::Geometry(_)),
            "dflash.logit_scale = {non_unit} must fail with Error::Geometry, got {err:?}"
        );
    }

    for invalid in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        let err = with_logit_scale(invalid).expect_err("non-positive/non-finite logit_scale must fail");
        assert!(
            matches!(err, magnitude_family_dflash::Error::Metadata { .. }),
            "dflash.logit_scale = {invalid} must fail with Error::Metadata, got {err:?}"
        );
    }
}
