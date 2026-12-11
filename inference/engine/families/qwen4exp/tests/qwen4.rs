use magnitude_artifacts::{
    ArtifactIdentity, PackageIdentity,
    gguf::{Array, ByteOrder, Directory, Encoding, Metadata, Scalar, TensorDescriptor, Value},
};
use magnitude_family_contracts::{
    HistoryReads, ModelFamily, Operator, ResidualForm, Selection, SublayerIndex, TapPoint,
};
use magnitude_family_qwen4exp::Qwen4ExpFamily;

fn u32_meta(name: &str, v: u64) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Scalar(Scalar::Unsigned(v)),
    }
}

fn f32_meta(name: &str, v: f64) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Scalar(Scalar::Float(v)),
    }
}

fn str_meta(name: &str, v: &str) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Scalar(Scalar::String(v.into())),
    }
}

fn u64_arr(name: &str, values: Vec<u64>) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Array(Array::from(values)),
    }
}

fn tensor(name: impl Into<String>, dims: &[u64]) -> TensorDescriptor {
    // TensorDescriptor stores row-major shape; nbytes = elements * 2 (BF16).
    let nbytes = dims.iter().product::<u64>() * 2;
    TensorDescriptor {
        name: name.into(),
        shape: dims.to_vec(),
        encoding: Encoding::BF16,
        offset: 0,
        nbytes,
    }
}

fn f32_tensor(name: impl Into<String>, dims: &[u64]) -> TensorDescriptor {
    let nbytes = dims.iter().product::<u64>() * 4;
    TensorDescriptor {
        name: name.into(),
        shape: dims.to_vec(),
        encoding: Encoding::F32,
        offset: 0,
        nbytes,
    }
}

/// Build a synthetic 2-layer Qwen4 Dense directory (layer 0 recurrent, layer 1
/// QSA attention, optional trailing MTP block), with optional merged shared-input
/// tensors and tied embeddings.
fn synthetic_qwen4_dense(
    merged: bool,
    tied: bool,
    mtp_compress_ratio: Option<u64>,
) -> Directory {
    const VOCAB: u64 = 64;
    const HIDDEN: u64 = 16;
    const INTERMEDIATE: u64 = 32;
    const HEADS: u64 = 2;
    const KV_HEADS: u64 = 1;
    const HEAD_DIM: u64 = 8;
    const ROPE_DIM: u64 = 4;
    const STREAMS: u64 = 4;
    const WIDE: u64 = STREAMS * HIDDEN;
    const RANK: u64 = 8;
    const IDX_HEADS: u64 = 2;
    const IDX_DIM: u64 = 8;
    const IDX_TOP_K: u64 = 16;
    const CONV_K: u64 = 4;
    const K_HEADS: u64 = 2;
    const V_HEADS: u64 = 4;
    const STATE_SIZE: u64 = 4;
    const INNER: u64 = V_HEADS * STATE_SIZE;
    const CHANNELS: u64 = (2 * K_HEADS + V_HEADS) * STATE_SIZE;

    let n_layers = 2u64;
    let has_mtp = mtp_compress_ratio.is_some();
    let block_count = n_layers + u64::from(has_mtp);
    let mut ratios = vec![0u64, 4];
    if let Some(r) = mtp_compress_ratio {
        ratios.push(r);
    }

    let mut metadata = vec![
        str_meta("general.architecture", "qwen4exp"),
        u32_meta("qwen4exp.block_count", block_count),
        u32_meta("qwen4exp.context_length", 128),
        u32_meta("qwen4exp.embedding_length", HIDDEN),
        u32_meta("qwen4exp.feed_forward_length", INTERMEDIATE),
        u32_meta("qwen4exp.attention.head_count", HEADS),
        u32_meta("qwen4exp.attention.head_count_kv", KV_HEADS),
        u32_meta("qwen4exp.attention.key_length", HEAD_DIM),
        u32_meta("qwen4exp.attention.value_length", HEAD_DIM),
        f32_meta("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6),
        u32_meta("qwen4exp.full_attention_interval", 2),
        u32_meta("qwen4exp.rope.dimension_count", ROPE_DIM),
        f32_meta("qwen4exp.rope.freq_base", 10_000.0),
        u64_arr("qwen4exp.rope.dimension_sections", vec![1, 1, 0, 0]),
        u32_meta("qwen4exp.ssm.conv_kernel", CONV_K),
        u32_meta("qwen4exp.ssm.state_size", STATE_SIZE),
        u32_meta("qwen4exp.ssm.group_count", K_HEADS),
        u32_meta("qwen4exp.ssm.time_step_rank", V_HEADS),
        u32_meta("qwen4exp.ssm.inner_size", INNER),
        u32_meta("qwen4exp.hyper_connection.count", STREAMS),
        u32_meta("qwen4exp.hyper_connection.low_rank", RANK),
        u32_meta("qwen4exp.attention.indexer.head_count", IDX_HEADS),
        u32_meta("qwen4exp.attention.indexer.key_length", IDX_DIM),
        u32_meta("qwen4exp.attention.indexer.top_k", IDX_TOP_K),
        u64_arr("qwen4exp.attention.compress_ratios", ratios),
    ];
    if has_mtp {
        metadata.push(u32_meta("qwen4exp.nextn_predict_layers", 1));
    }

    let mut tensors = vec![
        tensor("token_embd.weight", &[VOCAB, HIDDEN]),
        f32_tensor("output_hc_norm.weight", &[WIDE]),
        tensor("output_hc_down.weight", &[RANK, WIDE]),
        tensor("output_hc_up.weight", &[WIDE, RANK]),
    ];
    if !tied {
        tensors.push(tensor("output.weight", &[VOCAB, HIDDEN]));
    }

    let push_hc = |tensors: &mut Vec<TensorDescriptor>, prefix: &str, site: &str| {
        tensors.push(f32_tensor(format!("{prefix}{site}_norm.weight"), &[WIDE]));
        tensors.push(tensor(format!("{prefix}{site}_up.weight"), &[WIDE, RANK]));
        if merged {
            tensors.push(tensor(
                format!("{prefix}{site}_down_inject.weight"),
                &[RANK + STREAMS, WIDE],
            ));
        } else {
            tensors.push(tensor(format!("{prefix}{site}_down.weight"), &[RANK, WIDE]));
            tensors.push(tensor(
                format!("{prefix}{site}_inject.weight"),
                &[STREAMS, WIDE],
            ));
        }
    };

    let push_dense_ffn = |tensors: &mut Vec<TensorDescriptor>, prefix: &str| {
        tensors.push(tensor(
            format!("{prefix}ffn_gate.weight"),
            &[INTERMEDIATE, HIDDEN],
        ));
        tensors.push(tensor(
            format!("{prefix}ffn_up.weight"),
            &[INTERMEDIATE, HIDDEN],
        ));
        tensors.push(tensor(
            format!("{prefix}ffn_down.weight"),
            &[HIDDEN, INTERMEDIATE],
        ));
    };

    let push_attn = |tensors: &mut Vec<TensorDescriptor>, prefix: &str| {
        tensors.push(tensor(
            format!("{prefix}attn_q.weight"),
            &[HEADS * HEAD_DIM * 2, HIDDEN],
        ));
        tensors.push(tensor(
            format!("{prefix}attn_k.weight"),
            &[KV_HEADS * HEAD_DIM, HIDDEN],
        ));
        tensors.push(tensor(
            format!("{prefix}attn_v.weight"),
            &[KV_HEADS * HEAD_DIM, HIDDEN],
        ));
        tensors.push(tensor(
            format!("{prefix}attn_output.weight"),
            &[HIDDEN, HEADS * HEAD_DIM],
        ));
        tensors.push(f32_tensor(format!("{prefix}attn_q_norm.weight"), &[HEAD_DIM]));
        tensors.push(f32_tensor(format!("{prefix}attn_k_norm.weight"), &[HEAD_DIM]));
        tensors.push(tensor(
            format!("{prefix}indexer.q_proj.weight"),
            &[IDX_HEADS * IDX_DIM, HIDDEN],
        ));
        tensors.push(tensor(
            format!("{prefix}indexer.k_proj.weight"),
            &[IDX_DIM, HIDDEN],
        ));
        tensors.push(f32_tensor(
            format!("{prefix}indexer.q_norm.weight"),
            &[IDX_DIM],
        ));
        tensors.push(f32_tensor(
            format!("{prefix}indexer.k_norm.weight"),
            &[IDX_DIM],
        ));
    };

    // Layer 0: Gated DeltaNet + Dense FFN
    {
        let p = "blk.0.";
        push_hc(&mut tensors, p, "hc_attn");
        push_hc(&mut tensors, p, "hc_ffn");
        if merged {
            tensors.push(tensor(
                format!("{p}attn_qkv_gate.weight"),
                &[CHANNELS + INNER, HIDDEN],
            ));
            tensors.push(tensor(
                format!("{p}ssm_beta_alpha.weight"),
                &[2 * V_HEADS, HIDDEN],
            ));
        } else {
            tensors.push(tensor(format!("{p}attn_qkv.weight"), &[CHANNELS, HIDDEN]));
            tensors.push(tensor(format!("{p}attn_gate.weight"), &[INNER, HIDDEN]));
            tensors.push(tensor(format!("{p}ssm_beta.weight"), &[V_HEADS, HIDDEN]));
            tensors.push(tensor(format!("{p}ssm_alpha.weight"), &[V_HEADS, HIDDEN]));
        }
        tensors.push(f32_tensor(format!("{p}ssm_conv1d.weight"), &[CHANNELS, CONV_K]));
        tensors.push(f32_tensor(format!("{p}ssm_dt.bias"), &[V_HEADS]));
        tensors.push(f32_tensor(format!("{p}ssm_a"), &[V_HEADS]));
        tensors.push(f32_tensor(format!("{p}ssm_norm.weight"), &[STATE_SIZE]));
        tensors.push(tensor(format!("{p}ssm_out.weight"), &[HIDDEN, INNER]));
        push_dense_ffn(&mut tensors, p);
    }

    // Layer 1: QSA Attention + Dense FFN
    {
        let p = "blk.1.";
        push_hc(&mut tensors, p, "hc_attn");
        push_hc(&mut tensors, p, "hc_ffn");
        push_attn(&mut tensors, p);
        push_dense_ffn(&mut tensors, p);
    }

    // Optional Layer 2: MTP Prediction Head (Dense + HyperConnections)
    if has_mtp {
        let p = "blk.2.";
        tensors.push(f32_tensor(format!("{p}nextn.enorm.weight"), &[HIDDEN]));
        tensors.push(f32_tensor(format!("{p}nextn.hnorm.weight"), &[WIDE]));
        tensors.push(tensor(
            format!("{p}nextn.eh_proj.weight"),
            &[HIDDEN, 2 * HIDDEN],
        ));
        tensors.push(f32_tensor(format!("{p}nextn.hc_head_norm.weight"), &[WIDE]));
        tensors.push(tensor(
            format!("{p}nextn.hc_head_down.weight"),
            &[RANK, WIDE],
        ));
        tensors.push(tensor(format!("{p}nextn.hc_head_up.weight"), &[WIDE, RANK]));
        push_hc(&mut tensors, p, "hc_attn");
        push_hc(&mut tensors, p, "hc_ffn");
        push_attn(&mut tensors, p);
        push_dense_ffn(&mut tensors, p);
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

fn identity() -> PackageIdentity {
    PackageIdentity {
        target: ArtifactIdentity([4; 32]),
        projector: None,
    }
}

#[test]
fn qwen4_dense_without_ple_and_tied_embeddings_is_accepted() {
    let dir = synthetic_qwen4_dense(false, true, None);
    let def = magnitude_family_qwen4exp::inspect_components(&dir, None, identity()).unwrap();
    assert!(matches!(
        def.decoder.residual,
        ResidualForm::HyperConnections(_)
    ));
    assert_eq!(def.decoder.blocks.len(), 2);
    assert_eq!(def.decoder.exit.output.name, "token_embd.weight");
    assert!(def.head.is_none());
    for block in &def.decoder.blocks {
        assert_eq!(block.sublayers.len(), 2);
        assert!(matches!(block.sublayers[1].op, Operator::DenseFfn(_)));
    }
}

#[test]
fn qwen4_dense_with_merged_shared_input_tensors_is_accepted() {
    let dir = synthetic_qwen4_dense(true, false, None);
    let def = magnitude_family_qwen4exp::inspect_components(&dir, None, identity()).unwrap();
    assert_eq!(def.decoder.blocks.len(), 2);
    assert_eq!(def.decoder.exit.output.name, "output.weight");
}

#[test]
fn qwen4_dense_with_qsa_and_unselected_mtp_heads_are_accepted() {
    for (ratio, expect_selected) in [(0, false), (4, true)] {
        let dir = synthetic_qwen4_dense(true, false, Some(ratio));
        let def = magnitude_family_qwen4exp::inspect_components(&dir, None, identity()).unwrap();
        let head = def.head.as_ref().expect("built-in MTP head");
        let Operator::Attention(attn) = &head.blocks[0].blocks[0].sublayers[0].op else {
            panic!("MTP head must attend");
        };
        assert_eq!(
            matches!(attn.fresh().reads, HistoryReads::Selected(Selection::Own(_))),
            expect_selected,
            "compress_ratio={ratio}"
        );
        assert!(matches!(
            head.blocks[0].blocks[0].sublayers[1].op,
            Operator::DenseFfn(_)
        ));
    }
}

#[test]
fn qwen4exp_layer_entry_maps_completed_layer_ids_to_next_entry_or_exit() {
    let dir = synthetic_qwen4_dense(false, false, None);
    let def = magnitude_family_qwen4exp::inspect_components(&dir, None, identity()).unwrap();
    // 2 decoder blocks (indices 0 and 1): completed layer 0 enters block 1,
    // completed layer 1 (and explicit block count 2) tap Exit, and 3 errors.
    assert_eq!(
        Qwen4ExpFamily.layer_entry(&def, 0).unwrap(),
        TapPoint::Sublayer(SublayerIndex { block: 1, sublayer: 0 })
    );
    assert_eq!(Qwen4ExpFamily.layer_entry(&def, 1).unwrap(), TapPoint::Exit);
    assert_eq!(Qwen4ExpFamily.layer_entry(&def, 2).unwrap(), TapPoint::Exit);
    assert!(Qwen4ExpFamily.layer_entry(&def, 3).is_err());
}

#[test]
fn custom_prediction_package_without_unsloth_flag_and_with_target_ple_metadata_binds() {
    let target_dir = synthetic_qwen4_dense(true, false, None);
    let target = magnitude_family_qwen4exp::inspect_components(&target_dir, None, identity())
        .expect("target inspects");

    // Extract a standalone MTP package from the trailing prediction block WITHOUT Unsloth's
    // proprietary `qwen4exp.nextn_shared_target_tensors` key, while retaining target PLE and
    // vocab_size metadata keys that custom extractors copy from the target header.
    let mut draft = synthetic_qwen4_dense(true, false, Some(0));
    draft
        .tensors
        .retain(|tensor| tensor.name.starts_with("blk.2."));
    draft
        .metadata
        .push(u32_meta("qwen4exp.embedding_length_per_layer_input", 1024));
    draft
        .metadata
        .push(u64_arr("qwen4exp.ple.layers", vec![1]));
    draft
        .metadata
        .push(u32_meta("qwen4exp.ple.ngram_size", 3));
    draft
        .metadata
        .push(u32_meta("qwen4exp.vocab_size", target.decoder.vocabulary));

    let head = magnitude_family_qwen4exp::inspect_head(&draft, &target)
        .expect("custom MTP drafter sharing target tables without Unsloth flag must bind");
    assert_eq!(
        head.component,
        magnitude_family_contracts::HeadComponent::Draft
    );

    // Explicit `nextn_shared_target_tensors = true` (Unsloth convention) still binds.
    let mut unsloth = draft.clone();
    unsloth.metadata.push(Metadata {
        name: "qwen4exp.nextn_shared_target_tensors".into(),
        value: Value::Scalar(Scalar::Bool(true)),
    });
    assert!(magnitude_family_qwen4exp::inspect_head(&unsloth, &target).is_ok());

    // Explicit `nextn_shared_target_tensors = false` is refused with a clear mismatch.
    let mut explicit_false = draft.clone();
    explicit_false.metadata.push(Metadata {
        name: "qwen4exp.nextn_shared_target_tensors".into(),
        value: Value::Scalar(Scalar::Bool(false)),
    });
    let err = magnitude_family_qwen4exp::inspect_head(&explicit_false, &target)
        .expect_err("explicit nextn_shared_target_tensors = false must be rejected");
    assert!(
        err.to_string().contains("nextn_shared_target_tensors"),
        "unexpected error: {err}"
    );

    // Bundling token_embd.weight or output.weight is refused as non-shared.
    let mut bundled = draft.clone();
    bundled
        .tensors
        .push(tensor("token_embd.weight", &[target.decoder.vocabulary, target.decoder.hidden]));
    let err = magnitude_family_qwen4exp::inspect_head(&bundled, &target)
        .expect_err("MTP drafter bundling token_embd.weight must be rejected");
    assert!(
        err.to_string().contains("token_embd.weight"),
        "unexpected error: {err}"
    );

    // Mismatched vocab_size is refused.
    let mut bad_vocab = draft.clone();
    bad_vocab
        .metadata
        .retain(|entry| entry.name != "qwen4exp.vocab_size");
    bad_vocab
        .metadata
        .push(u32_meta("qwen4exp.vocab_size", target.decoder.vocabulary + 1));
    let err = magnitude_family_qwen4exp::inspect_head(&bad_vocab, &target)
        .expect_err("MTP drafter with different vocab_size must be rejected");
    assert!(
        err.to_string().contains("vocabulary"),
        "unexpected error: {err}"
    );
}
