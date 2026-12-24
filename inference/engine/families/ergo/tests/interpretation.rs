use magnitude_artifacts::{
    ArtifactIdentity, PackageIdentity,
    gguf::{ByteOrder, Directory, Encoding, Metadata, Scalar, Strings, TensorDescriptor, Value},
};
use magnitude_family_common::rotary;
use magnitude_family_contracts::{
    ActivationDType, ActivationFunction, EmbeddingScale, ExitNorm, ExpertSelection, FamilyId,
    FeedForwardUp, HeadNorm, HistoryRows, ImportTransform, InputNorm, ModelFamily, Operator,
    OutputForm, QueryProjection, ResidualForm, Rotary, RotaryLayout, RouteNormalization,
    RoutedInputBasis, RouterInput, RowProducer, RowRange, ScaleCodes, ScaledActivations,
    ScoreFunction, SharedExpertGate, TokenDomain, ValueSource,
};
use magnitude_family_ergo::{ErgoFamily, inspect_components};

fn identity() -> PackageIdentity {
    PackageIdentity {
        target: ArtifactIdentity([7; 32]),
        projector: None,
    }
}

fn kv_str(name: &str, value: &str) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Scalar(Scalar::String(value.into())),
    }
}

fn kv_u32(name: &str, value: u64) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Scalar(Scalar::Unsigned(value)),
    }
}

fn kv_f32(name: &str, value: f64) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Scalar(Scalar::Float(value)),
    }
}

fn kv_bool(name: &str, value: bool) -> Metadata {
    Metadata {
        name: name.into(),
        value: Value::Scalar(Scalar::Bool(value)),
    }
}

fn tensor(name: impl Into<String>, shape: Vec<u64>, encoding: Encoding) -> TensorDescriptor {
    TensorDescriptor {
        name: name.into(),
        shape,
        encoding,
        offset: 0,
        nbytes: 0,
    }
}

struct SyntheticErgo {
    layers: u64,
    hidden: u64,
    heads: u64,
    kv_heads: u64,
    head_dim: u64,
    vocab: u64,
    dense_ffn: u64,
    experts: u64,
    selected: u64,
    moe_ffn: u64,
    shared_ffn: u64,
    sliding_window: u64,
    global_scale: Option<f64>,
    mxfp8_non_routed: bool,
}

impl Default for SyntheticErgo {
    fn default() -> Self {
        Self {
            layers: 4,
            hidden: 128,
            heads: 4,
            kv_heads: 2,
            head_dim: 32,
            vocab: 256,
            dense_ffn: 256,
            experts: 8,
            selected: 2,
            moe_ffn: 64,
            shared_ffn: 128,
            sliding_window: 512,
            global_scale: Some(2.0),
            mxfp8_non_routed: false,
        }
    }
}

fn build_ergo_directory(spec: &SyntheticErgo) -> Directory {
    let is_swa: Vec<bool> = (0..spec.layers).map(|i| (i + 1) % 4 != 0).collect();
    let layer_is_moe: Vec<bool> = (0..spec.layers).map(|i| i >= 1).collect();

    let mut metadata = vec![
        kv_str("general.architecture", "ergo"),
        kv_u32("ergo.block_count", spec.layers),
        kv_u32("ergo.context_length", 131_072),
        kv_u32("ergo.embedding_length", spec.hidden),
        kv_u32("ergo.feed_forward_length", spec.dense_ffn),
        kv_u32("ergo.leading_dense_block_count", 1),
        kv_u32("ergo.attention.head_count", spec.heads),
        kv_u32("ergo.attention.head_count_kv", spec.kv_heads),
        kv_u32("ergo.attention.key_length", spec.head_dim),
        kv_u32("ergo.attention.value_length", spec.head_dim),
        kv_f32("ergo.attention.layer_norm_rms_epsilon", 1e-6),
        kv_u32("ergo.attention.sliding_window", spec.sliding_window),
        Metadata {
            name: "ergo.attention.sliding_window_pattern".into(),
            value: Value::Array(is_swa.clone().into()),
        },
        kv_f32("ergo.rope.freq_base", 1_000_000.0),
        kv_u32("ergo.rope.dimension_count", spec.head_dim),
        kv_u32("ergo.vocab_size", spec.vocab),
        kv_u32("ergo.expert_count", spec.experts),
        kv_u32("ergo.expert_used_count", spec.selected),
        kv_u32("ergo.expert_feed_forward_length", spec.moe_ffn),
        kv_u32("ergo.expert_shared_feed_forward_length", spec.shared_ffn),
        kv_f32("ergo.expert_weights_scale", 2.5),
        kv_bool("ergo.expert_weights_norm", true),
        kv_u32("ergo.expert_gating_func", 2),
        Metadata {
            name: "ergo.layer_is_moe".into(),
            value: Value::Array(layer_is_moe.clone().into()),
        },
    ];
    if let Some(scale) = spec.global_scale {
        metadata.push(kv_f32("ergo.attention.global_scale", scale));
    }

    let mut tensors = Vec::new();
    let mut recipe_tensors: Vec<String> = Vec::new();
    let mut recipe_ids: Vec<String> = Vec::new();

    let push_matrix = |tensors: &mut Vec<TensorDescriptor>,
                       recipe_tensors: &mut Vec<String>,
                       recipe_ids: &mut Vec<String>,
                       name: String,
                       rows: u64,
                       cols: u64,
                       record_recipe: bool| {
        if spec.mxfp8_non_routed {
            let scale = format!("{}.scale", name.strip_suffix(".weight").unwrap());
            tensors.push(tensor(name.clone(), vec![rows, cols], Encoding::F8E4M3));
            tensors.push(tensor(scale, vec![rows, cols / 32], Encoding::I8));
            if record_recipe {
                recipe_tensors.push(name);
                recipe_ids.push(ScaledActivations::V1_MXFP8_UE8M0.into());
            }
        } else {
            tensors.push(tensor(name, vec![rows, cols], Encoding::BF16));
        }
    };

    push_matrix(
        &mut tensors,
        &mut recipe_tensors,
        &mut recipe_ids,
        "token_embd.weight".into(),
        spec.vocab,
        spec.hidden,
        false,
    );
    tensors.push(tensor("output_norm.weight", vec![spec.hidden], Encoding::BF16));
    push_matrix(
        &mut tensors,
        &mut recipe_tensors,
        &mut recipe_ids,
        "output.weight".into(),
        spec.vocab,
        spec.hidden,
        true,
    );

    let h = spec.hidden;
    let q_rows = spec.heads * spec.head_dim;
    let kv_rows = spec.kv_heads * spec.head_dim;

    for i in 0..spec.layers {
        let p = format!("blk.{i}.");
        tensors.push(tensor(format!("{p}attn_norm.weight"), vec![h], Encoding::BF16));
        push_matrix(
            &mut tensors,
            &mut recipe_tensors,
            &mut recipe_ids,
            format!("{p}attn_q.weight"),
            q_rows,
            h,
            true,
        );
        push_matrix(
            &mut tensors,
            &mut recipe_tensors,
            &mut recipe_ids,
            format!("{p}attn_k.weight"),
            kv_rows,
            h,
            true,
        );
        push_matrix(
            &mut tensors,
            &mut recipe_tensors,
            &mut recipe_ids,
            format!("{p}attn_v.weight"),
            kv_rows,
            h,
            true,
        );
        tensors.push(tensor(
            format!("{p}attn_q_norm.weight"),
            vec![spec.head_dim],
            Encoding::BF16,
        ));
        tensors.push(tensor(
            format!("{p}attn_k_norm.weight"),
            vec![spec.head_dim],
            Encoding::BF16,
        ));
        push_matrix(
            &mut tensors,
            &mut recipe_tensors,
            &mut recipe_ids,
            format!("{p}attn_output.weight"),
            h,
            q_rows,
            true,
        );
        tensors.push(tensor(
            format!("{p}post_attention_norm.weight"),
            vec![h],
            Encoding::BF16,
        ));
        tensors.push(tensor(
            format!("{p}post_attention_res_scale.weight"),
            vec![h],
            Encoding::BF16,
        ));

        tensors.push(tensor(format!("{p}ffn_norm.weight"), vec![h], Encoding::BF16));
        if layer_is_moe[i as usize] {
            tensors.push(tensor(
                format!("{p}ffn_gate_inp.weight"),
                vec![spec.experts, h],
                Encoding::BF16,
            ));
            tensors.push(tensor(
                format!("{p}exp_probs_b.bias"),
                vec![spec.experts],
                Encoding::F32,
            ));
            tensors.push(tensor(
                format!("{p}ffn_up_exps.weight"),
                vec![spec.experts, spec.moe_ffn, h],
                Encoding::Mxfp4,
            ));
            tensors.push(tensor(
                format!("{p}ffn_down_exps.weight"),
                vec![spec.experts, h, spec.moe_ffn],
                Encoding::Mxfp4,
            ));
            tensors.push(tensor(
                format!("{p}ffn_exp_out_norm.weight"),
                vec![spec.experts, h],
                Encoding::BF16,
            ));
            push_matrix(
                &mut tensors,
                &mut recipe_tensors,
                &mut recipe_ids,
                format!("{p}ffn_up_shexp.weight"),
                spec.shared_ffn,
                h,
                true,
            );
            push_matrix(
                &mut tensors,
                &mut recipe_tensors,
                &mut recipe_ids,
                format!("{p}ffn_down_shexp.weight"),
                h,
                spec.shared_ffn,
                true,
            );
            tensors.push(tensor(
                format!("{p}ffn_shexp_out_norm.weight"),
                vec![h],
                Encoding::BF16,
            ));
        } else {
            push_matrix(
                &mut tensors,
                &mut recipe_tensors,
                &mut recipe_ids,
                format!("{p}ffn_up.weight"),
                spec.dense_ffn,
                h,
                true,
            );
            push_matrix(
                &mut tensors,
                &mut recipe_tensors,
                &mut recipe_ids,
                format!("{p}ffn_down.weight"),
                h,
                spec.dense_ffn,
                true,
            );
        }
        tensors.push(tensor(
            format!("{p}post_ffw_norm.weight"),
            vec![h],
            Encoding::BF16,
        ));
        tensors.push(tensor(
            format!("{p}post_ffw_res_scale.weight"),
            vec![h],
            Encoding::BF16,
        ));
    }

    if !recipe_tensors.is_empty() {
        metadata.push(kv_u32("ergo.operand_recipe.version", 1));
        metadata.push(Metadata {
            name: "ergo.operand_recipe.tensors".into(),
            value: Value::Array(
                Strings::from_iter(recipe_tensors.iter().map(String::as_str)).into(),
            ),
        });
        metadata.push(Metadata {
            name: "ergo.operand_recipe.recipes".into(),
            value: Value::Array(Strings::from_iter(recipe_ids.iter().map(String::as_str)).into()),
        });
    }

    Directory {
        version: 3,
        byte_order: ByteOrder::Little,
        alignment: 32,
        metadata,
        tensors,
        data_offset: 0,
    }
}

#[test]
fn interprets_bf16_mxfp4_ergo_model() {
    let spec = SyntheticErgo::default();
    let dir = build_ergo_directory(&spec);
    assert!(ErgoFamily.recognizes(&dir));

    let def = inspect_components(&dir, None, identity()).expect("valid Ergo BF16+MXFP4 definition");
    def.validate().expect("definition validates");

    assert_eq!(def.family, FamilyId("ergo".into()));
    assert_eq!(def.decoder.activation_dtype, ActivationDType::BF16);
    assert_eq!(def.decoder.residual, ResidualForm::Single);
    assert_eq!(def.decoder.entry.scale, EmbeddingScale::Unit);
    assert_eq!(def.decoder.entry.embedding.name, "token_embd.weight");
    assert_eq!(def.decoder.exit.output.name, "output.weight");
    assert!(matches!(def.decoder.exit.norm, ExitNorm::Rms(ref n) if n.weight.name == "output_norm.weight"));
    assert_eq!(def.decoder.blocks.len(), 4);

    let expected_perm = rotary::half_split_rows(spec.head_dim, spec.head_dim);
    let base_scale = 1.0 / (spec.head_dim as f64).sqrt();

    // Block 0: local SWA + dense squared-ReLU FFN.
    let b0 = &def.decoder.blocks[0];
    assert_eq!(b0.sublayers.len(), 2);
    assert!(matches!(b0.sublayers[0].input, InputNorm::Rms(ref n) if n.weight.name == "blk.0.attn_norm.weight"));
    match &b0.sublayers[0].output {
        OutputForm::GatedPostNorm {
            norm,
            residual_scale,
        } => {
            assert_eq!(norm.weight.name, "blk.0.post_attention_norm.weight");
            assert_eq!(
                norm.weight.transforms,
                vec![ImportTransform::MultiplyBySigmoid {
                    tensor: "blk.0.post_attention_res_scale.weight".into(),
                }]
            );
            assert_eq!(residual_scale.name, "blk.0.post_attention_res_scale.weight");
            assert_eq!(
                residual_scale.transforms,
                vec![ImportTransform::SphericalResidualSkip]
            );
        }
        other => panic!("expected GatedPostNorm, got {other:?}"),
    }
    match &b0.sublayers[0].op {
        Operator::Attention(attn) => {
            assert_eq!(attn.scale, base_scale);
            assert!(matches!(
                &attn.rotary,
                Rotary::Table { layout, .. } if *layout == RotaryLayout::HALF_SPLIT_LEADING
            ));
            let QueryProjection::Full(q) = &attn.query else {
                panic!("expected full query");
            };
            assert_eq!(q.transforms, vec![expected_perm.clone()]);
            let HeadNorm::Rms(qn) = &attn.query_norm else {
                panic!("expected RMS query norm");
            };
            assert_eq!(qn.weight.transforms, vec![expected_perm.clone()]);
            let HistoryRows::Own(RowProducer::Projected(rows)) = &attn.fresh().rows else {
                panic!("expected projected rows");
            };
            assert_eq!(rows.domain, TokenDomain::Window { tokens: 512 });
            assert_eq!(rows.key.transforms, vec![expected_perm.clone()]);
            let HeadNorm::Rms(kn) = &rows.key_norm else {
                panic!("expected RMS key norm");
            };
            assert_eq!(kn.weight.transforms, vec![expected_perm.clone()]);
            let ValueSource::Projected(v) = &rows.value else {
                panic!("expected projected value");
            };
            assert!(v.transforms.is_empty());
        }
        other => panic!("expected Attention, got {other:?}"),
    }
    match &b0.sublayers[1].op {
        Operator::DenseFfn(ffn) => {
            assert_eq!(ffn.intermediate, spec.dense_ffn);
            assert!(matches!(
                ffn.up,
                FeedForwardUp::Plain {
                    activation: ActivationFunction::ReluSquared,
                    ..
                }
            ));
        }
        other => panic!("expected DenseFfn at block 0, got {other:?}"),
    }

    // Block 3: global NoPE attention (with global_scale) + MoE with per-expert & shared output norms.
    let b3 = &def.decoder.blocks[3];
    match &b3.sublayers[0].op {
        Operator::Attention(attn) => {
            assert_eq!(attn.rotary, Rotary::None);
            assert!((attn.scale - base_scale * 2.0).abs() < 1e-12);
            let QueryProjection::Full(q) = &attn.query else {
                panic!("expected full query");
            };
            assert!(q.transforms.is_empty());
            let HistoryRows::Own(RowProducer::Projected(rows)) = &attn.fresh().rows else {
                panic!("expected projected rows");
            };
            assert_eq!(rows.domain, TokenDomain::Token);
            assert!(rows.key.transforms.is_empty());
        }
        other => panic!("expected Attention, got {other:?}"),
    }
    match &b3.sublayers[1].op {
        Operator::RoutedFfn(moe) => {
            assert_eq!(moe.experts, spec.experts);
            assert_eq!(moe.selected, spec.selected);
            assert_eq!(moe.intermediate, spec.moe_ffn);
            assert_eq!(moe.router.input, RouterInput::Operator);
            assert_eq!(moe.router.score, ScoreFunction::Sigmoid);
            assert_eq!(
                moe.router.normalization,
                RouteNormalization::SumPlusEpsilon(1e-20)
            );
            assert_eq!(moe.router.scale, 2.5);
            assert!(matches!(
                &moe.router.selection,
                ExpertSelection::TopK { bias: Some(b), .. } if b.name == "blk.3.exp_probs_b.bias"
            ));
            assert!(matches!(
                moe.expert_up,
                FeedForwardUp::Plain {
                    activation: ActivationFunction::ReluSquared,
                    ..
                }
            ));
            let exp_norm = moe
                .expert_output_norm
                .as_ref()
                .expect("per-expert output norm");
            assert_eq!(exp_norm.weight.name, "blk.3.ffn_exp_out_norm.weight");
            assert_eq!(exp_norm.weight.shape, vec![spec.experts, spec.hidden]);
            let shared = moe.shared.as_ref().expect("shared expert");
            assert_eq!(shared.intermediate, spec.shared_ffn);
            assert_eq!(shared.gate, SharedExpertGate::None);
            let shared_norm = shared.output_norm.as_ref().expect("shared output norm");
            assert_eq!(shared_norm.weight.name, "blk.3.ffn_shexp_out_norm.weight");
            assert_eq!(shared_norm.weight.shape, vec![spec.hidden]);
        }
        other => panic!("expected RoutedFfn at block 3, got {other:?}"),
    }
    match &b3.sublayers[1].output {
        OutputForm::GatedPostNorm {
            norm,
            residual_scale,
        } => {
            assert_eq!(norm.weight.name, "blk.3.post_ffw_norm.weight");
            assert_eq!(
                norm.weight.transforms,
                vec![ImportTransform::MultiplyBySigmoid {
                    tensor: "blk.3.post_ffw_res_scale.weight".into(),
                }]
            );
            assert_eq!(residual_scale.name, "blk.3.post_ffw_res_scale.weight");
            assert_eq!(
                residual_scale.transforms,
                vec![ImportTransform::SphericalResidualSkip]
            );
        }
        other => panic!("expected GatedPostNorm, got {other:?}"),
    }
}

#[test]
fn interprets_mxfp8_mxfp4_ergo_model() {
    let spec = SyntheticErgo {
        mxfp8_non_routed: true,
        global_scale: None,
        ..SyntheticErgo::default()
    };
    let dir = build_ergo_directory(&spec);
    let def =
        inspect_components(&dir, None, identity()).expect("valid Ergo MXFP8+MXFP4 definition");
    def.validate().expect("definition validates");

    // Embedding is MXFP8 stored with Rounded activations (no operand recipe).
    assert_eq!(
        def.decoder.entry.embedding.transforms,
        vec![ImportTransform::ScaleBlocks {
            tensor: "token_embd.scale".into(),
            tile: [1, 32],
            codes: ScaleCodes::Ue8m0,
            activations: ScaledActivations::Rounded,
        }]
    );
    // Output projection has MXFP8 activation recipe.
    assert_eq!(
        def.decoder.exit.output.transforms,
        vec![ImportTransform::ScaleBlocks {
            tensor: "output.scale".into(),
            tile: [1, 32],
            codes: ScaleCodes::Ue8m0,
            activations: ScaledActivations::Mxfp8,
        }]
    );

    // Local layer 0 query has ScaleBlocks (MXFP8) followed by PermuteRows.
    let expected_perm = rotary::half_split_rows(spec.head_dim, spec.head_dim);
    let Operator::Attention(attn0) = &def.decoder.blocks[0].sublayers[0].op else {
        panic!("expected Attention");
    };
    let QueryProjection::Full(q0) = &attn0.query else {
        panic!("expected full query");
    };
    assert_eq!(
        q0.transforms,
        vec![
            ImportTransform::ScaleBlocks {
                tensor: "blk.0.attn_q.scale".into(),
                tile: [1, 32],
                codes: ScaleCodes::Ue8m0,
                activations: ScaledActivations::Mxfp8,
            },
            expected_perm,
        ]
    );

    // Global layer 3 has default global_scale = 1.0 and ScaleBlocks without PermuteRows.
    let Operator::Attention(attn3) = &def.decoder.blocks[3].sublayers[0].op else {
        panic!("expected Attention");
    };
    assert_eq!(attn3.scale, 1.0 / (spec.head_dim as f64).sqrt());
    let QueryProjection::Full(q3) = &attn3.query else {
        panic!("expected full query");
    };
    assert_eq!(
        q3.transforms,
        vec![ImportTransform::ScaleBlocks {
            tensor: "blk.3.attn_q.scale".into(),
            tile: [1, 32],
            codes: ScaleCodes::Ue8m0,
            activations: ScaledActivations::Mxfp8,
        }]
    );
}

#[test]
fn rejects_unknown_metadata_and_wrong_gating_func() {
    let spec = SyntheticErgo::default();

    let mut unknown_dir = build_ergo_directory(&spec);
    unknown_dir.metadata.push(kv_u32("ergo.unexpected_flag", 1));
    let err = inspect_components(&unknown_dir, None, identity()).unwrap_err();
    assert!(
        err.detail.contains("ergo.unexpected_flag"),
        "unexpected error: {err}"
    );

    let mut bad_gate_dir = build_ergo_directory(&spec);
    for entry in &mut bad_gate_dir.metadata {
        if entry.name == "ergo.expert_gating_func" {
            entry.value = Value::Scalar(Scalar::Unsigned(1));
        }
    }
    let err = inspect_components(&bad_gate_dir, None, identity()).unwrap_err();
    assert!(
        err.detail.contains("expert_gating_func"),
        "unexpected error: {err}"
    );
}

#[test]
fn accepts_squeezed_unit_axis_post_norm_and_residual_scale_vectors() {
    let spec = SyntheticErgo::default();
    let mut dir = build_ergo_directory(&spec);
    let h = spec.hidden;
    for t in &mut dir.tensors {
        if t.name == "blk.0.post_attention_norm.weight"
            || t.name == "blk.0.post_attention_res_scale.weight"
        {
            t.shape = vec![1, h];
        } else if t.name == "blk.0.post_ffw_norm.weight"
            || t.name == "blk.0.post_ffw_res_scale.weight"
        {
            t.shape = vec![h, 1];
        }
    }
    let def = inspect_components(&dir, None, identity()).expect("unit-axis post-norm/scale vectors");
    def.validate().expect("definition validates");

    let b0 = &def.decoder.blocks[0];
    match &b0.sublayers[0].output {
        OutputForm::GatedPostNorm {
            norm,
            residual_scale,
        } => {
            assert_eq!(norm.weight.shape, vec![h]);
            assert_eq!(
                norm.weight.transforms,
                vec![
                    ImportTransform::Flatten,
                    ImportTransform::MultiplyBySigmoid {
                        tensor: "blk.0.post_attention_res_scale.weight".into(),
                    },
                ]
            );
            assert_eq!(residual_scale.shape, vec![h]);
            assert_eq!(
                residual_scale.transforms,
                vec![
                    ImportTransform::Flatten,
                    ImportTransform::SphericalResidualSkip,
                ]
            );
        }
        other => panic!("expected GatedPostNorm, got {other:?}"),
    }
    match &b0.sublayers[1].output {
        OutputForm::GatedPostNorm {
            norm,
            residual_scale,
        } => {
            assert_eq!(norm.weight.shape, vec![h]);
            assert_eq!(
                norm.weight.transforms,
                vec![
                    ImportTransform::Flatten,
                    ImportTransform::MultiplyBySigmoid {
                        tensor: "blk.0.post_ffw_res_scale.weight".into(),
                    },
                ]
            );
            assert_eq!(residual_scale.shape, vec![h]);
            assert_eq!(
                residual_scale.transforms,
                vec![
                    ImportTransform::Flatten,
                    ImportTransform::SphericalResidualSkip,
                ]
            );
        }
        other => panic!("expected GatedPostNorm, got {other:?}"),
    }
}

fn build_rht256_ergo_directory(seed: u64) -> Directory {
    let spec = SyntheticErgo {
        hidden: 256,
        moe_ffn: 256,
        shared_ffn: 256,
        dense_ffn: 256,
        ..SyntheticErgo::default()
    };
    let mut dir = build_ergo_directory(&spec);
    dir.metadata.push(kv_u32("magnitude.input_basis.version", 1));
    dir.metadata.push(kv_str("magnitude.input_basis.kind", "rht256"));
    dir.metadata.push(kv_u32("magnitude.input_basis.seed", seed));
    for t in &mut dir.tensors {
        if let Some(stem) = t.name.strip_suffix("ffn_up_exps.weight") {
            t.name = format!("{stem}ffn_up_exps.rht256.weight");
        } else if let Some(stem) = t.name.strip_suffix("ffn_down_exps.weight") {
            t.name = format!("{stem}ffn_down_exps.rht256.weight");
        }
    }
    dir
}

#[test]
fn interprets_rht256_ergo_model() {
    let seed = 0x517C_C1B7_2722_0A95u64;
    let dir = build_rht256_ergo_directory(seed);
    let def = inspect_components(&dir, None, identity()).expect("valid rht256 Ergo definition");
    def.validate().expect("rht256 definition validates");

    // Dense blk.0 remains canonical.
    assert!(matches!(def.decoder.blocks[0].sublayers[1].op, Operator::DenseFfn(_)));

    // MoE layers 1..4 carry Rht256 basis and bind .rht256.weight; router & shared stay canonical.
    for layer in 1..4u32 {
        let Operator::RoutedFfn(moe) = &def.decoder.blocks[layer as usize].sublayers[1].op else {
            panic!("expected RoutedFfn at layer {layer}");
        };
        assert_eq!(moe.input_basis, Some(RoutedInputBasis::Rht256 { seed, layer }));
        assert_eq!(moe.router.weight.name, format!("blk.{layer}.ffn_gate_inp.weight"));
        let FeedForwardUp::Plain { up, .. } = &moe.expert_up else {
            panic!("expected plain expert_up");
        };
        assert_eq!(up.name, format!("blk.{layer}.ffn_up_exps.rht256.weight"));
        assert_eq!(
            moe.expert_down.name,
            format!("blk.{layer}.ffn_down_exps.rht256.weight")
        );
        let shared = moe.shared.as_ref().expect("shared expert");
        let FeedForwardUp::Plain { up: shared_up, .. } = &shared.up else {
            panic!("expected plain shared up");
        };
        assert_eq!(shared_up.name, format!("blk.{layer}.ffn_up_shexp.weight"));
        assert_eq!(shared.down.name, format!("blk.{layer}.ffn_down_shexp.weight"));
    }
}

#[test]
fn rejects_rht256_contract_violations() {
    let seed = 0x517C_C1B7_2722_0A95u64;

    // 1. Mixed canonical + rht256 aliases on the same layer.
    let mut mixed = build_rht256_ergo_directory(seed);
    mixed.tensors.push(tensor(
        "blk.1.ffn_up_exps.weight",
        vec![8, 256, 256],
        Encoding::Mxfp4,
    ));
    let err = inspect_components(&mixed, None, identity()).unwrap_err();
    assert!(
        err.detail.contains("cannot coexist"),
        "expected coexistence error, got: {err}"
    );

    // 2. Missing pair (drop blk.1 down .rht256.weight).
    let mut missing_pair = build_rht256_ergo_directory(seed);
    missing_pair
        .tensors
        .retain(|t| t.name != "blk.1.ffn_down_exps.rht256.weight");
    assert!(inspect_components(&missing_pair, None, identity()).is_err());

    // 3. Rotated weights without magnitude.input_basis metadata.
    let mut no_meta = build_rht256_ergo_directory(seed);
    no_meta
        .metadata
        .retain(|m| !m.name.starts_with("magnitude.input_basis."));
    let err = inspect_components(&no_meta, None, identity()).unwrap_err();
    assert!(
        err.detail.contains("without magnitude.input_basis metadata"),
        "expected missing metadata error, got: {err}"
    );

    // 4. Unsupported version.
    let mut bad_ver = build_rht256_ergo_directory(seed);
    for entry in &mut bad_ver.metadata {
        if entry.name == "magnitude.input_basis.version" {
            entry.value = Value::Scalar(Scalar::Unsigned(2));
        }
    }
    let err = inspect_components(&bad_ver, None, identity()).unwrap_err();
    assert!(
        err.detail.contains("magnitude.input_basis.version"),
        "expected version error, got: {err}"
    );

    // 5. Unsupported kind.
    let mut bad_kind = build_rht256_ergo_directory(seed);
    for entry in &mut bad_kind.metadata {
        if entry.name == "magnitude.input_basis.kind" {
            entry.value = Value::Scalar(Scalar::String("rht128".into()));
        }
    }
    let err = inspect_components(&bad_kind, None, identity()).unwrap_err();
    assert!(
        err.detail.contains("magnitude.input_basis.kind"),
        "expected kind error, got: {err}"
    );

    // 6. Absent seed key defaults to the universal fixed RHT256 mask; non-integer seed fails.
    let mut no_seed = build_rht256_ergo_directory(seed);
    no_seed
        .metadata
        .retain(|m| m.name != "magnitude.input_basis.seed");
    let def_fixed = inspect_components(&no_seed, None, identity())
        .expect("seedless rht256 should default to universal fixed mask");
    assert_eq!(
        def_fixed.decoder.input_basis,
        Some(magnitude_family_contracts::InputBasis::Rht256 {
            seed: magnitude_artifacts::gguf::RHT256_FIXED_SEED,
        })
    );
    let mut bad_seed = build_rht256_ergo_directory(seed);
    for entry in &mut bad_seed.metadata {
        if entry.name == "magnitude.input_basis.seed" {
            entry.value = Value::Scalar(Scalar::String("bad".into()));
        }
    }
    assert!(inspect_components(&bad_seed, None, identity()).is_err());

    // 7. Unknown key under magnitude.input_basis.*.
    let mut unknown_key = build_rht256_ergo_directory(seed);
    unknown_key
        .metadata
        .push(kv_u32("magnitude.input_basis.extra", 1));
    assert!(inspect_components(&unknown_key, None, identity()).is_err());

    // 8. Duplicate tensor name.
    let mut dup = build_rht256_ergo_directory(seed);
    let clone = dup.tensors[0].clone();
    dup.tensors.push(clone);
    let err = inspect_components(&dup, None, identity()).unwrap_err();
    assert!(
        err.detail.contains("duplicate tensor name"),
        "expected duplicate tensor error, got: {err}"
    );

    // 9. H or F not divisible by 256.
    let bad_dims_spec = SyntheticErgo {
        hidden: 128,
        moe_ffn: 256,
        ..SyntheticErgo::default()
    };
    let mut bad_dims = build_ergo_directory(&bad_dims_spec);
    bad_dims.metadata.push(kv_u32("magnitude.input_basis.version", 1));
    bad_dims.metadata.push(kv_str("magnitude.input_basis.kind", "rht256"));
    bad_dims.metadata.push(kv_u32("magnitude.input_basis.seed", seed));
    let err = inspect_components(&bad_dims, None, identity()).unwrap_err();
    assert!(
        err.detail.contains("divisible by 256"),
        "expected divisibility error, got: {err}"
    );
}

#[test]
fn upstream_llamacpp_ergo_format_binds_fused_qkv_and_premerged_residual_gates() {
    let spec = SyntheticErgo {
        global_scale: None,
        ..SyntheticErgo::default()
    };
    let is_swa: Vec<bool> = (0..spec.layers).map(|i| (i + 1) % 4 != 0).collect();
    let q_rows = spec.heads * spec.head_dim;
    let kv_rows = spec.kv_heads * spec.head_dim;
    let qkv_rows = q_rows + 2 * kv_rows;

    let metadata = vec![
        kv_str("general.architecture", "ergo"),
        kv_u32("ergo.block_count", spec.layers),
        kv_u32("ergo.context_length", 1_048_576),
        kv_u32("ergo.embedding_length", spec.hidden),
        kv_u32("ergo.feed_forward_length", spec.dense_ffn),
        kv_u32("ergo.leading_dense_block_count", 1),
        kv_u32("ergo.attention.head_count", spec.heads),
        kv_u32("ergo.attention.head_count_kv", spec.kv_heads),
        kv_u32("ergo.attention.key_length", spec.head_dim),
        kv_u32("ergo.attention.value_length", spec.head_dim),
        kv_f32("ergo.attention.layer_norm_rms_epsilon", 1e-12),
        kv_u32("ergo.attention.sliding_window", spec.sliding_window),
        Metadata {
            name: "ergo.attention.sliding_window_pattern".into(),
            value: Value::Array(is_swa.clone().into()),
        },
        kv_f32("ergo.rope.freq_base", 1_000_000.0),
        kv_u32("ergo.expert_count", spec.experts),
        kv_u32("ergo.expert_used_count", spec.selected),
        kv_u32("ergo.expert_feed_forward_length", spec.moe_ffn),
        kv_u32("ergo.expert_shared_feed_forward_length", spec.shared_ffn),
        kv_u32("ergo.expert_shared_count", 1),
        kv_f32("ergo.expert_weights_scale", 2.828427),
        kv_bool("ergo.expert_weights_norm", true),
        kv_u32("ergo.expert_gating_func", 2),
    ];

    let mut tensors = vec![
        tensor("token_embd.weight", vec![spec.vocab, spec.hidden], Encoding::BF16),
        tensor("output_norm.weight", vec![spec.hidden], Encoding::F32),
        tensor("output.weight", vec![spec.vocab, spec.hidden], Encoding::BF16),
    ];
    for layer in 0..spec.layers {
        let p = format!("blk.{layer}.");
        tensors.extend([
            tensor(format!("{p}attn_norm.weight"), vec![spec.hidden], Encoding::F32),
            tensor(format!("{p}attn_qkv.weight"), vec![qkv_rows, spec.hidden], Encoding::BF16),
            tensor(format!("{p}attn_q_norm.weight"), vec![spec.head_dim], Encoding::F32),
            tensor(format!("{p}attn_k_norm.weight"), vec![spec.head_dim], Encoding::F32),
            tensor(format!("{p}attn_output.weight"), vec![spec.hidden, q_rows], Encoding::BF16),
            tensor(format!("{p}post_attention_norm.weight"), vec![spec.hidden], Encoding::F32),
            tensor(format!("{p}attn_resid_scale.weight"), vec![spec.hidden], Encoding::F32),
            tensor(format!("{p}ffn_norm.weight"), vec![spec.hidden], Encoding::F32),
            tensor(format!("{p}post_ffw_norm.weight"), vec![spec.hidden], Encoding::F32),
            tensor(format!("{p}ffn_resid_scale.weight"), vec![spec.hidden], Encoding::F32),
        ]);
        if layer == 0 {
            tensors.extend([
                tensor(format!("{p}ffn_up.weight"), vec![spec.dense_ffn, spec.hidden], Encoding::BF16),
                tensor(format!("{p}ffn_down.weight"), vec![spec.hidden, spec.dense_ffn], Encoding::BF16),
            ]);
        } else {
            tensors.extend([
                tensor(format!("{p}ffn_gate_inp.weight"), vec![spec.experts, spec.hidden], Encoding::F32),
                tensor(format!("{p}exp_probs_b.bias"), vec![spec.experts], Encoding::F32),
                tensor(format!("{p}ffn_up_exps.weight"), vec![spec.experts, spec.moe_ffn, spec.hidden], Encoding::Mxfp4),
                tensor(format!("{p}ffn_down_exps.weight"), vec![spec.experts, spec.hidden, spec.moe_ffn], Encoding::Mxfp4),
                tensor(format!("{p}ffn_post_exp_norm.weight"), vec![spec.experts, spec.hidden], Encoding::F32),
                tensor(format!("{p}ffn_up_shexp.weight"), vec![spec.shared_ffn, spec.hidden], Encoding::BF16),
                tensor(format!("{p}ffn_down_shexp.weight"), vec![spec.hidden, spec.shared_ffn], Encoding::BF16),
                tensor(format!("{p}ffn_post_shexp_norm.weight"), vec![spec.hidden], Encoding::F32),
            ]);
        }
    }

    let dir = Directory {
        version: 3,
        byte_order: ByteOrder::Little,
        alignment: 32,
        data_offset: 0,
        metadata,
        tensors,
    };
    let def = inspect_components(&dir, None, identity()).unwrap();
    let expected_perm = rotary::half_split_rows(spec.head_dim, spec.head_dim);

    // Block 0 (SWA + dense): Q and K slice attn_qkv then permute; V slices without permute;
    // residual gates are pre-merged (empty transforms).
    let b0 = &def.decoder.blocks[0];
    let Operator::Attention(attn0) = &b0.sublayers[0].op else {
        panic!("expected Attention");
    };
    let QueryProjection::Full(q0) = &attn0.query else {
        panic!("expected Full query");
    };
    assert_eq!(q0.name, "blk.0.attn_qkv.weight");
    assert_eq!(
        q0.transforms,
        vec![
            ImportTransform::Rows(RowRange { start: 0, rows: q_rows }),
            expected_perm.clone(),
        ]
    );
    let HistoryRows::Own(RowProducer::Projected(rows0)) = &attn0.fresh().rows else {
        panic!("expected Projected rows");
    };
    assert_eq!(rows0.key.name, "blk.0.attn_qkv.weight");
    assert_eq!(
        rows0.key.transforms,
        vec![
            ImportTransform::Rows(RowRange { start: q_rows, rows: kv_rows }),
            expected_perm,
        ]
    );
    let ValueSource::Projected(v0) = &rows0.value else {
        panic!("expected Projected value");
    };
    assert_eq!(v0.name, "blk.0.attn_qkv.weight");
    assert_eq!(
        v0.transforms,
        vec![ImportTransform::Rows(RowRange {
            start: q_rows + kv_rows,
            rows: kv_rows,
        })]
    );
    let OutputForm::GatedPostNorm { norm, residual_scale } = &b0.sublayers[0].output else {
        panic!("expected GatedPostNorm");
    };
    assert_eq!(norm.weight.name, "blk.0.post_attention_norm.weight");
    assert!(norm.weight.transforms.is_empty());
    assert_eq!(residual_scale.name, "blk.0.attn_resid_scale.weight");
    assert!(residual_scale.transforms.is_empty());

    // Block 3 (global NoPE + MoE): Q/K slice without PermuteRows, MoE norms use llama.cpp names.
    let b3 = &def.decoder.blocks[3];
    let Operator::Attention(attn3) = &b3.sublayers[0].op else {
        panic!("expected Attention");
    };
    let QueryProjection::Full(q3) = &attn3.query else {
        panic!("expected Full query");
    };
    assert_eq!(
        q3.transforms,
        vec![ImportTransform::Rows(RowRange { start: 0, rows: q_rows })]
    );
    let Operator::RoutedFfn(moe3) = &b3.sublayers[1].op else {
        panic!("expected RoutedFfn");
    };
    assert_eq!(
        moe3.expert_output_norm.as_ref().unwrap().weight.name,
        "blk.3.ffn_post_exp_norm.weight"
    );
    assert_eq!(
        moe3.shared.as_ref().unwrap().output_norm.as_ref().unwrap().weight.name,
        "blk.3.ffn_post_shexp_norm.weight"
    );
}

#[test]
fn community_ergo_cpp_format_and_per_layer_expert_counts_are_interpreted() {
    let spec = SyntheticErgo {
        global_scale: None,
        ..SyntheticErgo::default()
    };
    let q_rows = spec.heads * spec.head_dim;
    let kv_rows = spec.kv_heads * spec.head_dim;
    let qkv_rows = q_rows + 2 * kv_rows;
    let per_layer_experts: Vec<u64> = vec![0, 8, 6, 4];

    let metadata = vec![
        kv_str("general.architecture", "ergo"),
        kv_str("ergo.calibration.sha256", "deadbeef"),
        Metadata {
            name: "ergo.expert_preload_order".into(),
            value: Value::Array(vec![0_u64, 1, 2].into()),
        },
        kv_u32("ergo.block_count", spec.layers),
        kv_u32("ergo.context_length", 1_048_576),
        kv_u32("ergo.embedding_length", spec.hidden),
        kv_u32("ergo.feed_forward_length", spec.dense_ffn),
        kv_u32("ergo.leading_dense_block_count", 1),
        Metadata {
            name: "ergo.expert_count".into(),
            value: Value::Array(per_layer_experts.clone().into()),
        },
        Metadata {
            name: "ergo.layer_expert_counts".into(),
            value: Value::Array(per_layer_experts.clone().into()),
        },
        kv_u32("ergo.expert_used_count", spec.selected),
        kv_u32("ergo.expert_feed_forward_length", spec.moe_ffn),
        kv_u32("ergo.expert_shared_feed_forward_length", spec.shared_ffn),
        kv_u32("ergo.attention.head_count", spec.heads),
        kv_u32("ergo.attention.head_count_kv", spec.kv_heads),
        kv_u32("ergo.attention.key_length", spec.head_dim),
        kv_u32("ergo.attention.sliding_window", spec.sliding_window),
        kv_u32("ergo.attention.global_period", 4),
        kv_f32("ergo.rope.freq_base", 1_000_000.0),
        kv_f32("ergo.attention.layer_norm_rms_epsilon", 1e-12),
        kv_f32("ergo.expert_weights_scale", 2.828427),
    ];

    let mut tensors = vec![
        tensor("token_embd.weight", vec![spec.vocab, spec.hidden], Encoding::F32),
        tensor("output_norm.weight", vec![spec.hidden], Encoding::F32),
        tensor("output.weight", vec![spec.vocab, spec.hidden], Encoding::BF16),
    ];
    for layer in 0..spec.layers {
        let p = format!("blk.{layer}.");
        tensors.extend([
            tensor(format!("{p}attn_norm.weight"), vec![spec.hidden], Encoding::F32),
            tensor(format!("{p}attn_qkv.weight"), vec![qkv_rows, spec.hidden], Encoding::BF16),
            tensor(format!("{p}attn_q_norm.weight"), vec![spec.head_dim], Encoding::F32),
            tensor(format!("{p}attn_k_norm.weight"), vec![spec.head_dim], Encoding::F32),
            tensor(format!("{p}attn_output.weight"), vec![spec.hidden, q_rows], Encoding::BF16),
            tensor(format!("{p}post_attn_norm.weight"), vec![spec.hidden], Encoding::F32),
            tensor(format!("{p}attn_residual.weight"), vec![spec.hidden], Encoding::F32),
            tensor(format!("{p}ffn_norm.weight"), vec![spec.hidden], Encoding::F32),
            tensor(format!("{p}post_ffn_norm.weight"), vec![spec.hidden], Encoding::F32),
            tensor(format!("{p}ffn_residual.weight"), vec![spec.hidden], Encoding::F32),
        ]);
        if layer == 0 {
            tensors.extend([
                tensor(format!("{p}ffn_up.weight"), vec![spec.dense_ffn, spec.hidden], Encoding::BF16),
                tensor(format!("{p}ffn_down.weight"), vec![spec.hidden, spec.dense_ffn], Encoding::BF16),
            ]);
        } else {
            let experts = per_layer_experts[layer as usize];
            tensors.extend([
                tensor(format!("{p}ffn_gate_inp.weight"), vec![experts, spec.hidden], Encoding::BF16),
                tensor(format!("{p}exp_probs_b.weight"), vec![experts], Encoding::F32),
                tensor(format!("{p}ffn_up_exps.weight"), vec![experts, spec.moe_ffn, spec.hidden], Encoding::Mxfp4),
                tensor(format!("{p}ffn_down_exps.weight"), vec![experts, spec.hidden, spec.moe_ffn], Encoding::Mxfp4),
                tensor(format!("{p}ffn_exp_norm.weight"), vec![experts, spec.hidden], Encoding::F32),
                tensor(format!("{p}ffn_up_shexp.weight"), vec![spec.shared_ffn, spec.hidden], Encoding::BF16),
                tensor(format!("{p}ffn_down_shexp.weight"), vec![spec.hidden, spec.shared_ffn], Encoding::BF16),
                tensor(format!("{p}ffn_shexp_norm.weight"), vec![spec.hidden], Encoding::F32),
            ]);
        }
    }

    let dir = Directory {
        version: 3,
        byte_order: ByteOrder::Little,
        alignment: 32,
        data_offset: 0,
        metadata,
        tensors,
    };
    let def = inspect_components(&dir, None, identity()).unwrap();

    // ergo.cpp stores raw post_attn_norm + raw attn_residual, so transforms are applied.
    let OutputForm::GatedPostNorm { norm, residual_scale } = &def.decoder.blocks[0].sublayers[0].output else {
        panic!("expected GatedPostNorm");
    };
    assert_eq!(norm.weight.name, "blk.0.post_attn_norm.weight");
    assert_eq!(
        norm.weight.transforms,
        vec![ImportTransform::MultiplyBySigmoid {
            tensor: "blk.0.attn_residual.weight".into(),
        }]
    );
    assert_eq!(residual_scale.name, "blk.0.attn_residual.weight");
    assert_eq!(
        residual_scale.transforms,
        vec![ImportTransform::SphericalResidualSkip]
    );

    // Per-layer expert counts and ergo.cpp MoE tensor names bind cleanly.
    for (layer, &expected_experts) in per_layer_experts.iter().enumerate().skip(1) {
        let Operator::RoutedFfn(moe) = &def.decoder.blocks[layer].sublayers[1].op else {
            panic!("expected RoutedFfn at layer {layer}");
        };
        assert_eq!(moe.experts, expected_experts);
        assert!(matches!(
            &moe.router.selection,
            ExpertSelection::TopK { bias: Some(b), .. } if b.name == format!("blk.{layer}.exp_probs_b.weight")
        ));
        assert_eq!(
            moe.expert_output_norm.as_ref().unwrap().weight.name,
            format!("blk.{layer}.ffn_exp_norm.weight")
        );
        assert_eq!(
            moe.shared.as_ref().unwrap().output_norm.as_ref().unwrap().weight.name,
            format!("blk.{layer}.ffn_shexp_norm.weight")
        );
    }
}
