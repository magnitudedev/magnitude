use magnitude_artifacts::{
    gguf::{Directory, Encoding, Scalar, Strings, Value},
    ArtifactIdentity, PackageIdentity,
};
use magnitude_family_common::headers::{self, add_tensor, set as set_metadata};
use magnitude_family_contracts::{
    ActivationFunction, AttentionGate, FeedForwardUp, HeadNorm, HistoryReads, HistoryRows,
    HistorySource, ImportTransform, InputNorm, ModelDefinition, ModelFamily, Operator, OutputForm,
    OutputProjection, ProjectedRows, QueryProjection, Rotary, RowProducer, ScaleCodes,
    ScaledActivations, TokenDomain,
};
use magnitude_artifacts::UnsupportedReason;
use magnitude_family_contracts::FamilyError;
use magnitude_family_llama::{inspect_components, Error, Feature, LlamaFamily};

fn identity() -> PackageIdentity {
    PackageIdentity {
        target: ArtifactIdentity([7; 32]),
        projector: None,
    }
}

fn inspect(directory: &Directory) -> Result<ModelDefinition, Error> {
    inspect_components(directory, None, identity())
}

/// MiniCPM5 2B Q4_K_M, a pinned artifact: the catalog lists no llama target.
fn minicpm5() -> Directory {
    headers::artifact("minicpm5-2b-q4")
}

#[test]
fn minicpm5_binds_the_admitted_feature_set() {
    let model = &inspect(&minicpm5()).unwrap();
    assert_eq!(model.family.0, "llama");
    assert!(model.deferred_forms().is_empty());
    assert!(model.head.is_none() && model.vision.is_none());
    assert_eq!(model.inputs.coordinate_axes, 1);
    let decoder = &model.decoder;
    assert_eq!(
        (decoder.hidden, decoder.vocabulary, decoder.context_limit),
        (2048, 130560, 131072)
    );
    assert_eq!(decoder.entry.embedding.name, "token_embd.weight");
    assert_eq!(decoder.exit.output.name, "output.weight");
    assert_eq!(decoder.blocks.len(), 42);
    for block in &decoder.blocks {
        let [mixer, feed_forward] = block.sublayers.as_slice() else {
            panic!("a llama block is [attention, feed-forward]");
        };
        assert!(
            matches!(mixer.input, InputNorm::Rms(ref norm) if (norm.epsilon - 1e-6).abs() < 1e-12)
        );
        assert!(matches!(mixer.output, OutputForm::Residual));
        assert!(matches!(feed_forward.output, OutputForm::Residual));
        let Operator::Attention(attention) = &mixer.op else {
            panic!("mixer is attention");
        };
        assert_eq!(
            (attention.heads, attention.kv_heads, attention.width),
            (16, 2, 128)
        );
        assert_eq!(attention.gate, AttentionGate::None);
        assert_eq!(attention.query_norm, HeadNorm::None);
        assert_eq!(attention.scale, 1.0 / 128f64.sqrt());
        let [HistorySource {
            rows:
                HistoryRows::Own(RowProducer::Projected(ProjectedRows {
                    key,
                    key_norm,
                    domain,
                    ..
                })),
            reads: HistoryReads::Visible,
        }] = &attention.history[..]
        else {
            panic!("every layer owns its history");
        };
        assert_eq!(*key_norm, HeadNorm::None);
        assert_eq!(*domain, TokenDomain::Token);
        assert_eq!(key.shape, [256, 2048]);
        let QueryProjection::Full(query) = &attention.query else {
            panic!("the query is projected whole");
        };
        assert_eq!(query.shape, [2048, 2048]);
        // Query and key rows move from adjacent pairs to half-split pairs;
        // values and outputs are consumed as stored.
        for descriptor in [query, key] {
            let [ImportTransform::PermuteRows { order }] = descriptor.transforms.as_slice() else {
                panic!("{} carries one row permutation", descriptor.name);
            };
            assert_eq!(order.len(), 128);
            assert_eq!(&order[..3], &[0, 2, 4]);
            assert_eq!(&order[64..67], &[1, 3, 5]);
            assert_eq!(
                descriptor.transformed_shape(&descriptor.shape).unwrap(),
                descriptor.shape
            );
        }
        assert!(matches!(
            &attention.output,
            OutputProjection::Full(output) if output.transforms.is_empty()
        ));
        let Rotary::Table { pairs, .. } = &attention.rotary else {
            panic!("full-width rotary table");
        };
        assert_eq!(pairs.len(), 64);
        assert_eq!(pairs[0].frequency, 1.0);
        assert!((pairs[1].frequency - 5e6f64.powf(-2.0 / 128.0)).abs() < 1e-15);
        assert!(pairs.iter().all(|pair| pair.amplitude == 1.0));
        let Operator::DenseFfn(ffn) = &feed_forward.op else {
            panic!("feed-forward is dense");
        };
        assert_eq!(ffn.intermediate, 6144);
        assert!(matches!(
            ffn.up,
            FeedForwardUp::Gated {
                activation: ActivationFunction::Silu,
                limit: None,
                ..
            }
        ));
    }
    assert!(LlamaFamily.recognizes(&minicpm5()));
    assert!(LlamaFamily.media_placeholder(model).is_none());
}

#[test]
fn claims_no_catalog_component() {
    for component in headers::index() {
        assert!(
            !LlamaFamily.recognizes(&headers::component(component)),
            "{} {}",
            component.model,
            component.role
        );
    }
}

#[test]
fn features_outside_the_admitted_set_are_each_refused_by_name() {
    let mut scaled = minicpm5();
    set_metadata(
        &mut scaled,
        "llama.rope.scaling.type",
        Value::Scalar(Scalar::String("yarn".into())),
    );
    assert_eq!(
        inspect(&scaled),
        Err(Error::Unadmitted(vec![Feature::RopeScaling("yarn".into())]))
    );

    let mut per_layer = minicpm5();
    set_metadata(
        &mut per_layer,
        "llama.attention.head_count_kv",
        Value::Array(vec![2_u64; 42].into()),
    );
    assert!(matches!(
        inspect(&per_layer),
        Err(Error::Metadata { key, .. }) if key == "llama.attention.head_count_kv"
    ));

    let mut unknown = minicpm5();
    set_metadata(
        &mut unknown,
        "llama.embedding_scale",
        Value::Scalar(Scalar::Float(12.0)),
    );
    assert_eq!(
        inspect(&unknown),
        Err(Error::Unadmitted(vec![Feature::UnknownMetadata(
            "llama.embedding_scale".into()
        )]))
    );

    for role in [
        "blk.0.attn_q.bias",
        "blk.0.attn_q_norm.weight",
        "blk.0.attn_k_norm.weight",
        "rope_freqs.weight",
    ] {
        let mut extra = minicpm5();
        add_tensor(&mut extra, role, &[128]);
        assert_eq!(
            inspect(&extra),
            Err(Error::UnboundWeights(vec![role.into()]))
        );
    }

    let mut tied = minicpm5();
    tied.tensors.retain(|tensor| tensor.name != "output.weight");
    assert_eq!(inspect(&tied), Err(Error::Unadmitted(vec![Feature::TiedOutput])));

    // The family still claims the architecture even on refused features, so the
    // refusal names the feature instead of disowning the file.
    let mut scaled_llama3 = minicpm5();
    set_metadata(
        &mut scaled_llama3,
        "llama.rope.scaling.type",
        Value::Scalar(Scalar::String("llama3".into())),
    );
    let error = FamilyError::from(inspect(&scaled_llama3).unwrap_err());
    assert_eq!(
        error.reasons,
        [UnsupportedReason::RopeScaling {
            kind: "llama3".into()
        }]
    );
    assert!(LlamaFamily.recognizes(&scaled_llama3));

    let mut other = minicpm5();
    set_metadata(
        &mut other,
        "general.architecture",
        Value::Scalar(Scalar::String("mistral3".into())),
    );
    assert_eq!(
        inspect(&other),
        Err(Error::Architecture(Some("mistral3".into())))
    );
}

#[test]
fn namespaces_that_configure_nothing_are_ignored() {
    let mut stamped = minicpm5();
    for key in [
        "mradermacher.quantize_version",
        "mradermacher.quantized_by",
        "unsloth.version",
        "imatrix.dataset",
        "quantize.imatrix.file",
        "split.count",
        "general.quantized_by",
        "minicpm.scale_emb",
    ] {
        set_metadata(&mut stamped, key, Value::Scalar(Scalar::String("x".into())));
    }
    assert_eq!(inspect(&stamped), inspect(&minicpm5()));
}

#[test]
fn recognized_packages_are_bound_strictly() {
    let mut missing = minicpm5();
    missing
        .tensors
        .retain(|tensor| tensor.name != "blk.41.ffn_up.weight");
    assert_eq!(
        inspect(&missing),
        Err(Error::MissingWeight("blk.41.ffn_up.weight".into()))
    );

    let mut misshapen = minicpm5();
    misshapen
        .tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.3.attn_k.weight")
        .unwrap()
        .shape = vec![512, 2048];
    assert_eq!(
        inspect(&misshapen),
        Err(Error::WeightShape {
            name: "blk.3.attn_k.weight".into(),
            expected: vec![256, 2048],
            received: vec![512, 2048],
        })
    );

    let mut beyond = minicpm5();
    add_tensor(&mut beyond, "blk.42.attn_norm.weight", &[2048]);
    assert_eq!(
        inspect(&beyond),
        Err(Error::UnboundWeights(vec!["blk.42.attn_norm.weight".into()]))
    );

    let mut unsized_vocabulary = minicpm5();
    unsized_vocabulary
        .metadata
        .retain(|item| item.name != "llama.vocab_size");
    assert_eq!(inspect(&unsized_vocabulary), inspect(&minicpm5()));

    let mut wrong_vocabulary = minicpm5();
    set_metadata(
        &mut wrong_vocabulary,
        "llama.vocab_size",
        Value::Scalar(Scalar::Unsigned(1234)),
    );
    assert!(matches!(
        inspect(&wrong_vocabulary),
        Err(Error::Metadata { key, .. }) if key == "llama.vocab_size"
    ));

    let mut textual = minicpm5();
    set_metadata(
        &mut textual,
        "llama.attention.layer_norm_rms_epsilon",
        Value::Scalar(Scalar::String("1e-6".into())),
    );
    assert!(matches!(inspect(&textual), Err(Error::Metadata { .. })));

    let mut partial = minicpm5();
    set_metadata(
        &mut partial,
        "llama.rope.dimension_count",
        Value::Scalar(Scalar::Unsigned(64)),
    );
    assert!(matches!(inspect(&partial), Err(Error::Geometry(_))));

    let target = minicpm5();
    assert_eq!(
        inspect_components(&target, Some(&target), identity()),
        Err(Error::Projector)
    );
}

/// Absent head widths and rotary dimension read as llama.cpp reads them: the embedding width per
/// head, and the whole head (Mistral 7B v0.3's GGUFs state none of them).
#[test]
fn absent_head_widths_are_the_embedding_width_per_head() {
    let stated = inspect(&minicpm5()).unwrap();
    let mut absent = minicpm5();
    let hidden = absent.value("llama.embedding_length").and_then(Value::unsigned).unwrap();
    let heads = absent.value("llama.attention.head_count").and_then(Value::unsigned).unwrap();
    let width = absent.value("llama.attention.key_length").and_then(Value::unsigned).unwrap();
    assert_eq!(hidden / heads, width, "this header's widths are the defaults");
    absent.metadata.retain(|entry| {
        !matches!(
            entry.name.as_str(),
            "llama.attention.key_length" | "llama.attention.value_length" | "llama.rope.dimension_count"
        )
    });
    assert_eq!(inspect(&absent).unwrap(), stated);
}

#[test]
fn llama_operand_recipes_bind_legacy_marked_and_refuse_unresolved() {
    use magnitude_artifacts::gguf::{ByteOrder, Metadata, TensorDescriptor};

    let synthetic_llama = || {
        let meta = |name: &str, value: Value| Metadata {
            name: name.into(),
            value,
        };
        let tensor = |name: &str, shape: &[u64], encoding: Encoding| TensorDescriptor {
            name: name.into(),
            shape: shape.to_vec(),
            encoding,
            offset: 0,
            nbytes: 0,
        };
        Directory {
            version: 3,
            byte_order: ByteOrder::Little,
            alignment: 32,
            data_offset: 0,
            metadata: vec![
                meta("general.architecture", Value::Scalar(Scalar::String("llama".into()))),
                meta("llama.block_count", Value::Scalar(Scalar::Unsigned(1))),
                meta("llama.embedding_length", Value::Scalar(Scalar::Unsigned(256))),
                meta("llama.feed_forward_length", Value::Scalar(Scalar::Unsigned(512))),
                meta("llama.attention.head_count", Value::Scalar(Scalar::Unsigned(4))),
                meta("llama.attention.head_count_kv", Value::Scalar(Scalar::Unsigned(2))),
                meta("llama.attention.key_length", Value::Scalar(Scalar::Unsigned(64))),
                meta("llama.attention.value_length", Value::Scalar(Scalar::Unsigned(64))),
                meta("llama.context_length", Value::Scalar(Scalar::Unsigned(2048))),
                meta("llama.rope.dimension_count", Value::Scalar(Scalar::Unsigned(64))),
                meta("llama.rope.freq_base", Value::Scalar(Scalar::Float(500_000.0))),
                meta(
                    "llama.attention.layer_norm_rms_epsilon",
                    Value::Scalar(Scalar::Float(1e-6)),
                ),
            ],
            tensors: vec![
                tensor("token_embd.weight", &[1024, 256], Encoding::BF16),
                tensor("output_norm.weight", &[256], Encoding::F32),
                tensor("output.weight", &[1024, 256], Encoding::BF16),
                tensor("blk.0.attn_norm.weight", &[256], Encoding::F32),
                tensor("blk.0.attn_q.weight", &[256, 256], Encoding::BF16),
                tensor("blk.0.attn_k.weight", &[128, 256], Encoding::BF16),
                tensor("blk.0.attn_v.weight", &[128, 256], Encoding::BF16),
                tensor("blk.0.attn_output.weight", &[256, 256], Encoding::BF16),
                tensor("blk.0.ffn_norm.weight", &[256], Encoding::F32),
                tensor("blk.0.ffn_gate.weight", &[512, 256], Encoding::BF16),
                tensor("blk.0.ffn_up.weight", &[512, 256], Encoding::BF16),
                tensor("blk.0.ffn_down.weight", &[256, 512], Encoding::BF16),
            ],
        }
    };
    let ffn_of = |model: &ModelDefinition| {
        let [_, feed_forward] = model.decoder.blocks[0].sublayers.as_slice() else {
            panic!("llama block 0 is [attention, feed-forward]");
        };
        let Operator::DenseFfn(ffn) = &feed_forward.op else {
            panic!("sublayer 1 is dense FFN");
        };
        let FeedForwardUp::Gated { gate, up, .. } = &ffn.up else {
            panic!("llama FFN is gated");
        };
        (gate.clone(), up.clone(), ffn.down.clone())
    };
    let set_encoding = |dir: &mut Directory, name: &str, encoding: Encoding| {
        dir.tensors
            .iter_mut()
            .find(|t| t.name == name)
            .expect("fixture tensor exists")
            .encoding = encoding;
    };
    let add_typed_tensor = |dir: &mut Directory, name: &str, shape: &[u64], encoding: Encoding| {
        add_tensor(dir, name, shape);
        set_encoding(dir, name, encoding);
    };
    let str_arr = |items: &[&str]| Value::Array(Strings::from_iter(items.iter().copied()).into());

    // (a) Unmarked legacy artifact: `.input_scale` binds `Nvfp4`, plain NVFP4 binds `Rounded`.
    let mut legacy = synthetic_llama();
    set_encoding(&mut legacy, "blk.0.ffn_gate.weight", Encoding::Nvfp4);
    add_typed_tensor(&mut legacy, "blk.0.ffn_gate.scale", &[1], Encoding::F32);
    add_typed_tensor(&mut legacy, "blk.0.ffn_gate.input_scale", &[1], Encoding::F32);
    set_encoding(&mut legacy, "blk.0.ffn_up.weight", Encoding::Nvfp4);
    add_typed_tensor(&mut legacy, "blk.0.ffn_up.scale", &[1], Encoding::F32);

    let (gate, up, _) = ffn_of(&inspect(&legacy).unwrap());
    assert_eq!(
        gate.transforms,
        [ImportTransform::ScaleByTensor {
            tensor: "blk.0.ffn_gate.scale".into(),
            activations: ScaledActivations::Nvfp4,
        }]
    );
    assert_eq!(
        up.transforms,
        [ImportTransform::ScaleByTensor {
            tensor: "blk.0.ffn_up.scale".into(),
            activations: ScaledActivations::Rounded,
        }]
    );

    // (b) Marked `llama.operand_recipe.*` artifact binds Nvfp4FourOverSixMae and Mxfp8
    // through Llama's real inspect path, while unmarked weights stay Rounded.
    let mut marked = synthetic_llama();
    set_encoding(&mut marked, "blk.0.ffn_gate.weight", Encoding::Nvfp4);
    add_typed_tensor(&mut marked, "blk.0.ffn_gate.scale", &[1], Encoding::F32);
    set_encoding(&mut marked, "blk.0.ffn_up.weight", Encoding::Nvfp4);
    add_typed_tensor(&mut marked, "blk.0.ffn_up.scale", &[1], Encoding::F32);
    set_encoding(&mut marked, "blk.0.ffn_down.weight", Encoding::F8E4M3);
    add_typed_tensor(&mut marked, "blk.0.ffn_down.scale", &[256, 512 / 32], Encoding::I8);
    set_metadata(
        &mut marked,
        "llama.operand_recipe.version",
        Value::Scalar(Scalar::Unsigned(1)),
    );
    set_metadata(
        &mut marked,
        "llama.operand_recipe.tensors",
        str_arr(&["blk.0.ffn_gate.weight", "blk.0.ffn_down.weight"]),
    );
    set_metadata(
        &mut marked,
        "llama.operand_recipe.recipes",
        str_arr(&[
            ScaledActivations::V1_NVFP4_FOUROVERSIX_MAE,
            ScaledActivations::V1_MXFP8_UE8M0,
        ]),
    );

    let (gate, up, down) = ffn_of(&inspect(&marked).unwrap());
    assert_eq!(
        gate.transforms,
        [ImportTransform::ScaleByTensor {
            tensor: "blk.0.ffn_gate.scale".into(),
            activations: ScaledActivations::Nvfp4FourOverSixMae,
        }]
    );
    assert_eq!(
        up.transforms,
        [ImportTransform::ScaleByTensor {
            tensor: "blk.0.ffn_up.scale".into(),
            activations: ScaledActivations::Rounded,
        }]
    );
    assert_eq!(
        down.transforms,
        [ImportTransform::ScaleBlocks {
            tensor: "blk.0.ffn_down.scale".into(),
            tile: [1, 32],
            codes: ScaleCodes::Ue8m0,
            activations: ScaledActivations::Mxfp8,
        }]
    );

    // (c) Unresolved / nonexistent tensor name in `llama.operand_recipe.tensors` is refused.
    let mut unresolved = marked;
    set_metadata(
        &mut unresolved,
        "llama.operand_recipe.tensors",
        str_arr(&["blk.0.ffn_gate.weight", "blk.999.missing.weight"]),
    );
    set_metadata(
        &mut unresolved,
        "llama.operand_recipe.recipes",
        str_arr(&[
            ScaledActivations::V1_NVFP4_FOUROVERSIX_MAE,
            ScaledActivations::V1_NVFP4_FOUROVERSIX_MAE,
        ]),
    );
    let err = inspect(&unresolved).unwrap_err();
    assert!(
        err.to_string().contains("blk.999.missing.weight"),
        "expected unresolved operand recipe error naming the tensor, got: {err}"
    );
}

#[test]
fn nanbeige_repeats_the_blocks_and_refuses_the_norm_between_loops() {
    let llama = minicpm5();
    let mut nanbeige = llama.clone();
    for entry in &mut nanbeige.metadata {
        entry.name = entry.name.replace("llama.", "nanbeige.");
    }
    let architecture = Value::Scalar(Scalar::String("nanbeige".into()));
    set_metadata(&mut nanbeige, "general.architecture", architecture);
    set_metadata(&mut nanbeige, "nanbeige.num_loops", Value::Scalar(Scalar::Unsigned(2)));
    let norm = Feature::UnknownMetadata("nanbeige.skip_loop_final_norm".into());
    assert_eq!(inspect(&nanbeige), Err(Error::Unadmitted(vec![norm])));

    let skip = Value::Scalar(Scalar::Bool(true));
    set_metadata(&mut nanbeige, "nanbeige.skip_loop_final_norm", skip);
    let blocks = inspect(&llama).unwrap().decoder.blocks;
    assert_eq!(inspect(&nanbeige).unwrap().decoder.blocks, [blocks.clone(), blocks].concat());
}
