use magnitude_artifacts::{
    ArtifactIdentity, PackageIdentity,
    gguf::{ByteOrder, Directory, Encoding, Metadata, Scalar, TensorDescriptor, Value},
};
use magnitude_artifacts::{
    ImageProcessor, InputLayout, TokenId,
    media::{DType, PreparedMedia, PreparedTensor},
};
use magnitude_family_contracts::{
    AttentionGate, GateFunction, HeadComponent, HeadHistory, HeadInput, ImportTransform, InputNorm,
    ModelInputAdapter, Operator, OutputForm, PositionSampling, RecurrentHeadMapping, RowRange,
    TokenPlan, VisionOperator, VisionResize,
};
use magnitude_family_qwen::describe_projector;
use magnitude_family_qwen::inputs::{QwenImageTokens, QwenInputAdapter};
use magnitude_family_qwen35::{Architecture, FAMILY_IDS, inspect_components, recognize};

fn directory(routed: bool) -> Directory {
    let architecture = if routed { "qwen35moe" } else { "qwen35" };
    let mut metadata = vec![Metadata {
        name: "general.architecture".into(),
        value: Value::Scalar(Scalar::String(architecture.into())),
    }];
    for (name, value) in [
        ("block_count", 2),
        ("full_attention_interval", 2),
        ("embedding_length", 8),
        ("feed_forward_length", 12),
        ("context_length", 64),
        ("attention.head_count", 2),
        ("attention.head_count_kv", 1),
        ("attention.key_length", 4),
        ("attention.value_length", 4),
        ("rope.dimension_count", 4),
        ("ssm.conv_kernel", 3),
        ("ssm.group_count", 1),
        ("ssm.time_step_rank", 2),
        ("ssm.state_size", 4),
        ("ssm.inner_size", 8),
        ("expert_count", 4),
        ("expert_used_count", 2),
        ("expert_feed_forward_length", 6),
        ("expert_shared_feed_forward_length", 8),
    ]
    .into_iter()
    // A dense header has a feed-forward width and a routed one expert
    // widths.
    .filter(|(name, _)| match *name {
        "feed_forward_length" => !routed,
        name if name.starts_with("expert_") => routed,
        _ => true,
    }) {
        metadata.push(Metadata {
            name: format!("{architecture}.{name}"),
            value: Value::Scalar(Scalar::Unsigned(value)),
        });
    }
    for (name, value) in [
        ("rope.freq_base", 10_000.0),
        ("attention.layer_norm_rms_epsilon", 1e-6),
    ] {
        metadata.push(Metadata {
            name: format!("{architecture}.{name}"),
            value: Value::Scalar(Scalar::Float(value)),
        });
    }
    metadata.push(Metadata {
        name: format!("{architecture}.rope.dimension_sections"),
        value: Value::Array(vec![1_u64, 1, 0, 0].into()),
    });

    let mut tensors = Vec::new();
    let mut add = |name: String, shape: &[u64]| {
        tensors.push(TensorDescriptor {
            name,
            shape: shape.into(),
            encoding: Encoding::F32,
            offset: 0,
            nbytes: shape.iter().product::<u64>() * 4,
        });
    };
    add("token_embd.weight".into(), &[16, 8]);
    add("output_norm.weight".into(), &[8]);
    for (name, shape) in [
        ("attn_qkv.weight", vec![16, 8]),
        ("attn_gate.weight", vec![8, 8]),
        ("ssm_alpha.weight", vec![2, 8]),
        ("ssm_beta.weight", vec![2, 8]),
        ("ssm_conv1d.weight", vec![16, 3]),
        ("ssm_a", vec![2]),
        ("ssm_dt.bias", vec![2]),
        ("ssm_norm.weight", vec![4]),
        ("ssm_out.weight", vec![8, 8]),
    ] {
        add(format!("blk.0.{name}"), &shape);
    }
    for (name, shape) in [
        ("attn_q.weight", vec![16, 8]),
        ("attn_k.weight", vec![4, 8]),
        ("attn_v.weight", vec![4, 8]),
        ("attn_q_norm.weight", vec![4]),
        ("attn_k_norm.weight", vec![4]),
        ("attn_output.weight", vec![8, 8]),
    ] {
        add(format!("blk.1.{name}"), &shape);
    }
    for block in 0..2 {
        add(format!("blk.{block}.attn_norm.weight"), &[8]);
        add(format!("blk.{block}.post_attention_norm.weight"), &[8]);
        let roles = if routed {
            vec![
                ("ffn_gate_inp.weight", vec![4, 8]),
                ("ffn_gate_inp_shexp.weight", vec![8]),
                ("ffn_gate_exps.weight", vec![4, 6, 8]),
                ("ffn_up_exps.weight", vec![4, 6, 8]),
                ("ffn_down_exps.weight", vec![4, 8, 6]),
                ("ffn_gate_shexp.weight", vec![8, 8]),
                ("ffn_up_shexp.weight", vec![8, 8]),
                ("ffn_down_shexp.weight", vec![8, 8]),
            ]
        } else {
            vec![
                ("ffn_gate.weight", vec![12, 8]),
                ("ffn_up.weight", vec![12, 8]),
                ("ffn_down.weight", vec![8, 12]),
            ]
        };
        for (name, shape) in roles {
            add(format!("blk.{block}.{name}"), &shape);
        }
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

fn mtp_directory() -> Directory {
    let mut directory = directory(false);
    let block_count = directory
        .metadata
        .iter_mut()
        .find(|metadata| metadata.name == "qwen35.block_count")
        .unwrap();
    block_count.value = Value::Scalar(Scalar::Unsigned(3));
    directory.metadata.push(Metadata {
        name: "qwen35.nextn_predict_layers".into(),
        value: Value::Scalar(Scalar::Unsigned(1)),
    });
    let mut add = |name: &str, shape: &[u64]| {
        directory.tensors.push(TensorDescriptor {
            name: format!("blk.2.{name}"),
            shape: shape.into(),
            encoding: Encoding::F32,
            offset: 0,
            nbytes: shape.iter().product::<u64>() * 4,
        });
    };
    for (name, shape) in [
        ("nextn.enorm.weight", vec![8]),
        ("nextn.hnorm.weight", vec![8]),
        ("nextn.eh_proj.weight", vec![8, 16]),
        ("attn_norm.weight", vec![8]),
        ("attn_q.weight", vec![16, 8]),
        ("attn_k.weight", vec![4, 8]),
        ("attn_v.weight", vec![4, 8]),
        ("attn_q_norm.weight", vec![4]),
        ("attn_k_norm.weight", vec![4]),
        ("attn_output.weight", vec![8, 8]),
        ("post_attention_norm.weight", vec![8]),
        ("ffn_gate.weight", vec![12, 8]),
        ("ffn_up.weight", vec![12, 8]),
        ("ffn_down.weight", vec![8, 12]),
        ("nextn.shared_head_norm.weight", vec![8]),
    ] {
        add(name, &shape);
    }
    directory
}

fn routed_mtp_directory() -> Directory {
    let mut directory = directory(true);
    directory
        .metadata
        .iter_mut()
        .find(|item| item.name == "qwen35moe.block_count")
        .unwrap()
        .value = Value::Scalar(Scalar::Unsigned(3));
    directory.metadata.push(Metadata {
        name: "qwen35moe.nextn_predict_layers".into(),
        value: Value::Scalar(Scalar::Unsigned(1)),
    });
    for (name, shape) in [
        ("nextn.enorm.weight", vec![8]),
        ("nextn.hnorm.weight", vec![8]),
        ("nextn.eh_proj.weight", vec![8, 16]),
        ("attn_norm.weight", vec![8]),
        ("attn_q.weight", vec![16, 8]),
        ("attn_k.weight", vec![4, 8]),
        ("attn_v.weight", vec![4, 8]),
        ("attn_q_norm.weight", vec![4]),
        ("attn_k_norm.weight", vec![4]),
        ("attn_output.weight", vec![8, 8]),
        ("post_attention_norm.weight", vec![8]),
        ("ffn_gate_inp.weight", vec![4, 8]),
        ("ffn_gate_inp_shexp.weight", vec![8]),
        ("ffn_gate_exps.weight", vec![4, 6, 8]),
        ("ffn_up_exps.weight", vec![4, 6, 8]),
        ("ffn_down_exps.weight", vec![4, 8, 6]),
        ("ffn_gate_shexp.weight", vec![8, 8]),
        ("ffn_up_shexp.weight", vec![8, 8]),
        ("ffn_down_shexp.weight", vec![8, 8]),
        ("nextn.shared_head_norm.weight", vec![8]),
    ] {
        directory.tensors.push(TensorDescriptor {
            name: format!("blk.2.{name}"),
            shape: shape.clone(),
            encoding: Encoding::F32,
            offset: 0,
            nbytes: shape.iter().product::<u64>() * 4,
        });
    }
    directory
}

#[test]
fn routed_mtp_head_uses_expert_roles_without_dense_intermediate_metadata() {
    let model = inspect_components(
        &routed_mtp_directory(),
        None,
        PackageIdentity {
            target: ArtifactIdentity([9; 32]),
            projector: None,
        },
    )
    .unwrap();
    assert_eq!(model.decoder.blocks.len(), 2);
    let head = model.head.unwrap();
    assert_eq!(head.depth(), 1);
    let [block] = head.blocks[0].blocks.as_slice() else {
        panic!("a Qwen3.5 MTP head block is one decoder block");
    };
    let sublayers = &block.sublayers;
    assert!(matches!(sublayers[0].op, Operator::Attention(_)));
    assert!(matches!(sublayers[1].op, Operator::RoutedFfn(_)));
}

#[test]
fn routed_header_ignores_the_dense_feed_forward_width() {
    let inspect = |directory: &Directory| {
        inspect_components(
            directory,
            None,
            PackageIdentity {
                target: ArtifactIdentity([9; 32]),
                projector: None,
            },
        )
        .unwrap()
    };
    let without = inspect(&routed_mtp_directory());
    for width in [0, 12] {
        let mut directory = routed_mtp_directory();
        directory.metadata.push(Metadata {
            name: "qwen35moe.feed_forward_length".into(),
            value: Value::Scalar(Scalar::Unsigned(width)),
        });
        assert_eq!(inspect(&directory), without);
    }
}

/// The synthetic projector's feature width, the synthetic target's embedding width.
const PROJECTOR_WIDTH: u64 = 8;

fn projector() -> Directory {
    let scalar = |name: &str, value: Scalar| Metadata {
        name: name.into(),
        value: Value::Scalar(value),
    };
    let mut metadata = vec![
        scalar("general.architecture", Scalar::String("clip".into())),
        scalar("general.type", Scalar::String("mmproj".into())),
        scalar(
            "general.base_model.0.name",
            Scalar::String("fixture".into()),
        ),
        scalar("clip.has_vision_encoder", Scalar::Bool(true)),
        scalar(
            "clip.projector_type",
            Scalar::String("qwen3vl_merger".into()),
        ),
        scalar("clip.vision.block_count", Scalar::Unsigned(1)),
        scalar("clip.vision.embedding_length", Scalar::Unsigned(4)),
        scalar("clip.vision.feed_forward_length", Scalar::Unsigned(8)),
        // One head of width 4: the smallest 2-D rotary head.
        scalar("clip.vision.attention.head_count", Scalar::Unsigned(1)),
        scalar("clip.vision.patch_size", Scalar::Unsigned(2)),
        scalar("clip.vision.spatial_merge_size", Scalar::Unsigned(2)),
        scalar("clip.vision.image_size", Scalar::Unsigned(4)),
        // Features of the decoder's width (`embedding_length`).
        scalar("clip.vision.projection_dim", Scalar::Unsigned(PROJECTOR_WIDTH)),
        scalar(
            "clip.vision.attention.layer_norm_epsilon",
            Scalar::Float(1e-6),
        ),
        scalar("clip.use_gelu", Scalar::Bool(true)),
        Metadata {
            name: "clip.vision.image_mean".into(),
            value: Value::Array(vec![0.5_f64; 3].into()),
        },
        Metadata {
            name: "clip.vision.image_std".into(),
            value: Value::Array(vec![0.5_f64; 3].into()),
        },
        Metadata {
            name: "clip.vision.is_deepstack_layers".into(),
            value: Value::Array(vec![false].into()),
        },
    ];
    metadata.shrink_to_fit();
    let mut tensors = Vec::new();
    let mut add = |name: &str, shape: &[u64]| {
        tensors.push(TensorDescriptor {
            name: name.into(),
            shape: shape.into(),
            encoding: Encoding::F32,
            offset: 0,
            nbytes: shape.iter().product::<u64>() * 4,
        });
    };
    for (name, shape) in [
        ("v.patch_embd.weight", vec![4, 3, 2, 2]),
        ("v.patch_embd.weight.1", vec![4, 3, 2, 2]),
        ("v.patch_embd.bias", vec![4]),
        ("v.position_embd.weight", vec![4, 4]),
        ("v.blk.0.ln1.weight", vec![4]),
        ("v.blk.0.ln1.bias", vec![4]),
        ("v.blk.0.attn_qkv.weight", vec![12, 4]),
        ("v.blk.0.attn_qkv.bias", vec![12]),
        ("v.blk.0.attn_out.weight", vec![4, 4]),
        ("v.blk.0.attn_out.bias", vec![4]),
        ("v.blk.0.ln2.weight", vec![4]),
        ("v.blk.0.ln2.bias", vec![4]),
        ("v.blk.0.ffn_up.weight", vec![8, 4]),
        ("v.blk.0.ffn_up.bias", vec![8]),
        ("v.blk.0.ffn_down.weight", vec![4, 8]),
        ("v.blk.0.ffn_down.bias", vec![4]),
        ("v.post_ln.weight", vec![4]),
        ("v.post_ln.bias", vec![4]),
        ("mm.0.weight", vec![16, 16]),
        ("mm.0.bias", vec![16]),
        ("mm.2.weight", vec![8, 16]),
        ("mm.2.bias", vec![8]),
    ] {
        add(name, &shape);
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
fn recognizes_only_qwen35_architectures() {
    assert_eq!(recognize(&directory(false)).unwrap(), Architecture::Dense);
    assert_eq!(recognize(&directory(true)).unwrap(), Architecture::Routed);
    let mut unsupported = directory(false);
    unsupported.metadata[0].value = Value::Scalar(Scalar::String("llama".into()));
    assert!(recognize(&unsupported).is_err());
}

#[test]
fn binds_dense_and_routed_geometry_to_semantic_roles() {
    for routed in [false, true] {
        let model = inspect_components(
            &directory(routed),
            None,
            PackageIdentity {
                target: ArtifactIdentity([0; 32]),
                projector: None,
            },
        )
        .unwrap();
        let decoder = &model.decoder;
        let Operator::GatedDelta(recurrent) = &decoder.blocks[0].sublayers[0].op else {
            panic!("first block must be recurrent")
        };
        assert_eq!(recurrent.channels().unwrap(), 16);
        assert_eq!(recurrent.head_mapping, RecurrentHeadMapping::Tiled);
        assert_eq!(decoder.exit.output, decoder.entry.embedding);
        let Operator::Attention(attention) = &decoder.blocks[1].sublayers[0].op else {
            panic!("second block must be attention")
        };
        assert!(matches!(
            attention.gate,
            AttentionGate::Interleaved {
                function: GateFunction::Sigmoid
            }
        ));
        assert_eq!(attention.scale, 1.0 / (attention.width as f64).sqrt());
        for block in &decoder.blocks {
            assert_eq!(block.sublayers.len(), 2);
            assert_eq!(
                matches!(block.sublayers[1].op, Operator::RoutedFfn(_)),
                routed
            );
            assert!(
                block
                    .sublayers
                    .iter()
                    .all(|sublayer| sublayer.output == OutputForm::Residual
                        && matches!(sublayer.input, InputNorm::Rms(_)))
            );
        }
    }
}

#[test]
fn rejects_wrong_shapes_and_unbound_family_roles() {
    let mut wrong_shape = directory(false);
    wrong_shape.tensors[2].shape[0] += 1;
    assert!(
        inspect_components(
            &wrong_shape,
            None,
            PackageIdentity {
                target: ArtifactIdentity([0; 32]),
                projector: None
            }
        )
        .is_err()
    );

    let mut unbound = directory(false);
    let mut extra = unbound.tensors[2].clone();
    extra.name = "blk.0.unbound.weight".into();
    unbound.tensors.push(extra);
    assert!(
        inspect_components(
            &unbound,
            None,
            PackageIdentity {
                target: ArtifactIdentity([0; 32]),
                projector: None
            }
        )
        .is_err()
    );
}

/// `attention.recurrent_layers` as current llama.cpp conversions write it:
/// one flag per stored block, the prediction block last and not recurrent.
/// It binds the layer order the interval places, alone or beside it, and is
/// refused when it contradicts the interval or flags a prediction block.
#[test]
fn recurrent_layer_flags_bind_the_layer_order_the_interval_places() {
    let identity = PackageIdentity {
        target: ArtifactIdentity([3; 32]),
        projector: None,
    };
    let with_flags = |flags: &[bool], interval: bool| {
        let mut directory = mtp_directory();
        if !interval {
            directory
                .metadata
                .retain(|metadata| metadata.name != "qwen35.full_attention_interval");
        }
        directory.metadata.push(Metadata {
            name: "qwen35.attention.recurrent_layers".into(),
            value: Value::Array(flags.to_vec().into()),
        });
        inspect_components(&directory, None, identity)
    };
    let derived = inspect_components(&mtp_directory(), None, identity).unwrap();
    assert_eq!(with_flags(&[true, false, false], true).unwrap(), derived);
    assert_eq!(with_flags(&[true, false, false], false).unwrap(), derived);
    for (flags, interval, expected) in [
        (&[false, true, false][..], true, "full_attention_interval 2"),
        (&[true, false, true][..], true, "prediction blocks"),
        (&[true, false, true][..], false, "prediction blocks"),
        (&[true, false][..], true, "each of the 3 blocks"),
    ] {
        let refused = with_flags(flags, interval).unwrap_err();
        assert_eq!(
            refused.reasons,
            [
                magnitude_artifacts::UnsupportedReason::UnrecognizedMetadata {
                    key: "qwen35.attention.recurrent_layers".into()
                }
            ]
        );
        assert!(refused.detail.contains(expected), "{}", refused.detail);
    }
}

/// A conversion that dropped the MTP weights but still counts their block in
/// `block_count`, `nextn_predict_layers` and `attention.recurrent_layers`
/// (mradermacher's Abliterix Qwen3.5 2B quants) runs its decoder without a
/// built-in head. A prediction block stored only in part is refused.
#[test]
fn declared_prediction_blocks_with_no_stored_tensor_leave_the_decoder_headless() {
    let identity = PackageIdentity {
        target: ArtifactIdentity([3; 32]),
        projector: None,
    };
    let dropped = |kept: &[&str]| {
        let mut directory = mtp_directory();
        directory.tensors.retain(|tensor| {
            !tensor.name.starts_with("blk.2.")
                || kept.iter().any(|name| tensor.name == format!("blk.2.{name}"))
        });
        directory.metadata.push(Metadata {
            name: "qwen35.attention.recurrent_layers".into(),
            value: Value::Array(vec![true, false, false].into()),
        });
        inspect_components(&directory, None, identity)
    };
    let headless = dropped(&[]).unwrap();
    let plain = inspect_components(&directory(false), None, identity).unwrap();
    assert_eq!(headless.head, None);
    assert_eq!(headless.decoder, plain.decoder);
    let partial = dropped(&["nextn.enorm.weight"]).unwrap_err();
    assert!(
        partial.detail.contains("missing weight \"blk.2."),
        "{}",
        partial.detail
    );
}

#[test]
fn binds_every_mtp_role_outside_the_target_geometry() {
    let model = inspect_components(
        &mtp_directory(),
        None,
        PackageIdentity {
            target: ArtifactIdentity([3; 32]),
            projector: None,
        },
    )
    .unwrap();
    assert_eq!(model.decoder.blocks.len(), 2);
    let head = model.head.unwrap();
    assert_eq!(head.depth(), 1);
    let HeadInput::Combine { combine, .. } = &head.blocks[0].input else {
        panic!("a Qwen3.5 MTP head combines its input at the target's width");
    };
    assert_eq!(combine.shape, [8, 16]);
    assert_eq!(head.history, HeadHistory::Own);
    assert_eq!(head.component, HeadComponent::Target);

    let mut malformed = mtp_directory();
    malformed
        .tensors
        .iter_mut()
        .find(|tensor| tensor.name == "blk.2.nextn.eh_proj.weight")
        .unwrap()
        .shape[1] = 15;
    assert!(
        inspect_components(
            &malformed,
            None,
            PackageIdentity {
                target: ArtifactIdentity([3; 32]),
                projector: None
            }
        )
        .is_err()
    );

    let mut unqualified_depth = mtp_directory();
    unqualified_depth
        .metadata
        .iter_mut()
        .find(|metadata| metadata.name == "qwen35.nextn_predict_layers")
        .unwrap()
        .value = Value::Scalar(Scalar::Unsigned(2));
    assert!(
        inspect_components(
            &unqualified_depth,
            None,
            PackageIdentity {
                target: ArtifactIdentity([3; 32]),
                projector: None
            }
        )
        .is_err()
    );
}

#[test]
fn projector_description_validates_roles_and_fused_qkv_ranges() {
    let projector = projector();
    let vision = describe_projector(&projector, PROJECTOR_WIDTH).unwrap();
    assert_eq!(
        vision.stem.positions().expect("position table").sampling,
        PositionSampling::AlignedCorners { side: 2 }
    );
    assert_eq!(vision.stem.frames(), 2);
    assert_eq!(
        vision.preprocessing.resize,
        VisionResize::PixelBounds {
            min_pixels: 65_536,
            max_pixels: 16_777_216
        }
    );
    let processor = vision.image_processor_config().unwrap();
    assert_eq!(processor.patch, 2);
    assert_eq!(processor.merge, 2);
    assert_eq!(processor.frames, 2);
    // The fused QKV projection and its bias are imported as three row ranges.
    let VisionOperator::Attention(attention) = &vision.blocks[0].operator else {
        panic!("Qwen vision blocks attend");
    };
    for (part, linear) in [&attention.query, &attention.key, &attention.value]
        .into_iter()
        .enumerate()
    {
        let expected = ImportTransform::Rows(RowRange {
            start: part as u64 * 4,
            rows: 4,
        });
        assert_eq!(linear.weight.transforms, [expected.clone()]);
        assert_eq!(linear.bias.as_ref().unwrap().transforms, [expected]);
    }

    let mut target = directory(false);
    target.metadata.push(Metadata {
        name: "general.name".into(),
        value: Value::Scalar(Scalar::String("fixture".into())),
    });
    let model = inspect_components(
        &target,
        Some(&projector),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    assert!(model.vision.is_some());
    assert_eq!(
        model.artifact_identity.projector,
        Some(ArtifactIdentity([2; 32]))
    );

    // A derived target (a finetune) may name any base model: the projector
    // pairs by its output width, never by names.
    let mut derived = directory(false);
    for (name, value) in [
        ("general.name", "fixture-Q4_K_M"),
        ("general.base_model.0.name", "fixture"),
    ] {
        derived.metadata.push(Metadata {
            name: name.into(),
            value: Value::Scalar(Scalar::String(value.into())),
        });
    }
    let identity = PackageIdentity {
        target: ArtifactIdentity([1; 32]),
        projector: Some(ArtifactIdentity([2; 32])),
    };
    assert!(inspect_components(&derived, Some(&projector), identity.clone()).is_ok());
    derived.metadata.pop();
    derived.metadata.push(Metadata {
        name: "general.base_model.0.name".into(),
        value: Value::Scalar(Scalar::String("other".into())),
    });
    assert!(inspect_components(&derived, Some(&projector), identity.clone()).is_ok());
    let mut narrow = projector.clone();
    for metadata in &mut narrow.metadata {
        if metadata.name == "clip.vision.projection_dim" {
            metadata.value = Value::Scalar(Scalar::Unsigned(6));
        }
    }
    let refused = inspect_components(&derived, Some(&narrow), identity).unwrap_err();
    assert!(
        matches!(refused.reasons.as_slice(), [magnitude_artifacts::UnsupportedReason::TargetMismatch { .. }]),
        "{refused:?}"
    );

    let mut malformed = projector;
    malformed.tensors.push(TensorDescriptor {
        name: "v.unbound.weight".into(),
        shape: vec![1],
        encoding: Encoding::F32,
        offset: 0,
        nbytes: 4,
    });
    assert!(describe_projector(&malformed, PROJECTOR_WIDTH).is_err());
}

#[test]
fn projector_pixel_bounds_override_processor_defaults() {
    let mut projector = projector();
    projector.metadata.extend([
        Metadata {
            name: "clip.vision.image_min_pixels".into(),
            value: Value::Scalar(Scalar::Unsigned(1_024)),
        },
        Metadata {
            name: "clip.vision.image_max_pixels".into(),
            value: Value::Scalar(Scalar::Unsigned(4_096)),
        },
    ]);
    let vision = describe_projector(&projector, PROJECTOR_WIDTH).unwrap();
    assert_eq!(
        vision.preprocessing.resize,
        VisionResize::PixelBounds {
            min_pixels: 1_024,
            max_pixels: 4_096
        }
    );
}

#[test]
fn projector_deepstack_metadata_is_optional_but_rejects_enabled_layers() {
    let mut without_deepstack = projector();
    without_deepstack
        .metadata
        .retain(|metadata| metadata.name != "clip.vision.is_deepstack_layers");
    assert!(describe_projector(&without_deepstack, PROJECTOR_WIDTH).is_ok());

    let mut enabled = projector();
    enabled
        .metadata
        .iter_mut()
        .find(|metadata| metadata.name == "clip.vision.is_deepstack_layers")
        .unwrap()
        .value = Value::Array(vec![true].into());
    assert!(describe_projector(&enabled, PROJECTOR_WIDTH).is_err());
}

#[test]
fn projector_rejects_malformed_shapes_for_every_role_class() {
    for name in [
        "v.patch_embd.weight",
        "v.patch_embd.bias",
        "v.position_embd.weight",
        "v.blk.0.ln1.weight",
        "v.blk.0.attn_qkv.weight",
        "v.blk.0.attn_out.weight",
        "v.blk.0.ln2.bias",
        "v.blk.0.ffn_up.weight",
        "v.blk.0.ffn_down.weight",
        "v.post_ln.weight",
        "mm.0.weight",
        "mm.2.weight",
    ] {
        let mut malformed = projector();
        malformed
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == name)
            .unwrap()
            .shape[0] += 1;
        assert!(
            describe_projector(&malformed, PROJECTOR_WIDTH).is_err(),
            "malformed projector role {name:?} was accepted"
        );
    }
}

/// `images` identical 4 x 4-patch images of zero pixels, in one media item.
fn prepared_qwen_media(
    model: &magnitude_family_contracts::ModelDefinition,
    images: usize,
) -> PreparedMedia {
    let vision = model.vision.as_ref().unwrap();
    let processor = ImageProcessor::new(vision.image_processor_config().unwrap()).unwrap();
    PreparedMedia::new(
        processor.identity().into(),
        vec![
            PreparedTensor::new(
                "pixel_values".into(),
                DType::F32,
                vec![16 * images, 24],
                vec![0; 16 * images * 24 * 4],
            )
            .unwrap(),
            PreparedTensor::new(
                "image_grid_thw".into(),
                DType::I64,
                vec![images, 3],
                [1i64, 4, 4]
                    .repeat(images)
                    .into_iter()
                    .flat_map(i64::to_le_bytes)
                    .collect(),
            )
            .unwrap(),
        ],
    )
    .unwrap()
}

/// Distinct vision marker token ids within the 16-row synthetic `token_embd.weight` vocabulary.
const VISION_START: TokenId = TokenId(12);
const IMAGE_PAD: TokenId = TokenId(13);
const VISION_END: TokenId = TokenId(14);

#[test]
fn qwen_adapter_closes_token_and_vision_coordinates() {
    let model = inspect_components(
        &directory(false),
        Some(&projector()),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    let adapter = QwenInputAdapter::new(
        FAMILY_IDS,
        Some(QwenImageTokens::new(IMAGE_PAD, VISION_START, VISION_END).unwrap()),
    );
    let tokens = vec![VISION_START, IMAGE_PAD, VISION_END, TokenId(7)];
    let plan = TokenPlan::with_media_slots(
        tokens.clone(),
        InputLayout::new(tokens.len(), vec![]).unwrap(),
        Vec::from([0..3]),
    )
    .unwrap();
    let media = prepared_qwen_media(&model, 1);
    let input = adapter.prepare(&model, plan, &[media.clone()]).unwrap();
    assert_eq!(input.tokens().len(), 7);
    assert_eq!(input.layout().spans().len(), 1);
    assert_eq!(
        (
            input.layout().spans()[0].start,
            input.layout().spans()[0].end
        ),
        (1, 5)
    );
    assert_eq!(
        input.coordinates_at(0, 7).unwrap(),
        vec![
            [0, 0, 0],
            [1, 1, 1],
            [1, 1, 2],
            [1, 2, 1],
            [1, 2, 2],
            [3, 3, 3],
            [4, 4, 4],
        ]
    );
    assert_eq!(input.continuation(), 5);
    let image = &input.vision()[&input.layout().spans()[0].identity];
    assert_eq!(input.vision().len(), 1);
    assert_eq!(image.grid(), [1, 4, 4]);
    assert_eq!(image.pixels().shape(), [16, 24]);
    assert_eq!(image.spatial().patch_order(), &(0..16).collect::<Vec<_>>());

    let expanded = input.tokens().to_vec();
    let expanded = TokenPlan::new(
        expanded.clone(),
        InputLayout::new(expanded.len(), vec![]).unwrap(),
    )
    .unwrap();
    assert!(adapter.prepare(&model, expanded, &[media]).is_err());
}

/// One image placed twice is two spans naming one prepared image; the
/// second placement takes its own rotary coordinates after the first.
#[test]
fn qwen_adapter_prepares_a_repeated_image_once_for_every_placement() {
    let model = inspect_components(
        &directory(false),
        Some(&projector()),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    let adapter = QwenInputAdapter::new(
        FAMILY_IDS,
        Some(QwenImageTokens::new(IMAGE_PAD, VISION_START, VISION_END).unwrap()),
    );
    let placeholder = [VISION_START, IMAGE_PAD, VISION_END];
    let tokens = [&placeholder[..], &[TokenId(7)], &placeholder[..]].concat();
    let plan = TokenPlan::with_media_slots(
        tokens.clone(),
        InputLayout::new(tokens.len(), vec![]).unwrap(),
        vec![0..3, 4..7],
    )
    .unwrap();
    let input = adapter
        .prepare(&model, plan, &[prepared_qwen_media(&model, 2)])
        .unwrap();
    let [first, second] = input.layout().spans() else {
        panic!("two placements")
    };
    assert_eq!((first.start, first.end), (1, 5));
    assert_eq!((second.start, second.end), (8, 12));
    assert_eq!(first.identity, second.identity);
    assert_eq!(input.vision().len(), 1);
    assert_eq!(input.vision()[&first.identity].grid(), [1, 4, 4]);
    // Text resumes after the first image's extent; the second image starts
    // one row past the text between them.
    assert_eq!(
        input.coordinates_at(5, 4).unwrap(),
        vec![[3, 3, 3], [4, 4, 4], [5, 5, 5], [6, 6, 6]]
    );
    assert_eq!(input.coordinates_at(8, 1).unwrap(), vec![[6, 6, 6]]);
    // Each placeholder token expands to its span's rows; every other prompt
    // token is the row of the same token.
    let rows = (0..=tokens.len())
        .map(|position| input.prompt_position_row(position).unwrap())
        .collect::<Vec<_>>();
    assert_eq!(rows, [0, 1, 5, 6, 7, 8, 12, 13]);
    assert_eq!(input.prompt_position_row(tokens.len() + 1), None);
    for (position, token) in tokens.iter().enumerate() {
        if *token != IMAGE_PAD {
            assert_eq!(input.tokens()[rows[position]], *token);
        }
    }
    assert_eq!(rows[tokens.len()], input.tokens().len());
}

/// A closed input places every image it holds and holds every image its
/// spans place, and rejects malformed `source_boundaries`.
#[test]
fn prepared_input_holds_exactly_the_images_its_spans_place() {
    use magnitude_family_contracts::{InputPreparationError, PreparedModelInput};
    let model = inspect_components(
        &directory(false),
        Some(&projector()),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    let adapter = QwenInputAdapter::new(
        FAMILY_IDS,
        Some(QwenImageTokens::new(IMAGE_PAD, VISION_START, VISION_END).unwrap()),
    );
    let tokens = vec![VISION_START, IMAGE_PAD, VISION_END, TokenId(7)];
    let plan = TokenPlan::with_media_slots(
        tokens.clone(),
        InputLayout::new(tokens.len(), vec![]).unwrap(),
        Vec::from([0..3]),
    )
    .unwrap();
    let input = adapter
        .prepare(&model, plan, &[prepared_qwen_media(&model, 1)])
        .unwrap();
    let close = |vision, source_boundaries| {
        PreparedModelInput::new(
            &model,
            TokenPlan::new(input.tokens().to_vec(), input.layout().clone()).unwrap(),
            input.coordinates().to_vec(),
            input.continuation(),
            source_boundaries,
            vision,
        )
        .map(|_| ())
    };
    assert_eq!(
        close(input.vision().clone(), input.source_boundaries().to_vec()),
        Ok(())
    );
    assert_eq!(
        close(input.vision().clone(), vec![1, 1, 5, 6, 7]),
        Err(InputPreparationError::InputAlignment)
    );
    assert_eq!(
        close(input.vision().clone(), vec![0, 5, 1, 6, 7]),
        Err(InputPreparationError::InputAlignment)
    );
    assert_eq!(
        close(input.vision().clone(), vec![0, 1, 5, 6, 6]),
        Err(InputPreparationError::InputAlignment)
    );
    let mut unplaced = input.vision().clone();
    let image = unplaced.values().next().unwrap().clone();
    unplaced.insert("unplaced".into(), image);
    assert_eq!(
        close(unplaced, input.source_boundaries().to_vec()),
        Err(InputPreparationError::InputAlignment)
    );
    assert_eq!(
        close(Default::default(), input.source_boundaries().to_vec()),
        Err(InputPreparationError::InputAlignment)
    );
}

#[test]
fn qwen_adapter_rejects_media_with_wrong_processor_identity() {
    use magnitude_family_contracts::InputPreparationError;
    let model = inspect_components(
        &directory(false),
        Some(&projector()),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    let adapter = QwenInputAdapter::new(
        FAMILY_IDS,
        Some(QwenImageTokens::new(IMAGE_PAD, VISION_START, VISION_END).unwrap()),
    );
    let tokens = vec![VISION_START, IMAGE_PAD, VISION_END];
    let plan = TokenPlan::with_media_slots(
        tokens.clone(),
        InputLayout::new(tokens.len(), vec![]).unwrap(),
        Vec::from([0..3]),
    )
    .unwrap();
    let original = prepared_qwen_media(&model, 1);
    let altered = PreparedMedia::new("b".repeat(64), original.tensors().to_vec()).unwrap();
    assert_eq!(
        adapter.prepare(&model, plan, &[altered]).unwrap_err(),
        InputPreparationError::UnsupportedMedia
    );
}

#[test]
fn qwen_adapter_rejects_out_of_vocabulary_tokens() {
    use magnitude_family_contracts::InputPreparationError;
    let model = inspect_components(
        &directory(false),
        Some(&projector()),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    let adapter = QwenInputAdapter::new(
        FAMILY_IDS,
        Some(QwenImageTokens::new(IMAGE_PAD, VISION_START, VISION_END).unwrap()),
    );
    let plan = |tokens: Vec<TokenId>| {
        let len = tokens.len();
        TokenPlan::new(tokens, InputLayout::new(len, vec![]).unwrap()).unwrap()
    };
    let media = prepared_qwen_media(&model, 1);
    assert_eq!(
        adapter
            .prepare(&model, plan(vec![TokenId(16)]), &[])
            .unwrap_err(),
        InputPreparationError::TokenDomain
    );
    assert_eq!(
        adapter
            .prepare(
                &model,
                TokenPlan::with_media_slots(
                    vec![VISION_START, IMAGE_PAD, VISION_END, TokenId(16)],
                    InputLayout::new(4, vec![]).unwrap(),
                    Vec::from([0..3]),
                )
                .unwrap(),
                &[media],
            )
            .unwrap_err(),
        InputPreparationError::TokenDomain
    );
}

#[test]
fn qwen_adapter_accepts_literal_vision_markers_without_media() {
    let model = inspect_components(
        &directory(false),
        Some(&projector()),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    let adapter = QwenInputAdapter::new(
        FAMILY_IDS,
        Some(QwenImageTokens::new(IMAGE_PAD, VISION_START, VISION_END).unwrap()),
    );
    for tokens in [
        vec![TokenId(3), VISION_START, IMAGE_PAD, VISION_END, TokenId(7)],
        vec![TokenId(3), IMAGE_PAD, TokenId(7)],
        vec![VISION_START, TokenId(4), VISION_END],
    ] {
        let len = tokens.len();
        let plan = TokenPlan::new(tokens.clone(), InputLayout::new(len, vec![]).unwrap()).unwrap();
        let prepared = adapter
            .prepare(&model, plan, &[])
            .expect("literal vision marker tokens in text-only input must not fail InputAlignment");
        assert_eq!(prepared.tokens(), tokens.as_slice());
        assert!(prepared.layout().spans().is_empty());
        assert_eq!(prepared.continuation(), len);
        assert_eq!(
            prepared.coordinates(),
            &(0..len).map(|i| [i as i32; 3]).collect::<Vec<_>>()
        );
    }
}

#[test]
fn sequential_image_input_accepts_literal_markers_without_media() {
    use magnitude_artifacts::BoundaryRule;
    use magnitude_family_contracts::{ImageMarkers, SequentialImageInput, cell_raster_controls};
    let mut model = inspect_components(
        &directory(false),
        Some(&projector()),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    // Clear position table so cell_raster_controls validates cleanly.
    if let magnitude_family_contracts::VisionStem::Patch { positions, .. } =
        &mut model.vision.as_mut().unwrap().stem
    {
        *positions = None;
    }
    // Represents Nemotron-H's plain HTML <img>/<image>/</img> or any SequentialImageInput family.
    let markers = ImageMarkers::new(VISION_START, IMAGE_PAD, VISION_END).unwrap();
    let adapter = SequentialImageInput::new(
        "qwen35",
        Some(markers),
        BoundaryRule::Causal,
        cell_raster_controls,
    );
    for tokens in [
        vec![TokenId(3), VISION_START, IMAGE_PAD, VISION_END, TokenId(7)],
        vec![TokenId(3), VISION_START, TokenId(4), VISION_END, TokenId(7)],
        vec![TokenId(3), IMAGE_PAD, TokenId(7)],
    ] {
        let len = tokens.len();
        let plan = TokenPlan::new(tokens.clone(), InputLayout::new(len, vec![]).unwrap()).unwrap();
        let prepared = adapter
            .prepare(&model, plan, &[])
            .expect("literal markers in text-only input must not fail InputAlignment");
        assert_eq!(prepared.tokens(), tokens.as_slice());
        assert!(prepared.layout().spans().is_empty());
        assert_eq!(prepared.continuation(), len);
    }
}

#[test]
fn minicpm_canvas_input_accepts_literal_image_pad_without_media() {
    use magnitude_family_contracts::{
        FamilyError, MarkerTokens, PositionSampling, VisionResize, VisionStem,
    };
    let mut model = inspect_components(
        &directory(false),
        Some(&projector()),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    model.decoder.vocabulary = 256;
    {
        let vision = model.vision.as_mut().unwrap();
        vision.preprocessing.resize = VisionResize::Slices {
            resolution: 8,
            max_slices: 4,
        };
        if let VisionStem::Patch { positions, .. } = &mut vision.stem {
            let pos = positions.as_mut().unwrap();
            pos.sampling = PositionSampling::Buckets { side: 4 };
            pos.table.shape[0] = 16;
        }
    }
    struct SyntheticMiniCpmMarkers;
    impl MarkerTokens for SyntheticMiniCpmMarkers {
        fn marker(&self, text: &str) -> Result<TokenId, FamilyError> {
            Ok(match text {
                "<|image_pad|>" => IMAGE_PAD,
                "<image>" => TokenId(101),
                "</image>" => TokenId(102),
                "<slice>" => TokenId(103),
                "</slice>" => TokenId(104),
                "<image_id>" => TokenId(105),
                "</image_id>" => TokenId(106),
                "\n" => TokenId(107),
                d if d.len() == 1 && d.as_bytes()[0].is_ascii_digit() => {
                    TokenId(200 + u32::from(d.as_bytes()[0] - b'0'))
                }
                other => return Err(FamilyError::invalid(format!("unexpected marker {other}"))),
            })
        }
    }
    let adapter =
        magnitude_family_qwen35::minicpm::inputs::adapter(&model, &SyntheticMiniCpmMarkers)
            .unwrap();
    let tokens = vec![TokenId(3), IMAGE_PAD, TokenId(7)];
    let plan = TokenPlan::new(
        tokens.clone(),
        InputLayout::new(tokens.len(), vec![]).unwrap(),
    )
    .unwrap();
    let prepared = adapter
        .prepare(&model, plan, &[])
        .expect("literal <|image_pad|> in text-only input must not fail InputAlignment");
    assert_eq!(prepared.tokens(), tokens.as_slice());
    assert!(prepared.layout().spans().is_empty());
    assert_eq!(prepared.continuation(), tokens.len());
}

#[test]
fn qwen_adapter_mixed_image_and_literal_markers_and_malformed_layouts() {
    use magnitude_family_contracts::InputPreparationError;
    let model = inspect_components(
        &directory(false),
        Some(&projector()),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    let adapter = QwenInputAdapter::new(
        FAMILY_IDS,
        Some(QwenImageTokens::new(IMAGE_PAD, VISION_START, VISION_END).unwrap()),
    );
    let media = prepared_qwen_media(&model, 1);

    // Literal vision marker triple BEFORE and AFTER the single real image slot (indices 4..7).
    let tokens = vec![
        VISION_START,
        IMAGE_PAD,
        VISION_END,
        TokenId(5),
        VISION_START, // slot start = 4
        IMAGE_PAD,    // 5 -> expands to 4 merged cells
        VISION_END,   // 6
        TokenId(6),
        VISION_START,
        IMAGE_PAD,
        VISION_END,
    ];
    let plan = TokenPlan::with_media_slots(
        tokens.clone(),
        InputLayout::new(tokens.len(), vec![]).unwrap(),
        Vec::from([4..7]),
    )
    .unwrap();
    let prepared = adapter.prepare(&model, plan, &[media.clone()]).unwrap();
    // Expanded length: 11 - 1 + 4 = 14
    assert_eq!(prepared.tokens().len(), 14);
    let [span] = prepared.layout().spans() else {
        panic!("exactly one image span expected");
    };
    assert_eq!((span.start, span.end), (5, 9));
    // Literal markers before and after remain untouched as ordinary text tokens.
    assert_eq!(&prepared.tokens()[0..4], &[VISION_START, IMAGE_PAD, VISION_END, TokenId(5)]);
    assert_eq!(&prepared.tokens()[10..14], &[TokenId(6), VISION_START, IMAGE_PAD, VISION_END]);
    // Coordinates: 0..4 linear (0..4), VISION_START at 4 -> [4,4,4], 4 image cells at base=5
    // (next rotary = 5 + 2 = 7), VISION_END at 9 -> [7,7,7], trailing 4 tokens -> 8,9,10,11.
    assert_eq!(prepared.coordinates()[0..5], [[0; 3], [1; 3], [2; 3], [3; 3], [4; 3]]);
    assert_eq!(
        prepared.coordinates()[5..9],
        [[5, 5, 5], [5, 5, 6], [5, 6, 5], [5, 6, 6]]
    );
    assert_eq!(
        prepared.coordinates()[9..14],
        [[7; 3], [8; 3], [9; 3], [10; 3], [11; 3]]
    );
    assert_eq!(prepared.continuation(), 12);
    // Source boundaries map every source token cleanly.
    assert_eq!(
        prepared.source_boundaries(),
        &[0, 1, 2, 3, 4, 5, 9, 10, 11, 12, 13, 14]
    );

    // Malformed layouts must still be rejected with InputAlignment:
    // 1. media.is_empty() with non-empty media_slots
    let slot_without_media = TokenPlan::with_media_slots(
        vec![VISION_START, IMAGE_PAD, VISION_END],
        InputLayout::new(3, vec![]).unwrap(),
        Vec::from([0..3]),
    )
    .unwrap();
    assert_eq!(
        adapter.prepare(&model, slot_without_media, &[]).unwrap_err(),
        InputPreparationError::InputAlignment
    );
    // 2. media present with 0 media_slots (even if placeholder tokens exist in text)
    let media_without_slot = TokenPlan::new(
        vec![VISION_START, IMAGE_PAD, VISION_END],
        InputLayout::new(3, vec![]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        adapter
            .prepare(&model, media_without_slot, &[media.clone()])
            .unwrap_err(),
        InputPreparationError::InputAlignment
    );
    // 3. Declared slot contains wrong tokens (not [VISION_START, IMAGE_PAD, VISION_END])
    let bad_slot_tokens = TokenPlan::with_media_slots(
        vec![VISION_START, TokenId(5), VISION_END],
        InputLayout::new(3, vec![]).unwrap(),
        Vec::from([0..3]),
    )
    .unwrap();
    assert_eq!(
        adapter
            .prepare(&model, bad_slot_tokens, &[media.clone()])
            .unwrap_err(),
        InputPreparationError::InputAlignment
    );
    // 4. TokenPlan::with_media_slots rejects empty, overlapping, unordered, out-of-bounds slots
    let layout5 = InputLayout::new(5, vec![]).unwrap();
    let t5 = vec![TokenId(1); 5];
    assert_eq!(
        TokenPlan::with_media_slots(t5.clone(), layout5.clone(), Vec::from([2..2])).unwrap_err(),
        InputPreparationError::InputAlignment
    );
    assert_eq!(
        TokenPlan::with_media_slots(t5.clone(), layout5.clone(), vec![0..3, 2..4]).unwrap_err(),
        InputPreparationError::InputAlignment
    );
    assert_eq!(
        TokenPlan::with_media_slots(t5.clone(), layout5.clone(), vec![3..5, 0..2]).unwrap_err(),
        InputPreparationError::InputAlignment
    );
    assert_eq!(
        TokenPlan::with_media_slots(t5, layout5, Vec::from([3..6])).unwrap_err(),
        InputPreparationError::InputAlignment
    );
}

#[test]
fn sequential_image_input_mixed_image_and_literal_markers_and_malformed_layouts() {
    use magnitude_artifacts::BoundaryRule;
    use magnitude_family_contracts::{
        ImageMarkers, InputPreparationError, SequentialImageInput, cell_raster_controls,
    };
    let mut model = inspect_components(
        &directory(false),
        Some(&projector()),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    if let magnitude_family_contracts::VisionStem::Patch { positions, .. } =
        &mut model.vision.as_mut().unwrap().stem
    {
        *positions = None;
    }
    let markers = ImageMarkers::new(VISION_START, IMAGE_PAD, VISION_END).unwrap();
    let adapter = SequentialImageInput::new(
        "qwen35",
        Some(markers),
        BoundaryRule::Causal,
        cell_raster_controls,
    );
    let media = prepared_qwen_media(&model, 1);

    // Literal <img><image></img> before and after real image at slot 3..6.
    let tokens = vec![
        VISION_START,
        IMAGE_PAD,
        VISION_END,
        VISION_START, // slot start = 3
        IMAGE_PAD,
        VISION_END,
        VISION_START,
        IMAGE_PAD,
        VISION_END,
    ];
    let plan = TokenPlan::with_media_slots(
        tokens.clone(),
        InputLayout::new(tokens.len(), vec![]).unwrap(),
        Vec::from([3..6]),
    )
    .unwrap();
    let prepared = adapter.prepare(&model, plan, &[media.clone()]).unwrap();
    assert_eq!(prepared.tokens().len(), 12);
    let [span] = prepared.layout().spans() else {
        panic!("one span");
    };
    assert_eq!((span.start, span.end), (4, 8));
    assert_eq!(&prepared.tokens()[0..3], &[VISION_START, IMAGE_PAD, VISION_END]);
    assert_eq!(&prepared.tokens()[9..12], &[VISION_START, IMAGE_PAD, VISION_END]);
    assert_eq!(prepared.source_boundaries(), &[0, 1, 2, 3, 4, 8, 9, 10, 11, 12]);

    // Malformed: slot without media, media without slot, bad tokens inside slot
    assert_eq!(
        adapter
            .prepare(
                &model,
                TokenPlan::with_media_slots(
                    vec![VISION_START, IMAGE_PAD, VISION_END],
                    InputLayout::new(3, vec![]).unwrap(),
                    Vec::from([0..3]),
                )
                .unwrap(),
                &[],
            )
            .unwrap_err(),
        InputPreparationError::InputAlignment
    );
    assert_eq!(
        adapter
            .prepare(
                &model,
                TokenPlan::with_media_slots(
                    vec![VISION_START, TokenId(5), VISION_END],
                    InputLayout::new(3, vec![]).unwrap(),
                    Vec::from([0..3]),
                )
                .unwrap(),
                &[media],
            )
            .unwrap_err(),
        InputPreparationError::InputAlignment
    );
}

#[test]
fn minicpm_canvas_input_mixed_image_and_literal_markers_and_malformed_layouts() {
    use magnitude_artifacts::media::{DType, PreparedMedia, PreparedTensor};
    use magnitude_family_contracts::{
        FamilyError, InputPreparationError, MarkerTokens, PositionSampling, VisionResize,
        VisionStem,
    };
    let mut model = inspect_components(
        &directory(false),
        Some(&projector()),
        PackageIdentity {
            target: ArtifactIdentity([1; 32]),
            projector: Some(ArtifactIdentity([2; 32])),
        },
    )
    .unwrap();
    model.decoder.vocabulary = 256;
    {
        let vision = model.vision.as_mut().unwrap();
        vision.preprocessing.resize = VisionResize::Slices {
            resolution: 8,
            max_slices: 4,
        };
        if let VisionStem::Patch { positions, .. } = &mut vision.stem {
            let pos = positions.as_mut().unwrap();
            pos.sampling = PositionSampling::Buckets { side: 4 };
            pos.table.shape[0] = 16;
        }
    }
    struct SyntheticMiniCpmMarkers;
    impl MarkerTokens for SyntheticMiniCpmMarkers {
        fn marker(&self, text: &str) -> Result<TokenId, FamilyError> {
            Ok(match text {
                "<|image_pad|>" => IMAGE_PAD,
                "<image>" => TokenId(101),
                "</image>" => TokenId(102),
                "<slice>" => TokenId(103),
                "</slice>" => TokenId(104),
                "<image_id>" => TokenId(105),
                "</image_id>" => TokenId(106),
                "\n" => TokenId(107),
                d if d.len() == 1 && d.as_bytes()[0].is_ascii_digit() => {
                    TokenId(200 + u32::from(d.as_bytes()[0] - b'0'))
                }
                other => return Err(FamilyError::invalid(format!("unexpected marker {other}"))),
            })
        }
    }
    let adapter =
        magnitude_family_qwen35::minicpm::inputs::adapter(&model, &SyntheticMiniCpmMarkers)
            .unwrap();
    let vision = model.vision.as_ref().unwrap();
    let processor = ImageProcessor::new(vision.image_processor_config().unwrap()).unwrap();
    let media = PreparedMedia::new(
        processor.identity().into(),
        vec![
            PreparedTensor::new("pixel_values".into(), DType::F32, vec![16, 24], vec![0; 16 * 24 * 4])
                .unwrap(),
            PreparedTensor::new(
                "image_grid_thw".into(),
                DType::I64,
                vec![1, 3],
                [1i64, 4, 4].into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .unwrap(),
            PreparedTensor::new(
                "image_slice_grid".into(),
                DType::I64,
                vec![1, 2],
                [0i64, 0].into_iter().flat_map(i64::to_le_bytes).collect(),
            )
            .unwrap(),
        ],
    )
    .unwrap();

    // Literal <|image_pad|> BEFORE and AFTER the single real image slot at 2..3.
    let tokens = vec![IMAGE_PAD, TokenId(5), IMAGE_PAD, TokenId(6), IMAGE_PAD];
    let plan = TokenPlan::with_media_slots(
        tokens.clone(),
        InputLayout::new(tokens.len(), vec![]).unwrap(),
        Vec::from([2..3]),
    )
    .unwrap();
    let prepared = adapter.prepare(&model, plan, &[media.clone()]).unwrap();
    assert_eq!(prepared.layout().spans().len(), 1);
    assert_eq!(&prepared.tokens()[0..2], &[IMAGE_PAD, TokenId(5)]);
    assert_eq!(
        &prepared.tokens()[prepared.tokens().len() - 2..],
        &[TokenId(6), IMAGE_PAD]
    );

    // Malformed: slot without media, wrong token inside slot
    assert_eq!(
        adapter
            .prepare(
                &model,
                TokenPlan::with_media_slots(
                    vec![IMAGE_PAD],
                    InputLayout::new(1, vec![]).unwrap(),
                    Vec::from([0..1]),
                )
                .unwrap(),
                &[],
            )
            .unwrap_err(),
        InputPreparationError::InputAlignment
    );
    assert_eq!(
        adapter
            .prepare(
                &model,
                TokenPlan::with_media_slots(
                    vec![TokenId(5)],
                    InputLayout::new(1, vec![]).unwrap(),
                    Vec::from([0..1]),
                )
                .unwrap(),
                &[media],
            )
            .unwrap_err(),
        InputPreparationError::InputAlignment
    );
}
