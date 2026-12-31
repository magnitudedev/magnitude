use magnitude_artifacts::{
    catalog_headers::ComponentRole,
    gguf::{Array, Directory, Elements, Encoding, Metadata, Scalar, TensorDescriptor, Value},
    ArtifactIdentity, PackageIdentity, TokenId,
};
use magnitude_family_common::headers::{self, Header};
use magnitude_family_contracts::{
    AttentionGate, BlockAttention, BlockLayout, DraftDefinition, DraftEmbedding, DraftFusion,
    DraftMask, DraftMethod, DraftVariant, HeadNorm, HistoryDomain, HistoryRows, ImportTransform,
    MarkovHead, ModelDefinition, ModelFamily, Operator, OutputRotary, Rotary, RotaryLayout,
    ScaledActivations, SelectorSoftcapMode, SublayerIndex, TapPoint,
};
use magnitude_family_dflash::{inspect, recognizes, Error};
use magnitude_family_lfm2::Lfm2Family;
use magnitude_family_llama::LlamaFamily;
use magnitude_family_muse_glimmer::MuseGlimmerFamily;
use magnitude_family_nemotron_h::NemotronHFamily;
use magnitude_family_qwen35::Qwen35Family;

fn identity() -> PackageIdentity {
    PackageIdentity {
        target: ArtifactIdentity([7; 32]),
        projector: None,
    }
}

/// Catalog model `model`'s target.
const fn catalog_target(model: &'static str) -> Header {
    Header::Catalog(model, ComponentRole::Target)
}

/// Catalog model `model`'s separate draft.
const fn catalog_draft(model: &'static str) -> Header {
    Header::Catalog(model, ComponentRole::Draft)
}

/// Every catalog draft with its target, and the pinned drafts of the
/// architectures the catalog does not list.
const PAIRS: [(Header, Header); 6] = [
    (
        catalog_draft("qwen3.6-35b-a3b:gguf:q4"),
        catalog_target("qwen3.6-35b-a3b:gguf:q4"),
    ),
    (
        catalog_draft("muse-glimmer-30b:gguf:q4"),
        catalog_target("muse-glimmer-30b:gguf:q4"),
    ),
    (
        Header::Artifact("nemotron-3.5-lightning-30b-a3b-dflash"),
        Header::Artifact("nemotron-3.5-lightning-30b-a3b-nvfp4"),
    ),
    (
        Header::Artifact("lfm2.5-2.6b-dspark"),
        Header::Artifact("lfm2.5-2.6b-q4"),
    ),
    (
        Header::Artifact("lfm2.5-8b-a1b-dspark"),
        Header::Artifact("lfm2.5-8b-a1b-q4"),
    ),
    (
        Header::Artifact("minicpm5-2b-dspark"),
        Header::Artifact("minicpm5-2b-q4"),
    ),
];

fn family(target: Header) -> &'static dyn ModelFamily {
    let (Header::Catalog(name, _) | Header::Artifact(name)) = target;
    match name.split(':').next().unwrap() {
        "qwen3.6-35b-a3b" | "qwen3.6-27b-q4" | "qwen3.5-4b" | "qwen3.5-9b" | "qwen3.8-27b" => {
            &Qwen35Family
        }
        "muse-glimmer-30b" => &MuseGlimmerFamily,
        "nemotron-3.5-lightning-30b-a3b-nvfp4" => &NemotronHFamily,
        "lfm2.5-2.6b-q4" | "lfm2.5-8b-a1b-q4" => &Lfm2Family,
        "minicpm5-2b-q4" => &LlamaFamily,
        other => panic!("no family for {other}"),
    }
}

fn target(target: Header) -> ModelDefinition {
    family(target)
        .inspect(&target.directory(), None, identity())
        .unwrap_or_else(|error| panic!("{target}: {error}"))
}

/// Prospective explicit headers from the publication audit. Keep the upstream
/// headers untouched so omission remains independently testable.
fn explicit_directory(file: Header) -> Directory {
    let mut directory = file.directory();
    directory
        .metadata
        .retain(|entry| entry.name != "dflash.attention.causal");
    let value = if file == PAIRS[0].0 {
        Value::Array(vec![true, true, true, true, true, false].into())
    } else {
        Value::Scalar(Scalar::Bool(false))
    };
    directory.metadata.push(Metadata {
        name: "dflash.attention.causal".into(),
        value,
    });
    if file == PAIRS[1].0 {
        // Muse's source radius is inclusive; GGUF/engine windows use distance < W.
        directory
            .metadata
            .iter_mut()
            .find(|entry| entry.name == "dflash.attention.sliding_window")
            .unwrap()
            .value = Value::Scalar(Scalar::Unsigned(2049));
    }
    directory
}

/// Bind a draft through its target family's layer mapping (Nemotron-H's GGUF
/// layers are single sublayers; every other family's are blocks).
fn draft_of(draft: Header, target_file: Header) -> Result<DraftDefinition, Error> {
    let definition = target(target_file);
    let directory = explicit_directory(draft);
    let family = family(target_file);
    inspect(&directory, &definition, &|layer| {
        family.layer_entry(&definition, layer)
    })
}

fn block_taps(layers: &[u32]) -> Vec<TapPoint> {
    layers
        .iter()
        .map(|&block| TapPoint::Sublayer(SublayerIndex { block, sublayer: 0 }))
        .collect()
}

fn domains(draft: &DraftDefinition) -> Vec<HistoryDomain> {
    draft
        .blocks
        .iter()
        .map(|block| match &block.sublayers[0].op {
            Operator::Attention(attention) => match &attention.fresh().rows {
                HistoryRows::Own(producer) => producer.domain(),
                HistoryRows::Shared { .. } => panic!("a draft layer owns its history"),
            },
            _ => panic!("a draft layer starts with attention"),
        })
        .collect()
}

#[test]
fn every_catalog_draft_binds_against_its_target() {
    for (draft, target_file) in PAIRS {
        let definition =
            draft_of(draft, target_file).unwrap_or_else(|error| panic!("{draft}: {error}"));
        let mut model = target(target_file);
        model.draft = Some(definition.clone());
        model
            .validate()
            .unwrap_or_else(|error| panic!("{draft}: {error:?}"));
        assert!(model.deferred_forms().is_empty(), "{draft}");
        for block in &definition.blocks {
            let [mixer, feed_forward] = block.sublayers.as_slice() else {
                panic!("{draft}: a draft layer is [attention, feed-forward]");
            };
            let Operator::Attention(attention) = &mixer.op else {
                panic!("{draft}: attention first");
            };
            assert!(matches!(attention.gate, AttentionGate::None));
            assert!(matches!(attention.query_norm, HeadNorm::Rms(_)));
            assert!(matches!(attention.rotary, Rotary::Table { .. }));
            assert!(matches!(feed_forward.op, Operator::DenseFfn(_)));
        }
    }
}

#[test]
fn qwen_dflash_taps_eight_layers_with_five_sliding_windows() {
    let draft = draft_of(PAIRS[0].0, PAIRS[0].1).unwrap();
    assert_eq!(draft.method, DraftMethod::DFlash);
    assert_eq!(draft.layout, BlockLayout::MaskSlots);
    assert_eq!((draft.block_size, draft.max_proposals()), (16, 15));
    assert_eq!(draft.mask, DraftMask::Token(TokenId(248077)));
    assert_eq!(draft.taps, block_taps(&[2, 7, 12, 17, 23, 28, 33, 38]));
    let DraftFusion::Linear { projection, .. } = &draft.fusion else {
        panic!("expected linear fusion");
    };
    assert_eq!(projection.shape, [2048, 8 * 2048]);
    assert_eq!(draft.embedding, DraftEmbedding::Target);
    // A draft's window of W keeps q − k < W: W positions, its own included.
    let window = HistoryDomain::Window { tokens: 4096 };
    assert_eq!(
        domains(&draft),
        [
            window,
            window,
            window,
            window,
            window,
            // The full layer reads back as far as the draft's declared
            // context, here its locked header's 40960 tokens.
            HistoryDomain::Window { tokens: 40960 }
        ]
    );
    // Sliding layers read their block causally, the full layer wholly.
    assert_eq!(
        draft.block_attention,
        [
            BlockAttention::Causal,
            BlockAttention::Causal,
            BlockAttention::Causal,
            BlockAttention::Causal,
            BlockAttention::Causal,
            BlockAttention::Bidirectional
        ]
    );
    let Operator::Attention(attention) = &draft.blocks[0].sublayers[0].op else {
        unreachable!()
    };
    assert_eq!(
        (attention.heads, attention.kv_heads, attention.width),
        (32, 8, 128)
    );
    let Rotary::Table {
        pairs,
        layout: RotaryLayout::HALF_SPLIT_LEADING,
        divisors: None,
        output: OutputRotary::None,
    } = &attention.rotary
    else {
        panic!("plain rotary table");
    };
    assert_eq!(pairs.len(), 64);
    assert_eq!(pairs[1].frequency, 1e7f64.powf(-2.0 / 128.0));
    assert!(pairs.iter().all(|pair| pair.amplitude == 1.0));
}

#[test]
fn muse_dflash_windows_every_layer() {
    let draft = draft_of(PAIRS[1].0, PAIRS[1].1).unwrap();
    assert_eq!(draft.taps, block_taps(&[2, 14, 26, 38, 50]));
    assert_eq!(
        domains(&draft),
        vec![HistoryDomain::Window { tokens: 2049 }; 5]
    );
    assert_eq!(
        draft.block_attention,
        vec![BlockAttention::Bidirectional; 5]
    );
    let DraftFusion::Linear { projection, .. } = &draft.fusion else {
        panic!("expected linear fusion");
    };
    assert_eq!(projection.shape, [6656, 5 * 6656]);
    assert_eq!(draft.mask, DraftMask::Token(TokenId(201818)));
}

#[test]
fn muse_1_5_dflash2_binds_with_selector_and_conv() {
    let target_dir = headers::target("muse-glimmer-1.5-30b:gguf:eq4");
    let draft_dir = headers::draft("muse-glimmer-1.5-30b:gguf:eq4");
    assert!(recognizes(&draft_dir));
    let model = MuseGlimmerFamily
        .inspect(&target_dir, None, identity())
        .unwrap();
    let draft = inspect(&draft_dir, &model, &|layer| {
        MuseGlimmerFamily.layer_entry(&model, layer)
    })
    .unwrap();
    assert_eq!(draft.taps, block_taps(&[2, 14, 26, 38, 50]));
    assert_eq!(draft.block_size, 16);
    assert_eq!(
        domains(&draft),
        vec![HistoryDomain::Window { tokens: 2048 }; 5]
    );
    assert_eq!(
        draft.block_attention,
        vec![BlockAttention::Bidirectional; 5]
    );
    assert_eq!(draft.mask, DraftMask::Token(TokenId(201818)));
    assert_eq!(draft.method.variant(), DraftVariant::DFlash2);
}

#[test]
fn nemotron_dflash_has_yarn_its_own_embedding_and_second_level_scales() {
    let draft = draft_of(PAIRS[2].0, PAIRS[2].1).unwrap();
    assert!(
        matches!(draft.embedding, DraftEmbedding::Own(ref table) if table.shape == [131072, 2688])
    );
    assert_eq!(
        domains(&draft),
        vec![HistoryDomain::Window { tokens: 1048576 }; 6]
    );
    assert_eq!(draft.taps.len(), 6);
    assert_eq!(draft.taps.last(), Some(&TapPoint::Exit));
    let DraftFusion::Linear { projection, .. } = &draft.fusion else {
        panic!("expected linear fusion");
    };
    assert_eq!(
        projection.transforms,
        [ImportTransform::ScaleByTensor {
            tensor: "fc.scale".into(),
            activations: ScaledActivations::Rounded,
        }]
    );
    let Operator::Attention(attention) = &draft.blocks[0].sublayers[0].op else {
        unreachable!()
    };
    assert_eq!((attention.kv_heads, attention.width), (2, 128));
    let Rotary::Table { pairs, .. } = &attention.rotary else {
        panic!("rotary table");
    };
    let amplitude = 1.0 + 0.1 * 128f64.ln();
    assert!(pairs.iter().all(|pair| pair.amplitude == amplitude));
    // YaRN keeps the fastest pair and interpolates the slowest by 1/128.
    assert_eq!(pairs[0].frequency, 1.0);
    let slowest = 10_000f64.powf(-2.0 * 63.0 / 128.0);
    assert!((pairs[63].frequency - slowest / 128.0).abs() < 1e-18);
    let Operator::DenseFfn(ffn) = &draft.blocks[0].sublayers[1].op else {
        unreachable!()
    };
    assert_eq!(
        ffn.down.transforms,
        [ImportTransform::ScaleByTensor {
            tensor: "blk.0.ffn_down.scale".into(),
            activations: ScaledActivations::Rounded,
        }]
    );
}

#[test]
fn lfm2_dspark_samples_from_the_anchor_with_markov_and_confidence() {
    for (draft, target_file) in &PAIRS[3..5] {
        let definition = draft_of(*draft, *target_file).unwrap();
        assert_eq!(definition.layout, BlockLayout::AnchorFirst);
        assert_eq!((definition.block_size, definition.max_proposals()), (9, 9));
        assert_eq!(definition.mask, DraftMask::Token(TokenId(125017)));
        let DraftMethod::DSpark { markov, confidence } = &definition.method else {
            panic!("{draft}: DSpark");
        };
        let MarkovHead::Bilinear {
            rank,
            embedding,
            projection,
        } = markov
        else {
            panic!("expected bilinear Markov head");
        };
        assert_eq!(*rank, 256);
        assert_eq!(embedding.shape, [128000, 256]);
        assert_eq!(projection.shape, [128000, 256]);
        let confidence = confidence.as_ref().expect("confidence head");
        assert_eq!(confidence.weight.shape, [2048 + 256]);
        assert!(confidence.weight.transforms.is_empty());
        assert_eq!(confidence.bias.as_ref().unwrap().shape, [1]);
        let Operator::Attention(attention) = &definition.blocks[0].sublayers[0].op else {
            unreachable!()
        };
        assert_eq!(attention.width, 64);
    }
    assert_eq!(
        draft_of(PAIRS[3].0, PAIRS[3].1).unwrap().taps,
        block_taps(&[3, 10, 18, 22, 28])
    );
    assert_eq!(
        draft_of(PAIRS[4].0, PAIRS[4].1).unwrap().taps,
        block_taps(&[3, 7, 11, 15, 19])
    );
}

#[test]
fn minicpm5_dspark_flattens_its_stored_confidence_row() {
    let draft = draft_of(PAIRS[5].0, PAIRS[5].1).unwrap();
    assert_eq!(draft.layout, BlockLayout::AnchorFirst);
    assert_eq!(
        (draft.block_size, &draft.mask),
        (7, &DraftMask::Token(TokenId(75982)))
    );
    assert_eq!(draft.taps, block_taps(&[2, 11, 21, 31, 40]));
    let DraftMethod::DSpark { markov, confidence } = &draft.method else {
        panic!("DSpark");
    };
    let MarkovHead::Bilinear { embedding, .. } = markov else {
        panic!("expected bilinear Markov head");
    };
    assert_eq!(embedding.shape, [130560, 256]);
    let confidence = confidence.as_ref().expect("confidence head");
    assert_eq!(confidence.weight.shape, [2304]);
    assert_eq!(confidence.weight.transforms, [ImportTransform::Flatten]);
}

#[test]
fn drafts_and_targets_are_recognized_by_disjoint_families() {
    let targets: [&dyn ModelFamily; 5] = [
        &Qwen35Family,
        &MuseGlimmerFamily,
        &NemotronHFamily,
        &Lfm2Family,
        &LlamaFamily,
    ];
    for component in headers::index() {
        let file = format!("{} {}", component.model, component.role);
        let directory = headers::component(component);
        let draft = component.role == ComponentRole::Draft;
        let architecture = directory
            .value("general.architecture")
            .and_then(Value::string)
            .unwrap()
            .to_owned();
        // The catalog's other drafts are a Gemma assistant or an MTP head.
        assert_eq!(
            recognizes(&directory),
            draft && architecture == "dflash",
            "{file}"
        );
        if draft {
            for family in targets {
                assert!(
                    !family.recognizes(&directory),
                    "{} claims {file}",
                    family.name()
                );
            }
        }
    }
}

fn qwen_draft() -> (Directory, ModelDefinition) {
    (explicit_directory(PAIRS[0].0), target(PAIRS[0].1))
}

fn inspect_qwen(directory: &Directory, model: &ModelDefinition) -> Result<DraftDefinition, Error> {
    inspect(directory, model, &|layer| {
        Qwen35Family.layer_entry(model, layer)
    })
}

#[test]
fn a_missing_weight_is_refused() {
    let (mut directory, model) = qwen_draft();
    directory
        .tensors
        .retain(|tensor| tensor.name != "blk.3.attn_k_norm.weight");
    assert_eq!(
        inspect_qwen(&directory, &model).unwrap_err(),
        Error::MissingWeight("blk.3.attn_k_norm.weight".into())
    );
}

#[test]
fn an_unbound_or_foreign_weight_is_refused() {
    let (mut directory, model) = qwen_draft();
    directory.tensors.push(TensorDescriptor {
        name: "foreign.weight".into(),
        shape: vec![248320, 2048],
        encoding: Encoding::F32,
        offset: 0,
        nbytes: 0,
    });
    assert_eq!(
        inspect_qwen(&directory, &model).unwrap_err(),
        Error::Unadmitted { metadata: Vec::new(), tensors: vec!["foreign.weight".into()] }
    );
    // A layer beyond `block_count` is a known role no layer binds.
    let (mut directory, _) = qwen_draft();
    directory.tensors.push(TensorDescriptor {
        name: "blk.6.attn_norm.weight".into(),
        shape: vec![2048],
        encoding: Encoding::F32,
        offset: 0,
        nbytes: 0,
    });
    assert_eq!(
        inspect_qwen(&directory, &model).unwrap_err(),
        Error::Unadmitted { metadata: Vec::new(), tensors: vec!["blk.6.attn_norm.weight".into()] }
    );
}

#[test]
fn unknown_metadata_is_refused() {
    let (mut directory, model) = qwen_draft();
    directory.metadata.push(Metadata {
        name: "dflash.unknown_key".into(),
        value: Value::Scalar(Scalar::Unsigned(64)),
    });
    assert_eq!(
        inspect_qwen(&directory, &model).unwrap_err(),
        Error::Unadmitted {
            metadata: vec!["dflash.unknown_key".into()],
            tensors: Vec::new(),
        }
    );
}

#[test]
fn rope_dimension_count_must_match_head_width() {
    let (mut directory, model) = qwen_draft();
    let baseline = inspect_qwen(&directory, &model).unwrap();
    headers::set(
        &mut directory,
        "dflash.rope.dimension_count",
        Value::Scalar(Scalar::Unsigned(128)),
    );
    assert_eq!(inspect_qwen(&directory, &model).unwrap(), baseline);
    headers::set(
        &mut directory,
        "dflash.rope.dimension_count",
        Value::Scalar(Scalar::Unsigned(64)),
    );
    assert_eq!(
        inspect_qwen(&directory, &model).unwrap_err(),
        Error::Geometry("draft rope.dimension_count (64) differs from head width (128)".into())
    );
}

#[test]
fn a_wrong_shape_is_refused() {
    let (mut directory, model) = qwen_draft();
    let tensor = directory
        .tensors
        .iter_mut()
        .find(|tensor| tensor.name == "fc.weight")
        .unwrap();
    tensor.shape = vec![2048, 7 * 2048];
    assert_eq!(
        inspect_qwen(&directory, &model).unwrap_err(),
        Error::WeightShape {
            name: "fc.weight".into(),
            expected: vec![2048, 8 * 2048],
            received: vec![2048, 7 * 2048],
        }
    );
}

#[test]
fn a_draft_for_another_target_is_refused() {
    // The Qwen draft against the MiniCPM5 target: the taps fit, the width
    // does too, but the mask token is outside its vocabulary.
    let directory = PAIRS[0].0.directory();
    let model = target(PAIRS[5].1);
    assert!(matches!(
        inspect(&directory, &model, &|layer| LlamaFamily
            .layer_entry(&model, layer)),
        Err(Error::Metadata { .. })
    ));
    // The Muse draft against the Qwen target: the width differs.
    let directory = PAIRS[1].0.directory();
    let model = target(PAIRS[0].1);
    assert!(matches!(
        inspect_qwen(&directory, &model),
        Err(Error::Target(_))
    ));
}

#[test]
fn a_tap_beyond_the_target_is_refused() {
    let (mut directory, model) = qwen_draft();
    let layers = directory
        .metadata
        .iter_mut()
        .find(|item| item.name == "dflash.target_layers")
        .unwrap();
    layers.value = Value::Array(vec![2_u64, 41].into());
    assert!(matches!(
        inspect_qwen(&directory, &model),
        Err(Error::Target(_))
    ));
}

/// The published Qwen3.6 draft stores its tapped layers as INT32.
#[test]
fn signed_tap_indices_bind_as_unsigned_ones_do() {
    let (mut directory, model) = qwen_draft();
    let signed = inspect_qwen(&directory, &model).unwrap();
    let layers = directory
        .metadata
        .iter_mut()
        .find(|item| item.name == "dflash.target_layers")
        .unwrap();
    let Value::Array(array) = &layers.value else {
        panic!("the published target layers are an array");
    };
    let Ok(Elements::Signed(values)) = array.elements() else {
        panic!("the published target layers are a signed array");
    };
    layers.value = Value::Array(Array::from(
        values.iter().map(|&layer| layer as u64).collect::<Vec<_>>(),
    ));
    assert_eq!(inspect_qwen(&directory, &model).unwrap(), signed);
    let layers = directory
        .metadata
        .iter_mut()
        .find(|item| item.name == "dflash.target_layers")
        .unwrap();
    layers.value = Value::Array(vec![-1_i64].into());
    assert!(matches!(
        inspect_qwen(&directory, &model),
        Err(Error::Metadata { .. })
    ));
}

/// The released Qwen3.8 27B drafts against the Qwen3.8 27B target: the
/// catalog's DFlash2, and a DSpark the catalog does not ship (a pinned
/// artifact).
const QWEN38_TARGET: Header = catalog_target("qwen3.8-27b:gguf:q4");
const QWEN38_DSPARK: Header = Header::Artifact("qwen3.8-27b-dspark");
const QWEN38_DFLASH2: Header = catalog_draft("qwen3.8-27b:gguf:q4");

fn qwen38(draft: Header) -> Result<DraftDefinition, Error> {
    let model = Qwen35Family
        .inspect(&QWEN38_TARGET.directory(), None, identity())
        .unwrap();
    inspect(&explicit_directory(draft), &model, &|layer| {
        Qwen35Family.layer_entry(&model, layer)
    })
}

#[test]
fn qwen38_dspark_drafts_seven_from_the_anchor_with_yarn() {
    let draft = qwen38(QWEN38_DSPARK).unwrap();
    assert_eq!(draft.method.variant(), DraftVariant::DSpark);
    assert_eq!(draft.layout, BlockLayout::AnchorFirst);
    assert_eq!((draft.block_size, draft.max_proposals()), (7, 7));
    assert_eq!(draft.mask, DraftMask::Token(TokenId(248077)));
    assert_eq!(draft.taps, block_taps(&[5, 17, 29, 41, 53]));
    let Operator::Attention(attention) = &draft.blocks[0].sublayers[0].op else {
        unreachable!()
    };
    assert_eq!(
        (attention.heads, attention.kv_heads, attention.width),
        (40, 8, 128)
    );
    // YaRN folds into the pairs: the scaled low frequencies differ from the
    // plain table's.
    let Rotary::Table { pairs, .. } = &attention.rotary else {
        panic!("rotary table");
    };
    assert_eq!(pairs.len(), 64);
    assert_ne!(pairs[63].frequency, 1e7f64.powf(-126.0 / 128.0));
}

#[test]
fn qwen38_dflash2_convolves_every_sublayer_and_selects_a_path() {
    let draft = qwen38(QWEN38_DFLASH2).unwrap();
    assert_eq!(draft.method.variant(), DraftVariant::DFlash2);
    assert_eq!(draft.logit_softcap, None, "existing selector receives raw projected logits");
    assert_eq!(draft.embedding_scale, 1.0);
    assert_eq!(draft.layout, BlockLayout::MaskSlots);
    assert_eq!((draft.block_size, draft.max_proposals()), (8, 7));
    assert_eq!(draft.mask, DraftMask::Token(TokenId(248070)));
    assert_eq!(draft.taps, block_taps(&[6, 20, 34, 48, 62]));
    assert_eq!(
        domains(&draft),
        vec![HistoryDomain::Window { tokens: 2048 }; 5]
    );
    // Its header declares `attention.causal = false` for every layer.
    assert_eq!(
        draft.block_attention,
        vec![BlockAttention::Bidirectional; 5]
    );
    let DraftMethod::DFlash2 { selector } = &draft.method else {
        unreachable!()
    };
    let convolutions = draft.convolutions.as_ref().unwrap();
    assert_eq!((convolutions.kernel, convolutions.group), (2, 16));
    assert_eq!(convolutions.layers.len(), 5);
    for layer in &convolutions.layers {
        for convolution in [&layer.attention, &layer.feed_forward] {
            assert_eq!(convolution.base.shape, [2, 2, 5120]);
            assert_eq!(convolution.projection.shape, [1280, 5120]);
        }
    }
    assert_eq!((selector.rank, selector.top_k), (256, 16));
    assert_eq!(selector.hidden.shape, [256, 5120]);
    assert_eq!(selector.predecessor.shape, [248320, 256]);
    assert_eq!(selector.successor.shape, [248320, 256]);
    assert_eq!(selector.softcap_mode, SelectorSoftcapMode::BeforeCorrection);
    // One text axis over the whole head is the plain table.
    let Operator::Attention(attention) = &draft.blocks[0].sublayers[0].op else {
        unreachable!()
    };
    let Rotary::Table {
        pairs,
        layout: RotaryLayout::HALF_SPLIT_LEADING,
        divisors: None,
        output: OutputRotary::None,
    } = &attention.rotary
    else {
        panic!("plain rotary table");
    };
    assert_eq!(pairs.len(), 64);
    assert_eq!(pairs[1].frequency, 1e7f64.powf(-2.0 / 128.0));
}

#[test]
fn dflash2_roles_are_all_or_nothing() {
    let model = Qwen35Family
        .inspect(&QWEN38_TARGET.directory(), None, identity())
        .unwrap();
    let bind = |directory: &Directory| {
        inspect(directory, &model, &|layer| {
            Qwen35Family.layer_entry(&model, layer)
        })
    };
    let mut missing = QWEN38_DFLASH2.directory();
    headers::remove_tensor(&mut missing, "blk.4.ffn_conv_proj.weight");
    assert_eq!(
        bind(&missing).unwrap_err(),
        Error::MissingWeight("blk.4.ffn_conv_proj.weight".into())
    );
    // Selector metadata without the selector roles is not a DFlash draft.
    let mut stray = explicit_directory(QWEN38_DSPARK);
    headers::set(
        &mut stray,
        "dflash.selector_rank",
        Value::Scalar(Scalar::Unsigned(256)),
    );
    assert!(matches!(bind(&stray), Err(Error::Geometry(_))));
    // Sections that rotate a pair by an image axis are refused.
    let mut sectioned = QWEN38_DFLASH2.directory();
    headers::set(
        &mut sectioned,
        "dflash.rope.dimension_sections",
        Value::Array(vec![32_u64, 32, 0, 0].into()),
    );
    assert!(matches!(bind(&sectioned), Err(Error::Geometry(_))));
}

#[test]
fn missing_causality_is_not_inferred_from_windows() {
    let (mut directory, model) = qwen_draft();
    directory
        .metadata
        .retain(|entry| entry.name != "dflash.attention.causal");
    assert_eq!(
        inspect_qwen(&directory, &model),
        Err(Error::MissingCausality)
    );
}

#[test]
fn causality_requires_booleans_and_exact_layer_count() {
    for value in [
        Value::Scalar(Scalar::Unsigned(1)),
        Value::Array(vec![true; 5].into()),
        Value::Array(vec![1_u64; 6].into()),
    ] {
        let (mut directory, model) = qwen_draft();
        directory
            .metadata
            .iter_mut()
            .find(|entry| entry.name == "dflash.attention.causal")
            .unwrap()
            .value = value;
        assert!(matches!(
            inspect_qwen(&directory, &model),
            Err(Error::Metadata { .. })
        ));
    }
}

#[test]
fn scalar_causality_is_independent_of_window_pattern() {
    for causal in [false, true] {
        let (mut directory, model) = qwen_draft();
        directory
            .metadata
            .iter_mut()
            .find(|entry| entry.name == "dflash.attention.causal")
            .unwrap()
            .value = Value::Scalar(Scalar::Bool(causal));
        let draft = inspect_qwen(&directory, &model).unwrap();
        assert_eq!(
            draft.block_attention,
            vec![
                if causal {
                    BlockAttention::Causal
                } else {
                    BlockAttention::Bidirectional
                };
                6
            ]
        );
        assert_eq!(domains(&draft)[5], HistoryDomain::Window { tokens: 40960 });
    }
}

#[test]
fn a_full_layer_reads_no_further_back_than_the_trained_context() {
    // A draft trained on 40k-token sequences declares that context; its
    // full layer never reads keys further back than it, while its sliding
    // layers keep their narrower windows.
    let (mut directory, model) = qwen_draft();
    directory
        .metadata
        .iter_mut()
        .find(|entry| entry.name == "dflash.context_length")
        .unwrap()
        .value = Value::Scalar(Scalar::Unsigned(40960));
    let draft = inspect_qwen(&directory, &model).unwrap();
    let mut expected = vec![HistoryDomain::Window { tokens: 4096 }; 5];
    expected.push(HistoryDomain::Window { tokens: 40960 });
    assert_eq!(domains(&draft), expected);
}

/// Release qualification uses actual binary GGUF headers, not reconstructed JSON.
#[test]
#[ignore = "requires publication header paths"]
fn publication_binary_headers_bind() {
    let root = std::env::var("DRAFTER_PUBLICATION_HEADERS").unwrap();
    for (name, target_file) in [
        ("Qwen3.6-35B-A3B-DFlash", PAIRS[0].1),
        ("Muse-Glimmer-30B-DFlash", PAIRS[1].1),
        ("Qwen3.6-27B-DFlash", Header::Artifact("qwen3.6-27b-q4")),
        ("Qwen3.5-4B-DFlash", catalog_target("qwen3.5-4b:gguf:q4")),
        ("Qwen3.5-9B-DFlash", Header::Artifact("qwen3.5-9b-q4")),
        ("Qwen3.8-27B-DFlash2", QWEN38_TARGET),
        ("Qwen3.8-27B-DSpark", QWEN38_TARGET),
        ("MiniCPM5-2B-DSpark", PAIRS[5].1),
        ("LFM2.5-2.6B-DSpark", PAIRS[3].1),
        ("LFM2.5-8B-A1B-DSpark", PAIRS[4].1),
        (
            "NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4-DFlash",
            PAIRS[2].1,
        ),
    ] {
        let directory =
            magnitude_artifacts::gguf::inspect_header(format!("{root}/{name}.gguf")).unwrap();
        let model = target(target_file);
        let family = family(target_file);
        let draft = inspect(&directory, &model, &|layer| {
            family.layer_entry(&model, layer)
        })
        .unwrap();
        assert_eq!(draft.block_attention.len(), draft.blocks.len());
        if name == "Qwen3.6-27B-DFlash" {
            assert_eq!(
                draft.block_attention,
                vec![
                    BlockAttention::Causal,
                    BlockAttention::Causal,
                    BlockAttention::Causal,
                    BlockAttention::Causal,
                    BlockAttention::Bidirectional
                ]
            );
        } else if name.starts_with("Qwen3.5") || name == "Qwen3.6-35B-A3B-DFlash" {
            assert_eq!(
                draft.block_attention,
                vec![
                    BlockAttention::Causal,
                    BlockAttention::Causal,
                    BlockAttention::Causal,
                    BlockAttention::Causal,
                    BlockAttention::Causal,
                    BlockAttention::Bidirectional
                ]
            );
        } else {
            assert!(draft
                .block_attention
                .iter()
                .all(|attention| *attention == BlockAttention::Bidirectional));
        }
    }
}

#[test]
fn draft_readout_transforms_are_explicit_and_do_not_inherit_target_softcap() {
    let (mut directory, mut model) = qwen_draft();
    model.decoder.exit.softcap = Some(30.0);
    let raw = inspect_qwen(&directory, &model).unwrap();
    assert_eq!(raw.embedding_scale, 1.0);
    assert_eq!(raw.logit_softcap, None);
    headers::set(&mut directory, "dflash.final_logit_softcapping", Value::Scalar(Scalar::Float(30.0)));
    headers::set(&mut directory, "dflash.embedding_scale", Value::Scalar(Scalar::Float(2.0)));
    let transformed = inspect_qwen(&directory, &model).unwrap();
    assert_eq!(transformed.logit_softcap, Some(30.0));
    assert_eq!(transformed.embedding_scale, 2.0);
    for invalid in [-1.0, 1e-300, f64::NAN, f64::INFINITY, f64::MAX] {
        headers::set(&mut directory, "dflash.final_logit_softcapping", Value::Scalar(Scalar::Float(invalid)));
        assert!(inspect_qwen(&directory, &model).is_err());
    }
    headers::set(&mut directory, "dflash.final_logit_softcapping", Value::Scalar(Scalar::Float(0.0)));
    assert_eq!(inspect_qwen(&directory, &model).unwrap().logit_softcap, None);
    headers::set(&mut directory, "dflash.embedding_scale", Value::Scalar(Scalar::Float(0.0)));
    assert!(inspect_qwen(&directory, &model).is_err());

    // Issue #1006: `dflash.logit_scale = 1.0` (neutral) inspects cleanly;
    // non-1.0 positive scales return `Error::Geometry` (not `Error::Unadmitted`),
    // and non-positive/non-finite values return `Error::Metadata`.
    let (mut dir_ls, model_ls) = qwen_draft();
    headers::set(&mut dir_ls, "dflash.logit_scale", Value::Scalar(Scalar::Float(1.0)));
    inspect_qwen(&dir_ls, &model_ls).expect("dflash.logit_scale = 1.0 must inspect cleanly");
    for non_unit in [0.5, 2.0] {
        headers::set(&mut dir_ls, "dflash.logit_scale", Value::Scalar(Scalar::Float(non_unit)));
        assert!(
            matches!(inspect_qwen(&dir_ls, &model_ls), Err(Error::Geometry(_))),
            "dflash.logit_scale = {non_unit} must fail with Error::Geometry, not Unadmitted"
        );
    }
    for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        headers::set(&mut dir_ls, "dflash.logit_scale", Value::Scalar(Scalar::Float(invalid)));
        assert!(
            matches!(inspect_qwen(&dir_ls, &model_ls), Err(Error::Metadata { .. })),
            "dflash.logit_scale = {invalid} must fail with Error::Metadata"
        );
    }
}

#[test]
fn owned_projection_is_optional_and_requires_full_target_geometry() {
    let (mut directory, model) = qwen_draft();
    assert!(inspect_qwen(&directory, &model).unwrap().output.is_none());
    directory.tensors.push(TensorDescriptor {
        name: "output.weight".into(),
        shape: vec![model.decoder.vocabulary, model.decoder.hidden],
        encoding: Encoding::BF16,
        offset: 0,
        nbytes: 0,
    });
    let draft = inspect_qwen(&directory, &model).unwrap();
    assert!(draft.output.is_some());
    directory.tensors.last_mut().unwrap().shape[0] -= 1;
    assert!(inspect_qwen(&directory, &model).is_err());
    directory.tensors.last_mut().unwrap().shape[0] += 1;
    directory.tensors.last_mut().unwrap().shape[1] -= 1;
    assert!(inspect_qwen(&directory, &model).is_err());
}

#[test]
fn orphan_output_scale_is_refused() {
    let (mut directory, model) = qwen_draft();
    directory.tensors.push(TensorDescriptor {
        name: "output.scale".into(),
        shape: vec![1],
        encoding: Encoding::F32,
        offset: 0,
        nbytes: 0,
    });
    assert_eq!(inspect_qwen(&directory, &model).unwrap_err(), Error::Unadmitted { metadata: Vec::new(), tensors: vec!["output.scale".into()] });
}

#[test]
fn dflash2_selector_softcap_mode_and_exit_tap() {
    let model = Qwen35Family
        .inspect(&QWEN38_TARGET.directory(), None, identity())
        .unwrap();
    let target_blocks = model.decoder.blocks.len() as u64;
    let bind = |directory: &Directory| {
        inspect(directory, &model, &|layer| {
            Qwen35Family.layer_entry(&model, layer)
        })
    };

    // Explicit "before_correction" and "after_correction" with final_logit_softcapping and TapPoint::Exit.
    let mut directory = QWEN38_DFLASH2.directory();
    headers::set(
        &mut directory,
        "dflash.final_logit_softcapping",
        Value::Scalar(Scalar::Float(30.0)),
    );
    headers::set(
        &mut directory,
        "dflash.selector_softcap_mode",
        Value::Scalar(Scalar::String("after_correction".into())),
    );
    headers::set(
        &mut directory,
        "dflash.target_layers",
        Value::Array(vec![6_u64, 20, 34, 48, target_blocks].into()),
    );
    let after = bind(&directory).unwrap();
    assert_eq!(after.logit_softcap, Some(30.0));
    assert_eq!(after.taps.last(), Some(&TapPoint::Exit));
    let DraftMethod::DFlash2 { selector } = &after.method else {
        panic!("expected DFlash2");
    };
    assert_eq!(selector.softcap_mode, SelectorSoftcapMode::AfterCorrection);

    headers::set(
        &mut directory,
        "dflash.selector_softcap_mode",
        Value::Scalar(Scalar::String("before_correction".into())),
    );
    let before = bind(&directory).unwrap();
    let DraftMethod::DFlash2 { selector } = &before.method else {
        panic!("expected DFlash2");
    };
    assert_eq!(selector.softcap_mode, SelectorSoftcapMode::BeforeCorrection);

    // Invalid mode string is refused.
    headers::set(
        &mut directory,
        "dflash.selector_softcap_mode",
        Value::Scalar(Scalar::String("during_correction".into())),
    );
    assert!(matches!(bind(&directory), Err(Error::Metadata { key, .. }) if key == "dflash.selector_softcap_mode"));

    // Stray selector_softcap_mode on a non-DFlash2 draft is refused.
    let mut stray = explicit_directory(QWEN38_DSPARK);
    headers::set(
        &mut stray,
        "dflash.selector_softcap_mode",
        Value::Scalar(Scalar::String("after_correction".into())),
    );
    assert!(matches!(bind(&stray), Err(Error::Geometry(_))));
}
