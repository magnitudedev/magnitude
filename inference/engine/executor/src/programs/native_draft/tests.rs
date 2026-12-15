#[cfg(test)]
mod window_tests {
    use super::super::draft_fresh_span;

    #[test]
    fn fresh_windows_clip_both_sides_without_crossing_slots() {
        for start in [0, 9] {
            for width in [1, 2, 4, 32] {
                for row in start..start + 8 {
                    for causal in [false, true] {
                        let end = if causal { row + 1 } else { start + 8 };
                        let span = draft_fresh_span([start as i32, end as i32], row, Some(width));
                        for key in 0usize..24 {
                            let expected =
                                key >= start && key < end && row.abs_diff(key) < width as usize;
                            assert_eq!(key as i32 >= span[0] && (key as i32) < span[1], expected);
                        }
                    }
                }
            }
        }
        assert_eq!(draft_fresh_span([9, 17], 12, None), [9, 17]);
    }
}

#[cfg(test)]
mod census_tests {
    use super::super::*;
    use seismic::BackendName;

    fn multi_layer_dflash_fixture(
        layers: usize,
    ) -> (ModelDefinition, magnitude_artifacts::PackageManifest) {
        use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
        use magnitude_artifacts::{ArtifactIdentity, ComponentFile, ComponentManifest};
        use magnitude_family_contracts::{
            FeedForwardUp, HeadNorm, HistoryRows, InputNorm, Operator, OutputProjection,
            QueryProjection, RowProducer, ValueSource,
        };
        let (mut definition, mut manifest) =
            crate::planning::fixtures::separate_draft_fixture(false);
        let template = definition.draft.as_ref().unwrap().blocks[0].clone();
        let rename_block = |layer: usize| {
            let mut block = template.clone();
            let prefix = |name: &mut String| *name = format!("d{layer}_{name}");
            for sublayer in &mut block.sublayers {
                if let InputNorm::Rms(norm) = &mut sublayer.input {
                    prefix(&mut norm.weight.name);
                }
                match &mut sublayer.op {
                    Operator::Attention(attn) => {
                        if let QueryProjection::Full(w) = &mut attn.query {
                            prefix(&mut w.name);
                        }
                        if let HeadNorm::Rms(n) = &mut attn.query_norm {
                            prefix(&mut n.weight.name);
                        }
                        for source in &mut attn.history {
                            if let HistoryRows::Own(RowProducer::Projected(p)) = &mut source.rows {
                                prefix(&mut p.key.name);
                                if let ValueSource::Projected(v) = &mut p.value {
                                    prefix(&mut v.name);
                                }
                                if let HeadNorm::Rms(n) = &mut p.key_norm {
                                    prefix(&mut n.weight.name);
                                }
                            }
                        }
                        if let OutputProjection::Full(w) = &mut attn.output {
                            prefix(&mut w.name);
                        }
                    }
                    Operator::DenseFfn(dense) => {
                        if let FeedForwardUp::Gated { gate, up, .. } = &mut dense.up {
                            prefix(&mut gate.name);
                            prefix(&mut up.name);
                        }
                        prefix(&mut dense.down.name);
                    }
                    _ => unreachable!("fixture block has attention and dense sublayers"),
                }
            }
            block
        };
        let draft = definition.draft.as_mut().unwrap();
        draft.blocks = (0..layers).map(rename_block).collect();
        draft.block_attention = vec![BlockAttention::Bidirectional; layers];
        draft.block_size = 8;
        definition.validate().unwrap();

        let draft = definition.draft.as_ref().unwrap();
        let mut offset = 0u64;
        let tensors = crate::operators::draft::fusion_weights(draft)
            .into_iter()
            .chain(crate::operators::draft::draft_weights(draft).unwrap())
            .map(|(_, descriptor)| {
                let nbytes = descriptor.shape.iter().product::<u64>() * 2;
                let tensor = TensorDescriptor {
                    name: descriptor.name.clone(),
                    shape: descriptor.shape.clone(),
                    encoding: Encoding::F16,
                    offset,
                    nbytes,
                };
                offset += nbytes;
                tensor
            })
            .collect();
        manifest.draft = Some(ComponentManifest {
            files: vec![ComponentFile {
                path: "draft-5layer-fixture.gguf".into(),
                size: offset,
            }],
            identity: ArtifactIdentity([11; 32]),
            tensors,
        });
        (definition, manifest)
    }

    fn multi_layer_dflash2_fixture(
        layers: usize,
    ) -> (ModelDefinition, magnitude_artifacts::PackageManifest) {
        use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
        use magnitude_artifacts::{ArtifactIdentity, ComponentFile, ComponentManifest};
        use magnitude_family_contracts::{
            AttentionGate, BlockConvolutions, CandidateSelector, DynamicConvolution, FeedForwardUp,
            HeadNorm, HistoryRows, InputNorm, LayerConvolutions, Operator, OutputProjection,
            QueryProjection, RowProducer, ValueSource, WeightDescriptor,
        };
        let (mut definition, mut manifest) =
            crate::planning::fixtures::separate_draft_fixture(false);
        let hidden = definition.decoder.hidden;
        let vocabulary = definition.decoder.active_vocabulary();
        let template = definition.draft.as_ref().unwrap().blocks[0].clone();
        let rename_block = |layer: usize| {
            let mut block = template.clone();
            let prefix = |name: &mut String| *name = format!("d2_{layer}_{name}");
            for sublayer in &mut block.sublayers {
                if let InputNorm::Rms(norm) = &mut sublayer.input {
                    prefix(&mut norm.weight.name);
                }
                match &mut sublayer.op {
                    Operator::Attention(attn) => {
                        attn.gate = AttentionGate::None;
                        let q_rows = attn.heads * attn.width;
                        attn.query = QueryProjection::Full(WeightDescriptor::stored(
                            format!("d2_{layer}_q"),
                            &[q_rows, hidden],
                        ));
                        if let HeadNorm::Rms(n) = &mut attn.query_norm {
                            prefix(&mut n.weight.name);
                        }
                        for source in &mut attn.history {
                            if let HistoryRows::Own(RowProducer::Projected(p)) = &mut source.rows {
                                prefix(&mut p.key.name);
                                if let ValueSource::Projected(v) = &mut p.value {
                                    prefix(&mut v.name);
                                }
                                if let HeadNorm::Rms(n) = &mut p.key_norm {
                                    prefix(&mut n.weight.name);
                                }
                            }
                        }
                        if let OutputProjection::Full(w) = &mut attn.output {
                            prefix(&mut w.name);
                        }
                    }
                    Operator::DenseFfn(dense) => {
                        if let FeedForwardUp::Gated { gate, up, .. } = &mut dense.up {
                            prefix(&mut gate.name);
                            prefix(&mut up.name);
                        }
                        prefix(&mut dense.down.name);
                    }
                    _ => unreachable!("fixture block has attention and dense sublayers"),
                }
            }
            block
        };
        const CONV_KERNEL: u64 = 4;
        const CONV_GROUP: u64 = 16;
        let conv_coeffs = 2 * CONV_KERNEL * (hidden / CONV_GROUP);
        let conv_layers = (0..layers)
            .map(|layer| LayerConvolutions {
                attention: DynamicConvolution {
                    base: WeightDescriptor::stored(
                        format!("d2_{layer}_attn_conv_base"),
                        &[2, CONV_KERNEL, hidden],
                    ),
                    projection: WeightDescriptor::stored(
                        format!("d2_{layer}_attn_conv_proj"),
                        &[conv_coeffs, hidden],
                    ),
                },
                feed_forward: DynamicConvolution {
                    base: WeightDescriptor::stored(
                        format!("d2_{layer}_ffn_conv_base"),
                        &[2, CONV_KERNEL, hidden],
                    ),
                    projection: WeightDescriptor::stored(
                        format!("d2_{layer}_ffn_conv_proj"),
                        &[conv_coeffs, hidden],
                    ),
                },
            })
            .collect();
        const SELECTOR_RANK: u64 = 64;
        const SELECTOR_TOP_K: u64 = 8;
        let draft = definition.draft.as_mut().unwrap();
        draft.blocks = (0..layers).map(rename_block).collect();
        draft.block_attention = vec![BlockAttention::Bidirectional; layers];
        draft.block_size = 16;
        draft.convolutions = Some(BlockConvolutions {
            kernel: CONV_KERNEL,
            group: CONV_GROUP,
            layers: conv_layers,
        });
        draft.method = DraftMethod::DFlash2 {
            selector: CandidateSelector {
                rank: SELECTOR_RANK,
                top_k: SELECTOR_TOP_K,
                softcap_mode: SelectorSoftcapMode::BeforeCorrection,
                hidden: WeightDescriptor::stored("d2_sel_hidden", &[SELECTOR_RANK, hidden]),
                predecessor: WeightDescriptor::stored("d2_sel_pred", &[vocabulary, SELECTOR_RANK]),
                successor: WeightDescriptor::stored("d2_sel_succ", &[vocabulary, SELECTOR_RANK]),
            },
        };
        definition.validate().unwrap();

        let draft = definition.draft.as_ref().unwrap();
        let mut offset = 0u64;
        let tensors = crate::operators::draft::fusion_weights(draft)
            .into_iter()
            .chain(crate::operators::draft::draft_weights(draft).unwrap())
            .map(|(_, descriptor)| {
                let nbytes = descriptor.shape.iter().product::<u64>() * 2;
                let tensor = TensorDescriptor {
                    name: descriptor.name.clone(),
                    shape: descriptor.shape.clone(),
                    encoding: Encoding::F16,
                    offset,
                    nbytes,
                };
                offset += nbytes;
                tensor
            })
            .collect();
        manifest.draft = Some(ComponentManifest {
            files: vec![ComponentFile {
                path: "draft-dflash2-5layer-fixture.gguf".into(),
                size: offset,
            }],
            identity: ArtifactIdentity([12; 32]),
            tensors,
        });
        (definition, manifest)
    }

    fn setup_draft_fixture(
        definition: &ModelDefinition,
        manifest: &magnitude_artifacts::PackageManifest,
        proposals: u8,
    ) -> (
        ModelLoadPlan,
        crate::StateResourcePlan,
        Vec<DraftGraphClass>,
    ) {
        let method = crate::PlannedMethod::DFlash {
            proposals,
            widths: crate::DraftWidths::Adaptive,
        };
        let limits = ResourceLimits {
            max_launch_rows: 256,
            max_prefill_rows: 256,
            max_launch_slots: 16,
            max_selected_rows: 16,
            max_drafting_slots: 16,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let load = ModelLoadPlan::derive(
            manifest,
            definition,
            crate::ComponentSelection {
                head: true,
                vision: false,
            },
            seismic::Layout::Rows16,
            method,
            limits,
        )
        .unwrap();
        let state = crate::ResourcePlanner::state_plan(
            definition,
            &load,
            method,
            magnitude_state::KvCodec::Dense,
            limits,
            crate::ResourceCapacity {
                domain_bytes: 512 * 1024 * 1024,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        let classes = draft_graph_classes(
            limits,
            method.draft_rows(),
            &method.block_widths(),
            definition.draft.as_ref().unwrap(),
            false,
        )
        .unwrap();
        (load, state, classes)
    }

    fn assert_census_matches_individual_classes(
        definition: &ModelDefinition,
        manifest: &magnitude_artifacts::PackageManifest,
        proposals: u8,
    ) {
        let (load, state, classes) = setup_draft_fixture(definition, manifest, proposals);
        let plan = load
            .program_plan(definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        let draft_plan = plan.draft().unwrap();
        let geometry = DraftGeometry::new(definition, state.head_state().unwrap()).unwrap();
        assert_eq!(
            classes
                .iter()
                .any(|c| c.proposals == u64::from(proposals) && c.shaped),
            geometry.draft.method.variant().samples_proposals(),
            "only distribution sampling has a separate shaped program"
        );
        assert!(
            classes
                .iter()
                .any(|c| c.proposals == u64::from(proposals) && !c.shaped)
        );
        assert!(classes.iter().any(|c| c.slots == 0 && c.device));

        for backend in [
            BackendName::Cpu,
            BackendName::Cuda,
            BackendName::Metal,
            BackendName::Vulkan,
        ] {
            let mut family = DraftCensus::for_backend(seismic::PrecisionContract::Exact, backend);
            let (actual, n) = PreparedDraftGraphs::census(
                &mut family,
                &load,
                draft_plan,
                &geometry,
                classes.clone(),
            )
            .unwrap();
            let mut singles = DraftCensus::for_backend(seismic::PrecisionContract::Exact, backend);
            let mut expected = ProgramStorage::default();
            let mut launches = 0;
            for &class in &classes {
                let (storage, count) = PreparedDraftGraphs::census(
                    &mut singles,
                    &load,
                    draft_plan,
                    &geometry,
                    vec![class],
                )
                .unwrap();
                expected = expected.most(storage);
                launches = launches.max(count);
            }
            assert_eq!(actual, expected);
            assert_eq!(n, launches);
            assert_eq!(family, singles);
            assert_eq!(family.calls.len(), family.weights.len());
            assert_eq!(family.graphs.len(), classes.len());
            let expected = classes
                .iter()
                .filter(|c| c.entry_rows == c.slots && c.proposals > 0 && !c.device && !c.shaped)
                .map(|c| (c.proposals, c.slots))
                .collect::<std::collections::BTreeSet<_>>();
            let mut observed = std::collections::BTreeSet::new();
            for (width, rows, slots, calls) in &family.proposals {
                let width = u64::from(*width);
                assert!(
                    observed.insert((width, *slots)),
                    "duplicate plain proposal class"
                );
                assert_eq!(*rows, geometry.draft.block_rows(width));
                assert!(
                    family.weights[calls.clone()]
                        .iter()
                        .flatten()
                        .any(|role| *role == token_table(geometry.draft)),
                    "proposal demand must include the embedding table"
                );
            }
            assert_eq!(observed, expected);
        }
    }

    #[test]
    fn draft_family_census_matches_individual_classes() {
        let (definition, manifest) = multi_layer_dflash_fixture(5);
        assert_census_matches_individual_classes(&definition, &manifest, 7);
    }

    fn deepseek41_dspark_fixture(
        layers: usize,
    ) -> (ModelDefinition, magnitude_artifacts::PackageManifest) {
        deepseek41_dspark_fixture_with_experts(layers, 4)
    }

    fn deepseek41_dspark_fixture_with_experts(
        layers: usize,
        experts: u64,
    ) -> (ModelDefinition, magnitude_artifacts::PackageManifest) {
        use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
        use magnitude_artifacts::{
            ArtifactIdentity, ComponentFile, ComponentManifest, PackageIdentity, PackageManifest,
            TokenId,
        };
        use magnitude_family_contracts::{
            ActivationDType, ActivationFunction, Attention, AttentionGate, Block, BlockAttention,
            BlockElement, BlockLayout, BlockRounding, BlockScale, ConfidenceHead, Decoder,
            DraftDefinition, DraftEmbedding, DraftMethod, EmbeddingScale, EntryForm, ExitForm,
            ExitNorm, ExitSite, ExpertSelection, FamilyId, FeedForwardUp, GluLimit, HeadNorm,
            HistoryRows, HistorySource, HyperConnectionExit, HyperConnectionInput,
            HyperConnectionMixing, HyperConnectionWeights, HyperConnections, InputNorm,
            InputSemantics, MarkovHead, MediaRowAttention, Operator, OutputForm, OutputProjection,
            OutputRotary, ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm, Rotary,
            RotaryLayout, RotaryPair, RotaryPairing, RotaryPlacement, RouteNormalization,
            RoutedFfn, Router, RouterInput, RowProducer, RowRounding, ScoreFunction, SharedExpert,
            SharedExpertGate, SinkhornInput, SinkhornSite, Sublayer, SublayerIndex, TapPoint,
            TokenDomain, ValueNorm, ValueSource, WeightDescriptor,
        };

        let hidden = 256u64;
        let vocab = 256u64;
        let heads = 4u64;
        let width = 256u64;
        let q_rank = 256u64;
        let groups = 2u64;
        let o_rank = 128u64;
        let streams = 4u64;
        let mixes = (2 + streams) * streams;
        let selected = 2u64;
        let inter = 256u64;
        let markov_rank = 256u64;
        let cols = (heads * width) / groups;
        let ranks = groups * o_rank;
        let eps = 1e-6f64;

        let rms = |name: String, dim: u64| RmsNorm {
            weight: WeightDescriptor::stored(name, &[dim]),
            epsilon: eps,
        };
        let rotary = Rotary::Table {
            pairs: vec![
                RotaryPair {
                    frequency: 1.0,
                    amplitude: 1.0,
                };
                16
            ],
            layout: RotaryLayout {
                pairs: RotaryPairing::Adjacent,
                placement: RotaryPlacement::Trailing,
            },
            divisors: None,
            output: OutputRotary::Inverse,
        };
        let window_rounding = RowRounding::Block(BlockRounding {
            element: BlockElement::E4M3,
            block: 32,
            scale: BlockScale::Ue8m0,
            amax_floor: 1e-4,
        });
        let make_block = |prefix: &str, media_bias: bool| -> Block {
            let site = |kind: &str, norm_name: &str| {
                InputNorm::HyperConnectionMix(HyperConnectionInput {
                    site: HyperConnectionWeights::Sinkhorn(SinkhornSite {
                        function: WeightDescriptor::stored(
                            format!("{prefix}hc_{kind}_fn.weight"),
                            &[mixes, streams * hidden],
                        ),
                        base: WeightDescriptor::stored(
                            format!("{prefix}hc_{kind}_base.weight"),
                            &[mixes],
                        ),
                        scale: WeightDescriptor::stored(
                            format!("{prefix}hc_{kind}_scale.weight"),
                            &[3],
                        ),
                    }),
                    norm: Some(rms(format!("{prefix}{norm_name}.weight"), hidden)),
                })
            };
            let attention = Attention {
                heads,
                kv_heads: 1,
                width,
                query: QueryProjection::LowRank {
                    down: WeightDescriptor::stored(
                        format!("{prefix}attn_q_a.weight"),
                        &[q_rank, hidden],
                    ),
                    norm: rms(format!("{prefix}attn_q_a_norm.weight"), q_rank),
                    up: WeightDescriptor::stored(
                        format!("{prefix}attn_q_b.weight"),
                        &[heads * width, q_rank],
                    ),
                },
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::None,
                query_norm: HeadNorm::None,
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: WeightDescriptor::stored(
                            format!("{prefix}attn_kv.weight"),
                            &[width, hidden],
                        ),
                        value: ValueSource::StoredKey,
                        key_conv: None,
                        value_conv: None,
                        key_norm: HeadNorm::Rms(rms(
                            format!("{prefix}attn_kv_a_norm.weight"),
                            width,
                        )),
                        value_norm: ValueNorm::None,
                        domain: TokenDomain::Window { tokens: 128 },
                        rounding: window_rounding,
                    }),
                ))],
                rotary: rotary.clone(),
                relative_bias: None,
                log_scale: None,
                scale: (width as f64).powf(-0.5),
                media_rows: MediaRowAttention::Causal,
                sinks: magnitude_family_contracts::AttentionSinks::Static(
                    WeightDescriptor::stored(format!("{prefix}attn_sinks.weight"), &[heads]),
                ),
                output: OutputProjection::GroupedLowRank {
                    groups,
                    rank: o_rank,
                    a: WeightDescriptor::stored(
                        format!("{prefix}attn_output_a.weight"),
                        &[ranks, cols],
                    ),
                    b: WeightDescriptor::stored(
                        format!("{prefix}attn_output_b.weight"),
                        &[hidden, ranks],
                    ),
                },
            };
            let limit = Some(GluLimit::new(7.0).unwrap());
            let routed = RoutedFfn {
                experts,
                selected,
                intermediate: inter,
                router: Router {
                    weight: WeightDescriptor::stored(
                        format!("{prefix}ffn_gate_inp.weight"),
                        &[experts, hidden],
                    ),
                    input: RouterInput::Operator,
                    score: ScoreFunction::SqrtSoftplus,
                    selection: ExpertSelection::TopK {
                        bias: Some(WeightDescriptor::stored(
                            format!("{prefix}exp_probs_b.bias"),
                            &[experts],
                        )),
                    },
                    media_bias: media_bias.then(|| {
                        WeightDescriptor::stored(format!("{prefix}exp_probs_b_vl.bias"), &[experts])
                    }),
                    normalization: RouteNormalization::SumPlusEpsilon(1e-20),
                    scale: 1.0,
                },
                expert_up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit,
                    gate: WeightDescriptor::stored(
                        format!("{prefix}ffn_gate_exps.weight"),
                        &[experts, inter, hidden],
                    ),
                    up: WeightDescriptor::stored(
                        format!("{prefix}ffn_up_exps.weight"),
                        &[experts, inter, hidden],
                    ),
                },
                expert_down: WeightDescriptor::stored(
                    format!("{prefix}ffn_down_exps.weight"),
                    &[experts, hidden, inter],
                ),
                expert_scale: None,
                expert_output_norm: None,
                input_basis: None,
                latent: None,
                shared: Some(SharedExpert {
                    intermediate: inter,
                    up: FeedForwardUp::Gated {
                        activation: ActivationFunction::Silu,
                        limit,
                        gate: WeightDescriptor::stored(
                            format!("{prefix}ffn_gate_shexp.weight"),
                            &[inter, hidden],
                        ),
                        up: WeightDescriptor::stored(
                            format!("{prefix}ffn_up_shexp.weight"),
                            &[inter, hidden],
                        ),
                    },
                    down: WeightDescriptor::stored(
                        format!("{prefix}ffn_down_shexp.weight"),
                        &[hidden, inter],
                    ),
                    gate: SharedExpertGate::None,
                    output_norm: None,
                }),
            };
            Block {
                sublayers: vec![
                    Sublayer {
                        input: site("attn", "attn_norm"),
                        op: Operator::Attention(Box::new(attention)),
                        post_conv: None,
                        output: OutputForm::Scatter,
                    },
                    Sublayer {
                        input: site("ffn", "ffn_norm"),
                        op: Operator::RoutedFfn(Box::new(routed)),
                        post_conv: None,
                        output: OutputForm::Scatter,
                    },
                ],
                transition: None,
            }
        };

        let residual = ResidualForm::HyperConnections(HyperConnections {
            streams,
            mixing: HyperConnectionMixing::Sinkhorn {
                iterations: 20,
                epsilon: eps,
                norm_epsilon: eps,
                input: SinkhornInput::PreviousSite,
            },
        });
        let target_blocks = (0..2)
            .map(|i| make_block(&format!("blk.{i}."), true))
            .collect();
        let draft_blocks = (0..layers)
            .map(|i| make_block(&format!("dspark.blk.{i}."), false))
            .collect();
        let definition = ModelDefinition {
            family: FamilyId("deepseek41".into()),
            artifact_identity: PackageIdentity {
                target: ArtifactIdentity([41; 32]),
                projector: None,
            },
            inputs: InputSemantics { coordinate_axes: 1 },
            decoder: Decoder {
                activation_dtype: ActivationDType::BF16,
                hidden,
                vocabulary: vocab,
                context_limit: 4096,
                residual: residual.clone(),
                entry: EntryForm {
                    embedding: WeightDescriptor::stored("token_embd.weight", &[vocab, hidden]),
                    scale: EmbeddingScale::Unit,
                    norm: None,
                    per_layer: None,
                },
                blocks: target_blocks,
                exit: ExitForm {
                    norm: ExitNorm::HyperConnectionHead(HyperConnectionExit {
                        site: ExitSite::PreviousSite,
                        norm: Some(rms("output_norm.weight".into(), hidden)),
                    }),
                    output: WeightDescriptor::stored("output.weight", &[vocab, hidden]),
                    unpadded_vocabulary: None,
                    softcap: None,
                },
            },
            head: None,
            vision: None,
            draft: Some(DraftDefinition {
                method: DraftMethod::DSpark {
                    markov: MarkovHead::Bilinear {
                        rank: markov_rank,
                        embedding: WeightDescriptor::stored(
                            "markov_w1.weight",
                            &[vocab, markov_rank],
                        ),
                        projection: WeightDescriptor::stored(
                            "markov_w2.weight",
                            &[vocab, markov_rank],
                        ),
                    },
                    confidence: Some(ConfidenceHead {
                        weight: WeightDescriptor::stored(
                            "conf_proj.weight",
                            &[hidden + markov_rank],
                        ),
                        bias: None,
                    }),
                },
                taps: vec![TapPoint::Sublayer(SublayerIndex {
                    block: 1,
                    sublayer: 0,
                })],
                fusion: magnitude_family_contracts::DraftFusion::Linear {
                    projection: WeightDescriptor::stored("fc.weight", &[hidden, hidden]),
                    norm: rms("enc.output_norm.weight".into(), hidden),
                },
                embedding: DraftEmbedding::Target,
                output: None,
                embedding_scale: 1.0,
                residual,
                blocks: draft_blocks,
                context_projections: None,
                block_attention: vec![BlockAttention::Bidirectional; layers],
                convolutions: None,
                output_norm: rms("draft_output_norm.weight".into(), hidden),
                logit_softcap: None,
                block_size: 6,
                mask: magnitude_family_contracts::DraftMask::Token(TokenId(42)),
                layout: BlockLayout::AnchorFirst,
            }),
        };
        definition.validate().unwrap();
        crate::operators::draft::admit(&definition).unwrap();

        let make_manifest = |weights: Vec<(WeightRole, &WeightDescriptor)>,
                             path: &str,
                             id: u8|
         -> ComponentManifest {
            let mut offset = 0u64;
            let tensors = weights
                .into_iter()
                .map(|(_, d)| {
                    let encoding = if d.name.contains("_exps.") {
                        Encoding::Mxfp4
                    } else if d.name.contains("hc_")
                        || d.name.contains("norm")
                        || d.name.contains("sinks")
                        || d.name.contains("gate_inp")
                        || d.name.contains("probs_b")
                    {
                        Encoding::F32
                    } else {
                        Encoding::BF16
                    };
                    let elems: u64 = d.shape.iter().product();
                    let nbytes = match encoding {
                        Encoding::F32 => elems * 4,
                        Encoding::BF16 => elems * 2,
                        Encoding::Mxfp4 => (elems / 32) * 17,
                        _ => unreachable!(),
                    };
                    let tensor = TensorDescriptor {
                        name: d.name.clone(),
                        shape: d.shape.clone(),
                        encoding,
                        offset,
                        nbytes,
                    };
                    offset += nbytes;
                    tensor
                })
                .collect();
            ComponentManifest {
                files: vec![ComponentFile {
                    path: path.into(),
                    size: offset,
                }],
                identity: ArtifactIdentity([id; 32]),
                tensors,
            }
        };

        let mut target_weights = vec![
            (
                WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::Embedding,
                },
                &definition.decoder.entry.embedding,
            ),
            (
                WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::Output,
                },
                &definition.decoder.exit.output,
            ),
        ];
        target_weights.extend(crate::operators::exit_weights(&definition.decoder));
        target_weights.extend(crate::operators::decoder_weights(&definition.decoder));
        let draft = definition.draft.as_ref().unwrap();
        let draft_weights: Vec<_> = crate::operators::draft::fusion_weights(draft)
            .into_iter()
            .chain(crate::operators::draft::draft_weights(draft).unwrap())
            .collect();
        let manifest = PackageManifest {
            identity: definition.artifact_identity.clone(),
            target: make_manifest(target_weights, "deepseek41-target.gguf", 41),
            projector: None,
            draft: Some(make_manifest(draft_weights, "deepseek41-dspark.gguf", 42)),
        };
        (definition, manifest)
    }

    #[test]
    fn dflash2_family_census_matches_individual_classes() {
        let (definition, manifest) = multi_layer_dflash2_fixture(5);
        assert_census_matches_individual_classes(&definition, &manifest, 15);
    }

    #[test]
    fn deepseek41_dspark_family_census_matches_individual_classes() {
        let (definition, manifest) = deepseek41_dspark_fixture(3);
        let (load, _, _) = setup_draft_fixture(&definition, &manifest, 6);
        let plan = load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        assert_eq!(plan.target().taps().unwrap().streams, Some(4));
        let draft_plan = plan.draft().unwrap();
        let streams = draft_plan
            .streams()
            .expect("DSpark draft has Sinkhorn streams");
        assert_eq!(streams.streams, 4);
        assert!(draft_plan.blocks().iter().all(|b| matches!(
            b.feed_forward,
            crate::FeedForwardProgramSlot::GeneralRouted(_)
        )));

        assert_census_matches_individual_classes(&definition, &manifest, 6);
    }

    #[test]
    fn low_rank_streams_tapped_target_skips_stream_collapse_and_certifies_all_backends() {
        use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
        use magnitude_artifacts::{
            ArtifactIdentity, ComponentFile, ComponentManifest, PackageManifest,
        };
        use magnitude_family_contracts::{
            BlockAttention, BlockLayout, DraftDefinition, DraftEmbedding, DraftMethod,
            ResidualForm, RmsNorm, SublayerIndex, TapPoint, TokenId, WeightDescriptor, WeightKind,
            WeightRole, WeightScope,
        };

        // Start from the low-rank gated hyper-connection fixture (Qwen4-style 4 streams)
        // and duplicate its block into a 2-block target with entry + exit taps.
        let mut definition = crate::planning::fixtures::hyper_connection_fixture_definition();
        let hidden = definition.decoder.hidden;
        let vocab = definition.decoder.active_vocabulary();
        let mut block1 = definition.decoder.blocks[0].clone();
        // Give block 1 distinct tensor names so the manifest has no duplicate names.
        for sublayer in &mut block1.sublayers {
            if let magnitude_family_contracts::InputNorm::HyperConnectionMix(hc) =
                &mut sublayer.input
            {
                if let magnitude_family_contracts::HyperConnectionWeights::LowRankGated(site) =
                    &mut hc.site
                {
                    site.norm.weight.name = format!("b1_{}", site.norm.weight.name);
                    site.down.name = format!("b1_{}", site.down.name);
                    site.up.name = format!("b1_{}", site.up.name);
                    if let Some(inject) = &mut site.inject {
                        inject.name = format!("b1_{}", inject.name);
                    }
                }
            }
            if let magnitude_family_contracts::Operator::Attention(attn) = &mut sublayer.op {
                if let magnitude_family_contracts::QueryProjection::Full(w) = &mut attn.query {
                    w.name = format!("b1_{}", w.name);
                }
                if let magnitude_family_contracts::HeadNorm::Rms(n) = &mut attn.query_norm {
                    n.weight.name = format!("b1_{}", n.weight.name);
                }
                for source in &mut attn.history {
                    if let magnitude_family_contracts::HistoryRows::Own(
                        magnitude_family_contracts::RowProducer::Projected(p),
                    ) = &mut source.rows
                    {
                        p.key.name = format!("b1_{}", p.key.name);
                        if let magnitude_family_contracts::ValueSource::Projected(v) = &mut p.value
                        {
                            v.name = format!("b1_{}", v.name);
                        }
                        if let magnitude_family_contracts::HeadNorm::Rms(n) = &mut p.key_norm {
                            n.weight.name = format!("b1_{}", n.weight.name);
                        }
                    }
                }
                if let magnitude_family_contracts::OutputProjection::Full(w) = &mut attn.output {
                    w.name = format!("b1_{}", w.name);
                }
            }
        }
        definition.decoder.blocks.push(block1);

        let (draft_ref, _) = multi_layer_dflash2_fixture(1);
        let mut draft_block = draft_ref.draft.as_ref().unwrap().blocks[0].clone();
        // Resize the single-layer draft fixture block to match the hyper-connection hidden width.
        let mut draft_def = DraftDefinition {
            method: DraftMethod::DFlash,
            taps: vec![
                TapPoint::Sublayer(SublayerIndex {
                    block: 1,
                    sublayer: 0,
                }),
                TapPoint::Exit,
            ],
            fusion: magnitude_family_contracts::DraftFusion::Linear {
                projection: WeightDescriptor::stored("fc.weight", &[hidden, 2 * hidden]),
                norm: RmsNorm {
                    weight: WeightDescriptor::stored("enc.output_norm.weight", &[hidden]),
                    epsilon: 1e-6,
                },
            },
            embedding: DraftEmbedding::Target,
            output: None,
            embedding_scale: 1.0,
            residual: ResidualForm::Single,
            blocks: Vec::new(),
            context_projections: None,
            block_attention: vec![BlockAttention::Causal],
            convolutions: None,
            output_norm: RmsNorm {
                weight: WeightDescriptor::stored("draft_output_norm.weight", &[hidden]),
                epsilon: 1e-6,
            },
            logit_softcap: None,
            block_size: 8,
            mask: magnitude_family_contracts::DraftMask::Token(TokenId(vocab as u32 - 1)),
            layout: BlockLayout::MaskSlots,
        };
        if let magnitude_family_contracts::InputNorm::Rms(n) = &mut draft_block.sublayers[0].input {
            n.weight = WeightDescriptor::stored("draft_b0_attn_norm", &[hidden]);
        }
        if let magnitude_family_contracts::Operator::Attention(attn) =
            &mut draft_block.sublayers[0].op
        {
            let q_rows = attn.heads * attn.width;
            let kv_rows = attn.kv_heads * attn.width;
            attn.query = magnitude_family_contracts::QueryProjection::Full(
                WeightDescriptor::stored("draft_b0_q", &[q_rows, hidden]),
            );
            for source in &mut attn.history {
                if let magnitude_family_contracts::HistoryRows::Own(
                    magnitude_family_contracts::RowProducer::Projected(p),
                ) = &mut source.rows
                {
                    p.key = WeightDescriptor::stored("draft_b0_k", &[kv_rows, hidden]);
                    p.value = magnitude_family_contracts::ValueSource::Projected(
                        WeightDescriptor::stored("draft_b0_v", &[kv_rows, hidden]),
                    );
                }
            }
            attn.output = magnitude_family_contracts::OutputProjection::Full(
                WeightDescriptor::stored("draft_b0_o", &[hidden, q_rows]),
            );
        }
        if let magnitude_family_contracts::InputNorm::Rms(n) = &mut draft_block.sublayers[1].input {
            n.weight = WeightDescriptor::stored("draft_b0_ffn_norm", &[hidden]);
        }
        if let magnitude_family_contracts::Operator::DenseFfn(ffn) =
            &mut draft_block.sublayers[1].op
        {
            let inter = ffn.intermediate;
            if let magnitude_family_contracts::FeedForwardUp::Gated { gate, up, .. } = &mut ffn.up {
                *gate = WeightDescriptor::stored("draft_b0_gate", &[inter, hidden]);
                *up = WeightDescriptor::stored("draft_b0_up", &[inter, hidden]);
            }
            ffn.down = WeightDescriptor::stored("draft_b0_down", &[hidden, inter]);
        }
        draft_def.blocks.push(draft_block);
        definition.draft = Some(draft_def);
        definition.validate().unwrap();
        crate::operators::draft::admit(&definition).unwrap();

        let make_manifest = |weights: Vec<(WeightRole, &WeightDescriptor)>,
                             path: &str,
                             id: u8|
         -> ComponentManifest {
            let mut offset = 0u64;
            let mut seen = std::collections::HashSet::new();
            let tensors = weights
                .into_iter()
                .filter(|(_, d)| seen.insert(d.name.clone()))
                .map(|(_, d)| {
                    let encoding = Encoding::F16;
                    let nbytes = d.shape.iter().product::<u64>() * 2;
                    let tensor = TensorDescriptor {
                        name: d.name.clone(),
                        shape: d.shape.clone(),
                        encoding,
                        offset,
                        nbytes,
                    };
                    offset += nbytes;
                    tensor
                })
                .collect();
            ComponentManifest {
                files: vec![ComponentFile {
                    path: path.into(),
                    size: offset,
                }],
                identity: ArtifactIdentity([id; 32]),
                tensors,
            }
        };

        let mut target_weights = vec![
            (
                WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::Embedding,
                },
                &definition.decoder.entry.embedding,
            ),
            (
                WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::Output,
                },
                &definition.decoder.exit.output,
            ),
        ];
        target_weights.extend(crate::operators::exit_weights(&definition.decoder));
        target_weights.extend(crate::operators::decoder_weights(&definition.decoder));
        let draft = definition.draft.as_ref().unwrap();
        let draft_weights: Vec<_> = crate::operators::draft::fusion_weights(draft)
            .into_iter()
            .chain(crate::operators::draft::draft_weights(draft).unwrap())
            .collect();
        let manifest = PackageManifest {
            identity: definition.artifact_identity.clone(),
            target: make_manifest(target_weights, "qwen4-target.gguf", 51),
            projector: None,
            draft: Some(make_manifest(draft_weights, "qwen4-dflash.gguf", 52)),
        };

        let (load, _, _) = setup_draft_fixture(&definition, &manifest, 8);
        let plan = load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        // Low-rank gated hyper-connections tap each sublayer's mixed `[M, H]` input
        // directly without `stream_collapse` (`P = 0`).
        assert_eq!(plan.target().taps().unwrap().streams, None);

        assert_census_matches_individual_classes(&definition, &manifest, 8);
    }

    #[test]
    fn deepseek41_dspark_banked_streams_draft_experts_with_per_layer_vram_slots_and_full_host_tier()
    {
        let (definition, manifest) = deepseek41_dspark_fixture_with_experts(3, 32);
        let (resident_load, state, _) = setup_draft_fixture(&definition, &manifest, 6);
        let resident_head_bytes = resident_load.weight_demands().unwrap()[1].device;

        let substrate = crate::planning::BankSubstrate::new(
            BackendName::Cuda,
            seismic::NativeAllocations::EXACT,
            crate::planning::HostTier::Linked,
        );
        let banked_load = resident_load
            .clone()
            .with_expert_bank(
                &definition,
                24,
                None,
                1,
                crate::planning::FlightDepth::SERIAL,
                substrate,
            )
            .expect("streamed DeepSeek + DSpark banks both target and draft routed layers");

        let bank = banked_load
            .expert_bank()
            .expect("banked load has an expert bank");
        let draft_layers: Vec<(usize, &crate::planning::BankLayer)> = bank
            .layers()
            .iter()
            .enumerate()
            .filter(|(_, layer)| layer.is_draft())
            .collect();
        let target_layers: Vec<(usize, &crate::planning::BankLayer)> = bank
            .layers()
            .iter()
            .enumerate()
            .filter(|(_, layer)| !layer.is_draft())
            .collect();
        assert_eq!(
            draft_layers.len(),
            3,
            "all 3 DSpark routed MoE layers are banked"
        );
        assert!(!target_layers.is_empty());

        // Draft layers sit in their own dedicated BankGroup (isolated VRAM LRU).
        let target_group = target_layers[0].1.group;
        let draft_group = draft_layers[0].1.group;
        assert_ne!(target_group, draft_group);
        assert!(
            draft_layers
                .iter()
                .all(|(_, layer)| layer.group == draft_group)
        );

        // Under the unified marginal-value residency allocator, every single
        // step `s -> s + 1` in `0..max_slots()` is smooth (adds 1 slot to one
        // group), reaches whole at `max_slots()`, and disjointly sizes host
        // tier records to `E - V` (plus landing reserve / lent).
        assert_eq!(
            bank.max_slots(),
            32 + 32,
            "2 groups of 32 experts -> 64 total steps"
        );
        for s in 0..bank.max_slots() {
            let t_delta =
                bank.group_vram_slots(target_group, s + 1) - bank.group_vram_slots(target_group, s);
            let d_delta =
                bank.group_vram_slots(draft_group, s + 1) - bank.group_vram_slots(draft_group, s);
            assert_eq!(
                t_delta + d_delta,
                1,
                "each step advances exactly one group by 1 slot"
            );
        }
        assert!(
            bank.whole_at(bank.max_slots()),
            "bank must reach whole at max_slots"
        );
        let draft_vram = bank.group_vram_slots(draft_group, bank.slots);
        let draft_rem = 32 - draft_vram;
        assert!(
            bank.host_records(draft_group, 32) >= 3 * draft_rem,
            "all remaining 3×{draft_rem} non-VRAM draft experts must be backed in pinned Host RAM"
        );

        // First draft layer sets its own step word.
        let first_draft_idx = draft_layers[0].0;
        assert!(bank.sets_step(first_draft_idx));

        // Every draft expert stack in head_weights is Holding::Banked with source_bytes = 0.
        let head_weights = banked_load.head().expect("head weights present");
        let banked_draft_stacks: Vec<_> = head_weights
            .iter()
            .filter(|w| {
                matches!(w.role.scope, WeightScope::DraftSublayer(_))
                    && matches!(
                        w.role.kind,
                        WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown
                    )
            })
            .collect();
        assert_eq!(banked_draft_stacks.len(), 3 * 3);
        for weight in &banked_draft_stacks {
            assert!(
                weight.banked().is_some(),
                "{:?} must be Holding::Banked",
                weight.role
            );
            assert_eq!(
                weight.source_bytes, 0,
                "{:?} must have source_bytes = 0",
                weight.role
            );
        }
        let banked_head_bytes = banked_load.weight_demands().unwrap()[1].device;
        assert!(
            banked_head_bytes < resident_head_bytes,
            "head_weights VRAM demand must drop when DSpark experts are banked ({banked_head_bytes} vs {resident_head_bytes})"
        );

        // Program plan and draft graph certification succeed with LayerBank::Streamed.
        let plan = banked_load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        let draft_plan = plan.draft().unwrap();
        assert!(
            draft_plan
                .blocks()
                .iter()
                .all(|block| block.bank().is_some()),
            "every banked DSpark block carries a DraftBlockBinding::bank()"
        );
        let geometry = DraftGeometry::new(&definition, state.head_state().unwrap()).unwrap();
        let mut catalog =
            DraftCensus::for_backend(seismic::PrecisionContract::Exact, BackendName::Cuda);
        let method = crate::PlannedMethod::DFlash {
            proposals: 6,
            widths: crate::DraftWidths::Adaptive,
        };
        let limits = ResourceLimits {
            max_launch_rows: 256,
            max_prefill_rows: 256,
            max_launch_slots: 16,
            max_selected_rows: 16,
            max_drafting_slots: 16,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let banked_classes = draft_graph_classes(
            limits,
            method.draft_rows(),
            &method.block_widths(),
            definition.draft.as_ref().unwrap(),
            draft_plan.has_bank(),
        )
        .unwrap();
        assert!(
            banked_classes.iter().any(|c| c.slots > 0),
            "banked DSpark admits decode-sized drafting classes"
        );
        PreparedDraftGraphs::census(
            &mut catalog,
            &banked_load,
            draft_plan,
            &geometry,
            banked_classes,
        )
        .expect("banked DSpark draft graphs certify cleanly");

        // Unbanking restores all draft expert stacks to Holding::Whole.
        let unbanked = banked_load.unbanked();
        assert!(unbanked.expert_bank().is_none());
        for weight in unbanked.head().unwrap().iter().filter(|w| {
            matches!(w.role.scope, WeightScope::DraftSublayer(_))
                && matches!(
                    w.role.kind,
                    WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown
                )
        }) {
            assert!(weight.banked().is_none());
            assert!(weight.source_bytes > 0);
        }
    }

    #[test]
    fn deepseek41_dspark_resident_keeps_draft_experts_held_in_vram() {
        let (definition, manifest) = deepseek41_dspark_fixture_with_experts(3, 32);
        let (load, _, _) = setup_draft_fixture(&definition, &manifest, 6);
        assert!(load.expert_bank().is_none());
        for weight in load.head().unwrap().iter().filter(|w| {
            matches!(w.role.scope, WeightScope::DraftSublayer(_))
                && matches!(
                    w.role.kind,
                    WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown
                )
        }) {
            assert!(
                weight.banked().is_none(),
                "resident load keeps draft experts Held"
            );
            assert!(weight.source_bytes > 0);
        }
        let plan = load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        assert!(
            plan.draft()
                .unwrap()
                .blocks()
                .iter()
                .all(|block| block.bank().is_none()),
            "resident load leaves DraftBlockBinding::bank() as None"
        );
    }

    #[test]
    fn draft_admits_launch_matches_draft_graph_classes_for_banked_dspark_and_wide_unbanked() {
        let (definition, _manifest) = deepseek41_dspark_fixture_with_experts(3, 32);
        let draft = definition.draft.as_ref().unwrap();
        assert_eq!(draft.block_rows(5), 5, "DSpark block_rows(5) == 5");

        // Exact #488 reproduction: banked DSpark with proposals = 5, VERIFY_ROWS = 16.
        let banked_limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 4,
            max_selected_rows: 16,
            max_drafting_slots: 4,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let method = crate::PlannedMethod::DFlash {
            proposals: 5,
            widths: crate::DraftWidths::Adaptive,
        };
        assert_eq!(draft_block_row_bound(banked_limits, true), Some(16));
        assert!(draft_admits_launch(
            banked_limits,
            method.draft_rows(),
            draft,
            true,
            1,
            1,
            5
        ));
        assert!(draft_admits_launch(
            banked_limits,
            method.draft_rows(),
            draft,
            true,
            2,
            2,
            5
        ));
        assert!(
            !draft_admits_launch(banked_limits, method.draft_rows(), draft, true, 3, 3, 5),
            "row_class(3) = 4, 4 * 5 = 20 > VERIFY_ROWS (16) must be rejected"
        );
        assert!(
            !draft_admits_launch(banked_limits, method.draft_rows(), draft, true, 4, 4, 5),
            "row_class(4) = 4, 4 * 5 = 20 > VERIFY_ROWS (16) must be rejected"
        );

        let banked_classes = draft_graph_classes(
            banked_limits,
            method.draft_rows(),
            &method.block_widths(),
            draft,
            true,
        )
        .unwrap();
        let banked_set: std::collections::BTreeSet<_> = banked_classes.iter().copied().collect();
        let widths: Vec<usize> = std::iter::once(0usize)
            .chain(method.block_widths().into_iter().map(usize::from))
            .collect();
        for actual_slots in 1..=6 {
            for entry_tokens in [1, 2, 3, 4, 6, 8, 12, 16, 17, 64, 512, 513] {
                for &proposals in &widths {
                    let admitted = draft_admits_launch(
                        banked_limits,
                        method.draft_rows(),
                        draft,
                        true,
                        actual_slots,
                        entry_tokens,
                        proposals,
                    );
                    let within_raw = actual_slots <= banked_limits.max_launch_slots
                        && entry_tokens <= banked_limits.max_launch_rows
                        && (proposals == 0 || actual_slots <= banked_limits.max_drafting_slots);
                    let has_class = within_raw
                        && row_class(entry_tokens).is_some_and(|entry_rows| {
                            let slots = if proposals == 0 {
                                0
                            } else {
                                row_class(actual_slots).unwrap() as u64
                            };
                            banked_set.contains(&DraftGraphClass {
                                entry_rows: entry_rows as u64,
                                slots,
                                proposals: proposals as u64,
                                shaped: false,
                                windowed: true,
                                device: false,
                            })
                        });
                    assert_eq!(
                        admitted, has_class,
                        "banked divergence at slots={actual_slots}, entry={entry_tokens}, proposals={proposals}"
                    );
                }
            }
        }

        // Sibling 1: unbanked wide-block draft where slots * block_rows(proposals) > max_launch_rows.
        let wide_limits = ResourceLimits {
            max_launch_rows: 16,
            max_prefill_rows: 16,
            max_launch_slots: 8,
            max_selected_rows: 8,
            max_drafting_slots: 8,
            ..banked_limits
        };
        assert_eq!(draft_block_row_bound(wide_limits, false), Some(16));
        assert!(draft_admits_launch(wide_limits, 5, draft, false, 2, 2, 5));
        assert!(!draft_admits_launch(wide_limits, 5, draft, false, 3, 3, 5));
        // Sibling 3: injection-only exceeding max_launch_rows or max_launch_slots.
        assert!(draft_admits_launch(wide_limits, 5, draft, false, 8, 16, 0));
        assert!(!draft_admits_launch(wide_limits, 5, draft, false, 8, 17, 0));
        assert!(!draft_admits_launch(wide_limits, 5, draft, false, 9, 9, 0));
    }
}
