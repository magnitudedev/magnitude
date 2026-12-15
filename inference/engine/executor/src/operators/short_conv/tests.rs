use crate::planning::target_charge;
use crate::{
    ComponentSelection, ExecutionPath, FeedForwardProgramSlot, MixerProgramSlot, ModelLoadPlan,
    PlannedMethod, ResourceCapacity, ResourceLimits, ResourcePlanner, resident_layout,
    source_element,
};
use magnitude_artifacts::{
    ArtifactIdentity, ComponentFile, ComponentManifest, PackageIdentity, PackageManifest,
    gguf::{Encoding, TensorDescriptor},
};
use magnitude_family_contracts::{
    ActivationDType, ActivationFunction, Attention, AttentionGate, Block, Decoder, DenseFfn,
    EmbeddingScale, EntryForm, ExitForm, ExitNorm, ExpertSelection, FamilyId, FeedForwardUp,
    HeadNorm, HistoryRows, HistorySource, ImportTransform, InputNorm, InputSemantics,
    MediaRowAttention, ModelDefinition, Operator, OutputForm, OutputProjection,
    OutputRotary, ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm, Rotary,
    RotaryLayout, RotaryPair, RouteNormalization, RoutedFfn, Router, RouterInput,
    RowProducer, RowRange, RowRounding, TokenDomain,
    ScoreFunction, ShortConv, Sublayer, ValueNorm, ValueSource, WeightDescriptor,
};
use magnitude_state::KvCodec;
use seismic::BackendName;

const HIDDEN: u64 = 256;

/// An LFM2-shaped decoder: short-convolution blocks (the fused `in_proj`
/// split into B, C, X rows) with a dense and a routed feed-forward, and
/// an ungated NEOX attention block with a routed feed-forward (sigmoid
/// scores ranked with a selection bias, no shared expert). With
/// `post_norm` the short convolutions normalize their output before the
/// residual add (LFM3's sandwich norm).
fn lfm2(post_norm: bool) -> (ModelDefinition, PackageManifest) {
    let mut tensors = Vec::new();
    let mut offset = 0;
    let mut tensor = |name: String, shape: Vec<u64>| {
        let encoding = if shape.len() > 1 && !name.contains("conv.") {
            Encoding::BF16
        } else {
            Encoding::F32
        };
        let nbytes = source_element(encoding, *shape.last().unwrap())
            .unwrap()
            .canonical_byte_len(&shape)
            .unwrap();
        tensors.push(TensorDescriptor {
            name: name.clone(),
            shape: shape.clone(),
            encoding,
            offset,
            nbytes,
        });
        offset += nbytes;
        WeightDescriptor::stored(name, shape)
    };
    let rms = |weight| RmsNorm {
        weight,
        epsilon: 1e-5,
    };
    let mut short_conv = |layer: usize| {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let fused = tensor(name("shortconv.in_proj"), vec![3 * HIDDEN, HIDDEN]);
        let chunk = |block: u64| WeightDescriptor {
            name: fused.name.clone(),
            shape: vec![HIDDEN, HIDDEN],
            transforms: vec![ImportTransform::Rows(RowRange {
                start: block * HIDDEN,
                rows: HIDDEN,
            })],
        };
        Sublayer {
            input: InputNorm::Rms(rms(tensor(name("attn_norm"), vec![HIDDEN]))),
            op: Operator::ShortConv(Box::new(ShortConv {
                channels: HIDDEN,
                width: 3,
                input_gate: chunk(0),
                output_gate: chunk(1),
                value: chunk(2),
                convolution: tensor(name("shortconv.conv"), vec![HIDDEN, 3]),
                output: tensor(name("shortconv.out_proj"), vec![HIDDEN, HIDDEN]),
            })),
            post_conv: None,
            output: if post_norm {
                OutputForm::PostNorm(rms(tensor(name("post_attention_norm"), vec![HIDDEN])))
            } else {
                OutputForm::Residual
            },
        }
    };
    let conv = [short_conv(0), short_conv(2)];
    let attention = {
        let name = |suffix: &str| format!("blk.1.{suffix}");
        Sublayer {
            input: InputNorm::Rms(rms(tensor(name("attn_norm"), vec![HIDDEN]))),
            op: Operator::Attention(Box::new(Attention {
                heads: 4,
                kv_heads: 2,
                width: 64,
                query: QueryProjection::Full(tensor(name("attn_q"), vec![HIDDEN, HIDDEN])),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::None,
                query_norm: HeadNorm::Rms(rms(tensor(name("attn_q_norm"), vec![64]))),
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: tensor(name("attn_k"), vec![128, HIDDEN]),
                        value: ValueSource::Projected(tensor(
                            name("attn_v"),
                            vec![128, HIDDEN],
                        )),
                        key_norm: HeadNorm::Rms(rms(tensor(name("attn_k_norm"), vec![64]))),
                        value_norm: ValueNorm::None,
                        key_conv: None,
                        value_conv: None,
                        domain: TokenDomain::Token,
                        rounding: RowRounding::None,
                    }),
                ))],
                rotary: Rotary::Table {
                    pairs: (0..32)
                        .map(|pair| RotaryPair {
                            frequency: 1.0e6f64.powf(-(2 * pair) as f64 / 64.0),
                            amplitude: 1.0,
                        })
                        .collect(),
                    layout: RotaryLayout::HALF_SPLIT_LEADING,
                    divisors: None,
                    output: OutputRotary::None,
                },
                relative_bias: None,
                scale: 1.0 / 8.0,
                log_scale: None,
                media_rows: MediaRowAttention::Causal,
                sinks: magnitude_family_contracts::AttentionSinks::None,
                output: OutputProjection::Full(tensor(
                    name("attn_output"),
                    vec![HIDDEN, HIDDEN],
                )),
            })),
            post_conv: None,
            output: OutputForm::Residual,
        }
    };
    let dense = {
        let name = |suffix: &str| format!("blk.0.{suffix}");
        Sublayer {
            input: InputNorm::Rms(rms(tensor(name("ffn_norm"), vec![HIDDEN]))),
            op: Operator::DenseFfn(Box::new(DenseFfn {
                intermediate: 512,
                up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: tensor(name("ffn_gate"), vec![512, HIDDEN]),
                    up: tensor(name("ffn_up"), vec![512, HIDDEN]),
                },
                down: tensor(name("ffn_down"), vec![HIDDEN, 512]),
            })),
            post_conv: None,
            output: OutputForm::Residual,
        }
    };
    let mut routed = |layer: usize| {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let (experts, features) = (32, 128);
        Sublayer {
            input: InputNorm::Rms(rms(tensor(name("ffn_norm"), vec![HIDDEN]))),
            op: Operator::RoutedFfn(Box::new(RoutedFfn {
                experts,
                selected: 4,
                intermediate: features,
                router: Router {
                    weight: tensor(name("ffn_gate_inp"), vec![experts, HIDDEN]),
                    input: RouterInput::Operator,
                    score: ScoreFunction::Sigmoid,
                    selection: ExpertSelection::TopK {
                        bias: Some(tensor(name("exp_probs_b"), vec![experts])),
                    },
                    media_bias: None,
                    normalization: RouteNormalization::SumPlusEpsilon(1e-6),
                    scale: 1.0,
                },
                expert_up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: tensor(name("ffn_gate_exps"), vec![experts, features, HIDDEN]),
                    up: tensor(name("ffn_up_exps"), vec![experts, features, HIDDEN]),
                },
                expert_down: tensor(name("ffn_down_exps"), vec![experts, HIDDEN, features]),
                expert_scale: None,
                expert_output_norm: None,
                input_basis: None,
                latent: None,
                shared: None,
            })),
            post_conv: None,
            output: OutputForm::Residual,
        }
    };
    let [first_conv, last_conv] = conv;
    let blocks = vec![
        Block {
            transition: None,
            sublayers: vec![first_conv, dense],
        },
        Block {
            transition: None,
            sublayers: vec![attention, routed(1)],
        },
        Block {
            transition: None,
            sublayers: vec![last_conv, routed(2)],
        },
    ];
    let embedding = tensor("token_embd".into(), vec![512, HIDDEN]);
    let output_norm = tensor("token_embd_norm".into(), vec![HIDDEN]);
    let identity = PackageIdentity {
        target: ArtifactIdentity([6; 32]),
        projector: None,
    };
    let definition = ModelDefinition {
        family: FamilyId("lfm2-shaped".into()),
        artifact_identity: identity,
        inputs: InputSemantics { coordinate_axes: 1 },
        decoder: Decoder {
            activation_dtype: ActivationDType::BF16,
            hidden: HIDDEN,
            vocabulary: 512,
            context_limit: 4096,
            residual: ResidualForm::Single,
            entry: EntryForm {
                embedding: embedding.clone(),
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks,
            exit: ExitForm {
                norm: ExitNorm::Rms(rms(output_norm)),
                output: embedding,
                unpadded_vocabulary: None,
                softcap: None,
            },
        },
        head: None,
        vision: None,
        draft: None,
    };
    let manifest = PackageManifest {
        identity,
        target: ComponentManifest {
            files: vec![ComponentFile {
                path: "lfm2.gguf".into(),
                size: offset,
            }],
            identity: identity.target,
            tensors,
        },
        projector: None,
        draft: None,
    };
    (definition, manifest)
}

/// Short-convolution blocks plan with a one-component bank each, and
/// the decoder can size storage for both direct and post-norm residuals.
#[test]
fn short_convolution_blocks_plan_and_size_storage_on_every_backend() {
    for post_norm in [false, true] {
        short_convolution_blocks_plan_and_size_storage(post_norm);
    }
}

fn short_convolution_blocks_plan_and_size_storage(post_norm: bool) {
    let (definition, manifest) = lfm2(post_norm);
    definition.validate().unwrap();
    let limits = ResourceLimits {
        max_launch_rows: 64,
        max_prefill_rows: 64,
        max_launch_slots: 8,
        max_selected_rows: 64,
        max_drafting_slots: 8,
        exported_logits_rows: 0,
        max_images_per_request: 1,
        max_image_cells: 0,
        lookahead: false,
        chain_capacity: std::num::NonZeroUsize::MIN,
        conversations: std::num::NonZeroUsize::MIN,
    };
    for backend in [
        BackendName::Cpu,
        BackendName::Metal,
        BackendName::Cuda,
        BackendName::Vulkan,
    ] {
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            resident_layout(ExecutionPath::Native, backend),
            crate::PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
        )
        .unwrap();
        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let blocks = plan.target().blocks();
        assert!(matches!(
            blocks[0].mixer(),
            MixerProgramSlot::ShortConv(binding)
                if matches!(binding.tail, crate::SublayerTail::PostNorm { .. }) == post_norm
        ));
        assert!(matches!(
            blocks[0].feed_forward(),
            Some(FeedForwardProgramSlot::Dense(_))
        ));
        assert!(matches!(blocks[1].mixer(), MixerProgramSlot::Attention(_)));
        assert!(matches!(
            blocks[2].feed_forward(),
            Some(FeedForwardProgramSlot::GeneralRouted(binding))
                if binding.shape.shared.is_none() && binding.shape.score == 1
        ));
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
            ResourceCapacity {
                domain_bytes: 16 * 1024 * 1024 * 1024,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        // One F32 window per short-convolution layer.
        assert_eq!(state.target_state().recurrent_components.len(), 2);
        target_charge(&definition, &load, plan.target(), &state, limits)
            .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
        // The decode step streams every block's windows and weights.
        let demand = crate::assessment::demand::tests::demand_on(
            &definition,
            &load,
            magnitude_state::KvCodec::Dense,
            backend,
        )
        .unwrap();
        assert!(
            crate::assessment::demand::tests::streamed(&demand) > 0,
            "{backend:?}"
        );
    }
}
