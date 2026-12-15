use crate::planning::target_charge;
use crate::{
    ComponentSelection, ExecutionPath, FeedForwardProgramSlot, MixerProgramSlot, ModelLoadPlan,
    PlannedMethod, ResourceCapacity, ResourceLimits, ResourcePlanner, resident_layout,
    source_element,
};
use crate::{DenseScales, ExpertScales, GeneralRoutedScales, PlanError, StateSpaceScales};
use magnitude_artifacts::{
    ArtifactIdentity, ComponentFile, ComponentManifest, PackageIdentity, PackageManifest,
    gguf::{Encoding, TensorDescriptor},
};
use magnitude_family_contracts::{
    ActivationDType, ActivationFunction, Attention, AttentionGate, Block, Decoder,
    EmbeddingScale, EntryForm, ExitForm, ExitNorm, ExpertSelection, FamilyId, FeedForwardUp,
    HeadNorm, HistoryRows, HistorySource, ImportTransform, InputNorm, InputSemantics,
    LatentExperts, MediaRowAttention, ModelDefinition, Operator, OutputForm,
    OutputProjection, ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm, Rotary,
    RouteNormalization, RoutedFfn, Router, RouterInput, RowProducer, RowRounding,
    TokenDomain,
    ScaledActivations,
    ScoreFunction, SharedExpert, SharedExpertGate, StateSpace, Sublayer, SublayerIndex,
    ValueNorm, ValueSource, WeightDescriptor, WeightKind, WeightRole, WeightScope,
};
use magnitude_state::KvCodec;
use seismic::BackendName;

const HIDDEN: u64 = 256;
const HEADS: u64 = 8;
const HEAD_WIDTH: u64 = 64;
const STATE: u64 = 128;
const GROUPS: u64 = 2;

/// A Nemotron-H-shaped decoder: a lone state-space block, a state-space
/// block with a feed-forward, and a NoPE attention block with one.
fn hybrid() -> (ModelDefinition, PackageManifest) {
    hybrid_stored(|_| None)
}

/// [`hybrid`] with the matrices `scaled` names stored NVFP4 beside a
/// second-level scale of the stored shape it returns
/// (`ImportTransform::ScaleByTensor`), as Nemotron's NVFP4 files are.
fn hybrid_stored(
    scaled: impl Fn(&str) -> Option<Vec<u64>>,
) -> (ModelDefinition, PackageManifest) {
    let mut tensors = Vec::new();
    let mut offset = 0;
    let mut tensor = |name: String, shape: Vec<u64>| {
        let mut stored = |name: String, shape: Vec<u64>, encoding: Encoding| {
            let nbytes = source_element(encoding, *shape.last().unwrap())
                .unwrap()
                .canonical_byte_len(&shape)
                .unwrap();
            tensors.push(TensorDescriptor {
                name,
                shape,
                encoding,
                offset,
                nbytes,
            });
            offset += nbytes;
        };
        let mut descriptor = WeightDescriptor::stored(name.clone(), shape.clone());
        match scaled(&name) {
            Some(scale) => {
                stored(name.clone(), shape, Encoding::Nvfp4);
                let scale_name = format!("{name}.scale");
                stored(scale_name.clone(), scale, Encoding::F32);
                descriptor
                    .transforms
                    .push(ImportTransform::ScaleByTensor {
                        tensor: scale_name,
                        activations: ScaledActivations::Rounded,
                    });
            }
            None if shape.len() > 1 => stored(name, shape, Encoding::BF16),
            None => stored(name, shape, Encoding::F32),
        }
        descriptor
    };
    let rms = |weight| RmsNorm {
        weight,
        epsilon: 1e-5,
    };
    let inner = HEADS * HEAD_WIDTH;
    let channels = inner + 2 * GROUPS * STATE;
    let mut state_space = |layer: usize| {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        Sublayer {
            input: InputNorm::Rms(rms(tensor(name("attn_norm"), vec![HIDDEN]))),
            op: Operator::StateSpace(Box::new(StateSpace {
                heads: HEADS,
                head_width: HEAD_WIDTH,
                state: STATE,
                groups: GROUPS,
                convolution_width: 4,
                projection: tensor(name("ssm_in"), vec![inner + channels + HEADS, HIDDEN]),
                convolution: tensor(name("ssm_conv1d"), vec![channels, 4]),
                convolution_bias: tensor(name("ssm_conv1d.bias"), vec![channels]),
                time_bias: tensor(name("ssm_dt.bias"), vec![HEADS]),
                decay: tensor(name("ssm_a"), vec![HEADS]),
                skip: tensor(name("ssm_d"), vec![HEADS]),
                norm: rms(tensor(name("ssm_norm"), vec![inner])),
                norm_group: inner / GROUPS,
                output: tensor(name("ssm_out"), vec![HIDDEN, inner]),
            })),
            post_conv: None,
            output: OutputForm::Residual,
        }
    };
    let blocks_state_space = [state_space(0), state_space(1)];
    // Nemotron-H's LatentMoE form: sigmoid scores ranked with a
    // selection bias, sum + ε normalization and a scale, up-only ReLU²
    // experts (in a latent width when `latent`), an ungated up-only
    // shared expert.
    let mut routed = |layer: usize, latent: Option<u64>| {
        let name = |suffix: &str| format!("blk.{layer}.{suffix}");
        let (experts, features, shared) = (32, 128, 256);
        let width = latent.unwrap_or(HIDDEN);
        let relu2 = |up| FeedForwardUp::Plain {
            activation: ActivationFunction::ReluSquared,
            up,
        };
        Sublayer {
            input: InputNorm::Rms(rms(tensor(name("attn_norm"), vec![HIDDEN]))),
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
                    normalization: RouteNormalization::SumPlusEpsilon(1e-20),
                    scale: 2.5,
                },
                expert_up: relu2(tensor(name("ffn_up_exps"), vec![experts, features, width])),
                expert_down: tensor(name("ffn_down_exps"), vec![experts, width, features]),
                expert_scale: None,
                expert_output_norm: None,
                input_basis: None,
                latent: latent.map(|width| LatentExperts {
                    width,
                    down: tensor(name("ffn_latent_down"), vec![width, HIDDEN]),
                    up: tensor(name("ffn_latent_up"), vec![HIDDEN, width]),
                }),
                shared: Some(SharedExpert {
                    intermediate: shared,
                    up: relu2(tensor(name("ffn_up_shexp"), vec![shared, HIDDEN])),
                    down: tensor(name("ffn_down_shexp"), vec![HIDDEN, shared]),
                    gate: SharedExpertGate::None,
                    output_norm: None,
                }),
            })),
            post_conv: None,
            output: OutputForm::Residual,
        }
    };
    let feed_forwards = [routed(2, Some(128)), routed(4, None)];
    let attention = {
        let name = |suffix: &str| format!("blk.3.{suffix}");
        Sublayer {
            input: InputNorm::Rms(rms(tensor(name("attn_norm"), vec![HIDDEN]))),
            op: Operator::Attention(Box::new(Attention {
                heads: 4,
                kv_heads: 2,
                width: 128,
                query: QueryProjection::Full(tensor(name("attn_q"), vec![512, HIDDEN])),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::None,
                query_norm: HeadNorm::None,
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: tensor(name("attn_k"), vec![256, HIDDEN]),
                        value: ValueSource::Projected(tensor(
                            name("attn_v"),
                            vec![256, HIDDEN],
                        )),
                        key_norm: HeadNorm::None,
                        value_norm: ValueNorm::None,
                        key_conv: None,
                        value_conv: None,
                        domain: TokenDomain::Token,
                        rounding: RowRounding::None,
                    }),
                ))],
                rotary: Rotary::None,
                relative_bias: None,
                scale: 1.0 / 128f64.sqrt(),
                log_scale: None,
                media_rows: MediaRowAttention::Causal,
                sinks: magnitude_family_contracts::AttentionSinks::None,
                output: OutputProjection::Full(tensor(name("attn_output"), vec![HIDDEN, 512])),
            })),
            post_conv: None,
            output: OutputForm::Residual,
        }
    };
    let [lone, paired] = blocks_state_space;
    let [first_dense, second_dense] = feed_forwards;
    let blocks = vec![
        Block {
            transition: None,
            sublayers: vec![lone],
        },
        Block {
            transition: None,
            sublayers: vec![paired, first_dense],
        },
        Block {
            transition: None,
            sublayers: vec![attention, second_dense],
        },
    ];
    let embedding = tensor("token_embd".into(), vec![512, HIDDEN]);
    let output_norm = tensor("output_norm".into(), vec![HIDDEN]);
    let output = tensor("output".into(), vec![512, HIDDEN]);
    let identity = PackageIdentity {
        target: ArtifactIdentity([5; 32]),
        projector: None,
    };
    let definition = ModelDefinition {
        family: FamilyId("hybrid-state-space".into()),
        artifact_identity: identity,
        inputs: InputSemantics { coordinate_axes: 1 },
        decoder: Decoder {
            activation_dtype: ActivationDType::BF16,
            hidden: HIDDEN,
            vocabulary: 512,
            context_limit: 4096,
            residual: ResidualForm::Single,
            entry: EntryForm {
                embedding,
                scale: EmbeddingScale::Unit,
                norm: None,
                per_layer: None,
            },
            blocks,
            exit: ExitForm {
                norm: ExitNorm::Rms(rms(output_norm)),
                output,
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
                path: "hybrid.gguf".into(),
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

/// The decoder can size storage for lone and paired state-space blocks.
#[test]
fn hybrid_state_space_blocks_plan_and_size_storage_on_every_backend() {
    let (definition, manifest) = hybrid();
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
        assert!(matches!(blocks[0].mixer(), MixerProgramSlot::StateSpace(_)));
        assert!(blocks[0].feed_forward().is_none());
        assert!(matches!(
            blocks[1].feed_forward(),
            Some(FeedForwardProgramSlot::GeneralRouted(binding)) if binding.shape.latent
        ));
        assert!(matches!(
            blocks[2].feed_forward(),
            Some(FeedForwardProgramSlot::GeneralRouted(binding)) if !binding.shape.latent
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
        target_charge(&definition, &load, plan.target(), &state, limits)
            .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
        // The decode step streams every block's state and weights.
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

/// The matrices Nemotron's NVFP4 files scale: routed experts per expert
/// (block 2's up weight stores one value for its whole stack), shared
/// experts, latent projections, the Mamba-2 input and output projections
/// and the vocabulary projection per tensor.
fn nemotron_scales(name: &str) -> Option<Vec<u64>> {
    match name {
        "blk.4.ffn_up_exps" => Some(vec![1]),
        name if name.ends_with("_exps") => Some(vec![32]),
        name if name.ends_with("_shexp") || name.contains("ffn_latent") => Some(vec![1]),
        name if name.ends_with(".ssm_in") || name.ends_with(".ssm_out") => Some(vec![1]),
        name if [".attn_q", ".attn_k", ".attn_v", ".attn_output"]
            .iter()
            .any(|suffix| name.ends_with(suffix)) =>
        {
            Some(vec![1])
        }
        "output" => Some(vec![1]),
        _ => None,
    }
}

fn mixer_scope(block: u32) -> WeightScope {
    WeightScope::TargetSublayer(SublayerIndex { block, sublayer: 0 })
}

fn feed_forward_scope(block: u32) -> WeightScope {
    WeightScope::TargetSublayer(SublayerIndex { block, sublayer: 1 })
}

/// Second-level scales become resident beside their weights (one F32
/// value per matrix, charged in the component's weight bytes), bind the
/// accumulator-scale ports of every entry that reads them, and the
/// scaled plans have the same decode demand classes as unscaled weights.
#[test]
fn nvfp4_second_level_scales_plan_bind_and_size_storage_on_every_backend() {
    let (definition, manifest) = hybrid_stored(nemotron_scales);
    let (unscaled, unscaled_manifest) = hybrid();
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
    let selection = ComponentSelection {
        head: false,
        vision: false,
    };
    for backend in [
        BackendName::Cpu,
        BackendName::Metal,
        BackendName::Cuda,
        BackendName::Vulkan,
    ] {
        let layout = resident_layout(ExecutionPath::Native, backend);
        let load = ModelLoadPlan::derive(&manifest, &definition, selection, layout, crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS).unwrap();
        let extent = |scope, kind| {
            let plan = load
                .target()
                .iter()
                .find(|weight| weight.role == WeightRole { scope, kind })
                .unwrap();
            (
                plan.scale_extent(),
                plan.scale.as_ref().map(|scale| scale.resident_bytes),
            )
        };
        let (latent, plain) = (feed_forward_scope(1), feed_forward_scope(2));
        assert_eq!(extent(latent, WeightKind::ExpertUp), (32, Some(128)));
        assert_eq!(extent(latent, WeightKind::ExpertDown), (32, Some(128)));
        // A stored single value is resident once per matrix.
        assert_eq!(extent(plain, WeightKind::ExpertUp), (32, Some(128)));
        assert_eq!(extent(plain, WeightKind::SharedUp), (1, Some(4)));
        assert_eq!(extent(latent, WeightKind::LatentDown), (1, Some(4)));
        assert_eq!(
            extent(WeightScope::Target, WeightKind::Output),
            (1, Some(4))
        );
        for block in [0, 1] {
            assert_eq!(
                extent(mixer_scope(block), WeightKind::StateSpaceProjection),
                (1, Some(4))
            );
            assert_eq!(
                extent(mixer_scope(block), WeightKind::RecurrentOutput),
                (1, Some(4))
            );
        }
        for kind in [
            WeightKind::Query,
            WeightKind::Key,
            WeightKind::Value,
            WeightKind::AttentionOutput,
        ] {
            assert_eq!(extent(mixer_scope(2), kind), (1, Some(4)));
        }
        assert_eq!(extent(plain, WeightKind::Router), (0, None));
        let scale_bytes = load
            .target()
            .iter()
            .filter_map(|weight| weight.scale.as_ref())
            .map(|scale| scale.resident_bytes)
            .sum::<u64>();
        let packed_bytes = load
            .target()
            .iter()
            .map(|weight| weight.storage_bytes().unwrap())
            .sum::<u64>();
        // Each weight's storage is its representation, its scale and,
        // where Metal's token-packing GEMM reads it, its F32 packing bound.
        assert_eq!(
            packed_bytes,
            load.target()
                .iter()
                .map(|weight| weight.resident_bytes + 4 * weight.bound)
                .sum::<u64>()
                + scale_bytes
        );

        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let blocks = plan.target().blocks();
        // Both state-space mixers bind their projections' scales.
        for block in &blocks[..2] {
            let MixerProgramSlot::StateSpace(binding) = block.mixer() else {
                panic!("blocks 0 and 1 are state-space");
            };
            assert_eq!(
                binding.scales,
                StateSpaceScales {
                    projection: 1,
                    output: 1
                }
            );
        }
        let Some(FeedForwardProgramSlot::GeneralRouted(latent_binding)) =
            blocks[1].feed_forward()
        else {
            panic!("block 1 is general routed");
        };
        assert_eq!(
            latent_binding.scales,
            GeneralRoutedScales {
                experts: ExpertScales {
                    gate: 0,
                    up: 32,
                    down: 32,
                },
                shared: DenseScales {
                    gate: 0,
                    up: 1,
                    down: 1
                },
                latent: (1, 1),
            }
        );
        assert!(matches!(
            plan.target().readout().head,
            crate::ReadoutHead::Packed {
                weight_scale: 1,
                ..
            }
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
        target_charge(&definition, &load, plan.target(), &state, limits)
            .unwrap_or_else(|error| panic!("{backend:?}: {error}"));

        // Scales change no call or history read: they ride with their
        // weights.
        let shape = |definition: &ModelDefinition, load: &ModelLoadPlan| {
            let demand = crate::assessment::demand::tests::demand_on(
                definition,
                load,
                KvCodec::Dense,
                backend,
            )
            .unwrap();
            demand
                .calls
                .iter()
                .map(|call| (call.kernel.clone(), call.work.history))
                .collect::<Vec<_>>()
        };
        let unscaled_load =
            ModelLoadPlan::derive(&unscaled_manifest, &unscaled, selection, layout, crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS).unwrap();
        assert_eq!(shape(&definition, &load), shape(&unscaled, &unscaled_load));
    }
}

/// A scaled weight whose entry has no accumulator-scale port (the
/// router's) is refused at plan time.
#[test]
fn a_scaled_weight_without_a_scale_port_is_refused_at_plan_time() {
    let (definition, manifest) =
        hybrid_stored(|stored| (stored == "blk.4.ffn_gate_inp").then(|| vec![1]));
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        resident_layout(ExecutionPath::Native, BackendName::Metal),
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    assert_eq!(
        load.program_plan(&definition, KvCodec::Dense).unwrap_err(),
        PlanError::UnportedScale(WeightRole {
            scope: feed_forward_scope(2),
            kind: WeightKind::Router,
        })
    );
}

/// A scale that is not one F32 value, or one per matrix, is refused
/// when the load is planned.
#[test]
fn malformed_second_level_scales_are_refused_when_the_load_is_planned() {
    let derive = |scale: fn(&str) -> Option<Vec<u64>>| {
        let (definition, manifest) = hybrid_stored(scale);
        ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            resident_layout(ExecutionPath::Native, BackendName::Cpu),
            crate::PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
        )
    };
    // Neither one value nor one per expert.
    let error = derive(|name| (name == "blk.4.ffn_up_exps").then(|| vec![3])).unwrap_err();
    assert!(error.contains("not F32 [1] or [32]"), "{error}");
    // A matrix has one scale.
    let error = derive(|name| (name == "blk.4.ffn_up_shexp").then(|| vec![2])).unwrap_err();
    assert!(error.contains("not F32 [1] or [1]"), "{error}");
    // A named scale the component lacks.
    let (definition, mut manifest) = hybrid_stored(|name| (name == "output").then(|| vec![1]));
    manifest
        .target
        .tensors
        .retain(|tensor| tensor.name != "output.scale");
    let error = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        resident_layout(ExecutionPath::Native, BackendName::Cpu),
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap_err();
    assert!(error.contains("absent from its component"), "{error}");
}
