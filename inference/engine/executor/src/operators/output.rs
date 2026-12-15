use crate::assessment::demand::tests::demand_on;
use crate::planning::fixtures::{fixture_definition, fixture_manifest};
use crate::planning::target_charge;
use crate::{
    ComponentSelection, ExecutionPath, FeedForwardProgramSlot, MixerProgramSlot, ModelLoadPlan,
    PlannedMethod, ResourceCapacity, ResourceLimits, ResourcePlanner, SublayerTail,
    resident_layout,
};
use magnitude_family_contracts::{
    ModelDefinition, OutputForm, RmsNorm, UnweightedRms, WeightDescriptor,
};
use magnitude_state::KvCodec;
use seismic::BackendName;

/// The fixture with sandwich post-norms on both sublayers, a weightless
/// embedding RMS and a readout softcap (Muse Glimmer's forms).
fn sandwich() -> ModelDefinition {
    let mut definition = fixture_definition();
    let hidden = definition.decoder.hidden;
    for (index, sublayer) in definition.decoder.blocks[0]
        .sublayers
        .iter_mut()
        .enumerate()
    {
        sublayer.output = OutputForm::PostNorm(RmsNorm {
            weight: WeightDescriptor::stored(format!("post_norm_{index}"), [hidden]),
            epsilon: 1e-8,
        });
    }
    definition.decoder.entry.norm =
        Some(magnitude_family_contracts::EntryNorm::Unweighted(UnweightedRms {
            epsilon: 1e-5,
        }));
    definition.decoder.exit.softcap = Some(20.0);
    definition
}

#[test]
fn post_norm_sublayers_plan_size_and_assess_on_every_backend() {
    let definition = sandwich();
    crate::operators::admit(&definition, false).unwrap();
    let manifest = fixture_manifest(&definition);
    let limits = ResourceLimits {
        max_launch_rows: 64,
        max_prefill_rows: 64,
        max_launch_slots: 64,
        max_selected_rows: 64,
        max_drafting_slots: 64,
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
        // Unweighted entry RMS runs inside the gather in every serving regime.
        let kernels = crate::native::target_specializations(&definition.decoder, &load, plan.target(), seismic::PrecisionContract::Exact).unwrap();
        let expected = super::compiled::embedding_rows_spec(
            &plan.target().embedding(),
            true,
            false,
            seismic::PrecisionContract::Exact,
        );
        let gathers: Vec<_> = kernels.iter().filter(|k| k.entry() == "embedding_rows").collect();
        assert!(!gathers.is_empty());
        for gather in gathers {
            let normalized = crate::inventory::KernelSpecialization::of::<
                magnitude_kernels::entries::embedding_rows::Entry,
            >(&expected, gather.regime());
            assert_eq!(gather, &normalized, "{backend:?} prepared the wrong embedding");
        }
        let block = plan.target().blocks()[0];
        let MixerProgramSlot::Attention(attention) = block.mixer() else {
            panic!("the fixture mixes with attention");
        };
        assert!(matches!(attention.tail, SublayerTail::PostNorm { .. }));
        assert!(matches!(
            block.feed_forward(),
            Some(FeedForwardProgramSlot::Dense(dense))
                if matches!(dense.tail, SublayerTail::PostNorm { .. })
        ));
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
            ResourceCapacity {
                domain_bytes: 1024 * 1024 * 1024,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        target_charge(&definition, &load, plan.target(), &state, limits)
            .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
        // Each post-norm tail is a projection into F32 rows and a row
        // op: two sublayers add two calls to the plain fixture's nine.
        let demand = demand_on(&definition, &load, KvCodec::Dense, backend).unwrap();
        assert_eq!(demand.calls.len(), 11);
    }
}

#[test]
fn scaled_post_norms_plan_a_scaled_tail_with_a_layer_scale_role() {
    let mut definition = sandwich();
    let hidden = definition.decoder.hidden;
    definition.decoder.blocks[0].sublayers[1].output = OutputForm::ScaledPostNorm {
        norm: RmsNorm {
            weight: WeightDescriptor::stored("post_norm_1", [hidden]),
            epsilon: 1e-8,
        },
        layer_scale: WeightDescriptor::stored("layer_scale", [1]),
    };
    crate::operators::admit(&definition, false).unwrap();
    let manifest = fixture_manifest(&definition);
    let load = ModelLoadPlan::derive(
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
    .unwrap();
    assert!(load.weights().any(|weight| weight.role.kind
        == magnitude_family_contracts::WeightKind::LayerScale
        && weight.shape == [1]));
    let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
    let block = plan.target().blocks()[0];
    let MixerProgramSlot::Attention(attention) = block.mixer() else {
        panic!("the fixture mixes with attention");
    };
    assert!(matches!(
        attention.tail,
        SublayerTail::PostNorm { scaled: false, .. }
    ));
    assert!(matches!(
        block.feed_forward(),
        Some(FeedForwardProgramSlot::Dense(dense))
            if matches!(dense.tail, SublayerTail::PostNorm { scaled: true, .. })
    ));
}

#[test]
fn gated_post_norm_and_routed_norms_plan_size_and_assess_on_every_backend() {
    use magnitude_family_contracts::{
        ActivationFunction, ExpertSelection, FeedForwardUp, Operator, RouteNormalization,
        RoutedFfn, Router, RouterInput, ScoreFunction, SharedExpert, SharedExpertGate,
    };
    let mut definition = fixture_definition();
    let hidden = definition.decoder.hidden;
    let experts = 8u64;
    let features = 64u64;
    let rms = |name: &str, shape: &[u64]| RmsNorm {
        weight: WeightDescriptor::stored(name, shape.to_vec()),
        epsilon: 1e-6,
    };
    definition.decoder.blocks[0].sublayers[0].output = OutputForm::GatedPostNorm {
        norm: rms("post_attn_norm", &[hidden]),
        residual_scale: WeightDescriptor::stored("attn_residual_scale", [hidden]),
    };
    let routed = RoutedFfn {
        experts,
        selected: 2,
        intermediate: features,
        router: Router {
            weight: WeightDescriptor::stored("router", [experts, hidden]),
            input: RouterInput::Operator,
            score: ScoreFunction::Softmax,
            selection: ExpertSelection::TopK { bias: None },
            media_bias: None,
            normalization: RouteNormalization::Sum,
            scale: 1.0,
        },
        expert_up: FeedForwardUp::Gated {
            activation: ActivationFunction::Silu,
            limit: None,
            gate: WeightDescriptor::stored("exp_gate", [experts, features, hidden]),
            up: WeightDescriptor::stored("exp_up", [experts, features, hidden]),
        },
        expert_down: WeightDescriptor::stored("exp_down", [experts, hidden, features]),
        expert_scale: None,
        expert_output_norm: Some(rms("exp_out_norm", &[experts, hidden])),
        input_basis: None,
        latent: None,
        shared: Some(SharedExpert {
            intermediate: features,
            up: FeedForwardUp::Gated {
                activation: ActivationFunction::Silu,
                limit: None,
                gate: WeightDescriptor::stored("sh_gate", [features, hidden]),
                up: WeightDescriptor::stored("sh_up", [features, hidden]),
            },
            down: WeightDescriptor::stored("sh_down", [hidden, features]),
            gate: SharedExpertGate::None,
            output_norm: Some(rms("sh_out_norm", &[hidden])),
        }),
    };
    definition.decoder.blocks[0].sublayers[1].op = Operator::RoutedFfn(Box::new(routed));
    definition.decoder.blocks[0].sublayers[1].output = OutputForm::GatedPostNorm {
        norm: rms("post_ffn_norm", &[hidden]),
        residual_scale: WeightDescriptor::stored("ffn_residual_scale", [hidden]),
    };

    crate::operators::admit(&definition, false).unwrap();
    let manifest = fixture_manifest(&definition);
    let limits = ResourceLimits {
        max_launch_rows: 64,
        max_prefill_rows: 64,
        max_launch_slots: 64,
        max_selected_rows: 64,
        max_drafting_slots: 64,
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
        let block = plan.target().blocks()[0];
        let MixerProgramSlot::Attention(attention) = block.mixer() else {
            panic!("the fixture mixes with attention");
        };
        assert!(matches!(attention.tail, SublayerTail::GatedPostNorm { .. }));
        let Some(FeedForwardProgramSlot::GeneralRouted(routed_binding)) = block.feed_forward()
        else {
            panic!("expected GeneralRouted");
        };
        assert!(matches!(routed_binding.tail, SublayerTail::GatedPostNorm { .. }));
        assert!(routed_binding.shared_output_norm.is_some());
        assert!(routed_binding.expert_output_norm.is_some());
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
            ResourceCapacity {
                domain_bytes: 1024 * 1024 * 1024,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        target_charge(&definition, &load, plan.target(), &state, limits)
            .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
        demand_on(&definition, &load, KvCodec::Dense, backend)
            .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
    }
}
