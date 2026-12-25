use super::*;
use crate::platform::Fit;
use magnitude_kernels::dense_output;
use seismic::fixtures::recorded;
use seismic::{BackendName, Element, Layout, NativeGraphMetadata};

#[test]
fn checked_native_declarations_are_inspectable_without_a_device() {
    let implementation = seismic::generated::native_implementation_for_backend::<
        magnitude_kernels::dense_output::Entry,
    >(BackendName::Cpu)
    .unwrap();
    assert!(implementation.is_some());
    let invalid = seismic::generated::checked_native_binding::<dense_output::Entry>(
        BackendName::Cpu,
        &[
            ("DW", Element::f32()),
            ("A", Element::f32()),
            ("BOGUS", Element::f32()),
        ],
    )
    .unwrap();
    assert!(matches!(
        invalid,
        seismic::NativeBindingCheck::Unsupported(_)
    ));

    let dims = [
        ("M", 4),
        ("O", 2),
        ("H", 16),
        ("SN", 1),
        ("IN", 0),
        ("F", 32),
        ("DS", 0),
        ("DB", 0),
    ];
    let weight = seismic::generated::checked_native_tensor_parameter::<dense_output::Entry>(
        BackendName::Cpu,
        &[("DW", Element::f32()), ("A", Element::f32())],
        "down_weight",
        &dims,
    )
    .unwrap();
    assert_eq!(
        weight,
        seismic::NativeTensorParameterCheck::Checked(seismic::NativeTensorMetadata {
            element: Element::f32(),
            extents: vec![16, 32],
            canonical_bytes: 16 * 32 * 4,
        })
    );
    let results = seismic::generated::checked_native_tensor_results::<dense_output::Entry>(
        BackendName::Cpu,
        &[("DW", Element::f32()), ("A", Element::f32())],
        &dims,
    )
    .unwrap();
    assert_eq!(
        results,
        seismic::NativeTensorResultsCheck::Checked(vec![Some(seismic::NativeTensorMetadata {
            element: Element::f32(),
            extents: vec![2, 16],
            canonical_bytes: 2 * 16 * 4,
        })])
    );
    let call = seismic::generated::checked_native_graph_call::<dense_output::Entry>(
        BackendName::Cpu,
        &[("DW", Element::f32()), ("A", Element::f32())],
        &dims,
    )
    .unwrap();
    let seismic::generated::CheckedNativeGraphCall::Checked {
        parameters,
        results: call_results,
        ..
    } = call
    else {
        panic!("checked dense output call is supported on CPU");
    };
    let seismic::NativeTensorParameterCheck::Checked(weight) = weight else {
        unreachable!()
    };
    assert!(parameters.contains(&Some(weight)));
    assert_eq!(
        seismic::NativeTensorResultsCheck::Checked(call_results),
        results
    );
}

#[test]
fn checked_embedding_graph_distinguishes_upload_from_selected_input() {
    let definition = crate::planning::fixtures::fixture_definition();
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let uploaded = crate::programs::native_target_graph::checked_entry_graph_storage(
        BackendName::Cpu,
        &load,
        &definition.decoder,
        2,
        true,
    )
    .unwrap();
    let selected = crate::programs::native_target_graph::checked_entry_graph_storage(
        BackendName::Cpu,
        &load,
        &definition.decoder,
        2,
        false,
    )
    .unwrap();
    assert_eq!(uploaded.workspace, selected.workspace);
    assert_eq!(uploaded.output, selected.output);
    assert_eq!(uploaded.upload, 2 * 2 * 4);
    assert_eq!(selected.upload, 0);
    assert!(uploaded.workspace > 0);
    assert!(uploaded.output > 0);

    let elements = [("EW", Element::f32()), ("A", Element::f32())];
    let dimensions = [
        ("M", 2),
        ("V", definition.decoder.vocabulary),
        ("D", definition.decoder.hidden),
        ("R", 0),
        ("F", 1),
    ];
    let mut invalid = NativeGraphMetadata::new(BackendName::Cpu);
    let wrong_table = invalid.port(Element::f32(), &[1, 1]).unwrap();
    let tokens = invalid
        .input_for::<magnitude_kernels::embedding_rows::Entry>(&elements, "tokens", &dimensions)
        .unwrap();
    let direct = invalid.port(Element::i32(), &[0, 1]).unwrap();
    let mismatch = invalid.enqueue::<magnitude_kernels::embedding_rows::Entry>(
        &elements,
        &dimensions,
        magnitude_kernels::embedding_rows::WorkflowArgs {
            table: wrong_table.tensor().into(),
            tokens: tokens.tensor().into(),
            directory: direct.tensor().into(),
            scale: 1.0.into(),
            normalize: 0.into(),
            epsilon: 0.0.into(),
        },
    );
    assert!(matches!(
        mismatch,
        Err(seismic::NativeGraphMetadataError::Call(
            seismic::CallError::Workflow(seismic::WorkflowError::NativeGraphArgumentMismatch {
                entry: "embedding_rows",
                parameter: 0,
                ..
            })
        ))
    ));
}

#[test]
fn checked_decoder_family_bounds_every_prepared_class_axis() {
    let definition = crate::planning::fixtures::fixture_definition();
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let limits = crate::ResourceLimits {
        max_launch_rows: 2,
        max_prefill_rows: 2,
        max_launch_slots: 2,
        max_selected_rows: 2,
        max_drafting_slots: 2,
        exported_logits_rows: 0,
        max_images_per_request: 1,
        max_image_cells: 0,
        lookahead: false,
        chain_capacity: std::num::NonZeroUsize::MIN,
        conversations: std::num::NonZeroUsize::MIN,
    };
    let state = crate::ResourcePlanner::state_plan(
        &definition,
        &load,
        PlannedMethod::Plain,
        KvCodec::Dense,
        limits,
        crate::ResourceCapacity {
            domain_bytes: 512 * 1024 * 1024,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
    .unwrap();
    let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
    let family = crate::programs::native_target_graph::checked_target_family_storage(
        BackendName::Cpu,
        &load,
        &definition.decoder,
        &state,
        plan.target(),
        limits,
    )
    .unwrap();
    let (block, _) = crate::programs::native_target_graph::checked_block_graph_resources(
        BackendName::Cpu,
        &load,
        &definition.decoder,
        &state,
        plan.target(),
        limits,
        0,
        (2, 4, 2, 0, 0),
    )
    .unwrap();
    assert!(family.storage.workspace >= block.workspace);
    assert!(family.storage.output >= block.output);
    assert!(family.storage.upload >= block.upload);
    assert!(family.storage.workspace > 0);
    assert!(family.storage.output > 0);
    let pools = AssessmentGraphResourceBounds::derive(
        &definition,
        &load,
        &state,
        PlannedMethod::Plain,
        KvCodec::Dense,
        limits,
        BackendName::Cpu,
    )
    .unwrap();
    assert_eq!(pools.target.charge.workspace_bytes, family.storage.workspace);
    assert_eq!(pools.target.charge.output_bytes, family.storage.output);
    assert_eq!(pools.binding_constant_bytes, family.binding_constant_bytes);
    assert!(pools.binding_constant_bytes > 0);
    // The entry's tokens and the launch's controls, which its blocks
    // bind: a block of a plain load writes no input of its own.
    assert_eq!(pools.target.charge.upload_regions.len(), 2);
    assert_eq!(pools.target.charge.upload_regions[0], family.storage.upload);
    assert!(pools.total_bytes >= pools.target.charge.committed_bytes);
}

#[test]
fn checked_head_family_includes_chained_and_shaped_classes() {
    use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
    use magnitude_family_contracts::{
        ActivationFunction, ExitNorm, ExpertSelection, FeedForwardUp, HeadChain, HeadInput,
        Operator, RouteNormalization, RoutedFfn, Router, RouterInput, ScoreFunction,
        SharedExpert, SharedExpertGate, WeightDescriptor,
    };

    // At the width every backend's mix sites admit: the test later puts
    // the hyper-connection fixture's decoder under the same head.
    let hidden = crate::planning::fixtures::mix_site_hidden();
    let mut definition =
        crate::planning::fixtures::with_mtp_head(crate::planning::fixtures::fixture_definition_of(hidden));
    let mut manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let mut offset = manifest.target.files[0].size;
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: true,
            vision: false,
        },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let method = PlannedMethod::Mtp {
        greedy_proposals: 1,
        sampled_proposals: 1,
        widths: crate::DraftWidths::Adaptive,
    };
    let limits = crate::ResourceLimits {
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
    let state = crate::ResourcePlanner::state_plan(
        &definition,
        &load,
        method,
        KvCodec::Dense,
        limits,
        crate::ResourceCapacity {
            domain_bytes: 512 * 1024 * 1024,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
    .unwrap();
    let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
    let head = definition.head.clone().unwrap();
    let head_block = crate::operators::CausalHeadBlock::of(&head, &head.blocks[0]).unwrap();
    let head_state = state.head_state().unwrap();
    let geometry = head_state.head_geometry().unwrap();
    let classes = crate::programs::native_head::head_graph_classes(
        limits,
        geometry,
        method.draft_rows(),
        load.chains_front(),
        plan.head().unwrap().has_bank(),
    )
    .unwrap();
    assert!(classes.iter().any(|class| class.steps() == 1
        && matches!(
            class.launch,
            crate::programs::native_head::HeadLaunchClass::Transaction { shaped: true, .. }
                | crate::programs::native_head::HeadLaunchClass::Front { shaped: true, .. }
        )));
    assert!(
        classes
            .iter()
            .any(|class| class.entry_rows > magnitude_kernels::constants::VERIFY_ROWS)
    );
    let family = crate::programs::native_head::checked_head_family_storage(
        BackendName::Cpu,
        &load,
        &definition.decoder,
        head_block,
        plan.head().unwrap().blocks()[0],
        classes.clone(),
    )
    .unwrap();
    crate::programs::native_head::verify_head_family_certificates(
        BackendName::Cpu,
        &load,
        &definition.decoder,
        head_block,
        plan.head().unwrap().blocks()[0],
        &classes,
    )
    .unwrap();
    assert!(family.storage.workspace > 0);
    assert!(family.storage.output > 0);
    let pools = AssessmentGraphResourceBounds::derive(
        &definition,
        &load,
        &state,
        method,
        KvCodec::Dense,
        limits,
        BackendName::Cpu,
    )
    .unwrap();
    assert_eq!(
        pools.head.unwrap().workspace_bytes,
        family.storage.workspace
    );
    let target = crate::programs::native_target_graph::checked_target_family_storage(
        BackendName::Cpu,
        &load,
        &definition.decoder,
        &state,
        plan.target(),
        limits,
    )
    .unwrap();
    assert_eq!(
        pools.binding_constant_bytes,
        target.binding_constant_bytes + family.binding_constant_bytes
    );

    // Candidate views do not change resource metadata. This fixture
    // explicitly finalizes a selected-row class before forming both recipes.
    let output = manifest
        .target
        .tensors
        .iter_mut()
        .find(|tensor| tensor.name == definition.decoder.exit.output.name)
        .unwrap();
    let packed = (output.encoding, output.nbytes);
    output.encoding = Encoding::Q8_0;
    output.nbytes = output.shape.iter().product::<u64>() / 32 * 34;
    for backend in [BackendName::Metal, BackendName::Cuda] {
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: true,
                vision: false,
            },
            crate::planning::resident_layout(crate::ExecutionPath::Native, backend),
            crate::PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
        )
        .unwrap()
        .with_readout_candidates(&definition)
        .unwrap();
        let candidate_plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        assert!(matches!(
            candidate_plan.head().unwrap().blocks()[0].projection,
            crate::ReadoutHead::Packed { .. }
        ));
        let load = load
            .finalize_readout(&[crate::ReadoutClassChoice {
                scope: magnitude_family_contracts::WeightScope::Target,
                norm_scope: magnitude_family_contracts::WeightScope::HeadBlock(0),
                prepared: true,
                rows: vec![1],
            }])
            .unwrap();
        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let binding = plan.head().unwrap().blocks()[0];
        assert!(matches!(
            binding.projection,
            crate::ReadoutHead::Qualified { .. }
        ));
        // The head's packed readers bind the unplaced target
        // projection, and the assessment lists their kernels over it.
        HostProcessBytes::derive(&definition, &load, &plan, limits, backend).unwrap();
        let classes = crate::programs::native_head::head_graph_classes(
            limits,
            geometry,
            method.draft_rows(),
            load.chains_front(),
            plan.head().unwrap().has_bank(),
        )
        .unwrap();
        let family = crate::programs::native_head::checked_head_family_storage(
            backend,
            &load,
            &definition.decoder,
            head_block,
            binding,
            classes.clone(),
        )
        .unwrap();
        assert!(family.storage.workspace > 0, "{backend:?}");
        crate::programs::native_head::verify_head_family_certificates(
            backend,
            &load,
            &definition.decoder,
            head_block,
            binding,
            &classes,
        )
        .unwrap();
    }
    let output = manifest
        .target
        .tensors
        .iter_mut()
        .find(|tensor| tensor.name == definition.decoder.exit.output.name)
        .unwrap();
    (output.encoding, output.nbytes) = packed;

    let descriptor = |name: &str, shape: &[u64]| {
        WeightDescriptor::stored(format!("routed_head_{name}"), shape)
    };
    let silu = |gate, up| FeedForwardUp::Gated {
        activation: ActivationFunction::Silu,
        limit: None,
        gate,
        up,
    };
    let routed = RoutedFfn {
        experts: 4,
        selected: 2,
        intermediate: 64,
        routed_input: None,
        router: Router {
            weight: descriptor("router", &[4, hidden]),
            input: RouterInput::Operator,
            score: ScoreFunction::Softmax,
            selection: ExpertSelection::TopK {
                bias: None,
                bias_space: magnitude_family_contracts::RouterBiasSpace::Score,
            },
            media_bias: None,
            normalization: RouteNormalization::Sum,
            scale: 1.0,
        },
        expert_up: silu(
            descriptor("expert_gate", &[4, 64, hidden]),
            descriptor("expert_up", &[4, 64, hidden]),
        ),
        expert_down: descriptor("expert_down", &[4, hidden, 64]),
        expert_scale: None,
        expert_output_norm: None,
        input_basis: None,
        latent: None,
        shared: Some(SharedExpert {
            intermediate: 64,
            up: silu(
                descriptor("shared_gate", &[64, hidden]),
                descriptor("shared_up", &[64, hidden]),
            ),
            down: descriptor("shared_down", &[hidden, 64]),
            gate: SharedExpertGate::Sigmoid(descriptor("shared_router", &[hidden])),
            output_norm: None,
            input_basis: None,
        }),
    };
    for weight in [
        &routed.router.weight,
        routed.expert_up.gate().unwrap(),
        routed.expert_up.up(),
        &routed.expert_down,
        routed.shared.as_ref().unwrap().up.gate().unwrap(),
        routed.shared.as_ref().unwrap().up.up(),
        &routed.shared.as_ref().unwrap().down,
        match &routed.shared.as_ref().unwrap().gate {
            SharedExpertGate::Sigmoid(gate) => gate,
            SharedExpertGate::None => unreachable!(),
        },
    ] {
        let nbytes = weight.shape.iter().product::<u64>() * 2;
        manifest.target.tensors.push(TensorDescriptor {
            name: weight.name.clone(),
            shape: weight.shape.clone(),
            encoding: Encoding::F16,
            offset,
            nbytes,
        });
        offset += nbytes;
    }
    manifest.target.files[0].size = offset;
    definition.head.as_mut().unwrap().blocks[0].blocks[0].sublayers[1].op =
        Operator::RoutedFfn(Box::new(routed));
    let head = definition.head.clone().unwrap();
    let head_block = crate::operators::CausalHeadBlock::of(&head, &head.blocks[0]).unwrap();
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: true,
            vision: false,
        },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
    assert!(matches!(
        plan.head().unwrap().blocks()[0].feed_forward,
        crate::FeedForwardProgramSlot::Routed(_)
    ));
    let routed_family = crate::programs::native_head::checked_head_family_storage(
        BackendName::Cpu,
        &load,
        &definition.decoder,
        head_block,
        plan.head().unwrap().blocks()[0],
        crate::programs::native_head::head_graph_classes(
            limits,
            geometry,
            method.draft_rows(),
            load.chains_front(),
            plan.head().unwrap().has_bank(),
        )
        .unwrap(),
    )
    .unwrap();
    assert!(routed_family.storage.workspace > 0);
    let routed_pools = AssessmentGraphResourceBounds::derive(
        &definition,
        &load,
        &state,
        method,
        KvCodec::Dense,
        limits,
        BackendName::Cpu,
    )
    .unwrap();
    assert_eq!(
        routed_pools.head.unwrap().workspace_bytes,
        routed_family.storage.workspace
    );
    // Raw stream conditioning has independent target and head readout
    // features. Certify priming, prefix, chained and shaped classes with
    // the same topology that execution uses.
    definition.decoder = crate::planning::fixtures::hyper_connection_fixture_definition().decoder;
    let mut site = match &definition.decoder.exit.norm {
        ExitNorm::HyperConnectionHead(exit) => match crate::operators::ExitMix::of(exit).unwrap() {
            crate::operators::ExitMix::Own(site) => site.clone(),
            crate::operators::ExitMix::Previous(_)
            | crate::operators::ExitMix::Mean(_)
            | crate::operators::ExitMix::Static(_) => unreachable!(),
        },
        _ => unreachable!(),
    };
    let head = &mut definition.head.as_mut().unwrap().blocks[0];
    head.residual = definition.decoder.residual.clone();
    head.chain = HeadChain::Residual;
    let HeadInput::Combine { hidden_norm, .. } = &mut head.input else {
        unreachable!()
    };
    hidden_norm.weight.shape = vec![4 * hidden];
    for (index, sublayer) in head.blocks[0].sublayers.iter_mut().enumerate() {
        site.norm.weight.name = format!("head_mix_{index}_norm");
        site.down.name = format!("head_mix_{index}_down");
        site.up.name = format!("head_mix_{index}_up");
        site.inject = Some(descriptor(&format!("mix_{index}_inject"), &[4, 4 * hidden]));
        sublayer.input = crate::planning::fixtures::mix_input(site.clone());
        sublayer.output = magnitude_family_contracts::OutputForm::Scatter;
    }
    site.norm.weight.name = "head_exit_norm".into();
    site.down.name = "head_exit_down".into();
    site.up.name = "head_exit_up".into();
    site.inject = None;
    head.output_norm = crate::planning::fixtures::exit_norm(site);
    let Operator::RoutedFfn(routed) = &mut head.blocks[0].sublayers[1].op else {
        unreachable!()
    };
    // CUDA routes whole groups of 32 experts.
    routed.experts = 32;
    routed.router.weight.shape[0] = 32;
    if let FeedForwardUp::Gated { gate, up, .. } = &mut routed.expert_up {
        gate.shape[0] = 32;
        up.shape[0] = 32;
    }
    routed.expert_down.shape[0] = 32;
    definition.validate().unwrap();
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: true,
            vision: false,
        },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    assert_eq!(load.residual_conditioning(), Some(4 * hidden));
    let method = PlannedMethod::Mtp {
        greedy_proposals: 3,
        sampled_proposals: 3,
        widths: crate::DraftWidths::Adaptive,
    };
    let state = crate::ResourcePlanner::state_plan(
        &definition,
        &load,
        method,
        KvCodec::Dense,
        limits,
        crate::ResourceCapacity {
            domain_bytes: 512 * 1024 * 1024,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
    .unwrap();
    let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
    let binding = plan.head().unwrap().blocks()[0];
    assert_eq!(binding.conditioning, Element::f32());
    assert_eq!(binding.streams.unwrap().geometry.streams, 4);
    let head = definition.head.as_ref().unwrap();
    let block = crate::operators::CausalHeadBlock::of(head, &head.blocks[0]).unwrap();
    let head_state = state.head_state().unwrap();
    let geometry = head_state.head_geometry().unwrap();
    let classes = crate::programs::native_head::head_graph_classes(
        limits,
        geometry,
        method.draft_rows(),
        load.chains_front(),
        plan.head().unwrap().has_bank(),
    )
    .unwrap();
    for backend in [BackendName::Cpu, BackendName::Cuda] {
        crate::programs::native_head::verify_head_family_certificates(
            backend,
            &load,
            &definition.decoder,
            block,
            binding,
            &classes,
        )
        .unwrap();
        let pools = AssessmentGraphResourceBounds::derive(
            &definition,
            &load,
            &state,
            method,
            KvCodec::Dense,
            limits,
            backend,
        )
        .unwrap();
        assert!(pools.head.unwrap().workspace_bytes > 0);
        // The target exports its exit residual to the head.
        assert_undrafted_is_the_target_alone(&definition, &manifest, (&load, &state, method), limits, backend);
    }
}

/// A drafted load's undrafted target family
/// (`AssessmentGraphResourceBounds::derive_with_undrafted`) is the target
/// family a load of its target alone prepares, under that load's own state.
fn assert_undrafted_is_the_target_alone(
    definition: &ModelDefinition,
    manifest: &magnitude_artifacts::PackageManifest,
    drafted: (&ModelLoadPlan, &crate::StateResourcePlan, PlannedMethod),
    limits: crate::ResourceLimits,
    backend: BackendName,
) {
    let (load, state, method) = drafted;
    let (bounds, undrafted) =
        AssessmentGraphResourceBounds::derive_with_undrafted(definition, load, state, method, KvCodec::Dense, limits, backend)
            .unwrap();
    // The target alone: neither a separate draft nor an embedded head
    // selected.
    let alone = magnitude_artifacts::PackageManifest { draft: None, ..manifest.clone() };
    let definition = &ModelDefinition { draft: None, ..definition.clone() };
    let selection = ComponentSelection { head: false, vision: false };
    let plain = ModelLoadPlan::derive(&alone, definition, selection, Layout::Rows16, PlannedMethod::Plain, limits).unwrap();
    // Give the plain target state the same target history capacity that the
    // drafted load allocated to its target store (the drafted load splits its
    // 512 MiB domain between target and draft/head history), so the census
    // records matching KV capacity `T` alongside identical graph bounds.
    let target_domain_bytes: u64 = state
        .target_state()
        .domains
        .iter()
        .map(|domain| (domain.rows as u64) * domain.row_bytes)
        .sum();
    let plain_state = crate::ResourcePlanner::state_plan(
        definition,
        &plain,
        PlannedMethod::Plain,
        KvCodec::Dense,
        limits,
        crate::ResourceCapacity {
            domain_bytes: if target_domain_bytes > 0 { target_domain_bytes } else { 512 << 20 },
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
    .unwrap();
    assert_eq!(plain_state.target_state().domains, state.target_state().domains);
    let alone =
        AssessmentGraphResourceBounds::derive(definition, &plain, &plain_state, PlannedMethod::Plain, KvCodec::Dense, limits, backend)
            .unwrap();
    assert_ne!(bounds.target, alone.target, "the fixture's drafter writes from its target's graphs");
    assert_eq!(undrafted.target, alone.target);
    assert_eq!(undrafted.vision.map(|vision| vision.charge), alone.vision);
}

/// A draft head of its own width that reads the target's history and is
/// stored in the draft component (the Gemma 4 assistant's form): the
/// fixture target's layer under head names at width 96, its attention
/// Shared with the target's only attention layer.
fn target_reading_head_fixture() -> (ModelDefinition, magnitude_artifacts::PackageManifest) {
    use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
    use magnitude_artifacts::{ArtifactIdentity, ComponentFile, ComponentManifest};
    use magnitude_family_contracts::{
        ExitNorm, FeedForwardUp, Head, HeadBlock, HeadChain, HeadComponent, HeadHistory,
        HeadInput, HeadNorm, HeadReadout, HistoryRows, InputNorm, Operator, RmsNorm,
        SublayerIndex, VocabularyProjection, WeightDescriptor,
    };
    const WIDTH: u64 = 96;
    let mut definition = crate::planning::fixtures::fixture_definition();
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let (hidden, vocabulary) = (definition.decoder.hidden, definition.decoder.vocabulary);
    let descriptor =
        |name: &str, shape: &[u64]| WeightDescriptor::stored(format!("head_{name}"), shape);
    let rms = |name: &str, width: u64| RmsNorm {
        weight: descriptor(name, &[width]),
        epsilon: 1e-6,
    };
    let mut block = definition.decoder.blocks[0].clone();
    for (index, sublayer) in block.sublayers.iter_mut().enumerate() {
        sublayer.input = InputNorm::Rms(rms(&format!("input_norm_{index}"), WIDTH));
        match &mut sublayer.op {
            Operator::Attention(attention) => {
                let (
                    magnitude_family_contracts::QueryProjection::Full(query),
                    magnitude_family_contracts::OutputProjection::Full(output),
                ) = (&mut attention.query, &mut attention.output)
                else {
                    unreachable!()
                };
                let [rows, _] = query.shape[..] else {
                    unreachable!()
                };
                *query = descriptor("query", &[rows, WIDTH]);
                let [_, columns] = output.shape[..] else {
                    unreachable!()
                };
                *output = descriptor("attention_output", &[WIDTH, columns]);
                if let HeadNorm::Rms(norm) = &mut attention.query_norm {
                    norm.weight = descriptor("query_norm", &norm.weight.shape);
                }
                attention.history[0].rows = HistoryRows::Shared {
                    source: SublayerIndex {
                        block: 0,
                        sublayer: 0,
                    },
                    part: 0,
                };
            }
            Operator::DenseFfn(dense) => {
                let FeedForwardUp::Gated { gate, up, .. } = &mut dense.up else {
                    unreachable!()
                };
                *gate = descriptor("gate", &[dense.intermediate, WIDTH]);
                *up = descriptor("up", &[dense.intermediate, WIDTH]);
                dense.down = descriptor("down", &[WIDTH, dense.intermediate]);
            }
            _ => unreachable!(),
        }
    }
    definition.head = Some(Head {
        blocks: vec![HeadBlock {
            residual: magnitude_family_contracts::ResidualForm::Single,
            input: HeadInput::Projected {
                pre: descriptor("pre_projection", &[WIDTH, 2 * hidden]),
                embedding_scale: definition.decoder.entry.scale,
            },
            blocks: vec![block],
            output_norm: ExitNorm::Rms(rms("output_norm", WIDTH)),
            readout: HeadReadout::full(VocabularyProjection::Own {
                table: descriptor("table", &[vocabulary, WIDTH]),
            }),
            chain: HeadChain::Projected {
                post: descriptor("post_projection", &[hidden, WIDTH]),
            },
        }],
        history: HeadHistory::Target,
        component: HeadComponent::Draft,
    });
    definition.validate().unwrap();
    let mut offset = 0;
    let tensors = crate::operators::head_weights(definition.head.as_ref().unwrap())
        .unwrap()
        .into_iter()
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
    let manifest = magnitude_artifacts::PackageManifest {
        draft: Some(ComponentManifest {
            files: vec![ComponentFile {
                path: "assistant-fixture.gguf".into(),
                size: offset,
            }],
            identity: ArtifactIdentity([9; 32]),
            tensors,
        }),
        ..manifest
    };
    (definition, manifest)
}

/// A head reading target history plans its own program over the draft
/// component's weights, keeps no state store, and its checked graph
/// family is the head charge of header assessment.
#[test]
fn target_reading_head_plans_its_program_weights_and_charge() {
    let (definition, manifest) = target_reading_head_fixture();
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: true,
            vision: false,
        },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    // Every head weight, its own vocabulary table and both projections
    // included, is the draft component's.
    let head_weights = load.head().unwrap();
    assert_eq!(
        head_weights.len(),
        crate::operators::head_weights(definition.head.as_ref().unwrap())
            .unwrap()
            .len()
    );
    assert!(
        head_weights
            .iter()
            .all(|weight| weight.component.kind == crate::ArtifactComponentKind::Draft)
    );
    let method = PlannedMethod::Mtp {
        greedy_proposals: 3,
        sampled_proposals: 3,
        widths: crate::DraftWidths::Adaptive,
    };
    let limits = fixture_limits(false);
    let state = crate::ResourcePlanner::state_plan(
        &definition,
        &load,
        method,
        KvCodec::Dense,
        limits,
        crate::ResourceCapacity {
            domain_bytes: 512 * 1024 * 1024,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
    .unwrap();
    assert!(state.head_state().is_none());
    let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
    assert!(plan.head().is_none() && plan.draft().is_none());
    assert!(plan.drafts_with_head());
    let shared = plan.shared_head().unwrap();
    assert_eq!((shared.width, shared.blocks.len()), (96, 1));
    let geometry = crate::programs::native_shared_head::SharedHeadGeometry::new(
        &definition,
        &state,
        shared,
    )
    .unwrap();
    let classes =
        crate::programs::native_shared_head::shared_head_graph_classes(limits, 3).unwrap();
    assert!(classes.iter().any(|class| class.steps == 3 && class.shaped));
    let family = crate::programs::native_shared_head::checked_shared_head_family_storage(
        BackendName::Cpu,
        &load,
        &geometry,
        classes,
    )
    .unwrap();
    assert!(family.storage.workspace > 0);
    assert!(family.storage.output > 0);
    let pools = AssessmentGraphResourceBounds::derive(
        &definition,
        &load,
        &state,
        method,
        KvCodec::Dense,
        limits,
        BackendName::Cpu,
    )
    .unwrap();
    assert_eq!(
        pools.head.unwrap().workspace_bytes,
        family.storage.workspace
    );
}

/// A separate draft reads the projection as it is stored: its own is
/// stored packed, and the target's keeps its views, which the draft reads
/// once a reader of them selects a class.
#[test]
fn a_separate_draft_reads_the_projection_as_it_is_stored() {
    use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
    use magnitude_artifacts::{ArtifactIdentity, ComponentFile, ComponentManifest};
    use magnitude_family_contracts::{
        BlockAttention, BlockLayout, DraftDefinition, DraftEmbedding, DraftMethod, RmsNorm,
        TapPoint, TokenId, WeightDescriptor,
    };
    for owns_output in [false, true] {
        let mut definition = crate::planning::fixtures::fixture_definition();
        let mut manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let (hidden, vocabulary) = (definition.decoder.hidden, definition.decoder.vocabulary);
        let norm = |name: &str| RmsNorm {
            weight: WeightDescriptor::stored(name, &[hidden]),
            epsilon: 1e-6,
        };
        definition.draft = Some(DraftDefinition {
            method: DraftMethod::DFlash,
            convolutions: None,
            taps: vec![TapPoint::Exit],
            fusion: magnitude_family_contracts::DraftFusion::Linear {
                projection: WeightDescriptor::stored("draft_fusion", &[hidden, hidden]),
                norm: norm("draft_fusion_norm"),
            },
            context_projections: None,
            embedding: DraftEmbedding::Target,
            output: owns_output
                .then(|| WeightDescriptor::stored("draft_output", &[vocabulary, hidden])),
            embedding_scale: 1.0,
            residual: magnitude_family_contracts::ResidualForm::Single,
            blocks: definition.decoder.blocks.clone(),
            block_attention: vec![BlockAttention::Bidirectional],
            output_norm: norm("draft_output_norm"),
            logit_softcap: Some(0.1),
            block_size: 2,
            mask: magnitude_family_contracts::DraftMask::Token(TokenId(0)),
            layout: BlockLayout::MaskSlots,
            input_basis: None,
        });
        definition.validate().unwrap();
        let draft = definition.draft.as_ref().unwrap();
        let mut offset = 0;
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
                path: "draft-fixture.gguf".into(),
                size: offset,
            }],
            identity: ArtifactIdentity([9; 32]),
            tensors,
        });
        let (component, descriptor) = match &draft.output {
            Some(output) => (manifest.draft.as_mut().unwrap(), output),
            None => (&mut manifest.target, &definition.decoder.exit.output),
        };
        let output = component
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == descriptor.name)
            .unwrap();
        output.encoding = Encoding::Q8_0;
        output.nbytes = output.shape.iter().product::<u64>() / 32 * 34;
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: true,
                vision: false,
            },
            Layout::Rows16,
            crate::PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
        )
        .unwrap()
        .with_readout_candidates(&definition)
        .unwrap();
        let candidate_plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        assert!(matches!(
            candidate_plan.draft().unwrap().projection(),
            crate::ReadoutHead::Packed { .. }
        ));
        // Only the target's projection is offered as views: a draft's own
        // is stored packed, and the target's is offered whether or not
        // the draft reads it.
        assert!(
            load.readout_candidates()
                .iter()
                .all(|candidate| candidate.role.scope
                    == magnitude_family_contracts::WeightScope::Target),
            "only the target's projection is offered as views"
        );
        let target_choice = crate::ReadoutClassChoice {
            scope: magnitude_family_contracts::WeightScope::Target,
            norm_scope: magnitude_family_contracts::WeightScope::Target,
            prepared: false,
            rows: vec![1],
        };
        let selected = load.clone().finalize_readout(std::slice::from_ref(&target_choice));
        if owns_output {
            // The target's projection is not Q8_0 here: nothing to select.
            assert!(selected.is_err());
        } else {
            let selected = selected.unwrap();
            let plan = selected.program_plan(&definition, KvCodec::Dense).unwrap();
            assert!(matches!(
                plan.draft().unwrap().projection(),
                crate::ReadoutHead::Qualified { .. }
            ));
        }
        let load = load.finalize_readout(&[]).unwrap();
        let limits = fixture_limits(false);
        let state = crate::ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::DFlash {
                proposals: 1,
                widths: crate::DraftWidths::Adaptive,
            },
            KvCodec::Dense,
            limits,
            crate::ResourceCapacity {
                domain_bytes: 512 << 20,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let draft_plan = plan.draft().unwrap();
        // The draft's block pass projects every proposing row through
        // the packed weight, whichever component owns it, and the
        // target's readout reads the same one form.
        assert!(matches!(
            plan.target().readout().head,
            crate::ReadoutHead::Packed { .. }
        ));
        assert!(matches!(
            draft_plan.projection(),
            crate::ReadoutHead::Packed { .. }
        ));
        assert_eq!(
            draft_plan.projection_scope(),
            if owns_output {
                magnitude_family_contracts::WeightScope::Draft
            } else {
                magnitude_family_contracts::WeightScope::Target
            }
        );
        let geometry = crate::programs::native_draft::DraftGeometry::new(
            &definition,
            state.head_state().unwrap(),
        )
        .unwrap();
        let class = crate::programs::native_draft::DraftGraphClass {
            entry_rows: 1,
            slots: 1,
            proposals: 1,
            shaped: false,
            windowed: true,
            device: false,
        };
        let family = crate::programs::native_draft::checked_draft_family_storage(
            BackendName::Metal,
            &load,
            draft_plan,
            &geometry,
            [class],
        )
        .unwrap();
        assert!(family.storage.workspace > 0 && family.storage.output > 0);
        // The target's exit block taps its output to the draft.
        let method = PlannedMethod::DFlash { proposals: 1, widths: crate::DraftWidths::Adaptive };
        assert_undrafted_is_the_target_alone(&definition, &manifest, (&load, &state, method), limits, BackendName::Metal);
    }
}

/// A head reading target history whose embedding scale differs from
/// the target's entry transform is refused: its graphs gather rows
/// through the target's embedding entry.
#[test]
fn target_reading_head_must_scale_the_embedding_as_its_target() {
    use magnitude_family_contracts::{EmbeddingScale, HeadInput};
    let (mut definition, _) = target_reading_head_fixture();
    let head = definition.head.as_mut().unwrap();
    let HeadInput::Projected {
        embedding_scale, ..
    } = &mut head.blocks[0].input
    else {
        unreachable!()
    };
    assert_eq!(*embedding_scale, EmbeddingScale::Unit);
    *embedding_scale = EmbeddingScale::SqrtHidden;
    assert!(matches!(
        crate::operators::admit(&definition, true),
        Err(crate::PlanError::Unsupported(
            "a draft head scaling the target's embedding differently"
        ))
    ));
    // An unselected head does not bear on the model.
    crate::operators::admit(&definition, false).unwrap();
}

#[test]
fn checked_feature_readout_charges_only_its_export_and_upload() {
    use magnitude_family_contracts::{WeightKind, WeightRole, WeightScope};

    let definition = crate::planning::fixtures::fixture_definition();
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let norm = load
        .weights()
        .find(|weight| {
            weight.role
                == WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::OutputNorm,
                }
        })
        .unwrap();
    let storage = crate::programs::graph::readout::checked_features_graph_storage(
        BackendName::Cpu,
        &definition.decoder,
        Some(norm),
        2,
        1,
    )
    .unwrap();
    assert_eq!(storage.workspace, 0);
    assert_eq!(storage.upload, 4);
    assert!(storage.output > 0);
}

#[test]
fn checked_projected_readout_includes_native_scratch() {
    use magnitude_family_contracts::{WeightKind, WeightRole, WeightScope};

    let definition = crate::planning::fixtures::fixture_definition();
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let weight = |kind| {
        load.weights()
            .find(|weight| {
                weight.role
                    == WeightRole {
                        scope: WeightScope::Target,
                        kind,
                    }
            })
            .unwrap()
    };
    let features = crate::programs::graph::readout::checked_features_graph_storage(
        BackendName::Cpu,
        &definition.decoder,
        Some(weight(WeightKind::OutputNorm)),
        2,
        1,
    )
    .unwrap();
    let projected = crate::programs::graph::readout::checked_projected_graph_storage(
        BackendName::Cpu,
        &definition.decoder,
        Some(weight(WeightKind::OutputNorm)),
        &load,
        2,
        1,
        1,
    )
    .unwrap();
    assert!(projected.workspace > features.workspace);
    assert!(projected.output > features.output);
    assert!(projected.upload > features.upload);
}

#[test]
fn checked_selection_readout_charges_shaping_controls() {
    use magnitude_family_contracts::{WeightKind, WeightRole, WeightScope};

    let definition = crate::planning::fixtures::fixture_definition();
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let weight = |kind| {
        load.weights()
            .find(|weight| {
                weight.role
                    == WeightRole {
                        scope: WeightScope::Target,
                        kind,
                    }
            })
            .unwrap()
    };
    let selection = |shaped| {
        crate::programs::graph::readout::checked_selection_graph_storage(
            BackendName::Cpu,
            &definition.decoder,
            Some(weight(WeightKind::OutputNorm)),
            &load,
            2,
            1,
            1,
            shaped,
        )
        .unwrap()
    };
    let plain = selection(false);
    let shaped = selection(true);
    // Shaping's scratch is placed over the lifetimes of the buffers around it
    // and can fit under the arena's peak, so the workspace need not grow.
    assert!(shaped.workspace >= plain.workspace);
    assert_eq!(shaped.output, plain.output);
    assert!(shaped.upload > plain.upload);
    assert!(shaped.recorded.launches > plain.recorded.launches);
}

#[test]
fn checked_readout_family_bounds_its_selection_classes() {
    let definition = crate::planning::fixtures::fixture_definition();
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let limits = crate::ResourceLimits {
        max_launch_rows: 2,
        max_prefill_rows: 2,
        max_launch_slots: 2,
        max_selected_rows: 2,
        max_drafting_slots: 2,
        exported_logits_rows: 0,
        max_images_per_request: 0,
        max_image_cells: 0,
        lookahead: false,
        chain_capacity: std::num::NonZeroUsize::MIN,
        conversations: std::num::NonZeroUsize::MIN,
    };
    let family = crate::programs::graph::readout::checked_readout_family_storage(
        BackendName::Cpu,
        &load,
        &definition.decoder,
        limits,
    )
    .unwrap();
    assert!(family.workspace > 0);
    assert!(family.output > 0);
    assert!(family.upload > 0);
}

#[test]
fn checked_vision_family_bounds_exact_patch_classes() {
    use crate::{ArtifactComponent, ArtifactComponentKind, VisionProgramPlan, WeightPlan};
    use magnitude_artifacts::ArtifactIdentity;
    use magnitude_family_contracts::{
        ActivationDType, CellReduction, MergerStage, PositionSampling, VisionActivation,
        VisionAttention, VisionOperator, VisionAttentionScale, VisionAttentionSpan, VisionBlock,
        VisionRotary,
        VisionDescription, VisionFeedForward, VisionLinear, VisionMerger, VisionNorm,
        VisionPositions, VisionPreprocessing, VisionResampling, VisionResize, VisionStem,
        VisionUp, WeightDescriptor,
    };

    let f32 = Element::f32();
    let stored = |name: &str, shape: &[u64]| WeightDescriptor::stored(name, shape);
    let linear = |name: &str, outputs: u64, inputs: u64| VisionLinear {
        weight: stored(&format!("{name}.weight"), &[outputs, inputs]),
        bias: Some(stored(&format!("{name}.bias"), &[outputs])),
        clamp: None,
    };
    let layer_norm = |name: &str, width: u64| VisionNorm::Layer {
        weight: stored(&format!("{name}.weight"), &[width]),
        bias: stored(&format!("{name}.bias"), &[width]),
        epsilon: 1e-6,
    };
    // A Qwen3-VL-shaped tower at width 128: one block of one 128-wide
    // head, 2 x 2 cells.
    let description = VisionDescription {
        activation_dtype: ActivationDType::BF16,
        hidden: 128,
        output_hidden: 128,
        preprocessing: VisionPreprocessing {
            resize: VisionResize::PixelBounds {
                min_pixels: 16,
                max_pixels: 64,
            },
            resampling: VisionResampling::Bicubic,
            mean: [0.5; 3],
            std: [0.5; 3],
            channels: 3,
            patch: 2,
            merge: 2,
        },
        stem: VisionStem::Patch {
            frames: vec![
                stored("patch.0", &[128, 3, 2, 2]),
                stored("patch.1", &[128, 3, 2, 2]),
            ],
            bias: Some(stored("patch.bias", &[128])),
            positions: Some(VisionPositions {
                table: stored("position", &[16, 128]),
                sampling: PositionSampling::AlignedCorners { side: 4 },
            }),
            norm: None,
            registers: None,
            register_positions: None,
        },
        window: None,
        blocks: vec![VisionBlock {
            operator_norm: layer_norm("ln1", 128),
            operator: VisionOperator::Attention(VisionAttention {
                heads: 1,
                kv_heads: 1,
                width: 128,
                query: linear("q", 128, 128),
                key: linear("k", 128, 128),
                value: linear("v", 128, 128),
                query_norm: None,
                key_norm: None,
                value_norm: None,
                rotary: Some(VisionRotary::standard(10000.0)),
                scale: VisionAttentionScale::InverseSqrtWidth,
                span: VisionAttentionSpan::Full,
                output: linear("o", 128, 128),
            }),
            operator_post_norm: None,
            ls1: None,
            feedforward_norm: layer_norm("ln2", 128),
            feedforward: VisionFeedForward {
                up: VisionUp::Plain(linear("up", 128, 128)),
                activation: VisionActivation::GeluTanh,
                down: linear("down", 128, 128),
            },
            feedforward_post_norm: None,
            ls2: None,
        }],
        merger: VisionMerger {
            norm: Some(layer_norm("post", 128)),
            reduction: CellReduction::Concatenate,
            padding: Default::default(),
            standardize: None,
            projection_norm: None,
            stages: vec![
                MergerStage {
                    norm: None,
                    linear: linear("mm.0", 512, 512),
                    activation: Some(VisionActivation::GeluErf),
                },
                MergerStage {
                    norm: None,
                    linear: linear("mm.2", 128, 512),
                    activation: None,
                },
            ],
            feed_forward: None,
            output_norm: None,
            framing: None,
        },
    };
    // A C-RADIO-shaped tower: three register rows ahead of the patches
    // (no patch bias), no rotary, and the projection's RMS norm over
    // each concatenated cell before a squared-ReLU stage.
    let mut radio = description.clone();
    radio.stem = VisionStem::Patch {
        frames: vec![stored("patch.0", &[128, 3, 2, 2])],
        bias: None,
        positions: Some(VisionPositions {
            table: stored("position", &[16, 128]),
            sampling: PositionSampling::CroppedSquare { side: 4 },
        }),
        norm: None,
        registers: Some(stored("registers", &[3, 128])),
        register_positions: None,
    };
    let VisionOperator::Attention(attention) = &mut radio.blocks[0].operator else {
        unreachable!("the fixture block attends")
    };
    attention.rotary = None;
    radio.merger = VisionMerger {
        norm: None,
        reduction: CellReduction::Concatenate,
        padding: Default::default(),
        standardize: None,
        projection_norm: Some(VisionNorm::Rms {
            weight: Some(stored("mm.norm.weight", &[512])),
            epsilon: 1e-5,
        }),
        stages: vec![
            MergerStage {
                norm: None,
                linear: VisionLinear {
                    bias: None,
                    ..linear("mm.1", 256, 512)
                },
                activation: Some(VisionActivation::ReluSquared),
            },
            MergerStage {
                norm: None,
                linear: VisionLinear {
                    bias: None,
                    ..linear("mm.3", 128, 256)
                },
                activation: None,
            },
        ],
        feed_forward: None,
        output_norm: None,
        framing: None,
    };
    radio.validate().unwrap();
    for description in [description, radio] {
        let component = ArtifactComponent {
            kind: ArtifactComponentKind::Projector,
            identity: ArtifactIdentity([9; 32]),
        };
        let weights = description
            .weights()
            .into_iter()
            .map(|(role, descriptor)| {
                let bytes = descriptor.shape.iter().product::<u64>() * 4;
                WeightPlan {
                    role,
                    component,
                    source: f32,
                    upload: f32,
                    resident: f32,
                    shape: descriptor.shape.clone(),
                    descriptor: descriptor.clone(),
                    source_bytes: bytes,
                    resident_bytes: bytes,
                    scale: None,
                    bound: 0,
                    holding: crate::Holding::Whole,
                    slice: crate::mesh::AxisSlice::Full,
                }
            })
            .collect();
        let load = ModelLoadPlan::from_vision(weights);
        let program =
            crate::operators::vision::vision_program(&description, &|_| Ok(f32)).unwrap();
        assert_eq!(program.registers, description.stem.registers());
        let plan = VisionProgramPlan::new(&program);
        let resources = |classes: &[u64]| {
            crate::programs::native_vision::checked_vision_family_resources(
                BackendName::Cpu,
                &load,
                &description,
                &plan,
                classes.iter().copied(),
            )
            .unwrap()
            .storage
        };
        let single = resources(&[4]);
        let double = resources(&[8]);
        let family = resources(&[4, 8]);
        crate::programs::native_vision::verify_vision_family_certificates(
            BackendName::Cpu,
            &load,
            &description,
            &plan,
            &[4, 8],
        )
        .unwrap();
        assert_eq!(family.workspace, single.workspace.max(double.workspace));
        assert_eq!(family.output, single.output.max(double.output));
        assert_eq!(family.upload, single.upload.max(double.upload));
        assert!(family.workspace > 0 && family.output > 0 && family.upload > 0);
    }
}

/// A load whose readout selected planes stores its packed output
/// projection unplaced, and its packed readers still bind it: the
/// assessment's kernel listing over the finalized plan resolves it.
#[test]
fn kernels_of_a_finalized_target_readout_resolve_the_unplaced_projection() {
    let definition = crate::planning::fixtures::fixture_definition();
    let mut manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let output = manifest
        .target
        .tensors
        .iter_mut()
        .find(|tensor| tensor.name == definition.decoder.exit.output.name)
        .unwrap();
    output.encoding = magnitude_artifacts::gguf::Encoding::Q8_0;
    output.nbytes = output.shape.iter().product::<u64>() / 32 * 34;
    let backend = BackendName::Metal;
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection {
            head: false,
            vision: false,
        },
        crate::planning::resident_layout(crate::ExecutionPath::Native, backend),
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap()
    .with_readout_candidates(&definition)
    .unwrap()
    .finalize_readout(&[crate::ReadoutClassChoice {
        scope: magnitude_family_contracts::WeightScope::Target,
        norm_scope: magnitude_family_contracts::WeightScope::Target,
        prepared: false,
        rows: vec![1],
    }])
    .unwrap();
    assert!(
        !load.weights().any(|placed| placed.role
            == magnitude_family_contracts::WeightRole {
                scope: magnitude_family_contracts::WeightScope::Target,
                kind: magnitude_family_contracts::WeightKind::Output,
            }),
        "the selected scope's packed projection is not placed"
    );
    let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
    HostProcessBytes::derive(&definition, &load, &plan, fixture_limits(false), backend)
        .unwrap();
}

fn fixture_limits(lookahead: bool) -> crate::ResourceLimits {
    crate::ResourceLimits {
        max_launch_rows: 2,
        max_prefill_rows: 2,
        max_launch_slots: 2,
        max_selected_rows: 2,
        max_drafting_slots: 2,
        exported_logits_rows: 0,
        max_images_per_request: 1,
        max_image_cells: 0,
        lookahead,
        chain_capacity: std::num::NonZeroUsize::MIN,
        conversations: std::num::NonZeroUsize::MIN,
    }
}

#[test]
fn header_terms_include_exact_selected_weights_history_and_bounds() {
    let mut definition = crate::planning::fixtures::fixture_definition();
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let selection = ComponentSelection {
        head: false,
        vision: false,
    };
    let load =
        ModelLoadPlan::derive(&manifest, &definition, selection, Layout::Rows16, crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS).unwrap();
    let limits = fixture_limits(false);
    let terms = AssessmentMemoryTerms::derive(
        &definition,
        &load,
        selection,
        KvCodec::Dense,
        PlannedMethod::Plain,
        limits,
    )
    .unwrap();

    assert_eq!(
        terms.target_weights,
        crate::planning::weight_bytes_by_component(&load).unwrap()[0]
    );
    assert_eq!(terms.head_weights, 0);
    assert_eq!(terms.vision_weights, 0);
    assert_eq!(terms.history_per_token, 2 * 64 * 2);
    assert_eq!(terms.recurrent_per_bank, 0);
    // Accepted bank, one in-flight successor, the prompt-boundary,
    // terminal and turn-start checkpoints, pristine seed.
    assert_eq!(terms.recurrent_banks, 6);
    assert_eq!(terms.fit_depth, 128);
    assert_eq!(terms.history_at_fit_depth().unwrap(), 128 * 2 * 64 * 2);
    let pipelined = AssessmentMemoryTerms::derive(
        &definition,
        &load,
        selection,
        KvCodec::Dense,
        PlannedMethod::Plain,
        fixture_limits(true),
    )
    .unwrap();
    assert_eq!(pipelined.recurrent_banks, 7);
    assert!(
        AssessmentMemoryTerms::derive(
            &definition,
            &load,
            selection,
            KvCodec::Dense,
            PlannedMethod::Mtp {
                greedy_proposals: 1,
                sampled_proposals: 1,
                widths: crate::DraftWidths::Adaptive,
            },
            limits,
        )
        .is_err()
    );

    let header = AssessmentHeaderBounds::derive(&load).unwrap();
    assert_eq!(
        header.qualification_peak_bytes,
        AttestedPrograms::qualification_peak_bytes(&load).unwrap()
    );
    assert_eq!(
        header.target_upload_peak_bytes,
        load.target_upload_peak_bytes()
    );
    assert_eq!(
        header.head_upload_peak_bytes,
        load.head_upload_peak_bytes()
    );
    assert_eq!(
        header.component_upload_bytes,
        load.vision_upload_peak_bytes()
    );
    let state = crate::ResourcePlanner::state_plan(
        &definition,
        &load,
        PlannedMethod::Plain,
        KvCodec::Dense,
        limits,
        crate::ResourceCapacity {
            domain_bytes: 512 * 1024 * 1024,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
    .unwrap();
    let graph = AssessmentGraphResourceBounds::derive(
        &definition,
        &load,
        &state,
        PlannedMethod::Plain,
        KvCodec::Dense,
        limits,
        BackendName::Cpu,
    )
    .unwrap();
    let host_process = HostProcessBytes::derive(
        &definition,
        &load,
        &load.program_plan(&definition, KvCodec::Dense).unwrap(),
        limits,
        BackendName::Cpu,
    )
    .unwrap();
    let device_process =
        DeviceProcessBytes::derive(BackendName::Cpu, host_process.kernels, load.device_allocations().unwrap(), None).unwrap();
    // The CPU records no graphs: its startup graphs hold nothing.
    let bounds = header
        .with_graph_resource_bound(&graph, seismic::GraphCost::None, host_process, device_process)
        .unwrap();
    assert_eq!(bounds.host_process, host_process);
    assert_eq!(bounds.device_process, device_process);
    assert!(graph.recorded_graphs.launches > 0);
    assert_eq!(bounds.recorded_graph_bytes, 0);
    assert_eq!(
        bounds.prepared_resource_bytes().unwrap(),
        AttestedPrograms::DEVICE_BYTES + graph.total_bytes + device_process.bytes().unwrap()
    );
    assert_eq!(
        bounds.qualification_peak_bytes,
        header.qualification_peak_bytes
    );
    assert_eq!(
        bounds.target_upload_peak_bytes,
        header.target_upload_peak_bytes
    );
    let state_bytes = state.capacity().workload_state_bytes;
    let history = state.target_state().sole_history().unwrap();
    let history_layout = history.slab_layout().unwrap();
    let history_slabs = terms.fit_depth.div_ceil(u64::from(history.slab_rows));
    assert_eq!(
        state_bytes,
        history_layout.address_table_bytes
            + history_slabs * state.target_state().granule
            + state.target_state().block.absent
    );
    assert!(state_bytes > terms.history_at_fit_depth().unwrap());
    let startup_state = state.startup_state_bytes().unwrap();
    let charge = terms
        .charge(bounds, state_bytes, startup_state, crate::PassLaunches::FLOOR)
        .unwrap();
    let phase_b = terms.exact_resident_bytes(0).unwrap()
        + bounds.prepared_resource_bytes().unwrap()
        + (state_bytes + bounds.component_upload_bytes)
            .max(startup_state + bounds.target_upload_peak_bytes);
    assert_eq!(
        charge.allocation_bytes,
        bounds.qualification_phase_bytes().unwrap().max(phase_b)
    );
    assert_eq!(charge.staging_bytes, header.target_staging_peak_bytes);
    assert!(header.target_upload_peak_bytes <= header.target_staging_peak_bytes);

    // The fit depth is the served context limit, uncapped.
    definition.decoder.context_limit = 262_144;
    let long = AssessmentMemoryTerms::derive(
        &definition,
        &load,
        selection,
        KvCodec::Dense,
        PlannedMethod::Plain,
        limits,
    )
    .unwrap();
    assert_eq!(long.fit_depth, definition.decoder.context_limit);
    assert_eq!(
        long.history_at_fit_depth().unwrap(),
        definition.decoder.context_limit * terms.history_per_token
    );
}

const NO_HOST_PROCESS: HostProcessBytes = HostProcessBytes {
    runtime: 0,
    vocabulary: 0,
    programs: 0,
    vision: 0,
    kernels: 0,
};

const NO_DEVICE_PROCESS: DeviceProcessBytes = DeviceProcessBytes {
    context: 0,
    programs: 0,
    slack: 0,
};

fn fixture_charge(allocation_bytes: u64, staging_bytes: u64) -> AssessmentMemoryCharge {
    AssessmentMemoryCharge {
        exact_resident_bytes: allocation_bytes,
        state_bytes: 0,
        startup_state_bytes: 0,
        bounds: AssessmentMemoryBounds {
            graph_bytes: 0,
            graph_upload_bytes: 0,
            recorded_graph_bytes: 0,
            recorded_graph_upload_bytes: 0,
            qualification_peak_bytes: 0,
            target_upload_peak_bytes: staging_bytes,
            target_staging_peak_bytes: staging_bytes,
            head_upload_peak_bytes: 0,
            component_upload_bytes: 0,
            vision_runtime_graph: VisionGraphRuntimeBounds::default(),
            sealed_graph_host_bytes: SealedGraphHostBytes {
                at_most: 0,
                at_least: 0,
            },
            bound_graph_host_bytes: 0,
            drafter_graph_host_bytes: 0,
            host_process: NO_HOST_PROCESS,
            device_process: NO_DEVICE_PROCESS,
        },
        serving_bytes: allocation_bytes,
        phase_b_allocation_bytes: allocation_bytes,
        allocation_bytes,
        staging_bytes,
        host_table_bytes: 0,
        weight_demand: ClaimDemand::default(),
        components: None,
        deferred_bank_bytes: 0,
        binding_constant_allocations: Vec::new(),
        idle_class_demand: ClaimDemand::default(),
        held_pass: crate::PassLaunches::FLOOR,
        largest_single_allocation_bytes: 0,
    }
}

#[test]
fn workload_charge_composes_exact_terms_and_upper_bounds() {
    let terms = AssessmentMemoryTerms {
        target_weights: 100,
        head_weights: 20,
        vision_weights: 5,
        history_per_token: 2,
        recurrent_per_bank: 10,
        recurrent_banks: 3,
        fit_depth: 10,
        conversations: 1,
        host_table_bytes: 30,
        weight_demand: ClaimDemand::default(),
        components: ComponentDemands::default(),
        deferred_bank_bytes: 0,
    };
    assert_eq!(terms.exact_resident_bytes(50).unwrap(), 100 + 20 + 5 + 50);
    let bounds = AssessmentMemoryBounds {
        // 40 prepared resource bytes, the programs' owner among them.
        graph_bytes: 40 - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        // Disjoint Phase A qualification peak (does not stack on Phase B).
        qualification_peak_bytes: 80,
        // Target-only upload peak during Phase B1a.
        target_upload_peak_bytes: 60,
        target_staging_peak_bytes: 60,
        head_upload_peak_bytes: 0,
        component_upload_bytes: 0,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes {
            at_most: 0,
            at_least: 0,
        },
        bound_graph_host_bytes: 0,
        drafter_graph_host_bytes: 0,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };
    // Disjoint phases:
    // - Phase A (qual)        = 80 + 4 = 84
    // - Phase B1a (target)    = 100 + 40 + 10 + 60 = 210 (no head, no vision)
    // - Phase B1b (head)      = 100 + 20 + 40 + 10 + 0 = 170 (no vision)
    // - Phase B2-Decode       = 100 + 20 + 40 + 90 = 250 (no vision)
    // - Phase B2-Vision       = 100 + 5 + 40 + 90 + 0 = 235 (no head)
    let charge = terms.charge(bounds, 90, 10, crate::PassLaunches::FLOOR).unwrap();
    assert_eq!(charge.exact_resident_bytes, 100 + 20 + 90);
    assert_eq!(charge.allocation_bytes, 120 + 40 + 90);
    assert_eq!(charge.serving_bytes, 120 + 40 + 90);
    assert_eq!(charge.staging_bytes, 60);
    // When target upload dominates (state_slab = 40):
    // - Phase B1a (target) = 100 + 40 + 10 + 60 = 210
    // - Phase B2-Decode    = 100 + 20 + 40 + 40 = 200
    let loading = terms.charge(bounds, 40, 10, crate::PassLaunches::FLOOR).unwrap();
    assert_eq!(loading.allocation_bytes, 100 + 40 + (10 + 60));
    assert_eq!(loading.serving_bytes, 120 + 40 + 40);
    assert!(terms.charge(bounds, u64::MAX, 10, crate::PassLaunches::FLOOR).is_err());
    assert!(terms.charge(bounds, 50, u64::MAX, crate::PassLaunches::FLOOR).is_err());
    // Lazy vision upload (`component_upload_bytes = 80`) runs in Phase B2-Vision
    // with `head` parked/unloaded: 100 + 5 + 40 + 90 + 80 = 315 (no head = 20).
    let component = AssessmentMemoryBounds {
        component_upload_bytes: 80,
        ..bounds
    };
    let loaded = terms.charge(component, 90, 10, crate::PassLaunches::FLOOR).unwrap();
    assert_eq!(loaded.allocation_bytes, 105 + 40 + 90 + 80);
    assert_eq!(loaded.serving_bytes, 120 + 40 + 90);
    assert_eq!(loaded.staging_bytes, 80);
    // When Phase A (qualification) exceeds Phase B, qualification alone sets
    // allocation_bytes (still never stacked on weights + prepared).
    let huge_qual = AssessmentMemoryBounds {
        qualification_peak_bytes: 500,
        ..bounds
    };
    let qual_bound = terms.charge(huge_qual, 90, 10, crate::PassLaunches::FLOOR).unwrap();
    assert_eq!(
        qual_bound.allocation_bytes,
        AttestedPrograms::DEVICE_BYTES + 500
    );
    assert_eq!(qual_bound.phase_b_allocation_bytes, 120 + 40 + 90);
    assert!(
        AssessmentMemoryTerms {
            history_per_token: u64::MAX,
            ..terms
        }
        .history_at_fit_depth()
        .is_err()
    );
}

#[test]
fn qualification_phase_is_disjoint_from_weights_and_prepared_on_unified_and_split() {
    let weight_demand = ClaimDemand {
        device: 10 * GIB,
        host: 6 * GIB,
        ..ClaimDemand::default()
    };
    let bounds = AssessmentMemoryBounds {
        graph_bytes: 2 * GIB - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        // 4 GiB qualification peak: smaller than Phase B (18 GiB total, 12 GiB
        // device), so it must add ZERO bytes on top of weights + prepared.
        qualification_peak_bytes: 4 * GIB,
        target_upload_peak_bytes: 256 << 20,
        target_staging_peak_bytes: 256 << 20,
        head_upload_peak_bytes: 0,
        component_upload_bytes: 0,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes {
            at_most: 0,
            at_least: 0,
        },
        bound_graph_host_bytes: 0,
        drafter_graph_host_bytes: 0,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };
    let state_slab = 1 * GIB;
    let startup_state = 64 << 20;
    let charge = AssessmentMemoryCharge::compose(
        weight_demand.checked_bytes().unwrap(),
        weight_demand,
        bounds,
        state_slab,
        startup_state,
        0,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    // Phase B = 16 GiB weights + 2 GiB prepared + 1 GiB state = 19 GiB.
    // Qualification (4 GiB + 4B) is NOT added on top of Phase B!
    assert_eq!(charge.allocation_bytes, 19 * GIB);
    assert_eq!(charge.phase_b_allocation_bytes, 19 * GIB);

    // Split topology (RTX 3090 CUDA): device has 10 GiB device weights + 2 GiB
    // prepared + 1 GiB state = 13 GiB; host has 6 GiB host weights + 256 MiB staging.
    let split_topology = recorded::rtx3090();
    let split_executor = executor(&split_topology, BackendName::Cuda);
    assert_eq!(
        charge.store_demands(&split_topology, split_executor).unwrap(),
        StoreDemands::Split {
            device: 13 * GIB,
            host: 6 * GIB + (256 << 20),
        }
    );

    // Split topology where Phase A (15 GiB device) > Phase B device (13 GiB),
    // even though Phase A (15 GiB) < Phase B total (19 GiB): host_weights MUST
    // NOT be subtracted from qualification_phase_bytes!
    let large_qual = AssessmentMemoryCharge::compose(
        weight_demand.checked_bytes().unwrap(),
        weight_demand,
        AssessmentMemoryBounds {
            qualification_peak_bytes: 15 * GIB,
            ..bounds
        },
        state_slab,
        startup_state,
        0,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    assert_eq!(large_qual.allocation_bytes, 19 * GIB);
    assert_eq!(
        large_qual.store_demands(&split_topology, split_executor).unwrap(),
        StoreDemands::Split {
            device: 15 * GIB + AttestedPrograms::DEVICE_BYTES,
            host: 6 * GIB + (256 << 20),
        }
    );
}

#[test]
fn target_startup_upload_excludes_lazy_head_upload_peak() {
    let (definition, mut manifest) = target_reading_head_fixture();
    // Store the draft head weights in F32 so the largest head tensor (98_304 B)
    // exceeds the largest target tensor (65_536 B), mirroring GLM-5.3 MTP.
    if let Some(draft) = manifest.draft.as_mut() {
        let mut offset = 0;
        for tensor in &mut draft.tensors {
            tensor.encoding = magnitude_artifacts::gguf::Encoding::F32;
            tensor.nbytes = tensor.shape.iter().product::<u64>() * 4;
            tensor.offset = offset;
            offset += tensor.nbytes;
        }
        draft.files[0].size = offset;
    }
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection { head: true, vision: false },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let target_peak = load.target_upload_peak_bytes();
    let head_peak = load.head_upload_peak_bytes();
    assert!(
        head_peak > target_peak,
        "test setup requires head_upload_peak_bytes ({head_peak}) > target_upload_peak_bytes ({target_peak})"
    );
    let header = AssessmentHeaderBounds::derive(&load).unwrap();
    assert_eq!(header.target_upload_peak_bytes, target_peak);
    assert_eq!(header.head_upload_peak_bytes, head_peak);
    assert_eq!(header.component_upload_bytes, 0);
    assert!(header.target_upload_peak_bytes < header.head_upload_peak_bytes);
}

#[test]
fn transient_target_upload_does_not_steal_streamed_bank_slots_past_floor() {
    let weight_demand = ClaimDemand {
        device: 20 * GIB, // 14 GiB non-banked+floor + 6 GiB bank slots past floor
        ..ClaimDemand::default()
    };
    let deferred_bank_bytes = 6 * GIB;
    let bounds = AssessmentMemoryBounds {
        graph_bytes: 1 * GIB - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 2 * GIB,
        // 1 GiB target upload > 400 MiB serving state, so without Fix #3
        // loading_phase would steal 624 MiB from bank slots past floor.
        target_upload_peak_bytes: 1 * GIB,
        target_staging_peak_bytes: 1 * GIB,
        head_upload_peak_bytes: 0,
        component_upload_bytes: 0,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes {
            at_most: 0,
            at_least: 0,
        },
        bound_graph_host_bytes: 0,
        drafter_graph_host_bytes: 0,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };
    let state_slab = 400 << 20;
    let startup_state = 50 << 20;
    let charge = AssessmentMemoryCharge::compose(
        weight_demand.checked_bytes().unwrap(),
        weight_demand,
        bounds,
        state_slab,
        startup_state,
        0,
        deferred_bank_bytes,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    // Phase B1 = (20 - 6) GiB + 1 GiB prepared + 50 MiB startup + 1 GiB upload = 16 GiB + 50 MiB.
    // Phase B2 = 20 GiB + 1 GiB prepared + 400 MiB state = 21 GiB + 400 MiB.
    // Target upload does NOT stack on top of the 6 GiB of bank slots past floor!
    assert_eq!(charge.allocation_bytes, 21 * GIB + (400 << 20));
    assert_eq!(charge.deferred_bank_bytes, deferred_bank_bytes);

    // At floor (deferred = 0, device = 14 GiB), Phase B1 = 16 GiB + 50 MiB >
    // Phase B2 = 15 GiB + 400 MiB; bank_growth_slack exposes the exact
    // 674 MiB difference so settle_bank can grow slots past floor into it.
    let floor_demand = ClaimDemand {
        device: 14 * GIB,
        ..ClaimDemand::default()
    };
    let floor_charge = AssessmentMemoryCharge::compose(
        floor_demand.checked_bytes().unwrap(),
        floor_demand,
        bounds,
        state_slab,
        startup_state,
        0,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    let split_topology = recorded::rtx3090();
    let split_executor = executor(&split_topology, BackendName::Cuda);
    assert_eq!(
        floor_charge
            .bank_growth_slack(&split_topology, split_executor)
            .unwrap(),
        (1 * GIB + startup_state) - state_slab
    );
}

const GIB: u64 = 1 << 30;

/// Status of an unopened machine, sampled for every executor of
/// `topology`: assessment plans on stable fit, which no headroom changes.
fn unopened(topology: &DeviceTopology) -> Status {
    Status {
        sample: seismic::Sample {
            taken: std::time::SystemTime::now(),
            host: crate::memory::ledger::tests::host_sample(u64::MAX, 16 * GIB),
            volumes: Vec::new(),
            executors: topology
                .executors()
                .iter()
                .map(|executor| executor.id())
                .collect(),
            grants: Vec::new(),
            memory_limits: seismic::MemoryLimits::default(),
        },
        runtime: Default::default(),
    }
}

fn executor(topology: &DeviceTopology, backend: BackendName) -> &Executor {
    topology
        .executors()
        .iter()
        .find(|executor| executor.backend() == backend)
        .unwrap()
}

/// The machine's one device memory store.
fn device_memory(topology: &DeviceTopology) -> StoreId {
    topology
        .stores()
        .iter()
        .find(|store| matches!(store.kind(), seismic::StoreKind::DeviceMemory(_)))
        .unwrap()
        .id()
}

/// The fit of `store` in `fit`.
fn domain(fit: &AssessmentFit, store: StoreId) -> DomainFit {
    *fit.domains
        .iter()
        .find(|domain| domain.domain == store)
        .unwrap()
}

/// Each store a load charges is fitted on its own against its capacity
/// and the store with the largest deficit
/// limits the load. On the M4 Pro's CPU the load, its host tables and
/// its sealed graph plans are one domain, host RAM; the RTX 3090's CUDA
/// charges its allocation to the 3090's memory and its staged upload,
/// host tables and sealed graph plans to host RAM.
#[test]
fn fit_is_decided_per_domain_against_capacity() {
    let m4_pro = recorded::m4_pro();
    let status = unopened(&m4_pro);
    let cpu = executor(&m4_pro, BackendName::Cpu);
    let host_ram = m4_pro.host_ram().id();
    let host = Fit::new(&m4_pro, &status)
        .store(host_ram)
        .unwrap();
    let mut unified = AssessmentMemoryCharge {
        host_table_bytes: 30,
        ..fixture_charge(host.capacity_bytes - 50, 0)
    };
    unified.bounds.sealed_graph_host_bytes = SealedGraphHostBytes {
        at_most: 20,
        at_least: 15,
    };
    let fits = unified
        .assess_fit(&m4_pro, cpu, &status)
        .unwrap();
    assert_eq!(fits.verdict, AssessmentFitVerdict::Fits);
    assert_eq!(
        fits.domains,
        [DomainFit {
            role: DomainRole::Allocation,
            domain: host_ram,
            capacity_bytes: host.capacity_bytes,
            required_bytes: host.capacity_bytes,
            remaining_bytes: 0,
        }]
    );
    let short = AssessmentMemoryCharge {
        host_table_bytes: 31,
        ..unified
    }
    .assess_fit(&m4_pro, cpu, &status)
    .unwrap();
    assert_eq!(
        short.verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: host_ram,
            deficit_bytes: NonZeroU64::MIN,
        }
    );
    assert_eq!(short.domains[0].remaining_bytes, -1);

    let rtx3090 = recorded::rtx3090();
    let status = unopened(&rtx3090);
    let cuda = executor(&rtx3090, BackendName::Cuda);
    let (gpu, host_ram) = (device_memory(&rtx3090), rtx3090.host_ram().id());
    let fit = Fit::new(&rtx3090, &status);
    let (own, host) = (fit.store(gpu).unwrap(), fit.store(host_ram).unwrap());
    // CUDA's room is the placement's grant within the store's fit, below
    // the store's own capacity.
    let room = fit.placement(cuda, seismic::Contract::DeviceOnly).unwrap().stable_bytes;
    assert!(room < own.capacity_bytes);
    let dedicated = |allocation, staging| {
        AssessmentMemoryCharge {
            host_table_bytes: 30,
            ..fixture_charge(allocation, staging)
        }
        .assess_fit(&rtx3090, cuda, &status)
        .unwrap()
    };
    let both = dedicated(room, host.capacity_bytes - 30);
    assert_eq!(both.verdict, AssessmentFitVerdict::Fits);
    assert_eq!(
        domain(&both, gpu),
        DomainFit {
            role: DomainRole::Allocation,
            domain: gpu,
            capacity_bytes: room,
            required_bytes: room,
            remaining_bytes: 0,
        }
    );
    assert_eq!(domain(&both, host_ram).role, DomainRole::Staging);
    assert_eq!(domain(&both, host_ram).required_bytes, host.capacity_bytes);
    assert_eq!(domain(&both, host_ram).remaining_bytes, 0);
    // Staging 50 bytes beyond host RAM's fit: host RAM limits the load.
    let staging = dedicated(room, host.capacity_bytes - 30 + 50);
    assert_eq!(
        staging.verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: host_ram,
            deficit_bytes: NonZeroU64::new(50).unwrap(),
        }
    );
    assert_eq!(domain(&staging, gpu).remaining_bytes, 0);
    assert_eq!(domain(&staging, host_ram).remaining_bytes, -50);
    // The largest deficit limits the load.
    let worst = dedicated(room + 100, host.capacity_bytes - 30 + 50);
    assert_eq!(
        worst.verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: gpu,
            deficit_bytes: NonZeroU64::new(100).unwrap(),
        }
    );
}

/// The graphs' static bindings, the drafter's graphs and the worker's
/// own host bytes are system RAM, held with the host tables and the
/// sealed plans: on the RTX 3090's CUDA they are host RAM's, beside the
/// staged upload, and the device's own memory holds none of them.
#[test]
fn worker_host_bytes_are_charged_to_host_ram() {
    let mut worker = AssessmentMemoryCharge {
        host_table_bytes: 50,
        ..fixture_charge(800, 300)
    };
    worker.bounds.sealed_graph_host_bytes = SealedGraphHostBytes {
        at_most: 20,
        at_least: 15,
    };
    worker.bounds.bound_graph_host_bytes = 3;
    worker.bounds.drafter_graph_host_bytes = 1;
    worker.bounds.host_process = HostProcessBytes {
        runtime: 4,
        vocabulary: 5,
        programs: 6,
        vision: 7,
        kernels: 2,
    };
    assert_eq!(
        worker.host_bytes().unwrap(),
        50 + 20 + 3 + 1 + 4 + 5 + 6 + 7
    );

    let rtx3090 = recorded::rtx3090();
    let status = unopened(&rtx3090);
    let cuda = executor(&rtx3090, BackendName::Cuda);
    let (gpu, host_ram) = (device_memory(&rtx3090), rtx3090.host_ram().id());
    let fit = worker
        .assess_fit(&rtx3090, cuda, &status)
        .unwrap();
    assert_eq!(domain(&fit, gpu).required_bytes, 800);
    assert_eq!(
        domain(&fit, host_ram).required_bytes,
        300 + worker.host_bytes().unwrap()
    );
}

/// The blocks' free space is charged at the measured allowance unless
/// the weights, replayed through the backend's block rule, strand more:
/// expert stacks each in a block of their own strand a granule's tail
/// each, and a run of allocations just past a granule nearly a granule
/// each. A small model's tensors sharing doubled blocks strand nothing:
/// the tail of its last block is where its state and workspace go, so
/// CUDA charges none of it.
#[test]
fn block_free_space_is_the_allowance_or_the_stranded_tails_whichever_is_more() {
    let mib = 1u64 << 20;
    let stacks = std::iter::repeat_n((0, 343 * mib + mib / 2), 46);
    let stranded = replayed_stranded_bytes(BackendName::Cuda, stacks, None).unwrap();
    assert_eq!(stranded, 46 * (mib / 2));
    let granules = std::iter::repeat_n((0, 33 * mib + 1), 2_000);
    let stranded = replayed_stranded_bytes(BackendName::Cuda, granules, None).unwrap();
    assert_eq!(stranded, 2_000 * (mib - 1));
    // 1.12 GiB of 14 MiB matrices for one owner fill one 64 MiB block (4 x 14,
    // 8 MiB tail), eight 128 MiB capped shared blocks (9 x 14 each, 8 x 2 =
    // 16 MiB tails), and a final block (capped to 56 MiB by owner_claims ->
    // 0 tail, or 128 MiB -> 72 MiB tail without owner_claims). Never grows to
    // 512 MiB / 1 GiB (> 800 MiB free), and `replayed_stranded_bytes` reports
    // the exact 24 MiB of uncarved per-owner shared-block tails.
    let small = std::iter::repeat_n((0, 14 * mib), 80);
    let mut packing = seismic::device_block_packing(BackendName::Cuda).unwrap();
    for (owner, bytes) in small.clone() {
        packing.allocate_for_owner(owner, bytes, 1).unwrap();
    }
    assert_eq!(packing.free_bytes(), (8 + 8 * 2 + 72) * mib);
    assert_eq!(replayed_stranded_bytes(BackendName::Cuda, small, None).unwrap(), 24 * mib);
    // Distinct owners on 2 MiB CUDA granules each pay their unavoidable
    // shared-block granularity tail (2 * 1 MiB = 2 MiB), whereas the same
    // two 1 MiB allocations under one owner pack into one 2 MiB granule (0).
    assert_eq!(
        replayed_stranded_bytes(BackendName::Cuda, [(0, mib), (1, mib)], None).unwrap(),
        2 * mib
    );
    assert_eq!(
        replayed_stranded_bytes(BackendName::Cuda, [(0, mib), (0, mib)], None).unwrap(),
        0
    );
    // Production `DeviceProcessBytes::derive` with real store spare budget:
    // - Tight store (0.5 MiB spare) + four 1.5 MiB allocations (6 MiB claim):
    //   each block halves to 2 MiB -> 4 blocks (8 MiB backed, 2 MiB stranded).
    // - Roomy store (64 MiB spare): packs into one 6 MiB claim-capped block -> 0.
    // - Tight store (1 MiB spare) + 1 MiB then 33 MiB (34 MiB claim):
    //   2 MiB shared + 34 MiB dedicated -> 2 MiB stranded; roomy -> 0.
    assert_eq!(
        DeviceProcessBytes::derive(BackendName::Cuda, 0, [(0, mib + mib / 2); 4], Some(mib / 2))
            .unwrap()
            .bytes()
            .unwrap(),
        2 * mib
    );
    assert_eq!(
        DeviceProcessBytes::derive(BackendName::Cuda, 0, [(0, mib + mib / 2); 4], Some(64 * mib))
            .unwrap()
            .bytes()
            .unwrap(),
        0
    );
    assert_eq!(
        DeviceProcessBytes::derive(BackendName::Cuda, 0, [(0, mib), (0, 33 * mib)], Some(mib))
            .unwrap()
            .bytes()
            .unwrap(),
        2 * mib
    );
    assert_eq!(
        DeviceProcessBytes::derive(BackendName::Cuda, 0, [(0, mib), (0, 33 * mib)], Some(64 * mib))
            .unwrap()
            .bytes()
            .unwrap(),
        0
    );
    // Equal-capacity discrete CUDA budgets with different live available room:
    // static catalog (`MemoryBudget::stable`) stays capacity-based (0 stranded),
    // while live admission (`MemoryBudget::live_status`) uses actual live room
    // (0.5 MiB spare beside 6 MiB committed -> 2 MiB stranded vs 0 when roomy).
    let rtx3090 = recorded::rtx3090();
    let cuda = executor(&rtx3090, BackendName::Cuda);
    let device_path = cuda.paths(seismic::Contract::DeviceOnly)[0];
    let roomy_status = unopened(&rtx3090);
    let mut tight_status = unopened(&rtx3090);
    tight_status.sample.grants.push((
        device_path,
        Ok(seismic::Reported::new(6 * mib + mib / 2, seismic::ReportedBy::CudaFree)),
    ));
    let cap = crate::MemoryBudget::stable(&rtx3090, cuda, &tight_status).unwrap();
    let roomy_live = crate::MemoryBudget::live_status(&rtx3090, cuda, &roomy_status).unwrap();
    let tight_live = crate::MemoryBudget::live_status(&rtx3090, cuda, &tight_status).unwrap();
    assert_eq!(tight_live.capacity(), roomy_live.capacity());
    assert_eq!(tight_live.capacity(), cap.capacity());
    assert_eq!(tight_live.device_spare_budget(6 * mib), mib / 2);
    assert!(roomy_live.device_spare_budget(6 * mib) >= 64 * mib);
    assert!(cap.device_spare_budget(6 * mib) >= 64 * mib);
    assert_eq!(
        DeviceProcessBytes::derive(
            BackendName::Cuda,
            0,
            [(0, mib + mib / 2); 4],
            Some(tight_live.device_spare_budget(6 * mib)),
        )
        .unwrap()
        .bytes()
        .unwrap(),
        2 * mib
    );
    assert_eq!(
        DeviceProcessBytes::derive(
            BackendName::Cuda,
            0,
            [(0, mib + mib / 2); 4],
            Some(roomy_live.device_spare_budget(6 * mib)),
        )
        .unwrap()
        .bytes()
        .unwrap(),
        0
    );
    assert_eq!(
        DeviceProcessBytes::derive(
            BackendName::Cuda,
            0,
            [(0, mib + mib / 2); 4],
            Some(cap.device_spare_budget(6 * mib)),
        )
        .unwrap()
        .bytes()
        .unwrap(),
        0
    );
    let weights = DeviceProcessBytes::derive(BackendName::Cuda, 40, [], None).unwrap();
    assert_eq!(weights.bytes().unwrap(), 0);
    for unified in [BackendName::Cpu, BackendName::Metal] {
        assert_eq!(
            replayed_stranded_bytes(unified, std::iter::repeat_n((0, 33 * mib + 1), 2_000), None).unwrap(),
            0
        );
    }
}

/// The worker's device bytes are the backend's context and a cost per
/// kernel the load prepares; a unified device's are in its host bytes,
/// and a CUDA context is already outside the device's usable capacity.
#[test]
fn worker_device_bytes_price_the_context_and_kernels() {
    for backend in [
        BackendName::Cpu,
        BackendName::Metal,
        BackendName::Vulkan,
        BackendName::Cuda,
    ] {
        let costs = DeviceProcessCosts::of(backend, None);
        let device = DeviceProcessBytes::derive(backend, 40, [], None).unwrap();
        assert_eq!(
            device,
            DeviceProcessBytes {
                context: costs.context,
                programs: 40 * costs.per_kernel,
                slack: costs.slack,
            }
        );
        assert_eq!(
            device.bytes().unwrap(),
            device.context + device.programs + device.slack
        );
    }
    for unified in [BackendName::Cpu, BackendName::Metal] {
        let device = DeviceProcessBytes::derive(unified, 40, [], None).unwrap();
        assert_eq!(device.bytes().unwrap(), 0);
    }
    // A CUDA context is outside the usable capacity, and both CUDA and Vulkan
    // bound shared blocks to unused room via `charge_block_for` + replay so
    // empty allocations carry zero flat slack.
    let cuda = DeviceProcessBytes::derive(BackendName::Cuda, 40, [], None).unwrap();
    assert_eq!(cuda.bytes().unwrap(), 0);
    let vulkan_default = DeviceProcessBytes::derive(BackendName::Vulkan, 40, [], None).unwrap();
    assert!(vulkan_default.context > 0 && vulkan_default.programs > 0 && vulkan_default.slack == 0);
    let vulkan_radv = DeviceProcessBytes::derive_for_driver(
        BackendName::Vulkan,
        Some("vulkan driver 3 version 25.0.7"),
        40,
        [],
        None,
    )
    .unwrap();
    assert!(vulkan_radv.programs < vulkan_default.programs && vulkan_radv.slack == 0);
    let vulkan_nvidia = DeviceProcessBytes::derive_for_driver(
        BackendName::Vulkan,
        Some("vulkan driver 4 version 580.178"),
        40,
        [],
        None,
    )
    .unwrap();
    assert!(
        vulkan_nvidia.context < vulkan_radv.context
            && vulkan_nvidia.programs < vulkan_radv.programs
            && vulkan_nvidia.slack == 0
    );
    assert!(DeviceProcessBytes::derive(BackendName::Vulkan, u64::MAX, [], None).is_err());
}

/// On a non-ReBAR discrete Vulkan GPU whose `Contract::Upload` lands in host RAM
/// (a small PCIe BAR window `<= WINDOW_BYTES`), `recorded_graph_upload_bytes`
/// (argument chunks allocated from `pools.upload()`) is placed in host RAM
/// rather than device VRAM, matching `ResourcePlan::recorded_graph_demand`.
/// On a ReBAR discrete Vulkan GPU (`rtx3090`), it remains in device VRAM.
#[test]
fn recorded_graph_upload_bytes_follow_contract_upload_on_split_vulkan() {
    let rtx3090 = recorded::rtx3090();
    let rtx_vulkan = executor(&rtx3090, BackendName::Vulkan);

    // Non-ReBAR discrete Vulkan (246 MiB BAR -> `Contract::Upload` lands in host RAM).
    let mut non_rebar_reports = seismic::fixtures::rtx3090_host();
    non_rebar_reports.vulkan.push(seismic::fixtures::vulkan(
        seismic::fixtures::rtx3090_uuid(),
        "NVIDIA GeForce GTX 1060 6GB",
        "vulkan driver 4 version 580.178",
        false,
        &[(6 << 30, true), (18 << 30, false), (246 << 20, true)],
        &[&["DL"], &["HV|HC", "HV|HC|C"], &["DL|HV|HC"]],
        4 << 30,
        None,
    ));
    let non_rebar = seismic::fixtures::topology(&non_rebar_reports);
    let non_rebar_vulkan = executor(&non_rebar, BackendName::Vulkan);

    let device_weights = 16 << 20;
    let host_tables = 2 << 20;
    let recorded_upload = 519 << 20;
    let mut charge = fixture_charge(
        device_weights + AttestedPrograms::DEVICE_BYTES + recorded_upload,
        0,
    );
    charge.weight_demand = ClaimDemand {
        device: device_weights,
        ..Default::default()
    };
    charge.bounds.recorded_graph_bytes = recorded_upload;
    charge.bounds.recorded_graph_upload_bytes = recorded_upload;
    charge.host_table_bytes = host_tables;

    // ReBAR Vulkan: `Contract::Upload` lands in VRAM.
    assert_eq!(
        charge.store_demands(&rtx3090, rtx_vulkan).unwrap(),
        crate::StoreDemands::Split {
            device: device_weights + AttestedPrograms::DEVICE_BYTES + recorded_upload,
            host: host_tables,
        }
    );
    // Non-ReBAR Vulkan: `Contract::Upload` lands in host RAM.
    assert_eq!(
        charge.store_demands(&non_rebar, non_rebar_vulkan).unwrap(),
        crate::StoreDemands::Split {
            device: device_weights + AttestedPrograms::DEVICE_BYTES,
            host: host_tables + recorded_upload,
        }
    );
}

/// Regression test for tight-store CUDA block-allocator packing on binding
/// constants (and RTX 3090 `e5472f` block-1):
/// - Counterexample: four `1.5 MiB` allocations in one owner under `2 MiB` CUDA
///   granules with `0.5 MiB` spare require `8 MiB` backing (`4 * 2 MiB`), NOT
///   `round_up(6 MiB) = 6 MiB`.
/// - Under roomy spare (`64 MiB`), the same four `1.5 MiB` allocations share a
///   single block and require `6 MiB`.
/// - Overflow propagates as `Err(...)` instead of returning an unroundable
///   logical size.
/// - Real `seismic_compiler::blocks::charge_block_for` admission under a tight
///   `8 MiB` store bound succeeds for all four `1.5 MiB` allocations when
///   reserved at `device_claim_bytes_for_allocations` (`8 MiB`), whereas a
///   `6.5 MiB` store bound (`6 MiB` logical + `0.5 MiB` spare) refuses the 4th
///   allocation!
#[test]
fn device_claim_bytes_for_allocations_prices_tight_store_backing_and_propagates_overflow() {
    use super::device_claim_bytes_for_allocations;
    use crate::memory::ledger::{CacheKind, CommittedKind, Ledgers, LoadShape, Reclaim};
    use crate::memory::supply::Reading;
    use seismic::memory::Wiring::Pageable;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    let mib = 1u64 << 20;
    let cuda_granule = 2 * mib;
    let four_1p5 = [mib + mib / 2; 4]; // logical sum = 6 MiB

    // Zero / empty stays 0 on every backend.
    for backend in [BackendName::Cuda, BackendName::Vulkan, BackendName::Metal, BackendName::Cpu] {
        assert_eq!(device_claim_bytes_for_allocations(backend, [], Some(6 * mib + mib / 2)).unwrap(), 0);
        assert_eq!(device_claim_bytes_for_allocations(backend, [0, 0], Some(6 * mib + mib / 2)).unwrap(), 0);
    }

    // Tight-store counterexample with pre-claim `available_room = 6.5 MiB`:
    // `device_claim_bytes_for_allocations` derives post-commit spare
    // `6.5 MiB - 6 MiB = 0.5 MiB`, clamping each 1.5 MiB allocation to its
    // own 2 MiB CUDA block -> 8 MiB backing (NOT 6 MiB)!
    let tight_room = 6 * mib + mib / 2;
    let tight_backing =
        device_claim_bytes_for_allocations(BackendName::Cuda, four_1p5, Some(tight_room)).unwrap();
    assert_eq!(
        tight_backing,
        8 * mib,
        "4 x 1.5 MiB in 6.5 MiB available room (0.5 MiB post-commit spare) on CUDA 2 MiB granules must price 8 MiB backing, not 6 MiB"
    );

    // Roomy store (64 MiB available room -> 58 MiB post-commit spare): all 4 share one block -> 6 MiB backing.
    let roomy_backing =
        device_claim_bytes_for_allocations(BackendName::Cuda, four_1p5, Some(64 * mib)).unwrap();
    assert_eq!(roomy_backing, 6 * mib);

    // Unified (Metal/CPU) and byte-granular Vulkan add 0 B.
    for backend in [BackendName::Metal, BackendName::Cpu, BackendName::Vulkan] {
        assert_eq!(
            device_claim_bytes_for_allocations(backend, four_1p5, Some(tight_room)).unwrap(),
            6 * mib
        );
    }

    // Overflow propagates cleanly (never silently returning an unroundable logical size).
    assert!(
        device_claim_bytes_for_allocations(BackendName::Cuda, [u64::MAX - 10], None).is_err(),
        "unroundable u64::MAX - 10 must return Err on CUDA"
    );
    assert!(
        device_claim_bytes_for_allocations(BackendName::Cuda, [u64::MAX - 10, 20], None).is_err(),
        "logical sum overflow must return Err"
    );

    // Assessment `DeviceProcessBytes::derive` with binding-constant owner (owner 3)
    // alongside weight owner (owner 0) prices the exact same tight-store backing.
    let process = DeviceProcessBytes::derive(
        BackendName::Cuda,
        0,
        [(0, 4 * mib), (3, mib + mib / 2), (3, mib + mib / 2), (3, mib + mib / 2), (3, mib + mib / 2)],
        Some(mib / 2),
    )
    .unwrap();
    assert_eq!(process.slack, 2 * mib, "assessment must include owner 3's 2 MiB tight-store slack");

    // Production extent producer check (`block_attn_res_runtime_scratch_allocations` /
    // `block_attn_res_runtime_scratch_bytes`):
    // - Shares `BarStepBuffers::extents` and `bar_step_ctrl_upload_bytes` (used by
    //   `BarStepScratch::allocate`) with admitted `max_spans`, including fragmented
    //   `spans > 1` crossing an upload alignment boundary.
    // - Propagates overflow cleanly as `Err` (never `Ok(0)` or `u64::MAX`).
    let bar_allocs_1 = crate::programs::native_target_graph::block_attn_res_graph::block_attn_res_runtime_scratch_allocations(
        16, 1, 40,
    )
    .unwrap();
    let bar_allocs_frag = crate::programs::native_target_graph::block_attn_res_graph::block_attn_res_runtime_scratch_allocations(
        16, 16, 40,
    )
    .unwrap();
    let ctrl_1 = crate::programs::native_target_graph::block_attn_res_graph::bar_step_ctrl_upload_bytes(
        16, 16, 1, 40,
    )
    .unwrap();
    let ctrl_frag = crate::programs::native_target_graph::block_attn_res_graph::bar_step_ctrl_upload_bytes(
        16, 16, 16, 40,
    )
    .unwrap();
    assert!(
        ctrl_frag > ctrl_1,
        "fragmented spans=16 control upload ({ctrl_frag} B) must exceed spans=1 ({ctrl_1} B)"
    );
    assert!(
        bar_allocs_frag.contains(&ctrl_frag),
        "BlockAttnRes runtime scratch extents must include exact BarStepScratch::allocate control upload region ({ctrl_frag} B)"
    );
    assert!(bar_allocs_frag.len() >= 2, "BlockAttnRes runtime scratch must emit individual buffer extents");
    let bar_sum: u64 = bar_allocs_frag.iter().sum();
    assert_eq!(
        bar_sum,
        crate::programs::native_target_graph::block_attn_res_graph::block_attn_res_runtime_scratch_bytes(
            16, 16, 40,
        )
        .unwrap()
    );
    assert!(
        bar_sum > bar_allocs_1.iter().sum::<u64>(),
        "fragmented spans=16 runtime scratch total must strictly exceed spans=1"
    );
    // Overflowing geometry through `bar_workspace_arena_bytes` / `block_attn_res_runtime_scratch_bytes`
    // must return `Err`, never `Ok(0)` or `u64::MAX`.
    let overflow_decoder = target_reading_head_fixture().0.decoder;
    assert!(
        crate::programs::native_target_graph::block_attn_res_graph::bar_workspace_arena_bytes(
            BackendName::Cuda,
            &overflow_decoder,
            u64::MAX / 4,
            &|_| None,
        )
        .is_err(),
        "overflowing BlockAttnRes workspace arena geometry must propagate Err"
    );
    assert!(
        crate::programs::native_target_graph::block_attn_res_graph::block_attn_res_runtime_scratch_bytes(
            u64::MAX / 4, 16, 40,
        )
        .is_err(),
        "overflowing BlockAttnRes scratch geometry must propagate Err"
    );
    let bar_per_extent =
        device_claim_bytes_for_allocations(BackendName::Cuda, bar_allocs_frag.iter().copied(), Some(bar_sum))
            .unwrap();
    let bar_single_sum =
        device_claim_bytes_for_allocations(BackendName::Cuda, [bar_sum], Some(bar_sum)).unwrap();
    assert!(
        bar_per_extent >= bar_single_sum,
        "per-extent tight-store backing ({bar_per_extent}) must cover individual block rounding (>= {bar_single_sum})"
    );

    // Real Ledger admission check:
    // - In a 6.5 MiB store, pricing `four_1p5` at `available_room = 6.5 MiB`
    //   yields `8 MiB`, which `Ledger::claim_at` REFUSES upfront (`Err(Short)`).
    // - A naive 6 MiB claim in that 6.5 MiB store gets admitted, then REFUSES
    //   on the 4th 2 MiB CUDA block.
    // - An 8 MiB store sized to `tight_backing` ADMITS the claim and all 4 blocks.
    let lag = seismic::Lag { release: Duration::ZERO, growth: Duration::ZERO };
    let run_four_blocks = |store_room: u64, claim_bytes: u64| -> Result<(), String> {
        let scope = Ledgers::new();
        let ledger = scope.ledger(
            seismic::StoreIdentity::HostRam,
            Arc::new(LoadShape { stores: Vec::new() }),
        );
        ledger.read(ledger.sampled(Instant::now()), Reading::device(store_room, store_room, lag));
        let claim = ledger
            .change(|keeping| ledger.claim_at(&keeping.claims(), None, CommittedKind::Arena, claim_bytes))
            .map_err(|short| format!("{short:?}"))?;
        let entry = claim.entry();
        for _ in four_1p5 {
            ledger
                .change(|_| entry.take(&entry.change(), cuda_granule, Pageable))
                .map_err(|refused| format!("{refused:?}"))?;
        }
        Ok(())
    };
    assert!(
        run_four_blocks(tight_room, tight_backing).is_err(),
        "6.5 MiB store must refuse upfront when 4 x 1.5 MiB constants are priced at 8 MiB"
    );
    assert!(
        run_four_blocks(tight_room, 6 * mib).is_err(),
        "naive 6 MiB claim in 6.5 MiB store must refuse the 4th 2 MiB CUDA block"
    );
    assert!(
        run_four_blocks(tight_backing, tight_backing).is_ok(),
        "8 MiB claim in 8 MiB store must admit all 4 x 2 MiB CUDA blocks"
    );

    // Component binding claims (`hold_bound_head`): when granule-priced at 2 MiB
    // but only 1,355,554 B logical is taken from an existing shared block,
    // `fit_allocated()` trims the claim so `into_cache` succeeds cleanly.
    let scope = Ledgers::new();
    let ledger = scope.ledger(
        seismic::StoreIdentity::HostRam,
        Arc::new(LoadShape { stores: Vec::new() }),
    );
    let head_claim_bytes =
        device_claim_bytes_for_allocations(BackendName::Cuda, [1_355_554], Some(0)).unwrap();
    assert_eq!(head_claim_bytes, cuda_granule);
    ledger.read(
        ledger.sampled(Instant::now()),
        Reading::device(head_claim_bytes, head_claim_bytes, lag),
    );
    let mut head_claim = ledger
        .change(|keeping| {
            ledger.claim_at(&keeping.claims(), None, CommittedKind::Component, head_claim_bytes)
        })
        .expect("head binding claim fits");
    let entry = head_claim.entry();
    ledger
        .change(|_| entry.take(&entry.change(), 1_355_554, Pageable))
        .expect("logical head constants take fits");
    head_claim.fit_allocated();
    let head_reclaimer = crate::memory::ledger::LocalReclaimer::new(|_, _| Ok(crate::memory::ledger::ReclaimOutcome::AtFloor));
    let _cached = head_claim.into_cache(
        CacheKind::Drafter,
        Reclaim::Backed(
            std::sync::Arc::downgrade(&head_reclaimer) as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
        ),
    );
}

/// The worker's host bytes are counts the plan fixes times the costs
/// measured on the backend: its runtime, a cost per vocabulary entry and
/// one per native kernel the load prepares, the kernels being the
/// load's own inventory (`kernel_requests`, which a load's preparation
/// is tested to prepare exactly).
#[test]
fn worker_host_bytes_price_the_plans_vocabulary_and_kernels() {
    let definition = crate::planning::fixtures::fixture_definition();
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let selection = ComponentSelection {
        head: false,
        vision: false,
    };
    let load =
        ModelLoadPlan::derive(&manifest, &definition, selection, Layout::Rows16, crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS).unwrap();
    let programs = load.program_plan(&definition, KvCodec::Dense).unwrap();
    let limits = fixture_limits(false);
    for backend in [
        BackendName::Cpu,
        BackendName::Metal,
        BackendName::Vulkan,
        BackendName::Cuda,
    ] {
        let costs = HostProcessCosts::of(backend);
        let kernels = crate::native::kernel_requests(
            backend,
            &programs,
            &definition,
            &load,
            crate::TuningLimits::of(limits, &load, &definition),
        )
        .unwrap()
        .len() as u64;
        assert!(kernels > 0);
        let host =
            HostProcessBytes::derive(&definition, &load, &programs, limits, backend).unwrap();
        // The fixture reads no images: no vision term.
        assert!(programs.vision().is_none());
        assert_eq!(
            host,
            HostProcessBytes {
                runtime: costs.runtime,
                vocabulary: costs.per_token * definition.decoder.vocabulary,
                programs: costs.per_kernel * kernels,
                vision: 0,
                kernels,
            }
        );
        assert_eq!(
            host.bytes().unwrap(),
            host.runtime + host.vocabulary + host.programs
        );
    }
}

/// The staging window is part of the allocation charge. An executor
/// whose device storage is placed on host RAM (Metal on the M4 Pro,
/// CUDA on GB10, Vulkan on Strix Halo and Lunar Lake) holds it there
/// once, inside the allocation: its staging adds nothing. A dedicated
/// device's staging window (CUDA on the RTX 3090) is host RAM's, beside
/// the allocation in its own memory.
#[test]
fn staging_is_charged_to_host_ram_once() {
    let (allocation, staged, tables) = (8 * GIB, 2 * GIB, 30);
    let assess = |topology: &DeviceTopology, executor: &Executor, status: &Status, staging| {
        AssessmentMemoryCharge {
            host_table_bytes: tables,
            ..fixture_charge(allocation, staging)
        }
        .assess_fit(topology, executor, status)
        .unwrap()
    };
    for (topology, backend) in [
        (recorded::m4_pro(), BackendName::Metal),
        (recorded::gb10(), BackendName::Cuda),
        (recorded::strix_halo_linux(), BackendName::Vulkan),
        (recorded::lunar_lake(), BackendName::Vulkan),
    ] {
        let status = unopened(&topology);
        let executor = executor(&topology, backend);
        let host_ram = topology.host_ram().id();
        let staging = assess(&topology, executor, &status, staged);
        assert_eq!(staging.verdict, AssessmentFitVerdict::Fits);
        let expected_required = if backend == BackendName::Metal {
            allocation
        } else {
            allocation + tables
        };
        assert_eq!(
            domain(&staging, host_ram).required_bytes,
            expected_required,
            "{backend:?} on {}",
            executor.name()
        );
        assert_eq!(staging, assess(&topology, executor, &status, 0));
    }

    let rtx3090 = recorded::rtx3090();
    let status = unopened(&rtx3090);
    let cuda = executor(&rtx3090, BackendName::Cuda);
    let (gpu, host_ram) = (device_memory(&rtx3090), rtx3090.host_ram().id());
    let staging = assess(&rtx3090, cuda, &status, staged);
    assert_eq!(domain(&staging, gpu).required_bytes, allocation);
    assert_eq!(domain(&staging, host_ram).required_bytes, tables + staged);
}

/// On unified Apple Silicon Metal (`HostGrant::Wired`), wired allocations are
/// bounded by `MemoryBudget::stable` (`wired_limit - execution_reserve`) while
/// `allocation_bytes + host_bytes()` is bounded by physical host RAM.
#[test]
fn host_demand_shares_the_unified_metal_budget() {
    let m4_pro = recorded::m4_pro();
    let status = unopened(&m4_pro);
    let metal = executor(&m4_pro, BackendName::Metal);
    let host_ram = m4_pro.host_ram().id();
    let wired_room = crate::MemoryBudget::stable(&m4_pro, metal, &status)
        .unwrap()
        .capacity();
    let ram_capacity = m4_pro.host_ram().capacity().value;
    let assess = |device, host_tables| {
        AssessmentMemoryCharge {
            host_table_bytes: host_tables,
            ..fixture_charge(device, 0)
        }
        .assess_fit(&m4_pro, metal, &status)
        .unwrap()
    };
    let full = assess(wired_room, GIB);
    assert_eq!(full.verdict, AssessmentFitVerdict::Fits);
    assert_eq!(
        domain(&full, host_ram),
        DomainFit {
            role: DomainRole::Allocation,
            domain: host_ram,
            capacity_bytes: wired_room,
            required_bytes: wired_room,
            remaining_bytes: 0,
        }
    );
    assert_eq!(
        assess(wired_room + 1, GIB).verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: host_ram,
            deficit_bytes: NonZeroU64::MIN,
        }
    );
    // Unwired host tables still cannot push total process memory past host RAM.
    let overflow_host = ram_capacity - wired_room + 1;
    assert_eq!(
        assess(wired_room, overflow_host).verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: host_ram,
            deficit_bytes: NonZeroU64::MIN,
        }
    );
}

/// A stored table's storage (upload storage, behind `Tensor::shared`) is
/// charged where its executor's upload placement lands: on the RTX 3090,
/// CUDA's pinned host RAM, where a load whose host RAM is full is
/// refused though the 3090's memory holds the rest, and Vulkan's device
/// memory (ReBAR), where the same load fits.
#[test]
fn stored_tables_are_charged_in_the_domain_of_shared_storage() {
    let topology = recorded::rtx3090();
    let status = unopened(&topology);
    let (gpu, host_ram) = (device_memory(&topology), topology.host_ram().id());
    let fit = Fit::new(&topology, &status);
    let (own, host) = (fit.store(gpu).unwrap(), fit.store(host_ram).unwrap());
    let cuda = executor(&topology, BackendName::Cuda);
    let vulkan = executor(&topology, BackendName::Vulkan);
    let charge = |staging, executor| {
        AssessmentMemoryCharge {
            weight_demand: ClaimDemand { upload: GIB, ..ClaimDemand::default() },
            ..fixture_charge(own.capacity_bytes, staging)
        }
        .assess_fit(&topology, executor, &status)
        .unwrap()
    };
    let pinned = charge(0, cuda);
    assert_eq!(pinned.verdict, AssessmentFitVerdict::Fits);
    assert_eq!(domain(&pinned, gpu).required_bytes, own.capacity_bytes - GIB);
    // What remains of CUDA's room there: the placement's grant within the
    // store's fit, below the store's own capacity.
    let room = fit.placement(cuda, seismic::Contract::DeviceOnly).unwrap().stable_bytes;
    assert_eq!(
        domain(&pinned, gpu).remaining_bytes,
        i64::try_from(room - (own.capacity_bytes - GIB)).unwrap()
    );
    assert_eq!(domain(&pinned, host_ram).required_bytes, GIB);
    let local = charge(0, vulkan);
    assert_eq!(local.verdict, AssessmentFitVerdict::Fits);
    assert_eq!(domain(&local, gpu).required_bytes, own.capacity_bytes);
    assert_eq!(domain(&local, host_ram).required_bytes, 0);
    // Staging takes host RAM's fit.
    let crowded = charge(host.capacity_bytes, cuda);
    assert_eq!(
        crowded.verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: host_ram,
            deficit_bytes: NonZeroU64::new(GIB).unwrap(),
        }
    );
    assert_eq!(
        domain(&crowded, gpu).remaining_bytes,
        domain(&pinned, gpu).remaining_bytes
    );
    assert_eq!(
        charge(host.capacity_bytes, vulkan).verdict,
        AssessmentFitVerdict::Fits
    );
}

#[test]
fn reserved_host_weights_stay_in_host_ram_beside_rebar_upload() {
    let topology = recorded::rtx3090();
    let status = unopened(&topology);
    let vulkan = executor(&topology, BackendName::Vulkan);
    let charge = AssessmentMemoryCharge {
        weight_demand: ClaimDemand { device: GIB, upload: GIB, host: 2 * GIB,
            ..ClaimDemand::default() },
        ..fixture_charge(4 * GIB, 0)
    }.assess_fit(&topology, vulkan, &status).unwrap();
    assert_eq!(charge.verdict, AssessmentFitVerdict::Fits);
    assert_eq!(domain(&charge, device_memory(&topology)).required_bytes, 2 * GIB);
    assert_eq!(domain(&charge, topology.host_ram().id()).required_bytes, 2 * GIB);
}

/// A drafted load's state claims hold its drafter's rows beside the
/// target's: the shape its ledger sizes `Need::StateRows` from
/// (`LoadShape::of`) holds every history domain of both stores, so a row
/// of a sequence is charged in each.
#[test]
fn a_drafted_loads_state_claims_include_its_heads_rows() {
    let definition = crate::planning::fixtures::with_mtp_head(crate::planning::fixtures::fixture_definition());
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection { head: true, vision: false },
        Layout::Rows16,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let method = PlannedMethod::Mtp { greedy_proposals: 1, sampled_proposals: 1, widths: crate::DraftWidths::Adaptive };
    let state = crate::ResourcePlanner::state_plan(
        &definition,
        &load,
        method,
        KvCodec::Dense,
        crate::planning::fixtures::LIMITS,
        crate::ResourceCapacity { domain_bytes: 512 * 1024 * 1024, tensor_operations: crate::TensorOperations::Absent, allocations: seismic::NativeAllocations::EXACT },
    )
    .unwrap();
    let (target, head) = (state.target_state(), state.head_state().expect("an MTP head keeps its own history"));
    let layouts = |store: &crate::StateStorePlan| store.history.iter().map(|domain| domain.layout.clone()).collect::<Vec<_>>();
    let shape = crate::memory::ledger::LoadShape::of_states(target, Some(head));
    let domains = shape.stores.iter().map(|store| store.domains.clone()).collect::<Vec<_>>();
    assert_eq!(domains, [layouts(target), layouts(head)], "the shape holds both stores' domains");
    let bytes = |store: &crate::StateStorePlan| crate::memory::ledger::LoadShape::of_states(store, None).state_bytes(1);
    assert!(bytes(head) > 0, "the head's rows hold state");
    assert_eq!(shape.state_bytes(1), bytes(target) + bytes(head), "a row is charged in both stores");
}

/// GLM-5.3-Flash's MTP head (block 1's latent attention over its indexer's
/// selection, then its general routed feed-forward, over a single residual)
/// plans, and its checked head graphs certify at every class on every
/// backend: the body's general routed lowering reads the head's rows.
#[test]
fn glm_mtp_heads_general_routed_graphs_certify_on_every_backend() {
    let (definition, manifest) = crate::planning::fixtures::glm_slice_b_mtp_fixture();
    let method = PlannedMethod::Mtp { greedy_proposals: 1, sampled_proposals: 1, widths: crate::DraftWidths::Adaptive };
    let limits = crate::ResourceLimits {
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
    for backend in [BackendName::Cpu, BackendName::Metal, BackendName::Cuda, BackendName::Vulkan] {
        let layout = crate::resident_layout(crate::ExecutionPath::Native, backend);
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: true, vision: false },
            layout,
            crate::PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
        )
        .unwrap();
        let state = crate::ResourcePlanner::state_plan(
            &definition,
            &load,
            method,
            KvCodec::Dense,
            limits,
            crate::ResourceCapacity { domain_bytes: 512 * 1024 * 1024, tensor_operations: crate::TensorOperations::Absent, allocations: seismic::NativeAllocations::EXACT },
        )
        .unwrap();
        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let head = definition.head.clone().unwrap();
        let head_block = crate::operators::CausalHeadBlock::of(&head, &head.blocks[0]).unwrap();
        let head_state = state.head_state().unwrap();
        let geometry = head_state.head_geometry().unwrap();
        let classes = crate::programs::native_head::head_graph_classes(
            limits,
            geometry,
            method.draft_rows(),
            load.chains_front(),
            plan.head().unwrap().has_bank(),
        )
        .unwrap();
        let family = crate::programs::native_head::checked_head_family_storage(
            backend,
            &load,
            &definition.decoder,
            head_block,
            plan.head().unwrap().blocks()[0],
            classes.clone(),
        )
        .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
        crate::programs::native_head::verify_head_family_certificates(
            backend,
            &load,
            &definition.decoder,
            head_block,
            plan.head().unwrap().blocks()[0],
            &classes,
        )
        .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
        assert!(family.storage.workspace > 0, "{backend:?}");
    }
}

/// The draft head's general routed form, certified above for every backend, also qualifies on this host's device:
/// its programs prepare and attest at the fixture's widths with zero weights, as the target's do, so a head form
/// that certifies but cannot qualify fails here and not in a model's load.
#[test]
fn glm_mtp_head_qualifies_on_the_selected_device() {
    let (definition, manifest) = crate::planning::fixtures::glm_slice_b_mtp_fixture();
    let catalog = seismic::Devices::discover(&[]).unwrap();
    let chosen = crate::platform::select_device(
        &catalog,
        crate::ExecutionPath::Native,
        crate::platform::DeviceRequest::Automatic,
        &crate::platform::ReleaseRate::of_machine(None),
    )
    .unwrap();
    let device = catalog.open(catalog.resolve(chosen.info.selector()).unwrap()).unwrap();
    let limits = crate::ResourceLimits {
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
    let draft = crate::ExecutionPlanner::prepare(
        &chosen,
        &manifest,
        &definition,
        ComponentSelection { head: true, vision: false },
        crate::ExecutionPath::Native,
        PlannedMethod::Mtp { greedy_proposals: 1, sampled_proposals: 1, widths: crate::DraftWidths::Adaptive },
        KvCodec::Dense,
        limits,
    )
    .unwrap();
    crate::AttestedPrograms::prepare_draft(
        &draft,
        &seismic::Charges::tally(&device),
        crate::TuningContext {
            definition: &definition,
            weights: &crate::ZeroTuningWeights,
            observer: &crate::UnreportedTuning,
            cache: None,
            numerical_profile: crate::ResolvedNumericalProfile::standard(),
            settings: crate::TuningSettings::STANDARD,
        },
        crate::UnpreparedUnits::ServeDefaults,
    )
    .unwrap_or_else(|error| panic!("{:?}: {error}", device.backend()));
}

#[test]
fn head_family_certificates_cover_non_monotonic_prefill_scratch_across_backends() {
    let hidden = crate::planning::fixtures::mix_site_hidden();
    let definition = crate::planning::fixtures::with_mtp_head(
        crate::planning::fixtures::fixture_definition_of(hidden),
    );
    let manifest = crate::planning::fixtures::fixture_manifest(&definition);
    let method = PlannedMethod::Mtp {
        greedy_proposals: 1,
        sampled_proposals: 1,
        widths: crate::DraftWidths::Adaptive,
    };
    let limits = crate::ResourceLimits {
        max_launch_rows: 512,
        max_prefill_rows: 512,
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
    for backend in [BackendName::Metal, BackendName::Cuda, BackendName::Cpu] {
        let layout = crate::resident_layout(
            crate::ExecutionPath::Native,
            backend,
        );
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: true,
                vision: false,
            },
            layout,
            method,
            limits,
        )
        .unwrap();
        let state = crate::ResourcePlanner::state_plan(
            &definition,
            &load,
            method,
            KvCodec::Dense,
            limits,
            crate::ResourceCapacity {
                domain_bytes: 512 * 1024 * 1024,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let head = definition.head.as_ref().unwrap();
        let head_block = crate::operators::CausalHeadBlock::of(head, &head.blocks[0]).unwrap();
        let geometry = state.head_state().unwrap().head_geometry().unwrap();
        let classes = crate::programs::native_head::head_graph_classes(
            limits,
            geometry,
            method.draft_rows(),
            load.chains_front(),
            plan.head().unwrap().has_bank(),
        )
        .unwrap();
        assert!(
            classes.iter().any(|c| c.entry_rows == 32 && c.steps() == 0)
                && classes.iter().any(|c| c.entry_rows == 512 && c.steps() == 0),
            "{backend:?}: expected both 32 and 512 prefill entry_rows classes"
        );
        crate::programs::native_head::verify_head_family_certificates(
            backend,
            &load,
            &definition.decoder,
            head_block,
            plan.head().unwrap().blocks()[0],
            &classes,
        )
        .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
        let family = crate::programs::native_head::checked_head_family_storage(
            backend,
            &load,
            &definition.decoder,
            head_block,
            plan.head().unwrap().blocks()[0],
            classes,
        )
        .unwrap();
        let pools = AssessmentGraphResourceBounds::derive(
            &definition,
            &load,
            &state,
            method,
            KvCodec::Dense,
            limits,
            backend,
        )
        .unwrap();
        assert_eq!(
            pools.head.unwrap().workspace_bytes,
            family.storage.workspace,
            "{backend:?}: assessment head workspace must match certified layout"
        );
    }
}

/// On unified memory (Metal), `StoreDemands` puts `allocation_bytes + host_bytes()`
/// in the single store without double-counting `staging_bytes` (which is already
/// inside `allocation_bytes`), and `StableRoom::room` agrees with `assess_fit`
/// on the remaining allocation bytes (including `host_bytes()`).
#[test]
fn unified_store_demands_and_stable_room_agree_with_assess_fit() {
    let m4_pro = recorded::m4_pro();
    let status = unopened(&m4_pro);
    let metal = executor(&m4_pro, BackendName::Metal);
    let host_ram = m4_pro.host_ram().id();
    let staged = 256 * 1024 * 1024;
    let host_tables = 512 * 1024 * 1024;
    let charge = AssessmentMemoryCharge {
        host_table_bytes: host_tables,
        ..fixture_charge(4 * GIB, staged)
    };
    let demands = charge.store_demands(&m4_pro, metal).unwrap();
    let expected_host = charge.host_bytes().unwrap();
    assert_eq!(
        demands,
        crate::StoreDemands::Unified {
            device: charge.allocation_bytes,
            host: expected_host,
        }
    );
    // `assess_fit` charges wired device allocations against Metal's wired
    // ceiling (without double-counting `staging_bytes` or unwired host heap).
    let fit = charge.assess_fit(&m4_pro, metal, &status).unwrap();
    let alloc_domain = domain(&fit, host_ram);
    assert_eq!(alloc_domain.required_bytes, charge.allocation_bytes);
    // `MemoryBudget::stable` must match `assess_fit`'s remaining allocation bytes.
    let budget = crate::MemoryBudget::stable(&m4_pro, metal, &status).unwrap();
    let fit_remaining = u64::try_from(alloc_domain.remaining_bytes.max(0)).unwrap();
    let stable_fit = budget.fit(&m4_pro, metal, &charge).unwrap();
    let stable_alloc = stable_fit
        .domains
        .iter()
        .find(|d| d.role == DomainRole::Allocation)
        .unwrap();
    assert_eq!(u64::try_from(stable_alloc.remaining_bytes.max(0)).unwrap(), fit_remaining);
}

/// On discrete GPUs, `StoreDemands::Split` routes every weight contract through
/// `executor.paths(kind)` so `weight_demand.shared` (`Contract::HostShared`),
/// `weight_demand.host` (`Contract::Host`), and backend-dependent
/// `weight_demand.upload` (pinned host RAM on CUDA vs ReBAR VRAM on Vulkan)
/// agree byte-for-byte with `assess_fit` on both VRAM and Host RAM.
#[test]
fn discrete_store_demands_match_assess_fit_for_shared_and_upload_weights() {
    let rtx3090 = recorded::rtx3090();
    let status = unopened(&rtx3090);
    let (gpu, host_ram) = (device_memory(&rtx3090), rtx3090.host_ram().id());
    let device_w = 2 * GIB;
    let upload_w = 128 * 1024 * 1024;
    let host_w = 512 * 1024 * 1024;
    let shared_w = 256 * 1024 * 1024;
    let staging = 64 * 1024 * 1024;
    let host_tables = 32 * 1024 * 1024;
    let weight_demand = ClaimDemand {
        device: device_w,
        upload: upload_w,
        host: host_w,
        shared: shared_w,
        ..ClaimDemand::default()
    };
    let total_weights = weight_demand.checked_bytes().unwrap();
    let mut charge = fixture_charge(total_weights, staging);
    charge.weight_demand = weight_demand;
    charge.host_table_bytes = host_tables;

    for backend in [BackendName::Cuda, BackendName::Vulkan] {
        let exec = executor(&rtx3090, backend);
        let demands = charge.store_demands(&rtx3090, exec).unwrap();
        let fit = charge.assess_fit(&rtx3090, exec, &status).unwrap();
        let (device_req, host_req) = match demands {
            crate::StoreDemands::Split { device, host } => (device, host),
            crate::StoreDemands::Unified { .. } => panic!("{backend:?} on RTX 3090 must be split"),
        };
        assert_eq!(
            device_req,
            domain(&fit, gpu).required_bytes,
            "{backend:?}: device store demand must match assess_fit VRAM required_bytes"
        );
        assert_eq!(
            host_req,
            domain(&fit, host_ram).required_bytes,
            "{backend:?}: host store demand must match assess_fit Host RAM required_bytes"
        );
        // `weight_demand.shared` must NEVER be charged to VRAM on either discrete backend.
        assert_eq!(
            device_req + host_req,
            charge.allocation_bytes + charge.host_bytes().unwrap() + staging,
            "{backend:?}: total across device + host stores conserved"
        );
    }
}

/// `MemoryBudget::stable`, `MemoryBudget::live_status`, and `MemoryBudget::live_ledger`
/// all evaluate the exact same `StoreDemands` on unified and split topologies,
/// differing only in their `available` bytes (`capacity` vs live status vs live ledger).
#[test]
fn stable_live_status_and_live_ledger_agree_on_store_demands() {
    use crate::memory::ledger::{DeviceGrant, DeviceLedgers, Ledgers, LoadShape, Sample};
    use crate::MemoryBudget;
    use std::sync::Arc;

    let m4_pro = recorded::m4_pro();
    let metal = executor(&m4_pro, BackendName::Metal);
    let mut status = unopened(&m4_pro);
    const LIVE_16G: u64 = 16 * GIB;
    status.sample.host.supply = seismic::Supply {
        free_beyond_target: i64::try_from(LIVE_16G).unwrap(),
        clean_cache: 0,
        cold_reclaimable: 0,
    };

    status.sample.host.reclaim_band = seismic::fixtures::M4_PRO_WORKING_SET / 12;
    let expected_metal_capacity =
        seismic::fixtures::M4_PRO_WORKING_SET - status.sample.host.reclaim_band;
    let stable = MemoryBudget::stable(&m4_pro, metal, &status).unwrap();
    let live_status = MemoryBudget::live_status(&m4_pro, metal, &status).unwrap();
    assert_eq!(stable.capacity(), expected_metal_capacity);
    assert_eq!(stable.available(), stable.capacity());
    assert_eq!(live_status.capacity(), stable.capacity());
    assert_eq!(live_status.available(), LIVE_16G);
    assert!(stable.host.is_none() && live_status.host.is_none());

    // When wired figures are present and host supply is abundant, `live_status`
    // and `live_ledger` agree byte-for-byte on `working_set - wire_count - execution_reserve`.
    let mut wired_status = status.clone();
    wired_status.sample.host.supply.free_beyond_target = i64::try_from(44 * GIB).unwrap();
    wired_status.sample.host.wired = Some(seismic::WiredFigures {
        limit: seismic::WiredLimit::OsDefault,
        wire_count: 4 * GIB,
        at: wired_status.sample.host.at,
    });
    let wired_live_status = MemoryBudget::live_status(&m4_pro, metal, &wired_status).unwrap();
    assert_eq!(wired_live_status.available(), expected_metal_capacity - 4 * GIB);

    let scope = Ledgers::new();
    let mut host_sample = status.sample.host.clone();
    host_sample.wired = Some(seismic::WiredFigures {
        limit: seismic::WiredLimit::OsDefault,
        wire_count: 4 * GIB,
        at: host_sample.at,
    });
    let sample = Sample::scripted(scope.changes(), host_sample);
    let (ledgers, reading) = DeviceLedgers::unified_in(&scope, Arc::new(LoadShape { stores: Vec::new() }))
        .read_granted(&sample, DeviceGrant::Wired { working_set: seismic::fixtures::M4_PRO_WORKING_SET, left: None });
    let live_ledger = MemoryBudget::live_ledger(&m4_pro, metal, &reading, &ledgers, 0);
    assert_eq!(live_ledger.capacity(), stable.capacity());
    assert_eq!(live_ledger.available(), LIVE_16G);

    let charge = AssessmentMemoryCharge {
        host_table_bytes: GIB,
        ..fixture_charge(19 * GIB, 256 << 20)
    };
    let crate::StoreDemands::Unified { device, host } = charge.store_demands(&m4_pro, metal).unwrap() else {
        panic!("M4 Pro Metal is unified");
    };
    let total = device + host;
    assert_eq!(total, 20 * GIB);

    let stable_fit = stable.fit(&m4_pro, metal, &charge).unwrap();
    let live_status_fit = live_status.fit(&m4_pro, metal, &charge).unwrap();
    let live_ledger_fit = live_ledger.fit(&m4_pro, metal, &charge).unwrap();
    assert_eq!(stable_fit.verdict, AssessmentFitVerdict::Fits);
    assert_eq!(
        live_status_fit.verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: m4_pro.host_ram().id(),
            deficit_bytes: NonZeroU64::new(4 * GIB).unwrap(),
        }
    );
    assert_eq!(live_ledger_fit.verdict, live_status_fit.verdict);
    assert_eq!(live_ledger_fit.domains[0].required_bytes, total);
    assert_eq!(live_status_fit.domains[0].required_bytes, total);
    assert_eq!(stable_fit.domains[0].required_bytes, device);

    let held_budget = MemoryBudget::live_ledger(&m4_pro, metal, &reading, &ledgers, 4 * GIB);
    assert_eq!(held_budget.available(), 20 * GIB);
    assert_eq!(
        held_budget.fit(&m4_pro, metal, &charge).unwrap().verdict,
        AssessmentFitVerdict::Fits
    );

    let rtx3090 = recorded::rtx3090();
    let cuda = executor(&rtx3090, BackendName::Cuda);
    let mut rtx_status = unopened(&rtx3090);
    // On a split GPU, `MemoryBudget` sizes host RAM through the single pinned
    // headroom owner (`Reading::pinned_headroom`), reserving `pinned_reserve`
    // (`reclaim_band + unit`) and never counting swap-backed `cold_reclaimable`.
    let rtx_reserve = crate::memory::supply::Reading::host(&rtx_status.sample.host).pinned_reserve(0);
    rtx_status.sample.host.supply = seismic::Supply {
        free_beyond_target: i64::try_from(2 * GIB + rtx_reserve).unwrap(),
        clean_cache: 0,
        cold_reclaimable: 8 * GIB,
    };
    let rtx_stable = MemoryBudget::stable(&rtx3090, cuda, &rtx_status).unwrap();
    let rtx_live = MemoryBudget::live_status(&rtx3090, cuda, &rtx_status).unwrap();
    assert!(rtx_stable.host.is_some() && rtx_live.host.is_some());
    assert_eq!(rtx_live.host.unwrap().available, 2 * GIB);
    let split_charge = fixture_charge(4 * GIB, 3 * GIB);
    assert_eq!(
        rtx_stable.fit(&rtx3090, cuda, &split_charge).unwrap().verdict,
        AssessmentFitVerdict::Fits
    );
    assert_eq!(
        rtx_live.fit(&rtx3090, cuda, &split_charge).unwrap().verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: rtx3090.host_ram().id(),
            deficit_bytes: NonZeroU64::new(GIB).unwrap(),
        }
    );
}

/// On Windows WDDM Vulkan (e.g. AMD V710 8.5 GiB where `VK_EXT_memory_budget`
/// fluctuates dynamically below the `9,126,805,504` B physical heap),
/// `MemoryBudget::stable` retains physical heap capacity (`HEAP_BYTES`) while
/// `MemoryBudget::live_status` tracks live `VK_EXT_memory_budget` dynamically:
/// rejecting charges above live budget, and recovering cleanly when live budget
/// rises after a depressed startup (#382).
#[test]
fn wddm_vulkan_live_status_tracks_dynamic_heap_budget_and_recovers_from_low_startup() {
    use crate::MemoryBudget;

    const HEAP_BYTES: u64 = 9_126_805_504;
    const LOW_STARTUP_BUDGET: u64 = 5_000_000_000;
    const WDDM_BUDGET: u64 = 8_055_599_104;
    const OVER_BUDGET_32K: u64 = 8_556_619_612;
    const FITTING_16K: u64 = 7_913_000_000;

    let mut reports = seismic::fixtures::rtx3090_host();
    let mut vulkan = seismic::fixtures::rtx3090_vulkan(seismic::fixtures::rtx3090_uuid());
    vulkan.memory.heaps[0].bytes = HEAP_BYTES;
    for kind in &mut vulkan.kinds {
        if let seismic::KindMemory::Heap { index: 0, bytes, .. } = &mut kind.memory {
            *bytes = HEAP_BYTES;
        }
    }
    reports.vulkan.push(vulkan);
    let topo = seismic::fixtures::topology(&reports);
    let exec = executor(&topo, BackendName::Vulkan);
    let path_id = exec.paths(seismic::Contract::DeviceOnly)[0];
    let status_with = |live_budget: u64| {
        let mut status = unopened(&topo);
        let host_ram = topo.host_ram().capacity().value;
        status.sample.host = crate::memory::ledger::tests::host_sample(host_ram, host_ram);
        status.sample.grants.push((
            path_id,
            Ok(seismic::Reported::new(live_budget, seismic::ReportedBy::VulkanHeapBudget)),
        ));
        status
    };

    // Depressed startup budget must not permanently cap topology capacity.
    let low_status = status_with(LOW_STARTUP_BUDGET);
    let stable = MemoryBudget::stable(&topo, exec, &low_status).unwrap();
    let live_low = MemoryBudget::live_status(&topo, exec, &low_status).unwrap();
    assert_eq!(stable.capacity(), HEAP_BYTES);
    assert_eq!(stable.available(), HEAP_BYTES);
    assert_eq!(live_low.capacity(), HEAP_BYTES);
    assert_eq!(live_low.available(), LOW_STARTUP_BUDGET);
    assert!(live_low.live_below_capacity());

    // Once external GPU load clears, live status recovers to full WDDM budget.
    let status = status_with(WDDM_BUDGET);
    let live = MemoryBudget::live_status(&topo, exec, &status).unwrap();
    assert_eq!(live.capacity(), HEAP_BYTES);
    assert_eq!(live.available(), WDDM_BUDGET);
    assert!(live.live_below_capacity());

    let over_charge = fixture_charge(OVER_BUDGET_32K, 256 << 20);
    assert!(matches!(
        live.fit(&topo, exec, &over_charge).unwrap().verdict,
        AssessmentFitVerdict::DoesNotFit { .. }
    ));

    let fit_charge = fixture_charge(FITTING_16K, 256 << 20);
    assert!(matches!(
        live_low.fit(&topo, exec, &fit_charge).unwrap().verdict,
        AssessmentFitVerdict::DoesNotFit { .. }
    ));
    assert_eq!(live.fit(&topo, exec, &fit_charge).unwrap().verdict, AssessmentFitVerdict::Fits);
}

/// Drafter head weights are bound during startup (Phase B1b, after target
/// import releases `target_upload_peak_bytes` and before serving grows KV
/// history), so `head_upload_peak_bytes` never stacks on top of
/// `state_slab_bytes` in Phase B2; lazy `vision` (`component_upload_bytes`)
/// still does.
#[test]
fn head_upload_peak_runs_in_startup_phase_b1b_not_serving_phase_b2() {
    let weight_demand = ClaimDemand {
        device: 40_420_000_000,
        ..ClaimDemand::default()
    };
    let bounds = AssessmentMemoryBounds {
        graph_bytes: 775_000_000 - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 1_000_000_000,
        target_upload_peak_bytes: 437_000_000,
        target_staging_peak_bytes: 437_000_000,
        head_upload_peak_bytes: 472_000_000,
        component_upload_bytes: 0,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes {
            at_most: 0,
            at_least: 0,
        },
        bound_graph_host_bytes: 0,
        drafter_graph_host_bytes: 0,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };
    let state_slab = 900_000_000;
    let startup_state = 20_000_000;
    let charge = AssessmentMemoryCharge::compose(
        weight_demand.checked_bytes().unwrap(),
        weight_demand,
        bounds,
        state_slab,
        startup_state,
        0,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    // Phase B1a = 40.42 + 0.775 + 0.02 + 0.437 = 41.652 GB
    // Phase B1b = 40.42 + 0.775 + 0.02 + 0.472 = 41.687 GB
    // Phase B2  = 40.42 + 0.775 + 0.900        = 42.095 GB
    // head_upload_peak (0.472 GB) does NOT stack on state_slab (0.900 GB).
    assert_eq!(charge.allocation_bytes, 40_420_000_000 + 775_000_000 + 900_000_000);
    assert_eq!(charge.staging_bytes, 472_000_000);

    // When head_upload_peak exceeds state_slab - startup_state, Phase B1b
    // sets allocation_bytes so head import is still bounded with zero OOM risk.
    let huge_head = AssessmentMemoryCharge::compose(
        weight_demand.checked_bytes().unwrap(),
        weight_demand,
        AssessmentMemoryBounds {
            head_upload_peak_bytes: 1_200_000_000,
            ..bounds
        },
        state_slab,
        startup_state,
        0,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    assert_eq!(
        huge_head.allocation_bytes,
        40_420_000_000 + 775_000_000 + startup_state + 1_200_000_000
    );

    // Lazy vision (`component_upload_bytes`) still stacks on serving state.
    let with_vision = AssessmentMemoryCharge::compose(
        weight_demand.checked_bytes().unwrap(),
        weight_demand,
        AssessmentMemoryBounds {
            component_upload_bytes: 300_000_000,
            ..bounds
        },
        state_slab,
        startup_state,
        0,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    assert_eq!(
        with_vision.allocation_bytes,
        40_420_000_000 + 775_000_000 + state_slab + 300_000_000
    );
}

/// On unified Apple Silicon Metal (`HostGrant::Wired`), wired GPU allocations
/// (`allocation_bytes`) are bounded by the wired ceiling (`iogpu.wired_limit_mb
/// - execution_reserve`), while total process memory (`allocation_bytes +
/// host_bytes`) is bounded by physical host RAM supply. Unwired Rust host heap
/// is never charged against Metal's wired ceiling, and tight host RAM supply
/// still refuses the load cleanly.
#[test]
fn unified_metal_wired_ceiling_separates_device_from_unwired_host_bytes() {
    use crate::MemoryBudget;

    let metal_topo = recorded::m4_pro();
    let metal_exec = executor(&metal_topo, BackendName::Metal);

    let weight_demand = ClaimDemand {
        device: 40_090_000_000,
        shared: 330_000_000,
        ..ClaimDemand::default()
    };
    let bounds = AssessmentMemoryBounds {
        graph_bytes: 775_000_000 - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 1_000_000_000,
        target_upload_peak_bytes: 437_000_000,
        target_staging_peak_bytes: 437_000_000,
        head_upload_peak_bytes: 472_000_000,
        component_upload_bytes: 0,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes {
            at_most: 200_000_000,
            at_least: 200_000_000,
        },
        bound_graph_host_bytes: 100_000_000,
        drafter_graph_host_bytes: 30_000_000,
        host_process: HostProcessBytes {
            runtime: 80_000_000,
            vocabulary: 150_000_000,
            programs: 970_000_000,
            vision: 0,
            kernels: 178,
        },
        device_process: NO_DEVICE_PROCESS,
    };
    let charge = AssessmentMemoryCharge::compose(
        weight_demand.checked_bytes().unwrap(),
        weight_demand,
        bounds,
        900_000_000,
        20_000_000,
        0,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    assert_eq!(
        charge.store_demands(&metal_topo, metal_exec).unwrap(),
        StoreDemands::Unified {
            device: 42_095_000_000,
            host: 1_530_000_000,
        }
    );

    // M5 Pro (48 GiB RAM, 44 GiB wired -> 43.01 GB wired room, 46 GB host RAM
    // supply): 42.095 GB wired <= 43.01 GB AND 43.625 GB total <= 46 GB -> Fits!
    let m5_pro = MemoryBudget::fixed(43_010_000_000, None).with_unified_host_ram(46_000_000_000);
    assert_eq!(
        m5_pro.fit(&metal_topo, metal_exec, &charge).unwrap().verdict,
        AssessmentFitVerdict::Fits
    );

    // Tight host RAM supply (43.20 GB < 43.625 GB total) still refuses with
    // exact deficit (425 MB) even though wired (42.095 GB <= 43.01 GB) fits.
    let tight_ram = MemoryBudget::fixed(43_010_000_000, None).with_unified_host_ram(43_200_000_000);
    assert_eq!(
        tight_ram.fit(&metal_topo, metal_exec, &charge).unwrap().verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: metal_topo.host_ram().id(),
            deficit_bytes: NonZeroU64::new(425_000_000).unwrap(),
        }
    );

    // Exact m5-pro-01 `9f266c` live `device opened` reading: 43.009 GB wired,
    // 43.440 GB OS host supply, 496.5 MB own untracked worker footprint already
    // subtracted from OS supply (clamped to 48 GiB RAM capacity). Without
    // crediting own footprint it is 190 MB short; with the credit it fits.
    let mut m5_live = MemoryBudget::fixed(43_009_578_325, None).with_unified_host_ram(43_440_291_840);
    m5_live.unified_host_ram.as_mut().unwrap().capacity = 51_539_607_552;
    assert!(matches!(
        m5_live.fit(&metal_topo, metal_exec, &charge).unwrap().verdict,
        AssessmentFitVerdict::DoesNotFit { .. }
    ));
    let m5_live_credited = m5_live.credit_own_host_footprint(496_453_216);
    assert_eq!(
        m5_live_credited.fit(&metal_topo, metal_exec, &charge).unwrap().verdict,
        AssessmentFitVerdict::Fits
    );
    // Crediting own host footprint never alters the Metal wired ceiling.
    assert_eq!(m5_live_credited.available(), 43_009_578_325);

    // M4 Pro (42 GiB wired -> 41.15 GB wired room, 46 GB host RAM supply):
    // 42.095 GB wired > 41.15 GB -> DoesNotFit by exact 0.945 GB (not faked).
    let m4_pro = MemoryBudget::fixed(41_150_000_000, None).with_unified_host_ram(46_000_000_000);
    assert_eq!(
        m4_pro.fit(&metal_topo, metal_exec, &charge).unwrap().verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: metal_topo.host_ram().id(),
            deficit_bytes: NonZeroU64::new(945_000_000).unwrap(),
        }
    );
}

/// Near-cap discrete CUDA (`mirrors_upload = true`) and UMA (`mirrors_upload = false`)
/// planner admission matches the single runtime footprint authority
/// (`seismic::UploadRegionFootprint`) for recorded upload regions and
/// activation growth across VRAM and Host RAM.
#[test]
fn near_cap_discrete_and_uma_graph_upload_admission_matches_runtime_footprint() {
    use crate::MemoryBudget;
    use std::num::NonZeroU64;

    let rtx3090 = recorded::rtx3090();
    let rtx_cuda = executor(&rtx3090, BackendName::Cuda);
    let rtx_vulkan = executor(&rtx3090, BackendName::Vulkan);
    let gb10 = recorded::gb10();
    let gb10_cuda = executor(&gb10, BackendName::Cuda);
    let m4_pro = recorded::m4_pro();
    let m4_metal = executor(&m4_pro, BackendName::Metal);

    assert!(seismic::mirrors_upload_to_device(&rtx3090, rtx_cuda));
    assert!(!seismic::mirrors_upload_to_device(&rtx3090, rtx_vulkan));
    assert!(!seismic::mirrors_upload_to_device(&gb10, gb10_cuda));
    assert!(!seismic::mirrors_upload_to_device(&m4_pro, m4_metal));

    let regions = vec![512 * 1024, 256 * 1024];
    let upload_per_act: u64 = regions.iter().sum();
    let sync_bytes = 64 * 1024;
    let workspace_bytes = 128 * 1024;
    let output_bytes = 32 * 1024;

    // Planner admission (`AssessmentMemoryCharge::store_demands` + `MemoryBudget::fit`):
    // Startup graph hold has `upload_per_act` bytes in `graph_upload_bytes` inside
    // `graph_bytes`, plus a resident weight baseline and host table baseline.
    let device_weights = 16 * 1024 * 1024;
    let host_tables = 1024 * 1024;
    let graph_non_upload = workspace_bytes + sync_bytes + output_bytes;
    let single_graph_bytes = graph_non_upload + upload_per_act;
    let mut charge = fixture_charge(device_weights + AttestedPrograms::DEVICE_BYTES + single_graph_bytes, 0);
    charge.weight_demand = ClaimDemand {
        device: device_weights,
        ..Default::default()
    };
    charge.bounds.graph_bytes = single_graph_bytes;
    charge.bounds.graph_upload_bytes = upload_per_act;
    charge.host_table_bytes = host_tables;

    // 1. Discrete CUDA (`rtx3090`, `mirrors_upload = true`):
    //    `upload_per_act` is charged in BOTH VRAM (device mirror) AND Host RAM (pinned upload).
    let gpu = device_memory(&rtx3090);
    let host_ram = rtx3090.host_ram().id();
    let expected_rtx_device = device_weights + AttestedPrograms::DEVICE_BYTES + graph_non_upload + upload_per_act;
    let expected_rtx_host = host_tables + upload_per_act;
    assert_eq!(
        charge.store_demands(&rtx3090, rtx_cuda).unwrap(),
        crate::StoreDemands::Split {
            device: expected_rtx_device,
            host: expected_rtx_host,
        }
    );
    // Exact near-cap admission passes.
    assert_eq!(
        MemoryBudget::fixed(expected_rtx_device, Some(expected_rtx_host))
            .fit(&rtx3090, rtx_cuda, &charge)
            .unwrap()
            .verdict,
        AssessmentFitVerdict::Fits
    );
    // 1 byte short in VRAM refuses with deficit = 1.
    assert_eq!(
        MemoryBudget::fixed(expected_rtx_device - 1, Some(expected_rtx_host))
            .fit(&rtx3090, rtx_cuda, &charge)
            .unwrap()
            .verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: gpu,
            deficit_bytes: NonZeroU64::new(1).unwrap(),
        }
    );
    // 1 byte short in Host RAM (including the old single-counted host budget
    // that omitted pinned graph uploads) refuses cleanly on Host RAM!
    assert_eq!(
        MemoryBudget::fixed(expected_rtx_device, Some(expected_rtx_host - 1))
            .fit(&rtx3090, rtx_cuda, &charge)
            .unwrap()
            .verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: host_ram,
            deficit_bytes: NonZeroU64::new(1).unwrap(),
        }
    );
    assert_eq!(
        MemoryBudget::fixed(expected_rtx_device, Some(host_tables))
            .fit(&rtx3090, rtx_cuda, &charge)
            .unwrap()
            .verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: host_ram,
            deficit_bytes: NonZeroU64::new(upload_per_act).unwrap(),
        }
    );

    // 2. Discrete ReBAR Vulkan control (`rtx3090`, `mirrors_upload = false`):
    //    Upload lands once in VRAM, 0 added to Host RAM.
    assert_eq!(
        charge.store_demands(&rtx3090, rtx_vulkan).unwrap(),
        crate::StoreDemands::Split {
            device: expected_rtx_device,
            host: host_tables,
        }
    );

    // 3. UMA controls (`gb10` CUDA & `m4_pro` Metal, `mirrors_upload = false`):
    //    `upload_per_act` is counted strictly once in unified memory.
    let expected_uma_device = device_weights + AttestedPrograms::DEVICE_BYTES + graph_non_upload + upload_per_act;
    for (topo, exec) in [(&gb10, gb10_cuda), (&m4_pro, m4_metal)] {
        assert_eq!(
            charge.store_demands(topo, exec).unwrap(),
            crate::StoreDemands::Unified {
                device: expected_uma_device,
                host: host_tables,
            }
        );
        let exact = expected_uma_device + host_tables;
        assert_eq!(
            MemoryBudget::fixed(exact, None)
                .fit(topo, exec, &charge)
                .unwrap()
                .verdict,
            AssessmentFitVerdict::Fits
        );
        assert_eq!(
            MemoryBudget::fixed(exact - 1, None)
                .fit(topo, exec, &charge)
                .unwrap()
                .verdict,
            AssessmentFitVerdict::DoesNotFit {
                limiting: topo.host_ram().id(),
                deficit_bytes: NonZeroU64::new(1).unwrap(),
            }
        );
    }
}

/// On live wired-ceiling unified Metal (`HostGrant::Wired`),
/// `MemoryBudget::for_streamable_whole()` excludes `cold_reclaimable` and
/// preserves XNU's `reclaim_band` so a streamable MoE chooses `PlanForm::Streamed`
/// instead of wiring all experts permanently into other apps' compressed/swapped
/// pages, while dense/unstreamable loads (`budget.available()`) and static
/// assessment (`MemoryBudget::stable`) remain unaffected.
#[test]
fn wired_metal_streamable_whole_excludes_cold_reclaimable_and_preserves_reclaim_band() {
    use crate::MemoryBudget;

    const GIB: u64 = 1 << 30;
    const MIB: u64 = 1 << 20;
    let metal_topo = recorded::m4_pro();
    let metal_exec = executor(&metal_topo, BackendName::Metal);

    let mut status = unopened(&metal_topo);
    status.sample.host.supply = seismic::Supply {
        free_beyond_target: (22 * GIB) as i64,
        clean_cache: 4 * GIB,
        cold_reclaimable: 12 * GIB,
    };
    status.sample.host.reclaim_band = 544 * MIB;
    status.sample.host.cold = seismic::ColdPages {
        machine: 20 * GIB,
        own: None,
    };
    status.sample.host.wired = Some(seismic::WiredFigures {
        limit: seismic::WiredLimit::OsDefault,
        wire_count: 1 * GIB,
        at: status.sample.host.at,
    });

    // Static catalog assessment is structural capacity, unaffected by live cold pages.
    let stable = MemoryBudget::stable(&metal_topo, metal_exec, &status).unwrap();
    assert_eq!(stable.for_streamable_whole().available(), stable.available());

    // Live budget for dense/unstreamable loads still includes cold_reclaimable
    // (38 GiB supply bounded by wired ceiling - 1 GiB - execution_reserve).
    let live = MemoryBudget::live_status(&metal_topo, metal_exec, &status).unwrap();
    assert!(
        live.available() > 30 * GIB,
        "dense live budget still exposes cold_reclaimable ({})",
        live.available()
    );

    // Streamable MoE `Whole` check excludes cold_reclaimable and preserves reclaim_band:
    // 22 GiB free + 4 GiB clean - 544 MiB reclaim_band.
    let whole_budget = live.for_streamable_whole();
    assert_eq!(
        whole_budget.available(),
        26 * GIB - 544 * MIB,
        "streamable MoE Whole decision must stay inside immediate supply minus reclaim_band"
    );
}

#[test]
fn resident_store_demands_maxes_serving_plus_idle_against_qualification_and_places_split_host_idle() {
    // 1. Unified store: qualification=100, serving=70, idle=20 -> max(100, 70+20) = 100
    // (fits at capacity=100; serving-only idle is never stacked atop qualification peak).
    // When serving=85, idle=20 -> max(100, 85+20) = 105 (exceeds capacity=100).
    let metal_topo = recorded::m4_pro();
    let metal_exec = executor(&metal_topo, BackendName::Metal);

    let mut fits_charge = fixture_charge(70, 0);
    fits_charge.bounds.qualification_peak_bytes = 100;
    fits_charge.allocation_bytes = 100;
    fits_charge.idle_class_demand = ClaimDemand {
        device: 20,
        ..Default::default()
    };
    let base_unified = fits_charge
        .store_demands(&metal_topo, metal_exec)
        .unwrap()
        .allocation_bytes();
    let fits_demands = fits_charge
        .resident_store_demands(&metal_topo, metal_exec, true)
        .unwrap();
    assert_eq!(
        fits_demands.allocation_bytes(),
        base_unified,
        "serving (70) + idle (20) = 90 <= qualification (100) must stay at base ({base_unified})"
    );

    let mut over_charge = fixture_charge(90, 0);
    over_charge.bounds.qualification_peak_bytes = 100;
    over_charge.allocation_bytes = 100;
    over_charge.idle_class_demand = ClaimDemand {
        device: 20,
        ..Default::default()
    };
    let over_demands = over_charge
        .resident_store_demands(&metal_topo, metal_exec, true)
        .unwrap();
    assert_eq!(
        over_demands.allocation_bytes(),
        110,
        "serving (90) + idle (20) = 110 > qualification phase ({base_unified}) must report 110"
    );

    // 2. Split store (discrete CUDA): serving `component_upload_bytes + idle_host`
    // is maxed against loading staging (`target_upload_peak_bytes`, `head_upload_peak_bytes`),
    // never stacked on top of the loading staging peak.
    let cuda_topo = recorded::rtx3090();
    let cuda_exec = executor(&cuda_topo, BackendName::Cuda);

    // 2a. Loading dominant: target_upload_peak=100, component_upload=10, idle_host=50
    // -> host peak = H + max(100, 10 + 50) = H + 100 (fits at H + 100, short at H + 99).
    let mut load_dom = fixture_charge(70, 100);
    load_dom.bounds.qualification_peak_bytes = 100;
    load_dom.bounds.component_upload_bytes = 10;
    load_dom.allocation_bytes = 100;
    load_dom.idle_class_demand = ClaimDemand {
        device: 20,
        shared: 50,
        ..Default::default()
    };
    let common_host = load_dom.host_bytes().unwrap();
    let base_split_dev = load_dom
        .store_demands(&cuda_topo, cuda_exec)
        .unwrap()
        .device_bytes();
    let load_dom_demands = load_dom
        .resident_store_demands(&cuda_topo, cuda_exec, true)
        .unwrap();
    let expected_load_host = common_host + 100;
    assert_eq!(
        load_dom_demands,
        StoreDemands::Split {
            device: base_split_dev,
            host: expected_load_host,
        },
        "loading-dominant split host peak must be H + max(100, 10 + 50) = H + 100"
    );

    // 2b. Serving dominant: target_upload_peak=100, component_upload=10, idle_host=120
    // -> host peak = H + max(100, 10 + 120) = H + 130 (fits at H + 130, short at H + 129).
    let mut serve_dom = load_dom;
    serve_dom.idle_class_demand.shared = 120;
    let serve_dom_demands = serve_dom
        .resident_store_demands(&cuda_topo, cuda_exec, true)
        .unwrap();
    let expected_serve_host = common_host + 130;
    assert_eq!(
        serve_dom_demands,
        StoreDemands::Split {
            device: base_split_dev,
            host: expected_serve_host,
        },
        "serving-dominant split host peak must be H + max(100, 10 + 120) = H + 130"
    );
    // Verify MemoryBudget fit/reject at exact host boundary and 1 byte short
    // under both loading-dominant and serving-dominant regimes.
    let fit_load = crate::MemoryBudget::fixed(base_split_dev, Some(expected_load_host)).fit_demands(load_dom_demands);
    let short_load = crate::MemoryBudget::fixed(base_split_dev, Some(expected_load_host - 1)).fit_demands(load_dom_demands);
    assert_eq!(fit_load.short, None, "loading-dominant split host fits at exact H + 100");
    assert_eq!(short_load.short, std::num::NonZeroU64::new(1), "loading-dominant split host rejects 1 byte short");
    assert_eq!(short_load.limiting, Some(DomainRole::Staging));

    let fit_serve = crate::MemoryBudget::fixed(base_split_dev, Some(expected_serve_host)).fit_demands(serve_dom_demands);
    let short_serve = crate::MemoryBudget::fixed(base_split_dev, Some(expected_serve_host - 1)).fit_demands(serve_dom_demands);
    assert_eq!(fit_serve.short, None, "serving-dominant split host fits at exact H + 130");
    assert_eq!(short_serve.short, std::num::NonZeroU64::new(1), "serving-dominant split host rejects 1 byte short");
    assert_eq!(short_serve.limiting, Some(DomainRole::Staging));
}

/// Phase-accurate auxiliary residency (`B2-Decode` XOR `B2-Vision`):
/// - On a constrained 6 GB discrete GPU (`6.05 GB` usable VRAM), a multimodal
///   drafted model where `target + head` and `target_floor + vision` each fit
///   individually while `target + head + vision` would overflow 6.05 GB MUST
///   report `Fits`, charge `head_park_host` in split host RAM, exclude lazy
///   `vision` from `startup_store_demands`, and expose `bank_growth_slack` /
///   `vision_only_slack` so elastic decode bank slots and `pass_room` recover
///   full decode-phase VRAM.
/// - On unified memory (where `head` cannot park to separate host RAM), the
///   exact transition peak is `min(coexist, swap_reimport)`.
#[test]
fn disjoint_decode_and_vision_phases_fit_tight_6gb_vram_and_recover_bank_slots() {
    let cuda_topo = recorded::rtx3090();
    let cuda_exec = executor(&cuda_topo, BackendName::Cuda);
    let metal_topo = recorded::m4_pro();
    let metal_exec = executor(&metal_topo, BackendName::Metal);

    let target_floor: u64 = 3_600_000_000;
    let deferred_bank: u64 = 200_000_000;
    let target_total = target_floor + deferred_bank; // 3.80 GB
    let head_bytes: u64 = 800_000_000; // 0.80 GB (DFlash2-class drafter)
    let vision_bytes: u64 = 900_000_000; // 0.90 GB (mmproj-BF16-class projector)
    let head_consts: u64 = 20_000_000;
    let vision_consts: u64 = 25_000_000;
    let prepared_target: u64 = 350_000_000;
    let prepared_all = prepared_target + head_consts + vision_consts;
    let state_slab: u64 = 500_000_000;
    let startup_state: u64 = 20_000_000;
    let target_upload: u64 = 250_000_000;
    let head_upload: u64 = 300_000_000;
    let vision_upload: u64 = 120_000_000;
    let budget_6gb: u64 = 6_050_000_000;

    // Coexistence would overflow the 6.05 GB VRAM budget.
    let coexistent = target_total + head_bytes + vision_bytes + prepared_all + state_slab + vision_upload;
    assert!(coexistent > budget_6gb, "sanity: coexistent {coexistent} > {budget_6gb}");

    let components = ComponentDemands {
        target: ClaimDemand { device: target_total, ..Default::default() },
        head: ClaimDemand { device: head_bytes, ..Default::default() },
        vision: ClaimDemand { device: vision_bytes, ..Default::default() },
        head_binding_constants: head_consts,
        vision_binding_constants: vision_consts,
        head_parkable: true,
    };
    let bounds = AssessmentMemoryBounds {
        graph_bytes: prepared_all - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 1_000_000_000,
        target_upload_peak_bytes: target_upload,
        target_staging_peak_bytes: target_upload,
        head_upload_peak_bytes: head_upload,
        component_upload_bytes: vision_upload,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes { at_most: 10_000_000, at_least: 10_000_000 },
        bound_graph_host_bytes: 5_000_000,
        drafter_graph_host_bytes: 2_000_000,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };
    let charge = AssessmentMemoryCharge::compose_components(
        components,
        bounds,
        state_slab,
        startup_state,
        0,
        deferred_bank,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();

    // Expected per-phase peaks on discrete GPU (head parks in host RAM during vision):
    // B1a (target_loading) = 3.60 + 0.35 + 0.02 + 0.25 = 4.22 GB
    // B1b (head_loading)   = 3.60 + 0.80 + 0.02 + 0.35 + 0.02 + 0.30 = 5.09 GB (bank still at floor)
    // B2-Decode            = 3.80 + 0.80 + 0.02 + 0.35 + 0.50 = 5.47 GB
    // B2-Vision (floor)    = 3.60 + 0.90 + 0.025 + 0.35 + 0.50 + 0.12 = 5.495 GB
    let expected_head_loading = target_floor + head_bytes + head_consts + prepared_target + startup_state + head_upload;
    let expected_decode = target_total + head_bytes + head_consts + prepared_target + state_slab;
    let expected_vision = target_floor + vision_bytes + vision_consts + prepared_target + state_slab + vision_upload;
    assert_eq!(expected_decode, 5_470_000_000);
    assert_eq!(expected_vision, 5_495_000_000);

    let split = charge.store_demands(&cuda_topo, cuda_exec).unwrap();
    let expected_host_common = charge.host_bytes().unwrap();
    let expected_split_host = expected_host_common + (vision_upload + head_bytes);
    assert_eq!(
        split,
        StoreDemands::Split {
            device: expected_vision,
            host: expected_split_host,
        },
        "discrete GPU maxes disjoint B2-Decode vs B2-Vision and budgets parked head in host RAM"
    );

    // Fits comfortably inside 6.05 GB VRAM + 32 GB host RAM.
    let fit = crate::MemoryBudget::fixed(budget_6gb, Some(32_000_000_000))
        .fit(&cuda_topo, cuda_exec, &charge)
        .unwrap();
    assert_eq!(fit.verdict, AssessmentFitVerdict::Fits);
    let breakdown = charge.breakdown(&fit.domains).unwrap();
    assert_eq!(
        breakdown.weights_bytes,
        (target_total + head_bytes).max(target_floor + vision_bytes),
        "breakdown reports peak phase weight demand without underflow"
    );
    assert_eq!(breakdown.context_bytes, state_slab);

    // Startup excludes lazy vision and state_slab.
    let startup = charge.startup_store_demands(&cuda_topo, cuda_exec).unwrap();
    assert_eq!(
        startup,
        StoreDemands::Split {
            device: expected_head_loading,
            host: expected_host_common + head_upload.max(target_upload),
        }
    );

    // Elastic bank growth slack and vision-only pass slack recover the 25 MB
    // by which lazy B2-Vision exceeds B2-Decode so decode bank slots grow to
    // the full decode-phase ceiling.
    assert_eq!(
        charge.bank_growth_slack(&cuda_topo, cuda_exec).unwrap(),
        expected_vision - expected_decode
    );
    assert_eq!(
        charge.vision_only_slack(&cuda_topo, cuda_exec).unwrap(),
        expected_vision - expected_decode
    );

    // Unified memory (Metal): head cannot park to a separate host store, so
    // `decode_reimport = min(coexist, swap_reimport)`.
    let expected_swap_reimport = target_floor + head_bytes + head_consts + prepared_target + state_slab + head_upload;
    let expected_coexist = expected_vision + head_bytes + head_consts;
    assert!(expected_swap_reimport < expected_coexist);
    let unified = charge.store_demands(&metal_topo, metal_exec).unwrap();
    assert_eq!(
        unified,
        StoreDemands::Unified {
            device: expected_swap_reimport,
            host: expected_host_common,
        },
        "unified memory uses swap_reimport when cheaper than coexisting head + vision"
    );
    assert_eq!(
        charge.bank_growth_slack(&metal_topo, metal_exec).unwrap(),
        expected_swap_reimport - expected_decode
    );

    // When `head_upload_peak` exceeds `vision + vision_consts + vision_upload`,
    // keeping head resident (`coexist`) is strictly cheaper than unload+reimport,
    // and `min(coexist, swap_reimport)` selects `coexist`.
    let huge_head_upload = AssessmentMemoryCharge::compose_components(
        components,
        AssessmentMemoryBounds {
            head_upload_peak_bytes: 1_500_000_000,
            ..bounds
        },
        state_slab,
        startup_state,
        0,
        deferred_bank,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    let unified_coexist = huge_head_upload.store_demands(&metal_topo, metal_exec).unwrap();
    // On unified, head_loading (B1b) is at target_floor + head + head_consts + prepared_target + startup_state + 1.5GB = 6.29 GB,
    // while coexist is 6.315 GB and swap_reimport would be 6.77 GB (> both!).
    let expected_b1b = target_floor + head_bytes + head_consts + prepared_target + startup_state + 1_500_000_000;
    assert_eq!(
        unified_coexist.device_bytes(),
        expected_b1b.max(expected_coexist),
        "unified memory never overcharges swap_reimport above coexist"
    );
}

/// `replayed_stranded_bytes` and `DeviceProcessBytes::derive` replay mutually
/// exclusive Decode (`0,1,3,4`) and Vision (`0,2,3,5`) allocation streams
/// separately and take `max`, rather than stacking head and vision allocations
/// into the same block-packing stream.
#[test]
fn device_process_bytes_replays_decode_and_vision_streams_disjointly() {
    let mib = 1u64 << 20;
    // Distinct owners on CUDA's 2 MiB granules each pay 1 MiB of unavoidable
    // shared-block granularity tail:
    // - Decode stream (`0, 1, 3, 4`): 4 * 1 MiB = 4 MiB
    // - Vision stream (`0, 2, 3, 5`): 4 * 1 MiB = 4 MiB
    // - Combined (all 6 distinct owners if stacked): 6 * 1 MiB = 6 MiB
    let combined = [
        (0usize, mib),
        (1, mib),
        (2, mib),
        (3, mib),
        (4, mib),
        (5, mib),
    ];
    let decode_only = [(0usize, mib), (1, mib), (3, mib), (4, mib)];
    let six_coexisting = [(0usize, mib), (1, mib), (3, mib), (4, mib), (6, mib), (7, mib)];

    let disjoint = replayed_stranded_bytes(BackendName::Cuda, combined, None).unwrap();
    let single_phase = replayed_stranded_bytes(BackendName::Cuda, decode_only, None).unwrap();
    let stacked_six = replayed_stranded_bytes(BackendName::Cuda, six_coexisting, None).unwrap();
    assert_eq!(disjoint, 4 * mib);
    assert_eq!(
        disjoint, single_phase,
        "disjoint head (owners 1,4) and vision (owners 2,5) must replay in separate streams"
    );
    assert_eq!(stacked_six, 6 * mib);
    assert!(disjoint < stacked_six);

    // Also verify `DeviceProcessBytes::derive` on CUDA where stranded tails
    // exceed the spare-block allowance (`33 MiB + 1` strands `1 MiB - 1` each).
    let granule_alloc = 33 * mib + 1;
    let many_disjoint: Vec<(usize, u64)> = (0..1000)
        .flat_map(|_| [(0usize, granule_alloc), (1, granule_alloc), (2, granule_alloc)])
        .collect();
    let many_decode: Vec<(usize, u64)> = (0..1000)
        .flat_map(|_| [(0usize, granule_alloc), (1, granule_alloc)])
        .collect();
    let many_stacked: Vec<(usize, u64)> = (0..1000)
        .flat_map(|_| [(0usize, granule_alloc), (0, granule_alloc), (0, granule_alloc)])
        .collect();
    let proc_disjoint = DeviceProcessBytes::derive(BackendName::Cuda, 0, many_disjoint, None).unwrap();
    let proc_decode = DeviceProcessBytes::derive(BackendName::Cuda, 0, many_decode, None).unwrap();
    let proc_stacked = DeviceProcessBytes::derive(BackendName::Cuda, 0, many_stacked, None).unwrap();
    assert_eq!(proc_disjoint.slack, proc_decode.slack);
    assert!(
        proc_disjoint.slack < proc_stacked.slack,
        "DeviceProcessBytes::derive slack ({}) must not stack head+vision tails ({})",
        proc_disjoint.slack,
        proc_stacked.slack
    );
}

/// When the shared startup execution workspace arena (e.g., 494 MB for large
/// vocab readout) already covers the target family's elastic prefill workspace
/// (e.g., 383 MB), `AssessmentGraphResourceBounds::idle_class_demand` must not
/// charge a redundant second prefill arena. When the prefill arena exceeds the
/// shared startup arena, it must be charged in full.
#[test]
fn idle_class_demand_deducts_prefill_arena_covered_by_shared_startup_arena() {
    let target_floor_ws = 16 << 20;
    let prefill_ws = 383_313_408u64;
    let readout_ws_covering = 494_592_000u64;
    let readout_ws_smaller = 64 << 20;
    let pass = crate::PassLaunches::FLOOR;

    let make_charge = |workspace_bytes: u64, activations: usize| NativeGraphCharge {
        workspace_bytes,
        sync_bytes: 0,
        output_bytes: 0,
        upload_regions: Vec::new(),
        mirrors_upload: false,
        activations,
        output_slots: 0,
        committed_bytes: 0,
        graphs: seismic::LaunchGraphs::default(),
    };
    let make_bounds = |readout_ws: u64| AssessmentGraphResourceBounds {
        target: TargetGraphBounds {
            charge: make_charge(target_floor_ws, 1),
            sealed: crate::PlannedSealedGraphs::default(),
            binding_constant_bytes: 0,
            binding_constant_allocations: Vec::new(),
            group_demand: crate::planning::ByPass::of(pass, |_| {
                Ok::<_, String>(ClaimDemand {
                    device: prefill_ws,
                    ..Default::default()
                })
            })
            .unwrap(),
            group_largest_allocation: crate::planning::ByPass::of(pass, |_| Ok::<_, String>(0u64))
                .unwrap(),
            prefill_arena: crate::planning::ByPass::of(pass, |_| Ok::<_, String>(prefill_ws))
                .unwrap(),
            census: Default::default(),
        },
        readout: make_charge(readout_ws, 1),
        head: None,
        vision: None,
        vision_single_class_recorded: seismic::GraphCensus::default(),
        state: make_charge(4 << 20, 1),
        binding_constant_bytes: 0,
        binding_constant_allocations: Vec::new(),
        total_bytes: readout_ws.max(target_floor_ws),
        recorded_graphs: seismic::GraphCensus::default(),
        sealed_state_graphs: seismic::HostHeap::default(),
        drafter_graph_host_bytes: 0,
        readout_census: Default::default(),
        draft_census: None,
        other_kernels: Default::default(),
        drafter_kernels: Default::default(),
        drafter_chunk_div: 1,
        vision_binding_constant_bytes: 0,
        state_kernels: Default::default(),
        state_bank_capacity: None,
    };

    let limits = crate::planning::fixtures::LIMITS;
    let load = ModelLoadPlan::from_vision(Vec::new());

    // Shared startup arena (494 MB) >= prefill workspace (383 MB) => 0 extra.
    let covered = make_bounds(readout_ws_covering);
    let demand_covered = covered
        .idle_class_demand(pass, limits, &load, true, seismic::GraphCost::None)
        .unwrap();
    assert_eq!(
        demand_covered.device, 0,
        "prefill_arena ({prefill_ws}) <= shared arena ({readout_ws_covering}) must demand 0 extra device bytes"
    );

    // Shared startup arena (64 MB) < prefill workspace (383 MB) => full 383 MB.
    let uncovered = make_bounds(readout_ws_smaller);
    let demand_uncovered = uncovered
        .idle_class_demand(pass, limits, &load, true, seismic::GraphCost::None)
        .unwrap();
    assert_eq!(
        demand_uncovered.device, prefill_ws,
        "prefill_arena ({prefill_ws}) > shared arena ({readout_ws_smaller}) must demand full prefill_arena"
    );

    // Context-resolved bounds: a native 262K prefill arena (1.23 GB) exceeds
    // the 494 MB shared startup arena, while a 64K context bound (383 MB <=
    // 494 MB) reduces demand to 0 and a 128K context bound (664 MB > 494 MB)
    // charges exactly 664 MB.
    let native_262k_ws = 1_227_442_688u64;
    let ctx_128k_ws = 664_000_000u64;
    let make_ctx_bounds = |arena: u64| {
        let mut bounds = make_bounds(readout_ws_covering);
        bounds.target.prefill_arena =
            crate::planning::ByPass::of(pass, |_| Ok::<_, String>(arena)).unwrap();
        bounds.target.group_demand = crate::planning::ByPass::of(pass, |_| {
            Ok::<_, String>(ClaimDemand {
                device: arena,
                ..Default::default()
            })
        })
        .unwrap();
        bounds
    };
    assert_eq!(
        make_ctx_bounds(native_262k_ws)
            .idle_class_demand(pass, limits, &load, true, seismic::GraphCost::None)
            .unwrap()
            .device,
        native_262k_ws
    );
    assert_eq!(
        make_ctx_bounds(prefill_ws)
            .idle_class_demand(pass, limits, &load, true, seismic::GraphCost::None)
            .unwrap()
            .device,
        0,
        "64K prefill_arena ({prefill_ws}) <= shared arena ({readout_ws_covering}) must demand 0"
    );
    assert_eq!(
        make_ctx_bounds(ctx_128k_ws)
            .idle_class_demand(pass, limits, &load, true, seismic::GraphCost::None)
            .unwrap()
            .device,
        ctx_128k_ws,
        "128K prefill_arena ({ctx_128k_ws}) > shared arena ({readout_ws_covering}) must demand exact arena"
    );
}

/// Whole-resident admission (`MemoryBudget::fit_resident`) must price non-zero
/// `idle_class_demand` even at `places == 1` (e.g. a 1-place elastic prefill
/// arena exceeding the shared startup arena) so assessment never admits a
/// context limit whose 1-place prefill would 503.
#[test]
fn fit_resident_prices_nonzero_one_place_idle_class_demand() {
    let cuda_topo = recorded::rtx3090();
    let cuda_exec = executor(&cuda_topo, BackendName::Cuda);
    let base_serving = 6_400_000_000u64;
    let one_place_prefill = 400_000_000u64;
    let mut charge = fixture_charge(base_serving, 0);
    charge.state_bytes = 1_800_000_000;
    charge.startup_state_bytes = 200_000_000;
    charge.bounds.graph_bytes = 600_000_000;
    charge.bounds.recorded_graph_bytes = 250_000_000;
    charge.bounds.qualification_peak_bytes = 500_000_000;
    charge.bounds.target_upload_peak_bytes = 500_000_000;
    charge.weight_demand = ClaimDemand {
        device: 3_750_000_000,
        ..Default::default()
    };
    charge.idle_class_demand = ClaimDemand {
        device: one_place_prefill,
        ..Default::default()
    };
    charge.held_pass = crate::PassLaunches::FLOOR;
    charge.largest_single_allocation_bytes = 1_000_000_000;

    // Budget of 6.6 GB fits base_serving (6.4 GB) without idle, but does NOT
    // fit base_serving + 1-place prefill (6.8 GB).
    let tight = crate::planning::MemoryBudget::fixed(6_600_000_000, Some(32_000_000_000));
    assert!(
        matches!(
            tight.fit(&cuda_topo, cuda_exec, &charge).unwrap().verdict,
            AssessmentFitVerdict::Fits
        ),
        "setup: base serving alone fits 6.6 GB"
    );
    assert!(
        matches!(
            tight.fit_resident(&cuda_topo, cuda_exec, &charge).unwrap().verdict,
            AssessmentFitVerdict::DoesNotFit { .. }
        ),
        "fit_resident must refuse when 1-place idle_class_demand pushes serving past budget"
    );

    // Budget of 6.9 GB fits base_serving + 1-place prefill (6.8 GB).
    let roomy = crate::planning::MemoryBudget::fixed(6_900_000_000, Some(32_000_000_000));
    assert!(
        matches!(
            roomy.fit_resident(&cuda_topo, cuda_exec, &charge).unwrap().verdict,
            AssessmentFitVerdict::Fits
        ),
        "fit_resident must admit when budget covers serving + 1-place idle_class_demand"
    );
}

/// Regression for BUG-057 (32 GB Apple Silicon M2 Pro, `qwen4-35b-a3b:gguf:nvfp4`):
/// On unified-memory Metal (`unified_host_ram.is_some()`), `for_streamable_whole()`
/// must enforce the combined unified demand (`device + host`) against the live
/// wired/immediate budget rather than omitting `host` and over-admitting `Resident`
/// when `device <= budget_available < device + host`. When `budget_available`
/// genuinely covers `device + host`, `Resident` is admitted cleanly. Discrete
/// CUDA/Vulkan split stores remain unaffected.
#[test]
fn bug057_unified_metal_streamable_whole_charges_host_bytes_against_budget_and_preserves_discrete_split() {
    use crate::MemoryBudget;

    let metal_topo = recorded::m4_pro();
    let metal_exec = executor(&metal_topo, BackendName::Metal);
    let rtx_topo = recorded::rtx3090();
    let rtx_cuda = executor(&rtx_topo, BackendName::Cuda);
    let rtx_vulkan = executor(&rtx_topo, BackendName::Vulkan);

    // Exact BUG-057 resident_terms from 32 GB M2 Pro (`qwen4-35b-a3b:gguf:nvfp4`, repeat:4k):
    //   budget_available = 22,153,396,223
    //   weights          = 21,195,405,912 (20,726,221,264 in device storage, 469,184,648 shared)
    //   state            =    523,533,984 (startup_state = 222,985,888)
    //   graph pools      =    176,599,140
    //   target import    =    540,344,320
    //   host             =    549,509,005
    //   device peak      = 22,135,335,264
    //   allocation       = 22,684,844,269
    const BUDGET_AVAILABLE: u64 = 22_153_396_223;
    const WEIGHTS_DEVICE: u64 = 20_726_221_264;
    const WEIGHTS_SHARED: u64 = 469_184_648;
    const STATE_BYTES: u64 = 523_533_984;
    const STARTUP_STATE_BYTES: u64 = 222_985_888;
    const GRAPH_POOLS: u64 = 176_599_140;
    const TARGET_IMPORT: u64 = 540_344_320;
    const HOST_BYTES: u64 = 549_509_005;

    let weight_demand = ClaimDemand {
        device: WEIGHTS_DEVICE,
        shared: WEIGHTS_SHARED,
        ..ClaimDemand::default()
    };
    let bounds = AssessmentMemoryBounds {
        graph_bytes: GRAPH_POOLS,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 512 << 20,
        target_upload_peak_bytes: TARGET_IMPORT,
        target_staging_peak_bytes: TARGET_IMPORT,
        head_upload_peak_bytes: 0,
        component_upload_bytes: 0,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes {
            at_most: 30_000_000,
            at_least: 30_000_000,
        },
        bound_graph_host_bytes: 15_000_000,
        drafter_graph_host_bytes: 0,
        host_process: HostProcessBytes {
            runtime: 80_992_000,
            vocabulary: 151_971_840,
            programs: HOST_BYTES - 30_000_000 - 15_000_000 - 80_992_000 - 151_971_840,
            vision: 0,
            kernels: 50,
        },
        device_process: NO_DEVICE_PROCESS,
    };
    let charge = AssessmentMemoryCharge::compose(
        weight_demand.checked_bytes().unwrap(),
        weight_demand,
        bounds,
        STATE_BYTES,
        STARTUP_STATE_BYTES,
        0,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    let expected_device = WEIGHTS_DEVICE
        + WEIGHTS_SHARED
        + GRAPH_POOLS
        + AttestedPrograms::DEVICE_BYTES
        + STARTUP_STATE_BYTES
        + TARGET_IMPORT;
    let expected_total = expected_device + HOST_BYTES;
    assert_eq!(expected_device, 22_135_335_264);
    assert_eq!(expected_total, 22_684_844_269);
    let metal_demands = charge.store_demands(&metal_topo, metal_exec).unwrap();
    assert_eq!(
        metal_demands,
        StoreDemands::Unified {
            device: expected_device,
            host: HOST_BYTES,
        }
    );
    let metal_startup = charge.startup_store_demands(&metal_topo, metal_exec).unwrap();
    assert_eq!(metal_startup, metal_demands);

    // 1. Unified Metal with wired ceiling = 22.15 GB and ample 28 GB physical host RAM:
    //    `device` alone fits by 18 MiB, but `device + host` exceeds `budget_available`
    //    by 531.4 MB. `for_streamable_whole()` MUST reject `Resident` (even after
    //    `credit_own_host_footprint`) so the planner falls back to `Streamed`.
    let m2_pro_budget = MemoryBudget::fixed(BUDGET_AVAILABLE, None)
        .with_unified_host_ram(28 << 30)
        .credit_own_host_footprint(600 << 20);
    let whole_budget = m2_pro_budget.for_streamable_whole();
    let fit = whole_budget.fit_demands(metal_demands);
    assert_eq!(fit.available, BUDGET_AVAILABLE);
    assert_eq!(fit.needed, expected_total);
    assert_eq!(
        fit.short,
        NonZeroU64::new(expected_total - BUDGET_AVAILABLE),
        "streamable-whole Metal budget must include host bytes and reject Resident by exact shortfall"
    );
    assert_eq!(
        whole_budget.fit(&metal_topo, metal_exec, &charge).unwrap().verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: metal_topo.host_ram().id(),
            deficit_bytes: NonZeroU64::new(expected_total - BUDGET_AVAILABLE).unwrap(),
        }
    );
    let startup_fit = whole_budget.fit_demands(metal_startup);
    assert_eq!(
        startup_fit.short,
        NonZeroU64::new(expected_total - BUDGET_AVAILABLE),
        "startup peak must also reject Resident when device + host exceeds budget_available"
    );

    // 2. When `budget_available` genuinely covers ALL unified-memory terms
    //    (`device + host`), `for_streamable_whole()` admits `Resident` cleanly.
    let roomy_budget = MemoryBudget::fixed(expected_total, None)
        .with_unified_host_ram(28 << 30)
        .for_streamable_whole();
    let roomy_fit = roomy_budget.fit_demands(metal_demands);
    assert_eq!(roomy_fit.short, None);
    assert_eq!(roomy_fit.needed, expected_total);
    assert_eq!(
        roomy_budget.fit(&metal_topo, metal_exec, &charge).unwrap().verdict,
        AssessmentFitVerdict::Fits
    );

    // 3. Discrete CUDA & Vulkan control: `host` RAM is a separate pool from VRAM,
    //    so `for_streamable_whole()` must NOT charge host bytes against VRAM.
    for exec in [rtx_cuda, rtx_vulkan] {
        let split_demands = charge.store_demands(&rtx_topo, exec).unwrap();
        let StoreDemands::Split { device, host } = split_demands else {
            panic!("discrete {exec:?} must produce Split demands");
        };
        assert!(device <= BUDGET_AVAILABLE);
        assert!(host >= HOST_BYTES);
        let discrete = MemoryBudget::fixed(BUDGET_AVAILABLE, Some(host)).for_streamable_whole();
        let split_fit = discrete.fit_demands(split_demands);
        assert_eq!(
            split_fit.short, None,
            "discrete {exec:?} with sufficient separate Host RAM must admit cleanly"
        );
        let short_host = MemoryBudget::fixed(BUDGET_AVAILABLE, Some(host - 1)).for_streamable_whole();
        let short_fit = short_host.fit_demands(split_demands);
        assert_eq!(short_fit.short, NonZeroU64::new(1));
        assert_eq!(short_fit.limiting, Some(DomainRole::Staging));
    }
}

/// `credit_own_host_footprint` must cap its credit to the subset of
/// `HostProcessBytes` that can already be resident at the current load phase
/// (`runtime + vocabulary` before `prepare_programs`, plus `programs` after
/// `credit_prepared_host_footprint`), never erasing post-open allocations
/// (`programs`, sealed/bound graphs, host tables) or fabricating phantom
/// device room on unwired UMA.
#[test]
fn credit_own_host_footprint_bounds_credit_to_already_resident_process_baseline() {
    use crate::MemoryBudget;

    let metal_topo = recorded::m4_pro();
    let metal_exec = executor(&metal_topo, BackendName::Metal);
    let gb10_topo = recorded::gb10();
    let gb10_cuda = executor(&gb10_topo, BackendName::Cuda);

    let device_bytes = 20_000_000_000u64;
    let runtime = 80_000_000u64;
    let vocabulary = 120_000_000u64;
    let programs = 300_000_000u64;
    let sealed = 50_000_000u64;
    let bound = 25_000_000u64;
    let host_total = runtime + vocabulary + programs + sealed + bound;

    let mut charge = fixture_charge(device_bytes, 0);
    charge.bounds.sealed_graph_host_bytes = SealedGraphHostBytes {
        at_most: sealed,
        at_least: sealed,
    };
    charge.bounds.bound_graph_host_bytes = bound;
    charge.bounds.host_process = HostProcessBytes {
        runtime,
        vocabulary,
        programs,
        vision: 0,
        kernels: 55,
    };

    // Unwired UMA (`gb10` CUDA): live host RAM room = `device_bytes + 400 MB`.
    // Post-open host growth before `prepare_programs` is `programs + sealed + bound = 375 MB`,
    // plus `runtime + vocabulary = 200 MB` already resident.
    // Even if the harness process holds 1 GB of untracked RSS (`own_untracked = 1 GB`),
    // credit before `prepare_programs` is capped at `runtime + vocabulary = 200 MB`,
    // so `device + host` (`device_bytes + 575 MB`) fits `device_bytes + 400 MB + 200 MB = +600 MB`,
    // whereas with only `device_bytes + 350 MB` live room (short of `375 MB` post-open growth),
    // it MUST refuse by 25 MB instead of erasing `programs + sealed + bound`!
    let uma_short = MemoryBudget::fixed(device_bytes + 350_000_000, None)
        .credit_own_host_footprint(1_000_000_000);
    // Keep capacity above available so the cap test isolates the baseline bound rather than capacity clamping.
    let mut uma_short = uma_short;
    uma_short.device.capacity = device_bytes + 2_000_000_000;
    assert_eq!(
        uma_short.fit(&gb10_topo, gb10_cuda, &charge).unwrap().verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: gb10_topo.host_ram().id(),
            deficit_bytes: NonZeroU64::new(25_000_000).unwrap(),
        },
        "pre-prepare credit must never erase not-yet-allocated programs/sealed/bound host bytes"
    );
    // Once `prepare_programs` has run (`credit_prepared_host_footprint`), `programs` is
    // already resident so only `sealed + bound = 75 MB` remains unallocated -> fits!
    let mut uma_prepared = MemoryBudget::fixed(device_bytes + 350_000_000, None)
        .credit_prepared_host_footprint(1_000_000_000);
    uma_prepared.device.capacity = device_bytes + 2_000_000_000;
    assert_eq!(
        uma_prepared.fit(&gb10_topo, gb10_cuda, &charge).unwrap().verdict,
        AssessmentFitVerdict::Fits
    );

    // Wired Metal (`m4_pro`): `unified_host_ram` enforces the exact same cap on
    // `host_room` without ever altering the Metal wired ceiling (`device.available`).
    let mut metal_short = MemoryBudget::fixed(device_bytes + 500_000_000, None)
        .with_unified_host_ram(device_bytes + 350_000_000)
        .credit_own_host_footprint(1_000_000_000);
    metal_short.unified_host_ram.as_mut().unwrap().capacity = device_bytes + 2_000_000_000;
    assert_eq!(
        metal_short.fit(&metal_topo, metal_exec, &charge).unwrap().verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: metal_topo.host_ram().id(),
            deficit_bytes: NonZeroU64::new(25_000_000).unwrap(),
        }
    );
    // And with only `sealed + bound - 1` remaining after `prepare_programs`, still refuses by 1 byte.
    let mut metal_prepared_short = MemoryBudget::fixed(device_bytes + 500_000_000, None)
        .with_unified_host_ram(device_bytes + sealed + bound - 1)
        .credit_prepared_host_footprint(1_000_000_000);
    metal_prepared_short.unified_host_ram.as_mut().unwrap().capacity = device_bytes + 2_000_000_000;
    assert_eq!(
        metal_prepared_short.fit(&metal_topo, metal_exec, &charge).unwrap().verdict,
        AssessmentFitVerdict::DoesNotFit {
            limiting: metal_topo.host_ram().id(),
            deficit_bytes: NonZeroU64::new(1).unwrap(),
        },
        "even post-prepare credit must never erase not-yet-allocated sealed/bound graphs (total host {host_total})"
    );
}

/// Regression for #416: `Phase B2-Vision` must price the max-class vision graph
/// execution storage (`workspace + sync + output + upload_regions + recorded`)
/// alongside lazy vision weight upload (`max(component_upload_bytes,
/// vision_runtime_graph)`) on both unified (Metal) and split (CUDA) topologies.
#[test]
fn phase_b2_vision_prices_max_of_upload_and_runtime_graph_storage() {
    let cuda_topo = recorded::rtx3090();
    let cuda_exec = executor(&cuda_topo, BackendName::Cuda);
    let metal_topo = recorded::m4_pro();
    let metal_exec = executor(&metal_topo, BackendName::Metal);

    let target_total = 3_800_000_000u64;
    let deferred_bank = 200_000_000u64;
    let target_floor = target_total - deferred_bank;
    let head_bytes = 800_000_000u64;
    let vision_bytes = 900_000_000u64;
    let prepared_target = 350_000_000u64;
    let state_slab = 500_000_000u64;
    let startup_state = 20_000_000u64;
    let vision_upload = 120_000_000u64;
    let runtime_device = 400_000_000u64;
    let runtime_upload = 150_000_000u64;
    let runtime_recorded_upload = 30_000_000u64;

    let components = ComponentDemands {
        target: ClaimDemand { device: target_total, ..Default::default() },
        head: ClaimDemand { device: head_bytes, ..Default::default() },
        vision: ClaimDemand { device: vision_bytes, ..Default::default() },
        head_binding_constants: 0,
        vision_binding_constants: 0,
        head_parkable: true,
    };
    let vision_runtime = VisionGraphRuntimeBounds {
        device_bytes: runtime_device,
        upload_region_bytes: runtime_upload,
        recorded_upload_bytes: runtime_recorded_upload,
    };
    let bounds = AssessmentMemoryBounds {
        graph_bytes: prepared_target - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 1_000_000_000,
        target_upload_peak_bytes: 100_000_000,
        target_staging_peak_bytes: 100_000_000,
        head_upload_peak_bytes: 100_000_000,
        component_upload_bytes: vision_upload,
        vision_runtime_graph: vision_runtime,
        sealed_graph_host_bytes: SealedGraphHostBytes { at_most: 0, at_least: 0 },
        bound_graph_host_bytes: 0,
        drafter_graph_host_bytes: 0,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };
    let charge = AssessmentMemoryCharge::compose_components(
        components,
        bounds,
        state_slab,
        startup_state,
        0,
        deferred_bank,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();

    // Unified Metal: upload regions and recorded uploads are in the unified store
    // (total = 400 + 150 + 30 = 580 MB > 120 MB component upload).
    let expected_unified_vision =
        target_floor + vision_bytes + prepared_target + state_slab + vision_runtime.total_bytes().unwrap();
    let unified = charge.store_demands(&metal_topo, metal_exec).unwrap();
    assert_eq!(
        unified.device_bytes(),
        expected_unified_vision,
        "unified Phase B2-Vision must price vision runtime graph storage when it exceeds component_upload_bytes"
    );

    // Split CUDA: device takes workspace+sync+output+upload_regions (550 MB > 120 MB);
    // host staging takes max(component_upload=120 MB, mirrored upload_regions+recorded_upload=180 MB)
    // plus parked head_bytes.
    let (split_runtime_dev, split_runtime_host) = vision_runtime.placed(&cuda_topo, cuda_exec).unwrap();
    assert_eq!(split_runtime_dev, runtime_device + runtime_upload);
    assert_eq!(split_runtime_host, runtime_upload + runtime_recorded_upload);
    let expected_split_vision_dev =
        target_floor + vision_bytes + prepared_target + state_slab + split_runtime_dev;
    let expected_split_host = head_bytes + split_runtime_host;
    assert_eq!(
        charge.store_demands(&cuda_topo, cuda_exec).unwrap(),
        StoreDemands::Split {
            device: expected_split_vision_dev,
            host: expected_split_host,
        },
        "split Phase B2-Vision must price device runtime graph storage and mirrored host upload regions"
    );

    // When component_upload_bytes exceeds runtime graph storage, upload still dominates (disjoint phases).
    let huge_upload = 900_000_000u64;
    let upload_dominated = AssessmentMemoryCharge::compose_components(
        components,
        AssessmentMemoryBounds {
            component_upload_bytes: huge_upload,
            ..bounds
        },
        state_slab,
        startup_state,
        0,
        deferred_bank,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    assert_eq!(
        upload_dominated.store_demands(&metal_topo, metal_exec).unwrap().device_bytes(),
        target_floor + vision_bytes + prepared_target + state_slab + huge_upload,
        "Phase B2-Vision takes max(upload, runtime_graph), never stacking disjoint upload and execution"
    );

    // Also verify AssessmentHeaderBounds::with_graph_resource_bound wires vision_runtime_graph.
    let pass = crate::PassLaunches::FLOOR;
    let empty_charge = NativeGraphCharge {
        workspace_bytes: 0,
        sync_bytes: 0,
        output_bytes: 0,
        upload_regions: Vec::new(),
        mirrors_upload: false,
        activations: 1,
        output_slots: 0,
        committed_bytes: 0,
        graphs: seismic::LaunchGraphs::default(),
    };
    let vision_charge = NativeGraphCharge {
        workspace_bytes: 300_000_000,
        sync_bytes: 16_000,
        output_bytes: 24_000_000,
        upload_regions: vec![8_000_000, 4_000_000],
        mirrors_upload: true,
        activations: 0,
        output_slots: 0,
        committed_bytes: 0,
        graphs: seismic::LaunchGraphs::default(),
    };
    let graph_bounds = AssessmentGraphResourceBounds {
        target: TargetGraphBounds {
            charge: empty_charge.clone(),
            sealed: crate::PlannedSealedGraphs::default(),
            binding_constant_bytes: 0,
            binding_constant_allocations: Vec::new(),
            group_demand: crate::planning::ByPass::of(pass, |_| Ok::<_, String>(ClaimDemand::default())).unwrap(),
            group_largest_allocation: crate::planning::ByPass::of(pass, |_| Ok::<_, String>(0u64)).unwrap(),
            prefill_arena: crate::planning::ByPass::of(pass, |_| Ok::<_, String>(0u64)).unwrap(),
            census: Default::default(),
        },
        readout: empty_charge.clone(),
        head: None,
        vision: Some(vision_charge),
        vision_single_class_recorded: seismic::GraphCensus::default(),
        state: empty_charge,
        binding_constant_bytes: 0,
        binding_constant_allocations: Vec::new(),
        total_bytes: 0,
        recorded_graphs: seismic::GraphCensus::default(),
        sealed_state_graphs: seismic::HostHeap::default(),
        drafter_graph_host_bytes: 0,
        readout_census: Default::default(),
        draft_census: None,
        other_kernels: Default::default(),
        drafter_kernels: Default::default(),
        drafter_chunk_div: 1,
        vision_binding_constant_bytes: 0,
        state_kernels: Default::default(),
        state_bank_capacity: None,
    };
    let header = AssessmentHeaderBounds {
        qualification_peak_bytes: 0,
        target_upload_peak_bytes: 0,
        target_staging_peak_bytes: 0,
        head_upload_peak_bytes: 0,
        component_upload_bytes: 50_000_000,
    };
    let derived = header
        .with_graph_resource_bound(&graph_bounds, seismic::GraphCost::None, NO_HOST_PROCESS, NO_DEVICE_PROCESS)
        .unwrap();
    assert_eq!(
        derived.vision_runtime_graph,
        VisionGraphRuntimeBounds {
            device_bytes: 300_000_000 + 16_000 + 24_000_000,
            upload_region_bytes: 12_000_000,
            recorded_upload_bytes: 0,
        }
    );
}

#[test]
fn short_context_decode_steady_bytes_strips_unallocated_kv_and_adds_extra_bank_bytes() {
    let weight_demand = ClaimDemand {
        device: 10 * GIB,
        host: 6 * GIB,
        ..ClaimDemand::default()
    };
    let bounds = AssessmentMemoryBounds {
        graph_bytes: 2 * GIB - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 4 * GIB,
        target_upload_peak_bytes: 256 << 20,
        target_staging_peak_bytes: 256 << 20,
        head_upload_peak_bytes: 0,
        component_upload_bytes: 0,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes {
            at_most: 0,
            at_least: 0,
        },
        bound_graph_host_bytes: 0,
        drafter_graph_host_bytes: 0,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };
    let full_state = 4 * GIB;
    let startup_state = 512 << 20;
    let extra_bank = 3 * GIB;
    let charge = AssessmentMemoryCharge::compose(
        weight_demand.checked_bytes().unwrap(),
        weight_demand,
        bounds,
        full_state,
        startup_state,
        0,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();

    // Split discrete GPU (RTX 3090): device steady = 10 GiB weights + 2 GiB
    // prepared + 512 MiB startup_state + 3 GiB extra_bank (unallocated KV
    // stripped, host weights excluded).
    let split_topology = recorded::rtx3090();
    let split_executor = executor(&split_topology, BackendName::Cuda);
    assert_eq!(
        charge
            .short_context_decode_steady_bytes(extra_bank, &split_topology, split_executor)
            .unwrap(),
        10 * GIB + 2 * GIB + startup_state + extra_bank
    );

    // Unified memory (Apple M4 Pro): both device and host weights share the
    // allocation store, so short-context steady = 16 GiB weights + 2 GiB
    // prepared + 512 MiB startup_state + 3 GiB extra_bank.
    let uma_topology = recorded::m4_pro();
    let uma_executor = executor(&uma_topology, BackendName::Metal);
    assert_eq!(
        charge
            .short_context_decode_steady_bytes(extra_bank, &uma_topology, uma_executor)
            .unwrap(),
        16 * GIB + 2 * GIB + startup_state + extra_bank
    );
}

/// Issue #828: when front-loading an oversized weight (`output.weight` = 756 MB)
/// shrinks `target_upload_peak_bytes` (51 MB) below `target_staging_peak_bytes`
/// (756 MB), split discrete GPUs charge only `target_upload_peak_bytes` on
/// device VRAM while still charging the full `target_staging_peak_bytes` on
/// host RAM staging.
#[test]
fn front_loaded_target_upload_charges_tail_on_device_and_full_staging_on_host() {
    const MIB: u64 = 1 << 20;
    let target_weights = 11 * GIB;
    let tail_upload = 51 * MIB;
    let front_staging = 756 * MIB;
    let prepared = 700 * MIB;
    let state_32k = 210 * MIB;
    let startup_state = 16 * MIB;
    let host_table = 756 * MIB;

    let components = ComponentDemands::target_only(ClaimDemand {
        device: target_weights,
        ..ClaimDemand::default()
    });
    let bounds = AssessmentMemoryBounds {
        graph_bytes: prepared - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 128 * MIB,
        target_upload_peak_bytes: tail_upload,
        target_staging_peak_bytes: front_staging,
        head_upload_peak_bytes: 0,
        component_upload_bytes: 0,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes {
            at_most: 0,
            at_least: 0,
        },
        bound_graph_host_bytes: 0,
        drafter_graph_host_bytes: 0,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };
    let charge = AssessmentMemoryCharge::compose_components(
        components,
        bounds,
        state_32k,
        startup_state,
        host_table,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();

    let split_topology = recorded::rtx3090();
    let split_executor = executor(&split_topology, BackendName::Cuda);
    let demands = charge.store_demands(&split_topology, split_executor).unwrap();
    // Device peak = max(target_loading = 11 GiB + 700 MiB + 16 MiB + 51 MiB,
    //                   decode_steady  = 11 GiB + 700 MiB + 210 MiB)
    //             = 11 GiB + 700 MiB + 210 MiB (no 756 MiB upload spike on GPU!).
    assert_eq!(demands.device_bytes(), target_weights + prepared + state_32k);
    // Host peak = host_table (756 MiB) + full front_staging (756 MiB).
    assert_eq!(demands.host_store_bytes(), Some(host_table + front_staging));

    let startup = charge
        .startup_store_demands(&split_topology, split_executor)
        .unwrap();
    assert_eq!(
        startup.device_bytes(),
        target_weights + prepared + startup_state + tail_upload
    );
    assert_eq!(startup.host_store_bytes(), Some(host_table + front_staging));
}

#[test]
fn synthetic_split_store_demands_with_idle_includes_target_staging_peak_bytes() {
    const MIB: u64 = 1 << 20;
    let cuda_topo = recorded::rtx3090();
    let cuda_exec = executor(&cuda_topo, BackendName::Cuda);

    let mut charge = fixture_charge(70 * MIB, 51 * MIB);
    charge.bounds.qualification_peak_bytes = 100 * MIB;
    charge.bounds.target_upload_peak_bytes = 51 * MIB;
    charge.bounds.target_staging_peak_bytes = 756 * MIB;
    charge.bounds.head_upload_peak_bytes = 0;
    charge.bounds.component_upload_bytes = 10 * MIB;
    charge.staging_bytes = 756 * MIB;
    charge.allocation_bytes = 100 * MIB;
    charge.idle_class_demand = ClaimDemand {
        device: 20 * MIB,
        shared: 50 * MIB,
        ..Default::default()
    };
    assert!(charge.components.is_none());

    let common_host = charge.host_bytes().unwrap();
    let demands = charge
        .resident_store_demands(&cuda_topo, cuda_exec, true)
        .unwrap();
    assert_eq!(
        demands.host_store_bytes(),
        Some(common_host + 756 * MIB),
        "synthetic split include_idle host peak must include target_staging_peak_bytes"
    );
}

/// O8-B3 regression test: Phase B1b (`head_loading`) imports/binds the drafter
/// head while the streamed expert bank is still at `target_floor_dev` (before
/// elastic bank growth `deferred_bank_bytes`). Therefore:
/// - `head_loading` must use `target_floor_dev`, NEVER `target_dev`;
/// - `growing_peak()` must be `decode_steady` alone (never inflated by
///   `head_loading`), so `head_upload_peak_bytes` never penalizes binary-search
///   bank slot selection or steals `bank_growth_slack`.
#[test]
fn b3_head_loading_uses_target_floor_and_excludes_deferred_bank_from_growing_peak() {
    const MIB: u64 = 1 << 20;
    let cuda_topo = recorded::rtx3090();
    let cuda_exec = executor(&cuda_topo, BackendName::Cuda);

    let target_floor = 4 * GIB;
    let deferred_bank = 3 * GIB;
    let target_total = target_floor + deferred_bank; // 7 GiB settled bank
    let head_bytes = 800 * MIB;
    let head_consts = 20 * MIB;
    let prepared_target = 400 * MIB;
    let prepared_all = prepared_target + head_consts;
    let state_slab = 128 * MIB;
    let startup_state = 32 * MIB;
    let target_upload = 200 * MIB;
    let head_upload = 450 * MIB; // > (state_slab - startup_state = 96 MiB)

    let components = ComponentDemands {
        target: ClaimDemand { device: target_total, ..Default::default() },
        head: ClaimDemand { device: head_bytes, ..Default::default() },
        vision: ClaimDemand::default(),
        head_binding_constants: head_consts,
        vision_binding_constants: 0,
        head_parkable: true,
    };
    let bounds = AssessmentMemoryBounds {
        graph_bytes: prepared_all - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 512 * MIB,
        target_upload_peak_bytes: target_upload,
        target_staging_peak_bytes: target_upload,
        head_upload_peak_bytes: head_upload,
        component_upload_bytes: 0,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes { at_most: 0, at_least: 0 },
        bound_graph_host_bytes: 0,
        drafter_graph_host_bytes: 0,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };
    let charge = AssessmentMemoryCharge::compose_components(
        components,
        bounds,
        state_slab,
        startup_state,
        0,
        deferred_bank,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();

    let expected_head_loading =
        target_floor + head_bytes + head_consts + prepared_target + startup_state + head_upload;
    let expected_decode_steady =
        target_total + head_bytes + head_consts + prepared_target + state_slab;
    assert!(
        expected_decode_steady > expected_head_loading,
        "sanity: settled decode ({expected_decode_steady}) > floor head_loading ({expected_head_loading})"
    );

    // Overall device demand must be `decode_steady` (NOT `target_total + head + head_upload`).
    let split = charge.store_demands(&cuda_topo, cuda_exec).unwrap();
    assert_eq!(
        split.device_bytes(),
        expected_decode_steady,
        "O8-B3: head_loading must NOT stack head_upload_peak_bytes on top of deferred_bank_bytes"
    );

    // Startup Phase B1b must use `target_floor`, NOT `target_total`.
    let startup = charge.startup_store_demands(&cuda_topo, cuda_exec).unwrap();
    assert_eq!(
        startup.device_bytes(),
        expected_head_loading,
        "O8-B3: startup head_loading must be independent of deferred_bank_bytes"
    );

    // When `head_loading` (at floor) exceeds `decode_steady` (e.g. small bank
    // growth `deferred_bank = 64 MiB` with 450 MiB `head_upload`),
    // `bank_growth_slack` must expose `head_loading - decode_steady` because
    // `head_loading` does NOT grow with elastic bank slots!
    let small_deferred = 64 * MIB;
    let small_target = target_floor + small_deferred;
    let charge_small = AssessmentMemoryCharge::compose_components(
        ComponentDemands {
            target: ClaimDemand { device: small_target, ..Default::default() },
            ..components
        },
        bounds,
        state_slab,
        startup_state,
        0,
        small_deferred,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    let small_decode = small_target + head_bytes + head_consts + prepared_target + state_slab;
    assert!(expected_head_loading > small_decode);
    assert_eq!(
        charge_small.bank_growth_slack(&cuda_topo, cuda_exec).unwrap(),
        expected_head_loading - small_decode,
        "O8-B3: growing_peak() must be decode_steady alone so head_loading slack is recoverable by elastic bank slots"
    );
}

/// O8-B4-overhead regression test: `device_overhead_bytes()` must be derived
/// directly from `PhasePeaks` (never via `demands.device_bytes().saturating_sub(device_weights)`),
/// so when `has_head && has_vision`:
/// - disjoint head/vision weights or mismatched host weights never corrupt or
///   clamp `per_rank_overhead` to `0`;
/// - `device_overhead_bytes()` accurately reports the non-weight, non-state
///   device overhead (`>= prepared_target_dev`).
#[test]
fn b4_device_overhead_bytes_from_phase_peaks_immune_to_disjoint_head_and_vision_weights() {
    const MIB: u64 = 1 << 20;
    let cuda_topo = recorded::rtx3090();
    let cuda_exec = executor(&cuda_topo, BackendName::Cuda);
    let metal_topo = recorded::m4_pro();
    let metal_exec = executor(&metal_topo, BackendName::Metal);

    let target_floor = 6 * GIB;
    let deferred_bank = 2 * GIB;
    let target_total = target_floor + deferred_bank;
    let head_dev = 800 * MIB;
    let vision_dev = 1500 * MIB;
    let head_consts = 20 * MIB;
    let vision_consts = 40 * MIB;
    let prepared_target = 1200 * MIB;
    let prepared_all = prepared_target + head_consts + vision_consts;
    let state_slab = 2 * GIB;
    let startup_state = 32 * MIB;
    let vision_upload = 500 * MIB;

    let components = ComponentDemands {
        target: ClaimDemand { device: target_total, ..Default::default() },
        head: ClaimDemand { device: head_dev, ..Default::default() },
        vision: ClaimDemand { device: vision_dev, ..Default::default() },
        head_binding_constants: head_consts,
        vision_binding_constants: vision_consts,
        head_parkable: true,
    };
    let bounds = AssessmentMemoryBounds {
        graph_bytes: prepared_all - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 512 * MIB,
        target_upload_peak_bytes: 200 * MIB,
        target_staging_peak_bytes: 200 * MIB,
        head_upload_peak_bytes: 300 * MIB,
        component_upload_bytes: vision_upload,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes { at_most: 0, at_least: 0 },
        bound_graph_host_bytes: 0,
        drafter_graph_host_bytes: 0,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };

    // Case 1: `peak_weight_demand` picks `decode` (`8 GiB + 800 MiB = 8.78 GiB` >
    // `6 GiB + 1.5 GiB = 7.5 GiB`), while `vision_serving` has higher non-weight
    // overhead (`prepared_target + vision_consts + vision_upload = 1740 MiB` vs
    // decode's `1220 MiB`). When `vision_dev = 2800 MiB`, `decode` still has larger
    // weights (`8800 MiB > 8800 MiB` wait: pick `head_dev = 1000 MiB` -> `9000 MiB` vs
    // vision `8800 MiB`), yet `vision_serving` dominates `demands.device_bytes()`!
    // Old `device_overhead_bytes` subtracted decode's `9000 MiB` from vision's
    // `8800 + 1740 + state` and under-reported overhead by `200 MiB`!
    let components_cross = ComponentDemands {
        head: ClaimDemand { device: 1000 * MIB, ..Default::default() },
        vision: ClaimDemand { device: 2800 * MIB, ..Default::default() },
        ..components
    };
    let charge_cross = AssessmentMemoryCharge::compose_components(
        components_cross,
        bounds,
        state_slab,
        startup_state,
        0,
        deferred_bank,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    let expected_vision_overhead = prepared_target + vision_consts + vision_upload;
    assert_eq!(
        charge_cross.device_overhead_bytes(&cuda_topo, cuda_exec).unwrap(),
        expected_vision_overhead,
        "O8-B4: device_overhead_bytes must match exact PhasePeaks vision overhead ({expected_vision_overhead}) even when decode has larger weights"
    );

    // Case 2: Combined `weight_demand` containing BOTH `head + vision` (e.g. from
    // `target + head + vision` while `demands.device_bytes()` holds only max of one):
    // old `demands.device_bytes().saturating_sub(device_weights).saturating_sub(state_bytes)`
    // subtracts `vision_dev` (1500 MiB) straight out of `prepared_target` (1200 MiB)
    // and CLAMPS `device_overhead_bytes()` to `0`!
    let mut charge_combined = AssessmentMemoryCharge::compose_components(
        components,
        bounds,
        state_slab,
        startup_state,
        0,
        deferred_bank,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    charge_combined.weight_demand = ClaimDemand {
        device: target_total + head_dev + vision_dev,
        ..Default::default()
    };
    assert_eq!(
        charge_combined.device_overhead_bytes(&cuda_topo, cuda_exec).unwrap(),
        expected_vision_overhead,
        "O8-B4: device_overhead_bytes must NEVER clamp to 0 when weight_demand carries head + vision"
    );
    // On unified Metal (`!parks_head_for_vision`), `swap_reimport` overhead is
    // `prepared_target + head_consts + head_upload = 1520 MiB`, vs vision's `1740 MiB`.
    assert_eq!(
        charge_combined.device_overhead_bytes(&metal_topo, metal_exec).unwrap(),
        expected_vision_overhead,
        "O8-B4: unified device_overhead_bytes must NEVER clamp to 0 when has_head && has_vision"
    );
}

/// O8-B4 tight-host fallback test: on a split discrete GPU with tight host RAM
/// where `head_park_host` pushes host demand past available host RAM while VRAM
/// comfortably holds `decode_reimport = min(coexist, swap_reimport)`,
/// `without_head_park()` drops `head_park_host` to 0 and charges exact
/// `decode_reimport` on VRAM so the load fits cleanly (matching runtime
/// `evict_optional_component`'s unload-on-vision fallback).
#[test]
fn b4_head_park_host_tight_host_fallback_unloads_on_vision() {
    const MIB: u64 = 1 << 20;
    let cuda_topo = recorded::rtx3090();
    let cuda_exec = executor(&cuda_topo, BackendName::Cuda);

    let target_floor = 4 * GIB;
    let head_dev = 1 * GIB;
    let vision_dev = 1 * GIB;
    let prepared_target = 400 * MIB;
    let state_slab = 512 * MIB;
    let startup_state = 32 * MIB;
    let head_upload = 200 * MIB;
    let vision_upload = 100 * MIB;
    let host_table = 2 * GIB;

    let components = ComponentDemands {
        target: ClaimDemand { device: target_floor, ..Default::default() },
        head: ClaimDemand { device: head_dev, ..Default::default() },
        vision: ClaimDemand { device: vision_dev, ..Default::default() },
        head_binding_constants: 0,
        vision_binding_constants: 0,
        head_parkable: true,
    };
    let bounds = AssessmentMemoryBounds {
        graph_bytes: prepared_target - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 256 * MIB,
        target_upload_peak_bytes: 150 * MIB,
        target_staging_peak_bytes: 150 * MIB,
        head_upload_peak_bytes: head_upload,
        component_upload_bytes: vision_upload,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes { at_most: 0, at_least: 0 },
        bound_graph_host_bytes: 0,
        drafter_graph_host_bytes: 0,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };
    let parked = AssessmentMemoryCharge::compose_components(
        components,
        bounds,
        state_slab,
        startup_state,
        host_table,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();
    let parked_demands = parked.store_demands(&cuda_topo, cuda_exec).unwrap();
    let parked_host = parked_demands.host_store_bytes().unwrap();
    assert_eq!(parked_host, host_table + vision_upload + head_dev);

    // Host budget sits below `parked_host` (cannot park 1 GiB drafter in host RAM)
    // but above `unparked_host` (`host_table + max(target_upload, head_upload, vision_upload)`),
    // while 12 GiB VRAM easily holds `swap_reimport`.
    let tight_host = host_table + 400 * MIB;
    let budget = crate::MemoryBudget::fixed(12 * GIB, Some(tight_host));
    let parked_fit = budget.fit(&cuda_topo, cuda_exec, &parked).unwrap();
    assert!(matches!(
        parked_fit.verdict,
        AssessmentFitVerdict::DoesNotFit { limiting, .. } if limiting == cuda_topo.host_ram().id()
    ));

    let unparked = parked
        .without_head_park()
        .unwrap()
        .expect("multimodal parkable drafter must produce unload-on-vision fallback");
    let unparked_demands = unparked.store_demands(&cuda_topo, cuda_exec).unwrap();
    assert_eq!(
        unparked_demands.host_store_bytes(),
        Some(host_table + head_upload),
        "unload-on-vision drops head_park_host to 0 in host RAM"
    );
    assert_eq!(
        unparked_demands.device_bytes(),
        target_floor + head_dev + prepared_target + state_slab + head_upload,
        "unload-on-vision charges exact swap_reimport on device VRAM"
    );
    let unparked_fit = budget.fit(&cuda_topo, cuda_exec, &unparked).unwrap();
    assert_eq!(unparked_fit.verdict, AssessmentFitVerdict::Fits);
}

/// O8-B4b regression: on discrete multi-GPU with BOTH a parkable drafter
/// (`head`, e.g. 1.63 GB DFlash) and a vision encoder (`vision`, e.g. 0.9 GB +
/// 1.2 GB transient workspace), `AssessmentMemoryCharge::mesh_rank_overhead`
/// must compute Rank 0's exact disjoint `PhasePeaks` (never summing
/// `head + vision + vision_transient`) and target-only overhead on peer ranks
/// (`rank >= 1`, zero `head` or `vision` overhead).
#[test]
fn o8_b4b_mesh_rank_overhead_uses_disjoint_phase_peaks_and_target_only_peers() {
    const MIB: u64 = 1 << 20;
    let cuda_topo = recorded::rtx3090();
    let cuda_exec = executor(&cuda_topo, BackendName::Cuda);

    let target_dev = 8 * GIB;
    let head_dev = 1664 * MIB; // ~1.63 GiB DFlash
    let vision_dev = 900 * MIB; // mmproj
    let prepared_target = 450 * MIB;
    let head_const = 32 * MIB;
    let vision_const = 48 * MIB;
    let vision_transient = 1200 * MIB;
    let state_slab = 1024 * MIB;

    let components = ComponentDemands {
        target: ClaimDemand { device: target_dev, ..ClaimDemand::default() },
        head: ClaimDemand { device: head_dev, ..ClaimDemand::default() },
        vision: ClaimDemand { device: vision_dev, ..ClaimDemand::default() },
        head_binding_constants: head_const,
        vision_binding_constants: vision_const,
        head_parkable: true,
    };
    let bounds = AssessmentMemoryBounds {
        graph_bytes: prepared_target + head_const + vision_const - AttestedPrograms::DEVICE_BYTES,
        graph_upload_bytes: 0,
        recorded_graph_bytes: 0,
        recorded_graph_upload_bytes: 0,
        qualification_peak_bytes: 256 * MIB,
        target_upload_peak_bytes: 128 * MIB,
        target_staging_peak_bytes: 128 * MIB,
        head_upload_peak_bytes: 256 * MIB,
        component_upload_bytes: vision_transient,
        vision_runtime_graph: VisionGraphRuntimeBounds::default(),
        sealed_graph_host_bytes: SealedGraphHostBytes { at_most: 0, at_least: 0 },
        bound_graph_host_bytes: 0,
        drafter_graph_host_bytes: 0,
        host_process: NO_HOST_PROCESS,
        device_process: NO_DEVICE_PROCESS,
    };
    let charge = AssessmentMemoryCharge::compose_components(
        components,
        bounds,
        state_slab,
        64 * MIB,
        64 * MIB,
        0,
        crate::PassLaunches::FLOOR,
    )
    .unwrap();

    let mesh_oh = charge.mesh_rank_overhead(&cuda_topo, cuda_exec).unwrap();
    // Vision serving extra: vision_dev (900) + prepared_target (450) + vision_const (48) + vision_transient (1200) = 2598 MiB
    // Decode steady extra:  head_dev (1664) + prepared_target (450) + head_const (32) = 2146 MiB
    let expected_vision_extra = vision_dev + prepared_target + vision_const + vision_transient;
    let expected_decode_extra = head_dev + prepared_target + head_const;
    assert_eq!(mesh_oh.rank0_auxiliary_weight_bytes, Some(head_dev));
    assert_eq!(
        mesh_oh.rank0_total_extra_bytes(),
        expected_vision_extra.max(expected_decode_extra),
        "Rank 0 total extra must equal exact disjoint max(decode, vision), never head+vision+vision_transient"
    );
    assert!(
        mesh_oh.rank0_total_extra_bytes() < head_dev + vision_dev + prepared_target + vision_transient,
        "O8-B4b: must not double-count head + vision + vision_transient"
    );
    assert_eq!(
        mesh_oh.peer_device_overhead_bytes, prepared_target,
        "O8-B4b: peer ranks (1..P) must pay target-only overhead with zero head/vision inflation"
    );
}
