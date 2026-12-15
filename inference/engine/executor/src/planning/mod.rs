//! Device-free numerical planning.
//!
//! Component, weight, program, capability, and resource authorities are
//! separated below; this module only reexports their stable contracts.

mod assessment;
mod bank;
mod budget;
mod capabilities;
mod components;
mod execution_plan;
mod imports;
pub(crate) use imports::ImportPlan;
mod programs;
mod prices;
pub use prices::{PlanForms, PlanPrices, PlanSteps, StreamedPrefillCosts};
pub(crate) use prices::{prefill_stage_rates_of, prior};
mod prompt_room;
pub(crate) use prompt_room::pass_ladder;
mod resources;
mod weights;

pub use assessment::{
    AssessmentFit, AssessmentFitVerdict, AssessmentGraphResourceBounds, AssessmentHeaderBounds,
    AssessmentMemoryBounds, AssessmentMemoryCharge, AssessmentMemoryTerms, CONVERSATION_CHECKPOINTS,
    VisionGraphRuntimeBounds,
    ComponentDemands, DeviceProcessBytes, ProcessReservationBasis, HostProcessBytes, SealedGraphHostBytes, StoreDemands, TargetGraphBounds, UndraftedBounds, VisionGraphBounds, bank_growth_device_claim_bytes, device_claim_bytes_for_allocations, measurement_process_bytes,
};
pub(crate) use assessment::{deferred_bank_bytes, deferred_bank_bytes_of_bank, fit_depth};
pub(crate) use resources::{DomainRows, HeadHistoryGeometry};
#[cfg(test)]
pub use bank::{BankLayer, BankLayers};
pub use bank::{
    BankAllocation, BankBinding, BankCounts, BankPaths, BankTable, BankLayout, BankPart, ConveyorCarrier,
    Lender,
    PlacedAllocations, RegionWords,
    ExpertBankPlan, RecordTensor, RecordTensors, RoutedTensor, StagingPool, StoredPart, StoredStack,
    growth_target, BankSubstrate, BankTier, HostTier, LayerSite, Parking, Placer,
    PoolSlab, PREFILL_STAGE_SLOTS, PrefillStageRates,
};
pub(crate) use bank::{layer_homes, releasing};
#[cfg(test)]
pub(crate) use bank::routed_experts;
pub use capabilities::{
    CapabilityPlan, DraftWidths, MAX_DRAFT_PROPOSALS, PlannedMethod, draft_ladder, draft_proposals,
};
pub use components::{ArtifactComponent, ArtifactComponentKind, ComponentPlan, ComponentSelection};
#[cfg(test)]
pub(crate) use execution_plan::bank_substrate;
pub(crate) use execution_plan::settle_bank_paths;
pub use budget::{MemoryBudget, MeshBudget, PlanForm, StoreBudget, WholeFit};
pub use execution_plan::{
    BackendPlan, BankForm, ChargedDraft, ExecutionPlan, ExecutionPlanDraft, ExecutionPlanner, FloorForms, HeldForm, HeldBound, HeldCharge, NoBank, Placed, Unplaced, WeightBound, PlannedDevice,
    ResolvedPolicy, device_supports_streamed_experts, prompt_places_at,
};
pub use programs::{
    BankedFeedForward, ConvolutionBinding, ConvolvedLayerBinding, CorrectorBinding, CorrectorLayerBinding,
    DraftBlockBinding, DraftProgramPlan, DrafterProgramPlan, EntryNormBinding, FeedForwardProgramSlot, HeadProgramPlan,
    ImportProgramSlot, MarkovBinding, MixerProgramSlot, ProgramPlan, SelectorBinding,
    SharedHeadProgramPlan, StateProgramPlan, TapProgramPlan, TargetBlockProgramSlot,
    TargetProgramPlan, VisionProgramPlan,
};
pub use resources::{
    CPU_IMAGE_CELLS, EVALUATION_PREFILL_ROWS, FlightDepth, StepAllowances, GraphSlots, MAX_IMAGE_CELLS, SlotCharge, PrefillAllowance, ResourceBytes,
    PassLaunches, ResourceCapacity, ResourceLimits, ResourcePlan, ResourcePlanner, StartupSlots,
    StateCapacityPlan, StateResourcePlan, StateStorePlan, TensorOperations, image_cell_limit,
    max_image_cells, price_table_allocations,
    startup_state_bytes_with_priced_tables,
};
#[cfg(test)]
pub(crate) use resources::{target_charge, target_classes};
pub(crate) use resources::{class_bytes, graph_demand, state_pool_granule};
pub(crate) use weights::{
    AttentionForm, AttentionWidths, GateSpec, KeyValueSpec, SeparateGate, ValueSpec,
};
pub use weights::{
    AttentionBinding, AttentionShape, CandidatePool, CandidatesBinding,
    DenseBinding, DenseBranchBinding, DenseScales,
    AbsorbedQueryBinding, AbsorbedQueryShape, DirectoryForm, EmbeddingBinding, FeaturesBinding, GroupedOutputBinding, GroupedOutputShape,
    HeadBinding, Holding, HostPeak, HostTablePlan, IndexerBinding, LowRankQueryBinding,
    ModelLoadPlan, PickedBinding, PooledBinding,
    NGramBinding, NGramGateForm, NGramRowRule, NGramTaps, ParallelBinding, PerLayerBinding, PerLayerEntryBinding,
    ReadoutBinding,
    ReadoutClassChoice, ReadoutHead, RecurrentBinding, RecurrentForm, RoundingArgs, RoutedBinding, ScalableWeight,
    SelectionBinding, SelectionKeysBinding, SelectionShape, StreamedRows, SublayerTail, TableFill, TableFlights, WeightPlacement, WeightPlan, WeightScalePlan, WeightStorageIdentity,
    held_storage, resident_element, resident_elements, resident_layout, scaled_source_element,
    rounding_args, source_element, stored_weights,
};

pub(crate) use weights::{
    activation_dtype, elements, leading_bytes, resident_storage, stored_row_ranges, value_packets,
};
use weights::{
    planned_element, planned_readout, planned_scalable,
    weight_bytes_by_component,
};
#[cfg(test)]
use weights::{resident_dtype, validate_unique_roles};

#[cfg(any(test, feature = "fixtures"))]
pub(crate) mod fixtures;

#[cfg(test)]
mod grid_records_tests;

#[cfg(test)]
pub(crate) mod tests {
    use super::fixtures::{
        fixture_definition, fixture_manifest, hyper_connection_fixture_definition, qwen4exp_fixture_definition,
        stored_table_manifest,
    };
    use super::*;
    use magnitude_artifacts::{
        ArtifactIdentity, ComponentManifest, PackageManifest, gguf::Encoding,
    };
    use magnitude_family_contracts::{
        ModelDefinition, SublayerIndex, WeightDescriptor, WeightKind, WeightRole, WeightScope,
    };
    use crate::operators::streams::BlockStreams;
    use magnitude_state::KvCodec;
    use seismic::{DType, Element};

    fn weight(role: WeightRole, name: &str) -> WeightPlan {
        WeightPlan {
            role,
            component: ArtifactComponent {
                kind: ArtifactComponentKind::Target,
                identity: ArtifactIdentity([7; 32]),
            },
            source: Element::f16(),
            upload: Element::f16(),
            resident: Element::f16(),
            shape: vec![1],
            descriptor: WeightDescriptor::stored(name, [1]),
            source_bytes: 2,
            resident_bytes: 2,
            scale: None,
            bound: 0,
            holding: Holding::Whole,
            slice: crate::mesh::AxisSlice::Full,
        }
    }

    #[test]
    fn import_program_slot_required_for_excludes_host_and_slot_backed_weights() {
        let role = WeightRole {
            scope: WeightScope::Draft,
            kind: WeightKind::OutputNorm,
        };
        let whole = weight(role, "head.norm");
        assert_eq!(
            ImportProgramSlot::required_for(&whole),
            Some(ImportProgramSlot::Dense {
                source: DType::F16,
                resident: DType::F16,
            })
        );

        let mut host = weight(role, "head.host");
        host.descriptor.transforms = vec![magnitude_family_contracts::ImportTransform::Progressive {
            plane: magnitude_family_contracts::ProgressivePlane::ALL[0],
            depth: magnitude_family_contracts::ProgressiveCodeDepth::Eight,
        }];
        assert!(host.placed_on_host());
        assert_eq!(ImportProgramSlot::required_for(&host), None);

        let mut stored = weight(role, "head.stored");
        stored.holding = Holding::Streamed(super::weights::StreamedRows {
            table_rows: 1024,
            staging_rows: 1,

            directory: DirectoryForm::Dense,
            fill: super::weights::TableFill::Stored,
        });
        assert_eq!(ImportProgramSlot::required_for(&stored), None);

        let flights = super::weights::TableFlights {
            flights: crate::planning::fixtures::LIMITS.flights(),
            lanes: 1,
            fronts: false,
        };
        let mut imported = weight(role, "head.imported");
        imported.holding = Holding::Streamed(super::weights::StreamedRows {
            table_rows: 1024,
            staging_rows: 1,

            directory: DirectoryForm::Dense,
            fill: super::weights::TableFill::Imported(flights),
        });
        assert_eq!(
            ImportProgramSlot::required_for(&imported),
            Some(ImportProgramSlot::Dense {
                source: DType::F16,
                resident: DType::F16,
            })
        );
    }

    #[test]
    fn streamed_extents_do_not_enlarge_the_import_schedule() {
        let role = WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::Embedding,
        };
        let mut table = weight(role, "streamed");
        table.shape = vec![1, 1];
        table.descriptor = WeightDescriptor::stored("streamed", [1_000_000, 1]);
        let rows = |fill| {
            Holding::Streamed(super::weights::StreamedRows {
                table_rows: 1_000_000,
                staging_rows: 1,

                directory: DirectoryForm::Dense,
                fill,
            })
        };
        let flights = super::weights::TableFlights { flights: crate::planning::fixtures::LIMITS.flights(), lanes: 1, fronts: false };
        table.holding = rows(super::weights::TableFill::Imported(flights));
        let ordinary = weight(
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::OutputNorm,
            },
            "norm",
        );
        let imports = ImportPlan::new([&table, &ordinary]);
        // The table's source is one row. Its million stored rows must not
        // permit the two adjacent ordinary sources to share a larger batch.
        assert_eq!(imports.batch([(0, ordinary.source_bytes), (0, ordinary.source_bytes)]), Some(1));
        assert_eq!(imports.peak_bytes(), ImportPlan::new([&ordinary]).peak_bytes());
        // Stored tables upload nothing, regardless of their stored extent.
        table.source_bytes = 0;
        table.holding = rows(super::weights::TableFill::Stored);
        assert_eq!(ImportPlan::new([&table]).peak_bytes(), 0);
    }

    #[test]
    fn semantic_roles_are_unique_within_an_artifact_component() {
        let role = WeightRole {
            scope: WeightScope::VisionBlock(0),
            kind: WeightKind::Vision(magnitude_family_contracts::VisionWeight::PatchBias),
        };
        let plans = [weight(role, "a"), weight(role, "b")];
        assert!(validate_unique_roles(plans.iter()).is_err());
    }

    #[test]
    fn semantic_roles_select_the_exact_kernel_resident_dtype() {
        let role = |kind| WeightRole {
            scope: WeightScope::TargetSublayer(SublayerIndex {
                block: 0,
                sublayer: 0,
            }),
            kind,
        };
        for kind in [
            WeightKind::QueryNorm,
            WeightKind::KeyNorm,
            WeightKind::RecurrentConvolution,
            WeightKind::RecurrentDecay,
            WeightKind::RecurrentTimeBias,
            WeightKind::SharedRouter,
            WeightKind::Vision(magnitude_family_contracts::VisionWeight::QueryNorm),
            WeightKind::Vision(magnitude_family_contracts::VisionWeight::KeyNorm),
            WeightKind::Vision(magnitude_family_contracts::VisionWeight::Linear {
                site: magnitude_family_contracts::VisionLinearSite::Merger,
                part: magnitude_family_contracts::LinearPart::OutputMaximum,
            }),
        ] {
            assert_eq!(resident_dtype(role(kind), DType::BF16), DType::F32);
        }
        for kind in [
            WeightKind::QueryGate,
            WeightKind::RecurrentAlpha,
            WeightKind::Router,
            WeightKind::Vision(magnitude_family_contracts::VisionWeight::Linear {
                site: magnitude_family_contracts::VisionLinearSite::Merger,
                part: magnitude_family_contracts::LinearPart::Weight,
            }),
        ] {
            assert_eq!(resident_dtype(role(kind), DType::BF16), DType::BF16);
        }
    }

    #[test]
    fn plain_weight_plan_ignores_an_unadmitted_optional_draft() {
        let definition = fixture_definition();
        let mut manifest = fixture_manifest(&definition);
        let selection = ComponentSelection {
            head: false,
            vision: false,
        };
        let plain =
            ModelLoadPlan::derive(&manifest, &definition, selection, seismic::Layout::Rows32, crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS)
                .unwrap();
        manifest.draft = Some(ComponentManifest {
            files: Vec::new(),
            identity: ArtifactIdentity([9; 32]),
            tensors: Vec::new(),
        });
        let fallback =
            ModelLoadPlan::derive(&manifest, &definition, selection, seismic::Layout::Rows32, crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS)
                .unwrap();
        assert_eq!(fallback, plain);
    }

    /// Quotes come from the same partition as serving. Warming the cache
    /// must reuse the exact artifacts in the same dispatch order.
    #[test]
    fn header_inventory_matches_prepared_catalog() {
        let devices = seismic::Devices::discover(&[]).unwrap();
        let selected = crate::platform::select_device(
            &devices, crate::ExecutionPath::Native, crate::platform::DeviceRequest::Automatic,
            &crate::platform::ReleaseRate::of_machine(None),
        ).unwrap();
        let device = crate::test_support::open(&devices, devices.resolve(selected.info.selector()).unwrap()).unwrap();
        let definition = fixture_definition();
        let plan = ExecutionPlanner::backend_plan(
            device.backend(), &fixture_manifest(&definition), &definition,
            ComponentSelection { head: false, vision: false },
            crate::ExecutionPath::Native, PlannedMethod::Plain, KvCodec::Dense, crate::planning::fixtures::LIMITS,
        ).unwrap();
        let target = plan.programs().target();
        let specs = crate::native::target_specializations(
            &definition.decoder, plan.load(), target, seismic::PrecisionContract::default(),
        ).unwrap();
        assert!(!specs.is_empty());
        use crate::programs::decoder::{
            CompiledPlanKey, RowClass, StepPlanKey, TargetStepInputs, TargetStepSource,
            bind::RegionWeights,
        };
        use seismic::step::assessment::quote_region_entries;
        let precision = seismic::PrecisionContract::default();
        let key = CompiledPlanKey::unmasked(
            target,
            StepPlanKey::new(RowClass::Decode { segments: 1 }, crate::Demand::SELECT),
            &precision,
        );
        let charges = seismic::Charges::tally(&device);
        let source = TargetStepSource {
            device: &device,
            charges: &charges,
            device_id: seismic::DeviceId(0),
            geometry: &definition.decoder,
            plan: target,
            weights: RegionWeights::Planned(plan.load()),
            state_plan: None,
            graph_captured: TargetStepInputs::DEFAULT_CAPTURE,
            source_overrides: None,
            search: Default::default(),
            rank_exchanges: None,
        };
        let inputs = source.inputs(&key, None).unwrap();
        let regime = key.row_class().regime();
        let quote = quote_region_entries(
            &inputs.regions.entry_specs, regime, 1, device.device_physics(), &precision,
            &Default::default(),
            Some(&inputs.graph),
        ).unwrap();
        for entry in inputs.regions.entry_specs {
            let spec = crate::KernelSpecialization::from_region(entry, regime);
            assert!(specs.contains(&spec));
        }
        let launches = quote.kernel_launch_count();
        assert_ne!(launches, 0);
        let mut cache = seismic::kernel::FormedRegionCompileCache::default();
        let cold = source.form(&key, &mut cache).unwrap().fused_plan;
        let warm = source.form(&key, &mut cache).unwrap().fused_plan;
        assert_eq!(cold.region_plan().kernel_launch_count(), launches);
        assert_eq!(warm.region_plan().kernel_launch_count(), launches);
        assert_eq!(cold.region_step_nodes(), warm.region_step_nodes());
        assert_eq!(cold.region_plan().regions.len(), warm.region_plan().regions.len());
        for (a, b) in cold.region_plan().regions.iter().zip(&warm.region_plan().regions) {
            assert!(b.cache_hit);
            assert!(std::sync::Arc::ptr_eq(&a.formed, &b.formed));
        }
        let inventory = crate::kernel_inventory(&definition, plan).unwrap();
        assert!(specs.is_subset(inventory.specializations()));
    }

    /// Build actual checked Seismic graph families. The engine may choose how
    /// many slots to reserve, but no test supplies intermediate tensor shapes.
    fn prepared_resource_plan() -> ResourcePlan {
        let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
        let selected = crate::platform::select_device(
            &catalog,
            crate::ExecutionPath::Native,
            crate::platform::DeviceRequest::Automatic,
            &crate::platform::ReleaseRate::of_machine(None),
        )
        .unwrap_or_else(|error| panic!("the host's device is selected: {error}"));
        let device = crate::test_support::open(&catalog, catalog.resolve(selected.info.selector()).unwrap())
            .unwrap_or_else(|error| panic!("the selected device opens: {error}"));
        let definition = fixture_definition();
        let manifest = fixture_manifest(&definition);
        let limits = ResourceLimits {
            max_launch_rows: 2,
            max_prefill_rows: 2,
            max_launch_slots: 2,
            max_selected_rows: 2,
            max_drafting_slots: 2,
            exported_logits_rows: 0,
            max_images_per_request: magnitude_artifacts::MAX_IMAGES_PER_REQUEST,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let capacity_bytes = ResourceCapacity {
            domain_bytes: MemoryBudget::of_selected_stable(&selected).unwrap().capacity().min(512 * 1024 * 1024),
            tensor_operations: TensorOperations::of(selected.info.forms_tensor_operations()),
            allocations: selected.info.limits().allocations(),
        };
        let draft = ExecutionPlanner::prepare(
            &selected,
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            crate::ExecutionPath::Native,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
        )
        .unwrap();
        let state = ResourcePlanner::state_plan(
            &definition,
            draft.load(),
            draft.policy().method(),
            KvCodec::Dense,
            limits,
            capacity_bytes,
        )
        .unwrap();
        let (draft, mut programs) = crate::AttestedPrograms::prepare_draft(
            draft,
            &seismic::Charges::tally(&device),
            crate::TuningContext {
                definition: &definition,
                weights: &crate::ZeroTuningWeights,
                observer: &crate::UnreportedTuning,
                cache: None,
                numerical_profile: crate::ResolvedNumericalProfile::standard(),
            },
        )
        .unwrap();
        programs
            .prepare_auxiliary_graphs(
                &device,
                draft.load(),
                &definition,
                draft.programs(),
                &state,
                limits,
                PlannedMethod::Plain,
            )
            .unwrap();
        let copy = programs.state_copies().unwrap();
        let plan = ResourcePlanner::plan_with_state(state, draft.programs().target(), None, None, copy).unwrap();
        assert_eq!(
            plan.state_graph().activation.device,
            copy.storage().workspace
        );
        assert_eq!(plan.state_graph().output.device, copy.storage().output);
        assert_eq!(plan.state_graph().activation.upload, copy.storage().upload);
        plan
    }

    #[test]
    fn sealed_graph_footprints_charge_one_request_at_startup() {
        let plan = prepared_resource_plan();
        let target = plan.target_graph();
        let state = plan.state_graph();
        // A launch and the result retained by the preceding request.
        assert_eq!((target.activations, target.output_slots), (1, 2));
        assert_eq!((state.activations, state.output_slots), (1, 1));
        assert!(target.activation.device > 0);
        // The readout is already included in the decoder projection.
        assert!(target.committed_bytes >= target.activation.device);
        assert_eq!(plan.scratch_demand().unwrap().checked_bytes(), Some(plan.bytes().scratch));
        assert_eq!(
            plan.bytes().scratch,
            target.committed_bytes + state.committed_bytes,
        );
    }

    /// The qwen4exp fixture without its n-gram input, its tensors encoded
    /// as `encoding` names them (F16 otherwise), and its program plan.
    fn streams_program_plan(
        encoding: impl Fn(&str) -> Encoding,
    ) -> Result<(ModelLoadPlan, ProgramPlan), crate::error::PlanError> {
        let mut definition = qwen4exp_fixture_definition();
        definition.decoder.blocks[0].sublayers.truncate(2);
        let mut manifest = fixture_manifest(&definition);
        let mut offset = 0;
        for tensor in &mut manifest.target.tensors {
            let values = tensor.shape.iter().product::<u64>();
            tensor.encoding = encoding(&tensor.name);
            tensor.nbytes = match tensor.encoding {
                Encoding::Q8_0 => values / 32 * 34,
                _ => values * 2,
            };
            tensor.offset = offset;
            offset += tensor.nbytes;
        }
        manifest.target.files[0].size = offset;
        let selection = ComponentSelection {
            head: false,
            vision: false,
        };
        let load =
            ModelLoadPlan::derive(&manifest, &definition, selection, seismic::Layout::Rows8, crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS)
                .unwrap();
        let plan = load.program_plan(&definition, KvCodec::Dense)?;
        Ok((load, plan))
    }

    /// A decoder whose mix sites all plan one representation binds every
    /// block's sites at what the one decoder-wide binding bound (the exit
    /// site's norm, down and up elements, the sublayers' inject element),
    /// the exit site on the last block only; so its streams entries are the
    /// decoder-wide binding's: a sublayer site's and the exit's first stage,
    /// and one second stage.
    #[test]
    fn uniform_streams_blocks_bind_the_decoder_wide_elements() {
        use crate::operators::streams::{InjectingSite, MixSite};
        let (load, plan) = streams_program_plan(|_| Encoding::F16).unwrap();
        let element = |scope, kind| planned_element(load.target(), scope, kind).unwrap();
        let exit = MixSite {
            norm: element(WeightScope::Target, WeightKind::HyperConnectionNorm),
            down: element(WeightScope::Target, WeightKind::HyperConnectionDown),
            up: element(WeightScope::Target, WeightKind::HyperConnectionUp),
        };
        let site = InjectingSite {
            site: exit,
            inject: element(
                WeightScope::TargetSublayer(SublayerIndex {
                    block: 0,
                    sublayer: 0,
                }),
                WeightKind::HyperConnectionInject,
            ),
        };
        let blocks = plan.target().blocks();
        let mut downs = std::collections::HashSet::new();
        let mut ups = std::collections::HashSet::new();
        for (index, block) in blocks.iter().enumerate() {
            let Some(BlockStreams::LowRank(streams)) = block.block_streams() else { panic!("low-rank streams") };
            assert_eq!(streams.mixer, site);
            assert_eq!(streams.feed_forward, Some(site));
            assert_eq!(streams.exit, (index + 1 == blocks.len()).then_some(exit));
            for entries in streams.entries().present() {
                downs.insert(entries.down);
                ups.insert(entries.up);
            }
        }
        assert_eq!(downs.len(), 2);
        assert_eq!(ups.len(), 1);
    }

    /// Mix sites whose weights plan different representations (as an
    /// IQ3_M file's do, by layer) plan: each block binds its own sites'
    /// elements, and the exit site its own.
    #[test]
    fn mixed_streams_sites_plan_their_own_elements() {
        let packed = |name: &str| {
            if matches!(name, "blk.1.ffn_hc_down" | "output_hc_up") {
                Encoding::Q8_0
            } else {
                Encoding::F16
            }
        };
        let (load, plan) = streams_program_plan(packed).unwrap();
        let element = |scope, kind| planned_element(load.target(), scope, kind).unwrap();
        let scope = |block, sublayer| WeightScope::TargetSublayer(SublayerIndex { block, sublayer });
        let blocks = plan.target().blocks();
        let [first, last] = [0, 1].map(|block| match blocks[block].block_streams() {
            Some(BlockStreams::LowRank(streams)) => streams,
            other => panic!("block {block}'s streams are {other:?}"),
        });
        let down = |scope| element(scope, WeightKind::HyperConnectionDown);
        assert_ne!(down(scope(1, 1)), down(scope(0, 1)));
        assert_eq!(first.feed_forward.unwrap().site.down, down(scope(0, 1)));
        assert_eq!(last.mixer.site.down, down(scope(1, 0)));
        assert_eq!(last.feed_forward.unwrap().site.down, down(scope(1, 1)));
        let exit = last.exit.unwrap();
        assert_eq!(exit.up, element(WeightScope::Target, WeightKind::HyperConnectionUp));
        assert_ne!(exit.up, last.mixer.site.up);
        assert_eq!(first.exit, None);
    }

    /// Hyper-connection streams must prepare and have a finite projection
    /// for the largest supported concurrent group, including readout.
    #[test]
    fn a_streams_decoder_prepares_and_certifies_on_the_device() {
        let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
        let attention = hyper_connection_fixture_definition();
        let qwen4exp = qwen4exp_fixture_definition();
        for (definition, manifest) in [
            (&attention, fixture_manifest(&attention)),
            (&qwen4exp, stored_table_manifest(&qwen4exp)),
        ] {
            prepares_on_the_device(&catalog, definition, &manifest);
        }
    }

    fn prepares_on_the_device(
        catalog: &seismic::Devices,
        definition: &ModelDefinition,
        manifest: &PackageManifest,
    ) {
        let limits = ResourceLimits {
            max_launch_rows: 2,
            max_prefill_rows: 2,
            max_launch_slots: 2,
            max_selected_rows: 2,
            max_drafting_slots: 2,
            exported_logits_rows: 0,
            max_images_per_request: magnitude_artifacts::MAX_IMAGES_PER_REQUEST,
            max_image_cells: 0,
            lookahead: false,
            // A chain of three places: a group's class beyond the floor's.
            chain_capacity: std::num::NonZeroUsize::new(3).unwrap(),
            conversations: std::num::NonZeroUsize::MIN,
        };
        let backends = [seismic::BackendName::Metal, seismic::BackendName::Cpu];
        for backend in backends.into_iter().filter(|&backend| crate::test_support::available(catalog, backend)) {
            let selected = crate::platform::select_device(
                catalog,
                crate::ExecutionPath::Native,
                crate::platform::DeviceRequest::Backend(backend),
                &crate::platform::ReleaseRate::of_machine(None),
            )
            .unwrap_or_else(|error| panic!("an available {backend:?} device is selected: {error}"));
            let device = crate::test_support::open(&catalog, catalog.resolve(selected.info.selector()).unwrap())
                .unwrap_or_else(|error| panic!("the selected {backend:?} device opens: {error}"));
            let draft = ExecutionPlanner::prepare(
                &selected,
                manifest,
                definition,
                ComponentSelection {
                    head: false,
                    vision: false,
                },
                crate::ExecutionPath::Native,
                PlannedMethod::Plain,
                KvCodec::Dense,
                limits,
            )
            .unwrap();
            let state = ResourcePlanner::state_plan(
                definition,
                draft.load(),
                draft.policy().method(),
                KvCodec::Dense,
                limits,
                ResourceCapacity {
                    domain_bytes: MemoryBudget::of_selected_stable(&selected).unwrap().capacity().min(512 * 1024 * 1024),
                    tensor_operations: TensorOperations::of(
                        selected.info.forms_tensor_operations(),
                    ),
                    allocations: selected.info.limits().allocations(),
                },
            )
            .unwrap();
            let (draft, _programs) = crate::AttestedPrograms::prepare_draft(
                draft,
                &seismic::Charges::tally(&device),
                crate::TuningContext {
                    definition,
                    weights: &crate::ZeroTuningWeights,
                    observer: &crate::UnreportedTuning,
                    cache: None,
                    numerical_profile: crate::ResolvedNumericalProfile::standard(),
                },
            )
            .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
            crate::programs::decoder::supports_target_plan(&definition.decoder, draft.programs().target())
                .expect("admit the prepared target");
            let charge = target_charge(
                definition, draft.load(), draft.programs().target(), &state, limits,
            ).unwrap();
            let floor = limits.startup_slots(draft.load().chains_front()).target;
            let group = limits.class_slots(3, draft.load().chains_front()).target;
            let (extra, _) = charge.growth_demand(floor, group).unwrap();
            assert!(extra.device > 0 && extra.upload > 0 && extra.shared > 0);
            assert_eq!(
                charge.startup_demand().unwrap().checked_plus(extra),
                Some(group.added_demand(GraphSlots::default(), charge.activation, charge.output).unwrap()),
            );
        }
    }
}
