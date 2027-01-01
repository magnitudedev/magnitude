use super::{
    GroupExtents,
    block::{BlockCarries, BlockGraphInputs, checked_block_graph_draft, checked_block_graph_resources},
    bound::{TokenRow, TokenRows},
    certify::certify_target_family,
    classes::{
        BlockOutputScales, FamilyOutline, LaunchControl, LaunchControlLayout, Passes, ServedForm, StagedClass,
        UnreadScales, block_classes, block_listings, block_routed, block_sealed_stages, block_served, block_stages,
        block_upload_regions, class_topology, enumerate_block_graphs, once_class, once_graphs,
        slot_scores,
    },
    entry::{
        EntryTokens, EntryWidth, TARGET_TABLE, embedding_transform, entry_graph_topology,
    },
    prepared::{
        BlockTaps, TailBlockKind, block_graph_shapes, block_scopes, block_taps, chain_rows,
        trailing_run, windowed_tail_of,
    },
    weights::{CheckedLandingEntries, PlannedWeights, activation},
};
use crate::{
    ModelLoadPlan, ResourceLimits,
    operators::{
        BlockKeeps, paired_block,
        routed::split::{OnceStage, RunStage, Stage},
    },
    programs::native_constants::{CheckedGraphFamilyResources, FamilyConstants},
};
use magnitude_state::LayerRef;
use seismic::{
    BackendName, HostHeap, NativeGraphLayout, NativeGraphMetadata, NativeGraphStorageBytes,
};

/// Each block's form, as the family of `plan` on `backend` under `limits`
/// serves it (`FamilyOutline::served`).
fn served_forms(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &magnitude_family_contracts::Decoder,
    state: &crate::StateResourcePlan,
    plan: &crate::TargetProgramPlan,
    limits: ResourceLimits,
) -> Vec<ServedForm> {
    let outline = FamilyOutline::of(backend, load, geometry, state, plan, limits).unwrap();
    (0..geometry.blocks.len()).map(|index| outline.served(index)).collect()
}

/// No block carries an operand into the next: one empty carry per block.
fn no_carries(geometry: &magnitude_family_contracts::Decoder) -> Vec<BlockCarries<crate::MixerProgramSlot>> {
    vec![BlockCarries::default(); geometry.blocks.len()]
}

#[cfg(test)]
mod token_rows_tests {
    use super::{TokenRow, TokenRows};

    #[test]
    fn a_token_row_is_held_from_the_step_that_writes_it_until_overwritten() {
        assert!(matches!(
            TokenRows::new(8, 0).find(3).unwrap(),
            TokenRow::None
        ));
        assert!(TokenRows::new(8, 2).find(8).is_err());

        let rows = TokenRows::new(8, 2);
        let TokenRow::Free(first) = rows.find(3).unwrap() else {
            panic!("a token no step wrote has a free slot")
        };
        // The slot is the token's only once the writing step is queued.
        assert!(matches!(rows.find(3).unwrap(), TokenRow::Free(_)));
        rows.hold(3, first);
        assert!(matches!(rows.find(3).unwrap(), TokenRow::Held(slot) if slot == first));
        let TokenRow::Free(second) = rows.find(4).unwrap() else {
            panic!("the other slot is free")
        };
        assert_ne!(second, first);
        rows.hold(4, second);
        assert!(matches!(rows.find(4).unwrap(), TokenRow::Held(slot) if slot == second));
        // A third token takes a slot from one of the two.
        let TokenRow::Free(third) = rows.find(5).unwrap() else {
            panic!("a full directory frees a slot")
        };
        rows.hold(5, third);
        assert!(matches!(rows.find(5).unwrap(), TokenRow::Held(slot) if slot == third));
        rows.overwrite(0..2);
        assert!(matches!(rows.find(5).unwrap(), TokenRow::Free(_)));
    }
}

#[cfg(test)]
mod kept_token_rows_tests {
    use super::super::entry::keep_tokens;
    use crate::programs::graph::draft::GraphDraft;
    use magnitude_kernels::selection_notice;
    use seismic::{BackendName, Dim, Element, NativeSpecialization, Tensor};

    fn i32_bytes(words: &[i32]) -> Vec<u8> {
        words.iter().flat_map(|word| word.to_le_bytes()).collect()
    }

    /// A step's host tokens reach the bound token rows on every step: an
    /// n-gram input or the chain reads them on every step, a prompt chunk's
    /// included.
    #[test]
    fn token_rows_are_copied_on_every_step() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let implementation = selection_notice::native_implementation(&device).unwrap().unwrap();
        let copy = selection_notice::native_for_device(
            &device,
            &implementation.default_specialization(&NativeSpecialization::new()).unwrap(),
        )
        .unwrap();
        let rows = 2u64;
        let (host, before) = ([7, 0, 9, 0], [-1, -1, -1, -1]);
        let mut graph = device.native_graph();
        let tokens = keep_tokens(&mut graph, &copy, &Dim::from(rows)).unwrap();
        let plan = GraphDraft::seal(graph).unwrap();
        let charges = seismic::Charges::tally(&device);
        let kept_rows = Tensor::from_host(&charges, Element::i32(), &[rows, 2], &i32_bytes(&before)).unwrap();
        let mut bindings = plan.bindings();
        bindings.set(&charges, &tokens.rows, &kept_rows).unwrap();
        let mut slot = plan.new_slot(&charges).unwrap();
        slot.write_input(&tokens.uploaded, &i32_bytes(&host)).unwrap();
        let (_, completion) = slot.attach(bindings, plan.new_outputs(&charges).unwrap()).unwrap().submit().unwrap();
        completion.wait().unwrap();
        assert_eq!(kept_rows.read_to_host().unwrap(), i32_bytes(&host));
    }
}

#[cfg(test)]
mod upload_region_tests {
    use super::{RunStage, block_upload_regions};

    /// A decode class runs the block whole; a prompt class its front, which
    /// writes the mixer's controls, and a back that writes a word. Each
    /// region holds the most any class's run in its place writes, so every
    /// class's runs fit regions of their own.
    #[test]
    fn a_block_takes_a_region_per_run_holding_the_most_any_class_writes() {
        let stages = |rows: u64| -> &'static [RunStage] {
            match rows {
                1 => &[RunStage::Whole],
                _ => &[RunStage::Front, RunStage::Combine],
            }
        };
        let upload = |rows: u64, stage: RunStage| match stage {
            RunStage::Whole | RunStage::Resident => 40,
            RunStage::Front => 100 * rows,
            RunStage::Combine => 4,
        };
        assert_eq!(block_upload_regions([1, 16, 512], stages, upload), vec![51_200, 4]);
        // A stage that writes nothing takes no region.
        assert_eq!(block_upload_regions([1], stages, |_, _| 0), Vec::<u64>::new());
    }

    /// A launch uploads each control once, in order; a read whose listing
    /// blocks are sealed for the most segments alone has its spans padded
    /// only while a prefill launch has fewer, and the region holds the
    /// largest segment class's upload, each control on a buffer boundary.
    #[test]
    fn launch_controls_pad_a_read_only_below_the_most_segments() {
        use super::{LaunchControl, LaunchControlLayout};
        let reads = magnitude_state::HistoryReads::of(&[], 1, 1).unwrap();
        let layout = LaunchControlLayout {
            padded: vec![false, true],
            picked: vec![None, None],
            units: vec![false, false],
            max_segments: 4,
            media_mask: false,
            region_bytes: 0,
        };
        let decode_rows = magnitude_kernels::constants::VERIFY_ROWS;
        let prefill_rows = decode_rows * 2;
        let controls = layout.controls(prefill_rows, 2, 1);
        let at = |control| {
            controls
                .iter()
                .find(|(of, _)| *of == control)
                .map(|(_, extents)| extents.clone())
        };
        assert_eq!(at(LaunchControl::Coordinates), Some(vec![prefill_rows, 4]));
        assert_eq!(
            at(LaunchControl::Visible { read: 0 }),
            Some(vec![prefill_rows, 2, 2])
        );
        assert_eq!(at(LaunchControl::Padded { read: 0 }), None);
        assert_eq!(
            at(LaunchControl::Padded { read: 1 }),
            Some(vec![prefill_rows, 4, 2])
        );
        assert_eq!(at(LaunchControl::Segments), Some(vec![2, 2]));
        // Each control once: coordinates, two reads' three and one padded,
        // five slot controls.
        assert_eq!(controls.len(), 1 + 3 * 2 + 1 + 5);
        for (control, _) in &controls {
            assert_eq!(controls.iter().filter(|(of, _)| of == control).count(), 1);
        }
        // At the most segments, or in a decode launch, nothing pads.
        for (rows, segments) in [(prefill_rows, 4), (decode_rows, 2)] {
            assert!(
                layout
                    .controls(rows, segments, 1)
                    .iter()
                    .all(|(of, _)| !matches!(of, LaunchControl::Padded { .. }))
            );
        }
        // Without history reads: coordinates and the slot controls, each
        // at a 256-byte boundary; the last, one slot's word.
        let plain = LaunchControlLayout::of(&reads, &[], &[], &[], false, 16, 4, 1).unwrap();
        assert_eq!(plain.region_bytes(), 5 * 256 + 4);
    }

    /// A picked Block read uploads only its rows' complete units in launch
    /// controls (its picks and candidate pool tables live in VRAM
    /// `GroupBuffers`); a selected read's keys' Block read uploads its rows'
    /// complete units and unit lists.
    #[test]
    fn launch_controls_hold_complete_units_for_picked_and_selected_reads() {
        use crate::programs::native_target_graph::classes::PickedRead;
        use super::{LaunchControl, LaunchControlLayout};
        let layout = LaunchControlLayout {
            padded: vec![false, false, false],
            picked: vec![
                Some(PickedRead { top: 2, pool_blocks: Some(8) }),
                Some(PickedRead { top: 3, pool_blocks: None }),
                None,
            ],
            units: vec![false, false, true],
            max_segments: 4,
            media_mask: false,
            region_bytes: 0,
        };
        let controls = layout.controls(16, 2, 1);
        let at = |control| {
            controls
                .iter()
                .find(|(of, _)| *of == control)
                .map(|(_, extents)| extents.clone())
        };
        assert_eq!(at(LaunchControl::Complete { read: 0 }), Some(vec![16]));
        assert_eq!(at(LaunchControl::Complete { read: 1 }), Some(vec![16]));
        assert_eq!(at(LaunchControl::Units { read: 0 }), None);
        assert_eq!(at(LaunchControl::Units { read: 1 }), None);
        // A selected read's keys' Block read takes its rows' complete units
        // and unit lists.
        assert_eq!(at(LaunchControl::Complete { read: 2 }), Some(vec![16]));
        assert_eq!(at(LaunchControl::Units { read: 2 }), Some(vec![16, 1, 2]));
        assert!(LaunchControl::Complete { read: 0 }.per_row());
    }
}

#[cfg(test)]
mod stateless_tail_tests {
    use super::{BlockTaps, TailBlockKind, trailing_run, windowed_tail_of};

    #[test]
    fn the_tail_is_the_trailing_run_of_stateless_blocks() {
        // Gemma 4 E2B: 35 blocks, the last 20 read shared history.
        assert_eq!(trailing_run(35, |index| index >= 15), 15);
        // A stateful block inside the run ends it.
        assert_eq!(trailing_run(35, |index| index >= 15 && index != 30), 31);
        // A stateful last block leaves no tail; nor do stateless leading blocks.
        assert_eq!(trailing_run(35, |index| index < 34), 35);
        assert_eq!(trailing_run(4, |_| false), 4);
        assert_eq!(trailing_run(4, |_| true), 0);
    }

    #[test]
    fn windowed_tail_derives_exact_deepseek41_receptive_fields() {
        // DeepSeek-V4.1: 40 blocks, last Full compressed KV producer = block 20,
        // 128-token sliding window on blocks 21..40, DSpark drafter window = 128.
        let ds4_kind = |index: usize| {
            if index <= 20 {
                TailBlockKind::Stateful
            } else {
                TailBlockKind::Window(128)
            }
        };
        let mut taps = vec![BlockTaps::default(); 40];
        // Tapped at block 33 output (within DSpark's 128-token window).
        taps[33].output = Some(0);
        let fields = windowed_tail_of(40, ds4_kind, &taps, Some(128));
        assert_eq!(fields[20], None, "block 20 owns pooled KV and stops the tail");
        assert_eq!(fields[21], Some(1 + 19 * 127), "exact 2,414-row receptive field at block 21");
        assert_eq!(fields[21], Some(2414));
        assert_eq!(fields[24], Some(1 + 16 * 127));
        assert_eq!(fields[39], Some(128), "final block needs 128 trailing rows");

        // An unbounded (full-attention) drafter tapping block 33 must stop the tail at 34.
        let fields_unbounded = windowed_tail_of(40, ds4_kind, &taps, None);
        assert_eq!(fields_unbounded[33], None);
        assert_eq!(fields_unbounded[34], Some(1 + 6 * 127));

        // Pure full-attention model has no windowed tail.
        let full = windowed_tail_of(8, |_| TailBlockKind::Stateful, &vec![BlockTaps::default(); 8], Some(1));
        assert!(full.iter().all(Option::is_none));
    }
}

#[cfg(test)]
mod shared_graph_tests {
    use super::*;
    use magnitude_family_contracts::WeightScope;

    /// Streamed layers at different homes of one group share a sealed
    /// graph when their blocks are of one shape, as the attention blocks of
    /// `qwen4exp_fixture_definition_of(4, 32)` are: so that graph reads each
    /// layer's home through its own ports (`policy[POLICY_HOME]`), which
    /// `ngram_steps_tests::a_whole_banks_shared_graphs_read_each_layers_own_experts`
    /// runs on the device.
    #[test]
    fn streamed_layers_at_different_homes_share_a_graph() {
        let (definition, load) = streamed_fixture_load();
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
        let codec = magnitude_state::KvCodec::Dense;
        let state = crate::ResourcePlanner::state_plan(
            &definition,
            &load,
            crate::PlannedMethod::Plain,
            codec,
            limits,
            crate::ResourceCapacity { domain_bytes: 1 << 30, tensor_operations: crate::TensorOperations::Absent, allocations: seismic::NativeAllocations::EXACT },
        )
        .unwrap();
        let plan = load.program_plan(&definition, codec).unwrap();
        let (_, tapped) = block_taps(plan.target(), &definition.decoder).unwrap();
        let served = served_forms(BackendName::Metal, &load, &definition.decoder, &state, plan.target(), limits);
        let shapes = block_graph_shapes(&load, &definition.decoder, &state, &tapped, &no_carries(&definition.decoder), None, &served).unwrap();
        let bank = load.expert_bank().unwrap();
        let home = |index: usize| bank.block_layer(index).map(|layer| bank.home(layer));
        assert_eq!(shapes[1], shapes[2], "the first two attention blocks share a graph");
        assert_ne!(home(1), home(2), "at different homes of one group");
        assert!(home(1).is_some());
    }

    /// Two Full layers of one form (both pools softmax-gated) share one block
    /// plan, which therefore names neither one's pooled source: each block
    /// binds its own at run time (`PickedSource::pooled`). A mean pool beside
    /// a gated one is another form and another plan. These are
    /// `compressed_layers_decode_equals_prefill`'s shared-plan case and its
    /// control.
    #[test]
    fn two_full_layers_of_one_form_share_one_plan() {
        use crate::operators::attention::tests::selected::{CompressedForm, compressed};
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
        for (second_gated, shared) in [(true, true), (false, false)] {
            let (definition, manifest) = compressed(CompressedForm::TwoFull { second_gated });
            let selection = crate::ComponentSelection { head: false, vision: false };
            let layout = crate::resident_layout(crate::ExecutionPath::Native, BackendName::Cpu);
            let load = ModelLoadPlan::derive(&manifest, &definition, selection, layout, crate::PlannedMethod::Plain, limits)
                .unwrap();
            let codec = magnitude_state::KvCodec::Dense;
            let state = crate::ResourcePlanner::state_plan(
                &definition,
                &load,
                crate::PlannedMethod::Plain,
                codec,
                limits,
                crate::ResourceCapacity { domain_bytes: 1 << 30, tensor_operations: crate::TensorOperations::Absent, allocations: seismic::NativeAllocations::EXACT },
            )
            .unwrap();
            let plan = load.program_plan(&definition, codec).unwrap();
            let (_, tapped) = block_taps(plan.target(), &definition.decoder).unwrap();
            let served = served_forms(BackendName::Cpu, &load, &definition.decoder, &state, plan.target(), limits);
            let shapes = block_graph_shapes(&load, &definition.decoder, &state, &tapped, &no_carries(&definition.decoder), None, &served).unwrap();
            assert_eq!(shapes[0] == shapes[1], shared, "second pool gated {second_gated}: the blocks share a plan");
        }
    }

    /// The Qwen4Exp fixture with four attention blocks of 32 experts, its
    /// experts streamed at the bank's floor on Metal.
    fn streamed_fixture_load() -> (magnitude_family_contracts::ModelDefinition, ModelLoadPlan) {
        use crate::planning::fixtures::{qwen4exp_fixture_definition_of, streamed_experts_manifest};
        let backend = BackendName::Metal;
        let definition = qwen4exp_fixture_definition_of(4, 32);
        let manifest = streamed_experts_manifest(&definition);
        let selection = crate::ComponentSelection { head: false, vision: false };
        let resident = ModelLoadPlan::derive(&manifest, &definition, selection, crate::resident_layout(crate::ExecutionPath::Native, backend), crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS).unwrap();
        let host = crate::planning::HostTier::Unified(crate::planning::Parking::InKernels);
        let substrate = crate::planning::bank_substrate(
            backend,
            seismic::NativeAllocations::EXACT,
            Some(host),
            backend.fills_beside_compute(),
            false,
            &definition,
        )
        .unwrap();
        let load = resident.with_expert_bank_at_floor(&definition, substrate).unwrap();
        (definition, load)
    }

    /// A block's streamed layer is its feed-forward's, the sublayer's own or
    /// a parallel sublayer's routed branch (Gemma 4's experts): each block's
    /// bank calls (`BankRun::fill_followed`, `BankRun::block_sampled`) find
    /// it where the bank holds the branch, which the sublayer's own scope
    /// names no layer of.
    #[test]
    fn a_blocks_streamed_layer_is_its_feed_forwards_own_or_branch() {
        let (_, load) = streamed_fixture_load();
        let bank = load.expert_bank().unwrap();
        let own = (0..bank.layers().len()).map(|layer| (bank.block_layer(layer_block(bank, layer)).unwrap(), layer)).collect::<Vec<_>>();
        let layers = bank
            .layers()
            .iter()
            .cloned()
            .map(|mut layer| {
                let WeightScope::TargetSublayer(sublayer) = layer.scope else {
                    panic!("the fixture's streamed layers are sublayers")
                };
                layer.scope = WeightScope::TargetBranch { sublayer, branch: 1 };
                layer
            })
            .collect();
        let branched = bank.clone().with_layers(crate::planning::BankLayers::new(layers).unwrap());
        for (found, layer) in own {
            assert_eq!(found, layer);
            let block = layer_block(&branched, layer);
            assert!(branched.layer(block_scopes(block).unwrap()[1]).is_none(), "the sublayer names no branch layer");
            assert_eq!(branched.block_layer(block), Some(layer), "block {block}");
        }
    }

    fn layer_block(bank: &crate::ExpertBankPlan, layer: usize) -> usize {
        match bank.layers()[layer].scope {
            WeightScope::TargetSublayer(sublayer) | WeightScope::TargetBranch { sublayer, .. } => sublayer.block as usize,
            scope => panic!("{scope:?} is no block's"),
        }
    }
}

#[cfg(test)]
mod resource_template_tests {
    use super::*;
    use crate::{
        ComponentSelection, ExecutionPath, PlannedMethod, ResourceCapacity, ResourcePlanner,
        assessment::fixtures::{DeclaredFeedForward, QWEN35_CONFIGURATIONS, declared_model},
        resident_layout,
    };
    use magnitude_state::KvCodec;

    /// A load whose blocks tap for a separate draft holds, of each tapped
    /// block, the graphs a load without the drafter runs, for each class a
    /// launch none of whose rows demands features takes: certified into
    /// the drafter-free family's layouts, and of no other class.
    #[test]
    fn a_tapped_block_holds_its_drafter_free_graphs_of_untapped_launches() {
        use super::super::{certify::certify_target_and_undrafted, classes::Holder};
        use crate::planning::fixtures::{LIMITS, separate_draft_fixture};
        let (definition, manifest) = separate_draft_fixture(false);
        let geometry = &definition.decoder;
        let method = PlannedMethod::DFlash { proposals: 3, widths: crate::DraftWidths::Adaptive };
        for backend in [BackendName::Cpu, BackendName::Metal, BackendName::Cuda, BackendName::Vulkan] {
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                ComponentSelection { head: true, vision: false },
                resident_layout(ExecutionPath::Native, backend),
                method,
                LIMITS,
            )
            .unwrap();
            let state = ResourcePlanner::state_plan(
                &definition,
                &load,
                method,
                KvCodec::Dense,
                LIMITS,
                ResourceCapacity { domain_bytes: 1 << 30, tensor_operations: crate::TensorOperations::Absent, allocations: seismic::NativeAllocations::EXACT },
            )
            .unwrap();
            let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
            let [tapped, undrafted] = certify_target_and_undrafted(
                backend,
                &load,
                geometry,
                &state,
                plan.target(),
                LIMITS,
                crate::PassLaunches::whole_chain(LIMITS),
            )
            .unwrap();
            let outline = &tapped.outline;
            let taps = (0..geometry.blocks.len()).filter(|&index| outline.untapped(index).is_some()).collect::<Vec<_>>();
            assert!(!taps.is_empty(), "{backend:?}: the draft taps a block");
            for index in 0..geometry.blocks.len() {
                let untapped = &tapped.untapped[index];
                if !taps.contains(&index) {
                    assert!(untapped.is_empty(), "{backend:?} block {index}");
                    continue;
                }
                assert_eq!(outline.untapped(index), Some(undrafted.outline.shapes[index].clone()));
                // Each run topology the drafter-free family certifies, into
                // its very layout.
                let runs = |graphs: &std::collections::BTreeMap<super::super::classes::Topology, super::super::certify::CertifiedBlockGraph>| {
                    graphs
                        .iter()
                        .filter(|(&(.., stage, _), _)| matches!(stage, Stage::Run(_)))
                        .map(|(topology, graph)| (*topology, graph.layout.storage_bytes()))
                        .collect::<Vec<_>>()
                };
                assert_eq!(runs(untapped), runs(&undrafted.blocks[index]), "{backend:?} block {index}");
            }
            // An untapped graph for every run class of a tapped block of at
            // most `untapped_rows`, sealed or shared, and none other.
            let enumeration = enumerate_block_graphs(
                outline,
                &tapped.served,
                tapped.passes,
                &state,
                plan.target(),
                BlockOutputScales::Planned(UnreadScales::Distinct),
                |index, form, stage| tapped.stage_axes.of(index, form, stage),
            )
            .unwrap();
            let mut expected = enumeration
                .sealing
                .iter()
                .copied()
                .chain(enumeration.sharing.iter().map(|&(index, class, _)| (index, class)))
                .filter(|&(index, ((rows, ..), stage))| {
                    taps.contains(&index) && matches!(stage, Stage::Run(_)) && rows <= outline.untapped_rows
                })
                .collect::<Vec<_>>();
            expected.sort_unstable();
            let mut untapped = enumeration
                .untapped_sealing
                .iter()
                .copied()
                .chain(enumeration.untapped_sharing.iter().map(|&(index, class, holder)| {
                    match holder {
                        Holder::Block(block) => assert!(!taps.contains(&block)),
                        Holder::Untapped(first) => assert!(first < index && taps.contains(&first)),
                    }
                    (index, class)
                }))
                .collect::<Vec<_>>();
            untapped.sort_unstable();
            assert!(!untapped.is_empty(), "{backend:?}");
            assert_eq!(untapped, expected, "{backend:?}");
            // A decode launch runs a tapped block's either form, as its rows
            // demand features or not, so the family keeps both live for each
            // launch in flight: its pins hold more graphs than the
            // drafter-free family's, one each of the same launches.
            assert_eq!(outline.untapped_rows, LIMITS.decode_rows(), "{backend:?}");
            assert!(
                tapped.graphs.pinned.graphs > undrafted.graphs.pinned.graphs,
                "{backend:?}: {:?} pins no more than the drafter-free {:?}",
                tapped.graphs.pinned,
                undrafted.graphs.pinned
            );
        }
    }

    /// Identical sublayers may share an interior graph, but neither the
    /// widening entry nor the exit mix may disappear through that sharing.
    #[test]
    fn stream_boundaries_keep_their_own_block_graphs() {
        use crate::planning::fixtures::{fixture_manifest, hyper_connection_fixture_definition};
        let mut definition = hyper_connection_fixture_definition();
        let manifest = fixture_manifest(&definition);
        // Tied weights make the four sublayers identical in every respect.
        definition.decoder.blocks = vec![definition.decoder.blocks[0].clone(); 4];
        let backend = BackendName::Cuda;
        let codec = KvCodec::Dense;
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
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            resident_layout(ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            limits,
        )
        .unwrap();
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            codec,
            limits,
            ResourceCapacity {
                domain_bytes: 1 << 30,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        let geometry = &definition.decoder;
        let plan = load.program_plan(&definition, codec).unwrap();
        let (_, tapped) = block_taps(plan.target(), geometry).unwrap();
        let served = served_forms(backend, &load, geometry, &state, plan.target(), limits);
        let shapes = block_graph_shapes(&load, geometry, &state, &tapped, &no_carries(geometry), None, &served).unwrap();
        assert_ne!(shapes[0], shapes[1], "stream widening cannot be shared");
        assert_eq!(shapes[1], shapes[2], "interior graphs still share");
        assert_ne!(shapes[2], shapes[3], "the exit mix cannot be omitted");
        let passes = Passes { region: 64, launches: 1 };
        let outline = FamilyOutline {
            row_classes: vec![1, 64],
            largest_rows: 64,
            ..FamilyOutline::of(backend, &load, geometry, &state, plan.target(), limits).unwrap()
        };
        let enumeration = enumerate_block_graphs(
            &outline,
            &block_served(&outline, geometry, passes).unwrap(),
            passes,
            &state,
            plan.target(),
            BlockOutputScales::Planned(UnreadScales::Equal),
            |index, _, _| super::super::classes::ClassAxes {
                segments: outline.keeps[index].history(),
                slots: outline.keeps[index].bank(),
                listed: outline.keeps[index].history(),
            },
        )
        .unwrap();
        assert!(!enumeration.sharing.is_empty());
        assert!(
            enumeration
                .sharing
                .iter()
                .all(|&(index, _, first)| index == 2 && first == 1)
        );
        for boundary in [0, 3] {
            assert!(
                enumeration
                    .sealing
                    .iter()
                    .any(|&(index, _)| index == boundary)
            );
        }
    }

    /// The 512-row attention class workspaces of one model on Metal over
    /// K8/V4 history: the family's, each listing class's and that of the class
    /// that lists none, with the store's reservation of history rows.
    struct Charged {
        reservation: u64,
        /// The family's decode-only startup floor workspace (`rows <= VERIFY_ROWS`).
        decode_floor: u64,
        /// The family's 1-place prefill floor workspace (`rows > VERIFY_ROWS`).
        family: u64,
        /// The largest workspace of the block's exact 512-row classes.
        largest: u64,
        listed: Vec<u64>,
        unlisted: u64,
    }

    fn charged(
        (kv_heads, head_width): (u64, u64),
        context: u64,
        domain_bytes: u64,
        tensor_operations: bool,
    ) -> Charged {
        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 512,
            max_selected_rows: 64,
            max_drafting_slots: 64,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut configuration = QWEN35_CONFIGURATIONS[0];
        configuration.blocks = configuration.attention_interval;
        configuration.kv_heads = kv_heads;
        configuration.head_width = head_width;
        let (mut definition, manifest) = declared_model(&configuration);
        definition.decoder.context_limit = context;
        let backend = BackendName::Metal;
        let codec = KvCodec::AffineK8V4;
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            resident_layout(ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            limits,
        )
        .unwrap();
        let plan = load.program_plan(&definition, codec).unwrap();
        let index = plan
            .target()
            .blocks()
            .iter()
            .position(|slot| matches!(slot.mixer(), crate::MixerProgramSlot::Attention(_)))
            .unwrap();
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            codec,
            limits,
            ResourceCapacity {
                domain_bytes,
                tensor_operations: crate::TensorOperations::of(tensor_operations),
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        let certificate = certify_target_family::<seismic::NativeGraphLayout>(
            backend,
            &load,
            &definition.decoder,
            &state,
            plan.target(),
            limits,
            crate::PassLaunches::whole_chain(limits),
        )
        .unwrap();
        let decode_floor = certificate.resources.storage.workspace;
        let family = certificate.prefill_floor_workspace;
        let all_prefill_max = certificate
            .blocks
            .iter()
            .flat_map(|map| map.iter())
            .filter(|(&(row_form, .., stage, _), _)| {
                !row_form.is_decode() || matches!(stage, Stage::Once(_))
            })
            .map(|(_, g)| g.layout.storage_bytes().workspace)
            .max()
            .unwrap_or(0);
        assert_eq!(
            family, all_prefill_max,
            "the family's prefill floor workspace is its largest prefill class's"
        );
        let attention_certified_prefill = certificate.blocks[index]
            .iter()
            .filter(|(&(row_form, .., stage, _), _)| {
                !row_form.is_decode() || matches!(stage, Stage::Once(_))
            })
            .map(|(_, g)| g.layout.storage_bytes().workspace)
            .max()
            .unwrap_or(0);
        // The load's assessment charges the family's decode floor workspace and
        // elastic prefill workspace arena, and every exact 512-row class of the
        // block seals into the layout the family certified for it and is
        // charged in the prefill floor.
        let assessed = crate::AssessmentGraphResourceBounds::derive(
            &definition,
            &load,
            &state,
            PlannedMethod::Plain,
            codec,
            limits,
            backend,
        )
        .unwrap();
        assert_eq!(assessed.target.charge.workspace_bytes, decode_floor);
        assert_eq!(
            *assessed.target.prefill_arena.at(crate::PassLaunches::FLOOR),
            if family > decode_floor { family } else { 0 }
        );
        let max_segments = state.target_state().span_limit().next_power_of_two() as u64;
        let listings =
            block_listings(&state, backend, plan.target().blocks()[index], index, 512).unwrap();
        // Tensor operations read every head's history decoded; without
        // them the co-issue form reads 128-, 256- and 512-column heads'.
        assert_eq!(
            listings.tiles.is_empty(),
            !(tensor_operations || matches!(head_width, 128 | 256 | 512))
        );
        let mut most = 0;
        for class in block_classes(BlockKeeps::History, 512, 512, max_segments, &listings, false)
        {
            let (graph, _, _) = checked_block_graph_draft(
                NativeGraphMetadata::new(backend),
                plan.target().blocks()[index],
                None,
                BlockGraphInputs::of_class(
                    &load,
                    &definition.decoder,
                    &state,
                    index,
                    (class, Stage::Run(RunStage::Whole)),
                    class.0,
                    BlockCarries::default(),
                    certificate.outline.served(index),
                ),
            )
            .unwrap();
            let layout = &certificate.blocks[index][&class_topology((class, Stage::Run(RunStage::Whole)))].layout;
            let charged = graph.seal_with_layout(layout).unwrap();
            assert!(
                charged.within(layout.storage_bytes()),
                "charged {charged:?} outside layout {:?}",
                layout.storage_bytes()
            );
            assert!(layout.storage_bytes().workspace <= family);
            most = most.max(layout.storage_bytes().workspace);
        }
        let class = |listed| {
            checked_block_graph_resources(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                index,
                (512, 1, 1, listed, 0),
            )
            .unwrap()
            .0
            .workspace
        };
        // One request's worth of tiles is the largest listing: its context
        // and the rows appended within one advance (a causal reader of
        // compressed history reads them through their reserved
        // destinations), each in at most two partial pages.
        let history = state
            .target_state()
            .layer_history(LayerRef::Target(index as u32))
            .unwrap()
            .store;
        if let Some(&most) = listings.tiles.last() {
            assert!(
                most * 256
                    <= context + limits.max_launch_rows as u64 + 4 * u64::from(history.page_rows)
            );
        }
        assert_eq!(
            attention_certified_prefill, most,
            "the attention block's certified prefill workspace is its largest 512-row class's"
        );
        Charged {
            reservation: history.rows as u64,
            decode_floor,
            family,
            largest: most,
            listed: listings.tiles.iter().map(|&tiles| class(tiles)).collect(),
            unlisted: class(0),
        }
    }

    /// An attention block's graph scratch follows neither the store's
    /// reservation of history rows (an address-space ceiling from the
    /// device's bytes) nor the context limit: on Metal over K8/V4 history
    /// every 512-row class that lists tiles is charged at least what the
    /// class that lists none is, each over the configurations it admits;
    /// the attention block's certified prefill workspace equals its largest
    /// 512-row class's, the family's decode and prefill floors match
    /// assessment, and all hold the same bytes with and without tensor
    /// operations.
    #[test]
    fn attention_graph_scratch_follows_neither_the_reservation_nor_the_context() {
        for heads in [(4, 256), (1, 128), (2, 128), (1, 256), (2, 512), (4, 512)] {
            for context in [65_536, 262_144] {
                let plain = charged(heads, context, 8 << 30, false);
                let small = charged(heads, context, 8 << 30, true);
                let large = charged(heads, context, 256 << 30, true);
                assert!(large.reservation > small.reservation);
                assert!(!small.listed.is_empty());
                eprintln!(
                    "kv heads and width {heads:?}, context {context}, reservation {} / {} rows: family {} bytes, largest class {} bytes, 512-row attention class {} bytes listing none and {:?} listing",
                    small.reservation,
                    large.reservation,
                    small.family,
                    small.largest,
                    small.unlisted,
                    small.listed
                );
                assert!(
                    small.largest <= small.family,
                    "{heads:?} at {context}: the attention block's largest 512-row class ({}) exceeds the family's prefill floor ({})",
                    small.largest,
                    small.family
                );
                for &listed in small
                    .listed
                    .iter()
                    .chain(&large.listed)
                    .chain(&plain.listed)
                {
                    assert!(listed >= small.unlisted, "{heads:?} at {context}: a listing class {listed} below the unlisted {}", small.unlisted);
                }
                assert_eq!(
                    (small.decode_floor, small.family, small.largest, small.unlisted),
                    (large.decode_floor, large.family, large.largest, large.unlisted),
                    "{heads:?} at {context}: graph scratch follows the history reservation"
                );
                assert_eq!(
                    (plain.decode_floor, plain.family, plain.largest, plain.unlisted),
                    (small.decode_floor, small.family, small.largest, small.unlisted)
                );
                assert_eq!(
                    charged(heads, context, 256 << 30, false).family,
                    plain.family
                );
            }
        }
    }

    /// A chain's launches run in one submission, and at a split block a
    /// merge set of one run makes a pass of each run: a chain of 29
    /// launches of 512 rows runs 29 passes of 512 rows there, where a
    /// launch alone runs one. On CUDA, where one graph serves one run of
    /// its shape a submission, the family holds a graph for each, beyond
    /// one each its launches hold. For every chain length and merge set,
    /// what the group runs of its once graphs beyond one each, walked by
    /// the engine's own split (`Passes::sets`), is within what the census
    /// holds for the chain (`LaunchGraphs::chained`); where a graph updates
    /// in flight it holds none.
    #[test]
    fn a_chain_holds_a_graph_for_every_pass_it_runs() {
        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 64,
            max_selected_rows: 64,
            max_drafting_slots: 64,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::new(29).unwrap(),
            conversations: std::num::NonZeroUsize::MIN,
        };
        let mut configuration = QWEN35_CONFIGURATIONS[3];
        configuration.blocks = configuration.attention_interval;
        let (definition, manifest) = declared_model(&configuration);
        for backend in [BackendName::Cuda, BackendName::Metal] {
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                ComponentSelection { head: false, vision: false },
                resident_layout(ExecutionPath::Native, backend),
                PlannedMethod::Plain,
                limits,
            )
            .unwrap();
            let capacity = ResourceCapacity { domain_bytes: 64 << 30, tensor_operations: crate::TensorOperations::Absent, allocations: seismic::NativeAllocations::EXACT };
            let state =
                ResourcePlanner::state_plan(&definition, &load, PlannedMethod::Plain, KvCodec::Dense, limits, capacity).unwrap();
            let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
            let certificate =
                certify_target_family::<seismic::NativeGraphLayout>(backend, &load, &definition.decoder, &state, plan.target(), limits, crate::PassLaunches::whole_chain(limits))
                    .unwrap();
            let chained = &certificate.graphs.chained;
            if backend.graphs_update_in_flight() {
                assert!(chained.is_empty(), "{backend:?}");
                continue;
            }
            assert_eq!(chained.len(), 28);
            let passes = certificate.passes;
            assert_eq!(passes.region, 512);
            let once = |index: usize, stage: OnceStage, rows: u64| {
                let first = certificate.outline.first_of_shape(index);
                certificate.blocks[first][&class_topology(once_class(rows, stage))].layout.storage_bytes().recorded
            };
            let split = certificate
                .served
                .iter()
                .enumerate()
                .filter(|(_, block)| block.split.is_some())
                .map(|(index, block)| (index, block.form.streams))
                .collect::<Vec<_>>();
            assert!(!split.is_empty());
            let further = |launches: usize, merged: usize| {
                let mut lengths = std::collections::BTreeMap::<usize, u64>::new();
                for set in passes.sets(launches, merged) {
                    *lengths.entry(set.len()).or_default() += 1;
                }
                split.iter().fold(seismic::GraphCensus::default(), |census, &(index, streams)| {
                    let census = lengths.iter().fold(census, |census, (&length, &count)| {
                        census.plus(once(index, OnceStage::Pass, passes.of_chain(length)).times(count - 1).unwrap()).unwrap()
                    });
                    match streams {
                        true => census
                            .plus(once(index, OnceStage::Fill, passes.rows()).times(launches as u64 - 1).unwrap())
                            .unwrap(),
                        false => census,
                    }
                })
            };
            for launches in 2..=29 {
                for merged in 1..=launches {
                    assert!(
                        further(launches, merged).within(chained[launches - 2]),
                        "{launches} launches, merge sets of {merged}: {:?} beyond {:?}",
                        further(launches, merged),
                        chained[launches - 2]
                    );
                }
            }
            // Merge sets of one run: 29 passes of 512 rows at each split
            // block, 28 of them beyond the launch's own.
            let single = split
                .iter()
                .fold(seismic::GraphCensus::default(), |census, &(index, _)| {
                    census.plus(once(index, OnceStage::Pass, 512).times(28).unwrap()).unwrap()
                });
            assert!(single.graphs >= 28 && single.within(chained[27]), "{single:?} beyond {:?}", chained[27]);
            assert!(
                certificate.graphs.held(29).unwrap().graphs
                    >= certificate.graphs.pinned.graphs * 28 + certificate.graphs.union.graphs + single.graphs
            );
        }
    }

    /// Every exact entry and block class seals into the layout certified for
    /// its structural regime and is charged that layout, and the family
    /// charges exactly the binding constants the exact classes bind.
    #[test]
    fn every_exact_target_class_seals_into_its_certified_layout() {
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
        // Qwen3.6 with its odd blocks' experts pruned to half: routed layers
        // of two shapes, which every routed layer's views of one buffer of
        // each value serve.
        let mut pruned = QWEN35_CONFIGURATIONS[3];
        if let DeclaredFeedForward::Routed { odd_experts, .. } = &mut pruned.feed_forward {
            *odd_experts = 128;
        }
        for mut configuration in [QWEN35_CONFIGURATIONS[0], QWEN35_CONFIGURATIONS[3], pruned] {
            // One recurrent and one attention block shape.
            configuration.blocks = configuration.attention_interval;
            let (definition, manifest) = declared_model(&configuration);
            for (backend, codec, chain) in [
                BackendName::Cpu,
                BackendName::Metal,
                BackendName::Cuda,
                BackendName::Vulkan,
            ]
            .into_iter()
            .flat_map(|backend| [KvCodec::Dense, KvCodec::AffineK8V4].map(|codec| (backend, codec)))
            .flat_map(|(backend, codec)| [1, 2].map(|chain| (backend, codec, chain)))
            {
                let limits = ResourceLimits {
                    chain_capacity: std::num::NonZeroUsize::new(chain).unwrap(),
                    ..limits
                };
                let load = ModelLoadPlan::derive(
                    &manifest,
                    &definition,
                    ComponentSelection {
                        head: false,
                        vision: false,
                    },
                    resident_layout(ExecutionPath::Native, backend),
                    PlannedMethod::Plain,
                    limits,
                )
                .unwrap();
                let state = ResourcePlanner::state_plan(
                    &definition,
                    &load,
                    PlannedMethod::Plain,
                    codec,
                    limits,
                    ResourceCapacity {
                        domain_bytes: 64 * 1024 * 1024 * 1024,
                        tensor_operations: crate::TensorOperations::Absent,
                        allocations: seismic::NativeAllocations::EXACT,
                    },
                )
                .unwrap();
                let plan = load.program_plan(&definition, codec).unwrap();
                let certificate = certify_target_family(
                    backend,
                    &load,
                    &definition.decoder,
                    &state,
                    plan.target(),
                    limits,
                    crate::PassLaunches::whole_chain(limits),
                )
                .unwrap();
                let geometry = &definition.decoder;
                let max_segments = state.target_state().span_limit().next_power_of_two() as u64;
                let weight = load.weight(TARGET_TABLE).unwrap();
                let elements = [("EW", weight.resident), ("A", activation(geometry))];
                // The graphs a load seals and their plans' host heap, from
                // each exact class's own topology: blocks of one shape seal
                // one plan per class (no block here reads a layer scale).
                // Each block drafts with the operand carries its certificate
                // holds (`block_carries`), which its shape holds.
                let carries = &certificate.outline.carries;
                let shapes = &certificate.outline.shapes;
                let sealed = std::cell::Cell::new((0usize, HostHeap::default()));
                let seen_layouts = std::cell::RefCell::new(std::collections::HashSet::<u64>::new());
                let seals = |graph: &NativeGraphMetadata, layout: &NativeGraphLayout| {
                    let (graphs, mut held) = sealed.get();
                    held = held.plus(graph.plan_heap()).unwrap();
                    if seen_layouts.borrow_mut().insert(layout.identity()) {
                        held = held.plus(graph.topology_heap()).unwrap();
                    }
                    sealed.set((graphs + 1, held));
                };
                let owned = std::cell::Cell::new(HostHeap::default());
                let shared = FamilyConstants::default();
                let fits =
                    |graph: NativeGraphMetadata, layout: &NativeGraphLayout, class: String| {
                        // Every class of a regime seals a plan of the heap
                        // its layout plans.
                        assert_eq!(
                            graph.plan_heap(),
                            layout.plan_heap(),
                            "{} {backend:?} {class} plan heap",
                            configuration.model
                        );
                        assert_eq!(
                            graph.topology_heap(),
                            layout.topology_heap(),
                            "{} {backend:?} {class} topology heap",
                            configuration.model
                        );
                        let charged = graph.seal_with_layout(layout).unwrap_or_else(|error| {
                            panic!(
                            "{} {backend:?} {class} cannot seal into its certified layout: {error}",
                            configuration.model
                        )
                        });
                        assert!(
                            charged.within(layout.storage_bytes()),
                            "{backend:?} {class}: charged {charged:?} outside layout {:?}",
                            layout.storage_bytes()
                        );
                    };
                let constants = std::cell::RefCell::new(CheckedGraphFamilyResources::new());
                let chain_rows = chain_rows(64, limits).unwrap();
                let passes = certificate.passes;
                let pass_rows = passes.rows();
                assert!(pass_rows <= chain_rows && passes.region == 64, "{passes:?}");
                let served = &certificate.served[..];
                // Resident experts split only to merge a chain's launches.
                for (index, block) in served.iter().enumerate() {
                    let routed = block_routed(geometry, index).unwrap().is_some();
                    assert_eq!(block.split.is_some(), routed && chain > 1);
                }
                // Each merged experts buffer is as long as the longest layer's.
                let lengths = served
                    .iter()
                    .filter_map(|block| block.split.as_ref())
                    .map(|split| split.merged.experts.1.iter().product::<u64>())
                    .collect::<Vec<_>>();
                if let Some(split) = GroupExtents::of(None, None, None, None, &served, chain_rows).split {
                    assert_eq!(split.merged.experts.1, [*lengths.iter().max().unwrap()]);
                }
                // Each staged class's graph, drafted alone, fits its
                // certified layout and owns what it plans.
                let check = |index: usize, staged: StagedClass| {
                    let ((rows, ..), stage) = staged;
                    let (graph, mut block_constants, block_owned) = checked_block_graph_draft(
                        NativeGraphMetadata::new(backend),
                        plan.target().blocks()[index],
                        None,
                        BlockGraphInputs::of_class(
                            &load,
                            geometry,
                            &state,
                            index,
                            staged,
                            if stage == Stage::Once(OnceStage::Pass) { rows } else { pass_rows },
                            carries[index],
                            certificate.outline.served(index),
                        ),
                    )
                    .unwrap();
                    let certified = &certificate.blocks[index][&class_topology(staged)];
                    assert_eq!(
                        block_owned, certified.owned,
                        "{} {backend:?} block {index} {staged:?} owned vectors",
                        configuration.model
                    );
                    if !(0..index).any(|first| shapes[first] == shapes[index]) {
                        seals(&graph, &certified.layout);
                        owned.set(owned.get().plus(block_owned).unwrap());
                    }
                    for constant in &mut block_constants {
                        shared.share(constant);
                    }
                    fits(graph, &certified.layout, format!("block {index} {staged:?}"));
                    constants.borrow_mut().include(NativeGraphStorageBytes::default(), block_constants);
                };
                for rows in magnitude_batching::row_classes(limits.max_launch_rows)
                    .into_iter()
                    .map(|rows| rows as u64)
                {
                    for source in [EntryTokens::Uploaded, EntryTokens::Selected] {
                        let landing = CheckedLandingEntries::of(&load, TARGET_TABLE).unwrap();
                        let graph = entry_graph_topology(
                            NativeGraphMetadata::new(backend),
                            &elements,
                            None,
                            load.copies_token_rows().then_some(&[][..]),
                            load.notifies_selection(),
                            landing.as_ref().map(CheckedLandingEntries::entries),
                            load.keeps_token_rows(),
                            load.fronts_target(),
                            &weight,
                            EntryWidth {
                                hidden: &seismic::Dim::from(geometry.hidden),
                                transform: crate::programs::native_target_graph::entry::transform_arguments(embedding_transform(geometry)),
                                rht_mode: crate::programs::native_target_graph::entry::embedding_rht_mode(geometry, weight.resident),
                            },
                            &seismic::Dim::from(rows),
                            source,
                        )
                        .unwrap()
                        .graph;
                        seals(&graph, &certificate.entries[&source]);
                        fits(
                            graph,
                            &certificate.entries[&source],
                            format!("entry rows={rows}"),
                        );
                    }
                    for (index, block) in geometry.blocks.iter().enumerate() {
                        for class in block_classes(
                            paired_block(block).unwrap().keeps(),
                            rows,
                            limits.max_launch_slots as u64,
                            max_segments,
                            &block_listings(
                                &state,
                                backend,
                                plan.target().blocks()[index],
                                index,
                                rows,
                            )
                            .unwrap(),
                            slot_scores(plan.target().blocks()[index]),
                        ) {
                            for &stage in block_stages(&served, index, class.0) {
                                let axes = certificate.stage_axes.of(
                                    index,
                                    crate::programs::graph::RowForm::of(class.0),
                                    stage,
                                );
                                if axes.project(class) == class {
                                    check(index, (class, Stage::Run(stage)));
                                }
                            }
                        }
                    }
                }
                for (index, block) in served.iter().enumerate() {
                    for (stage, rows) in once_graphs(block.form.streams, block.form.split, passes) {
                        check(index, once_class(rows, stage));
                    }
                }
                let floor = GroupExtents::of(None, None, None, None, &[], 64)
                    .with_operand_carry(certificate.group.operand_carry, 1);
                assert_eq!(
                    certificate.resources.binding_constant_bytes,
                    constants.into_inner().finish().unwrap().binding_constant_bytes
                        + floor.bytes().unwrap(),
                    "{} {backend:?} {codec:?} constants",
                    configuration.model
                );
                assert!(certificate.sealed.exact());
                let planned = certificate.sealed.at_most;
                assert!(planned.plans.bytes > 0 && planned.owned.bytes > 0);
                assert_eq!(
                    (planned.graphs, planned.plans),
                    sealed.get(),
                    "{} {backend:?} {codec:?} sealed graphs",
                    configuration.model
                );
                assert_eq!(
                    planned.owned,
                    owned.get(),
                    "{} {backend:?} {codec:?} owned vectors",
                    configuration.model
                );
                // The values the exact classes bind, each held once, are
                // the ones the plan counted.
                assert_eq!(
                    certificate.sealed.constants,
                    shared.host_heap().unwrap(),
                    "{} {backend:?} {codec:?} constant values",
                    configuration.model
                );
            }
        }
    }

    /// Both resident (unbanked) and banked plans honor their planned pass
    /// budget (`PassLaunches`, bounded only by `chain_capacity`) even when
    /// `OnceStage::Pass` exceeds the non-pass launch workspace arena, growing
    /// the workspace arena and charging both the workspace and pass buffers
    /// directly so `execution_plan` is the single owner of `PassLaunches`.
    #[test]
    fn planned_pass_is_honored_and_charged_for_resident_and_banked_loads() {
        use crate::planning::fixtures::{LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest};
        let backend = BackendName::Metal;
        let chain = 64;
        let limits = ResourceLimits { chain_capacity: std::num::NonZeroUsize::new(chain).unwrap(), ..LIMITS };
        let definition = qwen4exp_fixture_definition_of(4, 32);
        let manifest = streamed_experts_manifest(&definition);
        let selection = ComponentSelection { head: false, vision: false };
        let derived = ModelLoadPlan::derive(&manifest, &definition, selection, resident_layout(ExecutionPath::Native, backend), PlannedMethod::Plain, limits).unwrap();
        let capacity = ResourceCapacity { domain_bytes: 64 << 30, tensor_operations: crate::TensorOperations::Absent, allocations: seismic::NativeAllocations::EXACT };
        let state = ResourcePlanner::state_plan(&definition, &derived, PlannedMethod::Plain, KvCodec::Dense, limits, capacity).unwrap();
        let plan = derived.program_plan(&definition, KvCodec::Dense).unwrap();
        let budget = derived.pass(limits);
        assert_eq!(budget.get(), chain);

        // Resident (unbanked) load honors its full pass budget rather than
        // clamping to the non-pass launch arena, and charges the larger
        // `OnceStage::Pass` workspace and pass buffers.
        let floor_cert =
            certify_target_family::<seismic::NativeGraphLayout>(backend, &derived, &definition.decoder, &state, plan.target(), limits, crate::PassLaunches::FLOOR).unwrap();
        let certificate =
            certify_target_family::<seismic::NativeGraphLayout>(backend, &derived, &definition.decoder, &state, plan.target(), limits, budget).unwrap();
        let held = certificate.group.extents(&certificate.served, 1).pass_bytes().unwrap();
        assert_eq!(certificate.passes.launches(), budget.get(), "resident load must honor planned pass {budget:?}");
        assert!(held > 0, "routed fixture must allocate merged pass buffers");
        assert_eq!(
            certificate.resources.storage.workspace,
            floor_cert.resources.storage.workspace,
            "merged pass must keep startup floor workspace ({} bytes) unchanged while moving pass workspace to elastic group_bytes",
            floor_cert.resources.storage.workspace,
        );
        let checked = super::super::certify::checked_target_family(backend, &derived, &definition.decoder, &state, plan.target(), limits, budget).unwrap();
        assert_eq!(checked.group_demand.most(), budget, "checked family must charge the full resident pass {budget:?}");
        assert!(
            checked.group_demand.at(budget).checked_bytes().unwrap()
                > checked.group_demand.at(crate::PassLaunches::FLOOR).checked_bytes().unwrap(),
            "multi-launch pass must charge its elastic pass workspace in group_demand",
        );

        // A pass budget above `chain_capacity` is bounded by `chain_capacity`.
        let over = crate::PassLaunches::new(std::num::NonZeroUsize::new(chain + 8).unwrap());
        let bounded = super::super::certify::checked_target_family(backend, &derived, &definition.decoder, &state, plan.target(), limits, over).unwrap();
        assert_eq!(bounded.group_demand.most().get(), chain, "pass must be bounded by chain_capacity");

        // Banked load honors the same settled pass identically.
        let host = crate::planning::HostTier::Unified(crate::planning::Parking::of(backend));
        let substrate = crate::planning::bank_substrate(
            backend,
            seismic::NativeAllocations::EXACT,
            Some(host),
            backend.fills_beside_compute(),
            false,
            &definition,
        )
        .unwrap();
        let floor = derived.bank_floor(&definition, chain as u64, crate::FlightDepth::PIPELINED, substrate).unwrap();
        let banked = derived.with_expert_bank(&definition, floor, None, chain as u64, crate::FlightDepth::PIPELINED, substrate).unwrap();
        let banked_state = ResourcePlanner::state_plan(&definition, &banked, PlannedMethod::Plain, KvCodec::Dense, limits, capacity).unwrap();
        let banked_plan = banked.program_plan(&definition, KvCodec::Dense).unwrap();
        let banked_checked = super::super::certify::checked_target_family(backend, &banked, &definition.decoder, &banked_state, banked_plan.target(), limits, budget).unwrap();
        assert_eq!(banked_checked.group_demand.most(), budget, "banked load must honor settled pass {budget:?}");
    }
}

#[cfg(test)]
mod sinkhorn_graph_tests {
    use super::super::block::stage_input;
    use super::*;
    use magnitude_family_contracts::ModelDefinition;
    use crate::operators::streams::ResidualCarry;
    use crate::planning::fixtures::{
        fixture_manifest, glm_slice_b_fixture, qwen4exp_fixture_definition, sinkhorn_fixture_definition,
    };
    use crate::{ComponentSelection, ExecutionPath, PlannedMethod, ResourceCapacity, ResourcePlanner, resident_layout};
    use magnitude_state::KvCodec;

    const STAGES: [RunStage; 3] = [RunStage::Whole, RunStage::Front, RunStage::Combine];

    /// The carry each block graph reads: a Sinkhorn decoder's carries the
    /// `[rows, S]` pre beside its streams into every block after the first
    /// and every back; a low-rank decoder's (qwen4exp's) reads its rows
    /// alone, the one port it read before. Each carries its own hidden
    /// width's rows, its `S` streams of them where it reads streams.
    #[test]
    fn only_sinkhorn_streams_carry_a_pre() {
        use crate::planning::fixtures::STREAMS;
        let (sinkhorn, low_rank) = (sinkhorn_fixture_definition(2), qwen4exp_fixture_definition());
        for (block, stage) in (0..2).flat_map(|block| STAGES.map(|stage| (block, stage))) {
            let streams = block > 0 || stage == RunStage::Combine;
            let rows = |definition: &ModelDefinition| match streams {
                true => STREAMS * definition.decoder.hidden,
                false => definition.decoder.hidden,
            };
            let input = |definition: &ModelDefinition| stage_input(&definition.decoder, block, Stage::Run(stage)).unwrap();
            assert_eq!(input(&low_rank), Some(ResidualCarry::rows(rows(&low_rank))), "block {block} {stage:?}");
            assert_eq!(
                input(&sinkhorn),
                Some(ResidualCarry { rows: rows(&sinkhorn), pre: streams.then_some(STREAMS) }),
                "block {block} {stage:?}"
            );
        }
    }

    /// The Sinkhorn fixture's block graphs check on every backend, whole at
    /// decode and prompt rows and as a split block's front and back.
    #[test]
    fn sinkhorn_block_graphs_check_on_every_backend() {
        let definition = sinkhorn_fixture_definition(2);
        let manifest = fixture_manifest(&definition);
        let codec = KvCodec::Dense;
        let selection = ComponentSelection { head: false, vision: false };
        let limits = crate::planning::fixtures::LIMITS;
        for backend in BackendName::ALL {
            let layout = resident_layout(ExecutionPath::Native, backend);
            let load = ModelLoadPlan::derive(&manifest, &definition, selection, layout, PlannedMethod::Plain, limits).unwrap();
            let capacity = ResourceCapacity { domain_bytes: 1 << 30, tensor_operations: crate::TensorOperations::Absent, allocations: seismic::NativeAllocations::EXACT };
            let state = ResourcePlanner::state_plan(&definition, &load, PlannedMethod::Plain, codec, limits, capacity).unwrap();
            let plan = load.program_plan(&definition, codec).unwrap();
            let served = served_forms(backend, &load, &definition.decoder, &state, plan.target(), limits);
            let classes = [(1, RunStage::Whole), (512, RunStage::Whole), (512, RunStage::Front), (512, RunStage::Combine)];
            for (index, (rows, stage)) in (0..2).flat_map(|index| classes.map(|class| (index, class))) {
                let inputs = BlockGraphInputs::of_class(
                    &load,
                    &definition.decoder,
                    &state,
                    index,
                    ((rows, 1, 1, 0, 0), Stage::Run(stage)),
                    rows,
                    BlockCarries::default(),
                    served[index],
                );
                let checked = checked_block_graph_draft(NativeGraphMetadata::new(backend), plan.target().blocks()[index], None, inputs);
                let label = format!("{backend:?} block {index} {rows} rows {stage:?}");
                drop(checked.unwrap_or_else(|error| panic!("{label}: {error}")));
            }
        }
    }
    /// GLM-5.3-Flash's slice B blocks check on the CPU and Metal at decode,
    /// verify and chunked prompt rows, each sublayer reading its Sinkhorn
    /// site's input row and joining the streams through it: slice A's (KDA,
    /// then a clamped dense feed-forward), and the latent attention with
    /// absorbed queries over the rows its pooled indexer picks, then the
    /// biased sigmoid route over clamped FP8 experts and shared expert; and
    /// every class of the ladder a load prepares certifies.
    #[test]
    fn glm_slice_block_graphs_check_on_every_backend() {
        let (definition, manifest) = glm_slice_b_fixture();
        let codec = KvCodec::Dense;
        let selection = ComponentSelection { head: false, vision: false };
        let limits = crate::planning::fixtures::LIMITS;
        for backend in [BackendName::Cpu, BackendName::Metal, BackendName::Cuda, BackendName::Vulkan] {
            let layout = resident_layout(ExecutionPath::Native, backend);
            let load = ModelLoadPlan::derive(&manifest, &definition, selection, layout, PlannedMethod::Plain, limits).unwrap();
            let capacity = ResourceCapacity { domain_bytes: 1 << 30, tensor_operations: crate::TensorOperations::Absent, allocations: seismic::NativeAllocations::EXACT };
            let state = ResourcePlanner::state_plan(&definition, &load, PlannedMethod::Plain, codec, limits, capacity).unwrap();
            let plan = load.program_plan(&definition, codec).unwrap();
            let served = served_forms(backend, &load, &definition.decoder, &state, plan.target(), limits);
            for (index, rows) in (0..2).flat_map(|index| [1, 5, 64, 512].map(|rows| (index, rows))) {
                let inputs = BlockGraphInputs::of_class(
                    &load,
                    &definition.decoder,
                    &state,
                    index,
                    ((rows, 1, 1, 0, 0), Stage::Run(RunStage::Whole)),
                    rows,
                    BlockCarries::default(),
                    served[index],
                );
                let checked = checked_block_graph_draft(NativeGraphMetadata::new(backend), plan.target().blocks()[index], None, inputs);
                drop(checked.unwrap_or_else(|error| panic!("{backend:?} block {index} {rows} rows: {error}")));
            }
            let certified = crate::programs::native_target_graph::checked_target_family_storage(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
            );
            drop(certified.unwrap_or_else(|error| panic!("{backend:?}: {error}")));
        }
    }

    /// Slice B with its experts streamed at the bank's floor (the plan a load
    /// under a weight cap makes) certifies every class of its ladder,
    /// including each routed block's scratch fill: beside unified memory
    /// (Metal, GB10) and beside a discrete device's linked host tier (the
    /// RTX 3090's), whose device seeds the bank, where its one layer has no
    /// record past those it lends and so seeds nothing.
    #[test]
    fn glm_slice_block_graphs_with_streamed_experts_certify_on_every_backend() {
        use crate::planning::{HostTier, Parking};
        let (definition, manifest) = glm_slice_b_fixture();
        let codec = KvCodec::Dense;
        let selection = ComponentSelection { head: false, vision: false };
        let limits = crate::planning::fixtures::LIMITS;
        for (backend, tier) in [
            (BackendName::Metal, HostTier::Unified(Parking::InKernels)),
            (BackendName::Cuda, HostTier::Unified(Parking::InKernels)),
            (BackendName::Cuda, HostTier::Linked),
            (BackendName::Vulkan, HostTier::Linked),
        ] {
            let layout = resident_layout(ExecutionPath::Native, backend);
            let resident = ModelLoadPlan::derive(&manifest, &definition, selection, layout, PlannedMethod::Plain, limits).unwrap();
            let substrate = crate::planning::bank_substrate(
                backend,
                seismic::NativeAllocations::EXACT,
                Some(tier),
                backend.fills_beside_compute(),
                false,
                &definition,
            )
            .unwrap();
            let load = resident.with_expert_bank_at_floor(&definition, substrate).unwrap();
            let capacity = ResourceCapacity { domain_bytes: 1 << 30, tensor_operations: crate::TensorOperations::Absent, allocations: seismic::NativeAllocations::EXACT };
            let state = ResourcePlanner::state_plan(&definition, &load, PlannedMethod::Plain, codec, limits, capacity).unwrap();
            let plan = load.program_plan(&definition, codec).unwrap();
            let certified = crate::programs::native_target_graph::checked_target_family_storage(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
            );
            drop(certified.unwrap_or_else(|error| panic!("{backend:?} beside {tier:?}: {error}")));
        }
    }

    /// Regression stress test for GitHub Issue #723: 32 threads certifying
    /// streamed-expert target families concurrently on Metal (exercising cold
    /// `Module::entry_contract`, `ModuleSlot`, `scalar_recipe`, `decode_recipe`,
    /// `integer_codes`, and parallel `certify_once_block`) complete without
    /// spinlock stalls, panics, or deadlocks and produce identical storage
    /// footprints across every thread.
    #[test]
    fn thirty_two_thread_parallel_certify_target_family_stress_is_deterministic() {
        use crate::planning::{HostTier, Parking};
        use std::sync::{Arc, Barrier};

        const THREADS: usize = 32;
        let (definition, manifest) = glm_slice_b_fixture();
        let codec = KvCodec::Dense;
        let selection = ComponentSelection { head: false, vision: false };
        let limits = crate::planning::fixtures::LIMITS;
        let backend = BackendName::Metal;
        let layout = resident_layout(ExecutionPath::Native, backend);
        let resident = ModelLoadPlan::derive(
            &manifest,
            &definition,
            selection,
            layout,
            PlannedMethod::Plain,
            limits,
        )
        .unwrap();
        let substrate = crate::planning::bank_substrate(
            backend,
            seismic::NativeAllocations::EXACT,
            Some(HostTier::Unified(Parking::InKernels)),
            backend.fills_beside_compute(),
            false,
            &definition,
        )
        .unwrap();
        let load = Arc::new(resident.with_expert_bank_at_floor(&definition, substrate).unwrap());
        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let state = Arc::new(
            ResourcePlanner::state_plan(
                &definition,
                &load,
                PlannedMethod::Plain,
                codec,
                limits,
                capacity,
            )
            .unwrap(),
        );
        let plan = Arc::new(load.program_plan(&definition, codec).unwrap());
        let decoder = Arc::new(definition.decoder);
        let barrier = Arc::new(Barrier::new(THREADS));

        let handles: Vec<_> = (0..THREADS)
            .map(|_| {
                let load = Arc::clone(&load);
                let decoder = Arc::clone(&decoder);
                let state = Arc::clone(&state);
                let plan = Arc::clone(&plan);
                let barrier = Arc::clone(&barrier);
                seismic::threads::spawn("certify-stress", move || {
                    barrier.wait();
                    let certified = certify_target_family::<NativeGraphLayout>(
                        backend,
                        &load,
                        &decoder,
                        &state,
                        plan.target(),
                        limits,
                        crate::PassLaunches::whole_chain(limits),
                    )
                    .expect("parallel target family certification must succeed");
                    (
                        certified.resources,
                        certified.upload_regions,
                        certified.entries.len(),
                        certified.blocks.len(),
                        certified.blocks.iter().map(|b| b.len()).collect::<Vec<_>>(),
                    )
                })
                .expect("spawn certify stress worker")
            })
            .collect();

        let results: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().expect("certification worker must not panic"))
            .collect();
        for pair in results.windows(2) {
            assert_eq!(
                pair[0], pair[1],
                "every concurrent certification worker must produce identical certified storage"
            );
        }
    }

    /// `ClassAxes` is derived by construction from each stage's certified
    /// symbolic draft: a split block's `Combine` stage reads only `rows` (never
    /// `segments`, `slots`, `listed`, or `scored`), and recurrent `slot_classes`
    /// bucket to powers of two.
    #[test]
    fn combine_stage_axes_collapse_to_rows_only_and_slots_bucket_power_of_two() {
        use crate::planning::{HostTier, Parking};
        let (definition, manifest) = glm_slice_b_fixture();
        let codec = KvCodec::Dense;
        let selection = ComponentSelection { head: false, vision: false };
        let limits = crate::planning::fixtures::LIMITS;
        let backend = BackendName::Cuda;
        let layout = resident_layout(ExecutionPath::Native, backend);
        let resident = ModelLoadPlan::derive(&manifest, &definition, selection, layout, PlannedMethod::Plain, limits).unwrap();
        let substrate = crate::planning::bank_substrate(
            backend,
            seismic::NativeAllocations::EXACT,
            Some(HostTier::Unified(Parking::InKernels)),
            backend.fills_beside_compute(),
            false,
            &definition,
        )
        .unwrap();
        let load = resident.with_expert_bank_at_floor(&definition, substrate).unwrap();
        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let state = ResourcePlanner::state_plan(&definition, &load, PlannedMethod::Plain, codec, limits, capacity).unwrap();
        let plan = load.program_plan(&definition, codec).unwrap();
        let certified = certify_target_family::<NativeGraphLayout>(
            backend,
            &load,
            &definition.decoder,
            &state,
            plan.target(),
            limits,
            crate::PassLaunches::whole_chain(limits),
        )
        .unwrap();
        let mut saw_combine = false;
        for block in &certified.blocks {
            for (&(_, _, _, stage, _), graph) in block {
                if stage == Stage::Run(RunStage::Combine) {
                    saw_combine = true;
                    assert_eq!(
                        graph.axes,
                        super::super::classes::ClassAxes::default(),
                        "Combine stage must collapse to rows-only axes"
                    );
                }
            }
        }
        assert!(saw_combine, "fixture should include at least one Combine stage");
        assert_eq!(
            super::super::classes::slot_classes(10).collect::<Vec<_>>(),
            vec![1, 2, 4, 8, 10]
        );
        assert_eq!(
            super::super::classes::slot_classes(128).collect::<Vec<_>>(),
            vec![1, 2, 4, 8, 16, 32, 64, 128]
        );
    }

    /// Unified zero-switch 3-tier streamed decode (`RunStage::Whole`) must seal
    /// with zero unbound ports (`NativePortUnbound`) on CUDA discrete-GPU
    /// (`HostTier::Linked`, `Placer::Tier`, partial bank `!whole`) for general
    /// (`routed_fixture_definition`), fused (`qwen4exp`), and Sinkhorn-streamed
    /// general (`sinkhorn_fixture_definition`) routed blocks. Every such CUDA
    /// decode block runs `routed_stage_host` inline inside the single `Whole`
    /// graph (zero separate `DecodeFront`/`DecodeHits`/`DecodeBack` stages),
    /// while non-CUDA backends (Metal, Vulkan) never emit `routed_stage_host`.
    #[test]
    fn unified_streamed_decode_binds_every_port_on_cuda_discrete_tier() {
        use crate::planning::{HostTier, fixtures};
        let general_def = fixtures::routed_fixture_definition(fixtures::RoutedShape {
            layers: 3,
            experts: 64,
            selected: 4,
            hidden: 512,
            intermediate: 512,
        });
        let general_manifest = fixtures::gemma_moe_fixture_manifest(&general_def);
        let qwen_def = fixtures::qwen4exp_fixture_definition_of(1, 64);
        let qwen_manifest = fixtures::streamed_experts_manifest(&qwen_def);
        let mut sinkhorn_def = fixtures::sinkhorn_fixture_definition(2);
        for block in &mut sinkhorn_def.decoder.blocks {
            if let magnitude_family_contracts::Operator::RoutedFfn(routed) = &mut block.sublayers[1].op {
                routed.selected = 4;
            }
        }
        let sinkhorn_manifest = fixtures::fixture_manifest(&sinkhorn_def);
        let cases = [
            ("general (64 experts)", (general_def, general_manifest), false),
            ("qwen4exp fused (64 experts)", (qwen_def, qwen_manifest), false),
            ("sinkhorn general (32 experts, top-4)", (sinkhorn_def, sinkhorn_manifest), true),
        ];
        let codec = KvCodec::Dense;
        let limits = fixtures::LIMITS;
        let backend = BackendName::Cuda;
        for (label, (definition, manifest), is_sinkhorn) in cases {
            let selection = ComponentSelection { head: false, vision: false };
            let layout = resident_layout(ExecutionPath::Native, backend);
            let resident = ModelLoadPlan::derive(&manifest, &definition, selection, layout, PlannedMethod::Plain, limits)
                .unwrap_or_else(|e| panic!("{label}: derive failed: {e}"));
            let substrate = crate::planning::bank_substrate(
                backend,
                seismic::NativeAllocations::EXACT,
                Some(HostTier::Linked),
                backend.fills_beside_compute(),
                false,
                &definition,
            )
            .unwrap_or_else(|e| panic!("{label}: bank_substrate failed: {e}"));
            let load = resident
                .with_expert_bank_at_floor(&definition, substrate)
                .unwrap_or_else(|e| panic!("{label}: with_expert_bank_at_floor failed: {e}"));
            assert!(
                !load.expert_bank().expect("bank").whole(),
                "{label}: test fixture must be a partial bank so unified decode is sealed"
            );
            let capacity = ResourceCapacity {
                domain_bytes: 1 << 30,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            };
            let state = ResourcePlanner::state_plan(&definition, &load, PlannedMethod::Plain, codec, limits, capacity)
                .unwrap_or_else(|e| panic!("{label}: state_plan failed: {e}"));
            let plan = load
                .program_plan(&definition, codec)
                .unwrap_or_else(|e| panic!("{label}: program_plan failed: {e}"));
            let certified = certify_target_family::<NativeGraphLayout>(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| panic!("{label}: certify_target_family failed: {e}"));
            assert!(
                certified.blocks[0]
                    .keys()
                    .any(|&(_, _, _, stage, _)| stage == Stage::Run(RunStage::Whole)),
                "{label}: expected RunStage::Whole to be sealed"
            );
            let inputs = BlockGraphInputs::of_class(
                &load,
                &definition.decoder,
                &state,
                0,
                ((1, 1, 1, 0, 0), Stage::Run(RunStage::Whole)),
                1,
                BlockCarries::default(),
                certified.outline.served(0),
            );
            let draft = super::super::block::checked_block_graph_audit_ports(
                backend,
                plan.target().blocks()[0],
                None,
                inputs,
            )
            .unwrap_or_else(|e| panic!("{label}: Whole runtime port audit failed: {e}"));
            assert_eq!(
                draft.entry_count("routed_stage_host"),
                1,
                "{label}: unified CUDA decode graph must dispatch routed_stage_host exactly once"
            );
            if is_sinkhorn {
                assert_eq!(
                    draft.entry_count("stream_join"),
                    1,
                    "{label}: Sinkhorn unified decode graph must perform 1 stream_join"
                );
            }
        }
    }

    /// Gemma 4's blocks, whose streamed layers are a parallel sublayer's
    /// routed branch (`WeightScope::TargetBranch`), in a partial bank a
    /// discrete CUDA device's tier places: certification seals each block in
    /// exactly the stages its form reports (`block_sealed_stages`) at every
    /// row class, each with its class axes (`StageAxes::of`), which a lookup
    /// of a stage it did not seal panics on.
    #[test]
    fn a_branch_scoped_banks_blocks_seal_the_stages_they_are_served_in() {
        use crate::planning::{HostTier, fixtures};
        use crate::programs::graph::RowForm;
        use magnitude_family_contracts::WeightScope;
        let definition = fixtures::parallel_routed_fixture_definition(fixtures::RoutedShape {
            layers: 3,
            experts: 64,
            selected: 4,
            hidden: 512,
            intermediate: 512,
        });
        let manifest = fixtures::gemma_moe_fixture_manifest(&definition);
        let codec = KvCodec::Dense;
        let limits = fixtures::LIMITS;
        let backend = BackendName::Cuda;
        let selection = ComponentSelection { head: false, vision: false };
        let layout = resident_layout(ExecutionPath::Native, backend);
        let resident = ModelLoadPlan::derive(&manifest, &definition, selection, layout, PlannedMethod::Plain, limits).unwrap();
        let substrate = crate::planning::bank_substrate(
            backend,
            seismic::NativeAllocations::EXACT,
            Some(HostTier::Linked),
            backend.fills_beside_compute(),
            false,
            &definition,
        )
        .unwrap();
        let load = resident.with_expert_bank_at_floor(&definition, substrate).unwrap();
        let bank = load.expert_bank().unwrap();
        assert!(!bank.whole(), "the fixture's bank is partial");
        assert!(
            bank.layers().iter().all(|layer| matches!(layer.scope, WeightScope::TargetBranch { .. })),
            "the fixture's streamed layers are routed branches"
        );
        let geometry = &definition.decoder;
        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let state = ResourcePlanner::state_plan(&definition, &load, PlannedMethod::Plain, codec, limits, capacity).unwrap();
        let plan = load.program_plan(&definition, codec).unwrap();
        let certified = certify_target_family::<NativeGraphLayout>(
            backend,
            &load,
            geometry,
            &state,
            plan.target(),
            limits,
            crate::PassLaunches::whole_chain(limits),
        )
        .unwrap();
        for index in 0..geometry.blocks.len() {
            let form = certified.outline.served(index);
            assert!(form.streams, "block {index}: {form:?}");
            for &rows in &certified.outline.row_classes {
                let row_form = RowForm::of(rows);
                let sealed = certified.blocks[index]
                    .keys()
                    .filter_map(|&(of, _, _, stage, _)| match stage {
                        Stage::Run(run) if of == row_form => Some(run),
                        _ => None,
                    })
                    .collect::<std::collections::BTreeSet<_>>();
                let served = block_sealed_stages(&certified.served, index, rows);
                assert_eq!(
                    sealed,
                    served.iter().copied().collect(),
                    "block {index}, {rows} rows: sealed stages against served"
                );
                for &stage in served {
                    let _ = certified.stage_axes.of(index, row_form, stage);
                }
            }
        }
    }

    /// Async-DMA backends (CUDA, Vulkan with side queue) emit `routed_stage_host`
    /// in `RunStage::Whole` and support masked `routed_down_project`, while
    /// Metal and CPU never emit `routed_stage_host`, and all seal cleanly with
    /// zero unbound ports.
    #[test]
    fn unified_stage_host_follows_async_tier_dma_capability() {
        use crate::operators::routed::streamed::routed_down_project_supports_masked_write;
        use crate::planning::{HostTier, fixtures};

        assert!(routed_down_project_supports_masked_write(BackendName::Cuda));
        assert!(routed_down_project_supports_masked_write(BackendName::Vulkan));
        assert!(!routed_down_project_supports_masked_write(BackendName::Metal));
        assert!(!routed_down_project_supports_masked_write(BackendName::Cpu));

        let definition = fixtures::routed_fixture_definition(fixtures::RoutedShape {
            layers: 2,
            experts: 64,
            selected: 4,
            hidden: 512,
            intermediate: 512,
        });
        let manifest = fixtures::gemma_moe_fixture_manifest(&definition);
        let codec = KvCodec::Dense;
        let limits = fixtures::LIMITS;
        let selection = ComponentSelection { head: false, vision: false };
        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        for (backend, expected_stage_host) in [(BackendName::Metal, 0), (BackendName::Vulkan, 1)] {
            let layout = resident_layout(ExecutionPath::Native, backend);
            let resident = ModelLoadPlan::derive(&manifest, &definition, selection, layout, PlannedMethod::Plain, limits)
                .unwrap_or_else(|e| panic!("{backend:?}: derive failed: {e}"));
            let substrate = crate::planning::bank_substrate(
                backend,
                seismic::NativeAllocations::EXACT,
                Some(HostTier::Linked),
                backend.fills_beside_compute(),
                false,
                &definition,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: bank_substrate failed: {e}"));
            let load = resident
                .with_expert_bank_at_floor(&definition, substrate)
                .unwrap_or_else(|e| panic!("{backend:?}: with_expert_bank_at_floor failed: {e}"));
            let state = ResourcePlanner::state_plan(&definition, &load, PlannedMethod::Plain, codec, limits, capacity)
                .unwrap_or_else(|e| panic!("{backend:?}: state_plan failed: {e}"));
            let plan = load
                .program_plan(&definition, codec)
                .unwrap_or_else(|e| panic!("{backend:?}: program_plan failed: {e}"));
            let served = super::super::classes::ServedForm::of_blocks(
                backend,
                load.expert_bank(),
                &definition.decoder,
                1,
                false,
            )
            .unwrap();
            let inputs = BlockGraphInputs::of_class(
                &load,
                &definition.decoder,
                &state,
                0,
                ((1, 1, 1, 0, 0), Stage::Run(RunStage::Whole)),
                1,
                BlockCarries::default(),
                served[0],
            );
            let draft = super::super::block::checked_block_graph_audit_ports(
                backend,
                plan.target().blocks()[0],
                None,
                inputs,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: Whole runtime port audit failed: {e}"));
            assert_eq!(
                draft.entry_count("routed_stage_host"),
                expected_stage_host,
                "{backend:?} routed_stage_host count mismatch"
            );
        }
    }

    /// Regression test (`mnhez2` / `prepared.rs:1734`): when `untapped_rows`
    /// spans both sides of `VERIFY_ROWS` (`RowForm::is_decode()`), untapped
    /// graphs with `rows > VERIFY_ROWS` must classify into
    /// `prefill_floor_workspace` rather than `resources.storage.workspace`
    /// identically in `certify.rs` and `prepared.rs`.
    #[test]
    fn untapped_graphs_above_verify_rows_classify_into_prefill_workspace_floor() {
        use super::super::certify::certify_target_and_undrafted;
        use crate::planning::fixtures::{LIMITS, separate_draft_fixture};
        use crate::programs::graph::RowForm;

        let (definition, manifest) = separate_draft_fixture(false);
        let geometry = &definition.decoder;
        let method = PlannedMethod::DFlash { proposals: 3, widths: crate::DraftWidths::Adaptive };
        // Force `untapped_rows = decode_rows() = 32 > VERIFY_ROWS (16)` so
        // eligible untapped graphs exist on both sides of `VERIFY_ROWS`.
        let mut limits = LIMITS;
        limits.max_launch_slots = 32;
        limits.max_launch_rows = 256;
        assert!(
            limits.decode_rows() > magnitude_kernels::constants::VERIFY_ROWS,
            "test requires untapped_rows > VERIFY_ROWS"
        );

        let backend = BackendName::Cuda;
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: true, vision: false },
            resident_layout(ExecutionPath::Native, backend),
            method,
            limits,
        )
        .unwrap();
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            method,
            KvCodec::Dense,
            limits,
            ResourceCapacity {
                domain_bytes: 1 << 30,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let [tapped, _undrafted]: [super::super::certify::TargetFamilyCertificate; 2] = certify_target_and_undrafted(
            backend,
            &load,
            geometry,
            &state,
            plan.target(),
            limits,
            crate::PassLaunches::whole_chain(limits),
        )
        .unwrap();
        let outline = &tapped.outline;
        assert!(outline.untapped_rows > magnitude_kernels::constants::VERIFY_ROWS);

        let mut max_decode_ws = 0u64;
        let mut max_prefill_ws = 0u64;
        let mut saw_untapped_decode = false;
        let mut saw_untapped_prefill = false;
        for (index, untapped) in tapped.untapped.iter().enumerate() {
            if outline.untapped(index).is_none() {
                continue;
            }
            for (&topology, graph) in untapped {
                let ws = graph.layout.storage_bytes().workspace;
                if topology.0.is_decode() {
                    saw_untapped_decode = true;
                    max_decode_ws = max_decode_ws.max(ws);
                } else {
                    saw_untapped_prefill = true;
                    max_prefill_ws = max_prefill_ws.max(ws);
                }
            }
        }
        assert!(saw_untapped_decode, "expected eligible untapped graphs <= VERIFY_ROWS");
        assert!(saw_untapped_prefill, "expected eligible untapped graphs > VERIFY_ROWS");
        assert!(
            max_prefill_ws > max_decode_ws,
            "expected prefill untapped workspace ({max_prefill_ws}) > decode ({max_decode_ws})"
        );
        assert!(
            tapped.resources.storage.workspace >= max_decode_ws,
            "decode floor must cover decode untapped workspace"
        );
        assert!(
            tapped.prefill_floor_workspace >= max_prefill_ws,
            "prefill floor must cover prefill untapped workspace"
        );
        assert!(
            tapped.prefill_floor_workspace > tapped.resources.storage.workspace,
            "prefill floor ({}) must exceed decode floor ({}) when untapped rows > VERIFY_ROWS",
            tapped.prefill_floor_workspace,
            tapped.resources.storage.workspace,
        );
        // Verify `RowForm::of(rows).is_decode()` matches `decodes(rows)` on both sides.
        assert!(RowForm::of(magnitude_kernels::constants::VERIFY_ROWS).is_decode());
        assert!(!RowForm::of(outline.untapped_rows).is_decode());
    }

    #[test]
    fn direct_prefill_policy_keeps_decode_and_short_prompts_graphed() {
        use crate::planning::fixtures::LIMITS;
        use crate::programs::graph::{DIRECT_PREFILL_MIN_ROWS, PrefillSubmission, SubmissionMode};

        assert_eq!(DIRECT_PREFILL_MIN_ROWS, 512);
        let direct = PrefillSubmission::for_device(true);
        let graphed = PrefillSubmission::for_device(false);
        assert_eq!(graphed, PrefillSubmission::Graphed);

        for rows in [1, 2, 16, 32, 64, 128, 256, 448] {
            assert_eq!(direct.mode_for_target_prefill(rows, LIMITS), SubmissionMode::Graphed, "rows={rows}");
            assert_eq!(graphed.mode_for_target_prefill(rows, LIMITS), SubmissionMode::Graphed, "rows={rows}");
        }
        for rows in [512, 1024, 2048, 4096] {
            assert_eq!(direct.mode_for_target_prefill(rows, LIMITS), SubmissionMode::Direct, "rows={rows}");
            assert_eq!(graphed.mode_for_target_prefill(rows, LIMITS), SubmissionMode::Graphed, "rows={rows}");
        }

        // High-concurrency decode (row_class(max_selected_rows) >= 512) must remain graphed.
        let wide_decode = ResourceLimits {
            max_launch_rows: 1024,
            max_launch_slots: 1024,
            max_selected_rows: 512,
            ..LIMITS
        };
        assert_eq!(direct.mode_for_target_prefill(512, wide_decode), SubmissionMode::Graphed);
        assert_eq!(direct.mode_for_target_prefill(1024, wide_decode), SubmissionMode::Direct);

        // Unaligned selection ceiling rounds up to its serving row class (`449 -> 512`, `513 -> 576`).
        let unaligned_decode = ResourceLimits {
            max_launch_rows: 1024,
            max_launch_slots: 1024,
            max_selected_rows: 449,
            ..LIMITS
        };
        assert_eq!(direct.mode_for_target_prefill(512, unaligned_decode), SubmissionMode::Graphed);
        assert_eq!(direct.mode_for_target_prefill(576, unaligned_decode), SubmissionMode::Direct);

        let next_class_decode = ResourceLimits {
            max_launch_rows: 1024,
            max_launch_slots: 1024,
            max_selected_rows: 513,
            ..LIMITS
        };
        assert_eq!(direct.mode_for_target_prefill(576, next_class_decode), SubmissionMode::Graphed);
        assert_eq!(direct.mode_for_target_prefill(640, next_class_decode), SubmissionMode::Direct);
    }

    #[test]
    fn direct_prefill_policy_preserves_decode_graphs_and_drops_prefill_budget() {
        use crate::planning::fixtures::{LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest};
        use crate::programs::graph::PrefillSubmission;
        let limits = ResourceLimits {
            chain_capacity: std::num::NonZeroUsize::new(4).unwrap(),
            ..LIMITS
        };
        let definition = qwen4exp_fixture_definition_of(4, 32);
        let manifest = streamed_experts_manifest(&definition);
        let graphed_load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            resident_layout(ExecutionPath::Native, BackendName::Cuda),
            PlannedMethod::Plain,
            limits,
        )
        .unwrap();
        let direct_load = graphed_load
            .clone()
            .with_prefill_submission(PrefillSubmission::for_device(true));
        let capacity = ResourceCapacity {
            domain_bytes: 64 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let state =
            ResourcePlanner::state_plan(&definition, &graphed_load, PlannedMethod::Plain, KvCodec::Dense, limits, capacity)
                .unwrap();
        let plan = graphed_load.program_plan(&definition, KvCodec::Dense).unwrap();

        let graphed_all = certify_target_family::<seismic::NativeGraphLayout>(
            BackendName::Cuda,
            &graphed_load,
            &definition.decoder,
            &state,
            plan.target(),
            limits,
            crate::PassLaunches::whole_chain(limits),
        )
        .unwrap();
        let direct_prefill = certify_target_family::<seismic::NativeGraphLayout>(
            BackendName::Cuda,
            &direct_load,
            &definition.decoder,
            &state,
            plan.target(),
            limits,
            crate::PassLaunches::whole_chain(limits),
        )
        .unwrap();

        assert_eq!(direct_prefill.graphs.pinned, graphed_all.graphs.pinned);
        assert_eq!(direct_prefill.graphs.chained, graphed_all.graphs.chained);
        assert_eq!(direct_prefill.sealed, graphed_all.sealed);

        // When `max_launch_slots = 4096` (`decode_rows() == 4096`), target family
        // certification must still exclude `>= 512` classes from pinned decode
        // graphs under direct prefill.
        let wide_slots = ResourceLimits {
            max_launch_rows: 4096,
            max_launch_slots: 4096,
            ..limits
        };
        let wide_state =
            ResourcePlanner::state_plan(&definition, &graphed_load, PlannedMethod::Plain, KvCodec::Dense, wide_slots, capacity)
                .unwrap();
        let wide_graphed_all = certify_target_family::<seismic::NativeGraphLayout>(
            BackendName::Cuda,
            &graphed_load,
            &definition.decoder,
            &wide_state,
            plan.target(),
            wide_slots,
            crate::PassLaunches::whole_chain(wide_slots),
        )
        .unwrap();
        let wide_cert = certify_target_family::<seismic::NativeGraphLayout>(
            BackendName::Cuda,
            &direct_load,
            &definition.decoder,
            &wide_state,
            plan.target(),
            wide_slots,
            crate::PassLaunches::whole_chain(wide_slots),
        )
        .unwrap();
        assert_eq!(wide_cert.sealed, wide_graphed_all.sealed);
        assert!(wide_cert.graphs.pinned.within(wide_graphed_all.graphs.pinned));
    }

    /// Unified decode graphs (`routed_stage_host` / `unified_decode`) follow the
    /// same `!bank.resident` authority as `ExpertBank::open`'s `DecodeReactor`:
    /// growing a streamed bank via `with_load_slots(max_slots, 0)` keeps
    /// `routed_stage_host` enabled, whereas a resident bank (`resident == true`)
    /// or a backend with `decode_dma == false` never emits `routed_stage_host`.
    #[test]
    fn unified_decode_graph_matches_resident_authority_across_load_growth() {
        use crate::planning::fixtures::{LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest};
        use crate::planning::HostTier;

        let definition = qwen4exp_fixture_definition_of(2, 32);
        let manifest = streamed_experts_manifest(&definition);
        let codec = KvCodec::Dense;
        let backend = BackendName::Cuda;
        let selection = ComponentSelection { head: false, vision: false };
        let layout = resident_layout(ExecutionPath::Native, backend);
        let base = ModelLoadPlan::derive(&manifest, &definition, selection, layout, PlannedMethod::Plain, LIMITS).unwrap();
        let substrate = crate::planning::bank_substrate(
            backend,
            seismic::NativeAllocations::EXACT,
            Some(HostTier::Linked),
            backend.fills_beside_compute(),
            false,
            &definition,
        )
        .unwrap();

        let whole = base
            .with_whole_expert_bank(&definition, None, 1, crate::planning::FlightDepth::PIPELINED, substrate)
            .unwrap();
        let whole_bank = whole.expert_bank().unwrap();
        assert!(whole_bank.resident);
        assert!(!whole_bank.decode_dma(backend));

        let max_slots = whole_bank.max_slots();
        let floor = whole_bank.floor();
        let streamed = whole.clone().with_bank_slots(floor, max_slots).unwrap();
        let grown = streamed.with_load_slots(max_slots, 0).unwrap();
        let grown_bank = grown.expert_bank().unwrap();
        assert!(grown_bank.whole() && !grown_bank.resident && grown_bank.decode_dma(backend));

        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let check_stage_host = |load: &ModelLoadPlan, expected_count: usize, label: &str| {
            let state = ResourcePlanner::state_plan(&definition, load, PlannedMethod::Plain, codec, LIMITS, capacity).unwrap();
            let plan = load.program_plan(&definition, codec).unwrap();
            let certified = certify_target_family::<NativeGraphLayout>(
                backend,
                load,
                &definition.decoder,
                &state,
                plan.target(),
                LIMITS,
                crate::PassLaunches::whole_chain(LIMITS),
            )
            .unwrap();
            let inputs = BlockGraphInputs::of_class(
                load,
                &definition.decoder,
                &state,
                0,
                ((1, 1, 1, 0, 0), Stage::Run(RunStage::Whole)),
                1,
                BlockCarries::default(),
                certified.outline.served(0),
            );
            let draft = super::super::block::checked_block_graph_audit_ports(
                backend,
                plan.target().blocks()[0],
                None,
                inputs,
            )
            .unwrap();
            assert_eq!(draft.entry_count("routed_stage_host"), expected_count, "{label}");
        };

        check_stage_host(&grown, 1, "grown non-resident bank must still seal routed_stage_host");
        check_stage_host(&whole, 0, "resident whole bank must never seal routed_stage_host");

        // An elastic bank with `ceiling == max_slots` also seals `RunStage::Resident`
        // alongside `UnifiedDecode` so post-upload growth to `whole()` runs the
        // zero-flush `Home` fast path while keeping `UnifiedDecode` for shrink.
        let check_resident_sealed = |load: &ModelLoadPlan, expected: bool, label: &str| {
            let state = ResourcePlanner::state_plan(&definition, load, PlannedMethod::Plain, codec, LIMITS, capacity).unwrap();
            let plan = load.program_plan(&definition, codec).unwrap();
            let certified = certify_target_family::<NativeGraphLayout>(
                backend,
                load,
                &definition.decoder,
                &state,
                plan.target(),
                LIMITS,
                crate::PassLaunches::whole_chain(LIMITS),
            )
            .unwrap();
            assert_eq!(certified.outline.served(0).resident, expected, "{label}");
        };
        check_resident_sealed(&grown, true, "grown bank with ceiling == max_slots must seal RunStage::Resident");
        check_resident_sealed(&whole, true, "resident whole bank must seal RunStage::Resident");
        if floor + 1 < max_slots {
            let capped = whole.clone().with_bank_slots(floor, max_slots - 1).unwrap();
            check_resident_sealed(&capped, false, "capped bank below max_slots must not seal RunStage::Resident");
        }
    }

    #[test]
    fn direct_prefill_once_unifies_submission_mode_with_decode_launches() {
        use crate::planning::fixtures::{LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest};
        use crate::planning::HostTier;

        let definition = qwen4exp_fixture_definition_of(2, 32);
        let manifest = streamed_experts_manifest(&definition);
        let codec = KvCodec::Dense;
        let backend = BackendName::Cuda;
        let selection = ComponentSelection { head: false, vision: false };
        let layout = resident_layout(ExecutionPath::Native, backend);
        let wide_decode = ResourceLimits {
            max_launch_slots: 32,
            max_selected_rows: 32,
            ..LIMITS
        };
        assert!(wide_decode.decode_rows() > magnitude_kernels::constants::VERIFY_ROWS);

        let base = ModelLoadPlan::derive(&manifest, &definition, selection, layout, PlannedMethod::Plain, wide_decode)
            .unwrap()
            .with_prefill_submission(crate::programs::graph::PrefillSubmission::Graphed);
        let substrate = crate::planning::bank_substrate(
            backend,
            seismic::NativeAllocations::EXACT,
            Some(HostTier::Linked),
            backend.fills_beside_compute(),
            false,
            &definition,
        )
        .unwrap();
        let whole = base
            .with_whole_expert_bank(&definition, None, 1, crate::planning::FlightDepth::PIPELINED, substrate)
            .unwrap();
        let whole_bank = whole.expert_bank().unwrap();
        let (floor, max_slots) = (whole_bank.floor(), whole_bank.max_slots());
        let streamed = whole.with_bank_slots(floor, max_slots).unwrap();
        let load = streamed.with_direct_prefill_once(true);
        assert!(load.direct_prefill_once());

        for rows in [1u64, 2, 4, 8, 16] {
            assert_eq!(
                load.target_prefill_submission(rows, wide_decode),
                crate::programs::graph::SubmissionMode::Graphed,
                "decode rows={rows} <= VERIFY_ROWS must stay Graphed under direct_prefill_once"
            );
        }
        for rows in [32u64, 64, 128, 512] {
            assert_eq!(
                load.target_prefill_submission(rows, wide_decode),
                crate::programs::graph::SubmissionMode::Direct,
                "rows={rows} > VERIFY_ROWS must be Direct under direct_prefill_once so block.rs, certify.rs, and prepared.rs agree"
            );
        }

        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            codec,
            wide_decode,
            capacity,
        )
        .unwrap();
        let plan = load.program_plan(&definition, codec).unwrap();
        let certified = certify_target_family::<NativeGraphLayout>(
            backend,
            &load,
            &definition.decoder,
            &state,
            plan.target(),
            wide_decode,
            crate::PassLaunches::whole_chain(wide_decode),
        )
        .unwrap();
        let is_graphed_decode = |rows: u64| {
            super::super::classes::decode_launch((rows, 1, 1, 0, 0), wide_decode)
                && load.target_prefill_submission(rows, wide_decode)
                    == crate::programs::graph::SubmissionMode::Graphed
        };
        let row_classes = [1u64, 2, 4, 8, 16, 32, 64, 128, 256, 512];
        let decodes = row_classes.iter().take_while(|&&r| is_graphed_decode(r)).count();
        assert_eq!(decodes, 5, "only rows <= VERIFY_ROWS (1..=16) may lead graphed decode launches under direct_prefill_once");
        assert!(
            row_classes.iter().skip(decodes).all(|&r| !is_graphed_decode(r)),
            "graphed decode classes must remain a clean prefix of ascending launch classes"
        );
        // Verify certified pinned/union graph budgets stay non-empty for graphed decode classes.
        assert!(certified.graphs.pinned.graphs > 0);
    }

    #[test]
    fn block_attn_res_certified_prepared_and_bound_scratch_share_admitted_span_limit() {
        use crate::planning::fixtures::{
            LIMITS, fixture_definition, streamed_experts_manifest,
        };
        use crate::programs::native_target_graph::block_attn_res_graph::{
            BarSchedule, bar_admitted_max_spans, bar_step_ctrl_upload_bytes,
            block_attn_res_runtime_scratch_bytes,
        };
        use magnitude_family_contracts::{
            BlockAttentionInput, BlockAttentionNorm, BlockAttentionQueries, CrossPassInput,
            ExitNorm, InputNorm, ResidualForm, RmsNorm, WeightDescriptor,
        };

        // Build a minimal `ResidualForm::BlockAttention` model with multi-span state.
        let mut definition = fixture_definition();
        definition.decoder.context_limit = 512;
        let hidden = definition.decoder.hidden;
        definition.decoder.residual = ResidualForm::BlockAttention {
            block_size: 2,
            normalize_values: true,
            norm_epsilon: 1e-6,
        };
        definition.decoder.exit.norm = ExitNorm::BlockAttention {
            query: WeightDescriptor {
                name: "exit.bar_q".to_owned(),
                shape: vec![hidden],
                transforms: Vec::new(),
            },
            norm: RmsNorm {
                weight: WeightDescriptor {
                    name: "exit.bar_norm".to_owned(),
                    shape: vec![hidden],
                    transforms: Vec::new(),
                },
                epsilon: 1e-6,
            },
        };
        for (b_idx, block) in definition.decoder.blocks.iter_mut().enumerate() {
            for (s_idx, sub) in block.sublayers.iter_mut().enumerate() {
                let norm = RmsNorm {
                    weight: WeightDescriptor {
                        name: format!("b{b_idx}.s{s_idx}.bar_norm"),
                        shape: vec![hidden],
                        transforms: Vec::new(),
                    },
                    epsilon: 1e-6,
                };
                let q = WeightDescriptor {
                    name: format!("b{b_idx}.s{s_idx}.bar_q"),
                    shape: vec![hidden],
                    transforms: Vec::new(),
                };
                sub.input = InputNorm::BlockAttention(BlockAttentionInput {
                    queries: BlockAttentionQueries::Single(q),
                    cross_pass: CrossPassInput::None,
                    norm: BlockAttentionNorm::Shared(norm),
                });
            }
        }
        let limits = LIMITS;
        let manifest = streamed_experts_manifest(&definition);
        let backend = BackendName::Cuda;
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            resident_layout(ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            limits,
        )
        .unwrap();
        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
            capacity,
        )
        .unwrap();
        let max_spans = bar_admitted_max_spans(&state);
        assert!(
            max_spans > 1,
            "fixture state must exercise multi-span BlockAttnRes control upload (got {max_spans})"
        );

        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let pass = crate::PassLaunches::FLOOR;
        let certified = super::super::certify::checked_target_family(
            backend,
            &load,
            &definition.decoder,
            &state,
            plan.target(),
            limits,
            pass,
        )
        .unwrap();

        let bar_plan =
            crate::operators::block_attn_res::BlockAttnResPlan::of(&definition.decoder).unwrap();
        let schedule = BarSchedule::of(&definition.decoder, &bar_plan).unwrap();
        let decode_m = (limits.max_launch_rows as u64).min(magnitude_kernels::constants::VERIFY_ROWS);
        let ctrl_admitted = bar_step_ctrl_upload_bytes(
            decode_m,
            decode_m,
            max_spans,
            definition.decoder.blocks.len(),
        )
        .unwrap();
        let ctrl_single = bar_step_ctrl_upload_bytes(
            decode_m,
            decode_m,
            1,
            definition.decoder.blocks.len(),
        )
        .unwrap();
        assert!(ctrl_admitted > ctrl_single, "multi-span control upload must exceed spans=1");

        // Certified BAR binding constants must include the admitted multi-span control region.
        assert!(
            certified.resources.binding_constant_allocations.contains(&ctrl_admitted),
            "certified BlockAttnRes binding constants must include admitted multi-span control upload ({ctrl_admitted} B)"
        );

        // Prepared & bound paths read `max_segments = bar_admitted_max_spans(&state)`.
        let prepared_and_bound_scratch = block_attn_res_runtime_scratch_bytes(
            limits.max_launch_rows as u64,
            max_spans,
            schedule.blocks.len(),
        )
        .unwrap();
        let scratch_if_hardcoded_1 = block_attn_res_runtime_scratch_bytes(
            limits.max_launch_rows as u64,
            1,
            schedule.blocks.len(),
        )
        .unwrap();
        assert!(
            prepared_and_bound_scratch > scratch_if_hardcoded_1,
            "admitted multi-span scratch ({prepared_and_bound_scratch}) must strictly exceed hardcoded spans=1 ({scratch_if_hardcoded_1})"
        );

        // Verify certified total equals prefill_bufs + fused_weights + workspace_arena + 2*decode_bufs + runtime_scratch.
        let prefill_exts = super::super::block_attn_res_graph::BarStepBuffers::extents(
            schedule.max_sources,
            schedule.max_bank,
            limits.max_launch_rows as u64,
            hidden,
        );
        let prefill_sum: u64 = super::super::extents_allocations(prefill_exts.iter())
            .unwrap()
            .into_iter()
            .sum();
        let arena_bytes =
            super::super::block_attn_res_graph::bar_workspace_arena_bytes_for_load(
                BackendName::Cuda,
                &load,
                &definition.decoder,
                limits.max_launch_rows as u64,
            )
            .unwrap();
        let decode_exts = super::super::block_attn_res_graph::BarStepBuffers::decode_extents(
            &schedule,
            decode_m,
            hidden,
        );
        let decode_bufs_sum: u64 = 2 * super::super::extents_allocations(decode_exts.iter())
            .unwrap()
            .into_iter()
            .sum::<u64>();
        let fused_specs = super::super::block_attn_res_graph::bar_fused_weight_specs(
            &load,
            &definition.decoder,
            &schedule,
        );
        let fused_sum: u64 = super::super::block_attn_res_graph::bar_fused_weight_allocations(
            &fused_specs,
        )
        .unwrap()
        .into_iter()
        .sum();
        assert_eq!(
            certified.resources.binding_constant_bytes,
            prefill_sum + fused_sum + arena_bytes + decode_bufs_sum + prepared_and_bound_scratch,
            "certified, prepared, and bound BlockAttnRes constants must price exact prefill/fused/arena/decode/ctrl regions"
        );
    }

    /// Fused streamed MoE blocks (`qwen4exp`) with CPU sites admitted
    /// (`LayerSite::Served`, `HostTier::Linked`) place their site publication
    /// timelines according to backend capability:
    /// - Unified decode backends with masked `routed_down_project` (Vulkan)
    ///   dispatch `routed_stage_host` once (`routed_land == 0`) and emit a
    ///   single conditional `TimelineNode::Publish` under `!POLICY_WHOLE` at
    ///   the `land_gate` boundary before `Park(Site)` (`6` timeline nodes total:
    ///   2 landing-import + 2 unified `land_gate`/`completed_gen` + `Publish` +
    ///   `Park(Site)`).
    /// - Non-unified backends (Metal) dispatch `routed_land` once
    ///   (`routed_stage_host == 0`) and emit mutually exclusive early and
    ///   post-land conditional `TimelineNode::Publish` nodes around `Park(Land)`
    ///   and `Park(Site)`.
    /// Both paths preserve exact `NativeGraphLayout` and `SizingOutline`
    /// `plan_heap` and `topology_heap` agreement.
    #[test]
    fn vulkan_fused_streamed_moe_sited_block_places_site_publishes() {
        use super::super::{GraphPark, GraphTimeline};
        use crate::planning::{HostTier, fixtures};
        use crate::programs::graph::sizing::SizingOutline;

        let definition = fixtures::qwen4exp_fixture_definition_of(1, 64);
        let manifest = fixtures::streamed_experts_manifest(&definition);
        let codec = KvCodec::Dense;
        let limits = fixtures::LIMITS;
        let selection = ComponentSelection { head: false, vision: false };
        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };

        for (backend, expected_stage_host, expected_land, expected_timelines, unified) in [
            // Vulkan boundary-parked unified sited fused decode emits 7 timeline
            // nodes (including `front_done` Signal added for #355/#663 coherency).
            (BackendName::Vulkan, 1usize, 0usize, Some(7usize), true),
            (BackendName::Metal, 0, 1, None, false),
        ] {
            let layout = resident_layout(ExecutionPath::Native, backend);
            let resident = ModelLoadPlan::derive(&manifest, &definition, selection, layout, PlannedMethod::Plain, limits)
                .unwrap_or_else(|e| panic!("{backend:?}: derive fused MoE load failed: {e}"));
            let substrate = crate::planning::bank_substrate(
                backend,
                seismic::NativeAllocations::EXACT,
                Some(HostTier::Linked),
                backend.fills_beside_compute(),
                false,
                &definition,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: linked bank substrate failed: {e}"));
            let load = resident
                .with_expert_bank_at_floor(&definition, substrate)
                .unwrap_or_else(|e| panic!("{backend:?}: partial bank failed: {e}"));
            assert!(
                load.expert_bank().expect("bank").sited(0),
                "{backend:?}: layer 0 must have CPU site admitted"
            );
            let state = ResourcePlanner::state_plan(&definition, &load, PlannedMethod::Plain, codec, limits, capacity)
                .unwrap_or_else(|e| panic!("{backend:?}: state plan failed: {e}"));
            let plan = load
                .program_plan(&definition, codec)
                .unwrap_or_else(|e| panic!("{backend:?}: program plan failed: {e}"));

            let meta_certified = certify_target_family::<NativeGraphLayout>(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| panic!("{backend:?}: NativeGraphLayout certification failed: {e}"));
            let sizing_certified = certify_target_family::<SizingOutline>(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| panic!("{backend:?}: SizingOutline certification failed: {e}"));

            let whole_key = meta_certified.blocks[0]
                .keys()
                .copied()
                .find(|&(_, _, _, stage, _)| stage == Stage::Run(RunStage::Whole))
                .expect("decode Whole stage must be certified");
            let meta_layout = &meta_certified.blocks[0][&whole_key].layout;
            let sizing_outline = &sizing_certified.blocks[0][&whole_key].layout;
            assert_eq!(
                sizing_outline.plan_heap(),
                meta_layout.plan_heap(),
                "{backend:?}: SizingOutline and NativeGraphLayout must agree on plan_heap with conditional publishes"
            );
            assert_eq!(
                sizing_outline.topology_heap(),
                meta_layout.topology_heap(),
                "{backend:?}: SizingOutline and NativeGraphLayout must agree on topology_heap with conditional publishes"
            );
            if let Some(expected_timelines) = expected_timelines {
                assert_eq!(
                    sizing_outline.timeline_count(),
                    expected_timelines,
                    "{backend:?}: sited fused decode block timeline count mismatch"
                );
            }

            let inputs = BlockGraphInputs::of_class(
                &load,
                &definition.decoder,
                &state,
                0,
                ((1, 1, 1, 0, 0), Stage::Run(RunStage::Whole)),
                1,
                BlockCarries::default(),
                meta_certified.outline.served(0),
            );
            let (draft, parks) = super::super::block::checked_block_graph_audit_ports_and_parks(
                backend,
                plan.target().blocks()[0],
                None,
                inputs,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: fused sited decode port audit failed: {e}"));
            assert_eq!(draft.entry_count("routed_route_streamed"), 1, "{backend:?}");
            assert_eq!(draft.entry_count("routed_stage_host"), expected_stage_host, "{backend:?}");
            assert_eq!(draft.entry_count("routed_land"), expected_land, "{backend:?}");
            assert_eq!(draft.entry_count("routed_output_sited"), 1, "{backend:?}");
            let scope = load.expert_bank().expect("bank").layers()[0].scope;
            let expected_parks = if unified {
                vec![
                    GraphTimeline::Publish(scope),
                    GraphTimeline::Park(GraphPark { scope, kind: crate::experts::ParkKind::Site }),
                ]
            } else {
                vec![
                    GraphTimeline::Publish(scope),
                    GraphTimeline::Park(GraphPark { scope, kind: crate::experts::ParkKind::Land }),
                    GraphTimeline::Publish(scope),
                    GraphTimeline::Park(GraphPark { scope, kind: crate::experts::ParkKind::Site }),
                ]
            };
            assert_eq!(
                parks,
                expected_parks,
                "{backend:?}: sited fused decode must emit expected site Publish/Park sequence"
            );
        }
    }

    #[test]
    fn low_rank_streams_certify_across_band_boundaries_on_all_backends() {
        use crate::planning::fixtures;
        use crate::programs::graph::sizing::SizingOutline;

        let definition = fixtures::qwen4exp_fixture_definition_at(4 * fixtures::mix_site_hidden(), 1, 64);
        let rows = magnitude_batching::MAX_CLASS_ROWS;
        let manifest = fixtures::streamed_experts_manifest(&definition);
        let codec = KvCodec::Dense;
        let limits = crate::ResourceLimits {
            max_launch_rows: rows,
            max_prefill_rows: rows,
            ..fixtures::LIMITS
        };
        let capacity = ResourceCapacity {
            domain_bytes: 32 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        for backend in [BackendName::Cuda, BackendName::Vulkan, BackendName::Metal] {
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                ComponentSelection { head: false, vision: false },
                resident_layout(ExecutionPath::Native, backend),
                PlannedMethod::Plain,
                limits,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: load plan failed: {e}"));
            let state = ResourcePlanner::state_plan(&definition, &load, PlannedMethod::Plain, codec, limits, capacity)
                .unwrap_or_else(|e| panic!("{backend:?}: state plan failed: {e}"));
            let plan = load
                .program_plan(&definition, codec)
                .unwrap_or_else(|e| panic!("{backend:?}: program plan failed: {e}"));
            let outline =
                FamilyOutline::of(backend, &load, &definition.decoder, &state, plan.target(), limits).unwrap();
            let bands = |rows| outline.tile_tag(1, rows, false, Stage::Run(RunStage::Whole)).streams;
            assert_eq!(bands(512), 0, "{backend:?}");
            assert!(bands(rows as u64) > 1, "{backend:?}");

            let passes = crate::PassLaunches::whole_chain(limits);
            let layouts = certify_target_family::<NativeGraphLayout>(
                backend, &load, &definition.decoder, &state, plan.target(), limits, passes,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: NativeGraphLayout certification failed: {e}"));
            let sizes = certify_target_family::<SizingOutline>(
                backend, &load, &definition.decoder, &state, plan.target(), limits, passes,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: SizingOutline certification failed: {e}"));
            assert_eq!(layouts.resources.storage, sizes.resources.storage, "{backend:?}");
        }
    }

    /// Regression test for BUG-T3-4: a `LowRankGated` `HyperConnections` MoE
    /// model (`Qwen3.8-Flash-Next` / `Qwen4-35B-A3B` shape) on streamed `P >= 2`
    /// drops `routed.shared` on non-shared-owner ranks, turning their FFN into
    /// `FeedForward::GeneralRouted` with `plain_input = true` over
    /// `SublayerSource::Mix(_)`. Both assessment/target graph construction
    /// (`operators/block.rs`) and streamed bank decode (`routed_route_streamed`
    /// with `S = 0, PT = 1, NM = 0`, both unified and non-unified) must certify
    /// cleanly across CUDA, Vulkan, and Metal.
    #[test]
    fn low_rank_general_routed_streamed_rank1_certifies_and_routes_on_all_backends() {
        use super::super::{GraphPark, GraphTimeline};
        use crate::planning::{HostTier, fixtures};
        use crate::programs::graph::sizing::SizingOutline;
        use crate::FeedForwardProgramSlot;

        let mut definition = fixtures::qwen4exp_fixture_definition_of(1, 64);
        // Simulate rank 1 (`owns_shared = false`): drop the sigmoid-gated shared
        // expert so every MoE sublayer lowers to `FeedForward::GeneralRouted`
        // with `plain_input = true` over `LowRankGated` `HyperConnections`.
        for block in &mut definition.decoder.blocks {
            for sublayer in &mut block.sublayers {
                if let magnitude_family_contracts::Operator::RoutedFfn(routed) = &mut sublayer.op {
                    routed.shared = None;
                }
            }
        }
        let manifest = fixtures::streamed_experts_manifest(&definition);
        let codec = KvCodec::Dense;
        let limits = fixtures::LIMITS;
        let selection = ComponentSelection { head: false, vision: false };
        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };

        for (backend, expected_stage_host, expected_land, unified) in [
            (BackendName::Cuda, 1usize, 0usize, true),
            (BackendName::Vulkan, 1, 0, true),
            (BackendName::Metal, 0, 1, false),
        ] {
            let layout = resident_layout(ExecutionPath::Native, backend);
            let resident = ModelLoadPlan::derive(
                &manifest,
                &definition,
                selection,
                layout,
                PlannedMethod::Plain,
                limits,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: derive rank-1 general routed load failed: {e}"));
            let substrate = crate::planning::bank_substrate(
                backend,
                seismic::NativeAllocations::EXACT,
                Some(HostTier::Linked),
                backend.fills_beside_compute(),
                false,
                &definition,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: linked bank substrate failed: {e}"));
            let load = resident
                .with_expert_bank_at_floor(&definition, substrate)
                .unwrap_or_else(|e| panic!("{backend:?}: partial bank failed: {e}"));
            let state = ResourcePlanner::state_plan(
                &definition,
                &load,
                PlannedMethod::Plain,
                codec,
                limits,
                capacity,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: state plan failed: {e}"));
            let plan = load
                .program_plan(&definition, codec)
                .unwrap_or_else(|e| panic!("{backend:?}: program plan failed: {e}"));
            match plan.target().blocks()[0].feed_forward() {
                Some(FeedForwardProgramSlot::GeneralRouted(binding)) => {
                    assert!(
                        binding.plain_input,
                        "{backend:?}: low-rank general routed binding must have plain_input = true"
                    );
                }
                other => panic!("{backend:?}: expected GeneralRouted slot, got {other:?}"),
            }

            let meta_certified = certify_target_family::<NativeGraphLayout>(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| panic!("{backend:?}: NativeGraphLayout certification failed: {e}"));
            let sizing_certified = certify_target_family::<SizingOutline>(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| panic!("{backend:?}: SizingOutline certification failed: {e}"));

            let whole_key = meta_certified.blocks[0]
                .keys()
                .copied()
                .find(|&(_, _, _, stage, _)| stage == Stage::Run(RunStage::Whole))
                .expect("decode Whole stage must be certified");
            assert_eq!(
                sizing_certified.blocks[0][&whole_key].layout.plan_heap(),
                meta_certified.blocks[0][&whole_key].layout.plan_heap(),
                "{backend:?}: SizingOutline and NativeGraphLayout must agree on plan_heap"
            );
            assert_eq!(
                sizing_certified.blocks[0][&whole_key].layout.topology_heap(),
                meta_certified.blocks[0][&whole_key].layout.topology_heap(),
                "{backend:?}: SizingOutline and NativeGraphLayout must agree on topology_heap"
            );

            let inputs = BlockGraphInputs::of_class(
                &load,
                &definition.decoder,
                &state,
                0,
                ((1, 1, 1, 0, 0), Stage::Run(RunStage::Whole)),
                1,
                BlockCarries::default(),
                meta_certified.outline.served(0),
            );
            let (draft, parks) = super::super::block::checked_block_graph_audit_ports_and_parks(
                backend,
                plan.target().blocks()[0],
                None,
                inputs,
            )
            .unwrap_or_else(|e| {
                panic!("{backend:?}: low-rank general routed streamed decode audit failed: {e}")
            });
            assert_eq!(draft.entry_count("routed_route_streamed"), 1, "{backend:?}");
            assert_eq!(draft.entry_count("routed_select_streamed"), 0, "{backend:?}");
            assert_eq!(draft.entry_count("routed_stage_host"), expected_stage_host, "{backend:?}");
            assert_eq!(draft.entry_count("routed_land"), expected_land, "{backend:?}");
            assert_eq!(draft.entry_count("routed_down_sited"), 1, "{backend:?}");
            assert!(
                draft.entry_count("stream_join") >= 1,
                "{backend:?}: low-rank general routed block must join via stream_join"
            );
            let scope = load.expert_bank().expect("bank").layers()[0].scope;
            let expected_parks = if unified {
                vec![
                    GraphTimeline::Publish(scope),
                    GraphTimeline::Park(GraphPark {
                        scope,
                        kind: crate::experts::ParkKind::Site,
                    }),
                ]
            } else {
                vec![
                    GraphTimeline::Publish(scope),
                    GraphTimeline::Park(GraphPark {
                        scope,
                        kind: crate::experts::ParkKind::Land,
                    }),
                    GraphTimeline::Publish(scope),
                    GraphTimeline::Park(GraphPark {
                        scope,
                        kind: crate::experts::ParkKind::Site,
                    }),
                ]
            };
            assert_eq!(
                parks,
                expected_parks,
                "{backend:?}: low-rank general routed streamed decode must emit expected Publish/Park sequence"
            );
        }
    }

    #[test]
    fn low_rank_rotated_shared_general_routed_split_combine_certifies_on_all_backends() {
        use crate::planning::{HostTier, fixtures};
        use crate::programs::graph::sizing::SizingOutline;
        use crate::FeedForwardProgramSlot;
        use magnitude_family_contracts::{FeedForwardUp, InputBasis, Operator};
        use magnitude_artifacts::gguf::Encoding;

        let mut definition = fixtures::qwen4exp_fixture_definition_of(1, 64);
        let mut shared_weights = Vec::new();
        let hidden = definition.decoder.hidden;
        for block in &mut definition.decoder.blocks {
            for sublayer in &mut block.sublayers {
                if let Operator::RoutedFfn(routed) = &mut sublayer.op {
                    if let Some(shared) = routed.shared.as_mut() {
                        shared.intermediate = 256;
                        // Fixed-seed `RHT_FIXED_SEED` now fuses directly into
                        // `FeedForwardProgramSlot::Routed` (`shared_rht_up/down = 1`);
                        // use a non-fixed seed to exercise `GeneralRouted` with
                        // `shared_rht_up() == true` and split `Combine`.
                        shared.input_basis = Some(InputBasis::Rht256 {
                            seed: magnitude_kernels::constants::RHT_FIXED_SEED ^ 1,
                        });
                        if let FeedForwardUp::Gated { gate, up, .. } = &mut shared.up {
                            gate.shape = vec![256, hidden];
                            up.shape = vec![256, hidden];
                            shared_weights.push(gate.name.clone());
                            shared_weights.push(up.name.clone());
                        }
                        shared.down.shape = vec![hidden, 256];
                        shared_weights.push(shared.down.name.clone());
                    }
                }
            }
        }
        let mut manifest = fixtures::streamed_experts_manifest(&definition);
        let mut offset = 0u64;
        for tensor in &mut manifest.target.tensors {
            if shared_weights.iter().any(|name| name == &tensor.name) {
                tensor.encoding = Encoding::Elastic6;
                let elements: u64 = tensor.shape.iter().product();
                tensor.nbytes = (elements / 256) * u64::from(Encoding::Elastic6.block_bytes());
            }
            tensor.offset = offset;
            offset += tensor.nbytes;
        }
        manifest.target.files[0].size = offset;
        let codec = KvCodec::Dense;
        let limits = fixtures::LIMITS;
        let selection = ComponentSelection { head: false, vision: false };
        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };

        for backend in [BackendName::Cuda, BackendName::Vulkan, BackendName::Metal] {
            let layout = resident_layout(ExecutionPath::Native, backend);
            let resident = ModelLoadPlan::derive(
                &manifest,
                &definition,
                selection,
                layout,
                PlannedMethod::Plain,
                limits,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: derive rotated shared load failed: {e}"));
            let substrate = crate::planning::bank_substrate(
                backend,
                seismic::NativeAllocations::EXACT,
                Some(HostTier::Linked),
                backend.fills_beside_compute(),
                false,
                &definition,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: linked bank substrate failed: {e}"));
            let load = resident
                .with_expert_bank_at_floor(&definition, substrate)
                .unwrap_or_else(|e| panic!("{backend:?}: partial bank failed: {e}"));
            let state = ResourcePlanner::state_plan(
                &definition,
                &load,
                PlannedMethod::Plain,
                codec,
                limits,
                capacity,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: state plan failed: {e}"));
            let plan = load
                .program_plan(&definition, codec)
                .unwrap_or_else(|e| panic!("{backend:?}: program plan failed: {e}"));
            match plan.target().blocks()[0].feed_forward() {
                Some(FeedForwardProgramSlot::GeneralRouted(binding)) => {
                    assert!(binding.shared_rht_up(), "{backend:?}: expected shared_rht_up");
                }
                other => panic!("{backend:?}: expected GeneralRouted slot, got {other:?}"),
            }
            let meta_certified = certify_target_family::<NativeGraphLayout>(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| panic!("{backend:?}: NativeGraphLayout certification failed: {e}"));
            let sizing_certified = certify_target_family::<SizingOutline>(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| panic!("{backend:?}: SizingOutline certification failed: {e}"));
            let combine_key = meta_certified.blocks[0]
                .keys()
                .copied()
                .find(|&(_, _, _, stage, _)| stage == Stage::Run(RunStage::Combine))
                .expect("split Combine stage must be certified");
            assert_eq!(
                sizing_certified.blocks[0][&combine_key].layout.plan_heap(),
                meta_certified.blocks[0][&combine_key].layout.plan_heap(),
                "{backend:?}: SizingOutline and NativeGraphLayout must agree on Combine plan_heap"
            );
            assert_eq!(
                sizing_certified.blocks[0][&combine_key].layout.topology_heap(),
                meta_certified.blocks[0][&combine_key].layout.topology_heap(),
                "{backend:?}: SizingOutline and NativeGraphLayout must agree on Combine topology_heap"
            );
        }
    }
}

/// Regression tests for Issue #385: chunking oversized `GroupBuffers` and pool
/// allocations by `device.limits().max_allocation` (e.g. 4 GiB - 4 on Linux
/// RADV Vulkan or 2 GiB on Windows AMD Vulkan) while keeping every individual
/// place slice contiguous within a single allocation and 256B-aligned
/// (`BUFFER_ALIGNMENT`).
#[cfg(test)]
mod chunked_group_allocation_tests {
    use super::super::bound::{ChunkedRowBuffer, chunk_places_for_limit};
    use super::super::classes::Passes;
    use super::*;
    use crate::planning::fixtures::{LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest};
    use crate::{ComponentSelection, ExecutionPath, PlannedMethod, ResourceCapacity, ResourcePlanner, resident_layout};
    use magnitude_state::KvCodec;

    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    const RADV_MAX: u64 = 4 * GIB - 4;
    const WIN_AMD_MAX: u64 = 2 * GIB;

    #[test]
    fn chunk_places_for_limit_splits_5_9_gib_group_on_radv_and_win_amd_and_rejects_oversized_single_place() {
        // 5.9 GiB prompt group: 64 places * 94.4 MiB ≈ 6,041 MiB (~5.90 GiB).
        let places = 64usize;
        let place_bytes = 94 * MIB + 512 * 1024; // 94.5 MiB/place -> 6,048 MiB (~5.91 GiB) total
        let total_bytes = (places as u64) * place_bytes;
        assert!(total_bytes > RADV_MAX);

        // Linux RADV (4 GiB - 4): aligned to pass_launches=16 -> 32 places/chunk (3.02 GiB <= RADV_MAX).
        let radv_chunk = chunk_places_for_limit(places, place_bytes, RADV_MAX, Some(16))
            .expect("5.9 GiB group chunks cleanly under 4 GiB - 4 RADV limit");
        assert_eq!(radv_chunk, 32);
        assert!((radv_chunk as u64) * place_bytes <= RADV_MAX);
        assert_eq!(places.div_ceil(radv_chunk), 2);

        // Windows AMD (2 GiB): aligned to pass_launches=16 -> 16 places/chunk (1.51 GiB <= 2 GiB).
        let win_chunk = chunk_places_for_limit(places, place_bytes, WIN_AMD_MAX, Some(16))
            .expect("5.9 GiB group chunks cleanly under 2 GiB Windows AMD limit");
        assert_eq!(win_chunk, 16);
        assert!((win_chunk as u64) * place_bytes <= WIN_AMD_MAX);
        assert_eq!(places.div_ceil(win_chunk), 4);

        // Single-chunk zero-overhead fast path when total fits.
        let unchunked = chunk_places_for_limit(places, place_bytes, 16 * GIB, Some(16))
            .expect("group fitting under 16 GiB stays unchunked");
        assert_eq!(unchunked, places);

        // Single unchunkable place > max_allocation_bytes is cleanly rejected
        // with accurate required & available bytes (never 0 available).
        let oversized_place = WIN_AMD_MAX + 64 * MIB;
        let err = chunk_places_for_limit(places, oversized_place, WIN_AMD_MAX, Some(16)).unwrap_err();
        assert!(
            matches!(
                err,
                crate::AllocationError::Tensor(seismic::TensorError::Execution(
                    seismic::ExecutionError::AllocationCapacity { ref required, available }
                )) if *required == oversized_place.into() && available == WIN_AMD_MAX
            ),
            "oversized single place must fail with AllocationCapacity(required, available), got {err:?}"
        );
    }

    #[test]
    fn chunked_row_buffer_guarantees_contiguous_256b_aligned_place_slices_and_exact_total_bytes() {
        let catalog = seismic::Devices::discover(&[]).expect("discover devices");
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu)
            .expect("open CPU device");
        let charges = seismic::Charges::tally(&device);

        // 12 places * (64 rows * 256 cols * 4B f32 = 64 KiB/place) = 768 KiB total.
        let places = 12usize;
        let region_rows = 64u64;
        let width = 256u64;
        let place_bytes = region_rows * width * 4;
        assert_eq!(place_bytes % seismic::sizing::BUFFER_ALIGNMENT, 0);

        // Cap at 200 KiB -> 3 places/chunk (192 KiB <= 200 KiB) -> 4 chunks.
        let cap = 200 * 1024;
        let buf = ChunkedRowBuffer::zeros(
            &charges,
            &(seismic::Element::f32(), vec![places as u64 * region_rows, width]),
            places,
            region_rows,
            cap,
        )
        .expect("chunked row buffer allocates cleanly");
        assert_eq!(buf.places_per_chunk(), 3);
        assert_eq!(buf.chunks().len(), 4);
        let total_backing: u64 = buf.chunks().iter().map(seismic::Tensor::byte_len).sum();
        assert_eq!(total_backing, (places as u64) * place_bytes);
        for chunk in buf.chunks() {
            assert!(
                chunk.byte_len() <= cap,
                "chunk byte_len {} exceeds cap {cap}",
                chunk.byte_len()
            );
        }

        // Verify every place slice lies contiguously inside its single backing
        // chunk allocation and starts at a 256B-aligned device address.
        for place in 0..places {
            let slice = buf.place_rows(place, region_rows).expect("place slice");
            let (_, _, chunk) = buf.chunk_for_place(place).expect("chunk lookup");
            let slice_addr = slice.device_address();
            let chunk_addr = chunk.device_address();
            let local_place = (place % buf.places_per_chunk()) as u64;
            assert_eq!(
                slice_addr,
                chunk_addr + local_place * place_bytes,
                "place {place} must live contiguously inside its backing chunk"
            );
            assert_eq!(
                slice_addr % seismic::sizing::BUFFER_ALIGNMENT,
                0,
                "place {place} address {slice_addr:#x} must be 256B-aligned"
            );
            assert_eq!(slice.byte_len(), place_bytes);
        }

        // Unchunked fast path: cap >= total_bytes -> exactly 1 backing chunk.
        let unchunked = ChunkedRowBuffer::zeros(
            &charges,
            &(seismic::Element::f32(), vec![places as u64 * region_rows, width]),
            places,
            region_rows,
            total_backing,
        )
        .expect("unchunked fast path allocates 1 chunk");
        assert_eq!(unchunked.chunks().len(), 1);
        assert_eq!(unchunked.places_per_chunk(), places);

        // Single-place oversized rejection: cap < place_bytes -> AllocationCapacity.
        let too_small = place_bytes - 1;
        let err = ChunkedRowBuffer::zeros(
            &charges,
            &(seismic::Element::f32(), vec![places as u64 * region_rows, width]),
            places,
            region_rows,
            too_small,
        )
        .err()
        .expect("single place exceeding cap must fail");
        assert!(matches!(
            err,
            crate::AllocationError::Tensor(seismic::TensorError::Execution(
                seismic::ExecutionError::AllocationCapacity { ref required, available }
            )) if *required == place_bytes.into() && available == too_small
        ));
    }

    #[test]
    fn passes_sets_within_never_crosses_chunk_boundaries_and_matches_unchunked_sets() {
        for launches in [1usize, 2, 4, 8, 16] {
            let passes = Passes::with_launches(launches);
            for runs in 1..=20usize {
                for merged in 1..=runs {
                    // Unchunked (`max_chunk_places >= runs`) matches `sets()` identically.
                    let expected: Vec<_> = passes.sets(runs, merged).collect();
                    assert_eq!(passes.sets_within(runs, merged, runs), expected);
                    assert_eq!(passes.sets_within(runs, merged, runs + 5), expected);

                    // Chunked (`max_chunk_places < runs`): exact partition of `0..runs`,
                    // every range fits in one chunk and <= `launches`.
                    for chunk in [1usize, 2, 3, 4, 6, 8] {
                        let sets = passes.sets_within(runs, merged, chunk);
                        let mut cursor = 0usize;
                        for range in &sets {
                            assert!(!range.is_empty());
                            assert_eq!(range.start, cursor);
                            assert!(range.len() <= launches.min(chunk));
                            assert_eq!(
                                range.start / chunk,
                                (range.end - 1) / chunk,
                                "range {range:?} crossed chunk boundary {chunk} (launches={launches}, runs={runs}, merged={merged})"
                            );
                            cursor = range.end;
                        }
                        assert_eq!(cursor, runs);
                    }
                }
            }
        }
    }

    #[test]
    fn planning_group_largest_allocation_tracks_single_place_and_unchunkable_pass_buffers() {
        let backend = BackendName::Vulkan;
        let chain = 64usize;
        let limits = ResourceLimits {
            chain_capacity: std::num::NonZeroUsize::new(chain).unwrap(),
            ..LIMITS
        };
        let definition = qwen4exp_fixture_definition_of(4, 32);
        let manifest = streamed_experts_manifest(&definition);
        let selection = ComponentSelection { head: false, vision: false };
        let derived = ModelLoadPlan::derive(
            &manifest,
            &definition,
            selection,
            resident_layout(ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            limits,
        )
        .unwrap();
        let capacity = ResourceCapacity {
            domain_bytes: 64 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let state = ResourcePlanner::state_plan(
            &definition,
            &derived,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
            capacity,
        )
        .unwrap();
        let plan = derived.program_plan(&definition, KvCodec::Dense).unwrap();
        let budget = derived.pass(limits);
        let checked = super::super::certify::checked_target_family(
            backend,
            &derived,
            &definition.decoder,
            &state,
            plan.target(),
            limits,
            budget,
        )
        .unwrap();

        let total_group_device = checked.group_demand.at(budget).device;
        let largest_single = *checked.group_largest_allocation.at(budget);
        assert!(largest_single > 0, "routed target must report non-zero group_largest_allocation");
        assert!(
            largest_single < total_group_device,
            "chunkable 64-place group largest single allocation ({largest_single}) must be strictly smaller than total group demand ({total_group_device})"
        );
    }

    #[test]
    fn vulkan_live_max_allocation_bounds_pool_blocks_and_chunked_group_buffers() {
        let catalog = seismic::Devices::discover(&[]).expect("discover devices");
        let Ok(device) = crate::test_support::open_backend(&catalog, BackendName::Vulkan) else {
            return;
        };
        let max_alloc = device.info().limits().max_allocation.bytes();
        assert!(max_alloc > 0, "live Vulkan device reports positive maxMemoryAllocationSize");
        let native_allocs = device.native_allocations();
        assert!(
            native_allocs.max_allocation <= max_alloc,
            "native_allocations.max_allocation ({}) must be bounded by maxMemoryAllocationSize ({max_alloc})",
            native_allocs.max_allocation
        );

        // Pool block sizing under live Vulkan NativeAllocations stays <= max_alloc.
        let pool_block = seismic::block_bytes(seismic::BlockSizing {
            granule: 64 * MIB,
            allocations: native_allocs,
        })
        .expect("64 MiB pool granule sizes cleanly on live Vulkan");
        assert!(
            pool_block.held <= max_alloc,
            "live Vulkan pool block held {} exceeds max_alloc {max_alloc}",
            pool_block.held
        );

        // Real Vulkan ChunkedRowBuffer split across chunks, verifying contiguous
        // backing and 256B alignment on live GPU memory.
        let charges = seismic::Charges::tally(&device);
        let places = 8usize;
        let region_rows = 64u64;
        let width = 256u64;
        let place_bytes = region_rows * width * 4; // 64 KiB/place -> 512 KiB total
        let synthetic_cap = 150 * 1024; // forces 2 places/chunk -> 4 real Vulkan buffers
        let buf = ChunkedRowBuffer::zeros(
            &charges,
            &(seismic::Element::f32(), vec![places as u64 * region_rows, width]),
            places,
            region_rows,
            synthetic_cap,
        )
        .expect("chunked Vulkan row buffer allocates cleanly");
        assert_eq!(buf.places_per_chunk(), 2);
        assert_eq!(buf.chunks().len(), 4);
        for place in 0..places {
            let slice = buf.place_rows(place, region_rows).expect("Vulkan place slice");
            let (_, _, chunk) = buf.chunk_for_place(place).expect("Vulkan chunk");
            let local_place = (place % buf.places_per_chunk()) as u64;
            assert_eq!(slice.device_address(), chunk.device_address() + local_place * place_bytes);
            assert_eq!(slice.device_address() % seismic::sizing::BUFFER_ALIGNMENT, 0);
            assert_eq!(slice.byte_len(), place_bytes);
            assert!(chunk.byte_len() <= synthetic_cap);
        }

        // Single-place request exceeding real Vulkan max_allocation fails cleanly.
        let oversized_rows = (max_alloc / (width * 4)) + 1;
        let err = ChunkedRowBuffer::zeros(
            &charges,
            &(seismic::Element::f32(), vec![oversized_rows, width]),
            1,
            oversized_rows,
            max_alloc,
        )
        .err()
        .expect("single place > live Vulkan max_allocation must fail cleanly");
        assert!(matches!(
            err,
            crate::AllocationError::Tensor(seismic::TensorError::Execution(
                seismic::ExecutionError::AllocationCapacity { available, .. }
            )) if available == max_alloc
        ));
    }
}

/// Regression for P1 (gated selected-read attention, e.g. GLM-5.3 Flash):
/// `AttentionBinding::fuses_indexer_query()` fuses `IQ` into `attention_project`
/// even when the key pool is gated (`selection.keys.gate.is_some()`), so
/// `attention_project` is prepared with static `IQ = heads * width` (e.g. 128).
/// Unscored attending classes (`listed = 0, scored = 0`) MUST load the fused
/// indexer query weight and emit `IQ == binding.indexer_query_rows()`, never 0.
#[test]
fn gated_selected_read_unscored_class_emits_fused_indexer_query_rows() {
    use super::block::checked_block_graph_launches;
    use crate::planning::fixtures::{fixture_definition, fixture_manifest};
    use crate::{
        ComponentSelection, ExecutionPath, MixerProgramSlot, PlannedMethod, ResourceCapacity,
        ResourceLimits, ResourcePlanner, resident_layout,
    };
    use magnitude_family_contracts::{
        HeadNorm, HeadWeights, HistoryReads, Indexer, IndexerInput, IndexerKeys, IndexerQuery,
        LayerNorm, Operator, Pool, PoolNorm, PooledRows, RmsNorm, RowRounding, Selection,
        WeightDescriptor,
    };
    use magnitude_state::KvCodec;

    let mut definition = fixture_definition();
    definition.decoder.context_limit = 64;
    let hidden = definition.decoder.hidden;
    let Operator::Attention(attention) = &mut definition.decoder.blocks[0].sublayers[0].op else {
        panic!("fixture block 0 must be attention");
    };
    let norm = |name: &str| RmsNorm {
        weight: WeightDescriptor::stored(name, vec![64]),
        epsilon: 1e-6,
    };
    attention.history[0].reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
        heads: 2,
        width: 64,
        query: IndexerQuery {
            input: IndexerInput::Hidden,
            pre_norm: None,
            projection: WeightDescriptor::stored("indexer_q", vec![128, hidden]),
            norm: HeadNorm::Rms(norm("indexer_q_norm")),
            rounding: RowRounding::None,
        },
        keys: IndexerKeys::Pooled(PooledRows {
            rate: 4,
            projection: WeightDescriptor::stored("indexer_k", vec![64, hidden]),
            pool: Pool::SoftmaxGated {
                gate: WeightDescriptor::stored("indexer_k_gate", vec![64, hidden]),
                position: Some(WeightDescriptor::stored("indexer_k_place", vec![4, 64])),
            },
            norm: PoolNorm::Token {
                norm: LayerNorm {
                    weight: WeightDescriptor::stored("indexer_k_norm", vec![64]),
                    epsilon: 1e-6,
                },
                bias: WeightDescriptor::stored("indexer_k_bias", vec![64]),
            },
            rounding: RowRounding::None,
        }),
        head_weights: HeadWeights::Uniform,
        scale: 0.125,
        top: 1,
        candidates: magnitude_family_contracts::Candidates::All,
    })));
    let manifest = fixture_manifest(&definition);
    let limits = ResourceLimits {
        max_launch_rows: 16,
        max_prefill_rows: 16,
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
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            resident_layout(ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            limits,
        )
        .expect("derive load plan");
        let plan = load.program_plan(&definition, KvCodec::Dense).expect("program plan");
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
            ResourceCapacity {
                domain_bytes: 64 << 30,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .expect("state plan");
        let slot = plan.target().blocks()[0];
        let MixerProgramSlot::Attention(binding) = slot.mixer() else {
            panic!("expected Attention mixer slot");
        };
        assert!(
            binding.fuses_indexer_query(),
            "{backend:?}: gated selected-read with Hidden input and no pre_norm must fuse IQ"
        );
        assert_eq!(binding.indexer_query_rows(), 128, "{backend:?}");
        assert!(!binding.fuses_indexer_key(), "{backend:?}: gated key pool must not fuse IK");

        let outline =
            FamilyOutline::of(backend, &load, &definition.decoder, &state, plan.target(), limits)
                .expect("FamilyOutline");
        let listings = block_listings(&state, backend, slot, 0, 16).expect("block_listings");
        let unscored = block_classes(BlockKeeps::History, 16, 16, 1, &listings, false)
            .into_iter()
            .find(|class| class.4 == 0) // scored == 0
            .expect("must have an unscored attending class");
        let staged = (unscored, Stage::Run(RunStage::Whole));
        let launches = checked_block_graph_launches(
            backend,
            slot,
            None,
            BlockGraphInputs::of_class(
                &load,
                &definition.decoder,
                &state,
                0,
                staged,
                unscored.0,
                BlockCarries::default(),
                outline.served(0),
            ),
        )
        .expect("draft unscored class");
        let project_iq = launches
            .iter()
            .find(|(name, _)| *name == "attention_project")
            .and_then(|(_, dims)| {
                dims.iter()
                    .find(|(k, _)| k == "IQ")
                    .map(|(_, v)| *v)
            })
            .expect("attention_project launch with IQ dim");
        assert_eq!(
            project_iq,
            seismic::Dim::from(binding.indexer_query_rows()),
            "{backend:?}: unscored attending class must emit IQ = {} matching prepared attention_project",
            binding.indexer_query_rows()
        );
    }
}

/// Regression for Issue #811:
/// Metal `Q8_0` (`q8g32s` `Rows32`, packing bound extent > 0) NemoChonk-style
/// Sparse MQA + rate-1 Lightning Indexer (`fuses_indexer_key() == true`,
/// `pre_norm = Some`, `fuses_indexer_query() == false`) must certify both
/// `RunStage::Whole` and `RunStage::Front` (scored & unscored) with zero
/// `NativePortUnbound`, wiring `IKB` and `indexer_key_bound` into
/// `attention_project`.
#[test]
fn metal_q8_fused_indexer_key_pre_norm_certifies_whole_and_front_without_unbound_ports() {
    use super::block::checked_block_graph_launches;
    use crate::planning::fixtures::{
        RoutedShape, relaid_manifest, routed_fixture_definition, streamed_experts_manifest,
    };
    use crate::{
        ComponentSelection, ExecutionPath, MixerProgramSlot, PlannedMethod, ResourceCapacity,
        ResourceLimits, ResourcePlanner, resident_layout,
    };
    use magnitude_artifacts::gguf::Encoding;
    use magnitude_family_contracts::{
        CenteredNorm, HeadNorm, HeadWeights, HistoryReads, Indexer, IndexerInput, IndexerKeys,
        IndexerQuery, LayerNorm, Operator, Pool, PoolNorm, PooledRows, QueryProjection, RmsNorm,
        RowProducer, RowRounding, Selection, ValueSource, WeightDescriptor, WeightKind, WeightRole,
        WeightScope,
    };
    use magnitude_state::KvCodec;

    let mut definition = routed_fixture_definition(RoutedShape {
        layers: 3,
        experts: 64,
        selected: 4,
        hidden: 512,
        intermediate: 512,
    });
    definition.decoder.context_limit = 64;
    let hidden = definition.decoder.hidden;
    let Operator::Attention(attention) = &mut definition.decoder.blocks[0].sublayers[0].op else {
        panic!("routed fixture block 0 sublayer 0 must be attention");
    };
    let q_name = match &attention.query {
        QueryProjection::Full(w) => w.name.clone(),
        QueryProjection::LowRank { down, .. } => down.name.clone(),
    };
    let (k_name, v_name) = match &attention.history[0].rows {
        magnitude_family_contracts::HistoryRows::Own(RowProducer::Projected(rows)) => (
            rows.key.name.clone(),
            match &rows.value {
                ValueSource::Projected(v) => Some(v.name.clone()),
                _ => None,
            },
        ),
        _ => panic!("expected own projected key/value producer"),
    };
    let rms = |name: &str, width: u64| RmsNorm {
        weight: WeightDescriptor::stored(name, vec![width]),
        epsilon: 1e-6,
    };
    attention.history[0].reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
        heads: 2,
        width: 64,
        query: IndexerQuery {
            input: IndexerInput::Hidden,
            pre_norm: Some(CenteredNorm {
                weight: WeightDescriptor::stored("indexer_q_pre_norm", vec![hidden]),
                bias: WeightDescriptor::stored("indexer_q_pre_norm_bias", vec![hidden]),
                epsilon: 1e-6,
            }),
            projection: WeightDescriptor::stored("indexer_q", vec![128, hidden]),
            norm: HeadNorm::Rms(rms("indexer_q_norm", 64)),
            rounding: RowRounding::None,
        },
        keys: IndexerKeys::Pooled(PooledRows {
            rate: 1,
            projection: WeightDescriptor::stored("indexer_k", vec![64, hidden]),
            pool: Pool::Identity,
            norm: PoolNorm::Token {
                norm: LayerNorm {
                    weight: WeightDescriptor::stored("indexer_k_norm", vec![64]),
                    epsilon: 1e-6,
                },
                bias: WeightDescriptor::stored("indexer_k_bias", vec![64]),
            },
            rounding: RowRounding::None,
        }),
        head_weights: HeadWeights::Uniform,
        scale: 0.125,
        top: 1,
        candidates: magnitude_family_contracts::Candidates::All,
    })));

    let mut q8_names = vec![q_name, k_name, "indexer_q".into(), "indexer_k".into()];
    if let Some(v) = v_name {
        q8_names.push(v);
    }
    let manifest = relaid_manifest(
        streamed_experts_manifest(&definition),
        &q8_names,
        Encoding::Q8_0,
        34,
    );
    let limits = ResourceLimits {
        max_launch_rows: 64,
        max_prefill_rows: 64,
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

    let backend = BackendName::Metal;
    let resident = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection { head: false, vision: false },
        resident_layout(ExecutionPath::Native, backend),
        PlannedMethod::Plain,
        limits,
    )
    .expect("derive load plan");
    let host = crate::planning::HostTier::Unified(crate::planning::Parking::InKernels);
    let substrate = crate::planning::bank_substrate(
        backend,
        seismic::NativeAllocations::EXACT,
        Some(host),
        backend.fills_beside_compute(),
        false,
        &definition,
    )
    .expect("bank_substrate");
    let load = resident
        .with_expert_bank_at_floor(&definition, substrate)
        .expect("with_expert_bank_at_floor");
    assert!(
        !load.expert_bank().expect("bank").whole(),
        "partial bank required so RunStage::Front is sealed alongside RunStage::Whole"
    );

    let plan = load.program_plan(&definition, KvCodec::Dense).expect("program plan");
    let state = ResourcePlanner::state_plan(
        &definition,
        &load,
        PlannedMethod::Plain,
        KvCodec::Dense,
        limits,
        ResourceCapacity {
            domain_bytes: 64 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
    .expect("state plan");
    let slot = plan.target().blocks()[0];
    let MixerProgramSlot::Attention(binding) = slot.mixer() else {
        panic!("expected Attention mixer slot");
    };
    assert!(
        binding.fuses_indexer_key(),
        "rate-1 ungated Q8_0 Lightning Indexer must fuse IK"
    );
    assert!(
        !binding.fuses_indexer_query(),
        "pre_norm = Some must not fuse IQ"
    );
    let ik_role = WeightRole {
        scope: WeightScope::TargetSublayer(magnitude_family_contracts::SublayerIndex {
            block: 0,
            sublayer: 0,
        }),
        kind: WeightKind::IndexerKey,
    };
    let ik_bound = load
        .weight(ik_role)
        .expect("IndexerKey weight plan")
        .bound
        .expect("Metal Q8_0 IndexerKey must carry a packing bound");
    assert!(ik_bound.greater_than(0), "Metal Q8_0 IndexerKey bound must be > 0");

    let certified = certify_target_family::<seismic::NativeGraphLayout>(
        backend,
        &load,
        &definition.decoder,
        &state,
        plan.target(),
        limits,
        crate::PassLaunches::whole_chain(limits),
    )
    .expect("Metal Q8_0 fused IK + pre_norm must certify with zero NativePortUnbound");

    let block0 = &certified.blocks[0];
    assert!(
        block0.keys().any(|&(_, _, _, stage, _)| stage == Stage::Run(RunStage::Whole)),
        "expected RunStage::Whole to be certified"
    );
    assert!(
        block0.keys().any(|&(_, _, _, stage, _)| stage == Stage::Run(RunStage::Front)),
        "expected RunStage::Front to be certified"
    );

    let outline =
        FamilyOutline::of(backend, &load, &definition.decoder, &state, plan.target(), limits)
            .expect("FamilyOutline");
    for (stage, rows) in [(RunStage::Whole, 16u64), (RunStage::Front, 64u64)] {
        let listings = block_listings(&state, backend, slot, 0, rows).expect("block_listings");
        let classes = block_classes(BlockKeeps::History, rows, 16, 1, &listings, true);
        let unscored = classes.iter().copied().find(|c| c.4 == 0).expect("unscored class");
        let scored = classes.iter().copied().find(|c| c.4 > 0).expect("scored class");
        for (label, class) in [("unscored", unscored), ("scored", scored)] {
            let launches = checked_block_graph_launches(
                backend,
                slot,
                None,
                BlockGraphInputs::of_class(
                    &load,
                    &definition.decoder,
                    &state,
                    0,
                    (class, Stage::Run(stage)),
                    class.0,
                    BlockCarries::default(),
                    outline.served(0),
                ),
            )
            .unwrap_or_else(|e| panic!("{label} {stage:?} draft failed: {e}"));
            let dims = launches
                .iter()
                .find(|(name, _)| *name == "attention_project")
                .map(|(_, dims)| dims)
                .expect("attention_project launch");
            let dim = |k: &str| {
                dims.iter()
                    .find(|(name, _)| name == k)
                    .map(|(_, v)| *v)
                    .unwrap_or_else(|| panic!("missing dim {k}"))
            };
            assert_eq!(dim("IQ"), seismic::Dim::from(0), "{label} {stage:?}: IQ");
            assert_eq!(dim("IQB"), seismic::Dim::from(0), "{label} {stage:?}: IQB");
            assert_eq!(dim("IK"), seismic::Dim::from(64), "{label} {stage:?}: IK");
            assert_eq!(dim("IKB"), ik_bound, "{label} {stage:?}: IKB");
        }
    }
}

/// Regression for Issue #811 (fused IQ + Metal packing bounds):
/// Metal `Q8_0` `Hidden` + `pre_norm = None` (`fuses_indexer_query() == true`)
/// must bind `indexer_query_bound` (`IQB > 0`) and certify both scored and
/// unscored classes with zero `NativePortUnbound`, both when `IK` is fused
/// (ungated pool) and when `IK` is separate (gated pool).
#[test]
fn metal_q8_fused_indexer_query_hidden_no_pre_norm_certifies_scored_and_unscored() {
    use super::block::checked_block_graph_launches;
    use crate::planning::fixtures::{fixture_definition, fixture_manifest, relaid_manifest};
    use crate::{
        ComponentSelection, ExecutionPath, MixerProgramSlot, PlannedMethod, ResourceCapacity,
        ResourceLimits, ResourcePlanner, resident_layout,
    };
    use magnitude_artifacts::gguf::Encoding;
    use magnitude_family_contracts::{
        HeadNorm, HeadWeights, HistoryReads, Indexer, IndexerInput, IndexerKeys, IndexerQuery,
        LayerNorm, Operator, Pool, PoolNorm, PooledRows, QueryProjection, RmsNorm, RowProducer,
        RowRounding, Selection, ValueSource, WeightDescriptor, WeightKind, WeightRole, WeightScope,
    };
    use magnitude_state::KvCodec;

    let limits = ResourceLimits {
        max_launch_rows: 16,
        max_prefill_rows: 16,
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

    for gated in [false, true] {
        let mut definition = fixture_definition();
        definition.decoder.context_limit = 64;
        let hidden = definition.decoder.hidden;
        let Operator::Attention(attention) = &mut definition.decoder.blocks[0].sublayers[0].op else {
            panic!("fixture block 0 must be attention");
        };
        let q_name = match &attention.query {
            QueryProjection::Full(w) => w.name.clone(),
            QueryProjection::LowRank { down, .. } => down.name.clone(),
        };
        let (k_name, v_name) = match &attention.history[0].rows {
            magnitude_family_contracts::HistoryRows::Own(RowProducer::Projected(rows)) => (
                rows.key.name.clone(),
                match &rows.value {
                    ValueSource::Projected(v) => Some(v.name.clone()),
                    _ => None,
                },
            ),
            _ => panic!("expected own projected key/value producer"),
        };
        let norm = |name: &str| RmsNorm {
            weight: WeightDescriptor::stored(name, vec![64]),
            epsilon: 1e-6,
        };
        let pool = if gated {
            Pool::SoftmaxGated {
                gate: WeightDescriptor::stored("indexer_k_gate", vec![64, hidden]),
                position: Some(WeightDescriptor::stored("indexer_k_place", vec![4, 64])),
            }
        } else {
            Pool::Mean
        };
        attention.history[0].reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
            heads: 2,
            width: 64,
            query: IndexerQuery {
                input: IndexerInput::Hidden,
                pre_norm: None,
                projection: WeightDescriptor::stored("indexer_q", vec![128, hidden]),
                norm: HeadNorm::Rms(norm("indexer_q_norm")),
                rounding: RowRounding::None,
            },
            keys: IndexerKeys::Pooled(PooledRows {
                rate: 4,
                projection: WeightDescriptor::stored("indexer_k", vec![64, hidden]),
                pool,
                norm: PoolNorm::Token {
                    norm: LayerNorm {
                        weight: WeightDescriptor::stored("indexer_k_norm", vec![64]),
                        epsilon: 1e-6,
                    },
                    bias: WeightDescriptor::stored("indexer_k_bias", vec![64]),
                },
                rounding: RowRounding::None,
            }),
            head_weights: HeadWeights::Uniform,
            scale: 0.125,
            top: 1,
            candidates: magnitude_family_contracts::Candidates::All,
        })));
        let mut q8_names = vec![q_name, k_name, "indexer_q".into(), "indexer_k".into()];
        if let Some(v) = v_name {
            q8_names.push(v);
        }
        let manifest = relaid_manifest(fixture_manifest(&definition), &q8_names, Encoding::Q8_0, 34);

        let backend = BackendName::Metal;
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            resident_layout(ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            limits,
        )
        .expect("derive load plan");
        let plan = load.program_plan(&definition, KvCodec::Dense).expect("program plan");
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
            ResourceCapacity {
                domain_bytes: 64 << 30,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .expect("state plan");
        let slot = plan.target().blocks()[0];
        let MixerProgramSlot::Attention(binding) = slot.mixer() else {
            panic!("expected Attention mixer slot");
        };
        assert!(binding.fuses_indexer_query(), "gated={gated}: must fuse IQ");
        assert_eq!(binding.fuses_indexer_key(), !gated, "gated={gated}: IK fusion");
        let scope = WeightScope::TargetSublayer(magnitude_family_contracts::SublayerIndex {
            block: 0,
            sublayer: 0,
        });
        let iq_bound = load
            .weight(WeightRole { scope, kind: WeightKind::IndexerQuery })
            .expect("IndexerQuery weight plan")
            .bound
            .expect("Metal Q8_0 IndexerQuery must carry a packing bound");
        let ik_bound = load
            .weight(WeightRole { scope, kind: WeightKind::IndexerKey })
            .expect("IndexerKey weight plan")
            .bound
            .expect("Metal Q8_0 IndexerKey must carry a packing bound");
        assert!(iq_bound.greater_than(0) && ik_bound.greater_than(0));

        certify_target_family::<seismic::NativeGraphLayout>(
            backend,
            &load,
            &definition.decoder,
            &state,
            plan.target(),
            limits,
            crate::PassLaunches::whole_chain(limits),
        )
        .unwrap_or_else(|e| panic!("gated={gated}: Metal Q8_0 fused IQ certification failed: {e}"));

        let outline =
            FamilyOutline::of(backend, &load, &definition.decoder, &state, plan.target(), limits)
                .expect("FamilyOutline");
        let listings = block_listings(&state, backend, slot, 0, 16).expect("block_listings");
        let classes = block_classes(BlockKeeps::History, 16, 16, 1, &listings, true);
        let unscored = classes.iter().copied().find(|c| c.4 == 0).expect("unscored class");
        let scored = classes.iter().copied().find(|c| c.4 > 0).expect("scored class");
        for (label, class) in [("unscored", unscored), ("scored", scored)] {
            let launches = checked_block_graph_launches(
                backend,
                slot,
                None,
                BlockGraphInputs::of_class(
                    &load,
                    &definition.decoder,
                    &state,
                    0,
                    (class, Stage::Run(RunStage::Whole)),
                    class.0,
                    BlockCarries::default(),
                    outline.served(0),
                ),
            )
            .unwrap_or_else(|e| panic!("gated={gated} {label} draft failed: {e}"));
            let dims = launches
                .iter()
                .find(|(name, _)| *name == "attention_project")
                .map(|(_, dims)| dims)
                .expect("attention_project launch");
            let dim = |k: &str| {
                dims.iter()
                    .find(|(name, _)| name == k)
                    .map(|(_, v)| *v)
                    .unwrap_or_else(|| panic!("missing dim {k}"))
            };
            assert_eq!(dim("IQ"), seismic::Dim::from(128), "gated={gated} {label}: IQ");
            assert_eq!(dim("IQB"), iq_bound, "gated={gated} {label}: IQB");
            assert_eq!(
                dim("IK"),
                seismic::Dim::from(if gated { 0 } else { 64 }),
                "gated={gated} {label}: IK"
            );
            assert_eq!(
                dim("IKB"),
                if gated { seismic::Dim::from(0) } else { ik_bound },
                "gated={gated} {label}: IKB"
            );
        }
    }
}

/// Regression for Issue #811 (single-owner `fuse_iq` authority):
/// When `IndexerInput::Hidden` + `pre_norm = None` has a non-`Rounded` / mixed
/// operand recipe (`fuses_indexer_query() == false`), `AttentionWeights::planned`
/// must NOT load `WeightKind::IndexerQuery` on unscored classes (which would
/// leave the weight port unbound). Both scored and unscored classes must certify
/// with zero `NativePortUnbound`.
#[test]
fn non_rounded_mixed_recipe_hidden_no_pre_norm_certifies_unscored_without_unbound_ports() {
    use super::block::checked_block_graph_launches;
    use crate::planning::fixtures::{fixture_definition, fixture_manifest};
    use crate::{
        ComponentSelection, ExecutionPath, MixerProgramSlot, PlannedMethod, ResourceCapacity,
        ResourceLimits, ResourcePlanner, resident_layout,
    };
    use magnitude_family_contracts::{
        HeadNorm, HeadWeights, HistoryReads, ImportTransform, Indexer, IndexerInput, IndexerKeys,
        IndexerQuery, LayerNorm, Operator, Pool, PoolNorm, PooledRows, RmsNorm, RowRounding,
        ScaledActivations, Selection, WeightDescriptor,
    };
    use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
    use magnitude_state::KvCodec;

    let mut definition = fixture_definition();
    definition.decoder.context_limit = 64;
    let hidden = definition.decoder.hidden;
    let Operator::Attention(attention) = &mut definition.decoder.blocks[0].sublayers[0].op else {
        panic!("fixture block 0 must be attention");
    };
    let norm = |name: &str| RmsNorm {
        weight: WeightDescriptor::stored(name, vec![64]),
        epsilon: 1e-6,
    };
    let mut indexer_q = WeightDescriptor::stored("indexer_q", vec![128, hidden]);
    indexer_q.transforms.push(ImportTransform::ScaleByTensor {
        tensor: "indexer_q.scale".into(),
        activations: ScaledActivations::Nvfp4,
    });
    attention.history[0].reads = HistoryReads::Selected(Selection::Own(Box::new(Indexer {
        heads: 2,
        width: 64,
        query: IndexerQuery {
            input: IndexerInput::Hidden,
            pre_norm: None,
            projection: indexer_q,
            norm: HeadNorm::Rms(norm("indexer_q_norm")),
            rounding: RowRounding::None,
        },
        keys: IndexerKeys::Pooled(PooledRows {
            rate: 4,
            projection: WeightDescriptor::stored("indexer_k", vec![64, hidden]),
            pool: Pool::Mean,
            norm: PoolNorm::Token {
                norm: LayerNorm {
                    weight: WeightDescriptor::stored("indexer_k_norm", vec![64]),
                    epsilon: 1e-6,
                },
                bias: WeightDescriptor::stored("indexer_k_bias", vec![64]),
            },
            rounding: RowRounding::None,
        }),
        head_weights: HeadWeights::Uniform,
        scale: 0.125,
        top: 1,
        candidates: magnitude_family_contracts::Candidates::All,
    })));
    let mut manifest = fixture_manifest(&definition);
    let mut offset = 0u64;
    for tensor in &mut manifest.target.tensors {
        if tensor.name == "indexer_q" {
            tensor.encoding = Encoding::Nvfp4;
            // NVFP4: 16 elements = 8 bytes codes + 1 byte scale = 9 bytes per 16 elements.
            tensor.nbytes = tensor.shape.iter().product::<u64>() / 16 * 9;
        }
        tensor.offset = offset;
        offset += tensor.nbytes;
    }
    manifest.target.tensors.push(TensorDescriptor {
        name: "indexer_q.scale".into(),
        shape: vec![1],
        encoding: Encoding::F32,
        offset,
        nbytes: 4,
    });
    offset += 4;
    manifest.target.files[0].size = offset;

    let limits = ResourceLimits {
        max_launch_rows: 16,
        max_prefill_rows: 16,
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

    for backend in [BackendName::Metal, BackendName::Cuda] {
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            resident_layout(ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            limits,
        )
        .unwrap_or_else(|e| panic!("{backend:?}: derive load plan failed: {e}"));
        let plan = load.program_plan(&definition, KvCodec::Dense).expect("program plan");
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
            ResourceCapacity {
                domain_bytes: 64 << 30,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .expect("state plan");
        let slot = plan.target().blocks()[0];
        let MixerProgramSlot::Attention(binding) = slot.mixer() else {
            panic!("expected Attention mixer slot");
        };
        assert!(
            !binding.fuses_indexer_query(),
            "{backend:?}: mixed Rounded Q/K/V + Nvfp4Rows indexer_q must not fuse IQ"
        );
        assert_eq!(binding.indexer_query_rows(), 0, "{backend:?}");

        certify_target_family::<seismic::NativeGraphLayout>(
            backend,
            &load,
            &definition.decoder,
            &state,
            plan.target(),
            limits,
            crate::PassLaunches::whole_chain(limits),
        )
        .unwrap_or_else(|e| panic!("{backend:?}: mixed-recipe certification failed: {e}"));

        let outline =
            FamilyOutline::of(backend, &load, &definition.decoder, &state, plan.target(), limits)
                .expect("FamilyOutline");
        let listings = block_listings(&state, backend, slot, 0, 16).expect("block_listings");
        let unscored = block_classes(BlockKeeps::History, 16, 16, 1, &listings, false)
            .into_iter()
            .find(|c| c.4 == 0)
            .expect("unscored class");
        let launches = checked_block_graph_launches(
            backend,
            slot,
            None,
            BlockGraphInputs::of_class(
                &load,
                &definition.decoder,
                &state,
                0,
                (unscored, Stage::Run(RunStage::Whole)),
                unscored.0,
                BlockCarries::default(),
                outline.served(0),
            ),
        )
        .expect("unscored draft");
        let dims = launches
            .iter()
            .find(|(name, _)| *name == "attention_project")
            .map(|(_, dims)| dims)
            .expect("attention_project launch");
        let dim = |k: &str| {
            dims.iter()
                .find(|(name, _)| name == k)
                .map(|(_, v)| *v)
                .unwrap_or_else(|| panic!("missing dim {k}"))
        };
        assert_eq!(dim("IQ"), seismic::Dim::from(0), "{backend:?}: IQ");
        assert_eq!(dim("IQB"), seismic::Dim::from(0), "{backend:?}: IQB");
    }
}

fn gated_delta_per_head_operator(block: u64, hidden: u64) -> magnitude_family_contracts::Operator {
    use crate::planning::fixtures::descriptor;
    use magnitude_family_contracts::{
        GateFunction, GateNormOrder, GateProjection, GatedDelta, Operator, RecurrentDecay,
        RecurrentGate, RecurrentHeadMapping, RmsNorm,
    };
    const STATE: u64 = 128;
    let (key_heads, value_heads) = (1, 4);
    let channels = (2 * key_heads + value_heads) * STATE;
    let name = |part: &str| format!("blk.{block}.{part}");
    Operator::GatedDelta(Box::new(GatedDelta {
        convolution_width: 4,
        key_heads,
        value_heads,
        width: STATE,
        value_width: None,
        householder_steps: 1,
        gate_norm_order: GateNormOrder::NormBeforeGate,
        head_mapping: RecurrentHeadMapping::Tiled,
        query_key_value: descriptor(&name("attn_qkv"), &[channels, hidden]),
        beta: descriptor(&name("ssm_beta"), &[value_heads, hidden]),
        convolution: descriptor(&name("ssm_conv1d"), &[channels, 4]),
        decay: RecurrentDecay::PerHead {
            alpha: descriptor(&name("ssm_alpha"), &[value_heads, hidden]),
            time_bias: descriptor(&name("ssm_dt"), &[value_heads]),
            decay: descriptor(&name("ssm_a"), &[value_heads]),
            decay_min: None,
        },
        key_norm_epsilon: 1e-6 * STATE as f64,
        norm: RmsNorm {
            weight: descriptor(&name("ssm_norm"), &[STATE]),
            epsilon: 1e-6,
        },
        output_gate: RecurrentGate {
            projection: GateProjection::Full(descriptor(
                &name("attn_gate"),
                &[value_heads * STATE, hidden],
            )),
            function: GateFunction::Sigmoid,
        },
        output: descriptor(&name("ssm_out"), &[hidden, value_heads * STATE]),
    }))
}

fn attach_fused_shared_experts(definition: &mut magnitude_family_contracts::ModelDefinition) {
    use crate::planning::fixtures::descriptor;
    use magnitude_family_contracts::{
        ActivationFunction, FeedForwardUp, Operator, SharedExpert, SharedExpertGate,
    };
    let hidden = definition.decoder.hidden;
    for (block, blk) in definition.decoder.blocks.iter_mut().enumerate() {
        let name = |part: &str| format!("blk.{block}.{part}");
        for sublayer in &mut blk.sublayers {
            if let Operator::RoutedFfn(routed) = &mut sublayer.op {
                let intermediate = routed.intermediate;
                routed.shared = Some(SharedExpert {
                    intermediate,
                    up: FeedForwardUp::Gated {
                        activation: ActivationFunction::Silu,
                        limit: None,
                        gate: descriptor(&name("ffn_gate_shexp"), &[intermediate, hidden]),
                        up: descriptor(&name("ffn_up_shexp"), &[intermediate, hidden]),
                    },
                    down: descriptor(&name("ffn_down_shexp"), &[hidden, intermediate]),
                    gate: SharedExpertGate::Sigmoid(descriptor(
                        &name("ffn_gate_inp_shexp"),
                        &[hidden],
                    )),
                    output_norm: None,
                    input_basis: None,
                });
            }
        }
    }
}

/// Regression: a non-Elastic CPU decoder with a fused `RoutedFfn` on block 0
/// feeding a `GatedDelta(PerHead)` mixer on block 1 carries the pre-formed
/// operand across the boundary. `gated_delta_project` must pass the bare
/// `input_norm` `WorkflowTensor` (`WorkflowTensorArgument::Result`) rather than
/// a `.reshape(..)` view so `resolve_operand_links` matches `whole_port()`.
#[test]
fn cpu_routed_to_gated_delta_per_head_certifies_operand_carry() {
    use crate::planning::fixtures::{
        RoutedShape, fixture_manifest, routed_fixture_definition,
    };
    use crate::{
        ComponentSelection, ExecutionPath, FeedForwardProgramSlot, PlannedMethod, ResourceCapacity,
        ResourceLimits, ResourcePlanner, resident_layout,
    };
    use magnitude_state::KvCodec;

    let mut definition = routed_fixture_definition(RoutedShape {
        layers: 2,
        experts: 8,
        selected: 2,
        hidden: 256,
        intermediate: 64,
    });
    definition.decoder.context_limit = 64;
    attach_fused_shared_experts(&mut definition);
    definition.decoder.blocks[1].sublayers[0].op =
        gated_delta_per_head_operator(1, definition.decoder.hidden);
    definition.validate().expect("valid 2-block routed + gated_delta fixture");

    let manifest = fixture_manifest(&definition);
    let limits = ResourceLimits {
        max_launch_rows: 16,
        max_prefill_rows: 16,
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
    let backend = BackendName::Cpu;
    let load = ModelLoadPlan::derive(
        &manifest,
        &definition,
        ComponentSelection { head: false, vision: false },
        resident_layout(ExecutionPath::Native, backend),
        PlannedMethod::Plain,
        limits,
    )
    .expect("derive CPU load plan");
    let plan = load
        .program_plan(&definition, KvCodec::Dense)
        .expect("program plan");
    assert!(
        matches!(
            plan.target().blocks()[0].feed_forward(),
            Some(FeedForwardProgramSlot::Routed(routed)) if !routed.input_basis
        ),
        "block 0 must bind fused Routed(input_basis=false)"
    );
    let state = ResourcePlanner::state_plan(
        &definition,
        &load,
        PlannedMethod::Plain,
        KvCodec::Dense,
        limits,
        ResourceCapacity {
            domain_bytes: 64 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
    .expect("state plan");

    let certificate = certify_target_family::<seismic::NativeGraphLayout>(
        backend,
        &load,
        &definition.decoder,
        &state,
        plan.target(),
        limits,
        crate::PassLaunches::whole_chain(limits),
    )
    .unwrap_or_else(|e| panic!("CPU Routed -> GatedDelta(PerHead) certification failed: {e}"));

    assert!(
        certificate.outline.carries[0].carry_out.is_some(),
        "block 0 RoutedFfn must carry operand out to block 1 GatedDelta"
    );
    assert!(
        certificate.outline.carries[1].carry_in.is_some(),
        "block 1 GatedDelta(PerHead) must carry operand in from block 0 RoutedFfn"
    );
}

/// Mixed-rotation regression: when block 0 has an unrotated `RoutedFfn`
/// (`routed.input_basis == false`) and block 1's mixer (`Attention` or
/// `Recurrent(PerHead)`) needs external RHT (`needs_external_rht_in()`),
/// `block_carries` must omit the boundary carry so block 1 never fails
/// execution planning with `UnreadOperandCarry`.
#[test]
fn cpu_routed_to_external_rht_mixer_omits_operand_carry() {
    use crate::planning::fixtures::{
        RoutedShape, fixture_manifest, routed_fixture_definition,
    };
    use crate::{
        ComponentSelection, ExecutionPath, FeedForwardProgramSlot, MixerProgramSlot, PlannedMethod,
        ResourceCapacity, ResourceLimits, ResourcePlanner, resident_layout,
    };
    use magnitude_artifacts::gguf::Encoding;
    use magnitude_family_contracts::InputBasis;
    use magnitude_state::KvCodec;

    let limits = ResourceLimits {
        max_launch_rows: 16,
        max_prefill_rows: 16,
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

    for (label, recurrent, trellis_names) in [
        (
            "Attention",
            false,
            &["blk.1.attn_qg", "blk.1.attn_k", "blk.1.attn_v"][..],
        ),
        (
            "Recurrent(PerHead)",
            true,
            &["blk.1.attn_qkv", "blk.1.attn_gate"][..],
        ),
    ] {
        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 2,
            experts: 8,
            selected: 2,
            hidden: 256,
            intermediate: 64,
        });
        definition.decoder.context_limit = 64;
        attach_fused_shared_experts(&mut definition);
        // Custom seed => static_rht_mode() == None => needs_external_rht_in() == true
        // for any mixer with trellis weights, while block 0's RoutedFfn keeps input_basis == None.
        definition.decoder.input_basis = Some(InputBasis::Rht256 { seed: 0x1234 });
        if recurrent {
            definition.decoder.blocks[1].sublayers[0].op =
                gated_delta_per_head_operator(1, definition.decoder.hidden);
        }
        definition.validate().expect("valid mixed-rotation fixture");

        let mut manifest = fixture_manifest(&definition);
        let mut offset = 0u64;
        for tensor in &mut manifest.target.tensors {
            if trellis_names.contains(&tensor.name.as_str()) {
                tensor.encoding = Encoding::Elastic4;
                let elems: u64 = tensor.shape.iter().product();
                tensor.nbytes = (elems / 256) * 134;
            }
            tensor.offset = offset;
            offset += tensor.nbytes;
        }
        manifest.target.files[0].size = offset;

        let backend = BackendName::Cpu;
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            resident_layout(ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            limits,
        )
        .unwrap_or_else(|e| panic!("{label}: derive CPU load plan failed: {e}"));
        let plan = load
            .program_plan(&definition, KvCodec::Dense)
            .unwrap_or_else(|e| panic!("{label}: program plan failed: {e}"));
        assert!(
            matches!(
                plan.target().blocks()[0].feed_forward(),
                Some(FeedForwardProgramSlot::Routed(routed)) if !routed.input_basis
            ),
            "{label}: block 0 must bind fused Routed(input_basis=false)"
        );
        match plan.target().blocks()[1].mixer() {
            MixerProgramSlot::Attention(b) => {
                assert!(b.needs_external_rht_in(), "{label}: expected needs_external_rht_in()");
            }
            MixerProgramSlot::Recurrent(b) => {
                assert!(b.needs_external_rht_in(), "{label}: expected needs_external_rht_in()");
            }
            other => panic!("{label}: unexpected mixer {other:?}"),
        }
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
            ResourceCapacity {
                domain_bytes: 64 << 30,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap_or_else(|e| panic!("{label}: state plan failed: {e}"));

        let certificate = certify_target_family::<seismic::NativeGraphLayout>(
            backend,
            &load,
            &definition.decoder,
            &state,
            plan.target(),
            limits,
            crate::PassLaunches::whole_chain(limits),
        )
        .unwrap_or_else(|e| panic!("{label}: certification failed: {e}"));

        assert!(
            certificate.outline.carries[0].carry_out.is_none(),
            "{label}: block 0 must not carry out to an external-RHT block 1"
        );
        assert!(
            certificate.outline.carries[1].carry_in.is_none(),
            "{label}: external-RHT block 1 must not carry in"
        );
    }
}

/// Regression tests for GitHub Issue #985: `GatheredTable` must register its
/// second-level scale port lazily so readers with no scale operand
/// (`stored_rows` for PLE/Engram `NGramTable`, `draft_rows` for `native_head`)
/// never declare an orphaned `[0] f32` absent-scale constant port when every
/// matrix projection in the graph carries a real scale and packing bound
/// (e.g. Metal single-bank `Elastic2`).
mod issue_985_table_scale_port_tests {
    use super::*;
    use crate::planning::{HostTier, Parking, fixtures};
    use crate::{
        ComponentSelection, DraftWidths, ExecutionPath, PlannedMethod, ResourceCapacity,
        ResourceLimits, ResourcePlanner, resident_layout,
    };
    use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
    use magnitude_family_contracts::{
        FeedForwardUp, HistoryRows, ImportTransform, InputBasis, Operator, OutputProjection,
        ProjectedRows, QueryProjection, RowProducer, ScaledActivations, SublayerIndex,
        ValueSource, WeightDescriptor, WeightKind, WeightRole, WeightScope,
    };
    use magnitude_state::KvCodec;
    use std::num::NonZeroUsize;

    fn attach_tensor_scale(descriptor: &mut WeightDescriptor) {
        descriptor.transforms.push(ImportTransform::ScaleByTensor {
            tensor: format!("{}.scale", descriptor.name),
            activations: ScaledActivations::Rounded,
        });
    }

    fn scale_elastic2_tensors(
        manifest: &mut magnitude_artifacts::PackageManifest,
        names: &[&str],
    ) {
        let mut offset = 0u64;
        for tensor in &mut manifest.target.tensors {
            if names.contains(&tensor.name.as_str()) {
                tensor.encoding = Encoding::Elastic2;
                let elements: u64 = tensor.shape.iter().product();
                assert_eq!(
                    elements % 256,
                    0,
                    "Elastic2 tensor {} elements ({elements}) must be a multiple of 256",
                    tensor.name
                );
                tensor.nbytes = (elements / 256) * u64::from(Encoding::Elastic2.block_bytes());
            }
            tensor.offset = offset;
            offset += tensor.nbytes;
        }
        for &name in names {
            manifest.target.tensors.push(TensorDescriptor {
                name: format!("{name}.scale"),
                shape: vec![1],
                encoding: Encoding::F32,
                offset,
                nbytes: 4,
            });
            offset += 4;
        }
        manifest.target.files[0].size = offset;
    }

    fn multi_chain_limits() -> ResourceLimits {
        ResourceLimits {
            chain_capacity: NonZeroUsize::new(2).unwrap(),
            ..fixtures::LIMITS
        }
    }

    fn assert_block0_stages(
        certified: &super::super::certify::TargetFamilyCertificate<NativeGraphLayout>,
        label: &str,
    ) {
        let stages = &certified.blocks[0];
        assert!(
            stages
                .keys()
                .any(|&(_, _, _, stage, _)| stage == Stage::Run(RunStage::Combine)),
            "{label}: block 0 must certify RunStage::Combine"
        );
        assert!(
            stages
                .keys()
                .any(|&(_, _, _, stage, _)| stage == Stage::Run(RunStage::Whole)),
            "{label}: block 0 must certify RunStage::Whole"
        );
    }

    /// Primary #985 regression: synthetic `qwen4exp` (`ple.layers = [1]` on
    /// block 0, unscaled `IQ4_NL` `NGramTable`, `Rht256`, scaled single-bank
    /// `Elastic2` shared experts + `ple_key`/`ple_value`) certifying Block 0
    /// `RunStage::Combine` and `RunStage::Whole` across all 4 backends for
    /// both resident multi-chain (`split = true`) and streamed expert bank.
    #[test]
    fn qwen4exp_scaled_elastic2_ngram_certifies_combine_and_whole_all_backends() {
        let mut definition = fixtures::qwen4exp_fixture_definition_of(1, 32);
        let hidden = definition.decoder.hidden;
        let wide = 4 * hidden;
        definition.decoder.input_basis = Some(InputBasis::Rht256 {
            seed: magnitude_kernels::constants::RHT_FIXED_SEED,
        });

        let mut elastic2_names = Vec::new();
        for sublayer in &mut definition.decoder.blocks[0].sublayers {
            match &mut sublayer.op {
                Operator::RoutedFfn(routed) => {
                    let shared = routed.shared.as_mut().expect("block 0 shared expert");
                    shared.intermediate = 256;
                    shared.input_basis = Some(InputBasis::Rht256 {
                        seed: magnitude_kernels::constants::RHT_FIXED_SEED,
                    });
                    if let FeedForwardUp::Gated { gate, up, .. } = &mut shared.up {
                        gate.shape = vec![256, hidden];
                        up.shape = vec![256, hidden];
                        attach_tensor_scale(gate);
                        attach_tensor_scale(up);
                        elastic2_names.push(gate.name.clone());
                        elastic2_names.push(up.name.clone());
                    }
                    shared.down.shape = vec![hidden, 256];
                    attach_tensor_scale(&mut shared.down);
                    elastic2_names.push(shared.down.name.clone());
                }
                Operator::NGramInput(ngram) => {
                    // 4 heads * 64 width = 256 K-width (valid for Elastic2 + Rht256).
                    ngram.width = 64;
                    ngram.table.shape = vec![64, 64];
                    ngram.key.shape = vec![wide, 256];
                    ngram.value.shape = vec![hidden, 256];
                    attach_tensor_scale(&mut ngram.key);
                    attach_tensor_scale(&mut ngram.value);
                    elastic2_names.push(ngram.key.name.clone());
                    elastic2_names.push(ngram.value.name.clone());
                }
                _ => {}
            }
        }
        definition
            .validate()
            .expect("valid qwen4exp scaled Elastic2 PLE fixture");

        let mut manifest = fixtures::streamed_experts_manifest(&definition);
        let elastic2_refs: Vec<&str> = elastic2_names.iter().map(String::as_str).collect();
        scale_elastic2_tensors(&mut manifest, &elastic2_refs);

        let limits = multi_chain_limits();
        let codec = KvCodec::Dense;
        let selection = ComponentSelection { head: false, vision: false };
        let capacity = ResourceCapacity {
            domain_bytes: 1 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };

        for backend in [
            BackendName::Metal,
            BackendName::Cuda,
            BackendName::Vulkan,
            BackendName::Cpu,
        ] {
            let layout = resident_layout(ExecutionPath::Native, backend);
            let resident = ModelLoadPlan::derive(
                &manifest,
                &definition,
                selection,
                layout,
                PlannedMethod::Plain,
                limits,
            )
            .unwrap_or_else(|e| panic!("{backend:?}: derive resident load failed: {e}"));

            // Verify Metal exercises the exact zero-absent-constant condition:
            // scaled single-bank Elastic2 projections carry both `scale` and `bound`,
            // while `NGramTable` (IQ4_NL) is unscaled.
            if backend == BackendName::Metal {
                let ngram_scope = WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 2 });
                let ffn_scope = WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 1 });
                let table_view = resident
                    .weight(WeightRole { scope: ngram_scope, kind: WeightKind::NGramTable })
                    .expect("NGramTable weight plan");
                assert!(table_view.scale.is_none(), "Metal IQ4_NL NGramTable must be unscaled");
                for (scope, kind) in [
                    (ngram_scope, WeightKind::NGramKey),
                    (ngram_scope, WeightKind::NGramValue),
                    (ffn_scope, WeightKind::SharedGate),
                    (ffn_scope, WeightKind::SharedUp),
                    (ffn_scope, WeightKind::SharedDown),
                ] {
                    let view = resident
                        .weight(WeightRole { scope, kind })
                        .unwrap_or_else(|e| panic!("Metal {kind:?} missing: {e}"));
                    assert!(view.scale.is_some(), "Metal {kind:?} must carry second-level scale");
                    assert!(view.bound.is_some(), "Metal {kind:?} must carry packing bound");
                }
            }

            // 1. Resident multi-chain (`split = true`): Combine + Whole.
            let state = ResourcePlanner::state_plan(
                &definition,
                &resident,
                PlannedMethod::Plain,
                codec,
                limits,
                capacity,
            )
            .unwrap_or_else(|e| panic!("{backend:?} resident: state plan failed: {e}"));
            let plan = resident
                .program_plan(&definition, codec)
                .unwrap_or_else(|e| panic!("{backend:?} resident: program plan failed: {e}"));
            let certified = certify_target_family::<NativeGraphLayout>(
                backend,
                &resident,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| {
                panic!("{backend:?} resident multi-chain: certification failed: {e}")
            });
            assert_block0_stages(&certified, &format!("{backend:?} resident multi-chain"));

            // 2. Streamed expert bank (`split = true`): Combine + Whole
            // (CPU has no expert-streaming entries and serves experts resident).
            if backend == BackendName::Cpu {
                continue;
            }
            let host = match backend {
                BackendName::Metal => HostTier::Unified(Parking::InKernels),
                BackendName::Cuda | BackendName::Vulkan => HostTier::Linked,
                BackendName::Cpu => unreachable!(),
            };
            let substrate = crate::planning::bank_substrate(
                backend,
                seismic::NativeAllocations::EXACT,
                Some(host),
                backend.fills_beside_compute(),
                false,
                &definition,
            )
            .unwrap_or_else(|e| panic!("{backend:?} streamed: bank_substrate failed: {e}"));
            let streamed = resident
                .with_expert_bank_at_floor(&definition, substrate)
                .unwrap_or_else(|e| panic!("{backend:?} streamed: expert bank failed: {e}"));
            let streamed_state = ResourcePlanner::state_plan(
                &definition,
                &streamed,
                PlannedMethod::Plain,
                codec,
                limits,
                capacity,
            )
            .unwrap_or_else(|e| panic!("{backend:?} streamed: state plan failed: {e}"));
            let streamed_plan = streamed
                .program_plan(&definition, codec)
                .unwrap_or_else(|e| panic!("{backend:?} streamed: program plan failed: {e}"));
            let streamed_certified = certify_target_family::<NativeGraphLayout>(
                backend,
                &streamed,
                &definition.decoder,
                &streamed_state,
                streamed_plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| panic!("{backend:?} streamed bank: certification failed: {e}"));
            assert_block0_stages(&streamed_certified, &format!("{backend:?} streamed bank"));
        }
    }

    /// Sibling #985 regression: DeepSeek V4.1-shaped Engram decoder on Metal
    /// with unscaled `IQ4_NL` `NGramTable` and scaled single-bank `Elastic2`
    /// `engram_k`/`engram_v` certifies split `RunStage::Combine` and `Whole`
    /// with zero unbound ports.
    #[test]
    fn deepseek41_engram_metal_split_combine_certifies_without_unbound_ports() {
        let mut definition = fixtures::engram_fixture_definition();
        let hidden = definition.decoder.hidden;
        let wide = 4 * hidden;
        definition.decoder.input_basis = Some(InputBasis::Rht256 {
            seed: magnitude_kernels::constants::RHT_FIXED_SEED,
        });

        let ngram_sublayer = definition.decoder.blocks[0]
            .sublayers
            .iter_mut()
            .find(|sublayer| matches!(sublayer.op, Operator::NGramInput(_)))
            .expect("block 0 Engram sublayer");
        let Operator::NGramInput(ngram) = &mut ngram_sublayer.op else {
            unreachable!();
        };
        // 4 orders * 2 heads/order = 8 heads, width 32 => 256 K-width (Elastic2 + Rht256).
        ngram.hash.context = 4;
        ngram.hash.heads_per_order = 2;
        ngram.hash.multipliers = vec![(1 << 40) + 3, 1_000_003, (1 << 41) + 17, 999_983, 1_000_033];
        ngram.hash.sizes = vec![16; 8];
        ngram.hash.offsets = (0..8).map(|head| head * 16).collect();
        ngram.width = 32;
        ngram.table.shape = vec![128, 32];
        ngram.key.shape = vec![wide, 256];
        ngram.value.shape = vec![hidden, 256];
        attach_tensor_scale(&mut ngram.key);
        attach_tensor_scale(&mut ngram.value);
        let key_name = ngram.key.name.clone();
        let value_name = ngram.value.name.clone();
        definition
            .validate()
            .expect("valid deepseek41 scaled Elastic2 Engram fixture");

        let mut manifest = fixtures::stored_table_manifest(&definition);
        scale_elastic2_tensors(&mut manifest, &[&key_name, &value_name]);

        let backend = BackendName::Metal;
        let limits = multi_chain_limits();
        let codec = KvCodec::Dense;
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            resident_layout(ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            limits,
        )
        .expect("derive Metal deepseek41 Engram load");

        let ngram_scope = WeightScope::TargetSublayer(SublayerIndex { block: 0, sublayer: 2 });
        assert!(
            load.weight(WeightRole { scope: ngram_scope, kind: WeightKind::NGramTable })
                .expect("NGramTable")
                .scale
                .is_none()
        );
        for kind in [WeightKind::NGramKey, WeightKind::NGramValue] {
            let view = load
                .weight(WeightRole { scope: ngram_scope, kind })
                .expect("Engram projection");
            assert!(view.scale.is_some(), "Metal {kind:?} must carry second-level scale");
            assert!(view.bound.is_some(), "Metal {kind:?} must carry packing bound");
        }

        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            codec,
            limits,
            ResourceCapacity {
                domain_bytes: 1 << 30,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .expect("state plan");
        let plan = load.program_plan(&definition, codec).expect("program plan");
        let certified = certify_target_family::<NativeGraphLayout>(
            backend,
            &load,
            &definition.decoder,
            &state,
            plan.target(),
            limits,
            crate::PassLaunches::whole_chain(limits),
        )
        .unwrap_or_else(|e| panic!("Metal deepseek41 Engram split Combine failed: {e}"));
        assert_block0_stages(&certified, "Metal deepseek41 Engram split");
    }

    /// Sibling #985 regression: `native_head.rs` (`draft_rows`) on Metal with
    /// an unscaled `token_embd` and scaled single-bank `Elastic2` head
    /// projections (attention Q/K/V/O, FFN gate/up/down, and shared readout
    /// `output`) must certify every head graph class with zero
    /// `NativePortUnbound`.
    #[test]
    fn native_head_metal_unscaled_embedding_with_scaled_elastic2_projections_certifies_without_unbound_ports() {
        let mut definition = fixtures::with_mtp_head(fixtures::fixture_definition_of(256));
        definition.decoder.input_basis = Some(InputBasis::Rht256 {
            seed: magnitude_kernels::constants::RHT_FIXED_SEED,
        });

        // Widen attention to 4 heads * 64 = 256 and dense FFN intermediate to 256
        // on both target and head blocks so every matrix K-dimension is a multiple of 256.
        let widen_block = |block: &mut magnitude_family_contracts::Block, scale: bool, names: &mut Vec<String>| {
            for sublayer in &mut block.sublayers {
                match &mut sublayer.op {
                    Operator::Attention(attention) => {
                        attention.heads = 4;
                        if let QueryProjection::Full(q) = &mut attention.query {
                            q.shape = vec![2 * 4 * attention.width, 256];
                            if scale {
                                attach_tensor_scale(q);
                                names.push(q.name.clone());
                            }
                        }
                        if let HistoryRows::Own(RowProducer::Projected(ProjectedRows {
                            key,
                            value: ValueSource::Projected(value),
                            ..
                        })) = &mut attention.history[0].rows
                        {
                            if scale {
                                attach_tensor_scale(key);
                                attach_tensor_scale(value);
                                names.push(key.name.clone());
                                names.push(value.name.clone());
                            }
                        }
                        if let OutputProjection::Full(o) = &mut attention.output {
                            o.shape = vec![256, 4 * attention.width];
                            if scale {
                                attach_tensor_scale(o);
                                names.push(o.name.clone());
                            }
                        }
                    }
                    Operator::DenseFfn(dense) => {
                        dense.intermediate = 256;
                        if let FeedForwardUp::Gated { gate, up, .. } = &mut dense.up {
                            gate.shape = vec![256, 256];
                            up.shape = vec![256, 256];
                            if scale {
                                attach_tensor_scale(gate);
                                attach_tensor_scale(up);
                                names.push(gate.name.clone());
                                names.push(up.name.clone());
                            }
                        }
                        dense.down.shape = vec![256, 256];
                        if scale {
                            attach_tensor_scale(&mut dense.down);
                            names.push(dense.down.name.clone());
                        }
                    }
                    _ => {}
                }
            }
        };

        let mut elastic2_names = Vec::new();
        widen_block(&mut definition.decoder.blocks[0], false, &mut elastic2_names);
        {
            let head_block = &mut definition.head.as_mut().unwrap().blocks[0].blocks[0];
            widen_block(head_block, true, &mut elastic2_names);
        }
        // Also scale the shared target vocabulary projection (`output`) so drafting
        // readout graphs declare no absent-scale constant either.
        attach_tensor_scale(&mut definition.decoder.exit.output);
        elastic2_names.push(definition.decoder.exit.output.name.clone());
        definition
            .validate()
            .expect("valid native_head scaled Elastic2 fixture");

        let mut manifest = fixtures::fixture_manifest(&definition);
        let elastic2_refs: Vec<&str> = elastic2_names.iter().map(String::as_str).collect();
        scale_elastic2_tensors(&mut manifest, &elastic2_refs);

        let backend = BackendName::Metal;
        let method = PlannedMethod::Mtp {
            greedy_proposals: 2,
            sampled_proposals: 2,
            widths: DraftWidths::Adaptive,
        };
        let limits = ResourceLimits {
            max_launch_rows: 16,
            max_prefill_rows: 16,
            max_launch_slots: 4,
            max_selected_rows: 4,
            max_drafting_slots: 4,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: true,
            chain_capacity: NonZeroUsize::MIN,
            conversations: NonZeroUsize::MIN,
        };
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: true, vision: false },
            resident_layout(ExecutionPath::Native, backend),
            method,
            limits,
        )
        .expect("derive Metal MTP head load");

        // Verify the exact zero-absent-constant condition: unscaled token table,
        // scaled+bounded head projections and readout.
        assert!(
            load.weight(TARGET_TABLE).expect("token_embd").scale.is_none(),
            "token_embd must be unscaled"
        );
        let head_attn = WeightScope::HeadSublayer(SublayerIndex { block: 0, sublayer: 0 });
        let head_ffn = WeightScope::HeadSublayer(SublayerIndex { block: 0, sublayer: 1 });
        for (scope, kind) in [
            (head_attn, WeightKind::QueryGate),
            (head_attn, WeightKind::Key),
            (head_attn, WeightKind::Value),
            (head_attn, WeightKind::AttentionOutput),
            (head_ffn, WeightKind::DenseGate),
            (head_ffn, WeightKind::DenseUp),
            (head_ffn, WeightKind::DenseDown),
            (WeightScope::Target, WeightKind::Output),
        ] {
            let view = load
                .weight(WeightRole { scope, kind })
                .unwrap_or_else(|e| panic!("Metal head {kind:?} missing: {e}"));
            assert!(view.scale.is_some(), "Metal head {kind:?} must carry second-level scale");
            assert!(view.bound.is_some(), "Metal head {kind:?} must carry packing bound");
        }

        let codec = KvCodec::Dense;
        let plan = load.program_plan(&definition, codec).expect("program plan");
        let binding = plan.head().expect("head program plan").blocks()[0];
        let head = definition.head.as_ref().expect("head definition");
        let head_block = crate::operators::CausalHeadBlock::of(head, &head.blocks[0])
            .expect("causal head block");
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            method,
            codec,
            limits,
            ResourceCapacity {
                domain_bytes: 512 * 1024 * 1024,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .expect("state plan");
        let geometry = state
            .head_state()
            .expect("head state")
            .head_geometry()
            .expect("head geometry");
        let classes = crate::programs::native_head::head_graph_classes(
            limits,
            geometry,
            method.draft_rows(),
            load.chains_front(),
            false,
        )
        .expect("head graph classes");
        assert!(!classes.is_empty(), "must certify at least one head class");

        let (_, layouts) = crate::programs::native_head::certify_head_family::<NativeGraphLayout>(
            backend,
            &load,
            &definition.decoder,
            head_block,
            binding,
            &classes,
        )
        .unwrap_or_else(|e| {
            panic!("Metal native_head with unscaled token_embd + scaled Elastic2 failed: {e}")
        });
        assert_eq!(layouts.len(), classes.len());
    }
}
