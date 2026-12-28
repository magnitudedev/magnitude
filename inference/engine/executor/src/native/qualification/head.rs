use super::super::*;
use super::*;
use crate::ReadoutHead;

impl<'a> QualificationView<'a> {
    pub(super) fn qualify_head(&self, charges: &seismic::Charges) -> Result<(), CatalogFailure> {
        let (Some(head_plan), Some(AttestedDrafter::Head(head))) =
            (self.plan.head(), self.programs.drafter.as_ref())
        else {
            return Ok(());
        };
        let (hidden, vocabulary) = (self.geometry.hidden, self.geometry.active_vocabulary());
        for (index, (&binding, block)) in head_plan.blocks().iter().zip(&head.blocks).enumerate() {
            let label = format!("{binding:?}");
            // The head block's feed-forward sublayer.
            let scope = magnitude_family_contracts::WeightScope::HeadSublayer(
                magnitude_family_contracts::SublayerIndex {
                    block: u32::try_from(index)
                        .map_err(|error| qualification("head", "fixture", error))?,
                    sublayer: 1,
                },
            );
            // One (token, status) selection row.
            let tokens = semantic_zeros(charges, Element::i32(), &[1, 2], "head", &label)?;
            let direct = semantic_zeros(charges, Element::i32(), &[0, 1], "head", &label)?;
            let table = semantic_pattern(
                charges,
                binding.embedding_table,
                &[1, hidden],
                "head",
                &label,
            )?;
            let streams = binding.streams.map_or(1, |s| s.geometry.streams);
            let form = SublayerRows {
                form: crate::operators::InputForm::read(binding.streams.is_some()),
                streams,
                width: binding.streams.map_or(0, |s| s.geometry.streams),
            };
            let pattern = (0..hidden * streams)
                .map(|column| [1.0_f32, -2.0, 3.0, -4.0][column as usize % 4])
                .collect::<Vec<_>>();
            let conditioning = semantic_dense_values(
                charges,
                binding.conditioning,
                &[1, hidden * streams],
                &pattern,
                "head",
                &label,
            )?;
            let embedding_norm =
                semantic_ones(charges, binding.embedding_norm, &[hidden], "head", &label)?;
            let hidden_norm =
                semantic_ones(charges, binding.hidden_norm, &[hidden * streams], "head", &label)?;
            let combine = semantic_pattern(
                charges,
                binding.combine,
                &[hidden, 2 * hidden],
                "head",
                &label,
            )?;
            let features = block
                .input
                .first()
                .call(charges, draft_rows::Args {
                    tokens: &tokens,
                    directory: &direct,
                    table: &table,
                    conditioning: &conditioning,
                    embedding_norm: &embedding_norm,
                    hidden_norm: &hidden_norm,
                    combine: &combine,
                    epsilon: 1.0e-5,
                })
                .map_err(|error| qualification_dynamic("draft_rows", &label, error))?
                .value;
            qualify_attention(
                charges,
                &block.attention,
                binding.attention,
                form,
                &label,
            )?;
            // The attention block keeps its residual (zero weights), so the
            // feed-forward stage continues from the head input.
            let attended = features;
            let out_rows = semantic_zeros(charges, Element::i32(), &[1], "head", &label)?;
            let advanced = match (binding.feed_forward, &block.feed_forward) {
                (FeedForwardProgramSlot::Dense(binding), AttestedFeedForward::Dense(kernels)) => {
                    let intermediate = self.weight_shape(
                        scope,
                        magnitude_family_contracts::WeightKind::DenseUp,
                        "dense_up",
                    )?[0];
                    let input = form.input(charges, 1, hidden, "head", &label)?;
                    let norm = form.norm(charges, binding.norm, hidden, "head", &label)?;
                    let inject = form.inject(charges, 1, "dense_output", &label)?;
                    let up = semantic_zeros(
                        charges,
                        binding.up,
                        &[intermediate, hidden],
                        "head",
                        &label,
                    )?;
                    let down = semantic_zeros(
                        charges,
                        binding.down,
                        &[hidden, intermediate],
                        "head",
                        &label,
                    )?;
                    let product = match (&kernels.expand, binding.gate) {
                        (DenseExpansionKernel::Gated(expand), Some(gate_elem)) => {
                            let gate = semantic_zeros(
                                charges,
                                gate_elem,
                                &[intermediate, hidden],
                                "head",
                                &label,
                            )?;
                            let expand = expand.first();
                            expand
                                .call(charges, dense_expand::Args {
                                    residual: &input,
                                    norm: &norm,
                                    gate_weight: &gate,
                                    up_weight: &up,
                                    out_rows: &out_rows,
                                    eps: 1.0e-5,
                                    activation: binding.function,
                                    gate_scale: &unit_scale(
                                        charges,
                                        expand,
                                        "GS",
                                        "dense_expand",
                                        &label,
                                    )?,
                                    up_scale: &unit_scale(
                                        charges,
                                        expand,
                                        "US",
                                        "dense_expand",
                                        &label,
                                    )?,
                                    gate_bound: &any_row_bound(
                                        charges,
                                        expand,
                                        "GB",
                                        "dense_expand",
                                        &label,
                                    )?,
                                    up_bound: &any_row_bound(
                                        charges,
                                        expand,
                                        "UB",
                                        "dense_expand",
                                        &label,
                                    )?,
                                    glu_limit: &glu_limit(
                                        charges,
                                        binding.limit,
                                        "dense_expand",
                                        &label,
                                    )?,
                                    rht: &rht_mode_tag(charges, expand, "RHT", "dense_expand", &label)?,
                                })
                                .map_err(|error| qualification_dynamic("dense_expand", &label, error))?
                                .value
                        }
                        (DenseExpansionKernel::Plain(expand), None) => expand
                            .first()
                            .call(charges, dense_up::Args {
                                residual: &input,
                                norm: &norm,
                                up_weight: &up,
                                out_rows: &out_rows,
                                eps: 1.0e-5,
                                activation: binding.function,
                                up_scale: &unit_scale(
                                    charges,
                                    expand.first(),
                                    "US",
                                    "dense_up",
                                    &label,
                                )?,
                            })
                            .map_err(|error| qualification_dynamic("dense_up", &label, error))?
                            .value,
                        _ => {
                            return Err(qualification_dynamic(
                                "dense_expand",
                                &label,
                                "draft head dense expansion entries disagree with the binding",
                            ));
                        }
                    };
                    let SublayerOutput::Residual(output) = &kernels.output else {
                        return Err(qualification_dynamic(
                            "dense_output",
                            &label,
                            "draft head feed-forward has a post-norm tail",
                        ));
                    };
                    let output = output.first();
                    output
                        .call(charges, dense_output::Args {
                            residual: &attended,
                            inject: &inject,
                            product: &product,
                            down_weight: &down,
                            out_rows: &out_rows,
                            down_scale: &unit_scale(charges, output, "DS", "dense_output", &label)?,
                            down_bound: &any_row_bound(
                                charges,
                                output,
                                "DB",
                                "dense_output",
                                &label,
                            )?,
                        })
                        .map_err(|error| qualification_dynamic("dense_output", &label, error))?
                        .value
                }
                (FeedForwardProgramSlot::Routed(binding), AttestedFeedForward::Routed(kernels)) => {
                    let reads = super::target::ExpertReads::routed(charges, binding)?;
                    super::target::qualify_routed(charges, binding, kernels, form, &reads)?;
                    attended
                }
                (
                    FeedForwardProgramSlot::GeneralRouted(binding),
                    AttestedFeedForward::GeneralRouted(kernels),
                ) => {
                    let reads = super::target::ExpertReads::general(charges, binding)?;
                    super::target::qualify_general_routed(charges, binding, kernels, &reads)?;
                    attended
                }
                _ => {
                    return Err(qualification_dynamic(
                        "head",
                        &label,
                        "feed-forward binding and attestation disagree",
                    ));
                }
            };
            require_finite_nonzero_f32(&advanced, "head_feed_forward", &label)?;
            let readout_input = form.input(charges, 1, hidden, "head", &label)?;
            qualify_head_readout(
                charges,
                binding.output_norm,
                binding.activation,
                binding.projection,
                binding.projection_input_basis,
                binding.shortlist,
                &block.features,
                block.projection_rht.as_ref(),
                &block.logits,
                block.shortlist.as_ref(),
                form.form,
                &readout_input,
                &out_rows,
                (vocabulary, hidden),
                &label,
            )?;
        }
        Ok(())
    }
}

/// Qualifies a draft head block's feature readout and vocabulary projection
/// (with or without coarse shortlist) over `form`'s input layout
/// (`[1, form.parts * hidden]`).
#[allow(clippy::too_many_arguments)]
fn qualify_head_readout(
    charges: &seismic::Charges,
    output_norm_element: Element,
    activation_element: Element,
    projection_binding: ReadoutHead,
    projection_input_basis: Option<magnitude_family_contracts::InputBasis>,
    shortlist_binding: Option<crate::DraftShortlist>,
    features_kernel: &NativeKernel<readout_features_rows::Entry>,
    projection_rht: Option<&NativeKernel<magnitude_kernels::block_fwht_256::Entry>>,
    logits_kernels: &ProjectionKernels,
    shortlist_kernels: Option<&ShortlistReadoutKernels>,
    form: crate::operators::InputForm,
    advanced: &Tensor,
    out_rows: &Tensor,
    (vocabulary, hidden): (u64, u64),
    label: &str,
) -> Result<(), CatalogFailure> {
    let output_norm = semantic_ones(
        charges,
        output_norm_element,
        &[form.norm_extent(hidden)],
        "head",
        label,
    )?;
    let parts = readout_parts(
        advanced,
        form,
        hidden,
        "readout_features_rows",
        label,
    )?;
    let projected_features = features_kernel
        .call(charges, readout_features_rows::Args {
            hidden: &parts,
            norm: &output_norm,
            out_rows,
            epsilon: 1.0e-5,
        })
        .map_err(|error| qualification_dynamic("readout_features_rows", label, error))?
        .value;
    let fused_rht = projection_input_basis
        .and_then(|basis| basis.static_rht_mode())
        .unwrap_or(0);
    let rotated_features = match (
        projection_input_basis.filter(|_| fused_rht == 0),
        projection_rht,
    ) {
        (Some(basis), Some(rht_kernel)) => {
            let (seed, layer, role) = basis.dense_fwht_args();
            let mut rotated = semantic_zeros(
                charges,
                activation_element,
                &[out_rows.extents()[0], hidden],
                "block_fwht_256",
                label,
            )?;
            rht_kernel
                .call(charges, magnitude_kernels::block_fwht_256::Args {
                    input: &projected_features,
                    seed,
                    layer,
                    role,
                    block_offset: 0,
                    result: &mut rotated,
                })
                .map_err(|error| qualification_dynamic("block_fwht_256", label, error))?;
            Some(rotated)
        }
        (None, None) => None,
        _ => {
            return Err(qualification_dynamic(
                "head",
                label,
                "prepared head projection RHT kernel disagrees with the binding's input basis",
            ));
        }
    };
    let exact_features = rotated_features.as_ref().unwrap_or(&projected_features);
    let logits = match logits_kernels {
        ProjectionKernels::Qualified {
            packed,
            progressive,
            ..
        } => {
            super::target::qualify_progressive(
                charges,
                progressive,
                form,
                advanced,
                &output_norm,
                out_rows,
                (vocabulary, hidden),
                "head",
                label,
            )?;
            packed.as_ref()
        }
        logits => logits,
    };
    match (logits, projection_binding, shortlist_kernels, shortlist_binding) {
        (
            ProjectionKernels::PreparedPacked(kernel),
            ReadoutHead::Packed {
                weight: element,
                weight_scale,
            }
            | ReadoutHead::Qualified {
                weight: element,
                weight_scale,
            },
            Some(shortlist),
            Some(shortlist_plan),
        ) => {
            let k = crate::shortlist::SHORTLIST_K;
            let coarse_weight = semantic_pattern(
                charges,
                shortlist_plan.coarse_element(),
                &[vocabulary, hidden],
                "head",
                label,
            )?;
            let empty_rows = semantic_zeros(
                charges,
                Element::i32(),
                &[out_rows.extents()[0], 0, vocabulary],
                "head",
                label,
            )?;
            let coarse_scale_extent = if shortlist_plan.is_in_place() { weight_scale } else { 0 };
            let coarse_scale =
                semantic_ones(charges, Element::f32(), &[coarse_scale_extent], "head", label)?;
            let rht_tag = semantic_zeros(charges, Element::i32(), &[0, fused_rht], "head", label)?;
            let coarse_tag = semantic_zeros(
                charges,
                Element::i32(),
                &[0, shortlist_plan.coarse_mode()],
                "head",
                label,
            )?;
            let coarse_logits = shortlist
                .coarse
                .first()
                .call(charges, readout_project_rows::Args {
                    features: exact_features,
                    weight: &coarse_weight,
                    token_rows: &empty_rows,
                    weight_scale: &coarse_scale,
                    softcap: 0.0,
                    rht: &rht_tag,
                    coarse: &coarse_tag,
                })
                .map_err(|error| {
                    qualification_dynamic("readout_project_rows(shortlist coarse)", label, error)
                })?
                .value;
            require_finite_nonzero_f32(
                &coarse_logits,
                "readout_project_rows(shortlist coarse)",
                label,
            )?;
            let mut candidates = semantic_zeros(
                charges,
                Element::i32(),
                &[out_rows.extents()[0] * k, 2],
                "head",
                label,
            )?;
            let mut unary = semantic_zeros(
                charges,
                Element::f32(),
                &[out_rows.extents()[0], k],
                "head",
                label,
            )?;
            shortlist
                .selection
                .call(charges, magnitude_kernels::draft_top_k::Args {
                    logits: &coarse_logits,
                    candidates: &mut candidates,
                    unary: &mut unary,
                })
                .map_err(|error| qualification_dynamic("draft_top_k", label, error))?;
            let candidates_3d = candidates
                .reshape(&[out_rows.extents()[0], k, 2])
                .map_err(|error| qualification_dynamic("shortlist_token_rows", label, error))?;
            let token_rows = shortlist
                .rows
                .call(charges, magnitude_kernels::shortlist_token_rows::Args {
                    selected: &candidates_3d,
                })
                .map_err(|error| qualification_dynamic("shortlist_token_rows", label, error))?
                .value;
            let token_rows_3d = token_rows
                .reshape(&[out_rows.extents()[0], 1, k])
                .map_err(|error| qualification_dynamic("readout_project_rows", label, error))?;
            let projection =
                semantic_pattern(charges, element, &[vocabulary, hidden], "head", label)?;
            let scale = semantic_ones(
                charges,
                Element::f32(),
                &[weight_scale],
                "head",
                label,
            )?;
            let rht_tag = semantic_zeros(charges, Element::i32(), &[0, fused_rht], "head", label)?;
            let no_coarse = semantic_zeros(charges, Element::i32(), &[0, 0], "head", label)?;
            let compact = kernel
                .first()
                .call(charges, readout_project_rows::Args {
                    features: exact_features,
                    weight: &projection,
                    token_rows: &token_rows_3d,
                    weight_scale: &scale,
                    softcap: 0.0,
                    rht: &rht_tag,
                    coarse: &no_coarse,
                })
                .map_err(|error| {
                    qualification_dynamic("readout_project_rows(shortlist refine)", label, error)
                })?
                .value;
            require_finite_nonzero_f32(&compact, "readout_project_rows(shortlist refine)", label)?;
            let mut placed = semantic_zeros(
                charges,
                Element::f32(),
                &[out_rows.extents()[0], vocabulary],
                "head",
                label,
            )?;
            shortlist
                .placement
                .call(charges, magnitude_kernels::place_logits_rows::Args {
                    scores: &compact,
                    token_rows: &token_rows,
                    logits: &mut placed,
                })
                .map_err(|error| qualification_dynamic("place_logits_rows", label, error))?;
            Ok(())
        }
        (
            ProjectionKernels::PreparedPacked(kernel),
            ReadoutHead::Packed {
                weight: element,
                weight_scale,
            }
            | ReadoutHead::Qualified {
                weight: element,
                weight_scale,
            },
            None,
            None,
        ) => {
            let projection =
                semantic_pattern(charges, element, &[vocabulary, hidden], "head", label)?;
            let token_rows = semantic_zeros(
                charges,
                Element::i32(),
                &[out_rows.extents()[0], 0, vocabulary],
                "head",
                label,
            )?;
            let scale = semantic_ones(
                charges,
                Element::f32(),
                &[weight_scale],
                "head",
                label,
            )?;
            let rht_tag = semantic_zeros(charges, Element::i32(), &[0, fused_rht], "head", label)?;
            let no_coarse = semantic_zeros(charges, Element::i32(), &[0, 0], "head", label)?;
            let logits = kernel
                .first()
                .call(charges, readout_project_rows::Args {
                    features: exact_features,
                    weight: &projection,
                    token_rows: &token_rows,
                    weight_scale: &scale,
                    softcap: 0.0,
                    rht: &rht_tag,
                    coarse: &no_coarse,
                })
                .map_err(|error| {
                    qualification_dynamic("readout_project_rows", label, error)
                })?
                .value;
            require_finite_nonzero_f32(&logits, "readout_project_rows", label)
        }
        _ => Err(qualification_dynamic(
            "head",
            label,
            "the prepared projection differs from the planned projection",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic::{BackendName, Device, Layout};

    fn every_row<E: seismic::Entry>(kernel: NativeKernel<E>) -> RangedKernels<E> {
        RangedKernels::new(vec![(crate::native::tuning::ranged::EVERY_ROW, kernel)])
    }

    fn prepare<E: seismic::Entry>(
        device: &Device,
        entry: seismic::BoundEntry<E>,
        values: &[(&str, u64)],
    ) -> NativeKernel<E> {
        let implementation = entry.offered(device).unwrap().unwrap();
        let statics = implementation
            .statics
            .iter()
            .fold(seismic::NativeSpecialization::new(), |statics, name| {
                let (_, value) = values
                    .iter()
                    .find(|(candidate, _)| *candidate == name.as_str())
                    .unwrap_or_else(|| panic!("{} declares {name}", E::NAME));
                statics.with_static(name.clone(), *value)
            });
        let spec = implementation.default_specialization(&statics).unwrap();
        entry.prepare(device, &spec).unwrap()
    }

    /// Regression test for #359: on CPU, `readout_features_rows` is
    /// shape-polymorphic and declares no `PT` static. Multi-stream draft heads
    /// (`streams = 4`, `NM = 0`, such as Qwen3.8 Flash Next) must reshape by
    /// `InputForm` so `readout_features_rows` emits `[1, hidden]` rather than
    /// `[1, streams * hidden]` before calling `readout_project_rows` — both
    /// with a `q2g64` shortlist and without one.
    #[test]
    fn cpu_multi_stream_head_readout_qualifies_with_and_without_shortlist() {
        let _placement = crate::test_support::process_placement();
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            BackendName::Cpu,
        )
        .unwrap();
        let charges = seismic::Charges::tally(&device);
        let bf16 = Element::bf16();
        let coarse = Element::stored("q2g64", Layout::Rows8).unwrap();
        const HIDDEN: u64 = 256;
        const VOCABULARY: u64 = 256;

        let features = prepare(
            &device,
            readout_features_rows::native_entry_with(readout_features_rows::Elements {
                NW: bf16,
                A: bf16,
            }),
            &[],
        );
        assert!(
            features.specialization().statics().is_empty(),
            "CPU readout_features_rows must remain shape-polymorphic (no PT static)"
        );

        let shortlist = ShortlistReadoutKernels {
            coarse: every_row(prepare(
                &device,
                readout_project_rows::native_entry_with(readout_project_rows::Elements {
                    OW: coarse,
                    A: bf16,
                }),
                &[("WS", 0), ("I", 0), ("RHT", 0), ("COARSE", 0)],
            )),
            selection: prepare(&device, magnitude_kernels::draft_top_k::native_entry(), &[]),
            rows: prepare(
                &device,
                magnitude_kernels::shortlist_token_rows::native_entry(),
                &[],
            ),
            compact_select: prepare(
                &device,
                magnitude_kernels::select_compact_rows::native_entry(),
                &[],
            ),
            placement: prepare(
                &device,
                magnitude_kernels::place_logits_rows::native_entry(),
                &[],
            ),
        };
        let refine_logits = ProjectionKernels::PreparedPacked(every_row(prepare(
            &device,
            readout_project_rows::native_entry_with(readout_project_rows::Elements {
                OW: bf16,
                A: bf16,
            }),
            &[("WS", 0), ("I", 1), ("RHT", 0), ("COARSE", 0)],
        )));
        let direct_logits = ProjectionKernels::PreparedPacked(every_row(prepare(
            &device,
            readout_project_rows::native_entry_with(readout_project_rows::Elements {
                OW: bf16,
                A: bf16,
            }),
            &[("WS", 0), ("I", 0), ("RHT", 0), ("COARSE", 0)],
        )));

        let out_rows = semantic_zeros(&charges, Element::i32(), &[1], "test", "out_rows").unwrap();
        let projection_binding = ReadoutHead::Packed {
            weight: bf16,
            weight_scale: 0,
        };

        for form in [
            crate::operators::InputForm::PLAIN,
            crate::operators::InputForm {
                parts: 4,
                normalized: false,
            },
            crate::operators::InputForm::SINGLE,
        ] {
            let advanced = semantic_ones(
                &charges,
                Element::f32(),
                &[1, form.parts * HIDDEN],
                "test",
                "advanced",
            )
            .unwrap();

            qualify_head_readout(
                &charges,
                bf16,
                bf16,
                projection_binding,
                None,
                Some(crate::DraftShortlist::Separate(coarse)),
                &features,
                None,
                &refine_logits,
                Some(&shortlist),
                form,
                &advanced,
                &out_rows,
                (VOCABULARY, HIDDEN),
                "cpu_shortlist",
            )
            .unwrap_or_else(|error| {
                panic!("shortlist head qualification failed for {form:?}: {error:?}")
            });

            qualify_head_readout(
                &charges,
                bf16,
                bf16,
                projection_binding,
                None,
                None,
                &features,
                None,
                &direct_logits,
                None,
                form,
                &advanced,
                &out_rows,
                (VOCABULARY, HIDDEN),
                "cpu_direct",
            )
            .unwrap_or_else(|error| {
                panic!("direct head qualification failed for {form:?}: {error:?}")
            });
        }
    }

    /// Regression test for BUG-037: on CUDA, `readout_features_rows` declares
    /// `static (D, PT, NM)`. A multi-stream hyper-connection MTP head
    /// (`streams = 4`, collapsed by `stream_mix_up` to `InputForm::PLAIN`,
    /// `PT = 1, NM = 0`) must qualify with `readout_features_rows` prepared
    /// for `PT = 1, NM = 0` both with a `q2g64` shortlist and without one,
    /// whereas a stale `PT = 4` preparation is rejected at qualification.
    #[test]
    fn cuda_multi_stream_head_readout_qualifies_with_and_without_shortlist() {
        let _placement = crate::test_support::process_placement();
        let devices = seismic::Devices::discover(&[]).unwrap();
        if !crate::test_support::available(&devices, BackendName::Cuda) {
            return;
        }
        let device = crate::test_support::open_backend(&devices, BackendName::Cuda).unwrap();
        let charges = seismic::Charges::tally(&device);
        let bf16 = Element::bf16();
        let layout = crate::planning::resident_layout(crate::ExecutionPath::Native, BackendName::Cuda);
        let coarse = Element::stored("q2g64", layout).unwrap();
        const HIDDEN: u64 = 256;
        const VOCABULARY: u64 = 256;
        let k = crate::shortlist::SHORTLIST_K;

        let features_pt1 = prepare(
            &device,
            readout_features_rows::native_entry_with(readout_features_rows::Elements {
                NW: bf16,
                A: bf16,
            }),
            &[("D", HIDDEN), ("PT", 1), ("NM", 0)],
        );
        let features_pt4 = prepare(
            &device,
            readout_features_rows::native_entry_with(readout_features_rows::Elements {
                NW: bf16,
                A: bf16,
            }),
            &[("D", HIDDEN), ("PT", 4), ("NM", 0)],
        );

        let shortlist = ShortlistReadoutKernels {
            coarse: every_row(prepare(
                &device,
                readout_project_rows::native_entry_with(readout_project_rows::Elements {
                    OW: coarse,
                    A: bf16,
                }),
                &[
                    ("V", VOCABULARY),
                    ("D", HIDDEN),
                    ("S", VOCABULARY),
                    ("I", 0),
                    ("WS", 0),
                    ("RHT", 0),
                    ("COARSE", 0),
                ],
            )),
            selection: prepare(&device, magnitude_kernels::draft_top_k::native_entry(), &[]),
            rows: prepare(
                &device,
                magnitude_kernels::shortlist_token_rows::native_entry(),
                &[],
            ),
            compact_select: prepare(
                &device,
                magnitude_kernels::select_compact_rows::native_entry(),
                &[],
            ),
            placement: prepare(
                &device,
                magnitude_kernels::place_logits_rows::native_entry(),
                &[],
            ),
        };
        let refine_logits = ProjectionKernels::PreparedPacked(every_row(prepare(
            &device,
            readout_project_rows::native_entry_with(readout_project_rows::Elements {
                OW: bf16,
                A: bf16,
            }),
            &[
                ("V", VOCABULARY),
                ("D", HIDDEN),
                ("S", k),
                ("I", 1),
                ("WS", 0),
                ("RHT", 0),
                ("COARSE", 0),
            ],
        )));
        let direct_logits = ProjectionKernels::PreparedPacked(every_row(prepare(
            &device,
            readout_project_rows::native_entry_with(readout_project_rows::Elements {
                OW: bf16,
                A: bf16,
            }),
            &[
                ("V", VOCABULARY),
                ("D", HIDDEN),
                ("S", VOCABULARY),
                ("I", 0),
                ("WS", 0),
                ("RHT", 0),
                ("COARSE", 0),
            ],
        )));

        let form = crate::operators::InputForm::PLAIN;
        let out_rows = semantic_zeros(&charges, Element::i32(), &[1], "test", "out_rows").unwrap();
        let advanced = semantic_ones(
            &charges,
            Element::f32(),
            &[1, form.parts * HIDDEN],
            "test",
            "advanced",
        )
        .unwrap();
        let projection_binding = ReadoutHead::Packed {
            weight: bf16,
            weight_scale: 0,
        };

        qualify_head_readout(
            &charges,
            bf16,
            bf16,
            projection_binding,
            None,
            Some(crate::DraftShortlist::Separate(coarse)),
            &features_pt1,
            None,
            &refine_logits,
            Some(&shortlist),
            form,
            &advanced,
            &out_rows,
            (VOCABULARY, HIDDEN),
            "cuda_shortlist",
        )
        .unwrap_or_else(|error| panic!("CUDA shortlist head qualification failed: {error:?}"));

        qualify_head_readout(
            &charges,
            bf16,
            bf16,
            projection_binding,
            None,
            None,
            &features_pt1,
            None,
            &direct_logits,
            None,
            form,
            &advanced,
            &out_rows,
            (VOCABULARY, HIDDEN),
            "cuda_direct",
        )
        .unwrap_or_else(|error| panic!("CUDA direct head qualification failed: {error:?}"));

        // A stale PT=4 preparation fails qualification with the exact PT mismatch.
        let mismatch = qualify_head_readout(
            &charges,
            bf16,
            bf16,
            projection_binding,
            None,
            Some(crate::DraftShortlist::Separate(coarse)),
            &features_pt4,
            None,
            &refine_logits,
            Some(&shortlist),
            form,
            &advanced,
            &out_rows,
            (VOCABULARY, HIDDEN),
            "cuda_stale_pt4",
        )
        .expect_err("stale PT=4 readout_features_rows must fail qualification for InputForm::PLAIN");
        let message = format!("{mismatch:?}");
        assert!(
            message.contains("dimension `PT` is 1, but the native implementation was prepared for 4"),
            "unexpected qualification error: {message}"
        );
    }
}
