use super::super::*;
use super::*;
use crate::{FeaturesBinding, ReadoutBinding, ReadoutHead, RecurrentForm};
use crate::operators::routed::fused_graph::{TILE_ROWS, grouped_blocks};
use crate::planning::RecordTensors;
use magnitude_family_contracts::ProgressivePlane;
use magnitude_kernels::constants::VERIFY_ROWS;

impl<'a> QualificationView<'a> {
    /// The rows `block`'s mixer reads and joins.
    fn mixer_rows(
        &self,
        block: &magnitude_family_contracts::Block,
        label: &str,
    ) -> Result<SublayerRows, CatalogFailure> {
        let paired = crate::operators::paired_block(block)
            .map_err(|error| qualification_dynamic("target", label, error))?;
        SublayerRows::of(self.geometry, Some(paired.mixer_input), label)
    }

    /// The rows `block`'s feed-forward reads and joins.
    fn feed_forward_rows(
        &self,
        block: &magnitude_family_contracts::Block,
        label: &str,
    ) -> Result<SublayerRows, CatalogFailure> {
        let paired = crate::operators::paired_block(block)
            .map_err(|error| qualification_dynamic("target", label, error))?;
        let source = paired
            .feed_forward
            .and_then(|feed_forward| feed_forward.input);
        SublayerRows::of(self.geometry, source, label)
    }

    /// Qualify the target's entries; each sited streamed block's site
    /// admission, by block index.
    pub(super) fn qualify_target(&self, charges: &seismic::Charges) -> Result<Vec<(usize, crate::assessment::Priced<()>)>, CatalogFailure> {
        let fixture = TargetFixture::new(charges, self.geometry.hidden)?;

        self.qualify_embedding(charges)?;

        for ((slot, attested), block) in self
            .plan
            .target()
            .blocks()
            .iter()
            .zip(&self.programs.target.blocks)
            .zip(&self.geometry.blocks)
        {
            let (MixerProgramSlot::Attention(binding), AttestedMixer::Attention(kernel)) =
                (slot.mixer(), &attested.mixer)
            else {
                continue;
            };
            let label = format!("{binding:?}");
            let rows = self.mixer_rows(block, &label)?;
            qualify_attention(charges, kernel, binding, rows, &label)?;
        }

        let mut qualified = std::collections::HashSet::new();
        for ((slot, attested), block) in self
            .plan
            .target()
            .blocks()
            .iter()
            .zip(&self.programs.target.blocks)
            .zip(&self.geometry.blocks)
        {
            let (MixerProgramSlot::Recurrent(binding), AttestedMixer::Recurrent(kernels)) =
                (slot.mixer(), &attested.mixer)
            else {
                continue;
            };
            let label = format!("{binding:?}");
            let rows = self.mixer_rows(block, &label)?;
            if qualified.insert((binding, rows)) {
                qualify_recurrent(charges, kernels, binding, rows, fixture.hidden, &label)?;
            }
        }

        let mut qualified = std::collections::HashSet::new();
        for (slot, attested) in self
            .plan
            .target()
            .blocks()
            .iter()
            .zip(&self.programs.target.blocks)
        {
            let (MixerProgramSlot::StateSpace(binding), AttestedMixer::StateSpace(kernels)) =
                (slot.mixer(), &attested.mixer)
            else {
                continue;
            };
            if qualified.insert(binding) {
                qualify_state_space(charges, kernels, binding, &fixture.hidden_residual, &fixture.hidden_values)?;
            }
        }

        let mut qualified = std::collections::HashSet::new();
        for (slot, attested) in self
            .plan
            .target()
            .blocks()
            .iter()
            .zip(&self.programs.target.blocks)
        {
            let (MixerProgramSlot::ShortConv(binding), AttestedMixer::ShortConv(kernels)) =
                (slot.mixer(), &attested.mixer)
            else {
                continue;
            };
            if qualified.insert(binding) {
                qualify_short_conv(charges, kernels, binding, &fixture.hidden_residual, &fixture.hidden_values)?;
            }
        }

        let mut qualified = std::collections::HashSet::new();
        for ((slot, attested), block) in self
            .plan
            .target()
            .blocks()
            .iter()
            .zip(&self.programs.target.blocks)
            .zip(&self.geometry.blocks)
        {
            let (
                Some(FeedForwardProgramSlot::Dense(binding)),
                Some(AttestedFeedForward::Dense(kernels)),
                Ok(crate::operators::PairedBlock {
                    feed_forward:
                        Some(crate::operators::FeedForwardSublayer {
                            op: crate::operators::FeedForward::Dense(dense),
                            ..
                        }),
                    ..
                }),
            ) = (
                slot.feed_forward(),
                &attested.feed_forward,
                crate::operators::paired_block(block),
            )
            else {
                continue;
            };
            let intermediate = &dense.intermediate;
            let label = format!("{binding:?}");
            let rows = self.feed_forward_rows(block, &label)?;
            if qualified.insert((binding, *intermediate, rows)) {
                qualify_dense(charges, kernels, binding, *intermediate, rows, &fixture)?;
            }
        }

        self.qualify_per_layer(charges, &fixture.hidden_residual, &fixture.hidden_values)?;

        let mut qualified = std::collections::HashSet::new();
        for ((slot, attested), block) in self
            .plan
            .target()
            .blocks()
            .iter()
            .zip(&self.programs.target.blocks)
            .zip(&self.geometry.blocks)
        {
            let (
                Some(FeedForwardProgramSlot::Routed(binding)),
                Some(AttestedFeedForward::Routed(kernels)),
            ) = (slot.feed_forward(), &attested.feed_forward)
            else {
                continue;
            };
            let rows = self.feed_forward_rows(block, &format!("{binding:?}"))?;
            if qualified.insert((binding, rows)) {
                qualify_routed(charges, binding, kernels, rows, &ExpertReads::routed(charges, binding)?)?;
            }
        }

        let mut qualified = std::collections::HashSet::new();
        for (slot, attested) in self
            .plan
            .target()
            .blocks()
            .iter()
            .zip(&self.programs.target.blocks)
        {
            let (
                Some(FeedForwardProgramSlot::GeneralRouted(binding)),
                Some(AttestedFeedForward::GeneralRouted(kernels)),
            ) = (slot.feed_forward(), &attested.feed_forward)
            else {
                continue;
            };
            if qualified.insert(binding) {
                qualify_general_routed(charges, binding, kernels, &ExpertReads::general(charges, binding)?)?;
            }
        }

        let mut qualified = std::collections::HashSet::new();
        for (slot, attested) in self
            .plan
            .target()
            .blocks()
            .iter()
            .zip(&self.programs.target.blocks)
        {
            let (
                Some(FeedForwardProgramSlot::Parallel(binding)),
                Some(AttestedFeedForward::Parallel(kernels)),
            ) = (slot.feed_forward(), &attested.feed_forward)
            else {
                continue;
            };
            if qualified.insert(binding) {
                qualify_parallel(charges, binding, kernels, &fixture.hidden_residual, &fixture.hidden_values)?;
            }
        }

        let admitted = self.qualify_banks(charges)?;
        self.qualify_exit(charges, &fixture)?;
        Ok(admitted)
    }

    /// The embedding's rows of a small table (1 row without per-row scale,
    /// 2 rows with per-row scale so `WS == V > 1` is exercised without
    /// allocating a full vocabulary table).
    fn qualify_embedding(&self, charges: &seismic::Charges) -> Result<(), CatalogFailure> {
        let binding = self.plan.target().embedding();
        let label = format!("{binding:?}");
        let scale_extent = u64::from(binding.table_scale);
        let table_rows = scale_extent.max(1);
        let table = semantic_pattern(
            charges,
            binding.table,
            &[table_rows, self.geometry.hidden],
            "embedding_rows",
            &label,
        )?;
        let tokens = semantic_i32(charges, &[1, 2], &[0, 0], "embedding_rows", &label)?;
        let direct = semantic_i32(charges, &[0, 1], &[], "embedding_rows", &label)?;
        let scale_values = vec![1.0f32; scale_extent as usize];
        let table_scale = semantic_f32(
            charges,
            &[scale_extent],
            &scale_values,
            "embedding_rows",
            &label,
        )?;
        let rht = semantic_zeros(
            charges,
            Element::i32(),
            &[0, binding.rht_mode()],
            "embedding_rows",
            &label,
        )?;
        let result = self
            .programs
            .target
            .embedding
            .call(charges, embedding_rows::Args {
                table: &table,
                tokens: &tokens,
                directory: &direct,
                table_scale: &table_scale,
                rht: &rht,
                scale: 1.0,
                normalize: 0,
                epsilon: 0.0,
            })
            .map_err(|error| qualification_dynamic("embedding_rows", &label, error))?;
        require_finite_nonzero_f32(&result.r1, "embedding_rows", &label)
    }

    /// Each streamed layer's bank entries, and its routed form's shared
    /// entries as the bank serves them; once per binding, each sited
    /// block's stored site verdict, by block index.
    fn qualify_banks(&self, charges: &seismic::Charges) -> Result<Vec<(usize, crate::assessment::Priced<()>)>, CatalogFailure> {
        let banks = std::time::Instant::now();
        let mut qualified = std::collections::HashMap::<_, Option<crate::assessment::Priced<()>>>::new();
        let mut admitted = Vec::new();
        let qualify_round = self
            .load
            .expert_bank()
            .is_some_and(crate::planning::ExpertBankPlan::launches_routed_round);
        for (index, ((slot, attested), block)) in self
            .plan
            .target()
            .blocks()
            .iter()
            .zip(&self.programs.target.blocks)
            .zip(&self.geometry.blocks)
            .enumerate()
        {
            let (Some((banked, binding)), Some(bank), Some(feed_forward)) =
                (slot.bank(), &attested.bank, &attested.feed_forward)
            else {
                continue;
            };
            let rows = self.feed_forward_rows(block, &format!("{banked:?}"))?;
            let admission = match qualified.entry((banked, binding, rows)) {
                std::collections::hash_map::Entry::Occupied(admission) => admission.get().clone(),
                std::collections::hash_map::Entry::Vacant(vacant) => {
                    let weights = binding
                        .record
                        .gate
                        .map(|t| t.resident)
                        .into_iter()
                        .chain([binding.record.up.resident, binding.record.down.resident]);
                    let requirement = self.profile.site_requirement(
                        bank.site.as_ref().and_then(|site| site.form.activation.dtype()),
                        weights,
                    );
                    let admission = super::bank::qualify_bank(
                        charges,
                        banked,
                        binding,
                        bank,
                        feed_forward,
                        rows,
                        requirement.as_ref(),
                        qualify_round,
                        self.cache,
                    )?;
                    vacant.insert(admission).clone()
                }
            };
            if let Some(admission) = admission {
                admitted.push((index, admission));
            }
        }
        tracing::info!(
            "qualified {} streamed bank bindings in {:.2} s",
            qualified.len(),
            banks.elapsed().as_secs_f64()
        );
        Ok(admitted)
    }

    /// The readout and the features, which read the decoder's exit: the
    /// final row under the exit norm, or the exit site's partials,
    /// unnormalized.
    fn qualify_exit(&self, charges: &seismic::Charges, fixture: &TargetFixture) -> Result<(), CatalogFailure> {
        let exit = crate::operators::InputForm::exit(self.geometry);
        let features = match (
            self.plan.target().features(),
            self.programs.target.features.as_ref(),
        ) {
            (Some(binding), Some(kernel)) => Some((binding, kernel)),
            _ => None,
        };
        let target_vocabulary = self.load.target_readout_vocabulary(self.geometry);
        let vocabulary = self
            .load
            .weights()
            .find(|w| {
                w.role
                    == magnitude_family_contracts::WeightRole {
                        scope: magnitude_family_contracts::WeightScope::Target,
                        kind: magnitude_family_contracts::WeightKind::Output,
                    }
            })
            .map_or(target_vocabulary, |w| {
                w.shape[0].min(target_vocabulary)
            });
        qualify_exit_kernels(
            charges,
            exit,
            self.plan.target().readout(),
            &self.programs.target.readout,
            features,
            vocabulary,
            fixture,
        )
    }
}

/// Qualifies the target decoder's exit readout and optional feature readout
/// over `exit`'s input form (`[1, exit.parts * hidden]`).
fn qualify_exit_kernels(
    charges: &seismic::Charges,
    exit: crate::operators::InputForm,
    readout_binding: ReadoutBinding,
    readout_kernels: &ReadoutKernels,
    features: Option<(FeaturesBinding, &NativeKernel<readout_features_rows::Entry>)>,
    vocabulary: u64,
    fixture: &TargetFixture,
) -> Result<(), CatalogFailure> {
    let hidden = fixture.hidden;
    let exit_rows = semantic_ones(
        charges,
        Element::f32(),
        &[1, exit.parts * hidden],
        "target_readout",
        "exit rows",
    )?;
    qualify_readout_kernels(
        charges,
        exit,
        &exit_rows,
        readout_binding,
        readout_kernels,
        vocabulary,
        fixture,
    )?;

    if let Some((binding, kernel)) = features {
        let label = format!("{binding:?}");
        let norm = semantic_ones(
            charges,
            binding.norm,
            &[exit.norm_extent(hidden)],
            "target_features",
            &label,
        )?;
        let parts = readout_parts(
            &exit_rows,
            exit,
            hidden,
            "readout_features_rows",
            &label,
        )?;
        let result = kernel
            .call(charges, readout_features_rows::Args {
                hidden: &parts,
                norm: &norm,
                out_rows: &fixture.out_rows,
                epsilon: 1.0e-5,
            })
            .map_err(|error| qualification_dynamic("readout_features_rows", &label, error))?
            .value;
        require_finite_nonzero(&result, "readout_features_rows", &label)?;
    }
    Ok(())
}

/// The readout's features and head over `exit_rows`, the exit's rows.
fn qualify_readout_kernels(
    charges: &seismic::Charges,
    exit: crate::operators::InputForm,
    exit_rows: &Tensor,
    binding: ReadoutBinding,
    kernels: &ReadoutKernels,
    vocabulary: u64,
    fixture: &TargetFixture,
) -> Result<(), CatalogFailure> {
    let (hidden, out_rows) = (fixture.hidden, &fixture.out_rows);
    let label = format!("{binding:?}");
    let norm = semantic_ones(
        charges,
        binding.norm,
        &[exit.norm_extent(hidden)],
        "target_readout",
        &label,
    )?;
    let kernel = &kernels.features;
    let parts = readout_parts(
        exit_rows,
        exit,
        hidden,
        "readout_features_rows",
        &label,
    )?;
    let features = kernel
        .call(charges, readout_features_rows::Args {
            hidden: &parts,
            norm: &norm,
            out_rows,
            epsilon: 1.0e-5,
        })
        .map_err(|error| qualification_dynamic("readout_features_rows", &label, error))?
        .value;
    require_finite_nonzero(&features, "readout_features_rows", &label)?;
    let readout = match &kernels.head {
        ReadoutHeadKernels::Qualified {
            packed,
            progressive,
            ..
        } => {
            qualify_progressive(
                charges,
                progressive,
                exit,
                exit_rows,
                &norm,
                out_rows,
                (vocabulary, hidden),
                "target_readout",
                &label,
            )?;
            packed.as_ref()
        }
        readout => readout,
    };
    match (readout, binding.head) {
        (
            ReadoutHeadKernels::Packed { head, selected, rht },
            ReadoutHead::Packed {
                weight: element,
                weight_scale,
            }
            | ReadoutHead::Qualified {
                weight: element,
                weight_scale,
            },
        ) => {
            let weight = semantic_zeros(
                charges,
                element,
                &[vocabulary, hidden],
                "target_readout",
                &label,
            )?;
            let effective_scale = if weight_scale > 1 {
                vocabulary
            } else {
                weight_scale
            };
            let scale = semantic_ones(
                charges,
                Element::f32(),
                &[effective_scale],
                "target_readout",
                &label,
            )?;
            let rht_tag = semantic_i32(
                charges,
                &[0, binding.fused_rht()],
                &[],
                "readout_head_rows",
                &label,
            )?;
            let logits = head
                .first()
                .call(charges, readout_head_rows::Args {
                    hidden: exit_rows,
                    norm: &norm,
                    weight: &weight,
                    out_rows,
                    epsilon: 1.0e-5,
                    softcap: 0.0,
                    weight_scale: &scale,
                    rht: &rht_tag,
                })
                .map_err(|error| qualification_dynamic("readout_head_rows", &label, error))?
                .value;
            require_zero_result(&logits, "readout_head_rows", &label)?;
            match (binding.input_basis.filter(|_| binding.needs_external_rht()), rht) {
                (Some(basis), Some((rht_kernel, project))) => {
                    let (seed, layer, role) = basis.dense_fwht_args();
                    let mut rotated = semantic_zeros(
                        charges,
                        binding.activation,
                        &[1, hidden],
                        "block_fwht_256",
                        &label,
                    )?;
                    rht_kernel
                        .call(charges, magnitude_kernels::block_fwht_256::Args {
                            input: &features,
                            seed,
                            layer,
                            role,
                            block_offset: 0,
                            result: &mut rotated,
                        })
                        .map_err(|error| qualification_dynamic("block_fwht_256", &label, error))?;
                    let token_rows = semantic_zeros(
                        charges,
                        Element::i32(),
                        &[1, 0, vocabulary],
                        "readout_project_rows",
                        &label,
                    )?;
                    let no_rht = semantic_i32(charges, &[0, 0], &[], "readout_project_rows", &label)?;
                    let no_coarse = semantic_i32(charges, &[0, 0], &[], "readout_project_rows", &label)?;
                    let rht_logits = project
                        .first()
                        .call(charges, magnitude_kernels::readout_project_rows::Args {
                            features: &rotated,
                            weight: &weight,
                            token_rows: &token_rows,
                            weight_scale: &scale,
                            softcap: 0.0,
                            rht: &no_rht,
                            coarse: &no_coarse,
                        })
                        .map_err(|error| {
                            qualification_dynamic("readout_project_rows", &label, error)
                        })?
                        .value;
                    require_zero_result(&rht_logits, "readout_project_rows", &label)?;
                }
                (None, None) => {}
                _ => {
                    return Err(qualification_dynamic(
                        "target_readout",
                        &label,
                        "prepared readout RHT kernels disagree with the binding's input basis",
                    ));
                }
            }
            let rows = semantic_i32(charges, &[1], &[0], "readout_selected_rows", &label)?;
            let selected_result = selected
                .first()
                .call(charges, readout_selected_rows::Args {
                    hidden: exit_rows,
                    norm: &norm,
                    weight: &weight,
                    out_rows,
                    selected: &rows,
                    epsilon: 1.0e-5,
                    softcap: 0.0,
                })
                .map_err(|error| {
                    qualification_dynamic("readout_selected_rows", &label, error)
                })?
                .value;
            require_zero_result(&selected_result, "readout_selected_rows", &label)
        }
        _ => Err(qualification_dynamic(
            "target_readout",
            &label,
            "the prepared head differs from the planned head",
        )),
    }
}

/// What the target's sublayers over one plain hidden row read: the hidden
/// width, an output row list of row 0, and a residual row of ones.
struct TargetFixture {
    hidden: u64,
    out_rows: Tensor,
    hidden_values: Vec<f32>,
    hidden_residual: Tensor,
}

impl TargetFixture {
    fn new(charges: &seismic::Charges, hidden: u64) -> Result<Self, CatalogFailure> {
        let out_rows = semantic_i32(charges, &[1], &[0], "target", "out_rows")?;
        let hidden_values = vec![1.0_f32; hidden as usize];
        let hidden_residual = semantic_f32(
            charges,
            &[1, hidden],
            &hidden_values,
            "target",
            "hidden residual",
        )?;
        Ok(Self {
            hidden,
            out_rows,
            hidden_values,
            hidden_residual,
        })
    }
}

/// A dense feed-forward of `intermediate` features over the hidden row:
/// zero weights leave the residual unchanged.
fn qualify_dense(
    charges: &seismic::Charges,
    kernels: &DenseKernels,
    binding: crate::DenseBinding,
    intermediate: u64,
    rows: SublayerRows,
    fixture: &TargetFixture,
) -> Result<(), CatalogFailure> {
    let label = format!("{binding:?}");
    let (hidden, f) = (fixture.hidden, intermediate);
    let input = rows.input(charges, 1, hidden, "target_dense", &label)?;
    let norm = rows.norm(charges, binding.norm, hidden, "target_dense", &label)?;
    let residual_values = vec![1.0_f32; rows.residual_width(hidden) as usize];
    let residual = semantic_f32(
        charges,
        &[1, rows.residual_width(hidden)],
        &residual_values,
        "target_dense",
        &label,
    )?;
    let inject = rows.inject(charges, 1, "dense_output", &label)?;
    let up = semantic_zeros(charges, binding.up, &[f, hidden], "target_dense", &label)?;
    let down = semantic_zeros(charges, binding.down, &[hidden, f], "target_dense", &label)?;
    let scale =
        |extent| semantic_ones(charges, Element::f32(), &[extent], "target_dense", &label);
    let product = match (&kernels.expand, binding.gate) {
        (DenseExpansionKernel::Gated(expand), Some(gate_elem)) => {
            let gate = semantic_zeros(charges, gate_elem, &[f, hidden], "target_dense", &label)?;
            let expand = expand.first();
            expand
                .call(charges, dense_expand::Args {
                    residual: &input,
                    norm: &norm,
                    gate_weight: &gate,
                    up_weight: &up,
                    out_rows: &fixture.out_rows,
                    eps: 1.0e-5,
                    activation: binding.function,
                    gate_scale: &scale(binding.scales.gate)?,
                    up_scale: &scale(binding.scales.up)?,
                    gate_bound: &any_row_bound(charges, expand, "GB", "dense_expand", &label)?,
                    up_bound: &any_row_bound(charges, expand, "UB", "dense_expand", &label)?,
                    glu_limit: &glu_limit(charges, binding.limit, "dense_expand", &label)?,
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
                out_rows: &fixture.out_rows,
                eps: 1.0e-5,
                activation: binding.function,
                up_scale: &scale(binding.scales.up)?,
            })
            .map_err(|error| qualification_dynamic("dense_up", &label, error))?
            .value,
        _ => {
            return Err(qualification_dynamic(
                "dense_expand",
                &label,
                "dense expansion entries disagree with the binding",
            ));
        }
    };
    let result = match (&kernels.output, binding.tail) {
        (SublayerOutput::Residual(output), SublayerTail::Residual) => {
            let output = output.first();
            output
                .call(charges, dense_output::Args {
                    residual: &residual,
                    inject: &inject,
                    product: &product,
                    down_weight: &down,
                    out_rows: &fixture.out_rows,
                    down_scale: &scale(binding.scales.down)?,
                    down_bound: &any_row_bound(charges, output, "DB", "dense_output", &label)?,
                })
                .map_err(|error| qualification_dynamic("dense_output", &label, error))?
                .value
        }
        (SublayerOutput::PostNorm(tail), SublayerTail::PostNorm { norm, .. }) => {
            qualify_post_norm(
                charges,
                tail,
                &fixture.hidden_residual,
                &product,
                &down,
                norm,
                &label,
            )?
        }
        (SublayerOutput::GatedPostNorm(tail), SublayerTail::GatedPostNorm { norm, gate }) => {
            qualify_gated_post_norm(
                charges,
                tail,
                &fixture.hidden_residual,
                &product,
                &down,
                norm,
                gate,
                &label,
            )?
        }
        _ => {
            return Err(qualification_dynamic(
                "dense_output",
                &label,
                "dense output entries disagree with the binding's tail",
            ));
        }
    };
    require_f32_values(&result, &residual_values, "dense_output", &label)
}

/// What a recurrent layer's entries read: the model's recurrent geometry
/// (the entries fix it statically) over a two-bank arena, bank 0 the zero
/// seed the advance reads and bank 1 its successor, and zero weights, which
/// leave the residual unchanged.
struct RecurrentFixture {
    hidden: u64,
    norm: Tensor,
    input: Tensor,
    residual_values: Vec<f32>,
    residual: Tensor,
    qkv: Tensor,
    beta: Tensor,
    convolution: Tensor,
    rate: Tensor,
    recurrent_norm: Tensor,
    output: Tensor,
    segments: Tensor,
    stop: Tensor,
    previous_bank: Tensor,
    previous_tape: Tensor,
    following_bank: Tensor,
    window: Tensor,
    delta: Tensor,
    tape: Tensor,
    /// The banks' store, which `window`, `delta` and `tape` lie in, held
    /// while they are.
    _banks: seismic::SlabTensor,
}

impl RecurrentFixture {
    fn new(
        charges: &seismic::Charges,
        binding: RecurrentBinding,
        rows: SublayerRows,
        hidden: u64,
        label: &str,
    ) -> Result<Self, CatalogFailure> {
        let w = binding.width;
        let dv = binding.value_width();
        let p = binding.householder_steps();
        let (key_heads, value_heads) = (binding.key_heads, binding.value_heads);
        let taps = binding.convolution_width;
        let channels = binding.channels();
        let entry = "target_recurrent";
        let project_rows = if binding.needs_external_rht_in() && !binding.plain_input {
            SublayerRows {
                form: crate::operators::InputForm::PLAIN,
                ..rows
            }
        } else {
            rows
        };
        let norm = project_rows.norm(charges, binding.norm, hidden, entry, label)?;
        let input = project_rows.input(charges, 1, hidden, entry, label)?;
        let residual_values = vec![1.0_f32; rows.residual_width(hidden) as usize];
        let residual = semantic_f32(
            charges,
            &[1, rows.residual_width(hidden)],
            &residual_values,
            entry,
            label,
        )?;
        let zeros = |element, extents: &[u64]| semantic_zeros(charges, element, extents, entry, label);
        let qkv = zeros(binding.qkv, &[channels, hidden])?;
        let beta = zeros(binding.beta, &[p * value_heads, hidden])?;
        let convolution = zeros(Element::f32(), &[channels, taps])?;
        let rate = zeros(Element::f32(), &[value_heads])?;
        let recurrent_norm_len = if binding.is_delta_product() {
            value_heads * dv
        } else {
            dv
        };
        let recurrent_norm = zeros(binding.recurrent_norm, &[recurrent_norm_len])?;
        let output = zeros(binding.output, &[hidden, value_heads * dv])?;
        let segments = semantic_i32(charges, &[2, 2], &[0, 1, 1, 1], entry, label)?;
        let stop = semantic_i32(charges, &[1], &[1], entry, label)?;
        let previous_bank = semantic_i32(charges, &[1], &[0], entry, label)?;
        let previous_tape = semantic_i32(charges, &[1], &[0], entry, label)?;
        let following_bank = semantic_i32(charges, &[1], &[1], entry, label)?;
        let decays = value_heads * binding.decay_width;
        // One tape row, the least a bank holds.
        let ([window, delta, tape], banks) = zeroed_slab(
            charges,
            &[
                seismic::SlabRegion {
                    element: binding.activation,
                    row_shape: vec![taps, channels],
                },
                seismic::SlabRegion {
                    element: Element::f32(),
                    row_shape: vec![value_heads, dv, w],
                },
                seismic::SlabRegion {
                    element: Element::f32(),
                    row_shape: vec![1, p * (value_heads * dv + key_heads * w) + decays],
                },
            ],
            entry,
            label,
        )?;
        Ok(Self {
            hidden,
            norm,
            input,
            residual_values,
            residual,
            qkv,
            beta,
            convolution,
            rate,
            recurrent_norm,
            output,
            segments,
            stop,
            previous_bank,
            previous_tape,
            following_bank,
            window,
            delta,
            tape,
            _banks: banks,
        })
    }
}

/// A recurrent layer reading and joining `rows`: its projection, its state
/// advance by step and by chunk, and its output, which zero weights leave
/// the residual.
fn qualify_recurrent(
    charges: &seismic::Charges,
    kernels: &RecurrentKernels,
    binding: RecurrentBinding,
    rows: SublayerRows,
    hidden: u64,
    label: &str,
) -> Result<(), CatalogFailure> {
    let mut fixture = RecurrentFixture::new(charges, binding, rows, hidden, label)?;
    let gated = match &kernels.form {
        RecurrentFormKernels::Gated {
            project,
            step,
            chunk,
        } => recurrent_gated(charges, project, step, chunk, binding, &mut fixture, label)?,
        RecurrentFormKernels::DeltaProduct {
            project,
            step,
            chunk,
        } => recurrent_delta_product(charges, project, step, chunk, binding, &mut fixture, label)?,
        RecurrentFormKernels::Kimi(kimi) => recurrent_kimi(charges, kimi, binding, &mut fixture, label)?,
    };
    let out_rht = semantic_i32(
        charges,
        &[0, binding.fused_rht_out()],
        &[],
        "attention_output",
        label,
    )?;
    let result = kernels
        .output
        .first()
        .call(charges, attention_output::Args {
            hidden: &fixture.residual,
            inject: &rows.inject(charges, 1, "attention_output", label)?,
            gated: &gated,
            output_weight: &fixture.output,
            unrounded: 0,
            output_scale: &unit_scale(charges, kernels.output.first(), "OS", "attention_output", label)?,
            output_bound: &any_row_bound(charges, kernels.output.first(), "OB", "attention_output", label)?,
            rht: &out_rht,
        })
        .map_err(|error| qualification_dynamic("attention_output", label, error))?
        .value;
    require_f32_values(&result, &fixture.residual_values, "attention_output", label)
}

/// A Gated DeltaNet layer's projection, its step (`step`'s form) and its
/// chunk over `fixture`: the step's gated rows.
fn recurrent_gated(
    charges: &seismic::Charges,
    project: &RangedKernels<gated_delta_project::Entry>,
    step: &RecurrentStepKernels,
    chunk: &NativeKernel<gated_delta_chunk::Entry>,
    binding: RecurrentBinding,
    fixture: &mut RecurrentFixture,
    label: &str,
) -> Result<Tensor, CatalogFailure> {
    let (hidden, w, value_heads) = (fixture.hidden, binding.width, binding.value_heads);
    let (norm_epsilon, gate_function) = (f32::from_bits(binding.key_norm_epsilon), binding.gate_function);
    let zeros = |element, extents: &[u64]| semantic_zeros(charges, element, extents, "target_recurrent", label);
    let gate = zeros(binding.gate, &[value_heads * w, hidden])?;
    let alpha = zeros(binding.alpha, &[value_heads, hidden])?;
    let time_bias = zeros(Element::f32(), &[value_heads])?;
    let project = project.first();
    let qkv_scale = unit_scale(charges, project, "QS", "gated_delta_project", label)?;
    let gate_scale = unit_scale(charges, project, "ZS", "gated_delta_project", label)?;
    let (rht_mode, rht_mask) = binding.fused_rht_in();
    let rht_tag = semantic_i32(
        charges,
        &[0, rht_mode, rht_mask],
        &[],
        "gated_delta_project",
        label,
    )?;
    let projection = project
        .call(charges, gated_delta_project::Args {
            hidden: &fixture.input,
            input_norm: &fixture.norm,
            qkv_weight: &fixture.qkv,
            gate_weight: &gate,
            alpha_weight: &alpha,
            beta_weight: &fixture.beta,
            epsilon: 1.0e-5,
            qkv_scale: &qkv_scale,
            gate_scale: &gate_scale,
            qkv_bound: &any_row_bound(charges, project, "QB", "gated_delta_project", label)?,
            gate_bound: &any_row_bound(charges, project, "ZB", "gated_delta_project", label)?,
            rht: &rht_tag,
        })
        .map_err(|error| qualification_dynamic("gated_delta_project", label, error))?
        .value;
    let gated = match step {
        RecurrentStepKernels::Step(step) => {
            step.call(charges, gated_delta_step::Args {
                projection: &projection,
                convolution: &fixture.convolution,
                rate: &fixture.rate,
                time_bias: &time_bias,
                recurrent_norm: &fixture.recurrent_norm,
                segments: &fixture.segments,
                stop: &fixture.stop,
                previous_bank: &fixture.previous_bank,
                previous_tape: &fixture.previous_tape,
                following_bank: &fixture.following_bank,
                window: &mut fixture.window,
                delta: &mut fixture.delta,
                tape: &mut fixture.tape,
                norm_epsilon,
                epsilon: 1.0e-5,
                grouped: false,
                gate_function,
                slab_banks: 2,
            })
            .map_err(|error| qualification_dynamic("gated_delta_step", label, error))?
            .value
        }
        RecurrentStepKernels::Convolved { project, step } => {
            let conv_project = project.first();
            let conv_qkv_scale = unit_scale(charges, conv_project, "QS", "gated_delta_project_convolved", label)?;
            let conv_gate_scale = unit_scale(charges, conv_project, "ZS", "gated_delta_project_convolved", label)?;
            let projected = conv_project
                .call(charges, gated_delta_project_convolved::Args {
                    hidden: &fixture.input,
                    input_norm: &fixture.norm,
                    qkv_weight: &fixture.qkv,
                    gate_weight: &gate,
                    alpha_weight: &alpha,
                    beta_weight: &fixture.beta,
                    convolution: &fixture.convolution,
                    segments: &fixture.segments,
                    stop: &fixture.stop,
                    previous_bank: &fixture.previous_bank,
                    previous_tape: &fixture.previous_tape,
                    following_bank: &fixture.following_bank,
                    window: &mut fixture.window,
                    epsilon: 1.0e-5,
                    qkv_scale: &conv_qkv_scale,
                    gate_scale: &conv_gate_scale,
                    rht: &rht_tag,
                    slab_banks: 2,
                })
                .map_err(|error| {
                    qualification_dynamic("gated_delta_project_convolved", label, error)
                })?;
            step.call(charges, gated_delta_step_convolved::Args {
                projection: &projected.r0,
                convolved: &projected.r1,
                rate: &fixture.rate,
                time_bias: &time_bias,
                recurrent_norm: &fixture.recurrent_norm,
                segments: &fixture.segments,
                stop: &fixture.stop,
                previous_bank: &fixture.previous_bank,
                previous_tape: &fixture.previous_tape,
                following_bank: &fixture.following_bank,
                delta: &mut fixture.delta,
                tape: &mut fixture.tape,
                norm_epsilon,
                epsilon: 1.0e-5,
                grouped: false,
                gate_function,
                slab_banks: 2,
            })
            .map_err(|error| {
                qualification_dynamic("gated_delta_step_convolved", label, error)
            })?
            .value
        }
    };
    chunk
        .call(charges, gated_delta_chunk::Args {
            projection: &projection,
            convolution: &fixture.convolution,
            rate: &fixture.rate,
            time_bias: &time_bias,
            recurrent_norm: &fixture.recurrent_norm,
            segments: &fixture.segments,
            stop: &fixture.stop,
            previous_bank: &fixture.previous_bank,
            previous_tape: &fixture.previous_tape,
            following_bank: &fixture.following_bank,
            window: &mut fixture.window,
            delta: &mut fixture.delta,
            tape: &mut fixture.tape,
            norm_epsilon,
            epsilon: 1.0e-5,
            grouped: false,
            gate_function,
            slab_banks: 2,
        })
        .map_err(|error| qualification_dynamic("gated_delta_chunk", label, error))?;
    Ok(gated)
}

/// A Gated DeltaProduct layer's projection, step and chunk over `fixture`:
/// the step's gated rows.
fn recurrent_delta_product(
    charges: &seismic::Charges,
    project: &RangedKernels<delta_product_project::Entry>,
    step: &DeltaProductStepKernels,
    chunk: &NativeKernel<delta_product_chunk::Entry>,
    binding: RecurrentBinding,
    fixture: &mut RecurrentFixture,
    label: &str,
) -> Result<Tensor, CatalogFailure> {
    let RecurrentForm::DeltaProduct { value_width: dv, householder_steps: p, decay_min } =
        binding.form
    else {
        unreachable!("preparation gives a DeltaProduct layer the DeltaProduct entries")
    };
    let (hidden, dk, key_heads, value_heads) = (
        fixture.hidden,
        binding.width,
        binding.key_heads,
        binding.value_heads,
    );
    let (norm_epsilon, gate_function) = (f32::from_bits(binding.key_norm_epsilon), binding.gate_function);
    let decay_min = f32::from_bits(decay_min);
    let zeros = |element, extents: &[u64]| semantic_zeros(charges, element, extents, "target_recurrent", label);
    let gate = zeros(binding.gate, &[value_heads * dv, hidden])?;
    let alpha = zeros(binding.alpha, &[value_heads, hidden])?;
    let time_bias = zeros(Element::f32(), &[value_heads])?;
    let project_form = zeros(Element::i32(), &[0, key_heads, dk, p])?;
    let state_form = zeros(Element::i32(), &[0, key_heads, p])?;
    let project = project.first();
    let projection = project
        .call(charges, delta_product_project::Args {
            hidden: &fixture.input,
            input_norm: &fixture.norm,
            qkv_weight: &fixture.qkv,
            gate_weight: &gate,
            alpha_weight: &alpha,
            beta_weight: &fixture.beta,
            form: &project_form,
            epsilon: 1.0e-5,
            qkv_bound: &any_row_bound(charges, project, "QB", "delta_product_project", label)?,
            gate_bound: &any_row_bound(charges, project, "ZB", "delta_product_project", label)?,
        })
        .map_err(|error| qualification_dynamic("delta_product_project", label, error))?
        .value;
    let gated = match step {
        DeltaProductStepKernels::Step(step) => step
            .call(charges, delta_product_step::Args {
                projection: &projection,
                convolution: &fixture.convolution,
                rate: &fixture.rate,
                time_bias: &time_bias,
                recurrent_norm: &fixture.recurrent_norm,
                segments: &fixture.segments,
                stop: &fixture.stop,
                previous_bank: &fixture.previous_bank,
                previous_tape: &fixture.previous_tape,
                following_bank: &fixture.following_bank,
                window: &mut fixture.window,
                delta: &mut fixture.delta,
                tape: &mut fixture.tape,
                form: &state_form,
                norm_epsilon,
                epsilon: 1.0e-5,
                decay_min,
                grouped: true,
                gate_function,
                slab_banks: 2,
            })
            .map_err(|error| qualification_dynamic("delta_product_step", label, error))?
            .value,
        DeltaProductStepKernels::Convolved { project, step } => {
            let projected = project
                .first()
                .call(charges, delta_product_project_convolved::Args {
                    hidden: &fixture.input,
                    input_norm: &fixture.norm,
                    qkv_weight: &fixture.qkv,
                    gate_weight: &gate,
                    alpha_weight: &alpha,
                    beta_weight: &fixture.beta,
                    convolution: &fixture.convolution,
                    segments: &fixture.segments,
                    stop: &fixture.stop,
                    previous_bank: &fixture.previous_bank,
                    previous_tape: &fixture.previous_tape,
                    following_bank: &fixture.following_bank,
                    window: &mut fixture.window,
                    form: &project_form,
                    epsilon: 1.0e-5,
                    slab_banks: 2,
                })
                .map_err(|error| {
                    qualification_dynamic("delta_product_project_convolved", label, error)
                })?;
            step.call(charges, delta_product_step_convolved::Args {
                projection: &projected.r0,
                convolved: &projected.r1,
                rate: &fixture.rate,
                time_bias: &time_bias,
                recurrent_norm: &fixture.recurrent_norm,
                segments: &fixture.segments,
                stop: &fixture.stop,
                previous_bank: &fixture.previous_bank,
                previous_tape: &fixture.previous_tape,
                following_bank: &fixture.following_bank,
                delta: &mut fixture.delta,
                tape: &mut fixture.tape,
                form: &state_form,
                norm_epsilon,
                epsilon: 1.0e-5,
                decay_min,
                grouped: true,
                gate_function,
                slab_banks: 2,
            })
            .map_err(|error| qualification_dynamic("delta_product_step_convolved", label, error))?
            .value
        }
    };
    chunk
        .call(charges, delta_product_chunk::Args {
            projection: &projection,
            convolution: &fixture.convolution,
            rate: &fixture.rate,
            time_bias: &time_bias,
            recurrent_norm: &fixture.recurrent_norm,
            segments: &fixture.segments,
            stop: &fixture.stop,
            previous_bank: &fixture.previous_bank,
            previous_tape: &fixture.previous_tape,
            following_bank: &fixture.following_bank,
            window: &mut fixture.window,
            delta: &mut fixture.delta,
            tape: &mut fixture.tape,
            form: &state_form,
            norm_epsilon,
            epsilon: 1.0e-5,
            decay_min,
            grouped: true,
            gate_function,
            slab_banks: 2,
        })
        .map_err(|error| qualification_dynamic("delta_product_chunk", label, error))?;
    Ok(gated)
}

/// A Kimi Delta Attention layer's projection, its gate's and decay's up
/// projections, and its step and chunk over `fixture`: the step's gated
/// rows.
fn recurrent_kimi(
    charges: &seismic::Charges,
    kimi: &KimiKernels,
    binding: RecurrentBinding,
    fixture: &mut RecurrentFixture,
    label: &str,
) -> Result<Tensor, CatalogFailure> {
    let RecurrentForm::PerChannel { decay_lower, gate_up, alpha_up, gate_rank, alpha_rank } = binding.form
    else {
        unreachable!("preparation gives a per-channel layer the Kimi entries")
    };
    let (hidden, w, value_heads) = (fixture.hidden, binding.width, binding.value_heads);
    let (norm_epsilon, gate_function) = (f32::from_bits(binding.key_norm_epsilon), binding.gate_function);
    let zeros = |element, extents: &[u64]| semantic_zeros(charges, element, extents, "target_recurrent", label);
    let decay_lower = f32::from_bits(decay_lower);
    let gate = zeros(binding.gate, &[gate_rank, hidden])?;
    let alpha = zeros(binding.alpha, &[alpha_rank, hidden])?;
    let empty_qkv = zeros(binding.qkv, &[0, hidden])?;
    let time_bias = zeros(Element::f32(), &[value_heads * w])?;
    let project = kimi.project.first();
    let scale = |name| unit_scale(charges, project, name, "attention_project", label);
    let bound = |name| any_row_bound(charges, project, name, "attention_project", label);
    let no_rht = semantic_i32(charges, &[0, 0], &[], "attention_project", label)?;
    let projected = project
        .call(charges, attention_project::Args {
            hidden: &fixture.input,
            input_norm: &fixture.norm,
            query_weight: &fixture.qkv,
            gate_weight: &gate,
            key_weight: &alpha,
            value_weight: &fixture.beta,
            indexer_query_weight: &empty_qkv,
            indexer_key_weight: &empty_qkv,
            epsilon: 1.0e-5,
            project_mode: 0,
            query_scale: &scale("QS")?,
            gate_scale: &scale("GS")?,
            key_scale: &scale("KS")?,
            value_scale: &scale("VS")?,
            query_bound: &bound("QB")?,
            gate_bound: &bound("GB")?,
            key_bound: &bound("KB")?,
            value_bound: &bound("VB")?,
            indexer_query_bound: &bound("IQB")?,
            indexer_key_bound: &bound("IKB")?,
            rht: &no_rht,
        })
        .map_err(|error| qualification_dynamic("attention_project", label, error))?;
    // The gate and decay inputs: the down products through
    // zero up projections.
    let expand = |kernel: &RangedKernels<project_rows::Entry>, source: &Tensor, element, rank| {
        let kernel = kernel.first();
        kernel
            .call(charges, project_rows::Args {
                source,
                weight: &zeros(element, &[value_heads * w, rank])?,
                weight_scale: &unit_scale(charges, kernel, "WS", "project_rows", label)?,
                weight_bound: &any_row_bound(charges, kernel, "WB", "project_rows", label)?,
                rht: &rht_mode_tag(charges, kernel, "RHT", "project_rows", label)?,
            })
            .map(|expanded| expanded.value)
            .map_err(|error| qualification_dynamic("project_rows", label, error))
    };
    let gate_input = expand(&kimi.gate_up, &projected.r1, gate_up, gate_rank)?;
    let decay_input = expand(&kimi.alpha_up, &projected.r2, alpha_up, alpha_rank)?;
    let gated = kimi
        .step
        .call(charges, kimi_delta_step::Args {
            projection: &projected.r0,
            beta: &projected.r3,
            gate: &gate_input,
            decay: &decay_input,
            convolution: &fixture.convolution,
            rate: &fixture.rate,
            time_bias: &time_bias,
            recurrent_norm: &fixture.recurrent_norm,
            segments: &fixture.segments,
            stop: &fixture.stop,
            previous_bank: &fixture.previous_bank,
            previous_tape: &fixture.previous_tape,
            following_bank: &fixture.following_bank,
            window: &mut fixture.window,
            delta: &mut fixture.delta,
            tape: &mut fixture.tape,
            norm_epsilon,
            epsilon: 1.0e-5,
            decay_lower,
            grouped: false,
            gate_function,
            slab_banks: 2,
        })
        .map_err(|error| qualification_dynamic("kimi_delta_step", label, error))?
        .value;
    kimi.chunk
        .call(charges, kimi_delta_chunk::Args {
            projection: &projected.r0,
            beta: &projected.r3,
            gate: &gate_input,
            decay: &decay_input,
            convolution: &fixture.convolution,
            rate: &fixture.rate,
            time_bias: &time_bias,
            recurrent_norm: &fixture.recurrent_norm,
            segments: &fixture.segments,
            stop: &fixture.stop,
            previous_bank: &fixture.previous_bank,
            previous_tape: &fixture.previous_tape,
            following_bank: &fixture.following_bank,
            window: &mut fixture.window,
            delta: &mut fixture.delta,
            tape: &mut fixture.tape,
            norm_epsilon,
            epsilon: 1.0e-5,
            decay_lower,
            grouped: false,
            gate_function,
            slab_banks: 2,
        })
        .map_err(|error| qualification_dynamic("kimi_delta_chunk", label, error))?;
    Ok(gated)
}

/// Where the shared routed entries read each choice's expert: the grouped
/// entries through the map (`[X, MAP_WORDS]`) at the step (`[QS]`), the
/// records it holds for the step (each expert's by index where it is
/// empty), the stacks they read an expert from that it holds no record for;
/// the decode entries (`decode_source`) where the route's sources name,
/// `decode_record`.
pub(super) struct ExpertReads {
    pub map: Tensor,
    pub step: Tensor,
    /// The record of `records` every decode choice's sources name
    /// (SOURCE_RECORD: `XS` SOURCE_ROWS), or none, each
    /// choice reading its expert's by index (`XS` 0).
    pub decode_record: Option<i32>,
    pub records: RecordTensors<Tensor>,
    pub stacks: RecordTensors<Tensor>,
    /// The decode entries' host tier records (`TR` of them, as a bank's
    /// entries are prepared for its tier), which no source names; none:
    /// views of no records.
    pub tier: Option<RecordTensors<Tensor>>,
}

impl ExpertReads {
    /// The resident shape: zero `experts`-expert stacks of each routed tensor's
    /// element and matrix `[N, K]`, read by index through an empty slot map.
    fn resident(
        charges: &seismic::Charges,
        experts: u64,
        record: RecordTensors<(Element, [u64; 2])>,
        label: &str,
    ) -> Result<Self, CatalogFailure> {
        let stacks = record.try_map(|_, (element, [n, k])| {
            semantic_zeros(charges, element, &[experts, n, k], "target_routed", label)
        })?;
        Ok(Self {
            map: semantic_zeros(charges, Element::i32(), &[0, magnitude_kernels::constants::MAP_WORDS], "target_routed", label)?,
            step: semantic_zeros(charges, Element::i32(), &[0], "target_routed", label)?,
            decode_record: None,
            records: stacks.clone(),
            stacks,
            tier: None,
        })
    }

    /// The decode entries' `sources` of `rows` rows of `selected` choices:
    /// none (`[0, rows, selected]`) without a decode record, else each
    /// choice's the decode record as the resolve writes it
    /// (`magnitude_kernels::source_words`; none the CPU's).
    fn sources(&self, charges: &seismic::Charges, rows: u64, selected: u64, label: &str) -> Result<Tensor, CatalogFailure> {
        use magnitude_kernels::constants::SOURCE_ROWS;
        let entry = "target_routed";
        let Some(record) = self.decode_record else {
            return semantic_zeros(charges, Element::i32(), &[0, rows, selected], entry, label);
        };
        let choices = usize::try_from(rows * selected).map_err(|error| qualification_dynamic(entry, label, error))?;
        let words = magnitude_kernels::source_words(&vec![record; choices], &vec![-1; choices]);
        semantic_i32(charges, &[SOURCE_ROWS, rows, selected], &words, entry, label)
    }

    /// The decode entries' host tier records: the bank's (`Self::tier`),
    /// else none (`TR` 0), views of no records of `records`.
    pub(super) fn tier_records(&self, label: &str) -> Result<RecordTensors<Tensor>, CatalogFailure> {
        if let Some(tier) = &self.tier {
            return Ok(tier.clone());
        }
        self.records.as_ref().try_map(|_, records| {
            records.slice_leading(0, 0).map_err(|error| qualification_dynamic("target_routed", label, error))
        })
    }

    /// A fused routed binding's resident shape: `selected` zero experts, so
    /// every distinct choice in a row is in bounds.
    pub(super) fn routed(charges: &seismic::Charges, binding: RoutedBinding) -> Result<Self, CatalogFailure> {
        let (h, f) = (binding.hidden, binding.features);
        let record = RecordTensors {
            gate: Some((binding.expert_gate, [f, h])),
            up: (binding.expert_up, [f, h]),
            down: (binding.expert_down, [h, f]),
        };
        Self::resident(charges, binding.selected, record, &format!("{binding:?}"))
    }

    /// A general routed binding's resident shape, in the experts' width:
    /// `selected` zero experts, so every distinct choice in a row is in bounds.
    pub(super) fn general(
        charges: &seismic::Charges,
        binding: crate::GeneralRoutedBinding,
    ) -> Result<Self, CatalogFailure> {
        let (f, x) = (binding.shape.intermediate, binding.shape.expert_hidden);
        let record = RecordTensors {
            gate: binding.expert_gate.map(|gate| (gate, [f, x])),
            up: (binding.expert_up, [f, x]),
            down: (binding.expert_down, [x, f]),
        };
        Self::resident(charges, binding.shape.selected, record, &format!("{binding:?}"))
    }
}

/// `[rows, selected]` routes where every row names distinct experts `0..selected`,
/// upholding the routed decode contract (a row chooses an expert at most once).
fn distinct_routes(
    charges: &seismic::Charges,
    rows: u64,
    selected: u64,
    entry: &'static str,
    label: &str,
) -> Result<Tensor, CatalogFailure> {
    distinct_routes_bounded(charges, rows, selected, selected, entry, label)
}

/// `[rows, selected]` routes for `routed_group`, naming distinct local experts
/// `0..min(selected, local_experts)` and `-1` (unowned sentinel) for any
/// remaining slots when `local_experts < selected` (e.g. `ExpertOwned` with a
/// small per-rank expert slice).
fn distinct_routes_bounded(
    charges: &seismic::Charges,
    rows: u64,
    selected: u64,
    local_experts: u64,
    entry: &'static str,
    label: &str,
) -> Result<Tensor, CatalogFailure> {
    let k = i32::try_from(selected).map_err(|error| qualification_dynamic(entry, label, error))?;
    let limit = i32::try_from(local_experts.min(selected))
        .map_err(|error| qualification_dynamic(entry, label, error))?;
    let values = (0..rows)
        .flat_map(|_| (0..k).map(|choice| if choice < limit { choice } else { -1 }))
        .collect::<Vec<_>>();
    semantic_i32(charges, &[rows, selected], &values, entry, label)
}

/// The routed entries at the model's routed geometry (they fix it
/// statically) with zero weights, so both forms leave the residual unchanged.
/// The route runs over the full expert range; the projections read distinct
/// experts `0..selected` per row where `reads` places them.
pub(super) fn qualify_routed(
    charges: &seismic::Charges,
    binding: RoutedBinding,
    kernels: &RoutedKernels,
    sublayer: SublayerRows,
    reads: &ExpertReads,
) -> Result<(), CatalogFailure> {
    let label = format!("{binding:?}");
    if kernels.rht.is_some() != binding.input_basis {
        return Err(qualification_dynamic(
            "target_routed",
            &label,
            "prepared routed RHT kernel disagrees with the binding's input basis",
        ));
    }
    let (h, e, local_e, k, s) = (
        binding.hidden,
        binding.experts,
        binding.local_experts,
        binding.selected,
        binding.shared,
    );
    let zeros = |element: Element, extents: &[u64]| {
        semantic_zeros(charges, element, extents, "target_routed", &label)
    };
    let gate = |record: &RecordTensors<Tensor>| {
        record
            .gate
            .clone()
            .ok_or_else(|| qualification_dynamic("target_routed", &label, "a fused routed record has no gate"))
    };
    let (records_gate, stacks_gate) = (gate(&reads.records)?, gate(&reads.stacks)?);
    let tier = reads.tier_records(&label)?;
    let tier_gate = gate(&tier)?;
    let norm = sublayer.norm(charges, binding.norm, h, "target_routed", &label)?;
    let router = zeros(binding.router, &[e, h])?;
    let shared_router = zeros(Element::f32(), &[h])?;
    let shared_gate = zeros(binding.shared_gate, &[s, h])?;
    let shared_up = zeros(binding.shared_up, &[s, h])?;
    let shared_down = zeros(binding.shared_down, &[h, s])?;
    let grouped_rows = VERIFY_ROWS * 2;
    for rows in [1, 2, grouped_rows] {
        // Each projection's kernel of the range these rows lie in.
        let at = seismic::Dim::from(rows);
        let width = sublayer.residual_width(h);
        let values = vec![1.0_f32; (rows * width) as usize];
        let residual = semantic_f32(charges, &[rows, width], &values, "target_routed", &label)?;
        let input = sublayer.input(charges, rows, h, "target_routed", &label)?;
        let inject = sublayer.inject(charges, rows, "target_routed", &label)?;
        let mut routes = zeros(Element::i32(), &[rows, k])?;
        let mut scores = zeros(Element::f32(), &[rows, k])?;
        let route = |routes: &mut Tensor, scores: &mut Tensor| {
            kernels
                .route
                .call(charges, routed_route::Args {
                    residual: &input,
                    norm: &norm,
                    router: &router,
                    shared_router: &shared_router,
                    routes,
                    scores,
                    eps: 1.0e-5,
                    normalize: 1,
                    expert_scale: &unit_scale(charges, &kernels.route, "ES", "routed_route", &label)?,
                })
                .map_err(|error| qualification_dynamic("routed_route", &label, error))
        };
        let (map, step) = (&reads.map, &reads.step);
        let result = if rows <= VERIFY_ROWS {
            let sources = reads.sources(charges, rows, k, &label)?;
            let decode_routes = if reads.decode_record.is_none()
                && matches!(kernels.decode, RoutedDecodeKernels::SharedRoute { .. })
            {
                distinct_routes_bounded(charges, rows, k, local_e, "target_routed", &label)?
            } else {
                distinct_routes(charges, rows, k, "target_routed", &label)?
            };
            let (expert_product, shared_product, coefficient) = match &kernels.decode {
                RoutedDecodeKernels::Expand(expand) => {
                    let expand = expand.for_rows(&at);
                    let routed = route(&mut routes, &mut scores)?;
                    let expanded = expand
                        .call(charges, routed_expand::Args {
                            normalized: &routed.r0,
                            routes: &decode_routes,
                            expert_gate: &records_gate,
                            expert_up: &reads.records.up,
                            shared_gate: &shared_gate,
                            shared_up: &shared_up,
                            gate_scale: &unit_scale_2d(charges, expand, "GS", "GR", "routed_expand", &label)?,
                            up_scale: &unit_scale_2d(charges, expand, "US", "UR", "routed_expand", &label)?,
                            shared_gate_scale: &unit_scale(charges, expand, "SGS", "routed_expand", &label)?,
                            shared_up_scale: &unit_scale(charges, expand, "SUS", "routed_expand", &label)?,
                            rht: &rht_mode_tag(charges, expand, "RHT", "routed_expand", &label)?,
                            srht: &rht_mode_tag(charges, expand, "SRHT", "routed_expand", &label)?,
                        })
                        .map_err(|error| qualification_dynamic("routed_expand", &label, error))?;
                    (expanded.r0, expanded.r1, routed.r1)
                }
                RoutedDecodeKernels::SharedRoute { route, choices } => {
                    let route = route.for_rows(&at);
                    let routed = route
                        .call(charges, routed_route_shared::Args {
                            residual: &input,
                            norm: &norm,
                            router: &router,
                            shared_router: &shared_router,
                            shared_gate: &shared_gate,
                            shared_up: &shared_up,
                            routes: &mut routes,
                            scores: &mut scores,
                            eps: 1.0e-5,
                            normalize: 1,
                            expert_scale: &unit_scale(charges, route, "ES", "routed_route_shared", &label)?,
                            shared_gate_scale: &unit_scale(charges, route, "SGS", "routed_route_shared", &label)?,
                            shared_up_scale: &unit_scale(charges, route, "SUS", "routed_route_shared", &label)?,
                            srht: &rht_mode_tag(charges, route, "SRHT", "routed_route_shared", &label)?,
                        })
                        .map_err(|error| {
                            qualification_dynamic("routed_route_shared", &label, error)
                        })?;
                    let choices = choices.for_rows(&at);
                    let rotated_input = match &kernels.rht {
                        Some(rht_kernel) if binding.expert_rht == 0 => {
                            let mut rotated = zeros(binding.activation, &[rows, h])?;
                            rht_kernel
                                .call(charges, magnitude_kernels::block_fwht_256::Args {
                                    input: &routed.r0,
                                    seed: 0,
                                    layer: 0,
                                    role: magnitude_kernels::constants::RHT_ROLE_UP as u32,
                                    block_offset: 0,
                                    result: &mut rotated,
                                })
                                .map_err(|error| {
                                    qualification_dynamic("block_fwht_256", &label, error)
                                })?;
                            Some(rotated)
                        }
                        _ => None,
                    };
                    let product = choices
                        .call(charges, routed_gate_up::Args {
                            normalized: rotated_input.as_ref().unwrap_or(&routed.r0),
                            routes: &decode_routes,
                            sources: &sources,
                            expert_gate: &records_gate,
                            expert_up: &reads.records.up,
                            tier_gate: &tier_gate,
                            tier_up: &tier.up,
                            activation: 0,
                            gate_scale: &unit_scale_2d(charges, choices, "GS", "GR", "routed_gate_up", &label)?,
                            up_scale: &unit_scale_2d(charges, choices, "US", "UR", "routed_gate_up", &label)?,
                            glu_limit: &glu_limit(charges, None, "routed_gate_up", &label)?,
                            rht: &rht_mode_tag(charges, choices, "RHT", "routed_gate_up", &label)?,
                        })
                        .map_err(|error| qualification_dynamic("routed_gate_up", &label, error))?
                        .value;
                    (product, routed.r2, routed.r1)
                }
            };
            let output_kernel = kernels.output.for_rows(&at);
            output_kernel
                .call(charges, routed_output::Args {
                    residual: &residual,
                    inject: &inject,
                    expert_product: &expert_product,
                    shared_product: &shared_product,
                    routes: &decode_routes,
                    sources: &sources,
                    scores: &scores,
                    coefficient: &coefficient,
                    expert_down: &reads.records.down,
                    tier_down: &tier.down,
                    down_scale: &unit_scale_2d(charges, output_kernel, "DS", "DR", "routed_output", &label)?,
                    shared_down: &shared_down,
                    operand_norm: &seismic::Tensor::from_host(charges, binding.norm, &[0], &[])
                        .map_err(|error| qualification_dynamic("routed_output", &label, error))?,
                    operand_epsilon: 0.0,
                    shared_down_scale: &unit_scale(charges, output_kernel, "SDS", "routed_output", &label)?,
                    rht: &rht_mode_tag(charges, output_kernel, "RHT", "routed_output", &label)?,
                    srht: &rht_mode_tag(charges, output_kernel, "SRHT", "routed_output", &label)?,
                })
                .map_err(|error| qualification_dynamic("routed_output", &label, error))?
                .value
        } else {
            let routed = route(&mut routes, &mut scores)?;
            let group_chosen =
                distinct_routes_bounded(charges, rows, k, local_e, "routed_group", &label)?;
            let blocks = grouped_blocks(rows, local_e, k)
                .map_err(|error| qualification_dynamic("routed_group", &label, error))?
                .fixed();
            let grouped = semantic_i32(charges, &[1], &[rows as i32], "routed_group", &label)?;
            let from_row = semantic_i32(charges, &[1], &[0], "routed_group", &label)?;
            let mut counts = zeros(Element::i32(), &[local_e])?;
            let mut order = zeros(Element::i32(), &[blocks, TILE_ROWS])?;
            let mut inverse = zeros(Element::i32(), &[rows, k])?;
            let mut block_experts = zeros(Element::i32(), &[blocks])?;
            let mut used = zeros(Element::i32(), &[1])?;
            kernels
                .group
                .call(charges, routed_group::Args {
                    first: &from_row,
                    rows: &grouped,
                    routes: &group_chosen,
                    counts: &mut counts,
                    order: &mut order,
                    inverse: &mut inverse,
                    blocks: &mut block_experts,
                    used: &mut used,
                })
                .map_err(|error| qualification_dynamic("routed_group", &label, error))?;
            let rotated_grouped = match &kernels.rht {
                Some(rht_kernel) => {
                    let mut rotated = zeros(binding.activation, &[rows, h])?;
                    rht_kernel
                        .call(charges, magnitude_kernels::block_fwht_256::Args {
                            input: &routed.r0,
                            seed: 0,
                            layer: 0,
                            role: magnitude_kernels::constants::RHT_ROLE_UP as u32,
                            block_offset: 0,
                            result: &mut rotated,
                        })
                        .map_err(|error| qualification_dynamic("block_fwht_256", &label, error))?;
                    Some(rotated)
                }
                None => None,
            };
            let experts = kernels
                .experts
                .for_rows(&at)
                .call(charges, routed_experts::Args {
                    first: &from_row,
                    rows: &grouped,
                    normalized: rotated_grouped.as_ref().unwrap_or(&routed.r0),
                    order: &order,
                    blocks: &block_experts,
                    used: &used,
                    expert_gate: &stacks_gate,
                    expert_up: &reads.stacks.up,
                    expert_down: &reads.stacks.down,
                    map,
                    step,
                    records_gate: &records_gate,
                    records_up: &reads.records.up,
                    records_down: &reads.records.down,
                    activation: 0,
                    gate_scale: &unit_scale_2d(charges, kernels.experts.for_rows(&at), "GS", "GR", "routed_experts", &label)?,
                    up_scale: &unit_scale_2d(charges, kernels.experts.for_rows(&at), "US", "UR", "routed_experts", &label)?,
                    down_scale: &unit_scale_2d(charges, kernels.experts.for_rows(&at), "DS", "DR", "routed_experts", &label)?,
                    glu_limit: &glu_limit(charges, None, "routed_experts", &label)?,
                    chunk_div: &chunk_div(charges, kernels.experts.for_rows(&at), "routed_experts", &label)?,
                    rht: &seismic::Tensor::from_host(
                        charges,
                        seismic::Element::i32(),
                        &[0, u64::from(binding.input_basis)],
                        &[],
                    )
                    .map_err(|error| qualification_dynamic("routed_experts", &label, error))?,
                    rht_seed: 0,
                    rht_layer: 0,
                })
                .map_err(|error| qualification_dynamic("routed_experts", &label, error))?
                .value;
            let combine_kernel = kernels.combine.for_rows(&at);
            combine_kernel
                .call(charges, routed_combine::Args {
                    residual: &residual,
                    inject: &inject,
                    expert_output: &experts,
                    inverse: &inverse,
                    scores: &scores,
                    normalized: &routed.r0,
                    coefficient: &routed.r1,
                    shared_gate: &shared_gate,
                    shared_up: &shared_up,
                    shared_down: &shared_down,
                    shared_gate_scale: &unit_scale(charges, combine_kernel, "SGS", "routed_combine", &label)?,
                    shared_up_scale: &unit_scale(charges, combine_kernel, "SUS", "routed_combine", &label)?,
                    shared_down_scale: &unit_scale(charges, combine_kernel, "SDS", "routed_combine", &label)?,
                    srht: &rht_mode_tag(charges, combine_kernel, "SRHT", "routed_combine", &label)?,
                    srht_down: &rht_mode_tag(charges, combine_kernel, "SRHTD", "routed_combine", &label)?,
                })
                .map_err(|error| qualification_dynamic("routed_combine", &label, error))?
                .value
        };
        require_f32_values(&result, &values, "qwen_routed", &label)?;
    }
    Ok(())
}

/// A parallel sublayer: its routed branch as a general routed sublayer, then
/// the dense branch over zero weights and `moe_tail` over zero branch
/// outputs, which leaves the residual unchanged.
fn qualify_parallel(
    charges: &seismic::Charges,
    binding: crate::ParallelBinding,
    kernels: &ParallelKernels,
    hidden_residual: &Tensor,
    hidden_values: &[f32],
) -> Result<(), CatalogFailure> {
    qualify_general_routed(
        charges,
        binding.routed,
        &kernels.routed,
        &ExpertReads::general(charges, binding.routed)?,
    )?;
    let label = format!("{binding:?}");
    let hidden = binding.hidden;
    let dense = binding.dense;
    let zeros = |element: Element, extents: &[u64], entry: &'static str| {
        semantic_zeros(charges, element, extents, entry, &label)
    };
    let features = dense.features;
    let out_rows = semantic_i32(charges, &[1], &[0], "dense_expand", &label)?;
    let product = kernels
        .expand
        .first()
        .call(charges, dense_expand::Args {
            residual: hidden_residual,
            norm: &zeros(dense.norm, &[hidden], "dense_expand")?,
            gate_weight: &zeros(dense.gate, &[features, hidden], "dense_expand")?,
            up_weight: &zeros(dense.up, &[features, hidden], "dense_expand")?,
            out_rows: &out_rows,
            eps: 1.0e-5,
            activation: 0,
            gate_scale: &unit_scale(charges, kernels.expand.first(), "GS", "dense_expand", &label)?,
            up_scale: &unit_scale(charges, kernels.expand.first(), "US", "dense_expand", &label)?,
            gate_bound: &any_row_bound(charges, kernels.expand.first(), "GB", "dense_expand", &label)?,
            up_bound: &any_row_bound(charges, kernels.expand.first(), "UB", "dense_expand", &label)?,
            glu_limit: &glu_limit(charges, dense.limit, "dense_expand", &label)?,
            rht: &rht_mode_tag(charges, kernels.expand.first(), "RHT", "dense_expand", &label)?,
        })
        .map_err(|error| qualification_dynamic("dense_expand", &label, error))?
        .value;
    let projected = kernels
        .down
        .first()
        .call(charges, project_rows::Args {
            source: &product,
            weight: &zeros(dense.down, &[hidden, features], "project_rows")?,
            weight_scale: &unit_scale(charges, kernels.down.first(), "WS", "project_rows", &label)?,
            weight_bound: &any_row_bound(charges, kernels.down.first(), "WB", "project_rows", &label)?,
            rht: &rht_mode_tag(charges, kernels.down.first(), "RHT", "project_rows", &label)?,
        })
        .map_err(|error| qualification_dynamic("project_rows", &label, error))?
        .value;
    let branch = zeros(Element::f32(), &[1, hidden], "moe_tail")?;
    let norm = zeros(binding.norm, &[hidden], "moe_tail")?;
    let result = kernels
        .tail
        .call(charges, moe_tail::Args {
            residual: hidden_residual,
            dense: &projected,
            routed: &branch,
            dense_norm: &norm,
            routed_norm: &norm,
            norm: &norm,
            epsilon: 1.0e-6,
            scale: 1.0,
        })
        .map_err(|error| qualification_dynamic("moe_tail", &label, error))?
        .value;
    require_f32_values(&result, hidden_values, "moe_tail", &label)
}

/// A general routed sublayer at the model's geometry with zero weights, at
/// one decode row and one grouped row class: each row chooses distinct
/// experts `0..selected`, read where `reads` places them, the shared expert
/// and latent projections are zero, so the residual comes back unchanged.
pub(super) fn qualify_general_routed(
    charges: &seismic::Charges,
    binding: crate::GeneralRoutedBinding,
    kernels: &GeneralRoutedKernels,
    reads: &ExpertReads,
) -> Result<(), CatalogFailure> {
    let label = format!("{binding:?}");
    let entry = "target_general_routed";
    let needs_rht = binding.shape.input_basis || binding.shared_uses_rht();
    if kernels.rht.is_some() != needs_rht {
        return Err(qualification_dynamic(
            entry,
            &label,
            "prepared general routed RHT kernel disagrees with the binding's input basis",
        ));
    }
    if let Some(rht_kernel) = &kernels.rht {
        let width = if binding.shape.input_basis {
            binding.shape.expert_hidden
        } else {
            binding.shape.hidden
        };
        let sample = semantic_zeros(charges, binding.activation, &[1, width], "block_fwht_256", &label)?;
        let mut rotated = semantic_zeros(charges, binding.activation, &[1, width], "block_fwht_256", &label)?;
        rht_kernel
            .call(charges, magnitude_kernels::block_fwht_256::Args {
                input: &sample,
                seed: 0,
                layer: 0,
                role: magnitude_kernels::constants::RHT_ROLE_UP as u32,
                block_offset: 0,
                result: &mut rotated,
            })
            .map_err(|error| qualification_dynamic("block_fwht_256", &label, error))?;
    }
    // Each dense entry's scale ports at their bound extents.
    let scale = |extent| semantic_ones(charges, Element::f32(), &[extent], entry, &label);
    let scales = binding.scales;
    let shape = binding.shape;
    let (h, e, local_e, k, x) = (
        shape.hidden,
        shape.experts,
        shape.local_experts,
        shape.selected,
        shape.expert_hidden,
    );
    let zeros =
        |element: Element, extents: &[u64]| semantic_zeros(charges, element, extents, entry, &label);
    macro_rules! failed {
        ($name:literal) => {
            |error| qualification_dynamic($name, &label, error)
        };
    }
    let norm = zeros(binding.norm, &[if binding.plain_input { 0 } else { h }])?;
    let select_norm = match binding.shortcut_norm {
        Some(shortcut_norm) => zeros(shortcut_norm, &[h])?,
        None => norm.clone(),
    };
    let router_norm = zeros(binding.router_norm, &[h])?;
    let router = zeros(binding.router, &[e, h])?;
    let bias = zeros(Element::f32(), &[e])?;
    // A gated entry's gate: the record's, or of an up-only record its up's.
    let gate = |record: &RecordTensors<Tensor>| record.gate.clone().unwrap_or_else(|| record.up.clone());
    let (records_gate, stacks_gate) = (gate(&reads.records), gate(&reads.stacks));
    let tier = reads.tier_records(&label)?;
    let tier_gate = gate(&tier);
    let (map, step) = (&reads.map, &reads.step);
    for rows in [1, VERIFY_ROWS * 2] {
        // Each projection's kernel of the range these rows lie in.
        let at = seismic::Dim::from(rows);
        let values = vec![1.0_f32; (rows * h) as usize];
        let residual = semantic_f32(charges, &[rows, h], &values, entry, &label)?;
        let out_rows = semantic_i32(
            charges,
            &[rows],
            &(0..rows as i32).collect::<Vec<_>>(),
            entry,
            &label,
        )?;
        let base = match (&kernels.shared, shape.shared, binding.shared) {
            (Some((expansion, output)), Some((s, expansion_shape)), Some((gate, up, down))) => {
                let up = zeros(up, &[s, h])?;
                let product = match (expansion, gate) {
                    (DenseExpansionKernel::Gated(kernel), Some(gate)) => {
                        let kernel = kernel.for_rows(&at);
                        kernel
                            .call(charges, dense_expand::Args {
                                residual: &residual,
                                norm: &norm,
                                gate_weight: &zeros(gate, &[s, h])?,
                                up_weight: &up,
                                out_rows: &out_rows,
                                eps: 1.0e-5,
                                activation: expansion_shape.activation,
                                gate_scale: &scale(scales.shared.gate)?,
                                up_scale: &scale(scales.shared.up)?,
                                gate_bound: &any_row_bound(charges, kernel, "GB", "dense_expand", &label)?,
                                up_bound: &any_row_bound(charges, kernel, "UB", "dense_expand", &label)?,
                                glu_limit: &glu_limit(charges, expansion_shape.limit, "dense_expand", &label)?,
                                rht: &rht_mode_tag(charges, kernel, "RHT", "dense_expand", &label)?,
                            })
                            .map_err(failed!("dense_expand"))?
                            .value
                    }
                    (DenseExpansionKernel::Plain(kernel), None) => {
                        kernel
                            .for_rows(&at)
                            .call(charges, dense_up::Args {
                                residual: &residual,
                                norm: &norm,
                                up_weight: &up,
                                out_rows: &out_rows,
                                eps: 1.0e-5,
                                activation: expansion_shape.activation,
                                up_scale: &scale(scales.shared.up)?,
                            })
                            .map_err(failed!("dense_up"))?
                            .value
                    }
                    _ => {
                        return Err(qualification_dynamic(
                            "dense_output",
                            &label,
                            "shared expert entries disagree with the binding",
                        ));
                    }
                };
                match (output, binding.shared_output_norm) {
                    (SublayerOutput::Residual(output), None) => {
                        let output = output.for_rows(&at);
                        let inject = zeros(Element::f32(), &[rows, u64::from(shape.shared_gate)])?;
                        output
                            .call(charges, dense_output::Args {
                                residual: &residual,
                                inject: &inject,
                                product: &product,
                                down_weight: &zeros(down, &[h, s])?,
                                out_rows: &out_rows,
                                down_scale: &scale(scales.shared.down)?,
                                down_bound: &any_row_bound(charges, output, "DB", "dense_output", &label)?,
                            })
                            .map_err(failed!("dense_output"))?
                            .value
                    }
                    (SublayerOutput::PostNorm(tail), Some(norm_elem)) => qualify_post_norm(
                        charges,
                        tail,
                        &residual,
                        &product,
                        &zeros(down, &[h, s])?,
                        norm_elem,
                        &label,
                    )?,
                    _ => {
                        return Err(qualification_dynamic(
                            "dense_output",
                            &label,
                            "shared expert output entries disagree with its output norm",
                        ));
                    }
                }
            }
            (None, None, None) => residual.clone(),
            _ => {
                return Err(qualification_dynamic(
                    "dense_output",
                    &label,
                    "shared expert entries disagree with the binding",
                ));
            }
        };
        let mut routes = zeros(Element::i32(), &[rows, k])?;
        let mut weights = zeros(Element::f32(), &[rows, k])?;
        let normalized = match &kernels.select {
            GeneralRoutedSelectKernel::Select(select) => {
                let mb = u64::from(shape.media_bias);
                select
                    .call(charges, routed_select::Args {
                        residual: &residual,
                        norm: &select_norm,
                        router_norm: &router_norm,
                        router: &router,
                        bias: &bias,
                        media_bias: &zeros(Element::f32(), &[mb * e])?,
                        media_mask: &zeros(Element::i32(), &[mb * rows])?,
                        expert_scale: &unit_scale(charges, select, "ES", "routed_select", &label)?,
                        routes: &mut routes,
                        weights: &mut weights,
                        epsilon: 1.0e-5,
                        score: shape.score,
                        normalization: shape.normalization,
                        normalization_epsilon: f32::from_bits(shape.normalization_epsilon),
                        scale: f32::from_bits(shape.scale),
                    })
                    .map_err(failed!("routed_select"))?
                    .value
            }
            GeneralRoutedSelectKernel::PlainRoute(route) => route
                .call(charges, routed_route::Args {
                    residual: &residual,
                    norm: &zeros(Element::f32(), &[0])?,
                    router: &router,
                    shared_router: &zeros(Element::f32(), &[h])?,
                    routes: &mut routes,
                    scores: &mut weights,
                    eps: 1.0e-5,
                    normalize: i32::from(shape.normalization != 0),
                    expert_scale: &unit_scale(charges, route, "ES", "routed_route", &label)?,
                })
                .map_err(failed!("routed_route"))?
                .r0,
        };
        let (input, sum_base) = match (&kernels.latent, binding.latent) {
            (Some((project, _)), Some((down, _))) => (
                project
                    .for_rows(&at)
                    .call(charges, project_rows::Args {
                        source: &normalized,
                        weight: &zeros(down, &[x, h])?,
                        weight_scale: &scale(scales.latent.0)?,
                        weight_bound: &any_row_bound(charges, project.for_rows(&at), "WB", "project_rows", &label)?,
                        rht: &rht_mode_tag(charges, project.for_rows(&at), "RHT", "project_rows", &label)?,
                    })
                    .map_err(failed!("project_rows"))?
                    .value,
                zeros(Element::f32(), &[rows, x])?,
            ),
            _ => (normalized, base.clone()),
        };
        let routed = if rows <= VERIFY_ROWS {
            let chosen = if reads.decode_record.is_none() {
                distinct_routes_bounded(charges, rows, k, local_e, entry, &label)?
            } else {
                distinct_routes(charges, rows, k, entry, &label)?
            };
            let sources = reads.sources(charges, rows, k, &label)?;
            let product = match &kernels.experts {
                ExpertKernels::Gated { decode, .. } => {
                    let decode = decode.for_rows(&at);
                    decode
                        .call(charges, routed_gate_up::Args {
                            normalized: &input,
                            routes: &chosen,
                            sources: &sources,
                            expert_gate: &records_gate,
                            expert_up: &reads.records.up,
                            tier_gate: &tier_gate,
                            tier_up: &tier.up,
                            activation: shape.experts_expansion.activation,
                            gate_scale: &unit_scale_2d(charges, decode, "GS", "GR", "routed_gate_up", &label)?,
                            up_scale: &unit_scale_2d(charges, decode, "US", "UR", "routed_gate_up", &label)?,
                            glu_limit: &glu_limit(charges, shape.experts_expansion.limit, "routed_gate_up", &label)?,
                            rht: &rht_mode_tag(charges, decode, "RHT", "routed_gate_up", &label)?,
                        })
                        .map_err(failed!("routed_gate_up"))?
                        .value
                }
                ExpertKernels::Plain { decode, .. } => {
                    let decode = decode.for_rows(&at);
                    decode
                        .call(charges, routed_up::Args {
                            normalized: &input,
                            routes: &chosen,
                            sources: &sources,
                            expert_up: &reads.records.up,
                            tier_up: &tier.up,
                            up_scale: &unit_scale_2d(charges, decode, "US", "UR", "routed_up", &label)?,
                            activation: shape.experts_expansion.activation,
                        })
                        .map_err(failed!("routed_up"))?
                        .value
                }
            };
            match (&kernels.expert_norm, binding.expert_output_norm) {
                (Some(expert_norm), Some(norm_elem)) => {
                    let project = expert_norm.project.for_rows(&at);
                    let mut published = zeros(binding.activation, &[rows, k, x])?;
                    let empty_routing = zeros(
                        Element::i32(),
                        &[0, magnitude_kernels::constants::ROUTING_WORDS(0)],
                    )?;
                    let step_words = zeros(Element::i32(), &[magnitude_kernels::constants::STEP_WORDS])?;
                    project
                        .call(charges, magnitude_kernels::routed_down_project::Args {
                            product: &product,
                            routes: &chosen,
                            sources: &sources,
                            expert_down: &reads.records.down,
                            tier_down: &tier.down,
                            down_scale: &unit_scale_2d(charges, project, "DS", "DR", "routed_down_project", &label)?,
                            routing: &empty_routing,
                            step: &step_words,
                            mode: 0,
                            published: &mut published,
                        })
                        .map_err(failed!("routed_down_project"))?;
                    let expert_norm_w = zeros(norm_elem, &[e, x])?;
                    expert_norm
                        .combine
                        .call(charges, magnitude_kernels::routed_down_norm_combine::Args {
                            base: &sum_base,
                            published: &published,
                            routes: &chosen,
                            weights: &weights,
                            norm: &expert_norm_w,
                            epsilon: 1.0e-5,
                        })
                        .map_err(failed!("routed_down_norm_combine"))?
                        .value
                }
                (None, None) => {
                    let down_kernel = kernels.down.for_rows(&at);
                    down_kernel
                        .call(charges, routed_down::Args {
                            base: &sum_base,
                            product: &product,
                            routes: &chosen,
                            sources: &sources,
                            weights: &weights,
                            expert_down: &reads.records.down,
                            tier_down: &tier.down,
                            down_scale: &unit_scale_2d(charges, down_kernel, "DS", "DR", "routed_down", &label)?,
                            policy: &semantic_i32(
                                charges,
                                &[magnitude_kernels::constants::POLICY_WORDS],
                                &[0; magnitude_kernels::constants::POLICY_WORDS as usize],
                                "routed_down",
                                &label,
                            )?,
                        })
                        .map_err(failed!("routed_down"))?
                        .value
                }
                _ => {
                    return Err(qualification_dynamic(
                        "routed_expert_norm",
                        &label,
                        "expert output norm entries disagree with the binding",
                    ));
                }
            }
        } else {
            let group_chosen =
                distinct_routes_bounded(charges, rows, k, local_e, "routed_group", &label)?;
            let blocks = grouped_blocks(rows, local_e, k).map_err(failed!("routed_group"))?.fixed();
            let grouped_rows = semantic_i32(charges, &[1], &[rows as i32], "routed_group", &label)?;
            let from_row = semantic_i32(charges, &[1], &[0], "routed_group", &label)?;
            let mut counts = zeros(Element::i32(), &[local_e])?;
            let mut order = zeros(Element::i32(), &[blocks, TILE_ROWS])?;
            let mut inverse = zeros(Element::i32(), &[rows, k])?;
            let mut block_experts = zeros(Element::i32(), &[blocks])?;
            let mut used = zeros(Element::i32(), &[1])?;
            kernels
                .group
                .call(charges, routed_group::Args {
                    first: &from_row,
                    rows: &grouped_rows,
                    routes: &group_chosen,
                    counts: &mut counts,
                    order: &mut order,
                    inverse: &mut inverse,
                    blocks: &mut block_experts,
                    used: &mut used,
                })
                .map_err(failed!("routed_group"))?;
            let expert_output = match &kernels.experts {
                ExpertKernels::Gated { grouped, .. } => {
                    let grouped = grouped.for_rows(&at);
                    let rht_enabled = shape.input_basis;
                    let rht_marker = seismic::Tensor::from_host(
                        charges,
                        seismic::Element::i32(),
                        &[0, u64::from(rht_enabled)],
                        &[],
                    )
                    .map_err(failed!("routed_experts"))?;
                    grouped
                        .call(charges, routed_experts::Args {
                            first: &from_row,
                            rows: &grouped_rows,
                            normalized: &input,
                            order: &order,
                            blocks: &block_experts,
                            used: &used,
                            expert_gate: &stacks_gate,
                            expert_up: &reads.stacks.up,
                            expert_down: &reads.stacks.down,
                            map,
                            step,
                            records_gate: &records_gate,
                            records_up: &reads.records.up,
                            records_down: &reads.records.down,
                            activation: shape.experts_expansion.activation,
                            gate_scale: &unit_scale_2d(charges, grouped, "GS", "GR", "routed_experts", &label)?,
                            up_scale: &unit_scale_2d(charges, grouped, "US", "UR", "routed_experts", &label)?,
                            down_scale: &unit_scale_2d(charges, grouped, "DS", "DR", "routed_experts", &label)?,
                            glu_limit: &glu_limit(charges, shape.experts_expansion.limit, "routed_experts", &label)?,
                            chunk_div: &chunk_div(charges, grouped, "routed_experts", &label)?,
                            rht: &rht_marker,
                            rht_seed: 0,
                            rht_layer: 0,
                        })
                        .map_err(failed!("routed_experts"))?
                        .value
                }
                ExpertKernels::Plain { grouped, .. } => {
                    let grouped = grouped.for_rows(&at);
                    let rht_enabled = shape.input_basis;
                    let rht_marker = seismic::Tensor::from_host(
                        charges,
                        seismic::Element::i32(),
                        &[0, u64::from(rht_enabled)],
                        &[],
                    )
                    .map_err(failed!("routed_experts_up rht marker"))?;
                    let (rht_seed, rht_layer) = (0u64, 0u32);
                    grouped
                        .call(charges, routed_experts_up::Args {
                            first: &from_row,
                            rows: &grouped_rows,
                            normalized: &input,
                            order: &order,
                            blocks: &block_experts,
                            used: &used,
                            expert_up: &reads.stacks.up,
                            expert_down: &reads.stacks.down,
                            map,
                            step,
                            records_up: &reads.records.up,
                            records_down: &reads.records.down,
                            up_scale: &unit_scale_2d(charges, grouped, "US", "UR", "routed_experts_up", &label)?,
                            down_scale: &unit_scale_2d(charges, grouped, "DS", "DR", "routed_experts_up", &label)?,
                            activation: shape.experts_expansion.activation,
                            chunk_div: &chunk_div(charges, grouped, "routed_experts_up", &label)?,
                            rht: &rht_marker,
                            rht_seed,
                            rht_layer,
                        })
                        .map_err(failed!("routed_experts_up"))?
                        .value
                }
            };
            let expert_output = match (&kernels.expert_norm, binding.expert_output_norm) {
                (Some(expert_norm), Some(norm_elem)) => {
                    let expert_norm_w = zeros(norm_elem, &[e, x])?;
                    let mut normed = zeros(binding.activation, expert_output.extents())?;
                    expert_norm
                        .norm
                        .call(charges, magnitude_kernels::routed_expert_norm::Args {
                            rows: &expert_output,
                            experts: &block_experts,
                            used: &used,
                            norm: &expert_norm_w,
                            map,
                            step,
                            epsilon: 1.0e-5,
                            result: &mut normed,
                        })
                        .map_err(failed!("routed_expert_norm"))?;
                    normed
                }
                (None, None) => expert_output,
                _ => {
                    return Err(qualification_dynamic(
                        "routed_expert_norm",
                        &label,
                        "expert output norm entries disagree with the binding",
                    ));
                }
            };
            kernels
                .scatter
                .call(charges, routed_scatter::Args {
                    base: &sum_base,
                    expert_output: &expert_output,
                    inverse: &inverse,
                    weights: &weights,
                })
                .map_err(failed!("routed_scatter"))?
                .value
        };
        let result = match (&kernels.latent, binding.latent) {
            (Some((_, up_kernel)), Some((_, up))) => {
                let product = match (&kernels.latent_norm, binding.latent_norm) {
                    (Some(norm_kernel), Some(norm_elem)) => {
                        let latent_norm_w = zeros(norm_elem, &[x])?;
                        let reshaped = routed
                            .reshape(&[rows, 1, x])
                            .map_err(failed!("readout_features_rows"))?;
                        norm_kernel
                            .call(charges, readout_features_rows::Args {
                                hidden: &reshaped,
                                norm: &latent_norm_w,
                                out_rows: &out_rows,
                                epsilon: 1.0e-5,
                            })
                            .map_err(failed!("readout_features_rows"))?
                            .value
                    }
                    (None, None) => routed,
                    _ => {
                        return Err(qualification_dynamic(
                            "readout_features_rows",
                            &label,
                            "latent norm entries disagree with the binding",
                        ));
                    }
                };
                let up_kernel = up_kernel.for_rows(&at);
                let inject = zeros(Element::f32(), &[rows, 0])?;
                up_kernel
                    .call(charges, dense_output::Args {
                        residual: &base,
                        inject: &inject,
                        product: &product,
                        down_weight: &zeros(up, &[h, x])?,
                        out_rows: &out_rows,
                        down_scale: &scale(scales.latent.1)?,
                        down_bound: &any_row_bound(charges, up_kernel, "DB", "dense_output", &label)?,
                    })
                    .map_err(failed!("dense_output"))?
                    .value
            }
            _ => routed,
        };
        let (result, expected) = match (&kernels.tail, binding.tail) {
            (None, SublayerTail::Residual) => (result, values),
            (Some(GeneralRoutedTailKernel::PostNorm(tail_kernel)), SublayerTail::PostNorm { norm, .. }) => {
                let tail_norm = zeros(norm, &[h])?;
                let combined = tail_kernel
                    .call(charges, post_norm_residual::Args {
                        residual: &residual,
                        projected: &result,
                        norm: &tail_norm,
                        out_rows: &out_rows,
                        epsilon: 1.0e-8,
                        scale: 1.0,
                    })
                    .map_err(failed!("post_norm_residual"))?
                    .value;
                (combined, values)
            }
            (
                Some(GeneralRoutedTailKernel::GatedPostNorm(tail_kernel)),
                SublayerTail::GatedPostNorm { norm, gate },
            ) => {
                let tail_norm = zeros(norm, &[h])?;
                let tail_gate = semantic_ones(charges, gate, &[h], "gated_post_norm_residual", &label)?;
                let combined = tail_kernel
                    .call(charges, magnitude_kernels::gated_post_norm_residual::Args {
                        residual: &residual,
                        projected: &result,
                        norm: &tail_norm,
                        gate: &tail_gate,
                        out_rows: &out_rows,
                        epsilon: 1.0e-8,
                    })
                    .map_err(failed!("gated_post_norm_residual"))?
                    .value;
                (combined, values)
            }
            _ => {
                return Err(qualification_dynamic(
                    "post_norm_residual",
                    &label,
                    "general routed tail entries disagree with the binding's tail",
                ));
            }
        };
        require_f32_values(&result, &expected, "routed_down", &label)?;
    }
    Ok(())
}

/// One row of a short-convolution layer at the model's geometry over a
/// two-bank window arena: bank 0 is the zero seed the row reads, bank 1 its
/// successor. Zero weights leave the residual unchanged.
fn qualify_short_conv(
    charges: &seismic::Charges,
    kernels: &ShortConvKernels,
    binding: crate::ShortConvBinding,
    hidden_residual: &Tensor,
    hidden_values: &[f32],
) -> Result<(), CatalogFailure> {
    let label = format!("{binding:?}");
    let entry = "target_short_conv";
    let shape = binding.shape;
    let zeros = |element, extents: &[u64]| semantic_zeros(charges, element, extents, entry, &label);
    let norm = zeros(binding.norm, &[shape.hidden])?;
    let input_gate = zeros(binding.input_gate, &[shape.channels, shape.hidden])?;
    let output_gate = zeros(binding.output_gate, &[shape.channels, shape.hidden])?;
    let value = zeros(binding.value, &[shape.channels, shape.hidden])?;
    let convolution = zeros(Element::f32(), &[shape.channels, shape.convolution_width])?;
    let output = zeros(binding.output, &[shape.hidden, shape.channels])?;
    let segments = semantic_i32(charges, &[2, 2], &[0, 1, 1, 1], entry, &label)?;
    let stop = semantic_i32(charges, &[1], &[1], entry, &label)?;
    let previous_bank = semantic_i32(charges, &[1], &[0], entry, &label)?;
    let previous_tape = semantic_i32(charges, &[1], &[0], entry, &label)?;
    let following_bank = semantic_i32(charges, &[1], &[1], entry, &label)?;
    // One tape row, the least a bank holds.
    let (regions, _banks) = zeroed_slab(
        charges,
        &[seismic::SlabRegion {
            element: Element::f32(),
            row_shape: vec![shape.convolution_width, shape.channels],
        }],
        entry,
        &label,
    )?;
    let [mut window] = regions;
    let projection = kernels
        .project
        .first()
        .call(charges, short_conv_project::Args {
            residual: hidden_residual,
            norm: &norm,
            b_weight: &input_gate,
            c_weight: &output_gate,
            x_weight: &value,
            eps: 1.0e-5,
            b_scale: &unit_scale(charges, kernels.project.first(), "BS", entry, &label)?,
            c_scale: &unit_scale(charges, kernels.project.first(), "CS", entry, &label)?,
            x_scale: &unit_scale(charges, kernels.project.first(), "XS", entry, &label)?,
        })
        .map_err(|error| qualification_dynamic("short_conv_project", &label, error))?
        .value;
    let gated = kernels
        .rows
        .call(charges, short_conv_rows::Args {
            projection: &projection,
            convolution: &convolution,
            segments: &segments,
            stop: &stop,
            previous_bank: &previous_bank,
            previous_tape: &previous_tape,
            following_bank: &following_bank,
            window: &mut window,
            slab_banks: 2,
        })
        .map_err(|error| qualification_dynamic("short_conv_rows", &label, error))?
        .value;
    let result = match (&kernels.output, binding.tail) {
        (SublayerOutput::Residual(output_kernel), SublayerTail::Residual) => {
            let no_rht = semantic_i32(charges, &[0, 0], &[], "attention_output", &label)?;
            output_kernel
                .first()
                .call(charges, attention_output::Args {
                    hidden: hidden_residual,
                    inject: &semantic_zeros(charges, Element::f32(), &[1, 0], "attention_output", &label)?,
                    gated: &gated
                        .reshape(&[1, 1, shape.channels])
                        .map_err(|error| qualification_dynamic("short_conv_rows", &label, error))?,
                    output_weight: &output,
                    unrounded: 0,
                    output_scale: &unit_scale(charges, output_kernel.first(), "OS", "attention_output", &label)?,
                    output_bound: &any_row_bound(charges, output_kernel.first(), "OB", "attention_output", &label)?,
                    rht: &no_rht,
                })
                .map_err(|error| qualification_dynamic("attention_output", &label, error))?
                .value
        }
        (SublayerOutput::PostNorm(tail), SublayerTail::PostNorm { norm, .. }) => {
            qualify_post_norm(charges, tail, hidden_residual, &gated, &output, norm, &label)?
        }
        (SublayerOutput::GatedPostNorm(tail), SublayerTail::GatedPostNorm { norm, gate }) => {
            qualify_gated_post_norm(
                charges,
                tail,
                hidden_residual,
                &gated,
                &output,
                norm,
                gate,
                &label,
            )?
        }
        _ => {
            return Err(qualification_dynamic(
                "attention_output",
                &label,
                "short convolution output entries disagree with the binding's tail",
            ));
        }
    };
    require_f32_values(&result, hidden_values, "attention_output", &label)
}

/// One row of a state-space layer at the model's geometry (the entries fix
/// it statically) over a two-bank arena: bank 0 is the zero seed the advance
/// reads, bank 1 its successor. Zero weights leave the residual unchanged.
fn qualify_state_space(
    charges: &seismic::Charges,
    kernels: &StateSpaceKernels,
    binding: crate::StateSpaceBinding,
    hidden_residual: &Tensor,
    hidden_values: &[f32],
) -> Result<(), CatalogFailure> {
    let label = format!("{binding:?}");
    let entry = "target_state_space";
    let shape = binding.shape;
    let zeros = |element, extents: &[u64]| semantic_zeros(charges, element, extents, entry, &label);
    let f32 = Element::f32();
    // A unit accumulator scale of the port's extent (absent at 0).
    let scale = |extent| semantic_ones(charges, f32, &[extent], entry, &label);
    let norm = zeros(binding.norm, &[shape.hidden])?;
    let projection_weight = zeros(
        binding.projection,
        &[shape.projection_width(), shape.hidden],
    )?;
    let empty = projection_weight
        .slice_leading(0, 0)
        .map_err(|error| qualification_dynamic(entry, &label, error))?;
    let convolution = zeros(f32, &[shape.channels(), shape.convolution_width])?;
    let convolution_bias = zeros(f32, &[shape.channels()])?;
    let rate = zeros(f32, &[shape.heads])?;
    let time_bias = zeros(f32, &[shape.heads])?;
    let skip = zeros(f32, &[shape.heads])?;
    let state_norm = zeros(
        f32,
        &[shape.norm_groups(), shape.norm_heads, shape.head_width],
    )?;
    let output = zeros(binding.output, &[shape.hidden, shape.inner()])?;
    let segments = semantic_i32(charges, &[2, 2], &[0, 1, 1, 1], entry, &label)?;
    let stop = semantic_i32(charges, &[1], &[1], entry, &label)?;
    let previous_bank = semantic_i32(charges, &[1], &[0], entry, &label)?;
    let previous_tape = semantic_i32(charges, &[1], &[0], entry, &label)?;
    let following_bank = semantic_i32(charges, &[1], &[1], entry, &label)?;
    // One tape row, the least a bank holds.
    let (regions, _banks) = zeroed_slab(
        charges,
        &[
            seismic::SlabRegion {
                element: binding.activation,
                row_shape: vec![shape.convolution_width, shape.channels()],
            },
            seismic::SlabRegion {
                element: f32,
                row_shape: vec![shape.heads, shape.head_width, shape.state],
            },
            seismic::SlabRegion {
                element: f32,
                row_shape: vec![1, shape.tape_width()],
            },
        ],
        entry,
        &label,
    )?;
    let [mut window, mut state, mut tape] = regions;
    let no_rht = semantic_i32(charges, &[0, 0], &[], entry, &label)?;
    let projection = kernels
        .project
        .first()
        .call(charges, attention_project::Args {
            hidden: hidden_residual,
            input_norm: &norm,
            query_weight: &projection_weight,
            gate_weight: &empty,
            key_weight: &empty,
            value_weight: &empty,
            indexer_query_weight: &empty,
            indexer_key_weight: &empty,
            epsilon: 1.0e-5,
            project_mode: 0,
            query_scale: &scale(binding.scales.projection)?,
            gate_scale: &scale(0)?,
            key_scale: &scale(0)?,
            value_scale: &scale(0)?,
            query_bound: &any_row_bound(charges, kernels.project.first(), "QB", "attention_project", &label)?,
            gate_bound: &any_row_bound(charges, kernels.project.first(), "GB", "attention_project", &label)?,
            key_bound: &any_row_bound(charges, kernels.project.first(), "KB", "attention_project", &label)?,
            value_bound: &any_row_bound(charges, kernels.project.first(), "VB", "attention_project", &label)?,
            indexer_query_bound: &any_row_bound(charges, kernels.project.first(), "IQB", "attention_project", &label)?,
            indexer_key_bound: &any_row_bound(charges, kernels.project.first(), "IKB", "attention_project", &label)?,
            rht: &no_rht,
        })
        .map_err(|error| qualification_dynamic("attention_project", &label, error))?
        .r0;
    macro_rules! advance {
        ($module:ident, $kernel:expr) => {
            $kernel
                .call(charges, $module::Args {
                    projection: &projection,
                    convolution: &convolution,
                    convolution_bias: &convolution_bias,
                    rate: &rate,
                    time_bias: &time_bias,
                    skip: &skip,
                    segments: &segments,
                    stop: &stop,
                    previous_bank: &previous_bank,
                    previous_tape: &previous_tape,
                    following_bank: &following_bank,
                    window: &mut window,
                    state: &mut state,
                    tape: &mut tape,
                    slab_banks: 2,
                })
                .map_err(|error| qualification_dynamic(stringify!($module), &label, error))?
                .value
        };
    }
    let mixed = advance!(state_space_step, kernels.step);
    advance!(state_space_chunk, kernels.chunk);
    let gated = kernels
        .gate
        .call(charges, state_space_gate::Args {
            mixed: &mixed,
            projection: &projection,
            state_norm: &state_norm,
            epsilon: 1.0e-5,
        })
        .map_err(|error| qualification_dynamic("state_space_gate", &label, error))?
        .value;
    let result = kernels
        .output
        .first()
        .call(charges, attention_output::Args {
            hidden: hidden_residual,
            inject: &semantic_zeros(charges, Element::f32(), &[1, 0], "attention_output", &label)?,
            gated: &gated,
            output_weight: &output,
            unrounded: 0,
            output_scale: &scale(binding.scales.output)?,
            output_bound: &any_row_bound(charges, kernels.output.first(), "OB", "attention_output", &label)?,
            rht: &no_rht,
        })
        .map_err(|error| qualification_dynamic("attention_output", &label, error))?
        .value;
    require_f32_values(&result, hidden_values, "attention_output", &label)
}

impl QualificationView<'_> {
    /// The per-layer entry over zero weights and table rows writes zero
    /// per-layer rows; a per-layer input sublayer over zero weights leaves
    /// the residual unchanged.
    fn qualify_per_layer(
        &self,
        charges: &seismic::Charges,
        hidden_residual: &Tensor,
        hidden_values: &[f32],
    ) -> Result<(), CatalogFailure> {
        let hidden = self.geometry.hidden;
        if let (Some(binding), Some(kernels), Some(entry)) = (
            self.plan.target().per_layer(),
            &self.programs.target.per_layer,
            &self.geometry.entry.per_layer,
        ) {
            let label = format!("{binding:?}");
            let channels = binding.layers * binding.width;
            let embedded = semantic_f32(
                charges,
                &[1, 1, hidden],
                hidden_values,
                "per_layer_entry",
                &label,
            )?;
            let rounded = kernels
                .round
                .call(charges, import_dense::Args { source: &embedded })
                .map_err(|error| qualification_dynamic("import_dense", &label, error))?
                .value;
            let projection = semantic_zeros(
                charges,
                binding.projection,
                &[channels, hidden],
                "per_layer_entry",
                &label,
            )?;
            let projected = kernels
                .project
                .first()
                .call(charges, project_rows::Args {
                    source: &rounded
                        .reshape(&[1, hidden])
                        .map_err(|error| qualification_dynamic("project_rows", &label, error))?,
                    weight: &projection,
                    weight_scale: &unit_scale(charges, kernels.project.first(), "WS", "project_rows", &label)?,
                    weight_bound: &any_row_bound(charges, kernels.project.first(), "WB", "project_rows", &label)?,
                    rht: &rht_mode_tag(charges, kernels.project.first(), "RHT", "project_rows", &label)?,
                })
                .map_err(|error| qualification_dynamic("project_rows", &label, error))?
                .value;
            let source = semantic_zeros(
                charges,
                binding.table_source,
                &[1, 1, channels],
                "per_layer_entry",
                &label,
            )?;
            let table = match &kernels.table {
                TableConversion::Dense(kernel) => {
                    kernel
                        .call(charges, import_dense::Args { source: &source })
                        .map_err(|error| qualification_dynamic("import_dense", &label, error))?
                        .value
                }
                TableConversion::Repack(kernel) => {
                    kernel
                        .call(charges, repack_weight::Args { source: &source })
                        .map_err(|error| qualification_dynamic("repack_weight", &label, error))?
                        .value
                }
            };
            let norm = semantic_zeros(
                charges,
                binding.norm,
                &[binding.width],
                "per_layer_inputs",
                &label,
            )?;
            let combined = kernels
                .inputs
                .call(charges, per_layer_inputs::Args {
                    gathered: &table.reshape(&[1, channels]).map_err(|error| {
                        qualification_dynamic("per_layer_inputs", &label, error)
                    })?,
                    projected: &projected,
                    norm: &norm,
                    epsilon: entry.projection_norm.epsilon as f32,
                    gathered_scale: entry.table_scale as f32,
                    projected_scale: entry.projection_scale as f32,
                    scale: entry.combine_scale as f32,
                })
                .map_err(|error| qualification_dynamic("per_layer_inputs", &label, error))?
                .value;
            require_f32_values(
                &combined,
                &vec![0.0; channels as usize],
                "per_layer_inputs",
                &label,
            )?;
        }

        let mut qualified = std::collections::HashSet::new();
        for (slot, attested) in self
            .plan
            .target()
            .blocks()
            .iter()
            .zip(&self.programs.target.blocks)
        {
            let (Some(binding), Some(kernels)) = (slot.per_layer(), &attested.per_layer) else {
                continue;
            };
            if !qualified.insert(binding) {
                continue;
            }
            let label = format!("{binding:?}");
            let SublayerTail::PostNorm { norm, .. } = binding.tail else {
                return Err(qualification_dynamic(
                    "per_layer_gate",
                    &label,
                    "a per-layer input sublayer ends in a post-norm tail",
                ));
            };
            let (layers, width) = (binding.layers, binding.width);
            let gate = semantic_zeros(
                charges,
                binding.gate,
                &[width, hidden],
                "per_layer_gate",
                &label,
            )?;
            let inputs = semantic_zeros(
                charges,
                Element::f32(),
                &[1, layers, width],
                "per_layer_gate",
                &label,
            )?;
            let gated = kernels
                .gate
                .first()
                .call(charges, per_layer_gate::Args {
                    hidden: hidden_residual,
                    gate_weight: &gate,
                    inputs: &inputs,
                    layer: 0,
                    activation: 1,
                    gate_scale: &unit_scale(charges, kernels.gate.first(), "GS", "per_layer_gate", &label)?,
                })
                .map_err(|error| qualification_dynamic("per_layer_gate", &label, error))?
                .value;
            let projection = semantic_zeros(
                charges,
                binding.projection,
                &[hidden, width],
                "per_layer_gate",
                &label,
            )?;
            let result = qualify_post_norm(
                charges,
                &kernels.output,
                hidden_residual,
                &gated,
                &projection,
                norm,
                &label,
            )?;
            require_f32_values(&result, hidden_values, "per_layer_gate", &label)?;
        }
        Ok(())
    }
}

/// A progressive head's levels and full exact pass over zero planes of
/// `[vocabulary, hidden]`: every logit of every level is zero, every row
/// reaches the zero threshold, and the exact level keeps them.
#[allow(clippy::too_many_arguments)]
pub(super) fn qualify_progressive(
    charges: &seismic::Charges,
    kernels: &ProgressiveReadoutKernels,
    form: crate::operators::InputForm,
    hidden_residual: &Tensor,
    norm: &Tensor,
    out_rows: &Tensor,
    (vocabulary, hidden): (u64, u64),
    context: &'static str,
    label: &str,
) -> Result<(), CatalogFailure> {
    let label = label.to_owned();
    let partials = readout_parts(
        hidden_residual,
        form,
        hidden,
        "readout_top_rows",
        &label,
    )?;
    let hidden_residual = &partials;
    let depth = kernels.depth;
    let plane = |plane: ProgressivePlane| {
        semantic_zeros(
            charges,
            crate::progressive::element(plane),
            &plane.shape(vocabulary, hidden, depth),
            context,
            &label,
        )
    };
    let top = plane(ProgressivePlane::Top)?;
    let bit3 = plane(ProgressivePlane::Next)?;
    let rest = plane(ProgressivePlane::Rest)?;
    let scales = plane(ProgressivePlane::Scales)?;
    let radius = plane(ProgressivePlane::Radius)?;
    let draws = semantic_zeros(charges, Element::u32(), &[1, 6], context, &label)?;
    let temperature = semantic_ones(charges, Element::f32(), &[1], context, &label)?;
    let mask = semantic_zeros(
        charges,
        Element::u32(),
        &[1, vocabulary.div_ceil(32)],
        context,
        &label,
    )?;
    let constrained = semantic_i32(charges, &[1], &[0], context, &label)?;
    let first = kernels
        .top
        .call(charges, readout_top_rows::Args {
            softcap: 0.0,
            hidden: hidden_residual,
            norm,
            top: &top,
            bit3: &bit3,
            rest: &rest,
            scales: &scales,
            radius: &radius,
            out_rows,
            draws: &draws,
            temperature: &temperature,
            mask: &mask,
            constrained: &constrained,
            epsilon: 1.0e-5,
        })
        .map_err(|error| qualification_dynamic("readout_top_rows", &label, error))?;
    require_zero_result(&first.r0, "readout_top_rows", &label)?;
    let second = kernels
        .refine
        .call(charges, readout_refine_rows::Args {
            softcap: 0.0,
            features: &first.r2,
            top: &top,
            bit3: &bit3,
            rest: &rest,
            scales: &scales,
            radius: &radius,
            coarse: &first.r0,
            floor: &first.r1,
            length: &first.r3,
            draws: &draws,
            temperature: &temperature,
            mask: &mask,
            constrained: &constrained,
        })
        .map_err(|error| qualification_dynamic("readout_refine_rows", &label, error))?;
    require_zero_result(&second.r0, "readout_refine_rows", &label)?;
    let exact = kernels
        .exact
        .call(charges, readout_exact_rows::Args {
            softcap: 0.0,
            features: &first.r2,
            top: &top,
            bit3: &bit3,
            rest: &rest,
            scales: &scales,
            radius: &radius,
            fine: &second.r0,
            floor: &second.r1,
            length: &first.r3,
            draws: &draws,
            temperature: &temperature,
            mask: &mask,
            constrained: &constrained,
        })
        .map_err(|error| qualification_dynamic("readout_exact_rows", &label, error))?
        .value;
    require_zero_result(&exact, "readout_exact_rows", &label)?;
    let planes = kernels
        .planes
        .call(charges, readout_planes_rows::Args {
            softcap: 0.0,
            hidden: hidden_residual,
            norm,
            top: &top,
            bit3: &bit3,
            rest: &rest,
            scales: &scales,
            out_rows,
            epsilon: 1.0e-5,
        })
        .map_err(|error| qualification_dynamic("readout_planes_rows", &label, error))?
        .value;
    require_zero_result(&planes, "readout_planes_rows", &label)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Expansion, GeneralRoutedShape};
    use seismic::{BackendName, Device, Element};

    fn every_row<E: seismic::Entry>(kernel: seismic::NativeKernel<E>) -> RangedKernels<E> {
        RangedKernels::new(vec![(crate::native::tuning::ranged::EVERY_ROW, kernel)])
    }

    fn prepare<E: seismic::Entry>(
        device: &Device,
        entry: seismic::BoundEntry<E>,
        values: &[(&str, u64)],
        params: &[(&str, u64)],
    ) -> seismic::NativeKernel<E> {
        let implementation = entry.offered(device).unwrap().unwrap();
        let statics = implementation.statics.iter().fold(seismic::NativeSpecialization::new(), |statics, name| {
            let (_, value) = values
                .iter()
                .find(|(candidate, _)| *candidate == name.as_str())
                .unwrap_or_else(|| panic!("{} declares {name}", E::NAME));
            statics.with_static(name.clone(), *value)
        });
        let spec = params
            .iter()
            .fold(implementation.default_specialization(&statics).unwrap(), |spec, (name, value)| {
                spec.with_param(*name, *value)
            });
        entry.prepare(device, &spec).unwrap()
    }

    /// Gathered decode qualification with more selected experts per row than
    /// `VERIFY_ROWS` (e.g. Nemotron 3.5 Super's K=22 > 8) must pass distinct
    /// experts per row so `routed::record_choices` never traps on duplicate
    /// `(expert, record)` entries.
    #[test]
    fn gathered_routed_qualification_handles_selected_above_verify_rows() {
        let devices = seismic::Devices::discover(&[]).unwrap();
        if !crate::test_support::available(&devices, BackendName::Cuda) {
            return;
        }
        let device = crate::test_support::open_backend(&devices, BackendName::Cuda).unwrap();
        let charges = seismic::Charges::tally(&device);
        let (bf16, f32) = (Element::bf16(), Element::f32());
        const HIDDEN: u64 = 256;
        const FEATURES: u64 = 128;
        const SHARED: u64 = 128;
        const EXPERTS: u64 = 32;
        const SELECTED: u64 = VERIFY_ROWS + 2;
        let statics = [
            ("H", HIDDEN),
            ("PT", 1),
            ("NM", HIDDEN),
            ("E", EXPERTS),
            ("K", SELECTED),
            ("F", FEATURES),
            ("S", SHARED),
            ("T", TILE_ROWS),
            ("ES", 0),
            ("GS", 0),
            ("GR", 0),
            ("US", 0),
            ("UR", 0),
            ("DS", 0),
            ("DR", 0),
            ("LB", 0),
            ("CD", 1),
            ("RHT", 0),
            ("SRHT", 0),
            ("SRHTD", 0),
            ("SGS", 0),
            ("SUS", 0),
            ("SDS", 0),
            ("SN", 1),
            ("IN", 0),
            ("MB", 0),
        ];

        // General routed up-only with `routed_up` in GATHERED=1 form.
        let general_binding = crate::GeneralRoutedBinding {
            shape: GeneralRoutedShape {
                hidden: HIDDEN,
                experts: EXPERTS,
                local_experts: EXPERTS,
                selected: SELECTED,
                intermediate: FEATURES,
                expert_hidden: HIDDEN,
                latent: false,
                experts_expansion: Expansion { gated: false, activation: 2, limit: None },
                shared: None,
                shared_gate: false,
                score: 1,
                normalization: 1,
                normalization_epsilon: 0,
                scale: 1.0_f32.to_bits(),
                bias: false,
                media_bias: false,
                expert_scale: false,
                router_norm: false,
                shared_output_norm_epsilon: None,
                expert_output_norm_epsilon: None,
                latent_norm_epsilon: None,
                shortcut_norm_epsilon: None,
                input_basis: false,
            },
            norm: bf16,
            plain_input: false,
            shortcut_norm: None,
            router_norm: bf16,
            router: bf16,
            expert_gate: None,
            expert_up: bf16,
            expert_down: bf16,
            latent: None,
            latent_norm: None,
            shared: None,
            shared_input_basis: None,
            shared_output_norm: None,
            expert_output_norm: None,
            tail: crate::SublayerTail::Residual,
            activation: bf16,
            scales: Default::default(),
        };
        let general_kernels = GeneralRoutedKernels {
            select: GeneralRoutedSelectKernel::Select(prepare(&device, routed_select::native_entry_with(routed_select::Elements { NW: bf16, RNW: bf16, RW: bf16, A: bf16 }), &statics, &[])),
            experts: ExpertKernels::Plain {
                decode: every_row(prepare(
                    &device,
                    routed_up::native_entry_with(routed_up::Elements { EUW: bf16, A: bf16 }),
                    &statics,
                    &[("GATHERED", 1)],
                )),
                grouped: every_row(prepare(
                    &device,
                    routed_experts_up::native_entry_with(routed_experts_up::Elements { A: bf16, EUW: bf16, EDW: bf16 }),
                    &statics,
                    &[],
                )),
            },
            down: every_row(prepare(&device, routed_down::native_entry_with(routed_down::Elements { EDW: bf16, A: bf16, R: f32 }), &statics, &[])),
            group: prepare(&device, routed_group::native_entry(), &statics, &[]),
            scatter: prepare(&device, routed_scatter::native_entry_with(routed_scatter::Elements { A: bf16, R: f32 }), &statics, &[]),
            shared: None,
            latent: None,
            latent_norm: None,
            expert_norm: None,
            rht: None,
            shared_rht: None,
            shared_gate: None,
            tail: None,
        };
        let reads = ExpertReads::general(&charges, general_binding).unwrap();
        qualify_general_routed(&charges, general_binding, &general_kernels, &reads).unwrap();

        // Fused routed with `routed_expand` (defaults to GATHERED=1 on CUDA).
        let fused_binding = RoutedBinding {
            hidden: HIDDEN,
            experts: EXPERTS,
            local_experts: EXPERTS,
            selected: SELECTED,
            features: FEATURES,
            shared: SHARED,
            normalize_selected: true,
            norm: bf16,
            router: bf16,
            expert_gate: bf16,
            expert_up: bf16,
            expert_down: bf16,
            shared_gate: bf16,
            shared_up: bf16,
            shared_down: bf16,
            activation: bf16,
            scales: Default::default(),
            shared_scales: [0; 3],
            input_basis: false,
            expert_rht: 0,
            shared_rht_up: 0,
            shared_rht_down: 0,
        };
        let fused_kernels = RoutedKernels {
            route: prepare(&device, routed_route::native_entry_with(routed_route::Elements { NW: bf16, RW: bf16, SRW: f32, A: bf16 }), &statics, &[]),
            decode: RoutedDecodeKernels::Expand(every_row(prepare(
                &device,
                routed_expand::native_entry_with(routed_expand::Elements {
                    EGW: bf16,
                    EUW: bf16,
                    SGW: bf16,
                    SUW: bf16,
                    A: bf16,
                }),
                &statics,
                &[("GATHERED", 1)],
            ))),
            output: every_row(prepare(
                &device,
                routed_output::native_entry_with(routed_output::Elements { EDW: bf16, SDW: bf16, A: bf16, NW: bf16 }),
                &statics,
                &[],
            )),
            operand_norm: bf16,
            group: prepare(&device, routed_group::native_entry(), &statics, &[]),
            experts: every_row(prepare(
                &device,
                routed_experts::native_entry_with(routed_experts::Elements { EGW: bf16, EUW: bf16, EDW: bf16, A: bf16 }),
                &statics,
                &[],
            )),
            combine: every_row(prepare(
                &device,
                routed_combine::native_entry_with(routed_combine::Elements { SGW: bf16, SUW: bf16, SDW: bf16, A: bf16 }),
                &statics,
                &[],
            )),
            rht: None,
        };
        let reads = ExpertReads::routed(&charges, fused_binding).unwrap();
        qualify_routed(&charges, fused_binding, &fused_kernels, SublayerRows::SINGLE, &reads).unwrap();
    }

    /// GLM-5.3-Flash UD-IQ2_XXS general routed qualification (`H=4096, E=288,
    /// K=8, F=2048, shared=2048 gated limit=10.0, score=1, norm=2, bias=true`,
    /// BF16 router/norm/activation, packed shared and expert weights).
    #[test]
    fn glm53_flash_general_routed_qualification() {
        let devices = seismic::Devices::discover(&[]).unwrap();
        if !crate::test_support::available(&devices, BackendName::Cuda) {
            return;
        }
        let device = crate::test_support::open_backend(&devices, BackendName::Cuda).unwrap();
        let charges = seismic::Charges::tally(&device);
        let (bf16, f32) = (Element::bf16(), Element::f32());
        let q5k = Element::stored("q5k", seismic::Layout::Mma16).unwrap();
        let q6k = Element::stored("q6k", seismic::Layout::Mma16).unwrap();
        let iq2xxs = Element::stored("iq2xxs", seismic::Layout::Mma16).unwrap();
        let iq3xxs = Element::stored("iq3xxs", seismic::Layout::Mma16).unwrap();
        const HIDDEN: u64 = 4096;
        const FEATURES: u64 = 2048;
        const SHARED: u64 = 2048;
        const EXPERTS: u64 = 288;
        const SELECTED: u64 = 8;
        let limit = Some(magnitude_family_contracts::GluLimit::new(10.0).unwrap());
        let expansion = Expansion {
            gated: true,
            activation: 0,
            limit,
        };
        let statics = [
            ("H", HIDDEN),
            ("PT", 1),
            ("NM", HIDDEN),
            ("E", EXPERTS),
            ("K", SELECTED),
            ("F", FEATURES),
            ("S", SHARED),
            ("T", TILE_ROWS),
            ("ES", 0),
            ("GS", 0),
            ("GR", 0),
            ("US", 0),
            ("UR", 0),
            ("DS", 0),
            ("DR", 0),
            ("SGS", 0),
            ("SUS", 0),
            ("SDS", 0),
            ("RHT", 0),
            ("SRHT", 0),
            ("SRHTD", 0),
            ("GB", 0),
            ("UB", 0),
            ("DB", 0),
            ("LB", magnitude_family_contracts::GluLimit::word(limit)),
            ("GL", magnitude_family_contracts::GluLimit::word(limit)),
            ("CD", 1),
            ("SN", 1),
            ("IN", 0),
            ("MB", 0),
        ];
        let binding = crate::GeneralRoutedBinding {
            shape: GeneralRoutedShape {
                hidden: HIDDEN,
                experts: EXPERTS,
                local_experts: EXPERTS,
                selected: SELECTED,
                intermediate: FEATURES,
                expert_hidden: HIDDEN,
                latent: false,
                experts_expansion: expansion,
                shared: Some((SHARED, expansion)),
                shared_gate: false,
                score: 1,
                normalization: 2,
                normalization_epsilon: 507_307_272,
                scale: 1_075_838_976,
                bias: true,
                media_bias: false,
                expert_scale: false,
                router_norm: false,
                shared_output_norm_epsilon: None,
                expert_output_norm_epsilon: None,
                latent_norm_epsilon: None,
                shortcut_norm_epsilon: None,
                input_basis: false,
            },
            norm: bf16,
            plain_input: false,
            shortcut_norm: None,
            router_norm: bf16,
            router: bf16,
            expert_gate: Some(iq2xxs),
            expert_up: iq2xxs,
            expert_down: iq3xxs,
            latent: None,
            latent_norm: None,
            shared: Some((Some(q5k), q5k, q6k)),
            shared_input_basis: None,
            shared_output_norm: None,
            expert_output_norm: None,
            tail: crate::SublayerTail::Residual,
            activation: bf16,
            scales: Default::default(),
        };
        let kernels = GeneralRoutedKernels {
            select: GeneralRoutedSelectKernel::Select(prepare(
                &device,
                routed_select::native_entry_with(routed_select::Elements {
                    NW: bf16,
                    RNW: bf16,
                    RW: bf16,
                    A: bf16,
                }),
                &statics,
                &[],
            )),
            experts: ExpertKernels::Gated {
                decode: every_row(prepare(
                    &device,
                    routed_gate_up::native_entry_with(routed_gate_up::Elements {
                        EGW: iq2xxs,
                        EUW: iq2xxs,
                        A: bf16,
                    }),
                    &statics,
                    &[("GATHERED", 1)],
                )),
                grouped: every_row(prepare(
                    &device,
                    routed_experts::native_entry_with(routed_experts::Elements {
                        EGW: iq2xxs,
                        EUW: iq2xxs,
                        EDW: iq3xxs,
                        A: bf16,
                    }),
                    &statics,
                    &[],
                )),
            },
            down: every_row(prepare(
                &device,
                routed_down::native_entry_with(routed_down::Elements {
                    EDW: iq3xxs,
                    A: bf16,
                    R: f32,
                }),
                &statics,
                &[],
            )),
            group: prepare(&device, routed_group::native_entry(), &statics, &[]),
            scatter: prepare(
                &device,
                routed_scatter::native_entry_with(routed_scatter::Elements { A: bf16, R: f32 }),
                &statics,
                &[],
            ),
            shared: Some((
                DenseExpansionKernel::Gated(every_row(prepare(
                    &device,
                    dense_expand::native_entry_with(dense_expand::Elements {
                        NW: bf16,
                        GW: q5k,
                        UW: q5k,
                        A: bf16,
                    }),
                    &statics,
                    &[],
                ))),
                SublayerOutput::Residual(every_row(prepare(
                    &device,
                    dense_output::native_entry_with(dense_output::Elements { DW: q6k, A: bf16 }),
                    &statics,
                    &[],
                ))),
            )),
            latent: None,
            latent_norm: None,
            expert_norm: None,
            rht: None,
            shared_rht: None,
            shared_gate: None,
            tail: None,
        };
        let reads = ExpertReads::general(&charges, binding).unwrap();
        qualify_general_routed(&charges, binding, &kernels, &reads).unwrap();
    }

    /// CUDA `routed_experts` with chunk divisors `CD = 2` and `CD = 4` must
    /// produce bit-exact results vs `CD = 1` across full tiles, partial tiles
    /// (`live < T`), and multi-block experts straddling chunk boundaries.
    #[test]
    fn routed_experts_chunk_div_bit_exact_parity() {
        let devices = seismic::Devices::discover(&[]).unwrap();
        if !crate::test_support::available(&devices, BackendName::Cuda) {
            return;
        }
        let device = crate::test_support::open_backend(&devices, BackendName::Cuda).unwrap();
        let charges = seismic::Charges::tally(&device);
        let bf16 = Element::bf16();
        let f32_el = Element::f32();
        const HIDDEN: u64 = 256;
        const FEATURES: u64 = 256;
        const EXPERTS: u64 = 12;
        const SELECTED: u64 = 4;
        const ROWS: u64 = 137; // non-multiple of TILE_ROWS=32 -> guarantees partial tiles & straddling
        let blocks = grouped_blocks(ROWS, EXPERTS, SELECTED).unwrap().fixed();

        let group_kernel = prepare(
            &device,
            routed_group::native_entry(),
            &[("E", EXPERTS), ("K", SELECTED), ("T", TILE_ROWS)],
            &[],
        );
        let mk_experts = |cd: u64| {
            prepare(
                &device,
                routed_experts::native_entry_with(routed_experts::Elements {
                    EGW: bf16,
                    EUW: bf16,
                    EDW: bf16,
                    A: bf16,
                }),
                &[
                    ("H", HIDDEN),
                    ("F", FEATURES),
                    ("T", TILE_ROWS),
                    ("GS", 0),
                    ("GR", 0),
                    ("US", 0),
                    ("UR", 0),
                    ("DS", 0),
                    ("DR", 0),
                    ("LB", 0),
                    ("CD", cd),
                    ("RHT", 0),
                ],
                &[],
            )
        };
        let k1 = mk_experts(1);
        let k2 = mk_experts(2);
        let k4 = mk_experts(4);

        // Build deterministic normalized inputs, weights, and routes with uneven
        // expert popularity (some experts > TILE_ROWS, some partial, some empty).
        let norm_vals: Vec<f32> = (0..(ROWS * HIDDEN) as usize)
            .map(|i| (((i * 37 + 13) % 97) as f32 - 48.0) * 0.01)
            .collect();
        let normalized = semantic_dense_values(&charges, bf16, &[ROWS, HIDDEN], &norm_vals, "routed_experts", "cd").unwrap();
        let w_vals = |seed: usize, len: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 29 + seed) % 89) as f32 - 44.0) * 0.005)
                .collect()
        };
        let gate_w = semantic_dense_values(&charges, bf16, &[EXPERTS, FEATURES, HIDDEN], &w_vals(1, (EXPERTS * FEATURES * HIDDEN) as usize), "routed_experts", "cd").unwrap();
        let up_w = semantic_dense_values(&charges, bf16, &[EXPERTS, FEATURES, HIDDEN], &w_vals(7, (EXPERTS * FEATURES * HIDDEN) as usize), "routed_experts", "cd").unwrap();
        let down_w = semantic_dense_values(&charges, bf16, &[EXPERTS, HIDDEN, FEATURES], &w_vals(19, (EXPERTS * HIDDEN * FEATURES) as usize), "routed_experts", "cd").unwrap();

        let mut routes_data = Vec::with_capacity((ROWS * SELECTED) as usize);
        for r in 0..ROWS {
            // Bias toward experts 0..4 so they span multiple tiles and straddle chunks,
            // while leaving some experts sparse (partial tiles).
            let base = ((r * 3) % 7) as i32;
            for k in 0..SELECTED as i32 {
                routes_data.push((base + k) % (EXPERTS as i32));
            }
        }
        let routes = semantic_i32(&charges, &[ROWS, SELECTED], &routes_data, "routed_group", "cd").unwrap();
        let first = semantic_i32(&charges, &[1], &[0], "routed_group", "cd").unwrap();
        let rows_t = semantic_i32(&charges, &[1], &[ROWS as i32], "routed_group", "cd").unwrap();
        let mut counts = Tensor::zeros(&charges, Element::i32(), &[EXPERTS]).unwrap();
        let mut order = Tensor::zeros(&charges, Element::i32(), &[blocks, TILE_ROWS]).unwrap();
        let mut inverse = Tensor::zeros(&charges, Element::i32(), &[ROWS, SELECTED]).unwrap();
        let mut block_experts = Tensor::zeros(&charges, Element::i32(), &[blocks]).unwrap();
        let mut used = Tensor::zeros(&charges, Element::i32(), &[1]).unwrap();
        group_kernel
            .call(&charges, routed_group::Args {
                first: &first,
                rows: &rows_t,
                routes: &routes,
                counts: &mut counts,
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut block_experts,
                used: &mut used,
            })
            .unwrap();

        let read_i32s = |t: &Tensor| -> Vec<i32> {
            t.read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect()
        };
        let used_blocks = read_i32s(&used)[0] as usize;
        assert!(used_blocks >= 4, "test requires >= 4 used blocks to exercise CD=4, got {used_blocks}");
        let order_host = read_i32s(&order);

        let empty_map = Tensor::zeros(&charges, Element::i32(), &[0, magnitude_kernels::constants::MAP_WORDS]).unwrap();
        let empty_step = Tensor::zeros(&charges, Element::i32(), &[0]).unwrap();
        let empty_scale = Tensor::zeros(&charges, f32_el, &[0, 0]).unwrap();
        let no_limit = glu_limit(&charges, None, "routed_experts", "cd").unwrap();

        let run = |kernel: &NativeKernel<routed_experts::Entry>, cd: u64| -> Vec<f32> {
            let cd_tensor = semantic_i32(&charges, &[0, cd], &[], "routed_experts", "cd").unwrap();
            let rht_tensor = semantic_i32(&charges, &[0, 0], &[], "routed_experts", "rht").unwrap();
            let out = kernel
                .call(&charges, routed_experts::Args {
                    first: &first,
                    rows: &rows_t,
                    normalized: &normalized,
                    order: &order,
                    blocks: &block_experts,
                    used: &used,
                    expert_gate: &gate_w,
                    expert_up: &up_w,
                    expert_down: &down_w,
                    map: &empty_map,
                    step: &empty_step,
                    records_gate: &gate_w,
                    records_up: &up_w,
                    records_down: &down_w,
                    activation: 0,
                    gate_scale: &empty_scale,
                    up_scale: &empty_scale,
                    down_scale: &empty_scale,
                    glu_limit: &no_limit,
                    chunk_div: &cd_tensor,
                    rht: &rht_tensor,
                    rht_seed: 0,
                    rht_layer: 0,
                })
                .unwrap()
                .value;
            read_dense_values(&out, "routed_experts", "cd").unwrap()
        };

        let ref_out = run(&k1, 1);
        for (cd, kernel) in [(2u64, &k2), (4u64, &k4)] {
            let got = run(kernel, cd);
            assert_eq!(got.len(), ref_out.len());
            let mut live_checked = 0usize;
            for b in 0..used_blocks {
                for l in 0..TILE_ROWS as usize {
                    if order_host[b * TILE_ROWS as usize + l] >= 0 {
                        let base = (b * TILE_ROWS as usize + l) * HIDDEN as usize;
                        for c in 0..HIDDEN as usize {
                            assert_eq!(
                                got[base + c].to_bits(),
                                ref_out[base + c].to_bits(),
                                "CD={cd} diverged from CD=1 at block={b} lane={l} col={c}: {} vs {}",
                                got[base + c],
                                ref_out[base + c],
                            );
                        }
                        live_checked += 1;
                    }
                }
            }
            assert_eq!(live_checked, (ROWS * SELECTED) as usize);
        }
    }

    /// CUDA `pass_experts_shared` (`Contract::Shared` / `Tensor::shared` for
    /// `merged.experts`) must produce bit-exact results vs `Store::Device`
    /// across multi-window streamed passes including:
    /// - opposing slot-order cancellation `[2^24, 1, -2^24]` split across
    ///   windows `{0, 2}` then `{1}` (global slot-order FMA yields `0.0`,
    ///   whereas window-order accumulation would yield `1.0`),
    /// - an intervening delayed/empty window (`all slots == -1`), and
    /// - nonzero multi-window outputs read by `routed_scatter`.
    #[test]
    fn pass_experts_shared_multi_window_opposing_order_parity() {
        use magnitude_kernels::constants::{MAP_FROM, MAP_RECORD, MAP_UNTIL, MAP_WORDS, STEP_HIGH, STEP_LOW, STEP_WORDS};

        let devices = seismic::Devices::discover(&[]).unwrap();
        if !crate::test_support::available(&devices, BackendName::Cuda) {
            return;
        }
        let device = crate::test_support::open_backend(&devices, BackendName::Cuda).unwrap();
        let charges = seismic::Charges::tally(&device);
        let bf16 = Element::bf16();
        let f32_el = Element::f32();
        const HIDDEN: u64 = 128;
        const FEATURES: u64 = 64;
        const EXPERTS: u64 = 3;
        const SELECTED: u64 = 3;
        const ROWS: u64 = 4;
        let blocks = grouped_blocks(ROWS, EXPERTS, SELECTED).unwrap().fixed();

        let group_kernel = prepare(
            &device,
            routed_group::native_entry(),
            &[("E", EXPERTS), ("K", SELECTED), ("T", TILE_ROWS)],
            &[],
        );
        let experts_kernel = prepare(
            &device,
            routed_experts::native_entry_with(routed_experts::Elements {
                EGW: bf16,
                EUW: bf16,
                EDW: bf16,
                A: bf16,
            }),
            &[
                ("H", HIDDEN),
                ("F", FEATURES),
                ("T", TILE_ROWS),
                ("GS", 0),
                ("GR", 0),
                ("US", 0),
                ("UR", 0),
                ("DS", 0),
                ("DR", 0),
                ("LB", 0),
                ("CD", 2),
                ("RHT", 0),
            ],
            &[],
        );
        let scatter_kernel = prepare(
            &device,
            routed_scatter::native_entry_with(routed_scatter::Elements { A: bf16, R: f32_el }),
            &[("H", HIDDEN), ("K", SELECTED), ("T", TILE_ROWS)],
            &[],
        );

        // normalized[r, 0] = 16.0; gate[e, 0, 0] = up[e, 0, 0] = 1.0 ->
        // silu(16.0) * 16.0 = 256.0 exact in bf16.
        let mut norm_vals = vec![0.0f32; (ROWS * HIDDEN) as usize];
        for r in 0..ROWS as usize {
            norm_vals[r * HIDDEN as usize] = 16.0;
        }
        let normalized = semantic_dense_values(&charges, bf16, &[ROWS, HIDDEN], &norm_vals, "shared_mw", "norm").unwrap();

        let mut gate_vals = vec![0.0f32; (EXPERTS * FEATURES * HIDDEN) as usize];
        let mut up_vals = vec![0.0f32; (EXPERTS * FEATURES * HIDDEN) as usize];
        for e in 0..EXPERTS as usize {
            gate_vals[e * (FEATURES * HIDDEN) as usize] = 1.0;
            up_vals[e * (FEATURES * HIDDEN) as usize] = 1.0;
        }
        // Columns 0..64: exact powers of 2 giving [2^24, 1.0, -2^24] after * 256.
        // Columns 64..128: nonzero values giving [256, 512, 1024] -> sum = 1792.0.
        let mut down_vals = vec![0.0f32; (EXPERTS * HIDDEN * FEATURES) as usize];
        let cancel_scales = [65_536.0f32, 1.0f32 / 256.0f32, -65_536.0f32];
        let nonzero_scales = [1.0f32, 2.0f32, 4.0f32];
        for e in 0..EXPERTS as usize {
            for col in 0..64usize {
                down_vals[(e * HIDDEN as usize + col) * FEATURES as usize] = cancel_scales[e];
            }
            for col in 64..HIDDEN as usize {
                down_vals[(e * HIDDEN as usize + col) * FEATURES as usize] = nonzero_scales[e];
            }
        }
        let gate_w = semantic_dense_values(&charges, bf16, &[EXPERTS, FEATURES, HIDDEN], &gate_vals, "shared_mw", "g").unwrap();
        let up_w = semantic_dense_values(&charges, bf16, &[EXPERTS, FEATURES, HIDDEN], &up_vals, "shared_mw", "u").unwrap();
        let down_w = semantic_dense_values(&charges, bf16, &[EXPERTS, HIDDEN, FEATURES], &down_vals, "shared_mw", "d").unwrap();

        // Every row routes to [0, 1, 2] with unit weights [1.0, 1.0, 1.0].
        let mut routes_data = Vec::with_capacity((ROWS * SELECTED) as usize);
        for _ in 0..ROWS {
            routes_data.extend_from_slice(&[0, 1, 2]);
        }
        let routes = semantic_i32(&charges, &[ROWS, SELECTED], &routes_data, "shared_mw", "routes").unwrap();
        let weights = semantic_dense_values(
            &charges,
            f32_el,
            &[ROWS, SELECTED],
            &vec![1.0f32; (ROWS * SELECTED) as usize],
            "shared_mw",
            "weights",
        )
        .unwrap();
        let base = Tensor::zeros(&charges, f32_el, &[ROWS, HIDDEN]).unwrap();
        let first = semantic_i32(&charges, &[1], &[0], "shared_mw", "first").unwrap();
        let rows_t = semantic_i32(&charges, &[1], &[ROWS as i32], "shared_mw", "rows").unwrap();
        let mut counts = Tensor::zeros(&charges, Element::i32(), &[EXPERTS]).unwrap();
        let mut order = Tensor::zeros(&charges, Element::i32(), &[blocks, TILE_ROWS]).unwrap();
        let mut inverse = Tensor::zeros(&charges, Element::i32(), &[ROWS, SELECTED]).unwrap();
        let mut block_experts = Tensor::zeros(&charges, Element::i32(), &[blocks]).unwrap();
        let mut used = Tensor::zeros(&charges, Element::i32(), &[1]).unwrap();
        group_kernel
            .call(&charges, routed_group::Args {
                first: &first,
                rows: &rows_t,
                routes: &routes,
                counts: &mut counts,
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut block_experts,
                used: &mut used,
            })
            .unwrap();

        let empty_scale = Tensor::zeros(&charges, f32_el, &[0, 0]).unwrap();
        let no_limit = glu_limit(&charges, None, "shared_mw", "lim").unwrap();
        let cd_tensor = semantic_i32(&charges, &[0, 2], &[], "shared_mw", "cd").unwrap();

        let mut step_words = vec![0i32; STEP_WORDS as usize];
        step_words[STEP_LOW as usize] = 1;
        step_words[STEP_HIGH as usize] = 0;
        let step = semantic_i32(&charges, &[STEP_WORDS], &step_words, "shared_mw", "step").unwrap();

        let make_map = |records: [i32; 3]| -> Tensor {
            let mut words = vec![0i32; (EXPERTS * MAP_WORDS) as usize];
            for e in 0..EXPERTS as usize {
                let row = e * MAP_WORDS as usize;
                words[row + MAP_FROM as usize] = 1;
                words[row + MAP_FROM as usize + 1] = 0;
                words[row + MAP_UNTIL as usize] = -1;
                words[row + MAP_UNTIL as usize + 1] = -1;
                words[row + MAP_RECORD as usize] = records[e];
            }
            semantic_i32(&charges, &[EXPERTS, MAP_WORDS], &words, "shared_mw", "map").unwrap()
        };
        // Window 0: experts {0, 2}; Window 1: empty/delayed (all -1); Window 2: expert {1}.
        let window_maps = [make_map([0, -1, 2]), make_map([-1, -1, -1]), make_map([-1, 1, -1])];

        // Build one pass graph that writes `routed_experts` directly into an
        // externally bound `experts_port` (exactly as production `OnceStage::Pass`
        // does via `graph.store(&out, &experts_port)`), so we can bind either a
        // `Store::Device` or `Contract::Shared` (`Tensor::shared`) buffer.
        let mut graph = device.native_graph();
        let p_first = graph.port(Element::i32(), &[1u64]).unwrap();
        let p_rows = graph.port(Element::i32(), &[1u64]).unwrap();
        let p_norm = graph.port(bf16, &[ROWS, HIDDEN]).unwrap();
        let p_order = graph.port(Element::i32(), &[blocks, TILE_ROWS]).unwrap();
        let p_blocks = graph.port(Element::i32(), &[blocks]).unwrap();
        let p_used = graph.port(Element::i32(), &[1u64]).unwrap();
        let p_g = graph.port(bf16, &[EXPERTS, FEATURES, HIDDEN]).unwrap();
        let p_u = graph.port(bf16, &[EXPERTS, FEATURES, HIDDEN]).unwrap();
        let p_d = graph.port(bf16, &[EXPERTS, HIDDEN, FEATURES]).unwrap();
        let p_map = graph.port(Element::i32(), &[EXPERTS, MAP_WORDS]).unwrap();
        let p_step = graph.port(Element::i32(), &[STEP_WORDS]).unwrap();
        let p_es = graph.port(f32_el, &[0u64, 0u64]).unwrap();
        let p_lim = graph.port(Element::i32(), &[0u64, 0u64]).unwrap();
        let p_cd = graph.port(Element::i32(), &[0u64, 2u64]).unwrap();
        let p_rht = graph.port(Element::i32(), &[0u64, 0u64]).unwrap();
        let mut p_out = graph.port(bf16, &[blocks, TILE_ROWS, HIDDEN]).unwrap();
        let out = graph
            .enqueue(
                &experts_kernel,
                routed_experts::WorkflowArgs {
                    first: p_first.tensor().into(),
                    rows: p_rows.tensor().into(),
                    normalized: p_norm.tensor().into(),
                    order: p_order.tensor().into(),
                    blocks: p_blocks.tensor().into(),
                    used: p_used.tensor().into(),
                    expert_gate: p_g.tensor().into(),
                    expert_up: p_u.tensor().into(),
                    expert_down: p_d.tensor().into(),
                    map: p_map.tensor().into(),
                    step: p_step.tensor().into(),
                    records_gate: p_g.tensor().into(),
                    records_up: p_u.tensor().into(),
                    records_down: p_d.tensor().into(),
                    activation: 0i32.into(),
                    gate_scale: p_es.tensor().into(),
                    up_scale: p_es.tensor().into(),
                    down_scale: p_es.tensor().into(),
                    glu_limit: p_lim.tensor().into(),
                    chunk_div: p_cd.tensor().into(),
                    rht: p_rht.tensor().into(),
                    rht_seed: 0u64.into(),
                    rht_layer: 0u32.into(),
                },
            )
            .unwrap()
            .value;
        graph.store(&out, &mut p_out).unwrap();
        let plan = graph.seal_launched().unwrap();

        let run_multi_window = |experts_buf: &Tensor| -> Vec<f32> {
            let mut slot = plan.new_slot(&charges).unwrap();
            for map in &window_maps {
                let mut bindings = plan.bindings();
                bindings.set(&charges, &p_first, &first).unwrap();
                bindings.set(&charges, &p_rows, &rows_t).unwrap();
                bindings.set(&charges, &p_norm, &normalized).unwrap();
                bindings.set(&charges, &p_order, &order).unwrap();
                bindings.set(&charges, &p_blocks, &block_experts).unwrap();
                bindings.set(&charges, &p_used, &used).unwrap();
                bindings.set(&charges, &p_g, &gate_w).unwrap();
                bindings.set(&charges, &p_u, &up_w).unwrap();
                bindings.set(&charges, &p_d, &down_w).unwrap();
                bindings.set(&charges, &p_map, map).unwrap();
                bindings.set(&charges, &p_step, &step).unwrap();
                bindings.set(&charges, &p_es, &empty_scale).unwrap();
                bindings.set(&charges, &p_lim, &no_limit).unwrap();
                bindings.set(&charges, &p_cd, &cd_tensor).unwrap();
                bindings.set(&charges, &p_rht, &no_limit).unwrap();
                bindings.set(&charges, &p_out, experts_buf).unwrap();
                let mut seq = device.native_sequence(seismic::NativeQueue::Compute);
                slot.attach(bindings, plan.new_outputs(&charges).unwrap())
                    .unwrap()
                    .queue(&mut seq)
                    .unwrap();
                seq.submit().unwrap().wait().unwrap();
            }
            let combined = scatter_kernel
                .call(&charges, routed_scatter::Args {
                    base: &base,
                    expert_output: experts_buf,
                    inverse: &inverse,
                    weights: &weights,
                })
                .unwrap()
                .value;
            read_dense_values(&combined, "shared_mw", "scatter").unwrap()
        };

        let dev_buf = Tensor::zeros(&charges, bf16, &[blocks, TILE_ROWS, HIDDEN]).unwrap();
        let shared_buf = Tensor::shared(&charges, bf16, &[blocks, TILE_ROWS, HIDDEN]).unwrap();
        let dev_out = run_multi_window(&dev_buf);
        let shared_out = run_multi_window(&shared_buf);

        assert_eq!(shared_out.len(), dev_out.len());
        for r in 0..ROWS as usize {
            for col in 0..HIDDEN as usize {
                let idx = r * HIDDEN as usize + col;
                assert_eq!(
                    shared_out[idx].to_bits(),
                    dev_out[idx].to_bits(),
                    "Contract::Shared diverged from Store::Device at row={r} col={col}: {} vs {}",
                    shared_out[idx],
                    dev_out[idx],
                );
                if col < 64 {
                    assert_eq!(
                        shared_out[idx], 0.0,
                        "opposing-order [2^24, 1, -2^24] must fold in global slot order to 0.0 at row={r} col={col}, got {}",
                        shared_out[idx],
                    );
                } else {
                    assert_eq!(
                        shared_out[idx], 1792.0,
                        "multi-window nonzero output must equal 1792.0 at row={r} col={col}, got {}",
                        shared_out[idx],
                    );
                }
            }
        }
        eprintln!(
            "pass_experts_shared_multi_window_opposing_order_parity: CUDA exercised on {:?} ({ROWS}x{HIDDEN}, 3 windows including empty middle window, [2^24, 1, -2^24] == 0.0, nonzero == 1792.0)",
            device.backend(),
        );
    }

    /// Regression test for #359: on CPU, `readout_features_rows` declares no
    /// `PT` static, so `qualify_exit` and `qualify_readout` must reshape by
    /// `InputForm` for multi-stream hyper-connection exits (`parts = 4`,
    /// `NM = 0`) as well as single-stream normed exits.
    #[test]
    fn cpu_multi_stream_exit_and_readout_qualify() {
        let _placement = crate::test_support::process_placement();
        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            BackendName::Cpu,
        )
        .unwrap();
        let charges = seismic::Charges::tally(&device);
        let bf16 = Element::bf16();
        const HIDDEN: u64 = 256;
        const VOCABULARY: u64 = 256;

        let features_kernel = prepare(
            &device,
            readout_features_rows::native_entry_with(readout_features_rows::Elements {
                NW: bf16,
                A: bf16,
            }),
            &[],
            &[],
        );
        assert!(
            features_kernel.specialization().statics().is_empty(),
            "CPU readout_features_rows must remain shape-polymorphic (no PT static)"
        );
        let head_kernel = every_row(prepare(
            &device,
            readout_head_rows::native_entry_with(readout_head_rows::Elements {
                NW: bf16,
                OW: bf16,
                A: bf16,
            }),
            &[("WS", 0), ("RHT", 0)],
            &[],
        ));
        let selected_kernel = every_row(prepare(
            &device,
            readout_selected_rows::native_entry_with(readout_selected_rows::Elements {
                NW: bf16,
                OW: bf16,
                A: bf16,
            }),
            &[],
            &[],
        ));

        let readout_kernels = ReadoutKernels {
            features: features_kernel.clone(),
            head: ReadoutHeadKernels::Packed {
                head: head_kernel,
                selected: selected_kernel,
                rht: None,
            },
        };
        let readout_binding = ReadoutBinding {
            norm: bf16,
            head: ReadoutHead::Packed {
                weight: bf16,
                weight_scale: 0,
            },
            activation: bf16,
            input_basis: None,
        };
        let features_binding = FeaturesBinding {
            norm: bf16,
            activation: bf16,
        };
        let fixture = TargetFixture::new(&charges, HIDDEN).unwrap();

        for exit in [
            crate::operators::InputForm {
                parts: 4,
                normalized: false,
            },
            crate::operators::InputForm::SINGLE,
        ] {
            qualify_exit_kernels(
                &charges,
                exit,
                readout_binding,
                &readout_kernels,
                Some((features_binding, &features_kernel)),
                VOCABULARY,
                &fixture,
            )
            .unwrap_or_else(|error| panic!("qualify_exit failed for {exit:?}: {error:?}"));

            // Confirm the reshaped features output matches `[1, HIDDEN]` rather
            // than `[1, exit.parts * HIDDEN]`.
            let exit_rows = semantic_ones(
                &charges,
                Element::f32(),
                &[1, exit.parts * HIDDEN],
                "test",
                "exit_rows",
            )
            .unwrap();
            let norm = semantic_ones(
                &charges,
                bf16,
                &[exit.norm_extent(HIDDEN)],
                "test",
                "norm",
            )
            .unwrap();
            let parts = readout_parts(&exit_rows, exit, HIDDEN, "test", "parts").unwrap();
            let features = features_kernel
                .call(&charges, readout_features_rows::Args {
                    hidden: &parts,
                    norm: &norm,
                    out_rows: &fixture.out_rows,
                    epsilon: 1.0e-5,
                })
                .unwrap()
                .value;
            assert_eq!(features.extents(), &[1, HIDDEN]);
        }
    }
}
