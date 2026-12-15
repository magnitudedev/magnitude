//! Optional per-layer inputs and n-gram stages share their live argument templates.
use super::*;
pub(in crate::programs::decoder::bind) fn entry<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    scratch: &StepScratchBuffers<T, C>,
    per_layer: Option<&crate::resident_weights::ResidentPerLayer>,
) -> Result<(), StepGraphError> {
    if let (Some(proj_node), Some(inputs_node), Some(ple_contract)) = (
        layout.entry_per_layer_proj,
        layout.entry_per_layer_inputs,
        decoder.entry.per_layer.as_ref(),
    ) {
        let ple_w = per_layer.ok_or_else(|| {
            StepGraphError::DispatchFailed(
                "target missing ResidentPerLayer weights for PLE entry".into(),
            )
        })?;
        let gathered = scratch.per_layer_gathered.as_ref().ok_or_else(|| {
            StepGraphError::DispatchFailed("missing per_layer_gathered scratch".into())
        })?;
        let proj_3d = scratch.per_layer_proj_3d.as_ref().ok_or_else(|| {
            StepGraphError::DispatchFailed("missing per_layer_proj_3d scratch".into())
        })?;
        let proj_mlp = scratch.per_layer_proj_mlp.as_ref().ok_or_else(|| {
            StepGraphError::DispatchFailed("missing per_layer_proj_mlp scratch".into())
        })?;
        let ple_rows = scratch.per_layer_rows.as_ref().ok_or_else(|| {
            StepGraphError::DispatchFailed("missing per_layer_rows scratch".into())
        })?;
        let [lp, h_dim] = ple_w.projection.tensor().extents() else {
            return Err(StepGraphError::DispatchFailed(format!(
                "unexpected per_layer projection shape {:?}",
                ple_w.projection.tensor().extents()
            )));
        };
        let proj_w_3d = ple_w
            .projection
            .tensor()
            .reshape(&[1, *lp, *h_dim])
            .map_err(|e| {
                StepGraphError::DispatchFailed(format!("reshape per_layer projection weight: {e}"))
            })?;
        let emb_3d = scratch
            .embedded
            .reshape(&[scratch.rows as u64, 1, decoder.hidden])
            .map_err(|e| {
                StepGraphError::DispatchFailed(format!("reshape embedded for PLE: {e}"))
            })?;
        let mut proj_enc = TemplateArgBuilder::with_capacity(5);
        proj_enc.push_view("source", &emb_3d, false);
        proj_enc.push_tensor("weight", &proj_w_3d, false);
        proj_enc.push_opt_tensor("weight_scale", ple_w.projection.scale(), false);
        proj_enc.push_opt_tensor("weight_bound", ple_w.projection.bound(), false);
        proj_enc.push_view("out", proj_3d, true);
        bind_node_args(nodes, proj_node, proj_enc);

        let mut in_enc = TemplateArgBuilder::with_capacity(8);
        in_enc.push_view("gathered", gathered, false);
        in_enc.push_view("projected", proj_mlp, false);
        in_enc.push_tensor("norm", ple_w.norm.tensor(), false);
        in_enc.push_scalar_f32("eps", ple_contract.projection_norm.epsilon as f32);
        in_enc.push_scalar_f32("gathered_scale", ple_contract.table_scale as f32);
        in_enc.push_scalar_f32("projected_scale", ple_contract.projection_scale as f32);
        in_enc.push_scalar_f32("scale", std::f32::consts::FRAC_1_SQRT_2);
        in_enc.push_view("out", ple_rows, true);
        bind_node_args(nodes, inputs_node, in_enc);
    }
    Ok(())
}
#[allow(clippy::too_many_arguments)]
pub(in crate::programs::decoder::bind) fn per_layer<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    block_idx: usize,
    hidden_is_a: bool,
) -> Result<bool, StepGraphError> {
    let block_nodes = &layout.blocks[block_idx];
    let block_slot = &plan.blocks()[block_idx];
    let decoder_block = &decoder.blocks[block_idx];
    let (active_hidden, next_hidden) = if hidden_is_a {
        (&scratch.hidden_a, &scratch.hidden_b)
    } else {
        (&scratch.hidden_b, &scratch.hidden_a)
    };
    // 2b2. Optional per-layer input (PLE) stage
    if let (Some(ple_nodes), Some(_)) = (block_nodes.per_layer, block_slot.per_layer()) {
        let ple_sub_idx = decoder_block
            .sublayers
            .iter()
            .position(|s| matches!(s.op, Operator::PerLayerInput(_)))
            .ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "block {block_idx} missing PerLayerInput sublayer"
                ))
            })?;
        let ple_sublayer = &decoder_block.sublayers[ple_sub_idx];
        let Operator::PerLayerInput(ple_op) = &ple_sublayer.op else {
            unreachable!();
        };
        let ple_rows = scratch.per_layer_rows.as_ref().ok_or_else(|| {
            StepGraphError::DispatchFailed("missing per_layer_rows scratch".into())
        })?;
        let ple_inter = scratch.per_layer_inter.as_ref().ok_or_else(|| {
            StepGraphError::DispatchFailed("missing per_layer_inter scratch".into())
        })?;
        let gate_w = require_weight(weights, block_idx, ple_sub_idx, WeightKind::PerLayerGate)?;
        let proj_w = require_weight(
            weights,
            block_idx,
            ple_sub_idx,
            WeightKind::PerLayerProjection,
        )?;
        let post_norm = require_weight(weights, block_idx, ple_sub_idx, WeightKind::PostNorm)?;

        let mut gate_enc = TemplateArgBuilder::with_capacity(6);
        gate_enc.push_view("hidden", active_hidden, false);
        gate_enc.push_tensor("gate_weight", gate_w.values.tensor(), false);
        gate_enc.push_view("inputs", ple_rows, false);
        gate_enc.push_scalar_u32("layer", ple_op.layer as u32);
        gate_enc.push_opt_tensor(
            "gate_scale",
            gate_w.scale.as_ref().map(|s| s.tensor()),
            false,
        );
        gate_enc.push_view("out", ple_inter, true);
        bind_node_args(nodes, ple_nodes.gate, gate_enc);

        bind_grouped_projection(
            nodes,
            ple_nodes.project,
            ple_inter,
            proj_w,
            &scratch.tail_proj_f32,
            1,
        )?;
        let (tail_eps, tail_scale) = match &ple_sublayer.output {
            OutputForm::PostNorm(n) => (n.epsilon as f32, Some(1.0f32)),
            OutputForm::ScaledPostNorm { norm: n, .. } => (
                n.epsilon as f32,
                T::layer_scale(weights, block_idx, ple_sub_idx)?,
            ),
            _ => (1e-6, Some(1.0f32)),
        };
        let mut pn_enc = TemplateArgBuilder::with_capacity(7);
        pn_enc.push_view("residual", active_hidden, false);
        pn_enc.push_view("projected", &scratch.tail_proj_f32, false);
        pn_enc.push_tensor("norm", post_norm.values.tensor(), false);
        pn_enc.push_view("out_rows", &scratch.identity_rows, false);
        pn_enc.push_scalar_f32("eps", tail_eps);
        if let Some(scale) = tail_scale {
            pn_enc.push_scalar_f32("scale", scale);
        }
        pn_enc.push_view("out", next_hidden, true);
        bind_node_args(nodes, ple_nodes.post_norm, pn_enc);
        return Ok(!hidden_is_a);
    }

    Ok(hidden_is_a)
}
fn push_table(enc: &mut TemplateArgBuilder, table: crate::stored_table::RowBinding<'_>) -> u64 {
    enc.push_tensor("slots", &table.slots, false);
    enc.push_opt_tensor("directory", table.directory, false);
    enc.push_scalar_u32("records_per_slab", table.records_per_slab);
    table.logical_rows
}
#[allow(clippy::too_many_arguments)]
pub(in crate::programs::decoder::bind) fn ngram<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    block_idx: usize,
    streams_is_a: bool,
    ngram_tables: &[Option<NGramBuffers>],
    ngram_arenas: &[Option<NGramArenaViews<T>>],
    slab_banks: u32,
    charges: Option<&Charges>,
) -> Result<bool, StepGraphError> {
    let block_nodes = &layout.blocks[block_idx];
    let block_slot = &plan.blocks()[block_idx];
    let st = scratch
        .streams
        .as_ref()
        .ok_or_else(|| StepGraphError::DispatchFailed("missing n-gram stream views".into()))?;
    let (active, next) = if streams_is_a {
        (&st.streams_a_3d, &st.streams_b_3d)
    } else {
        (&st.streams_b_3d, &st.streams_a_3d)
    };
    // 2c. Optional trailing n-gram input stage (between decoder blocks)
    if let (Some(ng_nodes), Some(ng_binding)) = (block_nodes.ngram, block_slot.ngram()) {
        let ng_bufs = ngram_tables
            .get(block_idx)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "missing NGram constant hash tables for block {block_idx}"
                ))
            })?;
        let ng_arena = ngram_arenas
            .get(block_idx)
            .and_then(|o| o.as_ref())
            .ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "missing NGram recurrent arena views for block {block_idx}"
                ))
            })?;
        let heads = ng_binding.rule.context * ng_binding.rule.heads_per_order;
        let ng_key = (
            heads,
            ng_binding.width,
            ng_binding.streams,
            ng_binding.hidden,
        );
        let ng_scratch = scratch.ngram.get(&ng_key).ok_or_else(|| {
            StepGraphError::DispatchFailed(format!("missing NGram scratch for {ng_key:?}"))
        })?;
        let ng_sub = ng_bufs.sublayer_index as u32;
        let ng_scope = WeightScope::TargetSublayer(SublayerIndex {
            block: block_idx as u32,
            sublayer: ng_sub,
        });

        let mut lookup = TemplateArgBuilder::with_capacity(6);
        let logical_rows = match &ng_bufs.stored {
            Some(stored) => push_table(&mut lookup, stored.row_binding()),
            None => {
                let role = WeightRole {
                    scope: ng_scope,
                    kind: WeightKind::NGramTable,
                };
                let tensor = require_role(weights, role)?.values.tensor();
                match charges {
                    Some(charges) => push_table(
                        &mut lookup,
                        crate::stored_table::RowBinding::resident(charges, tensor).map_err(
                            |e| {
                                StepGraphError::DispatchFailed(format!(
                                    "bind resident n-gram table for block {block_idx}: {e}"
                                ))
                            },
                        )?,
                    ),
                    None => {
                        let (slots, logical_rows) =
                            crate::stored_table::RowBinding::resident_geometry(tensor).map_err(
                                |e| {
                                    StepGraphError::DispatchFailed(format!(
                                        "project resident n-gram table for block {block_idx}: {e}"
                                    ))
                                },
                            )?;
                        lookup.push_tensor_or_elided("slots", None, &slots, false);
                        lookup.push_opt_tensor("directory", None, false);
                        logical_rows
                    }
                }
            }
        };
        // Node 1: `ngram_rows`
        let mut enc = TemplateArgBuilder::with_capacity(18);
        enc.push_dynamic_tensor("tokens", DynamicTensorSlot::InputTokens, false);
        enc.push_opt_view(
            "media_mask",
            ng_binding.rule.media_blocking.then(|| {
                scratch
                    .media_mask
                    .as_ref()
                    .expect("media_mask allocated when plan.has_media_mask()")
            }),
            false,
        );
        enc.push_tensor("multipliers", &ng_bufs.multipliers, false);
        enc.push_tensor("sizes", &ng_bufs.sizes, false);
        enc.push_tensor("offsets", &ng_bufs.offsets, false);
        enc.push_opt_tensor("map", ng_bufs.map.as_ref(), false);
        enc.push_scalar_opt_index("boundary", ng_bufs.boundary);
        enc.push_dynamic_tensor("segments", DynamicTensorSlot::RecurrentSegments, false);
        enc.push_dynamic_tensor("stop", DynamicTensorSlot::RecurrentStop, false);
        enc.push_dynamic_tensor(
            "previous_bank",
            DynamicTensorSlot::RecurrentPreviousBank,
            false,
        );
        enc.push_dynamic_tensor(
            "previous_tape",
            DynamicTensorSlot::RecurrentPreviousTape,
            false,
        );
        enc.push_dynamic_tensor(
            "following_bank",
            DynamicTensorSlot::RecurrentFollowingBank,
            false,
        );
        enc.push_view("window", &ng_arena.token_window, true);
        enc.push_scalar_u32("fill", ng_bufs.fill);
        enc.push_scalar_u32("slab_banks", slab_banks);
        enc.push_view("rows", &ng_scratch.rows_2d, true);
        enc.push_dim("E", logical_rows);
        if ng_bufs.map.is_none() {
            enc.push_dim("V", decoder.vocabulary);
        }
        bind_node_args(nodes, ng_nodes.rows, enc);

        // Node 2: `stored_rows`
        let mut enc = lookup;
        enc.push_view("tokens", &ng_scratch.rows_1d, false);

        enc.push_view("rows", &ng_scratch.gathered_2d, true);
        enc.push_dim("V", logical_rows);
        bind_node_args(nodes, ng_nodes.lookup, enc);

        // Node 3a: `project_rows` (key -> `[M, 1, S * H] f32`)
        let key_role = WeightRole {
            scope: ng_scope,
            kind: WeightKind::NGramKey,
        };
        let key_w = require_role(weights, key_role)?;
        let key_3d = require_stream_view(weights, key_role)?;

        let mut enc = TemplateArgBuilder::with_capacity(5);
        enc.push_view("source", &ng_scratch.gathered_3d, false);
        enc.push_tensor("weight", key_3d, false);
        enc.push_opt_tensor(
            "weight_scale",
            key_w.scale.as_ref().map(|s| s.tensor()),
            false,
        );
        enc.push_bound("weight_bound", key_w);
        enc.push_view("out", &ng_scratch.key_3d, true);
        bind_node_args(nodes, ng_nodes.project_key, enc);

        // Node 3b: `project_rows` (value -> `[M, 1, H] f32`)
        let val_role = WeightRole {
            scope: ng_scope,
            kind: WeightKind::NGramValue,
        };
        let val_w = require_role(weights, val_role)?;
        let val_3d = require_stream_view(weights, val_role)?;

        let mut enc = TemplateArgBuilder::with_capacity(5);
        enc.push_view("source", &ng_scratch.gathered_3d, false);
        enc.push_tensor("weight", val_3d, false);
        enc.push_opt_tensor(
            "weight_scale",
            val_w.scale.as_ref().map(|s| s.tensor()),
            false,
        );
        enc.push_bound("weight_bound", val_w);
        enc.push_view("out", &ng_scratch.value_3d, true);
        bind_node_args(nodes, ng_nodes.project_value, enc);

        // Node 4: `ngram_gate`
        let (key_norm_t, query_norm_t) = match ng_binding.gate {
            NGramGateForm::Norms => (
                require_stream_view(
                    weights,
                    WeightRole {
                        scope: ng_scope,
                        kind: WeightKind::NGramKeyNorm,
                    },
                )?,
                Some(require_stream_view(
                    weights,
                    WeightRole {
                        scope: ng_scope,
                        kind: WeightKind::NGramQueryNorm,
                    },
                )?),
            ),
            NGramGateForm::Product => (
                require_stream_view(
                    weights,
                    WeightRole {
                        scope: ng_scope,
                        kind: WeightKind::NGramGate,
                    },
                )?,
                None,
            ),
        };

        let mut enc = TemplateArgBuilder::with_capacity(8);
        enc.push_view("hidden", active, false);
        enc.push_view("key", &ng_scratch.key_s_3d, false);
        enc.push_view("value", &ng_scratch.value_2d, false);
        enc.push_tensor("key_norm", key_norm_t, false);
        enc.push_opt_tensor("query_norm", query_norm_t, false);
        enc.push_opt_view(
            "media_mask",
            ng_binding.rule.media_blocking.then(|| {
                scratch
                    .media_mask
                    .as_ref()
                    .expect("media_mask allocated when plan.has_media_mask()")
            }),
            false,
        );
        enc.push_scalar_f32("eps", ng_bufs.epsilon);
        enc.push_view_or_elided(
            "scales",
            ng_scratch.scales.as_ref(),
            &[scratch.rows as u64, 2 * ng_binding.streams],
            true,
        );
        bind_node_args(nodes, ng_nodes.gate, enc);

        // Node 5: `ngram_inject` (with convolution) or `ngram_add` (without)
        if ng_binding.convolution.is_some() {
            let conv_win = ng_arena.conv_window.as_ref().ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "missing NGram conv window arena view for block {block_idx}"
                ))
            })?;
            let conv_norm_t = require_stream_view(
                weights,
                WeightRole {
                    scope: ng_scope,
                    kind: WeightKind::NGramConvolutionNorm,
                },
            )?;
            let conv_w_t = require_stream_view(
                weights,
                WeightRole {
                    scope: ng_scope,
                    kind: WeightKind::NGramConvolution,
                },
            )?;
            let dilation = ng_bufs.dilation.unwrap_or(1);

            let mut enc = TemplateArgBuilder::with_capacity(14);
            enc.push_view("hidden", active, false);
            enc.push_view_or_elided(
                "scales",
                ng_scratch.scales.as_ref(),
                &[scratch.rows as u64, 2 * ng_binding.streams],
                false,
            );
            enc.push_view("value", &ng_scratch.value_2d, false);
            enc.push_tensor("norm", conv_norm_t, false);
            enc.push_tensor("convolution", conv_w_t, false);
            enc.push_dynamic_tensor("segments", DynamicTensorSlot::RecurrentSegments, false);
            enc.push_dynamic_tensor("stop", DynamicTensorSlot::RecurrentStop, false);
            enc.push_dynamic_tensor(
                "previous_bank",
                DynamicTensorSlot::RecurrentPreviousBank,
                false,
            );
            enc.push_dynamic_tensor(
                "previous_tape",
                DynamicTensorSlot::RecurrentPreviousTape,
                false,
            );
            enc.push_dynamic_tensor(
                "following_bank",
                DynamicTensorSlot::RecurrentFollowingBank,
                false,
            );
            enc.push_view("window", conv_win, true);
            enc.push_scalar_u32("dilation", dilation);
            enc.push_scalar_u32("slab_banks", slab_banks);
            enc.push_view("out", next, true);
            bind_node_args(nodes, ng_nodes.apply, enc);
        } else {
            let mut enc = TemplateArgBuilder::with_capacity(4);
            enc.push_view("hidden", active, false);
            enc.push_view_or_elided(
                "scales",
                ng_scratch.scales.as_ref(),
                &[scratch.rows as u64, 2 * ng_binding.streams],
                false,
            );
            enc.push_view("value", &ng_scratch.value_2d, false);
            enc.push_view("out", next, true);
            bind_node_args(nodes, ng_nodes.apply, enc);
        }
        return Ok(!streams_is_a);
    }
    Ok(streams_is_a)
}
