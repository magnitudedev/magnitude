use super::*;
pub(in crate::programs::decoder::bind) mod picked;

use super::mixer::{HistoryShapes, history};
enum History<'a> {
    Shapes(&'a HistoryShapes),
    Live(KvHistoryBinding<'a>, Option<KvHistoryBinding<'a>>),
}

impl StateSource<'_> {
    pub(in crate::programs::decoder::bind) fn push_dense_history(
        self,
        enc: &mut TemplateArgBuilder,
        block_idx: usize,
        binding: crate::AttentionBinding,
    ) -> Result<usize, StepGraphError> {
        use magnitude_state::Codec;
        let source = match self {
            Self::Shapes(s) => History::Shapes(&s.blocks.get(block_idx).and_then(Option::as_ref)
                .ok_or_else(|| StepGraphError::DispatchFailed(format!("missing attention block {block_idx}")))?
                .history),
            Self::Live { state, kv_index, .. } => {
                let (k, v) = history(state, kv_index, block_idx, binding)?;
                History::Live(k, v)
            }
        };
        if !matches!(binding.history.key, Codec::Dense { .. })
            || !matches!(binding.history.value, HistoryValue::Own { codec: Codec::Dense { .. }, .. })
            || matches!(source, History::Shapes(HistoryShapes { value: None, .. }) | History::Live(_, None))
        {
            return Err(StepGraphError::DispatchFailed(format!("expected dense K/V for block {block_idx}")));
        }
        source.push(enc);
        Ok(source.domain())
    }
}

impl History<'_> {
    fn domain(&self) -> usize {
        match self {
            Self::Live(k, _) => k.domain().0,
            Self::Shapes(s) => s.domain,
        }
    }

    fn push(&self, enc: &mut TemplateArgBuilder) {
        let slab_rows = match self {
            Self::Live(k, v) => {
                push_kv_history_args(enc, *k, *v);
                k.slab_rows()
            }
            Self::Shapes(h) => {
                enc.push_view("history_k", &h.key, true);
                enc.push_opt_view("history_v", h.value.as_ref(), true);
                h.slab_rows
            }
        };
        enc.push_scalar_u32("slab_rows", slab_rows.max(1));
    }
}

#[allow(clippy::too_many_arguments)]
pub(in crate::programs::decoder::bind) fn bind<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    block_idx: usize,
    hidden_is_a: bool,
    state: StateSource<'_>,
) -> Result<bool, StepGraphError> {
    let missing =
        || StepGraphError::DispatchFailed(format!("missing attention views for block {block_idx}"));
    let MixerProgramSlot::Attention(binding) = plan.blocks()[block_idx].mixer() else {
        unreachable!("selected attention mixer")
    };
    match state {
        StateSource::Live {
            state,
            kv_index,
            rotary,
            indexer_planes,
        } => {
            let (k, v) = history(state, kv_index, block_idx, binding)?;
            let rot = rotary
                .get(block_idx)
                .and_then(Option::as_ref)
                .ok_or_else(missing)?;
            bind_planes(
                nodes,
                layout,
                decoder,
                plan,
                weights,
                scratch,
                block_idx,
                hidden_is_a,
                History::Live(k, v),
                rot,
                indexer_planes.get(block_idx).and_then(Option::as_ref).and_then(SelectionPlanes::units),
                indexer_planes.get(block_idx).and_then(Option::as_ref).and_then(SelectionPlanes::picked),
            )
        }
        StateSource::Shapes(s) => {
            let a = s
                .blocks
                .get(block_idx)
                .and_then(Option::as_ref)
                .ok_or_else(missing)?;
            bind_planes(
                nodes,
                layout,
                decoder,
                plan,
                weights,
                scratch,
                block_idx,
                hidden_is_a,
                History::Shapes(&a.history),
                &a.rotary,
                a.index.as_ref().and_then(SelectionPlanes::units),
                a.index.as_ref().and_then(SelectionPlanes::picked),
            )
        }
    }
}
#[allow(clippy::too_many_arguments)]
fn bind_planes<T: TemplateView, C, U: TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    block_idx: usize,
    hidden_is_a: bool,
    history: History<'_>,
    rot_bufs: &RotaryBuffers<U>,
    indexer_planes: Option<&IndexerPlaneViews<U>>,
    picked: Option<&PickedPlanes<U>>,
) -> Result<bool, StepGraphError> {
    let block_nodes = &layout.blocks[block_idx];
    let block_slot = &plan.blocks()[block_idx];
    let mixer_sublayer = &decoder.blocks[block_idx].sublayers[0];
    let mixer_eps = input_norm_eps(&mixer_sublayer.input);
    let has_streams = block_slot.block_streams().is_some();
    let active_hidden = |a: bool| {
        if a {
            &scratch.hidden_a
        } else {
            &scratch.hidden_b
        }
    };

    let (MixerStageNodes::Attention(attn_nodes), MixerProgramSlot::Attention(binding)) =
        (block_nodes.mixer, block_slot.mixer())
    else {
        unreachable!("selected Attention mixer")
    };
    let dom_idx = history.domain();
    let Operator::Attention(attn_contract) = &mixer_sublayer.op else {
        return Err(StepGraphError::DispatchFailed(format!(
            "block {block_idx} mixer contract mismatch (expected Attention)"
        )));
    };
    let kv = binding.shape.widths.kv_heads;
    let g = binding.shape.widths.group;
    let w = binding.shape.widths.width;
    let interleaved = matches!(binding.shape.form.gate, GateSpec::Interleaved);
    let sep_gw = separate_gate_width(binding.shape.form.gate, w);
    let attn_scratch = scratch
        .attention
        .get(&AttentionScratchKey::new(&binding))
        .ok_or_else(|| {
            StepGraphError::DispatchFailed(format!(
                "missing Attention scratch for ({kv}, {g}, {w}, {interleaved}, {sep_gw:?})"
            ))
        })?;
    let weight = |kind| require_weight(weights, block_idx, 0, kind);
    let input_norm = has_sublayer_norm(&mixer_sublayer.input)
        .then(|| weight(WeightKind::InputNorm)).transpose()?;
    let q_w = weight(crate::operators::attention::query_segment_kind(attn_contract))?;
    let k_w = binding.key().map(|_| weight(WeightKind::Key)).transpose()?;
    let v_w = binding.value().map(|_| weight(WeightKind::Value)).transpose()?;
    let gate_w = binding.gate().map(|_| weight(WeightKind::AttentionGate)).transpose()?;
    let q_norm = if binding.shape.form.query_norm {
        Some(require_weight(
            weights,
            block_idx,
            0,
            WeightKind::QueryNorm,
        )?)
    } else {
        None
    };
    let k_norm = if binding.shape.form.key_norm {
        Some(require_weight(weights, block_idx, 0, WeightKind::KeyNorm)?)
    } else {
        None
    };
    let sinks_w = if binding.shape.form.sinks {
        Some(require_weight(
            weights,
            block_idx,
            0,
            WeightKind::AttentionSinks,
        )?)
    } else {
        None
    };

    let sel_scratch = if let Some(sel) = binding.selection {
        let sel_key = sel.scratch_key();
        Some(scratch.attention_selection.get(&sel_key).ok_or_else(|| {
            StepGraphError::DispatchFailed(format!(
                "missing Attention selection scratch for {sel_key:?}"
            ))
        })?)
    } else {
        None
    };
    let (iq, ik) = if let Some(buf) = sel_scratch {
        (
            Some((weight(WeightKind::IndexerQuery)?, &buf.indexer_q_2d)),
            Some((weight(WeightKind::IndexerKey)?, &buf.indexer_k_2d)),
        )
    } else {
        (None, None)
    };

    use mixer::projection;
    let fuse_sel = binding.fuses_selection_projections();
    let from_hidden = |segments| projection(active_hidden(hidden_is_a), input_norm, mixer_eps, segments);
    let projected = attn_scratch.projected.as_ref().unwrap_or(&attn_scratch.q_2d);
    let initial = attn_scratch.rank.as_ref().map_or(projected, |rank| &rank.down);
    let enc = from_hidden([
        Some((q_w, initial)),
        gate_w.zip(attn_scratch.gate_2d.as_ref()),
        k_w.map(|w| (w, &attn_scratch.k_2d)),
        v_w.map(|w| (w, &attn_scratch.v_2d)),
        iq.filter(|_| fuse_sel),
        ik.filter(|_| fuse_sel),
    ]);
    bind_node_args(nodes, attn_nodes.project, enc);

    let rank_query = compiled_ops::rank_indexer_query(&binding).is_some();
    if let Some(stage) = attn_nodes.rank {
        let rank = attn_scratch.rank.as_ref().expect("low-rank scratch");
        let mut enc = TemplateArgBuilder::with_capacity(2);
        enc.push_view("rows", &rank.down, false);
        enc.push_view("widened", &rank.wide, true);
        bind_node_args(nodes, stage.wide, enc);
        let (_, eps) = crate::operators::attention::low_rank_query(attn_contract)
            .expect("low-rank query norm");
        let up = weight(crate::operators::attention::query_kind(attn_contract))?;
        let enc = projection(
            &rank.wide,
            Some(weight(WeightKind::QueryDownNorm)?),
            eps as f32,
            [Some((up, projected)), None, None, None, iq.filter(|_| rank_query), None],
        );
        bind_node_args(nodes, stage.up, enc);
    }
    if let Some(node) = attn_nodes.absorb {
        bind_grouped_projection(
            nodes, node, projected, weight(WeightKind::QueryKeys)?, &attn_scratch.q_2d,
            binding.shape.heads(),
        )?;
    }

    if let (Some(sel_nodes), Some(sel), Some(sel_buf)) =
        (attn_nodes.selection, binding.selection, sel_scratch)
    {
        let idx_planes = indexer_planes.ok_or_else(|| {
            StepGraphError::DispatchFailed(format!(
                "missing IndexKeys plane views for Attention block {block_idx}"
            ))
        })?;
        let win_dom_idx = idx_planes.window_domain;
        let blk_dom_idx = idx_planes.block_domain;
        let (idx_scale, idx_q_eps, idx_k_eps) =
            match attn_contract.history.first().map(|h| &h.reads) {
                Some(HistoryReads::Selected(Selection::Own(indexer))) => {
                    let q_eps = match &indexer.query.norm {
                        HeadNorm::Rms(r) => r.epsilon as f32,
                        HeadNorm::L2Clip { epsilon, .. } => *epsilon as f32,
                        HeadNorm::None => mixer_eps,
                    };
                    let k_eps = match &indexer.keys {
                        IndexerKeys::Pooled(p) => match &p.norm {
                            PoolNorm::Pooled(r) => r.epsilon as f32,
                            PoolNorm::Token { norm, .. } => norm.epsilon as f32,
                        },
                        _ => mixer_eps,
                    };
                    (indexer.scale as f32, q_eps, k_eps)
                }
                _ => {
                    return Err(StepGraphError::DispatchFailed(format!(
                        "block {block_idx} Attention contract missing Selected(Own(Indexer))"
                    )));
                }
            };

        if let Some(node) = sel_nodes.project {
            let enc = from_hidden([None, None, None, None, iq.filter(|_| !rank_query), ik]);
            bind_node_args(nodes, node, enc);
        }
        let aux = sel_buf.auxiliary.for_block(&sel);
        if let Some(node) = sel_nodes.auxiliary {
            let heads = aux
                .head_weights
                .map(|dst| weight(WeightKind::IndexerHeadWeights).map(|w| (w, dst)))
                .transpose()?;
            let gate = aux
                .gate
                .map(|dst| weight(WeightKind::IndexerKeyGate).map(|w| (w, dst)))
                .transpose()?;
            let enc = from_hidden([None, None, None, None, heads, gate]);
            bind_node_args(nodes, node, enc);
        }

        let idx_k_norm = weight(WeightKind::IndexerKeyNorm)?;
        let position = sel
            .keys
            .place
            .then(|| weight(WeightKind::IndexerKeyGatePosition))
            .transpose()?;
        let bias = sel
            .keys
            .token_norm
            .then(|| weight(WeightKind::IndexerKeyNormBias))
            .transpose()?;
        let window = picked::Window {
            domain: win_dom_idx,
            rows: &idx_planes.window_keys_3d,
            coords: &idx_planes.window_coords,
            slab: idx_planes.window_slab_rows,
        };
        let enc = picked::pool(
            &sel_buf.indexer_k_2d, aux.gate,
            position.map(|w| w.values.tensor()), idx_k_norm.values.tensor(),
            bias.map(|w| w.values.tensor()), rot_bufs, &scratch.coordinates,
            Some(window), blk_dom_idx, &idx_planes.block_keys, idx_planes.block_slab_rows,
            idx_k_eps, sel.indexer.key_rounding, &sel_buf.latent,
            &sel_buf.latent_rows, &sel_buf.latent_coordinates,
        );
        bind_node_args(nodes, sel_nodes.pool, enc);
        let idx_q_norm = (sel.indexer.query_norm > 0)
            .then(|| weight(WeightKind::IndexerQueryNorm))
            .transpose()?;
        picked::score(
            nodes, sel_nodes.score, sel_nodes.topk, sel.indexer, &sel_buf.indexer_q_3d,
            idx_q_norm.map(|w| w.values.tensor()), aux.head_weights, rot_bufs,
            &scratch.coordinates, &idx_planes.block_keys, blk_dom_idx, idx_planes.block_slab_rows,
            idx_scale, idx_q_eps, &sel_buf.scores, &sel_buf.picks, picked::Picks::Units,
        );
        let blk_rows = idx_planes.block_keys.extents()[0];

        // `unit_reads`
        let mut enc = TemplateArgBuilder::with_capacity(5);
        enc.push_view("picks", &sel_buf.picks, false);
        enc.push_dynamic_tensor(
            "complete",
            DynamicTensorSlot::HistoryComplete(blk_dom_idx),
            false,
        );
        enc.push_opt_view("bitmap", Some(&sel_buf.bitmap), true);
        enc.push_view("units", &sel_buf.units, true);
        enc.push_dim("U", blk_rows.saturating_add(1));
        bind_node_args(nodes, sel_nodes.reads, enc);
    }

    if binding.picked.is_some() != picked.is_some() {
        return Err(StepGraphError::DispatchFailed(format!("block {block_idx} picked planes do not match the admitted source")));
    }
    if let Some(stage) = attn_nodes.picked {
        let planes = picked.expect("picked source");
        let rank = &attn_scratch.rank.as_ref().expect("ranked indexer").wide;
        picked::bind(nodes, stage, planes, block_idx, scratch, binding, attn_contract,
            weights, active_hidden(hidden_is_a), input_norm, mixer_eps, rank, rot_bufs)?;
    }

    let head_norm_eps = crate::operators::attention::head_norm_epsilon(attn_contract, mixer_eps as f64)
        .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))? as f32;
    let v_norm = if binding.shape.form.value_norm {
        Some(attn_scratch.unit_value_norm.as_ref().ok_or_else(|| {
            StepGraphError::DispatchFailed(format!(
                "missing unit value_norm buffer for block {block_idx}"
            ))
        })?)
    } else {
        None
    };
    if let Some(append_node) = attn_nodes.append {
        if binding.shape.form.is_fresh() {
            return Err(StepGraphError::DispatchFailed(format!(
                "block {block_idx} target fail-closed: standalone attention_append and inline fresh_k attention_kv would double-write KV history"
            )));
        }
        let mut enc = TemplateArgBuilder::with_capacity(13);
        enc.push_view("fresh_k", &attn_scratch.k_3d, false);
        enc.push_opt_view(
            "fresh_v",
            if binding.shape.form.projects_values() {
                Some(&attn_scratch.v_3d)
            } else {
                None
            },
            false,
        );
        enc.push_opt_tensor("key_norm", k_norm.map(|w| w.values.tensor()), false);
        enc.push_opt_view("value_norm", v_norm, false);
        enc.push_view("rotary_components", &rot_bufs.components, false);
        enc.push_view("rotary_frequencies", &rot_bufs.frequencies, false);
        enc.push_view("rotary_amplitudes", &rot_bufs.amplitudes, false);
        enc.push_view("coordinates", &scratch.coordinates, false);
        enc.push_dynamic_tensor(
            "destinations",
            DynamicTensorSlot::HistoryDestinations(dom_idx),
            false,
        );
        history.push(&mut enc);
        enc.push_scalar_f32("eps", head_norm_eps);
        picked::rounding(&mut enc, binding.shape.key_rounding);
        bind_node_args(nodes, append_node, enc);
    }

    // Node 2: `attention_kv`
    let mut enc = TemplateArgBuilder::with_capacity(26);
    enc.push_view("q", &attn_scratch.q_4d, false);
    enc.push_opt_view("gate", attn_scratch.gate_4d.as_ref(), false);
    enc.push_opt_view(
        "fresh_k",
        if binding.shape.form.is_fresh() {
            Some(&attn_scratch.k_3d)
        } else {
            None
        },
        false,
    );
    enc.push_opt_view(
        "fresh_v",
        if binding.shape.form.projects_values() {
            Some(&attn_scratch.v_3d)
        } else {
            None
        },
        false,
    );
    enc.push_opt_tensor("query_norm", q_norm.map(|w| w.values.tensor()), false);
    enc.push_opt_tensor("key_norm", k_norm.map(|w| w.values.tensor()), false);
    enc.push_opt_view("value_norm", v_norm, false);
    enc.push_opt_tensor("sinks", sinks_w.map(|w| w.values.tensor()), false);
    enc.push_view("rotary_components", &rot_bufs.components, false);
    enc.push_view("rotary_frequencies", &rot_bufs.frequencies, false);
    enc.push_view("rotary_amplitudes", &rot_bufs.amplitudes, false);
    enc.push_view("coordinates", &scratch.coordinates, false);
    enc.push_dynamic_tensor("visible", DynamicTensorSlot::HistoryVisible(dom_idx), false);
    enc.push_dynamic_tensor("fresh", DynamicTensorSlot::HistoryFresh(dom_idx), false);
    enc.push_opt_view("selection", sel_scratch.map(|s| &s.bitmap), false);
    enc.push_opt_view("selected_rows", picked.map(|p| &scratch.picked[&(p.picker as usize)].picks), false);
    enc.push_opt_view("selected", picked.map(|p| &p.rows), false);
    enc.push_dynamic_tensor(
        "destinations",
        DynamicTensorSlot::HistoryDestinations(dom_idx),
        false,
    );
    history.push(&mut enc);
    enc.push_scalar_u32("selected_slab_rows", picked.map_or(1, |p| p.block_slab_rows));
    enc.push_scalar_u32(
        "block_rows",
        binding.selection.map_or(1u32, |s| s.shape.block as u32),
    );
    enc.push_scalar_f32("eps", head_norm_eps);
    picked::rounding(&mut enc, binding.shape.key_rounding);
    enc.push_scalar_f32("scale", attn_contract.scale as f32);
    enc.push_view("out", &attn_scratch.attended_4d, true);
    bind_node_args(nodes, attn_nodes.kv, enc);

    if let Some(node) = attn_nodes.grouped_output {
        let a = require_weight(weights, block_idx, 0, WeightKind::AttentionOutputGrouped)?;
        bind_grouped_projection(
            nodes, node, &attn_scratch.attended_4d, a, &attn_scratch.output_input,
            binding.output_input().0,
        )?;
    }

    mixer::bind_output(
        nodes,
        layout,
        weights,
        scratch,
        block_idx,
        hidden_is_a,
        has_streams,
        &mixer_sublayer.output,
        attn_nodes.output,
        WeightKind::AttentionOutput,
        &attn_scratch.output_input,
        &attn_scratch.output_input_flat,
        mixer::Output::Projection {
            tail: binding.tail,
            node: attn_nodes.tail,
        },
    )
}
