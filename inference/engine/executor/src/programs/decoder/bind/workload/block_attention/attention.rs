//! Block-attention projections, recurrent windows and relative-position attention.
//! Both allocation-free shape templates and live launches follow the same views.
use super::*;
use crate::programs::decoder::bind::storage::BlockAttentionKey;
use magnitude_family_contracts::{CausalShortConv, HistoryRows, RowProducer, ValueNorm};

pub(super) fn entries(
    region: &RegionEntries<'_>,
    slots: &mut [Option<RegionEntrySourceSpec>],
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: RegionWeights<'_>,
    layout: &StepGraphLayout,
    precision: &PrecisionContract,
) -> Result<(), StepGraphError> {
    use WeightKind::*;
    let f = Element::f32();
    for (i, block) in layout.blocks.iter().enumerate() {
        let MixerStageNodes::BlockAttention(n) = block.mixer else {
            unreachable!()
        };
        let MixerProgramSlot::Attention(binding) = plan.blocks()[i].mixer() else {
            unreachable!()
        };
        let a = binding.activation;
        let rel = weights.mixer(i, RelativeBiasProjection)?;
        if rel.element != a || rel.scaled {
            return Err(StepGraphError::DispatchFailed(format!(
                "block {i} relative projection requires dense {a:?}, got {:?}",
                rel.element
            )));
        }
        for (node, kind, y) in [
            (Some(n.query), Query, a),
            (Some(n.key), Key, a),
            (Some(n.value), Value, a),
            (Some(n.gate), AttentionGate, a),
            (Some(n.sinks), AttentionSinks, f),
            (Some(n.relative), RelativeQuery, a),
            (n.key_taps, KeyShortConvDynamic, f),
            (n.value_taps, ValueShortConvDynamic, f),
            (Some(n.output), AttentionOutput, a),
        ] {
            if let Some(node) = node {
                let spec = weights
                    .mixer(i, kind)?
                    .project_rows(a, y, precision.clone());
                set_node(
                    slots,
                    node,
                    region.bound_entry::<entries::project_rows::Entry>(&spec, vec![]),
                )?;
            }
        }
        let residual = matches!(decoder.blocks[i].sublayers[0].output, OutputForm::Residual);
        for (node, a, y, accumulate, has_dynamic_taps) in [
            (n.key_conv, a, a, false, n.key_taps.is_some()),
            (n.value_conv, a, a, false, n.value_taps.is_some()),
            (n.post, a, f, residual, false),
            (block.ffn_post.unwrap(), f, f, true, false),
        ] {
            let spec = entries::causal_short_conv::Spec {
                a,
                y,
                accumulate,
                has_dynamic_taps,
                precision: precision.clone(),
            };
            set_node(
                slots,
                node,
                region.bound_entry::<entries::causal_short_conv::Entry>(&spec, vec![]),
            )?;
        }
        let prep = entries::inkling_head_prep::Spec {
            a,
            y: a,
            has_q_scale: true,
            has_k_scale: false,
            has_r_scale: true,
            has_v: true,
            has_r: true,
            has_v_out: true,
            has_r_out: true,
            precision: precision.clone(),
        };
        set_node(
            slots,
            n.prep,
            region.bound_entry::<entries::inkling_head_prep::Entry>(&prep, vec![]),
        )?;
        let kv = entries::attention_rel_bias::Spec {
            a,
            gate_fn: entries::attention_rel_bias::GateFunction::Sigmoid,
            has_gate: true,
            has_sinks: true,
            has_rel_bias: false,
            has_rel_query: true,
            has_rel_proj: true,
            precision: precision.clone(),
        };
        set_node(
            slots,
            n.kv,
            region.bound_entry::<entries::attention_rel_bias::Entry>(&kv, vec![]),
        )?;
    }
    Ok(())
}

fn reshape<T: TemplateView>(t: &T, shape: &[u64]) -> Result<T, StepGraphError> {
    t.reshape(shape).map_err(StepGraphError::DispatchFailed)
}

#[allow(clippy::too_many_arguments)]
fn conv<T: TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    node: StepNodeId,
    input: &T,
    weight: &WeightBinding,
    taps: Option<&T>,
    conv: &CausalShortConv,
    state: StateSource<'_>,
    slot: usize,
    output: &T,
) -> Result<(), StepGraphError> {
    let t = state
        .arena_shape(slot)
        .and_then(|s| s.get(1))
        .and_then(|n| n.checked_sub(conv.kernel_size - 1))
        .ok_or_else(|| {
            StepGraphError::DispatchFailed(format!("missing or undersized recurrent window {slot}"))
        })?;
    let w = weight.values.tensor();
    let shape = [input.extents()[0], w.extents()[0]];
    let mut enc = TemplateArgBuilder::with_capacity(14);
    enc.push_dim("T", t);
    enc.push_dim("HD", conv.dynamic.as_ref().map_or(1, |d| d.heads));
    enc.push_view("input", &reshape(input, &shape)?, false);
    enc.push_tensor("convolution", w, false);
    enc.push_opt_view("dynamic_taps", taps, false);
    state.push_window(&mut enc, slot)?;
    enc.push_view("output", &reshape(output, &shape)?, true);
    enc.push_scalar_f32("residual_scale", conv.residual_scale as f32);
    enc.push_scalar_u32("slab_banks", state.slab_banks());
    bind_node_args(nodes, node, enc);
    Ok(())
}

fn clip(norm: &HeadNorm) -> (f32, f32) {
    let HeadNorm::L2Clip {
        threshold, epsilon, ..
    } = norm
    else {
        unreachable!("admitted L2 clip")
    };
    (*threshold as f32, *epsilon as f32)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    i: usize,
    hidden_is_a: bool,
    state: StateSource<'_>,
) -> Result<bool, StepGraphError> {
    use WeightKind::*;
    let MixerStageNodes::BlockAttention(n) = layout.blocks[i].mixer else {
        unreachable!()
    };
    let MixerProgramSlot::Attention(binding) = plan.blocks()[i].mixer() else {
        unreachable!()
    };
    let BlockRecurrentSlots::BlockAttention {
        key,
        value,
        attention_post,
        ..
    } = scratch.block_recurrent_slots[i]
    else {
        unreachable!()
    };
    let sub = &decoder.blocks[i].sublayers[0];
    let Operator::Attention(a) = &sub.op else {
        unreachable!()
    };
    let HistoryRows::Own(RowProducer::Projected(rows)) = &a.fresh().rows else {
        unreachable!()
    };
    let kc = rows.key_conv.as_ref().unwrap();
    let vc = rows.value_conv.as_ref().unwrap();
    let rel = a.relative_bias.as_ref().unwrap();
    let (h, kv, w, dr) = (a.heads, a.kv_heads, a.width, rel.d_rel);
    let m = scratch.rows as u64;
    let g = h / kv;
    let bar = scratch.block_attention.as_ref().unwrap();
    let att = &scratch.attention[&AttentionScratchKey::new(&binding)];
    let aux = &bar.attention[&BlockAttentionKey::new(a, dr, kc, vc)];
    let weight = |kind| require_weight(weights, i, 0, kind);
    let query = mix::row(&bar.norm, 0)?;
    let split = n.input[1].is_some();
    let k = mix::row(&bar.norm, if split { 1 } else { 0 })?;
    let v = mix::row(&bar.norm, if split { 2 } else { 0 })?;
    for (node, source, kind, out) in [
        (n.query, &query, Query, &att.q_2d),
        (n.key, &k, Key, &att.k_2d),
        (n.value, &v, Value, &att.v_2d),
        (n.gate, &query, AttentionGate, att.gate_2d.as_ref().unwrap()),
        (n.sinks, &query, AttentionSinks, &aux.sinks),
        (n.relative, &query, RelativeQuery, &aux.relative),
    ] {
        bind_grouped_projection(nodes, node, source, weight(kind)?, out, 1)?;
    }
    if let Some(node) = n.key_taps {
        bind_grouped_projection(
            nodes,
            node,
            &k,
            weight(KeyShortConvDynamic)?,
            aux.key_taps.as_ref().unwrap(),
            1,
        )?;
    }
    if let Some(node) = n.value_taps {
        bind_grouped_projection(
            nodes,
            node,
            &v,
            weight(ValueShortConvDynamic)?,
            aux.value_taps.as_ref().unwrap(),
            1,
        )?;
    }
    conv(
        nodes,
        n.key_conv,
        &att.k_2d,
        weight(KeyShortConv)?,
        aux.key_taps.as_ref(),
        kc,
        state,
        key,
        &aux.key_conv,
    )?;
    conv(
        nodes,
        n.value_conv,
        &att.v_2d,
        weight(ValueShortConv)?,
        aux.value_taps.as_ref(),
        vc,
        state,
        value,
        &aux.value_conv,
    )?;
    let (qt, qe) = clip(&a.query_norm);
    let (kt, ke) = clip(&rows.key_norm);
    let (rt, re) = clip(&rel.rel_clip);
    let ValueNorm::RmsUnweighted(rms) = rows.value_norm else {
        unreachable!()
    };
    let (floor, alpha) = a
        .log_scale
        .map_or((1., 0.), |l| (l.floor as f32, l.alpha as f32));
    let mut enc = TemplateArgBuilder::with_capacity(22);
    enc.push_dim("SK", 1);
    enc.push_view("q", &reshape(&att.q_2d, &[m, h, w])?, false);
    enc.push_opt_tensor("q_scale", Some(weight(QueryNorm)?.values.tensor()), false);
    enc.push_view("k", &aux.key_conv, false);
    enc.push_opt_tensor("k_scale", None, false);
    enc.push_opt_view("v", Some(&aux.value_conv), false);
    enc.push_opt_view("r", Some(&aux.relative), false);
    enc.push_opt_tensor(
        "r_scale",
        Some(weight(RelativeQueryNorm)?.values.tensor()),
        false,
    );
    enc.push_view("coordinates", &scratch.coordinates, false);
    for (name, value) in [
        ("q_threshold", qt),
        ("q_eps", qe),
        ("k_threshold", kt),
        ("k_eps", ke),
        ("v_eps", rms.epsilon as f32),
        ("r_threshold", rt),
        ("r_eps", re),
        ("log_floor", floor),
        ("log_alpha", alpha),
    ] {
        enc.push_scalar_f32(name, value);
    }
    enc.push_view("q_out", &aux.query_ready, true);
    enc.push_view("k_out", &att.k_3d, true);
    enc.push_opt_view("v_out", Some(&att.v_3d), true);
    enc.push_opt_view("r_out", Some(&aux.relative_ready), true);
    bind_node_args(nodes, n.prep, enc);

    let mut history = TemplateArgBuilder::with_capacity(3);
    let domain = state.push_dense_history(&mut history, i, binding)?;
    let mut enc = TemplateArgBuilder::with_capacity(17);
    enc.push_dim("EXT", 0);
    enc.push_view("query", &reshape(&aux.query_ready, &[m, kv, g, w])?, false);
    enc.push_opt_view("gate", att.gate_4d.as_ref(), false);
    enc.push_view("fresh_k", &att.k_3d, false);
    enc.push_view("fresh_v", &att.v_3d, false);
    enc.push_opt_tensor("rel_bias", None, false);
    enc.push_opt_view(
        "rel_query",
        Some(&reshape(&aux.relative_ready, &[m, kv, g, dr])?),
        false,
    );
    enc.push_opt_tensor(
        "rel_proj",
        Some(weight(RelativeBiasProjection)?.values.tensor()),
        false,
    );
    enc.push_opt_view("sinks", Some(&reshape(&aux.sinks, &[m, kv, g])?), false);
    enc.push_dynamic_tensor("visible", DynamicTensorSlot::HistoryVisible(domain), false);
    enc.push_dynamic_tensor("fresh", DynamicTensorSlot::HistoryFresh(domain), false);
    enc.push_dynamic_tensor(
        "destinations",
        DynamicTensorSlot::HistoryDestinations(domain),
        false,
    );
    enc.args.extend(history.args);
    enc.push_scalar_f32("scale", a.scale as f32);
    enc.push_view("out", &att.attended_4d, true);
    bind_node_args(nodes, n.kv, enc);

    // All mix consumers have run. Reuse the activation-typed Q stream for Wo.
    bind_grouped_projection(
        nodes,
        n.output,
        &att.attended_4d,
        weight(AttentionOutput)?,
        &query,
        1,
    )?;
    let schedule = &layout.block_attention.as_ref().unwrap().plan.blocks[i];
    conv(
        nodes,
        n.post,
        &query,
        weight(PostShortConv)?,
        None,
        sub.post_conv.as_ref().unwrap(),
        state,
        attention_post,
        &mix::row(&bar.stack, schedule.sources_mid - 1)?,
    )?;
    Ok(hidden_is_a)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_ffn_post<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    _plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    i: usize,
    hidden_is_a: bool,
    state: StateSource<'_>,
) -> Result<bool, StepGraphError> {
    let BlockRecurrentSlots::BlockAttention { ffn_post, .. } = scratch.block_recurrent_slots[i]
    else {
        unreachable!()
    };
    let bar = scratch.block_attention.as_ref().unwrap();
    let schedule = &layout.block_attention.as_ref().unwrap().plan.blocks[i];
    let input = if hidden_is_a {
        &scratch.hidden_a
    } else {
        &scratch.hidden_b
    };
    conv(
        nodes,
        layout.blocks[i].ffn_post.unwrap(),
        input,
        require_weight(weights, i, 1, WeightKind::PostShortConv)?,
        None,
        decoder.blocks[i].sublayers[1].post_conv.as_ref().unwrap(),
        state,
        ffn_post,
        &mix::row(&bar.stack, schedule.sources_mid - 1)?,
    )?;
    Ok(hidden_is_a)
}
