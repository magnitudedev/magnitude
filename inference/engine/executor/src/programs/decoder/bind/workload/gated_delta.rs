use super::*;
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
    let block_nodes = &layout.blocks[block_idx];
    let block_slot = &plan.blocks()[block_idx];
    let mixer_sublayer = &decoder.blocks[block_idx].sublayers[0];
    let mixer_eps = input_norm_eps(&mixer_sublayer.input);
    let has_streams = block_slot.block_streams().is_some();
    let active_hidden_3d = |a: bool| {
        if a {
            &scratch.hidden_a_3d
        } else {
            &scratch.hidden_b_3d
        }
    };
    let (MixerStageNodes::Recurrent(rec_nodes), MixerProgramSlot::Recurrent(binding)) =
        (block_nodes.mixer, block_slot.mixer())
    else {
        unreachable!("selected Recurrent mixer")
    };
    let Operator::GatedDelta(gd_contract) = &mixer_sublayer.op else {
        return Err(StepGraphError::DispatchFailed(format!(
            "block {block_idx} mixer contract mismatch (expected GatedDelta)"
        )));
    };
    let key = DeltaShape::from(binding);
    let gd_scratch = scratch.gated_delta.get(&key).ok_or_else(|| {
        StepGraphError::DispatchFailed(format!("missing GatedDelta scratch for {key:?}"))
    })?;
    let BlockRecurrentSlots::GatedDelta {
        window: win_idx,
        delta: delta_idx,
        tape: tape_idx,
    } = scratch.block_recurrent_slots[block_idx]
    else {
        return Err(StepGraphError::DispatchFailed(format!(
            "block {block_idx} missing GatedDelta recurrent slot mapping"
        )));
    };
    let input_norm = has_sublayer_norm(&mixer_sublayer.input)
        .then(|| require_weight(weights, block_idx, 0, WeightKind::InputNorm))
        .transpose()?;
    let qkv_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentQueryKeyValue)?;
    let gate_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentGate)?;
    let alpha_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentAlpha)?;
    let beta_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentBeta)?;
    let conv_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentConvolution)?;
    let rate_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentDecay)?;
    let tb_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentTimeBias)?;
    let rn_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentNorm)?;

    let mut step = TemplateArgBuilder::with_capacity(21);
    step.push_dim("NK", key.nk);
    let (bias, lower) = match (&gd_scratch.proj, rec_nodes.expand, binding.form) {
        (DeltaProjection::Packed(packed), None, crate::RecurrentForm::PerHead) => {
            let mut enc = TemplateArgBuilder::with_capacity(10);
            enc.push_view("hidden", active_hidden_3d(hidden_is_a), false);
            enc.push_opt_tensor("input_norm", input_norm.map(|w| w.values.tensor()), false);
            enc.push_view("qkv_weight", qkv_w.values.tensor(), false);
            enc.push_view("gate_weight", gate_w.values.tensor(), false);
            enc.push_view("alpha_weight", alpha_w.values.tensor(), false);
            enc.push_view("beta_weight", beta_w.values.tensor(), false);
            enc.push_bound("qkv_bound", qkv_w);
            enc.push_bound("gate_bound", gate_w);
            let gd_proj_cols = key.projected_cols();
            enc.push_scalar_f32("eps", mixer_eps);
            enc.push_view_or_elided(
                "out",
                packed.as_ref(),
                &[scratch.rows as u64, gd_proj_cols],
                true,
            );
            bind_node_args(nodes, rec_nodes.project, enc);

            step.push_view_or_elided(
                "projection",
                packed.as_ref(),
                &[scratch.rows as u64, gd_proj_cols],
                false,
            );
            (tb_w.values.tensor().clone(), None)
        }
        (
            DeltaProjection::PerChannel { qkv, gate_rank, alpha_rank, beta, gate, decay },
            Some(up),
            crate::RecurrentForm::PerChannel { decay_lower, .. },
        ) => {
            let hidden = if hidden_is_a { &scratch.hidden_a } else { &scratch.hidden_b };
            let project = mixer::projection(
                hidden,
                input_norm,
                mixer_eps,
                [
                    Some((qkv_w, qkv)),
                    Some((gate_w, gate_rank)),
                    Some((alpha_w, alpha_rank)),
                    Some((beta_w, beta)),
                    None,
                    None,
                ],
            );
            bind_node_args(nodes, rec_nodes.project, project);
            for (node, rank, kind, out) in [
                (up.gate, gate_rank, WeightKind::RecurrentGateUp, gate),
                (up.decay, alpha_rank, WeightKind::RecurrentAlphaUp, decay),
            ] {
                let weight = require_weight(weights, block_idx, 0, kind)?;
                bind_grouped_projection(nodes, node, rank, weight, out, 1)?;
            }
            step.push_view("projection", qkv, false);
            step.push_view("beta", beta, false);
            step.push_view("gate", gate, false);
            step.push_view("decay", decay, false);
            let bias = tb_w.values.tensor().reshape(&[key.nv, key.width])
                .map_err(|e| StepGraphError::DispatchFailed(format!("Kimi Delta time bias: {e}")))?;
            (bias, Some(f32::from_bits(decay_lower)))
        }
        _ => unreachable!("recurrent projection and scratch share the selected binding"),
    };
    let mut enc = step;
    enc.push_view("convolution", conv_w.values.tensor(), false);
    enc.push_view("rate", rate_w.values.tensor(), false);
    enc.push_view("time_bias", &bias, false);
    enc.push_view("recurrent_norm", rn_w.values.tensor(), false);
    state.push_window(&mut enc, win_idx)?;
    state.push_arena(&mut enc, "delta", delta_idx)?;
    state.push_arena(&mut enc, "tape", tape_idx)?;
    enc.push_scalar_f32("norm_eps", gd_contract.key_norm_epsilon as f32);
    enc.push_scalar_f32("eps", gd_contract.norm.epsilon as f32);
    if let Some(lower) = lower {
        enc.push_scalar_f32("decay_lower", lower);
    }
    enc.push_scalar_u32("slab_banks", state.slab_banks());
    enc.push_view("out", &gd_scratch.out_3d, true);
    bind_node_args(nodes, rec_nodes.step, enc);

    mixer::bind_output(
        nodes,
        layout,
        weights,
        scratch,
        block_idx,
        hidden_is_a,
        has_streams,
        &mixer_sublayer.output,
        rec_nodes.output,
        WeightKind::RecurrentOutput,
        &gd_scratch.out_3d,
        &gd_scratch.out_1_3d,
        mixer::Output::Residual {
            node: block_nodes.mixer_tail,
        },
    )
}
