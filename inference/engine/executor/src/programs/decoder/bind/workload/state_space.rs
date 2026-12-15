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
    let active_hidden = |a: bool| {
        if a {
            &scratch.hidden_a
        } else {
            &scratch.hidden_b
        }
    };
    let (MixerStageNodes::StateSpace(ss_nodes), MixerProgramSlot::StateSpace(binding)) =
        (block_nodes.mixer, block_slot.mixer())
    else {
        unreachable!("selected StateSpace mixer")
    };
    let Operator::StateSpace(ss_contract) = &mixer_sublayer.op else {
        return Err(StepGraphError::DispatchFailed(format!(
            "block {block_idx} mixer contract mismatch (expected StateSpace)"
        )));
    };
    let s = &binding.shape;
    let key = (s.heads, s.head_width, s.groups, s.state);
    let ss_scratch = scratch.state_space.get(&key).ok_or_else(|| {
        StepGraphError::DispatchFailed(format!("missing StateSpace scratch for {key:?}"))
    })?;
    let BlockRecurrentSlots::StateSpace {
        window: win_idx,
        state: state_idx,
        tape: tape_idx,
    } = scratch.block_recurrent_slots[block_idx]
    else {
        return Err(StepGraphError::DispatchFailed(format!(
            "block {block_idx} missing StateSpace recurrent slot mapping"
        )));
    };
    let input_norm = match &mixer_sublayer.input {
        InputNorm::Rms(_) => Some(require_weight(
            weights,
            block_idx,
            0,
            WeightKind::InputNorm,
        )?),
        _ => None,
    };
    let proj_w = require_weight(weights, block_idx, 0, WeightKind::StateSpaceProjection)?;
    let conv_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentConvolution)?;
    let conv_bias_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentConvolutionBias)?;
    let rate_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentDecay)?;
    let tb_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentTimeBias)?;
    let skip_w = require_weight(weights, block_idx, 0, WeightKind::StateSpaceSkip)?;
    let state_norm_role = WeightRole {
        scope: WeightScope::TargetSublayer(SublayerIndex {
            block: block_idx as u32,
            sublayer: 0,
        }),
        kind: WeightKind::StateSpaceNorm,
    };
    let state_norm_3d = require_stream_view(weights, state_norm_role)?;

    // Node 1: `attention_project` (query-only `z | x | B | C | dt`)
    let enc = mixer::projection(
        active_hidden(hidden_is_a),
        input_norm,
        mixer_eps,
        [
            Some((proj_w, &ss_scratch.proj)),
            None,
            None,
            None,
            None,
            None,
        ],
    );
    bind_node_args(nodes, ss_nodes.project, enc);

    // Node 2: `state_space`
    let mut enc = TemplateArgBuilder::with_capacity(16);
    enc.push_view("projection", &ss_scratch.proj, false);
    enc.push_view("convolution", conv_w.values.tensor(), false);
    enc.push_view("convolution_bias", conv_bias_w.values.tensor(), false);
    enc.push_view("rate", rate_w.values.tensor(), false);
    enc.push_view("time_bias", tb_w.values.tensor(), false);
    enc.push_view("skip", skip_w.values.tensor(), false);
    state.push_window(&mut enc, win_idx)?;
    state.push_arena(&mut enc, "state", state_idx)?;
    state.push_arena(&mut enc, "tape", tape_idx)?;
    enc.push_scalar_u32("slab_banks", state.slab_banks());
    enc.push_view("out", &ss_scratch.mixed_3d, true);
    bind_node_args(nodes, ss_nodes.step, enc);

    // Node 3: `state_space_gate`
    let mut enc = TemplateArgBuilder::with_capacity(5);
    enc.push_view("mixed", &ss_scratch.mixed_3d, false);
    enc.push_view("projection", &ss_scratch.proj, false);
    enc.push_view("state_norm", state_norm_3d, false);
    enc.push_scalar_f32("eps", ss_contract.norm.epsilon as f32);
    enc.push_view("out", &ss_scratch.gated_3d, true);
    bind_node_args(nodes, ss_nodes.gate, enc);

    mixer::bind_output(
        nodes,
        layout,
        weights,
        scratch,
        block_idx,
        hidden_is_a,
        has_streams,
        &mixer_sublayer.output,
        ss_nodes.output,
        WeightKind::RecurrentOutput,
        &ss_scratch.gated_3d,
        &ss_scratch.gated_1_3d,
        mixer::Output::Residual {
            node: block_nodes.mixer_tail,
        },
    )
}
