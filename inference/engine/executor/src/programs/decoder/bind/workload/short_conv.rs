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
    let (MixerStageNodes::ShortConv(sc_nodes), MixerProgramSlot::ShortConv(binding)) =
        (block_nodes.mixer, block_slot.mixer())
    else {
        unreachable!("selected ShortConv mixer")
    };
    let sc_scratch = scratch
        .short_conv
        .get(&binding.shape.channels)
        .ok_or_else(|| {
            StepGraphError::DispatchFailed(format!(
                "missing ShortConv scratch for channels={}",
                binding.shape.channels
            ))
        })?;
    let BlockRecurrentSlots::ShortConv { window: win_idx } =
        scratch.block_recurrent_slots[block_idx]
    else {
        return Err(StepGraphError::DispatchFailed(format!(
            "block {block_idx} missing ShortConv recurrent slot mapping"
        )));
    };
    let norm_w = require_weight(weights, block_idx, 0, WeightKind::InputNorm)?;
    let b_w = require_weight(weights, block_idx, 0, WeightKind::ShortConvInputGate)?;
    let c_w = require_weight(weights, block_idx, 0, WeightKind::ShortConvOutputGate)?;
    let x_w = require_weight(weights, block_idx, 0, WeightKind::ShortConvValue)?;
    let conv_w = require_weight(weights, block_idx, 0, WeightKind::RecurrentConvolution)?;

    // Node 1: `short_conv_project`
    let mut enc = TemplateArgBuilder::with_capacity(10);
    enc.push_view("residual", active_hidden(hidden_is_a), false);
    enc.push_view("norm", norm_w.values.tensor(), false);
    enc.push_view("b_weight", b_w.values.tensor(), false);
    enc.push_view("c_weight", c_w.values.tensor(), false);
    enc.push_view("x_weight", x_w.values.tensor(), false);
    enc.push_opt_tensor("b_scale", b_w.scale.as_ref().map(|s| s.tensor()), false);
    enc.push_opt_tensor("c_scale", c_w.scale.as_ref().map(|s| s.tensor()), false);
    enc.push_opt_tensor("x_scale", x_w.scale.as_ref().map(|s| s.tensor()), false);
    enc.push_scalar_f32("eps", mixer_eps);
    enc.push_view_or_elided(
        "out",
        sc_scratch.proj.as_ref(),
        &[scratch.rows as u64, 2 * binding.shape.channels],
        true,
    );
    bind_node_args(nodes, sc_nodes.project, enc);

    // Node 2: `short_conv_rows`
    let mut enc = TemplateArgBuilder::with_capacity(10);
    enc.push_view_or_elided(
        "projection",
        sc_scratch.proj.as_ref(),
        &[scratch.rows as u64, 2 * binding.shape.channels],
        false,
    );
    enc.push_view("convolution", conv_w.values.tensor(), false);
    state.push_window(&mut enc, win_idx)?;
    enc.push_scalar_u32("slab_banks", state.slab_banks());
    enc.push_view("out", &sc_scratch.out_2d, true);
    bind_node_args(nodes, sc_nodes.conv, enc);

    mixer::bind_output(
        nodes,
        layout,
        weights,
        scratch,
        block_idx,
        hidden_is_a,
        has_streams,
        &mixer_sublayer.output,
        sc_nodes.output,
        WeightKind::RecurrentOutput,
        &sc_scratch.out_3d,
        &sc_scratch.out_3d,
        mixer::Output::Projection {
            tail: binding.tail,
            node: sc_nodes.tail,
        },
    )
}
