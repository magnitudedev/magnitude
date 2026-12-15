use super::*;
use crate::programs::decoder::builder::block_attention::{
    ControllerNodes, MixNodes, StackTransitionNodes,
};

mod attention;
mod mix;

pub(in crate::programs::decoder::bind) fn entries(
    region: &RegionEntries<'_>,
    slots: &mut [Option<RegionEntrySourceSpec>],
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: RegionWeights<'_>,
    layout: &StepGraphLayout,
    precision: &PrecisionContract,
) -> Result<(), StepGraphError> {
    if layout.block_attention.is_some() {
        mix::entries(region, slots, decoder, plan, weights, layout, precision)?;
        attention::entries(region, slots, decoder, plan, weights, layout, precision)?;
    }
    Ok(())
}

pub(in crate::programs::decoder::bind) fn bind_enter<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    hidden_is_a: bool,
) -> Result<bool, StepGraphError> {
    if layout.block_attention.is_some() {
        mix::bind_enter(nodes, layout, decoder, weights, scratch, hidden_is_a)
    } else {
        Ok(hidden_is_a)
    }
}

pub(in crate::programs::decoder::bind) fn bind_exit<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    hidden_is_a: bool,
) -> Result<bool, StepGraphError> {
    if layout
        .block_attention
        .as_ref()
        .and_then(|l| l.exit)
        .is_some()
    {
        mix::bind_exit(nodes, layout, decoder, weights, scratch, hidden_is_a)
    } else {
        Ok(hidden_is_a)
    }
}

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
    let hidden_is_a = mix::bind_input(
        nodes,
        layout,
        decoder,
        weights,
        scratch,
        hidden_is_a,
        block_idx,
        0,
    )?;
    let hidden_is_a = attention::bind(
        nodes,
        layout,
        decoder,
        plan,
        weights,
        scratch,
        block_idx,
        hidden_is_a,
        state,
    )?;
    mix::bind_input(
        nodes,
        layout,
        decoder,
        weights,
        scratch,
        hidden_is_a,
        block_idx,
        1,
    )
}

pub(in crate::programs::decoder::bind) fn bind_ffn_post<T: TemplateView, C>(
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
    attention::bind_ffn_post(
        nodes,
        layout,
        decoder,
        plan,
        weights,
        scratch,
        block_idx,
        hidden_is_a,
        state,
    )
}
