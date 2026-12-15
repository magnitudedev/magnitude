//! The physical and shape-only binders walk the same stream sites. The
//! previous-site coefficient is a separate sequence from residual turns.
use super::*;

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::programs::decoder::bind) enum StreamState {
    #[default]
    Initial,
    A,
    B,
}

impl StreamState {
    fn current<T>(self, carried: &CarriedStreams<T>) -> &T {
        match self {
            Self::Initial => &carried.initial,
            Self::A => &carried.a,
            Self::B => &carried.b,
        }
    }

    fn advance<'a, T>(&mut self, carried: &'a CarriedStreams<T>) -> (&'a T, &'a T) {
        let previous = self.current(carried);
        *self = match self {
            Self::Initial | Self::B => Self::A,
            Self::A => Self::B,
        };
        (previous, self.current(carried))
    }
}

#[derive(Clone, Copy)]
pub(in crate::programs::decoder::bind) enum Site {
    Mixer,
    FeedForward,
}

impl<T> StreamsScratch<T> {
    fn side(&self, a: bool) -> &T {
        if a {
            &self.streams_a_3d
        } else {
            &self.streams_b_3d
        }
    }
}

fn scratch_for<T, C>(
    scratch: &StepScratchBuffers<T, C>,
) -> Result<&StreamsScratch<T>, StepGraphError> {
    scratch
        .streams
        .as_ref()
        .ok_or_else(|| StepGraphError::DispatchFailed("missing streams scratch".into()))
}

fn hidden<T, C>(scratch: &StepScratchBuffers<T, C>, a: bool) -> &T {
    if a {
        &scratch.hidden_a
    } else {
        &scratch.hidden_b
    }
}

pub(in crate::programs::decoder::bind) fn project<C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<Shape, C>,
    block: usize,
    state: &mut StreamState,
) -> Result<(), StepGraphError> {
    // Both residual sides have identical physical extents. Presence and
    // sequencing of carried inputs must still follow the executed graph.
    let mut a = true;
    for site in [Site::Mixer, Site::FeedForward] {
        mix(
            nodes, layout, decoder, plan, weights, scratch, block, site, true, a, state,
        )?;
        a = join(nodes, layout, scratch, block, site, true, a)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(in crate::programs::decoder::bind) fn mix<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    block: usize,
    site: Site,
    hidden_a: bool,
    streams_a: bool,
    state: &mut StreamState,
) -> Result<(), StepGraphError> {
    let stage = &layout.blocks[block];
    let (mix, sublayer) = match site {
        Site::Mixer => (stage.mixer_stream_mix, 0),
        Site::FeedForward => (stage.ffn_stream_mix, 1),
    };
    let Some(mix) = mix else { return Ok(()) };
    let st = scratch_for(scratch)?;
    let scope = WeightScope::TargetSublayer(SublayerIndex {
        block: block as u32,
        sublayer,
    });
    let target = hidden(scratch, hidden_a);
    let input = st.side(streams_a);
    match plan.blocks()[block].block_streams() {
        Some(BlockStreams::LowRank(binding)) => {
            let entry = match site {
                Site::Mixer => binding.entries().mixer,
                Site::FeedForward => binding.entries().feed_forward.ok_or_else(|| {
                    StepGraphError::DispatchFailed(format!(
                        "block {block} missing FFN stream mix site"
                    ))
                })?,
            };
            let eps = input_norm_eps(&decoder.blocks[block].sublayers[sublayer as usize].input);
            bind_stream_mix_low_rank(nodes, mix, entry, scope, eps, weights, input, st, target)
        }
        Some(BlockStreams::Sinkhorn(binding)) => {
            let StreamMixScratch::Sinkhorn { comb, carried } = &st.mix else {
                return Err(StepGraphError::DispatchFailed(
                    "missing Sinkhorn storage".into(),
                ));
            };
            let (previous, next) = match (binding.carried() > 0, carried) {
                (true, Some(carry)) => {
                    let (previous, next) = state.advance(carry);
                    (Some(previous), Some(next))
                }
                (false, None) => (None, None),
                _ => {
                    return Err(StepGraphError::DispatchFailed(
                        "Sinkhorn carry disagrees with plan".into(),
                    ));
                }
            };
            let weight = |kind| require_role(weights, WeightRole { scope, kind });
            let mut enc = TemplateArgBuilder::with_capacity(12);
            enc.push_view("hidden", input, false);
            enc.push_opt_view("previous", previous, false);
            enc.push_tensor(
                "function",
                weight(WeightKind::HyperConnectionFunction)?.values.tensor(),
                false,
            );
            enc.push_tensor(
                "base",
                weight(WeightKind::HyperConnectionBase)?.values.tensor(),
                false,
            );
            enc.push_tensor(
                "scale",
                weight(WeightKind::HyperConnectionScale)?.values.tensor(),
                false,
            );
            enc.push_scalar_f32("eps", binding.mixing.epsilon);
            enc.push_scalar_f32("norm_eps", binding.mixing.norm_epsilon);
            enc.push_scalar_u32("iterations", binding.mixing.iterations);
            enc.push_view("input", target, true);
            enc.push_opt_view("carried", next, true);
            enc.push_view("join_post", &st.inject, true);
            enc.push_view("join_comb", comb, true);
            bind_node_args(nodes, mix.primary, enc);
            Ok(())
        }
        None => Err(StepGraphError::DispatchFailed(format!(
            "block {block} missing stream mix binding"
        ))),
    }
}

pub(in crate::programs::decoder::bind) fn join<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    scratch: &StepScratchBuffers<T, C>,
    block: usize,
    site: Site,
    hidden_a: bool,
    streams_a: bool,
) -> Result<bool, StepGraphError> {
    let stage = &layout.blocks[block];
    let node = match site {
        Site::Mixer => stage.mixer_stream_join,
        Site::FeedForward => stage.ffn_stream_join,
    };
    let Some(node) = node else {
        return Ok(streams_a);
    };
    let st = scratch_for(scratch)?;
    let value = match site {
        Site::Mixer => &st.mixer_proj_f32,
        Site::FeedForward => hidden(scratch, hidden_a),
    };
    let comb = match &st.mix {
        StreamMixScratch::LowRank { .. } => None,
        StreamMixScratch::Sinkhorn { comb, .. } => Some(comb),
    };
    let mut enc = TemplateArgBuilder::with_capacity(5);
    enc.push_view("residual", st.side(streams_a), false);
    enc.push_view("y", value, false);
    enc.push_view("post", &st.inject, false);
    enc.push_opt_view("comb", comb, false);
    enc.push_view("result", st.side(!streams_a), true);
    bind_node_args(nodes, node, enc);
    Ok(!streams_a)
}

#[allow(clippy::too_many_arguments)]
pub(in crate::programs::decoder::bind) fn exit<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    hidden_a: bool,
    streams_a: bool,
    state: &StreamState,
) -> Result<(), StepGraphError> {
    if let Some(mix) = layout.exit_stream_mix {
        let st = scratch_for(scratch)?;
        let entry = plan
            .blocks()
            .iter()
            .find_map(|block| match block.block_streams() {
                Some(BlockStreams::LowRank(binding)) => binding.entries().exit,
                _ => None,
            })
            .ok_or_else(|| StepGraphError::DispatchFailed("missing low-rank exit site".into()))?;
        let ExitNorm::HyperConnectionHead(head) = &decoder.exit.norm else {
            return Err(StepGraphError::DispatchFailed(
                "missing stream exit norm".into(),
            ));
        };
        let magnitude_family_contracts::ExitSite::Own(site) = &head.site else {
            return Err(StepGraphError::DispatchFailed(
                "missing low-rank exit weights".into(),
            ));
        };
        bind_stream_mix_low_rank(
            nodes,
            mix,
            entry,
            WeightScope::Target,
            site.norm.epsilon as f32,
            weights,
            st.side(streams_a),
            st,
            hidden(scratch, hidden_a),
        )?;
    }
    if let Some(node) = layout.exit_stream_collapse {
        let st = scratch_for(scratch)?;
        let exit = plan
            .blocks()
            .iter()
            .find_map(|block| match block.block_streams() {
                Some(BlockStreams::Sinkhorn(binding)) => Some(binding.exit),
                _ => None,
            })
            .ok_or_else(|| StepGraphError::DispatchFailed("missing Sinkhorn exit".into()))?;
        let StreamMixScratch::Sinkhorn { carried, .. } = &st.mix else {
            return Err(StepGraphError::DispatchFailed(
                "missing Sinkhorn exit storage".into(),
            ));
        };
        let pre = if exit.previous() > 0 {
            let carry = carried.as_ref().ok_or_else(|| {
                StepGraphError::DispatchFailed("last-pre exit requires a carried input".into())
            })?;
            Some(state.current(carry))
        } else {
            None
        };
        let mut enc = TemplateArgBuilder::with_capacity(3);
        enc.push_view("hidden", st.side(streams_a), false);
        enc.push_opt_view("pre", pre, false);
        enc.push_view("result", hidden(scratch, hidden_a), true);
        bind_node_args(nodes, node, enc);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn bind_stream_mix_low_rank<T: TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    mix_nodes: compiled_ops::StreamMixStageNodes,
    site: crate::operators::streams::SiteEntryBindings,
    scope: WeightScope,
    eps: f32,
    weights: &TargetWeights,
    streams_in_3d: &T,
    streams_scratch: &StreamsScratch<T>,
    collapsed_out: &T,
) -> Result<(), StepGraphError> {
    let StreamMixScratch::LowRank { low, inverse } = &streams_scratch.mix else {
        return Err(StepGraphError::DispatchFailed(
            "missing low-rank storage".into(),
        ));
    };
    let norm_role = WeightRole {
        scope,
        kind: WeightKind::HyperConnectionNorm,
    };
    let norm_t = require_stream_view(weights, norm_role)?;
    let down_w = require_role(
        weights,
        WeightRole {
            scope,
            kind: WeightKind::HyperConnectionDown,
        },
    )?;
    let up_w = require_role(
        weights,
        WeightRole {
            scope,
            kind: WeightKind::HyperConnectionUp,
        },
    )?;
    let inject_w = if site.down.injected() {
        Some(require_role(
            weights,
            WeightRole {
                scope,
                kind: WeightKind::HyperConnectionInject,
            },
        )?)
    } else {
        None
    };

    let mut enc = TemplateArgBuilder::with_capacity(8);
    enc.push_view("hidden", streams_in_3d, false);
    enc.push_tensor("norm", norm_t, false);
    enc.push_tensor("down_weight", down_w.values.tensor(), false);
    enc.push_opt_tensor("inject_weight", inject_w.map(|w| w.values.tensor()), false);
    let m = streams_in_3d.extents()[0];
    let s = streams_in_3d.extents()[1];
    let rank = down_w.values.tensor().extents()[0];
    enc.push_scalar_f32("eps", eps);
    enc.push_view_or_elided("low", low.as_ref(), &[m, rank], true);
    enc.push_opt_view(
        "inject",
        site.down.injected().then_some(&streams_scratch.inject),
        true,
    );
    enc.push_view_or_elided("inverse", inverse.as_ref(), &[m, s], true);
    bind_node_args(nodes, mix_nodes.primary, enc);

    let up_node = mix_nodes.up.ok_or_else(|| {
        StepGraphError::DispatchFailed("LowRankGated stream mix missing up node".into())
    })?;
    let mut enc = TemplateArgBuilder::with_capacity(6);
    enc.push_view_or_elided("low", low.as_ref(), &[m, rank], false);
    enc.push_tensor("up_weight", up_w.values.tensor(), false);
    enc.push_view("hidden", streams_in_3d, false);
    enc.push_view_or_elided("inverse", inverse.as_ref(), &[m, s], false);
    enc.push_tensor("norm", norm_t, false);
    enc.push_view("collapsed", collapsed_out, true);
    bind_node_args(nodes, up_node, enc);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sinkhorn_carry_restarts_from_an_immutable_seed_and_never_aliases_its_output() {
        let seed = crate::operators::streams::initial_pre(2, 3).unwrap();
        assert_eq!(
            seed,
            [1f32, 0., 0., 1., 0., 0.]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>()
        );
        let carry = CarriedStreams {
            initial: 0,
            a: 1,
            b: 2,
        };
        for _ in 0..2 {
            let mut state = StreamState::default();
            for expected in [(0, 1), (1, 2), (2, 1), (1, 2)] {
                let (input, output) = state.advance(&carry);
                assert_eq!((*input, *output), expected);
                assert_eq!(*state.current(&carry), *output);
            }
        }
    }
}
