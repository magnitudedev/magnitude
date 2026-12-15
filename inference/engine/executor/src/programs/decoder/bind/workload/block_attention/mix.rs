//! Block-attention stream roles shared by typed entries and argument binding.
use super::*;
use magnitude_family_contracts::{
    BlockAttentionNorm, BlockAttentionQueries, BlockAttentionStream as Stream, CrossPassInput,
    MessageControllerPart as Part,
};

struct InputStream {
    index: usize,
    nodes: MixNodes,
    query: Option<WeightKind>,
    controller: Option<Controller>,
    norm: (WeightKind, f32),
}

struct Controller {
    nodes: ControllerNodes,
    stream: Stream,
    rank: u64,
}

impl Controller {
    fn weight(&self, part: Part) -> WeightKind {
        WeightKind::MessageController {
            stream: self.stream,
            part,
        }
    }

    // The grouped projection admits whole 32-column tiles. Narrow dense
    // controllers instead need the full-width, uncapped F32 dot product.
    fn grouped_gates(&self) -> bool {
        self.rank.is_multiple_of(32)
    }
}

fn streams<'a>(
    decoder: &'a Decoder,
    layout: &StepGraphLayout,
    block: usize,
    sublayer: usize,
) -> impl Iterator<Item = InputStream> + 'a {
    let MixerStageNodes::BlockAttention(stage) = layout.blocks[block].mixer else {
        unreachable!("checked block attention stage")
    };
    let InputNorm::BlockAttention(input) = &decoder.blocks[block].sublayers[sublayer].input else {
        unreachable!("checked block attention input")
    };
    let nodes = if sublayer == 0 {
        stage.input
    } else {
        stage.ffn_input
    };
    nodes
        .into_iter()
        .enumerate()
        .filter_map(move |(index, nodes)| {
            let nodes = nodes?;
            let stream = [Stream::Query, Stream::Key, Stream::Value][index];
            let query = match input.queries {
                BlockAttentionQueries::Partial => None,
                BlockAttentionQueries::Single(_) => {
                    Some(WeightKind::BlockAttentionQuery(Stream::Shared))
                }
                BlockAttentionQueries::SplitQkv { .. } => {
                    Some(WeightKind::BlockAttentionQuery(stream))
                }
            };
            let controller = nodes.controller.map(|ctrl| {
                let (stream, rank) = match &input.cross_pass {
                    CrossPassInput::None => {
                        unreachable!("controller node without a cross-pass source")
                    }
                    CrossPassInput::Single(m) => (Stream::Shared, m.controller.rank),
                    CrossPassInput::SplitQkv { query, key, value } => {
                        (stream, [query, key, value][index].controller.rank)
                    }
                };
                Controller {
                    nodes: ctrl,
                    stream,
                    rank,
                }
            });
            let norm = match &input.norm {
                BlockAttentionNorm::Shared(n) => (WeightKind::InputNorm, n.epsilon as f32),
                BlockAttentionNorm::SplitQkv { query, key, value } => (
                    WeightKind::BlockAttentionInputNorm(stream),
                    [query, key, value][index].epsilon as f32,
                ),
            };
            Some(InputStream {
                index,
                nodes,
                query,
                controller,
                norm,
            })
        })
}

pub(super) fn entries(
    region: &RegionEntries<'_>,
    slots: &mut [Option<RegionEntrySourceSpec>],
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: RegionWeights<'_>,
    layout: &StepGraphLayout,
    precision: &PrecisionContract,
) -> Result<(), StepGraphError> {
    let bar = layout
        .block_attention
        .as_ref()
        .expect("block attention layout");
    let ResidualForm::BlockAttention {
        normalize_values, ..
    } = decoder.residual
    else {
        unreachable!()
    };
    let a = plan.embedding().activation;
    let mut emit = |node, spec| set_node(slots, node, spec);
    let copy = || {
        region.bound_entry::<entries::feature_copy::Entry>(
            &entries::feature_copy::Spec {
                a: Element::f32(),
                precision: precision.clone(),
            },
            vec![],
        )
    };
    let mix = || {
        region.bound_entry::<entries::block_attn_res_mix::Entry>(
            &entries::block_attn_res_mix::Spec {
                normalize_values,
                precision: precision.clone(),
            },
            vec![],
        )
    };
    emit(bar.enter, copy())?;
    for (block, stage) in layout.blocks.iter().enumerate() {
        let MixerStageNodes::BlockAttention(stage) = stage.mixer else {
            unreachable!()
        };
        match stage.transition {
            None => {}
            Some(StackTransitionNodes::Snapshot(node)) => emit(node, copy())?,
            Some(StackTransitionNodes::Reset { bank, restore }) => {
                emit(bank, copy())?;
                emit(restore, copy())?;
            }
        }
        for sublayer in 0..2 {
            let weight = |kind| weights.sublayer(block, sublayer as u32, kind);
            for input in streams(decoder, layout, block, sublayer) {
                if let Some(node) = input.nodes.mix {
                    emit(node, mix())?;
                }
                if let Some(controller) = input.controller {
                    let ctrl = controller.nodes;
                    let matrix = |part| weight(controller.weight(part));
                    emit(ctrl.message, mix())?;
                    emit(
                        ctrl.concat,
                        region.bound_entry::<entries::rms_concat::Entry>(
                            &entries::rms_concat::Spec {
                                a,
                                precision: precision.clone(),
                            },
                            vec![],
                        ),
                    )?;
                    emit(
                        ctrl.down,
                        region.bound_entry::<entries::project_rows::Entry>(
                            &matrix(Part::Down)?.project_rows(a, a, precision.clone()),
                            vec![],
                        ),
                    )?;
                    for (node, part) in [(ctrl.gain, Part::Gain), (ctrl.forget, Part::Forget)] {
                        let w = matrix(part)?;
                        if controller.grouped_gates() {
                            emit(
                                node,
                                region.bound_entry::<entries::project_rows::Entry>(
                                    &w.project_rows(a, Element::f32(), precision.clone()),
                                    vec![],
                                ),
                            )?;
                            continue;
                        }
                        if w.bounded {
                            return Err(StepGraphError::DispatchFailed(
                                "controller bound requires whole 32-column tiles".into(),
                            ));
                        }
                        emit(
                            node,
                            region.bound_entry::<entries::readout_project_rows::Entry>(
                                &entries::readout_project_rows::Spec {
                                    a,
                                    ow: w.element,
                                    has_token_rows: false,
                                    has_weight_scale: w.scaled,
                                    precision: precision.clone(),
                                },
                                vec![],
                            ),
                        )?;
                    }
                    emit(
                        ctrl.gate,
                        region.bound_entry::<entries::message_gate_mix::Entry>(
                            &entries::message_gate_mix::Spec {
                                a: Element::f32(),
                                w: Element::f32(),
                                has_gain: true,
                                has_forget: true,
                                has_low: false,
                                has_w_gain: false,
                                has_w_forget: false,
                                precision: precision.clone(),
                            },
                            vec![],
                        ),
                    )?;
                }
                if let Some(node) = input.nodes.norm {
                    emit(
                        node,
                        region.bound_entry::<entries::readout_features_rows::Entry>(
                            &compiled_ops::readout_features_spec(
                                a,
                                weight(input.norm.0)?.element,
                                true,
                                precision.clone(),
                            ),
                            vec![],
                        ),
                    )?;
                }
            }
        }
    }
    if let Some(node) = bar.exit {
        emit(node, mix())?;
    }
    Ok(())
}

fn copy<T: TemplateView>(nodes: &mut Vec<BoundNodeArgs>, node: StepNodeId, input: &T, out: &T) {
    let mut args = TemplateArgBuilder::with_capacity(2);
    args.push_view("input", input, false);
    args.push_view("out", out, true);
    bind_node_args(nodes, node, args);
}

pub(super) fn row<T: TemplateView>(tensor: &T, index: usize) -> Result<T, StepGraphError> {
    tensor
        .slice_rows(index as u64, 1)
        .and_then(|t| t.reshape(&tensor.extents()[1..]))
        .map_err(StepGraphError::DispatchFailed)
}

fn mix<T: TemplateView>(
    nodes: &mut Vec<BoundNodeArgs>,
    node: StepNodeId,
    decoder: &Decoder,
    sources: &T,
    query: &WeightBinding,
    out: &T,
) -> Result<(), StepGraphError> {
    let ResidualForm::BlockAttention { norm_epsilon, .. } = decoder.residual else {
        unreachable!()
    };
    let queries = query
        .values
        .tensor()
        .reshape(&[1, decoder.hidden])
        .map_err(|e| StepGraphError::DispatchFailed(e.to_string()))?;
    let mut args = TemplateArgBuilder::with_capacity(5);
    args.push_view("sources", sources, false);
    args.push_tensor("queries", &queries, false);
    args.push_scalar_f32("eps", norm_epsilon as f32);
    args.push_scalar_f32("scale", 1.0 / (decoder.hidden as f32).sqrt());
    args.push_view("out", out, true);
    bind_node_args(nodes, node, args);
    Ok(())
}

pub(super) fn bind_enter<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    _decoder: &Decoder,
    _weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    hidden_is_a: bool,
) -> Result<bool, StepGraphError> {
    let bar = layout
        .block_attention
        .as_ref()
        .expect("block attention layout");
    let b = scratch
        .block_attention
        .as_ref()
        .expect("block attention scratch");
    let hidden = if hidden_is_a {
        &scratch.hidden_a
    } else {
        &scratch.hidden_b
    };

    copy(nodes, bar.enter, hidden, &row(&b.stack, 0)?);
    Ok(hidden_is_a)
}

pub(super) fn bind_exit<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    hidden_is_a: bool,
) -> Result<bool, StepGraphError> {
    let bar = layout
        .block_attention
        .as_ref()
        .expect("block attention layout");
    let b = scratch
        .block_attention
        .as_ref()
        .expect("block attention scratch");
    let hidden = if hidden_is_a {
        &scratch.hidden_a
    } else {
        &scratch.hidden_b
    };

    if let Some(node) = bar.exit {
        let sources = b
            .stack
            .slice_rows(0, bar.plan.final_sources as u64)
            .map_err(StepGraphError::DispatchFailed)?;
        let query = require_role(
            weights,
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::BlockAttentionQuery(Stream::Shared),
            },
        )?;
        let out = hidden
            .reshape(&[1, scratch.rows as u64, decoder.hidden])
            .map_err(StepGraphError::DispatchFailed)?;
        mix(nodes, node, decoder, &sources, query, &out)?;
    }
    Ok(hidden_is_a)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_input<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    hidden_is_a: bool,
    block: usize,
    sublayer: usize,
) -> Result<bool, StepGraphError> {
    let bar = layout
        .block_attention
        .as_ref()
        .expect("block attention layout");
    let b = scratch
        .block_attention
        .as_ref()
        .expect("block attention scratch");
    let hidden = if hidden_is_a {
        &scratch.hidden_a
    } else {
        &scratch.hidden_b
    };

    let MixerStageNodes::BlockAttention(stage) = layout.blocks[block].mixer else {
        unreachable!()
    };
    let schedule = bar.plan.blocks[block];
    let count = if sublayer == 0 {
        schedule.sources_in
    } else {
        schedule.sources_mid
    };
    let partial = row(&b.stack, count - 1)?;
    let m = scratch.rows as u64;
    let h = decoder.hidden;
    let err = StepGraphError::DispatchFailed;
    if sublayer == 0 {
        match stage.transition {
            None => {}
            Some(StackTransitionNodes::Snapshot(node)) => {
                copy(nodes, node, &partial, b.prelude.as_ref().expect("prelude"))
            }
            Some(StackTransitionNodes::Reset { bank, restore }) => {
                // The completed prefix is immutable. Only the old partial must be restored.
                let n = schedule.bank_sources as u64;
                let source = b
                    .stack
                    .slice_rows(count as u64, n)
                    .and_then(|s| s.reshape(&[n * m, h]))
                    .map_err(err)?;
                let target = b
                    .bank
                    .as_ref()
                    .expect("bank")
                    .slice_rows(0, n)
                    .and_then(|s| s.reshape(&[n * m, h]))
                    .map_err(err)?;
                copy(nodes, bank, &source, &target);
                copy(
                    nodes,
                    restore,
                    b.prelude.as_ref().expect("prelude"),
                    &partial,
                );
            }
        }
    }
    let weight = |kind| require_weight(weights, block, sublayer, kind);
    let sources = b.stack.slice_rows(0, count as u64).map_err(err)?;
    let active = hidden.reshape(&[1, m, h]).map_err(err)?;
    for input in streams(decoder, layout, block, sublayer) {
        let direct = if input.controller.is_some() {
            b.mixed.as_ref().expect("controller destination")
        } else {
            &active
        };
        if let Some(node) = input.nodes.mix {
            mix(
                nodes,
                node,
                decoder,
                &sources,
                weight(input.query.expect("query for mix"))?,
                direct,
            )?;
        }
        let mut dest = if input.query.is_none() {
            partial.clone()
        } else {
            row(direct, 0)?
        };
        if let Some(controller) = input.controller {
            let ctrl = controller.nodes;
            let rank = controller.rank;
            let matrix = |part| weight(controller.weight(part));
            let message = b.message.as_ref().expect("message");
            let bank = b
                .bank
                .as_ref()
                .expect("bank")
                .slice_rows(0, schedule.bank_sources as u64)
                .map_err(err)?;
            mix(
                nodes,
                ctrl.message,
                decoder,
                &bank,
                weight(WeightKind::CrossPassQuery(controller.stream))?,
                message,
            )?;
            let concat = b.concat.as_ref().expect("concat");
            let ResidualForm::BlockAttention { norm_epsilon, .. } = decoder.residual else {
                unreachable!()
            };
            let mut args = TemplateArgBuilder::with_capacity(4);
            args.push_view("a", &dest.reshape(&[1, m, h]).map_err(err)?, false);
            args.push_view("b", message, false);
            args.push_scalar_f32("eps", norm_epsilon as f32);
            args.push_view("out", concat, true);
            bind_node_args(nodes, ctrl.concat, args);

            let buffer = b.low.as_ref().expect("controller features");
            let low = if buffer.extents() == [m, rank] {
                buffer.clone()
            } else {
                buffer
                    .reshape(&[buffer.extents().iter().product()])
                    .and_then(|t| t.slice_rows(0, m * rank))
                    .and_then(|t| t.reshape(&[m, rank]))
                    .map_err(err)?
            };
            bind_grouped_projection(nodes, ctrl.down, concat, matrix(Part::Down)?, &low, 1)?;
            let gates = b.gates.as_ref().expect("controller gates");
            let gain = row(gates, 0)?;
            let forget = row(gates, 1)?;
            for (node, part, out) in [
                (ctrl.gain, Part::Gain, &gain),
                (ctrl.forget, Part::Forget, &forget),
            ] {
                let w = matrix(part)?;
                if controller.grouped_gates() {
                    bind_grouped_projection(nodes, node, &low, w, out, 1)?;
                    continue;
                }
                let mut args = TemplateArgBuilder::with_capacity(6);
                args.push_view("features", &low, false);
                args.push_tensor("weight", w.values.tensor(), false);
                args.push_opt_tensor("token_rows", None, false);
                args.push_opt_tensor("weight_scale", w.scale.as_ref().map(|s| s.tensor()), false);
                args.push_scalar_f32("softcap", 0.);
                args.push_view("logits", out, true);
                bind_node_args(nodes, node, args);
            }
            let mut args = TemplateArgBuilder::with_capacity(9);
            args.push_dim("K", 1);
            args.push_view("dest", &dest, false);
            args.push_view("msg", &row(message, 0)?, false);
            args.push_view("gain", &gain, false);
            args.push_view("forget", &forget, false);
            for name in ["low", "w_gain", "w_forget"] {
                args.push_opt_tensor(name, None, false);
            }
            args.push_view("out", hidden, true);
            bind_node_args(nodes, ctrl.gate, args);
            dest = hidden.clone();
        }
        if let Some(node) = input.nodes.norm {
            let mut args = TemplateArgBuilder::with_capacity(5);
            args.push_view("hidden", &dest.reshape(&[m, 1, h]).map_err(err)?, false);
            args.push_opt_tensor("norm", Some(weight(input.norm.0)?.values.tensor()), false);
            args.push_view("out_rows", &scratch.identity_rows, false);
            args.push_scalar_f32("eps", input.norm.1);
            args.push_view("out", &row(&b.norm, input.index)?, true);
            bind_node_args(nodes, node, args);
        }
    }
    Ok(hidden_is_a)
}
