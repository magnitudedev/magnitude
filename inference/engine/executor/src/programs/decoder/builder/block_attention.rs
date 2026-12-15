//! Block-attention sublayers use a source stack across visits. Keep the
//! projection and production bindings on the same ordered set of handles.
use super::*;
use crate::operators::block_attn_res::BlockAttnResPlan;
use magnitude_family_contracts::{
    BlockAttentionInput, BlockAttentionNorm, BlockAttentionQueries, BlockTransition,
    CrossPassInput, GateFunction, HeadNorm, HistoryRows, MediaRowAttention, OutputProjection,
    QueryProjection, Rotary, RowProducer, RowRounding, ValueNorm, ValueSource,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BlockAttentionLayout {
    pub plan: BlockAttnResPlan,
    pub enter: StepNodeId,
    pub exit: Option<StepNodeId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StackTransitionNodes {
    Snapshot(StepNodeId),
    Reset {
        bank: StepNodeId,
        restore: StepNodeId,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControllerNodes {
    pub message: StepNodeId,
    pub concat: StepNodeId,
    pub down: StepNodeId,
    pub gain: StepNodeId,
    pub forget: StepNodeId,
    pub gate: StepNodeId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixNodes {
    pub mix: Option<StepNodeId>,
    pub controller: Option<ControllerNodes>,
    pub norm: Option<StepNodeId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockAttentionNodes {
    pub transition: Option<StackTransitionNodes>,
    pub input: [Option<MixNodes>; 3],
    pub query: StepNodeId,
    pub key: StepNodeId,
    pub value: StepNodeId,
    pub gate: StepNodeId,
    pub sinks: StepNodeId,
    pub relative: StepNodeId,
    pub key_taps: Option<StepNodeId>,
    pub value_taps: Option<StepNodeId>,
    pub key_conv: StepNodeId,
    pub value_conv: StepNodeId,
    pub prep: StepNodeId,
    pub kv: StepNodeId,
    pub output: StepNodeId,
    pub post: StepNodeId,
    pub ffn_input: [Option<MixNodes>; 3],
}

impl BlockAttentionNodes {
    pub fn tail(self) -> StepNodeId {
        let ffn = self.ffn_input[0].expect("shared FFN source");
        ffn.controller
            .map(|c| c.gate)
            .or(ffn.mix)
            .expect("FFN query")
    }
}

pub(super) fn schedule(decoder: &Decoder) -> Result<BlockAttnResPlan, UnsupportedModel> {
    let invalid = UnsupportedModel::UnsupportedResidualForm {
        form: "block-attention",
    };
    if decoder.blocks.is_empty()
        || decoder.entry.per_layer.is_some()
        || !matches!(decoder.exit.norm, ExitNorm::BlockAttention { .. })
        || !matches!(decoder.residual, ResidualForm::BlockAttention { block_size, norm_epsilon, .. }
            if block_size > 0 && norm_epsilon > 0. && norm_epsilon.is_finite())
    {
        return Err(invalid);
    }
    let plan = BlockAttnResPlan::of(decoder).map_err(|_| invalid.clone())?;
    if plan.max_sources > 64 || plan.max_bank > 64 {
        return Err(invalid);
    }
    for (idx, block) in decoder.blocks.iter().enumerate() {
        let [a, f] = block.sublayers.as_slice() else {
            return Err(invalid);
        };
        let (Operator::Attention(attn), Operator::RoutedFfn(routed)) = (&a.op, &f.op) else {
            return Err(invalid);
        };
        let InputNorm::BlockAttention(ai) = &a.input else {
            return Err(invalid);
        };
        if block.sublayers.iter().any(|s| match &s.input {
            InputNorm::BlockAttention(input) => match &input.cross_pass {
                CrossPassInput::None => false,
                CrossPassInput::Single(m) => m.controller.rank == 0,
                CrossPassInput::SplitQkv { query, key, value } => {
                    [query, key, value].iter().any(|m| m.controller.rank == 0)
                }
            },
            _ => true,
        }) || matches!(ai.cross_pass, CrossPassInput::Single(_))
            || !matches!(
                &f.input,
                InputNorm::BlockAttention(BlockAttentionInput {
                    queries: BlockAttentionQueries::Single(_),
                    norm: BlockAttentionNorm::Shared(_),
                    cross_pass: CrossPassInput::None | CrossPassInput::Single(_),
                })
            )
            || !matches!(f.output, OutputForm::Residual)
            || routed.shared.is_some()
            || routed.latent.is_some()
            || routed.expert_output_norm.is_some()
            || routed.input_basis.is_some()
            || block.sublayers.iter().any(|s| {
                s.post_conv
                    .as_ref()
                    .is_none_or(|c| c.dynamic.is_some() || c.kernel_size == 0)
            })
        {
            return Err(invalid);
        }
        let bad = || UnsupportedModel::UnsupportedOperator {
            block: idx,
            sublayer: 0,
            operator: a.op.name(),
            reason: "block attention needs direct causal K/V, convolution and relative-bias head preparation",
        };
        let [source] = attn.history.as_slice() else {
            return Err(bad());
        };
        let HistoryRows::Own(RowProducer::Projected(rows)) = &source.rows else {
            return Err(bad());
        };
        // attention_rel_bias caps head width. Wo contracts the entire
        // attended row, so only the product must meet the 32-column rule.
        if !(1..=256).contains(&attn.width)
            || attn
                .heads
                .checked_mul(attn.width)
                .is_none_or(|k| k == 0 || k % 32 != 0)
            || !matches!(source.reads, HistoryReads::Visible)
            || !matches!(attn.query, QueryProjection::Full(_))
            || !matches!(attn.query_keys, QueryKeys::Direct)
            || !matches!(
                attn.gate,
                AttentionGate::Separate {
                    function: GateFunction::Sigmoid,
                    granularity: GateGranularity::Element,
                    ..
                }
            )
            || !matches!(attn.query_norm, HeadNorm::L2Clip { scale: Some(_), .. })
            || !matches!(attn.output, OutputProjection::Full(_))
            || !matches!(attn.rotary, Rotary::None)
            || !matches!(attn.media_rows, MediaRowAttention::Causal)
            || !matches!(
                attn.sinks,
                magnitude_family_contracts::AttentionSinks::Dynamic(_)
            )
            || attn
                .relative_bias
                .as_ref()
                .is_none_or(|r| !matches!(r.rel_clip, HeadNorm::L2Clip { scale: Some(_), .. }))
            || !matches!(rows.key_norm, HeadNorm::L2Clip { scale: None, .. })
            || !matches!(rows.value_norm, ValueNorm::RmsUnweighted(_))
            || !matches!(rows.rounding, RowRounding::None)
            || !matches!(rows.value, ValueSource::Projected(_))
            || [&rows.key_conv, &rows.value_conv].into_iter().any(|conv| {
                conv.as_ref().is_none_or(|c| {
                    c.kernel_size == 0
                        || c.dynamic.as_ref().is_some_and(|d| d.heads != attn.kv_heads)
                })
            })
        {
            return Err(bad());
        }
    }
    Ok(plan)
}

pub(super) fn append(
    composer: &mut StepGraphComposer,
    predecessor: StepNodeId,
    name: String,
) -> Result<StepNodeId, StepGraphError> {
    composer.add_kernel_node(KernelNodeSpec::new(
        name,
        composer.device_id(),
        vec![predecessor],
        NodeWorkloadMetrics::default(),
    ))
}

pub(in crate::programs::decoder) fn stream_count(i: &BlockAttentionInput) -> usize {
    let split = matches!(i.queries, BlockAttentionQueries::SplitQkv { .. })
        || matches!(i.norm, BlockAttentionNorm::SplitQkv { .. })
        || matches!(i.cross_pass, CrossPassInput::SplitQkv { .. });
    if split { 3 } else { 1 }
}

fn mix(
    input: &InputNorm,
    attention: bool,
    mut add: impl FnMut(String) -> Result<StepNodeId, StepGraphError>,
) -> Result<[Option<MixNodes>; 3], StepGraphError> {
    let InputNorm::BlockAttention(i) = input else {
        unreachable!("admitted block-attention input")
    };
    let mut streams = [None; 3];
    for (index, slot) in streams.iter_mut().take(stream_count(i)).enumerate() {
        let mut node = |name: &str| add(format!("{index}_{name}"));
        let mix = match i.queries {
            BlockAttentionQueries::Partial => None,
            BlockAttentionQueries::Single(_) if index != 0 => None,
            _ => Some(node("mix")?),
        };
        let controller = if !matches!(i.cross_pass, CrossPassInput::None) {
            Some(ControllerNodes {
                message: node("message")?,
                concat: node("concat")?,
                down: node("down")?,
                gain: node("gain")?,
                forget: node("forget")?,
                gate: node("gate")?,
            })
        } else {
            None
        };
        let norm = attention.then(|| node("norm")).transpose()?;
        *slot = Some(MixNodes {
            mix,
            controller,
            norm,
        });
    }
    Ok(streams)
}

pub(super) fn visit(
    composer: &mut StepGraphComposer,
    prefix: &str,
    mut cursor: StepNodeId,
    block: &magnitude_family_contracts::Block,
) -> Result<BlockAttentionNodes, StepGraphError> {
    let mut node = |name: &str| {
        cursor = append(composer, cursor, format!("{prefix}_{name}"))?;
        Ok::<_, StepGraphError>(cursor)
    };
    let transition = match block.transition {
        Some(BlockTransition::SnapshotPrelude) => {
            Some(StackTransitionNodes::Snapshot(node("snapshot")?))
        }
        Some(BlockTransition::ResetToPreludeAndBank) => Some(StackTransitionNodes::Reset {
            bank: node("bank")?,
            restore: node("restore")?,
        }),
        None => None,
    };
    let Operator::Attention(attn) = &block.sublayers[0].op else {
        unreachable!()
    };
    let HistoryRows::Own(RowProducer::Projected(rows)) = &attn.history[0].rows else {
        unreachable!()
    };
    Ok(BlockAttentionNodes {
        transition,
        input: mix(&block.sublayers[0].input, true, |s| {
            node(&format!("input_{s}"))
        })?,
        query: node("query")?,
        key: node("key")?,
        value: node("value")?,
        gate: node("gate")?,
        sinks: node("sinks")?,
        relative: node("relative")?,
        key_taps: rows
            .key_conv
            .as_ref()
            .unwrap()
            .dynamic
            .as_ref()
            .map(|_| node("key_taps"))
            .transpose()?,
        value_taps: rows
            .value_conv
            .as_ref()
            .unwrap()
            .dynamic
            .as_ref()
            .map(|_| node("value_taps"))
            .transpose()?,
        key_conv: node("key_conv")?,
        value_conv: node("value_conv")?,
        prep: node("prep")?,
        kv: node("kv")?,
        output: node("output")?,
        post: node("post")?,
        ffn_input: mix(&block.sublayers[1].input, false, |s| {
            node(&format!("ffn_input_{s}"))
        })?,
    })
}
