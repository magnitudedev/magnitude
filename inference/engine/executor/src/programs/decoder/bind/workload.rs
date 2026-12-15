//! Project the same original operator arguments used by the live binder.
//! Shape-only scratch has no allocation, capture or dispatch authority.

use super::storage::{BufferLayout, Initial, ScratchView};
use super::*;

pub(super) mod attention;
pub(super) mod block_attention;
pub(super) mod extras;
pub(super) mod gated_delta;
mod mixer;
pub(super) mod parallel;
pub(super) mod short_conv;
pub(super) mod state_space;
pub(super) mod streams;
pub(in crate::programs::decoder) use mixer::StateShapes;
pub(super) use mixer::StateSource;

pub(super) mod routed;
pub(crate) use routed::ExpertShapes;

pub(super) trait TemplateView: ActiveView {
    fn extents(&self) -> &[u64];
    fn push_sources(&self, args: &mut TemplateArgBuilder, name: &'static str);
    /// Only the live binder reads scalar weight data. The schema uses no
    /// arithmetic scalar to determine a projected residual shape.
    fn layer_scale(
        weights: &TargetWeights,
        block: usize,
        sublayer: usize,
    ) -> Result<Option<f32>, StepGraphError>;
    fn push(&self, args: &mut TemplateArgBuilder, name: &'static str, mutable: bool);
}

impl TemplateView for Tensor {
    fn extents(&self) -> &[u64] {
        Tensor::extents(self)
    }

    fn push_sources(&self, args: &mut TemplateArgBuilder, name: &'static str) {
        args.push_tensor(name, &resident_sources(self), false);
    }

    fn layer_scale(
        weights: &TargetWeights,
        block: usize,
        sublayer: usize,
    ) -> Result<Option<f32>, StepGraphError> {
        read_layer_scale_scalar(weights, block, sublayer).map(Some)
    }

    fn push(&self, args: &mut TemplateArgBuilder, name: &'static str, mutable: bool) {
        args.push_tensor(name, self, mutable);
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(super) struct Shape(pub(super) Vec<u64>);

impl ActiveView for Shape {
    fn slice_rows(&self, start: u64, rows: u64) -> Result<Self, String> {
        let mut shape = self.clone();
        let first = shape.0.first_mut().ok_or("scalar has no leading rows")?;
        if start > *first || rows > *first - start {
            return Err(format!("requested {rows} rows from {first}"));
        }
        *first = rows;
        Ok(shape)
    }
}

impl ScratchView for Shape {
    fn reshape(&self, shape: &[u64]) -> Result<Self, String> {
        let elements = |axes: &[u64]| {
            axes.iter()
                .copied()
                .try_fold(1u64, u64::checked_mul)
                .ok_or("projected shape overflow")
        };
        if elements(&self.0)? != elements(shape)? {
            return Err(format!(
                "invalid projected reshape {:?} to {shape:?}",
                self.0
            ));
        }
        Ok(Self(shape.to_vec()))
    }
}

impl TemplateView for Shape {
    fn extents(&self) -> &[u64] {
        &self.0
    }

    fn push_sources(&self, args: &mut TemplateArgBuilder, name: &'static str) {
        self.push(args, name, false);
    }

    fn layer_scale(_: &TargetWeights, _: usize, _: usize) -> Result<Option<f32>, StepGraphError> {
        Ok(None)
    }

    fn push(&self, args: &mut TemplateArgBuilder, name: &'static str, mutable: bool) {
        args.push_tensor_or_elided(name, None, &self.0, mutable);
    }
}

pub(super) struct Shapes;

impl BufferLayout for Shapes {
    type Error = String;
    type Buffer = Shape;
    type Owner = ();
    fn owner(&self) {}
    fn allocate(&self, _: Initial, _: Element, shape: &[u64]) -> Result<Shape, String> {
        Ok(Shape(shape.to_vec()))
    }
}

impl TemplateArgBuilder {
    pub(super) fn push_opt_view(
        &mut self,
        name: &'static str,
        view: Option<&impl TemplateView>,
        mutable: bool,
    ) {
        match view {
            Some(view) => self.push_view(name, view, mutable),
            None => self.push_opt_tensor(name, None, mutable),
        }
    }

    pub(super) fn push_view_or_elided(
        &mut self,
        name: &'static str,
        view: Option<&impl TemplateView>,
        shape: &[u64],
        mutable: bool,
    ) {
        match view {
            Some(view) => self.push_view(name, view, mutable),
            None => self.push_tensor_or_elided(name, None, shape, mutable),
        }
    }

    pub(super) fn push_view(
        &mut self,
        name: &'static str,
        view: &impl TemplateView,
        mutable: bool,
    ) {
        view.push(self, name, mutable);
    }
}

pub(super) fn bind_entry<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
) -> Result<bool, StepGraphError> {
    let mut hidden_is_a = true;
    let entry_eps = match &decoder.entry.norm {
        Some(EntryNorm::Unweighted(u)) => u.epsilon as f32,
        _ => 0.0f32,
    };
    let embed_scale = match decoder.entry.scale {
        EmbeddingScale::Unit => 1.0f32,
        EmbeddingScale::SqrtHidden => (decoder.hidden as f32).sqrt(),
    };
    let mut enc = TemplateArgBuilder::with_capacity(8);
    enc.push_tensor("table", weights.embedding.values.tensor(), false);
    // Streamed token IDs have already been resolved to physical slots.
    enc.push_dim("X", weights.embedding.values.extents()[0]);
    if let Some(emb_tokens) = scratch.embedding_tokens.as_ref() {
        enc.push_view("tokens", emb_tokens, false);
    } else {
        enc.push_dynamic_tensor("tokens", DynamicTensorSlot::InputTokens, false);
    }
    enc.push_opt_tensor("directory", None, false);
    enc.push_scalar_f32("scale", embed_scale);
    enc.push_scalar_f32("eps", entry_eps);
    enc.push_view("embedded", &scratch.embedded, true);
    enc.push_view("widened", &scratch.hidden_a, true);
    bind_node_args(nodes, layout.entry.embedding, enc);

    if let Some(norm_node) = layout.entry.norm {
        let Some(EntryNorm::Rms { norm, .. }) = &decoder.entry.norm else {
            unreachable!("weighted entry node is derived from EntryNorm::Rms")
        };
        let norm_weight = weights
            .entry_norm
            .as_ref()
            .ok_or_else(|| StepGraphError::DispatchFailed("entry_norm weight missing".into()))?;
        let mut enc = TemplateArgBuilder::with_capacity(5);
        enc.push_view("hidden", &scratch.hidden_a_3d, false);
        enc.push_opt_tensor("norm", Some(norm_weight.values.tensor()), false);
        enc.push_view("out_rows", &scratch.identity_rows, false);
        enc.push_scalar_f32("eps", norm.epsilon as f32);
        enc.push_view("out", &scratch.hidden_b, true);
        bind_node_args(nodes, norm_node, enc);
        hidden_is_a = !hidden_is_a;
    }

    for (i, &node) in layout.entry.conditioning.iter().enumerate() {
        let mut enc = TemplateArgBuilder::with_capacity(2);
        enc.push_dynamic_tensor("input", DynamicTensorSlot::ConditioningInput(i), false);
        enc.push_dynamic_tensor("out", DynamicTensorSlot::ConditioningOutput(i), true);
        bind_node_args(nodes, node, enc);
    }

    if let Some(repeat_node) = layout.entry_repeat {
        let st = scratch.streams.as_ref().ok_or_else(|| {
            StepGraphError::DispatchFailed("missing streams scratch for entry repeat".into())
        })?;
        let mut enc = TemplateArgBuilder::with_capacity(3);
        enc.push_view(
            "rows",
            if hidden_is_a {
                &scratch.hidden_a
            } else {
                &scratch.hidden_b
            },
            false,
        );
        enc.push_view("scales", &st.repeat_scales, false);
        enc.push_view("result", &st.streams_a_2d, true);
        bind_node_args(nodes, repeat_node, enc);
    }

    Ok(hidden_is_a)
}

#[allow(clippy::too_many_arguments, unused_variables)]
pub(super) fn bind_readout<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    has_mask: bool,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    hidden: &T,
    streams: Option<&T>,
) -> Result<(), StepGraphError> {
    if let Some(readout_sample) = layout.readout_sample {
        let norm = readout_norm(&decoder.exit.norm)?;
        // The scalar is unused when the optional normalization view is absent.
        let exit_eps = norm.unwrap_or_default();
        let out_norm_t = if norm.is_some() {
            Some(
                weights
                    .output_norm
                    .as_ref()
                    .ok_or_else(|| {
                        StepGraphError::DispatchFailed("readout missing output_norm weight".into())
                    })?
                    .values
                    .tensor(),
            )
        } else {
            None
        };

        if let Some(feat_node) = readout_sample.features {
            let mut enc = TemplateArgBuilder::with_capacity(5);
            if let Some(width) = plan.residual_feature_width() {
                // The exit collapse writes the narrow hidden buffer and
                // leaves the active stream bundle intact. Gather the
                // requested rows directly from that bundle, without RMS
                // normalization, activation rounding or stream reduction.
                let source = if scratch.streams.is_some() {
                    streams.expect("stream scratch carries a selected side")
                } else {
                    hidden
                };
                let flat = source
                    .reshape(&[scratch.rows as u64, 1, width])
                    .map_err(|err| StepGraphError::DispatchFailed(err.to_string()))?;
                enc.push_view("hidden", &flat, false);
                enc.push_opt_tensor("norm", None, false);
            } else {
                enc.push_view("hidden", hidden, false);
                enc.push_opt_tensor("norm", out_norm_t, false);
            }
            enc.push_dynamic_tensor("out_rows", DynamicTensorSlot::ScratchFeatureRows, false);
            enc.push_scalar_f32("eps", exit_eps);
            enc.push_dynamic_tensor("out", DynamicTensorSlot::OutputFeatures, true);
            bind_node_args(nodes, feat_node, enc);
        }

        if let Some(head_stage) = readout_sample.head {
            match head_stage {
                ReadoutHeadStageNodes::Single(head_node) => match &weights.output {
                    super::super::state::OutputWeights::Packed(out_head_w) => {
                        let mut enc = TemplateArgBuilder::with_capacity(7);
                        enc.push_view("hidden", hidden, false);
                        enc.push_opt_tensor("norm", out_norm_t, false);
                        enc.push_tensor("weight", out_head_w.values.tensor(), false);
                        enc.push_dynamic_tensor(
                            "out_rows",
                            DynamicTensorSlot::ScratchOutRows,
                            false,
                        );
                        enc.push_opt_tensor(
                            "weight_scale",
                            out_head_w.scale.as_ref().map(|s| s.tensor()),
                            false,
                        );
                        enc.push_scalar_f32("eps", exit_eps);
                        enc.push_dynamic_tensor("out", DynamicTensorSlot::OutputLogits, true);
                        bind_node_args(nodes, head_node, enc);
                    }
                    super::super::state::OutputWeights::Progressive {
                        top,
                        next,
                        rest,
                        scales,
                        ..
                    } => {
                        let mut enc = TemplateArgBuilder::with_capacity(9);
                        enc.push_view("hidden", hidden, false);
                        enc.push_opt_tensor("norm", out_norm_t, false);
                        enc.push_tensor("top", top.values.tensor(), false);
                        enc.push_tensor("bit3", next.values.tensor(), false);
                        enc.push_tensor("rest", rest.values.tensor(), false);
                        enc.push_tensor("scales", scales.values.tensor(), false);
                        enc.push_dynamic_tensor(
                            "out_rows",
                            DynamicTensorSlot::ScratchOutRows,
                            false,
                        );
                        enc.push_scalar_f32("eps", exit_eps);
                        enc.push_dynamic_tensor("logits", DynamicTensorSlot::OutputLogits, true);
                        bind_node_args(nodes, head_node, enc);
                    }
                },
                ReadoutHeadStageNodes::Certified {
                    top: top_node,
                    refine: refine_node,
                    exact: exact_node,
                } => {
                    let super::super::state::OutputWeights::Progressive {
                        top,
                        next,
                        rest,
                        scales,
                        radius,
                    } = &weights.output
                    else {
                        return Err(StepGraphError::DispatchFailed(
                            "certified readout requires progressive output weights".into(),
                        ));
                    };

                    let mut top_enc = TemplateArgBuilder::with_capacity(14);
                    top_enc.push_view("hidden", hidden, false);
                    top_enc.push_opt_tensor("norm", out_norm_t, false);
                    top_enc.push_tensor("top", top.values.tensor(), false);
                    top_enc.push_tensor("scales", scales.values.tensor(), false);
                    top_enc.push_tensor("radius", radius.values.tensor(), false);
                    top_enc.push_dynamic_tensor(
                        "out_rows",
                        DynamicTensorSlot::ScratchOutRows,
                        false,
                    );
                    top_enc.push_dynamic_tensor("draws", DynamicTensorSlot::ScratchDraws, false);
                    top_enc.push_dynamic_tensor(
                        "temperature",
                        DynamicTensorSlot::ScratchTemperature,
                        false,
                    );
                    if has_mask {
                        top_enc.push_dynamic_tensor("mask", DynamicTensorSlot::ScratchMask, false);
                    } else {
                        top_enc.push_opt_tensor("mask", None, false);
                    }
                    top_enc.push_scalar_f32("eps", exit_eps);
                    top_enc.push_dynamic_tensor(
                        "logits",
                        DynamicTensorSlot::ProgressiveCoarse,
                        true,
                    );
                    top_enc.push_dynamic_tensor(
                        "threshold",
                        DynamicTensorSlot::ProgressiveThresholdA,
                        true,
                    );
                    top_enc.push_dynamic_tensor(
                        "features",
                        DynamicTensorSlot::ProgressiveFeatures {
                            reuse_output: plan.residual_feature_width().is_none(),
                        },
                        true,
                    );
                    top_enc.push_dynamic_tensor(
                        "length",
                        DynamicTensorSlot::ProgressiveLength,
                        true,
                    );
                    bind_node_args(nodes, top_node, top_enc);

                    let mut refine_enc = TemplateArgBuilder::with_capacity(13);
                    refine_enc.push_dynamic_tensor(
                        "features",
                        DynamicTensorSlot::ProgressiveFeatures {
                            reuse_output: plan.residual_feature_width().is_none(),
                        },
                        false,
                    );
                    refine_enc.push_tensor("top", top.values.tensor(), false);
                    refine_enc.push_tensor("bit3", next.values.tensor(), false);
                    refine_enc.push_tensor("scales", scales.values.tensor(), false);
                    refine_enc.push_tensor("radius", radius.values.tensor(), false);
                    refine_enc.push_dynamic_tensor(
                        "coarse",
                        DynamicTensorSlot::ProgressiveCoarse,
                        false,
                    );
                    refine_enc.push_dynamic_tensor(
                        "floor",
                        DynamicTensorSlot::ProgressiveThresholdA,
                        false,
                    );
                    refine_enc.push_dynamic_tensor(
                        "length",
                        DynamicTensorSlot::ProgressiveLength,
                        false,
                    );
                    refine_enc.push_dynamic_tensor("draws", DynamicTensorSlot::ScratchDraws, false);
                    refine_enc.push_dynamic_tensor(
                        "temperature",
                        DynamicTensorSlot::ScratchTemperature,
                        false,
                    );
                    if has_mask {
                        refine_enc.push_dynamic_tensor(
                            "mask",
                            DynamicTensorSlot::ScratchMask,
                            false,
                        );
                    } else {
                        refine_enc.push_opt_tensor("mask", None, false);
                    }
                    refine_enc.push_dynamic_tensor(
                        "finer",
                        DynamicTensorSlot::ProgressiveFine,
                        true,
                    );
                    refine_enc.push_dynamic_tensor(
                        "threshold",
                        DynamicTensorSlot::ProgressiveThresholdB,
                        true,
                    );
                    bind_node_args(nodes, refine_node, refine_enc);

                    let mut exact_enc = TemplateArgBuilder::with_capacity(13);
                    exact_enc.push_dynamic_tensor(
                        "features",
                        DynamicTensorSlot::ProgressiveFeatures {
                            reuse_output: plan.residual_feature_width().is_none(),
                        },
                        false,
                    );
                    exact_enc.push_tensor("top", top.values.tensor(), false);
                    exact_enc.push_tensor("bit3", next.values.tensor(), false);
                    exact_enc.push_tensor("rest", rest.values.tensor(), false);
                    exact_enc.push_tensor("scales", scales.values.tensor(), false);
                    exact_enc.push_tensor("radius", radius.values.tensor(), false);
                    exact_enc.push_dynamic_tensor(
                        "fine",
                        DynamicTensorSlot::ProgressiveFine,
                        false,
                    );
                    exact_enc.push_dynamic_tensor(
                        "floor",
                        DynamicTensorSlot::ProgressiveThresholdB,
                        false,
                    );
                    exact_enc.push_dynamic_tensor(
                        "length",
                        DynamicTensorSlot::ProgressiveLength,
                        false,
                    );
                    exact_enc.push_dynamic_tensor("draws", DynamicTensorSlot::ScratchDraws, false);
                    exact_enc.push_dynamic_tensor(
                        "temperature",
                        DynamicTensorSlot::ScratchTemperature,
                        false,
                    );
                    if has_mask {
                        exact_enc.push_dynamic_tensor(
                            "mask",
                            DynamicTensorSlot::ScratchMask,
                            false,
                        );
                    } else {
                        exact_enc.push_opt_tensor("mask", None, false);
                    }
                    exact_enc.push_dynamic_tensor("logits", DynamicTensorSlot::OutputLogits, true);
                    bind_node_args(nodes, exact_node, exact_enc);
                }
            }
        }

        let sample_logits_slot = if layout.selection_mode.uses_separate_selection_logits() {
            DynamicTensorSlot::ScratchSelectionLogits
        } else {
            DynamicTensorSlot::OutputLogits
        };

        if let Some(shape_node) = layout.readout_shape_node {
            let mut enc = TemplateArgBuilder::with_capacity(5);
            enc.push_dynamic_tensor("logits_in", DynamicTensorSlot::OutputLogits, false);
            enc.push_dynamic_tensor("select_rows", DynamicTensorSlot::ScratchSelectRows, false);
            enc.push_dynamic_tensor("params", DynamicTensorSlot::ScratchShapingParams, false);
            enc.push_dynamic_tensor("history", DynamicTensorSlot::ScratchShapingHistory, false);
            enc.push_dynamic_tensor(
                "logits_out",
                DynamicTensorSlot::ScratchSelectionLogits,
                true,
            );
            bind_node_args(nodes, shape_node, enc);
        }

        if let Some(sample_node) = readout_sample.sample {
            let rank_max = layout.selection_mode == SelectionMode::RankMax;
            let mut enc = TemplateArgBuilder::with_capacity(if rank_max { 2 } else { 5 });
            enc.push_dynamic_tensor("logits", sample_logits_slot, false);
            if rank_max {
                enc.push_dynamic_tensor("maxima", DynamicTensorSlot::OutputRankMax, true);
            } else {
                if has_mask {
                    enc.push_dynamic_tensor("mask", DynamicTensorSlot::ScratchMask, false);
                } else {
                    enc.push_opt_tensor("mask", None, false);
                }
                enc.push_dynamic_tensor("draws", DynamicTensorSlot::ScratchDraws, false);
                enc.push_dynamic_tensor("tokens", DynamicTensorSlot::OutputSampledTokens, true);
                enc.push_dynamic_tensor("status", DynamicTensorSlot::OutputSampledStatus, true);
            }
            bind_node_args(nodes, sample_node, enc);
        }
    }

    Ok(())
}

// A separately joined branch projects onto a single zero row per token.
// The stream bundle can have multiple rows per token on a sharded plan.
fn zero_base<T: TemplateView, C>(
    scratch: &StepScratchBuffers<T, C>,
    hidden: u64,
) -> Result<T, StepGraphError> {
    scratch
        .zero_hidden
        .as_ref()
        .expect("zero projection base")
        .reshape(&[scratch.rows as u64, 1, hidden])
        .map_err(|e| StepGraphError::DispatchFailed(format!("reshape FFN zero: {e}")))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bind_dense<T: TemplateView, C>(
    nodes: &mut Vec<BoundNodeArgs>,
    layout: &StepGraphLayout,
    decoder: &Decoder,
    weights: &TargetWeights,
    scratch: &StepScratchBuffers<T, C>,
    block_idx: usize,
    ffn_nodes: compiled_ops::DenseFfnStageNodes,
    binding: DenseBinding,
    has_streams: bool,
    mut hidden_is_a: bool,
    mut streams_is_a: bool,
) -> Result<(bool, bool), StepGraphError> {
    let decoder_block = &decoder.blocks[block_idx];
    let block_nodes = &layout.blocks[block_idx];
    let (hidden, next_hidden, hidden_3d, next_hidden_3d) = if hidden_is_a {
        (
            &scratch.hidden_a,
            &scratch.hidden_b,
            &scratch.hidden_a_3d,
            &scratch.hidden_b_3d,
        )
    } else {
        (
            &scratch.hidden_b,
            &scratch.hidden_a,
            &scratch.hidden_b_3d,
            &scratch.hidden_a_3d,
        )
    };
    let ffn_sublayer = decoder_block.sublayers.get(1).ok_or_else(|| {
        StepGraphError::DispatchFailed(format!("block {block_idx} missing FFN sublayer 1"))
    })?;
    let ffn_eps = input_norm_eps(&ffn_sublayer.input);
    let ffn_scratch = scratch.dense_inter.get(&binding.features).ok_or_else(|| {
        StepGraphError::DispatchFailed(format!(
            "missing DenseFfn scratch for features={}",
            binding.features
        ))
    })?;

    let input_norm = has_sublayer_norm(&ffn_sublayer.input)
        .then(|| require_weight(weights, block_idx, 1, WeightKind::InputNorm))
        .transpose()?;
    let up_w = require_weight(weights, block_idx, 1, WeightKind::DenseUp)?;
    let down_w = require_weight(weights, block_idx, 1, WeightKind::DenseDown)?;

    // Node 1: `dense_expand` (gated) or `dense_up` (ungated)
    if binding.gate.is_some() {
        let gate_w = require_weight(weights, block_idx, 1, WeightKind::DenseGate)?;

        let mut enc = TemplateArgBuilder::with_capacity(11);
        enc.push_view("residual", hidden, false);
        enc.push_opt_tensor("norm", input_norm.map(|w| w.values.tensor()), false);
        enc.push_tensor("gate_weight", gate_w.values.tensor(), false);
        enc.push_tensor("up_weight", up_w.values.tensor(), false);
        enc.push_view("out_rows", &scratch.identity_rows, false);
        enc.push_expansion_companions(gate_w, up_w);
        enc.push_scalar_f32("eps", ffn_eps);
        enc.push_view_or_elided(
            "out",
            ffn_scratch.inter_2d.as_ref(),
            &[scratch.rows as u64, binding.features],
            true,
        );
        bind_node_args(nodes, ffn_nodes.expand, enc);
    } else {
        let mut enc = TemplateArgBuilder::with_capacity(7);
        enc.push_view("residual", hidden, false);
        enc.push_opt_tensor("norm", input_norm.map(|w| w.values.tensor()), false);
        enc.push_tensor("up_weight", up_w.values.tensor(), false);
        enc.push_view("out_rows", &scratch.identity_rows, false);
        enc.push_opt_tensor("up_scale", up_w.scale.as_ref().map(|s| s.tensor()), false);
        enc.push_scalar_f32("eps", ffn_eps);
        enc.push_view_or_elided(
            "out",
            ffn_scratch.inter_2d.as_ref(),
            &[scratch.rows as u64, binding.features],
            true,
        );
        bind_node_args(nodes, ffn_nodes.expand, enc);
    }

    // Node 2: `dense_output`
    match binding.tail {
        SublayerTail::Residual => {
            // A separate join consumes the fully reduced projection.
            // The producer must neither carry nor inject stream state.
            let zero = block_nodes
                .ffn_stream_join
                .map(|_| zero_base(scratch, decoder.hidden))
                .transpose()?;
            let (res_in, inj_opt, res_out) = if let Some(zero) = zero.as_ref() {
                (zero, None, next_hidden_3d)
            } else if has_streams {
                let st = scratch.streams.as_ref().ok_or_else(|| {
                    StepGraphError::DispatchFailed("missing streams scratch".into())
                })?;
                (
                    if streams_is_a {
                        &st.streams_a_3d
                    } else {
                        &st.streams_b_3d
                    },
                    Some(&st.inject),
                    if streams_is_a {
                        &st.streams_b_3d
                    } else {
                        &st.streams_a_3d
                    },
                )
            } else {
                (hidden_3d, None, next_hidden_3d)
            };
            let mut enc = TemplateArgBuilder::with_capacity(8);
            enc.push_view("residual", res_in, false);
            enc.push_opt_view("inject", inj_opt, false);
            enc.push_view_or_elided(
                "product",
                ffn_scratch.inter_2d.as_ref(),
                &[scratch.rows as u64, binding.features],
                false,
            );
            enc.push_tensor("down_weight", down_w.values.tensor(), false);
            enc.push_view("out_rows", &scratch.identity_rows, false);
            enc.push_opt_tensor(
                "down_scale",
                down_w.scale.as_ref().map(|s| s.tensor()),
                false,
            );
            enc.push_bound("down_bound", down_w);
            enc.push_view("out", res_out, true);
            bind_node_args(nodes, ffn_nodes.output, enc);
            if has_streams && block_nodes.ffn_stream_join.is_none() {
                streams_is_a = !streams_is_a;
            } else if !layout.reduces_into_residual(ffn_nodes.output) {
                hidden_is_a = !hidden_is_a;
            }
        }
        SublayerTail::PostNorm { .. } => {
            let down_role = WeightRole {
                scope: WeightScope::TargetSublayer(SublayerIndex {
                    block: block_idx as u32,
                    sublayer: 1,
                }),
                kind: WeightKind::DenseDown,
            };
            let down_3d = require_stream_view(weights, down_role)?;

            let mut enc = TemplateArgBuilder::with_capacity(5);
            enc.push_view_or_elided(
                "source",
                ffn_scratch.inter_3d.as_ref(),
                &[scratch.rows as u64, 1, binding.features],
                false,
            );
            enc.push_tensor("weight", down_3d, false);
            enc.push_opt_tensor(
                "weight_scale",
                down_w.scale.as_ref().map(|s| s.tensor()),
                false,
            );
            enc.push_bound("weight_bound", down_w);
            enc.push_view("out", &scratch.tail_proj_3d, true);
            bind_node_args(nodes, ffn_nodes.output, enc);

            let tail_node = block_nodes.ffn_tail.ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "DenseFfn block {block_idx} PostNorm missing tail node"
                ))
            })?;
            let post_norm = require_weight(weights, block_idx, 1, WeightKind::PostNorm)?;
            let tail_eps = output_norm_eps(&ffn_sublayer.output);
            let tail_scale = if matches!(&ffn_sublayer.output, OutputForm::ScaledPostNorm { .. }) {
                T::layer_scale(weights, block_idx, 1)?
            } else {
                Some(1.0f32)
            };

            let mut enc = TemplateArgBuilder::with_capacity(7);
            enc.push_view("residual", hidden, false);
            enc.push_view("projected", &scratch.tail_proj_f32, false);
            enc.push_tensor("norm", post_norm.values.tensor(), false);
            enc.push_view("out_rows", &scratch.identity_rows, false);
            enc.push_scalar_f32("eps", tail_eps);
            if let Some(scale) = tail_scale {
                enc.push_scalar_f32("scale", scale);
            }
            enc.push_view("out", next_hidden, true);
            bind_node_args(nodes, tail_node, enc);
            hidden_is_a = !hidden_is_a;
        }
        SublayerTail::GatedPostNorm { .. } => {
            let down_role = WeightRole {
                scope: WeightScope::TargetSublayer(SublayerIndex {
                    block: block_idx as u32,
                    sublayer: 1,
                }),
                kind: WeightKind::DenseDown,
            };
            let down_3d = require_stream_view(weights, down_role)?;

            let mut enc = TemplateArgBuilder::with_capacity(5);
            enc.push_view_or_elided(
                "source",
                ffn_scratch.inter_3d.as_ref(),
                &[scratch.rows as u64, 1, binding.features],
                false,
            );
            enc.push_tensor("weight", down_3d, false);
            enc.push_opt_tensor(
                "weight_scale",
                down_w.scale.as_ref().map(|s| s.tensor()),
                false,
            );
            enc.push_bound("weight_bound", down_w);
            enc.push_view("out", &scratch.tail_proj_3d, true);
            bind_node_args(nodes, ffn_nodes.output, enc);

            let tail_node = block_nodes.ffn_tail.ok_or_else(|| {
                StepGraphError::DispatchFailed(format!(
                    "DenseFfn block {block_idx} GatedPostNorm missing tail node"
                ))
            })?;
            let post_norm = require_weight(weights, block_idx, 1, WeightKind::PostNorm)?;
            let res_gate = require_weight(weights, block_idx, 1, WeightKind::ResidualScale)?;
            let tail_eps = output_norm_eps(&ffn_sublayer.output);

            let mut enc = TemplateArgBuilder::with_capacity(7);
            enc.push_view("residual", hidden, false);
            enc.push_view("projected", &scratch.tail_proj_f32, false);
            enc.push_tensor("norm", post_norm.values.tensor(), false);
            enc.push_tensor("gate", res_gate.values.tensor(), false);
            enc.push_view("out_rows", &scratch.identity_rows, false);
            enc.push_scalar_f32("eps", tail_eps);
            enc.push_view("out", next_hidden, true);
            bind_node_args(nodes, tail_node, enc);
            hidden_is_a = !hidden_is_a;
        }
    }
    Ok((hidden_is_a, streams_is_a))
}

pub(in crate::programs::decoder) fn resolve_target_entries(
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    weights: RegionWeights<'_>,
    _state: Option<&crate::StateResourcePlan>,
    layout: &StepGraphLayout,
    entries: &mut [RegionEntrySourceSpec],
    workload: Option<&super::super::TargetWorkload>,
) -> Result<(), StepGraphError> {
    let (RegionWeights::Bound(weights, ngram_tables, per_layer), Some(workload)) =
        (weights, workload)
    else {
        // Header-only assessment and warmup carry no served valuation.
        return Ok(());
    };
    let fail = StepGraphError::DispatchFailed;
    let sx = workload.select_rows.max(1);
    let o = workload.out_rows.max(1);
    let f = workload.feature_rows;
    let class = layout.row_class;
    let mut scratch = storage::scratch(
        &Shapes,
        decoder,
        plan,
        class,
        &ElidedScratchSet::new(),
        weights.embedding_table.is_streamed(),
        storage::ReadoutSlots {
            rows: o,
            feature_rows: f,
            draws: sx,
            temperature: sx,
        },
    )
    .map_err(fail)?;
    scratch.slice_views(workload.dispatch_rows).map_err(fail)?;
    scratch.rows = workload.dispatch_rows;
    let outputs = storage::outputs(
        &Shapes,
        decoder,
        plan,
        layout.demand,
        layout.selection_mode,
        o,
        f,
        sx,
        workload.dispatch_rows,
    )
    .map_err(fail)?;
    if workload.overlay_rows.len() != layout.entry.conditioning.len() {
        return Err(fail(
            "conditioned decoder launch changed its overlay count".into(),
        ));
    }
    for &rows in &workload.overlay_rows {
        let shape = [rows as u64, decoder.hidden];
        scratch
            .conditioning
            .push((Shape(shape.to_vec()), Shape(shape.to_vec())));
    }
    if workload.has_mask {
        scratch.mask = Some(
            Metadata::Mask(decoder.vocabulary.div_ceil(32))
                .declare(&Shapes, sx)
                .map_err(fail)?,
        );
    }
    if layout.selection_mode.uses_shape_rows() {
        scratch.select_rows = Some(Metadata::SelectRows.declare(&Shapes, sx).map_err(fail)?);
        scratch.shaping_params = Some(
            Metadata::ShapingParameters
                .declare(&Shapes, sx)
                .map_err(fail)?,
        );
        scratch.shaping_history = Some(
            Metadata::ShapingHistory
                .declare(&Shapes, sx)
                .map_err(fail)?,
        );
    }
    if layout.selection_mode.uses_separate_selection_logits() {
        scratch.selection_logits = Some(
            Metadata::SelectionLogits(decoder.vocabulary)
                .declare(&Shapes, sx)
                .map_err(fail)?,
        );
    }
    if layout.selection_mode.uses_certified_head() {
        scratch.progressive = Some(storage::progressive(&Shapes, decoder, o).map_err(fail)?);
    }
    for &segments in &workload.visible_segments {
        let backing =
            storage::history(&Shapes, workload.dispatch_rows as u64, segments).map_err(fail)?;
        let mut dom = DomainUploadScratch {
            visible_segments: segments,
            visible_cap: backing.visible.clone(),
            visible: backing.visible,
            fresh_cap: backing.fresh.clone(),
            fresh: backing.fresh,
            destinations_cap: backing.destinations.clone(),
            destinations: backing.destinations,
            complete_cap: backing.complete.clone(),
            complete: backing.complete,
            unit_ranges_cap: backing.unit_ranges.clone(),
            unit_ranges: backing.unit_ranges,
            visible_tiles: HashMap::new(),
            complete_tiles: HashMap::new(),
        };
        refresh_history_domain_tiles(&mut dom, &scratch.picked, workload.dispatch_rows as u64)
            .map_err(fail)?;
        scratch.history_domains.push(dom);
    }
    if workload.recurrent_slots > 0 {
        scratch.recurrent =
            Some(storage::recurrent(&Shapes, workload.recurrent_slots).map_err(fail)?);
    }
    let mut nodes = Vec::new();
    bind_entry(&mut nodes, layout, decoder, weights, &scratch)?;
    block_attention::bind_enter(&mut nodes, layout, decoder, weights, &scratch, true)?;
    extras::entry(&mut nodes, layout, decoder, &scratch, per_layer)?;
    let mut stream_state = streams::StreamState::default();
    for (block_idx, (block, slot)) in layout.blocks.iter().zip(plan.blocks()).enumerate() {
        streams::project(
            &mut nodes,
            layout,
            decoder,
            plan,
            weights,
            &scratch,
            block_idx,
            &mut stream_state,
        )?;
        let state = || {
            workload
                .state
                .as_deref()
                .map(StateSource::Shapes)
                .ok_or_else(|| fail(format!("missing bound state for decoder block {block_idx}")))
        };
        match (block.mixer, slot.mixer()) {
            (MixerStageNodes::BlockAttention(_), MixerProgramSlot::Attention(_)) => {
                block_attention::bind(
                    &mut nodes,
                    layout,
                    decoder,
                    plan,
                    weights,
                    &scratch,
                    block_idx,
                    true,
                    state()?,
                )?;
            }
            (MixerStageNodes::Attention(_), MixerProgramSlot::Attention(_)) => {
                attention::bind(
                    &mut nodes,
                    layout,
                    decoder,
                    plan,
                    weights,
                    &scratch,
                    block_idx,
                    true,
                    state()?,
                )?;
            }
            (MixerStageNodes::Recurrent(_), MixerProgramSlot::Recurrent(_)) => {
                gated_delta::bind(
                    &mut nodes,
                    layout,
                    decoder,
                    plan,
                    weights,
                    &scratch,
                    block_idx,
                    true,
                    state()?,
                )?;
            }
            (MixerStageNodes::ShortConv(_), MixerProgramSlot::ShortConv(_)) => {
                short_conv::bind(
                    &mut nodes,
                    layout,
                    decoder,
                    plan,
                    weights,
                    &scratch,
                    block_idx,
                    true,
                    state()?,
                )?;
            }
            (MixerStageNodes::StateSpace(_), MixerProgramSlot::StateSpace(_)) => {
                state_space::bind(
                    &mut nodes,
                    layout,
                    decoder,
                    plan,
                    weights,
                    &scratch,
                    block_idx,
                    true,
                    state()?,
                )?;
            }
            _ => {
                return Err(fail(format!(
                    "mismatched mixer for decoder block {block_idx}"
                )));
            }
        }
        routed::project(
            &mut nodes,
            layout,
            decoder,
            plan,
            weights,
            &scratch,
            block_idx,
            workload.experts.as_deref(),
        )?;
        // Both backing sides are views of the same logical type and shape.
        // Live binding chooses the side after the preceding mixer and exchange.
        if let (Some(FfnStageNodes::Dense(ffn)), Some(FeedForwardProgramSlot::Dense(binding))) =
            (block.ffn, slot.feed_forward())
        {
            bind_dense(
                &mut nodes,
                layout,
                decoder,
                weights,
                &scratch,
                block_idx,
                ffn,
                binding,
                slot.block_streams().is_some(),
                true,
                true,
            )?;
        }
        if matches!(block.mixer, MixerStageNodes::BlockAttention(_)) {
            block_attention::bind_ffn_post(
                &mut nodes,
                layout,
                decoder,
                plan,
                weights,
                &scratch,
                block_idx,
                true,
                state()?,
            )?;
        }
        extras::per_layer(
            &mut nodes, layout, decoder, plan, weights, &scratch, block_idx, true,
        )?;
        if block.ngram.is_some() {
            let state = workload
                .state
                .as_ref()
                .ok_or_else(|| fail("missing n-gram state".into()))?;
            extras::ngram(
                &mut nodes,
                layout,
                decoder,
                plan,
                weights,
                &scratch,
                block_idx,
                true,
                ngram_tables,
                &state.ngram,
                state.slab_banks,
                None,
            )?;
        }
    }
    block_attention::bind_exit(&mut nodes, layout, decoder, weights, &scratch, true)?;
    streams::exit(
        &mut nodes,
        layout,
        decoder,
        plan,
        weights,
        &scratch,
        true,
        true,
        &stream_state,
    )?;
    bind_readout(
        &mut nodes,
        layout,
        decoder,
        plan,
        workload.has_mask,
        weights,
        &scratch,
        &scratch.hidden_a_3d,
        scratch.streams.as_ref().map(|st| &st.streams_a_3d),
    )?;
    for node in &nodes {
        let entry = &mut entries[node.node.0 as usize];
        let mut shapes = Vec::new();
        let mut dims = Vec::new();
        for arg in &node.args {
            let extents = match arg {
                BoundArgTemplate::StaticTensor { tensor, .. } => tensor.extents(),
                BoundArgTemplate::StaticKvPlanes { codes, .. } => codes.extents(),
                BoundArgTemplate::DynamicTensor { slot, .. } => {
                    &slot.resolve(&scratch, Some(&outputs))?.0
                }
                BoundArgTemplate::ElidedShape { shape, .. } => shape.as_slice(),
                BoundArgTemplate::StaticDim { name, value } => {
                    dims.push((*name, *value));
                    continue;
                }
                BoundArgTemplate::Absent { .. } | BoundArgTemplate::StaticScalar { .. } => continue,
                _ => {
                    return Err(fail(format!(
                        "{} requires an established ring placement",
                        entry.entry_name
                    )));
                }
            };
            shapes.push((arg.arg_name(), extents));
        }
        entry.bindings = seismic::kernel::resolve_entry_shapes(
            entry.source,
            &entry.entry_name,
            &entry.bindings,
            &entry.precision,
            &shapes,
            &dims,
        )
        .map_err(|err| {
            fail(format!(
                "decoder node {:?} {}: {err}",
                node.node, entry.entry_name
            ))
        })?;
    }
    Ok(())
}
