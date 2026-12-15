//! Full-model Seismic [`ComposedStepGraph`] builder and fail-closed
//! [`ModelSupport`] checker (`entry -> N blocks -> readout -> sample`).
//!
//! Computes exact shared scratch slot byte sizes directly from [`Decoder`]
//! geometry and [`RowClass`], verifies every model structure fail-closed via
//! [`supports_decoder`] / [`supports_target_plan`], and composes Lane 2's
//! Wave 1/2 operator stages (`append_entry_stage`, `append_short_conv_stage`,
//! `append_attention_full_stage`, `append_recurrent_stage`,
//! `append_dense_ffn_stage`, `append_post_norm_residual_stage`,
//! `append_gated_post_norm_residual_stage`, `append_readout_sample_stage`).

use std::fmt;
use std::sync::Arc;

use magnitude_batching::{Demand, HISTORY_WIDTH, SHAPING_WIDTH};
use magnitude_family_contracts::{
    ActivationDType, ActivationFunction, AttentionGate, Branch, BranchOutput, Decoder, EntryNorm,
    ExitNorm, GateGranularity, HistoryReads, HyperConnectionMixing, IndexerInput, IndexerKeys,
    InputNorm, Operator, OutputForm, QueryKeys, ResidualForm, Selection,
};
use magnitude_state::{Codec, HistoryValue};
use seismic::kernel::{
    ComposedStepGraph, GraphCompatDigest, NodeWorkloadMetrics, ResolvedObligation, ScratchSlotId,
    ScratchSlotSpec, ScratchWriteSpec, StepGraphError, StepNodeId, WriteCoverageProof,
};
use seismic::{DType, Element};
use seismic::DeviceId;

use crate::native::step::{KernelNodeSpec, StepGraphComposer, dense_geometry_key};
use crate::operators::streams::BlockStreams;
use crate::operators::compiled::{
    AttentionFullStageNodes, AttentionSelectionStageConfig, DenseFfnStageNodes, EntryStageNodes,
    GeneralRoutedStageNodes, NGramStageNodes, ReadoutHeadKind, ReadoutHeadStageNodes,
    ReadoutSampleStageNodes, RecurrentStageNodes, RoutedFullStageNodes, ShortConvStageNodes,
    StreamMixStageNodes, append_attention_full_stage, append_dense_ffn_stage, append_entry_stage,
    append_gated_post_norm_residual_stage, append_general_routed_stage, append_moe_tail_stage,
    append_ngram_stage, append_post_norm_residual_stage, append_readout_sample_stage,
    append_recurrent_stage, append_routed_full_stage, append_short_conv_stage,
    append_stream_collapse_stage, append_stream_join_stage, append_stream_mix_stage,
};
use crate::planning::RecurrentForm;
use crate::{
    CandidatesBinding, FeedForwardProgramSlot, MixerProgramSlot, ReadoutHead, StateResourcePlan,
    SublayerTail, TargetProgramPlan,
};

pub(crate) mod block_attention;

use super::bind::RowClass;
use super::reduction::RankReduction;

/// Disjoint allocation-ID base for scratch slots (weights use `0x0002_...`,
/// KV history planes use `0x0003_...`, recurrent arenas use `0x0004_...`).
pub(super) const SCRATCH_ALLOC_ID_BASE: u64 = 0x0001_0000_0000_0000;

/// Standard GPU scratch slot alignment in bytes.
const SCRATCH_ALIGN_BYTES: u64 = 256;

pub use magnitude_cost_model::ROUTED_TILE_ROWS;

/// Tight pigeonhole upper bound on the number of `[T]` expert tiles (`B`)
/// emitted by `routed_group` for `rows` tokens choosing `selected` of
/// `experts`.
pub fn routed_group_max_blocks(rows: usize, selected: u64, experts: u64) -> u64 {
    let total = (rows as u64).saturating_mul(selected);
    let e = total.min(experts);
    (e + (total - e) / ROUTED_TILE_ROWS).max(1)
}

/// Fail-closed reason why a [`Decoder`] / [`TargetProgramPlan`] cannot yet run
/// on [`super::DecoderProgram`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnsupportedModel {
    UnsupportedResidualForm {
        form: &'static str,
    },
    UnsupportedEntryForm {
        reason: &'static str,
    },
    UnsupportedBlockTransition {
        block: usize,
    },
    UnsupportedInputNorm {
        block: usize,
        sublayer: usize,
        reason: &'static str,
    },
    UnsupportedPostConv {
        block: usize,
        sublayer: usize,
    },
    UnsupportedOutputForm {
        block: usize,
        sublayer: usize,
        reason: &'static str,
    },
    UnsupportedOperator {
        block: usize,
        sublayer: usize,
        operator: &'static str,
        reason: &'static str,
    },
    UnsupportedExitNorm {
        reason: &'static str,
    },
    PlanMismatch {
        detail: String,
    },
}

impl fmt::Display for UnsupportedModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedResidualForm { form } => {
                write!(f, "target does not support residual form `{form}`")
            }
            Self::UnsupportedEntryForm { reason } => {
                write!(f, "target does not support entry form: {reason}")
            }
            Self::UnsupportedBlockTransition { block } => {
                write!(
                    f,
                    "target does not support block transition at block {block}"
                )
            }
            Self::UnsupportedInputNorm {
                block,
                sublayer,
                reason,
            } => {
                write!(
                    f,
                    "target does not support input norm at block {block} sublayer {sublayer}: {reason}"
                )
            }
            Self::UnsupportedPostConv { block, sublayer } => {
                write!(
                    f,
                    "target does not support sublayer post_conv at block {block} sublayer {sublayer}"
                )
            }
            Self::UnsupportedOutputForm {
                block,
                sublayer,
                reason,
            } => {
                write!(
                    f,
                    "target does not support output form at block {block} sublayer {sublayer}: {reason}"
                )
            }
            Self::UnsupportedOperator {
                block,
                sublayer,
                operator,
                reason,
            } => {
                write!(
                    f,
                    "target does not support operator `{operator}` at block {block} sublayer {sublayer}: {reason}"
                )
            }
            Self::UnsupportedExitNorm { reason } => {
                write!(f, "target does not support exit norm: {reason}")
            }
            Self::PlanMismatch { detail } => {
                write!(f, "target plan mismatch: {detail}")
            }
        }
    }
}

impl std::error::Error for UnsupportedModel {}

/// Verified capability summary of a [`Decoder`] admitted to
/// [`super::DecoderProgram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModelSupport {
    pub block_count: usize,
    pub hidden: u64,
    pub vocabulary: u64,
    pub active_vocabulary: u64,
    pub activation_dtype: ActivationDType,
    pub has_attention: bool,
    pub has_gated_delta: bool,
    pub has_state_space: bool,
    pub has_short_conv: bool,
    pub has_dense_ffn: bool,
    pub has_routed_ffn: bool,
    pub has_parallel_ffn: bool,
    pub has_ngram: bool,
}

fn supports_kv_codec(codec: Codec) -> bool {
    matches!(
        codec,
        Codec::Dense { .. }
            | Codec::Affine {
                bits: 8 | 4,
                group: 32,
                scale_dtype: DType::F16,
            }
    )
}

fn check_operator_support(
    block: usize,
    sublayer: usize,
    op: &Operator,
    output: &OutputForm,
    support: &mut ModelSupport,
) -> Result<(), UnsupportedModel> {
    match op {
        Operator::Attention(attn) => {
            if crate::operators::attention::picked_source(attn).is_err() {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "unsupported attention history ownership or indexer",
                });
            }
            if attn.relative_bias.is_some() {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "relative position bias unsupported by the target program",
                });
            }
            if matches!(attn.query_norm, magnitude_family_contracts::HeadNorm::L2Clip { .. }) {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "L2-clip query norm unsupported by the target program",
                });
            }
            if crate::operators::attention::low_rank_query(attn).is_some_and(|(rank, _)| rank % 32 != 0)
                || matches!(attn.query_keys, QueryKeys::Absorbed { width, .. } if width % 32 != 0)
            {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "query projection reduction widths must be multiples of 32",
                });
            }
            if attn.width % 32 != 0 {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "attention head width must be a multiple of 32 for kernels",
                });
            }
            support.has_attention = true;
            Ok(())
        }
        Operator::GatedDelta(_) => {
            support.has_gated_delta = true;
            Ok(())
        }
        Operator::ShortConv(_) => {
            support.has_short_conv = true;
            Ok(())
        }
        Operator::DenseFfn(_) => {
            support.has_dense_ffn = true;
            Ok(())
        }
        Operator::RoutedFfn(routed) => {
            if routed.selected == 0 || routed.selected > routed.experts || routed.selected > 32 {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "routed MoE requires 1 <= selected <= min(experts, 32)",
                });
            }
            let normalized = routed.expert_output_norm.is_some();
            let shared_normalized = routed.shared.as_ref().is_some_and(|s| s.output_norm.is_some());
            let unsupported = |reason| UnsupportedModel::UnsupportedOperator {
                block,
                sublayer,
                operator: op.name(),
                reason,
            };
            if routed.input_basis.is_some() && (!normalized || routed.expert_up.gate().is_some()
                || support.hidden == 0 || support.hidden % 256 != 0
                || routed.intermediate == 0 || routed.intermediate % 256 != 0)
            {
                return Err(unsupported("RHT requires plain normalized experts and positive 256-wide blocks"));
            }
            if routed.latent.as_ref().is_some_and(|l| l.width == 0 || normalized || shared_normalized
                || !matches!(output, OutputForm::Residual))
            {
                return Err(unsupported("latent experts require a positive width and a plain residual"));
            }
            if shared_normalized && !normalized || normalized && (
                !matches!(output, OutputForm::GatedPostNorm { .. })
                || routed.shared.is_some() && !shared_normalized
            ) {
                return Err(unsupported("normalized experts require a normalized shared branch when present and a gated post-norm tail"));
            }
            support.has_routed_ffn = true;
            Ok(())
        }
        Operator::Parallel(branches) => {
            let [dense_branch, routed_branch] = branches.as_slice() else {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "parallel FFN requires exactly 2 branches (dense beside routed)",
                });
            };
            let (
                Branch {
                    input: InputNorm::Rms(_),
                    op: Operator::DenseFfn(dense_op),
                    output: BranchOutput::Norm(_),
                },
                Branch {
                    input: InputNorm::Rms(_),
                    op: Operator::RoutedFfn(routed_op),
                    output: BranchOutput::Norm(_),
                },
            ) = (dense_branch, routed_branch)
            else {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "parallel FFN requires RMS-normed DenseFfn beside RMS-normed RoutedFfn",
                });
            };
            if dense_op.intermediate % 32 != 0 {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "parallel dense branch intermediate width must be a multiple of 32",
                });
            }
            if routed_op.selected == 0
                || routed_op.selected > routed_op.experts
                || routed_op.selected > 32
            {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "parallel routed branch requires 1 <= selected <= min(experts, 32)",
                });
            }
            if routed_op.latent.is_some()
                || routed_op.expert_output_norm.is_some()
                || routed_op
                    .shared
                    .as_ref()
                    .is_some_and(|s| s.output_norm.is_some())
                || routed_op.input_basis.is_some()
            {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "parallel routed branch does not yet support latent/output-norm/RHT",
                });
            }
            support.has_parallel_ffn = true;
            support.has_dense_ffn = true;
            support.has_routed_ffn = true;
            Ok(())
        }
        Operator::StateSpace(ss) => {
            if ss.head_width == 0
                || ss.heads == 0
                || ss.groups == 0
                || ss.state == 0
                || ss.convolution_width == 0
            {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "state-space dimensions must be non-zero",
                });
            }
            if !ss.heads.is_multiple_of(ss.groups) {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "state-space heads must be divisible by groups",
                });
            }
            if !ss.state.is_multiple_of(32) {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "state-space state width N must be a multiple of 32 for kernels",
                });
            }
            if !ss.norm_group.is_multiple_of(ss.head_width)
                || ss.norm_group == 0
                || !ss.heads.is_multiple_of(ss.norm_group / ss.head_width)
            {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "state-space output norm group must span whole heads",
                });
            }
            support.has_state_space = true;
            Ok(())
        }
        Operator::PerLayerInput(ple) => {
            if ple.activation != ActivationFunction::GeluTanh || ple.width == 0 {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block,
                    sublayer,
                    operator: op.name(),
                    reason: "per-layer input (PLE) requires GeluTanh activation and positive width",
                });
            }
            Ok(())
        }
        Operator::NGramInput(_) => {
            support.has_ngram = true;
            Ok(())
        }
    }
}

/// Deterministically check whether `decoder` is supported by
/// [`super::DecoderProgram`]. Fail-closed: returns [`UnsupportedModel`] for
/// any feature not yet 100% bound in with zero silent fallbacks.
pub fn supports_decoder(decoder: &Decoder) -> Result<ModelSupport, UnsupportedModel> {
    let stack = matches!(decoder.residual, ResidualForm::BlockAttention { .. });
    match &decoder.residual {
        ResidualForm::Single => {}
        ResidualForm::HyperConnections(hc) => match hc.mixing {
            HyperConnectionMixing::LowRankGated { rank } if hc.streams >= 1 && rank >= 1 => {}
            HyperConnectionMixing::LowRankGated { .. } => {
                return Err(UnsupportedModel::UnsupportedResidualForm {
                    form: "hyper-connections (invalid streams/rank)",
                });
            }
            HyperConnectionMixing::Sinkhorn { iterations, .. }
                if hc.streams >= 1 && iterations >= 1 => {}
            HyperConnectionMixing::Sinkhorn { .. } => {
                return Err(UnsupportedModel::UnsupportedResidualForm {
                    form: "hyper-connections (invalid sinkhorn streams/iterations)",
                });
            }
        },
        ResidualForm::BlockAttention { .. } => {
            block_attention::schedule(decoder)?;
        }
    }

    if decoder.hidden % 32 != 0 {
        return Err(UnsupportedModel::UnsupportedEntryForm {
            reason: "hidden dimension must be a multiple of 32 for kernels",
        });
    }

    if let Some(ple) = &decoder.entry.per_layer {
        if ple.layers == 0 || ple.width == 0 || ple.width % 32 != 0 {
            return Err(UnsupportedModel::UnsupportedEntryForm {
                reason: "per-layer entry (PLE) requires positive layers and width % 32 == 0",
            });
        }
    }

    match &decoder.exit.norm {
        ExitNorm::Rms(_) => {}
        ExitNorm::HyperConnectionHead(_) => {
            if !matches!(&decoder.residual, ResidualForm::HyperConnections(_)) {
                return Err(UnsupportedModel::UnsupportedExitNorm {
                    reason: "hyper-connection head requires hyper-connection streams",
                });
            }
        }
        ExitNorm::Layer(_) => {
            return Err(UnsupportedModel::UnsupportedExitNorm {
                reason: "LayerNorm exit norm unsupported by the target program",
            });
        }
        ExitNorm::BlockAttention { .. } if stack => {}
        ExitNorm::BlockAttention { .. } => {
            return Err(UnsupportedModel::UnsupportedExitNorm {
                reason: "block-attention exit norm unsupported by the target program",
            });
        }
    }

    if let Some(softcap) = decoder.exit.softcap {
        if !softcap.is_finite() || softcap <= 0.0 {
            return Err(UnsupportedModel::UnsupportedExitNorm {
                reason: "logit softcap must be positive and finite",
            });
        }
    }

    let mut support = ModelSupport {
        block_count: decoder.blocks.len(),
        hidden: decoder.hidden,
        vocabulary: decoder.vocabulary,
        active_vocabulary: decoder.active_vocabulary(),
        activation_dtype: decoder.activation_dtype,
        has_attention: false,
        has_gated_delta: false,
        has_state_space: false,
        has_short_conv: false,
        has_dense_ffn: false,
        has_routed_ffn: false,
        has_parallel_ffn: false,
        has_ngram: false,
    };

    for (block_idx, block) in decoder.blocks.iter().enumerate() {
        if stack {
            // The stack schedule validates both sublayers as one contract.
            support.has_attention = true;
            support.has_short_conv = true;
            let ffn = &block.sublayers[1];
            check_operator_support(block_idx, 1, &ffn.op, &ffn.output, &mut support)?;
            continue;
        }
        if block.transition.is_some() {
            return Err(UnsupportedModel::UnsupportedBlockTransition { block: block_idx });
        }
        for (sub_idx, sublayer) in block.sublayers.iter().enumerate() {
            match &sublayer.input {
                InputNorm::Rms(_) | InputNorm::None => {}
                InputNorm::HyperConnectionMix(_) => {
                    if !matches!(&decoder.residual, ResidualForm::HyperConnections(_)) {
                        return Err(UnsupportedModel::UnsupportedInputNorm {
                            block: block_idx,
                            sublayer: sub_idx,
                            reason: "hyper-connection mix requires hyper-connection streams",
                        });
                    }
                }
                InputNorm::RmsUnweighted(_) => {
                    return Err(UnsupportedModel::UnsupportedInputNorm {
                        block: block_idx,
                        sublayer: sub_idx,
                        reason: "unweighted RMS input norm unsupported by the target program",
                    });
                }
                InputNorm::BlockAttention(_) => {
                    return Err(UnsupportedModel::UnsupportedInputNorm {
                        block: block_idx,
                        sublayer: sub_idx,
                        reason: "block-attention input mix unsupported by the target program",
                    });
                }
            }
            if sublayer.post_conv.is_some() {
                return Err(UnsupportedModel::UnsupportedPostConv {
                    block: block_idx,
                    sublayer: sub_idx,
                });
            }
            match &sublayer.output {
                OutputForm::Residual
                | OutputForm::PostNorm(_)
                | OutputForm::ScaledPostNorm { .. }
                | OutputForm::GatedPostNorm { .. } => {}
                OutputForm::Scatter => {
                    if !matches!(&decoder.residual, ResidualForm::HyperConnections(_)) {
                        return Err(UnsupportedModel::UnsupportedOutputForm {
                            block: block_idx,
                            sublayer: sub_idx,
                            reason: "hyper-connection scatter requires hyper-connection streams",
                        });
                    }
                }
                OutputForm::BlockCommit => {
                    return Err(UnsupportedModel::UnsupportedOutputForm {
                        block: block_idx,
                        sublayer: sub_idx,
                        reason: "block-attention commit unsupported by the target program",
                    });
                }
            }
            check_operator_support(block_idx, sub_idx, &sublayer.op, &sublayer.output, &mut support)?;
            if matches!(sublayer.op, Operator::Parallel(_))
                && (sublayer.input != InputNorm::None
                    || !matches!(
                        sublayer.output,
                        OutputForm::PostNorm(_) | OutputForm::ScaledPostNorm { .. }
                    ))
            {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block: block_idx,
                    sublayer: sub_idx,
                    operator: sublayer.op.name(),
                    reason: "parallel FFN requires InputNorm::None and PostNorm/ScaledPostNorm tail",
                });
            }
            if matches!(sublayer.op, Operator::PerLayerInput(_))
                && (decoder.entry.per_layer.is_none()
                    || sublayer.input != InputNorm::None
                    || !matches!(
                        sublayer.output,
                        OutputForm::PostNorm(_) | OutputForm::ScaledPostNorm { .. }
                    ))
            {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block: block_idx,
                    sublayer: sub_idx,
                    operator: sublayer.op.name(),
                    reason: "per-layer input requires decoder per_layer entry, InputNorm::None, and PostNorm/ScaledPostNorm tail",
                });
            }
            if matches!(sublayer.op, Operator::NGramInput(_))
                && !matches!(decoder.residual, ResidualForm::HyperConnections(_))
            {
                return Err(UnsupportedModel::UnsupportedOperator {
                    block: block_idx,
                    sublayer: sub_idx,
                    operator: sublayer.op.name(),
                    reason: "n-gram input requires hyper-connection residual streams",
                });
            }
        }
    }

    Ok(support)
}

/// Deterministically verify both [`Decoder`] geometry and [`TargetProgramPlan`]
/// compatibility for [`super::DecoderProgram`]. Fail-closed: returns `Ok` ONLY
/// when every single node in the built graph has complete, real kernel and
/// tensor bindings in [`super::bind`].
pub fn supports_target_plan(
    decoder: &Decoder,
    plan: &TargetProgramPlan,
) -> Result<ModelSupport, UnsupportedModel> {
    let support = supports_decoder(decoder)?;
    let stack = matches!(decoder.residual, ResidualForm::BlockAttention { .. });
    if let Some(reason) = plan.shard().and_then(|rank| rank.unsupported_stack_fold(decoder)) {
        return Err(UnsupportedModel::PlanMismatch { detail: reason.into() });
    }
    if plan.blocks().len() != decoder.blocks.len() {
        return Err(UnsupportedModel::PlanMismatch {
            detail: format!(
                "plan has {} blocks but decoder has {}",
                plan.blocks().len(),
                decoder.blocks.len()
            ),
        });
    }
    match (&decoder.entry.norm, plan.entry_norm()) {
        (None, None)
        | (Some(EntryNorm::Unweighted(_)), Some(crate::EntryNormBinding::Unweighted))
        | (Some(EntryNorm::Rms { .. }), Some(crate::EntryNormBinding::Weighted(_))) => {}
        _ => {
            return Err(UnsupportedModel::PlanMismatch {
                detail: "entry normalization binding does not match decoder".into(),
            });
        }
    }
    if plan.per_layer().is_some() != decoder.entry.per_layer.is_some() {
        return Err(UnsupportedModel::PlanMismatch {
            detail: "plan per_layer entry binding presence does not match decoder".into(),
        });
    }
    if let Some(ple) = plan.per_layer() {
        if ple.layers == 0 || ple.width == 0 || ple.width % 32 != 0 {
            return Err(UnsupportedModel::UnsupportedEntryForm {
                reason: "per-layer entry binding requires positive layers and width % 32 == 0",
            });
        }
    }
    match plan.readout().head {
        ReadoutHead::Packed { .. } => {}
        ReadoutHead::Qualified { .. } => {
            if decoder.hidden % 32 != 0 {
                return Err(UnsupportedModel::UnsupportedExitNorm {
                    reason: "qualified progressive readout requires hidden % 32 == 0",
                });
            }
        }
    }

    let owned = plan.shard().and_then(|s| s.owned_experts);
    for (idx, block) in plan.blocks().iter().enumerate() {
        if let Some((_, bank)) = block.bank() {
            if bank.experts == 0 || bank.records == 0 {
                return Err(UnsupportedModel::PlanMismatch {
                    detail: format!(
                        "block {idx} expert bank has invalid dimensions (experts={}, records={})",
                        bank.experts, bank.records
                    ),
                });
            }
            if !matches!(
                block.feed_forward(),
                Some(
                    FeedForwardProgramSlot::Routed(_)
                        | FeedForwardProgramSlot::GeneralRouted(_)
                        | FeedForwardProgramSlot::Parallel(_)
                )
            ) {
                return Err(UnsupportedModel::PlanMismatch {
                    detail: format!("block {idx} has expert bank without a routed FFN"),
                });
            }
        }
        match block.block_streams() {
            None | Some(BlockStreams::LowRank(_)) | Some(BlockStreams::Sinkhorn(_)) => {}
        }
        if let Some(ple) = block.per_layer() {
            if plan.per_layer().is_none() || ple.layers == 0 || ple.width == 0 {
                return Err(UnsupportedModel::PlanMismatch {
                    detail: format!("block {idx} has per-layer binding without valid entry per_layer"),
                });
            }
        }
        if block.ngram().is_some()
            && !matches!(decoder.residual, ResidualForm::HyperConnections(_))
        {
            return Err(UnsupportedModel::PlanMismatch {
                detail: format!(
                    "block {idx} has n-gram binding without hyper-connection residual streams"
                ),
            });
        }

        if stack && !(matches!(block.mixer(), MixerProgramSlot::Attention(b)
            if matches!(b.history.key, Codec::Dense { .. })
            && matches!(b.history.value, HistoryValue::Own { codec: Codec::Dense { .. }, .. }))
            && matches!(block.feed_forward(), Some(FeedForwardProgramSlot::GeneralRouted(_)))) {
            return Err(UnsupportedModel::PlanMismatch {
                detail: format!("block {idx} needs dense relative attention and general routed FFN"),
            });
        }
        match block.mixer() {
            MixerProgramSlot::ShortConv(_) => {}
            MixerProgramSlot::Attention(binding) => {
                if binding.grouped.is_some_and(|out| {
                    out.shape.inputs % 32 != 0 || (out.shape.groups * out.shape.rank) % 32 != 0
                }) {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 0,
                        operator: "attention",
                        reason: "grouped output reduction widths must be multiples of 32",
                    });
                }
                if !supports_kv_codec(binding.history.key) {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 0,
                        operator: "attention",
                        reason: "unsupported KV key history codec in target",
                    });
                }
                match binding.history.value {
                    HistoryValue::Own { codec, .. } if supports_kv_codec(codec) => {}
                    HistoryValue::Key => {}
                    _ => {
                        return Err(UnsupportedModel::UnsupportedOperator {
                            block: idx,
                            sublayer: 0,
                            operator: "attention",
                            reason: "unsupported KV value history codec in target",
                        });
                    }
                }
                if let Some(picked) = binding.picked {
                    if binding.selection.is_some()
                        || binding.shape.widths.kv_heads != 1
                        || picked.indexer().is_some_and(|indexer| {
                            binding.low_rank_query.is_none()
                                || indexer.width < 2 * binding.shape.widths.rotary_pairs
                                || !matches!(indexer.input, IndexerInput::QueryRank)
                        })
                    {
                        return Err(UnsupportedModel::UnsupportedOperator {
                            block: idx,
                            sublayer: 0,
                            operator: "attention",
                            reason: "picked rows require one key head and a rank-query indexer",
                        });
                    }
                }
                if binding.key_value_only {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 0,
                        operator: "attention",
                        reason: "key-value-only attention not wired in target",
                    });
                }
                if let Some(sel) = binding.selection {
                    if sel.shape.block < 2
                        || sel.shape.words == 0
                        || sel.indexer.top == 0
                        || sel.indexer.heads == 0
                        || sel.indexer.width == 0
                        || binding.shape.widths.rotary_pairs > sel.indexer.width / 2
                    {
                        return Err(UnsupportedModel::UnsupportedOperator {
                            block: idx,
                            sublayer: 0,
                            operator: "attention",
                            reason: "invalid QSA pooled indexer selection dimensions",
                        });
                    }
                    if matches!(sel.indexer.input, IndexerInput::QueryRank)
                        && binding.low_rank_query.is_none()
                    {
                        return Err(UnsupportedModel::UnsupportedOperator {
                            block: idx,
                            sublayer: 0,
                            operator: "attention",
                            reason: "query-rank indexer requires a low-rank query",
                        });
                    }
                    if !matches!(sel.indexer.candidates, CandidatesBinding::All) {
                        return Err(UnsupportedModel::UnsupportedOperator {
                            block: idx,
                            sublayer: 0,
                            operator: "attention",
                            reason: "candidate-pool indexer not yet wired in target",
                        });
                    }
                }
            }
            MixerProgramSlot::Recurrent(binding) => {
                if matches!(binding.form, RecurrentForm::PerChannel { gate_rank, alpha_rank, .. }
                    if [gate_rank, alpha_rank].iter().any(|r| *r == 0 || r % 32 != 0))
                {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 0,
                        operator: "recurrent",
                        reason: "Kimi Delta projection ranks must be positive multiples of 32",
                    });
                }
            }
            MixerProgramSlot::StateSpace(binding) => {
                let s = &binding.shape;
                if s.heads == 0
                    || s.head_width == 0
                    || s.groups == 0
                    || s.state == 0
                    || s.convolution_width == 0
                    || s.norm_heads == 0
                    || !s.heads.is_multiple_of(s.groups)
                    || !s.state.is_multiple_of(32)
                    || !s.heads.is_multiple_of(s.norm_heads)
                {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 0,
                        operator: "state space",
                        reason: "state-space binding violates divisibility/alignment constraints",
                    });
                }
            }
        }

        // Selection and down scales are global. Only physically partitioned
        // stacks have narrower expansion weights and scale vectors. A streamed
        // rank can own no experts and still carry the global placement table.
        let check_experts = |global: u64, local: u64| {
            let streamed = block.bank().is_some_and(|(_, bank)| !bank.resident);
            let valid = match owned {
                Some((start, end)) if start <= end && end <= global => {
                    if streamed { local == global } else { local > 0 && local == end - start }
                }
                Some(_) => false,
                None => local == global,
            };
            if valid {
                Ok(())
            } else {
                Err(UnsupportedModel::PlanMismatch {
                    detail: format!(
                        "block {idx} expert ownership {owned:?} disagrees with global {global}, local {local}, streamed {streamed}"
                    ),
                })
            }
        };
        match block.feed_forward() {
            None => {}
            Some(FeedForwardProgramSlot::Dense(binding)) => {
                if binding.features % 32 != 0 {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 1,
                        operator: "dense ffn",
                        reason: "dense FFN intermediate width must be a multiple of 32 for kernels",
                    });
                }
            }
            Some(FeedForwardProgramSlot::Routed(binding)) => {
                check_experts(binding.experts, binding.local_experts)?;
                if binding.selected == 0 || binding.selected > binding.experts || binding.selected > 32
                {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 1,
                        operator: "routed ffn",
                        reason: "routed MoE requires 1 <= selected <= min(experts, 32)",
                    });
                }
            }
            Some(FeedForwardProgramSlot::GeneralRouted(binding)) => {
                check_experts(binding.shape.experts, binding.shape.local_experts)?;
                let shape = binding.shape;
                if binding.latent.is_some() != shape.latent
                    || binding.expert_output_norm.is_some() != shape.expert_output_norm_epsilon.is_some()
                    || binding.shared_output_norm.is_some() != shape.shared_output_norm_epsilon.is_some()
                    || binding.shared.is_some() != shape.shared.is_some()
                {
                    return Err(UnsupportedModel::PlanMismatch {
                        detail: format!("block {idx} routed projections disagree with their weight bindings"),
                    });
                }
                if !matches!((binding.expert_output_norm, binding.tail),
                    (None, SublayerTail::Residual) | (Some(_), SublayerTail::GatedPostNorm { .. }))
                {
                    return Err(UnsupportedModel::UnsupportedOutputForm {
                        block: idx,
                        sublayer: 1,
                        reason: "general routed output requires residual or normalized experts with a gated tail",
                    });
                }
                let sharded = plan.shard().is_some_and(|s| s.expert_sharded);
                // A rank-local latent sum rounds before latent_up. Folding these
                // H-wide outputs cannot recover the original latent rounding.
                if !shape.supports_cpu_site() && (
                    block.bank().is_some_and(|(_, bank)| !bank.resident && bank.cpu_site)
                    || block.block_streams().is_some()
                    || sharded && (shape.latent || owned.is_none())
                ) {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 1,
                        operator: "general routed ffn",
                        reason: "routed projections require device computation and complete expert vectors; latent rounding requires an unsharded sum",
                    });
                }
            }
            Some(FeedForwardProgramSlot::Parallel(binding)) => {
                if block.block_streams().is_some() {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 1,
                        operator: "parallel ffn",
                        reason: "parallel FFN with hyper-connection streams not yet wired in target",
                    });
                }
                if binding.dense.features % 32 != 0 {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 1,
                        operator: "parallel ffn",
                        reason: "parallel dense branch width must be a multiple of 32 for kernels",
                    });
                }
                check_experts(binding.routed.shape.experts, binding.routed.shape.local_experts)?;
                if binding.routed.shape.selected == 0
                    || binding.routed.shape.selected > binding.routed.shape.experts
                    || binding.routed.shape.selected > 32
                {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 1,
                        operator: "parallel ffn",
                        reason: "parallel routed branch requires 1 <= selected <= min(experts, 32)",
                    });
                }
                if binding.routed.latent.is_some()
                    || binding.routed.expert_output_norm.is_some()
                    || binding.routed.shared_output_norm.is_some()
                    || binding.routed.shape.input_basis
                {
                    return Err(UnsupportedModel::UnsupportedOperator {
                        block: idx,
                        sublayer: 1,
                        operator: "parallel ffn",
                        reason: "latent/output-norm/RHT parallel routed branch not yet wired in target",
                    });
                }
            }
        }
    }

    Ok(support)
}

/// Errors produced while building a full-model [`ComposedStepGraph`].
#[derive(Clone, Debug)]
pub enum StepBuildError {
    Storage(crate::SubmitError),
    Unsupported(UnsupportedModel),
    StepGraph(StepGraphError),
    Overflow(&'static str),
}

impl From<StepBuildError> for crate::SubmitError {
    fn from(error: StepBuildError) -> Self {
        match error {
            StepBuildError::Storage(error) => error,
            other => Self::execution(other.to_string()),
        }
    }
}

impl fmt::Display for StepBuildError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Storage(error) => write!(f, "decoder storage: {error}"),
            Self::Unsupported(e) => write!(f, "{e}"),
            Self::StepGraph(e) => write!(f, "step graph error: {e:?}"),
            Self::Overflow(what) => write!(f, "scratch size overflow computing {what}"),
        }
    }
}

impl std::error::Error for StepBuildError {}

impl From<UnsupportedModel> for StepBuildError {
    fn from(e: UnsupportedModel) -> Self {
        Self::Unsupported(e)
    }
}

impl From<StepGraphError> for StepBuildError {
    fn from(e: StepGraphError) -> Self {
        Self::StepGraph(e)
    }
}

/// Identity shaping row (`temperature = 1.0`, no cuts, no penalties, `flags = 0`).
pub const IDENTITY_SHAPING: [f32; SHAPING_WIDTH] = [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0];

/// Whether `shape_rows` modifies a row with these shaping parameters
/// (`[temperature, top_k, top_p, min_p, repetition, presence, frequency, flags]`).
pub fn shaping_is_active(params: &[f32; SHAPING_WIDTH]) -> bool {
    let [
        temperature,
        top_k,
        top_p,
        min_p,
        repetition,
        presence,
        frequency,
        _,
    ] = *params;
    let penalized = repetition != 1.0 || presence != 0.0 || frequency != 0.0;
    let cut = top_k > 0.0 || top_p < 1.0 || min_p > 0.0;
    penalized || (temperature != 0.0 && (temperature != 1.0 || cut))
}

/// Whether certified progressive readout (`readout_top/refine/exact_rows`) can
/// serve a row with these shaping parameters: no penalties, and when non-greedy
/// (`temperature != 0.0`), no top-k / top-p / min-p cut.
pub fn shaping_is_certifiable(params: &[f32; SHAPING_WIDTH]) -> bool {
    let [
        temperature,
        top_k,
        top_p,
        min_p,
        repetition,
        presence,
        frequency,
        _,
    ] = *params;
    let penalized = repetition != 1.0 || presence != 0.0 || frequency != 0.0;
    let cut = top_k > 0.0 || top_p < 1.0 || min_p > 0.0;
    !penalized && (temperature == 0.0 || !cut)
}

/// Maximum number of output rows certified by the progressive readout.
pub(crate) const MAX_CERTIFIED_ROWS: usize = 8;

/// Single-authority readout + token-selection topology mode shared across
/// step-graph building, plan caching, scratch allocation, and kernel binding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SelectionMode {
    /// No token selection (`!demand.contains(Demand::SELECT)`).
    None,
    /// Return the exact local score and token for the mesh's global greedy reduction.
    RankMax,
    /// Certified 3-level progressive readout (`readout_top -> readout_refine -> readout_exact`)
    /// followed directly by `sample_rows`. `readout_exact_rows` applies `1/T` once.
    /// Admitted strictly for `ReadoutHead::Qualified`, `SELECT` without `LOGITS`,
    /// `rows <= 8`, and certifiable pure-temperature / greedy rows.
    Certified,
    /// Single-pass readout (`readout_head_rows` or `readout_planes_rows`) followed
    /// directly by `sample_rows` reading `OutputLogits` unmodified.
    /// Admitted strictly when every selected row is unshaped (`!shaping_is_active`).
    DirectUnshaped,
    /// Single-pass readout (`readout_head_rows` or `readout_planes_rows`) into raw
    /// `OutputLogits` (preserved untouched), followed by `shape_selection_rows`
    /// writing shaped logits into a separate selection logits buffer, and
    /// `sample_rows` reading that selection buffer.
    /// Used whenever `Demand::SELECT` has active shaping (temperature `!= 0, 1`,
    /// top-k, top-p, min-p, or penalties) on any non-certified path (`Packed`,
    /// `readout_planes_rows`, `rows > 8`, `LOGITS | SELECT`, or non-certifiable shaping).
    Shaped,
}

impl SelectionMode {
    /// Canonical lowercase identifier for ABI / family tags (never relies on `Debug`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::RankMax => "rank_max",
            Self::Certified => "certified",
            Self::DirectUnshaped => "direct_unshaped",
            Self::Shaped => "shaped",
        }
    }
}

impl SelectionMode {
    pub const fn selects(self) -> bool {
        !matches!(self, Self::None)
    }

    pub const fn samples(self) -> bool {
        matches!(self, Self::Certified | Self::DirectUnshaped | Self::Shaped)
    }

    fn rank_max(plan: &TargetProgramPlan, demand: Demand) -> bool {
        plan.shard().is_some()
            && demand.contains(Demand::SELECT)
            && !demand.contains(Demand::LOGITS)
    }

    pub const fn uses_certified_head(self) -> bool {
        matches!(self, Self::Certified)
    }

    pub const fn uses_shape_rows(self) -> bool {
        matches!(self, Self::Shaped)
    }

    pub const fn uses_separate_selection_logits(self) -> bool {
        matches!(self, Self::Shaped)
    }

    /// Default selection mode for `(plan, row_class, demand)` when all rows are
    /// unshaped (used by `build_target_step_graph` and `precompile_row_class`).
    pub fn default_for(plan: &TargetProgramPlan, row_class: RowClass, demand: Demand) -> Self {
        if !demand.contains(Demand::SELECT) {
            return Self::None;
        }
        if Self::rank_max(plan, demand) {
            return Self::RankMax;
        }
        let is_qualified = matches!(plan.readout().head, ReadoutHead::Qualified { .. });
        if is_qualified
            && !demand.contains(Demand::LOGITS)
            && (row_class.rows() <= MAX_CERTIFIED_ROWS || row_class.is_prefill())
        {
            Self::Certified
        } else {
            Self::DirectUnshaped
        }
    }
}

/// Validated, fail-closed selection plan computed once per step before plan
/// lookup, scratch upload, or submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AdmittedSelectionPlan {
    pub mode: SelectionMode,
    pub out_rows_count: usize,
    pub feature_rows_count: usize,
    pub select_rows_count: usize,
    pub has_mask: bool,
    pub has_select_subset: bool,
}

impl AdmittedSelectionPlan {
    /// Validate every readout/selection parameter fail-closed and resolve the
    /// single authoritative [`SelectionMode`] for this step.
    #[allow(clippy::too_many_arguments)]
    pub fn admit(
        decoder: &Decoder,
        plan: &TargetProgramPlan,
        row_class: RowClass,
        demand: Demand,
        out_rows: &[i32],
        select_rows: &[i32],
        shaping: &[[f32; SHAPING_WIDTH]],
        history: &[[i32; HISTORY_WIDTH]],
        mask_rows: &[i32],
        mask_words: usize,
        mask_count: usize,
    ) -> Result<Self, String> {
        Self::admit_with_masks(
            decoder,
            plan,
            row_class,
            demand,
            out_rows,
            &[],
            select_rows,
            shaping,
            history,
            mask_rows,
            &[],
            mask_words,
            mask_count,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn admit_with_masks(
        decoder: &Decoder,
        plan: &TargetProgramPlan,
        row_class: RowClass,
        demand: Demand,
        out_rows: &[i32],
        feature_rows: &[i32],
        select_rows: &[i32],
        shaping: &[[f32; SHAPING_WIDTH]],
        history: &[[i32; HISTORY_WIDTH]],
        mask_rows: &[i32],
        masks: &[Arc<[u32]>],
        mask_words: usize,
        mask_count: usize,
    ) -> Result<Self, String> {
        let rows = row_class.rows();
        let has_readout = demand.computes_features()
            || demand.computes_logits()
            || demand.contains(Demand::SELECT);
        if !has_readout {
            return Ok(Self {
                mode: SelectionMode::None,
                out_rows_count: 0,
                feature_rows_count: 0,
                select_rows_count: 0,
                has_mask: false,
                has_select_subset: false,
            });
        }

        for (idx, &r) in out_rows.iter().enumerate() {
            if r < 0 || (r as usize) >= rows {
                return Err(format!(
                    "target fail-closed: readout out_rows[{idx}] = {r} is out of bounds for step row count {rows}"
                ));
            }
        }
        let out_rows_count = out_rows.len().max(1);

        for (idx, &r) in feature_rows.iter().enumerate() {
            if r < 0 || (r as usize) >= rows {
                return Err(format!(
                    "target fail-closed: readout feature_rows[{idx}] = {r} is out of bounds for step row count {rows}"
                ));
            }
        }
        let feature_rows_count = if demand.computes_features() {
            if feature_rows.is_empty() {
                out_rows_count
            } else {
                feature_rows.len()
            }
        } else {
            0
        };

        if !demand.contains(Demand::SELECT) {
            return Ok(Self {
                mode: SelectionMode::None,
                out_rows_count,
                feature_rows_count,
                select_rows_count: 0,
                has_mask: false,
                has_select_subset: false,
            });
        }

        let (select_rows_count, has_select_subset) = if select_rows.is_empty()
            || select_rows == out_rows
        {
            (out_rows_count, false)
        } else {
            for (idx, &sel_row) in select_rows.iter().enumerate() {
                if sel_row < 0 || (sel_row as usize) >= out_rows_count {
                    return Err(format!(
                        "target fail-closed: readout select_rows[{idx}] = {sel_row} is out of bounds for output row count {out_rows_count} (out_rows = {out_rows:?})"
                    ));
                }
            }
            let is_identity_full = select_rows.len() == out_rows_count
                && select_rows
                    .iter()
                    .enumerate()
                    .all(|(idx, &sel_row)| sel_row == idx as i32);
            (select_rows.len(), !is_identity_full)
        };

        let has_mask = mask_count > 0
            || mask_rows
                .iter()
                .take(select_rows_count)
                .any(|&r| r >= 0);
        if has_mask {
            let expected_words = (decoder.vocabulary as usize).div_ceil(32);
            if mask_words != expected_words {
                return Err(format!(
                    "target fail-closed: sampling mask_words ({mask_words}) != expected ({expected_words}) for vocabulary {}",
                    decoder.vocabulary
                ));
            }
            if masks.is_empty() || masks.len() < mask_count {
                return Err(format!(
                    "target fail-closed: sampling masks missing (mask_count={mask_count}, provided={})",
                    masks.len()
                ));
            }
            for i in 0..select_rows_count {
                let r = mask_rows.get(i).copied().unwrap_or(-1);
                if r < -1 || (r >= 0 && (r as usize) >= masks.len()) {
                    return Err(format!(
                        "target fail-closed: invalid sampling mask_rows[{i}] = {r} for {} masks",
                        masks.len()
                    ));
                }
                if r >= 0 && masks[r as usize].len() < expected_words {
                    return Err(format!(
                        "target fail-closed: sampling mask[{r}] has {} words, expected at least {expected_words}",
                        masks[r as usize].len()
                    ));
                }
            }
        }

        const MAX_EXACT_F32_INT: f32 = (1u32 << 24) as f32;
        let mut any_shapes = false;
        let mut all_certifiable = true;

        for i in 0..select_rows_count {
            let params = shaping.get(i).copied().unwrap_or(IDENTITY_SHAPING);
            if !params.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "target fail-closed: non-finite shaping parameters at row {i}: {params:?}"
                ));
            }
            let [
                temperature,
                top_k,
                top_p,
                min_p,
                repetition,
                _presence,
                _frequency,
                flags,
            ] = params;
            let top_k_valid = top_k >= 0.0 && top_k.fract() == 0.0 && top_k <= MAX_EXACT_F32_INT;
            if temperature < 0.0
                || !top_k_valid
                || !(0.0 < top_p && top_p <= 1.0)
                || !(0.0..=1.0).contains(&min_p)
                || repetition <= 0.0
            {
                return Err(format!(
                    "target fail-closed: invalid shaping parameters at row {i}: {params:?}"
                ));
            }
            if flags != 0.0 {
                return Err(format!(
                    "target fail-closed: unsupported non-zero shaping flags ({flags}) at row {i}"
                ));
            }
            any_shapes |= shaping_is_active(&params);
            all_certifiable &= shaping_is_certifiable(&params);

            if let Some(row_hist) = history.get(i) {
                for (j, &tok) in row_hist.iter().enumerate() {
                    if tok < -1 || (tok >= 0 && (tok as u64) >= decoder.vocabulary) {
                        return Err(format!(
                            "target fail-closed: invalid shaping history[{i}][{j}] = {tok} for vocabulary {}",
                            decoder.vocabulary
                        ));
                    }
                }
            }
        }

        let is_qualified = matches!(plan.readout().head, ReadoutHead::Qualified { .. });
        let exports_logits = demand.contains(Demand::LOGITS);
        let mode = if SelectionMode::rank_max(plan, demand) {
            if has_select_subset || any_shapes || has_mask {
                return Err("mesh greedy reduction requires every unshaped output row".into());
            }
            SelectionMode::RankMax
        } else if has_select_subset {
            SelectionMode::Shaped
        } else if is_qualified && !exports_logits && out_rows_count <= MAX_CERTIFIED_ROWS && all_certifiable {
            SelectionMode::Certified
        } else if !any_shapes {
            SelectionMode::DirectUnshaped
        } else {
            SelectionMode::Shaped
        };

        Ok(Self {
            mode,
            out_rows_count,
            feature_rows_count,
            select_rows_count,
            has_mask,
            has_select_subset,
        })
    }
}

/// Shared scratch slots allocated on [`StepGraphComposer`] with exact byte
/// sizing derived from [`Decoder`] geometry and [`RowClass`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScratchSlots {
    /// `[M, H]` F32 active residual stream.
    pub hidden: ScratchSlotId,
    /// Optional `[M, S, H]` F32 hyper-connection residual streams + mix aux.
    pub streams: Option<ScratchSlotId>,
    /// `[M, max_mixer_proj]` F32/A mixer projection scratch.
    pub qkv: Option<ScratchSlotId>,
    /// `[M, max_attn_out]` attended / convolved output scratch before `W_o`.
    pub attn_out: Option<ScratchSlotId>,
    /// Optional QSA pooled indexer selection scratch (`indexer_q`, `indexer_k`,
    /// `latent`, `scores`, `picks`, `bitmap`, `units`).
    pub attention_selection: Option<ScratchSlotId>,
    /// `[M, max_ffn_inter]` dense FFN gated/expanded intermediate scratch.
    pub ffn_inter: Option<ScratchSlotId>,
    /// Routed MoE normalized + routes/scores/coeff scratch.
    pub routed_routes: Option<ScratchSlotId>,
    /// Routed MoE prefill grouping metadata (`counts`, `order`, `inverse`, `blocks`, `used`).
    pub routed_group: Option<ScratchSlotId>,
    /// Routed MoE expert intermediate / grouped output + shared intermediate scratch.
    pub routed_inter: Option<ScratchSlotId>,
    /// Optional `[M, H]` F32 parallel FFN dense branch output scratch.
    pub parallel_dense_out: Option<ScratchSlotId>,
    /// Optional `[M, H]` F32 parallel FFN routed branch output scratch.
    pub parallel_routed_out: Option<ScratchSlotId>,
    /// Optional `[M, L, P]` F32 per-layer input rows scratch (PLE).
    pub per_layer_rows: Option<ScratchSlotId>,
    /// Optional `[M, P]` A per-layer gate intermediate scratch (PLE).
    pub per_layer_inter: Option<ScratchSlotId>,
    /// Optional NGram hashed row indices scratch (`[M, C * P] u32`).
    pub ngram_indices: Option<ScratchSlotId>,
    /// Optional NGram gathered table rows scratch (`[M, C * P * W] A`).
    pub ngram_gathered: Option<ScratchSlotId>,
    /// Optional NGram projected key/value + gate scales scratch.
    pub ngram_gated: Option<ScratchSlotId>,
    /// Optional `[M, H]` A normalized readout features scratch.
    pub readout_features: Option<ScratchSlotId>,
    /// Optional certified progressive readout scratch (`coarse`, `fine`, `threshold_a`, `threshold_b`, `length`).
    pub progressive_readout: Option<ScratchSlotId>,
    /// Optional `[M, V]` F32 logits scratch.
    pub logits: Option<ScratchSlotId>,
    /// Optional `[M, V]` F32 separate selection logits scratch (used when
    /// `Demand::LOGITS` is requested alongside active shaping so returned raw
    /// logits remain untouched).
    pub selection_logits: Option<ScratchSlotId>,
    /// Optional `[M, 2]` u32 `(token_id, status)` sampled output scratch.
    pub sampled_tokens: Option<ScratchSlotId>,
    /// Exact sum of all declared scratch slot byte lengths.
    pub total_scratch_bytes: u64,
}

/// Stage node handles emitted for one block's Mamba-2 `StateSpace` mixer
/// (`attention_project -> state_space -> state_space_gate -> attention_output`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateSpaceStageNodes {
    pub project: StepNodeId,
    pub step: StepNodeId,
    pub gate: StepNodeId,
    pub output: StepNodeId,
}

/// Stage node handles emitted for one block's mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MixerStageNodes {
    BlockAttention(block_attention::BlockAttentionNodes),
    Attention(AttentionFullStageNodes),
    Recurrent(RecurrentStageNodes),
    StateSpace(StateSpaceStageNodes),
    ShortConv(ShortConvStageNodes),
}

impl MixerStageNodes {
    pub(crate) fn history_node(self) -> Option<StepNodeId> {
        match self {
            Self::Attention(n) => Some(n.kv),
            Self::BlockAttention(n) => Some(n.kv),
            _ => None,
        }
    }

    pub fn tail_node(self) -> StepNodeId {
        match self {
            Self::Attention(nodes) => nodes.tail(),
            Self::BlockAttention(nodes) => nodes.tail(),
            Self::Recurrent(nodes) => nodes.output,
            Self::StateSpace(nodes) => nodes.output,
            Self::ShortConv(nodes) => nodes.tail(),
        }
    }
}

/// Stage node handles emitted for one block's parallel dense+routed FFN (`moe_tail`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParallelFfnStageNodes {
    pub dense_expand: StepNodeId,
    pub dense_down: StepNodeId,
    pub routed: GeneralRoutedStageNodes,
    pub moe_tail: StepNodeId,
}

/// Stage node handles emitted for one block's per-layer input (PLE) sublayer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PerLayerStageNodes {
    pub gate: StepNodeId,
    pub project: StepNodeId,
    pub post_norm: StepNodeId,
}

pub type RoutedStageNodes = RoutedFullStageNodes;

/// Stage node handles emitted for one block's feed-forward sublayer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FfnStageNodes {
    Dense(DenseFfnStageNodes),
    Routed(RoutedStageNodes),
    GeneralRouted(GeneralRoutedStageNodes),
    Parallel(ParallelFfnStageNodes),
}

impl FfnStageNodes {
    pub fn tail_node(self) -> StepNodeId {
        match self {
            Self::Dense(nodes) => nodes.output,
            Self::Routed(nodes) => nodes.tail(),
            Self::GeneralRouted(nodes) => nodes.tail(),
            Self::Parallel(nodes) => nodes.moe_tail,
        }
    }
}

/// Sinkhorn mixes the old streams at the join. General routing produces
/// one projection, and sharded projections must be reduced before injection.
pub(super) fn separate_ffn_join(
    plan: &TargetProgramPlan,
    block: &crate::TargetBlockProgramSlot,
) -> bool {
    let Some(streams) = block.block_streams() else {
        return false;
    };
    let Some(ffn) = block.feed_forward() else {
        return false;
    };
    if matches!(streams, BlockStreams::Sinkhorn(_)) {
        return true;
    }
    match ffn {
        FeedForwardProgramSlot::GeneralRouted(_) => true,
        FeedForwardProgramSlot::Routed(_) => plan.shard().is_some_and(|s| s.expert_sharded),
        FeedForwardProgramSlot::Dense(_) => plan.shard().is_some_and(|s| s.dense_ffn_sharded),
        FeedForwardProgramSlot::Parallel(_) => false,
    }
}

/// Only the topology of a diagnostic participates in plan identity.
/// The forced values themselves belong to the live flight.
#[derive(Clone, Copy, Debug, Default, Hash, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct RouterProbePlan {
    replace_input: bool,
    capture: bool,
    force_routes: bool,
    force_scores: bool,
}

impl RouterProbePlan {
    pub(super) fn for_step(
        plan: &TargetProgramPlan,
        config: &crate::mesh::RouterProbeConfig,
    ) -> Vec<Self> {
        plan.blocks()
            .iter()
            .enumerate()
            .map(|(layer, block)| {
                let routed = block
                    .feed_forward()
                    .and_then(FeedForwardProgramSlot::banked)
                    .is_some();
                Self {
                    replace_input: block.feed_forward().is_some()
                        && config
                            .override_ffn_input
                            .as_ref()
                            .is_some_and(|(target, _)| *target == layer),
                    capture: routed && config.capture,
                    force_routes: routed && config.force_routes_mask.includes(layer),
                    force_scores: routed && config.force_scores_mask.includes(layer),
                }
            })
            .collect()
    }

    pub(super) fn tag(&self) -> char {
        let flags = u32::from(self.replace_input)
            | u32::from(self.capture) << 1
            | u32::from(self.force_routes) << 2
            | u32::from(self.force_scores) << 3;
        char::from_digit(flags, 16).expect("four probe flags")
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct RouterProbeNodes {
    pub replace_input: Option<StepNodeId>,
    pub capture: Option<StepNodeId>,
    pub force_routes: bool,
    pub force_scores: bool,
}

/// Complete node-ID map for one decoder block inside [`StepGraphLayout`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockStageNodes {
    pub ffn_post: Option<StepNodeId>,
    pub block_index: usize,
    pub mixer_stream_mix: Option<StreamMixStageNodes>,
    pub mixer: MixerStageNodes,
    pub mixer_tail: Option<StepNodeId>,
    pub mixer_stream_join: Option<StepNodeId>,
    pub ffn_stream_mix: Option<StreamMixStageNodes>,
    pub(super) router_probe: RouterProbeNodes,
    pub ffn: Option<FfnStageNodes>,
    pub ffn_tail: Option<StepNodeId>,
    pub ffn_stream_join: Option<StepNodeId>,
    pub per_layer: Option<PerLayerStageNodes>,
    pub ngram: Option<NGramStageNodes>,
}

/// Structural layout of a compiled full-model step graph
/// (`entry -> N blocks -> readout -> sample`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepGraphLayout {
    pub(crate) block_attention: Option<block_attention::BlockAttentionLayout>,
    pub owned_experts: Option<(u64, u64)>,
    pub(crate) reductions: Vec<RankReduction>,
    pub row_class: RowClass,
    pub demand: Demand,
    pub selection_mode: SelectionMode,
    pub topology_key: GraphCompatDigest,
    pub scratch: ScratchSlots,
    pub entry: EntryStageNodes,
    pub entry_repeat: Option<StepNodeId>,
    pub entry_per_layer_proj: Option<StepNodeId>,
    pub entry_per_layer_inputs: Option<StepNodeId>,
    pub entry_node: StepNodeId,
    pub blocks: Vec<BlockStageNodes>,
    pub exit_stream_mix: Option<StreamMixStageNodes>,
    pub exit_stream_collapse: Option<StepNodeId>,
    pub readout_sample: Option<ReadoutSampleStageNodes>,
    pub readout_shape_node: Option<StepNodeId>,
    pub readout_node: Option<StepNodeId>,
    pub sample_node: Option<StepNodeId>,
}

impl StepGraphLayout {
    pub(super) fn reduces_into_residual(&self, node: StepNodeId) -> bool {
        self.reductions.iter().any(|r| r.after == node &&
            matches!(r.base, super::reduction::ReductionBase::Residual { .. }))
    }
}

fn activation_element(dtype: ActivationDType) -> Element {
    match dtype {
        ActivationDType::F16 => Element::f16(),
        ActivationDType::BF16 => Element::bf16(),
    }
}

fn checked_slot_bytes(
    rows: usize,
    cols: u64,
    elem_bytes: usize,
    label: &'static str,
) -> Result<u64, StepBuildError> {
    (rows as u64)
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(elem_bytes as u64))
        .ok_or(StepBuildError::Overflow(label))
}

struct DecoderScratchExtents {
    max_proj_bytes_per_row: u64,
    max_expansion_cols: u64,
    max_attn_out_cols: u64,
    max_attention_selection_bytes: u64,
    max_ffn_inter_cols: u64,
    has_parallel_ffn: bool,
    per_layer_rows_bytes: u64,
    per_layer_inter_cols: u64,
    max_ngram_indices_bytes: u64,
    max_ngram_gathered_bytes: u64,
    max_ngram_gated_bytes: u64,
    streams_bytes: u64,
}

fn decoder_scratch_extents(decoder: &Decoder, plan: &TargetProgramPlan, rows: usize) -> DecoderScratchExtents {
    let mut max_expansion_cols = 0;
    let mut max_proj_bytes_per_row = 0u64;
    let mut max_attn_out_cols = 0u64;
    let mut max_attention_selection_bytes = 0u64;
    let mut max_ffn_inter_cols = 0u64;
    let mut has_parallel_ffn = false;
    let mut per_layer_inter_cols = 0u64;
    let mut max_ngram_indices_bytes = 0u64;
    let mut max_ngram_gathered_bytes = 0u64;
    let mut max_ngram_gated_bytes = 0u64;
    let act_bytes = decoder.activation_dtype.bytes() as u64;
    let rows_u64 = rows.max(1) as u64;
    let per_layer_rows_bytes = decoder.entry.per_layer.as_ref().map_or(0u64, |ple| {
        rows_u64
            .saturating_mul(ple.layers)
            .saturating_mul(ple.width)
            .saturating_mul(4)
    });
    let num_streams = match &decoder.residual {
        ResidualForm::HyperConnections(hc) => hc.streams,
        _ => 1,
    };

    for (idx, block) in decoder.blocks.iter().enumerate() {
        for sublayer in &block.sublayers {
            match &sublayer.op {
                Operator::Attention(attn) => {
                    let q_head_w = if matches!(attn.gate, AttentionGate::Interleaved { .. }) {
                        attn.width.saturating_mul(2)
                    } else {
                        attn.width
                    };
                    // A staged query owns its own slot, independent of fresh keys.
                    let q_cols = if matches!(attn.query_keys, QueryKeys::Direct)
                        && matches!(attn.query, magnitude_family_contracts::QueryProjection::Full(_))
                    {
                        attn.heads.saturating_mul(q_head_w)
                    } else {
                        0
                    };
                    let sep_gate_cols = match attn.gate {
                        AttentionGate::Separate {
                            granularity: GateGranularity::Element,
                            ..
                        } => attn.heads.saturating_mul(attn.width),
                        AttentionGate::Separate {
                            granularity: GateGranularity::Head,
                            ..
                        } => attn.heads,
                        _ => 0,
                    };
                    let kv_cols = attn.kv_heads.saturating_mul(attn.width).saturating_mul(2);
                    let proj_bytes = q_cols
                        .saturating_add(sep_gate_cols)
                        .saturating_add(kv_cols)
                        .saturating_mul(act_bytes);
                    max_proj_bytes_per_row = max_proj_bytes_per_row.max(proj_bytes);
                    max_attn_out_cols =
                        max_attn_out_cols.max(attn.heads.saturating_mul(attn.width));
                    if let Some(HistoryReads::Selected(Selection::Own(indexer))) =
                        attn.history.first().map(|h| &h.reads)
                    {
                        if let IndexerKeys::Pooled(pooled) = &indexer.keys {
                            let block = pooled.rate.max(1);
                            let units_cap = decoder.context_limit.div_ceil(block).max(1);
                            let words = units_cap.div_ceil(32).max(1);
                            let n_scores = words.saturating_mul(32);
                            let idx_q_b = if matches!(indexer.query.input, IndexerInput::Hidden) {
                                rows_u64
                                    .saturating_mul(indexer.heads)
                                    .saturating_mul(indexer.width)
                                    .saturating_mul(act_bytes)
                            } else {
                                0
                            };
                            let idx_k_b = rows_u64.saturating_mul(indexer.width).saturating_mul(4);
                            let latent_b = rows_u64
                                .saturating_mul(indexer.width.saturating_add(5))
                                .saturating_mul(4);
                            let scores_b = rows_u64.saturating_mul(n_scores).saturating_mul(4);
                            let picks_units_b = rows_u64
                                .saturating_mul(
                                    indexer
                                        .top
                                        .saturating_mul(2)
                                        .saturating_add(1)
                                        .saturating_add(words),
                                )
                                .saturating_mul(4);
                            let total_sel = idx_q_b
                                .saturating_add(idx_k_b)
                                .saturating_add(latent_b)
                                .saturating_add(scores_b)
                                .saturating_add(picks_units_b);
                            max_attention_selection_bytes =
                                max_attention_selection_bytes.max(total_sel);
                        }
                    }
                }
                Operator::GatedDelta(_) => {
                    let MixerProgramSlot::Recurrent(binding) = plan.blocks()[idx].mixer() else {
                        unreachable!("validated recurrent block")
                    };
                    let shape = super::bind::DeltaShape::from(binding);
                    let out_cols = shape.nv * shape.width;
                    if shape.ranks.is_some() {
                        max_expansion_cols = max_expansion_cols.max(out_cols);
                    }
                    let proj_cols = shape.projected_cols();
                    let proj_bytes = proj_cols.saturating_mul(act_bytes);
                    max_proj_bytes_per_row = max_proj_bytes_per_row.max(proj_bytes);
                    max_attn_out_cols = max_attn_out_cols.max(out_cols);
                }
                Operator::StateSpace(ss) => {
                    let inner = ss.heads.saturating_mul(ss.head_width);
                    let channels = inner
                        .saturating_add(ss.groups.saturating_mul(ss.state).saturating_mul(2));
                    let proj_cols = inner.saturating_add(channels).saturating_add(ss.heads);
                    let proj_bytes = proj_cols.saturating_mul(act_bytes);
                    max_proj_bytes_per_row = max_proj_bytes_per_row.max(proj_bytes);
                    max_attn_out_cols = max_attn_out_cols.max(inner);
                }
                Operator::ShortConv(sc) => {
                    // `short_conv_project` writes `[M, 2 * CH] f32`.
                    let proj_bytes = sc.channels.saturating_mul(2).saturating_mul(4);
                    max_proj_bytes_per_row = max_proj_bytes_per_row.max(proj_bytes);
                    max_attn_out_cols = max_attn_out_cols.max(sc.channels);
                }
                Operator::DenseFfn(dense) => {
                    max_ffn_inter_cols = max_ffn_inter_cols.max(dense.intermediate);
                }
                Operator::RoutedFfn(_) => {} // Sized from the physical rank buffers.
                Operator::NGramInput(ng) => {
                    let heads = ng.hash.context.saturating_mul(ng.hash.heads_per_order);
                    let idx_b = rows_u64.saturating_mul(heads).saturating_mul(4);
                    let gather_b = rows_u64
                        .saturating_mul(heads)
                        .saturating_mul(ng.width)
                        .saturating_mul(act_bytes);
                    // key `[M, S, H] f32` + value `[M, H] f32` + scales `[M, 2 * S] f32`
                    let gated_b = rows_u64
                        .saturating_mul(
                            num_streams
                                .saturating_add(1)
                                .saturating_mul(decoder.hidden)
                                .saturating_add(num_streams.saturating_mul(2)),
                        )
                        .saturating_mul(4);
                    max_ngram_indices_bytes = max_ngram_indices_bytes.max(idx_b);
                    max_ngram_gathered_bytes = max_ngram_gathered_bytes.max(gather_b);
                    max_ngram_gated_bytes = max_ngram_gated_bytes.max(gated_b);
                }
                Operator::Parallel(branches) => {
                    has_parallel_ffn = true;
                    for branch in branches {
                        if let Operator::DenseFfn(dense) = &branch.op {
                            max_ffn_inter_cols = max_ffn_inter_cols.max(dense.intermediate);
                        }
                    }
                }
                Operator::PerLayerInput(ple) => {
                    per_layer_inter_cols = per_layer_inter_cols.max(ple.width);
                }
            }
        }
    }

    let streams_bytes = match &decoder.residual {
        ResidualForm::HyperConnections(hc) => {
            let s_hidden = rows_u64
                .saturating_mul(hc.streams)
                .saturating_mul(decoder.hidden)
                .saturating_mul(4);
            let mix_aux = match hc.mixing {
                HyperConnectionMixing::LowRankGated { rank } => rows_u64
                    .saturating_mul(rank)
                    .saturating_mul(act_bytes)
                    .saturating_add(rows_u64.saturating_mul(hc.streams).saturating_mul(8)),
                HyperConnectionMixing::Sinkhorn { .. } => {
                    // join_post [M, S] f32 + join_comb [M, S, S] f32 + carried [M, S] f32
                    rows_u64
                        .saturating_mul(
                            hc.streams
                                .saturating_mul(2)
                                .saturating_add(hc.streams.saturating_mul(hc.streams)),
                        )
                        .saturating_mul(4)
                }
            };
            s_hidden.saturating_add(mix_aux)
        }
        _ => 0,
    };

    DecoderScratchExtents {
        max_proj_bytes_per_row,
        max_expansion_cols,
        max_attn_out_cols,
        max_attention_selection_bytes,
        max_ffn_inter_cols,
        has_parallel_ffn,
        per_layer_rows_bytes,
        per_layer_inter_cols,
        max_ngram_indices_bytes,
        max_ngram_gathered_bytes,
        max_ngram_gated_bytes,
        streams_bytes,
    }
}

/// Build and finalize the full-model Seismic [`ComposedStepGraph`]
/// (`entry -> N blocks -> optional readout -> optional sample`) for
/// `(decoder, plan, state_plan, row_class, demand)`.
pub fn build_target_step_graph(
    device_id: DeviceId,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    state_plan: Option<&StateResourcePlan>,
    row_class: RowClass,
    demand: Demand,
    graph_captured: bool,
) -> Result<(ComposedStepGraph, StepGraphLayout), StepBuildError> {
    let selection_mode = SelectionMode::default_for(plan, row_class, demand);
    build_target_step_graph_for_selection(
        device_id,
        decoder,
        plan,
        state_plan,
        row_class,
        demand,
        selection_mode,
        graph_captured,
    )
}

/// Build and finalize the full-model Seismic [`ComposedStepGraph`] for an
/// explicit admitted [`SelectionMode`].
#[allow(clippy::too_many_arguments)]
pub fn build_target_step_graph_for_selection(
    device_id: DeviceId,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    state_plan: Option<&StateResourcePlan>,
    row_class: RowClass,
    demand: Demand,
    selection_mode: SelectionMode,
    graph_captured: bool,
) -> Result<(ComposedStepGraph, StepGraphLayout), StepBuildError> {
    let (graph, _specs, layout) = build_target_step_graph_with_specs(
        device_id,
        decoder,
        plan,
        state_plan,
        row_class,
        demand,
        selection_mode,
        0,
        &[],
        graph_captured,
    )?;
    Ok((graph, layout))
}

/// Build and finalize the full-model Seismic [`ComposedStepGraph`] while
/// also returning the exact [`ScratchSlotSpec`]s registered during composition
/// (consumed by Option C post-partition region fusion).
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_target_step_graph_with_specs(
    device_id: DeviceId,
    decoder: &Decoder,
    plan: &TargetProgramPlan,
    state_plan: Option<&StateResourcePlan>,
    row_class: RowClass,
    demand: Demand,
    selection_mode: SelectionMode,
    overlays: usize,
    router_probes: &[RouterProbePlan],
    graph_captured: bool,
) -> Result<(ComposedStepGraph, Vec<ScratchSlotSpec>, StepGraphLayout), StepBuildError> {
    let _support = supports_target_plan(decoder, plan)?;
    let owned_experts = plan.shard().and_then(|s| s.owned_experts);

    let rows = row_class.rows();
    let act_elem = activation_element(decoder.activation_dtype);
    let act_bytes = decoder.activation_dtype.bytes();
    let hidden = decoder.hidden;
    let vocab = decoder.active_vocabulary();

    let extents = decoder_scratch_extents(decoder, plan, rows);
    let (max_routed_routes_bytes, max_routed_group_bytes, max_routed_inter_bytes) =
        super::bind::routed_slot_bytes(plan, act_elem, hidden, row_class)?;
    let max_proj_bytes_per_row = extents.max_proj_bytes_per_row;
    let max_attn_out_cols = extents.max_attn_out_cols;
    let max_ffn_inter_cols = extents.max_ffn_inter_cols;

    let mut composer = StepGraphComposer::new(device_id, graph_captured);
    let mut next_alloc_id = SCRATCH_ALLOC_ID_BASE;
    let mut total_scratch_bytes = 0u64;

    let mut add_slot = |composer: &mut StepGraphComposer,
                        elem: Element,
                        shape: &[usize],
                        byte_len: u64|
     -> Result<ScratchSlotId, StepBuildError> {
        let alloc_id = next_alloc_id;
        next_alloc_id = next_alloc_id
            .checked_add(1)
            .ok_or(StepBuildError::Overflow("scratch allocation id"))?;
        let geom = dense_geometry_key(alloc_id, elem, shape);
        let slot = composer.add_scratch_slot(byte_len, SCRATCH_ALIGN_BYTES, geom)?;
        total_scratch_bytes = total_scratch_bytes
            .checked_add(byte_len)
            .ok_or(StepBuildError::Overflow("total scratch bytes"))?;
        Ok(slot)
    };

    // 1. Allocate shared scratch slots with exact byte sizing from Decoder.
    // The residual stream is F32 `[M, H]` across all kernels.
    let hidden_bytes = checked_slot_bytes(rows, hidden, 4, "hidden scratch")?;
    let hidden_slot = add_slot(
        &mut composer,
        Element::f32(),
        &[rows, hidden as usize],
        hidden_bytes,
    )?;

    let stack = if matches!(decoder.residual, ResidualForm::BlockAttention { .. }) {
        let bytes = super::bind::block_attention_bytes(decoder, rows as u64)
            .map_err(|detail| UnsupportedModel::PlanMismatch { detail })?;
        add_slot(&mut composer, Element::u32(), &[bytes.div_ceil(4) as usize], bytes)?;
        Some(block_attention::schedule(decoder)?)
    } else {
        None
    };
    let streams_slot = if extents.streams_bytes > 0 {
        let u32_words = extents.streams_bytes.div_ceil(4) as usize;
        Some(add_slot(
            &mut composer,
            Element::u32(),
            &[u32_words],
            extents.streams_bytes,
        )?)
    } else {
        None
    };

    let qkv_slot = if max_proj_bytes_per_row > 0 {
        let bytes = (rows as u64)
            .checked_mul(max_proj_bytes_per_row)
            .ok_or(StepBuildError::Overflow("qkv scratch"))?;
        let u32_words = (max_proj_bytes_per_row.div_ceil(4)) as usize;
        Some(add_slot(
            &mut composer,
            Element::u32(),
            &[rows, u32_words],
            bytes,
        )?)
    } else {
        None
    };

    let expansion_slots = if extents.max_expansion_cols > 0 {
        let cols = extents.max_expansion_cols;
        let bytes = checked_slot_bytes(rows, cols, act_bytes, "Kimi Delta expansion")?;
        Some([
            add_slot(&mut composer, act_elem, &[rows, cols as usize], bytes)?,
            add_slot(&mut composer, act_elem, &[rows, cols as usize], bytes)?,
        ])
    } else {
        None
    };

    let attn_out_slot = if max_attn_out_cols > 0 {
        let bytes = checked_slot_bytes(rows, max_attn_out_cols, act_bytes, "attn_out scratch")?;
        Some(add_slot(
            &mut composer,
            act_elem,
            &[rows, max_attn_out_cols as usize],
            bytes,
        )?)
    } else {
        None
    };

    let attention_selection_slot = if extents.max_attention_selection_bytes > 0 {
        let u32_words = extents.max_attention_selection_bytes.div_ceil(4) as usize;
        Some(add_slot(
            &mut composer,
            Element::u32(),
            &[u32_words],
            extents.max_attention_selection_bytes,
        )?)
    } else {
        None
    };

    let mut attention_staging = std::collections::HashMap::new();
    let mut rank_queries = std::collections::HashMap::new();
    let picked_slots = super::bind::picked::layout(
        decoder, plan, row_class, act_elem,
        |elem, dims| {
            let (bytes, _) = seismic::Tensor::canonical_layout(elem, dims)
                .map_err(|e| e.to_string())?;
            let shape = dims.iter().copied().map(usize::try_from)
                .collect::<Result<Vec<_>, _>>().map_err(|e| e.to_string())?;
            add_slot(&mut composer, elem, &shape, bytes).map_err(|e| e.to_string())
        },
        |slot, _| Ok(*slot),
    ).map_err(StepGraphError::DispatchFailed)?;

    let mut selection_auxiliary = std::collections::HashMap::new();
    for block in plan.blocks() {
        let MixerProgramSlot::Attention(binding) = block.mixer() else {
            continue;
        };
        let key = super::bind::AttentionScratchKey::new(&binding);
        if let std::collections::hash_map::Entry::Vacant(entry) = attention_staging.entry(key) {
            entry.insert(crate::operators::compiled::AttentionStaging::allocate(&binding, |elem, width| {
                let size = if elem == Element::f32() { 4 } else { act_bytes };
                let bytes = checked_slot_bytes(rows, width, size, "attention projection")?;
                add_slot(&mut composer, elem, &[rows, width as usize], bytes)
            })?);
        }
        if let Some(sel) = binding.selection {
            if matches!(sel.indexer.input, IndexerInput::QueryRank) {
                if let std::collections::hash_map::Entry::Vacant(entry) = rank_queries.entry(sel.scratch_key()) {
                    let width = sel.indexer.heads * sel.indexer.width;
                    let bytes = checked_slot_bytes(rows, width, act_bytes, "indexer query")?;
                    entry.insert(add_slot(&mut composer, act_elem, &[rows, width as usize], bytes)?);
                }
            }
            selection_auxiliary
                .entry(sel.scratch_key())
                .or_insert_with(crate::operators::compiled::SelectionAuxiliary::default)
                .reserve(&sel, act_elem, |elem, width| {
                    let size = if elem == Element::f32() { 4 } else { act_bytes };
                    let bytes = checked_slot_bytes(rows, width, size, "indexer auxiliary scratch")?;
                    add_slot(&mut composer, elem, &[rows, width as usize], bytes)
                })?;
        }
    }

    let ffn_inter_slot = if max_ffn_inter_cols > 0 {
        let bytes = checked_slot_bytes(rows, max_ffn_inter_cols, act_bytes, "ffn_inter scratch")?;
        Some(add_slot(
            &mut composer,
            act_elem,
            &[rows, max_ffn_inter_cols as usize],
            bytes,
        )?)
    } else {
        None
    };

    let routed_routes_slot = if max_routed_routes_bytes > 0 {
        let u32_words = max_routed_routes_bytes.div_ceil(4) as usize;
        Some(add_slot(
            &mut composer,
            Element::u32(),
            &[u32_words],
            max_routed_routes_bytes,
        )?)
    } else {
        None
    };

    let routed_group_slot = if max_routed_group_bytes > 0 {
        let u32_words = max_routed_group_bytes.div_ceil(4) as usize;
        Some(add_slot(
            &mut composer,
            Element::u32(),
            &[u32_words],
            max_routed_group_bytes,
        )?)
    } else {
        None
    };

    let routed_inter_slot = if max_routed_inter_bytes > 0 {
        let u32_words = max_routed_inter_bytes.div_ceil(4) as usize;
        Some(add_slot(
            &mut composer,
            Element::u32(),
            &[u32_words],
            max_routed_inter_bytes,
        )?)
    } else {
        None
    };

    let parallel_dense_out_slot = if extents.has_parallel_ffn {
        Some(add_slot(
            &mut composer,
            Element::f32(),
            &[rows, hidden as usize],
            hidden_bytes,
        )?)
    } else {
        None
    };

    let parallel_routed_out_slot = if extents.has_parallel_ffn {
        Some(add_slot(
            &mut composer,
            Element::f32(),
            &[rows, hidden as usize],
            hidden_bytes,
        )?)
    } else {
        None
    };

    let per_layer_rows_slot = if extents.per_layer_rows_bytes > 0 {
        let f32_elems = extents.per_layer_rows_bytes.div_ceil(4) as usize;
        Some(add_slot(
            &mut composer,
            Element::f32(),
            &[f32_elems],
            extents.per_layer_rows_bytes,
        )?)
    } else {
        None
    };

    let per_layer_inter_slot = if extents.per_layer_inter_cols > 0 {
        let bytes = checked_slot_bytes(
            rows,
            extents.per_layer_inter_cols,
            act_bytes,
            "per_layer_inter scratch",
        )?;
        Some(add_slot(
            &mut composer,
            act_elem,
            &[rows, extents.per_layer_inter_cols as usize],
            bytes,
        )?)
    } else {
        None
    };

    let ngram_indices_slot = if extents.max_ngram_indices_bytes > 0 {
        let u32_words = extents.max_ngram_indices_bytes.div_ceil(4) as usize;
        Some(add_slot(
            &mut composer,
            Element::u32(),
            &[u32_words],
            extents.max_ngram_indices_bytes,
        )?)
    } else {
        None
    };

    let ngram_gathered_slot = if extents.max_ngram_gathered_bytes > 0 {
        let u32_words = extents.max_ngram_gathered_bytes.div_ceil(4) as usize;
        Some(add_slot(
            &mut composer,
            Element::u32(),
            &[u32_words],
            extents.max_ngram_gathered_bytes,
        )?)
    } else {
        None
    };

    let ngram_gated_slot = if extents.max_ngram_gated_bytes > 0 {
        let u32_words = extents.max_ngram_gated_bytes.div_ceil(4) as usize;
        Some(add_slot(
            &mut composer,
            Element::u32(),
            &[u32_words],
            extents.max_ngram_gated_bytes,
        )?)
    } else {
        None
    };

    let needs_features = demand.computes_features();
    let needs_logits = demand.computes_logits();
    let needs_sample = selection_mode.selects();
    debug_assert_eq!(needs_sample, demand.contains(Demand::SELECT));
    let use_certified = selection_mode.uses_certified_head();
    let has_readout = needs_features || needs_logits || needs_sample;
    let include_features_node = needs_features && (!use_certified || plan.residual_feature_width().is_some());
    let head_kind = if needs_logits {
        Some(if use_certified {
            ReadoutHeadKind::Certified
        } else {
            ReadoutHeadKind::Single
        })
    } else {
        None
    };

    let (out, features_rows, selected) = super::bind::readout_rows(state_plan, row_class, demand);
    let readout_rows = if use_certified { out.min(MAX_CERTIFIED_ROWS) } else { out }.max(1);
    let feature_rows = if use_certified {
        features_rows.max(readout_rows)
    } else {
        features_rows.max(1)
    };
    let selection_rows = selected.max(1);

    let (feature_element, feature_width) = plan.feature_layout(hidden);
    let feature_bytes = if plan.residual_feature_width().is_some() { 4 } else { act_bytes };
    let readout_features_bytes =
        checked_slot_bytes(feature_rows, feature_width, feature_bytes, "readout_features scratch")?;
    let readout_features_slot = if needs_features || use_certified {
        Some(add_slot(
            &mut composer,
            feature_element,
            &[feature_rows, feature_width as usize],
            readout_features_bytes,
        )?)
    } else {
        None
    };

    let logits_bytes = checked_slot_bytes(readout_rows, vocab, 4, "logits scratch")?;
    let progressive_readout_slot = if use_certified {
        // coarse [readout_rows, vocab] f32 + fine [readout_rows, vocab] f32 + threshold_a/b/length [readout_rows, 3] f32
        let aux_bytes = checked_slot_bytes(readout_rows, 3, 4, "progressive aux scratch")?;
        let prog_bytes = logits_bytes
            .checked_mul(2)
            .and_then(|b| b.checked_add(aux_bytes))
            .ok_or(StepBuildError::Overflow("progressive readout scratch"))?;
        let prog_words = prog_bytes.div_ceil(4) as usize;
        Some(add_slot(
            &mut composer,
            Element::u32(),
            &[prog_words],
            prog_bytes,
        )?)
    } else {
        None
    };

    let logits_slot = if needs_logits {
        Some(add_slot(
            &mut composer,
            Element::f32(),
            &[readout_rows, vocab as usize],
            logits_bytes,
        )?)
    } else {
        None
    };

    let selection_logits_slot = if selection_mode.uses_separate_selection_logits() {
        Some(add_slot(
            &mut composer,
            Element::f32(),
            &[selection_rows, vocab as usize],
            checked_slot_bytes(selection_rows, vocab, 4, "selection logits")?,
        )?)
    } else {
        None
    };

    let sampled_bytes = checked_slot_bytes(selection_rows, 2, 4, "sampled_tokens scratch")?;
    let sampled_slot = if needs_sample {
        Some(add_slot(
            &mut composer,
            Element::u32(),
            &[selection_rows, 2],
            sampled_bytes,
        )?)
    } else {
        None
    };

    let scratch = ScratchSlots {
        hidden: hidden_slot,
        streams: streams_slot,
        qkv: qkv_slot,
        attn_out: attn_out_slot,
        attention_selection: attention_selection_slot,
        ffn_inter: ffn_inter_slot,
        routed_routes: routed_routes_slot,
        routed_group: routed_group_slot,
        routed_inter: routed_inter_slot,
        parallel_dense_out: parallel_dense_out_slot,
        parallel_routed_out: parallel_routed_out_slot,
        per_layer_rows: per_layer_rows_slot,
        per_layer_inter: per_layer_inter_slot,
        ngram_indices: ngram_indices_slot,
        ngram_gathered: ngram_gathered_slot,
        ngram_gated: ngram_gated_slot,
        readout_features: readout_features_slot,
        progressive_readout: progressive_readout_slot,
        logits: logits_slot,
        selection_logits: selection_logits_slot,
        sampled_tokens: sampled_slot,
        total_scratch_bytes,
    };

    let stage_prefix = row_class.label();

    // 2. Token embedding, optional weighted RMS norm and conditioning.
    let entry = append_entry_stage(
        &mut composer,
        stage_prefix,
        Vec::new(),
        Some(hidden_slot),
        NodeWorkloadMetrics {
            dram_bytes: hidden_bytes,
            ..NodeWorkloadMetrics::default()
        },
        match &decoder.entry.norm {
            Some(EntryNorm::Rms { text_only, .. }) => Some(crate::operators::compiled::WeightedEntryNorm {
                text_only: *text_only,
                workload: NodeWorkloadMetrics::vector_fp32(
                    (rows as u64).saturating_mul(hidden).saturating_mul(4) as f64,
                    hidden_bytes.saturating_mul(2),
                    0,
                ),
            }),
            None | Some(EntryNorm::Unweighted(_)) => None,
        },
        overlays,
    )?;
    let mut cursor = entry.tail();

    let mut block_attention = if let Some(plan) = stack {
        cursor = block_attention::append(&mut composer, cursor, format!("{stage_prefix}_stack_enter"))?;
        Some(block_attention::BlockAttentionLayout { plan, enter: cursor, exit: None })
    } else {
        None
    };

    let entry_repeat = if matches!(decoder.residual, ResidualForm::HyperConnections(_)) {
        let mut rep_spec = KernelNodeSpec::new(
            format!("{stage_prefix}_entry_repeat_rows"),
            composer.device_id(),
            vec![cursor],
            NodeWorkloadMetrics::default(),
        );
        rep_spec.scratch_reads.push(hidden_slot);
        if let Some(s_slot) = streams_slot {
            rep_spec.scratch_writes.push(ScratchWriteSpec {
                slot: s_slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        let node = composer.add_kernel_node(rep_spec)?;
        cursor = node;
        Some(node)
    } else {
        None
    };

    let (entry_per_layer_proj, entry_per_layer_inputs) = if let Some(ple_slot) = per_layer_rows_slot {
        let mut proj_spec = KernelNodeSpec::new(
            format!("{stage_prefix}_entry_per_layer_proj"),
            composer.device_id(),
            vec![cursor],
            NodeWorkloadMetrics::default(),
        );
        proj_spec.scratch_reads.push(hidden_slot);
        proj_spec.scratch_writes.push(ScratchWriteSpec {
            slot: ple_slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
        let proj_node = composer.add_kernel_node(proj_spec)?;

        let mut inputs_spec = KernelNodeSpec::new(
            format!("{stage_prefix}_entry_per_layer_inputs"),
            composer.device_id(),
            vec![proj_node],
            NodeWorkloadMetrics::default(),
        );
        inputs_spec.scratch_reads.push(ple_slot);
        inputs_spec.scratch_writes.push(ScratchWriteSpec {
            slot: ple_slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
        let inputs_node = composer.add_kernel_node(inputs_spec)?;
        cursor = inputs_node;
        (Some(proj_node), Some(inputs_node))
    } else {
        (None, None)
    };

    // Each prefill RoutedFfn block publishes a GPU-producer cert on its group
    // slot and pins it for its consumers; distinct logical ScratchSlotIds per
    // block avoid `AllocationPinned` across blocks while `plan_scratch_arena`
    // aliases their sequential lifetimes to the same physical arena offset.
    let mut routed_group_used = false;
    let mut alloc_routed_group_slot =
        |composer: &mut StepGraphComposer| -> Result<ScratchSlotId, StepBuildError> {
            if !routed_group_used {
                routed_group_used = true;
                return Ok(routed_group_slot
                    .expect("routed_group_slot allocated whenever decoder has RoutedFfn"));
            }
            let alloc_id = next_alloc_id;
            next_alloc_id = next_alloc_id
                .checked_add(1)
                .ok_or(StepBuildError::Overflow("scratch allocation id"))?;
            let u32_words = max_routed_group_bytes.div_ceil(4) as usize;
            let geom = dense_geometry_key(alloc_id, Element::u32(), &[u32_words]);
            Ok(composer.add_scratch_slot(
                max_routed_group_bytes,
                SCRATCH_ALIGN_BYTES,
                geom,
            )?)
        };

    // 3. Per-block stages (`0..N`).
    let mut blocks = Vec::with_capacity(plan.blocks().len());
    for (block_idx, block_slot) in plan.blocks().iter().enumerate() {
        let prefix = format!("{stage_prefix}_b{block_idx}");
        let is_sinkhorn = matches!(block_slot.block_streams(), Some(BlockStreams::Sinkhorn(_)));
        let has_streams = matches!(
            block_slot.block_streams(),
            Some(BlockStreams::LowRank(_) | BlockStreams::Sinkhorn(_))
        );

        let mixer_stream_mix = if has_streams {
            let mix = append_stream_mix_stage(
                &mut composer,
                &format!("{prefix}_mixer"),
                vec![cursor],
                is_sinkhorn,
                None,
                Some(hidden_slot),
                NodeWorkloadMetrics::default(),
                (!is_sinkhorn).then(NodeWorkloadMetrics::default),
            )?;
            cursor = mix.tail();
            Some(mix)
        } else {
            None
        };

        // 3a. Mixer stage (Lane 2 real Wave 1/2 stage composers).
        let (mixer, mixer_tail) = match block_slot.mixer() {
            MixerProgramSlot::ShortConv(binding) => {
                let has_tail = !matches!(binding.tail, SublayerTail::Residual);
                let nodes = append_short_conv_stage(
                    &mut composer,
                    &prefix,
                    vec![cursor],
                    qkv_slot,
                    attn_out_slot,
                    has_tail,
                    NodeWorkloadMetrics::default(),
                    NodeWorkloadMetrics::default(),
                    NodeWorkloadMetrics::default(),
                    has_tail.then(NodeWorkloadMetrics::default),
                )?;
                let tail = nodes.tail;
                (MixerStageNodes::ShortConv(nodes), tail)
            }
            MixerProgramSlot::Attention(_) if block_attention.is_some() => {
                let nodes = block_attention::visit(&mut composer, &prefix, cursor, &decoder.blocks[block_idx])?;
                (MixerStageNodes::BlockAttention(nodes), None)
            }
            MixerProgramSlot::Attention(binding) => {
                let has_tail = !matches!(binding.tail, SublayerTail::Residual);
                let picked_cfg = super::bind::picked::stage(
                    decoder, block_idx, binding.picked, &picked_slots,
                ).map_err(StepGraphError::DispatchFailed)?;
                let selection_cfg = binding.selection.map(|sel| {
                    let auxiliary = selection_auxiliary[&sel.scratch_key()].for_block(&sel);
                    AttentionSelectionStageConfig {
                        rank_query: matches!(sel.indexer.input, IndexerInput::QueryRank)
                            .then(|| rank_queries[&sel.scratch_key()]),
                        separate_project: !binding.fuses_selection_projections(),
                        selection_slot: attention_selection_slot,
                        auxiliary: crate::operators::compiled::SelectionAuxiliary {
                            gate: auxiliary.gate.copied(),
                            head_weights: auxiliary.head_weights.copied(),
                        },
                    }
                });
                // `attention_kv` handles fresh K/V append inline when `has_fresh_k` is true.
                let nodes = append_attention_full_stage(
                    &mut composer,
                    &prefix,
                    vec![cursor],
                    qkv_slot,
                    attn_out_slot,
                    &binding,
                    attention_staging[&super::bind::AttentionScratchKey::new(&binding)],
                    selection_cfg,
                    picked_cfg,
                    Vec::new(),
                    false,
                    has_tail,
                    NodeWorkloadMetrics::default(),
                    None,
                    NodeWorkloadMetrics::default(),
                    NodeWorkloadMetrics::default(),
                    has_tail.then(NodeWorkloadMetrics::default),
                )?;
                let tail = nodes.tail;
                (MixerStageNodes::Attention(nodes), tail)
            }
            MixerProgramSlot::Recurrent(binding) => {
                let nodes = append_recurrent_stage(
                    &mut composer,
                    &prefix,
                    vec![cursor],
                    qkv_slot,
                    attn_out_slot,
                    match binding.form {
                        RecurrentForm::PerHead => None,
                        RecurrentForm::PerChannel { .. } => expansion_slots,
                    },
                    NodeWorkloadMetrics::default(),
                    NodeWorkloadMetrics::default(),
                    NodeWorkloadMetrics::default(),
                )?;
                let sublayer_out = &decoder.blocks[block_idx].sublayers[0].output;
                let tail = match sublayer_out {
                    OutputForm::Residual | OutputForm::Scatter => None,
                    OutputForm::PostNorm(_) | OutputForm::ScaledPostNorm { .. } => {
                        Some(append_post_norm_residual_stage(
                            &mut composer,
                            format!("{prefix}_recurrent_post_norm"),
                            vec![nodes.output],
                            NodeWorkloadMetrics::default(),
                            vec![hidden_slot],
                            vec![ScratchWriteSpec {
                                slot: hidden_slot,
                                coverage: WriteCoverageProof::FullDenseRange,
                                publish_obligation: None,
                            }],
                            Vec::new(),
                            Vec::new(),
                        )?)
                    }
                    OutputForm::GatedPostNorm { .. } => {
                        Some(append_gated_post_norm_residual_stage(
                            &mut composer,
                            format!("{prefix}_recurrent_gated_post_norm"),
                            vec![nodes.output],
                            NodeWorkloadMetrics::default(),
                            vec![hidden_slot],
                            vec![ScratchWriteSpec {
                                slot: hidden_slot,
                                coverage: WriteCoverageProof::FullDenseRange,
                                publish_obligation: None,
                            }],
                            Vec::new(),
                            Vec::new(),
                        )?)
                    }
                    _ => unreachable!("checked by supports_decoder"),
                };
                (MixerStageNodes::Recurrent(nodes), tail)
            }
            MixerProgramSlot::StateSpace(_) => {
                let mut proj_spec = KernelNodeSpec::new(
                    format!("{prefix}_state_space_project"),
                    composer.device_id(),
                    vec![cursor],
                    NodeWorkloadMetrics::default(),
                );
                if let Some(slot) = qkv_slot {
                    proj_spec.scratch_writes.push(ScratchWriteSpec {
                        slot,
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    });
                }
                let project = composer.add_kernel_node(proj_spec)?;

                let mut step_spec = KernelNodeSpec::new(
                    format!("{prefix}_state_space"),
                    composer.device_id(),
                    vec![project],
                    NodeWorkloadMetrics::default(),
                );
                if let Some(slot) = qkv_slot {
                    step_spec.scratch_reads.push(slot);
                }
                if let Some(slot) = attn_out_slot {
                    step_spec.scratch_writes.push(ScratchWriteSpec {
                        slot,
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    });
                }
                let step = composer.add_kernel_node(step_spec)?;

                let mut gate_spec = KernelNodeSpec::new(
                    format!("{prefix}_state_space_gate"),
                    composer.device_id(),
                    vec![step],
                    NodeWorkloadMetrics::default(),
                );
                if let Some(slot) = qkv_slot {
                    gate_spec.scratch_reads.push(slot);
                }
                if let Some(slot) = attn_out_slot {
                    gate_spec.scratch_reads.push(slot);
                    gate_spec.scratch_writes.push(ScratchWriteSpec {
                        slot,
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    });
                }
                let gate = composer.add_kernel_node(gate_spec)?;

                let mut out_spec = KernelNodeSpec::new(
                    format!("{prefix}_state_space_output"),
                    composer.device_id(),
                    vec![gate],
                    NodeWorkloadMetrics::default(),
                );
                if let Some(slot) = attn_out_slot {
                    out_spec.scratch_reads.push(slot);
                }
                let output = composer.add_kernel_node(out_spec)?;

                let nodes = StateSpaceStageNodes {
                    project,
                    step,
                    gate,
                    output,
                };
                let sublayer_out = &decoder.blocks[block_idx].sublayers[0].output;
                let tail = match sublayer_out {
                    OutputForm::Residual | OutputForm::Scatter => None,
                    OutputForm::PostNorm(_) | OutputForm::ScaledPostNorm { .. } => {
                        Some(append_post_norm_residual_stage(
                            &mut composer,
                            format!("{prefix}_state_space_post_norm"),
                            vec![nodes.output],
                            NodeWorkloadMetrics::default(),
                            vec![hidden_slot],
                            vec![ScratchWriteSpec {
                                slot: hidden_slot,
                                coverage: WriteCoverageProof::FullDenseRange,
                                publish_obligation: None,
                            }],
                            Vec::new(),
                            Vec::new(),
                        )?)
                    }
                    OutputForm::GatedPostNorm { .. } => {
                        Some(append_gated_post_norm_residual_stage(
                            &mut composer,
                            format!("{prefix}_state_space_gated_post_norm"),
                            vec![nodes.output],
                            NodeWorkloadMetrics::default(),
                            vec![hidden_slot],
                            vec![ScratchWriteSpec {
                                slot: hidden_slot,
                                coverage: WriteCoverageProof::FullDenseRange,
                                publish_obligation: None,
                            }],
                            Vec::new(),
                            Vec::new(),
                        )?)
                    }
                    _ => unreachable!("checked by supports_decoder"),
                };
                (MixerStageNodes::StateSpace(nodes), tail)
            }
        };
        cursor = mixer_tail.unwrap_or_else(|| mixer.tail_node());

        let mixer_stream_join = if has_streams {
            let join = append_stream_join_stage(
                &mut composer,
                &format!("{prefix}_mixer"),
                vec![cursor],
                NodeWorkloadMetrics::default(),
            )?;
            cursor = join;
            Some(join)
        } else {
            None
        };

        let ffn_stream_mix = if has_streams && block_slot.feed_forward().is_some() {
            let mix = append_stream_mix_stage(
                &mut composer,
                &format!("{prefix}_ffn"),
                vec![cursor],
                is_sinkhorn,
                None,
                Some(hidden_slot),
                NodeWorkloadMetrics::default(),
                (!is_sinkhorn).then(NodeWorkloadMetrics::default),
            )?;
            cursor = mix.tail();
            Some(mix)
        } else {
            None
        };

        let probe = router_probes.get(block_idx).copied().unwrap_or_default();
        let mut copy = |replace: bool| -> Result<StepNodeId, StepBuildError> {
            let name = if replace { "override_input" } else { "capture_input" };
            let mut spec = KernelNodeSpec::new(
                format!("{prefix}_{name}"),
                composer.device_id(),
                vec![cursor],
                NodeWorkloadMetrics::default(),
            );
            if replace {
                spec.scratch_writes.push(ScratchWriteSpec {
                    slot: hidden_slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            } else {
                spec.scratch_reads.push(hidden_slot);
            }
            cursor = composer.add_kernel_node(spec)?;
            Ok(cursor)
        };
        let router_probe = RouterProbeNodes {
            replace_input: probe.replace_input.then(|| copy(true)).transpose()?,
            capture: probe.capture.then(|| copy(false)).transpose()?,
            force_routes: probe.force_routes,
            force_scores: probe.force_scores,
        };

        // 3b. Optional feed-forward stage.
        let (ffn, tail) = match block_slot.feed_forward() {
            None => (None, SublayerTail::Residual),
            Some(FeedForwardProgramSlot::Dense(binding)) => {
                let nodes = append_dense_ffn_stage(
                    &mut composer,
                    &prefix,
                    vec![cursor],
                    ffn_inter_slot,
                    NodeWorkloadMetrics::default(),
                    NodeWorkloadMetrics::default(),
                )?;
                cursor = nodes.output;
                (Some(FfnStageNodes::Dense(nodes)), binding.tail)
            }
            Some(FeedForwardProgramSlot::Routed(binding)) => {
                let group_cfg = if row_class.is_prefill() {
                    let g_slot = alloc_routed_group_slot(&mut composer)?;
                    let b_cap = routed_group_max_blocks(rows, binding.selected, binding.local_experts);
                    Some((
                        g_slot,
                        ResolvedObligation::IndexBounds {
                            bound: binding.local_experts,
                            absent_sentinel: None,
                        },
                        [b_cap as u32, 1, 1],
                    ))
                } else {
                    None
                };
                let nodes = append_routed_full_stage(
                    &mut composer,
                    &prefix,
                    vec![cursor],
                    hidden_slot,
                    routed_routes_slot,
                    block_slot.bank().map(|(_, bank)| bank),
                    owned_experts.is_some(),
                    group_cfg,
                    routed_inter_slot,
                    NodeWorkloadMetrics::default(),
                    row_class.is_prefill().then(NodeWorkloadMetrics::default),
                    NodeWorkloadMetrics::default(),
                    NodeWorkloadMetrics::default(),
                )?;
                cursor = nodes.tail();
                (Some(FfnStageNodes::Routed(nodes)), SublayerTail::Residual)
            }
            Some(FeedForwardProgramSlot::GeneralRouted(binding)) => {
                let group_cfg = if row_class.is_prefill() {
                    let g_slot = alloc_routed_group_slot(&mut composer)?;
                    let b_cap = routed_group_max_blocks(
                        rows,
                        binding.shape.selected,
                        binding.shape.local_experts,
                    );
                    Some((
                        g_slot,
                        ResolvedObligation::IndexBounds {
                            bound: binding.shape.local_experts,
                            absent_sentinel: None,
                        },
                        [b_cap as u32, 1, 1],
                    ))
                } else {
                    None
                };
                let nodes = append_general_routed_stage(
                    &mut composer,
                    &prefix,
                    vec![cursor],
                    routed_routes_slot,
                    block_slot.bank().map(|(_, bank)| bank),
                    owned_experts.is_some(),
                    group_cfg,
                    routed_inter_slot,
                    &binding,
                )?;
                cursor = nodes.tail();
                (Some(FfnStageNodes::GeneralRouted(nodes)), binding.tail)
            }
            Some(FeedForwardProgramSlot::Parallel(binding)) => {
                let dense_expand_node = {
                    let mut spec = KernelNodeSpec::new(
                        format!("{prefix}_parallel_dense_expand"),
                        composer.device_id(),
                        vec![cursor],
                        NodeWorkloadMetrics::default(),
                    );
                    spec.scratch_reads.push(hidden_slot);
                    if let Some(inter) = ffn_inter_slot {
                        spec.scratch_writes.push(ScratchWriteSpec {
                            slot: inter,
                            coverage: WriteCoverageProof::FullDenseRange,
                            publish_obligation: None,
                        });
                    }
                    composer.add_kernel_node(spec)?
                };
                let dense_down_node = {
                    let mut spec = KernelNodeSpec::new(
                        format!("{prefix}_parallel_dense_down"),
                        composer.device_id(),
                        vec![dense_expand_node],
                        NodeWorkloadMetrics::default(),
                    );
                    if let Some(inter) = ffn_inter_slot {
                        spec.scratch_reads.push(inter);
                    }
                    if let Some(dense_out) = parallel_dense_out_slot {
                        spec.scratch_writes.push(ScratchWriteSpec {
                            slot: dense_out,
                            coverage: WriteCoverageProof::FullDenseRange,
                            publish_obligation: None,
                        });
                    }
                    composer.add_kernel_node(spec)?
                };

                let group_cfg = if row_class.is_prefill() {
                    let g_slot = alloc_routed_group_slot(&mut composer)?;
                    let b_cap = routed_group_max_blocks(
                        rows,
                        binding.routed.shape.selected,
                        binding.routed.shape.local_experts,
                    );
                    Some((
                        g_slot,
                        ResolvedObligation::IndexBounds {
                            bound: binding.routed.shape.local_experts,
                            absent_sentinel: None,
                        },
                        [b_cap as u32, 1, 1],
                    ))
                } else {
                    None
                };
                let routed_nodes = append_general_routed_stage(
                    &mut composer,
                    &format!("{prefix}_parallel_routed"),
                    vec![cursor],
                    routed_routes_slot,
                    block_slot.bank().map(|(_, bank)| bank),
                    owned_experts.is_some(),
                    group_cfg,
                    routed_inter_slot,
                    &binding.routed,
                )?;

                let mut tail_reads = vec![hidden_slot];
                if let Some(d_out) = parallel_dense_out_slot {
                    tail_reads.push(d_out);
                }
                if let Some(r_out) = parallel_routed_out_slot {
                    tail_reads.push(r_out);
                }
                let moe_tail_node = append_moe_tail_stage(
                    &mut composer,
                    format!("{prefix}_parallel_moe_tail"),
                    vec![dense_down_node, routed_nodes.tail()],
                    NodeWorkloadMetrics::default(),
                    tail_reads,
                    vec![ScratchWriteSpec {
                        slot: hidden_slot,
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    }],
                    Vec::new(),
                    Vec::new(),
                    None,
                )?;
                cursor = moe_tail_node;
                (
                    Some(FfnStageNodes::Parallel(ParallelFfnStageNodes {
                        dense_expand: dense_expand_node,
                        dense_down: dense_down_node,
                        routed: routed_nodes,
                        moe_tail: moe_tail_node,
                    })),
                    SublayerTail::Residual,
                )
            }
        };

        let ffn_tail = match tail {
            SublayerTail::Residual => None,
            SublayerTail::PostNorm { .. } => {
                let t = append_post_norm_residual_stage(
                    &mut composer,
                    format!("{prefix}_ffn_post_norm"),
                    vec![cursor],
                    NodeWorkloadMetrics::default(),
                    vec![hidden_slot],
                    vec![ScratchWriteSpec {
                        slot: hidden_slot,
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    }],
                    Vec::new(),
                    Vec::new(),
                )?;
                cursor = t;
                Some(t)
            }
            SublayerTail::GatedPostNorm { .. } => {
                let t = append_gated_post_norm_residual_stage(
                    &mut composer,
                    format!("{prefix}_ffn_gated_post_norm"),
                    vec![cursor],
                    NodeWorkloadMetrics::default(),
                    vec![hidden_slot],
                    vec![ScratchWriteSpec {
                        slot: hidden_slot,
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    }],
                    Vec::new(),
                    Vec::new(),
                )?;
                cursor = t;
                Some(t)
            }
        };

        let ffn_stream_join = if separate_ffn_join(plan, block_slot) {
            let join = append_stream_join_stage(
                &mut composer,
                &format!("{prefix}_ffn"),
                vec![cursor],
                NodeWorkloadMetrics::default(),
            )?;
            cursor = join;
            Some(join)
        } else {
            None
        };

        // 3b2. Optional per-layer input (PLE) stage.
        let per_layer = if block_slot.per_layer().is_some() {
            let mut gate_spec = KernelNodeSpec::new(
                format!("{prefix}_per_layer_gate"),
                composer.device_id(),
                vec![cursor],
                NodeWorkloadMetrics::default(),
            );
            gate_spec.scratch_reads.push(hidden_slot);
            if let Some(ple_rows) = per_layer_rows_slot {
                gate_spec.scratch_reads.push(ple_rows);
            }
            if let Some(ple_inter) = per_layer_inter_slot {
                gate_spec.scratch_writes.push(ScratchWriteSpec {
                    slot: ple_inter,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            }
            let gate_node = composer.add_kernel_node(gate_spec)?;

            let mut proj_spec = KernelNodeSpec::new(
                format!("{prefix}_per_layer_project"),
                composer.device_id(),
                vec![gate_node],
                NodeWorkloadMetrics::default(),
            );
            if let Some(ple_inter) = per_layer_inter_slot {
                proj_spec.scratch_reads.push(ple_inter);
            }
            let proj_node = composer.add_kernel_node(proj_spec)?;

            let post_norm_node = append_post_norm_residual_stage(
                &mut composer,
                format!("{prefix}_per_layer_post_norm"),
                vec![proj_node],
                NodeWorkloadMetrics::default(),
                vec![hidden_slot],
                vec![ScratchWriteSpec {
                    slot: hidden_slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                }],
                Vec::new(),
                Vec::new(),
            )?;
            cursor = post_norm_node;
            Some(PerLayerStageNodes {
                gate: gate_node,
                project: proj_node,
                post_norm: post_norm_node,
            })
        } else {
            None
        };

        // 3c. Optional trailing n-gram input stage (between decoder blocks).
        let ngram = if let Some(ng_binding) = block_slot.ngram() {
            let nodes = append_ngram_stage(
                &mut composer,
                &prefix,
                vec![cursor],
                ngram_indices_slot,
                ngram_gathered_slot,
                ngram_gated_slot,
                ng_binding.convolution.is_some(),
                NodeWorkloadMetrics::default(),
                NodeWorkloadMetrics::default(),
                NodeWorkloadMetrics::default(),
                NodeWorkloadMetrics::default(),
                NodeWorkloadMetrics::default(),
            )?;
            cursor = nodes.tail();
            Some(nodes)
        } else {
            None
        };

        let ffn_post = if block_attention.is_some() {
            cursor = block_attention::append(&mut composer, cursor, format!("{prefix}_ffn_post"))?;
            Some(cursor)
        } else {
            None
        };
        blocks.push(BlockStageNodes {
            ffn_post,
            block_index: block_idx,
            mixer_stream_mix,
            mixer,
            mixer_tail,
            mixer_stream_join,
            ffn_stream_mix,
            router_probe,
            ffn,
            ffn_tail,
            ffn_stream_join,
            per_layer,
            ngram,
        });
    }

    if let Some(layout) = block_attention.as_mut().filter(|_| has_readout) {
        cursor = block_attention::append(&mut composer, cursor, format!("{stage_prefix}_stack_exit"))?;
        layout.exit = Some(cursor);
    }
    let is_sinkhorn_model = matches!(
        &decoder.residual,
        ResidualForm::HyperConnections(hc)
            if matches!(hc.mixing, HyperConnectionMixing::Sinkhorn { .. })
    );
    let (exit_stream_mix, exit_stream_collapse) =
        if has_readout && matches!(decoder.exit.norm, ExitNorm::HyperConnectionHead(_)) {
            if is_sinkhorn_model {
                let collapse = append_stream_collapse_stage(
                    &mut composer,
                    &format!("{stage_prefix}_exit"),
                    vec![cursor],
                    NodeWorkloadMetrics::default(),
                )?;
                cursor = collapse;
                (None, Some(collapse))
            } else {
                let mix = append_stream_mix_stage(
                    &mut composer,
                    &format!("{stage_prefix}_exit"),
                    vec![cursor],
                    false,
                    None,
                    Some(hidden_slot),
                    NodeWorkloadMetrics::default(),
                    Some(NodeWorkloadMetrics::default()),
                )?;
                cursor = mix.tail();
                (Some(mix), None)
            }
        } else {
            (None, None)
        };

    // 4. Demand-driven Readout & Selection stage (omitted entirely for `Demand::NONE`).
    let (readout_sample, readout_shape_node) = if has_readout {
        let mut rs = append_readout_sample_stage(
            &mut composer,
            stage_prefix,
            vec![cursor],
            readout_features_slot,
            progressive_readout_slot,
            logits_slot,
            include_features_node,
            head_kind,
            false,
            include_features_node.then_some(NodeWorkloadMetrics::vector_fp32(
                (rows as u64).saturating_mul(hidden).saturating_mul(4) as f64,
                hidden_bytes.saturating_add(readout_features_bytes),
                0,
            )),
            NodeWorkloadMetrics::vector_fp32(
                (rows as u64)
                    .saturating_mul(hidden)
                    .saturating_mul(vocab)
                    .saturating_mul(2) as f64,
                logits_bytes,
                0,
            ),
            None,
        )?;

        let mut shape_node = None;
        if needs_sample {
            let mut sel_pred = rs
                .head
                .map(ReadoutHeadStageNodes::tail)
                .expect("selection requires a readout head node");
            let active_logits_slot = if selection_mode.uses_shape_rows() {
                let mut shape_spec = KernelNodeSpec::new(
                    format!("{stage_prefix}_shape_selection_rows"),
                    composer.device_id(),
                    vec![sel_pred],
                    NodeWorkloadMetrics::vector_fp32(
                        (rows as u64).saturating_mul(vocab).saturating_mul(4) as f64,
                        logits_bytes.saturating_mul(2),
                        0,
                    ),
                );
                if let Some(src) = logits_slot {
                    shape_spec.scratch_reads.push(src);
                }
                if let Some(dst) = selection_logits_slot {
                    shape_spec.scratch_writes.push(ScratchWriteSpec {
                        slot: dst,
                        coverage: WriteCoverageProof::FullDenseRange,
                        publish_obligation: None,
                    });
                }
                let id = composer.add_kernel_node(shape_spec)?;
                shape_node = Some(id);
                sel_pred = id;
                selection_logits_slot
            } else {
                logits_slot
            };

            let entry = if selection_mode == SelectionMode::RankMax { "rank_max" } else { "sample_rows" };
            let mut samp_spec = KernelNodeSpec::new(
                format!("{stage_prefix}_{entry}"),
                composer.device_id(),
                vec![sel_pred],
                NodeWorkloadMetrics::vector_fp32(
                    (rows as u64).saturating_mul(vocab) as f64,
                    logits_bytes.saturating_add(sampled_bytes),
                    0,
                ),
            );
            if let Some(slot) = active_logits_slot {
                samp_spec.scratch_reads.push(slot);
            }
            rs.sample = Some(composer.add_kernel_node(samp_spec)?);
        }

        (Some(rs), shape_node)
    } else {
        (None, None)
    };

    let (graph, scratch_specs) = composer.finalize_with_specs()?;
    let topology_key = graph.graph_compat_digest();

    let readout_node = readout_sample
        .and_then(|rs| rs.head.map(ReadoutHeadStageNodes::tail));
    let sample_node = readout_sample.and_then(|rs| rs.sample);

    let reductions = RankReduction::for_decoder(decoder, plan, &blocks, hidden_bytes);
    let layout = StepGraphLayout {
        block_attention,
        owned_experts,
        reductions,
        row_class,
        demand,
        selection_mode,
        topology_key,
        scratch,
        entry_node: entry.embedding,
        entry,
        entry_repeat,
        entry_per_layer_proj,
        entry_per_layer_inputs,
        blocks,
        exit_stream_mix,
        exit_stream_collapse,
        readout_sample,
        readout_shape_node,
        readout_node,
        sample_node,
    };

    Ok((graph, scratch_specs, layout))
}
