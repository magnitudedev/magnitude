//! Block Attention Residuals (`ResidualForm::BlockAttention`) static schedule
//! derivation (`BlockSchedule`, `BlockAttnResPlan`).
//!
//! All residual sources (`blocks`, `partial`, `prelude`, `bank`) stay in F32
//! to prevent correlated rounding error accumulation across looped core passes.
//! Visit nodes live on the decoder graph, so the same handles drive both
//! executable bindings and demand accounting.

use crate::error::PlanError;
use magnitude_family_contracts::{
    BlockAttentionInput, BlockTransition, CrossPassInput, Decoder, InputNorm, OutputForm,
    ResidualForm,
};

/// Static per-block source-stack schedule derived from `decoder.blocks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockSchedule {
    /// Sources `[blocks..., partial]` entering this block (`>= 1`).
    pub sources_in: usize,
    /// Sources `[blocks..., partial]` after this block's attention (`sources_in + 1` on `BlockCommit`).
    pub sources_mid: usize,
    /// Cross-pass bank source count (0 until the first reset).
    pub bank_sources: usize,
    /// Optional prelude/bank transition at the start of this block.
    pub transition: Option<BlockTransition>,
}

/// Complete static schedule for a `ResidualForm::BlockAttention` decoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BlockAttnResPlan {
    pub blocks: Vec<BlockSchedule>,
    pub max_sources: usize,
    pub max_bank: usize,
    pub final_sources: usize,
}

impl BlockAttnResPlan {
    /// Derive and validate the static source-stack schedule from `decoder`.
    pub(crate) fn of(decoder: &Decoder) -> Result<Self, PlanError> {
        let ResidualForm::BlockAttention { .. } = decoder.residual else {
            return Err(PlanError::Topology(
                "BlockAttnResPlan requires ResidualForm::BlockAttention",
            ));
        };
        let mut sources = 1usize;
        let mut prelude_sources: Option<usize> = None;
        let mut bank_sources = 0usize;
        let mut max_sources = 1usize;
        let mut max_bank = 0usize;
        let mut blocks = Vec::with_capacity(decoder.blocks.len());

        for block in &decoder.blocks {
            match block.transition {
                None => {}
                Some(BlockTransition::SnapshotPrelude) => {
                    prelude_sources = Some(sources);
                }
                Some(BlockTransition::ResetToPreludeAndBank) => {
                    let prev_prelude = prelude_sources.ok_or(PlanError::Topology(
                        "ResetToPreludeAndBank without a prior SnapshotPrelude",
                    ))?;
                    let core_blocks =
                        sources
                            .checked_sub(prev_prelude)
                            .ok_or(PlanError::Topology(
                                "ResetToPreludeAndBank has no core blocks for bank",
                            ))?;
                    if core_blocks == 0 {
                        return Err(PlanError::Topology(
                            "ResetToPreludeAndBank produced an empty cross-pass bank",
                        ));
                    }
                    bank_sources = core_blocks;
                    max_bank = max_bank.max(bank_sources);
                    sources = prev_prelude;
                }
            }

            let sources_in = sources;
            let attn = block.sublayers.first().ok_or(PlanError::Topology(
                "block-attention block has no sublayers",
            ))?;
            let sources_mid = match attn.output {
                OutputForm::BlockCommit => sources_in + 1,
                OutputForm::Residual => sources_in,
                _ => {
                    return Err(PlanError::Unsupported(
                        "block-attention attention output other than Residual or BlockCommit",
                    ));
                }
            };
            max_sources = max_sources.max(sources_mid);

            let uses_cross_pass = block.sublayers.iter().any(|s| {
                matches!(
                    &s.input,
                    InputNorm::BlockAttention(BlockAttentionInput {
                        cross_pass: CrossPassInput::Single(_) | CrossPassInput::SplitQkv { .. },
                        ..
                    })
                )
            });
            if uses_cross_pass && bank_sources == 0 {
                return Err(PlanError::Topology(
                    "CrossPassInput used before ResetToPreludeAndBank built a bank",
                ));
            }

            blocks.push(BlockSchedule {
                sources_in,
                sources_mid,
                bank_sources,
                transition: block.transition,
            });
            sources = sources_mid;
        }

        Ok(Self {
            blocks,
            max_sources,
            max_bank,
            final_sources: sources,
        })
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use magnitude_family_contracts::{
        ActivationDType, ActivationFunction, Attention, AttentionGate, AttentionSinks, Block,
        BlockAttentionNorm, BlockAttentionQueries, CausalShortConv, CrossPassMessage,
        DynamicConvTap, EmbeddingScale, EntryForm, EntryNorm, ExitForm, ExitNorm, ExpertSelection,
        FeedForwardUp, GateFunction, GateGranularity, HeadNorm, HistoryRows, HistorySource,
        LogScale, MediaRowAttention, MessageController, Operator, OutputProjection, ProjectedRows,
        QueryKeys, QueryProjection, RelativeBias, RmsNorm, Rotary, RouteNormalization, RoutedFfn,
        Router, RouterInput, RowProducer, RowRounding, ScoreFunction, Sublayer, TokenDomain,
        UnweightedRms, ValueNorm, ValueSource, WeightDescriptor,
    };

    pub(crate) fn make_test_inkling2_decoder(looped: bool) -> Decoder {
        inkling2_decoder_with_head_width(looped, 16)
    }

    pub(crate) fn inkling2_decoder_with_head_width(looped: bool, head_dim: u64) -> Decoder {
        let hidden = 64u64;
        let heads = 4u64;
        let kv_heads = 2u64;
        let d_rel = 4u64;
        let swa_window = 128u64;
        let rel_extent = 64u64;
        let conv_k = 4u64;
        let experts = 8u64;
        let selected = 2u64;
        let inter = 64u64;
        let vocab = 64u64;
        let gate_rank = 8u64;
        let eps = 1e-6;

        let w =
            |name: &str, shape: &[u64]| WeightDescriptor::stored(name.to_string(), shape.to_vec());
        let rms = |name: &str| RmsNorm {
            weight: w(name, &[hidden]),
            epsilon: eps,
        };

        let make_block = |phys: usize,
                          is_global: bool,
                          is_first: bool,
                          transition: Option<BlockTransition>,
                          has_cross_pass: bool| {
            let p = format!("blk.{phys}");
            let attn_queries = if is_first {
                BlockAttentionQueries::Partial
            } else if !is_global {
                BlockAttentionQueries::Single(w(&format!("{p}.attn_res_q"), &[hidden]))
            } else {
                BlockAttentionQueries::SplitQkv {
                    query: w(&format!("{p}.attn_res_qq"), &[hidden]),
                    key: w(&format!("{p}.attn_res_qk"), &[hidden]),
                    value: w(&format!("{p}.attn_res_qv"), &[hidden]),
                }
            };
            let attn_norm = if !is_global {
                BlockAttentionNorm::Shared(rms(&format!("{p}.attn_norm")))
            } else {
                BlockAttentionNorm::SplitQkv {
                    query: rms(&format!("{p}.attn_q_norm")),
                    key: rms(&format!("{p}.attn_k_norm")),
                    value: rms(&format!("{p}.attn_v_norm")),
                }
            };
            let make_ctrl = |tag: &str| MessageController {
                rank: gate_rank,
                down: w(&format!("{p}.ctrl_{tag}_down"), &[gate_rank, 2 * hidden]),
                gain: w(&format!("{p}.ctrl_{tag}_gain"), &[hidden, gate_rank]),
                forget: w(&format!("{p}.ctrl_{tag}_forget"), &[hidden, gate_rank]),
            };
            let attn_cross_pass = if has_cross_pass {
                CrossPassInput::SplitQkv {
                    query: Box::new(CrossPassMessage {
                        query: w(&format!("{p}.cp_q"), &[hidden]),
                        controller: make_ctrl("q"),
                    }),
                    key: Box::new(CrossPassMessage {
                        query: w(&format!("{p}.cp_k"), &[hidden]),
                        controller: make_ctrl("k"),
                    }),
                    value: Box::new(CrossPassMessage {
                        query: w(&format!("{p}.cp_v"), &[hidden]),
                        controller: make_ctrl("v"),
                    }),
                }
            } else {
                CrossPassInput::None
            };
            let ffn_cross_pass = if has_cross_pass {
                CrossPassInput::Single(Box::new(CrossPassMessage {
                    query: w(&format!("{p}.cp_ffn"), &[hidden]),
                    controller: make_ctrl("ffn"),
                }))
            } else {
                CrossPassInput::None
            };
            let attention = Box::new(Attention {
                heads,
                kv_heads,
                width: head_dim,
                query: QueryProjection::Full(w(&format!("{p}.wq"), &[heads * head_dim, hidden])),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::Separate {
                    weight: w(&format!("{p}.wg"), &[heads * head_dim, hidden]),
                    function: GateFunction::Sigmoid,
                    granularity: GateGranularity::Element,
                },
                query_norm: HeadNorm::L2Clip {
                    threshold: 22.6,
                    epsilon: eps,
                    scale: Some(w(&format!("{p}.q_clip"), &[heads, head_dim])),
                },
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: w(&format!("{p}.wk"), &[kv_heads * head_dim, hidden]),
                        value: ValueSource::Projected(w(
                            &format!("{p}.wv"),
                            &[kv_heads * head_dim, hidden],
                        )),
                        key_conv: Some(CausalShortConv {
                            kernel_size: conv_k,
                            weight: w(&format!("{p}.k_conv"), &[kv_heads * head_dim, conv_k]),
                            dynamic: is_global.then(|| DynamicConvTap {
                                proj: w(&format!("{p}.k_conv_dyn"), &[kv_heads * conv_k, hidden]),
                                heads: kv_heads,
                            }),
                            residual_scale: 0.5,
                        }),
                        value_conv: Some(CausalShortConv {
                            kernel_size: conv_k,
                            weight: w(&format!("{p}.v_conv"), &[kv_heads * head_dim, conv_k]),
                            dynamic: is_global.then(|| DynamicConvTap {
                                proj: w(&format!("{p}.v_conv_dyn"), &[kv_heads * conv_k, hidden]),
                                heads: kv_heads,
                            }),
                            residual_scale: 0.5,
                        }),
                        key_norm: HeadNorm::L2Clip {
                            threshold: 22.6,
                            epsilon: eps,
                            scale: None,
                        },
                        value_norm: ValueNorm::RmsUnweighted(UnweightedRms { epsilon: eps }),
                        domain: if is_global {
                            TokenDomain::Token
                        } else {
                            TokenDomain::Window { tokens: swa_window }
                        },
                        rounding: RowRounding::None,
                    }),
                ))],
                rotary: Rotary::None,
                relative_bias: Some(RelativeBias {
                    d_rel,
                    extent: if is_global { rel_extent } else { swa_window },
                    query_proj: w(&format!("{p}.rel_q"), &[heads * d_rel, hidden]),
                    rel_clip: HeadNorm::L2Clip {
                        threshold: 8.0,
                        epsilon: eps,
                        scale: Some(w(&format!("{p}.rel_clip"), &[heads, d_rel])),
                    },
                    bias_proj: w(
                        &format!("{p}.rel_bias"),
                        &[if is_global { rel_extent } else { swa_window }, d_rel],
                    ),
                }),
                log_scale: is_global.then_some(LogScale {
                    floor: 1,
                    alpha: 0.1,
                }),
                scale: 1.0 / (head_dim as f64).sqrt(),
                media_rows: MediaRowAttention::Causal,
                sinks: AttentionSinks::Dynamic(w(&format!("{p}.sinks"), &[heads, hidden])),
                output: OutputProjection::Full(w(&format!("{p}.wo"), &[hidden, heads * head_dim])),
            });
            let routed = Box::new(RoutedFfn {
                experts,
                selected,
                intermediate: inter,
                router: Router {
                    weight: w(&format!("{p}.router"), &[experts, hidden]),
                    input: RouterInput::Operator,
                    score: ScoreFunction::Sigmoid,
                    selection: ExpertSelection::TopK { bias: None },
                    media_bias: None,
                    normalization: RouteNormalization::SumPlusEpsilon(1e-6),
                    scale: 1.0,
                },
                expert_up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: w(&format!("{p}.exp_gate"), &[experts, inter, hidden]),
                    up: w(&format!("{p}.exp_up"), &[experts, inter, hidden]),
                },
                expert_down: w(&format!("{p}.exp_down"), &[experts, hidden, inter]),
                expert_scale: None,
                expert_output_norm: None,
                input_basis: None,
                latent: None,
                shared: None,
            });
            Block {
                transition,
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::BlockAttention(BlockAttentionInput {
                            queries: attn_queries,
                            cross_pass: attn_cross_pass,
                            norm: attn_norm,
                        }),
                        op: Operator::Attention(attention),
                        post_conv: Some(CausalShortConv {
                            kernel_size: conv_k,
                            weight: w(&format!("{p}.attn_post_conv"), &[hidden, conv_k]),
                            dynamic: None,
                            residual_scale: 0.5,
                        }),
                        output: OutputForm::BlockCommit,
                    },
                    Sublayer {
                        input: InputNorm::BlockAttention(BlockAttentionInput {
                            queries: BlockAttentionQueries::Single(w(
                                &format!("{p}.ffn_res_q"),
                                &[hidden],
                            )),
                            cross_pass: ffn_cross_pass,
                            norm: BlockAttentionNorm::Shared(rms(&format!("{p}.ffn_norm"))),
                        }),
                        op: Operator::RoutedFfn(routed),
                        post_conv: Some(CausalShortConv {
                            kernel_size: conv_k,
                            weight: w(&format!("{p}.ffn_post_conv"), &[hidden, conv_k]),
                            dynamic: None,
                            residual_scale: 0.5,
                        }),
                        output: OutputForm::Residual,
                    },
                ],
            }
        };

        let blocks = if looped {
            vec![
                make_block(0, false, true, None, false),
                make_block(
                    1,
                    true,
                    false,
                    Some(BlockTransition::SnapshotPrelude),
                    false,
                ),
                make_block(
                    1,
                    true,
                    false,
                    Some(BlockTransition::ResetToPreludeAndBank),
                    true,
                ),
                make_block(2, false, false, None, false),
            ]
        } else {
            vec![
                make_block(0, false, true, None, false),
                make_block(1, true, false, None, false),
            ]
        };

        Decoder {
            hidden,
            vocabulary: vocab,
            context_limit: 4096,
            activation_dtype: ActivationDType::BF16,
            residual: ResidualForm::BlockAttention {
                block_size: 1,
                normalize_values: true,
                norm_epsilon: eps,
            },
            entry: EntryForm {
                embedding: w("emb", &[vocab, hidden]),
                scale: EmbeddingScale::Unit,
                norm: Some(EntryNorm::Rms {
                    norm: rms("entry_norm"),
                    text_only: true,
                }),
                per_layer: None,
            },
            blocks,
            exit: ExitForm {
                norm: ExitNorm::BlockAttention {
                    query: w("exit_q", &[hidden]),
                    norm: rms("exit_norm"),
                },
                output: w("lm_head", &[vocab, hidden]),
                unpadded_vocabulary: None,
                softcap: None,
            },
        }
    }
}
