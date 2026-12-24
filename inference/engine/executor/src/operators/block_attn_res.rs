//! Block Attention Residuals (`ResidualForm::BlockAttention`) static schedule
//! derivation (`BlockSchedule`, `BlockAttnResPlan`).
//!
//! All residual sources (`blocks`, `partial`, `prelude`, `bank`) stay in F32
//! to prevent correlated rounding error accumulation across looped core passes.
//! Live execution is owned by `programs::native_target_graph::block_attn_res`.

use crate::error::PlanError;
use magnitude_family_contracts::{
    AttentionGate, AttentionSinks, BlockAttentionInput, BlockAttentionNorm, BlockAttentionQueries,
    BlockAttentionStream, BlockTransition, CrossPassInput, Decoder, EntryNorm, ExitNorm,
    ExpertSelection, FeedForwardUp, HeadNorm, HistoryRows, InputNorm, MessageControllerPart,
    Operator, OutputForm, ResidualForm, RowProducer, SharedExpertGate, SublayerIndex, ValueNorm,
    WeightKind, WeightRole, WeightScope,
};

/// Lightweight resolved metadata for one weight tensor used to decide whether
/// a `CrossPassInput::SplitQkv` controller batches into `Q=3` / `G=3` or falls
/// back to per-stream execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct ResolvedWeightMeta {
    pub element: seismic::Element,
    pub rank: u8,
    pub rows: u64,
    pub cols: u64,
    pub unscaled_unbounded: bool,
}

impl ResolvedWeightMeta {
    pub(crate) fn from_parts(
        element: seismic::Element,
        shape: &[u64],
        unscaled_unbounded: bool,
    ) -> Self {
        let [rows, cols] = match shape {
            [r, c] => [*r, *c],
            [r] => [*r, 1],
            _ => [0, 0],
        };
        Self {
            element,
            rank: u8::try_from(shape.len()).unwrap_or(u8::MAX),
            rows,
            cols,
            unscaled_unbounded,
        }
    }
}

/// Returns `true` when all `weights` are 2D, unscaled, unbounded matrices with
/// identical element type and non-zero shape whose storage admits raw row-major
/// concatenation and `G > 1` grouped `project_rows` across all native backends:
/// - non-planar (`!is_planar()` — no per-matrix companion grid),
/// - plain activation operands (`operand_recipe() == OperandRecipe::Rounded`,
///   required by `G > 1` on Metal, CUDA, and Vulkan),
/// - row count aligned to the storage's row-tile height (`rows % tile_rows() == 0`,
///   always true for dense/packet storage and required for `rows32`/`mma16`/`rows16`/`rows8`
///   so concatenating component tensors introduces no inter-tile padding).
pub(crate) fn dense_unscaled_group_compat(weights: &[ResolvedWeightMeta]) -> bool {
    let Some(first) = weights.first() else {
        return false;
    };
    first.rank == 2
        && first.rows > 0
        && first.cols > 0
        && !first.element.is_planar()
        && first.element.operand_recipe() == seismic::OperandRecipe::Rounded
        && first.rows.is_multiple_of(first.element.tile_rows())
        && weights.iter().all(|w| *w == *first && w.unscaled_unbounded)
}

/// Single shared predicate deciding whether `CrossPassInput::SplitQkv` runs the
/// batched `Q=3` / `G=3` controller path (used by preparation, graph emission,
/// and decode launch census).
pub(crate) fn split_qkv_controller_batchable(
    downs: &[ResolvedWeightMeta; 3],
    gains_and_forgets: &[ResolvedWeightMeta; 6],
    norms: &[(seismic::Element, f32)],
) -> bool {
    norms
        .first()
        .is_some_and(|first| norms.iter().all(|n| n == first))
        && dense_unscaled_group_compat(downs)
        && dense_unscaled_group_compat(gains_and_forgets)
}

/// One semantic kernel stage within a `BlockAttnRes` logical visit (or entry/exit).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BarStageOp {
    /// Kernel entry name (matching `magnitude_kernels` and `assessment::demand`).
    pub entry: &'static str,
    /// Logical weight roles read by this stage.
    pub weights: Vec<WeightRole>,
    /// Static/shape dimensions for `SizedCall::dimensions` (`K`, `N`, `H`, `SN`, etc.).
    pub dimensions: Vec<(&'static str, u64)>,
    /// Whether this stage only launches when streaming from an `ExpertBank`
    /// (skipped when `POLICY_WHOLE` is set).
    pub streamed_only: bool,
}

impl BarStageOp {
    fn new(
        entry: &'static str,
        weights: Vec<WeightRole>,
        dimensions: Vec<(&'static str, u64)>,
    ) -> Self {
        Self {
            entry,
            weights,
            dimensions,
            streamed_only: false,
        }
    }

    fn streamed_only(
        entry: &'static str,
        weights: Vec<WeightRole>,
        dimensions: Vec<(&'static str, u64)>,
    ) -> Self {
        Self {
            entry,
            weights,
            dimensions,
            streamed_only: true,
        }
    }
}

/// Ordered semantic kernel stages for one logical visit (`0..decoder.blocks.len()`)
/// of a `ResidualForm::BlockAttention` decoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct BarVisitStage {
    /// Logical visit index in `0..decoder.blocks.len()`.
    pub visit: usize,
    /// Static source-stack schedule for this visit.
    pub schedule: BlockSchedule,
    /// Attention sublayer (sublayer 0) ops in execution order.
    pub attention_ops: Vec<BarStageOp>,
    /// Feed-forward sublayer (sublayer 1) ops for resident / non-streamed execution.
    pub ffn_resident_ops: Vec<BarStageOp>,
    /// Feed-forward sublayer (sublayer 1) ops for streamed `ExpertBank` execution,
    /// present when sublayer 1 is `Operator::RoutedFfn`.
    pub ffn_streamed_ops: Option<Vec<BarStageOp>>,
}

/// Static per-block source-stack schedule derived from `decoder.blocks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockSchedule {
    /// Sources `[blocks..., partial]` entering this block (`>= 1`).
    pub sources_in: usize,
    /// Sources `[blocks..., partial]` after this block's attention (`sources_in + 1` on `BlockCommit`).
    pub sources_mid: usize,
    /// Cross-pass bank source count (0 when `cross_pass` is `None`).
    pub bank_sources: usize,
    /// Optional prelude/bank transition at the start of this block.
    pub transition: Option<BlockTransition>,
}

/// Complete static schedule for a `ResidualForm::BlockAttention` decoder.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct BlockAttnResPlan {
    pub block_size: u64,
    pub normalize_values: bool,
    pub norm_epsilon: f64,
    pub blocks: Vec<BlockSchedule>,
    pub max_sources: usize,
    pub max_bank: usize,
    pub final_sources: usize,
}

impl BlockAttnResPlan {
    /// Derive and validate the static source-stack schedule from `decoder`.
    pub(crate) fn of(decoder: &Decoder) -> Result<Self, PlanError> {
        let ResidualForm::BlockAttention {
            block_size,
            normalize_values,
            norm_epsilon,
        } = decoder.residual
        else {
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
                    let core_blocks = sources.checked_sub(prev_prelude).ok_or(
                        PlanError::Topology("ResetToPreludeAndBank has no core blocks for bank"),
                    )?;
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
            let attn = block
                .sublayers
                .first()
                .ok_or(PlanError::Topology("block-attention block has no sublayers"))?;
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
                bank_sources: if uses_cross_pass { bank_sources } else { 0 },
                transition: block.transition,
            });
            sources = sources_mid;
        }

        Ok(Self {
            block_size,
            normalize_values,
            norm_epsilon,
            blocks,
            max_sources,
            max_bank,
            final_sources: sources,
        })
    }

    /// Semantic stages executed once at decoder entry (`embedding_rows` + optional `EntryNorm`).
    pub(crate) fn entry_ops(&self, decoder: &Decoder) -> Vec<BarStageOp> {
        let hidden = decoder.hidden;
        let mut ops = vec![BarStageOp::new(
            "embedding_rows",
            vec![WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Embedding,
            }],
            vec![("D", hidden)],
        )];
        if matches!(decoder.entry.norm, Some(EntryNorm::Rms { .. })) {
            ops.push(BarStageOp::new(
                "post_norm_residual",
                vec![WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::EntryNorm,
                }],
                vec![("H", hidden)],
            ));
        }
        ops
    }

    /// Semantic stages executed once at decoder exit (`ExitNorm::BlockAttention` mix).
    pub(crate) fn exit_ops(&self, decoder: &Decoder) -> Vec<BarStageOp> {
        let hidden = decoder.hidden;
        if matches!(decoder.exit.norm, ExitNorm::BlockAttention { .. }) {
            vec![BarStageOp::new(
                "block_attn_res_mix",
                vec![WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::BlockAttentionQuery(BlockAttentionStream::Shared),
                }],
                vec![("S", self.final_sources as u64), ("Q", 1), ("H", hidden)],
            )]
        } else {
            Vec::new()
        }
    }

    /// Emit ordered semantic kernel stages for every logical visit in `0..decoder.blocks.len()`.
    ///
    /// Without resolved weight metadata (`visit_stages`), `CrossPassInput::SplitQkv`
    /// conservatively emits per-stream controller ops (zero launch undercount).
    /// Call `visit_stages_with` with `ModelLoadPlan` weight metadata to emit the
    /// batched `Q=3` / `G=3` controller sequence whenever `split_qkv_controller_batchable` holds.
    pub(crate) fn visit_stages(&self, decoder: &Decoder) -> Result<Vec<BarVisitStage>, PlanError> {
        self.visit_stages_with(decoder, &|_| None)
    }

    /// Like `visit_stages`, using resolved load weight metadata so batched
    /// `SplitQkv` controller calls are emitted iff runtime will batch them.
    pub(crate) fn visit_stages_with(
        &self,
        decoder: &Decoder,
        resolve_weight: &dyn Fn(WeightRole) -> Option<ResolvedWeightMeta>,
    ) -> Result<Vec<BarVisitStage>, PlanError> {
        if self.blocks.len() != decoder.blocks.len() {
            return Err(PlanError::Topology(
                "BlockAttnResPlan block count disagrees with decoder",
            ));
        }
        let hidden = decoder.hidden;
        let mut stages = Vec::with_capacity(decoder.blocks.len());

        for (visit, (block, &schedule)) in decoder.blocks.iter().zip(&self.blocks).enumerate() {
            let block_u32 = u32::try_from(visit)
                .map_err(|_| PlanError::Arithmetic("block visit index exceeds u32"))?;
            let attn_scope = WeightScope::TargetSublayer(SublayerIndex {
                block: block_u32,
                sublayer: 0,
            });
            let ffn_scope = WeightScope::TargetSublayer(SublayerIndex {
                block: block_u32,
                sublayer: 1,
            });

            let attn_sub = block
                .sublayers
                .first()
                .ok_or(PlanError::Topology("block-attention block has no sublayers"))?;
            let mut attention_ops = Vec::new();

            // 1. Attention residual mix, optional cross-pass controller, and input norm(s).
            match &attn_sub.input {
                InputNorm::BlockAttention(attn_in) => {
                    emit_block_attn_input_ops(
                        &mut attention_ops,
                        attn_in,
                        attn_scope,
                        schedule.sources_in as u64,
                        schedule.bank_sources as u64,
                        hidden,
                        true,
                        resolve_weight,
                    );
                }
                InputNorm::Rms(_) => {
                    attention_ops.push(BarStageOp::new(
                        "readout_features_rows",
                        vec![WeightRole {
                            scope: attn_scope,
                            kind: WeightKind::InputNorm,
                        }],
                        vec![("D", hidden)],
                    ));
                }
                InputNorm::RmsUnweighted(_) | InputNorm::HyperConnectionMix(_) | InputNorm::None => {
                }
            }

            // 2. Attention projections, short convs, head norms, relative bias, and core attention.
            if let Operator::Attention(attn) = &attn_sub.op {
                let q_width = attn.heads.saturating_mul(attn.width);
                let kv_width = attn.kv_heads.saturating_mul(attn.width);

                attention_ops.push(BarStageOp::new(
                    "project_rows",
                    vec![WeightRole {
                        scope: attn_scope,
                        kind: WeightKind::Query,
                    }],
                    vec![("K", hidden), ("N", q_width)],
                ));
                attention_ops.push(BarStageOp::new(
                    "project_rows",
                    vec![WeightRole {
                        scope: attn_scope,
                        kind: WeightKind::Key,
                    }],
                    vec![("K", hidden), ("N", kv_width)],
                ));
                attention_ops.push(BarStageOp::new(
                    "project_rows",
                    vec![WeightRole {
                        scope: attn_scope,
                        kind: WeightKind::Value,
                    }],
                    vec![("K", hidden), ("N", kv_width)],
                ));

                if matches!(attn.gate, AttentionGate::Separate { .. }) {
                    attention_ops.push(BarStageOp::new(
                        "project_rows",
                        vec![WeightRole {
                            scope: attn_scope,
                            kind: WeightKind::AttentionGate,
                        }],
                        vec![("K", hidden), ("N", q_width)],
                    ));
                }

                if let Some(rb) = &attn.relative_bias {
                    attention_ops.push(BarStageOp::new(
                        "project_rows",
                        vec![WeightRole {
                            scope: attn_scope,
                            kind: WeightKind::RelativeQuery,
                        }],
                        vec![("K", hidden), ("N", attn.heads.saturating_mul(rb.d_rel))],
                    ));
                    let mut rb_weights = vec![WeightRole {
                        scope: attn_scope,
                        kind: WeightKind::RelativeBiasProjection,
                    }];
                    if matches!(rb.rel_clip, HeadNorm::L2Clip { scale: Some(_), .. }) {
                        rb_weights.push(WeightRole {
                            scope: attn_scope,
                            kind: WeightKind::RelativeQueryNorm,
                        });
                    }
                    attention_ops.push(BarStageOp::new(
                        "rel_bias_project",
                        rb_weights,
                        vec![("K", rb.d_rel), ("N", rb.extent)],
                    ));
                }

                if matches!(attn.sinks, AttentionSinks::Dynamic(_)) {
                    attention_ops.push(BarStageOp::new(
                        "project_rows",
                        vec![WeightRole {
                            scope: attn_scope,
                            kind: WeightKind::AttentionSinks,
                        }],
                        vec![("K", hidden), ("N", attn.heads)],
                    ));
                }

                if let HistoryRows::Own(RowProducer::Projected(proj_rows)) = &attn.fresh().rows {
                    if let Some(k_conv) = &proj_rows.key_conv {
                        if let Some(dyn_cfg) = &k_conv.dynamic {
                            attention_ops.push(BarStageOp::new(
                                "project_rows",
                                vec![WeightRole {
                                    scope: attn_scope,
                                    kind: WeightKind::KeyShortConvDynamic,
                                }],
                                vec![
                                    ("K", hidden),
                                    ("N", dyn_cfg.heads.saturating_mul(k_conv.kernel_size)),
                                ],
                            ));
                        }
                        attention_ops.push(BarStageOp::new(
                            "causal_short_conv",
                            vec![WeightRole {
                                scope: attn_scope,
                                kind: WeightKind::KeyShortConv,
                            }],
                            vec![("C", kv_width), ("K", k_conv.kernel_size)],
                        ));
                    }
                    if let Some(v_conv) = &proj_rows.value_conv {
                        if let Some(dyn_cfg) = &v_conv.dynamic {
                            attention_ops.push(BarStageOp::new(
                                "project_rows",
                                vec![WeightRole {
                                    scope: attn_scope,
                                    kind: WeightKind::ValueShortConvDynamic,
                                }],
                                vec![
                                    ("K", hidden),
                                    ("N", dyn_cfg.heads.saturating_mul(v_conv.kernel_size)),
                                ],
                            ));
                        }
                        attention_ops.push(BarStageOp::new(
                            "causal_short_conv",
                            vec![WeightRole {
                                scope: attn_scope,
                                kind: WeightKind::ValueShortConv,
                            }],
                            vec![("C", kv_width), ("K", v_conv.kernel_size)],
                        ));
                    }
                    if let HeadNorm::L2Clip { scale, .. } = &attn.query_norm {
                        let weights = scale
                            .as_ref()
                            .map(|_| WeightRole {
                                scope: attn_scope,
                                kind: WeightKind::QueryNorm,
                            })
                            .into_iter()
                            .collect();
                        attention_ops.push(BarStageOp::new(
                            "head_l2_clip",
                            weights,
                            vec![("H", attn.heads), ("D", attn.width)],
                        ));
                    }
                    if let HeadNorm::L2Clip { scale, .. } = &proj_rows.key_norm {
                        let weights = scale
                            .as_ref()
                            .map(|_| WeightRole {
                                scope: attn_scope,
                                kind: WeightKind::KeyNorm,
                            })
                            .into_iter()
                            .collect();
                        attention_ops.push(BarStageOp::new(
                            "head_l2_clip",
                            weights,
                            vec![("H", attn.kv_heads), ("D", attn.width)],
                        ));
                    }
                    if matches!(proj_rows.value_norm, ValueNorm::RmsUnweighted(_)) {
                        attention_ops.push(BarStageOp::new(
                            "vision_norm",
                            Vec::new(),
                            vec![("G", attn.kv_heads), ("H", attn.width)],
                        ));
                    }
                }

                let attn_weights = if matches!(attn.sinks, AttentionSinks::Static(_)) {
                    vec![WeightRole {
                        scope: attn_scope,
                        kind: WeightKind::AttentionSinks,
                    }]
                } else {
                    Vec::new()
                };
                attention_ops.push(BarStageOp::new(
                    "attention_rel_bias",
                    attn_weights,
                    vec![
                        ("H", attn.heads),
                        ("KV", attn.kv_heads),
                        ("D", attn.width),
                    ],
                ));

                attention_ops.push(BarStageOp::new(
                    "project_rows",
                    vec![WeightRole {
                        scope: attn_scope,
                        kind: WeightKind::AttentionOutput,
                    }],
                    vec![("K", q_width), ("N", hidden)],
                ));
            }

            if let Some(post_conv) = &attn_sub.post_conv {
                attention_ops.push(BarStageOp::new(
                    "causal_short_conv",
                    vec![WeightRole {
                        scope: attn_scope,
                        kind: WeightKind::PostShortConv,
                    }],
                    vec![("C", hidden), ("K", post_conv.kernel_size)],
                ));
            }

            if matches!(attn_sub.output, OutputForm::Residual) {
                attention_ops.push(BarStageOp::new(
                    "stream_join",
                    Vec::new(),
                    vec![("H", hidden), ("SN", 1)],
                ));
            }

            // 3. FFN sublayer (sublayer 1): resident and (if routed) streamed paths.
            let mut ffn_resident_ops = Vec::new();
            let mut ffn_streamed_ops = None;

            if let Some(ffn_sub) = block.sublayers.get(1) {
                let mut ffn_prefix = Vec::new();
                match &ffn_sub.input {
                    InputNorm::BlockAttention(ffn_in) => {
                        emit_block_attn_input_ops(
                            &mut ffn_prefix,
                            ffn_in,
                            ffn_scope,
                            schedule.sources_mid as u64,
                            schedule.bank_sources as u64,
                            hidden,
                            false,
                            resolve_weight,
                        );
                    }
                    InputNorm::Rms(_) => {
                        ffn_prefix.push(BarStageOp::new(
                            "readout_features_rows",
                            vec![WeightRole {
                                scope: ffn_scope,
                                kind: WeightKind::InputNorm,
                            }],
                            vec![("D", hidden)],
                        ));
                    }
                    InputNorm::RmsUnweighted(_)
                    | InputNorm::HyperConnectionMix(_)
                    | InputNorm::None => {}
                }

                let mut ffn_suffix = Vec::new();
                if let Some(post_conv) = &ffn_sub.post_conv {
                    ffn_suffix.push(BarStageOp::new(
                        "causal_short_conv",
                        vec![WeightRole {
                            scope: ffn_scope,
                            kind: WeightKind::PostShortConv,
                        }],
                        vec![("C", hidden), ("K", post_conv.kernel_size)],
                    ));
                }
                ffn_suffix.push(BarStageOp::new(
                    "stream_join",
                    Vec::new(),
                    vec![("H", hidden), ("SN", 1)],
                ));

                match &ffn_sub.op {
                    Operator::RoutedFfn(routed) => {
                        let expert_hidden = routed.expert_hidden(hidden);
                        let mut router_ops = vec![BarStageOp::new(
                            "project_rows",
                            vec![WeightRole {
                                scope: ffn_scope,
                                kind: WeightKind::Router,
                            }],
                            vec![("K", hidden), ("N", routed.experts)],
                        )];
                        if matches!(routed.router.selection, ExpertSelection::TopK { bias: Some(_), .. })
                        {
                            router_ops.push(BarStageOp::new(
                                "routed_select",
                                vec![WeightRole {
                                    scope: ffn_scope,
                                    kind: WeightKind::RouterSelectionBias,
                                }],
                                vec![("E", routed.experts), ("K", routed.selected)],
                            ));
                        }
                        let mut shared_ops = Vec::new();
                        if let Some(shared) = &routed.shared {
                            if shared.up.gate().is_some() {
                                shared_ops.push(BarStageOp::new(
                                    "project_rows",
                                    vec![WeightRole {
                                        scope: ffn_scope,
                                        kind: WeightKind::SharedGate,
                                    }],
                                    vec![("K", hidden), ("N", shared.intermediate)],
                                ));
                            }
                            shared_ops.push(BarStageOp::new(
                                "project_rows",
                                vec![WeightRole {
                                    scope: ffn_scope,
                                    kind: WeightKind::SharedUp,
                                }],
                                vec![("K", hidden), ("N", shared.intermediate)],
                            ));
                            shared_ops.push(BarStageOp::new(
                                "project_rows",
                                vec![WeightRole {
                                    scope: ffn_scope,
                                    kind: WeightKind::SharedDown,
                                }],
                                vec![("K", shared.intermediate), ("N", hidden)],
                            ));
                            if matches!(shared.gate, SharedExpertGate::Sigmoid(_)) {
                                shared_ops.push(BarStageOp::new(
                                    "project_rows",
                                    vec![WeightRole {
                                        scope: ffn_scope,
                                        kind: WeightKind::SharedRouter,
                                    }],
                                    vec![("K", hidden), ("N", 1)],
                                ));
                            }
                        }

                        let (up_weights, is_gated) = match &routed.expert_up {
                            FeedForwardUp::Gated { .. } => (
                                vec![
                                    WeightRole {
                                        scope: ffn_scope,
                                        kind: WeightKind::ExpertGate,
                                    },
                                    WeightRole {
                                        scope: ffn_scope,
                                        kind: WeightKind::ExpertUp,
                                    },
                                ],
                                true,
                            ),
                            FeedForwardUp::Plain { .. } => (
                                vec![WeightRole {
                                    scope: ffn_scope,
                                    kind: WeightKind::ExpertUp,
                                }],
                                false,
                            ),
                        };
                        let mut down_weights = vec![WeightRole {
                            scope: ffn_scope,
                            kind: WeightKind::ExpertDown,
                        }];
                        if routed.expert_scale.is_some() {
                            down_weights.push(WeightRole {
                                scope: ffn_scope,
                                kind: WeightKind::ExpertScale,
                            });
                        }
                        let up_dims = vec![
                            ("K", expert_hidden),
                            ("N", routed.intermediate),
                            ("E", routed.experts),
                        ];
                        let down_dims = vec![
                            ("K", routed.intermediate),
                            ("N", expert_hidden),
                            ("E", routed.experts),
                        ];

                        // Resident path: single-pass `routed_gate_up` / `routed_up` + `routed_down`.
                        ffn_resident_ops.extend(ffn_prefix.iter().cloned());
                        ffn_resident_ops.extend(router_ops.iter().cloned());
                        ffn_resident_ops.push(BarStageOp::new(
                            if is_gated { "routed_gate_up" } else { "routed_up" },
                            up_weights.clone(),
                            up_dims.clone(),
                        ));
                        ffn_resident_ops.push(BarStageOp::new(
                            "routed_down",
                            down_weights.clone(),
                            down_dims.clone(),
                        ));
                        ffn_resident_ops.extend(shared_ops.iter().cloned());
                        ffn_resident_ops.extend(ffn_suffix.iter().cloned());

                        // Streamed path: early/late `routed_gate_up_part` around `routed_land`
                        // and early/late `routed_down_project`.
                        let mut streamed = Vec::new();
                        streamed.extend(ffn_prefix);
                        streamed.extend(router_ops);
                        if is_gated {
                            streamed.push(BarStageOp::new(
                                "routed_gate_up_part",
                                up_weights,
                                up_dims.clone(),
                            ));
                            streamed.push(BarStageOp::streamed_only(
                                "routed_land",
                                Vec::new(),
                                Vec::new(),
                            ));
                            streamed.push(BarStageOp::streamed_only(
                                "routed_gate_up_part",
                                Vec::new(),
                                up_dims,
                            ));
                        } else {
                            streamed.push(BarStageOp::new("routed_up", up_weights, up_dims));
                            streamed.push(BarStageOp::streamed_only(
                                "routed_land",
                                Vec::new(),
                                Vec::new(),
                            ));
                        }
                        streamed.push(BarStageOp::new(
                            "routed_down_project",
                            down_weights,
                            down_dims.clone(),
                        ));
                        streamed.push(BarStageOp::streamed_only(
                            "routed_down_project",
                            Vec::new(),
                            down_dims,
                        ));
                        streamed.extend(shared_ops);
                        streamed.extend(ffn_suffix);
                        ffn_streamed_ops = Some(streamed);
                    }
                    Operator::DenseFfn(dense) => {
                        ffn_resident_ops.extend(ffn_prefix);
                        if dense.up.gate().is_some() {
                            ffn_resident_ops.push(BarStageOp::new(
                                "project_rows",
                                vec![WeightRole {
                                    scope: ffn_scope,
                                    kind: WeightKind::DenseGate,
                                }],
                                vec![("K", hidden), ("N", dense.intermediate)],
                            ));
                        }
                        ffn_resident_ops.push(BarStageOp::new(
                            "project_rows",
                            vec![WeightRole {
                                scope: ffn_scope,
                                kind: WeightKind::DenseUp,
                            }],
                            vec![("K", hidden), ("N", dense.intermediate)],
                        ));
                        ffn_resident_ops.push(BarStageOp::new(
                            "project_rows",
                            vec![WeightRole {
                                scope: ffn_scope,
                                kind: WeightKind::DenseDown,
                            }],
                            vec![("K", dense.intermediate), ("N", hidden)],
                        ));
                        ffn_resident_ops.extend(ffn_suffix);
                    }
                    _ => {
                        ffn_resident_ops.extend(ffn_prefix);
                        ffn_resident_ops.extend(ffn_suffix);
                    }
                }
            }

            stages.push(BarVisitStage {
                visit,
                schedule,
                attention_ops,
                ffn_resident_ops,
                ffn_streamed_ops,
            });
        }

        Ok(stages)
    }
}

/// Emit `block_attn_res_mix`, optional cross-pass mix + message controller,
/// and input RMSNorm(s) for a `BlockAttentionInput`.
#[allow(clippy::too_many_arguments)]
fn emit_block_attn_input_ops(
    ops: &mut Vec<BarStageOp>,
    input: &BlockAttentionInput,
    scope: WeightScope,
    sources_count: u64,
    bank_sources: u64,
    hidden: u64,
    fuse_cross_pass_norm: bool,
    resolve_weight: &dyn Fn(WeightRole) -> Option<ResolvedWeightMeta>,
) {
    match &input.queries {
        BlockAttentionQueries::Partial => {}
        BlockAttentionQueries::Single(_) => {
            ops.push(BarStageOp::new(
                "block_attn_res_mix",
                vec![WeightRole {
                    scope,
                    kind: WeightKind::BlockAttentionQuery(BlockAttentionStream::Shared),
                }],
                vec![("S", sources_count), ("Q", 1), ("H", hidden)],
            ));
        }
        BlockAttentionQueries::SplitQkv { .. } => {
            ops.push(BarStageOp::new(
                "block_attn_res_mix",
                vec![
                    WeightRole {
                        scope,
                        kind: WeightKind::BlockAttentionQuery(BlockAttentionStream::Query),
                    },
                    WeightRole {
                        scope,
                        kind: WeightKind::BlockAttentionQuery(BlockAttentionStream::Key),
                    },
                    WeightRole {
                        scope,
                        kind: WeightKind::BlockAttentionQuery(BlockAttentionStream::Value),
                    },
                ],
                vec![("S", sources_count), ("Q", 3), ("H", hidden)],
            ));
        }
    }

    let emit_controller = |ops: &mut Vec<BarStageOp>,
                           stream: BlockAttentionStream,
                           rank: u64,
                           fused_norm: Option<WeightRole>| {
        ops.push(BarStageOp::new(
            "project_rows",
            vec![WeightRole {
                scope,
                kind: WeightKind::MessageController {
                    stream,
                    part: MessageControllerPart::Down,
                },
            }],
            vec![("K", hidden.saturating_mul(2)), ("N", rank)],
        ));
        ops.push(BarStageOp::new(
            "project_rows",
            vec![WeightRole {
                scope,
                kind: WeightKind::MessageController {
                    stream,
                    part: MessageControllerPart::Gain,
                },
            }],
            vec![("K", rank), ("N", hidden)],
        ));
        ops.push(BarStageOp::new(
            "project_rows",
            vec![WeightRole {
                scope,
                kind: WeightKind::MessageController {
                    stream,
                    part: MessageControllerPart::Forget,
                },
            }],
            vec![("K", rank), ("N", hidden)],
        ));
        if let Some(norm_role) = fused_norm {
            ops.push(BarStageOp::new(
                "message_gate_mix_norm",
                vec![norm_role],
                vec![("H", hidden)],
            ));
        } else {
            ops.push(BarStageOp::new(
                "message_gate_mix",
                Vec::new(),
                vec![("H", hidden)],
            ));
        }
    };

    let mut norm_emitted = false;
    match &input.cross_pass {
        CrossPassInput::None => {}
        CrossPassInput::Single(msg) => {
            ops.push(BarStageOp::new(
                "block_attn_res_mix",
                vec![WeightRole {
                    scope,
                    kind: WeightKind::CrossPassQuery(BlockAttentionStream::Shared),
                }],
                vec![("S", bank_sources), ("Q", 1), ("H", hidden)],
            ));
            ops.push(BarStageOp::new("rms_concat", Vec::new(), vec![("H", hidden)]));
            let fused_norm = if fuse_cross_pass_norm
                && matches!(input.norm, BlockAttentionNorm::Shared(_))
            {
                norm_emitted = true;
                Some(WeightRole {
                    scope,
                    kind: WeightKind::InputNorm,
                })
            } else {
                None
            };
            emit_controller(
                ops,
                BlockAttentionStream::Shared,
                msg.controller.rank,
                fused_norm,
            );
        }
        CrossPassInput::SplitQkv { query, key, value } => {
            const QKV_STREAMS: [BlockAttentionStream; 3] = [
                BlockAttentionStream::Query,
                BlockAttentionStream::Key,
                BlockAttentionStream::Value,
            ];
            let ctrl_role = |stream, part| WeightRole {
                scope,
                kind: WeightKind::MessageController { stream, part },
            };
            let norm_for = |stream| match &input.norm {
                BlockAttentionNorm::Shared(_) => WeightRole {
                    scope,
                    kind: WeightKind::InputNorm,
                },
                BlockAttentionNorm::SplitQkv { .. } => WeightRole {
                    scope,
                    kind: WeightKind::BlockAttentionInputNorm(stream),
                },
            };
            ops.push(BarStageOp::new(
                "block_attn_res_mix",
                QKV_STREAMS
                    .iter()
                    .map(|&stream| WeightRole {
                        scope,
                        kind: WeightKind::CrossPassQuery(stream),
                    })
                    .collect(),
                vec![("S", bank_sources), ("Q", 3), ("H", hidden)],
            ));
            let batched_split_qkv = (|| -> Option<u64> {
                let rank = query.controller.rank;
                if rank != key.controller.rank || rank != value.controller.rank {
                    return None;
                }
                let downs = [
                    resolve_weight(ctrl_role(QKV_STREAMS[0], MessageControllerPart::Down))?,
                    resolve_weight(ctrl_role(QKV_STREAMS[1], MessageControllerPart::Down))?,
                    resolve_weight(ctrl_role(QKV_STREAMS[2], MessageControllerPart::Down))?,
                ];
                let gains_and_forgets = [
                    resolve_weight(ctrl_role(QKV_STREAMS[0], MessageControllerPart::Gain))?,
                    resolve_weight(ctrl_role(QKV_STREAMS[0], MessageControllerPart::Forget))?,
                    resolve_weight(ctrl_role(QKV_STREAMS[1], MessageControllerPart::Gain))?,
                    resolve_weight(ctrl_role(QKV_STREAMS[1], MessageControllerPart::Forget))?,
                    resolve_weight(ctrl_role(QKV_STREAMS[2], MessageControllerPart::Gain))?,
                    resolve_weight(ctrl_role(QKV_STREAMS[2], MessageControllerPart::Forget))?,
                ];
                let norm_metas: Vec<(seismic::Element, f32)> = match &input.norm {
                    BlockAttentionNorm::Shared(n) => {
                        let w = resolve_weight(norm_for(BlockAttentionStream::Query))?;
                        vec![(w.element, n.epsilon as f32)]
                    }
                    BlockAttentionNorm::SplitQkv { query, key, value } => vec![
                        (
                            resolve_weight(norm_for(BlockAttentionStream::Query))?.element,
                            query.epsilon as f32,
                        ),
                        (
                            resolve_weight(norm_for(BlockAttentionStream::Key))?.element,
                            key.epsilon as f32,
                        ),
                        (
                            resolve_weight(norm_for(BlockAttentionStream::Value))?.element,
                            value.epsilon as f32,
                        ),
                    ],
                };
                split_qkv_controller_batchable(&downs, &gains_and_forgets, &norm_metas)
                    .then_some(rank)
            })();
            if let Some(rank) = batched_split_qkv {
                // Matches `enqueue_cross_pass_split_qkv` when resolved metadata proves
                // uniform unscaled group-compatible (dense or quantized) controller and
                // norm weights (both SWA `QD=1` and global `QD=3`): 1 `rms_concat(Q=3)`,
                // 1 `G=3` `W_down`, 1 `G=3` `[gain; forget]`, and 1 `Q=3`
                // `message_gate_mix[_norm]`.
                ops.push(BarStageOp::new(
                    "rms_concat",
                    Vec::new(),
                    vec![("Q", 3), ("H", hidden)],
                ));
                ops.push(BarStageOp::new(
                    "project_rows",
                    QKV_STREAMS
                        .iter()
                        .map(|&s| ctrl_role(s, MessageControllerPart::Down))
                        .collect(),
                    vec![("G", 3), ("K", hidden.saturating_mul(2)), ("N", rank)],
                ));
                ops.push(BarStageOp::new(
                    "project_rows",
                    QKV_STREAMS
                        .iter()
                        .flat_map(|&s| {
                            [
                                ctrl_role(s, MessageControllerPart::Gain),
                                ctrl_role(s, MessageControllerPart::Forget),
                            ]
                        })
                        .collect(),
                    vec![("G", 3), ("K", rank), ("N", hidden.saturating_mul(2))],
                ));
                if fuse_cross_pass_norm {
                    norm_emitted = true;
                    let norm_weights = match &input.norm {
                        BlockAttentionNorm::Shared(_) => vec![norm_for(BlockAttentionStream::Query)],
                        BlockAttentionNorm::SplitQkv { .. } => {
                            QKV_STREAMS.iter().map(|&s| norm_for(s)).collect()
                        }
                    };
                    ops.push(BarStageOp::new(
                        "message_gate_mix_norm",
                        norm_weights,
                        vec![("Q", 3), ("H", hidden)],
                    ));
                } else {
                    ops.push(BarStageOp::new(
                        "message_gate_mix",
                        Vec::new(),
                        vec![("Q", 3), ("H", hidden)],
                    ));
                }
            } else {
                if fuse_cross_pass_norm {
                    norm_emitted = true;
                }
                for (stream, msg) in [
                    (BlockAttentionStream::Query, query),
                    (BlockAttentionStream::Key, key),
                    (BlockAttentionStream::Value, value),
                ] {
                    ops.push(BarStageOp::new("rms_concat", Vec::new(), vec![("H", hidden)]));
                    emit_controller(
                        ops,
                        stream,
                        msg.controller.rank,
                        fuse_cross_pass_norm.then(|| norm_for(stream)),
                    );
                }
            }
        }
    }

    if !norm_emitted {
        match &input.norm {
            BlockAttentionNorm::Shared(_) => {
                ops.push(BarStageOp::new(
                    "readout_features_rows",
                    vec![WeightRole {
                        scope,
                        kind: WeightKind::InputNorm,
                    }],
                    vec![("D", hidden)],
                ));
            }
            BlockAttentionNorm::SplitQkv { .. } => {
                for stream in [
                    BlockAttentionStream::Query,
                    BlockAttentionStream::Key,
                    BlockAttentionStream::Value,
                ] {
                    ops.push(BarStageOp::new(
                        "readout_features_rows",
                        vec![WeightRole {
                            scope,
                            kind: WeightKind::BlockAttentionInputNorm(stream),
                        }],
                        vec![("D", hidden)],
                    ));
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use magnitude_family_contracts::{
        ActivationDType, ActivationFunction, Attention, Block, CausalShortConv, CrossPassMessage,
        DynamicConvTap, EmbeddingScale, EntryForm, ExitForm, GateFunction, GateGranularity,
        HistorySource, LogScale, MediaRowAttention, MessageController, OutputProjection,
        ProjectedRows, QueryKeys, QueryProjection, RelativeBias, RmsNorm, Rotary,
        RouteNormalization, RoutedFfn, Router, RouterInput, RowRounding, ScoreFunction, Sublayer,
        TokenDomain, UnweightedRms, ValueSource, WeightDescriptor,
    };

    pub(crate) fn make_test_inkling2_decoder(looped: bool) -> Decoder {
        let hidden = 64u64;
        let heads = 4u64;
        let kv_heads = 2u64;
        let head_dim = 16u64;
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

        let w = |name: &str, shape: &[u64]| WeightDescriptor::stored(name.to_string(), shape.to_vec());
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
                routed_input: None,
                router: Router {
                    weight: w(&format!("{p}.router"), &[experts, hidden]),
                    input: RouterInput::Operator,
                    score: ScoreFunction::Sigmoid,
                    selection: ExpertSelection::TopK {
                        bias: None,
                        bias_space: magnitude_family_contracts::RouterBiasSpace::Score,
                    },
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
                make_block(1, true, false, Some(BlockTransition::SnapshotPrelude), false),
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
            input_basis: None,
        }
    }

    #[test]
    fn visit_stages_emit_all_semantic_ops_for_non_looped_and_looped() {
        for looped in [false, true] {
            let decoder = make_test_inkling2_decoder(looped);
            let plan = BlockAttnResPlan::of(&decoder).unwrap();
            let stages = plan.visit_stages(&decoder).unwrap();
            assert_eq!(stages.len(), decoder.blocks.len());

            for (i, stage) in stages.iter().enumerate() {
                assert_eq!(stage.visit, i);
                assert!(
                    stage
                        .attention_ops
                        .iter()
                        .any(|op| op.entry == "attention_rel_bias"),
                    "visit {i} missing attention_rel_bias"
                );
                assert!(
                    stage
                        .attention_ops
                        .iter()
                        .any(|op| op.entry == "rel_bias_project"),
                    "visit {i} missing rel_bias_project"
                );
                assert!(
                    stage
                        .attention_ops
                        .iter()
                        .any(|op| op.entry == "causal_short_conv"),
                    "visit {i} missing causal_short_conv"
                );
                assert!(
                    stage
                        .ffn_resident_ops
                        .iter()
                        .any(|op| op.entry == "routed_gate_up")
                        && stage
                            .ffn_resident_ops
                            .iter()
                            .any(|op| op.entry == "routed_down"),
                    "visit {i} missing resident routed ops"
                );
                let streamed = stage
                    .ffn_streamed_ops
                    .as_ref()
                    .expect("routed block emits streamed ops");
                assert!(
                    streamed.iter().any(|op| op.entry == "routed_gate_up_part")
                        && streamed.iter().any(|op| op.entry == "routed_land")
                        && streamed.iter().any(|op| op.entry == "routed_down_project"),
                    "visit {i} missing streamed routed ops"
                );
                assert!(
                    stage
                        .ffn_resident_ops
                        .iter()
                        .any(|op| op.entry == "stream_join"
                            && op.dimensions.contains(&("SN", 1))
                            && op.dimensions.contains(&("H", decoder.hidden))),
                    "visit {i} missing FFN stream_join with SN/H dims"
                );
            }

            if looped {
                // Without resolved weight metadata, `visit_stages` conservatively emits
                // per-stream `SplitQkv` controller calls (3 `message_gate_mix_norm`, 0 `G=3`).
                let pass1 = &stages[2];
                assert!(
                    pass1.attention_ops.iter().any(|op| op.entry == "rms_concat"),
                    "looped pass 1 missing rms_concat"
                );
                assert_eq!(
                    pass1
                        .attention_ops
                        .iter()
                        .filter(|op| op.entry == "message_gate_mix_norm")
                        .count(),
                    3,
                    "unresolved looped pass 1 must conservatively emit 3 per-stream message_gate_mix_norm"
                );
                assert_eq!(
                    pass1
                        .attention_ops
                        .iter()
                        .filter(|op| op.entry == "project_rows" && op.dimensions.contains(&("G", 3)))
                        .count(),
                    0,
                    "unresolved looped pass 1 must not emit G=3 without proven metadata"
                );
                assert!(
                    pass1
                        .ffn_resident_ops
                        .iter()
                        .any(|op| op.entry == "message_gate_mix"),
                    "looped pass 1 FFN missing message_gate_mix"
                );
            }
        }
    }

    #[test]
    fn split_qkv_census_matches_homogeneous_batching_and_mixed_fallback() {
        let decoder = make_test_inkling2_decoder(true);
        let plan = BlockAttnResPlan::of(&decoder).unwrap();
        let h = decoder.hidden;
        let rank = 8u64;
        let bf16 = seismic::Element::bf16();
        let f16 = seismic::Element::f16();

        let homogeneous = |role: WeightRole| -> Option<ResolvedWeightMeta> {
            match role.kind {
                WeightKind::MessageController {
                    part: MessageControllerPart::Down,
                    ..
                } => Some(ResolvedWeightMeta::from_parts(bf16, &[rank, 2 * h], true)),
                WeightKind::MessageController {
                    part: MessageControllerPart::Gain | MessageControllerPart::Forget,
                    ..
                } => Some(ResolvedWeightMeta::from_parts(bf16, &[h, rank], true)),
                WeightKind::InputNorm | WeightKind::BlockAttentionInputNorm(_) => {
                    Some(ResolvedWeightMeta::from_parts(bf16, &[h], true))
                }
                _ => None,
            }
        };

        // 1. Homogeneous Inkling 2 load: batched Q=3 / G=3 controller census (11 fewer ops per SplitQkv visit).
        let batched_stages = plan.visit_stages_with(&decoder, &homogeneous).unwrap();
        let pass1_batched = &batched_stages[2];
        assert_eq!(
            pass1_batched
                .attention_ops
                .iter()
                .filter(|op| op.entry == "rms_concat")
                .count(),
            1,
            "homogeneous Inkling 2 must emit 1 batched Q=3 rms_concat"
        );
        assert_eq!(
            pass1_batched
                .attention_ops
                .iter()
                .filter(|op| op.entry == "message_gate_mix_norm")
                .count(),
            1,
            "homogeneous Inkling 2 must emit single batched Q=3 message_gate_mix_norm"
        );
        assert_eq!(
            pass1_batched
                .attention_ops
                .iter()
                .filter(|op| op.entry == "project_rows" && op.dimensions.contains(&("G", 3)))
                .count(),
            2,
            "homogeneous Inkling 2 must emit 2 batched G=3 controller projections"
        );

        // 2. Mixed-dtype K gain (`F16` while Q/V are `BF16`): must fall back to per-stream (zero undercount).
        let mixed_dtype = |role: WeightRole| -> Option<ResolvedWeightMeta> {
            if matches!(
                role.kind,
                WeightKind::MessageController {
                    stream: BlockAttentionStream::Key,
                    part: MessageControllerPart::Gain,
                }
            ) {
                return Some(ResolvedWeightMeta::from_parts(f16, &[h, rank], true));
            }
            homogeneous(role)
        };
        let mixed_stages = plan.visit_stages_with(&decoder, &mixed_dtype).unwrap();
        let pass1_mixed = &mixed_stages[2];
        assert_eq!(
            pass1_mixed
                .attention_ops
                .iter()
                .filter(|op| op.entry == "rms_concat")
                .count(),
            3,
            "mixed BF16/F16 controller gains must emit 3 per-stream rms_concat"
        );
        assert_eq!(
            pass1_mixed
                .attention_ops
                .iter()
                .filter(|op| op.entry == "message_gate_mix_norm")
                .count(),
            3,
            "mixed BF16/F16 controller gains must emit 3 per-stream message_gate_mix_norm"
        );
        assert_eq!(
            pass1_mixed
                .attention_ops
                .iter()
                .filter(|op| op.entry == "project_rows" && op.dimensions.contains(&("G", 3)))
                .count(),
            0,
            "mixed BF16/F16 controller gains must not emit batched G=3 project_rows"
        );
        assert_eq!(
            pass1_mixed.attention_ops.len() - pass1_batched.attention_ops.len(),
            11,
            "batched SplitQkv census eliminates 11 ops (2 rms_concat, 7 controller projections, 2 mixes) vs unbatched"
        );

        // 3. Scaled/bounded K gain: must fall back to per-stream (zero undercount).
        let scaled_k = |role: WeightRole| -> Option<ResolvedWeightMeta> {
            if matches!(
                role.kind,
                WeightKind::MessageController {
                    stream: BlockAttentionStream::Key,
                    part: MessageControllerPart::Gain,
                }
            ) {
                return Some(ResolvedWeightMeta::from_parts(bf16, &[h, rank], false));
            }
            homogeneous(role)
        };
        let scaled_stages = plan.visit_stages_with(&decoder, &scaled_k).unwrap();
        let pass1_scaled = &scaled_stages[2];
        assert_eq!(
            pass1_scaled
                .attention_ops
                .iter()
                .filter(|op| op.entry == "message_gate_mix_norm")
                .count(),
            3,
            "scaled K controller gain must emit 3 per-stream message_gate_mix_norm"
        );
        assert_eq!(
            pass1_scaled
                .attention_ops
                .iter()
                .filter(|op| op.entry == "project_rows" && op.dimensions.contains(&("G", 3)))
                .count(),
            0,
            "scaled K controller gain must not emit batched G=3 project_rows"
        );

        // 4. Mixed norm element on SplitQkv: must fall back to per-stream.
        let mixed_norm = |role: WeightRole| -> Option<ResolvedWeightMeta> {
            if matches!(
                role.kind,
                WeightKind::BlockAttentionInputNorm(BlockAttentionStream::Key)
            ) {
                return Some(ResolvedWeightMeta::from_parts(seismic::Element::f32(), &[h], true));
            }
            homogeneous(role)
        };
        let mixed_norm_stages = plan.visit_stages_with(&decoder, &mixed_norm).unwrap();
        assert_eq!(
            mixed_norm_stages[2]
                .attention_ops
                .iter()
                .filter(|op| op.entry == "message_gate_mix_norm")
                .count(),
            3,
            "mixed SplitQkv norm dtypes must emit 3 per-stream message_gate_mix_norm"
        );

        // 5. Quantized homogeneous SplitQkv controllers (e.g. Inkling-2-Mini UD-Q4_K_XL
        //    with Q6_K/Q8_0 in Metal rows32 or CUDA mma16 layouts): tile-aligned rows
        //    must batch into G=3 / Q=3, eliminating 11 ops per SplitQkv visit!
        let q6k_rows32 = seismic::Element::stored("q6k", seismic::Layout::Rows32)
            .expect("q6k@rows32 registered");
        let q8_rows32 = seismic::Element::stored("q8g32s", seismic::Layout::Rows32)
            .expect("q8g32s@rows32 registered");
        let q8_mma16 = seismic::Element::stored("q8g32s", seismic::Layout::Mma16)
            .expect("q8g32s@mma16 registered");
        let h_q = 256u64;
        let rank_q = 64u64;
        let quant_downs = [
            ResolvedWeightMeta::from_parts(q6k_rows32, &[rank_q, 2 * h_q], true),
            ResolvedWeightMeta::from_parts(q6k_rows32, &[rank_q, 2 * h_q], true),
            ResolvedWeightMeta::from_parts(q6k_rows32, &[rank_q, 2 * h_q], true),
        ];
        let quant_gf = [ResolvedWeightMeta::from_parts(q8_rows32, &[h_q, rank_q], true); 6];
        let quant_norms = [(bf16, 1e-6f32); 3];
        assert!(
            split_qkv_controller_batchable(&quant_downs, &quant_gf, &quant_norms),
            "tile-aligned quantized Q6_K@rows32 down + Q8_0@rows32 gain/forget must batch into G=3"
        );

        // 5b. Unaligned tiled quantized rows (rank = 8 is not a multiple of rows32's 32
        //     or mma16's 16) must fall back safely to per-stream execution.
        let unaligned_downs = [
            ResolvedWeightMeta::from_parts(q8_rows32, &[8, 2 * h_q], true),
            ResolvedWeightMeta::from_parts(q8_rows32, &[8, 2 * h_q], true),
            ResolvedWeightMeta::from_parts(q8_rows32, &[8, 2 * h_q], true),
        ];
        assert!(
            !split_qkv_controller_batchable(&unaligned_downs, &quant_gf, &quant_norms),
            "unaligned rows32 (rows=8 % 32 != 0) must not concatenate raw tiles"
        );
        let unaligned_mma16 = [
            ResolvedWeightMeta::from_parts(q8_mma16, &[8, 2 * h_q], true),
            ResolvedWeightMeta::from_parts(q8_mma16, &[8, 2 * h_q], true),
            ResolvedWeightMeta::from_parts(q8_mma16, &[8, 2 * h_q], true),
        ];
        assert!(
            !split_qkv_controller_batchable(&unaligned_mma16, &quant_gf, &quant_norms),
            "unaligned mma16 (rows=8 % 16 != 0) must not concatenate raw tiles"
        );

        // 5c. Non-Rounded operand recipe (e.g. NVFP4) is rejected by G > 1 kernels and
        //     must fall back to per-stream execution.
        if let Some(nvfp4) = seismic::Element::stored("nvfp4", seismic::Layout::Mma16)
            .and_then(|e| e.converted(seismic::Layout::Mma16, seismic::OperandRecipe::Nvfp4Rows))
        {
            let nvfp4_downs = [ResolvedWeightMeta::from_parts(nvfp4, &[rank_q, 2 * h_q], true); 3];
            assert!(
                !split_qkv_controller_batchable(&nvfp4_downs, &quant_gf, &quant_norms),
                "non-Rounded operand recipe must not batch into G=3"
            );
        }

        // 5d. Heterogeneous quantized element across Q/K/V streams must fall back.
        let mut mixed_quant_downs = quant_downs;
        mixed_quant_downs[1].element = q8_rows32;
        assert!(
            !split_qkv_controller_batchable(&mixed_quant_downs, &quant_gf, &quant_norms),
            "mixed Q6_K/Q8_0 across Q/K/V down weights must fall back to per-stream"
        );

        // 5e. End-to-end visit_stages_with census on quantized packet Q8_0 (tile_rows=1):
        let q8_packet = seismic::Element::stored("q8g32s", seismic::Layout::Packet)
            .expect("q8g32s@packet registered");
        let quantized_homogeneous = |role: WeightRole| -> Option<ResolvedWeightMeta> {
            match role.kind {
                WeightKind::MessageController {
                    part: MessageControllerPart::Down,
                    ..
                } => Some(ResolvedWeightMeta::from_parts(q8_packet, &[rank, 2 * h], true)),
                WeightKind::MessageController {
                    part: MessageControllerPart::Gain | MessageControllerPart::Forget,
                    ..
                } => Some(ResolvedWeightMeta::from_parts(q8_packet, &[h, rank], true)),
                WeightKind::InputNorm | WeightKind::BlockAttentionInputNorm(_) => {
                    Some(ResolvedWeightMeta::from_parts(bf16, &[h], true))
                }
                _ => None,
            }
        };
        let quant_stages = plan
            .visit_stages_with(&decoder, &quantized_homogeneous)
            .unwrap();
        assert_eq!(
            quant_stages[2]
                .attention_ops
                .iter()
                .filter(|op| op.entry == "project_rows" && op.dimensions.contains(&("G", 3)))
                .count(),
            2,
            "quantized Q8_0 SplitQkv controllers must emit 2 batched G=3 project_rows"
        );
        assert_eq!(
            quant_stages[2]
                .attention_ops
                .iter()
                .filter(|op| op.entry == "message_gate_mix_norm")
                .count(),
            1,
            "quantized Q8_0 SplitQkv controllers must emit 1 batched Q=3 message_gate_mix_norm"
        );
    }
}
