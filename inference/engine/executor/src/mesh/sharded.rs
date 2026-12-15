//! A mesh owns rank placement, shared state transactions and collective dispatch.
//! Each rank binds the same typed decoder against its sliced model and local state.
//! A sequence advances only after every rank and every published effect succeeds.

use super::launch::{OwnedOverlays, RankLaunch, RankStateCache};
use crate::experts::ExpertBank;
use crate::mesh::{DeviceGroup, GlobalLogitReduction, LocalLogitSummary, MeshShardPlan};
use crate::native::AttestedPrograms;
use crate::operators::attention;
use crate::programs::decoder::{
    CompiledRowPlan, DecoderProgram, PublishReceipt, RankExchanges, RankFault, TargetReloadError,
};
use crate::programs::RowClass;
use seismic::step::{CollectivePrecisionPolicy, GenerationRegistry, StepGraphError};
mod worker;
use crate::{
    ModelLoadPlan, PlannedMethod, ResidentOutput, ResidentTarget, ResourceCapacity, ResourceLimits,
    ResourcePlanner, StateResourcePlan,
};
use magnitude_batching::Demand;
use magnitude_family_contracts::{ModelDefinition, Operator, OutputForm, ResidualForm};
use magnitude_state::{
    KvCodec, MeshAdvanceResolution, MeshSequenceState, MeshStateStore, StatePools, StateStore,
};
use seismic::{Charges, Contract, Device, Element, Pool, PoolCharges, Tensor};
use seismic::DeviceId;
pub use seismic::group::{resolve_group_link_curve, resolve_group_link_curve_bound};
use seismic::group::{
    CollectiveWirePrecision, GroupLinkCurveBound, GroupLinkResolveError, LinkCurve,
    PairwiseLinks, ResolvedGroupLinkCurve,
};
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;
use worker::{RankWork, RankWorker};

/// Returns `Some(label)` when `output` is a decoder sublayer output form not
/// yet supported by [`ShardedMeshExecutor`].
///
/// All decoder output forms (`Residual`, `Scatter`, `BlockCommit`, `PostNorm`,
/// `ScaledPostNorm`, `GatedPostNorm`) are supported by [`ShardedMeshExecutor`].
pub const fn sharded_mesh_unsupported_output_form_for(output: &OutputForm) -> Option<&'static str> {
    match output {
        OutputForm::Residual
        | OutputForm::Scatter
        | OutputForm::BlockCommit
        | OutputForm::PostNorm(_)
        | OutputForm::ScaledPostNorm { .. }
        | OutputForm::GatedPostNorm { .. } => None,
    }
}

/// Returns `Some(label)` when `definition` contains a decoder residual,
/// sublayer, output form, attention, or draft feature not yet supported by
/// [`ShardedMeshExecutor`], so multi-device assessment, planning, preview,
/// search, and execution all collapse cleanly to `P = 1`.
pub fn sharded_mesh_unsupported_feature(definition: &ModelDefinition) -> Option<&'static str> {
    use magnitude_family_contracts::{
        FeedForwardUp, HistoryReads, HistoryRows, IndexerKeys, RowProducer, Selection, TapPoint,
    };
    // The per-layer table and the ShortConv and StateSpace mixers stay
    // replicated. Check their actual target admission, including the block
    // structure and the exact branch forms the decoder can bind.
    let mut check_target = definition.decoder.entry.per_layer.is_some();
    if matches!(
        definition.decoder.residual,
        ResidualForm::HyperConnections(_)
    ) && definition.draft.as_ref().is_some_and(|draft| {
        draft
            .taps
            .iter()
            .any(|t| matches!(t, TapPoint::Sublayer(_)))
    }) {
        return Some("MultiStreamSublayerDraftTaps");
    }
    for block in &definition.decoder.blocks {
        for sublayer in &block.sublayers {
            if let Some(label) = sharded_mesh_unsupported_output_form_for(&sublayer.output) {
                return Some(label);
            }
            match &sublayer.op {
                Operator::Parallel(branches) => {
                    // Each branch produces one complete value for the tail's
                    // own normalization. The routed branch binds no shared base.
                    if !matches!(definition.decoder.residual, ResidualForm::Single)
                        || branches.iter().any(|branch| {
                            matches!(&branch.op, Operator::RoutedFfn(r) if r.shared.is_some())
                                || matches!(&branch.op, Operator::DenseFfn(d)
                                    if matches!(d.up, FeedForwardUp::Plain { .. }))
                        })
                    {
                        return Some("ParallelSublayer");
                    }
                    check_target = true;
                }
                Operator::ShortConv(_) | Operator::StateSpace(_) => check_target = true,
                Operator::GatedDelta(_)
                    if !matches!(sublayer.output, OutputForm::Residual | OutputForm::Scatter) =>
                {
                    return Some("PostNorm(GatedDelta)");
                }
                Operator::Attention(attn) => {
                    for (source_idx, h) in attn.history.iter().enumerate() {
                        if matches!(h.rows, HistoryRows::Own(RowProducer::Pooled(_))) {
                            return Some("PickedPooledAttention");
                        }
                        if source_idx == 0 {
                            match &h.reads {
                                HistoryReads::Visible => {}
                                HistoryReads::Selected(Selection::Own(indexer))
                                    if matches!(indexer.keys, IndexerKeys::Pooled(_)) => {}
                                HistoryReads::Selected(_) => {
                                    return Some("PickedPooledAttention");
                                }
                            }
                        } else if !matches!(h.reads, HistoryReads::Visible) {
                            return Some("PickedPooledAttention");
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if check_target
        && (DecoderProgram::supports_decoder(&definition.decoder).is_err()
            || crate::operators::admit(definition, false).is_err())
    {
        return Some("UnsupportedDecoder");
    }
    None
}

/// Alias for the single-owner [`sharded_mesh_unsupported_feature`] gate so all
/// assessment, planning, preview, and execution callers enforce identical
/// eligibility rules.
pub fn sharded_mesh_unsupported_output_form(definition: &ModelDefinition) -> Option<&'static str> {
    sharded_mesh_unsupported_feature(definition)
}

/// Specialize logical operator extents from the same operand slices as load.
/// A rank still routes over global expert IDs even with local expert stacks.
fn shard_operator(
    op: &mut Operator,
    key: crate::mesh::AttentionScopeKey,
    plan: &MeshShardPlan,
    rank: usize,
) -> Result<(), String> {
    use magnitude_family_contracts::{
        AttentionGate, AttentionSinks, FeedForwardUp, GateProjection, HeadNorm, HistoryRows,
        OutputProjection, QueryKeys, QueryProjection, RecurrentDecay, RowProducer, SublayerIndex,
        ValueSource, WeightDescriptor, WeightKind as K, WeightRole, WeightScope,
    };

    let sublayer = SublayerIndex {
        block: key.0,
        sublayer: key.1,
    };
    let scope = match key.2 {
        Some(branch) => WeightScope::TargetBranch { sublayer, branch },
        None => WeightScope::TargetSublayer(sublayer),
    };
    let project = |kind, weight: &mut WeightDescriptor| -> Result<(), String> {
        let role = WeightRole { scope, kind };
        let slice = plan
            .weight_slice_for_shape(role, rank, &weight.shape)
            .ok_or_else(|| format!("rank {rank} has no weight for {role:?}"))?;
        if !slice.is_full() {
            weight.shape = slice
                .sliced_shape(&weight.shape)
                .map_err(|e| format!("rank {rank} {role:?}: {e}"))?;
        }
        Ok(())
    };
    let project_up = |projection: &mut FeedForwardUp, gate_kind, up_kind| {
        let up = match projection {
            FeedForwardUp::Gated { gate, up, .. } => {
                project(gate_kind, gate)?;
                up
            }
            FeedForwardUp::Plain { up, .. } => up,
        };
        project(up_kind, up)
    };
    let rank_plan = &plan.ranks[rank];
    match op {
        Operator::Parallel(branches) => {
            for (branch, child) in branches.iter_mut().enumerate() {
                shard_operator(
                    &mut child.op,
                    (key.0, key.1, Some(branch as u32)),
                    plan,
                    rank,
                )?;
            }
        }
        Operator::Attention(attn) => {
            let layer = plan.attention_for_layer(rank_plan, Some(key));
            attn.heads = layer.q_heads.len();
            attn.kv_heads = layer.kv_heads.len();
            let query_kind = attention::query_kind(attn);
            match &mut attn.query {
                QueryProjection::Full(w) | QueryProjection::LowRank { up: w, .. } => {
                    project(query_kind, w)?;
                }
            }
            if let QueryKeys::Absorbed { weight, .. } = &mut attn.query_keys {
                project(K::QueryKeys, weight)?;
            }
            if let AttentionGate::Separate { weight, .. } = &mut attn.gate {
                project(K::AttentionGate, weight)?;
            }
            let project_norm = |kind, norm: &mut HeadNorm| match norm {
                HeadNorm::Rms(norm) => project(kind, &mut norm.weight),
                HeadNorm::L2Clip { scale: Some(w), .. } => project(kind, w),
                _ => Ok(()),
            };
            project_norm(K::QueryNorm, &mut attn.query_norm)?;
            match &mut attn.sinks {
                AttentionSinks::None => {}
                AttentionSinks::Static(w) | AttentionSinks::Dynamic(w) => {
                    project(K::AttentionSinks, w)?;
                }
            }
            if let Some(rel) = &mut attn.relative_bias {
                project(K::RelativeQuery, &mut rel.query_proj)?;
                project_norm(K::RelativeQueryNorm, &mut rel.rel_clip)?;
            }
            for source in &mut attn.history {
                let HistoryRows::Own(RowProducer::Projected(rows)) = &mut source.rows else {
                    continue;
                };
                project(K::Key, &mut rows.key)?;
                if let ValueSource::Projected(v) = &mut rows.value {
                    project(K::Value, v)?;
                }
                project_norm(K::KeyNorm, &mut rows.key_norm)?;
                for (conv, kind, dynamic) in [
                    (&mut rows.key_conv, K::KeyShortConv, K::KeyShortConvDynamic),
                    (
                        &mut rows.value_conv,
                        K::ValueShortConv,
                        K::ValueShortConvDynamic,
                    ),
                ] {
                    if let Some(conv) = conv {
                        project(kind, &mut conv.weight)?;
                        if let Some(tap) = &mut conv.dynamic {
                            project(dynamic, &mut tap.proj)?;
                            tap.heads = layer.kv_heads.len();
                        }
                    }
                }
            }
            match &mut attn.output {
                OutputProjection::Full(w) => project(K::AttentionOutput, w)?,
                OutputProjection::GroupedLowRank {
                    groups,
                    rank: width,
                    a,
                    b,
                } => {
                    project(K::AttentionOutputGrouped, a)?;
                    project(K::AttentionOutput, b)?;
                    *groups = a.shape[0] / *width;
                }
            }
        }
        Operator::DenseFfn(dense) => {
            project_up(&mut dense.up, K::DenseGate, K::DenseUp)?;
            project(K::DenseDown, &mut dense.down)?;
            dense.intermediate = dense.down.shape[1];
        }
        Operator::RoutedFfn(routed) => {
            project_up(&mut routed.expert_up, K::ExpertGate, K::ExpertUp)?;
            project(K::ExpertDown, &mut routed.expert_down)?;
            routed.intermediate = routed.expert_down.shape[2];
            if let Some(norm) = &mut routed.expert_output_norm {
                project(K::ExpertOutputNorm, &mut norm.weight)?;
            }
            if let Some(shared) = &mut routed.shared {
                let role = WeightRole {
                    scope,
                    kind: K::SharedDown,
                };
                if plan.weight_slice_for(role, rank).is_none() {
                    routed.shared = None;
                } else {
                    project_up(&mut shared.up, K::SharedGate, K::SharedUp)?;
                    project(K::SharedDown, &mut shared.down)?;
                    shared.intermediate = shared.down.shape[1];
                }
            }
        }
        Operator::GatedDelta(delta) => {
            if let Some(rec) = rank_plan.recurrent.get(&key) {
                delta.key_heads = rec.key_heads.len();
                delta.value_heads = rec.value_heads.len();
            }
            project(K::RecurrentQueryKeyValue, &mut delta.query_key_value)?;
            project(K::RecurrentConvolution, &mut delta.convolution)?;
            project(K::RecurrentBeta, &mut delta.beta)?;
            let (time_bias, decay) = match &mut delta.decay {
                RecurrentDecay::PerHead {
                    alpha,
                    time_bias,
                    decay,
                } => {
                    project(K::RecurrentAlpha, alpha)?;
                    (time_bias, decay)
                }
                RecurrentDecay::PerChannel {
                    projection,
                    bias,
                    decay,
                    ..
                } => {
                    project(K::RecurrentAlphaUp, &mut projection.up)?;
                    (bias, decay)
                }
            };
            project(K::RecurrentTimeBias, time_bias)?;
            project(K::RecurrentDecay, decay)?;
            match &mut delta.output_gate.projection {
                GateProjection::Full(g) => project(K::RecurrentGate, g)?,
                GateProjection::LowRank(g) => project(K::RecurrentGateUp, &mut g.up)?,
            }
            project(K::RecurrentOutput, &mut delta.output)?;
        }
        // Every normalization group, channel and state row stays on each rank.
        Operator::ShortConv(_)
        | Operator::StateSpace(_)
        | Operator::PerLayerInput(_)
        | Operator::NGramInput(_) => {}
    }
    Ok(())
}

/// Derive rank `rank`'s sharded [`ModelDefinition`] from `definition` and
/// `shard_plan`.
///
/// Project each scoped operand and its operator's local dimensions, and strip
/// drafter definitions from non-owning ranks.
pub fn shard_model_definition(
    definition: &ModelDefinition,
    shard_plan: &MeshShardPlan,
    rank: usize,
) -> Result<ModelDefinition, String> {
    if shard_plan.is_single() {
        return Ok(definition.clone());
    }
    let rank_plan = shard_plan.ranks.get(rank).ok_or_else(|| {
        format!(
            "rank {rank} out of bounds for {} ranks",
            shard_plan.rank_count()
        )
    })?;
    let mut sharded = definition.clone();
    if rank > 0 {
        sharded.vision = None;
    }
    if !rank_plan.owns_drafter {
        sharded.head = None;
        sharded.draft = None;
    }
    let drop_unowned_shared = rank_plan.expert.as_ref().is_some_and(|e| !e.owns_shared);
    if rank_plan.full_model_resident && !drop_unowned_shared {
        return Ok(sharded);
    }
    for (block_idx, block) in sharded.decoder.blocks.iter_mut().enumerate() {
        for (sub_idx, sublayer) in block.sublayers.iter_mut().enumerate() {
            shard_operator(
                &mut sublayer.op,
                (block_idx as u32, sub_idx as u32, None),
                shard_plan,
                rank,
            )?;
        }
    }
    let owned_len = rank_plan.physical_owned_experts_len();
    crate::mesh::plan::validate_sharded_definition(&sharded, owned_len)
        .map_err(|e| format!("sharded rank {rank} ModelDefinition invalid: {e}"))?;
    Ok(sharded)
}

/// Derive the [`ModelDefinition`] view passed exclusively to kernel preparation
/// (`AttestedPrograms::prepare_draft`), setting `decoder.exit.unpadded_vocabulary`
/// to the single-owner resolved [`RankReadoutVocab::vocab_len`] without mutating
/// the physical weight-import definition's `exit_output_descriptor` identity
/// (so banked `load_target_with_placement` and non-banked weight import always
/// match the admitted `WeightPlan` descriptor).
pub fn definition_for_readout_prepare(
    sharded_def: &ModelDefinition,
    readout_vocab: RankReadoutVocab,
) -> Result<ModelDefinition, String> {
    definition_for_readout_prepare_with_owned(sharded_def, readout_vocab, None)
}

/// Same as [`definition_for_readout_prepare`], authorizing `ExpertOwned` local
/// expert stack dimensions when `owned_experts` is `Some(owned.len())`.
///
/// Rejects shrinking `active_vocabulary()` when a rank-0 drafter (`head` or
/// `draft`) is present: callers with a drafter must keep `sharded_def`
/// unmutated and record `readout_vocab.vocab_len` via
/// [`ModelLoadPlan::with_target_readout_vocabulary`] so target readout uses
/// the rank-local shard while the rank-0 drafter prepares against the full
/// unsharded active vocabulary.
pub fn definition_for_readout_prepare_with_owned(
    sharded_def: &ModelDefinition,
    readout_vocab: RankReadoutVocab,
    owned_experts: Option<u64>,
) -> Result<ModelDefinition, String> {
    if (sharded_def.head.is_some() || sharded_def.draft.is_some())
        && readout_vocab.vocab_len > 0
        && readout_vocab.vocab_len < sharded_def.decoder.active_vocabulary()
    {
        return Err(format!(
            "definition_for_readout_prepare cannot shrink active_vocabulary() to {} when a rank-0 drafter is present (full active_vocabulary={}); use ModelLoadPlan::with_target_readout_vocabulary instead",
            readout_vocab.vocab_len,
            sharded_def.decoder.active_vocabulary()
        ));
    }
    let mut prepare_def = sharded_def.clone();
    if readout_vocab.vocab_len > 0 && readout_vocab.vocab_len < prepare_def.decoder.vocabulary {
        prepare_def.decoder.exit.unpadded_vocabulary = Some(readout_vocab.vocab_len);
    } else if readout_vocab.vocab_len == prepare_def.decoder.vocabulary {
        prepare_def.decoder.exit.unpadded_vocabulary = None;
    }
    crate::mesh::plan::validate_sharded_definition(&prepare_def, owned_experts)
        .map_err(|e| format!("readout prepare ModelDefinition invalid: {e}"))?;
    Ok(prepare_def)
}

/// Additive 4-row wall-clock attribution for one [`ShardedMeshExecutor::step_tokens`] call.
///
/// Invariant: `host_enqueue_ms + device_drain_ms + readout_ms + other_host_ms == wall_ms`.
#[derive(Clone, Copy, Debug, Default)]
pub struct MeshStepTiming {
    /// CPU time in control uploads, graph `attach`/`queue`/`submit`,
    /// `all_reduce_add_residual_on_streams`, and device argmax enqueue.
    pub host_enqueue_ms: f64,
    /// Sub-phase of `host_enqueue_ms`: per-step control buffer uploads (`write_from_host` / `write_input`).
    pub host_upload_ms: f64,
    /// Sub-phase of `host_enqueue_ms`: graph `attach` + `queue` + external-op assembly.
    pub host_queue_ms: f64,
    /// Sub-phase of `host_enqueue_ms`: submission to the rank streams.
    pub host_submit_ms: f64,
    /// Time spent in the single end-of-step GPU completion drain.
    pub device_drain_ms: f64,
    /// Elapsed wall time from first-rank graph launch to last-rank GPU
    /// completion (`host_submit_ms + device_drain_ms`).
    pub first_launch_to_last_done_ms: f64,
    /// Time spent in readout (8-byte pinned argmax read or full-logit DtoH + reduction).
    pub readout_ms: f64,
    /// Remaining host time (KV provision/prepare, commit, output slot recycle).
    pub other_host_ms: f64,
    /// Total step wall-clock time (`ms`).
    pub wall_ms: f64,
}

impl MeshStepTiming {
    /// Accumulate one chunk's additive phase timings into a multi-chunk total.
    fn accumulate_chunk(&mut self, chunk: Self) {
        self.host_enqueue_ms += chunk.host_enqueue_ms;
        self.host_upload_ms += chunk.host_upload_ms;
        self.host_queue_ms += chunk.host_queue_ms;
        self.host_submit_ms += chunk.host_submit_ms;
        self.device_drain_ms += chunk.device_drain_ms;
        self.first_launch_to_last_done_ms += chunk.first_launch_to_last_done_ms;
        self.readout_ms += chunk.readout_ms;
        self.other_host_ms += chunk.other_host_ms;
        self.wall_ms += chunk.wall_ms;
    }

    /// Finalize a multi-chunk total against the outer call's actual measured
    /// `outer_wall_ms`, preserving `wall_ms = outer_wall_ms` without inflation
    /// and absorbing inter-chunk / fork-relocation overhead into `other_host_ms`.
    fn finalize_with_wall_ms(mut self, outer_wall_ms: f64) -> Self {
        self.wall_ms = outer_wall_ms;
        self.other_host_ms =
            (outer_wall_ms - self.host_enqueue_ms - self.device_drain_ms - self.readout_ms)
                .max(0.0);
        self
    }
}

/// Output of one sharded multi-GPU forward step (prefill or decode).
#[derive(Clone, Debug)]
pub struct MeshStepOutput {
    /// Global exact greedy argmax token ID (from device-side argmax or [`GlobalLogitReduction`]).
    pub argmax_token: u32,
    /// Global exact online-softmax reduction across all ranks when
    /// `collect_full_logits` was requested.
    pub reduction: Option<GlobalLogitReduction>,
    /// Full `[V]` logits assembled across ranks in order `0..P-1` when
    /// `collect_full_logits` was requested.
    pub full_logits: Option<Vec<f32>>,
    /// Additive 4-row timing breakdown summing to step wall clock.
    pub timing: MeshStepTiming,
}

/// Output of one sharded multi-GPU speculative verification step (`M = K + 1`),
/// returning per-row argmax/logits and optional Rank-0 target conditioning features.
#[derive(Clone, Debug)]
pub struct MeshVerifyOutput {
    /// Exact global greedy argmax token ID for each output row (`len == out_rows`).
    pub argmax_tokens: Vec<u32>,
    /// Exact per-row online-softmax reductions across all ranks when
    /// `collect_full_logits` was requested (`len == out_rows`).
    pub reductions: Option<Vec<GlobalLogitReduction>>,
    /// Per-row full `[V]` logits assembled across ranks in order `0..P-1`
    /// when `collect_full_logits` was requested (`len == out_rows`).
    pub full_logits: Option<Vec<Vec<f32>>>,
    /// Optional Rank-0 target conditioning features (`M` rows) captured when
    /// `capture_features` was requested.
    pub features: Option<crate::FeatureRows>,
    /// Additive 4-row timing breakdown summing to step wall clock.
    pub timing: MeshStepTiming,
}

/// Which routed decoder layers receive external forced `routes`/`scores`
/// input ports under [`RouterProbeConfig`].
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub enum RouterForceMask {
    /// No layers receive forced-input ports.
    #[default]
    None,
    /// Only the specified decoder layer indices receive forced-input ports.
    Layers(Vec<usize>),
    /// All routed decoder layers receive forced-input ports.
    All,
}

impl RouterForceMask {
    pub(crate) fn includes(&self, layer_idx: usize) -> bool {
        match self {
            Self::None => false,
            Self::Layers(layers) => layers.contains(&layer_idx),
            Self::All => true,
        }
    }
}

/// Opt-in router diagnostic configuration for [`ShardedMeshExecutor`].
///
/// Zero-overhead when `None`: no extra ports/exports are added to graphs, and
/// both whole-step CUDA graph replay and compiled prefill remain enabled.
#[derive(Clone, Debug, Default)]
pub struct RouterProbeConfig {
    /// Capture per-layer pre-FFN `F32` residual, top-K `routes: [M, K] i32`,
    /// and normalized `weights: [M, K] f32` on all ranks after each step.
    pub capture: bool,
    /// Optional `(layer_index, hidden_f32_row_major)` overriding the FFN
    /// input tensor on every rank at `layer_index` with bit-identical F32 data.
    pub override_ffn_input: Option<(usize, Vec<f32>)>,
    /// Layers whose FFN graphs bind external `forced_routes` `[M, K] i32` inputs.
    pub force_routes_mask: RouterForceMask,
    /// Canonical `routes: [M, K] i32` keyed by `layer_index`.
    pub forced_routes: BTreeMap<usize, Vec<i32>>,
    /// Layers whose FFN graphs bind external `forced_scores` `[M, K] f32` inputs.
    pub force_scores_mask: RouterForceMask,
    /// Canonical `scores/weights: [M, K] f32` keyed by `layer_index`.
    pub forced_scores: BTreeMap<usize, Vec<f32>>,
}

/// Per-rank router capture for one routed layer of one step.
#[derive(Clone, Debug)]
pub struct RankRouterCapture {
    pub rank: usize,
    pub pre_ffn_residual: Vec<f32>,
    pub routes: Vec<i32>,
    pub weights: Vec<f32>,
}

/// Per-layer router capture across all ranks for one step.
#[derive(Clone, Debug)]
pub struct LayerRouterCapture {
    pub layer_index: usize,
    pub rows: usize,
    pub hidden: usize,
    pub selected: usize,
    pub ranks: Vec<RankRouterCapture>,
}

/// Uncommitted speculative verification advance across all `P` ranks, owning
/// the KV/recurrent [`magnitude_state::MeshOwnedAdvance`] alongside the
/// proposed verify token IDs staged for NGram history commit on
/// [`ShardedMeshExecutor::commit_verify`].
enum MeshVerifyAdvanceKind {
    Single {
        advance: magnitude_state::MeshOwnedAdvance,
        ngram_tokens: Option<Vec<i32>>,
    },
    /// Transactional multi-chunk verify advance whose working sequence stays
    /// isolated from the caller's sequence until `commit_verify` or
    /// `abort_verify`. `checkpoints` records exact per-prefix checkpoints when
    /// recurrent state requires explicit rollback points.
    Chunked {
        tx: magnitude_state::MeshTransaction,
        work_seq: MeshSequenceState,
        start_position: usize,
        total_rows: usize,
        checkpoints: Vec<(usize, magnitude_state::MeshCheckpoint)>,
    },
}

pub struct MeshVerifyAdvance {
    kind: MeshVerifyAdvanceKind,
}

pub const MAX_RETAINED_ROW_CLASSES: usize = 4;

/// Host-staged F32 vision conditioning slice to overlay onto the Layer-0
/// residual buffer (`residual[row_start..row_end, :]`) on every rank before
/// Layer 0 (and before BAR entry / HC widen).
#[derive(Clone, Copy, Debug)]
pub struct ConditioningOverlay<'a> {
    pub row_start: usize,
    pub row_end: usize,
    pub f32_bytes: &'a [u8],
}

fn validate_conditioning_overlays(
    tokens_len: usize,
    hidden: u64,
    conditioning: Option<&[ConditioningOverlay<'_>]>,
) -> Result<(), String> {
    let Some(overlays) = conditioning else {
        return Ok(());
    };
    let row_bytes = usize::try_from(hidden)
        .ok()
        .and_then(|h| h.checked_mul(4))
        .ok_or("hidden row byte size overflow")?;
    for (idx, ov) in overlays.iter().enumerate() {
        if ov.row_start >= ov.row_end || ov.row_end > tokens_len {
            return Err(format!(
                "conditioning overlay {idx} range [{}..{}) out of bounds for {tokens_len} rows",
                ov.row_start, ov.row_end
            ));
        }
        let expected_bytes = (ov.row_end - ov.row_start)
            .checked_mul(row_bytes)
            .ok_or("conditioning overlay byte size overflow")?;
        if ov.f32_bytes.len() != expected_bytes {
            return Err(format!(
                "conditioning overlay {idx} has {} bytes, expected {} ({} rows × {hidden} × 4)",
                ov.f32_bytes.len(),
                expected_bytes,
                ov.row_end - ov.row_start
            ));
        }
    }
    Ok(())
}

/// Plan chunk cut points covering `0..tokens_len`, each of length `<= max_chunk_rows`,
/// such that NO chunk boundary splits inside a bidirectional conditioning overlay.
/// Fails closed if any single overlay (or merged overlapping overlay span) exceeds
/// `max_chunk_rows`.
fn plan_streamed_chunks(
    tokens_len: usize,
    max_chunk_rows: usize,
    conditioning: Option<&[ConditioningOverlay<'_>]>,
) -> Result<Vec<std::ops::Range<usize>>, String> {
    if max_chunk_rows == 0 {
        return Err("max_streamed_rows must be positive".into());
    }
    let overlays = conditioning.unwrap_or(&[]);
    for (idx, ov) in overlays.iter().enumerate() {
        let len = ov.row_end.saturating_sub(ov.row_start);
        if len > max_chunk_rows {
            return Err(format!(
                "bidirectional conditioning overlay {idx} [{}..{}) ({len} rows) exceeds max streamed chunk capacity {max_chunk_rows}",
                ov.row_start, ov.row_end
            ));
        }
    }
    let mut chunks = Vec::new();
    let mut offset = 0usize;
    while offset < tokens_len {
        let mut end = (offset + max_chunk_rows).min(tokens_len);
        // Pull back `end` to the start of any overlay that strictly straddles it.
        while let Some(cut) = overlays
            .iter()
            .filter(|ov| ov.row_start < end && end < ov.row_end)
            .map(|ov| ov.row_start)
            .min()
        {
            if cut <= offset {
                return Err(format!(
                    "overlapping bidirectional conditioning overlays spanning row {offset}..{end} exceed max streamed chunk capacity {max_chunk_rows}"
                ));
            }
            end = cut;
        }
        chunks.push(offset..end);
        offset = end;
    }
    Ok(chunks)
}

fn slice_conditioning_overlays<'a>(
    overlays: &[ConditioningOverlay<'a>],
    chunk_start: usize,
    chunk_end: usize,
    row_bytes: usize,
) -> Vec<ConditioningOverlay<'a>> {
    let mut sliced = Vec::new();
    for ov in overlays {
        let start = ov.row_start.max(chunk_start);
        let end = ov.row_end.min(chunk_end);
        if start < end {
            debug_assert!(
                ov.row_start >= chunk_start && ov.row_end <= chunk_end,
                "streamed chunk [{chunk_start}..{chunk_end}) must never split bidirectional overlay [{}..{})",
                ov.row_start,
                ov.row_end
            );
            let byte_start = (start - ov.row_start) * row_bytes;
            let byte_end = (end - ov.row_start) * row_bytes;
            sliced.push(ConditioningOverlay {
                row_start: start - chunk_start,
                row_end: end - chunk_start,
                f32_bytes: &ov.f32_bytes[byte_start..byte_end],
            });
        }
    }
    sliced
}

/// Rank-0 lazy vision encoder runtime for `P >= 2` sharded multimodal models.
///
/// Vision weights are imported and bound lazily on the first `encode` call so
/// text-only workloads pay zero vision VRAM or startup cost. Encoded F32
/// features (`[output_rows, H]`) are read back to host once per image and
/// broadcast as [`ConditioningOverlay`] slices to all `P` ranks.
pub struct ShardedVisionRuntime {
    loader: crate::ComponentLoader<crate::ResidentVision>,
    program: Option<Box<crate::programs::native_vision::NativeVisionProgram>>,
    pool: crate::VisionPool,
    domain: crate::ResourceDomainId,
    max_image_cells: usize,
    grid_layout: magnitude_family_contracts::VisionGridLayout,
}

impl ShardedVisionRuntime {
    pub fn new(
        loader: crate::ComponentLoader<crate::ResidentVision>,
        attested: &AttestedPrograms,
        definition: &ModelDefinition,
        domain: crate::ResourceDomainId,
        max_image_cells: usize,
    ) -> Result<Self, String> {
        let vision = definition
            .vision
            .as_ref()
            .ok_or("sharded vision runtime requires a vision model definition")?;
        let graphs = attested
            .vision_graphs()
            .ok_or("sharded vision runtime requires prepared vision graphs")?;
        let pool = crate::VisionPool::new(domain.clone(), graphs.class_storage());
        Ok(Self {
            loader,
            program: None,
            pool,
            domain,
            max_image_cells,
            grid_layout: vision.grid_layout(),
        })
    }

    pub fn is_bound(&self) -> bool {
        self.program.is_some()
    }

    pub(crate) fn binding_constant_allocations(&self) -> Result<Vec<u64>, String> {
        self.loader.binding_constant_allocations()
    }

    pub(crate) fn ensure_program_bound(
        &mut self,
        charges: &Charges,
        attested: &AttestedPrograms,
        definition: &ModelDefinition,
    ) -> Result<(), String> {
        if self.program.is_some() {
            return Ok(());
        }
        let resident = self
            .loader
            .load(charges)
            .map_err(|e| format!("sharded vision weight import failed: {e}"))?;
        let program = attested
            .bind_vision(charges, resident, definition)
            .map_err(|e| format!("sharded vision bind failed: {e}"))?;
        self.program = Some(Box::new(program));
        Ok(())
    }

    pub(crate) fn encode(
        &mut self,
        charges: &Charges,
        attested: &AttestedPrograms,
        definition: &ModelDefinition,
        prepared: &magnitude_family_contracts::PreparedVisionInput,
    ) -> Result<Vec<u8>, String> {
        self.ensure_program_bound(charges, attested, definition)?;

        let cell = usize::try_from(self.grid_layout.cell_rows())
            .map_err(|_| "vision merge area exceeds host domain".to_owned())?;
        let actual_cells = self
            .grid_layout
            .cell_count(prepared.grid())
            .map_err(|e| format!("sharded vision cell grid: {e}"))?;
        if cell == 0 || actual_cells == 0 || actual_cells > self.max_image_cells {
            return Err(format!(
                "image encodes {actual_cells} vision cells but sharded rank 0 prepares at most {}",
                self.max_image_cells
            ));
        }
        let cells = magnitude_batching::image_cell_class(actual_cells)
            .ok_or("image encodes no vision cells")?;
        let class_patch_rows = cells
            .checked_mul(cell)
            .ok_or("vision class patch rows overflow")?;
        let class_patch_rows_u64 =
            u64::try_from(class_patch_rows).map_err(|_| "vision class patch rows exceed u64")?;

        let fmt_growth = |e: crate::resources::VisionGrowth| match e {
            crate::resources::VisionGrowth::Class(err) => err.to_string(),
            crate::resources::VisionGrowth::Device(err) => err.to_string(),
        };
        if self.pool.available_workspace(class_patch_rows_u64) == 0 {
            self.pool
                .grow_activation_tallied(charges, class_patch_rows_u64)
                .map_err(|e| format!("sharded vision workspace growth: {}", fmt_growth(e)))?;
        }
        if self.pool.available_output(class_patch_rows_u64) == 0 {
            self.pool
                .grow_output_tallied(charges, class_patch_rows_u64)
                .map_err(|e| format!("sharded vision output growth: {}", fmt_growth(e)))?;
        }
        let workspace = self
            .pool
            .acquire_workspace(class_patch_rows_u64)
            .map_err(|e| format!("sharded vision acquire workspace: {e}"))?;
        let output = self
            .pool
            .acquire_output(class_patch_rows_u64)
            .map_err(|e| format!("sharded vision acquire output: {e}"))?;

        let batch =
            magnitude_batching::ValidatedVisionBatch::new(prepared.clone(), class_patch_rows)
                .map_err(|e| format!("sharded vision batch: {e}"))?;
        let inputs = crate::VisionLaunchInputs::new(batch, workspace, output);
        let validated = crate::ValidatedVisionLaunch::new(inputs, &self.domain)
            .map_err(|(_, e)| format!("sharded vision launch validation: {e}"))?;

        let program = self
            .program
            .as_deref_mut()
            .expect("vision program bound above");
        let submission = crate::VisionProgram::submit(program, validated)
            .map_err(|(e, _)| format!("sharded vision submit: {e}"))?;
        let completed = crate::programs::ProgramSubmission::finish(submission)
            .map_err(|e| format!("sharded vision finish: {e}"))?;
        let (core, graph_output) = completed.into_parts();
        let output_rows = self
            .grid_layout
            .output_rows(core.batch().input().grid())
            .map_err(|e| format!("sharded vision output rows: {e}"))?;
        let view = graph_output
            .slice_leading(0, output_rows as u64)
            .map_err(|e| format!("sharded vision slice output: {e}"))?;
        if view.tensor().element() != Element::f32() {
            return Err(format!(
                "sharded vision output element {:?} is not F32",
                view.tensor().element()
            ));
        }
        let bytes = view
            .tensor()
            .read_to_host()
            .map_err(|e| format!("sharded vision read_to_host: {e}"))?;
        let expected_bytes = output_rows
            .checked_mul(definition.decoder.hidden as usize)
            .and_then(|elems| elems.checked_mul(4))
            .ok_or("sharded vision output byte length overflow")?;
        if bytes.len() != expected_bytes {
            return Err(format!(
                "sharded vision output byte length {} != expected {}",
                bytes.len(),
                expected_bytes
            ));
        }
        Ok(bytes)
    }
}

/// Rank-0 speculative drafter runtime (`NativeHeadProgram` for embedded MTP
/// or `NativeDraftProgram` for DFlash / DSpark).
///
/// `NativeSharedHeadProgram` (separate-file MTP reading target KV directly) is
/// explicitly rejected at construction because `P >= 2` shards target KV
/// across ranks.
///
/// Drafter weights are imported and bound lazily on the first `step` call so
/// plain requests pay zero drafter VRAM or startup cost.
pub struct ShardedDrafterRuntime {
    recordings: crate::memory::ClaimDemand,
    opening: StoreOpening,
    loader: crate::ComponentLoader<crate::ResidentHead>,
    charges: Charges,
    program: Option<crate::programs::native_drafter::NativeDrafterProgram>,
    pool: crate::SlotPool,
    head_bindings: magnitude_state::StoreBindings,
    head_store: Rc<StateStore>,
    domain: crate::ResourceDomainId,
    method: PlannedMethod,
    limits: ResourceLimits,
    conditioning_bytes: usize,
}

impl ShardedDrafterRuntime {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        loader: crate::ComponentLoader<crate::ResidentHead>,
        device: &Device,
        head_state_plan: &crate::StateStorePlan,
        attested: &AttestedPrograms,
        definition: &ModelDefinition,
        domain: crate::ResourceDomainId,
        method: PlannedMethod,
        limits: ResourceLimits,
        _max_seq_len: usize,
    ) -> Result<Self, String> {
        let graphs = attested
            .drafter_graphs()
            .ok_or("sharded drafter runtime requires prepared drafter graphs")?;
        let recordings = attested.sharded_recorded_graph_demand(device)?;
        let charges = Charges::tally(device);
        let head_bindings = build_state_store_from_plan(device, head_state_plan)?;
        let head_store = Rc::clone(&head_bindings);
        let pool = crate::SlotPool::single_tallied(
            domain.clone(),
            graphs.storage(),
            device,
            crate::resources::Outputs::Host,
        )
        .map_err(|e| format!("allocate sharded drafter graph pool: {e}"))?;
        let conditioning_bytes = crate::domain::head::head_conditioning_bytes_for(definition);
        Ok(Self {
            recordings,
            opening: StoreOpening::new(head_state_plan, limits, method)?,
            loader,
            charges,
            program: None,
            pool,
            head_bindings,
            head_store,
            domain,
            method,
            limits,
            conditioning_bytes,
        })
    }

    pub fn method(&self) -> PlannedMethod {
        self.method
    }

    /// Maximum entry rows accepted per single `Operation::Head` launch on this
    /// drafter (used to bound deferred prefill priming flushes).
    pub fn max_entry_rows(&self) -> usize {
        self.limits.max_launch_rows
    }

    pub fn domain_id(&self) -> &crate::ResourceDomainId {
        &self.domain
    }

    pub fn create_sequence(&self) -> Result<magnitude_state::SequenceState, String> {
        self.head_store
            .create()
            .map_err(|e| format!("create sharded drafter head sequence: {e}"))
    }

    pub fn reconcile_sequence(
        &self,
        head_seq: magnitude_state::SequenceState,
        target_position: usize,
    ) -> Result<magnitude_state::SequenceState, String> {
        if head_seq.position() > target_position {
            head_seq.checkpoint().fork_at(target_position)
        } else {
            Ok(head_seq)
        }
    }

    pub fn shrink_and_return_freed(&mut self) -> u64 {
        let next = magnitude_state::NextSteps::default();
        let Ok(freed) = self.head_bindings.shrink_by_pool(&next) else {
            return 0;
        };
        let mut returned = self
            .head_bindings
            .pool()
            .return_freed_sync(freed.history)
            .unwrap_or(0);
        if let Some(rpool) = self.head_bindings.recurrent_pool() {
            returned += rpool.return_freed_sync(freed.recurrent).unwrap_or(0);
        }
        returned
    }

    pub fn is_bound(&self) -> bool {
        self.program.is_some()
    }

    pub(crate) fn binding_constant_allocations(&self) -> Result<Vec<u64>, String> {
        self.loader.binding_constant_allocations()
    }

    #[inline(never)]
    pub(crate) fn ensure_program_bound(
        &mut self,
        attested: &AttestedPrograms,
        definition: &ModelDefinition,
    ) -> Result<(), String> {
        if self.program.is_some() {
            return Ok(());
        }
        let resident = self
            .loader
            .load(&self.charges)
            .map_err(|e| format!("sharded drafter weight import failed: {e}"))?;
        let program = attested
            .bind_head(&self.charges, resident, None, definition)
            .map_err(|e| format!("sharded drafter bind failed: {e}"))?;
        if matches!(
            program,
            crate::programs::native_drafter::NativeDrafterProgram::SharedHead(_)
        ) {
            return Err("NativeSharedHeadProgram is not admitted on P >= 2".into());
        }
        self.program = Some(program);
        Ok(())
    }

    #[inline(never)]
    #[allow(clippy::too_many_arguments)]
    fn build_head_batch(
        &self,
        definition: &ModelDefinition,
        form: &crate::DraftForm,
        tokens: &[crate::TokenId],
        position: usize,
        proposals: &[crate::SelectSpec],
        tentative: &magnitude_state::TentativeAdvance,
    ) -> Result<crate::batching::ValidatedHeadBatch, String> {
        let steps = proposals.len();
        let vocabulary = definition.decoder.active_vocabulary() as usize;
        let class_limits = crate::batching::ClassLimits {
            rows: self.limits.max_launch_rows,
            segments: self.head_store.max_span_limit(),
            slots: self.limits.max_launch_slots,
        };
        match form {
            crate::DraftForm::Chained => {
                let chained = steps.saturating_sub(1);
                let coords: Vec<[i32; 4]> = (0..tokens.len() + chained)
                    .map(|i| {
                        let p = (position + i) as i32;
                        [p, p, p, 0]
                    })
                    .collect();
                crate::domain::head::build_head_slot(
                    &self.head_store,
                    tokens,
                    proposals,
                    tentative,
                    steps,
                    &coords,
                )
                .and_then(|slot| {
                    crate::batching::ValidatedHeadBatch::from_slots(
                        &[slot],
                        vocabulary,
                        class_limits,
                    )
                    .map_err(|e| e.to_string())
                })
            }
            crate::DraftForm::Block => {
                let Some(draft) = definition.draft.as_ref() else {
                    return Err("block-form drafter missing draft definition".into());
                };
                crate::domain::draft::build_block_slot(
                    draft,
                    &self.head_store,
                    tokens,
                    position,
                    proposals,
                    tentative,
                    steps,
                )
                .and_then(|slot| {
                    crate::batching::ValidatedHeadBatch::from_block_slots(
                        &[slot],
                        vocabulary,
                        class_limits,
                    )
                    .map_err(|e| e.to_string())
                })
            }
        }
    }

    #[inline(never)]
    fn decode_head_selected(
        selected: crate::programs::HeadOutput,
        steps: usize,
    ) -> Result<(Vec<crate::Selected>, Option<Vec<f32>>), String> {
        match selected {
            crate::programs::HeadOutput::Causal => Ok((Vec::new(), None)),
            crate::programs::HeadOutput::Proposals(selections) => {
                let tok_bytes = selections
                    .tokens
                    .tensor()
                    .read_to_host()
                    .map_err(|e| format!("sharded drafter read proposals: {e}"))?;
                let all_selected = crate::domain::in_flight::decode_selected(&tok_bytes)?;
                let slot_class = all_selected.len().checked_div(steps).unwrap_or(0);
                let picked: Vec<crate::Selected> = (0..steps)
                    .map(|step| all_selected[step * slot_class])
                    .collect();
                let conf = match selections.confidence.as_ref() {
                    Some(c_tensor) => {
                        let bytes = c_tensor
                            .tensor()
                            .read_to_host()
                            .map_err(|e| format!("sharded drafter read confidence: {e}"))?;
                        let all_c: Vec<f32> = bytes
                            .chunks_exact(4)
                            .map(|w| f32::from_le_bytes([w[0], w[1], w[2], w[3]]))
                            .collect();
                        Some((0..steps).map(|step| all_c[step * slot_class]).collect())
                    }
                    None => None,
                };
                Ok((picked, conf))
            }
            crate::programs::HeadOutput::Chain(_) => {
                Err("unexpected front-chain output in sharded drafter".into())
            }
        }
    }

    pub(crate) fn step(
        &mut self,
        attested: &AttestedPrograms,
        definition: &ModelDefinition,
        head_seq: magnitude_state::SequenceState,
        operation: &crate::Operation,
    ) -> Result<
        (magnitude_state::SequenceState, crate::Outcome),
        (Option<magnitude_state::SequenceState>, String),
    > {
        if let Err(e) = operation.validate() {
            return Err((
                Some(head_seq),
                format!("invalid sharded head operation: {e}"),
            ));
        }
        let crate::Operation::Head {
            request: _,
            phase,
            tokens,
            conditioning,
            position,
            proposals,
            form,
        } = operation
        else {
            return Err((
                Some(head_seq),
                "step_drafter requires Operation::Head".into(),
            ));
        };
        let head_pos = head_seq.position();
        if head_pos != *position {
            return Err((
                Some(head_seq),
                format!(
                    "sharded drafter head_seq position {head_pos} != operation position {position}"
                ),
            ));
        }

        if let Err(e) = self.ensure_program_bound(attested, definition) {
            return Err((Some(head_seq), e));
        }

        let steps = proposals.len();
        let advance_rows = operation.row_count();
        let demands = head_seq.demands(advance_rows);
        if let Err(e) = self.head_bindings.provision(&demands, 1) {
            return Err((
                Some(head_seq),
                format!("provision sharded drafter head state: {e}"),
            ));
        }
        let advance = match magnitude_state::OwnedStateAdvance::begin_rows(
            head_seq,
            operation.committed_rows(),
            operation.acceptable_rows(),
            operation.front_rows(),
        ) {
            Ok(adv) => adv,
            Err((seq_back, e)) => {
                return Err((
                    Some(seq_back),
                    format!("begin sharded drafter head advance: {e}"),
                ));
            }
        };
        let tentative = magnitude_state::TentativeAdvance::Accepted(advance);
        let batch = match self
            .build_head_batch(definition, form, tokens, *position, proposals, &tentative)
        {
            Ok(b) => b,
            Err(e) => {
                let seq_back = match tentative {
                    magnitude_state::TentativeAdvance::Accepted(a) => a.abort(),
                    _ => unreachable!(),
                };
                return Err((Some(seq_back), format!("sharded drafter batch: {e}")));
            }
        };
        let host_cond = match conditioning {
            crate::HeadFeatures::Host(rows) => crate::HeadConditioning::Rows(vec![rows.clone()]),
            crate::HeadFeatures::Device { .. } => {
                let seq_back = match tentative {
                    magnitude_state::TentativeAdvance::Accepted(a) => a.abort(),
                    _ => unreachable!(),
                };
                return Err((
                    Some(seq_back),
                    "sharded drafter requires host-staged conditioning features".into(),
                ));
            }
        };
        let workspace = match self.pool.acquire_workspace() {
            Ok(w) => w,
            Err(e) => {
                let seq_back = match tentative {
                    magnitude_state::TentativeAdvance::Accepted(a) => a.abort(),
                    _ => unreachable!(),
                };
                return Err((
                    Some(seq_back),
                    format!("sharded drafter acquire workspace: {e}"),
                ));
            }
        };
        let output = match self.pool.acquire_output() {
            Ok(o) => o,
            Err(e) => {
                let seq_back = match tentative {
                    magnitude_state::TentativeAdvance::Accepted(a) => a.abort(),
                    _ => unreachable!(),
                };
                return Err((
                    Some(seq_back),
                    format!("sharded drafter acquire output: {e}"),
                ));
            }
        };
        let windowed = !(*form == crate::DraftForm::Block && steps == 0)
            || crate::domain::head::skippable_window(&self.head_store).is_none_or(|window| {
                match phase {
                    crate::HeadPhase::Priming { draft_from } => {
                        *position + tokens.len() + window > *draft_from
                    }
                    crate::HeadPhase::Generation => true,
                }
            });
        let inputs = crate::HeadLaunchInputs::new(
            batch,
            vec![tentative],
            host_cond,
            windowed,
            workspace,
            output,
        );
        let validated = match crate::ValidatedHeadLaunch::new(
            inputs,
            &self.head_store,
            &self.domain,
            self.conditioning_bytes,
        ) {
            Ok(v) => v,
            Err((inputs, e)) => {
                let seq_back = match inputs.into_state() {
                    crate::HeadState::Owned { mut advances, .. } => match advances.remove(0) {
                        magnitude_state::TentativeAdvance::Accepted(a) => a.abort(),
                        _ => unreachable!(),
                    },
                    crate::HeadState::TargetReads { .. } => unreachable!(),
                };
                return Err((
                    Some(seq_back),
                    format!("sharded drafter launch validation: {e}"),
                ));
            }
        };
        let program = self.program.as_mut().expect("drafter program bound above");
        let submission = match crate::HeadProgram::submit(program, validated) {
            Ok(s) => s,
            Err((e, launch)) => {
                let (core, _, _) = launch.into_submission_parts();
                let seq_back = match core.into_state() {
                    crate::HeadState::Owned { mut advances, .. } => match advances.remove(0) {
                        magnitude_state::TentativeAdvance::Accepted(a) => a.abort(),
                        _ => unreachable!(),
                    },
                    crate::HeadState::TargetReads { .. } => unreachable!(),
                };
                return Err((Some(seq_back), format!("sharded drafter submit: {e}")));
            }
        };
        let completed = match crate::programs::ProgramSubmission::finish(submission) {
            Ok(c) => c,
            Err(e) => {
                return Err((None, format!("sharded drafter finish: {e}")));
            }
        };
        let (core, head_out) = completed.into_parts();
        let entry_rows = tokens.len();
        let owned_advance = match core.into_state() {
            crate::HeadState::Owned { mut advances, .. } => match advances.remove(0) {
                magnitude_state::TentativeAdvance::Accepted(a) => a,
                _ => unreachable!(),
            },
            crate::HeadState::TargetReads { .. } => unreachable!(),
        };
        let (picked_proposals, confidence) = match Self::decode_head_selected(head_out, steps) {
            Ok(v) => v,
            Err(e) => {
                let seq_back = owned_advance.abort();
                return Err((Some(seq_back), e));
            }
        };
        let next_seq = match owned_advance.commit(entry_rows) {
            Ok(magnitude_state::OwnedAdvanceResolution::Committed(next)) => next,
            Ok(_) => unreachable!("single-slot head commit always resolves Committed"),
            Err((seq_back, e)) => {
                return Err((Some(seq_back), format!("sharded drafter head commit: {e}")));
            }
        };
        Ok((
            next_seq,
            crate::Outcome::Head {
                proposals: picked_proposals,
                confidence,
            },
        ))
    }
}

/// Project each rank once from the same decoder declarations used to allocate
/// it. These are working set requirements, not claims on the ledger.
#[derive(Default)]
struct RankGrowth {
    workspace: (u64, u64),
    opening: StoreOpening,
    head: DeferredComponent,
    vision: DeferredComponent,
}

#[derive(Default)]
struct DeferredComponent {
    resident: (u64, u64),
    upload: u64,
}

impl RankGrowth {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &Device,
        ledgers: Option<&crate::memory::ledger::DeviceLedgers>,
        program: &DecoderProgram,
        load: &ModelLoadPlan,
        head: Option<&ShardedDrafterRuntime>,
        vision: Option<&ShardedVisionRuntime>,
        bank: Option<&StateResourcePlan>,
        demands: [crate::memory::ClaimDemand; 3],
    ) -> Result<Self, String> {
        // Every rank must fit its largest decoder backing, including ranks
        // without an elastic bank. Only bank growth needs the split total.
        let decoder_workspace = program.rank_workspace()?;
        let (workspace, opening) = match (ledgers, bank) {
            (Some(stores), Some(state)) => {
                let method = head.map_or(PlannedMethod::Plain, ShardedDrafterRuntime::method);
                (
                    stores.placed(device, decoder_workspace),
                    StoreOpening::new(state.target_state(), state.limits(), method)?,
                )
            }
            _ => Default::default(),
        };
        let [_, head_weights, vision_weights] = demands;
        let component = |mut weights: crate::memory::ClaimDemand,
                         constants: Vec<u64>, upload: u64| -> Result<DeferredComponent, String> {
            let bytes = crate::planning::device_claim_bytes_for_allocations(device.info(), constants, None)?;
            weights.device = weights.device.checked_add(bytes).ok_or("rank constants overflow")?;
            let total = weights.checked_bytes().ok_or("rank weights overflow")?;
            total.checked_add(weights.staged).ok_or("rank staging overflow")?;
            Ok(DeferredComponent {
                resident: ledgers.map_or((total - weights.host, weights.host), |stores| stores.placed(device, weights)),
                upload: device.backing_bytes_for_allocation(upload),
            })
        };
        let head = match head {
            Some(h) => component(head_weights, h.binding_constant_allocations()?, load.head_upload_peak_bytes())?,
            None => DeferredComponent::default(),
        };
        let vision = match vision {
            Some(v) => component(vision_weights, v.binding_constant_allocations()?, load.vision_upload_peak_bytes())?,
            None => DeferredComponent::default(),
        };
        Ok(Self { workspace, opening, head, vision })
    }

    fn remaining(
        &self,
        rank: &ShardedRank,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        target: &StateStore,
    ) -> crate::experts::derived::RankReserve {
        let (mut device, mut host) = self.pending_components(rank, ledgers.has_separate_host());
        let mut state = self.opening.remaining(target);
        if let Some(drafter) = &rank.drafter {
            let mut demand = drafter.recordings;
            demand.device = demand.device.saturating_sub(rank.device.recorded_graph_bytes());
            let (dev, cpu) = ledgers.placed(&rank.device, demand);
            device = device.saturating_add(dev);
            host = host.saturating_add(cpu);
            state = state.saturating_add(drafter.opening.remaining(&drafter.head_store));
        }
        crate::experts::derived::RankReserve {
            workspace: self.workspace,
            deferred: (device.saturating_add(state), host),
        }
    }

    fn pending_components(&self, rank: &ShardedRank, separate_host: bool) -> (u64, u64) {
        let mut device = 0u64;
        let mut host = 0u64;
        let mut upload = 0;
        for (component, pending) in [
            (&self.head, rank.drafter.as_ref().is_some_and(|h| !h.is_bound())),
            (&self.vision, rank.vision.as_ref().is_some_and(|v| !v.is_bound())),
        ] {
            if pending {
                device = device.saturating_add(component.resident.0);
                host = host.saturating_add(component.resident.1);
                upload = upload.max(component.upload);
            }
        }
        device = device.saturating_add(upload);
        if separate_host {
            host = host.saturating_add(upload);
        }
        (device, host)
    }
}

/// Mesh target and head each open their own pools. Reuse applies within
/// each pool only, including when recurrent banks have a separate pool.
#[derive(Default)]
struct StoreOpening {
    history: PoolOpening,
    recurrent: Option<PoolOpening>,
}

#[derive(Default)]
struct PoolOpening {
    bytes: u64,
    block: u64,
}

impl PoolOpening {
    fn remaining(&self, held_blocks: u64, next_blocks: u64) -> u64 {
        // Tables, absent granules and blocks awaiting release cannot be
        // spent on the opening request. Backed slabs and free granules can.
        let opening = self.bytes.saturating_sub(held_blocks.saturating_mul(self.block));
        opening.max(next_blocks.saturating_mul(self.block))
    }

    fn quote(&self, pool: &Pool, backed: u64, next_blocks: u64) -> u64 {
        let free = (pool.free_granules() as u64).saturating_mul(pool.granule());
        // Convert only whole usable blocks, with their native padding.
        let held = backed.saturating_add(free) / pool.block_bytes();
        self.remaining(held, next_blocks)
    }
}

impl StoreOpening {
    fn new(plan: &crate::StateStorePlan, limits: ResourceLimits, method: PlannedMethod) -> Result<Self, String> {
        let bytes = StateResourcePlan::request_slot_bytes_for(plan, None, limits, method)?;
        let banks = plan.recurrent_slab_charge(plan.startup_bank_slab_bytes()?)?;
        Ok(Self {
            history: PoolOpening {
                bytes: bytes.checked_sub(banks).ok_or("rank recurrent opening exceeds state")?,
                block: plan.block.held,
            },
            recurrent: plan.recurrent_block.map(|block| PoolOpening { bytes: banks, block: block.held }),
        })
    }

    fn remaining(&self, store: &StateStore) -> u64 {
        let (history, banks) = store.backed_slab_bytes_by_pool();
        let (pages, successors) = next_state_blocks(store);
        let mut remaining = self.history.quote(store.pool(), history, pages);
        if let Some(recurrent) = &self.recurrent {
            let pool = store.recurrent_pool().expect("separate recurrent pool opened from the plan");
            remaining = remaining.saturating_add(recurrent.quote(pool, banks, successors));
        }
        remaining
    }
}

/// One successor bank and one page per history domain for blocked-tail
/// relocation. Buying more bytes cannot repair exhausted logical capacity.
fn next_state_blocks(store: &StateStore) -> (u64, u64) {
    use magnitude_state::{Error, GrowthChoice, RowDemand};
    let mut pages: Vec<_> = store.history_domains().filter_map(|domain| {
        let rows = store.history_page_rows(domain);
        (store.free_rows(domain) < rows
            && store.history_capacity(domain).saturating_sub(store.occupied_rows(domain)) >= rows)
            .then_some(RowDemand { domain, rows })
    }).collect();
    if pages.is_empty() && (!store.has_recurrent_components() || store.available_banks() != 0) {
        return (0, 0);
    }
    let quote = |demands: &[RowDemand]| {
        let blocks = |banks| store.growth_pool_blocks(demands, &[], banks, GrowthChoice::Minimum);
        match blocks(1) {
            Err(Error::BanksExhausted { .. }) => blocks(0),
            answer => answer,
        }
    };
    match quote(&pages) {
        Ok(blocks) => blocks,
        Err(Error::Capacity { .. }) => {
            // Partially occupied pages can exhaust addresses even when
            // referenced rows alone still leave a page of logical space.
            pages.retain(|page| !matches!(quote(std::slice::from_ref(page)), Err(Error::Capacity { .. })));
            quote(&pages).expect("only addressable domains remain")
        }
        Err(error) => panic!("invalid rank state growth: {error}"),
    }
}

/// Per-rank state inside [`ShardedMeshExecutor`].
pub struct ShardedRank {
    pub rank: usize,
    pub cuda_ordinal: Option<u32>,
    pub device: Device,
    charges: Charges,
    definition: Box<ModelDefinition>,
    load_plan: Box<ModelLoadPlan>,
    state_plan: Box<StateResourcePlan>,
    resident: Box<ResidentTarget>,
    attested: Rc<AttestedPrograms>,

    bank: Option<Arc<ExpertBank>>,

    vision: Option<Box<ShardedVisionRuntime>>,
    drafter: Option<Box<ShardedDrafterRuntime>>,

    pub resident_weight_bytes: u64,
    pub vocab_start: u64,
    pub vocab_len: u64,
    pub vocab_sharded: bool,

    has_selection: bool,
    worker: RankWorker,
    growth: RankGrowth,
    state_cache: RankStateCache,
}
/// Configuration for initializing one rank of [`ShardedMeshExecutor`].
pub struct ShardedRankInit {
    pub rank: usize,
    pub device: Device,
    pub definition: ModelDefinition,
    pub load_plan: ModelLoadPlan,
    pub resident: ResidentTarget,
    pub attested: Rc<AttestedPrograms>,
    pub state_plan: StateResourcePlan,
    /// Single-owner resolved readout vocab assignment used for both kernel
    /// preparation (`shard_model_definition`) and `ShardedRank::build_graphs`.
    pub readout_vocab: RankReadoutVocab,
    /// Optional Rank-0 lazy vision encoder runtime (`Some` on rank 0 when the
    /// model has a vision tower, `None` on ranks `> 0` and text-only models).
    pub vision: Option<ShardedVisionRuntime>,
    /// Optional Rank-0 speculative drafter runtime (`Some` on rank 0 when an
    /// admitted `Mtp` / `DFlash` drafter is enabled, `None` on ranks `> 0`).
    pub drafter: Option<ShardedDrafterRuntime>,
}

/// Prefill scheduling policy for `P == 2` Dual TX/RX Copy-Engine prefill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CopyEnginePrefillSchedule {
    /// Preserve the admitted single launch until a comparison covering
    /// both complete rank schedules is available.
    #[default]
    Auto,
    /// Request one launch.
    Unsplit,
    /// Request two equal, nonempty parts when supported.
    TwoMicrobatch,
}

/// Execution and its justification are recorded together. In particular
/// running the admitted launch while a split remains unpriced does not
/// establish that launch as the fastest option.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillDecision {
    NotRun,
    StreamedBank,
    Quarantined,
    NoCopyEngine,
    Ineligible,
    UnequalHalves,
    ProbeRequiresWhole,
    SelectionRequiresWhole,
    ScratchUnavailable,
    UnpricedSplit,
    Unsplit,
    TwoMicrobatch,
}

impl PrefillDecision {
    fn label(self) -> &'static str {
        match self {
            Self::NotRun => "none",
            Self::StreamedBank => "non-pipelined(streamed-bank)",
            Self::Quarantined => "non-pipelined(quarantined)",
            Self::NoCopyEngine => "non-pipelined(no-copy-engine)",
            Self::Ineligible => "non-pipelined(step-ineligible)",
            Self::UnequalHalves => "1xM(no-equal-split)",
            Self::ProbeRequiresWhole => "1xM(router-probe-downgrade)",
            Self::SelectionRequiresWhole => "1xM(selection-downgrade)",
            Self::ScratchUnavailable => "1xM(recurrent-downgrade)",
            Self::UnpricedSplit => "1xM(split-unpriced)",
            Self::Unsplit => "1xM",
            Self::TwoMicrobatch => "2xM/2",
        }
    }
}

impl CopyEnginePrefillSchedule {
    fn resolve(self, rows: u64, probing: bool, selection: bool) -> PrefillDecision {
        if self == Self::Unsplit {
            return PrefillDecision::Unsplit;
        }
        if rows == 0 || !rows.is_multiple_of(2) {
            return PrefillDecision::UnequalHalves;
        }
        if probing {
            return PrefillDecision::ProbeRequiresWhole;
        }
        if selection {
            return PrefillDecision::SelectionRequiresWhole;
        }
        match self {
            Self::Auto => PrefillDecision::UnpricedSplit,
            Self::TwoMicrobatch => PrefillDecision::TwoMicrobatch,
            Self::Unsplit => unreachable!("explicit whole launch resolved above"),
        }
    }
}

#[test]
fn prefill_schedule_requires_evidence_or_an_explicit_split() {
    use CopyEnginePrefillSchedule::{Auto, TwoMicrobatch, Unsplit};
    for rows in [2, 32, 126, 128, 2048, 4096] {
        assert_eq!(Auto.resolve(rows, false, false), PrefillDecision::UnpricedSplit);
        assert_eq!(Unsplit.resolve(rows, false, false), PrefillDecision::Unsplit);
        assert_eq!(TwoMicrobatch.resolve(rows, false, false), PrefillDecision::TwoMicrobatch);
        assert_eq!(TwoMicrobatch.resolve(rows + 1, false, false), PrefillDecision::UnequalHalves);
        assert_eq!(TwoMicrobatch.resolve(rows, false, true), PrefillDecision::SelectionRequiresWhole);
        assert_eq!(TwoMicrobatch.resolve(rows, true, false), PrefillDecision::ProbeRequiresWhole);
    }
}

/// Test-only fault injection for 2-microbatch pipelined prefill lifecycle tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PipelinedPrefillFault {
    /// Fail rank 1 after rank 0 has already issued GPU work (either cleanly
    /// fenced `unfenced: false` or unfenced/uncertain `unfenced: true`).
    AfterFirstRankIssue { unfenced: bool },
    /// Simulate a stream synchronization failure during `pipelined_all_reduce_drain`.
    OnDrain,
    /// Fail rank 1 during all-row readout at `(bank_b, row_idx)` after rank 0
    /// has already submitted its readout for that row.
    AllRowReadoutAfterFirstRankIssue {
        bank_b: bool,
        row_idx: usize,
        unfenced: bool,
    },
}

/// Advance/readout mode for [`ShardedMeshExecutor::step_internal`].
#[derive(Clone, Copy, Debug)]
enum StepAdvanceMode {
    /// Ordinary prefill/decode: commit all `tokens.len()` rows and return 1-row
    /// [`MeshStepOutput`].
    CommitAll,
    /// Speculative verify or feature-capturing forward: prepare `(committed, acceptable)`
    /// rows, return `out_rows` per-row logits/argmax + optional Rank-0 features,
    /// and leave [`MeshVerifyAdvance`] uncommitted for the caller.
    Verify {
        committed: usize,
        acceptable: usize,
        out_rows: usize,
        capture_features: bool,
    },
}

enum StepInternalOutput {
    Committed(MeshSequenceState, MeshStepOutput),
    Verify(MeshVerifyAdvance, MeshVerifyOutput),
}

pub struct ShardedMeshExecutor {
    pub(super) device_group: std::mem::ManuallyDrop<DeviceGroup>,
    shard_plan: MeshShardPlan,
    mesh_state: std::mem::ManuallyDrop<MeshStateStore>,
    ranks: std::mem::ManuallyDrop<Vec<ShardedRank>>,
    /// `true` iff ANY rank has a streamed `ExpertBank` attached, computed once
    /// at load time to gate Copy-Engine prefill and `step_tokens_all_row_logits`.
    has_any_streamed_bank: bool,
    /// Reserved for all ranks before dispatch, including failed attempts.
    next_step_generation: u64,
    /// Count of streamed-bank steps that executed through `StepRoute::Grouped`
    /// (`rows > VERIFY_ROWS`, `Split::Front / Fill / Pass / Combine`).
    streamed_grouped_steps: u64,
    /// Count of streamed-bank calls that entered the transactional decode-tail
    /// chunker (`decode_rows < rows <= VERIFY_ROWS`, `StepRoute::Decode`).
    streamed_decode_tail_steps: u64,
    /// Maximum `NGramHash::context` required across all `Operator::NGramInput`
    /// layers in this model (`0` when the model has no `NGramInput` layers).
    ngram_max_context: usize,

    hidden: u64,
    vocab: u64,
    max_seq_len: usize,
    /// Incomplete retirement of any device work makes the entire mesh unusable.
    quarantined: bool,
    /// One-shot failure exercised on the rank that owns the affected resource.
    rank_fault: Option<(usize, RankFault)>,
    /// Test-only: one-shot direct-fallback failure injection `(rank, after_ops)`
    /// right after issuing `after_ops` CUDA external ops in direct mode.
    fail_next_direct_after_external_ops: Option<(usize, usize)>,
    /// Test-only: one-shot fault injection for `step_pipelined_prefill`.
    fail_next_pipelined_fault: Option<PipelinedPrefillFault>,
    /// Prefill scheduling policy for `P == 2` Dual TX/RX Copy-Engine prefill.
    copy_engine_prefill_schedule: CopyEnginePrefillSchedule,
    /// Exact prefill schedule realized by the most recent forward step.
    last_prefill: PrefillDecision,
    /// Optional opt-in router diagnostic hook (`None` = zero overhead).
    router_probe: Option<RouterProbeConfig>,
    /// Per-layer router captures from the most recent probed step.
    last_router_captures: Vec<LayerRouterCapture>,
    /// Calibration-aware collective [`GroupLinkCurveBound`]
    /// governing collective transport/algorithm selection and analytical
    /// `StepQuote` pricing for this multi-GPU mesh (`LocalSingleRank` when
    /// `P == 1`, `Uncalibrated` until calibrated from measured
    /// [`PairwiseLinks`], or `Calibrated`).
    pub(super) link_curve_bound: GroupLinkCurveBound,
    /// Cached device discovery catalog for cheap live status reads during
    /// `poll_streamed_banks` and `observe_memory`.
    devices_catalog: std::sync::OnceLock<Option<Arc<seismic::Devices>>>,
    /// Per-rank exponential backoff `(until, streak)` after a live bank growth
    /// refusal so repeated refusals never sawtooth.
    rank_growth_backoff: Vec<Option<(std::time::Instant, u32)>>,
    /// Thread ownership guards for every rank's `DeviceLedgers` (`Changes::own`),
    /// held across post-seal bank settling, host backing, serving-time memory
    /// observation/reclaim, and `Drop` teardown (dropped after `ranks`,
    /// `mesh_state`, and `device_group`).
    _ledger_owners: Vec<crate::memory::ledger::Owner>,
}

impl Drop for ShardedMeshExecutor {
    fn drop(&mut self) {
        if self.quarantined {
            // Keep uncertain device allocations and leases until process
            // teardown. All submitted jobs have already returned to the
            // coordinator, so idle submission threads can be released.
            for rank in self.ranks.iter_mut() {
                rank.worker.shutdown();
            }
            return;
        }
        // SAFETY: `self.quarantined` is false and Drop runs at most once; drop
        // in reverse field order (ranks -> mesh_state -> device_group).
        unsafe {
            std::mem::ManuallyDrop::drop(&mut self.ranks);
            std::mem::ManuallyDrop::drop(&mut self.mesh_state);
            std::mem::ManuallyDrop::drop(&mut self.device_group);
        }
    }
}

fn build_state_store_from_plan(
    device: &Device,
    store_plan: &crate::StateStorePlan,
) -> Result<magnitude_state::StoreBindings, String> {
    let charges = Charges::tally(device);
    let pool_charges = PoolCharges::one(&charges);
    let allocations = device.native_allocations();
    // Single-owner materialization of `store_plan`: open each pool at the
    // planned granule and the device's native block size (matching `P = 1`
    // `DeviceLedgers::open_state_pools_at`), then delegate `StateStore::new`
    // and full allocation-trace verification to `StateStorePlan::allocate`.
    // Because `store_plan` owns `context_rows`, `max_advance`, `history`
    // (including `Shared` at 0 logical rows), `domains`, and `granule`,
    // `page_bytes <= granule`, `slab_rows`, and `history.rows` match by
    // construction across every domain kind and KV codec.
    let granule = store_plan.granule;
    let history_block = seismic::block_bytes(seismic::BlockSizing {
        granule,
        allocations,
    })
    .map_err(|e| format!("size KV pool block: {e:?}"))?;
    let history_pool = Pool::open(
        &pool_charges,
        Contract::DeviceOnly,
        granule,
        history_block.bytes,
    )
    .map_err(|e| format!("open KV pool: {e}"))?;
    let recurrent_pool = match store_plan.recurrent_granule {
        Some(rec_granule) => {
            let rec_block = seismic::block_bytes(seismic::BlockSizing {
                granule: rec_granule,
                allocations,
            })
            .map_err(|e| format!("size recurrent pool block: {e:?}"))?;
            Some(
                Pool::open(
                    &pool_charges,
                    Contract::DeviceOnly,
                    rec_granule,
                    rec_block.bytes,
                )
                .map_err(|e| format!("open recurrent pool: {e}"))?,
            )
        }
        None => None,
    };
    let pools = StatePools {
        history: history_pool,
        recurrent: recurrent_pool,
    };
    store_plan
        .allocate(&charges, pools)
        .map_err(|e| format!("create StateStore: {e}"))
}

/// Clamp every rank's `state_plan` `BankCapacity` down to the element-wise
/// minimum across all `P` ranks so asymmetric or `shared_owner` ranks satisfy
/// `MeshStateStore::new`'s cross-rank `BankCapacity` equality invariant.
fn clamp_state_plan_bank_capacities<'a>(
    mut plans: Vec<(usize, &'a mut StateResourcePlan)>,
) -> Result<(), String> {
    let Some(min_capacity) = plans
        .iter()
        .map(|(_, plan)| plan.target_state().bank_capacity)
        .reduce(|acc, c| magnitude_state::BankCapacity {
            active: acc.active.min(c.active),
            in_flight: acc.in_flight.min(c.in_flight),
            retained: acc.retained.min(c.retained),
        })
    else {
        return Ok(());
    };
    for (rank, plan) in plans.iter_mut() {
        let before = plan.target_state().bank_capacity;
        plan.clamp_bank_capacity(min_capacity)?;
        if before != min_capacity {
            tracing::info!(
                rank = *rank,
                ?before,
                after = ?min_capacity,
                "clamped sharded rank BankCapacity to cross-rank minimum"
            );
        }
    }
    Ok(())
}

fn clamp_sharded_rank_bank_capacities(rank_inits: &mut [ShardedRankInit]) -> Result<(), String> {
    let plans = rank_inits
        .iter_mut()
        .map(|init| (init.rank, &mut init.state_plan))
        .collect();
    clamp_state_plan_bank_capacities(plans)
}

/// Clamp every rank's `target_state` stored history domain capacities down to
/// the element-wise cross-rank minimum so asymmetric KV-head splits,
/// heterogeneous per-rank KV budgets, and rank-0 drafter/vision heads satisfy
/// `MeshStateStore::new`'s cross-rank logical-capacity equality invariant.
fn clamp_state_plan_history_rows(
    mut plans: Vec<(usize, &mut StateResourcePlan)>,
) -> Result<(), String> {
    let Some((_, first)) = plans.first() else {
        return Ok(());
    };
    let domain_count = first.target_state().domains.len();
    let mut min_rows: Vec<usize> = first
        .target_state()
        .domains
        .iter()
        .map(|d| d.rows)
        .collect();
    for (rank, plan) in plans.iter().skip(1) {
        let domains = &plan.target_state().domains;
        if domains.len() != domain_count {
            return Err(format!(
                "rank {rank} has {} stored history domains where rank 0 has {domain_count}",
                domains.len(),
            ));
        }
        for (min_slot, domain) in min_rows.iter_mut().zip(domains) {
            *min_slot = (*min_slot).min(domain.rows);
        }
    }
    for (rank, plan) in plans.iter_mut() {
        let before: Vec<usize> = plan.target_state().domains.iter().map(|d| d.rows).collect();
        plan.clamp_history_rows(&min_rows)?;
        if before != min_rows {
            tracing::info!(
                rank = *rank,
                ?before,
                after = ?min_rows,
                "clamped sharded rank history domain logical rows to cross-rank minimum"
            );
        }
    }
    Ok(())
}

fn clamp_sharded_rank_history_rows(rank_inits: &mut [ShardedRankInit]) -> Result<(), String> {
    let plans = rank_inits
        .iter_mut()
        .map(|init| (init.rank, &mut init.state_plan))
        .collect();
    clamp_state_plan_history_rows(plans)
}

fn build_state_store_for_rank(
    device: &Device,
    state_plan: &StateResourcePlan,
) -> Result<magnitude_state::StoreBindings, String> {
    build_state_store_from_plan(device, state_plan.target_state())
}

/// Per-rank `lm_head` readout assignment decoupled from physical weight storage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RankReadoutVocab {
    pub vocab_start: u64,
    pub vocab_len: u64,
    pub vocab_sharded: bool,
    pub slice_output_weight_view: bool,
}

/// Resolve per-rank `lm_head` readout vocab ranges decoupled from physical
/// weight storage slicing (`AxisSlice::Full` vs `AxisSlice::Rows`).
///
/// Validates that `output.weight` across all ranks is either:
/// - all `AxisSlice::Full` with identical non-zero `physical_vocab` (e.g. tied
///   embeddings or `full_model_resident` / `full_model_overlap_funded`):
///   clamps `shard_plan` to `physical_vocab`, and for `P >= 2` with
///   `physical_vocab >= 64` enables zero-copy compute sharding across all ranks
///   whenever at least 2 ranks have non-empty shards contiguously covering
///   `0..physical_vocab` and `can_slice(rank, start, end)` succeeds on every
///   active rank. Otherwise falls back uniformly across all ranks to rank-0-only
///   full readout (preserving `P == 1` behavior identically).
/// - all `AxisSlice::Rows { start, len }` with `len == shape[0]` forming a
///   contiguous, non-overlapping partition covering `0..physical_vocab`
///   (`physical_vocab > 0`): uses each rank's physical slice directly
///   (`slice_output_weight_view = false`) and clamps `shard_plan` to
///   `physical_vocab`.
///
/// Any malformed partition (mixed `Full` + `Rows`, non-`Rows` slice, gap,
/// overlap, extent mismatch, or zero total vocab) returns an explicit `Err`.
pub fn resolve_readout_vocab(
    shard_plan: &mut MeshShardPlan,
    output_plans: &[&crate::planning::WeightPlan],
    can_slice: impl Fn(usize, u64, u64) -> bool,
) -> Result<(u64, Vec<RankReadoutVocab>), String> {
    let p = output_plans.len();
    if p == 0 || shard_plan.rank_count() != p {
        return Err(format!(
            "resolve_readout_vocab rank count mismatch: output_plans={p}, shard_plan={}",
            shard_plan.rank_count()
        ));
    }

    let all_full = output_plans.iter().all(|w| w.slice.is_full());
    if all_full {
        let physical_vocab = output_plans[0].shape[0];
        if physical_vocab == 0 {
            return Err("full output.weight has 0 rows".into());
        }
        for (r, w) in output_plans.iter().enumerate() {
            if w.shape[0] != physical_vocab {
                return Err(format!(
                    "rank {r} full output.weight rows {} != rank 0 rows {physical_vocab}",
                    w.shape[0]
                ));
            }
        }
        shard_plan.clamp_vocab(physical_vocab);

        if p == 1 {
            return Ok((
                physical_vocab,
                vec![RankReadoutVocab {
                    vocab_start: 0,
                    vocab_len: physical_vocab,
                    vocab_sharded: false,
                    slice_output_weight_view: false,
                }],
            ));
        }

        const MIN_COMPUTE_SHARDED_VOCAB: u64 = 64;
        if physical_vocab < MIN_COMPUTE_SHARDED_VOCAB {
            return Err(format!(
                "invalid multi-rank vocab shard plan: physical_vocab {physical_vocab} < minimum {MIN_COMPUTE_SHARDED_VOCAB} for {p} ranks"
            ));
        }

        let mut cursor = 0u64;
        let mut active_ranks = 0usize;
        for (r, rank_plan) in shard_plan.ranks.iter().enumerate() {
            let range = rank_plan.vocab.range;
            if range.start != cursor || range.end < range.start || range.end > physical_vocab {
                return Err(format!(
                    "invalid vocab shard range on rank {r}: {:?} (expected start {cursor}, physical_vocab {physical_vocab})",
                    range
                ));
            }
            cursor = range.end;
            let len = range.len();
            if len > 0 {
                if !range
                    .start
                    .is_multiple_of(magnitude_cost_model::VOCAB_BITMASK_ALIGN)
                {
                    return Err(format!(
                        "rank {r} vocab shard start {} is not aligned to {}",
                        range.start,
                        magnitude_cost_model::VOCAB_BITMASK_ALIGN
                    ));
                }
                if !can_slice(r, range.start, range.end) {
                    return Err(format!(
                        "rank {r} output.weight cannot slice leading rows {}..{}",
                        range.start, range.end
                    ));
                }
                active_ranks += 1;
            }
        }
        if cursor != physical_vocab || active_ranks < 2 {
            return Err(format!(
                "invalid multi-rank vocab shard plan: covered {cursor}/{physical_vocab} rows across {active_ranks} active ranks"
            ));
        }

        let assignments = shard_plan
            .ranks
            .iter()
            .map(|rank_plan| {
                let range = rank_plan.vocab.range;
                let len = range.len();
                RankReadoutVocab {
                    vocab_start: range.start,
                    vocab_len: len,
                    vocab_sharded: true,
                    slice_output_weight_view: len > 0 && len < physical_vocab,
                }
            })
            .collect();
        return Ok((physical_vocab, assignments));
    }

    // Rank 0 retains `AxisSlice::Full` (e.g. a rank-0 drafter sharing
    // `Target::Output` over the full vocabulary) while ranks `1..P` hold
    // physically row-sliced `AxisSlice::Rows { start, len }` forming a
    // contiguous partition of `[r0_len..physical_vocab)`. Rank 0 slices its
    // leading `[0..r0_len)` view zero-copy for target readout (or falls back
    // to rank-0-only full readout if `can_slice(0, 0, r0_len)` is false).
    if p >= 2 && output_plans[0].slice.is_full() {
        let physical_vocab = output_plans[0].shape[0];
        if physical_vocab == 0 {
            return Err("rank 0 full output.weight has 0 rows".into());
        }
        let mut tail_ranges: Vec<(u64, u64)> = Vec::with_capacity(p - 1);
        for (r, w) in output_plans.iter().enumerate().skip(1) {
            let crate::mesh::AxisSlice::Rows { start, len } = w.slice else {
                return Err(format!(
                    "rank {r} output.weight has invalid slice {:?} in rank-0-full row-sharded readout (expected AxisSlice::Rows on ranks 1..{p})",
                    w.slice
                ));
            };
            if w.shape[0] != len {
                return Err(format!(
                    "rank {r} output.weight rows {} != AxisSlice::Rows len {len}",
                    w.shape[0]
                ));
            }
            tail_ranges.push((start, len));
        }
        let r0_len = tail_ranges[0].0;
        if r0_len > physical_vocab {
            return Err(format!(
                "rank 1 output.weight slice start {r0_len} exceeds rank 0 full output.weight rows {physical_vocab}"
            ));
        }
        let mut cursor = r0_len;
        let mut active_ranks = usize::from(r0_len > 0);
        for (offset, &(start, len)) in tail_ranges.iter().enumerate() {
            let r = offset + 1;
            if start != cursor {
                return Err(format!(
                    "rank {r} output.weight slice [{start}..{}) breaks contiguous partition at {cursor}",
                    start.saturating_add(len)
                ));
            }
            cursor = cursor.checked_add(len).ok_or_else(|| {
                format!("rank {r} output.weight slice [{start}..+{len}) overflowed u64")
            })?;
            if len > 0 {
                active_ranks += 1;
            }
        }
        if cursor != physical_vocab {
            return Err(format!(
                "rank 0 full output.weight rows {physical_vocab} != partitioned vocab {cursor}"
            ));
        }
        shard_plan.clamp_vocab(physical_vocab);
        let needs_r0_view_slice = r0_len > 0 && r0_len < physical_vocab;
        if needs_r0_view_slice && !can_slice(0, 0, r0_len) {
            let mut out = Vec::with_capacity(p);
            for r in 0..p {
                out.push(RankReadoutVocab {
                    vocab_start: 0,
                    vocab_len: if r == 0 { physical_vocab } else { 0 },
                    vocab_sharded: false,
                    slice_output_weight_view: false,
                });
            }
            return Ok((physical_vocab, out));
        }
        let vocab_sharded = active_ranks >= 2;
        let mut assignments = Vec::with_capacity(p);
        assignments.push(RankReadoutVocab {
            vocab_start: 0,
            vocab_len: r0_len,
            vocab_sharded,
            slice_output_weight_view: needs_r0_view_slice,
        });
        for (vocab_start, vocab_len) in tail_ranges {
            assignments.push(RankReadoutVocab {
                vocab_start,
                vocab_len,
                vocab_sharded,
                slice_output_weight_view: false,
            });
        }
        return Ok((physical_vocab, assignments));
    }

    // Physically row-sliced output.weight across ranks: every rank MUST hold
    // `AxisSlice::Rows { start, len }` with `len == shape[0]`, forming a
    // contiguous, non-overlapping partition covering `0..physical_vocab`.
    let mut cursor = 0u64;
    let mut active_ranks = 0usize;
    let mut raw_ranges: Vec<(u64, u64)> = Vec::with_capacity(p);
    for (r, w) in output_plans.iter().enumerate() {
        let crate::mesh::AxisSlice::Rows { start, len } = w.slice else {
            return Err(format!(
                "rank {r} output.weight has invalid slice {:?} in row-sharded readout (expected AxisSlice::Rows on all ranks or AxisSlice::Full on all ranks)",
                w.slice
            ));
        };
        if w.shape[0] != len {
            return Err(format!(
                "rank {r} output.weight rows {} != AxisSlice::Rows len {len}",
                w.shape[0]
            ));
        }
        if start != cursor {
            return Err(format!(
                "rank {r} output.weight slice [{start}..{}) breaks contiguous partition at {cursor}",
                start.saturating_add(len)
            ));
        }
        cursor = cursor.checked_add(len).ok_or_else(|| {
            format!("rank {r} output.weight slice [{start}..+{len}) overflowed u64")
        })?;
        if len > 0 {
            active_ranks += 1;
        }
        raw_ranges.push((start, len));
    }
    let physical_vocab = cursor;
    if physical_vocab == 0 {
        return Err("row-sharded output.weight has 0 total rows across all ranks".into());
    }
    shard_plan.clamp_vocab(physical_vocab);
    let vocab_sharded = active_ranks >= 2;
    let assignments = raw_ranges
        .into_iter()
        .map(|(vocab_start, vocab_len)| RankReadoutVocab {
            vocab_start,
            vocab_len,
            vocab_sharded,
            slice_output_weight_view: false,
        })
        .collect();
    Ok((physical_vocab, assignments))
}

/// Resolved per-rank sharding flags derived from [`MeshShardPlan`] and bank
/// residency state. Rejects `ExpertOwned` combined with a streamed expert bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RankShardingFlags {
    pub rank: usize,
    pub world_size: usize,
    pub attention_sharded: bool,
    pub dense_ffn_sharded: bool,
    pub expert_sharded: bool,
    pub owned_experts: Option<(u64, u64)>,
    pub streamed_bank_ep: bool,
    pub recurrent_sharded: bool,
}

impl RankShardingFlags {
    // Both convolutions publish long-lived history. A rank-local partial
    // cannot replace the ordered projection that feeds either window.
    pub(crate) fn unsupported_stack_fold(&self, decoder: &magnitude_family_contracts::Decoder) -> Option<&'static str> {
        if !matches!(decoder.residual, ResidualForm::BlockAttention { .. }) {
            return None;
        }
        if self.attention_sharded {
            Some("BlockAttentionNeedsCompleteHeadsBeforeOutputProjection")
        } else if self.expert_sharded {
            Some("BlockAttentionNeedsOrderedExpertOutputsBeforePostConvolution")
        } else {
            None
        }
    }

    /// Capture placement at the same point as slicing the physical weights.
    /// The expert bank may be sized later, but ownership is fixed already.
    pub(crate) fn for_rank(rank: usize, shard_plan: &MeshShardPlan) -> Self {
        let rank_plan = &shard_plan.ranks[rank];
        let streamed_bank_ep = rank_plan.expert.as_ref().is_some_and(|e| e.streamed_bank);
        let attention_sharded = !rank_plan.full_model_resident
            && rank_plan.attention.q_heads.len() < shard_plan.total_q_heads;
        let dense_ffn_sharded = !rank_plan.full_model_resident
            && rank_plan.ffn.resident.len() < shard_plan.total_ffn_intermediate;
        let expert_sharded = (!rank_plan.full_model_resident || streamed_bank_ep)
            && rank_plan
                .expert
                .as_ref()
                .is_some_and(crate::mesh::ExpertShard::is_sharded);
        let owned_experts = (!rank_plan.full_model_resident || streamed_bank_ep)
            .then(|| {
                rank_plan
                    .expert
                    .as_ref()
                    .and_then(|e| e.owned_experts.map(|r| (r.start, r.end)))
            })
            .flatten();
        let recurrent_sharded = !rank_plan.full_model_resident
            && rank_plan
                .recurrent
                .values()
                .any(crate::mesh::RecurrentShard::is_sharded);
        Self {
            rank,
            world_size: shard_plan.rank_count(),
            attention_sharded,
            dense_ffn_sharded,
            expert_sharded,
            owned_experts,
            streamed_bank_ep,
            recurrent_sharded,
        }
    }
}

impl MeshShardPlan {
    /// Count the actual partials of a logical decoder step, including both
    /// contributions of a parallel FFN. A rank missing an ordered site would
    /// leave its peers waiting, so exclude such layouts before ranking.
    pub fn decoder_sum_count(&self, definition: &ModelDefinition) -> Result<usize, String> {
        let flags = RankShardingFlags::for_rank(0, self);
        if let Some(reason) = flags.unsupported_stack_fold(&definition.decoder) {
            return Err(reason.into());
        }
        for rank in 1..self.rank_count() {
            let other = RankShardingFlags::for_rank(rank, self);
            if flags.attention_sharded != other.attention_sharded
                || flags.dense_ffn_sharded != other.dense_ffn_sharded
                || flags.expert_sharded != other.expert_sharded
                || flags.recurrent_sharded != other.recurrent_sharded
            {
                return Err(format!("rank {rank} disagrees on decoder reduction participation"));
            }
        }
        Ok(flags.decoder_sum_count(&definition.decoder))
    }
}

impl RankShardingFlags {
    pub(crate) fn decoder_sum_count(&self, decoder: &magnitude_family_contracts::Decoder) -> usize {
        fn count(flags: &RankShardingFlags, op: &Operator) -> usize {
            match op {
                Operator::Attention(_) => usize::from(flags.attention_sharded),
                Operator::GatedDelta(_) => usize::from(flags.recurrent_sharded),
                Operator::DenseFfn(_) => usize::from(flags.dense_ffn_sharded),
                Operator::RoutedFfn(_) => usize::from(flags.expert_sharded),
                Operator::Parallel(branches) => branches.iter().map(|b| count(flags, &b.op)).sum(),
                _ => 0,
            }
        }
        decoder.blocks.iter().flat_map(|block| &block.sublayers)
            .map(|layer| count(self, &layer.op)).sum()
    }
}

fn resolve_rank_sharding_flags(
    rank: usize,
    shard_plan: &MeshShardPlan,
    has_resident_bank: bool,
    has_planned_bank: bool,
) -> Result<RankShardingFlags, String> {
    let flags = RankShardingFlags::for_rank(rank, shard_plan);
    let RankShardingFlags {
        streamed_bank_ep,
        owned_experts,
        ..
    } = flags;
    let has_bank = has_resident_bank || has_planned_bank;
    if !streamed_bank_ep && owned_experts.is_some() && has_bank {
        return Err(format!(
            "rank {rank}: ExpertOwned placement is resident-only and incompatible with streamed expert banks"
        ));
    }
    if streamed_bank_ep && !has_bank {
        return Err(format!(
            "rank {rank}: streamed_bank ExpertShard requires a streamed expert bank"
        ));
    }
    if streamed_bank_ep && owned_experts.is_none() && shard_plan.rank_count() >= 2 {
        return Err(format!(
            "rank {rank}: streamed_bank ExpertShard with P >= 2 requires disjoint owned_experts"
        ));
    }
    Ok(flags)
}

impl ShardedRank {
    pub(super) fn program(&self) -> std::sync::MutexGuard<'_, DecoderProgram> {
        self.worker.program()
    }

    #[inline(never)]
    fn load(
        init: Box<ShardedRankInit>,
        shard_plan: &MeshShardPlan,
        readout_vocab: RankReadoutVocab,
        registry: Arc<GenerationRegistry<CompiledRowPlan>>,
    ) -> Result<Self, String> {
        let ShardedRankInit {
            rank,
            device,
            definition,
            load_plan,
            resident,
            attested,
            state_plan,
            readout_vocab: _,
            vision,
            drafter,
        } = *init;
        let definition = Box::new(definition);
        let load_plan = Box::new(load_plan);
        let state_plan = Box::new(state_plan);
        let resident = Box::new(resident);

        let charges = match resident.ledgers.as_ref() {
            Some(l) => l.growing_charges(&device, crate::memory::ledger::CommittedKind::Component),
            None => Charges::tally(&device),
        };
        let demands = load_plan.weight_demands()
            .map_err(|e| format!("compute sharded weight demands: {e}"))?;
        let resident_weight_bytes = demands[0].device;

        let shard = resolve_rank_sharding_flags(
            rank,
            shard_plan,
            resident.bank.is_some(),
            load_plan.expert_bank().is_some(),
        )?;
        let bank = resident.bank.clone();
        if let Some(bank) = &bank {
            bank.configure_owned_experts(
                shard
                    .streamed_bank_ep
                    .then_some(shard.owned_experts)
                    .flatten(),
            )
            .map_err(|e| format!("rank {rank} configure_owned_experts: {e}"))?;
        }
        let (catalog, target) = attested.take_target()?;
        if target.shard() != Some(shard) {
            return Err(format!(
                "rank {rank}: attested target placement disagrees with mesh"
            ));
        }
        let geometry = definition.decoder.clone();
        let mut program = match &resident.ledgers {
            // Only row scratch and output leases go to Scratch. Permanently
            // bound rotary/ngram constants belong to the component.
            Some(ledgers) => DecoderProgram::new(
                &charges, ledgers, catalog, &resident, geometry, target,
                (*state_plan).clone(), DeviceId(rank as u32),
            ),
            None => DecoderProgram::from_resident_with_charges(
                &charges, catalog, &resident, geometry, target,
                Some((*state_plan).clone()), DeviceId(rank as u32),
            ),
        }.map_err(|err| format!("bind decoder on rank {rank}: {err}"))?;
        program.bind_rank_registry(registry);
        program.bind_readout_shard(readout_vocab)?;
        let growth = RankGrowth::new(
            &device, resident.ledgers.as_ref(), &program, &load_plan,
            drafter.as_ref(), vision.as_ref(), bank.as_ref().map(|_| state_plan.as_ref()), demands,
        ).map_err(|error| format!("rank {rank} growth projection: {error}"))?;
        let has_selection = definition.decoder.blocks.iter().any(|block| {
            block.sublayers.iter().any(|sub| match &sub.op {
                Operator::Attention(attn) => {
                    attention::selection_shape(attn, definition.decoder.context_limit).is_some()
                }
                _ => false,
            })
        });

        Ok(Self {
            rank,
            cuda_ordinal: device.cuda_ordinal(),
            device,
            charges,
            definition,
            load_plan,
            state_plan,
            resident,
            attested,
            bank,
            vision: vision.map(Box::new),
            drafter: drafter.map(Box::new),
            resident_weight_bytes,
            has_selection,
            worker: RankWorker::spawn(rank, program)?,
            growth,
            vocab_start: readout_vocab.vocab_start,
            vocab_len: readout_vocab.vocab_len,
            vocab_sharded: readout_vocab.vocab_sharded,
            state_cache: RankStateCache::default(),
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamedChunkMode {
    /// Committed prefill / plain step: rows in `(decode_rows, VERIFY_ROWS]`
    /// take `StepRoute::Decode` and chunk at `decode_rows`; rows `> VERIFY_ROWS`
    /// run `StepRoute::Grouped`.
    Prefill,
    /// Verification / all-row-logit step: rows in `(decode_rows, VERIFY_ROWS]`
    /// always chunk at `decode_rows`, and speculative verify (`acceptable > 0`)
    /// stays capped at `decode_rows` even above `VERIFY_ROWS`.
    Verify { acceptable: usize },
}

/// Single shared policy governing streamed-bank row chunking across BOTH
/// `Prefill` and `Verify` (`step_verify` and `step_tokens_all_row_logits`).
fn max_streamed_rows_for(
    tokens_len: usize,
    min_bank_decode_rows: Option<usize>,
    mode: StreamedChunkMode,
) -> Option<usize> {
    let verify_rows = magnitude_kernels::entries::constants::VERIFY_ROWS as usize;
    let grouped_eligible = matches!(
        mode,
        StreamedChunkMode::Prefill | StreamedChunkMode::Verify { acceptable: 0 }
    );
    if grouped_eligible && tokens_len > verify_rows {
        return None;
    }
    let cap = min_bank_decode_rows?.min(verify_rows);
    if cap > 0 && tokens_len > cap {
        Some(cap)
    } else {
        None
    }
}

/// Validate whole-call inputs (`tokens`, optional `coords`, and `max_seq_len`)
/// BEFORE any chunking, KV provision, or device submission.
fn validate_step_inputs(
    position: usize,
    max_seq_len: usize,
    tokens: &[i32],
    coords: Option<&[[i32; 3]]>,
) -> Result<(), String> {
    if tokens.is_empty() {
        return Err("step_tokens requires at least one token".into());
    }
    if let Some(c) = coords {
        if c.len() != tokens.len() {
            return Err(format!(
                "coordinate count {} does not match token count {}",
                c.len(),
                tokens.len()
            ));
        }
    }
    if position + tokens.len() > max_seq_len {
        return Err(format!(
            "sequence length {} exceeds max_seq_len {max_seq_len}",
            position + tokens.len()
        ));
    }
    Ok(())
}

/// Relocate any blocked partial KV tail pages on a forked `work_seq` using
/// native device-to-device `submit_fill_copies` so `work_seq` can grow
/// independently without mutating the original `seq`.
#[allow(clippy::result_large_err)]
fn relocate_mesh_blocked_tails(
    mesh_state: &mut MeshStateStore,
    devices: &[&Device],
    mut work_seq: MeshSequenceState,
) -> Result<MeshSequenceState, (MeshSequenceState, String)> {
    let reloc_demands = work_seq.relocation_demands();
    if reloc_demands.is_empty() {
        return Ok(work_seq);
    }
    if let Err(e) = mesh_state.provision(&reloc_demands, 0) {
        return Err((work_seq, format!("mesh tail relocation provision: {e}")));
    }
    for domain in work_seq.blocked_tails() {
        let relocation = match magnitude_state::MeshOwnedTailRelocation::prepare(work_seq, domain) {
            Ok(reloc) => reloc,
            Err((seq_back, e)) => {
                return Err((seq_back, format!("mesh tail relocation prepare: {e}")));
            }
        };
        let copy_res: Result<(), String> = (|| {
            for (r_idx, device) in devices.iter().enumerate() {
                let copy = relocation.copy(r_idx);
                let slab_rows = copy.slab_rows() as usize;
                let planes = copy.planes();
                let mut pairs: Vec<(Tensor, Tensor)> = Vec::new();
                for plane_copy in copy.copies() {
                    let plane = &planes[plane_copy.plane_index];
                    let n = plane_copy.from.len();
                    let mut i = 0usize;
                    while i < n {
                        let f0 = plane_copy.from[i];
                        let t0 = plane_copy.to[i];
                        let f_slab = f0 / slab_rows;
                        let t_slab = t0 / slab_rows;
                        let mut len = 1usize;
                        while i + len < n
                            && plane_copy.from[i + len] == f0 + len
                            && plane_copy.to[i + len] == t0 + len
                            && (f0 + len) / slab_rows == f_slab
                            && (t0 + len) / slab_rows == t_slab
                        {
                            len += 1;
                        }
                        let src = plane
                            .physical_slab_slice(f0 as u64, (f0 + len) as u64)
                            .map_err(|e| format!("rank {r_idx} tail relocation src slice: {e}"))?;
                        let dst = plane
                            .physical_slab_slice(t0 as u64, (t0 + len) as u64)
                            .map_err(|e| format!("rank {r_idx} tail relocation dst slice: {e}"))?;
                        pairs.push((src, dst));
                        i += len;
                    }
                }
                if !pairs.is_empty() {
                    let runs: Vec<seismic::TransferRun<'_>> = pairs
                        .iter()
                        .map(|(src, dst)| seismic::TransferRun {
                            source: src,
                            source_offset: 0,
                            destination: dst,
                            destination_offset: 0,
                            bytes: src.byte_len(),
                        })
                        .collect();
                    let comp = device
                        .submit_fill_copies(&runs)
                        .map_err(|e| format!("rank {r_idx} tail relocation submit: {e}"))?;
                    comp.wait()
                        .map_err(|e| format!("rank {r_idx} tail relocation wait: {e}"))?;
                }
            }
            Ok(())
        })();
        match copy_res {
            Ok(()) => {
                work_seq = relocation.commit();
            }
            Err(e) => {
                let seq_back = relocation.abort();
                return Err((seq_back, e));
            }
        }
    }
    Ok(work_seq)
}

/// Execute a multi-chunk step transactionally on a forked working sequence:
/// - Whole-call success: drops original `seq` (releasing its claims),
///   aggregates timings across all chunks against outer `t0`, and returns
///   `(work_seq, final_output)`.
/// - Any chunk failure: drops `work_seq` and checkpoint, and returns
///   `Err((seq, err))` with the original `seq` 100% untouched.
#[allow(clippy::result_large_err, clippy::too_many_arguments)]
fn run_transactional_chunks<C, F>(
    ctx: &mut C,
    t0: Instant,
    seq: MeshSequenceState,
    tokens: &[i32],
    coords: Option<&[[i32; 3]]>,
    chunks: &[std::ops::Range<usize>],
    collect_full_logits: bool,
    prepare_work_seq: impl FnOnce(
        &mut C,
        MeshSequenceState,
    ) -> Result<MeshSequenceState, (MeshSequenceState, String)>,
    mut run_chunk: F,
) -> Result<(MeshSequenceState, MeshStepOutput), (MeshSequenceState, String)>
where
    F: FnMut(
        &mut C,
        MeshSequenceState,
        std::ops::Range<usize>,
        &[i32],
        Option<&[[i32; 3]]>,
        bool,
    ) -> Result<(MeshSequenceState, MeshStepOutput), (MeshSequenceState, String)>,
{
    let (tx, forked) = seq.begin_transaction();
    let mut cur_seq = match prepare_work_seq(ctx, forked) {
        Ok(s) => s,
        Err((failed_work_seq, err)) => {
            return Err((tx.abort(failed_work_seq), err));
        }
    };
    let mut agg_timing = MeshStepTiming::default();
    let mut last_out: Option<MeshStepOutput> = None;
    let total_chunks = chunks.len();
    for (chunk_idx, range) in chunks.iter().cloned().enumerate() {
        let is_last = chunk_idx + 1 == total_chunks;
        let chunk_coords = coords.map(|c| &c[range.clone()]);
        match run_chunk(
            ctx,
            cur_seq,
            range.clone(),
            &tokens[range],
            chunk_coords,
            collect_full_logits && is_last,
        ) {
            Ok((next_seq, out)) => {
                agg_timing.accumulate_chunk(out.timing);
                cur_seq = next_seq;
                last_out = Some(out);
            }
            Err((failed_work_seq, err)) => {
                return Err((tx.abort(failed_work_seq), err));
            }
        }
    }
    let committed_seq = tx.commit(cur_seq);
    let mut final_out = last_out.expect("non-empty chunks");
    final_out.timing = agg_timing.finalize_with_wall_ms(t0.elapsed().as_secs_f64() * 1e3);
    Ok((committed_seq, final_out))
}

#[inline(never)]
fn validate_recurrent_tape_symmetry(
    rec0: &[magnitude_state::ComponentSpec],
    rank: usize,
    rec_r: &[magnitude_state::ComponentSpec],
) -> Result<(), String> {
    if rec_r.len() != rec0.len() {
        return Err(format!(
            "rank {rank} recurrent component count {} disagrees with rank 0 ({})",
            rec_r.len(),
            rec0.len()
        ));
    }
    for (c_idx, (c0, cr)) in rec0.iter().zip(rec_r.iter()).enumerate() {
        if cr.dtype != c0.dtype || cr.shape.len() != c0.shape.len() {
            return Err(format!(
                "rank {rank} recurrent component {c_idx} ({:?} {:?}) disagrees with rank 0 ({:?} {:?})",
                cr.dtype, cr.shape, c0.dtype, c0.shape
            ));
        }
        // 2D recurrent components (`ConvWindow`, `DeltaTape`, `SsmTape`)
        // carry `tape_rows` in `shape[0]` (unsharded across ranks); any
        // mismatch means a rank was planned with a different speculative
        // `draft_rows()` and would read/write out-of-bounds on verify.
        if c0.shape.len() == 2 && cr.shape[0] != c0.shape[0] {
            return Err(format!(
                "rank {rank} recurrent component {c_idx} tape/window rows {} disagrees with rank 0 ({})",
                cr.shape[0], c0.shape[0]
            ));
        }
    }
    Ok(())
}

fn validate_sharded_rank_inits(rank_inits: &[ShardedRankInit]) -> Result<(u64, u64), String> {
    let hidden = rank_inits[0].definition.decoder.hidden;
    // Consume the single-owner `RankReadoutVocab` resolved before kernel
    // preparation and validate it against the live `ResidentOutput` tensors
    // (no silent re-derivation or prepare-vs-seal `V` divergence possible).
    let mut cursor = 0u64;
    for (r, init) in rank_inits.iter().enumerate() {
        if init.rank > 0 && init.vision.is_some() {
            return Err(format!(
                "rank {} unexpectedly carries a vision runtime (vision is rank-0 only)",
                init.rank
            ));
        }
        if init.rank > 0 && init.drafter.is_some() {
            return Err(format!(
                "rank {} unexpectedly carries a drafter runtime (drafter is rank-0 only)",
                init.rank
            ));
        }
        if r > 0 {
            validate_recurrent_tape_symmetry(
                &rank_inits[0].state_plan.target_state().recurrent_components,
                r,
                &init.state_plan.target_state().recurrent_components,
            )?;
        }
        let rv = init.readout_vocab;
        if rv.vocab_len > 0 {
            if rv.vocab_start != cursor {
                return Err(format!(
                    "rank {r} readout_vocab [{}..{}) breaks contiguous coverage at {cursor}",
                    rv.vocab_start,
                    rv.vocab_start.saturating_add(rv.vocab_len)
                ));
            }
            cursor = cursor.checked_add(rv.vocab_len).ok_or_else(|| {
                format!(
                    "rank {r} readout_vocab length {} overflowed u64",
                    rv.vocab_len
                )
            })?;
            if rv.slice_output_weight_view {
                match &init.resident.output {
                    ResidentOutput::Packed(w) => {
                        w.tensor()
                            .slice_leading(rv.vocab_start, rv.vocab_start + rv.vocab_len)
                            .map_err(|e| {
                                format!(
                                    "rank {r} resolved slice_output_weight_view [{}..{}) failed on resident output: {e}",
                                    rv.vocab_start,
                                    rv.vocab_start + rv.vocab_len
                                )
                            })?;
                    }
                    ResidentOutput::Progressive(_) => {
                        return Err(format!(
                            "rank {r} resolved slice_output_weight_view on Progressive output"
                        ));
                    }
                }
            }
        }
    }
    if cursor == 0 {
        return Err("readout_vocab assigns 0 total rows across all ranks".into());
    }
    Ok((hidden, cursor))
}

#[inline(never)]
fn load_sharded_ranks(
    rank_inits: Vec<ShardedRankInit>,
    shard_plan: &MeshShardPlan,
) -> Result<(Vec<magnitude_state::StoreBindings>, Vec<ShardedRank>), String> {
    let p = rank_inits.len();
    let registry = Arc::new(GenerationRegistry::new());
    let mut store_bindings = Vec::with_capacity(p);
    let mut ranks = Vec::with_capacity(p);
    for init in rank_inits {
        let init = Box::new(init);
        let readout_vocab = init.readout_vocab;
        let bindings = build_state_store_for_rank(&init.device, &init.state_plan)?;
        store_bindings.push(bindings);
        ranks.push(ShardedRank::load(
            init,
            shard_plan,
            readout_vocab,
            Arc::clone(&registry),
        )?);
    }
    Ok((store_bindings, ranks))
}

impl ShardedMeshExecutor {
    /// Construct a real `P >= 2` sharded multi-GPU executor from opened devices,
    /// `MeshShardPlan`, and per-rank [`ShardedRankInit`]s.
    pub fn load(
        device_group: DeviceGroup,
        mut shard_plan: MeshShardPlan,
        mut rank_inits: Vec<ShardedRankInit>,
        max_seq_len: usize,
    ) -> Result<Self, String> {
        let p = device_group.rank_count();
        if rank_inits.len() != p || shard_plan.rank_count() != p {
            return Err(format!(
                "rank count mismatch: device_group={p}, shard_plan={}, rank_inits={}",
                shard_plan.rank_count(),
                rank_inits.len()
            ));
        }
        let (hidden, vocab) = validate_sharded_rank_inits(&rank_inits)?;
        shard_plan.clamp_vocab(vocab);
        clamp_sharded_rank_bank_capacities(&mut rank_inits)?;
        clamp_sharded_rank_history_rows(&mut rank_inits)?;

        let store_context_rows = rank_inits[0].state_plan.target_state().context_rows;
        let effective_max_seq_len = max_seq_len.max(1).min(store_context_rows);

        let (store_bindings, ranks) = load_sharded_ranks(rank_inits, &shard_plan)?;
        let mesh_state = MeshStateStore::new(store_bindings)
            .map_err(|e| format!("create MeshStateStore: {e}"))?;
        let ngram_max_context = crate::operators::row_rules(&ranks[0].definition.decoder)
            .into_iter()
            .map(|(_, hash)| hash.context as usize)
            .max()
            .unwrap_or(0);

        let has_any_streamed_bank = ranks.iter().any(|r| r.bank.is_some());
        let mut mesh_state = mesh_state;
        if has_any_streamed_bank {
            let close_banks: Vec<std::sync::Weak<crate::experts::ExpertBank>> = ranks
                .iter()
                .filter_map(|r| r.bank.as_ref().map(Arc::downgrade))
                .collect();
            let merge_banks = close_banks.clone();
            mesh_state.set_request_lifecycle_hooks(
                move |request_id| {
                    let req = crate::operation::RequestId(request_id);
                    for weak in &close_banks {
                        if let Some(bank) = weak.upgrade() {
                            bank.closed(req);
                        }
                    }
                },
                move |from, into| {
                    let from = crate::operation::RequestId(from);
                    let into = crate::operation::RequestId(into);
                    for weak in &merge_banks {
                        if let Some(bank) = weak.upgrade() {
                            bank.commit_request(from, into);
                        }
                    }
                },
            );
        }
        let link_curve_bound = device_group.calibration().cloned()
            .map(GroupLinkCurveBound::Calibrated)
            .unwrap_or_else(|| resolve_group_link_curve_bound(&device_group, &PairwiseLinks::empty()));
        let ledger_owners: Vec<crate::memory::ledger::Owner> = ranks
            .iter()
            .filter_map(|r| r.resident.ledgers.as_ref().map(|l| l.changes().own()))
            .collect();
        let exec = Self {
            device_group: std::mem::ManuallyDrop::new(device_group),
            shard_plan,
            mesh_state: std::mem::ManuallyDrop::new(mesh_state),
            ranks: std::mem::ManuallyDrop::new(ranks),
            has_any_streamed_bank,
            next_step_generation: 1,
            streamed_grouped_steps: 0,
            streamed_decode_tail_steps: 0,
            ngram_max_context,

            hidden,
            vocab,
            max_seq_len: effective_max_seq_len,
            quarantined: false,
            rank_fault: None,
            fail_next_direct_after_external_ops: None,
            fail_next_pipelined_fault: None,
            copy_engine_prefill_schedule: CopyEnginePrefillSchedule::Auto,
            last_prefill: PrefillDecision::NotRun,
            router_probe: None,
            last_router_captures: Vec::new(),
            link_curve_bound,
            devices_catalog: std::sync::OnceLock::new(),
            rank_growth_backoff: vec![None; p],
            _ledger_owners: ledger_owners,
        };
        exec.seal_load(crate::experts::LoadComplete::sealed());
        exec.settle_streamed_banks()?;
        exec.begin_host_backing()?;
        Ok(exec)
    }

    /// Seal the load phase (`BankPhase::Loading` -> `BankPhase::Serving`) on
    /// every rank's expert bank once all `P` ranks' committed weights, state
    /// pools, and mesh allocations have completed.
    pub fn seal_load(&self, seal: crate::experts::LoadComplete) {
        for rank in self.ranks.iter() {
            if let Some(bank) = &rank.bank {
                bank.seal_load(seal);
            }
        }
    }

    /// Grow each rank's streamed device expert bank from `plan.floor()` up to
    /// what live post-load headroom admits after [`Self::seal_load`],
    /// reserving deferred runtime graph and startup KV slab headroom so the
    /// first serving request never hits `DeviceRefused` right after load.
    pub fn settle_streamed_banks(&self) -> Result<(), String> {
        use crate::memory::ledger::Sample;

        let catalog = self.cached_catalog().cloned();
        for (rank_idx, rank) in self.ranks.iter().enumerate() {
            if let (Some(bank), Some(ledgers)) = (&rank.bank, &rank.resident.ledgers) {
                if let Some(catalog) = catalog.as_ref() {
                    if let Some(sample) = Sample::try_with(
                        ledgers.changes(),
                        || rank.device.reconcile_driver_memory(),
                        std::time::Instant::now,
                        || catalog.device_status(&rank.device),
                    ) {
                        let _ = ledgers.read(&rank.device, &sample);
                    }
                }
                let reserve = rank.growth.remaining(rank, ledgers, self.mesh_state.rank_store(rank_idx));
                bank.settle_device_bank_sync(ledgers, reserve)
                    .map_err(|e| format!("rank {} settle_streamed_banks: {e}", rank.rank))?;
            }
        }
        Ok(())
    }

    /// Start background host-tier backing on every rank holding a linked host
    /// tier (`plan.host_slots > 0`) and captured `DeviceLedgers` (matching
    /// `ExecutorDomain::begin_host_backing` for `P = 1`). Idempotent and a
    /// safe no-op on unified memory or banks with `host_slots == 0`.
    pub fn begin_host_backing(&self) -> Result<(), String> {
        let shared_host_ranks = self
            .ranks
            .iter()
            .filter(|r| {
                r.bank.as_ref().is_some_and(|b| b.has_planned_host_tier())
                    && r.resident.ledgers.is_some()
            })
            .count();
        if shared_host_ranks == 0 {
            return Ok(());
        }
        let mut pending = Vec::with_capacity(shared_host_ranks);
        let mut total = 0u64;
        for (index, rank) in self.ranks.iter().enumerate() {
            let Some(ledgers) = &rank.resident.ledgers else {
                total = total.checked_add(rank.growth.pending_components(rank, true).1)
                    .ok_or("mesh host demand overflows")?;
                continue;
            };
            let reserve = rank.growth.remaining(rank, ledgers, self.mesh_state.rank_store(index));
            let own = reserve.host(&ledgers.host().estimate());
            total = total.checked_add(own).ok_or("mesh host demand overflows")?;
            if let Some(bank) = rank.bank.as_ref().filter(|bank| bank.has_planned_host_tier()) {
                pending.push((rank.rank, bank, ledgers, reserve, own));
            }
        }
        for (rank, bank, ledgers, reserve, own) in pending {
            bank.begin_host_backing_shared(ledgers, shared_host_ranks, Some((reserve, total - own)))
                .map_err(|e| format!("rank {rank} begin_host_backing: {e}"))?;
        }
        Ok(())
    }

    /// Admitted maximum sequence history length in tokens.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Total live bytes currently occupied across the mesh state store.
    pub fn mesh_state_occupied_bytes(&self) -> u64 {
        self.mesh_state.occupied_bytes()
    }

    /// Shrink every unreferenced KV/recurrent slab across all `P` ranks (and
    /// rank 0's drafter head store, if present) and synchronously return
    /// emptied pool blocks to the device driver.
    pub fn reclaim_state_pools(&mut self) -> u64 {
        if self.quarantined {
            return 0;
        }
        let mut returned = self.mesh_state.shrink_and_return_freed().unwrap_or(0);
        if let Some(drafter) = self.ranks.first_mut().and_then(|r| r.drafter.as_mut()) {
            returned = returned.saturating_add(drafter.shrink_and_return_freed());
        }
        returned
    }

    /// Synchronously reclaim at least `need_bytes` of evictable streamed
    /// `ExpertBank` VRAM on a single rank via `DeviceLedgers::reclaim`,
    /// installing a brief per-rank growth backoff so background polling does
    /// not immediately re-expand into the freed VRAM before the caller's
    /// retrying allocation completes.
    fn reclaim_streamed_bank_on_rank(&mut self, rank_idx: usize, need_bytes: u64) -> u64 {
        if !self.has_any_streamed_bank || self.quarantined || need_bytes == 0 {
            return 0;
        }
        let Some(rank) = self.ranks.get(rank_idx) else {
            return 0;
        };
        let Some(ledgers) = rank.resident.ledgers.as_ref() else {
            return 0;
        };
        if rank.bank.is_none() {
            return 0;
        }
        let reclaimed = ledgers
            .device()
            .reclaim(need_bytes, crate::memory::ledger::ReliefBoundary::Idle);
        if reclaimed > 0 {
            let backoff_until = std::time::Instant::now() + std::time::Duration::from_secs(8);
            if let Some(slot) = self.rank_growth_backoff.get_mut(rank_idx) {
                *slot = Some((backoff_until, 1));
            }
            tracing::info!(
                rank = rank_idx,
                need = need_bytes,
                reclaimed,
                slots = rank.bank.as_ref().map_or(0, |b| b.slots()),
                "multi-GPU rank synchronously reclaimed streamed expert bank VRAM"
            );
        }
        reclaimed
    }

    /// Synchronously reclaim at least `need_bytes` of evictable streamed
    /// `ExpertBank` VRAM on every rank holding a bank via the single-owner
    /// `DeviceLedgers::reclaim` (`BankReclaimer` -> `ShrinkRequest::SyncReclaim`)
    /// authority, installing a brief per-rank growth backoff so background
    /// bank polling does not immediately re-expand into the freed VRAM before
    /// the caller's retrying allocation completes.
    fn reclaim_streamed_banks_for(&mut self, need_bytes: u64) -> u64 {
        if !self.has_any_streamed_bank || self.quarantined || need_bytes == 0 {
            return 0;
        }
        let mut total_reclaimed = 0u64;
        for rank_idx in 0..self.ranks.len() {
            total_reclaimed = total_reclaimed
                .saturating_add(self.reclaim_streamed_bank_on_rank(rank_idx, need_bytes));
        }
        total_reclaimed
    }

    /// Release idle non-decode row classes and empty state pool blocks on the
    /// targeted rank (`Some(r)`) or across all ranks (`None`). Returns a
    /// non-zero byte count whenever any idle cache or pool block was freed.
    fn reclaim_idle_caches_in_scope(&mut self, rank_scope: Option<usize>) -> u64 {
        let mut freed = 0u64;
        let range = match rank_scope {
            Some(r) if r < self.ranks.len() => r..r + 1,
            Some(_) => 0..0,
            None => 0..self.ranks.len(),
        };
        for rank in &mut self.ranks[range] {
            freed = freed.saturating_add(rank.program().evict_rows(|rows| rows > 1));
        }
        freed.saturating_add(self.reclaim_state_pools())
    }

    /// Single-owner VRAM refusal relief for any runtime sharded allocation
    /// (KV/recurrent state provision, blocked-tail relocation, row-class graph
    /// / output-slot / verify-readout build, rank-0 feature extraction,
    /// drafter bind/step, or vision bind/encode).
    ///
    /// Returns the total freed bytes (`> 0` iff progress was made and the
    /// caller should retry). Non-VRAM errors and quarantined executors return
    /// `0` immediately without disturbing caches or banks.
    fn reclaim_for_vram_refusal(
        &mut self,
        scope: VramReclaimScope,
        err: &str,
        attempt: usize,
    ) -> u64 {
        if self.quarantined {
            return 0;
        }
        let Some(need) = escalated_vram_reclaim_need(err, scope.min_reclaim_bytes, attempt) else {
            return 0;
        };
        let freed_idle = self.reclaim_idle_caches_in_scope(scope.rank);
        let freed_bank = if self.has_any_streamed_bank {
            match scope.rank {
                Some(r) => self.reclaim_streamed_bank_on_rank(r, need),
                None => self.reclaim_streamed_banks_for(need),
            }
        } else {
            0
        };
        freed_idle.saturating_add(freed_bank)
    }

    /// Execute `op` with progressive synchronous VRAM reclaim on recoverable
    /// device allocation refusals until `op` succeeds, a non-VRAM error occurs,
    /// or no evictable VRAM remains.
    fn retry_with_vram_reclaim<T>(
        &mut self,
        scope: VramReclaimScope,
        mut op: impl FnMut(&mut Self) -> Result<T, String>,
    ) -> Result<T, String> {
        for attempt in 0..=MAX_VRAM_RECLAIM_ATTEMPTS {
            match op(self) {
                Ok(val) => return Ok(val),
                Err(err) => {
                    if attempt == MAX_VRAM_RECLAIM_ATTEMPTS
                        || self.reclaim_for_vram_refusal(scope, &err, attempt) == 0
                    {
                        return Err(err);
                    }
                }
            }
        }
        unreachable!("loop always returns on attempt == MAX_VRAM_RECLAIM_ATTEMPTS")
    }

    /// Like [`Self::retry_with_vram_reclaim`] for operations that consume and
    /// transactionally return a sequence state token `S` on pre-commit refusal.
    /// Never retries when `op` returns `Err((None, err))`.
    fn retry_stateful_with_vram_reclaim<S, T>(
        &mut self,
        scope: VramReclaimScope,
        mut state: S,
        mut op: impl FnMut(&mut Self, S) -> Result<T, (Option<S>, String)>,
    ) -> Result<T, (Option<S>, String)> {
        for attempt in 0..=MAX_VRAM_RECLAIM_ATTEMPTS {
            match op(self, state) {
                Ok(val) => return Ok(val),
                Err((Some(state_back), err)) => {
                    if attempt == MAX_VRAM_RECLAIM_ATTEMPTS
                        || self.reclaim_for_vram_refusal(scope, &err, attempt) == 0
                    {
                        return Err((Some(state_back), err));
                    }
                    state = state_back;
                }
                Err((None, err)) => return Err((None, err)),
            }
        }
        unreachable!("loop always returns on attempt == MAX_VRAM_RECLAIM_ATTEMPTS")
    }

    /// Reclaim idle VRAM across all `P` ranks under memory pressure: drop idle
    /// pipelined prefill banks, evict non-decode (`rows != 1`) cached row
    /// classes (each releasing 100% of its isolated `Charges` device blocks),
    /// shrink/return all empty KV & recurrent pool blocks synchronously,
    /// synchronously reclaim evictable streamed expert bank slots through
    /// `DeviceLedgers::reclaim`, and poll streamed banks with growth disabled
    /// so pressure relief never triggers bank expansion.
    pub fn reclaim_under_pressure(&mut self) -> u64 {
        if self.quarantined {
            return 0;
        }
        let mut returned = self.reclaim_idle_caches_in_scope(None);
        if self.has_any_streamed_bank {
            returned = returned.saturating_add(self.reclaim_streamed_banks_for(256 << 20));
            let _ = self.poll_streamed_banks_inner(&|| crate::CompletionWake::new(|| {}), false);
        }
        returned
    }

    /// Reclaim idle VRAM on rank 0 only (for rank-0-resident drafter and vision
    /// allocations), without needlessly shrinking peer ranks' streamed banks
    /// when rank 0 is already at floor.
    pub fn reclaim_rank0_under_pressure(&mut self) -> u64 {
        if self.quarantined {
            return 0;
        }
        let mut returned = self.reclaim_idle_caches_in_scope(Some(0));
        if self.has_any_streamed_bank {
            returned = returned.saturating_add(self.reclaim_streamed_bank_on_rank(0, 256 << 20));
            let _ = self.poll_streamed_banks_inner(&|| crate::CompletionWake::new(|| {}), false);
        }
        returned
    }

    /// Cached discovery catalog for live per-rank device status reads without
    /// re-enumerating hardware on every poll.
    fn cached_catalog(&self) -> Option<&Arc<seismic::Devices>> {
        self.devices_catalog
            .get_or_init(|| seismic::Devices::discover(&[]).ok().map(Arc::new))
            .as_ref()
    }

    /// Apply freshly loaded [`crate::LoadMeasures`] (`tier_copy`, `price`,
    /// `device_convert`) to rank `rank`'s streamed `ExpertBank`, if any.
    pub fn apply_rank_measures(
        &self,
        rank: usize,
        measures: &crate::LoadMeasures,
    ) -> Result<(), String> {
        if let Some(bank) = self.ranks.get(rank).and_then(|r| r.bank.as_ref()) {
            bank.apply_measures(measures)?;
        }
        Ok(())
    }

    /// Notify every rank's streamed `ExpertBank` that a rank-0 drafter pass is
    /// running for approximately `estimated_seconds`, opening the idle drive
    /// and link carryover window across all ranks.
    pub fn notify_draft_window(&self, estimated_seconds: f64) {
        if !self.has_any_streamed_bank
            || !(estimated_seconds.is_finite() && estimated_seconds > 0.0)
        {
            return;
        }
        for rank in self.ranks.iter() {
            if let Some(bank) = &rank.bank {
                bank.draft_window(estimated_seconds);
            }
        }
    }

    /// Publish drafted or anchor tokens for `request` to every rank's streamed
    /// `ExpertBank` so token-conditioned cross-burst foresight (`Source::Token`)
    /// prefetches owned experts on every rank ahead of the next verify step.
    pub fn notify_draft_tokens(
        &self,
        request: crate::operation::RequestId,
        tokens: &[crate::operation::TokenId],
    ) {
        if !self.has_any_streamed_bank || tokens.is_empty() {
            return;
        }
        for rank in self.ranks.iter() {
            if let Some(bank) = &rank.bank {
                bank.draft_tokens(request, tokens);
            }
        }
    }

    /// Read live device & shared `HostRam` status across every rank holding a
    /// streamed `ExpertBank`, follow each rank's derived shrink/growth target
    /// through the single-owner [`crate::experts::derived::derive_with_device_reserve`]
    /// + [`ExpertBank::follow_live_target`] path, and return the aggregated
    /// [`crate::MemoryStanding`] for worker re-read scheduling.
    pub fn poll_streamed_banks(
        &mut self,
        make_wake: &dyn Fn() -> crate::CompletionWake,
    ) -> crate::MemoryStanding {
        self.poll_streamed_banks_inner(make_wake, true)
    }

    fn poll_streamed_banks_inner(
        &mut self,
        make_wake: &dyn Fn() -> crate::CompletionWake,
        permit_growth: bool,
    ) -> crate::MemoryStanding {
        use crate::experts::LiveBankStep;
        use crate::memory::ledger::{Sample, Standing};

        if !self.has_any_streamed_bank || self.quarantined {
            return crate::MemoryStanding::Settled;
        }
        let catalog = self.cached_catalog().cloned();
        let now = std::time::Instant::now();
        let mut active = false;
        let mut opportunity = false;
        for (rank_idx, rank) in self.ranks.iter().enumerate() {
            let (Some(bank), Some(ledgers)) = (&rank.bank, &rank.resident.ledgers) else {
                continue;
            };
            let before_slots = bank.slots();
            let before_host = bank.host_slots();
            if let Some(catalog) = catalog.as_ref() {
                if let Some(sample) = Sample::try_with(
                    ledgers.changes(),
                    || rank.device.reconcile_driver_memory(),
                    std::time::Instant::now,
                    || catalog.device_status(&rank.device),
                ) {
                    let _ = ledgers.read(&rank.device, &sample);
                }
            }
            let allow_grow = permit_growth
                && match self.rank_growth_backoff.get(rank_idx).and_then(|b| *b) {
                    Some((until, _)) if now < until => false,
                    _ => true,
                };
            let reserve = rank.growth.remaining(rank, ledgers, self.mesh_state.rank_store(rank_idx));
            match bank.follow_live_target(ledgers, allow_grow, reserve, make_wake) {
                Ok(LiveBankStep::GrowthRefused) => {
                    let streak = self
                        .rank_growth_backoff
                        .get(rank_idx)
                        .and_then(|b| b.map(|(_, s)| s.saturating_add(1)))
                        .unwrap_or(1);
                    let secs = (4u64 << (streak - 1).min(2)).min(16);
                    if let Some(slot) = self.rank_growth_backoff.get_mut(rank_idx) {
                        *slot = Some((now + std::time::Duration::from_secs(secs), streak));
                    }
                    active = true;
                }
                Ok(LiveBankStep::Changed) => {
                    let after_slots = bank.slots();
                    let after_host = bank.host_slots();
                    if after_slots != before_slots || after_host != before_host {
                        tracing::info!(
                            rank = rank_idx,
                            slots_from = before_slots,
                            slots_to = after_slots,
                            host_from = before_host,
                            host_to = after_host,
                            "multi-GPU rank streamed expert bank resized"
                        );
                    }
                    if after_slots < before_slots {
                        if let Some(slot) = self.rank_growth_backoff.get_mut(rank_idx) {
                            *slot = None;
                        }
                    }
                    active = true;
                }
                Ok(LiveBankStep::Running) => {
                    active = true;
                }
                Ok(LiveBankStep::Idle) => {}
                Err(error) => {
                    tracing::warn!(
                        rank = rank_idx,
                        error = %error,
                        "multi-GPU rank streamed expert bank poll failed"
                    );
                }
            }
            let dev_standing = ledgers.device().standing();
            let host_standing = ledgers.host().standing();
            if matches!(
                dev_standing,
                Some(Standing::Shortage | Standing::Wait | Standing::Step)
            ) || matches!(
                host_standing,
                Some(Standing::Shortage | Standing::Wait | Standing::Step)
            ) {
                active = true;
            } else if bank.needs_idle_poll(ledgers) {
                opportunity = true;
            }
        }
        if active {
            crate::MemoryStanding::Active
        } else if opportunity {
            crate::MemoryStanding::Opportunity
        } else {
            crate::MemoryStanding::Settled
        }
    }

    /// `(grouped_steps, decode_tail_steps)` executed on this executor's
    /// streamed expert bank: `grouped_steps` counts `StepRoute::Grouped`
    /// (`rows > VERIFY_ROWS`) steps, and `decode_tail_steps` counts
    /// transactional decode-tail chunked calls (`decode_rows < rows <= VERIFY_ROWS`).
    pub fn streamed_route_counts(&self) -> (u64, u64) {
        (self.streamed_grouped_steps, self.streamed_decode_tail_steps)
    }

    /// Per-rank `ExpertBank::costs()` telemetry for ranks holding a streamed
    /// expert bank (`None` on ranks without a bank).
    pub fn rank_bank_costs(&self) -> Vec<Option<crate::ExpertCosts>> {
        self.ranks
            .iter()
            .map(|r| r.bank.as_ref().map(|b| b.costs()))
            .collect()
    }

    /// Highest decoder step generation issued on a streamed-bank rank.
    pub fn mesh_bank_last_issued_gen(&self) -> u64 {
        self.ranks
            .iter()
            .filter(|r| r.bank.is_some())
            .map(|r| r.worker.generations.issued)
            .max()
            .unwrap_or(0)
    }

    /// Minimum completed decoder step generation across all streamed-bank
    /// ranks (`0` when no streamed bank is attached or any rank has not yet
    /// settled).
    pub fn mesh_bank_settled_gen(&self) -> u64 {
        let mut mins = self
            .ranks
            .iter()
            .filter(|r| r.bank.is_some())
            .map(|r| r.worker.generations.settled);
        let Some(first) = mins.next() else {
            return 0;
        };
        mins.fold(first, u64::min)
    }

    /// Number of retained `(rows, segments_bucket)` row-class graph sets on
    /// each rank (`len == P`). Every rank stays `<= MAX_RETAINED_ROW_CLASSES`.
    pub fn retained_row_class_counts(&self) -> Vec<usize> {
        self.ranks
            .iter()
            .map(|r| r.program().retained_row_classes())
            .collect()
    }

    /// Per-rank store allocations (resident weights + KV state) for worker
    /// observation.
    pub fn store_allocations(&self) -> Vec<crate::StoreAllocation> {
        self.ranks
            .iter()
            .map(|r| {
                let state = r.state_plan.target_state();
                let context_bytes = state
                    .domains
                    .iter()
                    .map(|d| d.row_bytes.saturating_mul(d.rows as u64))
                    .fold(0u64, u64::saturating_add);
                let store = r
                    .device
                    .topology()
                    .store_identity(r.device.device_store())
                    .unwrap_or(seismic::StoreIdentity::HostRam);
                crate::StoreAllocation {
                    store,
                    model_bytes: r.resident_weight_bytes,
                    context_bytes,
                    compute_bytes: 0,
                    auxiliary_bytes: 0,
                }
            })
            .collect()
    }

    /// Fresh memory domain readings across all participating ranks' devices.
    pub fn observe_memory(&self) -> Vec<crate::platform::DomainReading> {
        let Some(catalog) = self.cached_catalog() else {
            return Vec::new();
        };
        let mut readings = Vec::new();
        for r in self.ranks.iter() {
            if let Ok(rank_readings) = crate::platform::observe_domains(catalog, &r.device) {
                readings.extend(rank_readings);
            }
        }
        readings
    }

    /// Number of participating ranks (`P`).
    pub fn rank_count(&self) -> usize {
        self.ranks.len()
    }

    /// Active [`MeshShardPlan`].
    pub fn shard_plan(&self) -> &MeshShardPlan {
        &self.shard_plan
    }

    /// Per-rank metadata `(rank, cuda_ordinal, resident_weight_bytes, vocab_start, vocab_len)`.
    pub fn rank_summaries(&self) -> Vec<(usize, Option<u32>, u64, u64, u64)> {
        self.ranks
            .iter()
            .map(|r| {
                (
                    r.rank,
                    r.cuda_ordinal,
                    r.resident_weight_bytes,
                    r.vocab_start,
                    r.vocab_len,
                )
            })
            .collect()
    }

    /// Allocate a new lockstep sequence across all `P` ranks in `MeshStateStore`.
    pub fn create_sequence(&mut self) -> Result<MeshSequenceState, String> {
        if self.quarantined {
            return Err("cannot create a sequence on a quarantined mesh".into());
        }
        self.mesh_state
            .create()
            .map_err(|e| format!("create mesh sequence: {e}"))
    }

    /// Release a sequence across all `P` ranks in `MeshStateStore`.
    /// Per-request `ExpertBank` watcher retirement is tied to the sequence's
    /// RAII `RequestLease`, so explicit `release_sequence`, `seq.close()`,
    /// implicit `Drop`, and discarded error paths all retire automatically.
    pub fn release_sequence(&mut self, seq: MeshSequenceState) -> Result<(), String> {
        drop(seq);
        Ok(())
    }

    /// A worker command is serialized with mesh submissions. All rank
    /// variants publish together, including fresh generations on cold ranks.
    pub fn hot_reload_row_class(
        &mut self,
        row_class: RowClass,
        demand: Demand,
    ) -> Result<PublishReceipt, TargetReloadError> {
        use crate::programs::decoder::StepBuildError;
        let failure = |msg: String| StepBuildError::StepGraph(StepGraphError::DispatchFailed(msg));
        if self.quarantined {
            return Err(failure("mesh is quarantined".into()).into());
        }
        let target = self
            .device_group
            .collective_target(&self.link_curve_bound)
            .map_err(failure)?;
        let mut ranks = self
            .ranks
            .iter()
            .map(|rank| {
                let program = rank.program();
                let mut outputs = if rank.vocab_len > 0 {
                    demand & (Demand::LOGITS | Demand::SELECT)
                } else {
                    Demand::NONE
                };
                if rank.rank == 0 {
                    outputs |= demand.without_logits();
                }
                (program, outputs)
            })
            .collect::<Vec<_>>();
        let participation = ranks.iter()
            .map(|(program, demand)| program.rank_participation(&target, row_class, *demand, 0))
            .collect::<Result<Vec<_>, _>>().map_err(failure)?;
        let capture = ranks.iter().all(|(program, _)| program.permits_whole_step(row_class));
        let shared = RankExchanges::agree(
            &target, ranks.len(), 1, participation, &mut self.device_group, capture,
        );
        self.quarantined |= self.device_group.is_unfenced();
        let shared = shared.map_err(failure)?;
        let mut programs = ranks
            .iter_mut()
            .map(|(program, demand)| (&mut **program, *demand))
            .collect::<Vec<_>>();
        DecoderProgram::reload_group(&mut programs, row_class, Some(&shared), None)
    }

    /// Evict rank `rank`'s cached graphs for `rows`, returning `true` iff an
    /// entry was actually removed. Forces a one-rank replay miss and fresh CUDA
    /// graph instantiation on the next step (used to verify lockstep
    /// interleaving never deadlocks on single-rank replay misses).
    pub fn evict_rank_graphs(&mut self, rank: usize, rows: u64) -> bool {
        self.ranks.get_mut(rank).is_some_and(|r| {
            let mut program = r.program();
            let retained = program.has_row_count(rows);
            program.evict_rows(|n| n as u64 == rows);
            retained
        })
    }

    /// Inject a one-shot `NotSubmitted` launch refusal on `rank` during the
    /// next whole-step `step_tokens` / `step_tokens_recoverable` call.
    pub fn fail_next_launch_rank(&mut self, rank: usize) {
        self.rank_fault = Some((rank, RankFault::RefuseLaunch));
    }

    /// Inject a one-shot `Uncertain` launch failure on `rank` during the next
    /// whole-step `step_tokens` / `step_tokens_recoverable` call (triggers
    /// permanent quarantine without impersonating the uncertain rank).
    pub fn fail_next_launch_rank_uncertain(&mut self, rank: usize) {
        self.rank_fault = Some((rank, RankFault::LoseCompletion));
    }

    /// Inject a one-shot direct-fallback enqueue failure on `rank` right after
    /// issuing `after_ops` CUDA external ops (e.g., `1` = right after
    /// `start_gate` is enqueued and before the first barrier) to verify
    /// partial-enqueue quarantine without opening `start_gate`.
    pub fn fail_next_direct_after_external_ops(&mut self, rank: usize, after_ops: usize) {
        self.fail_next_direct_after_external_ops = Some((rank, after_ops));
    }

    /// Inject a one-shot async control upload failure on `(rank, write_idx)`
    /// during the next whole-step step (for testing post-H2D-submission drain
    /// and quarantine).
    #[cfg(any(test, feature = "fixtures"))]
    pub fn fail_next_control_upload(&mut self, rank: usize, write_idx: usize) {
        self.device_group
            .inject_fail_next_control_upload(rank, write_idx);
    }

    /// Inject a one-shot fault during the next 2-microbatch pipelined prefill
    /// step (for testing post-first-rank-issue and drain quarantine paths).
    pub fn inject_pipelined_prefill_fault(&mut self, fault: PipelinedPrefillFault) {
        self.fail_next_pipelined_fault = Some(fault);
    }

    /// Select the prefill scheduling policy for `P == 2` Dual TX/RX Copy-Engine
    /// prefill (`Auto`, `Unsplit`, or `TwoMicrobatch`).
    pub fn set_copy_engine_prefill_schedule(&mut self, schedule: CopyEnginePrefillSchedule) {
        self.copy_engine_prefill_schedule = schedule;
    }

    /// Active prefill scheduling policy for `P == 2` Copy-Engine prefill.
    pub fn copy_engine_prefill_schedule(&self) -> CopyEnginePrefillSchedule {
        self.copy_engine_prefill_schedule
    }

    /// Exact prefill schedule realized by the most recent forward step
    /// (e.g. `"1xM"`, `"2xM/2"`, `"1xM(recurrent-downgrade)"`, or
    /// `"non-pipelined(...)"`).
    pub fn last_realized_prefill_schedule(&self) -> &'static str {
        self.last_prefill.label()
    }

    /// Inject a one-shot failure on `rank` immediately after
    /// acquiring the step's output lease, before submitting any kernels.
    pub fn fail_next_after_output_lease(&mut self, rank: usize) {
        self.rank_fault = Some((rank, RankFault::AfterOutputLease));
    }

    /// Inject a one-shot pre-submit refusal on `rank` immediately after
    /// `StoredTable::queue(...)` succeeds, exercising `QueuedNGramReads`
    /// abandon-on-refusal without wedging the stored-table read timeline.
    pub fn fail_next_after_ngram_queue(&mut self, rank: usize) {
        self.rank_fault = Some((rank, RankFault::AfterStoredReads));
    }

    /// Whether this executor is permanently quarantined.
    pub fn is_quarantined(&self) -> bool {
        self.quarantined
    }

    /// Whether the underlying collective group's pipelined-prefill staging is
    /// permanently quarantined.
    pub fn is_pipelined_prefill_quarantined(&self) -> bool {
        self.device_group
            .is_pipelined_prefill_quarantined()
    }

    pub fn step_tokens_all_row_logits(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
    ) -> Result<(MeshSequenceState, Vec<Vec<f32>>), (MeshSequenceState, String)> {
        let (advance, output) = self.step_verify_with_conditioning(
            seq,
            tokens,
            None,
            None,
            tokens.len(),
            0,
            tokens.len(),
            true,
            false,
            crate::operation::LaunchWork::Prompt,
        )?;
        let seq = match self.commit_verify_recoverable(advance, tokens.len()) {
            Ok(seq) => seq,
            Err((seq, e)) => return Err((seq, e)),
        };
        Ok((seq, output.full_logits.expect("all logits requested")))
    }
    /// Inject a one-shot stream drain failure during the next
    /// `drain_issued_control_uploads` call (for testing permanent quarantine
    /// of `control_stage` and destination control buffers).
    #[cfg(any(test, feature = "fixtures"))]
    pub fn fail_next_control_drain(&mut self) {
        self.device_group
            .inject_fail_next_control_drain();
    }

    /// Number of per-rank control upload streams explicitly synchronized by
    /// `drain_issued_control_uploads`.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn drained_control_upload_count(&self) -> u64 {
        self.device_group
            .drained_control_upload_count()
    }

    pub fn fail_next_compiled_event_record(&mut self, rows: u64, rank: usize) -> bool {
        let armed = self
            .ranks
            .get(rank)
            .is_some_and(|r| r.program().has_row_count(rows));
        if armed {
            self.fail_next_launch_rank_uncertain(rank);
        }
        armed
    }

    pub fn drop_whole_step_holds(&mut self, rows: u64) {
        for rank in &mut *self.ranks {
            rank.program().release_graphs(rows);
        }
    }
    /// Per-rank current total device graph budget (`GraphCensus`).
    pub fn rank_graph_budgets(&self) -> Vec<seismic::GraphCensus> {
        self.ranks.iter().map(|r| r.device.graph_budget()).collect()
    }

    /// True only if every rank's last submission executed the entire step
    /// through one recorded or replayed graph. Synchronous collective
    /// rendezvous and split submissions are direct execution.
    pub fn uses_whole_step_graph(&self) -> bool {
        self.ranks.len() >= 2 && self.ranks.iter().all(|r| r.worker.generations.whole_step)
    }

    /// Per-rank `(replayed, direct_fallback)` counts for whole-step `DirectGraph`
    /// submissions so far.
    pub fn rank_whole_step_graph_counts(&self) -> Vec<(u64, u64)> {
        self.ranks
            .iter()
            .map(|r| {
                let counters = r.worker.generations;
                (counters.captured, counters.direct)
            })
            .collect()
    }

    /// Per-rank `(recorded, updated)` CUDA graph replay counts so far.
    pub fn rank_graph_replays(&self) -> Vec<(u64, u64)> {
        self.ranks
            .iter()
            .map(|r| {
                let c = r.device.graph_replays();
                (c.recorded, c.updated)
            })
            .collect()
    }

    /// Active wire precision for whole-step `AllReduce` staging payloads.
    pub fn collective_wire_precision(&self) -> CollectiveWirePrecision {
        self.device_group.wire_precision()
    }

    /// Calibration-aware [`GroupLinkCurveBound`] for
    /// this sharded mesh (`LocalSingleRank` when `P == 1`, `Uncalibrated` until
    /// calibrated via [`Self::calibrate_link_curve`], or `Calibrated`).
    pub fn link_curve_bound(&self) -> &GroupLinkCurveBound {
        &self.link_curve_bound
    }

    /// Single-owner measured [`LinkCurve`] for this
    /// sharded mesh (`None` when `P == 1` or uncalibrated).
    pub fn link_curve(&self) -> Option<&LinkCurve> {
        self.link_curve_bound.calibrated_curve()
    }

    /// Calibrate this mesh's collective link curve strictly from measured
    /// authorized [`PairwiseLinks`] via
    /// [`PairwiseLinks::resolve_group_link_curve`].
    ///
    /// Leaves the existing bound unchanged if calibration fails.
    pub fn calibrate_link_curve(
        &mut self,
        links: &PairwiseLinks,
    ) -> Result<
        Option<&ResolvedGroupLinkCurve>,
        GroupLinkResolveError,
    > {
        let resolved = resolve_group_link_curve(&self.device_group, links)?;
        self.link_curve_bound = match resolved {
            None => GroupLinkCurveBound::LocalSingleRank,
            Some(resolved) => GroupLinkCurveBound::Calibrated(resolved),
        };
        Ok(match &self.link_curve_bound {
            GroupLinkCurveBound::Calibrated(resolved) => Some(resolved),
            GroupLinkCurveBound::LocalSingleRank
            | GroupLinkCurveBound::Uncalibrated { .. } => None,
        })
    }

    /// Explicitly select the wire precision for whole-step `AllReduce` staging
    /// payloads (`ExactF32` exact route or explicitly admitted `LossyBf16`).
    pub fn set_collective_wire_precision(&mut self, precision: CollectiveWirePrecision) {
        self.device_group
            .set_wire_precision(precision);
    }

    /// Configure an opt-in router diagnostic probe (`None` = zero overhead,
    /// restoring full whole-step and compiled-prefill execution).
    ///
    /// Invalidates cached per-rank graphs / pipelined banks only when structural
    /// graph instrumentation (`capture` exports or forced-input ports) changes;
    /// updating `forced_routes`/`forced_scores`/`override_ffn_input` payloads
    /// under the same masks reuses cached graphs across steps (e.g. `decode_0..15`).
    pub fn set_router_probe(&mut self, config: Option<RouterProbeConfig>) {
        self.router_probe = config;
        self.last_router_captures.clear();
    }

    /// Read the per-layer router captures recorded during the most recent probed step.
    pub fn last_router_captures(&self) -> &[LayerRouterCapture] {
        &self.last_router_captures
    }

    /// Take the per-layer router captures recorded during the most recent probed step.
    pub fn take_router_captures(&mut self) -> Vec<LayerRouterCapture> {
        std::mem::take(&mut self.last_router_captures)
    }

    /// Model hidden width (`H`).
    pub fn hidden(&self) -> u64 {
        self.hidden
    }

    /// True iff rank 0 carries a vision encoder runtime for multimodal inputs.
    pub fn supports_vision(&self) -> bool {
        self.ranks.first().is_some_and(|r| r.vision.is_some())
    }

    /// Encode one prepared image on rank 0's vision tower and return its
    /// `[output_rows, H]` F32 feature bytes on host for broadcast as
    /// [`ConditioningOverlay`]s across all `P` ranks.
    fn ensure_vision_bound(&mut self) -> Result<(), String> {
        let needs_bind = self
            .ranks
            .first()
            .and_then(|r| r.vision.as_deref())
            .is_some_and(|v| !v.is_bound());
        if !needs_bind {
            return Ok(());
        }
        let vision = &self.ranks[0].growth.vision;
        let scope = VramReclaimScope {
            rank: Some(0),
            min_reclaim_bytes: vision.resident.0.saturating_add(vision.upload),
        };
        self.retry_with_vram_reclaim(scope, |this| {
            let rank0 = this
                .ranks
                .first_mut()
                .ok_or("sharded mesh executor has no rank 0")?;
            let vision = rank0
                .vision
                .as_mut()
                .ok_or("sharded mesh executor has no vision encoder loaded")?;
            vision.ensure_program_bound(&rank0.charges, &rank0.attested, &rank0.definition)
        })
    }

    pub fn encode_vision(
        &mut self,
        prepared: &magnitude_family_contracts::PreparedVisionInput,
    ) -> Result<Vec<u8>, String> {
        if self.quarantined {
            return Err(
                "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                    .into(),
            );
        }
        self.ensure_vision_bound()?;
        let scope = VramReclaimScope {
            rank: Some(0),
            min_reclaim_bytes: 128 << 20,
        };
        self.retry_with_vram_reclaim(scope, |this| {
            let rank0 = this
                .ranks
                .first_mut()
                .ok_or("sharded mesh executor has no rank 0")?;
            let vision = rank0
                .vision
                .as_mut()
                .ok_or("sharded mesh executor has no vision encoder loaded")?;
            vision.encode(&rank0.charges, &rank0.attested, &rank0.definition, prepared)
        })
    }

    /// True iff rank 0 carries an admitted speculative drafter runtime
    /// (`NativeHeadProgram` or `NativeDraftProgram`).
    pub fn supports_drafter(&self) -> bool {
        self.ranks.first().is_some_and(|r| r.drafter.is_some())
    }

    /// The [`PlannedMethod`] prepared on rank 0's drafter (`PlannedMethod::Plain`
    /// when no drafter is loaded).
    pub fn drafter_method(&self) -> PlannedMethod {
        self.ranks
            .first()
            .and_then(|r| r.drafter.as_deref())
            .map_or(PlannedMethod::Plain, ShardedDrafterRuntime::method)
    }

    /// Maximum entry rows per single `Operation::Head` launch on rank 0's
    /// drafter (`None` when no drafter is loaded).
    pub fn drafter_max_entry_rows(&self) -> Option<usize> {
        self.ranks
            .first()
            .and_then(|r| r.drafter.as_deref())
            .map(ShardedDrafterRuntime::max_entry_rows)
    }

    #[cfg(test)]
    pub(crate) fn row_class_workspace_stats(
        &self,
        rank: usize,
        key: (u64, u64),
    ) -> Option<(u64, u64)> {
        let r = self.ranks.get(rank)?;

        r.program().row_workspace(key.0 as usize, key.1 as usize)
    }

    /// Rank 0's drafter resource domain ID (for constructing logical
    /// [`crate::FeatureRef`] handles).
    pub fn drafter_domain_id(&self) -> Option<crate::ResourceDomainId> {
        self.ranks
            .first()
            .and_then(|r| r.drafter.as_ref())
            .map(|d| d.domain_id().clone())
    }

    /// Allocate a fresh drafter [`magnitude_state::SequenceState`] on rank 0's
    /// `head_state` store.
    pub fn create_head_sequence(&self) -> Result<magnitude_state::SequenceState, String> {
        let rank0 = self
            .ranks
            .first()
            .ok_or("sharded mesh executor has no rank 0")?;
        let drafter = rank0
            .drafter
            .as_ref()
            .ok_or("sharded mesh executor has no drafter loaded")?;
        drafter.create_sequence()
    }

    /// Execute one rank-0 drafter transaction (`Operation::Head`) against
    /// `head_seq`, committing entry rows and returning proposed tokens in
    /// `Outcome::Head`.
    fn ensure_drafter_bound(&mut self) -> Result<(), String> {
        let needs_bind = self
            .ranks
            .first()
            .and_then(|r| r.drafter.as_deref())
            .is_some_and(|d| !d.is_bound());
        if !needs_bind {
            return Ok(());
        }
        let head = &self.ranks[0].growth.head;
        let scope = VramReclaimScope {
            rank: Some(0),
            min_reclaim_bytes: head.resident.0.saturating_add(head.upload),
        };
        self.retry_with_vram_reclaim(scope, |this| {
            let rank0 = this
                .ranks
                .first_mut()
                .ok_or("sharded mesh executor has no rank 0")?;
            let drafter = rank0
                .drafter
                .as_mut()
                .ok_or("sharded mesh executor has no drafter loaded")?;
            drafter.ensure_program_bound(&rank0.attested, &rank0.definition)
        })
    }

    pub fn step_drafter(
        &mut self,
        head_seq: magnitude_state::SequenceState,
        operation: &crate::Operation,
    ) -> Result<
        (magnitude_state::SequenceState, crate::Outcome),
        (Option<magnitude_state::SequenceState>, String),
    > {
        if self.quarantined {
            return Err((
                Some(head_seq),
                "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                    .into(),
            ));
        }
        if let Err(e) = self.ensure_drafter_bound() {
            return Err((Some(head_seq), e));
        }
        let scope = VramReclaimScope {
            rank: Some(0),
            min_reclaim_bytes: 128 << 20,
        };
        self.retry_stateful_with_vram_reclaim(scope, head_seq, |this, seq| {
            let Some(rank0) = this.ranks.first_mut() else {
                return Err((Some(seq), "sharded mesh executor has no rank 0".into()));
            };
            let Some(drafter) = rank0.drafter.as_mut() else {
                return Err((
                    Some(seq),
                    "sharded mesh executor has no drafter loaded".into(),
                ));
            };
            drafter.step(&rank0.attested, &rank0.definition, seq, operation)
        })
    }

    /// Reconcile rank 0's `head_seq` to `target_position` (truncating/forking
    /// back if `head_seq.position() > target_position`).
    pub fn reconcile_head_sequence(
        &self,
        head_seq: magnitude_state::SequenceState,
        target_position: usize,
    ) -> Result<magnitude_state::SequenceState, String> {
        let rank0 = self
            .ranks
            .first()
            .ok_or("sharded mesh executor has no rank 0")?;
        let drafter = rank0
            .drafter
            .as_ref()
            .ok_or("sharded mesh executor has no drafter loaded")?;
        drafter.reconcile_sequence(head_seq, target_position)
    }

    /// Execute one real sharded forward step (prefill or decode) of `tokens`
    /// starting at `seq.position()` across all `P` GPUs.
    pub fn step_tokens(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        collect_full_logits: bool,
    ) -> Result<(MeshSequenceState, MeshStepOutput), String> {
        self.step_tokens_recoverable(seq, tokens, collect_full_logits)
            .map_err(|(_, e)| e)
    }

    /// Like [`Self::step_tokens`], returning the unmutated [`MeshSequenceState`]
    /// alongside the error on failure so callers can retry the same live
    /// sequence after a recoverable `NotSubmitted` launch refusal.
    pub fn step_tokens_recoverable(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        collect_full_logits: bool,
    ) -> Result<(MeshSequenceState, MeshStepOutput), (MeshSequenceState, String)> {
        self.step_tokens_with_coords_recoverable(seq, tokens, None, collect_full_logits)
    }

    /// Like [`Self::step_tokens_recoverable`], accepting optional explicit
    /// per-row `[i32; 3]` coordinates (defaults to `[pos, pos, pos]` when
    /// `coords` is `None`).
    pub fn step_tokens_with_coords_recoverable(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        collect_full_logits: bool,
    ) -> Result<(MeshSequenceState, MeshStepOutput), (MeshSequenceState, String)> {
        let launch_work = if tokens.len() > 1 {
            crate::operation::LaunchWork::Prompt
        } else {
            crate::operation::LaunchWork::Generation
        };
        self.step_tokens_with_work_recoverable(
            seq,
            tokens,
            coords,
            None,
            collect_full_logits,
            launch_work,
        )
    }

    fn max_streamed_rows(&self, tokens_len: usize, mode: StreamedChunkMode) -> Option<usize> {
        let min_bank_decode_rows = self
            .ranks
            .iter()
            .filter_map(|r| r.bank.as_ref())
            .filter(|b| !b.all_whole_published())
            .map(|b| usize::try_from(b.plan().decode_rows()).unwrap_or(1).max(1))
            .min();
        max_streamed_rows_for(tokens_len, min_bank_decode_rows, mode)
    }

    /// Execute one sharded multi-GPU speculative verification step (`M = K + 1`
    /// tokens: `committed` exact rows + `acceptable` proposed rows) across all
    /// `P` ranks, returning the **uncommitted** [`MeshVerifyAdvance`]
    /// and per-row [`MeshVerifyOutput`].
    ///
    /// Call [`Self::commit_verify`] with `accepted` rows once the caller decides
    /// acceptance, or [`Self::abort_verify`] to roll back all tentative rows.
    #[allow(clippy::too_many_arguments)]
    pub fn step_verify(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        committed: usize,
        acceptable: usize,
        collect_full_logits: bool,
        capture_features: bool,
    ) -> Result<(MeshVerifyAdvance, MeshVerifyOutput), (MeshSequenceState, String)> {
        self.step_verify_with_conditioning(
            seq,
            tokens,
            coords,
            None,
            committed,
            acceptable,
            tokens.len(),
            collect_full_logits,
            capture_features,
            crate::operation::LaunchWork::Generation,
        )
    }

    /// Like [`Self::step_verify`], also accepting optional multimodal
    /// [`ConditioningOverlay`]s, explicit `out_rows` (`1` for feature-capturing
    /// prefill or `tokens.len()` for multi-row verify), and [`crate::operation::LaunchWork`].
    #[allow(clippy::too_many_arguments)]
    pub fn step_verify_with_conditioning(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        committed: usize,
        acceptable: usize,
        out_rows: usize,
        collect_full_logits: bool,
        capture_features: bool,
        launch_work: crate::operation::LaunchWork,
    ) -> Result<(MeshVerifyAdvance, MeshVerifyOutput), (MeshSequenceState, String)> {
        if committed.saturating_add(acceptable) != tokens.len() {
            return Err((
                seq,
                format!(
                    "step_verify committed ({committed}) + acceptable ({acceptable}) != tokens.len() ({})",
                    tokens.len()
                ),
            ));
        }
        if out_rows != 1 && out_rows != tokens.len() {
            return Err((
                seq,
                format!(
                    "step_verify out_rows ({out_rows}) must be 1 or tokens.len() ({})",
                    tokens.len()
                ),
            ));
        }
        match self.step_internal(
            seq,
            tokens,
            coords,
            conditioning,
            collect_full_logits,
            launch_work,
            StepAdvanceMode::Verify {
                committed,
                acceptable,
                out_rows,
                capture_features,
            },
        )? {
            StepInternalOutput::Verify(advance, out) => Ok((advance, out)),
            StepInternalOutput::Committed(..) => {
                unreachable!("StepAdvanceMode::Verify always returns Verify")
            }
        }
    }

    /// Atomically commit `accepted` rows of an uncommitted verify `advance`
    /// across all `P` ranks, rolling back the rejected `M - accepted` KV and
    /// recurrent rows and recording strictly the accepted prefix token IDs into
    /// NGram history in lockstep. When `accepted == 0`, aborts all tentative
    /// rows, appends zero NGram tokens, and returns the unchanged
    /// [`MeshSequenceState`].
    fn commit_verify_recoverable(
        &mut self,
        advance: MeshVerifyAdvance,
        accepted: usize,
    ) -> Result<MeshSequenceState, (MeshSequenceState, String)> {
        match advance.kind {
            MeshVerifyAdvanceKind::Single {
                advance,
                ngram_tokens,
            } => match self.mesh_state.commit(advance, accepted) {
                Ok(MeshAdvanceResolution::Committed(mut next_seq)) => {
                    if let Some(tokens) = ngram_tokens {
                        assert!(
                            accepted <= tokens.len(),
                            "invariant violated: commit_verify accepted ({accepted}) exceeds staged verify tokens ({})",
                            tokens.len()
                        );
                        next_seq.record_committed_tokens(&tokens[..accepted]);
                    }
                    Ok(next_seq)
                }
                Ok(MeshAdvanceResolution::Aborted(seq)) => {
                    drop(ngram_tokens);
                    Ok(seq)
                }
                Err((seq_back, e)) => Err((seq_back, format!("mesh KV commit_verify: {e}"))),
            },
            MeshVerifyAdvanceKind::Chunked {
                tx,
                work_seq,
                start_position,
                total_rows,
                checkpoints,
            } => {
                if accepted == 0 {
                    return Ok(tx.abort(work_seq));
                }
                if accepted > total_rows {
                    return Err((
                        tx.abort(work_seq),
                        format!(
                            "commit_verify accepted ({accepted}) exceeds chunked verify rows ({total_rows})"
                        ),
                    ));
                }
                if accepted == total_rows {
                    return Ok(tx.commit(work_seq));
                }
                let target_pos = start_position + accepted;
                if let Some((_, cp)) = checkpoints.iter().find(|(pos, _)| *pos == target_pos) {
                    let forked = cp.fork();
                    drop(work_seq);
                    return Ok(tx.commit(forked));
                }
                let cp = work_seq.checkpoint();
                match cp.fork_at(target_pos) {
                    Ok(forked) => {
                        drop(work_seq);
                        Ok(tx.commit(forked))
                    }
                    Err(err) => Err((tx.abort(work_seq), format!("mesh KV commit_verify: {err}"))),
                }
            }
        }
    }

    pub fn commit_verify(
        &mut self,
        advance: MeshVerifyAdvance,
        accepted: usize,
    ) -> Result<MeshSequenceState, String> {
        self.commit_verify_recoverable(advance, accepted)
            .map_err(|(_seq_back, err)| err)
    }

    /// Abort an uncommitted verify `advance` across all `P` ranks, releasing
    /// every tentative row, discarding staged verify token IDs (appending none
    /// to NGram history), and returning the unchanged [`MeshSequenceState`].
    pub fn abort_verify(&mut self, advance: MeshVerifyAdvance) -> MeshSequenceState {
        match advance.kind {
            MeshVerifyAdvanceKind::Single {
                advance,
                ngram_tokens,
            } => {
                drop(ngram_tokens);
                self.mesh_state.abort(advance)
            }
            MeshVerifyAdvanceKind::Chunked { tx, work_seq, .. } => tx.abort(work_seq),
        }
    }

    /// Execute one real sharded forward step with explicit caller [`LaunchWork`]
    /// (`Prompt` vs `Generation`), independent of row count (so 1-row prompt
    /// tails stay `LaunchWork::Prompt` and multi-row verify stays
    /// `LaunchWork::Generation`), and optional [`ConditioningOverlay`] slices
    /// injected onto the Layer-0 residual buffer on all `P` ranks.
    pub fn step_tokens_with_work_recoverable(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        collect_full_logits: bool,
        launch_work: crate::operation::LaunchWork,
    ) -> Result<(MeshSequenceState, MeshStepOutput), (MeshSequenceState, String)> {
        match self.step_internal(
            seq,
            tokens,
            coords,
            conditioning,
            collect_full_logits,
            launch_work,
            StepAdvanceMode::CommitAll,
        )? {
            StepInternalOutput::Committed(seq_after, out) => Ok((seq_after, out)),
            StepInternalOutput::Verify(..) => {
                unreachable!("StepAdvanceMode::CommitAll always returns Committed")
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_internal(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        conditioning: Option<&[ConditioningOverlay<'_>]>,
        collect_full_logits: bool,
        launch_work: crate::operation::LaunchWork,
        advance_mode: StepAdvanceMode,
    ) -> Result<StepInternalOutput, (MeshSequenceState, String)> {
        let is_verify = matches!(advance_mode, StepAdvanceMode::Verify { .. });
        let (out_rows, capture_features) = match advance_mode {
            StepAdvanceMode::CommitAll => (1usize, false),
            StepAdvanceMode::Verify {
                out_rows,
                capture_features,
                ..
            } => (out_rows.max(1), capture_features),
        };
        let t0 = Instant::now();
        // Reject immediately if this executor is permanently quarantined,
        // BEFORE any graph allocation, KV provision, or device access.
        if self.quarantined {
            return Err((
                seq,
                "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                    .into(),
            ));
        }
        // Validate whole-call inputs BEFORE any chunking or submission so
        // empty tokens, mismatched coords, invalid overlays, and context
        // overflow fail cleanly without panicking on slice bounds or
        // committing a partial prefix.
        let position = seq.position();
        if let Err(err) = validate_step_inputs(position, self.max_seq_len, tokens, coords) {
            return Err((seq, err));
        }
        if let Err(err) = validate_conditioning_overlays(tokens.len(), self.hidden, conditioning) {
            return Err((seq, err));
        }

        let has_recurrent_state = self.ranks.iter().any(|rank|
            !rank.state_plan.target_state().recurrent_components.is_empty()
        );

        // Unified streamed-bank chunking driven by one `max_streamed_rows(mode)`
        // policy covering BOTH `Prefill` (`CommitAll`) and `Verify` (`step_verify`
        // and `step_tokens_all_row_logits`). Cut points never split inside a
        // bidirectional conditioning overlay (failing closed if an overlay
        // exceeds max chunk capacity).
        let chunk_mode = match advance_mode {
            StepAdvanceMode::CommitAll => StreamedChunkMode::Prefill,
            StepAdvanceMode::Verify { acceptable, .. } => StreamedChunkMode::Verify { acceptable },
        };
        if let Some(max_chunk_rows) = self.max_streamed_rows(tokens.len(), chunk_mode) {
            let mut chunks = match plan_streamed_chunks(tokens.len(), max_chunk_rows, conditioning) {
                Ok(chunks) => chunks,
                Err(err) => return Err((seq, err)),
            };
            let row_bytes = (self.hidden as usize) * 4;
            match advance_mode {
                StepAdvanceMode::CommitAll => {
                    self.streamed_decode_tail_steps += 1;
                    return run_transactional_chunks(
                        self,
                        t0,
                        seq,
                        tokens,
                        coords,
                        &chunks,
                        collect_full_logits,
                        |this, forked| {
                            let scope = VramReclaimScope {
                                rank: None,
                                min_reclaim_bytes: 128 << 20,
                            };
                            this.retry_stateful_with_vram_reclaim(scope, forked, |exec, seq| {
                                let devices: Vec<&Device> =
                                    exec.ranks.iter().map(|r| &r.device).collect();
                                relocate_mesh_blocked_tails(&mut exec.mesh_state, &devices, seq)
                                    .map_err(|(s, e)| (Some(s), e))
                            })
                            .map_err(|(s, e)| (s.expect("blocked-tail relocate preserves seq"), e))
                        },
                        |this, cur_seq, range, chunk_tokens, chunk_coords, chunk_full_logits| {
                            let chunk_cond = conditioning.map(|overlays| {
                                slice_conditioning_overlays(
                                    overlays,
                                    range.start,
                                    range.end,
                                    row_bytes,
                                )
                            });
                            let chunk_cond_slice = chunk_cond
                                .as_deref()
                                .filter(|overlays| !overlays.is_empty());
                            this.step_tokens_with_work_recoverable(
                                cur_seq,
                                chunk_tokens,
                                chunk_coords,
                                chunk_cond_slice,
                                chunk_full_logits,
                                launch_work,
                            )
                        },
                    )
                    .map(|(s, o)| StepInternalOutput::Committed(s, o));
                }
                StepAdvanceMode::Verify {
                    committed,
                    acceptable,
                    out_rows,
                    capture_features,
                } => {
                    // For recurrent models with speculative `acceptable > 0`, split
                    // the acceptable tail into single-row checkpoints so any
                    // `accepted in 0..=tokens.len()` commits cleanly.
                    if acceptable > 0 && has_recurrent_state {
                        let prefix_chunks = match plan_streamed_chunks(
                            committed,
                            max_chunk_rows,
                            conditioning,
                        ) {
                            Ok(c) => c,
                            Err(err) => return Err((seq, err)),
                        };
                        chunks = prefix_chunks;
                        for row in committed..tokens.len() {
                            chunks.push(row..row + 1);
                        }
                    }
                    self.streamed_decode_tail_steps += 1;
                    let start_position = seq.position();
                    let (tx, forked) = seq.begin_transaction();
                    let mut cur_seq = {
                        let scope = VramReclaimScope {
                            rank: None,
                            min_reclaim_bytes: 128 << 20,
                        };
                        match self.retry_stateful_with_vram_reclaim(scope, forked, |exec, s| {
                            let devices: Vec<&Device> =
                                exec.ranks.iter().map(|r| &r.device).collect();
                            relocate_mesh_blocked_tails(&mut exec.mesh_state, &devices, s)
                                .map_err(|(sb, e)| (Some(sb), e))
                        }) {
                            Ok(relocated) => relocated,
                            Err((failed, err)) => {
                                return Err((
                                    tx.abort(failed.expect("blocked-tail relocate preserves seq")),
                                    err,
                                ));
                            }
                        }
                    };
                    let all_rows = out_rows == tokens.len();
                    let mut agg_timing = MeshStepTiming::default();
                    let mut agg_argmax = Vec::with_capacity(out_rows);
                    let mut agg_reductions =
                        collect_full_logits.then(|| Vec::with_capacity(out_rows));
                    let mut agg_full_logits =
                        collect_full_logits.then(|| Vec::with_capacity(out_rows));
                    let mut agg_features: Option<crate::FeatureRows> = None;
                    let mut checkpoints = Vec::new();
                    let total_chunks = chunks.len();
                    for (chunk_idx, range) in chunks.into_iter().enumerate() {
                        let is_last = chunk_idx + 1 == total_chunks;
                        let chunk_len = range.len();
                        let chunk_tokens = &tokens[range.clone()];
                        let chunk_coords = coords.map(|c| &c[range.clone()]);
                        let chunk_cond = conditioning.map(|overlays| {
                            slice_conditioning_overlays(overlays, range.start, range.end, row_bytes)
                        });
                        let chunk_cond_slice = chunk_cond
                            .as_deref()
                            .filter(|overlays| !overlays.is_empty());
                        let chunk_out_rows = if all_rows { chunk_len } else { 1 };
                        let chunk_collect_logits =
                            collect_full_logits && (all_rows || is_last);
                        let (chunk_adv, chunk_out) = match self.step_verify_with_conditioning(
                            cur_seq,
                            chunk_tokens,
                            chunk_coords,
                            chunk_cond_slice,
                            chunk_len,
                            0,
                            chunk_out_rows,
                            chunk_collect_logits,
                            capture_features,
                            launch_work,
                        ) {
                            Ok(done) => done,
                            Err((failed_seq, err)) => return Err((tx.abort(failed_seq), err)),
                        };
                        cur_seq = match self.commit_verify_recoverable(chunk_adv, chunk_len) {
                            Ok(next) => next,
                            Err((failed_seq, err)) => return Err((tx.abort(failed_seq), err)),
                        };
                        if acceptable > 0 && has_recurrent_state && !is_last {
                            checkpoints.push((cur_seq.position(), cur_seq.checkpoint()));
                        }
                        agg_timing.accumulate_chunk(chunk_out.timing);
                        if all_rows {
                            agg_argmax.extend(chunk_out.argmax_tokens);
                            if let (Some(dst), Some(src)) =
                                (&mut agg_reductions, chunk_out.reductions)
                            {
                                dst.extend(src);
                            }
                            if let (Some(dst), Some(src)) =
                                (&mut agg_full_logits, chunk_out.full_logits)
                            {
                                dst.extend(src);
                            }
                        } else if is_last {
                            agg_argmax = chunk_out.argmax_tokens;
                            agg_reductions = chunk_out.reductions;
                            agg_full_logits = chunk_out.full_logits;
                        }
                        if let Some(chunk_feats) = chunk_out.features {
                            agg_features = Some(match agg_features {
                                None => chunk_feats,
                                Some(prev) => match prev.concat(&chunk_feats) {
                                    Ok(joined) => joined,
                                    Err(err) => return Err((tx.abort(cur_seq), err.to_string())),
                                },
                            });
                        }
                    }
                    let timing =
                        agg_timing.finalize_with_wall_ms(t0.elapsed().as_secs_f64() * 1e3);
                    return Ok(StepInternalOutput::Verify(
                        MeshVerifyAdvance {
                            kind: MeshVerifyAdvanceKind::Chunked {
                                tx,
                                work_seq: cur_seq,
                                start_position,
                                total_rows: tokens.len(),
                                checkpoints,
                            },
                        },
                        MeshVerifyOutput {
                            argmax_tokens: agg_argmax,
                            reductions: agg_reductions,
                            full_logits: agg_full_logits,
                            features: agg_features,
                            timing,
                        },
                    ));
                }
            }
        }

        let rows = tokens.len() as u64;
        let p = self.ranks.len();

        // A split leases a scratch bank if any participant carries
        // recurrent state. No rank may choose a different part count.
        let has_conditioning = conditioning.is_some_and(|o| !o.is_empty());
        let mut schedule = if self.has_any_streamed_bank {
            PrefillDecision::StreamedBank
        } else if self.is_pipelined_prefill_quarantined() {
            PrefillDecision::Quarantined
        } else if p != 2 || !self.device_group.supports_pipelined_prefill() {
            PrefillDecision::NoCopyEngine
        } else if rows <= 1 || is_verify || out_rows != 1 || capture_features
            || has_conditioning || self.rank_fault.is_some()
            || self.fail_next_direct_after_external_ops.is_some()
        {
            PrefillDecision::Ineligible
        } else {
            self.copy_engine_prefill_schedule.resolve(
                rows, self.router_probe.is_some(), self.ranks.iter().any(|rank| rank.has_selection),
            )
        };

        let seq = if !seq.blocked_tails().is_empty() {
            let scope = VramReclaimScope {
                rank: None,
                min_reclaim_bytes: 128 << 20,
            };
            match self.retry_stateful_with_vram_reclaim(scope, seq, |exec, s| {
                let devices: Vec<&Device> = exec.ranks.iter().map(|r| &r.device).collect();
                relocate_mesh_blocked_tails(&mut exec.mesh_state, &devices, s)
                    .map_err(|(sb, e)| (Some(sb), e))
            }) {
                Ok(relocated) => relocated,
                Err((seq_back, e)) => {
                    return Err((
                        seq_back.expect("blocked-tail relocate preserves seq"),
                        format!("mesh KV blocked-tail relocate: {e}"),
                    ));
                }
            }
        } else {
            seq
        };
        let demands = seq.demands(tokens.len());
        let provision_scope = VramReclaimScope {
            rank: None,
            min_reclaim_bytes: 128 << 20,
        };
        if schedule == PrefillDecision::TwoMicrobatch && has_recurrent_state {
            let mut banks_exhausted = false;
            let res2 = self.retry_with_vram_reclaim(provision_scope, |this| {
                match this.mesh_state.provision(&demands, 2) {
                    Ok(()) => Ok(()),
                    Err(magnitude_state::Error::BanksExhausted { .. }) => {
                        banks_exhausted = true;
                        Err("banks exhausted".into())
                    }
                    Err(e) => Err(format!("mesh KV provision: {e}")),
                }
            });
            if banks_exhausted {
                schedule = PrefillDecision::ScratchUnavailable;
                if let Err(e) = self.retry_with_vram_reclaim(provision_scope, |this| {
                    this.mesh_state
                        .provision(&demands, 1)
                        .map_err(|e| format!("mesh KV provision: {e}"))
                }) {
                    return Err((seq, e));
                }
            } else if let Err(e) = res2 {
                return Err((seq, e));
            }
        } else if let Err(e) = self.retry_with_vram_reclaim(provision_scope, |this| {
            this.mesh_state
                .provision(&demands, 1)
                .map_err(|e| format!("mesh KV provision: {e}"))
        }) {
            return Err((seq, e));
        }
        let advance = match advance_mode {
            StepAdvanceMode::CommitAll => self.mesh_state.prepare_advance(seq, tokens.len()),
            StepAdvanceMode::Verify {
                committed,
                acceptable,
                ..
            } => self
                .mesh_state
                .prepare_advance_rows(seq, committed, acceptable, 0),
        };
        let advance = match advance {
            Ok(adv) => adv,
            Err((seq_back, e)) => return Err((seq_back, format!("mesh KV advance: {e}"))),
        };
        let scratch_bank = if schedule == PrefillDecision::TwoMicrobatch
            && has_recurrent_state
        {
            match self.mesh_state.acquire_scratch_bank() {
                Ok(b) => Some(b),
                Err(magnitude_state::Error::BanksExhausted { .. }) => {
                    schedule = PrefillDecision::ScratchUnavailable;
                    None
                }
                Err(e) => {
                    let seq_back = self.mesh_state.abort(advance);
                    return Err((seq_back, format!("mesh scratch recurrent bank: {e}")));
                }
            }
        } else {
            None
        };
        self.last_prefill = schedule;

        let split = schedule == PrefillDecision::TwoMicrobatch;
        let overlays = OwnedOverlays::from_host(conditioning);
        let dispatch_scope = VramReclaimScope {
            rank: None,
            min_reclaim_bytes: 128 << 20,
        };
        let (ranks, is_prefill, t1, t_upload_end) =
            match self.retry_with_vram_reclaim(dispatch_scope, |this| {
                let t1 = Instant::now();
                let launches = this
                    .ranks
                    .iter_mut()
                    .map(|rank| {
                        let features = capture_features && rank.rank == 0;
                        let mut demand = if rank.vocab_len == 0 {
                            Demand::NONE
                        } else if collect_full_logits {
                            Demand::LOGITS
                        } else {
                            Demand::SELECT
                        };
                        if features {
                            demand |= Demand::FEATURES;
                        }
                        let mut parts = if split {
                            RankLaunch::prepare_split(
                                &mut rank.state_cache,
                                &this.mesh_state,
                                &advance,
                                rank.rank,
                                &rank.state_plan,
                                tokens,
                                coords,
                                demand,
                                scratch_bank.as_ref(),
                                this.ngram_max_context,
                            )?
                            .into_iter()
                            .collect()
                        } else {
                            vec![RankLaunch::prepare(
                                &mut rank.state_cache,
                                &this.mesh_state,
                                &advance,
                                rank.rank,
                                &rank.state_plan,
                                &rank.definition.decoder,
                                tokens,
                                coords,
                                out_rows,
                                if features { tokens.len() } else { 0 },
                                demand,
                                this.ngram_max_context,
                                overlays.clone(),
                            )?]
                        };
                        for part in &mut parts {
                            part.set_router_probe(this.router_probe.clone());
                        }
                        Ok(parts)
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                let is_prefill = launches[0][0].plan_key().row_class.is_prefill();
                let t_upload_end = Instant::now();
                let ranks = this.dispatch_ranks(launches, capture_features)?;
                Ok((ranks, is_prefill, t1, t_upload_end))
            }) {
                Ok(done) => done,
                Err(err) => {
                    // A split launch may still reference its intermediate recurrent
                    // bank. Never put that bank back into the allocator in this case.
                    if self.quarantined {
                        std::mem::forget(scratch_bank);
                    }
                    return Err((self.mesh_state.abort(advance), err));
                }
            };
        if self.has_any_streamed_bank && is_prefill {
            self.streamed_grouped_steps += 1;
        }
        drop(scratch_bank);
        let t_queue_end = ranks
            .iter()
            .map(|r| r.started)
            .min()
            .expect("nonempty mesh");
        let t2 = ranks
            .iter()
            .map(|r| r.submitted)
            .max()
            .expect("nonempty mesh");
        let t3 = ranks
            .iter()
            .map(|r| r.completed)
            .max()
            .expect("nonempty mesh");
        let t4 = t3;
        let result = self.readout(ranks, out_rows, collect_full_logits);
        let (argmax_tokens, reductions, full_logits, features) = match result {
            Ok(result) => result,
            Err(e) => return Err((self.mesh_state.abort(advance), e)),
        };
        let t5 = Instant::now();
        let has_ngram = self.ngram_max_context != 0;
        let host_upload_ms = (t_upload_end - t1).as_secs_f64() * 1e3;
        let host_queue_ms = (t_queue_end - t_upload_end).as_secs_f64() * 1e3;
        let host_submit_ms = (t2 - t_queue_end).as_secs_f64() * 1e3;
        let host_enqueue_ms = (t2 - t1).as_secs_f64() * 1e3;
        let device_drain_ms = (t3 - t2).as_secs_f64() * 1e3;
        let first_launch_to_last_done_ms = (t3 - t_queue_end).as_secs_f64() * 1e3;
        let readout_ms = (t5 - t4).as_secs_f64() * 1e3;

        if is_verify {
            let t6 = Instant::now();
            let other_host_ms = ((t1 - t0) + (t4 - t3) + (t6 - t5)).as_secs_f64() * 1e3;
            let wall_ms = (t6 - t0).as_secs_f64() * 1e3;
            return Ok(StepInternalOutput::Verify(
                MeshVerifyAdvance {
                    kind: MeshVerifyAdvanceKind::Single {
                        advance,
                        ngram_tokens: has_ngram.then(|| tokens.to_vec()),
                    },
                },
                MeshVerifyOutput {
                    argmax_tokens,
                    reductions,
                    full_logits,
                    features,
                    timing: MeshStepTiming {
                        host_enqueue_ms,
                        host_upload_ms,
                        host_queue_ms,
                        host_submit_ms,
                        device_drain_ms,
                        first_launch_to_last_done_ms,
                        readout_ms,
                        other_host_ms,
                        wall_ms,
                    },
                },
            ));
        }

        // 10. Atomically commit KV state across all P ranks as the final step
        //     once every fallible readout, Tier-0 sync, and recycle operation
        //     has succeeded.
        let mut next_seq = match self.mesh_state.commit_all(advance) {
            Ok(MeshAdvanceResolution::Committed(next_seq)) => next_seq,
            Ok(_) => {
                unreachable!("MeshStateStore::commit_all always returns Committed");
            }
            Err((seq_back, e)) => {
                return Err((seq_back, format!("mesh KV commit: {e}")));
            }
        };
        if has_ngram {
            let blocking = self.ranks[0].definition.vision.is_some()
                && crate::operators::row_rules(&self.ranks[0].definition.decoder)
                    .into_iter()
                    .any(|(_, hash)| hash.media == magnitude_family_contracts::NGramMedia::Blocking);
            if let Some(overlays) = conditioning.filter(|_| blocking) {
                next_seq.record_committed_tokens_with_media(tokens, |i| {
                    overlays.iter().any(|ov| i >= ov.row_start && i < ov.row_end)
                });
            } else {
                next_seq.record_committed_tokens(tokens);
            }
        }
        let t6 = Instant::now();
        let other_host_ms = ((t1 - t0) + (t4 - t3) + (t6 - t5)).as_secs_f64() * 1e3;
        let wall_ms = (t6 - t0).as_secs_f64() * 1e3;

        Ok(StepInternalOutput::Committed(
            next_seq,
            MeshStepOutput {
                argmax_token: argmax_tokens[0],
                reduction: reductions.and_then(|mut v| v.pop()),
                full_logits: full_logits.and_then(|mut v| v.pop()),
                timing: MeshStepTiming {
                    host_enqueue_ms,
                    host_upload_ms,
                    host_queue_ms,
                    host_submit_ms,
                    device_drain_ms,
                    first_launch_to_last_done_ms,
                    readout_ms,
                    other_host_ms,
                    wall_ms,
                },
            },
        ))
    }

    fn dispatch_ranks(
        &mut self,
        launches: Vec<Vec<RankLaunch>>,
        capture_features: bool,
    ) -> Result<Vec<RankOutput>, String> {
        let rank_fault = self.rank_fault.take();
        let wire = match self.collective_wire_precision() {
            CollectiveWirePrecision::ExactF32 => CollectivePrecisionPolicy::DeterministicF32,
            CollectiveWirePrecision::LossyBf16 => CollectivePrecisionPolicy::LossyBf16,
        };
        let target = self
            .device_group
            .collective_target(&self.link_curve_bound)?;
        let parts = launches.first().map_or(0, Vec::len);
        if launches.len() != self.ranks.len() || launches.iter().any(|rank| rank.len() != parts) {
            return Err("mismatched mesh participation".into());
        }
        let mut capture = parts == 1;
        let mut participation = Vec::with_capacity(parts * self.ranks.len());
        for (rank, launches) in self.ranks.iter().zip(&launches) {
            let program = rank.program();
            for launch in launches {
                let key = launch.plan_key();
                capture &= program.permits_whole_step(key.row_class);
                participation.push(program.rank_participation(
                    &target, key.row_class, key.demand(), launch.overlay_count(),
                )?);
            }
        }
        let shared = RankExchanges::agree(
            &target, self.ranks.len(), parts, participation, &mut self.device_group, capture,
        );
        self.quarantined |= self.device_group.is_unfenced();
        let shared = shared?;
        let ranks = &mut self.ranks;
        let group = &mut self.device_group;
        let bound = &self.link_curve_bound;
        let (serve, dispatchers) = group.rank_dispatchers(bound, shared.commands(parts))?;
        // A rank may refuse the first part while a peer enters the second.
        // Local submit counters can never prove common retirement after that.
        let first_generation = self.next_step_generation;
        self.next_step_generation = first_generation
            .checked_add(launches[0].len() as u64)
            .expect("mesh step generations exhausted");
        let mut submitted = 0;
        let mut failures = Vec::new();
        for ((rank, parts), dispatcher) in ranks.iter_mut().zip(launches).zip(dispatchers) {
            let work = RankWork {
                exchanges: Arc::clone(&shared),
                first_generation,
                fault: rank_fault.and_then(|(id, stage)| (rank.rank == id).then_some(stage)),
                parts,
                dispatcher: Box::new(dispatcher),
                wire,
                capture_features,
            };
            if let Err(e) = rank.worker.issue(work) {
                self.quarantined = true;
                failures.push(e);
                break;
            }
            submitted += 1;
        }
        // Failed senders release their endpoints. The communicator drops all
        // rendezvous on any peer error, then every issued rank is drained.
        if let Err(err) = serve() {
            failures.push(err);
        }
        self.quarantined |= group.is_unfenced();
        let mut outputs = Vec::with_capacity(submitted);
        for rank in ranks.iter_mut().take(submitted) {
            match rank.worker.receive() {
                Ok(result) => outputs.push(result),
                Err(err) => {
                    self.quarantined |=
                        rank.worker.is_poisoned() || rank.worker.generations.unfenced;
                    failures.push(err);
                }
            }
        }
        if !failures.is_empty() {
            return Err(failures.join(", "));
        }
        if let Some((rank, ops)) = self.fail_next_direct_after_external_ops.take() {
            return Err(format!(
                "rank {rank} failed after {ops} external operations"
            ));
        }
        if let Some(fault) = self.fail_next_pipelined_fault.take() {
            self.quarantined |= matches!(
                fault,
                PipelinedPrefillFault::OnDrain
                    | PipelinedPrefillFault::AfterFirstRankIssue { unfenced: true }
                    | PipelinedPrefillFault::AllRowReadoutAfterFirstRankIssue {
                        unfenced: true,
                        ..
                    }
            );
            return Err(format!("pipelined prefill failed: {fault:?}"));
        }
        Ok(outputs)
    }

    fn readout(
        &mut self,
        mut outputs: Vec<RankOutput>,
        rows: usize,
        publish: bool,
    ) -> Result<MeshReadout, String> {
        let features = outputs[0].features.take();
        let mut captures = BTreeMap::new();
        for output in &mut outputs {
            for (layer_index, capture) in output.captures.drain(..) {
                let hidden = self.hidden as usize;
                let rows = capture.pre_ffn_residual.len() / hidden;
                let selected = capture.routes.len() / rows;
                let layer = captures
                    .entry(layer_index)
                    .or_insert_with(|| LayerRouterCapture {
                        layer_index,
                        rows,
                        hidden,
                        selected,
                        ranks: Vec::with_capacity(self.ranks.len()),
                    });
                layer.ranks.push(capture);
            }
        }
        self.last_router_captures = captures.into_values().collect();
        let mut tokens = Vec::with_capacity(rows);
        let mut reductions = publish.then(|| Vec::with_capacity(rows));
        let mut full_logits = publish.then(|| Vec::with_capacity(rows));
        for row in 0..rows {
            let mut maxima = Vec::with_capacity(outputs.len());
            let mut summaries = Vec::new();
            let mut full = publish.then(|| vec![0.0; self.vocab as usize]);
            for (rank, output) in self.ranks.iter().zip(&outputs) {
                if rank.vocab_len == 0 {
                    continue;
                }
                let output = output.readout.as_ref().ok_or("missing rank readout")?;
                let (data, stride) = match output {
                    RankReadout::Logits(bytes) => (bytes, rank.vocab_len as usize * 4),
                    RankReadout::Winners(bytes) => (bytes, 8),
                };
                if !data.len().is_multiple_of(stride) || data.len() / stride != rows {
                    return Err(format!(
                        "rank {} returned {} bytes for {rows} rows with stride {stride}",
                        rank.rank,
                        data.len()
                    ));
                }
                let start = row * stride;
                let raw = &data[start..start + stride];
                let (value, idx) = match (output, &mut full) {
                    (RankReadout::Logits(_), Some(full)) => {
                        let best = decode_rank_logits_into(
                            rank.rank,
                            rank.vocab_start,
                            rank.vocab_len,
                            raw,
                            full,
                        )?;
                        let v = rank.vocab_start as usize;
                        let width = rank.vocab_len as usize;
                        let shard = crate::mesh::VocabShard {
                            range: magnitude_cost_model::IndexRange::new(
                                rank.vocab_start,
                                rank.vocab_start + rank.vocab_len,
                            ),
                            alignment: self.shard_plan.ranks[rank.rank].vocab.alignment,
                            total_vocab: self.vocab,
                        };
                        summaries.push(LocalLogitSummary::from_local_logits(
                            rank.rank,
                            &shard,
                            &full[v..v + width],
                            1.0,
                            64,
                        )?);
                        best
                    }
                    (RankReadout::Winners(_), None) => {
                        let score = f32::from_le_bytes(raw[..4].try_into().expect("score word"));
                        let token = u32::from_le_bytes(raw[4..].try_into().expect("index word"));
                        if u64::from(token) >= rank.vocab_len {
                            return Err(format!(
                                "rank {} produced invalid winner {token} with score {score}",
                                rank.rank
                            ));
                        }
                        (score, token)
                    }
                    _ => {
                        return Err(format!(
                            "rank {} returned the wrong readout kind",
                            rank.rank
                        ));
                    }
                };
                maxima.push((rank.rank, rank.vocab_start, value, idx));
            }
            tokens.push(reduce_shard_argmax(&maxima)?);
            if let Some(reductions) = &mut reductions {
                reductions.push(GlobalLogitReduction::reduce(&summaries, 1.0, 64)?);
            }
            if let Some(full) = full {
                full_logits
                    .as_mut()
                    .expect("publish full logits")
                    .push(full);
            }
        }
        Ok((tokens, reductions, full_logits, features))
    }
}

#[derive(Default, Clone, Copy)]
struct RankGenerations {
    issued: u64,
    settled: u64,
    whole_step: bool,
    unfenced: bool,
    captured: u64,
    direct: u64,
}

enum RankReadout {
    Logits(Vec<u8>),
    Winners(Vec<u8>),
}

struct RankOutput {
    started: Instant,
    submitted: Instant,
    completed: Instant,
    readout: Option<RankReadout>,
    features: Option<crate::FeatureRows>,
    captures: Vec<(usize, RankRouterCapture)>,
}

type MeshReadout = (
    Vec<u32>,
    Option<Vec<GlobalLogitReduction>>,
    Option<Vec<Vec<f32>>>,
    Option<crate::FeatureRows>,
);
/// Decode raw little-endian `f32` bytes for rank `rank`'s vocab shard directly
/// into `full[start..end]` (zero intermediate `Vec<f32>` allocation), validate
/// against `NaN` / `+inf`, and return `(local_best_val, local_best_idx)`.
fn decode_rank_logits_into(
    rank_idx: usize,
    vocab_start: u64,
    vocab_len: u64,
    raw_bytes: &[u8],
    full: &mut [f32],
) -> Result<(f32, u32), String> {
    let width = vocab_len as usize;
    let expected_bytes = width.saturating_mul(4);
    if raw_bytes.len() != expected_bytes {
        return Err(format!(
            "rank {rank_idx} raw logits len {} != expected {expected_bytes}",
            raw_bytes.len()
        ));
    }
    let start = vocab_start as usize;
    let dst = &mut full[start..start + width];
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0u32;
    let mut found = false;
    for (i, (chunk, slot)) in raw_bytes.chunks_exact(4).zip(dst.iter_mut()).enumerate() {
        let l = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if l.is_nan() || l == f32::INFINITY {
            return Err(format!(
                "rank {rank_idx} local logit[{i}] is non-finite ({l})"
            ));
        }
        *slot = l;
        if !found || crate::mesh::readout::better_logit(l, i as u32, best_val, best_idx) {
            best_val = l;
            best_idx = i as u32;
            found = true;
        }
    }
    Ok((best_val, best_idx))
}

const MAX_VRAM_RECLAIM_ATTEMPTS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct VramReclaimScope {
    /// `Some(r)` to reclaim idle caches and streamed bank VRAM on rank `r`
    /// only (rank-0 drafter, vision, or feature extraction); `None` across
    /// all ranks.
    rank: Option<usize>,
    /// Minimum streamed-bank reclaim step on attempt 0.
    min_reclaim_bytes: u64,
}

fn escalated_vram_reclaim_need(err: &str, min_reclaim_bytes: u64, attempt: usize) -> Option<u64> {
    let parsed = streamed_reclaim_need_for_error(err)?;
    let base = parsed.max(min_reclaim_bytes);
    Some(base.saturating_mul(1u64 << attempt.min(2)))
}

/// Extract the exact byte demand from a device allocation refusal or capacity
/// error message (`"the driver refused an allocation of <N> bytes"`,
/// `"allocation requires <N> bytes"`, V2 `CapacityError { resource: DeviceMemory | HostStaging | RequestState, required: <N>, ... }`,
/// or `"DeviceMemory requires <N> bytes"` / `"HostStaging requires <N> bytes"`),
/// or `None` when the error carries no positive byte count.
pub fn extract_refused_allocation_bytes(err: &str) -> Option<u64> {
    let parse_leading_u64 = |after: &str| -> Option<u64> {
        let digits_end = after
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(after.len());
        after[..digits_end].parse::<u64>().ok()
    };
    for marker in [
        "the driver refused an allocation of ",
        "allocation requires ",
        "DeviceMemory requires ",
        "HostStaging requires ",
        "RequestState requires ",
    ] {
        if let Some((_, after)) = err.split_once(marker) {
            if let Some(bytes) = parse_leading_u64(after).filter(|&b| b > 0) {
                return Some(bytes);
            }
        }
    }
    if let Some((_, cap)) = err.split_once("CapacityError {") {
        let byte_resource = cap.contains("resource: DeviceMemory,")
            || cap.contains("resource: HostStaging,")
            || cap.contains("resource: RequestState,");
        if byte_resource {
            if let Some((_, after)) = cap.split_once("required: ") {
                if let Some(bytes) = parse_leading_u64(after).filter(|&b| b > 0) {
                    return Some(bytes);
                }
            }
        }
    }
    None
}

/// Single-owner reclaim target for a sharded device allocation refusal or OOM:
/// when the error carries a driver refusal or capacity byte count, returns the
/// refused bytes plus a 64 MiB block/fragmentation margin (floored at 128 MiB);
/// for unquantified VRAM refusal errors returns a 256 MiB step; returns `None`
/// for non-VRAM errors.
pub fn streamed_reclaim_need_for_error(err: &str) -> Option<u64> {
    const MARGIN_BYTES: u64 = 64 << 20;
    const MIN_RECLAIM_BYTES: u64 = 128 << 20;
    if let Some(required) = extract_refused_allocation_bytes(err) {
        return Some(required.saturating_add(MARGIN_BYTES).max(MIN_RECLAIM_BYTES));
    }
    if err.contains("the driver refused an allocation")
        || err.contains("allocation failed:")
        || err.contains("out of memory")
        || err.contains("CapacityError { resource: DeviceMemory,")
        || err.contains("CapacityError { resource: HostStaging,")
        || err.contains("CapacityError { resource: RequestState,")
        || err.contains("CapacityError { resource: Workspace,")
        || err.contains("CapacityError { resource: Output,")
        || err.contains("capacity exhausted under memory pressure")
        || err.contains("allocate grouped split")
        || err.contains("workspace arena")
        || err.contains("allocate output slot")
        || err.contains("provision sharded drafter head state")
        || err.contains("sharded vision workspace growth:")
        || err.contains("sharded vision output growth:")
    {
        return Some(256 << 20);
    }
    None
}

/// Deterministic host-side `(max_val, local_idx)` argmax over little-endian
/// `f32` logit bytes matching CUDA device-side argmax NaN and tie-break rules.
#[cfg(test)]
pub(super) fn local_argmax_f32(bytes: &[u8]) -> (f32, u32) {
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = u32::MAX;
    for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        if v.is_nan() {
            return (f32::NAN, u32::MAX);
        }
        let idx = idx as u32;
        if best_idx == u32::MAX || crate::mesh::readout::better_logit(v, idx, best_val, best_idx) {
            best_val = v;
            best_idx = idx;
        }
    }
    (best_val, best_idx)
}

/// Reduce per-shard `(rank, vocab_start, max_val, local_idx)` device argmax
/// outputs into the global argmax token id.
///
/// Validates `local_idx != u32::MAX` and `local_val.is_finite()` BEFORE adding
/// `vocab_start` so all-NaN, partial-NaN, all-`-inf`, `+inf`, and empty shards
/// never overflow or silently emit token 0.
pub(super) fn reduce_shard_argmax(shards: &[(usize, u64, f32, u32)]) -> Result<u32, String> {
    if shards.is_empty() {
        return Err("device argmax produced no participating rank".into());
    }
    let mut best_val = f32::NEG_INFINITY;
    let mut best_token = u32::MAX;
    for &(r_idx, vocab_start, local_val, local_idx) in shards {
        if local_idx == u32::MAX || !local_val.is_finite() {
            return Err(format!(
                "device argmax produced non-finite or empty shard on rank {r_idx} (val={local_val}, local_idx={local_idx})"
            ));
        }
        let global_tok = u32::try_from(vocab_start)
            .ok()
            .and_then(|base| base.checked_add(local_idx))
            .ok_or_else(|| {
                format!(
                    "device argmax token index overflow on rank {r_idx} (vocab_start={vocab_start}, local_idx={local_idx})"
                )
            })?;
        if best_token == u32::MAX
            || crate::mesh::readout::better_logit(local_val, global_tok, best_val, best_token)
        {
            best_val = local_val;
            best_token = global_tok;
        }
    }
    Ok(best_token)
}

/// Build a [`ResourceLimits`] suitable for sharded per-rank state planning.
pub fn default_sharded_limits(max_rows: u64) -> ResourceLimits {
    default_sharded_limits_for_method(max_rows, PlannedMethod::Plain)
}

/// Build a [`ResourceLimits`] suitable for sharded per-rank state planning
/// under `method` (`max_selected_rows` covers `K + 1` verify rows when
/// drafting is enabled).
pub fn default_sharded_limits_for_method(max_rows: u64, method: PlannedMethod) -> ResourceLimits {
    let rows = max_rows as usize;
    let max_selected = (method.draft_rows().saturating_add(1))
        .max(1)
        .min(rows.max(1));
    ResourceLimits {
        max_launch_rows: rows,
        max_prefill_rows: rows,
        max_launch_slots: 1,
        max_selected_rows: max_selected,
        max_drafting_slots: 1,
        exported_logits_rows: 1,
        max_images_per_request: 1,
        max_image_cells: 1,
        lookahead: false,
        chain_capacity: std::num::NonZeroUsize::MIN,
        conversations: std::num::NonZeroUsize::MIN,
    }
}

/// Plan one rank's [`StateResourcePlan`] for `sharded_def` and `sharded_load`
/// using the requested `kv_codec`.
pub fn plan_sharded_state(
    sharded_def: &ModelDefinition,
    sharded_load: &ModelLoadPlan,
    kv_codec: KvCodec,
    max_rows: u64,
    domain_bytes: u64,
) -> Result<StateResourcePlan, String> {
    plan_sharded_state_with_method(
        sharded_def,
        sharded_load,
        PlannedMethod::Plain,
        kv_codec,
        max_rows,
        domain_bytes,
    )
}

/// Plan one rank's [`StateResourcePlan`] for `sharded_def`, `sharded_load`,
/// and `method` (so rank 0 plans `head_state` for admitted `Mtp` / `DFlash`
/// drafters while non-owning ranks plan `Plain`).
pub fn plan_sharded_state_with_method(
    sharded_def: &ModelDefinition,
    sharded_load: &ModelLoadPlan,
    method: PlannedMethod,
    kv_codec: KvCodec,
    max_rows: u64,
    domain_bytes: u64,
) -> Result<StateResourcePlan, String> {
    ResourcePlanner::state_plan(
        sharded_def,
        sharded_load,
        method,
        kv_codec,
        default_sharded_limits_for_method(max_rows, method),
        ResourceCapacity {
            domain_bytes,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
    .map_err(|e| format!("plan sharded state: {e}"))
}

#[cfg(test)]
#[test]
fn extract_refused_allocation_bytes_parses_v2_capacity_errors() {
    let sized = "rank 0 submit: Capacity(CapacityError { resource: DeviceMemory, required: 20971520, available: 3997696, shortfall: 16973824 })";
    assert_eq!(extract_refused_allocation_bytes(sized), Some(20_971_520));
    assert_eq!(streamed_reclaim_need_for_error(sized), Some(128 << 20));

    let large = "rank 1 submit: Capacity(CapacityError { resource: DeviceMemory, required: 335544320, available: 0, shortfall: 335544320 })";
    assert_eq!(extract_refused_allocation_bytes(large), Some(335_544_320));
    assert_eq!(
        streamed_reclaim_need_for_error(large),
        Some(335_544_320 + (64 << 20))
    );

    let unsized_err = "rank 0 submit: Capacity(CapacityError { resource: DeviceMemory, required: 0, available: 0, shortfall: 1 })";
    assert_eq!(extract_refused_allocation_bytes(unsized_err), None);
    assert_eq!(streamed_reclaim_need_for_error(unsized_err), Some(256 << 20));

    let host_staging = "rank 0 submit: Capacity(CapacityError { resource: HostStaging, required: 16777216, available: 0, shortfall: 16777216 })";
    assert_eq!(extract_refused_allocation_bytes(host_staging), Some(16_777_216));
    assert_eq!(streamed_reclaim_need_for_error(host_staging), Some(128 << 20));

    let display_sized = "DeviceMemory requires 20971520 bytes; 3997696 available";
    assert_eq!(extract_refused_allocation_bytes(display_sized), Some(20_971_520));
    assert_eq!(streamed_reclaim_need_for_error(display_sized), Some(128 << 20));

    let display_unsized = "DeviceMemory capacity exhausted under memory pressure";
    assert_eq!(extract_refused_allocation_bytes(display_unsized), None);
    assert_eq!(streamed_reclaim_need_for_error(display_unsized), Some(256 << 20));

    // Slot-measured capacity errors must not be parsed as raw byte counts.
    let bank_slots = "rank 0 submit: Capacity(CapacityError { resource: RecurrentBanks, required: 2, available: 0, shortfall: 2 })";
    assert_eq!(extract_refused_allocation_bytes(bank_slots), None);
    assert_eq!(streamed_reclaim_need_for_error(bank_slots), None);

    // Terminal device loss and unrelated execution failures are not VRAM reclaim targets.
    assert_eq!(
        streamed_reclaim_need_for_error("rank 0 submit: Device(Lost(\"device removed\"))"),
        None
    );
}

#[cfg(test)]
mod tests;
