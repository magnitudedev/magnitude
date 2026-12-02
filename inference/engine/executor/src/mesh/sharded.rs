//! Real per-rank sharded GGUF model loading and end-to-end multi-GPU execution
//! (`P >= 2`) over `DeviceGroup`, `CollectiveGroup`, `MeshStateStore`,
//! `ResidencyStore`, and sealed Seismic native sublayer graphs.
//!
//! Architecture:
//! - Each rank `r in 0..P` holds ONLY its sliced `ModelLoadPlan` weights in
//!   its own `ResidencyStore` (`1/P` VRAM per GPU).
//! - All `P` ranks' KV caches are owned by a single [`MeshStateStore`]
//!   (each rank storing only its own `H_kv^(r)` KV heads).
//! - For every layer `l in 0..L`:
//!   1. Sharded Attention graph reads `residual[r]` (`[M, D]` F32), updates
//!      rank `r`'s KV heads, and writes `partial_attn[r]` (`[M, D]` F32) by
//!      summing `attention_output` onto zeros (no duplicate residual add).
//!   2. `CollectiveGroup::all_reduce_add_residual_on_streams` fuses
//!      `residual[r] += sum_{k=0..P-1} partial_attn[k]` directly on each rank's
//!      CUDA compute stream with **ZERO host sync**.
//!   3. Sharded DenseFfn graph reads `residual[r]` (`[M, D]` F32) and writes
//!      `partial_ffn[r]` (`[M, D]` F32) by summing `dense_output` onto zeros.
//!   4. `CollectiveGroup::all_reduce_add_residual_on_streams` fuses
//!      `residual[r] += sum_{k=0..P-1} partial_ffn[k]` directly on each rank's
//!      CUDA compute stream with **ZERO host sync**.
//! - Final vocab-sharded Readout runs on each rank (including zero-copy
//!   compute-sharded views for tied-embedding and `full_model_resident`
//!   `AxisSlice::Full` output weights), followed by **ONE host sync per step**
//!   and exact [`GlobalLogitReduction`].

use crate::experts::{
    ExpertBank, MeshBankCounters, MeshBankStats, MeshRateSource, MeshReactorPeer,
    OmittedPickRegistry,
    mesh_bank::MeshExpertBank,
    mesh_watcher::MeshWatcher,
};
use crate::mesh::{DeviceGroup, GlobalLogitReduction, LocalLogitSummary, MeshShardPlan};
use crate::native::{AttestedFeedForward, AttestedMixer, AttestedPrograms, AttestedTarget};
use crate::operators::{
    self, InputForm, Join, SublayerInput,
    attention::{
        self,
        graph::{AttentionGraphEntries, AttentionWeights},
        split::{AttentionSite, split as attention_split},
    },
    dense_ffn,
    gated_delta::{
        self,
        graph::{RecurrentGraphEntries, RecurrentStatePorts},
    },
    ngram::graph::{NGramEntries, NGramStepPorts, ngram as ngram_graph, split as ngram_split},
    routed::{
        split::{
            BackPorts, Crossing, Extents, Merged, PassPorts, RunStage, SplitPorts, SplitValues,
            split as routed_split_shape,
        },
        streamed::{
            BankGraph, BankGraphEntries, LayerBank, StepInputs, UnifiedDecodePorts,
            scratch_fill as routed_scratch_fill, served as routed_bank_served,
        },
    },
    streams::{
        ResidualCarry, SinkhornExit, StreamsGeometry,
        graph::{
            StreamsEntries, collapse as stream_collapse, join as stream_join, sinkhorn_site,
        },
    },
};
use crate::programs::{
    graph::{
        GraphError, SubmissionMode,
        draft::{ControlSource, GraphDraft},
        facts::{constant, constant_reals},
        readout::target_readout_norm,
        seal_plan_with_mode,
    },
    native_constants::{ConstantTensors, FamilyConstants, GraphConstant},
    native_target_graph::{
        BankPort, EntryTokens, GraphTimeline, PlannedWeights, PreparedTargetEntryGraph,
        WeightPort, activation,
        block_attn_res::{BlockAttnResLayerState, BoundBlockAttnRes, PreparedBlockAttnRes},
        block_attn_res_graph::{ShardedBarFamily, build_sharded_bar_family},
    },
};
use crate::{
    ModelLoadPlan, PlannedMethod, ResidentOutput, ResidentTarget, ResourceCapacity, ResourceLimits,
    ResourcePlanner, StateResourcePlan,
};
use magnitude_family_contracts::{
    Decoder, ModelDefinition, Operator, OutputForm, ResidualForm, SublayerIndex, WeightKind,
    WeightRole, WeightScope,
};
use magnitude_kernels::{feature_copy, readout_head_rows};
use magnitude_state::{
    KvCodec, LayerRef, MeshAdvanceResolution, MeshSequenceState, MeshStateStore, StatePools,
    StateStore,
};
use seismic::{
    BoundNativeGraphPlan, Charges, Contract, Device, Dim, Element, NativeGraph,
    NativeGraphCompletion, NativeGraphOutputs, NativeGraphPlan, NativeGraphSequence,
    NativeGraphSlot, NativePort, NativeQueue, NativeTimelinePort, Pool, PoolCharges, Table, Tensor,
    WorkflowTensor,
};
use seismic_collectives::{CollectiveDType, CollectiveWirePrecision, FailedRankDisposition};
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Derive rank `rank`'s sharded [`ModelDefinition`] from `definition` and
/// `shard_plan`.
///
/// Updates every Attention sublayer's `(heads, kv_heads)` and every DenseFfn
/// sublayer's `intermediate` width to rank `rank`'s owned slice, and strips
/// drafter definitions from non-owning ranks (`rank > 0`).
pub fn shard_model_definition(
    definition: &ModelDefinition,
    shard_plan: &MeshShardPlan,
    rank: usize,
) -> Result<ModelDefinition, String> {
    if shard_plan.is_single() {
        return Ok(definition.clone());
    }
    let rank_plan = shard_plan
        .ranks
        .get(rank)
        .ok_or_else(|| format!("rank {rank} out of bounds for {} ranks", shard_plan.rank_count()))?;
    if rank_plan.full_model_resident {
        return Ok(definition.clone());
    }
    let mut sharded = definition.clone();
    for block in &mut sharded.decoder.blocks {
        for sublayer in &mut block.sublayers {
            match &mut sublayer.op {
                Operator::Attention(attn) => {
                    let orig_q_heads = attn.heads;
                    let orig_kv_heads = attn.kv_heads;
                    let new_q_heads = rank_plan.attention.q_heads.len();
                    let new_kv_heads = if !rank_plan.attention.kv_replicated
                        && !rank_plan.attention.replicated_kv_on_rank_0
                    {
                        rank_plan.attention.kv_heads.len()
                    } else {
                        attn.kv_heads
                    };
                    let q_mult = if matches!(
                        attn.gate,
                        magnitude_family_contracts::AttentionGate::Interleaved { .. }
                    ) {
                        2
                    } else {
                        1
                    };
                    let q_rows = new_q_heads * attn.width * q_mult;
                    let o_cols = new_q_heads * attn.width;
                    let kv_rows = new_kv_heads * attn.width;
                    attn.heads = new_q_heads;
                    attn.kv_heads = new_kv_heads;
                    match &mut attn.query {
                        magnitude_family_contracts::QueryProjection::Full(w) => {
                            w.shape[0] = q_rows;
                        }
                        magnitude_family_contracts::QueryProjection::LowRank { up, .. } => {
                            up.shape[0] = q_rows;
                        }
                    }
                    if let magnitude_family_contracts::AttentionGate::Separate {
                        weight,
                        granularity,
                        ..
                    } = &mut attn.gate
                    {
                        weight.shape[0] = match granularity {
                            magnitude_family_contracts::GateGranularity::Element => o_cols,
                            magnitude_family_contracts::GateGranularity::Head => new_q_heads,
                        };
                    }
                    if let magnitude_family_contracts::HeadNorm::L2Clip {
                        scale: Some(scale),
                        ..
                    } = &mut attn.query_norm
                    {
                        if scale.shape.len() == 2 && scale.shape[0] == orig_q_heads {
                            scale.shape[0] = new_q_heads;
                        }
                    }
                    match &mut attn.sinks {
                        magnitude_family_contracts::AttentionSinks::None => {}
                        magnitude_family_contracts::AttentionSinks::Static(w)
                        | magnitude_family_contracts::AttentionSinks::Dynamic(w) => {
                            if !w.shape.is_empty() && w.shape[0] == orig_q_heads {
                                w.shape[0] = new_q_heads;
                            }
                        }
                    }
                    if let Some(rel) = &mut attn.relative_bias {
                        rel.query_proj.shape[0] = new_q_heads * rel.d_rel;
                        if let magnitude_family_contracts::HeadNorm::L2Clip {
                            scale: Some(scale),
                            ..
                        } = &mut rel.rel_clip
                        {
                            if scale.shape.len() == 2 && scale.shape[0] == orig_q_heads {
                                scale.shape[0] = new_q_heads;
                            }
                        }
                    }
                    for source in &mut attn.history {
                        if let magnitude_family_contracts::HistoryRows::Own(
                            magnitude_family_contracts::RowProducer::Projected(proj),
                        ) = &mut source.rows
                        {
                            proj.key.shape[0] = kv_rows;
                            if let magnitude_family_contracts::ValueSource::Projected(v) =
                                &mut proj.value
                            {
                                v.shape[0] = kv_rows;
                            }
                            if let Some(k_conv) = &mut proj.key_conv {
                                k_conv.weight.shape[0] = kv_rows;
                                if let Some(dyn_tap) = &mut k_conv.dynamic {
                                    dyn_tap.heads = new_kv_heads;
                                    dyn_tap.proj.shape[0] = new_kv_heads * k_conv.kernel_size;
                                }
                            }
                            if let Some(v_conv) = &mut proj.value_conv {
                                v_conv.weight.shape[0] = kv_rows;
                                if let Some(dyn_tap) = &mut v_conv.dynamic {
                                    dyn_tap.heads = new_kv_heads;
                                    dyn_tap.proj.shape[0] = new_kv_heads * v_conv.kernel_size;
                                }
                            }
                        }
                    }
                    let _ = orig_kv_heads;
                    match &mut attn.output {
                        magnitude_family_contracts::OutputProjection::Full(w) => {
                            w.shape[1] = o_cols;
                        }
                        magnitude_family_contracts::OutputProjection::GroupedLowRank {
                            groups,
                            rank: out_rank,
                            a,
                            b,
                            ..
                        } => {
                            let new_groups = (*groups * new_q_heads) / orig_q_heads.max(1);
                            *groups = new_groups;
                            a.shape[0] = new_groups * *out_rank;
                            b.shape[1] = new_groups * *out_rank;
                        }
                    }
                }
                Operator::DenseFfn(dense) => {
                    let new_inter = rank_plan.ffn.resident.len();
                    dense.intermediate = new_inter;
                    match &mut dense.up {
                        magnitude_family_contracts::FeedForwardUp::Gated { gate, up, .. } => {
                            gate.shape[0] = new_inter;
                            up.shape[0] = new_inter;
                        }
                        magnitude_family_contracts::FeedForwardUp::Plain { up, .. } => {
                            up.shape[0] = new_inter;
                        }
                    }
                    dense.down.shape[1] = new_inter;
                }
                Operator::RoutedFfn(routed) => {
                    if let Some(exp) = rank_plan.expert.as_ref().filter(|e| e.is_sharded()) {
                        let new_f = exp.intermediate.len();
                        routed.intermediate = new_f;
                        match &mut routed.expert_up {
                            magnitude_family_contracts::FeedForwardUp::Gated { gate, up, .. } => {
                                gate.shape[1] = new_f;
                                up.shape[1] = new_f;
                            }
                            magnitude_family_contracts::FeedForwardUp::Plain { up, .. } => {
                                up.shape[1] = new_f;
                            }
                        }
                        routed.expert_down.shape[2] = new_f;
                        if let (Some(shared), Some(s_range)) =
                            (&mut routed.shared, exp.shared_intermediate)
                        {
                            let new_s = s_range.len();
                            shared.intermediate = new_s;
                            match &mut shared.up {
                                magnitude_family_contracts::FeedForwardUp::Gated {
                                    gate,
                                    up,
                                    ..
                                } => {
                                    gate.shape[0] = new_s;
                                    up.shape[0] = new_s;
                                }
                                magnitude_family_contracts::FeedForwardUp::Plain { up, .. } => {
                                    up.shape[0] = new_s;
                                }
                            }
                            shared.down.shape[1] = new_s;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    if !rank_plan.owns_drafter {
        sharded.head = None;
    }
    sharded
        .validate()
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
    let mut prepare_def = sharded_def.clone();
    if readout_vocab.vocab_len > 0 && readout_vocab.vocab_len < prepare_def.decoder.vocabulary {
        prepare_def.decoder.exit.unpadded_vocabulary = Some(readout_vocab.vocab_len);
    } else if readout_vocab.vocab_len == prepare_def.decoder.vocabulary {
        prepare_def.decoder.exit.unpadded_vocabulary = None;
    }
    prepare_def
        .validate()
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
    /// Sub-phase of `host_enqueue_ms`: `NativeGraphSequence::submit()` + `commit_all_launched()`.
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

fn make_reusable_outputs(
    plan: &NativeGraphPlan,
    charges: &Charges,
) -> Result<NativeGraphOutputs, String> {
    let family = seismic::NativeGraphFamily::new(std::slice::from_ref(plan), 0)
        .map_err(|e| format!("create output family: {e}"))?;
    let slot = family
        .new_output_slot(charges)
        .map_err(|e| format!("allocate output slot: {e}"))?;
    slot.activate(plan)
        .map_err(|e| format!("activate output slot: {e}"))
}

fn recycle_outputs(
    slot: &mut Option<NativeGraphOutputs>,
    plan: &NativeGraphPlan,
) -> Result<(), String> {
    let out = slot
        .take()
        .ok_or_else(|| "graph output slot missing (consumed before restore)".to_string())?;
    let fresh = out
        .recycle()
        .and_then(|family| family.activate(plan))
        .map_err(|e| format!("recycle graph outputs: {e}"))?;
    *slot = Some(fresh);
    Ok(())
}

struct ShardedEntryGraph {
    plan: NativeGraphPlan,
    bound: BoundNativeGraphPlan,
    slot: NativeGraphSlot,
    outputs: Option<NativeGraphOutputs>,
    tokens_port: NativePort,
    kept_tokens_port: Option<NativePort>,
    hidden_out: WorkflowTensor,
}

/// Replicated widening graph for `ResidualForm::HyperConnections`: widens
/// `[M, H]` embedded rows to `[M, S * H]` streams (and optional initial one-hot
/// `pre: [M, S]` for `SinkhornInput::PreviousSite`).
struct ShardedHcWidenGraph {
    plan: NativeGraphPlan,
    bound: BoundNativeGraphPlan,
    slot: NativeGraphSlot,
    outputs: Option<NativeGraphOutputs>,
    hidden_in: NativePort,
    streams_out: WorkflowTensor,
    initial_pre: Option<Tensor>,
}

impl ShardedHcWidenGraph {
    fn recycle(&mut self) -> Result<(), String> {
        recycle_outputs(&mut self.outputs, &self.plan)
    }
}

/// Replicated post-AllReduce graph for one `ResidualForm::HyperConnections`
/// sublayer: joins the AllReduced `[M, H]` partial into `[M, S * H]` streams
/// via `stream_join` and zeroes `reduced_buf` for the next sublayer.
struct ShardedHcJoinGraph {
    plan: NativeGraphPlan,
    bound: BoundNativeGraphPlan,
    slot: NativeGraphSlot,
    outputs: Option<NativeGraphOutputs>,
    streams_in: NativePort,
    join_in: NativePort,
    streams_out: WorkflowTensor,
}

impl ShardedHcJoinGraph {
    fn recycle(&mut self) -> Result<(), String> {
        recycle_outputs(&mut self.outputs, &self.plan)
    }
}

/// Replicated exit-collapse graph for `ResidualForm::HyperConnections`:
/// collapses `[M, S * H]` (and optional `pre: [M, S]`) into `[M, H]` F32 for
/// `ShardedReadoutGraph`.
struct ShardedHcCollapseGraph {
    plan: NativeGraphPlan,
    bound: BoundNativeGraphPlan,
    slot: NativeGraphSlot,
    outputs: Option<NativeGraphOutputs>,
    streams_in: NativePort,
    pre_in: Option<NativePort>,
    hidden_out: WorkflowTensor,
}

impl ShardedHcCollapseGraph {
    fn recycle(&mut self) -> Result<(), String> {
        recycle_outputs(&mut self.outputs, &self.plan)
    }
}

/// Replicated `Operator::NGramInput` (Engram) sublayer graph over `[M, S * H]`
/// streams (zero collectives).
struct ShardedNGramGraph {
    component_offset: usize,
    plan: NativeGraphPlan,
    bound: BoundNativeGraphPlan,
    slot: NativeGraphSlot,
    outputs: Option<NativeGraphOutputs>,
    streams_in: NativePort,
    step_ports: NGramStepPorts,
    bank_ports: Vec<NativePort>,
    streams_out: WorkflowTensor,
    stored_table: Arc<crate::stored_table::StoredTable>,
    hash: magnitude_family_contracts::NGramHash,
}

impl ShardedNGramGraph {
    fn recycle(&mut self) -> Result<(), String> {
        recycle_outputs(&mut self.outputs, &self.plan)
    }
}

/// Dynamic bank / unified-decode ports captured when a routed FFN uses
/// `LayerBank::Streamed` (`MeshExpertBank` + `DecodeReactor`).
struct ShardedBankPorts {
    layer_index: usize,
    banks: Vec<(BankPort, NativePort)>,
    parks: Vec<(GraphTimeline, NativeTimelinePort<seismic::timeline::Parks>)>,
    step_inputs: Option<StepInputs>,
    unified_decode: Option<UnifiedDecodePorts>,
}

impl ShardedBankPorts {
    #[allow(clippy::too_many_arguments)]
    fn bind_step(
        &self,
        charges: &Charges,
        bank: &crate::experts::ExpertBank,
        slot: &mut NativeGraphSlot,
        bindings: &mut seismic::NativeGraphBindings,
        step_seq: u64,
        rows: u64,
        window: Option<u64>,
    ) -> Result<Option<u64>, String> {
        for (bp, port) in &self.banks {
            if bp.part.placed() {
                let tensor = bank
                    .placed(bp.scope, bp.part, 0)
                    .map_err(|e| format!("bank placed {:?}: {e}", bp.part))?;
                bindings
                    .set(charges, port, &tensor)
                    .map_err(|e| format!("bind bank placed {:?}: {e}", bp.part))?;
            } else if bp.part.windowed() {
                let w = window.ok_or_else(|| format!("missing window index for {:?}", bp.part))?;
                let tensor = bank
                    .windowed(bp.scope, bp.part, w)
                    .map_err(|e| format!("bank windowed {:?}: {e}", bp.part))?;
                bindings
                    .set(charges, port, &tensor)
                    .map_err(|e| format!("bind bank windowed {:?}: {e}", bp.part))?;
            }
        }
        for &(_, port) in &self.parks {
            bindings
                .set_park(port, bank.parks().timeline())
                .map_err(|e| format!("bind bank park: {e}"))?;
        }
        if let Some(si) = &self.step_inputs {
            let active_rows = u32::try_from(rows).unwrap_or(u32::MAX);
            let words = magnitude_kernels::step_words_for(step_seq, 0, active_rows);
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            slot.write_input(&si.sequence, &bytes)
                .map_err(|e| format!("write bank sequence input: {e}"))?;
        }
        if let Some(unified) = &self.unified_decode {
            let flight = bank.prepare_unified_decode_flight(
                self.layer_index,
                step_seq,
                rows,
                unified.mask_hits_back,
            )?;
            unified
                .bind_flight(charges, &flight, bindings)
                .map_err(|e| format!("bind unified decode flight: {e}"))?;
            return Ok(Some(flight.gen));
        }
        Ok(None)
    }

    fn register_parks(
        &self,
        bank: &crate::experts::ExpertBank,
        step_seq: u64,
        window: Option<u64>,
        outputs: &NativeGraphOutputs,
    ) -> Result<(), String> {
        for &(node, port) in &self.parks {
            let Some(value) = outputs.park(port) else {
                continue;
            };
            match node {
                GraphTimeline::Park(crate::programs::native_target_graph::GraphPark {
                    scope,
                    kind,
                }) => {
                    let kind = match (window, kind) {
                        (Some(w), crate::experts::ParkKind::Round(round)) => {
                            crate::experts::ParkKind::Round(
                                w * bank.plan().window_rounds() + round,
                            )
                        }
                        (_, kind) => kind,
                    };
                    let layer = bank.streamed_layer(scope)?;
                    bank.parks()
                        .register(value, step_seq, crate::experts::ParkSite { layer, kind });
                }
                GraphTimeline::Publish(scope) => {
                    let layer = bank.streamed_layer(scope)?;
                    bank.parks().publish(value, layer, step_seq);
                }
            }
        }
        Ok(())
    }
}

/// RAII guard for a generation-scoped prefill `Pass` reader reservation on
/// `ShardedMeshExecutor` (mirrors `native_target::TrackedPrefillPass`).
struct ShardedTrackedPrefillPass {
    bank: Arc<crate::experts::ExpertBank>,
    key: crate::experts::transport::PassKey,
    submitted: bool,
    finalized: bool,
}

impl ShardedTrackedPrefillPass {
    fn new(
        bank: Arc<crate::experts::ExpertBank>,
        key: crate::experts::transport::PassKey,
    ) -> Self {
        Self {
            bank,
            key,
            submitted: false,
            finalized: false,
        }
    }

    fn close_empty(&mut self) {
        if !self.finalized {
            self.finalized = true;
            self.bank.transport().close_pass_readers(self.key);
        }
    }

    fn quarantine(&mut self) {
        if !self.finalized {
            self.finalized = true;
            self.bank.transport().quarantine_pass(self.key);
        }
    }
}

impl Drop for ShardedTrackedPrefillPass {
    fn drop(&mut self) {
        if self.finalized {
            return;
        }
        if self.submitted {
            self.bank.transport().quarantine_pass(self.key);
        } else {
            self.bank.transport().close_pass_readers(self.key);
        }
    }
}

/// Per-row-class execution state for `ResidualForm::BlockAttention` (Inkling 2).
struct ShardedBarRowClass {
    family: ShardedBarFamily,
    entry_slot: NativeGraphSlot,
    entry_outputs: Option<NativeGraphOutputs>,
    block_slots: Vec<(
        NativeGraphSlot,
        Option<NativeGraphOutputs>,
        NativeGraphSlot,
        Option<NativeGraphOutputs>,
    )>,
    exit_slot: NativeGraphSlot,
    exit_outputs: Option<NativeGraphOutputs>,
    /// Per-layer KV history and conv window arenas extracted from `MeshStateStore`
    /// at build time (refreshed on dynamic bindings).
    layer_conv_offsets: Vec<(bool, bool, bool, bool)>,
}

impl ShardedBarRowClass {
    fn recycle(&mut self) -> Result<(), String> {
        recycle_outputs(&mut self.entry_outputs, &self.family.entry.plan)?;
        for (i, (_, o1, _, o2)) in self.block_slots.iter_mut().enumerate() {
            recycle_outputs(o1, &self.family.blocks[i].0.plan)?;
            recycle_outputs(o2, &self.family.blocks[i].1.plan)?;
        }
        recycle_outputs(&mut self.exit_outputs, &self.family.exit.plan)?;
        Ok(())
    }
}

enum ShardedMixerGraph {
    Attention {
        block_index: usize,
        plan: NativeGraphPlan,
        bound: BoundNativeGraphPlan,
        slot: NativeGraphSlot,
        outputs: Option<NativeGraphOutputs>,
        hidden_in: NativePort,
        pre_in: Option<NativePort>,
        planes: Vec<NativePort>,
        partial_out: WorkflowTensor,
        join_out: Option<WorkflowTensor>,
        pre_out: Option<WorkflowTensor>,
        hc_join: Option<ShardedHcJoinGraph>,
    },
    /// Replicated GatedDelta recurrent mixer (adds directly into residual,
    /// requiring zero AllReduce across ranks).
    Recurrent {
        component_offset: usize,
        plan: NativeGraphPlan,
        bound: BoundNativeGraphPlan,
        slot: NativeGraphSlot,
        outputs: Option<NativeGraphOutputs>,
        hidden_in: NativePort,
        state_ports: RecurrentStatePorts,
        hidden_out: WorkflowTensor,
    },
    /// Placeholder when the block's mixer executes via `ShardedBarRowClass`.
    BlockAttention,
}

impl ShardedMixerGraph {
    fn is_attention(&self) -> bool {
        matches!(self, Self::Attention { .. } | Self::BlockAttention)
    }

    fn recycle(&mut self) -> Result<(), String> {
        match self {
            Self::Attention {
                plan,
                outputs,
                hc_join,
                ..
            } => {
                recycle_outputs(outputs, plan)?;
                if let Some(j) = hc_join {
                    j.recycle()?;
                }
                Ok(())
            }
            Self::Recurrent { plan, outputs, .. } => recycle_outputs(outputs, plan),
            Self::BlockAttention => Ok(()),
        }
    }
}

struct ShardedWholeFfn {
    plan: NativeGraphPlan,
    bound: BoundNativeGraphPlan,
    slot: NativeGraphSlot,
    outputs: Option<NativeGraphOutputs>,
    hidden_in: NativePort,
    pre_in: Option<NativePort>,
    /// Partial FFN contribution summed onto zeros (`sharded == true`) or full
    /// updated residual (`sharded == false`, replicated on every rank with zero
    /// AllReduce).
    output: WorkflowTensor,
    join_out: Option<WorkflowTensor>,
    pre_out: Option<WorkflowTensor>,
    hc_join: Option<ShardedHcJoinGraph>,
    bank_ports: Option<ShardedBankPorts>,
    /// `true` iff this FFN sublayer is TP-sharded or EP-streamed across ranks
    /// and requires an AllReduce; `false` when replicated locally on each rank.
    sharded: bool,
}

/// One bound native stage of a grouped streamed routed FFN (`Front`, `Fill`,
/// `Pass`, or `Combine`).
struct ShardedGroupedStage {
    plan: NativeGraphPlan,
    bound: BoundNativeGraphPlan,
    slot: NativeGraphSlot,
    outputs: Option<NativeGraphOutputs>,
    bank_ports: ShardedBankPorts,
}

/// Four-stage grouped streamed routed FFN (`Split::Front` -> `OnceStage::Fill`/DMA
/// -> `OnceStage::Pass` -> `Split::Combine`) for `rows > VERIFY_ROWS`
/// (`StepRoute::Grouped`), reusing `origin/streaming-perf`'s single authority.
struct ShardedGroupedStreamedFfn {
    layer_index: usize,
    front: ShardedGroupedStage,
    front_hidden_in: NativePort,
    front_pre_in: Option<NativePort>,
    front_crossing: Crossing<NativePort>,
    /// Exported `[M, H]` `site.input` from `Front` when `GeneralRouted` has a
    /// shared expert under `ResidualForm::HyperConnections` (`S > 1`), so
    /// `Combine` binds `[M, H]` rather than the `[M, S * H]` stream carry.
    shared_input_out: Option<WorkflowTensor>,
    join_out: Option<WorkflowTensor>,
    pre_out: Option<WorkflowTensor>,
    fill: ShardedGroupedStage,
    pass: ShardedGroupedStage,
    pass_ports: PassPorts,
    combine: ShardedGroupedStage,
    combine_hidden_in: Option<NativePort>,
    combine_back_ports: BackPorts,
    combine_output: WorkflowTensor,
    split_extents: SplitValues<Extents>,
    split_view: Option<SplitValues<Tensor>>,
    hc_join: Option<ShardedHcJoinGraph>,
    sharded: bool,
}

enum ShardedFfnGraph {
    Whole(Box<ShardedWholeFfn>),
    GroupedStreamed(Box<ShardedGroupedStreamedFfn>),
}

impl ShardedFfnGraph {
    fn sharded(&self) -> bool {
        match self {
            Self::Whole(w) => w.sharded,
            Self::GroupedStreamed(g) => g.sharded,
        }
    }

    fn hc_join(&self) -> Option<&ShardedHcJoinGraph> {
        match self {
            Self::Whole(w) => w.hc_join.as_ref(),
            Self::GroupedStreamed(g) => g.hc_join.as_ref(),
        }
    }

    fn hc_join_mut(&mut self) -> Option<&mut ShardedHcJoinGraph> {
        match self {
            Self::Whole(w) => w.hc_join.as_mut(),
            Self::GroupedStreamed(g) => g.hc_join.as_mut(),
        }
    }

    fn recorded_launches(&self) -> u64 {
        match self {
            Self::Whole(w) => w.plan.recorded().launches,
            Self::GroupedStreamed(g) => {
                g.front.plan.recorded().launches
                    + g.fill.plan.recorded().launches
                    + g.pass.plan.recorded().launches
                    + g.combine.plan.recorded().launches
            }
        }
    }

    fn recycle(&mut self) -> Result<(), String> {
        match self {
            Self::Whole(w) => {
                recycle_outputs(&mut w.outputs, &w.plan)?;
                if let Some(j) = &mut w.hc_join {
                    j.recycle()?;
                }
                Ok(())
            }
            Self::GroupedStreamed(g) => {
                recycle_outputs(&mut g.front.outputs, &g.front.plan)?;
                recycle_outputs(&mut g.combine.outputs, &g.combine.plan)?;
                if let Some(j) = &mut g.hc_join {
                    j.recycle()?;
                }
                Ok(())
            }
        }
    }

    fn as_whole_mut(&mut self) -> &mut ShardedWholeFfn {
        match self {
            Self::Whole(w) => w,
            Self::GroupedStreamed(_) => {
                unreachable!("whole-step / pipelined fast path never executes GroupedStreamed FFN")
            }
        }
    }

    fn is_grouped_streamed(&self) -> bool {
        matches!(self, Self::GroupedStreamed(_))
    }

    fn has_bank_ports(&self) -> bool {
        match self {
            Self::Whole(w) => w.bank_ports.is_some(),
            Self::GroupedStreamed(_) => true,
        }
    }
}

struct ShardedReadoutGraph {
    plan: NativeGraphPlan,
    bound: BoundNativeGraphPlan,
    slot: NativeGraphSlot,
    outputs: Option<NativeGraphOutputs>,
    hidden_in: NativePort,
    logits_out: WorkflowTensor,
}

struct ShardedLayerGraphs {
    mixer: ShardedMixerGraph,
    ffn: Option<ShardedFfnGraph>,
    ngram: Option<ShardedNGramGraph>,
}

#[derive(Clone, Debug)]
struct WholeStepCacheKey {
    collect_full_logits: bool,
    wire_precision: CollectiveWirePrecision,
    kv_plane_addrs: Vec<u64>,
    rec_arena_addrs: Vec<u64>,
    /// `(layout_generation, start_gate_addr, flags_base, staging_base)`.
    whole_step_addrs: (u64, u64, u64, u64),
}

impl PartialEq for WholeStepCacheKey {
    fn eq(&self, other: &Self) -> bool {
        self.collect_full_logits == other.collect_full_logits
            && self.wire_precision == other.wire_precision
            && self.whole_step_addrs == other.whole_step_addrs
            && self.kv_plane_addrs == other.kv_plane_addrs
            && self.rec_arena_addrs == other.rec_arena_addrs
    }
}

impl Eq for WholeStepCacheKey {}

struct CachedWholeStep {
    key: WholeStepCacheKey,
    compiled: std::sync::Arc<seismic::CompiledWholeStep>,
    logit_tensor: Option<Tensor>,
    _residual_tensor: Tensor,
}

struct DomainControlBufs {
    domain: magnitude_state::HistoryDomainId,
    dests_buf: Tensor,
    visible_buf: Tensor,
    fresh_buf: Tensor,
}

/// Maximum number of `(rows, segments_bucket)` row-class graph sets retained
/// per rank simultaneously. Decode (`rows == 1`) is pinned; older prefill
/// classes are evicted LRU before allocating a new class so VRAM control
/// buffers and `WholeStepGraphHold` reservations stay strictly bounded.
pub const MAX_RETAINED_ROW_CLASSES: usize = 4;

struct ShardedRowClassGraphs {
    entry: ShardedEntryGraph,
    hc_widen: Option<ShardedHcWidenGraph>,
    layers: Vec<ShardedLayerGraphs>,
    hc_collapse: Option<ShardedHcCollapseGraph>,
    hc_reduced_buf: Option<Tensor>,
    bar_row_class: Option<ShardedBarRowClass>,
    readout: Option<ShardedReadoutGraph>,
    has_attention: bool,
    has_recurrent: bool,
    has_streamed_bank: bool,
    has_ngram: bool,
    _constants: Vec<Tensor>,
    tokens_buf: Tensor,
    coords_buf: Tensor,
    domain_controls: Vec<DomainControlBufs>,
    out_row_buf: Tensor,
    _segments_buf: Tensor,
    stop_buf: Tensor,
    prev_bank_buf: Tensor,
    prev_tape_buf: Tensor,
    next_bank_buf: Tensor,
    /// Owning private ledger reservation authorizing this row class's whole-step
    /// `DirectGraph` (SELECT + LOGITS variants, including embedded collective /
    /// argmax nodes). If `None`, whole-step graph recording is NOT authorized
    /// and execution falls back to direct stream launch without borrowing
    /// unrelated device graph budget.
    whole_step_hold: Option<seismic::WholeStepGraphHold>,
    /// Cached immutable whole-step replay descriptor for zero-rebuild steady-state
    /// execution (invalidated automatically whenever any dynamic address or
    /// `collect_full_logits` mode changes).
    compiled_whole_step: Option<CachedWholeStep>,
    /// Monotonic rank-local access epoch for LRU eviction of non-decode classes.
    last_used_epoch: u64,
}

/// Per-rank state inside [`ShardedMeshExecutor`].
pub struct ShardedRank {
    pub rank: usize,
    pub cuda_ordinal: Option<u32>,
    pub device: Device,
    charges: Charges,
    definition: ModelDefinition,
    load_plan: ModelLoadPlan,
    state_plan: StateResourcePlan,
    resident: ResidentTarget,
    attested: Rc<AttestedPrograms>,
    bar: Option<BoundBlockAttnRes>,
    bank: Option<Arc<ExpertBank>>,
    streams: Option<StreamsGeometry>,
    pub resident_weight_bytes: u64,
    pub vocab_start: u64,
    pub vocab_len: u64,
    pub vocab_sharded: bool,
    /// When `true`, `resident.output` is physically `AxisSlice::Full`
    /// (`[physical_vocab, H]`) and `build_graphs` binds a zero-copy
    /// `slice_leading(vocab_start, vocab_start + vocab_len)` view.
    slice_output_weight_view: bool,
    expert_sharded: bool,
    kv_logical_rows: u64,
    /// Keyed by `(rows, segments_bucket)` so contiguous single-sequence decode
    /// stays at `segments = 1` while multi-sequence fragmented KV histories
    /// automatically use exact multi-span `visible_buf` shapes.
    graphs: BTreeMap<(u64, u64), Box<ShardedRowClassGraphs>>,
    /// Monotonic epoch bumped on every `ensure_graphs` touch.
    graph_use_epoch: u64,
    /// Bounded cap on `graphs.len()`.
    max_retained_row_classes: usize,
    /// Optional `SubmissionMode::Direct` row-class bank set (`A`, plus `B` for
    /// 2-microbatch mode) for Copy-Engine prefill (shares all weights in VRAM;
    /// bypasses `cuda_replays` to avoid sublayer graph eviction stalls).
    pipelined_banks: Option<PipelinedBankSet>,
}

struct PipelinedBankSet {
    key: (u64, u64),
    bank_a: Box<ShardedRowClassGraphs>,
    bank_b: Option<Box<ShardedRowClassGraphs>>,
}

impl PipelinedBankSet {
    fn bank(&self, bank_b: bool) -> &ShardedRowClassGraphs {
        if bank_b {
            self.bank_b
                .as_deref()
                .expect("bank B must be allocated for 2-microbatch prefill")
        } else {
            &self.bank_a
        }
    }

    fn bank_mut(&mut self, bank_b: bool) -> &mut ShardedRowClassGraphs {
        if bank_b {
            self.bank_b
                .as_deref_mut()
                .expect("bank B must be allocated for 2-microbatch prefill")
        } else {
            &mut self.bank_a
        }
    }

    fn recycle(&mut self) -> Result<(), String> {
        recycle_row_class_graphs(&mut self.bank_a)?;
        if let Some(b) = &mut self.bank_b {
            recycle_row_class_graphs(b)?;
        }
        Ok(())
    }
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
}

/// Explicit per-rank outcome of a parallel or sequential whole-step launch.
enum RankLaunchOutcome<C = NativeGraphCompletion> {
    /// Rank submitted cleanly and returned a live completion handle.
    Launched(C),
    /// Rank refused launch BEFORE submitting GPU work on its stream (safe to
    /// impersonate its barrier flags and release `start_gate`).
    NotSubmitted(String),
    /// Rank launch status is unknown (unfenced error, device loss, panic, or
    /// missing worker result); must permanently quarantine without impersonating.
    Uncertain(String),
}

/// Unified outcome classification across all `P` ranks of a whole-step launch.
enum LaunchBatchSummary<C = NativeGraphCompletion> {
    AllLaunched(Vec<(usize, C)>),
    PartialNotSubmitted {
        launched: Vec<(usize, C)>,
        not_submitted_ranks: Vec<usize>,
        error: String,
    },
    Uncertain {
        launched: Vec<(usize, C)>,
        error: String,
    },
}

fn classify_launch_outcomes<C>(
    outcomes: Vec<RankLaunchOutcome<C>>,
) -> LaunchBatchSummary<C> {
    let mut launched = Vec::with_capacity(outcomes.len());
    let mut not_submitted_ranks = Vec::new();
    let mut uncertain_err: Option<String> = None;
    let mut not_submitted_err: Option<String> = None;

    for (r_idx, outcome) in outcomes.into_iter().enumerate() {
        match outcome {
            RankLaunchOutcome::Launched(comp) => launched.push((r_idx, comp)),
            RankLaunchOutcome::NotSubmitted(msg) => {
                not_submitted_ranks.push(r_idx);
                if not_submitted_err.is_none() {
                    not_submitted_err = Some(format!("launch rank {r_idx}: {msg}"));
                }
            }
            RankLaunchOutcome::Uncertain(msg) => {
                if uncertain_err.is_none() {
                    uncertain_err = Some(format!("launch rank {r_idx}: {msg}"));
                }
            }
        }
    }

    if let Some(error) = uncertain_err {
        LaunchBatchSummary::Uncertain { launched, error }
    } else if let Some(error) = not_submitted_err {
        LaunchBatchSummary::PartialNotSubmitted {
            launched,
            not_submitted_ranks,
            error,
        }
    } else {
        LaunchBatchSummary::AllLaunched(launched)
    }
}

trait RankLauncher: Send + Sync + 'static {
    type Completion: Send + 'static;
    fn launch_rank(&self) -> RankLaunchOutcome<Self::Completion>;
}

impl RankLauncher for seismic::CompiledWholeStep {
    type Completion = NativeGraphCompletion;

    fn launch_rank(&self) -> RankLaunchOutcome<NativeGraphCompletion> {
        match self.launch() {
            Ok(comp) => RankLaunchOutcome::Launched(comp),
            Err(e) => match classify_launch_error(&e) {
                FailedRankDisposition::NotSubmitted => {
                    RankLaunchOutcome::NotSubmitted(e.to_string())
                }
                FailedRankDisposition::Uncertain => RankLaunchOutcome::Uncertain(e.to_string()),
            },
        }
    }
}

enum RankLaunchJob<T> {
    Execute(std::sync::Arc<T>),
    InjectedFailure {
        disposition: FailedRankDisposition,
        message: String,
    },
}

fn execute_rank_launch_job<T: RankLauncher>(
    job: RankLaunchJob<T>,
    panic_label: &'static str,
) -> RankLaunchOutcome<T::Completion> {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || match job {
        RankLaunchJob::Execute(target) => target.launch_rank(),
        RankLaunchJob::InjectedFailure {
            disposition: FailedRankDisposition::NotSubmitted,
            message,
        } => RankLaunchOutcome::NotSubmitted(message),
        RankLaunchJob::InjectedFailure {
            disposition: FailedRankDisposition::Uncertain,
            message,
        } => RankLaunchOutcome::Uncertain(message),
    })) {
        Ok(outcome) => outcome,
        Err(_) => RankLaunchOutcome::Uncertain(panic_label.into()),
    }
}

/// Unified sequential rank launcher used for BOTH pool-unavailable all-compiled
/// launches and mixed direct/compiled fallback launches. Wraps every rank
/// invocation in `catch_unwind` -> [`RankLaunchOutcome::Uncertain`] so a panic
/// on a later rank after an earlier rank launched NEVER unwinds past settlement
/// leaving an earlier graph parked at `start_gate`.
fn launch_ranks_sequential<C, F>(
    p: usize,
    injected: Option<(usize, FailedRankDisposition)>,
    mut launch_one: F,
) -> Vec<RankLaunchOutcome<C>>
where
    F: FnMut(usize) -> RankLaunchOutcome<C>,
{
    let mut out = Vec::with_capacity(p);
    let mut failed = false;
    for r_idx in 0..p {
        if failed {
            out.push(RankLaunchOutcome::NotSubmitted(
                "skipped after prior rank launch failure".into(),
            ));
            continue;
        }
        if let Some((fail_rank, disp)) = injected {
            if fail_rank == r_idx {
                let msg = format!("simulated {disp:?} launch refusal on rank {r_idx}");
                out.push(match disp {
                    FailedRankDisposition::NotSubmitted => RankLaunchOutcome::NotSubmitted(msg),
                    FailedRankDisposition::Uncertain => RankLaunchOutcome::Uncertain(msg),
                });
                failed = true;
                continue;
            }
        }
        let outcome =
            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| launch_one(r_idx))) {
                Ok(outcome) => outcome,
                Err(_) => RankLaunchOutcome::Uncertain(format!(
                    "sequential launch rank {r_idx} panicked"
                )),
            };
        if !matches!(outcome, RankLaunchOutcome::Launched(_)) {
            failed = true;
        }
        out.push(outcome);
    }
    out
}

/// Persistent parked worker pool for parallel multi-GPU `CompiledWholeStep`
/// launches (ranks `1..P` run on persistent threads while rank `0` runs on the
/// coordinator thread).
///
/// Uses owned `Arc<T>` jobs (zero raw pointers), catches panics on every rank
/// including rank 0, settles every dispatched worker on every exit path, and
/// cleanly shuts down and joins already-started workers if spawning fails mid-way.
struct RankLaunchWorker<T: RankLauncher> {
    state: std::sync::Arc<(
        std::sync::Mutex<RankLaunchSlot<T, T::Completion>>,
        std::sync::Condvar,
        std::sync::atomic::AtomicU64,
        std::sync::atomic::AtomicU64,
        std::sync::atomic::AtomicU64,
    )>,
    handle: Option<std::thread::JoinHandle<()>>,
}

struct RankLaunchSlot<T, C> {
    job: Option<RankLaunchJob<T>>,
    generation: u64,
    done: bool,
    shutdown: bool,
    result: Option<RankLaunchOutcome<C>>,
}

struct RankLaunchPool<T: RankLauncher = seismic::CompiledWholeStep> {
    workers: Vec<RankLaunchWorker<T>>,
    generation: std::sync::atomic::AtomicU64,
    pre_wake_gen: std::sync::atomic::AtomicU64,
}

fn shutdown_workers<T: RankLauncher>(workers: &mut [RankLaunchWorker<T>]) {
    for worker in workers.iter_mut() {
        let (lock, cv, _, _, _) = &*worker.state;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.shutdown = true;
        cv.notify_all();
        drop(guard);
        if let Some(handle) = worker.handle.take() {
            let _ = handle.join();
        }
    }
}

impl<T: RankLauncher> RankLaunchPool<T> {
    /// Try to spawn `p - 1` persistent launch threads (`ranks 1..p`). Returns
    /// `None` if `p <= 1` or if any thread fails to spawn (cleanly shutting down
    /// and joining all already-started workers before returning `None`).
    fn try_new(p: usize) -> Option<Self> {
        Self::try_new_with_spawner(p, |name, f| seismic_threads::spawn(name, f))
    }

    fn try_new_with_spawner<F>(p: usize, mut spawner: F) -> Option<Self>
    where
        F: FnMut(
            String,
            Box<dyn FnOnce() + Send + 'static>,
        ) -> std::io::Result<std::thread::JoinHandle<()>>,
    {
        if p <= 1 {
            return None;
        }
        let mut workers = Vec::with_capacity(p - 1);
        for r in 1..p {
            let state = std::sync::Arc::new((
                std::sync::Mutex::new(RankLaunchSlot::<T, T::Completion> {
                    job: None,
                    generation: 0,
                    done: true,
                    shutdown: false,
                    result: None,
                }),
                std::sync::Condvar::new(),
                std::sync::atomic::AtomicU64::new(0), // done_gen
                std::sync::atomic::AtomicU64::new(0), // dispatch_gen
                std::sync::atomic::AtomicU64::new(0), // pre_wake_gen
            ));
            let worker_state = std::sync::Arc::clone(&state);
            let spawn_res = spawner(
                format!("mesh-launch-{r}"),
                Box::new(move || {
                    let (lock, cv, done_gen, dispatch_gen, pre_wake_gen) = &*worker_state;
                    let mut seen_gen = 0u64;
                    let mut seen_pre_wake = 0u64;
                    loop {
                        let job = {
                            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                            loop {
                                if guard.shutdown {
                                    return;
                                }
                                if guard.generation != seen_gen {
                                    break;
                                }
                                let pw = pre_wake_gen.load(std::sync::atomic::Ordering::Acquire);
                                if pw != seen_pre_wake {
                                    seen_pre_wake = pw;
                                    // Pre-woken before host upload: spin briefly
                                    // unlocked so `launch_all` hits a hot worker
                                    // with <1us wakeup latency.
                                    drop(guard);
                                    let spin_start = Instant::now();
                                    while dispatch_gen.load(std::sync::atomic::Ordering::Acquire)
                                        == seen_gen
                                        && spin_start.elapsed().as_micros() < 400
                                    {
                                        std::hint::spin_loop();
                                    }
                                    guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                                    continue;
                                }
                                guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                            }
                            seen_gen = guard.generation;
                            guard.job.take()
                        };
                        let outcome = match job {
                            Some(job) => {
                                execute_rank_launch_job(job, "mesh launch worker panicked")
                            }
                            None => RankLaunchOutcome::Uncertain(
                                "mesh launch worker woken without job".into(),
                            ),
                        };
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        guard.result = Some(outcome);
                        guard.done = true;
                        done_gen.store(seen_gen, std::sync::atomic::Ordering::Release);
                        cv.notify_one();
                    }
                }),
            );
            match spawn_res {
                Ok(handle) => {
                    workers.push(RankLaunchWorker {
                        state,
                        handle: Some(handle),
                    });
                }
                Err(_) => {
                    shutdown_workers(&mut workers);
                    return None;
                }
            }
        }
        Some(Self {
            workers,
            generation: std::sync::atomic::AtomicU64::new(0),
            pre_wake_gen: std::sync::atomic::AtomicU64::new(0),
        })
    }

    /// Pre-wake parked worker threads right before per-step host uploads so
    /// their OS `futex` wakeup (~130us) overlaps with `host_upload` instead of
    /// being exposed on the `launch_all` critical path.
    fn pre_wake(&self) {
        let next_pw = self
            .pre_wake_gen
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;
        for worker in &self.workers {
            let (lock, cv, _, _, pre_wake_gen) = &*worker.state;
            pre_wake_gen.store(next_pw, std::sync::atomic::Ordering::Release);
            let _guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            cv.notify_one();
        }
    }

    /// Launch all `jobs.len()` ranks in parallel: wake persistent workers for
    /// ranks `1..P`, launch rank `0` on the coordinator thread (wrapped in
    /// `catch_unwind`), then wait for and collect EVERY dispatched worker's
    /// outcome in rank order `0..P` on every exit path.
    fn launch_all(&self, jobs: Vec<RankLaunchJob<T>>) -> Vec<RankLaunchOutcome<T::Completion>> {
        debug_assert_eq!(jobs.len(), self.workers.len() + 1);
        let mut iter = jobs.into_iter();
        let job0 = iter.next().expect("rank 0 job present");
        let next_gen = self
            .generation
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            + 1;

        // 1. Dispatch ranks 1..P to persistent worker threads.
        for (worker, job) in self.workers.iter().zip(iter) {
            let (lock, cv, _, dispatch_gen, _) = &*worker.state;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.job = Some(job);
            guard.result = None;
            guard.done = false;
            guard.generation = next_gen;
            dispatch_gen.store(next_gen, std::sync::atomic::Ordering::Release);
            cv.notify_one();
        }

        // 2. Launch rank 0 directly on the coordinator thread inside `catch_unwind`.
        let mut results = Vec::with_capacity(self.workers.len() + 1);
        results.push(execute_rank_launch_job(
            job0,
            "mesh launch rank 0 panicked",
        ));

        // 3. Settle and collect ALL dispatched workers `1..P` unconditionally.
        //    Brief spin-wait on atomic `done_gen` avoids futex sleep/wakeup
        //    jitter when rank 0 and ranks 1..P finish within microseconds.
        for worker in &self.workers {
            let (lock, cv, done_gen, _, _) = &*worker.state;
            let mut spins = 0u32;
            while done_gen.load(std::sync::atomic::Ordering::Acquire) != next_gen && spins < 8192 {
                std::hint::spin_loop();
                spins += 1;
            }
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            while !guard.done {
                guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
            }
            let outcome = guard.result.take().unwrap_or_else(|| {
                RankLaunchOutcome::Uncertain("mesh launch worker returned no result".into())
            });
            results.push(outcome);
        }
        results
    }
}

impl<T: RankLauncher> Drop for RankLaunchPool<T> {
    fn drop(&mut self) {
        shutdown_workers(&mut self.workers);
    }
}

/// End-to-end multi-GPU sharded model executor (`P >= 2`).
///
/// Owns:
/// - [`DeviceGroup`] (`P` opened devices + live `CollectiveGroup::Cuda`)
/// - [`MeshShardPlan`] (disjoint attention heads, FFN columns, vocab shards)
/// Prefill scheduling policy for `P == 2` Dual TX/RX Copy-Engine prefill.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CopyEnginePrefillSchedule {
    /// Select automatically from the model's MoE routing geometry, `M`, and
    /// active wire precision: unsplit `1 × M` for deeply bandwidth-bound MoE
    /// (`M * K / E < 64`, `M * wire_bytes_per_elem <= 2048` where 2-microbatch
    /// splitting duplicates expert weight reads more than serialized PCIe
    /// AllReduce costs), and 2-microbatch `2 × (M / 2)` otherwise.
    #[default]
    Auto,
    /// Force unsplit `1 × M` on Copy-Engine sub-slot `0` (`M >= 32`).
    Unsplit,
    /// Force 2-microbatch `2 × (M / 2)` on Copy-Engine sub-slots `0, 1`
    /// (`M >= 128`, even).
    TwoMicrobatch,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CopyEnginePrefillMode {
    Unsplit,
    TwoMicrobatch,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QueuedReadState {
    /// `StoredTable::queue` succeeded, not yet submitted to any GPU stream.
    Pending,
    /// Submitted to a GPU stream whose completion is tracked for draining.
    Issued,
    /// Submission or drain failed without proving GPU quiescence.
    Uncertain,
}

struct QueuedNGramRead {
    table: Arc<crate::stored_table::StoredTable>,
    value: u64,
    state: QueuedReadState,
}

/// Single owned guard for every `StoredTable::queue(...)` read issued during a
/// mesh step.
struct QueuedNGramReads {
    entries: Vec<QueuedNGramRead>,
}

impl QueuedNGramReads {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    /// Queue `rows` on `table` and immediately take ownership of the queued
    /// timeline value before returning.
    fn queue(
        &mut self,
        table: &Arc<crate::stored_table::StoredTable>,
        rows: crate::stored_table::StepRows,
    ) -> Result<(crate::stored_table::StoredStep, usize), String> {
        let step = table.queue(rows)?;
        let idx = self.entries.len();
        self.entries.push(QueuedNGramRead {
            table: Arc::clone(table),
            value: step.value,
            state: QueuedReadState::Pending,
        });
        Ok((step, idx))
    }

    fn mark_issued(&mut self, indices: &[usize]) {
        for &idx in indices {
            debug_assert_eq!(self.entries[idx].state, QueuedReadState::Pending);
            self.entries[idx].state = QueuedReadState::Issued;
        }
    }

    fn mark_uncertain(&mut self, indices: &[usize]) {
        for &idx in indices {
            self.entries[idx].state = QueuedReadState::Uncertain;
        }
    }

    /// Finalize every tracked `StoredTable` read after GPU drain and before
    /// consuming outputs or committing sequence state.
    fn finish(mut self, gpu_quiesced: bool, abort_reason: &str) -> Result<(), String> {
        let entries = std::mem::take(&mut self.entries);
        if entries.is_empty() {
            return Ok(());
        }
        let mut aborted_tables: Vec<*const crate::stored_table::StoredTable> = Vec::new();
        let is_aborted = |aborted: &[*const crate::stored_table::StoredTable],
                          t: &Arc<crate::stored_table::StoredTable>| {
            aborted.contains(&Arc::as_ptr(t))
        };
        if !gpu_quiesced {
            for entry in &entries {
                if !is_aborted(&aborted_tables, &entry.table) {
                    entry.table.abort(abort_reason);
                    aborted_tables.push(Arc::as_ptr(&entry.table));
                }
            }
            return Ok(());
        }
        for entry in &entries {
            if entry.state == QueuedReadState::Uncertain
                && !is_aborted(&aborted_tables, &entry.table)
            {
                entry.table.abort(abort_reason);
                aborted_tables.push(Arc::as_ptr(&entry.table));
            }
        }

        let mut first_err: Option<String> = None;
        for entry in &entries {
            if entry.state == QueuedReadState::Issued
                && !is_aborted(&aborted_tables, &entry.table)
            {
                if let Some(failure) = entry.table.failure(entry.value) {
                    if first_err.is_none() {
                        first_err = Some(format!(
                            "stored table step {} failed: {}",
                            entry.value, failure.error
                        ));
                    }
                }
            }
        }

        for entry in &entries {
            if entry.state == QueuedReadState::Pending
                && !is_aborted(&aborted_tables, &entry.table)
            {
                if let Err(e) = entry.table.abandon(entry.value) {
                    entry
                        .table
                        .abort(format!("abandon step {} failed: {e}", entry.value));
                    aborted_tables.push(Arc::as_ptr(&entry.table));
                    if first_err.is_none() {
                        first_err = Some(format!(
                            "stored table abandon step {} failed: {e}",
                            entry.value
                        ));
                    }
                }
            }
        }

        for entry in &entries {
            if !is_aborted(&aborted_tables, &entry.table) {
                entry.table.retire(entry.value);
            }
        }

        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Drop for QueuedNGramReads {
    fn drop(&mut self) {
        if self.entries.is_empty() {
            return;
        }
        let mut aborted: Vec<*const crate::stored_table::StoredTable> = Vec::new();
        for entry in self.entries.drain(..) {
            let ptr = Arc::as_ptr(&entry.table);
            if !aborted.contains(&ptr) {
                entry
                    .table
                    .abort("queued ngram reads dropped without finish");
                aborted.push(ptr);
            }
        }
    }
}

/// - [`MeshStateStore`] (1 logical owner over `P` per-rank KV `StateStore`s)
/// - `P` [`ShardedRank`]s, each holding ONLY its sliced weights in VRAM and
///   its own sealed per-sublayer native graphs.
pub struct ShardedMeshExecutor {
    device_group: std::mem::ManuallyDrop<DeviceGroup>,
    shard_plan: MeshShardPlan,
    mesh_state: std::mem::ManuallyDrop<MeshStateStore>,
    ranks: std::mem::ManuallyDrop<Vec<ShardedRank>>,
    /// Pooled multi-GPU Tier-0 expert residency directory (`Some` iff the
    /// loaded model uses a streamed `ExpertBank`).
    mesh_bank: Option<Arc<Mutex<MeshExpertBank>>>,
    /// Single-publisher multi-GPU routing watcher (`Some` iff `mesh_bank` is
    /// `Some`).
    mesh_watcher: Option<Arc<MeshWatcher>>,
    /// Atomic telemetry counters for streamed `MeshExpertBank` flights.
    mesh_bank_counters: Option<Arc<MeshBankCounters>>,
    /// Generation/layer-scoped omitted-pick registry shared across all `P`
    /// streamed-bank ranks (`Some` iff `mesh_bank` is `Some`).
    mesh_omitted_picks: Option<Arc<OmittedPickRegistry>>,
    /// `true` iff ANY rank has a streamed `ExpertBank` attached (even in mixed
    /// configurations where `mesh_bank` is `None`), computed once at load time
    /// to gate Copy-Engine prefill and `step_tokens_all_row_logits`.
    has_any_streamed_bank: bool,
    /// Count of streamed-bank steps that executed through `StepRoute::Grouped`
    /// (`rows > VERIFY_ROWS`, `Split::Front / Fill / Pass / Combine`).
    streamed_grouped_steps: u64,
    /// Count of streamed-bank calls that entered the transactional decode-tail
    /// chunker (`decode_rows < rows <= VERIFY_ROWS`, `StepRoute::Decode`).
    streamed_decode_tail_steps: u64,
    /// Maximum `NGramHash::context` required across all `Operator::NGramInput`
    /// layers in this model (`0` when the model has no `NGramInput` layers).
    ngram_max_context: usize,
    /// Persistent per-rank launch pool (`P - 1` parked worker threads) for
    /// parallel `CompiledWholeStep::launch()` with zero per-step thread spawn.
    launch_pool: Option<RankLaunchPool>,
    hidden: u64,
    vocab: u64,
    max_seq_len: usize,
    /// Set once any rank enters permanent `Uncertain` quarantine (where a GPU
    /// stream may remain parked at `start_gate` until process exit); `Drop`
    /// retains GPU resources without synchronizing parked streams.
    quarantined: bool,
    /// Test-only: one-shot launch failure injection `(rank, disposition)` for
    /// exercising abortable start-gate recovery and quarantine paths.
    fail_next_launch: Option<(usize, FailedRankDisposition)>,
    /// Test-only: one-shot direct-fallback failure injection `(rank, after_ops)`
    /// right after issuing `after_ops` CUDA external ops in direct mode.
    fail_next_direct_after_external_ops: Option<(usize, usize)>,
    /// Test-only: one-shot fault injection for `step_pipelined_prefill`.
    fail_next_pipelined_fault: Option<PipelinedPrefillFault>,
    /// Prefill scheduling policy for `P == 2` Dual TX/RX Copy-Engine prefill.
    copy_engine_prefill_schedule: CopyEnginePrefillSchedule,
    /// Test-only: one-shot failure injection on `rank` immediately after
    /// `entry.outputs.take()` (leaving `outputs == None`) to verify the single
    /// post-quiescence discard-on-failure owner recovers cleanly on retry.
    fail_next_after_outputs_take: Option<usize>,
    /// Test-only: one-shot pre-submit refusal on `rank` immediately after
    /// `StoredTable::queue(...)` succeeds, to verify `QueuedNGramReads`
    /// abandons the unissued read cleanly without wedging the table timeline.
    fail_next_after_ngram_queue: Option<usize>,
}

impl Drop for ShardedMeshExecutor {
    fn drop(&mut self) {
        if self.quarantined {
            // Parked `start_gate` streams must not be synchronized during Drop;
            // keep all GPU contexts, state pools, and collective buffers
            // quarantined until OS process teardown.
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

fn bind_weight_port(resident: &ResidentTarget, port: &WeightPort) -> Result<Tensor, String> {
    resident.bound(port.role, port.part).cloned()
}

fn build_state_store_for_rank(
    device: &Device,
    state_plan: &StateResourcePlan,
    max_seq_len: usize,
) -> Result<magnitude_state::StoreBindings, String> {
    let charges = Charges::tally(device);
    let pool_charges = PoolCharges::one(&charges);
    let target_state = state_plan.target_state();
    // Use the exact planned `target_state.granule` so `StateStore`'s per-domain
    // `slab_rows` matches the `history.slab_rows` compiled into attention
    // graphs; clamping the granule upward would enlarge `slab_rows` in the
    // store while kernels still divide by the planned `slab_rows`, indexing
    // unbacked slab table entries on rows >= planned `slab_rows`.
    let granule = target_state.granule;
    let total_logical_rows = max_seq_len.max(1);
    let mut sized_domains = Vec::with_capacity(target_state.history.len());
    for mut dom in target_state.history.clone() {
        dom.logical_rows = total_logical_rows;
        sized_domains.push(dom);
    }
    let required_history_bytes: u64 = target_state
        .domains
        .iter()
        .map(|d| d.row_bytes.saturating_mul(total_logical_rows as u64))
        .fold(0u64, u64::saturating_add);
    let rounded_required = required_history_bytes
        .saturating_add(granule.saturating_sub(1))
        .checked_div(granule)
        .unwrap_or(1)
        .saturating_mul(granule)
        .saturating_add(granule.saturating_mul(2));
    let max_pool_bytes = granule.saturating_mul(64).max(rounded_required);
    let history_pool = Pool::open(&pool_charges, Contract::DeviceOnly, granule, max_pool_bytes)
        .map_err(|e| format!("open KV pool: {e}"))?;
    let recurrent_pool = match target_state.recurrent_granule {
        Some(rec_granule) => {
            let rec_max = rec_granule.saturating_mul(16);
            Some(
                Pool::open(&pool_charges, Contract::DeviceOnly, rec_granule, rec_max)
                    .map_err(|e| format!("open recurrent pool: {e}"))?,
            )
        }
        None => None,
    };
    let pools = StatePools {
        history: history_pool,
        recurrent: recurrent_pool,
    };
    let (_store, bindings) = StateStore::new(
        &charges,
        pools,
        total_logical_rows,
        total_logical_rows,
        sized_domains,
        target_state.recurrent_components.clone(),
        target_state.bank_capacity,
    )
    .map_err(|e| format!("create StateStore: {e}"))?;
    Ok(bindings)
}

fn pick_head_kernel(
    head: &crate::native::ReadoutHeadKernels,
) -> &seismic::NativeKernel<readout_head_rows::Entry> {
    match head {
        crate::native::ReadoutHeadKernels::Packed { head, .. } => {
            <NativeGraph as GraphDraft>::pick(head, &Dim::from(1u64))
        }
        crate::native::ReadoutHeadKernels::Qualified { packed, .. } => pick_head_kernel(packed),
    }
}

/// Minimum physical vocabulary size for compute-sharded `lm_head` readout
/// across `P >= 2` ranks when `output.weight` is physically `AxisSlice::Full`.
const MIN_COMPUTE_SHARDED_VOCAB: u64 = 64;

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

        let fallback = || {
            let mut out = Vec::with_capacity(p);
            for r in 0..p {
                out.push(RankReadoutVocab {
                    vocab_start: 0,
                    vocab_len: if r == 0 { physical_vocab } else { 0 },
                    vocab_sharded: false,
                    slice_output_weight_view: false,
                });
            }
            (physical_vocab, out)
        };

        if p < 2 || physical_vocab < MIN_COMPUTE_SHARDED_VOCAB {
            return Ok(fallback());
        }

        let mut cursor = 0u64;
        let mut active_ranks = 0usize;
        for (r, rank_plan) in shard_plan.ranks.iter().enumerate() {
            let range = rank_plan.vocab.range;
            if range.start != cursor || range.end < range.start || range.end > physical_vocab {
                return Ok(fallback());
            }
            cursor = range.end;
            let len = range.len();
            if len > 0 {
                if !range
                    .start
                    .is_multiple_of(magnitude_cost_model::VOCAB_BITMASK_ALIGN)
                    || !can_slice(r, range.start, range.end)
                {
                    return Ok(fallback());
                }
                active_ranks += 1;
            }
        }
        if cursor != physical_vocab || active_ranks < 2 {
            return Ok(fallback());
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

impl ShardedRank {
    fn load(
        init: ShardedRankInit,
        shard_plan: &MeshShardPlan,
        readout_vocab: RankReadoutVocab,
        kv_logical_rows: u64,
    ) -> Result<Self, String> {
        let charges = Charges::tally(&init.device);
        let resident_weight_bytes: u64 = init
            .load_plan
            .weight_demands()
            .map_err(|e| format!("compute sharded weight demands: {e}"))?[0]
            .device;

        let RankReadoutVocab {
            vocab_start,
            vocab_len,
            vocab_sharded,
            slice_output_weight_view,
        } = readout_vocab;
        let expert_sharded = !shard_plan.ranks[init.rank].full_model_resident
            && shard_plan.ranks[init.rank]
                .expert
                .as_ref()
                .is_some_and(crate::mesh::ExpertShard::is_sharded);
        let cuda_ordinal = init.device.cuda_ordinal();
        let bank = init.resident.bank.clone();
        let streams = StreamsGeometry::of(&init.definition.decoder)
            .map_err(|e| format!("rank {} streams geometry: {e}", init.rank))?;
        let bar = if matches!(
            init.definition.decoder.residual,
            ResidualForm::BlockAttention { .. }
        ) {
            let limits = default_sharded_limits(64);
            let prepared = PreparedBlockAttnRes::prepare_from_load_sharded(
                &init.device,
                &init.load_plan,
                limits,
                &init.definition.decoder,
                init.attested.attested_target(),
                &[1],
                Vec::new(),
            )?;
            let bound = BoundBlockAttnRes::bind(
                Arc::new(prepared),
                &charges,
                &init.resident,
                1,
                1,
            )?;
            Some(bound)
        } else {
            None
        };

        Ok(Self {
            rank: init.rank,
            cuda_ordinal,
            device: init.device,
            charges,
            definition: init.definition,
            load_plan: init.load_plan,
            state_plan: init.state_plan,
            resident: init.resident,
            attested: init.attested,
            bar,
            bank,
            streams,
            resident_weight_bytes,
            vocab_start,
            vocab_len,
            vocab_sharded,
            slice_output_weight_view,
            expert_sharded,
            kv_logical_rows,
            graphs: BTreeMap::new(),
            graph_use_epoch: 0,
            max_retained_row_classes: MAX_RETAINED_ROW_CLASSES,
            pipelined_banks: None,
        })
    }

    fn evict_lru_if_full(&mut self) {
        let cap = self.max_retained_row_classes.max(1);
        while self.graphs.len() >= cap {
            // Prefer evicting the least-recently-used non-decode class (`rows != 1`)
            // so steady-state decode remains pinned. Fall back to the oldest
            // `rows == 1` entry only if every retained class is `rows == 1`.
            let victim = self
                .graphs
                .iter()
                .filter(|(&(rows, _), _)| rows != 1)
                .min_by_key(|(_, g)| g.last_used_epoch)
                .or_else(|| self.graphs.iter().min_by_key(|(_, g)| g.last_used_epoch))
                .map(|(&k, _)| k);
            let Some(victim_key) = victim else {
                break;
            };
            self.graphs.remove(&victim_key);
        }
    }

    fn ensure_graphs(
        &mut self,
        rows: u64,
        segments: u64,
    ) -> Result<&mut ShardedRowClassGraphs, String> {
        let key = (rows, segments);
        self.graph_use_epoch = self.graph_use_epoch.wrapping_add(1);
        let epoch = self.graph_use_epoch;
        if let Some(existing) = self.graphs.get_mut(&key) {
            existing.last_used_epoch = epoch;
            return Ok(self.graphs.get_mut(&key).expect("present"));
        }
        self.evict_lru_if_full();
        let mut built = self.build_graphs(rows, segments, SubmissionMode::Graphed)?;
        built.last_used_epoch = epoch;
        self.graphs.insert(key, built);
        Ok(self.graphs.get_mut(&key).expect("inserted"))
    }

    fn extract_bar_layer_states(
        &self,
        adv_bindings: &magnitude_state::OwnedAdvanceBindings,
    ) -> Result<Vec<BlockAttnResLayerState>, String> {
        let mut layers = Vec::with_capacity(self.definition.decoder.blocks.len());
        let mut arena_cursor = 0usize;
        let slab_banks = self
            .state_plan
            .target_state()
            .recurrent_components
            .first()
            .map(|_| self.state_plan.target_state().bank_capacity.active.max(1) as u32)
            .unwrap_or(1);
        for (b_idx, block) in self.definition.decoder.blocks.iter().enumerate() {
            let target_layer = LayerRef::Target(b_idx as u32);
            let mut planes = adv_bindings
                .history
                .iter()
                .filter(|p| p.layer == target_layer);
            let history_key = planes
                .next()
                .ok_or_else(|| format!("block {b_idx} missing BlockAttnRes key history plane"))?
                .buffer
                .clone();
            let history_value = planes
                .next()
                .ok_or_else(|| format!("block {b_idx} missing BlockAttnRes value history plane"))?
                .buffer
                .clone();
            let slab_rows = self
                .state_plan
                .target_state()
                .layer_history(target_layer)
                .map(|lh| lh.store.slab_rows as u32)
                .unwrap_or(1);
            let mut take_conv = |present: bool| -> Result<Option<Tensor>, String> {
                if !present {
                    return Ok(None);
                }
                let t = adv_bindings
                    .recurrent
                    .get(arena_cursor)
                    .ok_or_else(|| format!("block {b_idx} missing ConvWindow arena"))?
                    .clone();
                arena_cursor += 1;
                Ok(Some(t))
            };
            let (has_kc, has_vc) = match block.sublayers.first().map(|s| &s.op) {
                Some(Operator::Attention(a)) => match &a.history[0].rows {
                    magnitude_family_contracts::HistoryRows::Own(
                        magnitude_family_contracts::RowProducer::Projected(p),
                    ) => (p.key_conv.is_some(), p.value_conv.is_some()),
                    _ => (false, false),
                },
                _ => (false, false),
            };
            let has_attn_pc = block
                .sublayers
                .first()
                .is_some_and(|s| s.post_conv.is_some());
            let has_ffn_pc = block
                .sublayers
                .get(1)
                .is_some_and(|s| s.post_conv.is_some());
            layers.push(BlockAttnResLayerState {
                history_key,
                history_value,
                key_conv_window: take_conv(has_kc)?,
                value_conv_window: take_conv(has_vc)?,
                attn_post_conv_window: take_conv(has_attn_pc)?,
                ffn_post_conv_window: take_conv(has_ffn_pc)?,
                slab_rows,
                slab_banks,
            });
        }
        Ok(layers)
    }

    fn build_bar_row_class(
        &self,
        rows: u64,
        segments: u64,
        adv_bindings: &magnitude_state::OwnedAdvanceBindings,
        submission_override: Option<SubmissionMode>,
    ) -> Result<ShardedBarRowClass, String> {
        let bar = self
            .bar
            .as_ref()
            .ok_or("build_bar_row_class called without BoundBlockAttnRes")?;
        let layer_states = self.extract_bar_layer_states(adv_bindings)?;
        let family = build_sharded_bar_family(
            bar,
            &self.definition.decoder,
            &layer_states,
            rows,
            1,
            segments,
            submission_override,
        )?;
        let entry_slot = family
            .entry
            .plan
            .new_slot(&self.charges)
            .map_err(|e| format!("bar entry slot: {e}"))?;
        let entry_outputs = make_reusable_outputs(&family.entry.plan, &self.charges)?;
        let mut block_slots = Vec::with_capacity(family.blocks.len());
        for (i, (attn_part, attn_post)) in family.blocks.iter().enumerate() {
            let s1 = attn_part
                .plan
                .new_slot(&self.charges)
                .map_err(|e| format!("bar block {i} attn_partial slot: {e}"))?;
            let o1 = make_reusable_outputs(&attn_part.plan, &self.charges)?;
            let s2 = attn_post
                .plan
                .new_slot(&self.charges)
                .map_err(|e| format!("bar block {i} attn_post slot: {e}"))?;
            let o2 = make_reusable_outputs(&attn_post.plan, &self.charges)?;
            block_slots.push((s1, Some(o1), s2, Some(o2)));
        }
        let exit_slot = family
            .exit
            .plan
            .new_slot(&self.charges)
            .map_err(|e| format!("bar exit slot: {e}"))?;
        let exit_outputs = make_reusable_outputs(&family.exit.plan, &self.charges)?;
        let layer_conv_offsets: Vec<(bool, bool, bool, bool)> = layer_states
            .iter()
            .map(|ls| {
                (
                    ls.key_conv_window.is_some(),
                    ls.value_conv_window.is_some(),
                    ls.attn_post_conv_window.is_some(),
                    ls.ffn_post_conv_window.is_some(),
                )
            })
            .collect();
        Ok(ShardedBarRowClass {
            family,
            entry_slot,
            entry_outputs: Some(entry_outputs),
            block_slots,
            exit_slot,
            exit_outputs: Some(exit_outputs),
            layer_conv_offsets,
        })
    }

    fn ensure_bar_row_class(
        &mut self,
        rows: u64,
        segments: u64,
        adv_bindings: &magnitude_state::OwnedAdvanceBindings,
    ) -> Result<(), String> {
        let key = (rows, segments);
        if self
            .graphs
            .get(&key)
            .is_some_and(|g| g.bar_row_class.is_some())
        {
            return Ok(());
        }
        let bar_rc = self.build_bar_row_class(rows, segments, adv_bindings, None)?;
        let g = self.graphs.get_mut(&key).expect("graphs ensured");
        g.bar_row_class = Some(bar_rc);
        Ok(())
    }

    fn ensure_pipelined_bar_row_class(
        &mut self,
        rows: u64,
        segments: u64,
        adv_bindings: &magnitude_state::OwnedAdvanceBindings,
    ) -> Result<(), String> {
        let needs_a = self
            .pipelined_banks
            .as_ref()
            .is_some_and(|s| s.bank_a.bar_row_class.is_none());
        let needs_b = self.pipelined_banks.as_ref().is_some_and(|s| {
            s.bank_b
                .as_ref()
                .is_some_and(|b| b.bar_row_class.is_none())
        });
        if !needs_a && !needs_b {
            return Ok(());
        }
        // Match `ensure_pipelined_banks`: Copy-Engine prefill sublayer plans
        // run `SubmissionMode::Direct` so 98 standalone BAR plans never thrash
        // `GraphBudget` or trigger synchronous `cuGraphExecDestroy` stalls.
        let bar_a = if needs_a {
            Some(self.build_bar_row_class(
                rows,
                segments,
                adv_bindings,
                Some(SubmissionMode::Direct),
            )?)
        } else {
            None
        };
        let bar_b = if needs_b {
            Some(self.build_bar_row_class(
                rows,
                segments,
                adv_bindings,
                Some(SubmissionMode::Direct),
            )?)
        } else {
            None
        };
        let banks = self
            .pipelined_banks
            .as_mut()
            .expect("pipelined banks ensured");
        if let Some(a) = bar_a {
            banks.bank_a.bar_row_class = Some(a);
        }
        if let Some(b) = bar_b {
            banks
                .bank_b
                .as_mut()
                .expect("bank B allocated")
                .bar_row_class = Some(b);
        }
        Ok(())
    }

    fn ensure_pipelined_banks(
        &mut self,
        rows: u64,
        segments: u64,
        need_bank_b: bool,
    ) -> Result<(), String> {
        let key = (rows, segments);
        if let Some(existing) = self.pipelined_banks.as_ref() {
            if existing.key == key {
                if need_bank_b && existing.bank_b.is_none() {
                    let bank_b = self.build_graphs(rows, segments, SubmissionMode::Direct)?;
                    self.pipelined_banks
                        .as_mut()
                        .expect("pipelined banks present")
                        .bank_b = Some(bank_b);
                }
                return Ok(());
            }
        }
        // Use `SubmissionMode::Direct` for Copy-Engine prefill banks so
        // per-sublayer slots never compete with decode/prefill `GraphBudget`
        // or trigger hot-path `cuGraphExecDestroy` stalls.
        let bank_a = self.build_graphs(rows, segments, SubmissionMode::Direct)?;
        let bank_b = if need_bank_b {
            Some(self.build_graphs(rows, segments, SubmissionMode::Direct)?)
        } else {
            None
        };
        self.pipelined_banks = Some(PipelinedBankSet {
            key,
            bank_a,
            bank_b,
        });
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_hc_widen_graph(
        &self,
        streams_geom: StreamsGeometry,
        streams_kernels: &crate::native::StreamsKernels,
        rows: u64,
        submission: SubmissionMode,
        family_constants: &FamilyConstants,
        const_cache: &mut ConstantTensors,
        all_constants: &mut Vec<Tensor>,
    ) -> Result<ShardedHcWidenGraph, String> {
        let mut g = self.device.native_graph();
        let rows_dim = Dim::from(rows);
        let hidden_dim = Dim::from(streams_geom.hidden);
        let hidden_in = GraphDraft::port(&mut g, Element::f32(), &[&rows_dim, &hidden_dim])
            .map_err(|e| e.to_string())?;
        let mut consts = Vec::new();
        let entries: StreamsEntries<'_, NativeGraph> = streams_kernels.into();
        let copies = GraphConstant::f32(&mut g, &vec![1.0f32; streams_geom.streams as usize])
            .map_err(|e| format!("hc widen scales: {e}"))?;
        let scales_t = copies.port().tensor().clone();
        consts.push(copies);
        let streams_out = g
            .enqueue(
                entries.repeat,
                magnitude_kernels::repeat_rows::WorkflowArgs {
                    rows: hidden_in.tensor().into(),
                    scales: (&scales_t).into(),
                },
            )
            .map_err(|e| format!("hc widen graph: {e}"))?
            .value;
        g.export(&streams_out).map_err(|e| e.to_string())?;
        let plan = seal_plan_with_mode(g, submission).map_err(|e| format!("seal hc widen: {e}"))?;
        let mut fixed: Vec<(&NativePort, Tensor)> = Vec::new();
        for c in &mut consts {
            family_constants.share(c);
            let t = const_cache.tensor(c)?;
            fixed.push((c.port(), t.clone()));
            all_constants.push(t);
        }
        let fixed_refs: Vec<(&NativePort, &Tensor)> = fixed.iter().map(|(p, t)| (*p, t)).collect();
        let bound = plan
            .bind_static(&self.charges, &fixed_refs)
            .map_err(|e| format!("bind hc widen: {e}"))?;
        let slot = plan
            .new_slot(&self.charges)
            .map_err(|e| format!("hc widen slot: {e}"))?;
        let outputs = make_reusable_outputs(&plan, &self.charges)?;
        // Under Sinkhorn mixing by the previous site's pre (`SinkhornInput::PreviousSite`),
        // the first site reads one-hot `[1.0, 0.0, ..., 0.0]` per row.
        let initial_pre = if let Some(s) = streams_geom.carried_pre() {
            let mut one_hot = Tensor::zeros(&self.charges, Element::f32(), &[rows, s])
                .map_err(|e| format!("hc widen initial_pre: {e}"))?;
            let mut host = vec![0.0f32; (rows * s) as usize];
            for r in 0..(rows as usize) {
                host[r * (s as usize)] = 1.0;
            }
            let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
            one_hot
                .write_from_host(&bytes)
                .map_err(|e| format!("write hc widen initial_pre: {e}"))?;
            Some(one_hot)
        } else {
            None
        };
        Ok(ShardedHcWidenGraph {
            plan,
            bound,
            slot,
            outputs: Some(outputs),
            hidden_in,
            streams_out,
            initial_pre,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_hc_join_graph(
        &self,
        streams_geom: StreamsGeometry,
        streams_kernels: &crate::native::StreamsKernels,
        f32_copy: &seismic::NativeKernel<feature_copy::Entry>,
        reduced_buf: &Tensor,
        rows: u64,
        submission: SubmissionMode,
        family_constants: &FamilyConstants,
        const_cache: &mut ConstantTensors,
        all_constants: &mut Vec<Tensor>,
    ) -> Result<ShardedHcJoinGraph, String> {
        let entries: StreamsEntries<'_, NativeGraph> = streams_kernels.into();
        let join_entry = entries
            .sinkhorn()
            .ok_or("HyperConnections sharded join requires Sinkhorn stream_join kernel")?
            .join;
        let mut g = self.device.native_graph();
        let rows_dim = Dim::from(rows);
        let streams_w = Dim::from(streams_geom.width());
        let hidden_dim = Dim::from(streams_geom.hidden);
        let join_w = Dim::from(streams_geom.join_width());
        let streams_in = GraphDraft::port(&mut g, Element::f32(), &[&rows_dim, &streams_w])
            .map_err(|e| e.to_string())?;
        let mut reduced_in = GraphDraft::port(&mut g, Element::f32(), &[&rows_dim, &hidden_dim])
            .map_err(|e| e.to_string())?;
        let join_in = GraphDraft::port(&mut g, Element::f32(), &[&rows_dim, &join_w])
            .map_err(|e| e.to_string())?;
        let streams_out = stream_join(
            &mut g,
            join_entry,
            streams_geom.numbers(),
            streams_in.tensor(),
            reduced_in.tensor(),
            join_in.tensor(),
            rows,
        )
        .map_err(|e| format!("hc join graph: {e}"))?;
        // Zero `reduced_buf` after consuming it so the next sublayer's
        // `AllReduce(partial -> reduced_buf)` starts from exact 0.
        let mut zeros = GraphConstant::row_zeros(&mut g, Element::f32(), rows_dim, &hidden_dim, None)
            .map_err(|e| e.to_string())?;
        let zero_dst = reduced_in.tensor_mut();
        g.enqueue(
            f32_copy,
            feature_copy::WorkflowArgs {
                input: zeros.port().tensor().into(),
                out: zero_dst.into(),
            },
        )
        .map_err(|e| format!("hc join zero reduced_buf: {e}"))?;
        g.export(&streams_out).map_err(|e| e.to_string())?;
        let plan = seal_plan_with_mode(g, submission).map_err(|e| format!("seal hc join: {e}"))?;
        family_constants.share(&mut zeros);
        let zeros_t = const_cache.tensor(&zeros)?;
        all_constants.push(zeros_t.clone());
        let fixed_refs: [(&NativePort, &Tensor); 2] = [
            (&reduced_in, reduced_buf),
            (zeros.port(), &zeros_t),
        ];
        let bound = plan
            .bind_static(&self.charges, &fixed_refs)
            .map_err(|e| format!("bind hc join: {e}"))?;
        let slot = plan
            .new_slot(&self.charges)
            .map_err(|e| format!("hc join slot: {e}"))?;
        let outputs = make_reusable_outputs(&plan, &self.charges)?;
        Ok(ShardedHcJoinGraph {
            plan,
            bound,
            slot,
            outputs: Some(outputs),
            streams_in,
            join_in,
            streams_out,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn build_hc_collapse_graph(
        &self,
        decoder: &Decoder,
        streams_geom: StreamsGeometry,
        streams_kernels: &crate::native::StreamsKernels,
        rows: u64,
        submission: SubmissionMode,
        family_constants: &FamilyConstants,
        const_cache: &mut ConstantTensors,
        all_constants: &mut Vec<Tensor>,
    ) -> Result<ShardedHcCollapseGraph, String> {
        let entries: StreamsEntries<'_, NativeGraph> = streams_kernels.into();
        let collapse_entry = entries
            .sinkhorn()
            .ok_or("HyperConnections exit collapse requires Sinkhorn stream_collapse kernel")?
            .collapse;
        let exit_mode = SinkhornExit::of_decoder(decoder).map_err(|e| e.to_string())?;
        let mut g = self.device.native_graph();
        let rows_dim = Dim::from(rows);
        let streams_w = Dim::from(streams_geom.width());
        let streams_in = GraphDraft::port(&mut g, Element::f32(), &[&rows_dim, &streams_w])
            .map_err(|e| e.to_string())?;
        let pre_in = match streams_geom.carried_pre() {
            Some(s) => Some(
                GraphDraft::port(&mut g, Element::f32(), &[&rows_dim, &Dim::from(s)])
                    .map_err(|e| e.to_string())?,
            ),
            None => None,
        };
        let carry = ResidualCarry {
            rows: streams_in.tensor().clone(),
            pre: pre_in.as_ref().map(|p| p.tensor().clone()),
        };
        let mut consts = Vec::new();
        let hidden_out = stream_collapse(
            &mut g,
            collapse_entry,
            streams_geom.numbers(),
            &carry,
            exit_mode,
            rows,
            &mut consts,
        )
        .map_err(|e| format!("hc collapse graph: {e}"))?;
        g.export(&hidden_out).map_err(|e| e.to_string())?;
        let plan =
            seal_plan_with_mode(g, submission).map_err(|e| format!("seal hc collapse: {e}"))?;
        let mut fixed: Vec<(&NativePort, Tensor)> = Vec::new();
        for c in &mut consts {
            family_constants.share(c);
            let t = const_cache.tensor(c)?;
            fixed.push((c.port(), t.clone()));
            all_constants.push(t);
        }
        let fixed_refs: Vec<(&NativePort, &Tensor)> = fixed.iter().map(|(p, t)| (*p, t)).collect();
        let bound = plan
            .bind_static(&self.charges, &fixed_refs)
            .map_err(|e| format!("bind hc collapse: {e}"))?;
        let slot = plan
            .new_slot(&self.charges)
            .map_err(|e| format!("hc collapse slot: {e}"))?;
        let outputs = make_reusable_outputs(&plan, &self.charges)?;
        Ok(ShardedHcCollapseGraph {
            plan,
            bound,
            slot,
            outputs: Some(outputs),
            streams_in,
            pre_in,
            hidden_out,
        })
    }

    #[allow(clippy::large_stack_frames)]
    fn build_graphs(
        &self,
        rows: u64,
        segments: u64,
        submission: SubmissionMode,
    ) -> Result<Box<ShardedRowClassGraphs>, String> {
        let attested: &AttestedTarget = self.attested.attested_target();
        let decoder: &Decoder = &self.definition.decoder;
        let hidden = decoder.hidden;
        let planned: &dyn PlannedWeights = &self.load_plan;
        let family_constants = FamilyConstants::default();
        let mut const_cache = ConstantTensors::new(&self.charges);
        let mut all_constants: Vec<Tensor> = Vec::new();

        // 0. Preallocate per-row-class control tensors upfront in ONE contiguous
        //    64-byte-aligned `i32` VRAM slab so every graph binds stable device
        //    addresses in `bind_static` AND per-step `upload_controls_async`
        //    coalesces all active control uploads into ONE `cuMemcpyHtoDAsync`
        //    per rank.
        let rows_usize = rows as usize;
        let has_attention = !self.state_plan.target_state().domains.is_empty();
        let has_recurrent = !self.state_plan.target_state().recurrent_components.is_empty();
        let num_domains = self.state_plan.target_state().domains.len();
        let align16 = |n: u64| (n + 15) & !15; // 16 * 4 B = 64 B alignment
        let mut cursor = 0u64;
        let mut reserve = |elems: u64| -> (u64, u64) {
            let start = cursor;
            cursor += align16(elems.max(1));
            (start, elems)
        };
        let tok_span = reserve(rows);
        let coords_span = if has_attention { Some(reserve(rows * 4)) } else { None };
        let mut domain_spans = Vec::with_capacity(num_domains);
        if has_attention {
            for _ in 0..num_domains {
                domain_spans.push((
                    reserve(rows),
                    reserve(rows * segments * 2),
                    reserve(rows * 2),
                ));
            }
        }
        let rec_spans = if has_recurrent {
            Some((reserve(1), reserve(1), reserve(1), reserve(1)))
        } else {
            None
        };
        let control_slab =
            Tensor::zeros(&self.charges, Element::i32(), &[cursor.max(16)]).map_err(|e| e.to_string())?;
        let slice_ctrl = |span: (u64, u64), shape: &[u64]| -> Result<Tensor, String> {
            control_slab
                .slice_leading(span.0, span.0 + span.1)
                .map_err(|e| e.to_string())?
                .reshape(shape)
                .map_err(|e| e.to_string())
        };
        let tokens_buf = slice_ctrl(tok_span, &[rows])?;
        let coords_buf = match coords_span {
            Some(span) => slice_ctrl(span, &[rows, 4])?,
            None => Tensor::zeros(&self.charges, Element::i32(), &[rows, 4])
                .map_err(|e| e.to_string())?,
        };
        let fresh_init: Vec<u8> = (0..rows_usize)
            .flat_map(|i| [0i32, (i + 1) as i32])
            .flat_map(i32::to_le_bytes)
            .collect();
        let mut domain_controls = Vec::with_capacity(num_domains);
        for d_idx in 0..num_domains {
            let (dests_buf, visible_buf, mut fresh_buf) = if let Some(&(ds, vs, fs)) = domain_spans.get(d_idx) {
                (
                    slice_ctrl(ds, &[rows])?,
                    slice_ctrl(vs, &[rows, segments, 2])?,
                    slice_ctrl(fs, &[rows, 2])?,
                )
            } else {
                (
                    Tensor::zeros(&self.charges, Element::i32(), &[rows])
                        .map_err(|e| e.to_string())?,
                    Tensor::zeros(&self.charges, Element::i32(), &[rows, segments, 2])
                        .map_err(|e| e.to_string())?,
                    Tensor::zeros(&self.charges, Element::i32(), &[rows, 2])
                        .map_err(|e| e.to_string())?,
                )
            };
            fresh_buf
                .write_from_host(&fresh_init)
                .map_err(|e| format!("init fresh_buf domain {d_idx}: {e}"))?;
            domain_controls.push(DomainControlBufs {
                domain: magnitude_state::HistoryDomainId(d_idx),
                dests_buf,
                visible_buf,
                fresh_buf,
            });
        }
        let mut out_row_buf =
            Tensor::zeros(&self.charges, Element::i32(), &[1]).map_err(|e| e.to_string())?;
        let mut segments_buf =
            Tensor::zeros(&self.charges, Element::i32(), &[2, 2]).map_err(|e| e.to_string())?;
        let (stop_buf, prev_bank_buf, prev_tape_buf, next_bank_buf) = match rec_spans {
            Some((s, pb, pt, nb)) => (
                slice_ctrl(s, &[1])?,
                slice_ctrl(pb, &[1])?,
                slice_ctrl(pt, &[1])?,
                slice_ctrl(nb, &[1])?,
            ),
            None => (
                Tensor::zeros(&self.charges, Element::i32(), &[1]).map_err(|e| e.to_string())?,
                Tensor::zeros(&self.charges, Element::i32(), &[1]).map_err(|e| e.to_string())?,
                Tensor::zeros(&self.charges, Element::i32(), &[1]).map_err(|e| e.to_string())?,
                Tensor::zeros(&self.charges, Element::i32(), &[1]).map_err(|e| e.to_string())?,
            ),
        };
        all_constants.push(control_slab);

        // Initialize row-class-invariant control tensors ONCE here (never uploaded per step).
        let out_row_init = ((rows_usize - 1) as i32).to_le_bytes();
        out_row_buf
            .write_from_host(&out_row_init)
            .map_err(|e| format!("init out_row_buf: {e}"))?;
        let rows_i32 = rows as i32;
        let segments_init: Vec<u8> = [0i32, rows_i32, rows_i32, rows_i32]
            .into_iter()
            .flat_map(i32::to_le_bytes)
            .collect();
        segments_buf
            .write_from_host(&segments_init)
            .map_err(|e| format!("init segments_buf: {e}"))?;

        // 1. Entry graph (TokenEmbedding lookup -> residual [rows, hidden] F32).
        //    Use `EntryTokens::Uploaded` so both resident and streamed-table
        //    embeddings read directly from their pre-populated table + directory
        //    without requiring a host landing reactor.
        let needs_token_copy = self.load_plan.notifies_selection()
            || self.load_plan.keeps_token_rows()
            || self.load_plan.fronts_target();
        let prepared_entry = PreparedTargetEntryGraph::prepare(
            &self.device,
            &attested.embedding,
            attested.entry_norm.as_ref(),
            if needs_token_copy {
                attested.token_copy.as_ref()
            } else {
                None
            },
            None,
            &self.load_plan,
            decoder,
            rows,
            EntryTokens::Uploaded,
            submission,
            None,
        )?;
        let emb_tensor = self.resident.embedding.tensor().clone();
        let dir_tensor =
            Tensor::zeros(&self.charges, Element::i32(), &[0, 1]).map_err(|e| e.to_string())?;
        let mut entry_fixed: Vec<(&NativePort, Tensor)> = vec![
            (&prepared_entry.table, emb_tensor),
            (&prepared_entry.directory, dir_tensor),
        ];
        let mut kept_tokens_rows_buf: Option<Tensor> = None;
        let mut kept_tokens_port: Option<NativePort> = None;
        if let Some(kt) = &prepared_entry.kept_tokens {
            let kt_rows = Tensor::zeros(&self.charges, Element::i32(), &[rows, 2])
                .map_err(|e| format!("entry kept_tokens rows: {e}"))?;
            entry_fixed.push((&kt.rows, kt_rows.clone()));
            kept_tokens_rows_buf = Some(kt_rows);
            kept_tokens_port = Some(kt.uploaded.clone());
        }
        if let Some(kg) = &prepared_entry.kept_guesses {
            let kg_rows = Tensor::zeros(&self.charges, Element::i32(), &[rows, 2])
                .map_err(|e| format!("entry kept_guesses rows: {e}"))?;
            entry_fixed.push((&kg.rows, kg_rows));
        }
        if let Some(norm_port) = &prepared_entry.entry_norm {
            let norm_t = self
                .resident
                .sublayers
                .get(WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::EntryNorm,
                })?
                .tensor()
                .clone();
            entry_fixed.push((norm_port, norm_t));
        }
        let mut entry_consts = prepared_entry.constants.clone();
        for c in &mut entry_consts {
            family_constants.share(c);
            let t = const_cache.tensor(c)?;
            entry_fixed.push((c.port(), t.clone()));
            all_constants.push(t);
        }
        let entry_fixed_refs: Vec<(&NativePort, &Tensor)> =
            entry_fixed.iter().map(|(p, t)| (*p, t)).collect();
        let entry_bound = prepared_entry
            .plan
            .bind_static(&self.charges, &entry_fixed_refs)
            .map_err(|e| format!("bind entry graph: {e}"))?;
        let entry_slot = prepared_entry
            .plan
            .new_slot(&self.charges)
            .map_err(|e| format!("entry slot: {e}"))?;
        let entry_outputs = make_reusable_outputs(&prepared_entry.plan, &self.charges)?;
        let entry = ShardedEntryGraph {
            plan: prepared_entry.plan,
            bound: entry_bound,
            slot: entry_slot,
            outputs: Some(entry_outputs),
            tokens_port: prepared_entry.tokens,
            kept_tokens_port,
            hidden_out: prepared_entry.hidden,
        };

        // 2. Optional HyperConnections widening (`[M, H] -> [M, S * H]`) and
        //    shared `[M, H]` AllReduce target buffer.
        let streams_geom = self.streams;
        let hc_reduced_buf = if streams_geom.is_some() {
            Some(
                Tensor::zeros(&self.charges, Element::f32(), &[rows, hidden])
                    .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let hc_f32_copy = if streams_geom.is_some() {
            Some(
                crate::programs::native_target_graph::block_attn_res::prepare_kernel(
                    &self.device,
                    feature_copy::native_entry_with(feature_copy::Elements { A: Element::f32() }),
                    &[],
                )?,
            )
        } else {
            None
        };
        let hc_widen = if let Some(geom) = streams_geom {
            let first_streams = attested
                .blocks
                .first()
                .and_then(|b| b.streams.as_ref())
                .ok_or("HyperConnections decoder missing streams kernels on block 0")?;
            Some(self.build_hc_widen_graph(
                geom,
                first_streams,
                rows,
                submission,
                &family_constants,
                &mut const_cache,
                &mut all_constants,
            )?)
        } else {
            None
        };

        // 2b. Per-layer Mixer-partial (Attention) or Replicated (GatedDelta) /
        //     BlockAttention and FFN-partial + optional NGramInput graphs.
        let mut layers = Vec::with_capacity(decoder.blocks.len());
        let rows_dim = Dim::from(rows);
        let hidden_dim = Dim::from(hidden);
        let mut recurrent_component = 0usize;
        let mut has_attention = false;
        let mut has_recurrent = !self
            .state_plan
            .target_state()
            .recurrent_components
            .is_empty();
        let mut has_streamed_bank = false;
        let mut has_ngram = false;

        for (block_idx, block) in decoder.blocks.iter().enumerate() {
            let block_u32 = u32::try_from(block_idx).map_err(|_| "block index exceeds u32")?;
            let paired =
                operators::paired_block(block).map_err(|e| format!("block {block_idx}: {e}"))?;
            let block_handle = &attested.blocks[block_idx];

            // --- 2a. Mixer graph (sharded Attention summing onto zeros, replicated GatedDelta, or BlockAttention) ---
            let mixer_scope = WeightScope::TargetSublayer(SublayerIndex {
                block: block_u32,
                sublayer: 0,
            });
            if !matches!(
                paired.mixer_output,
                OutputForm::Residual | OutputForm::Scatter | OutputForm::BlockCommit
            ) {
                return Err(format!(
                    "block {block_idx}: PostNorm mixer sublayer not yet supported in ShardedMeshExecutor"
                ));
            }
            let mixer = match (&paired.mixer, &block_handle.mixer) {
                (operators::Mixer::Attention(_), AttestedMixer::BlockAttention) => {
                    has_attention = true;
                    ShardedMixerGraph::BlockAttention
                }
                (operators::Mixer::Attention(attn_op), AttestedMixer::Attention(attn_kernels)) => {
                    let attn_entries: AttentionGraphEntries<'_, NativeGraph> = attn_kernels.into();
                    let attn_shape = attention::shape(hidden, *attn_op, None)
                        .map_err(|e| format!("block {block_idx} attention shape: {e}"))?;
                    let layer_hist = self
                        .state_plan
                        .target_state()
                        .layer_history(LayerRef::Target(block_u32))
                        .ok_or_else(|| format!("block {block_idx} has no KV history domain"))?;
                    let history = layer_hist.store;
                    let dom_ctrl = domain_controls.get(layer_hist.domain.0).ok_or_else(|| {
                        format!(
                            "block {block_idx} history domain {} out of bounds",
                            layer_hist.domain.0
                        )
                    })?;
                    let (attn_topo, attn_nums) = attention_split(&AttentionSite {
                        rows,
                        segments,
                        history_rows: self.kv_logical_rows,
                        slab_rows: history.slab_rows,
                        history_tiles: 0,
                        shape: attn_shape,
                        operator: *attn_op,
                        epsilon: paired.epsilon() as f32,
                        head_epsilon: attention::head_norm_epsilon(attn_op, paired.epsilon())
                            .map_err(|e| e.to_string())? as f32,
                        post_norm: None,
                        activation: activation(decoder),
                        inject_only: false,
                        causal_cache: true,
                        selection: None,
                        picked: None,
                        controls: ControlSource::Bound,
                    })
                    .map_err(|e: GraphError| format!("block {block_idx} attention split: {e}"))?;

                    let mut m_graph = self.device.native_graph();
                    let mut m_weights = Vec::new();
                    let mut m_consts = Vec::new();
                    let (m_hidden_port, m_pre_in, m_attn_input, m_join_out, m_pre_out, m_hc_join) =
                        if let Some(geom) = streams_geom {
                            let s_kernels = block_handle.streams.as_ref().ok_or_else(|| {
                                format!("block {block_idx}: missing streams kernels")
                            })?;
                            let s_entries: StreamsEntries<'_, NativeGraph> = s_kernels.into();
                            let streams_w = Dim::from(geom.width());
                            let streams_port = GraphDraft::port(
                                &mut m_graph,
                                Element::f32(),
                                &[&rows_dim, &streams_w],
                            )
                            .map_err(|e| e.to_string())?;
                            let pre_port = match geom.carried_pre() {
                                Some(s) => Some(
                                    GraphDraft::port(
                                        &mut m_graph,
                                        Element::f32(),
                                        &[&rows_dim, &Dim::from(s)],
                                    )
                                    .map_err(|e| e.to_string())?,
                                ),
                                None => None,
                            };
                            let carry = ResidualCarry {
                                rows: streams_port.tensor().clone(),
                                pre: pre_port.as_ref().map(|p| p.tensor().clone()),
                            };
                            let mixing = geom
                                .sinkhorn()
                                .ok_or("ShardedMeshExecutor HyperConnections requires Sinkhorn mixing")?
                                .topology();
                            let site_entry = s_entries
                                .sinkhorn()
                                .ok_or("missing Sinkhorn site kernel")?
                                .site;
                            let site = sinkhorn_site(
                                &mut m_graph,
                                site_entry,
                                planned,
                                mixer_scope,
                                geom.numbers(),
                                constant_reals(mixing),
                                &carry,
                                rows,
                                &mut m_weights,
                                &mut m_consts,
                            )
                            .map_err(|e| format!("block {block_idx} attn sinkhorn_site: {e}"))?;
                            let hc_join = self.build_hc_join_graph(
                                geom,
                                s_kernels,
                                hc_f32_copy.as_ref().expect("hc_f32_copy"),
                                hc_reduced_buf.as_ref().expect("hc_reduced_buf"),
                                rows,
                                submission,
                                &family_constants,
                                &mut const_cache,
                                &mut all_constants,
                            )?;
                            (
                                streams_port,
                                pre_port,
                                site.input,
                                Some(site.join),
                                site.pre,
                                Some(hc_join),
                            )
                        } else {
                            let port = GraphDraft::port(
                                &mut m_graph,
                                Element::f32(),
                                &[&rows_dim, &hidden_dim],
                            )
                            .map_err(|e| e.to_string())?;
                            let tensor = port.tensor().clone();
                            (port, None, tensor, None, None, None)
                        };
                    let (m_zeros, m_join, m_hc_extract) = if let (Some(geom), Some(s_kernels)) =
                        (streams_geom, block_handle.streams.as_ref())
                    {
                        let zeros = GraphConstant::row_zeros(
                            &mut m_graph,
                            Element::f32(),
                            rows_dim,
                            &Dim::from(geom.width()),
                            None,
                        )
                        .map_err(|e| e.to_string())?;
                        let one_hot_join = GraphConstant::row_one_hot(
                            &mut m_graph,
                            rows_dim,
                            geom.join_width(),
                            None,
                        )
                        .map_err(|e| e.to_string())?;
                        let join = Join::streams(
                            &geom.numbers(),
                            one_hot_join.port().tensor().clone(),
                            None,
                        );
                        m_consts.push(one_hot_join);
                        let s_entries: StreamsEntries<'_, NativeGraph> = s_kernels.into();
                        let collapse_entry = s_entries
                            .sinkhorn()
                            .ok_or("missing Sinkhorn collapse kernel for sharded attention partial")?
                            .collapse;
                        (zeros, join, Some((geom, collapse_entry)))
                    } else {
                        let zeros = GraphConstant::row_zeros(
                            &mut m_graph,
                            Element::f32(),
                            rows_dim,
                            &hidden_dim,
                            None,
                        )
                        .map_err(|e| e.to_string())?;
                        (zeros, Join::single(None), None)
                    };
                    let m_topo = constant_reals(attn_topo).tables(Table::from);
                    let m_nums = constant(attn_nums);
                    let m_attn_weights = AttentionWeights::planned(
                        &mut m_graph,
                        planned,
                        mixer_scope,
                        (&m_topo, &m_nums),
                        (InputForm::SINGLE, true),
                        None,
                        (&mut m_weights, &mut m_consts),
                    )
                    .map_err(|e| format!("block {block_idx} attention weights: {e}"))?;
                    let (m_raw_partial, m_state_ports, m_controls) = attention::graph::attention(
                        &mut m_graph,
                        attn_entries,
                        &m_topo,
                        &m_nums,
                        &m_attn_weights,
                        &mut m_consts,
                        SublayerInput {
                            rows: &m_attn_input,
                            form: InputForm::SINGLE,
                        },
                        m_zeros.port().tensor(),
                        &m_join,
                    )
                    .map_err(|e| format!("block {block_idx} attention graph: {e}"))?;
                    m_consts.push(m_zeros);
                    let m_partial = if let Some((geom, collapse_entry)) = m_hc_extract {
                        let one_hot_pre = GraphConstant::row_one_hot(
                            &mut m_graph,
                            rows_dim,
                            geom.streams,
                            None,
                        )
                        .map_err(|e| e.to_string())?;
                        let pre_t = one_hot_pre.port().tensor().clone();
                        m_consts.push(one_hot_pre);
                        stream_collapse(
                            &mut m_graph,
                            collapse_entry,
                            geom.numbers(),
                            &ResidualCarry {
                                rows: m_raw_partial,
                                pre: Some(pre_t),
                            },
                            SinkhornExit::LastPre,
                            rows,
                            &mut m_consts,
                        )
                        .map_err(|e| format!("block {block_idx} attn partial collapse: {e}"))?
                    } else {
                        m_raw_partial
                    };
                    m_graph.export(&m_partial).map_err(|e| e.to_string())?;
                    if let Some(j) = &m_join_out {
                        m_graph.export(j).map_err(|e| e.to_string())?;
                    }
                    if let Some(p) = &m_pre_out {
                        m_graph.export(p).map_err(|e| e.to_string())?;
                    }
                    let m_plan = seal_plan_with_mode(m_graph, submission)
                        .map_err(|e| format!("seal block {block_idx} mixer: {e}"))?;

                    let mut m_fixed: Vec<(&NativePort, Tensor)> = Vec::new();
                    for (wp, np) in &m_weights {
                        m_fixed.push((np, bind_weight_port(&self.resident, wp)?));
                    }
                    for c in &mut m_consts {
                        family_constants.share(c);
                        let t = const_cache.tensor(c)?;
                        m_fixed.push((c.port(), t.clone()));
                        all_constants.push(t);
                    }
                    m_fixed.push((&m_controls.coordinates, coords_buf.clone()));
                    m_fixed.push((&m_controls.destinations, dom_ctrl.dests_buf.clone()));
                    if let Some(read) = &m_controls.read {
                        m_fixed.push((&read.visible, dom_ctrl.visible_buf.clone()));
                        m_fixed.push((&read.fresh, dom_ctrl.fresh_buf.clone()));
                    }
                    let m_fixed_refs: Vec<(&NativePort, &Tensor)> =
                        m_fixed.iter().map(|(p, t)| (*p, t)).collect();
                    let m_bound = m_plan
                        .bind_static(&self.charges, &m_fixed_refs)
                        .map_err(|e| format!("bind block {block_idx} mixer: {e}"))?;
                    let m_slot = m_plan
                        .new_slot(&self.charges)
                        .map_err(|e| format!("mixer slot: {e}"))?;
                    let m_outputs = make_reusable_outputs(&m_plan, &self.charges)?;
                    has_attention = true;
                    ShardedMixerGraph::Attention {
                        block_index: block_idx,
                        plan: m_plan,
                        bound: m_bound,
                        slot: m_slot,
                        outputs: Some(m_outputs),
                        hidden_in: m_hidden_port,
                        pre_in: m_pre_in,
                        planes: m_state_ports.planes,
                        partial_out: m_partial,
                        join_out: m_join_out,
                        pre_out: m_pre_out,
                        hc_join: m_hc_join,
                    }
                }
                (operators::Mixer::GatedDelta(delta_op), AttestedMixer::Recurrent(rec_kernels)) => {
                    let rec_entries: RecurrentGraphEntries<'_, NativeGraph> = rec_kernels.into();
                    let (rec_topo, rec_nums) = gated_delta::graph::split(
                        *delta_op,
                        hidden,
                        rows,
                        1,
                        paired.epsilon() as f32,
                        &self.state_plan,
                        recurrent_component,
                        ControlSource::Bound,
                    )
                    .map_err(|e: GraphError| format!("block {block_idx} recurrent split: {e}"))?;
                    let mut m_graph = self.device.native_graph();
                    let m_hidden_port =
                        GraphDraft::port(&mut m_graph, Element::f32(), &[&rows_dim, &hidden_dim])
                            .map_err(|e| e.to_string())?;
                    let m_hidden = m_hidden_port.tensor().clone();
                    let mut m_weights = Vec::new();
                    let mut m_consts = Vec::new();
                    let m_topo = constant_reals(rec_topo);
                    let m_nums = constant(rec_nums);
                    let (m_out, m_state_ports, m_controls) = gated_delta::graph::recurrent(
                        &mut m_graph,
                        rec_entries,
                        &m_topo,
                        &m_nums,
                        planned,
                        mixer_scope,
                        &mut m_weights,
                        &mut m_consts,
                        SublayerInput {
                            rows: &m_hidden,
                            form: InputForm::SINGLE,
                        },
                        &m_hidden,
                        &Join::single(None),
                    )
                    .map_err(|e| format!("block {block_idx} recurrent graph: {e}"))?;
                    m_graph.export(&m_out).map_err(|e| e.to_string())?;
                    let m_plan = seal_plan_with_mode(m_graph, submission)
                        .map_err(|e| format!("seal block {block_idx} recurrent mixer: {e}"))?;

                    let mut m_fixed: Vec<(&NativePort, Tensor)> = Vec::new();
                    for (wp, np) in &m_weights {
                        m_fixed.push((np, bind_weight_port(&self.resident, wp)?));
                    }
                    for c in &mut m_consts {
                        family_constants.share(c);
                        let t = const_cache.tensor(c)?;
                        m_fixed.push((c.port(), t.clone()));
                        all_constants.push(t);
                    }
                    m_fixed.push((&m_controls.segments, segments_buf.clone()));
                    m_fixed.push((&m_controls.stop, stop_buf.clone()));
                    m_fixed.push((&m_controls.previous_bank, prev_bank_buf.clone()));
                    m_fixed.push((&m_controls.previous_tape, prev_tape_buf.clone()));
                    m_fixed.push((&m_controls.following_bank, next_bank_buf.clone()));
                    let m_fixed_refs: Vec<(&NativePort, &Tensor)> =
                        m_fixed.iter().map(|(p, t)| (*p, t)).collect();
                    let m_bound = m_plan
                        .bind_static(&self.charges, &m_fixed_refs)
                        .map_err(|e| format!("bind block {block_idx} recurrent mixer: {e}"))?;
                    let m_slot = m_plan
                        .new_slot(&self.charges)
                        .map_err(|e| format!("recurrent mixer slot: {e}"))?;
                    let m_outputs = make_reusable_outputs(&m_plan, &self.charges)?;
                    let comp_off = recurrent_component;
                    recurrent_component += 3;
                    has_recurrent = true;
                    ShardedMixerGraph::Recurrent {
                        component_offset: comp_off,
                        plan: m_plan,
                        bound: m_bound,
                        slot: m_slot,
                        outputs: Some(m_outputs),
                        hidden_in: m_hidden_port,
                        state_ports: m_state_ports,
                        hidden_out: m_out,
                    }
                }
                _ => {
                    return Err(format!(
                        "block {block_idx}: ShardedMeshExecutor supports Attention and GatedDelta mixers"
                    ));
                }
            };

            // --- 2b. FFN graph (DenseFfn, fused Routed, or GeneralRouted; resident or streamed MeshExpertBank) ---
            let ffn = match (&paired.feed_forward, &block_handle.feed_forward) {
                (None, None) => None,
                (Some(ffn_sub), Some(ffn_kernels)) => {
                    if !matches!(
                        ffn_sub.output,
                        OutputForm::Residual | OutputForm::Scatter | OutputForm::BlockCommit
                    ) {
                        return Err(format!(
                            "block {block_idx}: PostNorm FFN sublayer not yet supported in ShardedMeshExecutor"
                        ));
                    }
                    let ffn_scope = WeightScope::TargetSublayer(SublayerIndex {
                        block: block_u32,
                        sublayer: 1,
                    });
                    let mut f_graph = self.device.native_graph();
                    let mut f_weights = Vec::new();
                    let mut f_consts = Vec::new();
                    let mut f_banks: Vec<(BankPort, NativePort)> = Vec::new();
                    let mut f_parks: Vec<(
                        GraphTimeline,
                        NativeTimelinePort<seismic::timeline::Parks>,
                    )> = Vec::new();
                    let mut f_unified: Option<UnifiedDecodePorts> = None;
                    let eps = ffn_sub.input.map(|s| s.epsilon() as f32).unwrap_or(1e-5);

                    let (f_hidden_port, f_pre_in, f_input_tensor, mut f_join_out, f_pre_out) =
                        if let Some(geom) = streams_geom {
                            let s_kernels = block_handle.streams.as_ref().ok_or_else(|| {
                                format!("block {block_idx}: missing streams kernels for FFN")
                            })?;
                            let s_entries: StreamsEntries<'_, NativeGraph> = s_kernels.into();
                            let streams_w = Dim::from(geom.width());
                            let streams_port = GraphDraft::port(
                                &mut f_graph,
                                Element::f32(),
                                &[&rows_dim, &streams_w],
                            )
                            .map_err(|e| e.to_string())?;
                            let pre_port = match geom.carried_pre() {
                                Some(s) => Some(
                                    GraphDraft::port(
                                        &mut f_graph,
                                        Element::f32(),
                                        &[&rows_dim, &Dim::from(s)],
                                    )
                                    .map_err(|e| e.to_string())?,
                                ),
                                None => None,
                            };
                            let carry = ResidualCarry {
                                rows: streams_port.tensor().clone(),
                                pre: pre_port.as_ref().map(|p| p.tensor().clone()),
                            };
                            let mixing = geom
                                .sinkhorn()
                                .ok_or("ShardedMeshExecutor HyperConnections FFN requires Sinkhorn mixing")?
                                .topology();
                            let site_entry = s_entries
                                .sinkhorn()
                                .ok_or("missing Sinkhorn site kernel for FFN")?
                                .site;
                            let site = sinkhorn_site(
                                &mut f_graph,
                                site_entry,
                                planned,
                                ffn_scope,
                                geom.numbers(),
                                constant_reals(mixing),
                                &carry,
                                rows,
                                &mut f_weights,
                                &mut f_consts,
                            )
                            .map_err(|e| format!("block {block_idx} ffn sinkhorn_site: {e}"))?;
                            (
                                streams_port,
                                pre_port,
                                site.input,
                                Some(site.join),
                                site.pre,
                            )
                        } else {
                            let port = GraphDraft::port(
                                &mut f_graph,
                                Element::f32(),
                                &[&rows_dim, &hidden_dim],
                            )
                            .map_err(|e| e.to_string())?;
                            let tensor = port.tensor().clone();
                            (port, None, tensor, None, None)
                        };

                    let served_layer = routed_bank_served(&self.load_plan, ffn_scope)
                        .map(|(_, layer_idx)| layer_idx);
                    let is_streamed = served_layer.is_some()
                        && self.bank.is_some()
                        && block_handle.bank.is_some();
                    let use_unified = is_streamed
                        && crate::experts::decode_dma_enabled(self.device.backend())
                        && rows <= magnitude_kernels::constants::VERIFY_ROWS
                        && self
                            .bank
                            .as_ref()
                            .is_some_and(|b| !b.plan().whole());
                    let force_branch_zeros =
                        self.bar.is_some() || streams_geom.is_some() || is_streamed;

                    if is_streamed
                        && !operators::routed::fused_graph::decodes(rows)
                        && matches!(
                            (&ffn_sub.op, ffn_kernels),
                            (
                                operators::FeedForward::Routed(_),
                                AttestedFeedForward::Routed(_),
                            ) | (
                                operators::FeedForward::GeneralRouted(_),
                                AttestedFeedForward::GeneralRouted(_),
                            )
                        )
                    {
                        let layer_idx = served_layer.expect("streamed layer index");
                        has_streamed_bank = true;
                        let bk = block_handle.bank.as_ref().expect("bank kernels");
                        let bank_entries = BankGraphEntries::for_backend(bk, self.device.backend());
                        let routed_op = match &ffn_sub.op {
                            operators::FeedForward::Routed(r)
                            | operators::FeedForward::GeneralRouted(r) => *r,
                            _ => unreachable!(),
                        };
                        let (split_form, split_layer_u64) =
                            routed_split_shape(routed_op, decoder);
                        let split_layer_dim = constant(split_layer_u64);
                        let split_extents =
                            SplitValues::of(routed_op, decoder, rows, rows).map_err(|e| {
                                format!("block {block_idx} grouped split extents: {e}")
                            })?;

                        let mut bind_stage = |plan: NativeGraphPlan,
                                              weights: &[(WeightPort, NativePort)],
                                              banks: Vec<(BankPort, NativePort)>,
                                              parks: Vec<(
                            GraphTimeline,
                            NativeTimelinePort<seismic::timeline::Parks>,
                        )>,
                                              mut consts: Vec<GraphConstant>,
                                              step_inputs: Option<StepInputs>,
                                              with_reusable_outputs: bool,
                                              label: &str|
                         -> Result<ShardedGroupedStage, String> {
                            let mut fixed_owned: Vec<(NativePort, Tensor)> = Vec::new();
                            for (wp, np) in weights {
                                fixed_owned
                                    .push((np.clone(), bind_weight_port(&self.resident, wp)?));
                            }
                            let mut dyn_banks = Vec::new();
                            for (bp, np) in banks {
                                if bp.part.placed() || bp.part.windowed() {
                                    dyn_banks.push((bp, np));
                                } else {
                                    fixed_owned.push((np, self.resident.bank_part(bp)?.clone()));
                                }
                            }
                            for c in &mut consts {
                                family_constants.share(c);
                                let t = const_cache.tensor(c)?;
                                fixed_owned.push((c.port().clone(), t.clone()));
                                all_constants.push(t);
                            }
                            let fixed_refs: Vec<(&NativePort, &Tensor)> =
                                fixed_owned.iter().map(|(p, t)| (p, t)).collect();
                            let bound = plan
                                .bind_static(&self.charges, &fixed_refs)
                                .map_err(|e| format!("bind block {block_idx} {label}: {e}"))?;
                            let slot = plan
                                .new_slot(&self.charges)
                                .map_err(|e| format!("block {block_idx} {label} slot: {e}"))?;
                            let outputs = if with_reusable_outputs {
                                Some(make_reusable_outputs(&plan, &self.charges)?)
                            } else {
                                None
                            };
                            Ok(ShardedGroupedStage {
                                plan,
                                bound,
                                slot,
                                outputs,
                                bank_ports: ShardedBankPorts {
                                    layer_index: layer_idx,
                                    banks: dyn_banks,
                                    parks,
                                    step_inputs,
                                    unified_decode: None,
                                },
                            })
                        };

                        let (
                            front_stage,
                            front_crossing,
                            shared_input_out,
                            fill_stage,
                            pass_stage,
                            pass_ports,
                            combine_stage,
                            combine_hidden_in,
                            combine_back_ports,
                            combine_output,
                        ) = match (&ffn_sub.op, ffn_kernels) {
                            (
                                operators::FeedForward::Routed(routed_op),
                                AttestedFeedForward::Routed(routed_kernels),
                            ) => {
                                let (r_topo, r_shape) = {
                                    let mut dummy_b = Vec::new();
                                    let mut dummy_p = Vec::new();
                                    let dummy_bank = LayerBank::Streamed(BankGraph {
                                        entries: bank_entries,
                                        ports: &mut dummy_b,
                                        parks: &mut dummy_p,
                                        unified: None,
                                    });
                                    let (topo, shape_u64) =
                                        operators::routed::fused_graph::split(
                                            &self.load_plan,
                                            ffn_scope,
                                            operators::routed::fused_graph::RoutedSource::Operator {
                                                routed: routed_op,
                                                hidden,
                                            },
                                            &dummy_bank,
                                        )
                                        .map_err(|e| {
                                            format!("block {block_idx} routed split: {e}")
                                        })?;
                                    (topo, constant(shape_u64))
                                };

                                // 1. Front
                                let mut front_split = SplitPorts::of(
                                    &mut f_graph,
                                    RunStage::Front,
                                    Some((&split_form, &split_layer_dim)),
                                    &rows_dim,
                                    &rows_dim,
                                )
                                .map_err(|e| format!("block {block_idx} front split ports: {e}"))?
                                .ok_or("expected Front SplitBuild")?;
                                let front_bank = LayerBank::Streamed(BankGraph {
                                    entries: bank_entries,
                                    ports: &mut f_banks,
                                    parks: &mut f_parks,
                                    unified: None,
                                });
                                let (_, front_step_inputs) =
                                    operators::routed::fused_graph::routed(
                                        &mut f_graph,
                                        routed_kernels.into(),
                                        front_bank,
                                        &r_topo,
                                        &r_shape,
                                        planned,
                                        ffn_scope,
                                        &mut f_weights,
                                        &mut f_consts,
                                        SublayerInput {
                                            rows: &f_input_tensor,
                                            form: InputForm::SINGLE,
                                        },
                                        &f_input_tensor,
                                        &Join::single(None),
                                        &rows_dim,
                                        seismic::Argument::from(eps),
                                        Some(front_split.split()),
                                        None,
                                    )
                                    .map_err(|e| {
                                        format!("block {block_idx} grouped routed front: {e}")
                                    })?;
                                if let Some(j) = &f_join_out {
                                    f_graph.export(j).map_err(|e| e.to_string())?;
                                }
                                if let Some(p) = &f_pre_out {
                                    f_graph.export(p).map_err(|e| e.to_string())?;
                                }
                                let front_plan = seal_plan_with_mode(f_graph, submission)
                                    .map_err(|e| format!("seal block {block_idx} ffn front: {e}"))?;
                                let front_stage = bind_stage(
                                    front_plan,
                                    &f_weights,
                                    f_banks,
                                    f_parks,
                                    f_consts,
                                    front_step_inputs,
                                    true,
                                    "ffn front",
                                )?;
                                let SplitPorts::Front(front_crossing) = front_split.into_ports()
                                else {
                                    unreachable!("Front SplitBuild yields SplitPorts::Front");
                                };

                                // 2. Fill
                                let mut fill_graph = self.device.native_graph();
                                let mut fill_weights = Vec::new();
                                let mut fill_banks = Vec::new();
                                let mut fill_parks = Vec::new();
                                let mut fill_consts = Vec::new();
                                let fill_bank = LayerBank::Streamed(BankGraph {
                                    entries: bank_entries,
                                    ports: &mut fill_banks,
                                    parks: &mut fill_parks,
                                    unified: None,
                                });
                                let _ = routed_scratch_fill(
                                    &mut fill_graph,
                                    fill_bank,
                                    &r_topo.bank,
                                    r_shape.bank.as_ref(),
                                    planned,
                                    ffn_scope,
                                    &mut fill_weights,
                                    &mut fill_consts,
                                )
                                .map_err(|e| format!("block {block_idx} routed fill: {e}"))?;
                                let fill_plan = fill_graph
                                    .seal()
                                    .map_err(|e| format!("seal block {block_idx} ffn fill: {e}"))?;
                                let fill_stage = bind_stage(
                                    fill_plan,
                                    &fill_weights,
                                    fill_banks,
                                    fill_parks,
                                    fill_consts,
                                    None,
                                    false,
                                    "ffn fill",
                                )?;

                                // 3. Pass
                                let mut pass_graph = self.device.native_graph();
                                let (mut pass_ports, blocks_dim) = PassPorts::of(
                                    &mut pass_graph,
                                    &split_form,
                                    &split_layer_dim,
                                    &rows_dim,
                                    &rows_dim,
                                )
                                .map_err(|e| format!("block {block_idx} pass ports: {e}"))?;
                                let mut pass_weights = Vec::new();
                                let mut pass_banks = Vec::new();
                                let mut pass_parks = Vec::new();
                                let mut pass_consts = Vec::new();
                                let pass_bank = LayerBank::Streamed(BankGraph {
                                    entries: bank_entries,
                                    ports: &mut pass_banks,
                                    parks: &mut pass_parks,
                                    unified: None,
                                });
                                let _ = operators::routed::fused_graph::group_pass(
                                    &mut pass_graph,
                                    routed_kernels.into(),
                                    pass_bank,
                                    &r_topo,
                                    &r_shape,
                                    planned,
                                    ffn_scope,
                                    &mut pass_weights,
                                    &mut pass_consts,
                                    &mut pass_ports,
                                    &blocks_dim,
                                    &rows_dim,
                                )
                                .map_err(|e| format!("block {block_idx} routed pass: {e}"))?;
                                let pass_plan = seal_plan_with_mode(pass_graph, submission)
                                    .map_err(|e| format!("seal block {block_idx} ffn pass: {e}"))?;
                                let pass_stage = bind_stage(
                                    pass_plan,
                                    &pass_weights,
                                    pass_banks,
                                    pass_parks,
                                    pass_consts,
                                    None,
                                    false,
                                    "ffn pass",
                                )?;

                                // 4. Combine (summed onto zeros for AllReduce)
                                let mut combine_graph = self.device.native_graph();
                                let mut combine_split = SplitPorts::of(
                                    &mut combine_graph,
                                    RunStage::Combine,
                                    Some((&split_form, &split_layer_dim)),
                                    &rows_dim,
                                    &rows_dim,
                                )
                                .map_err(|e| format!("block {block_idx} combine split ports: {e}"))?
                                .ok_or("expected Combine SplitBuild")?;
                                let mut combine_weights = Vec::new();
                                let mut combine_banks = Vec::new();
                                let mut combine_parks = Vec::new();
                                let mut combine_consts = Vec::new();
                                let combine_bank = LayerBank::Streamed(BankGraph {
                                    entries: bank_entries,
                                    ports: &mut combine_banks,
                                    parks: &mut combine_parks,
                                    unified: None,
                                });
                                let c_zeros = GraphConstant::row_zeros(
                                    &mut combine_graph,
                                    Element::f32(),
                                    rows_dim,
                                    &hidden_dim,
                                    None,
                                )
                                .map_err(|e| e.to_string())?;
                                let (combine_output, _) = operators::routed::fused_graph::routed(
                                    &mut combine_graph,
                                    routed_kernels.into(),
                                    combine_bank,
                                    &r_topo,
                                    &r_shape,
                                    planned,
                                    ffn_scope,
                                    &mut combine_weights,
                                    &mut combine_consts,
                                    SublayerInput {
                                        rows: c_zeros.port().tensor(),
                                        form: InputForm::SINGLE,
                                    },
                                    c_zeros.port().tensor(),
                                    &Join::single(None),
                                    &rows_dim,
                                    seismic::Argument::from(eps),
                                    Some(combine_split.split()),
                                    None,
                                )
                                .map_err(|e| {
                                    format!("block {block_idx} grouped routed combine: {e}")
                                })?;
                                combine_consts.push(c_zeros);
                                combine_graph
                                    .export(&combine_output)
                                    .map_err(|e| e.to_string())?;
                                let combine_plan = seal_plan_with_mode(combine_graph, submission)
                                    .map_err(|e| {
                                        format!("seal block {block_idx} ffn combine: {e}")
                                    })?;
                                let combine_stage = bind_stage(
                                    combine_plan,
                                    &combine_weights,
                                    combine_banks,
                                    combine_parks,
                                    combine_consts,
                                    None,
                                    true,
                                    "ffn combine",
                                )?;
                                let SplitPorts::Back(combine_back_ports) =
                                    combine_split.into_ports()
                                else {
                                    unreachable!("Combine SplitBuild yields SplitPorts::Back");
                                };

                                (
                                    front_stage,
                                    front_crossing,
                                    None,
                                    fill_stage,
                                    pass_stage,
                                    pass_ports,
                                    combine_stage,
                                    None,
                                    combine_back_ports,
                                    combine_output,
                                )
                            }
                            (
                                operators::FeedForward::GeneralRouted(routed_op),
                                AttestedFeedForward::GeneralRouted(gen_kernels),
                            ) => {
                                let gen_shape = crate::GeneralRoutedShape::of(hidden, routed_op)
                                    .map_err(|e| {
                                        format!("block {block_idx} general routed shape: {e}")
                                    })?;
                                let (g_topo, g_nums) = {
                                    let mut dummy_b = Vec::new();
                                    let mut dummy_p = Vec::new();
                                    let dummy_bank = LayerBank::Streamed(BankGraph {
                                        entries: bank_entries,
                                        ports: &mut dummy_b,
                                        parks: &mut dummy_p,
                                        unified: None,
                                    });
                                    let (topo_f64, nums_u64) = operators::routed::graph::split(
                                        &self.load_plan,
                                        ffn_scope,
                                        &gen_shape,
                                        &dummy_bank,
                                    )
                                    .map_err(|e| {
                                        format!("block {block_idx} general routed split: {e}")
                                    })?;
                                    (constant_reals(topo_f64), constant(nums_u64))
                                };

                                // 1. Front
                                let mut front_split = SplitPorts::of(
                                    &mut f_graph,
                                    RunStage::Front,
                                    Some((&split_form, &split_layer_dim)),
                                    &rows_dim,
                                    &rows_dim,
                                )
                                .map_err(|e| format!("block {block_idx} front split ports: {e}"))?
                                .ok_or("expected Front SplitBuild")?;
                                let front_bank = LayerBank::Streamed(BankGraph {
                                    entries: bank_entries,
                                    ports: &mut f_banks,
                                    parks: &mut f_parks,
                                    unified: None,
                                });
                                let (_, front_step_inputs) =
                                    operators::routed::graph::general_routed(
                                        &mut f_graph,
                                        gen_kernels.into(),
                                        front_bank,
                                        &g_topo,
                                        &g_nums,
                                        planned,
                                        ffn_scope,
                                        &mut f_weights,
                                        &mut f_consts,
                                        Some(&f_input_tensor),
                                        operators::routed::graph::RoutedSum::Branch,
                                        &rows_dim,
                                        seismic::Argument::from(eps),
                                        Some(front_split.split()),
                                    )
                                    .map_err(|e| {
                                        format!(
                                            "block {block_idx} grouped general routed front: {e}"
                                        )
                                    })?;
                                let shared_input_out = if should_export_grouped_shared_input(
                                    streams_geom.is_some(),
                                    routed_op.shared.is_some(),
                                ) {
                                    f_graph
                                        .export(&f_input_tensor)
                                        .map_err(|e| e.to_string())?;
                                    Some(f_input_tensor)
                                } else {
                                    None
                                };
                                if let Some(j) = &f_join_out {
                                    f_graph.export(j).map_err(|e| e.to_string())?;
                                }
                                if let Some(p) = &f_pre_out {
                                    f_graph.export(p).map_err(|e| e.to_string())?;
                                }
                                let front_plan = seal_plan_with_mode(f_graph, submission)
                                    .map_err(|e| format!("seal block {block_idx} ffn front: {e}"))?;
                                let front_stage = bind_stage(
                                    front_plan,
                                    &f_weights,
                                    f_banks,
                                    f_parks,
                                    f_consts,
                                    front_step_inputs,
                                    true,
                                    "ffn front",
                                )?;
                                let SplitPorts::Front(front_crossing) = front_split.into_ports()
                                else {
                                    unreachable!("Front SplitBuild yields SplitPorts::Front");
                                };

                                // 2. Fill
                                let mut fill_graph = self.device.native_graph();
                                let mut fill_weights = Vec::new();
                                let mut fill_banks = Vec::new();
                                let mut fill_parks = Vec::new();
                                let mut fill_consts = Vec::new();
                                let fill_bank = LayerBank::Streamed(BankGraph {
                                    entries: bank_entries,
                                    ports: &mut fill_banks,
                                    parks: &mut fill_parks,
                                    unified: None,
                                });
                                let _ = routed_scratch_fill(
                                    &mut fill_graph,
                                    fill_bank,
                                    &g_topo.bank,
                                    g_nums.bank.as_ref(),
                                    planned,
                                    ffn_scope,
                                    &mut fill_weights,
                                    &mut fill_consts,
                                )
                                .map_err(|e| {
                                    format!("block {block_idx} general routed fill: {e}")
                                })?;
                                let fill_plan = fill_graph
                                    .seal()
                                    .map_err(|e| format!("seal block {block_idx} ffn fill: {e}"))?;
                                let fill_stage = bind_stage(
                                    fill_plan,
                                    &fill_weights,
                                    fill_banks,
                                    fill_parks,
                                    fill_consts,
                                    None,
                                    false,
                                    "ffn fill",
                                )?;

                                // 3. Pass
                                let mut pass_graph = self.device.native_graph();
                                let (mut pass_ports, blocks_dim) = PassPorts::of(
                                    &mut pass_graph,
                                    &split_form,
                                    &split_layer_dim,
                                    &rows_dim,
                                    &rows_dim,
                                )
                                .map_err(|e| format!("block {block_idx} pass ports: {e}"))?;
                                let mut pass_weights = Vec::new();
                                let mut pass_banks = Vec::new();
                                let mut pass_parks = Vec::new();
                                let mut pass_consts = Vec::new();
                                let pass_bank = LayerBank::Streamed(BankGraph {
                                    entries: bank_entries,
                                    ports: &mut pass_banks,
                                    parks: &mut pass_parks,
                                    unified: None,
                                });
                                let _ = operators::routed::graph::general_pass(
                                    &mut pass_graph,
                                    gen_kernels.into(),
                                    pass_bank,
                                    &g_topo,
                                    &g_nums,
                                    planned,
                                    ffn_scope,
                                    &mut pass_weights,
                                    &mut pass_consts,
                                    &mut pass_ports,
                                    &blocks_dim,
                                    &rows_dim,
                                )
                                .map_err(|e| {
                                    format!("block {block_idx} general routed pass: {e}")
                                })?;
                                let pass_plan = seal_plan_with_mode(pass_graph, submission)
                                    .map_err(|e| format!("seal block {block_idx} ffn pass: {e}"))?;
                                let pass_stage = bind_stage(
                                    pass_plan,
                                    &pass_weights,
                                    pass_banks,
                                    pass_parks,
                                    pass_consts,
                                    None,
                                    false,
                                    "ffn pass",
                                )?;

                                // 4. Combine (RoutedSum::Branch -> partial summed onto zeros)
                                let mut combine_graph = self.device.native_graph();
                                let combine_hidden_in = if routed_op.shared.is_some() {
                                    Some(
                                        GraphDraft::port(
                                            &mut combine_graph,
                                            Element::f32(),
                                            &[&rows_dim, &hidden_dim],
                                        )
                                        .map_err(|e| e.to_string())?,
                                    )
                                } else {
                                    None
                                };
                                let mut combine_split = SplitPorts::of(
                                    &mut combine_graph,
                                    RunStage::Combine,
                                    Some((&split_form, &split_layer_dim)),
                                    &rows_dim,
                                    &rows_dim,
                                )
                                .map_err(|e| format!("block {block_idx} combine split ports: {e}"))?
                                .ok_or("expected Combine SplitBuild")?;
                                let combine_residual_t = match &combine_hidden_in {
                                    Some(port) => port.tensor().clone(),
                                    None => match &combine_split {
                                        operators::routed::split::SplitBuild::Back(bp, _) => {
                                            bp.crossing.weights.tensor().clone()
                                        }
                                        _ => unreachable!(),
                                    },
                                };
                                let mut combine_weights = Vec::new();
                                let mut combine_banks = Vec::new();
                                let mut combine_parks = Vec::new();
                                let mut combine_consts = Vec::new();
                                let combine_bank = LayerBank::Streamed(BankGraph {
                                    entries: bank_entries,
                                    ports: &mut combine_banks,
                                    parks: &mut combine_parks,
                                    unified: None,
                                });
                                let (combine_output, _) =
                                    operators::routed::graph::general_routed(
                                        &mut combine_graph,
                                        gen_kernels.into(),
                                        combine_bank,
                                        &g_topo,
                                        &g_nums,
                                        planned,
                                        ffn_scope,
                                        &mut combine_weights,
                                        &mut combine_consts,
                                        Some(&combine_residual_t),
                                        operators::routed::graph::RoutedSum::Branch,
                                        &rows_dim,
                                        seismic::Argument::from(eps),
                                        Some(combine_split.split()),
                                    )
                                    .map_err(|e| {
                                        format!(
                                            "block {block_idx} grouped general routed combine: {e}"
                                        )
                                    })?;
                                combine_graph
                                    .export(&combine_output)
                                    .map_err(|e| e.to_string())?;
                                let combine_plan = seal_plan_with_mode(combine_graph, submission)
                                    .map_err(|e| {
                                        format!("seal block {block_idx} ffn combine: {e}")
                                    })?;
                                let combine_stage = bind_stage(
                                    combine_plan,
                                    &combine_weights,
                                    combine_banks,
                                    combine_parks,
                                    combine_consts,
                                    None,
                                    true,
                                    "ffn combine",
                                )?;
                                let SplitPorts::Back(combine_back_ports) =
                                    combine_split.into_ports()
                                else {
                                    unreachable!("Combine SplitBuild yields SplitPorts::Back");
                                };

                                (
                                    front_stage,
                                    front_crossing,
                                    shared_input_out,
                                    fill_stage,
                                    pass_stage,
                                    pass_ports,
                                    combine_stage,
                                    combine_hidden_in,
                                    combine_back_ports,
                                    combine_output,
                                )
                            }
                            _ => unreachable!(),
                        };

                        let hc_join = if let Some(geom) = streams_geom {
                            let s_kernels =
                                block_handle.streams.as_ref().expect("streams kernels");
                            Some(self.build_hc_join_graph(
                                geom,
                                s_kernels,
                                hc_f32_copy.as_ref().expect("hc_f32_copy"),
                                hc_reduced_buf.as_ref().expect("hc_reduced_buf"),
                                rows,
                                submission,
                                &family_constants,
                                &mut const_cache,
                                &mut all_constants,
                            )?)
                        } else {
                            None
                        };

                        Some(ShardedFfnGraph::GroupedStreamed(Box::new(
                            ShardedGroupedStreamedFfn {
                                layer_index: layer_idx,
                                front: front_stage,
                                front_hidden_in: f_hidden_port,
                                front_pre_in: f_pre_in,
                                front_crossing,
                                shared_input_out,
                                join_out: f_join_out,
                                pre_out: f_pre_out,
                                fill: fill_stage,
                                pass: pass_stage,
                                pass_ports,
                                combine: combine_stage,
                                combine_hidden_in,
                                combine_back_ports,
                                combine_output,
                                split_extents,
                                split_view: None,
                                hc_join,
                                sharded: true,
                            },
                        )))
                    } else {
                    let (raw_output, f_sharded, f_step_inputs) = match (&ffn_sub.op, ffn_kernels) {
                        (
                            operators::FeedForward::Dense(dense_op),
                            AttestedFeedForward::Dense(dense_kernels),
                        ) => {
                            let (expansion, dense_nums_u64) =
                                dense_ffn::graph::split(&self.load_plan, ffn_scope, &dense_op.up)
                                    .map_err(|e| format!("block {block_idx} dense split: {e}"))?;
                            let dense_nums = constant(dense_nums_u64);
                            let f_zeros = GraphConstant::row_zeros(
                                &mut f_graph,
                                Element::f32(),
                                rows_dim,
                                &hidden_dim,
                                None,
                            )
                            .map_err(|e| e.to_string())?;
                            let f_partial = dense_ffn::graph::dense(
                                &mut f_graph,
                                dense_kernels.into(),
                                expansion,
                                &dense_nums,
                                planned,
                                ffn_scope,
                                &mut f_weights,
                                &mut f_consts,
                                &f_input_tensor,
                                f_zeros.port().tensor(),
                                &rows_dim,
                                None,
                                seismic::Argument::from(eps),
                                None,
                            )
                            .map_err(|e| format!("block {block_idx} dense graph: {e}"))?;
                            f_consts.push(f_zeros);
                            (f_partial, true, None)
                        }
                        (
                            operators::FeedForward::Routed(routed_op),
                            AttestedFeedForward::Routed(routed_kernels),
                        ) => {
                            let bank = if is_streamed {
                                let bk = block_handle.bank.as_ref().expect("bank kernels");
                                LayerBank::Streamed(BankGraph {
                                    entries: BankGraphEntries::for_backend(
                                        bk,
                                        self.device.backend(),
                                    ),
                                    ports: &mut f_banks,
                                    parks: &mut f_parks,
                                    unified: use_unified.then_some(&mut f_unified),
                                })
                            } else {
                                LayerBank::Held
                            };
                            let (r_topo, r_shape_u64) = operators::routed::fused_graph::split(
                                &self.load_plan,
                                ffn_scope,
                                operators::routed::fused_graph::RoutedSource::Operator {
                                    routed: routed_op,
                                    hidden,
                                },
                                &bank,
                            )
                            .map_err(|e| format!("block {block_idx} routed split: {e}"))?;
                            let r_shape = constant(r_shape_u64);
                            let sharded_out = self.expert_sharded || is_streamed;
                            let (f_out, step_inputs) = if sharded_out || force_branch_zeros {
                                let f_zeros = GraphConstant::row_zeros(
                                    &mut f_graph,
                                    Element::f32(),
                                    rows_dim,
                                    &hidden_dim,
                                    None,
                                )
                                .map_err(|e| e.to_string())?;
                                let res = operators::routed::fused_graph::routed(
                                    &mut f_graph,
                                    routed_kernels.into(),
                                    bank,
                                    &r_topo,
                                    &r_shape,
                                    planned,
                                    ffn_scope,
                                    &mut f_weights,
                                    &mut f_consts,
                                    SublayerInput {
                                        rows: &f_input_tensor,
                                        form: InputForm::SINGLE,
                                    },
                                    f_zeros.port().tensor(),
                                    &Join::single(None),
                                    &rows_dim,
                                    seismic::Argument::from(eps),
                                    None,
                                    None,
                                )
                                .map_err(|e| format!("block {block_idx} routed graph: {e}"))?;
                                f_consts.push(f_zeros);
                                res
                            } else {
                                operators::routed::fused_graph::routed(
                                    &mut f_graph,
                                    routed_kernels.into(),
                                    bank,
                                    &r_topo,
                                    &r_shape,
                                    planned,
                                    ffn_scope,
                                    &mut f_weights,
                                    &mut f_consts,
                                    SublayerInput {
                                        rows: &f_input_tensor,
                                        form: InputForm::SINGLE,
                                    },
                                    &f_input_tensor,
                                    &Join::single(None),
                                    &rows_dim,
                                    seismic::Argument::from(eps),
                                    None,
                                    None,
                                )
                                .map_err(|e| format!("block {block_idx} routed graph: {e}"))?
                            };
                            (f_out, sharded_out, step_inputs)
                        }
                        (
                            operators::FeedForward::GeneralRouted(routed_op),
                            AttestedFeedForward::GeneralRouted(gen_kernels),
                        ) => {
                            let bank = if is_streamed {
                                let bk = block_handle.bank.as_ref().expect("bank kernels");
                                LayerBank::Streamed(BankGraph {
                                    entries: BankGraphEntries::for_backend(
                                        bk,
                                        self.device.backend(),
                                    ),
                                    ports: &mut f_banks,
                                    parks: &mut f_parks,
                                    unified: use_unified.then_some(&mut f_unified),
                                })
                            } else {
                                LayerBank::Held
                            };
                            let gen_shape = crate::GeneralRoutedShape::of(hidden, routed_op)
                                .map_err(|e| format!("block {block_idx} general routed shape: {e}"))?;
                            let (g_topo_f64, g_nums_u64) = operators::routed::graph::split(
                                &self.load_plan,
                                ffn_scope,
                                &gen_shape,
                                &bank,
                            )
                            .map_err(|e| format!("block {block_idx} general routed split: {e}"))?;
                            let g_topo = constant_reals(g_topo_f64);
                            let g_nums = constant(g_nums_u64);
                            let sharded_out = self.expert_sharded || is_streamed;
                            let sum_mode = if sharded_out || force_branch_zeros {
                                operators::routed::graph::RoutedSum::Branch
                            } else {
                                operators::routed::graph::RoutedSum::Residual
                            };
                            let (f_out, step_inputs) = operators::routed::graph::general_routed(
                                &mut f_graph,
                                gen_kernels.into(),
                                bank,
                                &g_topo,
                                &g_nums,
                                planned,
                                ffn_scope,
                                &mut f_weights,
                                &mut f_consts,
                                Some(&f_input_tensor),
                                sum_mode,
                                &rows_dim,
                                seismic::Argument::from(eps),
                                None,
                            )
                            .map_err(|e| format!("block {block_idx} general routed graph: {e}"))?;
                            (f_out, sharded_out, step_inputs)
                        }
                        _ => {
                            return Err(format!(
                                "block {block_idx}: ShardedMeshExecutor supports DenseFfn, Routed, and GeneralRouted FFNs"
                            ));
                        }
                    };

                    if let Some(unified) = &mut f_unified {
                        unified.completed_gen = Some(f_graph.timeline(seismic::timeline::Signal));
                    }

                    // Under HyperConnections: if FFN is sharded, export `(partial, join, pre)`
                    // and build a post-AllReduce `hc_join` graph; if replicated, run
                    // `stream_join` inline in this graph with zero collectives.
                    let (f_output, f_hc_join) = if let Some(geom) = streams_geom {
                        let s_kernels = block_handle.streams.as_ref().expect("streams kernels");
                        if f_sharded {
                            let hc_join = self.build_hc_join_graph(
                                geom,
                                s_kernels,
                                hc_f32_copy.as_ref().expect("hc_f32_copy"),
                                hc_reduced_buf.as_ref().expect("hc_reduced_buf"),
                                rows,
                                submission,
                                &family_constants,
                                &mut const_cache,
                                &mut all_constants,
                            )?;
                            (raw_output, Some(hc_join))
                        } else {
                            let s_entries: StreamsEntries<'_, NativeGraph> = s_kernels.into();
                            let join_entry = s_entries
                                .sinkhorn()
                                .ok_or("missing Sinkhorn join kernel")?
                                .join;
                            let join_vals = f_join_out.take().expect("join values present");
                            let joined = stream_join(
                                &mut f_graph,
                                join_entry,
                                geom.numbers(),
                                f_hidden_port.tensor(),
                                &raw_output,
                                &join_vals,
                                rows,
                            )
                            .map_err(|e| format!("block {block_idx} inline ffn stream_join: {e}"))?;
                            (joined, None)
                        }
                    } else {
                        (raw_output, None)
                    };

                    f_graph.export(&f_output).map_err(|e| e.to_string())?;
                    if let Some(j) = &f_join_out {
                        f_graph.export(j).map_err(|e| e.to_string())?;
                    }
                    if let Some(p) = &f_pre_out {
                        f_graph.export(p).map_err(|e| e.to_string())?;
                    }
                    let f_plan = seal_plan_with_mode(f_graph, submission)
                        .map_err(|e| format!("seal block {block_idx} ffn: {e}"))?;

                    let mut f_fixed_owned: Vec<(NativePort, Tensor)> = Vec::new();
                    for (wp, np) in &f_weights {
                        f_fixed_owned.push((np.clone(), bind_weight_port(&self.resident, wp)?));
                    }
                    let mut remaining_dyn_banks = Vec::new();
                    for (bp, np) in f_banks {
                        if bp.part.placed() || bp.part.windowed() {
                            remaining_dyn_banks.push((bp, np));
                        } else {
                            f_fixed_owned.push((np, self.resident.bank_part(bp)?.clone()));
                        }
                    }
                    for c in &mut f_consts {
                        family_constants.share(c);
                        let t = const_cache.tensor(c)?;
                        f_fixed_owned.push((c.port().clone(), t.clone()));
                        all_constants.push(t);
                    }
                    let f_fixed_refs: Vec<(&NativePort, &Tensor)> =
                        f_fixed_owned.iter().map(|(p, t)| (p, t)).collect();
                    let f_bound = f_plan
                        .bind_static(&self.charges, &f_fixed_refs)
                        .map_err(|e| format!("bind block {block_idx} ffn: {e}"))?;
                    let f_slot = f_plan
                        .new_slot(&self.charges)
                        .map_err(|e| format!("ffn slot: {e}"))?;
                    let f_outputs = make_reusable_outputs(&f_plan, &self.charges)?;
                    let bank_ports = if let Some(layer_idx) = served_layer.filter(|_| is_streamed) {
                        has_streamed_bank = true;
                        Some(ShardedBankPorts {
                            layer_index: layer_idx,
                            banks: remaining_dyn_banks,
                            parks: f_parks,
                            step_inputs: f_step_inputs,
                            unified_decode: f_unified,
                        })
                    } else {
                        None
                    };
                    Some(ShardedFfnGraph::Whole(Box::new(ShardedWholeFfn {
                        plan: f_plan,
                        bound: f_bound,
                        slot: f_slot,
                        outputs: Some(f_outputs),
                        hidden_in: f_hidden_port,
                        pre_in: f_pre_in,
                        output: f_output,
                        join_out: f_join_out,
                        pre_out: f_pre_out,
                        hc_join: f_hc_join,
                        bank_ports,
                        sharded: f_sharded,
                    })))
                    }
                }
                _ => {
                    return Err(format!(
                        "block {block_idx}: FFN operator and attested kernels disagree"
                    ));
                }
            };

            // --- 2c. Optional replicated Operator::NGramInput (Engram, sublayer 2) ---
            let ngram = match (&paired.ngram, &block_handle.ngram) {
                (None, None) => None,
                (Some(ng_sub), Some(ng_kernels)) => {
                    let ng_scope = WeightScope::TargetSublayer(SublayerIndex {
                        block: block_u32,
                        sublayer: 2,
                    });
                    let ng_binding = crate::operators::ngram::binding(
                        *ng_sub,
                        decoder,
                        |kind| {
                            self.load_plan
                                .weight_by_role(WeightRole {
                                    scope: ng_scope,
                                    kind,
                                })
                                .map(|w| w.resident)
                                .ok_or(crate::PlanError::Unsupported("missing ngram weight"))
                        },
                        self.load_plan
                            .weight_by_role(WeightRole {
                                scope: ng_scope,
                                kind: WeightKind::NGramTable,
                            })
                            .map(|w| w.resident)
                            .ok_or("missing NGramTable weight")?,
                        activation(decoder),
                    )
                    .map_err(|e| format!("block {block_idx} ngram binding: {e}"))?;
                    let comp_off = recurrent_component;
                    let (ng_topo_f64, ng_nums_u64) = ngram_split(
                        ng_binding,
                        &ng_sub.op.hash,
                        rows,
                        1,
                        ng_sub.op.epsilon as f32,
                        &self.state_plan,
                        comp_off,
                        ControlSource::Bound,
                    )
                    .map_err(|e| format!("block {block_idx} ngram split: {e}"))?;
                    let mut ng_graph = self.device.native_graph();
                    let streams_w = Dim::from(
                        streams_geom
                            .map(|g| g.width())
                            .unwrap_or(hidden),
                    );
                    let ng_streams_in =
                        GraphDraft::port(&mut ng_graph, Element::f32(), &[&rows_dim, &streams_w])
                            .map_err(|e| e.to_string())?;
                    let mut ng_weights = Vec::new();
                    let mut ng_consts = Vec::new();
                    let ng_topo = constant_reals(ng_topo_f64).tables(Table::from);
                    let ng_nums = constant(ng_nums_u64);
                    let ng_entries: NGramEntries<'_, NativeGraph> = ng_kernels.into();
                    let (ng_out, ng_ports) = ngram_graph(
                        &mut ng_graph,
                        ng_entries,
                        &ng_topo,
                        &ng_nums,
                        planned,
                        ng_scope,
                        &mut ng_weights,
                        &mut ng_consts,
                        ng_streams_in.tensor(),
                        None,
                    )
                    .map_err(|e| format!("block {block_idx} ngram graph: {e}"))?;
                    ng_graph.export(&ng_out).map_err(|e| e.to_string())?;
                    let ng_plan = seal_plan_with_mode(ng_graph, submission)
                        .map_err(|e| format!("seal block {block_idx} ngram: {e}"))?;

                    let mut ng_fixed: Vec<(&NativePort, Tensor)> = Vec::new();
                    for (wp, np) in &ng_weights {
                        ng_fixed.push((np, bind_weight_port(&self.resident, wp)?));
                    }
                    for c in &mut ng_consts {
                        family_constants.share(c);
                        let t = const_cache.tensor(c)?;
                        ng_fixed.push((c.port(), t.clone()));
                        all_constants.push(t);
                    }
                    let ng_tok_buf = kept_tokens_rows_buf
                        .as_ref()
                        .ok_or("NGramInput requires entry kept_tokens_rows_buf")?;
                    ng_fixed.push((&ng_ports.step.tokens, ng_tok_buf.clone()));
                    if let Some(ctrl) = &ng_ports.controls {
                        ng_fixed.push((&ctrl.segments, segments_buf.clone()));
                        ng_fixed.push((&ctrl.stop, stop_buf.clone()));
                        ng_fixed.push((&ctrl.previous_bank, prev_bank_buf.clone()));
                        ng_fixed.push((&ctrl.previous_tape, prev_tape_buf.clone()));
                        ng_fixed.push((&ctrl.following_bank, next_bank_buf.clone()));
                    }
                    let ng_fixed_refs: Vec<(&NativePort, &Tensor)> =
                        ng_fixed.iter().map(|(p, t)| (*p, t)).collect();
                    let ng_bound = ng_plan
                        .bind_static(&self.charges, &ng_fixed_refs)
                        .map_err(|e| format!("bind block {block_idx} ngram: {e}"))?;
                    let ng_slot = ng_plan
                        .new_slot(&self.charges)
                        .map_err(|e| format!("ngram slot: {e}"))?;
                    let ng_outputs = make_reusable_outputs(&ng_plan, &self.charges)?;
                    let stored_table = self
                        .resident
                        .sublayers
                        .get(WeightRole {
                            scope: ng_scope,
                            kind: WeightKind::NGramTable,
                        })?
                        .table()
                        .stored()
                        .cloned()
                        .ok_or_else(|| {
                            format!("block {block_idx}: NGramTable is not a stored table")
                        })?;
                    recurrent_component += ng_sub.bank_components();
                    has_recurrent = true;
                    has_ngram = true;
                    Some(ShardedNGramGraph {
                        component_offset: comp_off,
                        plan: ng_plan,
                        bound: ng_bound,
                        slot: ng_slot,
                        outputs: Some(ng_outputs),
                        streams_in: ng_streams_in,
                        step_ports: ng_ports.step,
                        bank_ports: ng_ports.bank,
                        streams_out: ng_out,
                        stored_table,
                        hash: ng_sub.op.hash.clone(),
                    })
                }
                _ => {
                    return Err(format!(
                        "block {block_idx}: NGramInput operator and attested kernels disagree"
                    ));
                }
            };

            layers.push(ShardedLayerGraphs { mixer, ffn, ngram });
        }

        // 2c-ii. Allocate ONE shared `SplitValues<Tensor>` across all grouped
        //        streamed routed layers in this row class (layers run strictly
        //        sequentially, so no two layers' crossing/merged buffers overlap).
        let grouped_extents: Vec<SplitValues<Extents>> = layers
            .iter()
            .filter_map(|l| match l.ffn.as_ref() {
                Some(ShardedFfnGraph::GroupedStreamed(g)) => Some(g.split_extents.clone()),
                _ => None,
            })
            .collect();
        if let Some((first_ext, rest_ext)) = grouped_extents.split_first() {
            let widest = SplitValues::widest(first_ext, rest_ext);
            let zeros_t = |(elem, exts): &Extents| -> Result<Tensor, String> {
                Tensor::zeros(&self.charges, *elem, exts)
                    .map_err(|e| format!("allocate grouped split buffer: {e}"))
            };
            let (table_elem, table_exts) = &widest.merged.table;
            let count = i32::try_from(table_exts[0])
                .map_err(|_| "grouped split table length exceeds i32".to_string())?;
            let counts: Vec<u8> = (0..count).flat_map(i32::to_le_bytes).collect();
            let table = Tensor::from_host(&self.charges, *table_elem, table_exts, &counts)
                .map_err(|e| format!("allocate grouped split table: {e}"))?;
            let shared_split = SplitValues {
                crossing: widest.crossing.try_map(zeros_t)?,
                merged: Merged {
                    experts: zeros_t(&widest.merged.experts)?,
                    inverse: zeros_t(&widest.merged.inverse)?,
                    table,
                },
            };
            for layer in &mut layers {
                if let Some(ShardedFfnGraph::GroupedStreamed(g)) = layer.ffn.as_mut() {
                    g.split_view = Some(shared_split.view(&g.split_extents)?);
                }
            }
        }

        // 2d. Optional HyperConnections exit collapse (`[M, S * H] -> [M, H]`).
        let hc_collapse = if let Some(geom) = streams_geom {
            let last_streams = attested
                .blocks
                .last()
                .and_then(|b| b.streams.as_ref())
                .ok_or("HyperConnections decoder missing streams kernels on last block")?;
            Some(self.build_hc_collapse_graph(
                decoder,
                geom,
                last_streams,
                rows,
                submission,
                &family_constants,
                &mut const_cache,
                &mut all_constants,
            )?)
        } else {
            None
        };

        // 3. Readout graph (last row [1, V_r] F32 logits via `readout_head_rows`).
        //    Participation is owned solely by the resolved `RankReadoutVocab`
        //    (`self.vocab_len > 0`), never hardcoding rank 0.
        let readout = if self.vocab_len > 0 {
            let out_weight = match &self.resident.output {
                ResidentOutput::Packed(w) => w,
                ResidentOutput::Progressive(_) => {
                    return Err(
                        "progressive-only readout not supported in ShardedMeshExecutor".into(),
                    );
                }
            };
            let out_role = WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            };
            let out_plan = self
                .load_plan
                .weights()
                .find(|w| w.role == out_role)
                .ok_or("missing Target Output weight plan")?;
            let norm_plan = target_readout_norm(&self.load_plan, decoder)?;
            let mut r_graph = self.device.native_graph();
            let r_hidden_port =
                GraphDraft::port(&mut r_graph, Element::f32(), &[&rows_dim, &hidden_dim])
                    .map_err(|e| e.to_string())?;
            let r_out_rows_port =
                GraphDraft::port(&mut r_graph, Element::i32(), &[&Dim::from(1u64)])
                    .map_err(|e| e.to_string())?;
            let r_norm_port = match norm_plan {
                Some(np) => GraphDraft::port(&mut r_graph, np.resident, &[&hidden_dim])
                    .map_err(|e| e.to_string())?,
                None => GraphDraft::port(&mut r_graph, Element::f32(), &[&Dim::from(0u64)])
                    .map_err(|e| e.to_string())?,
            };
            let v_dim = Dim::from(self.vocab_len);
            let r_weight_port =
                GraphDraft::port(&mut r_graph, out_plan.resident, &[&v_dim, &hidden_dim])
                    .map_err(|e| e.to_string())?;
            let scale_extent = Dim::from(out_plan.scale.as_ref().map_or(0, |s| s.extent));
            let r_scale_port = GraphDraft::port(&mut r_graph, Element::f32(), &[&scale_extent])
                .map_err(|e| e.to_string())?;

            let exit_form = InputForm::exit(decoder);
            let [parts, normalized] = exit_form.dimensions(hidden_dim);
            let head_entry = pick_head_kernel(&attested.readout.head);
            let eps = match &decoder.exit.norm {
                magnitude_family_contracts::ExitNorm::Rms(rms) => rms.epsilon as f32,
                magnitude_family_contracts::ExitNorm::Layer(layer) => layer.epsilon as f32,
                magnitude_family_contracts::ExitNorm::BlockAttention { norm, .. } => {
                    norm.epsilon as f32
                }
                magnitude_family_contracts::ExitNorm::HyperConnectionHead(exit) => {
                    crate::operators::ExitMix::of(exit)
                        .map(|e| e.epsilon() as f32)
                        .map_err(|e| e.to_string())?
                }
            };
            let softcap = decoder.exit.softcap.unwrap_or(0.0) as f32;
            let dims = [
                ("M", rows_dim),
                ("O", Dim::from(1u64)),
                ("V", v_dim),
                ("D", hidden_dim),
                parts,
                normalized,
                ("WS", scale_extent),
            ];
            let r_logits = GraphDraft::enqueue(
                &mut r_graph,
                head_entry,
                &dims,
                readout_head_rows::WorkflowArgs {
                    hidden: r_hidden_port.tensor().into(),
                    norm: r_norm_port.tensor().into(),
                    weight: r_weight_port.tensor().into(),
                    out_rows: r_out_rows_port.tensor().into(),
                    weight_scale: r_scale_port.tensor().into(),
                    epsilon: seismic::Argument::from(eps),
                    softcap: seismic::Argument::from(softcap),
                },
            )
            .map_err(|e| format!("readout enqueue: {e}"))?
            .value;
            r_graph.export(&r_logits).map_err(|e| e.to_string())?;
            let r_plan =
                seal_plan_with_mode(r_graph, submission).map_err(|e| format!("seal readout: {e}"))?;

            let weight_tensor = if self.slice_output_weight_view {
                out_weight
                    .tensor()
                    .slice_leading(self.vocab_start, self.vocab_start + self.vocab_len)
                    .map_err(|e| {
                        format!(
                            "rank {} slice_leading readout weight [{}..{}): {e}",
                            self.rank,
                            self.vocab_start,
                            self.vocab_start + self.vocab_len
                        )
                    })?
            } else {
                out_weight.tensor().clone()
            };
            let mut r_fixed: Vec<(&NativePort, Tensor)> = vec![
                (&r_weight_port, weight_tensor),
                (&r_out_rows_port, out_row_buf.clone()),
            ];
            if let Some(norm_w) = &self.resident.output_norm {
                r_fixed.push((&r_norm_port, norm_w.tensor().clone()));
            } else {
                let empty =
                    Tensor::zeros(&self.charges, Element::f32(), &[0]).map_err(|e| e.to_string())?;
                r_fixed.push((&r_norm_port, empty));
            }
            if let Some(scale_t) = out_weight.scale() {
                r_fixed.push((&r_scale_port, scale_t.clone()));
            } else {
                let empty =
                    Tensor::zeros(&self.charges, Element::f32(), &[0]).map_err(|e| e.to_string())?;
                r_fixed.push((&r_scale_port, empty));
            }
            let r_fixed_refs: Vec<(&NativePort, &Tensor)> =
                r_fixed.iter().map(|(p, t)| (*p, t)).collect();
            let r_bound = r_plan
                .bind_static(&self.charges, &r_fixed_refs)
                .map_err(|e| format!("bind readout: {e}"))?;
            let r_slot = r_plan
                .new_slot(&self.charges)
                .map_err(|e| format!("readout slot: {e}"))?;
            let r_outputs = make_reusable_outputs(&r_plan, &self.charges)?;
            Some(ShardedReadoutGraph {
                plan: r_plan,
                bound: r_bound,
                slot: r_slot,
                outputs: Some(r_outputs),
                hidden_in: r_hidden_port,
                logits_out: r_logits,
            })
        } else {
            None
        };

        // Price and reserve ledger budget for this row class's whole-step
        // `DirectGraph` (SELECT + LOGITS variants, including embedded
        // `start_gate`, `3 * num_barriers` collective ops, upload mirror, and
        // trailing `argmax`). Under insufficient capacity, hold is `None` and
        // `issue_whole_sequence` falls back cleanly to direct stream launch.
        let mut whole_step_launches = entry.plan.recorded().launches + 1; // +1 upload mirror
        if let Some(widen) = &hc_widen {
            whole_step_launches += widen.plan.recorded().launches;
        }
        let mut barrier_count = 0u64;
        for layer in &layers {
            match &layer.mixer {
                ShardedMixerGraph::Attention { plan, hc_join, .. } => {
                    whole_step_launches += plan.recorded().launches;
                    if let Some(j) = hc_join {
                        whole_step_launches += j.plan.recorded().launches;
                    }
                    barrier_count += 1;
                }
                ShardedMixerGraph::Recurrent { plan, .. } => {
                    whole_step_launches += plan.recorded().launches;
                }
                ShardedMixerGraph::BlockAttention => {
                    whole_step_launches += 16;
                    barrier_count += 1;
                }
            }
            if let Some(ffn) = &layer.ffn {
                whole_step_launches += ffn.recorded_launches();
                if let Some(j) = ffn.hc_join() {
                    whole_step_launches += j.plan.recorded().launches;
                }
                if ffn.sharded() {
                    barrier_count += 1;
                }
            }
            if let Some(ng) = &layer.ngram {
                whole_step_launches += ng.plan.recorded().launches;
            }
        }
        if let Some(collapse) = &hc_collapse {
            whole_step_launches += collapse.plan.recorded().launches;
        }
        if let Some(readout) = &readout {
            whole_step_launches += readout.plan.recorded().launches;
        }
        // +1 start_gate, +3 per barrier (copy + BatchMemOp + reduce_add), +1 argmax.
        whole_step_launches += 1 + 3 * barrier_count + 1;
        let whole_step_hold = if has_streamed_bank || has_ngram {
            None
        } else {
            self.device
                .hold_whole_step_graph(whole_step_launches, 2)
                .ok()
        };

        Ok(Box::new(ShardedRowClassGraphs {
            entry,
            hc_widen,
            layers,
            hc_collapse,
            hc_reduced_buf,
            bar_row_class: None,
            readout,
            has_attention,
            has_recurrent,
            has_streamed_bank,
            has_ngram,
            _constants: all_constants,
            tokens_buf,
            coords_buf,
            domain_controls,
            out_row_buf,
            _segments_buf: segments_buf,
            stop_buf,
            prev_bank_buf,
            prev_tape_buf,
            next_bank_buf,
            whole_step_hold,
            compiled_whole_step: None,
            last_used_epoch: 0,
        }))
    }
}

/// Normalized per-rank service rates (mean == 1.0) in strictly comparable
/// `experts/sec` units (`1e9 / weights_ns`), tagged with whether every rank
/// used calibrated hardware measurements ([`MeshRateSource::Measured`]) or
/// fell back uniformly to `ExpertLines::reference` ([`MeshRateSource::Reference`]).
#[derive(Clone, Debug, PartialEq)]
struct NormalizedMeshRates {
    rates: Vec<f64>,
    source: MeshRateSource,
}

/// Compute strictly comparable, unit-consistent normalized service rates across
/// all `P` ranks from per-rank `(measured_weights_ns, reference_weights_ns)`.
///
/// - When every rank has a calibrated `measured_weights_ns`, computes
///   `1e9 / measured_weights_ns` (`experts/sec`) for all ranks and tags
///   [`MeshRateSource::Measured`].
/// - When any rank is uncalibrated (`None`), falls back uniformly to
///   `1e9 / reference_weights_ns` (`experts/sec`) across all ranks and tags
///   [`MeshRateSource::Reference`] so measured `1/ns` values are never mixed
///   with slot counts or synthetic reference constants.
fn normalize_mesh_rates(per_rank_weights_ns: &[(Option<f64>, f64)]) -> NormalizedMeshRates {
    let p = per_rank_weights_ns.len();
    assert!(
        p > 0,
        "invariant violated: normalize_mesh_rates requires at least 1 rank"
    );
    let source = if per_rank_weights_ns
        .iter()
        .all(|(m, _)| m.is_some_and(|v| v.is_finite() && v > 0.0))
    {
        MeshRateSource::Measured
    } else {
        MeshRateSource::Reference
    };
    let raw_experts_per_sec: Vec<f64> = per_rank_weights_ns
        .iter()
        .map(|&(measured, reference)| {
            let ns = match source {
                MeshRateSource::Measured => measured.expect("all ranks calibrated"),
                MeshRateSource::Reference => reference,
            };
            1e9 / ns.max(1.0)
        })
        .collect();
    let mean = (raw_experts_per_sec.iter().sum::<f64>() / (p as f64)).max(1e-12);
    let rates = raw_experts_per_sec.into_iter().map(|r| r / mean).collect();
    NormalizedMeshRates { rates, source }
}

/// Register decode-row metadata on `StepRoute::Decode` [`ExpertStep`]s before
/// execution so `horizon::Clock`'s ring records the step before `step.complete()`
/// runs (matching `native_target.rs`), attributing rows to the sequence's
/// logical `request_id` without temporary heap allocation.
pub(crate) fn prepare_mesh_bank_step(
    step: crate::experts::ExpertStep,
    step_route: crate::experts::StepRoute,
    request_id: crate::operation::RequestId,
    position: usize,
    tokens: &[i32],
) -> crate::experts::ExpertStep {
    match step_route {
        crate::experts::StepRoute::Decode => {
            let rows = tokens.iter().enumerate().map(|(i, &tok)| crate::experts::DecodeRow {
                position: (position + i) as u64,
                request: request_id,
                ahead: None,
                token: u32::try_from(tok).ok().map(crate::operation::TokenId),
            });
            step.decoding(rows, 0)
        }
        crate::experts::StepRoute::Grouped | crate::experts::StepRoute::DraftDecode => step,
    }
}

/// Classify `(StepRoute, LaunchWork)` for `ExpertBank::begin`:
/// `StepRoute` depends solely on the graph's row form (`fused_graph::decodes`),
/// while `LaunchWork` comes directly from the caller (never inferred from `rows`).
fn bank_step_classification(
    rows: usize,
    launch_work: crate::operation::LaunchWork,
) -> (crate::experts::StepRoute, crate::operation::LaunchWork) {
    let route = if crate::operators::routed::fused_graph::decodes(rows as u64) {
        crate::experts::StepRoute::Decode
    } else {
        crate::experts::StepRoute::Grouped
    };
    (route, launch_work)
}

/// For streamed-bank steps that take `StepRoute::Decode` (`rows <= VERIFY_ROWS`),
/// return `Some(decode_rows)` when `rows` exceeds the banks' admitted
/// `decode_rows` cap so `StagingPool` is never overcommitted by a prompt tail.
/// Returns `None` for `rows > VERIFY_ROWS` (`StepRoute::Grouped`) and for
/// `rows <= decode_rows` (already within `StagingPool` capacity).
fn streamed_decode_chunk_size_for(
    tokens_len: usize,
    min_bank_decode_rows: Option<usize>,
) -> Option<usize> {
    if !crate::operators::routed::fused_graph::decodes(tokens_len as u64) {
        return None;
    }
    let cap = min_bank_decode_rows?.min(magnitude_kernels::constants::VERIFY_ROWS as usize);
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
    let blocked = work_seq.blocked_tails();
    if blocked.is_empty() {
        return Ok(work_seq);
    }
    let reloc_demands = work_seq.relocation_demands();
    if let Err(e) = mesh_state.provision(&reloc_demands, 0) {
        return Err((work_seq, format!("mesh tail relocation provision: {e}")));
    }
    for domain in blocked {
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
    chunk_size: usize,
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
        &[i32],
        Option<&[[i32; 3]]>,
        bool,
    ) -> Result<(MeshSequenceState, MeshStepOutput), (MeshSequenceState, String)>,
{
    // Bind a transactional working fork to `seq`: on any chunk failure,
    // `tx.abort(failed_work_seq)` retires the ephemeral request lease and
    // returns `seq` untouched; on full commit, `tx.commit(cur_seq)` atomically
    // merges the ephemeral history into `seq.request_id()`, disarms the
    // ephemeral lease, and transfers `seq`'s live lease onto `cur_seq`.
    let (tx, forked) = seq.begin_transaction();
    let mut cur_seq = match prepare_work_seq(ctx, forked) {
        Ok(s) => s,
        Err((failed_work_seq, err)) => {
            return Err((tx.abort(failed_work_seq), err));
        }
    };
    let mut agg_timing = MeshStepTiming::default();
    let mut last_out: Option<MeshStepOutput> = None;
    let mut offset = 0usize;
    while offset < tokens.len() {
        let end = (offset + chunk_size).min(tokens.len());
        let is_last = end == tokens.len();
        let chunk_coords = coords.map(|c| &c[offset..end]);
        match run_chunk(
            ctx,
            cur_seq,
            &tokens[offset..end],
            chunk_coords,
            collect_full_logits && is_last,
        ) {
            Ok((next_seq, out)) => {
                agg_timing.accumulate_chunk(out.timing);
                cur_seq = next_seq;
                last_out = Some(out);
                offset = end;
            }
            Err((failed_work_seq, err)) => {
                return Err((tx.abort(failed_work_seq), err));
            }
        }
    }
    let committed_seq = tx.commit(cur_seq);
    let mut final_out = last_out.expect("non-empty tokens");
    final_out.timing = agg_timing.finalize_with_wall_ms(t0.elapsed().as_secs_f64() * 1e3);
    Ok((committed_seq, final_out))
}

impl ShardedMeshExecutor {
    /// Construct a real `P >= 2` sharded multi-GPU executor from opened devices,
    /// `MeshShardPlan`, and per-rank [`ShardedRankInit`]s.
    pub fn load(
        device_group: DeviceGroup,
        mut shard_plan: MeshShardPlan,
        rank_inits: Vec<ShardedRankInit>,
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
        let hidden = rank_inits[0].definition.decoder.hidden;
        // Consume the single-owner `RankReadoutVocab` resolved before kernel
        // preparation and validate it against the live `ResidentOutput` tensors
        // (no silent re-derivation or prepare-vs-seal `V` divergence possible).
        let mut cursor = 0u64;
        for (r, init) in rank_inits.iter().enumerate() {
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
                    format!("rank {r} readout_vocab length {} overflowed u64", rv.vocab_len)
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
        let vocab = cursor;
        shard_plan.clamp_vocab(vocab);

        let mut store_bindings = Vec::with_capacity(p);
        let mut ranks = Vec::with_capacity(p);
        let kv_logical_rows = max_seq_len.max(64) as u64;
        for init in rank_inits {
            let readout_vocab = init.readout_vocab;
            let bindings = build_state_store_for_rank(&init.device, &init.state_plan, max_seq_len)?;
            store_bindings.push(bindings);
            ranks.push(ShardedRank::load(
                init,
                &shard_plan,
                readout_vocab,
                kv_logical_rows,
            )?);
        }
        let mesh_state =
            MeshStateStore::new(store_bindings).map_err(|e| format!("create MeshStateStore: {e}"))?;

        // Initialize shared `MeshExpertBank` + `MeshWatcher` and attach
        // `MeshReactorPeer` to every rank's `ExpertBank` when banked experts
        // are active.
        let (mesh_bank, mesh_watcher, mesh_bank_counters, mesh_omitted_picks) =
            if ranks.iter().all(|r| r.bank.is_some()) {
            let bank0 = ranks[0].bank.as_ref().expect("bank0 present");
            let plan0 = bank0.plan();
            let num_layers = plan0.layers().len().max(1);
            let num_stacks = plan0.layers().stack_representatives().len().max(1);
            let layer_experts: Vec<usize> = plan0
                .layers()
                .iter()
                .map(|l| l.experts as usize)
                .collect();
            let max_experts = layer_experts.iter().copied().max().unwrap_or(1).max(1);
            let slot_bytes = bank0
                .lines()
                .first()
                .map(|bl| bl.record_bytes.max(1))
                .unwrap_or(1);
            let per_rank_slots: Vec<usize> = ranks
                .iter()
                .map(|r| {
                    let b = r.bank.as_ref().expect("rank bank");
                    (b.slots() as usize).max(1)
                })
                .collect();
            let device_weights: Vec<f64> = vec![1.0; p];
            // Size `MeshExpertBank` by physical stack count and seed once per
            // physical stack from each rank's initially-resident Tier-0 slots
            // so looped/shared-stack visits never alias or index out of bounds.
            let mb = Arc::new(Mutex::new(MeshExpertBank::new(
                num_stacks,
                max_experts,
                slot_bytes,
                &per_rank_slots,
                &device_weights,
            )));
            crate::experts::mesh_bank::sync_mesh_bank_tier0_with(&mb, ranks.len(), |r_idx| {
                let Some(b) = &ranks[r_idx].bank else {
                    return Ok(crate::experts::mesh_bank::RankTier0Sync::NoBank);
                };
                match b.snapshot_settled_tier0_slots()? {
                    Some(snapshot) => Ok(crate::experts::mesh_bank::RankTier0Sync::Settled {
                        snapshot,
                        generation: b.reserve_transfer_generation(),
                    }),
                    None => Ok(crate::experts::mesh_bank::RankTier0Sync::Pending),
                }
            })?;
            let max_entries = (magnitude_kernels::constants::VERIFY_ROWS as usize)
                .saturating_mul(
                    plan0
                        .layers()
                        .iter()
                        .map(|l| l.selected as usize)
                        .max()
                        .unwrap_or(8),
                )
                .max(64);
            let mw = Arc::new(MeshWatcher::new(p, 16, max_entries));
            // Build per-layer, per-rank `ExpertLines` from each rank's actual
            // `ExpertBank::priced_lines()` (when measured) or `ExpertLines::reference`
            // scaled to each layer's real `record_bytes`, CPU site lines, and
            // host-tier configuration (zero hardcoded bandwidth/row constants and
            // never collapsing all layers to `.first()`).
            let per_layer_gpu_lines: Vec<Vec<magnitude_cost_model::ExpertLines>> = (0..num_layers)
                .map(|layer_idx| {
                    ranks
                        .iter()
                        .map(|r| {
                            let b = r.bank.as_ref().expect("rank bank");
                            if let Some(priced) = b.priced_lines() {
                                if let Some(&measured) = priced.get(layer_idx) {
                                    return measured;
                                }
                            }
                            let bl = b
                                .lines()
                                .get(layer_idx)
                                .copied()
                                .or_else(|| b.lines().first().copied());
                            let rec_bytes = bl.map(|l| l.record_bytes.max(1)).unwrap_or(slot_bytes);
                            let mut ref_lines =
                                magnitude_cost_model::ExpertLines::reference(rec_bytes);
                            ref_lines.host.cpu = bl.and_then(|l| l.cpu);
                            if !b.plan().tiered() {
                                ref_lines.host.memory = None;
                            }
                            ref_lines
                        })
                        .collect()
                })
                .collect();
            let per_rank_weights_ns: Vec<(Option<f64>, f64)> = (0..p)
                .map(|r_idx| {
                    let b = ranks[r_idx].bank.as_ref().expect("rank bank");
                    let measured = b
                        .priced_lines()
                        .and_then(|priced| priced.first().map(|l0| l0.gpu.resident.weights.get()));
                    let rec_bytes = b
                        .lines()
                        .first()
                        .map(|l| l.record_bytes.max(1))
                        .unwrap_or(slot_bytes);
                    let reference = magnitude_cost_model::ExpertLines::reference(rec_bytes)
                        .gpu
                        .resident
                        .weights
                        .get();
                    (measured, reference)
                })
                .collect();
            let normalized_rates = normalize_mesh_rates(&per_rank_weights_ns);
            let rates = normalized_rates.rates;
            let rank_banks: Vec<std::sync::Weak<ExpertBank>> = ranks
                .iter()
                .map(|r| Arc::downgrade(r.bank.as_ref().expect("rank bank")))
                .collect();
            let interconnect = match device_group.collectives().transport() {
                Some(seismic_collectives::CollectiveTransport::DirectP2p { .. }) => {
                    magnitude_cost_model::InterconnectKind::PcieP2p
                }
                _ => magnitude_cost_model::InterconnectKind::HostStaged,
            };
            let miss_sites = Arc::new(Mutex::new(HashMap::new()));
            let miss_sites_step = Arc::new(std::sync::atomic::AtomicU64::new(0));
            let omitted_picks = Arc::new(OmittedPickRegistry::new(p));
            let cancelled = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let counters = Arc::new(MeshBankCounters::with_rate_source(normalized_rates.source));
            for (r_idx, r) in ranks.iter().enumerate() {
                if let Some(b) = &r.bank {
                    b.attach_mesh_peer(MeshReactorPeer {
                        rank: r_idx,
                        watcher: Arc::clone(&mw),
                        bank: Arc::clone(&mb),
                        rates: rates.clone(),
                        per_layer_gpu_lines: per_layer_gpu_lines.clone(),
                        rank_banks: rank_banks.clone(),
                        interconnect,
                        miss_sites: Arc::clone(&miss_sites),
                        miss_sites_step: Arc::clone(&miss_sites_step),
                        omitted_picks: Arc::clone(&omitted_picks),
                        cancelled: Arc::clone(&cancelled),
                        counters: Arc::clone(&counters),
                    });
                }
            }
            (Some(mb), Some(mw), Some(counters), Some(omitted_picks))
        } else {
            (None, None, None, None)
        };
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
        Ok(Self {
            device_group: std::mem::ManuallyDrop::new(device_group),
            shard_plan,
            mesh_state: std::mem::ManuallyDrop::new(mesh_state),
            ranks: std::mem::ManuallyDrop::new(ranks),
            mesh_bank,
            mesh_watcher,
            mesh_bank_counters,
            mesh_omitted_picks,
            has_any_streamed_bank,
            streamed_grouped_steps: 0,
            streamed_decode_tail_steps: 0,
            ngram_max_context,
            launch_pool: RankLaunchPool::try_new(p),
            hidden,
            vocab,
            max_seq_len,
            quarantined: false,
            fail_next_launch: None,
            fail_next_direct_after_external_ops: None,
            fail_next_pipelined_fault: None,
            copy_engine_prefill_schedule: CopyEnginePrefillSchedule::Auto,
            fail_next_after_outputs_take: None,
            fail_next_after_ngram_queue: None,
        })
    }

    /// Admitted maximum sequence history length in tokens.
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Snapshot of streamed [`MeshExpertBank`] hit/miss/transfer/consumed
    /// counters (`None` when the loaded model has no streamed expert bank).
    pub fn mesh_bank_stats(&self) -> Option<MeshBankStats> {
        self.mesh_bank_counters.as_ref().map(|c| c.snapshot())
    }

    /// `(grouped_steps, decode_tail_steps)` executed on this executor's
    /// streamed expert bank: `grouped_steps` counts `StepRoute::Grouped`
    /// (`rows > VERIFY_ROWS`) steps, and `decode_tail_steps` counts
    /// transactional decode-tail chunked calls (`decode_rows < rows <= VERIFY_ROWS`).
    pub fn streamed_route_counts(&self) -> (u64, u64) {
        (self.streamed_grouped_steps, self.streamed_decode_tail_steps)
    }

    /// Monotonic `pruned_through` watermark across all `P` streamed-bank ranks
    /// (`0` when no streamed bank is attached or no flight has completed on all
    /// ranks yet).
    pub fn mesh_bank_pruned_through(&self) -> u64 {
        self.mesh_omitted_picks
            .as_ref()
            .map(|r| r.pruned_through())
            .unwrap_or(0)
    }

    /// Highest unified decode flight generation issued across all `P`
    /// streamed-bank ranks (`0` when no streamed bank is attached or no flight
    /// has been issued yet), including all-hit flights and cancelled generations.
    pub fn mesh_bank_last_issued_gen(&self) -> u64 {
        self.ranks
            .iter()
            .filter_map(|r| r.bank.as_ref())
            .map(|b| b.decode_last_issued_gen())
            .max()
            .unwrap_or(0)
    }

    /// Synchronize `MeshExpertBank` with each rank's authoritative GPU Tier-0
    /// physical residency at a proven quiescent boundary (e.g. after prefill
    /// `SeedList` populates or replaces Tier-0 slots), using a strictly
    /// monotonic generation from each rank's `ExpertTransport` `TransferId`
    /// sequence so changed occupants replace old ones, vacated slots clear, and
    /// delayed pre-reconcile completions are rejected.
    fn sync_mesh_bank_tier0_from_ranks(&self) -> Result<(), String> {
        let Some(mb) = &self.mesh_bank else {
            return Ok(());
        };
        crate::experts::mesh_bank::sync_mesh_bank_tier0_with(mb, self.ranks.len(), |r_idx| {
            let Some(b) = &self.ranks[r_idx].bank else {
                return Ok(crate::experts::mesh_bank::RankTier0Sync::NoBank);
            };
            match b.snapshot_settled_tier0_slots()? {
                Some(snapshot) => Ok(crate::experts::mesh_bank::RankTier0Sync::Settled {
                    snapshot,
                    generation: b.reserve_transfer_generation(),
                }),
                None => Ok(crate::experts::mesh_bank::RankTier0Sync::Pending),
            }
        })
    }

    /// Traced missed-expert transfers `(step, layer, expert, rank, slot_id,
    /// slot_generation)` recorded after DMA landing and gate signal succeeded.
    pub fn mesh_bank_missed_traces(&self) -> Vec<crate::experts::MissedExpertTrace> {
        self.mesh_bank_counters
            .as_ref()
            .map(|c| c.missed_traces())
            .unwrap_or_default()
    }

    /// Number of retained `(rows, segments_bucket)` row-class graph sets on
    /// each rank (`len == P`). Every rank stays `<= MAX_RETAINED_ROW_CLASSES`.
    pub fn retained_row_class_counts(&self) -> Vec<usize> {
        self.ranks.iter().map(|r| r.graphs.len()).collect()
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
        let Ok(catalog) = seismic::Devices::discover(&[]) else {
            return Vec::new();
        };
        let mut readings = Vec::new();
        for r in self.ranks.iter() {
            if let Ok(rank_readings) = crate::platform::observe_domains(&catalog, &r.device) {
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

    /// Per-rank resident weight bytes in VRAM (`len == P`).
    pub fn per_rank_weight_bytes(&self) -> Vec<u64> {
        self.ranks.iter().map(|r| r.resident_weight_bytes).collect()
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

    /// Evict rank `rank`'s cached graphs for `rows`, returning `true` iff an
    /// entry was actually removed. Forces a one-rank replay miss and fresh CUDA
    /// graph instantiation on the next step (used to verify lockstep
    /// interleaving never deadlocks on single-rank replay misses).
    pub fn evict_rank_graphs(&mut self, rank: usize, rows: u64) -> bool {
        let Some(r) = self.ranks.get_mut(rank) else {
            return false;
        };
        let keys: Vec<(u64, u64)> = r
            .graphs
            .keys()
            .copied()
            .filter(|&(r_rows, _)| r_rows == rows)
            .collect();
        for k in &keys {
            r.graphs.remove(k);
        }
        !keys.is_empty()
    }

    /// Inject a one-shot `NotSubmitted` launch refusal on `rank` during the
    /// next whole-step `step_tokens` / `step_tokens_recoverable` call.
    pub fn fail_next_launch_rank(&mut self, rank: usize) {
        self.fail_next_launch = Some((rank, FailedRankDisposition::NotSubmitted));
    }

    /// Inject a one-shot `Uncertain` launch failure on `rank` during the next
    /// whole-step `step_tokens` / `step_tokens_recoverable` call (triggers
    /// permanent quarantine without impersonating the uncertain rank).
    pub fn fail_next_launch_rank_uncertain(&mut self, rank: usize) {
        self.fail_next_launch = Some((rank, FailedRankDisposition::Uncertain));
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
    pub fn fail_next_control_upload(&mut self, rank: usize, write_idx: usize) {
        self.device_group
            .collectives_mut()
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

    /// First-principles admission rule for `P == 2` Dual TX/RX Copy-Engine prefill.
    ///
    /// For routed MoE models (`E` experts, `K` active per token), expected unique
    /// experts touched in a microbatch of size `m` is `E * (1 - (1 - K/E)^m)`.
    /// Splitting `M` into `2 × (M/2)` inflates expert weight reads by
    /// `(2 * unique(M/2)) / unique(M) = 2 / (1 + (1 - K/E)^(M/2))`.
    /// When `M * K / E < 64` (deeply HBM bandwidth-bound MoE) AND the exposed
    /// per-barrier wire payload (`M * wire_bytes_per_elem <= 2048`) stays below
    /// the PCIe-vs-HBM crossover (so serialized Copy-Engine AllReduce does not
    /// outweigh the saved MoE weight reads), unsplit `1 × M` on Copy-Engine
    /// `sub = 0` strictly dominates 2-microbatch splitting.
    fn choose_copy_engine_prefill_mode(&self, rows: u64) -> Option<CopyEnginePrefillMode> {
        match self.copy_engine_prefill_schedule {
            CopyEnginePrefillSchedule::Unsplit => {
                (rows >= 32).then_some(CopyEnginePrefillMode::Unsplit)
            }
            CopyEnginePrefillSchedule::TwoMicrobatch => {
                (rows >= 128 && rows.is_multiple_of(2))
                    .then_some(CopyEnginePrefillMode::TwoMicrobatch)
            }
            CopyEnginePrefillSchedule::Auto => {
                let moe_geom = self
                    .ranks
                    .first()
                    .and_then(|r| {
                        r.definition
                            .decoder
                            .blocks
                            .iter()
                            .flat_map(|b| b.sublayers.iter())
                            .filter_map(|s| match &s.op {
                                Operator::RoutedFfn(routed)
                                    if routed.experts > 1 && routed.selected > 0 =>
                                {
                                    Some((routed.experts, routed.selected))
                                }
                                _ => None,
                            })
                            .max_by_key(|&(experts, _)| experts)
                    });
                if let Some((experts, selected)) = moe_geom {
                    let e = experts as f64;
                    let k = selected as f64;
                    let m = rows as f64;
                    let tokens_per_expert = m * k / e;
                    let p_miss_half = (1.0 - k / e).clamp(0.0, 1.0).powf(m * 0.5);
                    let split_weight_inflation = 2.0 / (1.0 + p_miss_half);
                    let wire_bytes_per_elem: u64 = match self.collective_wire_precision() {
                        CollectiveWirePrecision::ExactF32 => 4,
                        CollectiveWirePrecision::LossyBf16 => 2,
                    };
                    if rows >= 32
                        && tokens_per_expert < 64.0
                        && rows.saturating_mul(wire_bytes_per_elem) <= 2048
                        && (rows < 128 || split_weight_inflation > 1.4)
                    {
                        return Some(CopyEnginePrefillMode::Unsplit);
                    }
                }
                (rows >= 128 && rows.is_multiple_of(2))
                    .then_some(CopyEnginePrefillMode::TwoMicrobatch)
            }
        }
    }

    /// Inject a one-shot failure on `rank` immediately after
    /// `entry.outputs.take()` consumes the output bank without restoring it.
    pub fn fail_next_after_outputs_take(&mut self, rank: usize) {
        self.fail_next_after_outputs_take = Some(rank);
    }

    /// Inject a one-shot pre-submit refusal on `rank` immediately after
    /// `StoredTable::queue(...)` succeeds, exercising `QueuedNGramReads`
    /// abandon-on-refusal without wedging the stored-table read timeline.
    pub fn fail_next_after_ngram_queue(&mut self, rank: usize) {
        self.fail_next_after_ngram_queue = Some(rank);
    }

    /// Whether this executor is permanently quarantined.
    pub fn is_quarantined(&self) -> bool {
        self.quarantined
    }

    /// Whether the underlying collective group's pipelined-prefill staging is
    /// permanently quarantined.
    pub fn is_pipelined_prefill_quarantined(&self) -> bool {
        self.device_group
            .collectives()
            .is_pipelined_prefill_quarantined()
    }

    /// Run a prefill step on the pipelined prefill path and collect full-vocab
    /// teacher-forced logits for EVERY row in BOTH halves `A` (`0..M/2`) and
    /// `B` (`M/2..M`), committing the KV state for follow-up decode.
    pub fn step_tokens_all_row_logits(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
    ) -> Result<(MeshSequenceState, Vec<Vec<f32>>), (MeshSequenceState, String)> {
        if self.quarantined {
            return Err((
                seq,
                "sharded mesh executor is permanently quarantined after an uncertain GPU fault"
                    .into(),
            ));
        }
        let t0 = Instant::now();
        let rows = tokens.len() as u64;
        if self.ranks.len() != 2 {
            return Err((
                seq,
                "step_tokens_all_row_logits requires P == 2".into(),
            ));
        }
        if self.has_any_streamed_bank {
            return Err((
                seq,
                "step_tokens_all_row_logits is not supported on streamed ExpertBank models"
                    .into(),
            ));
        }
        let Some(mode) = self.choose_copy_engine_prefill_mode(rows) else {
            return Err((
                seq,
                "step_tokens_all_row_logits requires Copy-Engine prefill eligible M (>= 32 for bandwidth-bound MoE, even >= 128 otherwise)".into(),
            ));
        };
        if !self.device_group.collectives().supports_pipelined_prefill() {
            return Err((
                seq,
                "collective group does not support pipelined prefill".into(),
            ));
        }
        let position = seq.position();
        if position + tokens.len() > self.max_seq_len {
            return Err((
                seq,
                format!(
                    "sequence length {} exceeds max_seq_len {}",
                    position + tokens.len(),
                    self.max_seq_len
                ),
            ));
        }
        let split = mode == CopyEnginePrefillMode::TwoMicrobatch;
        let has_recurrent_state = !self.ranks[0]
            .state_plan
            .target_state()
            .recurrent_components
            .is_empty();
        let required_banks = if split && has_recurrent_state { 2 } else { 1 };
        let demands = seq.demands(tokens.len());
        if let Err(e) = self.mesh_state.provision(&demands, required_banks) {
            return Err((seq, format!("mesh KV provision: {e}")));
        }
        let advance = match self.mesh_state.prepare_advance(seq, tokens.len()) {
            Ok(adv) => adv,
            Err((seq_back, e)) => return Err((seq_back, format!("mesh KV advance: {e}"))),
        };
        let scratch_bank = if split && has_recurrent_state {
            match self.mesh_state.acquire_scratch_bank() {
                Ok(b) => Some(b),
                Err(e) => {
                    let seq_back = self.mesh_state.abort(advance);
                    return Err((seq_back, format!("mesh scratch recurrent bank: {e}")));
                }
            }
        } else {
            None
        };
        let num_domains = self.ranks[0].state_plan.target_state().domains.len();
        let mut max_spans = 1usize;
        for r_idx in 0..self.ranks.len() {
            let rank_adv = advance.rank(r_idx).expect("rank in bounds");
            let adv_bindings = advance.bindings(r_idx);
            for d_idx in 0..num_domains {
                let domain = magnitude_state::HistoryDomainId(d_idx);
                let kind = self.mesh_state.history_domain_kind(domain);
                let dest_rows = adv_bindings
                    .destinations
                    .get(d_idx)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if split {
                    let half_usize = tokens.len() / 2;
                    max_spans = max_spans.max(required_visible_segments_for_slice(
                        |from| rank_adv.visible_ranges(domain, from),
                        kind,
                        dest_rows,
                        position,
                        0,
                        half_usize,
                    ));
                    max_spans = max_spans.max(required_visible_segments_for_slice(
                        |from| rank_adv.visible_ranges(domain, from),
                        kind,
                        dest_rows,
                        position,
                        half_usize,
                        half_usize,
                    ));
                } else {
                    max_spans = max_spans.max(required_visible_segments_for_slice(
                        |from| rank_adv.visible_ranges(domain, from),
                        kind,
                        dest_rows,
                        position,
                        0,
                        tokens.len(),
                    ));
                }
            }
        }
        let segments = max_spans.next_power_of_two().max(1) as u64;
        let mut all_row_logits = Vec::with_capacity(tokens.len());
        let (next_seq, _) = self.step_pipelined_prefill(
            mode,
            advance,
            scratch_bank,
            tokens,
            None,
            position,
            segments,
            true,
            Some(&mut all_row_logits),
            t0,
        )?;
        Ok((next_seq, all_row_logits))
    }

    /// Inject a one-shot stream drain failure during the next
    /// `drain_issued_control_uploads` call (for testing permanent quarantine
    /// of `control_stage` and destination control buffers).
    pub fn fail_next_control_drain(&mut self) {
        self.device_group
            .collectives_mut()
            .inject_fail_next_control_drain();
    }

    /// Number of per-rank control upload streams explicitly synchronized by
    /// `drain_issued_control_uploads`.
    pub fn drained_control_upload_count(&self) -> u64 {
        self.device_group
            .collectives()
            .drained_control_upload_count()
    }

    /// Inject a one-shot post-launch event-record failure on `rank`'s cached
    /// `CompiledWholeStep` for `rows` (returns `true` if a compiled descriptor
    /// was present to arm).
    pub fn fail_next_compiled_event_record(&mut self, rows: u64, rank: usize) -> bool {
        let mut armed = false;
        if let Some(r) = self.ranks.get(rank) {
            for (&(r_rows, _), g) in &r.graphs {
                if r_rows == rows {
                    if let Some(cached) = g.compiled_whole_step.as_ref() {
                        cached.compiled.fail_next_event_record();
                        armed = true;
                    }
                }
            }
        }
        armed
    }

    /// Drop the private `WholeStepGraphHold` (and any cached compiled whole-step
    /// graph) on all ranks for `rows`, simulating a refused private reservation
    /// while unrelated device graph budget still exists.
    pub fn drop_whole_step_holds(&mut self, rows: u64) {
        for rank in self.ranks.iter_mut() {
            for (&(r_rows, _), g) in &mut rank.graphs {
                if r_rows == rows {
                    g.whole_step_hold = None;
                    if g.compiled_whole_step.take().is_some() {
                        let _ = recycle_row_class_graphs(g);
                    }
                }
            }
        }
    }

    /// Per-rank current total device graph budget (`GraphCensus`).
    pub fn rank_graph_budgets(&self) -> Vec<seismic::GraphCensus> {
        self.ranks.iter().map(|r| r.device.graph_budget()).collect()
    }

    /// True iff this executor uses whole-step `DirectGraph` embedded
    /// collectives (1 `cuGraphLaunch` per rank per step).
    pub fn uses_whole_step_graph(&self) -> bool {
        self.ranks.len() >= 2 && self.device_group.collectives().supports_whole_step_graph()
    }

    /// Per-rank `(replayed, direct_fallback)` counts for whole-step `DirectGraph`
    /// submissions so far.
    pub fn rank_whole_step_graph_counts(&self) -> Vec<(u64, u64)> {
        self.ranks
            .iter()
            .map(|r| r.device.whole_step_graph_counts())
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
        self.device_group.collectives().wire_precision()
    }

    /// Explicitly select the wire precision for whole-step `AllReduce` staging
    /// payloads (`ExactF32` exact route or explicitly admitted `LossyBf16`).
    pub fn set_collective_wire_precision(&mut self, precision: CollectiveWirePrecision) {
        self.device_group
            .collectives_mut()
            .set_wire_precision(precision);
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

    /// Execute one real sharded forward step with explicit per-row `[i32; 3]`
    /// coordinates (supporting family-supplied non-linear / M-RoPE coordinates).
    pub fn step_tokens_with_coords(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: &[[i32; 3]],
        collect_full_logits: bool,
    ) -> Result<(MeshSequenceState, MeshStepOutput), String> {
        self.step_tokens_with_coords_recoverable(seq, tokens, Some(coords), collect_full_logits)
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
        self.step_tokens_with_work_recoverable(seq, tokens, coords, collect_full_logits, launch_work)
    }

    fn streamed_decode_chunk_size(&self, tokens_len: usize) -> Option<usize> {
        let min_bank_decode_rows = self
            .ranks
            .iter()
            .filter_map(|r| r.bank.as_ref())
            .filter(|b| !b.plan().whole())
            .map(|b| usize::try_from(b.plan().decode_rows()).unwrap_or(1).max(1))
            .min();
        streamed_decode_chunk_size_for(tokens_len, min_bank_decode_rows)
    }

    /// Execute one real sharded forward step with explicit caller [`LaunchWork`]
    /// (`Prompt` vs `Generation`), independent of row count (so 1-row prompt
    /// tails stay `LaunchWork::Prompt` and multi-row verify stays
    /// `LaunchWork::Generation`).
    pub fn step_tokens_with_work_recoverable(
        &mut self,
        seq: MeshSequenceState,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        collect_full_logits: bool,
        launch_work: crate::operation::LaunchWork,
    ) -> Result<(MeshSequenceState, MeshStepOutput), (MeshSequenceState, String)> {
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
        // empty tokens, mismatched coords, and context overflow fail cleanly
        // without panicking on slice bounds or committing a partial prefix.
        let position = seq.position();
        if let Err(err) = validate_step_inputs(position, self.max_seq_len, tokens, coords) {
            return Err((seq, err));
        }

        // For streamed non-whole banks, steps in the decode-tail range
        // (`decode_rows < M <= VERIFY_ROWS`, `StepRoute::Decode`) are chunked
        // transactionally on a forked working sequence (preserving the original
        // `seq` on any partial-chunk failure and aggregating timings) so
        // `StagingPool` is never overcommitted. Steps with `M > VERIFY_ROWS`
        // return `None` here and run directly through `StepRoute::Grouped`
        // (`Split::Front / Fill / Pass / Combine`).
        if let Some(chunk_size) = self.streamed_decode_chunk_size(tokens.len()) {
            self.streamed_decode_tail_steps += 1;
            return run_transactional_chunks(
                self,
                t0,
                seq,
                tokens,
                coords,
                chunk_size,
                collect_full_logits,
                |this, forked| {
                    let devices: Vec<&Device> = this.ranks.iter().map(|r| &r.device).collect();
                    relocate_mesh_blocked_tails(&mut this.mesh_state, &devices, forked)
                },
                |this, cur_seq, chunk_tokens, chunk_coords, chunk_full_logits| {
                    this.step_tokens_with_work_recoverable(
                        cur_seq,
                        chunk_tokens,
                        chunk_coords,
                        chunk_full_logits,
                        launch_work,
                    )
                },
            );
        }

        let rows = tokens.len() as u64;
        let p = self.ranks.len();
        let num_layers = self.ranks[0].definition.decoder.blocks.len();
        let elem_count = (rows as usize) * (self.hidden as usize);

        // 1. Decide whether this step uses Dual TX/RX Copy-Engine prefill
        //    (`Unsplit` `1 × M` for bandwidth-bound MoE `M >= 32`, or
        //    `TwoMicrobatch` `2 × (M / 2)` for dense / compute-bound `M >= 128`
        //    even, `P == 2`, resident weights), then provision and reserve KV
        //    rows + recurrent banks atomically across all P ranks. In
        //    `TwoMicrobatch` mode, recurrent architectures (`GatedDelta`,
        //    `BlockAttnRes` conv windows, `NGramInput`) lease 1 extra scratch
        //    bank so microbatch A (`prev -> scratch`) and microbatch B
        //    (`scratch -> following`) never alias `previous_bank == following_bank`.
        let has_recurrent_state = !self.ranks[0]
            .state_plan
            .target_state()
            .recurrent_components
            .is_empty();
        let mut copy_engine_mode = if p == 2
            && self.fail_next_launch.is_none()
            && self.fail_next_direct_after_external_ops.is_none()
            && self.fail_next_after_outputs_take.is_none()
            && self.device_group.collectives().supports_pipelined_prefill()
            && !self.has_any_streamed_bank
        {
            self.choose_copy_engine_prefill_mode(rows)
        } else {
            None
        };

        let demands = seq.demands(tokens.len());
        if copy_engine_mode == Some(CopyEnginePrefillMode::TwoMicrobatch) && has_recurrent_state {
            match self.mesh_state.provision(&demands, 2) {
                Ok(()) => {}
                Err(magnitude_state::Error::BanksExhausted { .. }) => {
                    copy_engine_mode = Some(CopyEnginePrefillMode::Unsplit);
                    if let Err(e) = self.mesh_state.provision(&demands, 1) {
                        return Err((seq, format!("mesh KV provision: {e}")));
                    }
                }
                Err(e) => return Err((seq, format!("mesh KV provision: {e}"))),
            }
        } else if let Err(e) = self.mesh_state.provision(&demands, 1) {
            return Err((seq, format!("mesh KV provision: {e}")));
        }
        let advance = match self.mesh_state.prepare_advance(seq, tokens.len()) {
            Ok(adv) => adv,
            Err((seq_back, e)) => return Err((seq_back, format!("mesh KV advance: {e}"))),
        };
        let scratch_bank = if copy_engine_mode == Some(CopyEnginePrefillMode::TwoMicrobatch)
            && has_recurrent_state
        {
            match self.mesh_state.acquire_scratch_bank() {
                Ok(b) => Some(b),
                Err(magnitude_state::Error::BanksExhausted { .. }) => {
                    copy_engine_mode = Some(CopyEnginePrefillMode::Unsplit);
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

        // 2. Determine the required visible-span segment count across all
        //    ranks, history domains, and rows (including microbatch B's
        //    preceding visible A rows on the 2-microbatch pipelined path).
        let num_domains = self.ranks[0].state_plan.target_state().domains.len();
        let mut max_spans = 1usize;
        for r_idx in 0..p {
            let rank_adv = advance.rank(r_idx).expect("rank in bounds");
            let adv_bindings = advance.bindings(r_idx);
            for d_idx in 0..num_domains {
                let domain = magnitude_state::HistoryDomainId(d_idx);
                let kind = self.mesh_state.history_domain_kind(domain);
                let dest_rows = adv_bindings
                    .destinations
                    .get(d_idx)
                    .map(Vec::as_slice)
                    .unwrap_or(&[]);
                if copy_engine_mode == Some(CopyEnginePrefillMode::TwoMicrobatch) {
                    let half_usize = tokens.len() / 2;
                    max_spans = max_spans.max(required_visible_segments_for_slice(
                        |from| rank_adv.visible_ranges(domain, from),
                        kind,
                        dest_rows,
                        position,
                        0,
                        half_usize,
                    ));
                    max_spans = max_spans.max(required_visible_segments_for_slice(
                        |from| rank_adv.visible_ranges(domain, from),
                        kind,
                        dest_rows,
                        position,
                        half_usize,
                        half_usize,
                    ));
                } else {
                    max_spans = max_spans.max(required_visible_segments_for_slice(
                        |from| rank_adv.visible_ranges(domain, from),
                        kind,
                        dest_rows,
                        position,
                        0,
                        tokens.len(),
                    ));
                }
            }
        }
        let segments = max_spans.next_power_of_two().max(1) as u64;

        if let Some(mode) = copy_engine_mode {
            return self.step_pipelined_prefill(
                mode,
                advance,
                scratch_bank,
                tokens,
                coords,
                position,
                segments,
                collect_full_logits,
                None,
                t0,
            );
        }

        let class_key = (rows, segments);

        let all_ranks_have_class = self
            .ranks
            .iter()
            .all(|r| r.graphs.contains_key(&class_key));
        let admit_res = admit_row_class(
            &mut *self.ranks,
            class_key,
            all_ranks_have_class,
            |ranks| {
                for (r_idx, rank) in ranks.iter_mut().enumerate() {
                    rank.ensure_graphs(rows, segments)?;
                    if rank.bar.is_some() {
                        let adv_bindings = advance.bindings(r_idx);
                        rank.ensure_bar_row_class(rows, segments, &adv_bindings)?;
                    }
                }
                Ok(())
            },
            |ranks| validate_rank_ffn_symmetry(ranks, class_key),
            |ranks, key| {
                for rank in ranks.iter_mut() {
                    rank.graphs.remove(&key);
                }
            },
        );
        if let Err(e) = admit_res {
            let seq_back = self.mesh_state.abort(advance);
            return Err((seq_back, e));
        }
        let t1 = Instant::now();

        let (has_attention, has_recurrent, has_streamed_bank, has_ngram, num_barriers) = {
            let g0 = self.ranks[0].graphs.get(&class_key).expect("graphs ensured");
            let barriers: usize = g0
                .layers
                .iter()
                .map(|l| {
                    usize::from(l.mixer.is_attention())
                        + usize::from(l.ffn.as_ref().is_some_and(ShardedFfnGraph::sharded))
                })
                .sum();
            (
                g0.has_attention,
                g0.has_recurrent,
                self.has_any_streamed_bank || g0.has_streamed_bank,
                g0.has_ngram,
                barriers,
            )
        };

        let use_whole_step = self.uses_whole_step_graph() && !has_streamed_bank && !has_ngram;

        // If any rank had deferred Tier-0 commitments at the previous boundary,
        // settle and reconcile before the next streamed decode route reads
        // `MeshExpertBank`.
        if has_streamed_bank
            && self.mesh_bank.as_ref().is_some_and(|mb| {
                mb.lock()
                    .expect("MeshExpertBank lock poisoned")
                    .has_pending_resync()
            })
        {
            if let Err(e) = self.sync_mesh_bank_tier0_from_ranks() {
                let seq_back = self.mesh_state.abort(advance);
                return Err((seq_back, format!("pre-step Tier-0 resync failed: {e}")));
            }
        }

        // Collect per-rank raw CUDA compute stream handles (used for async
        // VRAM control uploads on the whole-step path and stream collectives on
        // the fallback path).
        let mut streams: Vec<*mut std::ffi::c_void> = Vec::with_capacity(p);
        for rank in self.ranks.iter() {
            let Some(raw) = rank.device.cuda_compute_stream_raw() else {
                let seq_back = self.mesh_state.abort(advance);
                return Err((seq_back, format!("rank {} is not a CUDA device", rank.rank)));
            };
            streams.push(raw);
        }

        // Prepare the whole-step gate BEFORE enqueuing any async control
        // uploads so a quarantined slot fails immediately without touching any
        // GPU stream.
        let wire_precision = self.device_group.collectives().wire_precision();
        let whole_gate = if use_whole_step {
            match self.device_group.collectives_mut().prepare_whole_step(
                num_barriers,
                elem_count * wire_precision.wire_bytes_per_elem(),
            ) {
                Ok(gate) => Some(gate),
                Err(e) => {
                    let seq_back = self.mesh_state.abort(advance);
                    return Err((seq_back, format!("prepare whole-step gate: {e}")));
                }
            }
        } else {
            None
        };

        // 3. Upload per-step dynamic control buffers using each rank's and each
        //    attention domain's actual `visible_ranges(domain, from)` and
        //    `destinations` from `advance` (so interleaved multi-sequence KV
        //    reservations remain 100% isolated on both decode and prefill).
        let upload_res: Result<(), String> = (|| {
            let coord_bytes: Vec<u8> = if has_attention {
                if let Some(explicit) = coords {
                    explicit
                        .iter()
                        .flat_map(|c| [c[0], c[1], c[2], 0i32])
                        .flat_map(i32::to_le_bytes)
                        .collect()
                } else {
                    (0..tokens.len())
                        .flat_map(|i| {
                            let pos = (position + i) as i32;
                            [pos, pos, pos, 0i32]
                        })
                        .flat_map(i32::to_le_bytes)
                        .collect()
                }
            } else {
                Vec::new()
            };
            let segments_usize = segments as usize;

            // Pre-wake persistent launch workers BEFORE host control uploads so
            // their OS futex wakeup overlaps with `host_upload` (~150us).
            if use_whole_step {
                if let Some(pool) = &self.launch_pool {
                    pool.pre_wake();
                }
            }

            // Build per-rank control payloads first so whole-step async staging
            // can size `control_stage` ONCE upfront across ALL ranks before any
            // rank's `cuMemcpyHtoDAsync` is issued (zero mid-flight realloc).
            struct RankControlPayload {
                domain_payloads: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)>,
                stop_bytes: [u8; 4],
                prev_bank_bytes: [u8; 4],
                prev_tape_bytes: [u8; 4],
                next_bank_bytes: [u8; 4],
            }
            let mut per_rank_payloads: Vec<RankControlPayload> = Vec::with_capacity(p);
            for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                let mapped = rank
                    .resident
                    .embedding
                    .table()
                    .indices(tokens)
                    .map_err(|e| format!("map embedding tokens: {e}"))?;
                let token_bytes: Vec<u8> = mapped
                    .iter()
                    .flat_map(|&tok| [tok, 0i32])
                    .flat_map(i32::to_le_bytes)
                    .collect();
                let rank_adv = advance.rank(r_idx).expect("rank in bounds");
                let adv_bindings = advance.bindings(r_idx);
                let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                g.entry
                    .slot
                    .write_input(&g.entry.tokens_port, &token_bytes)
                    .map_err(|e| format!("write entry tokens: {e}"))?;
                if let Some(kt_port) = &g.entry.kept_tokens_port {
                    let pair_bytes: Vec<u8> = tokens
                        .iter()
                        .flat_map(|&t| [t, 0i32])
                        .flat_map(i32::to_le_bytes)
                        .collect();
                    g.entry
                        .slot
                        .write_input(kt_port, &pair_bytes)
                        .map_err(|e| format!("write entry kept_tokens: {e}"))?;
                }

                // Build exact per-domain (destinations, visible, fresh) buffers for this rank.
                let mut domain_payloads: Vec<(Vec<u8>, Vec<u8>, Vec<u8>)> =
                    Vec::with_capacity(if has_attention { g.domain_controls.len() } else { 0 });
                if has_attention {
                    for dom_ctrl in &g.domain_controls {
                        let domain = dom_ctrl.domain;
                        let dest_rows = adv_bindings
                            .destinations
                            .get(domain.0)
                            .ok_or_else(|| format!("missing history domain {} destinations", domain.0))?;
                        if dest_rows.len() != tokens.len() {
                            return Err(format!(
                                "rank {r_idx} domain {} destination count {} != token count {}",
                                domain.0,
                                dest_rows.len(),
                                tokens.len()
                            ));
                        }
                        let kind = self.mesh_state.history_domain_kind(domain);
                        let (dest_bytes, visible_bytes, fresh_bytes) =
                            encode_attention_domain_controls(
                                |from| rank_adv.visible_ranges(domain, from),
                                kind,
                                dest_rows,
                                position,
                                0,
                                tokens.len(),
                                segments_usize,
                            )?;
                        domain_payloads.push((dest_bytes, visible_bytes, fresh_bytes));
                    }
                }
                per_rank_payloads.push(RankControlPayload {
                    domain_payloads,
                    stop_bytes: (adv_bindings.stop as i32).to_le_bytes(),
                    prev_bank_bytes: (adv_bindings.previous_bank as i32).to_le_bytes(),
                    prev_tape_bytes: (adv_bindings.previous_tape as i32).to_le_bytes(),
                    next_bank_bytes: (adv_bindings.following_bank as i32).to_le_bytes(),
                });
            }

            let raw_token_bytes: Vec<u8> = tokens
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect();
            if use_whole_step {
                let gate_ref = whole_gate.as_ref().expect("whole_gate prepared");
                let mut all_writes: Vec<Vec<(u64, &[u8])>> = Vec::with_capacity(p);
                let mut max_rank_stage_bytes = 0usize;
                for (r_idx, payload) in per_rank_payloads.iter().enumerate() {
                    let g = self.ranks[r_idx].graphs.get(&class_key).expect("graphs ensured");
                    let mut writes: Vec<(u64, &[u8])> =
                        Vec::with_capacity(6 + payload.domain_payloads.len() * 3);
                    writes.push((g.tokens_buf.device_address(), &raw_token_bytes));
                    if has_attention {
                        writes.push((g.coords_buf.device_address(), &coord_bytes));
                        for (dom_ctrl, (dest_b, vis_b, fresh_b)) in
                            g.domain_controls.iter().zip(&payload.domain_payloads)
                        {
                            writes.push((dom_ctrl.dests_buf.device_address(), dest_b));
                            writes.push((dom_ctrl.visible_buf.device_address(), vis_b));
                            writes.push((dom_ctrl.fresh_buf.device_address(), fresh_b));
                        }
                    }
                    if has_recurrent {
                        writes.push((g.stop_buf.device_address(), &payload.stop_bytes));
                        writes.push((g.prev_bank_buf.device_address(), &payload.prev_bank_bytes));
                        writes.push((g.prev_tape_buf.device_address(), &payload.prev_tape_bytes));
                        writes.push((g.next_bank_buf.device_address(), &payload.next_bank_bytes));
                    }
                    let rank_bytes =
                        seismic_collectives::CollectiveGroup::control_stage_required_bytes(&writes)
                            .map_err(|e| format!("compute control stage bytes: {e}"))?;
                    max_rank_stage_bytes = max_rank_stage_bytes.max(rank_bytes);
                    all_writes.push(writes);
                }
                self.device_group
                    .collectives_mut()
                    .ensure_control_stage_capacity(gate_ref, max_rank_stage_bytes)
                    .map_err(|e| format!("reserve control stage: {e}"))?;
                for (r_idx, writes) in all_writes.iter().enumerate() {
                    unsafe {
                        self.device_group
                            .collectives_mut()
                            .upload_controls_async(gate_ref, r_idx, streams[r_idx], writes)
                            .map_err(|e| format!("async upload controls rank {r_idx}: {e}"))?;
                    }
                }
            } else {
                for (r_idx, payload) in per_rank_payloads.iter().enumerate() {
                    let g = self.ranks[r_idx]
                        .graphs
                        .get_mut(&class_key)
                        .expect("graphs ensured");
                    g.tokens_buf
                        .write_from_host(&raw_token_bytes)
                        .map_err(|e| format!("upload tokens_buf: {e}"))?;
                    if has_attention {
                        g.coords_buf
                            .write_from_host(&coord_bytes)
                            .map_err(|e| format!("write coords: {e}"))?;
                        for (dom_ctrl, (dest_b, vis_b, fresh_b)) in
                            g.domain_controls.iter_mut().zip(&payload.domain_payloads)
                        {
                            dom_ctrl
                                .dests_buf
                                .write_from_host(dest_b)
                                .map_err(|e| format!("write dests: {e}"))?;
                            dom_ctrl
                                .visible_buf
                                .write_from_host(vis_b)
                                .map_err(|e| format!("write visible: {e}"))?;
                            dom_ctrl
                                .fresh_buf
                                .write_from_host(fresh_b)
                                .map_err(|e| format!("write fresh: {e}"))?;
                        }
                    }
                    if has_recurrent {
                        g.stop_buf
                            .write_from_host(&payload.stop_bytes)
                            .map_err(|e| format!("write stop: {e}"))?;
                        g.prev_bank_buf
                            .write_from_host(&payload.prev_bank_bytes)
                            .map_err(|e| format!("write prev_bank: {e}"))?;
                        g.prev_tape_buf
                            .write_from_host(&payload.prev_tape_bytes)
                            .map_err(|e| format!("write prev_tape: {e}"))?;
                        g.next_bank_buf
                            .write_from_host(&payload.next_bank_bytes)
                            .map_err(|e| format!("write next_bank: {e}"))?;
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = upload_res {
            if let Some(gate) = whole_gate {
                // Explicitly drain every rank stream that already had an async
                // H2D copy submitted before releasing or quarantining the slot.
                let already_drained = vec![false; p];
                let all_drained_ok = self
                    .device_group
                    .collectives_mut()
                    .drain_issued_control_uploads(&gate, &already_drained)
                    .is_ok();
                let _ = self
                    .device_group
                    .collectives_mut()
                    .finish_whole_step(gate, all_drained_ok);
                if !all_drained_ok {
                    // Retain destination control buffers + entry upload slot +
                    // compiled descriptors + GraphHold across Drop so no
                    // in-flight DMA can touch freed memory.
                    self.quarantine_row_class(class_key);
                }
            }
            let seq_back = self.mesh_state.abort(advance);
            return Err((seq_back, e));
        }
        let t_upload_end = Instant::now();

        let mut residual_tensors: Vec<Tensor> = Vec::with_capacity(p);
        let mut residual_ptrs: Vec<u64> = Vec::with_capacity(p);
        let mut argmax_participated: Vec<bool> = vec![false; p];

        let (logit_tensors, t_queue_end, t2, t3) = if use_whole_step {
            // =================================================================
            // WHOLE-STEP `DirectGraph` PATH: 1 `cuGraphLaunch` per rank per step
            // with embedded `start_gate`, inline `AllReduce+AddResidual`, and
            // inline `argmax_f32`.
            //
            // On steady-state cache hit (matching `WholeStepCacheKey` across
            // all ranks), skips `NativeGraphSequence` construction, binding
            // resolution, and output-slot recycling completely and launches the
            // immutable `CompiledWholeStep` descriptors in parallel.
            // =================================================================
            let whole_gate = whole_gate.expect("whole_gate prepared when use_whole_step");

            // Compute each rank's replay cache key and check cache hits.
            let mut keys: Vec<WholeStepCacheKey> = Vec::with_capacity(p);
            let mut hit_mask: Vec<bool> = Vec::with_capacity(p);
            for (r_idx, rank) in self.ranks.iter().enumerate() {
                let adv_bindings = advance.bindings(r_idx);
                let addrs = self
                    .device_group
                    .collectives()
                    .whole_step_addrs(r_idx)
                    .expect("whole_step_addrs available after prepare_whole_step");
                let key = WholeStepCacheKey {
                    collect_full_logits,
                    wire_precision,
                    kv_plane_addrs: adv_bindings
                        .history
                        .iter()
                        .map(|plane| plane.buffer.device_address())
                        .collect(),
                    rec_arena_addrs: adv_bindings
                        .recurrent
                        .iter()
                        .map(|t| t.device_address())
                        .collect(),
                    whole_step_addrs: addrs,
                };
                let g = rank.graphs.get(&class_key).expect("graphs ensured");
                let is_hit = self.fail_next_after_outputs_take.is_none()
                    && g.compiled_whole_step
                        .as_ref()
                        .is_some_and(|cached| cached.key == key);
                if g.readout.is_some() {
                    argmax_participated[r_idx] = true;
                }
                keys.push(key);
                hit_mask.push(is_hit);
            }

            // Build & compile any missed ranks independently; cache hits do zero work here.
            let mut fallback_seqs: Vec<Option<NativeGraphSequence>> = (0..p).map(|_| None).collect();
            let mut fallback_logits: Vec<Option<Tensor>> = (0..p).map(|_| None).collect();

            if hit_mask.iter().any(|&h| !h) {
                let compile_res: Result<(), String> = (|| {
                    for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                        if hit_mask[r_idx] {
                            continue;
                        }
                        {
                            let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                            if g.compiled_whole_step.take().is_some() {
                                recycle_row_class_graphs(g)?;
                            }
                        }

                        let mut seq = rank.device.native_sequence(NativeQueue::Compute);
                        let start_op = self
                            .device_group
                            .collectives()
                            .start_gate_wait_op(r_idx)
                            .map_err(|e| format!("rank {r_idx} start_gate op: {e}"))?;
                        // SAFETY: `start_op` targets `whole_step.start_gate` in
                        // `r_idx`'s context, retained across Drop on quarantine.
                        unsafe { seq.push_cuda_external_op(start_op) };

                        let adv_bindings = advance.bindings(r_idx);
                        let layer_states_bar = if rank.bar.is_some() {
                            Some(rank.extract_bar_layer_states(&adv_bindings)?)
                        } else {
                            None
                        };
                        let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");

                        // Entry graph.
                        let entry_bindings = g.entry.bound.bindings();
                        let entry_slot = g.entry.outputs.take().expect("entry outputs available");
                        if self.fail_next_after_outputs_take == Some(r_idx) {
                            self.fail_next_after_outputs_take = None;
                            drop(entry_slot);
                            return Err(format!(
                                "simulated failure after entry.outputs.take() on rank {r_idx}"
                            ));
                        }
                        let entry_out = g
                            .entry
                            .slot
                            .attach(entry_bindings, entry_slot)
                            .map_err(|e| format!("attach entry: {e}"))?
                            .queue(&mut seq)
                            .map_err(|e| format!("queue entry: {e}"))?;
                        let mut residual_t = entry_out
                            .exported(&g.entry.hidden_out)
                            .ok_or("entry graph did not export hidden")?;
                        let mut residual_ptr = residual_t.device_address();
                        let mut pre_t: Option<Tensor> = None;
                        g.entry.outputs = Some(entry_out);

                        let mut barrier_idx = 0usize;

                        if let Some(bar_rc) = &mut g.bar_row_class {
                            let layer_states = layer_states_bar.as_ref().expect("bar layer states");
                            // BAR Entry: write embedded hidden into `sources_buf[0]`.
                            {
                                let mut b = bar_rc.family.entry.bound.bindings();
                                b.set(&rank.charges, &bar_rc.family.entry.entry_hidden, &residual_t)
                                    .map_err(|e| format!("bar entry hidden: {e}"))?;
                                b.set(
                                    &rank.charges,
                                    &bar_rc.family.entry.sources_buf,
                                    &bar_rc.family.bufs.sources_buf,
                                )
                                .map_err(|e| format!("bar entry sources: {e}"))?;
                                let os = bar_rc.entry_outputs.take().expect("bar entry outputs");
                                let out = bar_rc
                                    .entry_slot
                                    .attach(b, os)
                                    .map_err(|e| format!("attach bar entry: {e}"))?
                                    .queue(&mut seq)
                                    .map_err(|e| format!("queue bar entry: {e}"))?;
                                bar_rc.entry_outputs = Some(out);
                            }
                            let attn_red_ptr = bar_rc.family.attn_reduced_buf.device_address();
                            let ffn_red_ptr = bar_rc.family.bufs.ffn_out_buf.device_address();
                            for layer_idx in 0..num_layers {
                                let ls = &layer_states[layer_idx];
                                let dom_idx = rank
                                    .state_plan
                                    .target_state()
                                    .layer_history(LayerRef::Target(layer_idx as u32))
                                    .map(|lh| lh.domain.0)
                                    .unwrap_or(0);
                                let dom_ctrl = &g.domain_controls[dom_idx];
                                let (attn_part, attn_post) = &bar_rc.family.blocks[layer_idx];
                                let (s1, o1, s2, o2) = &mut bar_rc.block_slots[layer_idx];
                                // 1. BAR Attention partial graph.
                                let attn_partial_ptr = {
                                    let mut b = attn_part.bound.bindings();
                                    b.set(
                                        &rank.charges,
                                        &attn_part.sources_buf,
                                        &bar_rc.family.bufs.sources_buf,
                                    )
                                    .map_err(|e| format!("bar attn sources: {e}"))?;
                                    if let (Some(p), Some(t)) =
                                        (&attn_part.bank_buf, &bar_rc.family.bufs.bank_buf)
                                    {
                                        b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                                    }
                                    if let (Some(p), Some(t)) =
                                        (&attn_part.cp_msgs_buf, &bar_rc.family.bufs.cp_msgs_buf)
                                    {
                                        b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                                    }
                                    if let (Some(p), Some(t)) = (
                                        &attn_part.prelude_partial,
                                        &bar_rc.family.bufs.prelude_partial,
                                    ) {
                                        b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_part.prev_ffn_out_buf {
                                        b.set(&rank.charges, p, &bar_rc.family.bufs.ffn_out_buf)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_part.prev_ffn_post_conv_window {
                                        let prev_w = layer_states[layer_idx - 1]
                                            .ffn_post_conv_window
                                            .as_ref()
                                            .ok_or("missing prev_ffn_post_conv_window")?;
                                        b.set(&rank.charges, p, prev_w)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    b.set(&rank.charges, &attn_part.coords, &g.coords_buf)
                                        .map_err(|e| e.to_string())?;
                                    b.set(&rank.charges, &attn_part.visible, &dom_ctrl.visible_buf)
                                        .map_err(|e| e.to_string())?;
                                    b.set(&rank.charges, &attn_part.fresh, &dom_ctrl.fresh_buf)
                                        .map_err(|e| e.to_string())?;
                                    b.set(
                                        &rank.charges,
                                        &attn_part.destinations,
                                        &dom_ctrl.dests_buf,
                                    )
                                    .map_err(|e| e.to_string())?;
                                    b.set(&rank.charges, &attn_part.history_key, &ls.history_key)
                                        .map_err(|e| e.to_string())?;
                                    b.set(
                                        &rank.charges,
                                        &attn_part.history_value,
                                        &ls.history_value,
                                    )
                                    .map_err(|e| e.to_string())?;
                                    if let (Some(p), Some(t)) =
                                        (&attn_part.key_conv_window, &ls.key_conv_window)
                                    {
                                        b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                                    }
                                    if let (Some(p), Some(t)) =
                                        (&attn_part.value_conv_window, &ls.value_conv_window)
                                    {
                                        b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_part.conv_segments {
                                        b.set(&rank.charges, p, &g._segments_buf)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_part.conv_stop {
                                        b.set(&rank.charges, p, &g.stop_buf)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_part.conv_prev_bank {
                                        b.set(&rank.charges, p, &g.prev_bank_buf)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_part.conv_prev_tape {
                                        b.set(&rank.charges, p, &g.prev_tape_buf)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_part.conv_next_bank {
                                        b.set(&rank.charges, p, &g.next_bank_buf)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    let os = o1.take().expect("bar attn_part outputs");
                                    let out = s1
                                        .attach(b, os)
                                        .map_err(|e| format!("attach bar attn {layer_idx}: {e}"))?
                                        .queue(&mut seq)
                                        .map_err(|e| format!("queue bar attn {layer_idx}: {e}"))?;
                                    let part_t = out
                                        .exported(
                                            attn_part
                                                .attn_partial_out
                                                .as_ref()
                                                .expect("sharded bar attn exports partial"),
                                        )
                                        .ok_or("bar attn did not export partial")?;
                                    let ptr = part_t.device_address();
                                    *o1 = Some(out);
                                    ptr
                                };
                                // 2. AllReduce(attn_partial -> attn_reduced_buf).
                                let ops = self
                                    .device_group
                                    .collectives()
                                    .barrier_all_reduce_add_residual_ops(
                                        r_idx,
                                        barrier_idx,
                                        elem_count,
                                        attn_partial_ptr,
                                        attn_red_ptr,
                                    )
                                    .map_err(|e| {
                                        format!("bar layer {layer_idx} attn barrier: {e}")
                                    })?;
                                for op in ops {
                                    unsafe { seq.push_cuda_external_op(op) };
                                }
                                barrier_idx += 1;
                                // 3. BAR post-AllReduce conv + commit + FFN mix.
                                {
                                    let mut b = attn_post.bound.bindings();
                                    b.set(
                                        &rank.charges,
                                        &attn_post.sources_buf,
                                        &bar_rc.family.bufs.sources_buf,
                                    )
                                    .map_err(|e| e.to_string())?;
                                    b.set(
                                        &rank.charges,
                                        &attn_post.attn_reduced_buf,
                                        &bar_rc.family.attn_reduced_buf,
                                    )
                                    .map_err(|e| e.to_string())?;
                                    if let (Some(p), Some(t)) =
                                        (&attn_post.bank_buf, &bar_rc.family.bufs.bank_buf)
                                    {
                                        b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                                    }
                                    if let (Some(p), Some(t)) =
                                        (&attn_post.cp_msgs_buf, &bar_rc.family.bufs.cp_msgs_buf)
                                    {
                                        b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                                    }
                                    if let (Some(p), Some(t)) = (
                                        &attn_post.attn_post_conv_window,
                                        &ls.attn_post_conv_window,
                                    ) {
                                        b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_post.conv_segments {
                                        b.set(&rank.charges, p, &g._segments_buf)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_post.conv_stop {
                                        b.set(&rank.charges, p, &g.stop_buf)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_post.conv_prev_bank {
                                        b.set(&rank.charges, p, &g.prev_bank_buf)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_post.conv_prev_tape {
                                        b.set(&rank.charges, p, &g.prev_tape_buf)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_post.conv_next_bank {
                                        b.set(&rank.charges, p, &g.next_bank_buf)
                                            .map_err(|e| e.to_string())?;
                                    }
                                    if let Some(p) = &attn_post.ffn_in_buf {
                                        let t = if attn_post.ffn_in_is_3d {
                                            &bar_rc.family.bufs.ffn_in_3d
                                        } else {
                                            &bar_rc.family.bufs.ffn_in_buf
                                        };
                                        b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                                    }
                                    let os = o2.take().expect("bar attn_post outputs");
                                    let out = s2
                                        .attach(b, os)
                                        .map_err(|e| {
                                            format!("attach bar attn_post {layer_idx}: {e}")
                                        })?
                                        .queue(&mut seq)
                                        .map_err(|e| {
                                            format!("queue bar attn_post {layer_idx}: {e}")
                                        })?;
                                    *o2 = Some(out);
                                }
                                // 4. Sharded GeneralRouted FFN -> AllReduce into `ffn_out_buf`.
                                if let Some(ffn_g) = &mut g.layers[layer_idx].ffn {
                                    let ffn = ffn_g.as_whole_mut();
                                    let mut bindings = ffn.bound.bindings();
                                    bindings
                                        .set(
                                            &rank.charges,
                                            &ffn.hidden_in,
                                            &bar_rc.family.bufs.ffn_in_buf,
                                        )
                                        .map_err(|e| format!("bind bar ffn hidden: {e}"))?;
                                    let out_slot =
                                        ffn.outputs.take().expect("ffn outputs available");
                                    let out = ffn
                                        .slot
                                        .attach(bindings, out_slot)
                                        .map_err(|e| format!("attach bar ffn {layer_idx}: {e}"))?
                                        .queue(&mut seq)
                                        .map_err(|e| format!("queue bar ffn {layer_idx}: {e}"))?;
                                    let out_t = out
                                        .exported(&ffn.output)
                                        .ok_or("bar ffn graph did not export output")?;
                                    let p_ptr = out_t.device_address();
                                    ffn.outputs = Some(out);
                                    if ffn.sharded {
                                        let ops = self
                                            .device_group
                                            .collectives()
                                            .barrier_all_reduce_add_residual_ops(
                                                r_idx,
                                                barrier_idx,
                                                elem_count,
                                                p_ptr,
                                                ffn_red_ptr,
                                            )
                                            .map_err(|e| {
                                                format!("bar layer {layer_idx} ffn barrier: {e}")
                                            })?;
                                        for op in ops {
                                            unsafe { seq.push_cuda_external_op(op) };
                                        }
                                        barrier_idx += 1;
                                    } else {
                                        let _ = p_ptr;
                                    }
                                }
                            }
                            // BAR Exit: fold last FFN + ExitNorm::BlockAttention -> `exit_hidden_buf`.
                            {
                                let exit = &bar_rc.family.exit;
                                let mut b = exit.bound.bindings();
                                b.set(
                                    &rank.charges,
                                    &exit.sources_buf,
                                    &bar_rc.family.bufs.sources_buf,
                                )
                                .map_err(|e| e.to_string())?;
                                if let Some(p) = &exit.prev_ffn_out_buf {
                                    b.set(&rank.charges, p, &bar_rc.family.bufs.ffn_out_buf)
                                        .map_err(|e| e.to_string())?;
                                }
                                if let Some(p) = &exit.prev_ffn_post_conv_window {
                                    let last_w = layer_states
                                        .last()
                                        .and_then(|ls| ls.ffn_post_conv_window.as_ref())
                                        .ok_or("missing last ffn_post_conv_window")?;
                                    b.set(&rank.charges, p, last_w)
                                        .map_err(|e| e.to_string())?;
                                }
                                if let Some(p) = &exit.conv_segments {
                                    b.set(&rank.charges, p, &g._segments_buf)
                                        .map_err(|e| e.to_string())?;
                                }
                                if let Some(p) = &exit.conv_stop {
                                    b.set(&rank.charges, p, &g.stop_buf)
                                        .map_err(|e| e.to_string())?;
                                }
                                if let Some(p) = &exit.conv_prev_bank {
                                    b.set(&rank.charges, p, &g.prev_bank_buf)
                                        .map_err(|e| e.to_string())?;
                                }
                                if let Some(p) = &exit.conv_prev_tape {
                                    b.set(&rank.charges, p, &g.prev_tape_buf)
                                        .map_err(|e| e.to_string())?;
                                }
                                if let Some(p) = &exit.conv_next_bank {
                                    b.set(&rank.charges, p, &g.next_bank_buf)
                                        .map_err(|e| e.to_string())?;
                                }
                                b.set(
                                    &rank.charges,
                                    &exit.exit_hidden,
                                    &bar_rc.family.exit_hidden_buf,
                                )
                                .map_err(|e| e.to_string())?;
                                let os = bar_rc.exit_outputs.take().expect("bar exit outputs");
                                let out = bar_rc
                                    .exit_slot
                                    .attach(b, os)
                                    .map_err(|e| format!("attach bar exit: {e}"))?
                                    .queue(&mut seq)
                                    .map_err(|e| format!("queue bar exit: {e}"))?;
                                bar_rc.exit_outputs = Some(out);
                            }
                            residual_t = bar_rc
                                .family
                                .exit_hidden_buf
                                .reshape(&[rows, self.hidden])
                                .map_err(|e| e.to_string())?;
                        } else {
                            // Optional HyperConnections widen (`[M, H] -> [M, S * H]`).
                            if let Some(widen) = &mut g.hc_widen {
                                let mut b = widen.bound.bindings();
                                b.set(&rank.charges, &widen.hidden_in, &residual_t)
                                    .map_err(|e| format!("bind hc widen: {e}"))?;
                                let os = widen.outputs.take().expect("hc widen outputs");
                                let out = widen
                                    .slot
                                    .attach(b, os)
                                    .map_err(|e| format!("attach hc widen: {e}"))?
                                    .queue(&mut seq)
                                    .map_err(|e| format!("queue hc widen: {e}"))?;
                                residual_t = out
                                    .exported(&widen.streams_out)
                                    .ok_or("hc widen did not export streams")?;
                                residual_ptr = residual_t.device_address();
                                pre_t = widen.initial_pre.clone();
                                widen.outputs = Some(out);
                            }

                            let hc_red_ptr = g
                                .hc_reduced_buf
                                .as_ref()
                                .map(Tensor::device_address);

                            // All L layers with inline barrier ops.
                            for layer_idx in 0..num_layers {
                                let (partial_ptr, attn_join_t) = match &mut g.layers[layer_idx].mixer
                                {
                                    ShardedMixerGraph::Attention {
                                        block_index,
                                        plan: _,
                                        bound,
                                        slot,
                                        outputs,
                                        hidden_in,
                                        pre_in,
                                        planes,
                                        partial_out,
                                        join_out,
                                        pre_out,
                                        hc_join: _,
                                    } => {
                                        let mut bindings = bound.bindings();
                                        bindings
                                            .set(&rank.charges, hidden_in, &residual_t)
                                            .map_err(|e| format!("bind mixer hidden: {e}"))?;
                                        if let (Some(p_port), Some(p_val)) = (pre_in, &pre_t) {
                                            bindings
                                                .set(&rank.charges, p_port, p_val)
                                                .map_err(|e| format!("bind mixer pre: {e}"))?;
                                        }
                                        let target_layer = LayerRef::Target(*block_index as u32);
                                        let mut bound_planes = 0usize;
                                        for plane in adv_bindings
                                            .history
                                            .iter()
                                            .filter(|plane| plane.layer == target_layer)
                                        {
                                            let Some(port) = planes.get(bound_planes) else {
                                                return Err(format!(
                                                    "rank {r_idx} layer {layer_idx} excess KV planes"
                                                ));
                                            };
                                            bindings
                                                .set(&rank.charges, port, &plane.buffer)
                                                .map_err(|e| format!("bind KV plane: {e}"))?;
                                            bound_planes += 1;
                                        }
                                        if bound_planes != planes.len() {
                                            return Err(format!(
                                                "rank {r_idx} layer {layer_idx} KV plane count {bound_planes} != {}",
                                                planes.len()
                                            ));
                                        }
                                        let out_slot =
                                            outputs.take().expect("mixer outputs available");
                                        let out = slot
                                            .attach(bindings, out_slot)
                                            .map_err(|e| format!("attach mixer {layer_idx}: {e}"))?
                                            .queue(&mut seq)
                                            .map_err(|e| format!("queue mixer {layer_idx}: {e}"))?;
                                        let part_t = out
                                            .exported(partial_out)
                                            .ok_or("mixer graph did not export partial")?;
                                        let jt = join_out.as_ref().and_then(|j| out.exported(j));
                                        if let Some(p_out) = pre_out {
                                            pre_t = out.exported(p_out);
                                        }
                                        let ptr = part_t.device_address();
                                        *outputs = Some(out);
                                        (Some(ptr), jt)
                                    }
                                    ShardedMixerGraph::Recurrent {
                                        component_offset,
                                        plan: _,
                                        bound,
                                        slot,
                                        outputs,
                                        hidden_in,
                                        state_ports,
                                        hidden_out,
                                    } => {
                                        let mut bindings = bound.bindings();
                                        bindings
                                            .set(&rank.charges, hidden_in, &residual_t)
                                            .map_err(|e| format!("bind recurrent hidden: {e}"))?;
                                        let rec_arenas = adv_bindings
                                            .recurrent
                                            .get(*component_offset..*component_offset + 3)
                                            .ok_or_else(|| {
                                                format!(
                                                    "rank {r_idx} layer {layer_idx} missing recurrent arenas at offset {component_offset}"
                                                )
                                            })?;
                                        bindings
                                            .set(&rank.charges, &state_ports.window, &rec_arenas[0])
                                            .map_err(|e| format!("bind recurrent window: {e}"))?;
                                        bindings
                                            .set(&rank.charges, &state_ports.delta, &rec_arenas[1])
                                            .map_err(|e| format!("bind recurrent delta: {e}"))?;
                                        bindings
                                            .set(&rank.charges, &state_ports.tape, &rec_arenas[2])
                                            .map_err(|e| format!("bind recurrent tape: {e}"))?;
                                        let out_slot =
                                            outputs.take().expect("recurrent outputs available");
                                        let out = slot
                                            .attach(bindings, out_slot)
                                            .map_err(|e| {
                                                format!("attach recurrent {layer_idx}: {e}")
                                            })?
                                            .queue(&mut seq)
                                            .map_err(|e| {
                                                format!("queue recurrent {layer_idx}: {e}")
                                            })?;
                                        let next_res = out
                                            .exported(hidden_out)
                                            .ok_or("recurrent graph did not export hidden")?;
                                        residual_ptr = next_res.device_address();
                                        residual_t = next_res;
                                        *outputs = Some(out);
                                        (None, None)
                                    }
                                    ShardedMixerGraph::BlockAttention => (None, None),
                                };

                                if let Some(p_ptr) = partial_ptr {
                                    let dst_ptr = hc_red_ptr.unwrap_or(residual_ptr);
                                    let ops = self
                                        .device_group
                                        .collectives()
                                        .barrier_all_reduce_add_residual_ops(
                                            r_idx,
                                            barrier_idx,
                                            elem_count,
                                            p_ptr,
                                            dst_ptr,
                                        )
                                        .map_err(|e| {
                                            format!("layer {layer_idx} attn barrier ops: {e}")
                                        })?;
                                    for op in ops {
                                        unsafe { seq.push_cuda_external_op(op) };
                                    }
                                    barrier_idx += 1;
                                    if let ShardedMixerGraph::Attention {
                                        hc_join: Some(join_g),
                                        ..
                                    } = &mut g.layers[layer_idx].mixer
                                    {
                                        let jt = attn_join_t.as_ref().expect("attn join tensor");
                                        let mut b = join_g.bound.bindings();
                                        b.set(&rank.charges, &join_g.streams_in, &residual_t)
                                            .map_err(|e| format!("bind attn hc_join streams: {e}"))?;
                                        b.set(&rank.charges, &join_g.join_in, jt)
                                            .map_err(|e| format!("bind attn hc_join values: {e}"))?;
                                        let os = join_g.outputs.take().expect("hc_join outputs");
                                        let out = join_g
                                            .slot
                                            .attach(b, os)
                                            .map_err(|e| format!("attach attn hc_join: {e}"))?
                                            .queue(&mut seq)
                                            .map_err(|e| format!("queue attn hc_join: {e}"))?;
                                        residual_t = out
                                            .exported(&join_g.streams_out)
                                            .ok_or("attn hc_join did not export streams")?;
                                        residual_ptr = residual_t.device_address();
                                        join_g.outputs = Some(out);
                                    }
                                }

                                if let Some(ffn_g) = &mut g.layers[layer_idx].ffn {
                                    let ffn = ffn_g.as_whole_mut();
                                    let mut bindings = ffn.bound.bindings();
                                    bindings
                                        .set(&rank.charges, &ffn.hidden_in, &residual_t)
                                        .map_err(|e| format!("bind ffn hidden: {e}"))?;
                                    if let (Some(p_port), Some(p_val)) = (&ffn.pre_in, &pre_t) {
                                        bindings
                                            .set(&rank.charges, p_port, p_val)
                                            .map_err(|e| format!("bind ffn pre: {e}"))?;
                                    }
                                    let out_slot =
                                        ffn.outputs.take().expect("ffn outputs available");
                                    let out = ffn
                                        .slot
                                        .attach(bindings, out_slot)
                                        .map_err(|e| format!("attach ffn {layer_idx}: {e}"))?
                                        .queue(&mut seq)
                                        .map_err(|e| format!("queue ffn {layer_idx}: {e}"))?;
                                    let out_t = out
                                        .exported(&ffn.output)
                                        .ok_or("ffn graph did not export output")?;
                                    let ffn_join_t =
                                        ffn.join_out.as_ref().and_then(|j| out.exported(j));
                                    if let Some(p_out) = &ffn.pre_out {
                                        pre_t = out.exported(p_out);
                                    }
                                    let is_sharded = ffn.sharded;
                                    ffn.outputs = Some(out);

                                    if is_sharded {
                                        let p_ptr = out_t.device_address();
                                        let dst_ptr = hc_red_ptr.unwrap_or(residual_ptr);
                                        let ops = self
                                            .device_group
                                            .collectives()
                                            .barrier_all_reduce_add_residual_ops(
                                                r_idx,
                                                barrier_idx,
                                                elem_count,
                                                p_ptr,
                                                dst_ptr,
                                            )
                                            .map_err(|e| {
                                                format!("layer {layer_idx} ffn barrier ops: {e}")
                                            })?;
                                        for op in ops {
                                            unsafe { seq.push_cuda_external_op(op) };
                                        }
                                        barrier_idx += 1;
                                        if let Some(join_g) = &mut ffn.hc_join {
                                            let jt =
                                                ffn_join_t.as_ref().expect("ffn join tensor");
                                            let mut b = join_g.bound.bindings();
                                            b.set(&rank.charges, &join_g.streams_in, &residual_t)
                                                .map_err(|e| {
                                                    format!("bind ffn hc_join streams: {e}")
                                                })?;
                                            b.set(&rank.charges, &join_g.join_in, jt)
                                                .map_err(|e| {
                                                    format!("bind ffn hc_join values: {e}")
                                                })?;
                                            let os =
                                                join_g.outputs.take().expect("hc_join outputs");
                                            let out = join_g
                                                .slot
                                                .attach(b, os)
                                                .map_err(|e| format!("attach ffn hc_join: {e}"))?
                                                .queue(&mut seq)
                                                .map_err(|e| format!("queue ffn hc_join: {e}"))?;
                                            residual_t = out
                                                .exported(&join_g.streams_out)
                                                .ok_or("ffn hc_join did not export streams")?;
                                            residual_ptr = residual_t.device_address();
                                            join_g.outputs = Some(out);
                                        }
                                    } else {
                                        residual_t = out_t;
                                        residual_ptr = residual_t.device_address();
                                    }
                                }

                                if let Some(ng) = &mut g.layers[layer_idx].ngram {
                                    let mut b = ng.bound.bindings();
                                    b.set(&rank.charges, &ng.streams_in, &residual_t)
                                        .map_err(|e| format!("bind ngram streams: {e}"))?;
                                    for (i, port) in ng.bank_ports.iter().enumerate() {
                                        let arena = adv_bindings
                                            .recurrent
                                            .get(ng.component_offset + i)
                                            .ok_or_else(|| {
                                                format!("layer {layer_idx} missing ngram bank arena {i}")
                                            })?;
                                        b.set(&rank.charges, port, arena)
                                            .map_err(|e| format!("bind ngram bank {i}: {e}"))?;
                                    }
                                    let os = ng.outputs.take().expect("ngram outputs");
                                    let out = ng
                                        .slot
                                        .attach(b, os)
                                        .map_err(|e| format!("attach ngram {layer_idx}: {e}"))?
                                        .queue(&mut seq)
                                        .map_err(|e| format!("queue ngram {layer_idx}: {e}"))?;
                                    residual_t = out
                                        .exported(&ng.streams_out)
                                        .ok_or("ngram graph did not export streams")?;
                                    residual_ptr = residual_t.device_address();
                                    ng.outputs = Some(out);
                                }
                            }

                            // Optional HyperConnections exit collapse (`[M, S * H] -> [M, H]`).
                            if let Some(collapse) = &mut g.hc_collapse {
                                let mut b = collapse.bound.bindings();
                                b.set(&rank.charges, &collapse.streams_in, &residual_t)
                                    .map_err(|e| format!("bind hc collapse streams: {e}"))?;
                                if let (Some(p_port), Some(p_val)) = (&collapse.pre_in, &pre_t) {
                                    b.set(&rank.charges, p_port, p_val)
                                        .map_err(|e| format!("bind hc collapse pre: {e}"))?;
                                }
                                let os = collapse.outputs.take().expect("hc collapse outputs");
                                let out = collapse
                                    .slot
                                    .attach(b, os)
                                    .map_err(|e| format!("attach hc collapse: {e}"))?
                                    .queue(&mut seq)
                                    .map_err(|e| format!("queue hc collapse: {e}"))?;
                                residual_t = out
                                    .exported(&collapse.hidden_out)
                                    .ok_or("hc collapse did not export hidden")?;
                                collapse.outputs = Some(out);
                            }
                        }

                        // Readout + optional inline argmax.
                        let logit_t = if let Some(readout) = &mut g.readout {
                            let mut bindings = readout.bound.bindings();
                            bindings
                                .set(&rank.charges, &readout.hidden_in, &residual_t)
                                .map_err(|e| format!("bind readout hidden: {e}"))?;
                            let out_slot = readout.outputs.take().expect("readout outputs available");
                            let out = readout
                                .slot
                                .attach(bindings, out_slot)
                                .map_err(|e| format!("attach readout: {e}"))?
                                .queue(&mut seq)
                                .map_err(|e| format!("queue readout: {e}"))?;
                            let logits_t = out
                                .exported(&readout.logits_out)
                                .ok_or("readout graph did not export logits")?;
                            readout.outputs = Some(out);
                            if !collect_full_logits {
                                let argmax_op = self
                                    .device_group
                                    .collectives()
                                    .argmax_op(r_idx, logits_t.device_address(), rank.vocab_len as usize)
                                    .map_err(|e| format!("rank {r_idx} argmax op: {e}"))?;
                                // SAFETY: `argmax_op` targets `r_idx`'s live
                                // logits buffer and `argmax_stage`, retaining
                                // its PTX module via `Arc`.
                                unsafe { seq.push_cuda_external_op(argmax_op) };
                            }
                            Some(logits_t)
                        } else {
                            None
                        };

                        match seq.compile_whole_step(g.whole_step_hold.as_ref()) {
                            Ok(Ok(compiled)) => {
                                g.compiled_whole_step = Some(CachedWholeStep {
                                    key: keys[r_idx].clone(),
                                    compiled: std::sync::Arc::new(compiled),
                                    logit_tensor: logit_t,
                                    _residual_tensor: residual_t,
                                });
                            }
                            Ok(Err(uncompiled_seq)) => {
                                fallback_seqs[r_idx] = Some(uncompiled_seq);
                                fallback_logits[r_idx] = logit_t;
                                residual_tensors.push(residual_t);
                            }
                            Err(e) => {
                                return Err(format!("compile whole-step rank {r_idx}: {e}"));
                            }
                        }
                    }
                    Ok(())
                })();

                if let Err(e) = compile_res {
                    let already_drained = vec![false; p];
                    let all_drained_ok = self
                        .device_group
                        .collectives_mut()
                        .drain_issued_control_uploads(&whole_gate, &already_drained)
                        .is_ok();
                    let _ = self
                        .device_group
                        .collectives_mut()
                        .finish_whole_step(whole_gate, all_drained_ok);
                    if all_drained_ok {
                        drop(fallback_seqs);
                        drop(fallback_logits);
                        drop(residual_tensors);
                        let _ = self.recycle_or_discard_quiescent_row_class(class_key);
                    } else {
                        self.quarantine_row_class(class_key);
                        std::mem::forget(fallback_seqs);
                        std::mem::forget(fallback_logits);
                        std::mem::forget(residual_tensors);
                    }
                    let seq_back = self.mesh_state.abort(advance);
                    return Err((seq_back, e));
                }
            }

            // Launch all P whole-step graphs (P non-blocking `cuGraphLaunch`
            // calls total). On steady-state compiled hits, dispatch in parallel
            // across persistent parked worker threads (including injected
            // refusal discriminators so the actual `RankLaunchPool` path is
            // exercised end-to-end).
            let t_queue_end = Instant::now();
            let injected = self.fail_next_launch.take();
            let all_compiled = fallback_seqs.iter().all(|s| s.is_none());

            let outcomes: Vec<RankLaunchOutcome<NativeGraphCompletion>> =
                if all_compiled && self.launch_pool.is_some() {
                    let pool = self.launch_pool.as_ref().expect("launch_pool checked");
                    let jobs: Vec<RankLaunchJob<seismic::CompiledWholeStep>> = (0..p)
                        .map(|r_idx| {
                            if let Some((fail_rank, disp)) = injected {
                                if fail_rank == r_idx {
                                    return RankLaunchJob::InjectedFailure {
                                        disposition: disp,
                                        message: format!(
                                            "simulated {disp:?} launch refusal on rank {r_idx}"
                                        ),
                                    };
                                }
                            }
                            let compiled = std::sync::Arc::clone(
                                &self.ranks[r_idx]
                                    .graphs
                                    .get(&class_key)
                                    .expect("graphs ensured")
                                    .compiled_whole_step
                                    .as_ref()
                                    .expect("compiled whole-step present")
                                    .compiled,
                            );
                            RankLaunchJob::Execute(compiled)
                        })
                        .collect();
                    pool.launch_all(jobs)
                } else {
                    launch_ranks_sequential(p, injected, |r_idx| {
                        if let Some(mut seq) = fallback_seqs[r_idx].take() {
                            if let Some((fail_rank, after_ops)) =
                                self.fail_next_direct_after_external_ops
                            {
                                if fail_rank == r_idx {
                                    self.fail_next_direct_after_external_ops = None;
                                    seq.fail_direct_after_external_ops(after_ops);
                                }
                            }
                            match seq.submit() {
                                Ok(comp) => RankLaunchOutcome::Launched(comp),
                                Err(e) => match classify_launch_error(&e) {
                                    FailedRankDisposition::NotSubmitted => {
                                        RankLaunchOutcome::NotSubmitted(e.to_string())
                                    }
                                    FailedRankDisposition::Uncertain => {
                                        RankLaunchOutcome::Uncertain(e.to_string())
                                    }
                                },
                            }
                        } else {
                            let compiled = &self.ranks[r_idx]
                                .graphs
                                .get(&class_key)
                                .expect("graphs ensured")
                                .compiled_whole_step
                                .as_ref()
                                .expect("compiled whole-step present")
                                .compiled;
                            compiled.launch_rank()
                        }
                    })
                };

            let completions = match classify_launch_outcomes(outcomes) {
                LaunchBatchSummary::AllLaunched(completions) => completions,
                LaunchBatchSummary::PartialNotSubmitted {
                    launched,
                    not_submitted_ranks,
                    error,
                } => {
                    let _ = self.device_group.collectives_mut().abort_partial_launch_ranks(
                        &whole_gate,
                        &not_submitted_ranks,
                        FailedRankDisposition::NotSubmitted,
                    );
                    let mut ok = true;
                    let mut drained_ranks = vec![false; p];
                    for (r_idx, comp) in launched {
                        if comp.wait().is_ok() {
                            drained_ranks[r_idx] = true;
                        } else {
                            ok = false;
                        }
                    }
                    // Explicitly drain every unlaunched rank (every rank in
                    // `not_submitted_ranks`) that ALREADY had async control H2D
                    // copies submitted on its stream.
                    if self
                        .device_group
                        .collectives_mut()
                        .drain_issued_control_uploads(&whole_gate, &drained_ranks)
                        .is_err()
                    {
                        ok = false;
                    }
                    let _ = self
                        .device_group
                        .collectives_mut()
                        .finish_whole_step(whole_gate, ok);
                    if ok {
                        drop(fallback_seqs);
                        drop(fallback_logits);
                        drop(residual_tensors);
                        let _ = self.recycle_or_discard_quiescent_row_class(class_key);
                    } else {
                        self.quarantine_row_class(class_key);
                        std::mem::forget(fallback_seqs);
                        std::mem::forget(fallback_logits);
                        std::mem::forget(residual_tensors);
                    }
                    let seq_back = self.mesh_state.abort(advance);
                    return Err((seq_back, error));
                }
                LaunchBatchSummary::Uncertain { launched, error } => {
                    let _ = self.device_group.collectives_mut().abort_partial_launch_ranks(
                        &whole_gate,
                        &[],
                        FailedRankDisposition::Uncertain,
                    );
                    // Never hang waiting on a parked rank whose peer has
                    // uncertain launch status; keep completions/backings
                    // quarantined until process exit.
                    std::mem::forget(launched);
                    let _ = self
                        .device_group
                        .collectives_mut()
                        .finish_whole_step(whole_gate, false);
                    self.quarantine_row_class(class_key);
                    std::mem::forget(fallback_seqs);
                    std::mem::forget(fallback_logits);
                    std::mem::forget(residual_tensors);
                    let seq_back = self.mesh_state.abort(advance);
                    return Err((seq_back, error));
                }
            };

            // All P ranks submitted cleanly: release start_gate = 1!
            let _ = self
                .device_group
                .collectives()
                .commit_all_launched(&whole_gate);
            let t2 = Instant::now();

            let mut wait_err: Option<String> = None;
            for (_, comp) in completions {
                if let Err(e) = comp.wait() {
                    if wait_err.is_none() {
                        wait_err = Some(format!("GPU completion failed: {e}"));
                    }
                }
            }
            let all_drained_ok = wait_err.is_none();
            let _ = self
                .device_group
                .collectives_mut()
                .finish_whole_step(whole_gate, all_drained_ok);
            let t3 = Instant::now();

            if let Some(e) = wait_err {
                self.quarantine_row_class(class_key);
                std::mem::forget(fallback_logits);
                std::mem::forget(residual_tensors);
                let seq_back = self.mesh_state.abort(advance);
                return Err((seq_back, e));
            }
            (fallback_logits, t_queue_end, t2, t3)
        } else {
            // =================================================================
            // FALLBACK PATH (CudaEvent / DirectP2p / non-BatchMemOp):
            // Stream-fused per-barrier collectives.
            // =================================================================
            let mut completions: Vec<NativeGraphCompletion> =
                Vec::with_capacity(p * (2 * num_layers + 2));
            let mut accepted_dma_pass_fences: Vec<seismic::TransferSync> = Vec::new();
            let mut argmax_enqueued = false;
            let mut any_unfenced = false;
            let mut queued_ngram_reads = QueuedNGramReads::new();
            let mut bank_steps: Vec<Option<crate::experts::ExpertStep>> = Vec::with_capacity(p);
            let mut bank_servings: Vec<Option<crate::experts::ChainServing>> =
                Vec::with_capacity(p);
            if has_streamed_bank {
                let (step_route, launch_work) = bank_step_classification(rows as usize, launch_work);
                if step_route == crate::experts::StepRoute::Grouped {
                    self.streamed_grouped_steps += 1;
                }
                for rank in self.ranks.iter() {
                    if let Some(bank) = &rank.bank {
                        match bank.begin(
                            crate::programs::Chain::one(()),
                            |_| step_route,
                            |_| launch_work,
                        ) {
                            Ok((steps, _, serving)) => {
                                let (_, step) = steps.into_iter().next().expect("single step");
                                let step = prepare_mesh_bank_step(
                                    step,
                                    step_route,
                                    crate::operation::RequestId(advance.request_id()),
                                    position,
                                    tokens,
                                );
                                bank_steps.push(Some(step));
                                bank_servings.push(Some(serving));
                            }
                            Err((e, _)) => {
                                for step in bank_steps.into_iter().flatten() {
                                    let _ = step.refuse();
                                }
                                let seq_back = self.mesh_state.abort(advance);
                                return Err((seq_back, format!("rank {} bank.begin: {e}", rank.rank)));
                            }
                        }
                    } else {
                        bank_steps.push(None);
                        bank_servings.push(None);
                    }
                }
            } else {
                bank_steps.resize_with(p, || None);
                bank_servings.resize_with(p, || None);
            }
            let ngram_preceding: Vec<u64> = if has_ngram && position > 0 {
                advance.recent_ngram_tokens(self.ngram_max_context).to_vec()
            } else {
                Vec::new()
            };
            let ngram_toks_u64: Vec<u64> = if has_ngram {
                tokens.iter().map(|&t| t as u64).collect()
            } else {
                Vec::new()
            };

            let flush_sequences = |pending: &mut [Option<NativeGraphSequence>],
                                   pending_ngram_indices: &mut [Vec<usize>],
                                   completions: &mut Vec<NativeGraphCompletion>,
                                   queued_ngram_reads: &mut QueuedNGramReads,
                                   any_unfenced: &mut bool|
             -> Result<(), String> {
                for (r_idx, seq_opt) in pending.iter_mut().enumerate() {
                    let seq_ngrams = std::mem::take(&mut pending_ngram_indices[r_idx]);
                    if let Some(seq) = seq_opt.take() {
                        if !seq.is_empty() {
                            match seq.submit() {
                                Ok(comp) => {
                                    queued_ngram_reads.mark_issued(&seq_ngrams);
                                    completions.push(comp);
                                }
                                Err(e) => {
                                    if matches!(
                                        classify_launch_error(&e),
                                        FailedRankDisposition::Uncertain
                                    ) {
                                        *any_unfenced = true;
                                        queued_ngram_reads.mark_uncertain(&seq_ngrams);
                                    }
                                    return Err(format!("submit sequence: {e}"));
                                }
                            }
                        }
                    }
                }
                Ok(())
            };

            let mut step_result = (|| -> Result<Vec<Option<Tensor>>, String> {
                let mut pending: Vec<Option<NativeGraphSequence>> = self
                    .ranks
                    .iter()
                    .map(|r| Some(r.device.native_sequence(NativeQueue::Compute)))
                    .collect();
                let mut pending_ngram_indices: Vec<Vec<usize>> = vec![Vec::new(); p];

                let mut pre_tensors: Vec<Option<Tensor>> = vec![None; p];
                let mut bar_layer_states_all: Vec<Option<Vec<BlockAttnResLayerState>>> =
                    Vec::with_capacity(p);
                for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                    let adv_bindings = advance.bindings(r_idx);
                    if rank.bar.is_some() {
                        bar_layer_states_all.push(Some(rank.extract_bar_layer_states(&adv_bindings)?));
                    } else {
                        bar_layer_states_all.push(None);
                    }
                    let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                    let bindings = g.entry.bound.bindings();
                    let out_slot = g.entry.outputs.take().expect("entry outputs available");
                    if self.fail_next_after_outputs_take == Some(r_idx) {
                        self.fail_next_after_outputs_take = None;
                        drop(out_slot);
                        return Err(format!(
                            "simulated failure after entry.outputs.take() on rank {r_idx}"
                        ));
                    }
                    let seq = pending[r_idx]
                        .get_or_insert_with(|| rank.device.native_sequence(NativeQueue::Compute));
                    let out = g
                        .entry
                        .slot
                        .attach(bindings, out_slot)
                        .map_err(|e| format!("attach entry: {e}"))?
                        .queue(seq)
                        .map_err(|e| format!("queue entry: {e}"))?;
                    let mut res_t = out
                        .exported(&g.entry.hidden_out)
                        .ok_or("entry graph did not export hidden")?;
                    g.entry.outputs = Some(out);
                    if let Some(widen) = &mut g.hc_widen {
                        let mut wb = widen.bound.bindings();
                        wb.set(&rank.charges, &widen.hidden_in, &res_t)
                            .map_err(|e| format!("bind hc widen: {e}"))?;
                        let wos = widen.outputs.take().expect("hc widen outputs");
                        let wout = widen
                            .slot
                            .attach(wb, wos)
                            .map_err(|e| format!("attach hc widen: {e}"))?
                            .queue(seq)
                            .map_err(|e| format!("queue hc widen: {e}"))?;
                        res_t = wout
                            .exported(&widen.streams_out)
                            .ok_or("hc widen did not export streams")?;
                        pre_tensors[r_idx] = widen.initial_pre.clone();
                        widen.outputs = Some(wout);
                    }
                    residual_ptrs.push(res_t.device_address());
                    residual_tensors.push(res_t);
                }

                let is_bar = self.ranks[0]
                    .graphs
                    .get(&class_key)
                    .expect("graphs ensured")
                    .bar_row_class
                    .is_some();
                let is_hc = self.ranks[0]
                    .graphs
                    .get(&class_key)
                    .expect("graphs ensured")
                    .hc_reduced_buf
                    .is_some();

                let mut partial_ptrs: Vec<u64> = vec![0; p];
                let mut hc_red_ptrs: Vec<u64> = if is_hc {
                    self.ranks
                        .iter()
                        .map(|r| {
                            r.graphs
                                .get(&class_key)
                                .expect("graphs ensured")
                                .hc_reduced_buf
                                .as_ref()
                                .expect("hc_reduced_buf")
                                .device_address()
                        })
                        .collect()
                } else {
                    Vec::new()
                };

                if is_bar {
                    // BAR Entry on all ranks.
                    for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                        let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                        let bar_rc = g.bar_row_class.as_mut().expect("bar_row_class");
                        let seq = pending[r_idx].get_or_insert_with(|| {
                            rank.device.native_sequence(NativeQueue::Compute)
                        });
                        let mut b = bar_rc.family.entry.bound.bindings();
                        b.set(
                            &rank.charges,
                            &bar_rc.family.entry.entry_hidden,
                            &residual_tensors[r_idx],
                        )
                        .map_err(|e| format!("bar entry hidden: {e}"))?;
                        b.set(
                            &rank.charges,
                            &bar_rc.family.entry.sources_buf,
                            &bar_rc.family.bufs.sources_buf,
                        )
                        .map_err(|e| format!("bar entry sources: {e}"))?;
                        let os = bar_rc.entry_outputs.take().expect("bar entry outputs");
                        let out = bar_rc
                            .entry_slot
                            .attach(b, os)
                            .map_err(|e| format!("attach bar entry: {e}"))?
                            .queue(seq)
                            .map_err(|e| format!("queue bar entry: {e}"))?;
                        bar_rc.entry_outputs = Some(out);
                    }
                    let attn_red_ptrs: Vec<u64> = self
                        .ranks
                        .iter()
                        .map(|r| {
                            r.graphs
                                .get(&class_key)
                                .expect("graphs ensured")
                                .bar_row_class
                                .as_ref()
                                .expect("bar")
                                .family
                                .attn_reduced_buf
                                .device_address()
                        })
                        .collect();
                    let ffn_red_ptrs: Vec<u64> = self
                        .ranks
                        .iter()
                        .map(|r| {
                            r.graphs
                                .get(&class_key)
                                .expect("graphs ensured")
                                .bar_row_class
                                .as_ref()
                                .expect("bar")
                                .family
                                .bufs
                                .ffn_out_buf
                                .device_address()
                        })
                        .collect();
                    for layer_idx in 0..num_layers {
                        for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                            let ls = &bar_layer_states_all[r_idx].as_ref().expect("bar ls")[layer_idx];
                            let dom_idx = rank
                                .state_plan
                                .target_state()
                                .layer_history(LayerRef::Target(layer_idx as u32))
                                .map(|lh| lh.domain.0)
                                .unwrap_or(0);
                            let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                            let dom_ctrl = &g.domain_controls[dom_idx];
                            let bar_rc = g.bar_row_class.as_mut().expect("bar");
                            let (attn_part, _) = &bar_rc.family.blocks[layer_idx];
                            let (s1, o1, _, _) = &mut bar_rc.block_slots[layer_idx];
                            let seq = pending[r_idx].get_or_insert_with(|| {
                                rank.device.native_sequence(NativeQueue::Compute)
                            });
                            let mut b = attn_part.bound.bindings();
                            b.set(
                                &rank.charges,
                                &attn_part.sources_buf,
                                &bar_rc.family.bufs.sources_buf,
                            )
                            .map_err(|e| e.to_string())?;
                            if let (Some(p), Some(t)) =
                                (&attn_part.bank_buf, &bar_rc.family.bufs.bank_buf)
                            {
                                b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                            }
                            if let (Some(p), Some(t)) =
                                (&attn_part.cp_msgs_buf, &bar_rc.family.bufs.cp_msgs_buf)
                            {
                                b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                            }
                            if let (Some(p), Some(t)) =
                                (&attn_part.prelude_partial, &bar_rc.family.bufs.prelude_partial)
                            {
                                b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_part.prev_ffn_out_buf {
                                b.set(&rank.charges, p, &bar_rc.family.bufs.ffn_out_buf)
                                    .map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_part.prev_ffn_post_conv_window {
                                let prev_w = bar_layer_states_all[r_idx].as_ref().expect("bar ls")
                                    [layer_idx - 1]
                                    .ffn_post_conv_window
                                    .as_ref()
                                    .ok_or("missing prev_ffn_post_conv_window")?;
                                b.set(&rank.charges, p, prev_w).map_err(|e| e.to_string())?;
                            }
                            b.set(&rank.charges, &attn_part.coords, &g.coords_buf)
                                .map_err(|e| e.to_string())?;
                            b.set(&rank.charges, &attn_part.visible, &dom_ctrl.visible_buf)
                                .map_err(|e| e.to_string())?;
                            b.set(&rank.charges, &attn_part.fresh, &dom_ctrl.fresh_buf)
                                .map_err(|e| e.to_string())?;
                            b.set(&rank.charges, &attn_part.destinations, &dom_ctrl.dests_buf)
                                .map_err(|e| e.to_string())?;
                            b.set(&rank.charges, &attn_part.history_key, &ls.history_key)
                                .map_err(|e| e.to_string())?;
                            b.set(&rank.charges, &attn_part.history_value, &ls.history_value)
                                .map_err(|e| e.to_string())?;
                            if let (Some(p), Some(t)) =
                                (&attn_part.key_conv_window, &ls.key_conv_window)
                            {
                                b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                            }
                            if let (Some(p), Some(t)) =
                                (&attn_part.value_conv_window, &ls.value_conv_window)
                            {
                                b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_part.conv_segments {
                                b.set(&rank.charges, p, &g._segments_buf)
                                    .map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_part.conv_stop {
                                b.set(&rank.charges, p, &g.stop_buf)
                                    .map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_part.conv_prev_bank {
                                b.set(&rank.charges, p, &g.prev_bank_buf)
                                    .map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_part.conv_prev_tape {
                                b.set(&rank.charges, p, &g.prev_tape_buf)
                                    .map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_part.conv_next_bank {
                                b.set(&rank.charges, p, &g.next_bank_buf)
                                    .map_err(|e| e.to_string())?;
                            }
                            let os = o1.take().expect("bar attn_part outputs");
                            let out = s1
                                .attach(b, os)
                                .map_err(|e| format!("attach bar attn {layer_idx}: {e}"))?
                                .queue(seq)
                                .map_err(|e| format!("queue bar attn {layer_idx}: {e}"))?;
                            let part_t = out
                                .exported(
                                    attn_part
                                        .attn_partial_out
                                        .as_ref()
                                        .expect("bar attn exports partial"),
                                )
                                .ok_or("bar attn did not export partial")?;
                            partial_ptrs[r_idx] = part_t.device_address();
                            *o1 = Some(out);
                        }
                        flush_sequences(&mut pending, &mut pending_ngram_indices, &mut completions, &mut queued_ngram_reads, &mut any_unfenced)?;
                        unsafe {
                            self.device_group
                                .collectives_mut()
                                .all_reduce_add_residual_on_streams(
                                    CollectiveDType::F32,
                                    elem_count,
                                    &partial_ptrs,
                                    &attn_red_ptrs,
                                    &streams,
                                )
                                .map_err(|e| format!("bar layer {layer_idx} attn AllReduce: {e}"))?;
                        }
                        let mut committed_flights: Vec<(usize, u64)> = Vec::new();
                        let (ffn_sharded, ffn_grouped) = {
                            let f = self.ranks[0]
                                .graphs
                                .get(&class_key)
                                .expect("graphs ensured")
                                .layers[layer_idx]
                                .ffn
                                .as_ref();
                            (
                                f.map(ShardedFfnGraph::sharded),
                                f.is_some_and(ShardedFfnGraph::is_grouped_streamed),
                            )
                        };
                        let mut bar_ffn_inputs: Vec<Tensor> = Vec::with_capacity(p);
                        for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                            let ls = &bar_layer_states_all[r_idx].as_ref().expect("bar ls")[layer_idx];
                            let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                            let bar_rc = g.bar_row_class.as_mut().expect("bar");
                            let (_, attn_post) = &bar_rc.family.blocks[layer_idx];
                            let (_, _, s2, o2) = &mut bar_rc.block_slots[layer_idx];
                            let seq = pending[r_idx].get_or_insert_with(|| {
                                rank.device.native_sequence(NativeQueue::Compute)
                            });
                            let mut b = attn_post.bound.bindings();
                            b.set(
                                &rank.charges,
                                &attn_post.sources_buf,
                                &bar_rc.family.bufs.sources_buf,
                            )
                            .map_err(|e| e.to_string())?;
                            b.set(
                                &rank.charges,
                                &attn_post.attn_reduced_buf,
                                &bar_rc.family.attn_reduced_buf,
                            )
                            .map_err(|e| e.to_string())?;
                            if let (Some(p), Some(t)) =
                                (&attn_post.bank_buf, &bar_rc.family.bufs.bank_buf)
                            {
                                b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                            }
                            if let (Some(p), Some(t)) =
                                (&attn_post.cp_msgs_buf, &bar_rc.family.bufs.cp_msgs_buf)
                            {
                                b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                            }
                            if let (Some(p), Some(t)) = (
                                &attn_post.attn_post_conv_window,
                                &ls.attn_post_conv_window,
                            ) {
                                b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_post.conv_segments {
                                b.set(&rank.charges, p, &g._segments_buf)
                                    .map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_post.conv_stop {
                                b.set(&rank.charges, p, &g.stop_buf)
                                    .map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_post.conv_prev_bank {
                                b.set(&rank.charges, p, &g.prev_bank_buf)
                                    .map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_post.conv_prev_tape {
                                b.set(&rank.charges, p, &g.prev_tape_buf)
                                    .map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_post.conv_next_bank {
                                b.set(&rank.charges, p, &g.next_bank_buf)
                                    .map_err(|e| e.to_string())?;
                            }
                            if let Some(p) = &attn_post.ffn_in_buf {
                                let t = if attn_post.ffn_in_is_3d {
                                    &bar_rc.family.bufs.ffn_in_3d
                                } else {
                                    &bar_rc.family.bufs.ffn_in_buf
                                };
                                b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                            }
                            let os = o2.take().expect("bar attn_post outputs");
                            let out = s2
                                .attach(b, os)
                                .map_err(|e| format!("attach bar attn_post {layer_idx}: {e}"))?
                                .queue(seq)
                                .map_err(|e| format!("queue bar attn_post {layer_idx}: {e}"))?;
                            *o2 = Some(out);
                            let ffn_in = bar_rc.family.bufs.ffn_in_buf.clone();
                            if ffn_grouped {
                                bar_ffn_inputs.push(ffn_in);
                            } else if let Some(ShardedFfnGraph::Whole(ffn)) =
                                &mut g.layers[layer_idx].ffn
                            {
                                let mut bindings = ffn.bound.bindings();
                                bindings
                                    .set(&rank.charges, &ffn.hidden_in, &ffn_in)
                                    .map_err(|e| format!("bind bar ffn hidden: {e}"))?;
                                if let (Some(bp), Some(bank)) = (&ffn.bank_ports, &rank.bank) {
                                    let step_seq = bank_steps[r_idx]
                                        .as_ref()
                                        .expect("bank step")
                                        .sequence();
                                    if let Some(gen) = bp.bind_step(
                                        &rank.charges,
                                        bank,
                                        &mut ffn.slot,
                                        &mut bindings,
                                        step_seq,
                                        rows,
                                        None,
                                    )? {
                                        committed_flights.push((r_idx, gen));
                                    }
                                }
                                let out_slot = ffn.outputs.take().expect("ffn outputs available");
                                let out = ffn
                                    .slot
                                    .attach(bindings, out_slot)
                                    .map_err(|e| format!("attach bar ffn {layer_idx}: {e}"))?
                                    .queue(seq)
                                    .map_err(|e| format!("queue bar ffn {layer_idx}: {e}"))?;
                                if let (Some(bp), Some(bank)) = (&ffn.bank_ports, &rank.bank) {
                                    let step_seq = bank_steps[r_idx]
                                        .as_ref()
                                        .expect("bank step")
                                        .sequence();
                                    bp.register_parks(bank, step_seq, None, &out)?;
                                }
                                let out_t = out
                                    .exported(&ffn.output)
                                    .ok_or("bar ffn graph did not export output")?;
                                partial_ptrs[r_idx] = out_t.device_address();
                                ffn.outputs = Some(out);
                            }
                        }
                        if ffn_grouped {
                            queue_grouped_streamed_ffn_layer(
                                &mut self.ranks,
                                class_key,
                                layer_idx,
                                rows,
                                &bar_ffn_inputs,
                                None,
                                None,
                                &mut partial_ptrs,
                                &bank_steps,
                                &bank_servings,
                                &mut pending,
                                &mut pending_ngram_indices,
                                &mut completions,
                                &mut accepted_dma_pass_fences,
                                &mut queued_ngram_reads,
                                &mut any_unfenced,
                            )?;
                        }
                        if ffn_sharded == Some(true) {
                            flush_sequences(&mut pending, &mut pending_ngram_indices, &mut completions, &mut queued_ngram_reads, &mut any_unfenced)?;
                            for &(r_idx, gen) in &committed_flights {
                                if let Some(bank) = &self.ranks[r_idx].bank {
                                    bank.commit_unified_decode_flight(gen);
                                }
                            }
                            unsafe {
                                self.device_group
                                    .collectives_mut()
                                    .all_reduce_add_residual_on_streams(
                                        CollectiveDType::F32,
                                        elem_count,
                                        &partial_ptrs,
                                        &ffn_red_ptrs,
                                        &streams,
                                    )
                                    .map_err(|e| {
                                        format!("bar layer {layer_idx} ffn AllReduce: {e}")
                                    })?;
                            }
                        }
                    }
                    // BAR Exit on all ranks.
                    for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                        let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                        let bar_rc = g.bar_row_class.as_mut().expect("bar");
                        let exit = &bar_rc.family.exit;
                        let seq = pending[r_idx].get_or_insert_with(|| {
                            rank.device.native_sequence(NativeQueue::Compute)
                        });
                        let mut b = exit.bound.bindings();
                        b.set(
                            &rank.charges,
                            &exit.sources_buf,
                            &bar_rc.family.bufs.sources_buf,
                        )
                        .map_err(|e| e.to_string())?;
                        if let Some(p) = &exit.prev_ffn_out_buf {
                            b.set(&rank.charges, p, &bar_rc.family.bufs.ffn_out_buf)
                                .map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.prev_ffn_post_conv_window {
                            let last_w = bar_layer_states_all[r_idx]
                                .as_ref()
                                .expect("bar ls")
                                .last()
                                .and_then(|ls| ls.ffn_post_conv_window.as_ref())
                                .ok_or("missing last ffn_post_conv_window")?;
                            b.set(&rank.charges, p, last_w).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.conv_segments {
                            b.set(&rank.charges, p, &g._segments_buf)
                                .map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.conv_stop {
                            b.set(&rank.charges, p, &g.stop_buf)
                                .map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.conv_prev_bank {
                            b.set(&rank.charges, p, &g.prev_bank_buf)
                                .map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.conv_prev_tape {
                            b.set(&rank.charges, p, &g.prev_tape_buf)
                                .map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.conv_next_bank {
                            b.set(&rank.charges, p, &g.next_bank_buf)
                                .map_err(|e| e.to_string())?;
                        }
                        b.set(
                            &rank.charges,
                            &exit.exit_hidden,
                            &bar_rc.family.exit_hidden_buf,
                        )
                        .map_err(|e| e.to_string())?;
                        let os = bar_rc.exit_outputs.take().expect("bar exit outputs");
                        let out = bar_rc
                            .exit_slot
                            .attach(b, os)
                            .map_err(|e| format!("attach bar exit: {e}"))?
                            .queue(seq)
                            .map_err(|e| format!("queue bar exit: {e}"))?;
                        bar_rc.exit_outputs = Some(out);
                        let res_t = bar_rc
                            .family
                            .exit_hidden_buf
                            .reshape(&[rows, self.hidden])
                            .map_err(|e| e.to_string())?;
                        residual_ptrs[r_idx] = res_t.device_address();
                        residual_tensors[r_idx] = res_t;
                    }
                } else {
                    for layer_idx in 0..num_layers {
                        let is_attention = self.ranks[0]
                            .graphs
                            .get(&class_key)
                            .expect("graphs ensured")
                            .layers[layer_idx]
                            .mixer
                            .is_attention();

                        let mut attn_joins: Vec<Option<Tensor>> = vec![None; p];
                        for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                            let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                            let adv_bindings = advance.bindings(r_idx);
                            let seq = pending[r_idx].get_or_insert_with(|| {
                                rank.device.native_sequence(NativeQueue::Compute)
                            });
                            match &mut g.layers[layer_idx].mixer {
                                ShardedMixerGraph::Attention {
                                    block_index,
                                    plan: _,
                                    bound,
                                    slot,
                                    outputs,
                                    hidden_in,
                                    pre_in,
                                    planes,
                                    partial_out,
                                    join_out,
                                    pre_out,
                                    hc_join: _,
                                } => {
                                    let mut bindings = bound.bindings();
                                    bindings
                                        .set(&rank.charges, hidden_in, &residual_tensors[r_idx])
                                        .map_err(|e| format!("bind mixer hidden: {e}"))?;
                                    if let (Some(p_port), Some(p_val)) =
                                        (pre_in, &pre_tensors[r_idx])
                                    {
                                        bindings
                                            .set(&rank.charges, p_port, p_val)
                                            .map_err(|e| format!("bind mixer pre: {e}"))?;
                                    }
                                    let target_layer = LayerRef::Target(*block_index as u32);
                                    let mut bound_planes = 0usize;
                                    for plane in adv_bindings
                                        .history
                                        .iter()
                                        .filter(|plane| plane.layer == target_layer)
                                    {
                                        let Some(port) = planes.get(bound_planes) else {
                                            return Err(format!(
                                                "rank {r_idx} layer {layer_idx} excess KV planes"
                                            ));
                                        };
                                        bindings
                                            .set(&rank.charges, port, &plane.buffer)
                                            .map_err(|e| format!("bind KV plane: {e}"))?;
                                        bound_planes += 1;
                                    }
                                    if bound_planes != planes.len() {
                                        return Err(format!(
                                            "rank {r_idx} layer {layer_idx} KV plane count {bound_planes} != {}",
                                            planes.len()
                                        ));
                                    }
                                    let out_slot =
                                        outputs.take().expect("mixer outputs available");
                                    let out = slot
                                        .attach(bindings, out_slot)
                                        .map_err(|e| format!("attach mixer {layer_idx}: {e}"))?
                                        .queue(seq)
                                        .map_err(|e| format!("queue mixer {layer_idx}: {e}"))?;
                                    let part_t = out
                                        .exported(partial_out)
                                        .ok_or("mixer graph did not export partial")?;
                                    attn_joins[r_idx] =
                                        join_out.as_ref().and_then(|j| out.exported(j));
                                    if let Some(p_out) = pre_out {
                                        pre_tensors[r_idx] = out.exported(p_out);
                                    }
                                    partial_ptrs[r_idx] = part_t.device_address();
                                    *outputs = Some(out);
                                }
                                ShardedMixerGraph::Recurrent {
                                    component_offset,
                                    plan: _,
                                    bound,
                                    slot,
                                    outputs,
                                    hidden_in,
                                    state_ports,
                                    hidden_out,
                                } => {
                                    let mut bindings = bound.bindings();
                                    bindings
                                        .set(&rank.charges, hidden_in, &residual_tensors[r_idx])
                                        .map_err(|e| format!("bind recurrent hidden: {e}"))?;
                                    let rec_arenas = adv_bindings
                                        .recurrent
                                        .get(*component_offset..*component_offset + 3)
                                        .ok_or_else(|| {
                                            format!(
                                                "rank {r_idx} layer {layer_idx} missing recurrent arenas at offset {component_offset}"
                                            )
                                        })?;
                                    bindings
                                        .set(&rank.charges, &state_ports.window, &rec_arenas[0])
                                        .map_err(|e| format!("bind recurrent window: {e}"))?;
                                    bindings
                                        .set(&rank.charges, &state_ports.delta, &rec_arenas[1])
                                        .map_err(|e| format!("bind recurrent delta: {e}"))?;
                                    bindings
                                        .set(&rank.charges, &state_ports.tape, &rec_arenas[2])
                                        .map_err(|e| format!("bind recurrent tape: {e}"))?;
                                    let out_slot =
                                        outputs.take().expect("recurrent outputs available");
                                    let out = slot
                                        .attach(bindings, out_slot)
                                        .map_err(|e| {
                                            format!("attach recurrent {layer_idx}: {e}")
                                        })?
                                        .queue(seq)
                                        .map_err(|e| format!("queue recurrent {layer_idx}: {e}"))?;
                                    let next_res = out
                                        .exported(hidden_out)
                                        .ok_or("recurrent graph did not export hidden")?;
                                    residual_ptrs[r_idx] = next_res.device_address();
                                    residual_tensors[r_idx] = next_res;
                                    *outputs = Some(out);
                                }
                                ShardedMixerGraph::BlockAttention => {}
                            }
                        }

                        if is_attention {
                            flush_sequences(&mut pending, &mut pending_ngram_indices, &mut completions, &mut queued_ngram_reads, &mut any_unfenced)?;
                            let dst_ptrs = if is_hc { &hc_red_ptrs } else { &residual_ptrs };
                            unsafe {
                                self.device_group
                                    .collectives_mut()
                                    .all_reduce_add_residual_on_streams(
                                        CollectiveDType::F32,
                                        elem_count,
                                        &partial_ptrs,
                                        dst_ptrs,
                                        &streams,
                                    )
                                    .map_err(|e| format!("layer {layer_idx} attn AllReduce: {e}"))?;
                            }
                            if is_hc {
                                for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                                    let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                                    if let ShardedMixerGraph::Attention {
                                        hc_join: Some(join_g),
                                        ..
                                    } = &mut g.layers[layer_idx].mixer
                                    {
                                        let jt = attn_joins[r_idx].as_ref().expect("attn join");
                                        let seq = pending[r_idx].get_or_insert_with(|| {
                                            rank.device.native_sequence(NativeQueue::Compute)
                                        });
                                        let mut b = join_g.bound.bindings();
                                        b.set(
                                            &rank.charges,
                                            &join_g.streams_in,
                                            &residual_tensors[r_idx],
                                        )
                                        .map_err(|e| e.to_string())?;
                                        b.set(&rank.charges, &join_g.join_in, jt)
                                            .map_err(|e| e.to_string())?;
                                        let os = join_g.outputs.take().expect("hc_join outputs");
                                        let out = join_g
                                            .slot
                                            .attach(b, os)
                                            .map_err(|e| format!("attach attn hc_join: {e}"))?
                                            .queue(seq)
                                            .map_err(|e| format!("queue attn hc_join: {e}"))?;
                                        let next_res = out
                                            .exported(&join_g.streams_out)
                                            .ok_or("attn hc_join did not export streams")?;
                                        residual_ptrs[r_idx] = next_res.device_address();
                                        residual_tensors[r_idx] = next_res;
                                        join_g.outputs = Some(out);
                                    }
                                }
                            }
                        }

                        let (ffn_sharded, ffn_grouped) = {
                            let f = self.ranks[0]
                                .graphs
                                .get(&class_key)
                                .expect("graphs ensured")
                                .layers[layer_idx]
                                .ffn
                                .as_ref();
                            (
                                f.map(ShardedFfnGraph::sharded),
                                f.is_some_and(ShardedFfnGraph::is_grouped_streamed),
                            )
                        };
                        if let Some(is_sharded) = ffn_sharded {
                            let mut ffn_joins: Vec<Option<Tensor>> = vec![None; p];
                            let mut committed_flights: Vec<(usize, u64)> = Vec::new();
                            if ffn_grouped {
                                queue_grouped_streamed_ffn_layer(
                                    &mut self.ranks,
                                    class_key,
                                    layer_idx,
                                    rows,
                                    &residual_tensors,
                                    Some(&mut pre_tensors),
                                    Some(&mut ffn_joins),
                                    &mut partial_ptrs,
                                    &bank_steps,
                                    &bank_servings,
                                    &mut pending,
                                    &mut pending_ngram_indices,
                                    &mut completions,
                                    &mut accepted_dma_pass_fences,
                                    &mut queued_ngram_reads,
                                    &mut any_unfenced,
                                )?;
                            } else {
                            for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                                let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                                let ShardedFfnGraph::Whole(ffn) =
                                    g.layers[layer_idx].ffn.as_mut().expect("ffn present")
                                else {
                                    return Err(format!(
                                        "rank {r_idx} layer {layer_idx}: unexpected GroupedStreamed FFN"
                                    ));
                                };
                                let mut bindings = ffn.bound.bindings();
                                bindings
                                    .set(&rank.charges, &ffn.hidden_in, &residual_tensors[r_idx])
                                    .map_err(|e| format!("bind ffn hidden: {e}"))?;
                                if let (Some(p_port), Some(p_val)) =
                                    (&ffn.pre_in, &pre_tensors[r_idx])
                                {
                                    bindings
                                        .set(&rank.charges, p_port, p_val)
                                        .map_err(|e| format!("bind ffn pre: {e}"))?;
                                }
                                if let (Some(bp), Some(bank)) = (&ffn.bank_ports, &rank.bank) {
                                    let step_seq = bank_steps[r_idx]
                                        .as_ref()
                                        .expect("bank step")
                                        .sequence();
                                    if let Some(gen) = bp.bind_step(
                                        &rank.charges,
                                        bank,
                                        &mut ffn.slot,
                                        &mut bindings,
                                        step_seq,
                                        rows,
                                        None,
                                    )? {
                                        committed_flights.push((r_idx, gen));
                                    }
                                }
                                let out_slot = ffn.outputs.take().expect("ffn outputs available");
                                let seq = pending[r_idx].get_or_insert_with(|| {
                                    rank.device.native_sequence(NativeQueue::Compute)
                                });
                                let out = ffn
                                    .slot
                                    .attach(bindings, out_slot)
                                    .map_err(|e| format!("attach ffn {layer_idx}: {e}"))?
                                    .queue(seq)
                                    .map_err(|e| format!("queue ffn {layer_idx}: {e}"))?;
                                if let (Some(bp), Some(bank)) = (&ffn.bank_ports, &rank.bank) {
                                    let step_seq = bank_steps[r_idx]
                                        .as_ref()
                                        .expect("bank step")
                                        .sequence();
                                    bp.register_parks(bank, step_seq, None, &out)?;
                                }
                                let out_t = out
                                    .exported(&ffn.output)
                                    .ok_or("ffn graph did not export output")?;
                                ffn_joins[r_idx] =
                                    ffn.join_out.as_ref().and_then(|j| out.exported(j));
                                if let Some(p_out) = &ffn.pre_out {
                                    pre_tensors[r_idx] = out.exported(p_out);
                                }
                                if is_sharded {
                                    partial_ptrs[r_idx] = out_t.device_address();
                                } else {
                                    residual_ptrs[r_idx] = out_t.device_address();
                                    residual_tensors[r_idx] = out_t;
                                }
                                ffn.outputs = Some(out);
                            }
                            }

                            if is_sharded {
                                flush_sequences(&mut pending, &mut pending_ngram_indices, &mut completions, &mut queued_ngram_reads, &mut any_unfenced)?;
                                for &(r_idx, gen) in &committed_flights {
                                    if let Some(bank) = &self.ranks[r_idx].bank {
                                        bank.commit_unified_decode_flight(gen);
                                    }
                                }
                                let dst_ptrs = if is_hc { &hc_red_ptrs } else { &residual_ptrs };
                                unsafe {
                                    self.device_group
                                        .collectives_mut()
                                        .all_reduce_add_residual_on_streams(
                                            CollectiveDType::F32,
                                            elem_count,
                                            &partial_ptrs,
                                            dst_ptrs,
                                            &streams,
                                        )
                                        .map_err(|e| {
                                            format!("layer {layer_idx} ffn AllReduce: {e}")
                                        })?;
                                }
                                if is_hc {
                                    for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                                        let g = rank
                                            .graphs
                                            .get_mut(&class_key)
                                            .expect("graphs ensured");
                                        if let Some(ffn) = &mut g.layers[layer_idx].ffn {
                                            if let Some(join_g) = ffn.hc_join_mut() {
                                                let jt =
                                                    ffn_joins[r_idx].as_ref().expect("ffn join");
                                                let seq = pending[r_idx].get_or_insert_with(|| {
                                                    rank.device.native_sequence(NativeQueue::Compute)
                                                });
                                                let mut b = join_g.bound.bindings();
                                                b.set(
                                                    &rank.charges,
                                                    &join_g.streams_in,
                                                    &residual_tensors[r_idx],
                                                )
                                                .map_err(|e| e.to_string())?;
                                                b.set(&rank.charges, &join_g.join_in, jt)
                                                    .map_err(|e| e.to_string())?;
                                                let os =
                                                    join_g.outputs.take().expect("hc_join outputs");
                                                let out = join_g
                                                    .slot
                                                    .attach(b, os)
                                                    .map_err(|e| {
                                                        format!("attach ffn hc_join: {e}")
                                                    })?
                                                    .queue(seq)
                                                    .map_err(|e| {
                                                        format!("queue ffn hc_join: {e}")
                                                    })?;
                                                let next_res = out
                                                    .exported(&join_g.streams_out)
                                                    .ok_or("ffn hc_join did not export streams")?;
                                                residual_ptrs[r_idx] = next_res.device_address();
                                                residual_tensors[r_idx] = next_res;
                                                join_g.outputs = Some(out);
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        // Optional replicated NGramInput (Engram) on all ranks.
                        for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                            let adv_bindings = advance.bindings(r_idx);
                            let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                            if let Some(ng) = &mut g.layers[layer_idx].ngram {
                                let seq = pending[r_idx].get_or_insert_with(|| {
                                    rank.device.native_sequence(NativeQueue::Compute)
                                });
                                let mut b = ng.bound.bindings();
                                b.set(&rank.charges, &ng.streams_in, &residual_tensors[r_idx])
                                    .map_err(|e| format!("bind ngram streams: {e}"))?;
                                for (i, port) in ng.bank_ports.iter().enumerate() {
                                    let arena = adv_bindings
                                        .recurrent
                                        .get(ng.component_offset + i)
                                        .ok_or_else(|| {
                                            format!("layer {layer_idx} missing ngram bank arena {i}")
                                        })?;
                                    b.set(&rank.charges, port, arena)
                                        .map_err(|e| format!("bind ngram bank {i}: {e}"))?;
                                }
                                let rows_needed = ng.hash.rows(&ngram_preceding, &ngram_toks_u64);
                                let (stored_step, ngram_entry_idx) = queued_ngram_reads
                                    .queue(
                                        &ng.stored_table,
                                        crate::stored_table::StepRows::Known(vec![rows_needed]),
                                    )
                                    .map_err(|e| format!("queue ngram {layer_idx} stored table: {e}"))?;
                                pending_ngram_indices[r_idx].push(ngram_entry_idx);
                                if self.fail_next_after_ngram_queue == Some(r_idx) {
                                    self.fail_next_after_ngram_queue = None;
                                    return Err(format!(
                                        "simulated pre-submit refusal after ngram StoredTable::queue on rank {r_idx}"
                                    ));
                                }
                                b.set_timeline(
                                    ng.step_ports.table.gate,
                                    &stored_step.gate,
                                    stored_step.value,
                                )
                                .map_err(|e| format!("bind ngram {layer_idx} gate: {e}"))?;
                                b.set_timeline(
                                    ng.step_ports.table.read,
                                    &stored_step.read,
                                    stored_step.value,
                                )
                                .map_err(|e| format!("bind ngram {layer_idx} read: {e}"))?;
                                let os = ng.outputs.take().expect("ngram outputs");
                                let out = ng
                                    .slot
                                    .attach(b, os)
                                    .map_err(|e| format!("attach ngram {layer_idx}: {e}"))?
                                    .queue(seq)
                                    .map_err(|e| format!("queue ngram {layer_idx}: {e}"))?;
                                let next_res = out
                                    .exported(&ng.streams_out)
                                    .ok_or("ngram graph did not export streams")?;
                                residual_ptrs[r_idx] = next_res.device_address();
                                residual_tensors[r_idx] = next_res;
                                ng.outputs = Some(out);
                            }
                        }
                    }

                    // Optional HyperConnections exit collapse on all ranks.
                    if is_hc {
                        for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                            let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                            if let Some(collapse) = &mut g.hc_collapse {
                                let seq = pending[r_idx].get_or_insert_with(|| {
                                    rank.device.native_sequence(NativeQueue::Compute)
                                });
                                let mut b = collapse.bound.bindings();
                                b.set(
                                    &rank.charges,
                                    &collapse.streams_in,
                                    &residual_tensors[r_idx],
                                )
                                .map_err(|e| format!("bind hc collapse streams: {e}"))?;
                                if let (Some(p_port), Some(p_val)) =
                                    (&collapse.pre_in, &pre_tensors[r_idx])
                                {
                                    b.set(&rank.charges, p_port, p_val)
                                        .map_err(|e| format!("bind hc collapse pre: {e}"))?;
                                }
                                let os = collapse.outputs.take().expect("hc collapse outputs");
                                let out = collapse
                                    .slot
                                    .attach(b, os)
                                    .map_err(|e| format!("attach hc collapse: {e}"))?
                                    .queue(seq)
                                    .map_err(|e| format!("queue hc collapse: {e}"))?;
                                let next_res = out
                                    .exported(&collapse.hidden_out)
                                    .ok_or("hc collapse did not export hidden")?;
                                residual_ptrs[r_idx] = next_res.device_address();
                                residual_tensors[r_idx] = next_res;
                                collapse.outputs = Some(out);
                            }
                        }
                    }
                }
                let _ = &mut hc_red_ptrs;

                let mut logit_tensors: Vec<Option<Tensor>> = Vec::with_capacity(p);
                let mut logit_ptrs: Vec<Option<u64>> = Vec::with_capacity(p);
                let mut logit_counts: Vec<usize> = Vec::with_capacity(p);
                for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                    let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                    if let Some(readout) = &mut g.readout {
                        let mut bindings = readout.bound.bindings();
                        bindings
                            .set(&rank.charges, &readout.hidden_in, &residual_tensors[r_idx])
                            .map_err(|e| format!("bind readout hidden: {e}"))?;
                        let out_slot = readout.outputs.take().expect("readout outputs available");
                        let seq = pending[r_idx]
                            .get_or_insert_with(|| rank.device.native_sequence(NativeQueue::Compute));
                        let out = readout
                            .slot
                            .attach(bindings, out_slot)
                            .map_err(|e| format!("attach readout: {e}"))?
                            .queue(seq)
                            .map_err(|e| format!("queue readout: {e}"))?;
                        let logits_t = out
                            .exported(&readout.logits_out)
                            .ok_or("readout graph did not export logits")?;
                        readout.outputs = Some(out);
                        logit_ptrs.push(Some(logits_t.device_address()));
                        logit_counts.push(rank.vocab_len as usize);
                        argmax_participated[r_idx] = true;
                        logit_tensors.push(Some(logits_t));
                    } else {
                        logit_ptrs.push(None);
                        logit_counts.push(0);
                        logit_tensors.push(None);
                    }
                }
                flush_sequences(&mut pending, &mut pending_ngram_indices, &mut completions, &mut queued_ngram_reads, &mut any_unfenced)?;

                if !collect_full_logits {
                    unsafe {
                        self.device_group
                            .collectives()
                            .enqueue_argmax_f32_on_streams(&logit_ptrs, &logit_counts, &streams)
                            .map_err(|e| format!("enqueue device argmax: {e}"))?;
                    }
                    argmax_enqueued = true;
                }
                Ok(logit_tensors)
            })();
            let t2 = Instant::now();

            let mut wait_err: Option<String> = None;
            if !any_unfenced {
                if argmax_enqueued {
                    if let Err(e) = self
                        .device_group
                        .collectives()
                        .wait_argmax_f32(&argmax_participated)
                    {
                        wait_err = Some(format!("device argmax wait failed: {e}"));
                    }
                }
                for comp in completions {
                    if let Err(e) = comp.wait() {
                        if wait_err.is_none() {
                            wait_err = Some(format!("GPU completion failed: {e}"));
                        }
                    }
                }
                if (step_result.is_err() || wait_err.is_some())
                    && !accepted_dma_pass_fences.is_empty()
                {
                    fence_accepted_dma_passes(
                        accepted_dma_pass_fences,
                        |fence| {
                            fence
                                .wait(std::time::Duration::from_secs(30))
                                .map_err(|e| e.to_string())
                        },
                        &mut any_unfenced,
                    );
                }
            }
            let gpu_quiesced = !any_unfenced && wait_err.is_none();
            if let Err(e) = queued_ngram_reads.finish(gpu_quiesced, "mesh step unfenced") {
                if step_result.is_ok() {
                    step_result = Err(e);
                }
            }
            if has_streamed_bank {
                let mut drain_errs = Vec::new();
                for rank in self.ranks.iter() {
                    if let Some(bank) = &rank.bank {
                        if let Err(e) = bank.drain_decode_reactor() {
                            drain_errs.push(format!("rank {} decode reactor drain: {e}", rank.rank));
                        }
                    }
                }
                if !drain_errs.is_empty() && wait_err.is_none() {
                    wait_err = Some(drain_errs.join("; "));
                }
            }
            let step_ok = gpu_quiesced && step_result.is_ok() && wait_err.is_none();
            for (r_idx, step_opt) in bank_steps.into_iter().enumerate() {
                if let Some(step) = step_opt {
                    if step_ok {
                        if let Err(e) = step.complete() {
                            if wait_err.is_none() {
                                wait_err = Some(format!("rank {r_idx} expert step complete: {e}"));
                            }
                        }
                    } else if let Err(e) = step.refuse() {
                        if wait_err.is_none() {
                            wait_err = Some(format!("rank {r_idx} expert step refuse: {e}"));
                        }
                    }
                }
            }
            let t3 = Instant::now();

            let logit_tensors = match (step_result, wait_err, any_unfenced) {
                (Ok(tensors), None, false) => tensors,
                (Err(e), None, false) => {
                    drop(residual_tensors);
                    let _ = self.recycle_or_discard_quiescent_row_class(class_key);
                    let seq_back = self.mesh_state.abort(advance);
                    return Err((seq_back, e));
                }
                (step_res, wait_res, _) => {
                    let e = wait_res
                        .or_else(|| step_res.err())
                        .unwrap_or_else(|| "mesh step did not prove GPU quiescence".into());
                    self.quarantine_row_class(class_key);
                    std::mem::forget(residual_tensors);
                    let seq_back = self.mesh_state.abort(advance);
                    return Err((seq_back, e));
                }
            };
            (logit_tensors, t2, t2, t3)
        };

        // 8. Readout BEFORE committing KV state so any fallible host readout or
        //    output-slot recycling failure aborts `advance` and returns the
        //    unadvanced sequence (a retry can never double-append input tokens).
        //    - `collect_full_logits == false`: read 8 bytes/rank from pinned mapped
        //      argmax staging (zero DtoH, zero CPU exp/softmax).
        //    - `collect_full_logits == true`: full-logit DtoH + exact GlobalLogitReduction.
        let t4 = Instant::now();
        let readout_res: Result<(u32, Option<GlobalLogitReduction>, Option<Vec<f32>>), String> =
            if !collect_full_logits {
                (|| {
                    let mut shards = Vec::with_capacity(p);
                    for (r_idx, &active) in argmax_participated.iter().enumerate() {
                        if !active {
                            continue;
                        }
                        let (local_val, local_idx) = self
                            .device_group
                            .collectives()
                            .read_argmax_f32(r_idx)
                            .map_err(|e| format!("rank {r_idx} read argmax: {e}"))?;
                        shards.push((r_idx, self.ranks[r_idx].vocab_start, local_val, local_idx));
                    }
                    let best_token = reduce_shard_argmax(&shards)?;
                    Ok((best_token, None, None))
                })()
            } else {
                (|| {
                    let mut summaries = Vec::with_capacity(p);
                    let mut full = vec![0.0f32; self.vocab as usize];
                    for (r_idx, logit_opt) in logit_tensors.iter().enumerate() {
                        let rank = &self.ranks[r_idx];
                        let cached_logit = rank
                            .graphs
                            .get(&class_key)
                            .and_then(|g| g.compiled_whole_step.as_ref())
                            .and_then(|c| c.logit_tensor.as_ref());
                        let Some(logit_t) = logit_opt.as_ref().or(cached_logit) else {
                            continue;
                        };
                        let raw_bytes = logit_t
                            .read_to_host()
                            .map_err(|e| format!("rank {r_idx} read logits: {e}"))?;
                        let local_logits: Vec<f32> = raw_bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        let shard = crate::mesh::VocabShard {
                            range: magnitude_cost_model::IndexRange::new(
                                rank.vocab_start,
                                rank.vocab_start + rank.vocab_len,
                            ),
                            alignment: self.shard_plan.ranks[r_idx].vocab.alignment,
                            total_vocab: self.vocab,
                        };
                        let summary = LocalLogitSummary::from_local_logits(
                            r_idx,
                            &shard,
                            &local_logits,
                            1.0,
                            64,
                        )?;
                        summaries.push(summary);
                        let start = rank.vocab_start as usize;
                        let end = start + local_logits.len();
                        full[start..end].copy_from_slice(&local_logits);
                    }
                    let reduction = GlobalLogitReduction::reduce(&summaries, 1.0, 64)?;
                    let argmax_token = reduction
                        .argmax_token()
                        .ok_or("GlobalLogitReduction produced no argmax token")?;
                    Ok((argmax_token, Some(reduction), Some(full)))
                })()
            };
        let t5 = Instant::now();

        // 9. Drop non-cached exported tensor leases and recycle output slots
        //    for ranks not pinned by a live `CompiledWholeStep`. Abort `advance`
        //    if either readout or recycling failed.
        drop(logit_tensors);
        drop(residual_tensors);
        let recycle_res = self.recycle_or_discard_quiescent_row_class(class_key);
        let (argmax_token, reduction, full_logits) = match (readout_res, recycle_res) {
            (Ok(v), Ok(())) => v,
            (Err(e), _) | (Ok(_), Err(e)) => {
                let seq_back = self.mesh_state.abort(advance);
                return Err((seq_back, e));
            }
        };

        // 10. Atomically commit KV state across all P ranks as the final step
        //     once every fallible readout and recycle operation has succeeded.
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
            next_seq.record_committed_tokens(tokens);
        }
        if has_streamed_bank && rows > 1 {
            if let Err(e) = self.sync_mesh_bank_tier0_from_ranks() {
                return Err((next_seq, format!("post-prefill Tier-0 sync failed: {e}")));
            }
        }
        let t6 = Instant::now();

        let host_upload_ms = (t_upload_end - t1).as_secs_f64() * 1e3;
        let host_queue_ms = (t_queue_end - t_upload_end).as_secs_f64() * 1e3;
        let host_submit_ms = (t2 - t_queue_end).as_secs_f64() * 1e3;
        let host_enqueue_ms = (t2 - t1).as_secs_f64() * 1e3;
        let device_drain_ms = (t3 - t2).as_secs_f64() * 1e3;
        let first_launch_to_last_done_ms = (t3 - t_queue_end).as_secs_f64() * 1e3;
        let readout_ms = (t5 - t4).as_secs_f64() * 1e3;
        let other_host_ms =
            ((t1 - t0) + (t4 - t3) + (t6 - t5)).as_secs_f64() * 1e3;
        let wall_ms = (t6 - t0).as_secs_f64() * 1e3;

        Ok((
            next_seq,
            MeshStepOutput {
                argmax_token,
                reduction,
                full_logits,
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

    /// 2-microbatch Copy-Engine pipelined prefill (`M >= 128`, even, `P == 2`,
    /// resident weights: Attention, GatedDelta, BlockAttnRes, Dense/Routed FFN,
    /// HyperConnections, NGramInput). Splits `tokens` into microbatches `A`
    /// (`0..M/2`) and `B` (`M/2..M`) with disjoint row-class banks so each
    /// microbatch's dual TX/RX Copy-Engine AllReduce runs concurrently with the
    /// other microbatch's compute on the SMs.
    /// Execute a `P == 2` Dual TX/RX Copy-Engine prefill step in either
    /// unsplit `1 × M` mode (`sub = 0`, single weight read for bandwidth-bound
    /// MoE) or interleaved `2 × (M / 2)` mode (`sub = 0, 1`, overlapping
    /// Copy-Engine AllReduce with the peer microbatch's compute on SMs).
    #[allow(clippy::too_many_arguments)]
    fn step_pipelined_prefill(
        &mut self,
        mode: CopyEnginePrefillMode,
        advance: magnitude_state::MeshOwnedAdvance,
        scratch_bank: Option<magnitude_state::MeshScratchBank>,
        tokens: &[i32],
        coords: Option<&[[i32; 3]]>,
        position: usize,
        segments: u64,
        collect_full_logits: bool,
        mut all_row_logits_out: Option<&mut Vec<Vec<f32>>>,
        t0: Instant,
    ) -> Result<(MeshSequenceState, MeshStepOutput), (MeshSequenceState, String)> {
        let p = self.ranks.len();
        let split = mode == CopyEnginePrefillMode::TwoMicrobatch;
        let batch_usize = if split { tokens.len() / 2 } else { tokens.len() };
        let batch_rows = batch_usize as u64;
        let batch_elems = batch_usize * (self.hidden as usize);
        let banks_to_run: &[bool] = if split { &[false, true] } else { &[false] };
        let num_layers = self.ranks[0].definition.decoder.blocks.len();
        let segments_usize = segments as usize;
        let injected_fault = self.fail_next_pipelined_fault.take();

        for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
            if let Err(e) = rank.ensure_pipelined_banks(batch_rows, segments, split) {
                let seq_back = self.mesh_state.abort(advance);
                return Err((seq_back, e));
            }
            if rank.bar.is_some() {
                let adv_bindings = advance.bindings(r_idx);
                if let Err(e) =
                    rank.ensure_pipelined_bar_row_class(batch_rows, segments, &adv_bindings)
                {
                    let seq_back = self.mesh_state.abort(advance);
                    return Err((seq_back, e));
                }
            }
        }
        let t1 = Instant::now();

        let (is_bar, is_hc, has_ngram) = {
            let a = &self.ranks[0]
                .pipelined_banks
                .as_ref()
                .expect("pipelined banks ensured")
                .bank_a;
            (a.bar_row_class.is_some(), a.hc_reduced_buf.is_some(), a.has_ngram)
        };

        // Helper to upload control buffers for one slice `[tok_start..tok_start+batch_usize]`
        // using the single shared `encode_attention_domain_controls` helper.
        let upload_bank = |rank: &mut ShardedRank,
                           r_idx: usize,
                           bank_b: bool,
                           tok_start: usize,
                           advance: &magnitude_state::MeshOwnedAdvance,
                           scratch_bank: Option<&magnitude_state::MeshScratchBank>,
                           mesh_state: &MeshStateStore|
         -> Result<(), String> {
            let tok_slice = &tokens[tok_start..tok_start + batch_usize];
            let mapped = rank
                .resident
                .embedding
                .table()
                .indices(tok_slice)
                .map_err(|e| format!("map embedding tokens: {e}"))?;
            let token_bytes: Vec<u8> = mapped
                .iter()
                .flat_map(|&tok| [tok, 0i32])
                .flat_map(i32::to_le_bytes)
                .collect();
            let raw_token_bytes: Vec<u8> = tok_slice
                .iter()
                .flat_map(|t| t.to_le_bytes())
                .collect();
            let coords_bytes: Vec<u8> = if let Some(explicit) = coords {
                explicit[tok_start..tok_start + batch_usize]
                    .iter()
                    .flat_map(|c| [c[0], c[1], c[2], 0i32])
                    .flat_map(i32::to_le_bytes)
                    .collect()
            } else {
                (0..batch_usize)
                    .flat_map(|i| {
                        let c = (position + tok_start + i) as i32;
                        [c, c, c, 0i32]
                    })
                    .flat_map(i32::to_le_bytes)
                    .collect()
            };
            let rank_adv = advance.rank(r_idx).expect("rank in bounds");
            let adv_bindings = advance.bindings(r_idx);
            let g = rank
                .pipelined_banks
                .as_mut()
                .expect("pipelined banks ensured")
                .bank_mut(bank_b);
            g.entry
                .slot
                .write_input(&g.entry.tokens_port, &token_bytes)
                .map_err(|e| format!("write entry tokens: {e}"))?;
            if let Some(kt_port) = &g.entry.kept_tokens_port {
                let pair_bytes: Vec<u8> = tok_slice
                    .iter()
                    .flat_map(|&t| [t, 0i32])
                    .flat_map(i32::to_le_bytes)
                    .collect();
                g.entry
                    .slot
                    .write_input(kt_port, &pair_bytes)
                    .map_err(|e| format!("write entry kept_tokens: {e}"))?;
            }
            g.tokens_buf
                .write_from_host(&raw_token_bytes)
                .map_err(|e| format!("write tokens_buf: {e}"))?;
            if g.has_attention {
                g.coords_buf
                    .write_from_host(&coords_bytes)
                    .map_err(|e| format!("write coords: {e}"))?;
                for dom_ctrl in &mut g.domain_controls {
                    let domain = dom_ctrl.domain;
                    let dest_rows = adv_bindings
                        .destinations
                        .get(domain.0)
                        .ok_or_else(|| format!("missing history domain {} destinations", domain.0))?;
                    let kind = mesh_state.history_domain_kind(domain);
                    let (dest_bytes, visible_bytes, fresh_bytes) =
                        encode_attention_domain_controls(
                            |from| rank_adv.visible_ranges(domain, from),
                            kind,
                            dest_rows,
                            position,
                            tok_start,
                            batch_usize,
                            segments_usize,
                        )?;
                    dom_ctrl
                        .dests_buf
                        .write_from_host(&dest_bytes)
                        .map_err(|e| format!("write dests: {e}"))?;
                    dom_ctrl
                        .visible_buf
                        .write_from_host(&visible_bytes)
                        .map_err(|e| format!("write visible: {e}"))?;
                    dom_ctrl
                        .fresh_buf
                        .write_from_host(&fresh_bytes)
                        .map_err(|e| format!("write fresh: {e}"))?;
                }
            }
            if g.has_recurrent {
                let stop_bytes = (batch_usize as i32).to_le_bytes();
                let (prev_bank_bytes, prev_tape_bytes, next_bank_bytes) = if split {
                    let mid_bank = scratch_bank
                        .and_then(|sb| sb.bank_index(r_idx))
                        .ok_or("pipelined prefill recurrent step missing scratch bank")?;
                    if !bank_b {
                        (
                            (adv_bindings.previous_bank as i32).to_le_bytes(),
                            (adv_bindings.previous_tape as i32).to_le_bytes(),
                            (mid_bank as i32).to_le_bytes(),
                        )
                    } else {
                        (
                            (mid_bank as i32).to_le_bytes(),
                            0i32.to_le_bytes(),
                            (adv_bindings.following_bank as i32).to_le_bytes(),
                        )
                    }
                } else {
                    (
                        (adv_bindings.previous_bank as i32).to_le_bytes(),
                        (adv_bindings.previous_tape as i32).to_le_bytes(),
                        (adv_bindings.following_bank as i32).to_le_bytes(),
                    )
                };
                g.stop_buf
                    .write_from_host(&stop_bytes)
                    .map_err(|e| format!("write stop: {e}"))?;
                g.prev_bank_buf
                    .write_from_host(&prev_bank_bytes)
                    .map_err(|e| format!("write prev_bank: {e}"))?;
                g.prev_tape_buf
                    .write_from_host(&prev_tape_bytes)
                    .map_err(|e| format!("write prev_tape: {e}"))?;
                g.next_bank_buf
                    .write_from_host(&next_bank_bytes)
                    .map_err(|e| format!("write next_bank: {e}"))?;
            }
            Ok(())
        };

        for r_idx in 0..p {
            let res_a = upload_bank(
                &mut self.ranks[r_idx],
                r_idx,
                false,
                0,
                &advance,
                scratch_bank.as_ref(),
                &self.mesh_state,
            );
            let res_all = if split {
                res_a.and_then(|()| {
                    upload_bank(
                        &mut self.ranks[r_idx],
                        r_idx,
                        true,
                        batch_usize,
                        &advance,
                        scratch_bank.as_ref(),
                        &self.mesh_state,
                    )
                })
            } else {
                res_a
            };
            if let Err(e) = res_all {
                let seq_back = self.mesh_state.abort(advance);
                return Err((seq_back, e));
            }
        }
        let t_upload_end = Instant::now();

        let compute_streams: Vec<*mut std::ffi::c_void> = self
            .ranks
            .iter()
            .map(|r| r.device.cuda_compute_stream_raw().expect("CUDA compute stream"))
            .collect();

        let ngram_preceding_a: Vec<u64> = if has_ngram && position > 0 {
            advance.recent_ngram_tokens(self.ngram_max_context).to_vec()
        } else {
            Vec::new()
        };
        let ngram_toks_a_u64: Vec<u64> = if has_ngram {
            tokens[..batch_usize].iter().map(|&t| t as u64).collect()
        } else {
            Vec::new()
        };
        let ngram_preceding_b: Vec<u64> = if has_ngram && split {
            let mut v = ngram_preceding_a.clone();
            v.extend_from_slice(&ngram_toks_a_u64);
            if v.len() > self.ngram_max_context {
                let excess = v.len() - self.ngram_max_context;
                v.drain(..excess);
            }
            v
        } else {
            Vec::new()
        };
        let ngram_toks_b_u64: Vec<u64> = if has_ngram && split {
            tokens[batch_usize..].iter().map(|&t| t as u64).collect()
        } else {
            Vec::new()
        };

        let mut completions: Vec<NativeGraphCompletion> = Vec::with_capacity(p * (4 * num_layers + 6));
        let mut retained_tensors: Vec<Tensor> = Vec::with_capacity(p * (4 * num_layers + 6));
        let mut queued_ngram_reads = QueuedNGramReads::new();
        let mut fail_after_ngram_queue = self.fail_next_after_ngram_queue.take();
        let mut residual_a: Vec<Tensor> = Vec::with_capacity(p);
        let mut residual_b: Vec<Tensor> = Vec::with_capacity(p);
        let mut pre_a: Vec<Option<Tensor>> = vec![None; p];
        let mut pre_b: Vec<Option<Tensor>> = vec![None; p];
        let mut argmax_participated = vec![false; p];
        let mut argmax_enqueued = false;
        let mut any_unfenced = false;
        let want_all_rows = all_row_logits_out.is_some();

        let mut step_result: Result<Vec<Option<Tensor>>, String> = (|| {
            let mut bar_layer_states_all: Vec<Option<Vec<BlockAttnResLayerState>>> =
                Vec::with_capacity(p);
            if is_bar {
                for (r_idx, rank) in self.ranks.iter().enumerate() {
                    let adv_bindings = advance.bindings(r_idx);
                    bar_layer_states_all.push(Some(rank.extract_bar_layer_states(&adv_bindings)?));
                }
            } else {
                bar_layer_states_all.resize_with(p, || None);
            }

            // 1. Entry A (+ optional hc_widen / BAR Entry) and Entry B on compute streams.
            let mut residual_a_ptrs: Vec<u64> = Vec::with_capacity(p);
            let mut residual_b_ptrs: Vec<u64> = Vec::with_capacity(p);
            for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                if r_idx == 1 {
                    if let Some(PipelinedPrefillFault::AfterFirstRankIssue { unfenced }) =
                        injected_fault
                    {
                        if unfenced {
                            any_unfenced = true;
                        }
                        return Err(format!(
                            "simulated pipelined prefill fault on rank 1 after rank 0 issue (unfenced={unfenced})"
                        ));
                    }
                }
                let mut seq = rank.device.native_sequence(NativeQueue::Compute);
                for &bank_b in banks_to_run {
                    let g = rank
                        .pipelined_banks
                        .as_mut()
                        .expect("pipelined banks ensured")
                        .bank_mut(bank_b);
                    let bindings = g.entry.bound.bindings();
                    let slot_out = g.entry.outputs.take().expect("entry outputs");
                    let out = g
                        .entry
                        .slot
                        .attach(bindings, slot_out)
                        .map_err(|e| format!("attach entry (bank_b={bank_b}): {e}"))?
                        .queue(&mut seq)
                        .map_err(|e| format!("queue entry (bank_b={bank_b}): {e}"))?;
                    let mut hidden = out
                        .exported(&g.entry.hidden_out)
                        .ok_or("entry did not export hidden")?;
                    g.entry.outputs = Some(out);
                    if let Some(widen) = &mut g.hc_widen {
                        let mut wb = widen.bound.bindings();
                        wb.set(&rank.charges, &widen.hidden_in, &hidden)
                            .map_err(|e| format!("bind hc widen: {e}"))?;
                        let wos = widen.outputs.take().expect("hc widen outputs");
                        let wout = widen
                            .slot
                            .attach(wb, wos)
                            .map_err(|e| format!("attach hc widen: {e}"))?
                            .queue(&mut seq)
                            .map_err(|e| format!("queue hc widen: {e}"))?;
                        hidden = wout
                            .exported(&widen.streams_out)
                            .ok_or("hc widen did not export streams")?;
                        if bank_b {
                            pre_b[r_idx] = widen.initial_pre.clone();
                        } else {
                            pre_a[r_idx] = widen.initial_pre.clone();
                        }
                        widen.outputs = Some(wout);
                    }
                    if let Some(bar_rc) = &mut g.bar_row_class {
                        let mut b = bar_rc.family.entry.bound.bindings();
                        b.set(&rank.charges, &bar_rc.family.entry.entry_hidden, &hidden)
                            .map_err(|e| format!("bar entry hidden: {e}"))?;
                        b.set(
                            &rank.charges,
                            &bar_rc.family.entry.sources_buf,
                            &bar_rc.family.bufs.sources_buf,
                        )
                        .map_err(|e| format!("bar entry sources: {e}"))?;
                        let os = bar_rc.entry_outputs.take().expect("bar entry outputs");
                        let bout = bar_rc
                            .entry_slot
                            .attach(b, os)
                            .map_err(|e| format!("attach bar entry: {e}"))?
                            .queue(&mut seq)
                            .map_err(|e| format!("queue bar entry: {e}"))?;
                        bar_rc.entry_outputs = Some(bout);
                    }
                    if bank_b {
                        residual_b_ptrs.push(hidden.device_address());
                        residual_b.push(hidden);
                    } else {
                        residual_a_ptrs.push(hidden.device_address());
                        residual_a.push(hidden);
                    }
                }
                match seq.submit() {
                    Ok(comp) => completions.push(comp),
                    Err(e) => {
                        if matches!(classify_launch_error(&e), FailedRankDisposition::Uncertain) {
                            any_unfenced = true;
                        }
                        return Err(format!("submit entry A+B: {e}"));
                    }
                }
            }

            if is_bar {
                // 2A. Copy-Engine BlockAttnRes pipeline (unsplit `1×M` or 2-microbatch).
                let collect_bar_ptrs = |ranks: &[ShardedRank], bank_b: bool, is_ffn: bool| -> Vec<u64> {
                    ranks
                        .iter()
                        .map(|r| {
                            let g = r
                                .pipelined_banks
                                .as_ref()
                                .expect("pipelined banks")
                                .bank(bank_b);
                            let bar = g.bar_row_class.as_ref().expect("bar_row_class");
                            if is_ffn {
                                bar.family.bufs.ffn_out_buf.device_address()
                            } else {
                                bar.family.attn_reduced_buf.device_address()
                            }
                        })
                        .collect()
                };
                let attn_red_a_ptrs = collect_bar_ptrs(&self.ranks, false, false);
                let attn_red_b_ptrs = if split {
                    collect_bar_ptrs(&self.ranks, true, false)
                } else {
                    Vec::new()
                };
                let ffn_red_a_ptrs = collect_bar_ptrs(&self.ranks, false, true);
                let ffn_red_b_ptrs = if split {
                    collect_bar_ptrs(&self.ranks, true, true)
                } else {
                    Vec::new()
                };

                let submit_bar_attn = |ranks: &mut [ShardedRank],
                                       bank_b: bool,
                                       layer_idx: usize,
                                       bar_ls_all: &[Option<Vec<BlockAttnResLayerState>>],
                                       completions: &mut Vec<NativeGraphCompletion>,
                                       retained: &mut Vec<Tensor>,
                                       any_unfenced: &mut bool|
                 -> Result<Vec<u64>, String> {
                    let mut ptrs = Vec::with_capacity(ranks.len());
                    for (r_idx, rank) in ranks.iter_mut().enumerate() {
                        let ls = &bar_ls_all[r_idx].as_ref().expect("bar ls")[layer_idx];
                        let dom_idx = rank
                            .state_plan
                            .target_state()
                            .layer_history(LayerRef::Target(layer_idx as u32))
                            .map(|lh| lh.domain.0)
                            .unwrap_or(0);
                        let mut seq = rank.device.native_sequence(NativeQueue::Compute);
                        let g = rank
                            .pipelined_banks
                            .as_mut()
                            .expect("pipelined banks ensured")
                            .bank_mut(bank_b);
                        let dom_ctrl = &g.domain_controls[dom_idx];
                        let bar_rc = g.bar_row_class.as_mut().expect("bar_row_class");
                        let (attn_part, _) = &bar_rc.family.blocks[layer_idx];
                        let (s1, o1, _, _) = &mut bar_rc.block_slots[layer_idx];
                        let mut b = attn_part.bound.bindings();
                        b.set(&rank.charges, &attn_part.sources_buf, &bar_rc.family.bufs.sources_buf)
                            .map_err(|e| e.to_string())?;
                        if let (Some(p), Some(t)) = (&attn_part.bank_buf, &bar_rc.family.bufs.bank_buf) {
                            b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                        }
                        if let (Some(p), Some(t)) = (&attn_part.cp_msgs_buf, &bar_rc.family.bufs.cp_msgs_buf) {
                            b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                        }
                        if let (Some(p), Some(t)) = (&attn_part.prelude_partial, &bar_rc.family.bufs.prelude_partial) {
                            b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_part.prev_ffn_out_buf {
                            b.set(&rank.charges, p, &bar_rc.family.bufs.ffn_out_buf)
                                .map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_part.prev_ffn_post_conv_window {
                            let prev_w = bar_ls_all[r_idx].as_ref().expect("bar ls")[layer_idx - 1]
                                .ffn_post_conv_window
                                .as_ref()
                                .ok_or("missing prev_ffn_post_conv_window")?;
                            b.set(&rank.charges, p, prev_w).map_err(|e| e.to_string())?;
                        }
                        b.set(&rank.charges, &attn_part.coords, &g.coords_buf)
                            .map_err(|e| e.to_string())?;
                        b.set(&rank.charges, &attn_part.visible, &dom_ctrl.visible_buf)
                            .map_err(|e| e.to_string())?;
                        b.set(&rank.charges, &attn_part.fresh, &dom_ctrl.fresh_buf)
                            .map_err(|e| e.to_string())?;
                        b.set(&rank.charges, &attn_part.destinations, &dom_ctrl.dests_buf)
                            .map_err(|e| e.to_string())?;
                        b.set(&rank.charges, &attn_part.history_key, &ls.history_key)
                            .map_err(|e| e.to_string())?;
                        b.set(&rank.charges, &attn_part.history_value, &ls.history_value)
                            .map_err(|e| e.to_string())?;
                        if let (Some(p), Some(t)) = (&attn_part.key_conv_window, &ls.key_conv_window) {
                            b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                        }
                        if let (Some(p), Some(t)) = (&attn_part.value_conv_window, &ls.value_conv_window) {
                            b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_part.conv_segments {
                            b.set(&rank.charges, p, &g._segments_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_part.conv_stop {
                            b.set(&rank.charges, p, &g.stop_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_part.conv_prev_bank {
                            b.set(&rank.charges, p, &g.prev_bank_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_part.conv_prev_tape {
                            b.set(&rank.charges, p, &g.prev_tape_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_part.conv_next_bank {
                            b.set(&rank.charges, p, &g.next_bank_buf).map_err(|e| e.to_string())?;
                        }
                        let os = o1.take().expect("bar attn_part outputs");
                        let out = s1
                            .attach(b, os)
                            .map_err(|e| format!("attach bar attn {layer_idx}: {e}"))?
                            .queue(&mut seq)
                            .map_err(|e| format!("queue bar attn {layer_idx}: {e}"))?;
                        let part_t = out
                            .exported(
                                attn_part
                                    .attn_partial_out
                                    .as_ref()
                                    .expect("bar attn exports partial"),
                            )
                            .ok_or("bar attn did not export partial")?;
                        ptrs.push(part_t.device_address());
                        retained.push(part_t);
                        *o1 = Some(out);
                        match seq.submit() {
                            Ok(comp) => completions.push(comp),
                            Err(e) => {
                                if matches!(classify_launch_error(&e), FailedRankDisposition::Uncertain) {
                                    *any_unfenced = true;
                                }
                                return Err(format!("submit bar attn {layer_idx}: {e}"));
                            }
                        }
                    }
                    Ok(ptrs)
                };

                let submit_bar_post_and_ffn = |ranks: &mut [ShardedRank],
                                               bank_b: bool,
                                               layer_idx: usize,
                                               bar_ls_all: &[Option<Vec<BlockAttnResLayerState>>],
                                               completions: &mut Vec<NativeGraphCompletion>,
                                               retained: &mut Vec<Tensor>,
                                               any_unfenced: &mut bool|
                 -> Result<Option<Vec<u64>>, String> {
                    let ffn_sharded = ranks[0]
                        .pipelined_banks
                        .as_ref()
                        .expect("pipelined banks")
                        .bank_a
                        .layers[layer_idx]
                        .ffn
                        .as_ref()
                        .map(ShardedFfnGraph::sharded);
                    let mut ptrs = Vec::with_capacity(ranks.len());
                    for (r_idx, rank) in ranks.iter_mut().enumerate() {
                        let ls = &bar_ls_all[r_idx].as_ref().expect("bar ls")[layer_idx];
                        let mut seq = rank.device.native_sequence(NativeQueue::Compute);
                        let g = rank
                            .pipelined_banks
                            .as_mut()
                            .expect("pipelined banks ensured")
                            .bank_mut(bank_b);
                        let bar_rc = g.bar_row_class.as_mut().expect("bar_row_class");
                        let (_, attn_post) = &bar_rc.family.blocks[layer_idx];
                        let (_, _, s2, o2) = &mut bar_rc.block_slots[layer_idx];
                        let mut b = attn_post.bound.bindings();
                        b.set(&rank.charges, &attn_post.sources_buf, &bar_rc.family.bufs.sources_buf)
                            .map_err(|e| e.to_string())?;
                        b.set(&rank.charges, &attn_post.attn_reduced_buf, &bar_rc.family.attn_reduced_buf)
                            .map_err(|e| e.to_string())?;
                        if let (Some(p), Some(t)) = (&attn_post.bank_buf, &bar_rc.family.bufs.bank_buf) {
                            b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                        }
                        if let (Some(p), Some(t)) = (&attn_post.cp_msgs_buf, &bar_rc.family.bufs.cp_msgs_buf) {
                            b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                        }
                        if let (Some(p), Some(t)) = (&attn_post.attn_post_conv_window, &ls.attn_post_conv_window) {
                            b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_post.conv_segments {
                            b.set(&rank.charges, p, &g._segments_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_post.conv_stop {
                            b.set(&rank.charges, p, &g.stop_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_post.conv_prev_bank {
                            b.set(&rank.charges, p, &g.prev_bank_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_post.conv_prev_tape {
                            b.set(&rank.charges, p, &g.prev_tape_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_post.conv_next_bank {
                            b.set(&rank.charges, p, &g.next_bank_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &attn_post.ffn_in_buf {
                            let t = if attn_post.ffn_in_is_3d {
                                &bar_rc.family.bufs.ffn_in_3d
                            } else {
                                &bar_rc.family.bufs.ffn_in_buf
                            };
                            b.set(&rank.charges, p, t).map_err(|e| e.to_string())?;
                        }
                        let os = o2.take().expect("bar attn_post outputs");
                        let out = s2
                            .attach(b, os)
                            .map_err(|e| format!("attach bar attn_post {layer_idx}: {e}"))?
                            .queue(&mut seq)
                            .map_err(|e| format!("queue bar attn_post {layer_idx}: {e}"))?;
                        *o2 = Some(out);
                        let ffn_in = bar_rc.family.bufs.ffn_in_buf.clone();
                        if let Some(ffn_g) = &mut g.layers[layer_idx].ffn {
                            let ffn = ffn_g.as_whole_mut();
                            let mut bindings = ffn.bound.bindings();
                            bindings
                                .set(&rank.charges, &ffn.hidden_in, &ffn_in)
                                .map_err(|e| format!("bind bar ffn hidden: {e}"))?;
                            let out_slot = ffn.outputs.take().expect("ffn outputs");
                            let out = ffn
                                .slot
                                .attach(bindings, out_slot)
                                .map_err(|e| format!("attach bar ffn {layer_idx}: {e}"))?
                                .queue(&mut seq)
                                .map_err(|e| format!("queue bar ffn {layer_idx}: {e}"))?;
                            let out_t = out
                                .exported(&ffn.output)
                                .ok_or("bar ffn did not export output")?;
                            if ffn.sharded {
                                ptrs.push(out_t.device_address());
                                retained.push(out_t);
                            }
                            ffn.outputs = Some(out);
                        }
                        match seq.submit() {
                            Ok(comp) => completions.push(comp),
                            Err(e) => {
                                if matches!(classify_launch_error(&e), FailedRankDisposition::Uncertain) {
                                    *any_unfenced = true;
                                }
                                return Err(format!("submit bar post+ffn {layer_idx}: {e}"));
                            }
                        }
                    }
                    if ffn_sharded == Some(true) {
                        Ok(Some(ptrs))
                    } else {
                        Ok(None)
                    }
                };

                let mut prev_ffn_a_ptrs: Option<Vec<u64>> = None;
                let mut prev_ffn_b_ptrs: Option<Vec<u64>> = None;
                for layer_idx in 0..num_layers {
                    if let Some(prev_a) = prev_ffn_a_ptrs.take() {
                        unsafe {
                            self.device_group
                                .collectives_mut()
                                .pipelined_all_reduce_finish(
                                    0,
                                    batch_elems,
                                    &prev_a,
                                    &ffn_red_a_ptrs,
                                    &compute_streams,
                                )
                                .map_err(|e| format!("pipelined AR finish A bar ffn: {e}"))?;
                        }
                    }
                    let attn_a_ptrs = submit_bar_attn(
                        &mut self.ranks,
                        false,
                        layer_idx,
                        &bar_layer_states_all,
                        &mut completions,
                        &mut retained_tensors,
                        &mut any_unfenced,
                    )?;
                    unsafe {
                        self.device_group
                            .collectives_mut()
                            .pipelined_all_reduce_start(0, batch_elems, &attn_a_ptrs, &compute_streams, !split)
                            .map_err(|e| format!("pipelined AR start A bar attn: {e}"))?;
                    }

                    let attn_b_ptrs = if split {
                        if let Some(prev_b) = prev_ffn_b_ptrs.take() {
                            unsafe {
                                self.device_group
                                    .collectives_mut()
                                    .pipelined_all_reduce_finish(
                                        1,
                                        batch_elems,
                                        &prev_b,
                                        &ffn_red_b_ptrs,
                                        &compute_streams,
                                    )
                                    .map_err(|e| format!("pipelined AR finish B bar ffn: {e}"))?;
                            }
                        }
                        let ptrs = submit_bar_attn(
                            &mut self.ranks,
                            true,
                            layer_idx,
                            &bar_layer_states_all,
                            &mut completions,
                            &mut retained_tensors,
                            &mut any_unfenced,
                        )?;
                        unsafe {
                            self.device_group
                                .collectives_mut()
                                .pipelined_all_reduce_start(1, batch_elems, &ptrs, &compute_streams, false)
                                .map_err(|e| format!("pipelined AR start B bar attn: {e}"))?;
                        }
                        Some(ptrs)
                    } else {
                        None
                    };

                    unsafe {
                        self.device_group
                            .collectives_mut()
                            .pipelined_all_reduce_finish(
                                0,
                                batch_elems,
                                &attn_a_ptrs,
                                &attn_red_a_ptrs,
                                &compute_streams,
                            )
                            .map_err(|e| format!("pipelined AR finish A bar attn: {e}"))?;
                    }
                    let ffn_a_ptrs = submit_bar_post_and_ffn(
                        &mut self.ranks,
                        false,
                        layer_idx,
                        &bar_layer_states_all,
                        &mut completions,
                        &mut retained_tensors,
                        &mut any_unfenced,
                    )?;
                    if let Some(ref ptrs_a) = ffn_a_ptrs {
                        unsafe {
                            self.device_group
                                .collectives_mut()
                                .pipelined_all_reduce_start(0, batch_elems, ptrs_a, &compute_streams, !split)
                                .map_err(|e| format!("pipelined AR start A bar ffn: {e}"))?;
                        }
                    }
                    prev_ffn_a_ptrs = ffn_a_ptrs;

                    if let Some(attn_b_ptrs) = attn_b_ptrs {
                        unsafe {
                            self.device_group
                                .collectives_mut()
                                .pipelined_all_reduce_finish(
                                    1,
                                    batch_elems,
                                    &attn_b_ptrs,
                                    &attn_red_b_ptrs,
                                    &compute_streams,
                                )
                                .map_err(|e| format!("pipelined AR finish B bar attn: {e}"))?;
                        }
                        let ffn_b_ptrs = submit_bar_post_and_ffn(
                            &mut self.ranks,
                            true,
                            layer_idx,
                            &bar_layer_states_all,
                            &mut completions,
                            &mut retained_tensors,
                            &mut any_unfenced,
                        )?;
                        if let Some(ref ptrs_b) = ffn_b_ptrs {
                            unsafe {
                                self.device_group
                                    .collectives_mut()
                                    .pipelined_all_reduce_start(1, batch_elems, ptrs_b, &compute_streams, false)
                                    .map_err(|e| format!("pipelined AR start B bar ffn: {e}"))?;
                            }
                        }
                        prev_ffn_b_ptrs = ffn_b_ptrs;
                    }
                }

                if let Some(prev_a) = prev_ffn_a_ptrs.take() {
                    unsafe {
                        self.device_group
                            .collectives_mut()
                            .pipelined_all_reduce_finish(
                                0,
                                batch_elems,
                                &prev_a,
                                &ffn_red_a_ptrs,
                                &compute_streams,
                            )
                            .map_err(|e| format!("pipelined AR finish final A bar: {e}"))?;
                    }
                }
                if let Some(prev_b) = prev_ffn_b_ptrs.take() {
                    unsafe {
                        self.device_group
                            .collectives_mut()
                            .pipelined_all_reduce_finish(
                                1,
                                batch_elems,
                                &prev_b,
                                &ffn_red_b_ptrs,
                                &compute_streams,
                            )
                            .map_err(|e| format!("pipelined AR finish final B bar: {e}"))?;
                    }
                }
                // BAR Exit A (then B when split) on every rank (A must run before B so the
                // final layer's `ffn_post_conv` advances prev -> scratch -> following).
                for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                    let mut seq = rank.device.native_sequence(NativeQueue::Compute);
                    for &bank_b in banks_to_run {
                        let g = rank
                            .pipelined_banks
                            .as_mut()
                            .expect("pipelined banks ensured")
                            .bank_mut(bank_b);
                        let bar_rc = g.bar_row_class.as_mut().expect("bar_row_class");
                        let exit = &bar_rc.family.exit;
                        let mut b = exit.bound.bindings();
                        b.set(&rank.charges, &exit.sources_buf, &bar_rc.family.bufs.sources_buf)
                            .map_err(|e| e.to_string())?;
                        if let Some(p) = &exit.prev_ffn_out_buf {
                            b.set(&rank.charges, p, &bar_rc.family.bufs.ffn_out_buf)
                                .map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.prev_ffn_post_conv_window {
                            let last_w = bar_layer_states_all[r_idx]
                                .as_ref()
                                .expect("bar ls")
                                .last()
                                .and_then(|ls| ls.ffn_post_conv_window.as_ref())
                                .ok_or("missing last ffn_post_conv_window")?;
                            b.set(&rank.charges, p, last_w).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.conv_segments {
                            b.set(&rank.charges, p, &g._segments_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.conv_stop {
                            b.set(&rank.charges, p, &g.stop_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.conv_prev_bank {
                            b.set(&rank.charges, p, &g.prev_bank_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.conv_prev_tape {
                            b.set(&rank.charges, p, &g.prev_tape_buf).map_err(|e| e.to_string())?;
                        }
                        if let Some(p) = &exit.conv_next_bank {
                            b.set(&rank.charges, p, &g.next_bank_buf).map_err(|e| e.to_string())?;
                        }
                        b.set(&rank.charges, &exit.exit_hidden, &bar_rc.family.exit_hidden_buf)
                            .map_err(|e| e.to_string())?;
                        let os = bar_rc.exit_outputs.take().expect("bar exit outputs");
                        let out = bar_rc
                            .exit_slot
                            .attach(b, os)
                            .map_err(|e| format!("attach bar exit: {e}"))?
                            .queue(&mut seq)
                            .map_err(|e| format!("queue bar exit: {e}"))?;
                        bar_rc.exit_outputs = Some(out);
                        let res_t = bar_rc
                            .family
                            .exit_hidden_buf
                            .reshape(&[batch_rows, self.hidden])
                            .map_err(|e| e.to_string())?;
                        if bank_b {
                            residual_b_ptrs[r_idx] = res_t.device_address();
                            residual_b[r_idx] = res_t;
                        } else {
                            residual_a_ptrs[r_idx] = res_t.device_address();
                            residual_a[r_idx] = res_t;
                        }
                    }
                    match seq.submit() {
                        Ok(comp) => completions.push(comp),
                        Err(e) => {
                            if matches!(classify_launch_error(&e), FailedRankDisposition::Uncertain) {
                                any_unfenced = true;
                            }
                            return Err(format!("submit bar exit A+B: {e}"));
                        }
                    }
                }
            } else {
                // 2B. Copy-Engine Attention / GatedDelta / HC / NGram pipeline.
                let hc_red_a_ptrs: Vec<u64> = if is_hc {
                    self.ranks
                        .iter()
                        .map(|r| {
                            r.pipelined_banks
                                .as_ref()
                                .expect("pipelined banks")
                                .bank_a
                                .hc_reduced_buf
                                .as_ref()
                                .expect("hc_reduced_buf")
                                .device_address()
                        })
                        .collect()
                } else {
                    Vec::new()
                };
                let hc_red_b_ptrs: Vec<u64> = if is_hc && split {
                    self.ranks
                        .iter()
                        .map(|r| {
                            r.pipelined_banks
                                .as_ref()
                                .expect("pipelined banks")
                                .bank(true)
                                .hc_reduced_buf
                                .as_ref()
                                .expect("hc_reduced_buf")
                                .device_address()
                        })
                        .collect()
                } else {
                    Vec::new()
                };

                let submit_mixer = |ranks: &mut [ShardedRank],
                                    bank_b: bool,
                                    layer_idx: usize,
                                    residuals: &mut [Tensor],
                                    residual_ptrs: &mut [u64],
                                    pre_tensors: &mut [Option<Tensor>],
                                    advance: &magnitude_state::MeshOwnedAdvance,
                                    completions: &mut Vec<NativeGraphCompletion>,
                                    retained: &mut Vec<Tensor>,
                                    any_unfenced: &mut bool|
                 -> Result<(Option<Vec<u64>>, Vec<Option<Tensor>>), String> {
                    let is_attention = ranks[0]
                        .pipelined_banks
                        .as_ref()
                        .expect("pipelined banks")
                        .bank_a
                        .layers[layer_idx]
                        .mixer
                        .is_attention();
                    let mut ptrs = Vec::with_capacity(ranks.len());
                    let mut joins: Vec<Option<Tensor>> = vec![None; ranks.len()];
                    for (r_idx, rank) in ranks.iter_mut().enumerate() {
                        let adv_bindings = advance.bindings(r_idx);
                        let mut seq = rank.device.native_sequence(NativeQueue::Compute);
                        let g = rank
                            .pipelined_banks
                            .as_mut()
                            .expect("pipelined banks ensured")
                            .bank_mut(bank_b);
                        match &mut g.layers[layer_idx].mixer {
                            ShardedMixerGraph::Attention {
                                block_index,
                                bound,
                                slot,
                                outputs,
                                hidden_in,
                                pre_in,
                                planes,
                                partial_out,
                                join_out,
                                pre_out,
                                ..
                            } => {
                                let mut bindings = bound.bindings();
                                bindings
                                    .set(&rank.charges, hidden_in, &residuals[r_idx])
                                    .map_err(|e| format!("bind attn hidden: {e}"))?;
                                if let (Some(p_port), Some(p_val)) = (pre_in, &pre_tensors[r_idx]) {
                                    bindings
                                        .set(&rank.charges, p_port, p_val)
                                        .map_err(|e| format!("bind attn pre: {e}"))?;
                                }
                                let target_layer = LayerRef::Target(*block_index as u32);
                                let mut bound_planes = 0usize;
                                for plane in adv_bindings
                                    .history
                                    .iter()
                                    .filter(|pl| pl.layer == target_layer)
                                {
                                    let port = planes.get(bound_planes).ok_or("extra KV plane")?;
                                    bindings
                                        .set(&rank.charges, port, &plane.buffer)
                                        .map_err(|e| format!("bind KV plane: {e}"))?;
                                    bound_planes += 1;
                                }
                                let slot_out = outputs.take().expect("attn outputs");
                                let out = slot
                                    .attach(bindings, slot_out)
                                    .map_err(|e| format!("attach attn: {e}"))?
                                    .queue(&mut seq)
                                    .map_err(|e| format!("queue attn: {e}"))?;
                                let partial = out
                                    .exported(partial_out)
                                    .ok_or("attn did not export partial")?;
                                joins[r_idx] = join_out.as_ref().and_then(|j| out.exported(j));
                                if let Some(p_out) = pre_out {
                                    pre_tensors[r_idx] = out.exported(p_out);
                                }
                                ptrs.push(partial.device_address());
                                retained.push(partial);
                                *outputs = Some(out);
                            }
                            ShardedMixerGraph::Recurrent {
                                component_offset,
                                bound,
                                slot,
                                outputs,
                                hidden_in,
                                state_ports,
                                hidden_out,
                                ..
                            } => {
                                let mut bindings = bound.bindings();
                                bindings
                                    .set(&rank.charges, hidden_in, &residuals[r_idx])
                                    .map_err(|e| format!("bind recurrent hidden: {e}"))?;
                                let rec_arenas = adv_bindings
                                    .recurrent
                                    .get(*component_offset..*component_offset + 3)
                                    .ok_or_else(|| {
                                        format!(
                                            "rank {r_idx} layer {layer_idx} missing recurrent arenas at offset {component_offset}"
                                        )
                                    })?;
                                bindings
                                    .set(&rank.charges, &state_ports.window, &rec_arenas[0])
                                    .map_err(|e| format!("bind recurrent window: {e}"))?;
                                bindings
                                    .set(&rank.charges, &state_ports.delta, &rec_arenas[1])
                                    .map_err(|e| format!("bind recurrent delta: {e}"))?;
                                bindings
                                    .set(&rank.charges, &state_ports.tape, &rec_arenas[2])
                                    .map_err(|e| format!("bind recurrent tape: {e}"))?;
                                let slot_out = outputs.take().expect("recurrent outputs");
                                let out = slot
                                    .attach(bindings, slot_out)
                                    .map_err(|e| format!("attach recurrent {layer_idx}: {e}"))?
                                    .queue(&mut seq)
                                    .map_err(|e| format!("queue recurrent {layer_idx}: {e}"))?;
                                let next_res = out
                                    .exported(hidden_out)
                                    .ok_or("recurrent did not export hidden")?;
                                residual_ptrs[r_idx] = next_res.device_address();
                                residuals[r_idx] = next_res;
                                *outputs = Some(out);
                            }
                            ShardedMixerGraph::BlockAttention => {
                                return Err("unexpected BlockAttention on non-BAR pipelined path".into());
                            }
                        }
                        match seq.submit() {
                            Ok(comp) => completions.push(comp),
                            Err(e) => {
                                if matches!(classify_launch_error(&e), FailedRankDisposition::Uncertain) {
                                    *any_unfenced = true;
                                }
                                return Err(format!("submit mixer {layer_idx}: {e}"));
                            }
                        }
                    }
                    if is_attention {
                        Ok((Some(ptrs), joins))
                    } else {
                        Ok((None, joins))
                    }
                };

                let queue_ngram = |rank: &mut ShardedRank,
                                   r_idx: usize,
                                   bank_b: bool,
                                   layer_idx: usize,
                                   residuals: &mut [Tensor],
                                   residual_ptrs: &mut [u64],
                                   advance: &magnitude_state::MeshOwnedAdvance,
                                   ngram_prec: &[u64],
                                   ngram_toks: &[u64],
                                   seq: &mut NativeGraphSequence,
                                   queued_ngram_reads: &mut QueuedNGramReads,
                                   fail_after_ngram_queue: &mut Option<usize>|
                 -> Result<Option<usize>, String> {
                    let adv_bindings = advance.bindings(r_idx);
                    let g = rank
                        .pipelined_banks
                        .as_mut()
                        .expect("pipelined banks ensured")
                        .bank_mut(bank_b);
                    if let Some(ng) = &mut g.layers[layer_idx].ngram {
                        let mut b = ng.bound.bindings();
                        b.set(&rank.charges, &ng.streams_in, &residuals[r_idx])
                            .map_err(|e| format!("bind ngram streams: {e}"))?;
                        for (i, port) in ng.bank_ports.iter().enumerate() {
                            let arena = adv_bindings
                                .recurrent
                                .get(ng.component_offset + i)
                                .ok_or_else(|| {
                                    format!("layer {layer_idx} missing ngram bank arena {i}")
                                })?;
                            b.set(&rank.charges, port, arena)
                                .map_err(|e| format!("bind ngram bank {i}: {e}"))?;
                        }
                        let rows_needed = ng.hash.rows(ngram_prec, ngram_toks);
                        let (stored_step, entry_idx) = queued_ngram_reads
                            .queue(
                                &ng.stored_table,
                                crate::stored_table::StepRows::Known(vec![rows_needed]),
                            )
                            .map_err(|e| format!("queue ngram {layer_idx} stored table: {e}"))?;
                        if *fail_after_ngram_queue == Some(r_idx) {
                            *fail_after_ngram_queue = None;
                            return Err(format!(
                                "simulated pre-submit refusal after pipelined ngram StoredTable::queue on rank {r_idx}"
                            ));
                        }
                        b.set_timeline(ng.step_ports.table.gate, &stored_step.gate, stored_step.value)
                            .map_err(|e| format!("bind ngram {layer_idx} gate: {e}"))?;
                        b.set_timeline(ng.step_ports.table.read, &stored_step.read, stored_step.value)
                            .map_err(|e| format!("bind ngram {layer_idx} read: {e}"))?;
                        let os = ng.outputs.take().expect("ngram outputs");
                        let out = ng
                            .slot
                            .attach(b, os)
                            .map_err(|e| format!("attach ngram {layer_idx}: {e}"))?
                            .queue(seq)
                            .map_err(|e| format!("queue ngram {layer_idx}: {e}"))?;
                        let next_res = out
                            .exported(&ng.streams_out)
                            .ok_or("ngram graph did not export streams")?;
                        residual_ptrs[r_idx] = next_res.device_address();
                        residuals[r_idx] = next_res;
                        ng.outputs = Some(out);
                        return Ok(Some(entry_idx));
                    }
                    Ok(None)
                };

                let submit_post_ffn_hc_ngram = |ranks: &mut [ShardedRank],
                                                bank_b: bool,
                                                prev_layer_idx: usize,
                                                ffn_joins: Vec<Option<Tensor>>,
                                                residuals: &mut [Tensor],
                                                residual_ptrs: &mut [u64],
                                                advance: &magnitude_state::MeshOwnedAdvance,
                                                ngram_prec: &[u64],
                                                ngram_toks: &[u64],
                                                completions: &mut Vec<NativeGraphCompletion>,
                                                queued_ngram_reads: &mut QueuedNGramReads,
                                                fail_after_ngram_queue: &mut Option<usize>,
                                                any_unfenced: &mut bool|
                 -> Result<(), String> {
                    let has_post_work = {
                        let layer0 = &ranks[0]
                            .pipelined_banks
                            .as_ref()
                            .expect("pipelined banks")
                            .bank_a
                            .layers[prev_layer_idx];
                        layer0.ffn.as_ref().is_some_and(|f| f.hc_join().is_some())
                            || layer0.ngram.is_some()
                    };
                    if !has_post_work {
                        return Ok(());
                    }
                    for (r_idx, rank) in ranks.iter_mut().enumerate() {
                        let mut seq = rank.device.native_sequence(NativeQueue::Compute);
                        {
                            let g = rank
                                .pipelined_banks
                                .as_mut()
                                .expect("pipelined banks ensured")
                                .bank_mut(bank_b);
                            if let Some(ffn) = &mut g.layers[prev_layer_idx].ffn {
                                if let Some(join_g) = ffn.hc_join_mut() {
                                    let jt = ffn_joins[r_idx].as_ref().expect("ffn join");
                                    let mut b = join_g.bound.bindings();
                                    b.set(&rank.charges, &join_g.streams_in, &residuals[r_idx])
                                        .map_err(|e| e.to_string())?;
                                    b.set(&rank.charges, &join_g.join_in, jt)
                                        .map_err(|e| e.to_string())?;
                                    let os = join_g.outputs.take().expect("hc_join outputs");
                                    let out = join_g
                                        .slot
                                        .attach(b, os)
                                        .map_err(|e| format!("attach ffn hc_join: {e}"))?
                                        .queue(&mut seq)
                                        .map_err(|e| format!("queue ffn hc_join: {e}"))?;
                                    let next_res = out
                                        .exported(&join_g.streams_out)
                                        .ok_or("ffn hc_join did not export streams")?;
                                    residual_ptrs[r_idx] = next_res.device_address();
                                    residuals[r_idx] = next_res;
                                    join_g.outputs = Some(out);
                                }
                            }
                        }
                        let ngram_idx = queue_ngram(
                            rank,
                            r_idx,
                            bank_b,
                            prev_layer_idx,
                            residuals,
                            residual_ptrs,
                            advance,
                            ngram_prec,
                            ngram_toks,
                            &mut seq,
                            queued_ngram_reads,
                            fail_after_ngram_queue,
                        )?;
                        if !seq.is_empty() {
                            match seq.submit() {
                                Ok(comp) => {
                                    if let Some(idx) = ngram_idx {
                                        queued_ngram_reads.mark_issued(&[idx]);
                                    }
                                    completions.push(comp);
                                }
                                Err(e) => {
                                    if matches!(classify_launch_error(&e), FailedRankDisposition::Uncertain) {
                                        *any_unfenced = true;
                                        if let Some(idx) = ngram_idx {
                                            queued_ngram_reads.mark_uncertain(&[idx]);
                                        }
                                    }
                                    return Err(format!("submit post ffn hc/ngram {prev_layer_idx}: {e}"));
                                }
                            }
                        }
                    }
                    Ok(())
                };

                let submit_ffn = |ranks: &mut [ShardedRank],
                                  bank_b: bool,
                                  layer_idx: usize,
                                  attn_joins: Vec<Option<Tensor>>,
                                  residuals: &mut [Tensor],
                                  residual_ptrs: &mut [u64],
                                  pre_tensors: &mut [Option<Tensor>],
                                  advance: &magnitude_state::MeshOwnedAdvance,
                                  ngram_prec: &[u64],
                                  ngram_toks: &[u64],
                                  completions: &mut Vec<NativeGraphCompletion>,
                                  retained: &mut Vec<Tensor>,
                                  queued_ngram_reads: &mut QueuedNGramReads,
                                  fail_after_ngram_queue: &mut Option<usize>,
                                  any_unfenced: &mut bool|
                 -> Result<(Option<Vec<u64>>, Vec<Option<Tensor>>), String> {
                    let (ffn_sharded, has_layer_ngram) = {
                        let l0 = &ranks[0]
                            .pipelined_banks
                            .as_ref()
                            .expect("pipelined banks ensured")
                            .bank_a
                            .layers[layer_idx];
                        (
                            l0.ffn.as_ref().map(ShardedFfnGraph::sharded),
                            l0.ngram.is_some(),
                        )
                    };
                    let mut ptrs = Vec::with_capacity(ranks.len());
                    let mut ffn_joins: Vec<Option<Tensor>> = vec![None; ranks.len()];
                    for (r_idx, rank) in ranks.iter_mut().enumerate() {
                        let mut seq = rank.device.native_sequence(NativeQueue::Compute);
                        {
                            let g = rank
                                .pipelined_banks
                                .as_mut()
                                .expect("pipelined banks ensured")
                                .bank_mut(bank_b);
                            if let ShardedMixerGraph::Attention {
                                hc_join: Some(join_g),
                                ..
                            } = &mut g.layers[layer_idx].mixer
                            {
                                let jt = attn_joins[r_idx].as_ref().expect("attn join");
                                let mut b = join_g.bound.bindings();
                                b.set(&rank.charges, &join_g.streams_in, &residuals[r_idx])
                                    .map_err(|e| e.to_string())?;
                                b.set(&rank.charges, &join_g.join_in, jt)
                                    .map_err(|e| e.to_string())?;
                                let os = join_g.outputs.take().expect("hc_join outputs");
                                let out = join_g
                                    .slot
                                    .attach(b, os)
                                    .map_err(|e| format!("attach attn hc_join: {e}"))?
                                    .queue(&mut seq)
                                    .map_err(|e| format!("queue attn hc_join: {e}"))?;
                                let next_res = out
                                    .exported(&join_g.streams_out)
                                    .ok_or("attn hc_join did not export streams")?;
                                residual_ptrs[r_idx] = next_res.device_address();
                                residuals[r_idx] = next_res;
                                join_g.outputs = Some(out);
                            }
                            if let Some(ffn_g) = &mut g.layers[layer_idx].ffn {
                                let ffn = ffn_g.as_whole_mut();
                                let mut bindings = ffn.bound.bindings();
                                bindings
                                    .set(&rank.charges, &ffn.hidden_in, &residuals[r_idx])
                                    .map_err(|e| format!("bind ffn hidden: {e}"))?;
                                if let (Some(p_port), Some(p_val)) = (&ffn.pre_in, &pre_tensors[r_idx]) {
                                    bindings
                                        .set(&rank.charges, p_port, p_val)
                                        .map_err(|e| format!("bind ffn pre: {e}"))?;
                                }
                                let slot_out = ffn.outputs.take().expect("ffn outputs");
                                let out = ffn
                                    .slot
                                    .attach(bindings, slot_out)
                                    .map_err(|e| format!("attach ffn: {e}"))?
                                    .queue(&mut seq)
                                    .map_err(|e| format!("queue ffn: {e}"))?;
                                let out_t = out
                                    .exported(&ffn.output)
                                    .ok_or("ffn did not export output")?;
                                ffn_joins[r_idx] = ffn.join_out.as_ref().and_then(|j| out.exported(j));
                                if let Some(p_out) = &ffn.pre_out {
                                    pre_tensors[r_idx] = out.exported(p_out);
                                }
                                if ffn.sharded {
                                    ptrs.push(out_t.device_address());
                                    retained.push(out_t);
                                } else {
                                    residual_ptrs[r_idx] = out_t.device_address();
                                    residuals[r_idx] = out_t;
                                }
                                ffn.outputs = Some(out);
                            }
                        }
                        let ngram_idx = if ffn_sharded != Some(true) && has_layer_ngram {
                            queue_ngram(
                                rank,
                                r_idx,
                                bank_b,
                                layer_idx,
                                residuals,
                                residual_ptrs,
                                advance,
                                ngram_prec,
                                ngram_toks,
                                &mut seq,
                                queued_ngram_reads,
                                fail_after_ngram_queue,
                            )?
                        } else {
                            None
                        };
                        if !seq.is_empty() {
                            match seq.submit() {
                                Ok(comp) => {
                                    if let Some(idx) = ngram_idx {
                                        queued_ngram_reads.mark_issued(&[idx]);
                                    }
                                    completions.push(comp);
                                }
                                Err(e) => {
                                    if matches!(classify_launch_error(&e), FailedRankDisposition::Uncertain) {
                                        *any_unfenced = true;
                                        if let Some(idx) = ngram_idx {
                                            queued_ngram_reads.mark_uncertain(&[idx]);
                                        }
                                    }
                                    return Err(format!("submit ffn: {e}"));
                                }
                            }
                        }
                    }
                    if ffn_sharded == Some(true) {
                        Ok((Some(ptrs), ffn_joins))
                    } else {
                        Ok((None, ffn_joins))
                    }
                };

                type PendingFfn = (usize, Vec<u64>, Vec<Option<Tensor>>);
                let mut prev_ffn_a: Option<PendingFfn> = None;
                let mut prev_ffn_b: Option<PendingFfn> = None;
                for layer_idx in 0..num_layers {
                    if let Some((prev_l, prev_ptrs, prev_joins)) = prev_ffn_a.take() {
                        let dst_a = if is_hc { &hc_red_a_ptrs } else { &residual_a_ptrs };
                        unsafe {
                            self.device_group
                                .collectives_mut()
                                .pipelined_all_reduce_finish(
                                    0,
                                    batch_elems,
                                    &prev_ptrs,
                                    dst_a,
                                    &compute_streams,
                                )
                                .map_err(|e| format!("pipelined AR finish A ffn: {e}"))?;
                        }
                        submit_post_ffn_hc_ngram(
                            &mut self.ranks,
                            false,
                            prev_l,
                            prev_joins,
                            &mut residual_a,
                            &mut residual_a_ptrs,
                            &advance,
                            &ngram_preceding_a,
                            &ngram_toks_a_u64,
                            &mut completions,
                            &mut queued_ngram_reads,
                            &mut fail_after_ngram_queue,
                            &mut any_unfenced,
                        )?;
                    }
                    let (attn_a_ptrs, attn_a_joins) = submit_mixer(
                        &mut self.ranks,
                        false,
                        layer_idx,
                        &mut residual_a,
                        &mut residual_a_ptrs,
                        &mut pre_a,
                        &advance,
                        &mut completions,
                        &mut retained_tensors,
                        &mut any_unfenced,
                    )?;
                    if let Some(ref ptrs_a) = attn_a_ptrs {
                        unsafe {
                            self.device_group
                                .collectives_mut()
                                .pipelined_all_reduce_start(0, batch_elems, ptrs_a, &compute_streams, !split)
                                .map_err(|e| format!("pipelined AR start A attn: {e}"))?;
                        }
                    }

                    let attn_b_res = if split {
                        if let Some((prev_l, prev_ptrs, prev_joins)) = prev_ffn_b.take() {
                            let dst_b = if is_hc { &hc_red_b_ptrs } else { &residual_b_ptrs };
                            unsafe {
                                self.device_group
                                    .collectives_mut()
                                    .pipelined_all_reduce_finish(
                                        1,
                                        batch_elems,
                                        &prev_ptrs,
                                        dst_b,
                                        &compute_streams,
                                    )
                                    .map_err(|e| format!("pipelined AR finish B ffn: {e}"))?;
                            }
                            submit_post_ffn_hc_ngram(
                                &mut self.ranks,
                                true,
                                prev_l,
                                prev_joins,
                                &mut residual_b,
                                &mut residual_b_ptrs,
                                &advance,
                                &ngram_preceding_b,
                                &ngram_toks_b_u64,
                                &mut completions,
                                &mut queued_ngram_reads,
                            &mut fail_after_ngram_queue,
                                &mut any_unfenced,
                            )?;
                        }
                        let (attn_b_ptrs, attn_b_joins) = submit_mixer(
                            &mut self.ranks,
                            true,
                            layer_idx,
                            &mut residual_b,
                            &mut residual_b_ptrs,
                            &mut pre_b,
                            &advance,
                            &mut completions,
                            &mut retained_tensors,
                            &mut any_unfenced,
                        )?;
                        if let Some(ref ptrs_b) = attn_b_ptrs {
                            unsafe {
                                self.device_group
                                    .collectives_mut()
                                    .pipelined_all_reduce_start(1, batch_elems, ptrs_b, &compute_streams, false)
                                    .map_err(|e| format!("pipelined AR start B attn: {e}"))?;
                            }
                        }
                        Some((attn_b_ptrs, attn_b_joins))
                    } else {
                        None
                    };

                    // Finish A attn AR (overlapped with Mixer_B when split), run FFN_A, start A ffn AR.
                    if let Some(ref ptrs_a) = attn_a_ptrs {
                        let dst_a = if is_hc { &hc_red_a_ptrs } else { &residual_a_ptrs };
                        unsafe {
                            self.device_group
                                .collectives_mut()
                                .pipelined_all_reduce_finish(
                                    0,
                                    batch_elems,
                                    ptrs_a,
                                    dst_a,
                                    &compute_streams,
                                )
                                .map_err(|e| format!("pipelined AR finish A attn: {e}"))?;
                        }
                    }
                    let (ffn_a_ptrs, ffn_a_joins) = submit_ffn(
                        &mut self.ranks,
                        false,
                        layer_idx,
                        attn_a_joins,
                        &mut residual_a,
                        &mut residual_a_ptrs,
                        &mut pre_a,
                        &advance,
                        &ngram_preceding_a,
                        &ngram_toks_a_u64,
                        &mut completions,
                        &mut retained_tensors,
                        &mut queued_ngram_reads,
                            &mut fail_after_ngram_queue,
                        &mut any_unfenced,
                    )?;
                    if let Some(ptrs_a) = ffn_a_ptrs {
                        unsafe {
                            self.device_group
                                .collectives_mut()
                                .pipelined_all_reduce_start(0, batch_elems, &ptrs_a, &compute_streams, !split)
                                .map_err(|e| format!("pipelined AR start A ffn: {e}"))?;
                        }
                        prev_ffn_a = Some((layer_idx, ptrs_a, ffn_a_joins));
                    }

                    // Finish B attn AR (overlapped with FFN_A), run FFN_B, start B ffn AR.
                    if let Some((attn_b_ptrs, attn_b_joins)) = attn_b_res {
                        if let Some(ref ptrs_b) = attn_b_ptrs {
                            let dst_b = if is_hc { &hc_red_b_ptrs } else { &residual_b_ptrs };
                            unsafe {
                                self.device_group
                                    .collectives_mut()
                                    .pipelined_all_reduce_finish(
                                        1,
                                        batch_elems,
                                        ptrs_b,
                                        dst_b,
                                        &compute_streams,
                                    )
                                    .map_err(|e| format!("pipelined AR finish B attn: {e}"))?;
                            }
                        }
                        let (ffn_b_ptrs, ffn_b_joins) = submit_ffn(
                            &mut self.ranks,
                            true,
                            layer_idx,
                            attn_b_joins,
                            &mut residual_b,
                            &mut residual_b_ptrs,
                            &mut pre_b,
                            &advance,
                            &ngram_preceding_b,
                            &ngram_toks_b_u64,
                            &mut completions,
                            &mut retained_tensors,
                            &mut queued_ngram_reads,
                            &mut fail_after_ngram_queue,
                            &mut any_unfenced,
                        )?;
                        if let Some(ptrs_b) = ffn_b_ptrs {
                            unsafe {
                                self.device_group
                                    .collectives_mut()
                                    .pipelined_all_reduce_start(1, batch_elems, &ptrs_b, &compute_streams, false)
                                    .map_err(|e| format!("pipelined AR start B ffn: {e}"))?;
                            }
                            prev_ffn_b = Some((layer_idx, ptrs_b, ffn_b_joins));
                        }
                    }
                }

                // Finish final A (and B when split) FFN AllReduces (+ HC join / NGram) before collapse & readout.
                if let Some((prev_l, prev_ptrs, prev_joins)) = prev_ffn_a.take() {
                    let dst_a = if is_hc { &hc_red_a_ptrs } else { &residual_a_ptrs };
                    unsafe {
                        self.device_group
                            .collectives_mut()
                            .pipelined_all_reduce_finish(
                                0,
                                batch_elems,
                                &prev_ptrs,
                                dst_a,
                                &compute_streams,
                            )
                            .map_err(|e| format!("pipelined AR finish final A: {e}"))?;
                    }
                    submit_post_ffn_hc_ngram(
                        &mut self.ranks,
                        false,
                        prev_l,
                        prev_joins,
                        &mut residual_a,
                        &mut residual_a_ptrs,
                        &advance,
                        &ngram_preceding_a,
                        &ngram_toks_a_u64,
                        &mut completions,
                        &mut queued_ngram_reads,
                            &mut fail_after_ngram_queue,
                        &mut any_unfenced,
                    )?;
                }
                if let Some((prev_l, prev_ptrs, prev_joins)) = prev_ffn_b.take() {
                    let dst_b = if is_hc { &hc_red_b_ptrs } else { &residual_b_ptrs };
                    unsafe {
                        self.device_group
                            .collectives_mut()
                            .pipelined_all_reduce_finish(
                                1,
                                batch_elems,
                                &prev_ptrs,
                                dst_b,
                                &compute_streams,
                            )
                            .map_err(|e| format!("pipelined AR finish final B: {e}"))?;
                    }
                    submit_post_ffn_hc_ngram(
                        &mut self.ranks,
                        true,
                        prev_l,
                        prev_joins,
                        &mut residual_b,
                        &mut residual_b_ptrs,
                        &advance,
                        &ngram_preceding_b,
                        &ngram_toks_b_u64,
                        &mut completions,
                        &mut queued_ngram_reads,
                            &mut fail_after_ngram_queue,
                        &mut any_unfenced,
                    )?;
                }

                // Optional HyperConnections exit collapse (`[batch_rows, S*H]` -> `[batch_rows, H]`).
                if is_hc {
                    for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                        let mut seq = rank.device.native_sequence(NativeQueue::Compute);
                        for &bank_b in banks_to_run {
                            if split && !bank_b && !want_all_rows {
                                continue;
                            }
                            let g = rank
                                .pipelined_banks
                                .as_mut()
                                .expect("pipelined banks ensured")
                                .bank_mut(bank_b);
                            if let Some(collapse) = &mut g.hc_collapse {
                                let res_in = if bank_b { &residual_b[r_idx] } else { &residual_a[r_idx] };
                                let pre_in_v = if bank_b { &pre_b[r_idx] } else { &pre_a[r_idx] };
                                let mut b = collapse.bound.bindings();
                                b.set(&rank.charges, &collapse.streams_in, res_in)
                                    .map_err(|e| format!("bind hc collapse streams: {e}"))?;
                                if let (Some(p_port), Some(p_val)) = (&collapse.pre_in, pre_in_v) {
                                    b.set(&rank.charges, p_port, p_val)
                                        .map_err(|e| format!("bind hc collapse pre: {e}"))?;
                                }
                                let os = collapse.outputs.take().expect("hc collapse outputs");
                                let out = collapse
                                    .slot
                                    .attach(b, os)
                                    .map_err(|e| format!("attach hc collapse: {e}"))?
                                    .queue(&mut seq)
                                    .map_err(|e| format!("queue hc collapse: {e}"))?;
                                let next_res = out
                                    .exported(&collapse.hidden_out)
                                    .ok_or("hc collapse did not export hidden")?;
                                if bank_b {
                                    residual_b_ptrs[r_idx] = next_res.device_address();
                                    residual_b[r_idx] = next_res;
                                } else {
                                    residual_a_ptrs[r_idx] = next_res.device_address();
                                    residual_a[r_idx] = next_res;
                                }
                                collapse.outputs = Some(out);
                            }
                        }
                        if !seq.is_empty() {
                            match seq.submit() {
                                Ok(comp) => completions.push(comp),
                                Err(e) => {
                                    if matches!(classify_launch_error(&e), FailedRankDisposition::Uncertain) {
                                        any_unfenced = true;
                                    }
                                    return Err(format!("submit hc collapse: {e}"));
                                }
                            }
                        }
                    }
                }
            }

            // 3. Readout on the final bank (`residual_b` when split, `residual_a`
            //    when unsplit, last row = token M-1) unless `all_row_logits_out`
            //    will project every row below.
            let mut logit_tensors: Vec<Option<Tensor>> = Vec::with_capacity(p);
            if !want_all_rows {
                let mut logit_ptrs: Vec<Option<u64>> = Vec::with_capacity(p);
                let mut logit_counts: Vec<usize> = Vec::with_capacity(p);
                let readout_residuals = if split { &residual_b } else { &residual_a };
                for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                    let mut seq = rank.device.native_sequence(NativeQueue::Compute);
                    let g = rank
                        .pipelined_banks
                        .as_mut()
                        .expect("pipelined banks ensured")
                        .bank_mut(split);
                    if let Some(readout) = &mut g.readout {
                        let mut bindings = readout.bound.bindings();
                        bindings
                            .set(&rank.charges, &readout.hidden_in, &readout_residuals[r_idx])
                            .map_err(|e| format!("bind readout hidden: {e}"))?;
                        let slot_out = readout.outputs.take().expect("readout outputs");
                        let out = readout
                            .slot
                            .attach(bindings, slot_out)
                            .map_err(|e| format!("attach readout: {e}"))?
                            .queue(&mut seq)
                            .map_err(|e| format!("queue readout: {e}"))?;
                        let logits = out
                            .exported(&readout.logits_out)
                            .ok_or("readout did not export logits")?;
                        logit_ptrs.push(Some(logits.device_address()));
                        logit_counts.push(rank.vocab_len as usize);
                        argmax_participated[r_idx] = true;
                        logit_tensors.push(Some(logits));
                        readout.outputs = Some(out);
                        match seq.submit() {
                            Ok(comp) => completions.push(comp),
                            Err(e) => {
                                if matches!(classify_launch_error(&e), FailedRankDisposition::Uncertain) {
                                    any_unfenced = true;
                                }
                                return Err(format!("submit readout: {e}"));
                            }
                        }
                    } else {
                        logit_ptrs.push(None);
                        logit_counts.push(0);
                        logit_tensors.push(None);
                    }
                }
                if !collect_full_logits {
                    unsafe {
                        self.device_group
                            .collectives()
                            .enqueue_argmax_f32_on_streams(&logit_ptrs, &logit_counts, &compute_streams)
                            .map_err(|e| format!("enqueue argmax: {e}"))?;
                    }
                    argmax_enqueued = true;
                }
            }
            Ok(logit_tensors)
        })();

        let t2 = Instant::now();
        let mut wait_err: Option<String> = None;
        let mut drain_ok = false;
        if !any_unfenced {
            for comp in completions.drain(..) {
                if let Err(e) = comp.wait() {
                    if wait_err.is_none() {
                        wait_err = Some(format!("GPU completion failed: {e}"));
                    }
                }
            }
            if argmax_enqueued {
                if let Err(e) = self
                    .device_group
                    .collectives()
                    .wait_argmax_f32(&argmax_participated)
                {
                    if wait_err.is_none() {
                        wait_err = Some(format!("wait argmax failed: {e}"));
                    }
                }
            }
            let drain_res = if matches!(injected_fault, Some(PipelinedPrefillFault::OnDrain)) {
                self.device_group
                    .collectives_mut()
                    .quarantine_pipelined_prefill();
                Err(seismic_collectives::CollectiveError::Backend(
                    "simulated pipelined prefill drain failure".into(),
                ))
            } else {
                unsafe {
                    self.device_group
                        .collectives_mut()
                        .pipelined_all_reduce_drain(&compute_streams)
                }
            };
            match drain_res {
                Ok(()) => {
                    drain_ok = true;
                }
                Err(e) => {
                    if wait_err.is_none() {
                        wait_err = Some(format!("pipelined AR drain failed: {e}"));
                    }
                }
            }
        }
        let t3 = Instant::now();
        let gpu_quiesced = !any_unfenced && drain_ok && wait_err.is_none();
        if let Err(e) = queued_ngram_reads.finish(gpu_quiesced, "pipelined prefill unfenced") {
            if step_result.is_ok() {
                step_result = Err(e);
            }
        }

        let logit_tensors = match (step_result, wait_err) {
            (Ok(v), None) if drain_ok && !any_unfenced => v,
            (step_res, wait_res) => {
                let err_msg = match (step_res, wait_res) {
                    (Err(e), _) => e,
                    (Ok(logits), Some(e)) => {
                        if any_unfenced || !drain_ok {
                            std::mem::forget(logits);
                        }
                        e
                    }
                    (Ok(logits), None) => {
                        if any_unfenced || !drain_ok {
                            std::mem::forget(logits);
                        }
                        "pipelined prefill did not prove GPU quiescence".into()
                    }
                };
                if any_unfenced || !drain_ok {
                    // Never recycle or drop leases/staging/banks when GPU work
                    // on either compute or Copy-Engine streams is not proven
                    // quiesced.
                    std::mem::forget(scratch_bank);
                    std::mem::forget(pre_a);
                    std::mem::forget(pre_b);
                    self.quarantine_pipelined_prefill(
                        completions,
                        retained_tensors,
                        residual_a,
                        residual_b,
                    );
                } else {
                    drop(scratch_bank);
                    drop(pre_a);
                    drop(pre_b);
                    drop(completions);
                    drop(retained_tensors);
                    drop(residual_a);
                    drop(residual_b);
                    for rank in self.ranks.iter_mut() {
                        let ok = rank
                            .pipelined_banks
                            .as_mut()
                            .is_none_or(|banks| banks.recycle().is_ok());
                        if !ok {
                            rank.pipelined_banks = None;
                        }
                    }
                }
                let seq_back = self.mesh_state.abort(advance);
                return Err((seq_back, err_msg));
            }
        };
        drop(scratch_bank);
        drop(pre_a);
        drop(pre_b);

        // Optional all-row teacher-forced readout across every row of bank A
        // (`0..half`) and bank B (`half..M`) after both residuals are drained.
        if let Some(all_rows) = all_row_logits_out.as_deref_mut() {
            let mut readout_unfenced = false;
            let mut pending_row_comps: Vec<NativeGraphCompletion> = Vec::with_capacity(p);
            let mut pending_row_logits: Vec<Option<Tensor>> = Vec::with_capacity(p);
            let all_readout_res: Result<(), String> = (|| {
                for &bank_b in banks_to_run {
                    let residuals = if bank_b { &residual_b } else { &residual_a };
                    for row_idx in 0..batch_usize {
                        let row_bytes = (row_idx as i32).to_le_bytes();
                        pending_row_comps.clear();
                        pending_row_logits.clear();
                        for (r_idx, rank) in self.ranks.iter_mut().enumerate() {
                            if r_idx == 1 {
                                if let Some(
                                    PipelinedPrefillFault::AllRowReadoutAfterFirstRankIssue {
                                        bank_b: fb,
                                        row_idx: fr,
                                        unfenced,
                                    },
                                ) = injected_fault
                                {
                                    if fb == bank_b && fr == row_idx {
                                        if unfenced {
                                            readout_unfenced = true;
                                        }
                                        return Err(format!(
                                            "simulated all-row readout fault on rank 1 bank_b={bank_b} row={row_idx} (unfenced={unfenced})"
                                        ));
                                    }
                                }
                            }
                            let mut seq = rank.device.native_sequence(NativeQueue::Compute);
                            let g = rank
                                .pipelined_banks
                                .as_mut()
                                .expect("pipelined banks ensured")
                                .bank_mut(bank_b);
                            g.out_row_buf
                                .write_from_host(&row_bytes)
                                .map_err(|e| format!("write out_row_buf[{row_idx}]: {e}"))?;
                            if let Some(readout) = &mut g.readout {
                                let mut bindings = readout.bound.bindings();
                                bindings
                                    .set(&rank.charges, &readout.hidden_in, &residuals[r_idx])
                                    .map_err(|e| format!("bind readout hidden: {e}"))?;
                                let slot_out = readout.outputs.take().expect("readout outputs");
                                let out = readout
                                    .slot
                                    .attach(bindings, slot_out)
                                    .map_err(|e| format!("attach readout: {e}"))?
                                    .queue(&mut seq)
                                    .map_err(|e| format!("queue readout: {e}"))?;
                                let logits = out
                                    .exported(&readout.logits_out)
                                    .ok_or("readout did not export logits")?;
                                pending_row_logits.push(Some(logits));
                                readout.outputs = Some(out);
                                match seq.submit() {
                                    Ok(comp) => pending_row_comps.push(comp),
                                    Err(e) => {
                                        if matches!(
                                            classify_launch_error(&e),
                                            FailedRankDisposition::Uncertain
                                        ) {
                                            readout_unfenced = true;
                                        }
                                        return Err(format!("submit all-row readout: {e}"));
                                    }
                                }
                            } else {
                                pending_row_logits.push(None);
                            }
                        }
                        let mut wait_err: Option<String> = None;
                        for comp in pending_row_comps.drain(..) {
                            if let Err(e) = comp.wait() {
                                readout_unfenced = true;
                                if wait_err.is_none() {
                                    wait_err = Some(format!("wait all-row readout: {e}"));
                                }
                            }
                        }
                        if let Some(e) = wait_err {
                            return Err(e);
                        }
                        let mut full = vec![0.0f32; self.vocab as usize];
                        for (r_idx, logit_opt) in pending_row_logits.iter().enumerate() {
                            let Some(logit_t) = logit_opt.as_ref() else {
                                continue;
                            };
                            let rank = &self.ranks[r_idx];
                            let raw_bytes = logit_t
                                .read_to_host()
                                .map_err(|e| format!("rank {r_idx} read all-row logits: {e}"))?;
                            let local_logits: Vec<f32> = raw_bytes
                                .chunks_exact(4)
                                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect();
                            let start = rank.vocab_start as usize;
                            let end = start + local_logits.len();
                            full[start..end].copy_from_slice(&local_logits);
                        }
                        pending_row_logits.clear();
                        for rank in self.ranks.iter_mut() {
                            let g = rank
                                .pipelined_banks
                                .as_mut()
                                .expect("pipelined banks ensured")
                                .bank_mut(bank_b);
                            if let Some(readout) = &mut g.readout {
                                recycle_outputs(&mut readout.outputs, &readout.plan)?;
                            }
                        }
                        all_rows.push(full);
                    }
                    // Restore default last-row index on this bank.
                    let last_row_bytes = ((batch_usize - 1) as i32).to_le_bytes();
                    for rank in self.ranks.iter_mut() {
                        let g = rank
                            .pipelined_banks
                            .as_mut()
                            .expect("pipelined banks ensured")
                            .bank_mut(bank_b);
                        g.out_row_buf
                            .write_from_host(&last_row_bytes)
                            .map_err(|e| format!("restore out_row_buf: {e}"))?;
                    }
                }
                Ok(())
            })();
            // Drain any in-flight per-row completions (e.g. rank 0 submitted
            // before rank 1 failed with a recoverable error) to prove GPU
            // quiescence before releasing or discarding banks.
            let mut drain_wait_err: Option<String> = None;
            if !readout_unfenced {
                for comp in pending_row_comps.drain(..) {
                    if let Err(e) = comp.wait() {
                        readout_unfenced = true;
                        if drain_wait_err.is_none() {
                            drain_wait_err = Some(format!("wait all-row readout drain: {e}"));
                        }
                    }
                }
            }
            let combined_err = all_readout_res
                .err()
                .or(drain_wait_err);
            if readout_unfenced {
                std::mem::forget(logit_tensors);
                std::mem::forget(pending_row_logits);
                self.quarantine_pipelined_prefill(
                    pending_row_comps,
                    retained_tensors,
                    residual_a,
                    residual_b,
                );
                let seq_back = self.mesh_state.abort(advance);
                return Err((
                    seq_back,
                    combined_err.unwrap_or_else(|| {
                        "all-row readout did not prove GPU quiescence".into()
                    }),
                ));
            }
            drop(pending_row_logits);
            drop(logit_tensors);
            drop(retained_tensors);
            drop(residual_a);
            drop(residual_b);
            if let Some(e) = combined_err {
                // GPU is proven quiesced, but `out_row_buf` or `readout.outputs`
                // may be dirty from a mid-loop failure: discard banks so the
                // next same-shape request rebuilds clean banks.
                for rank in self.ranks.iter_mut() {
                    rank.pipelined_banks = None;
                }
                let seq_back = self.mesh_state.abort(advance);
                return Err((seq_back, e));
            }
            let recycle_res: Result<(), String> = (|| {
                for rank in self.ranks.iter_mut() {
                    if let Some(banks) = &mut rank.pipelined_banks {
                        banks.recycle()?;
                    }
                }
                Ok(())
            })();
            if let Err(e) = recycle_res {
                for rank in self.ranks.iter_mut() {
                    rank.pipelined_banks = None;
                }
                let seq_back = self.mesh_state.abort(advance);
                return Err((seq_back, e));
            }
            let mut next_seq = match self.mesh_state.commit_all(advance) {
                Ok(MeshAdvanceResolution::Committed(next_seq)) => next_seq,
                Ok(_) => unreachable!("MeshStateStore::commit_all always returns Committed"),
                Err((seq_back, e)) => return Err((seq_back, format!("mesh KV commit: {e}"))),
            };
            if has_ngram {
                next_seq.record_committed_tokens(tokens);
            }
            let argmax_token = all_rows
                .last()
                .and_then(|v| {
                    v.iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.total_cmp(b))
                        .map(|(i, _)| i as u32)
                })
                .unwrap_or(0);
            let wall_ms = t0.elapsed().as_secs_f64() * 1e3;
            return Ok((
                next_seq,
                MeshStepOutput {
                    argmax_token,
                    reduction: None,
                    full_logits: all_rows.last().cloned(),
                    timing: MeshStepTiming {
                        host_enqueue_ms: 0.0,
                        host_upload_ms: 0.0,
                        host_queue_ms: 0.0,
                        host_submit_ms: 0.0,
                        device_drain_ms: 0.0,
                        first_launch_to_last_done_ms: 0.0,
                        readout_ms: 0.0,
                        other_host_ms: 0.0,
                        wall_ms,
                    },
                },
            ));
        }

        let t4 = Instant::now();
        let readout_res: Result<(u32, Option<GlobalLogitReduction>, Option<Vec<f32>>), String> =
            if !collect_full_logits {
                (|| {
                    let mut shards = Vec::with_capacity(p);
                    for (r_idx, &active) in argmax_participated.iter().enumerate() {
                        if !active {
                            continue;
                        }
                        let (local_val, local_idx) = self
                            .device_group
                            .collectives()
                            .read_argmax_f32(r_idx)
                            .map_err(|e| format!("rank {r_idx} read argmax: {e}"))?;
                        shards.push((r_idx, self.ranks[r_idx].vocab_start, local_val, local_idx));
                    }
                    let best_token = reduce_shard_argmax(&shards)?;
                    Ok((best_token, None, None))
                })()
            } else {
                (|| {
                    let mut summaries = Vec::with_capacity(p);
                    let mut full = vec![0.0f32; self.vocab as usize];
                    for (r_idx, logit_opt) in logit_tensors.iter().enumerate() {
                        let rank = &self.ranks[r_idx];
                        let Some(logit_t) = logit_opt.as_ref() else {
                            continue;
                        };
                        let raw_bytes = logit_t
                            .read_to_host()
                            .map_err(|e| format!("rank {r_idx} read logits: {e}"))?;
                        let local_logits: Vec<f32> = raw_bytes
                            .chunks_exact(4)
                            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                            .collect();
                        let shard = crate::mesh::VocabShard {
                            range: magnitude_cost_model::IndexRange::new(
                                rank.vocab_start,
                                rank.vocab_start + rank.vocab_len,
                            ),
                            alignment: self.shard_plan.ranks[r_idx].vocab.alignment,
                            total_vocab: self.vocab,
                        };
                        let summary = LocalLogitSummary::from_local_logits(
                            r_idx,
                            &shard,
                            &local_logits,
                            1.0,
                            64,
                        )?;
                        summaries.push(summary);
                        let start = rank.vocab_start as usize;
                        let end = start + local_logits.len();
                        full[start..end].copy_from_slice(&local_logits);
                    }
                    let reduction = GlobalLogitReduction::reduce(&summaries, 1.0, 64)?;
                    let argmax_token = reduction
                        .argmax_token()
                        .ok_or("GlobalLogitReduction produced no argmax token")?;
                    Ok((argmax_token, Some(reduction), Some(full)))
                })()
            };
        let t5 = Instant::now();

        drop(logit_tensors);
        drop(retained_tensors);
        drop(residual_a);
        drop(residual_b);
        let recycle_res: Result<(), String> = (|| {
            for rank in self.ranks.iter_mut() {
                if let Some(banks) = &mut rank.pipelined_banks {
                    banks.recycle()?;
                }
            }
            Ok(())
        })();
        let (argmax_token, reduction, full_logits) = match (readout_res, recycle_res) {
            (Ok(v), Ok(())) => v,
            (Err(e), _) | (Ok(_), Err(e)) => {
                for rank in self.ranks.iter_mut() {
                    rank.pipelined_banks = None;
                }
                let seq_back = self.mesh_state.abort(advance);
                return Err((seq_back, e));
            }
        };

        let mut next_seq = match self.mesh_state.commit_all(advance) {
            Ok(MeshAdvanceResolution::Committed(next_seq)) => next_seq,
            Ok(_) => unreachable!("MeshStateStore::commit_all always returns Committed"),
            Err((seq_back, e)) => return Err((seq_back, format!("mesh KV commit: {e}"))),
        };
        if has_ngram {
            next_seq.record_committed_tokens(tokens);
        }
        let t6 = Instant::now();

        let host_upload_ms = (t_upload_end - t1).as_secs_f64() * 1e3;
        let host_enqueue_ms = (t2 - t1).as_secs_f64() * 1e3;
        let host_submit_ms = (t2 - t_upload_end).as_secs_f64() * 1e3;
        let device_drain_ms = (t3 - t2).as_secs_f64() * 1e3;
        let first_launch_to_last_done_ms = (t3 - t_upload_end).as_secs_f64() * 1e3;
        let readout_ms = (t5 - t4).as_secs_f64() * 1e3;
        let other_host_ms = ((t1 - t0) + (t4 - t3) + (t6 - t5)).as_secs_f64() * 1e3;
        let wall_ms = (t6 - t0).as_secs_f64() * 1e3;

        Ok((
            next_seq,
            MeshStepOutput {
                argmax_token,
                reduction,
                full_logits,
                timing: MeshStepTiming {
                    host_enqueue_ms,
                    host_upload_ms,
                    host_queue_ms: 0.0,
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

    /// Single post-quiescence owner for recycling unpinned row-class output banks.
    ///
    /// If any graph output slot was consumed without being restored (e.g. an
    /// `attach`/`queue` failure after `outputs.take()`) OR if recycling itself
    /// fails, discards the dirty row-class cache entries across all ranks once
    /// quiescent so no subsequent same-shape retry can ever observe a broken bank.
    fn recycle_or_discard_quiescent_row_class(
        &mut self,
        class_key: (u64, u64),
    ) -> Result<(), String> {
        let res = (|| -> Result<(), String> {
            for rank in self.ranks.iter_mut() {
                if let Some(g) = rank.graphs.get_mut(&class_key) {
                    if g.compiled_whole_step.is_none() {
                        recycle_row_class_graphs(g)?;
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = res {
            for rank in self.ranks.iter_mut() {
                rank.graphs.remove(&class_key);
            }
            return Err(e);
        }
        Ok(())
    }

    /// Permanently retain the row class's destination control buffers
    /// (`coords_buf`, per-domain `dests_buf`/`visible_buf`/`fresh_buf`, `stop_buf`,
    /// `prev_bank_buf`, `prev_tape_buf`, `next_bank_buf`), entry upload slot,
    /// compiled whole-step descriptors, and private `WholeStepGraphHold` across
    /// `Drop` so neither in-flight control DMAs nor unquiesced GPU graphs can
    /// touch freed memory or return held ledger budget prematurely.
    fn quarantine_row_class(&mut self, class_key: (u64, u64)) {
        self.quarantined = true;
        for rank in self.ranks.iter_mut() {
            if let Some(g) = rank.graphs.remove(&class_key) {
                std::mem::forget(g);
            }
        }
    }

    /// Permanently quarantine pipelined-prefill banks, tensor leases,
    /// completions, and collective staging across `Drop` so unquiesced GPU
    /// work on either compute or Copy-Engine streams can never touch freed or
    /// recycled memory.
    fn quarantine_pipelined_prefill(
        &mut self,
        completions: Vec<NativeGraphCompletion>,
        retained_tensors: Vec<Tensor>,
        residual_a: Vec<Tensor>,
        residual_b: Vec<Tensor>,
    ) {
        self.quarantined = true;
        self.device_group
            .collectives_mut()
            .quarantine_pipelined_prefill();
        std::mem::forget(completions);
        std::mem::forget(retained_tensors);
        std::mem::forget(residual_a);
        std::mem::forget(residual_b);
        for rank in self.ranks.iter_mut() {
            if let Some(banks) = rank.pipelined_banks.take() {
                std::mem::forget(banks);
            }
        }
    }
}

/// Coalesce a slice of physical KV row indices into contiguous `(start, count)`
/// runs.
fn coalesce_physical_ranges(phys_rows: &[usize]) -> Vec<(usize, usize)> {
    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for &row in phys_rows {
        if let Some((last_start, last_count)) = ranges.last_mut() {
            if last_start.checked_add(*last_count) == Some(row) {
                *last_count += 1;
                continue;
            }
        }
        ranges.push((row, 1));
    }
    ranges
}

/// Append pre-coalesced `(start, count)` runs from `a_runs` starting after
/// skipping `skip_rows` logical rows, merging the first appended run with the
/// trailing run of `ranges` when physically adjacent.
fn append_coalesced_runs_from(
    ranges: &mut Vec<(usize, usize)>,
    a_runs: &[(usize, usize)],
    mut skip_rows: usize,
) {
    for &(start, count) in a_runs {
        if skip_rows >= count {
            skip_rows -= count;
            continue;
        }
        let adj_start = start + skip_rows;
        let adj_count = count - skip_rows;
        skip_rows = 0;
        if let Some((last_start, last_count)) = ranges.last_mut() {
            if last_start.checked_add(*last_count) == Some(adj_start) {
                *last_count += adj_count;
                continue;
            }
        }
        ranges.push((adj_start, adj_count));
    }
}

/// Collect the complete physical `(start, count)` cached-history ranges visible
/// to a row with window floor `from` in a microbatch slice starting at
/// `tok_start` within a step starting at logical `position`, using pre-coalesced
/// microbatch-A runs (`a_runs`) so full and sliding-window encoding stays O(M).
fn collect_slice_visible_ranges_from_runs(
    mut prior_committed: Vec<(usize, usize)>,
    a_runs: &[(usize, usize)],
    position: usize,
    tok_start: usize,
    from: usize,
) -> Vec<(usize, usize)> {
    if !a_runs.is_empty() {
        let prior_lo = from.saturating_sub(position).min(tok_start);
        if prior_lo < tok_start {
            append_coalesced_runs_from(&mut prior_committed, a_runs, prior_lo);
        }
    }
    prior_committed
}

/// Maximum number of physical visible-range spans required by any row in
/// `[tok_start .. tok_start + row_count)`.
fn required_visible_segments_for_slice(
    rank_adv_visible: impl Fn(usize) -> Vec<(usize, usize)>,
    kind: magnitude_state::HistoryDomainKind,
    dest_rows: &[usize],
    position: usize,
    tok_start: usize,
    row_count: usize,
) -> usize {
    let a_runs = if tok_start > 0 && tok_start <= dest_rows.len() {
        coalesce_physical_ranges(&dest_rows[..tok_start])
    } else {
        Vec::new()
    };
    let mut max_spans = 1usize;
    let batch_pos = position + tok_start;
    let mut last_from: Option<usize> = None;
    for i in 0..row_count {
        let from = kind.visible_from(batch_pos + i);
        if last_from == Some(from) {
            continue;
        }
        last_from = Some(from);
        let spans = collect_slice_visible_ranges_from_runs(
            rank_adv_visible(from),
            &a_runs,
            position,
            tok_start,
            from,
        )
        .len();
        max_spans = max_spans.max(spans);
    }
    max_spans
}

/// Single shared attention control-buffer encoder used by BOTH ordinary prefill
/// (`tok_start = 0, row_count = M`) and 2-microbatch pipelined prefill
/// (microbatch A: `tok_start = 0, row_count = M/2`; microbatch B:
/// `tok_start = M/2, row_count = M/2`).
///
/// Encodes `(dest_bytes, visible_bytes, fresh_bytes)`:
/// - `dest_bytes`: physical KV destination row `i32` for each row in the slice.
/// - `visible_bytes`: per-row `segments_usize` pairs of `(start, checked start + count)`
///   `i32` ranges covering both prior committed history and (for `tok_start > 0`)
///   visible preceding microbatch A rows.
/// - `fresh_bytes`: per-row microbatch-local causal range `[fresh_start, i + 1)`
///   where `fresh_start = from.saturating_sub(position + tok_start)`.
fn encode_attention_domain_controls(
    rank_adv_visible: impl Fn(usize) -> Vec<(usize, usize)>,
    kind: magnitude_state::HistoryDomainKind,
    dest_rows: &[usize],
    position: usize,
    tok_start: usize,
    row_count: usize,
    segments_usize: usize,
) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>), String> {
    let slice_end = tok_start
        .checked_add(row_count)
        .ok_or("control slice end overflow")?;
    if slice_end > dest_rows.len() {
        return Err(format!(
            "history destination slice {}..{} exceeds destination count {}",
            tok_start,
            slice_end,
            dest_rows.len()
        ));
    }
    let mut dest_bytes = Vec::with_capacity(row_count * 4);
    for &row in &dest_rows[tok_start..slice_end] {
        let row_i32 = i32::try_from(row).map_err(|_| "history destination exceeds i32")?;
        dest_bytes.extend_from_slice(&row_i32.to_le_bytes());
    }

    let a_runs = if tok_start > 0 {
        coalesce_physical_ranges(&dest_rows[..tok_start])
    } else {
        Vec::new()
    };
    let batch_pos = position
        .checked_add(tok_start)
        .ok_or("target batch position overflows")?;
    let row_vis_stride = segments_usize * 8;
    let mut visible_bytes = Vec::with_capacity(row_count * row_vis_stride);
    let mut fresh_bytes = Vec::with_capacity(row_count * 8);
    let mut last_from: Option<usize> = None;
    let mut cached_row_visible = Vec::with_capacity(row_vis_stride);
    for i in 0..row_count {
        let row_pos = batch_pos
            .checked_add(i)
            .ok_or("target row position overflows")?;
        let from = kind.visible_from(row_pos);
        if last_from != Some(from) {
            last_from = Some(from);
            cached_row_visible.clear();
            let ranges = collect_slice_visible_ranges_from_runs(
                rank_adv_visible(from),
                &a_runs,
                position,
                tok_start,
                from,
            );
            if ranges.len() > segments_usize {
                return Err(format!(
                    "visible_ranges count {} exceeds segments {}",
                    ranges.len(),
                    segments_usize
                ));
            }
            for &(start, count) in &ranges {
                let start_i32 = i32::try_from(start).map_err(|_| "history start exceeds i32")?;
                let end = start.checked_add(count).ok_or("history end overflow")?;
                let end_i32 = i32::try_from(end).map_err(|_| "history end exceeds i32")?;
                cached_row_visible.extend_from_slice(&start_i32.to_le_bytes());
                cached_row_visible.extend_from_slice(&end_i32.to_le_bytes());
            }
            for _ in ranges.len()..segments_usize {
                cached_row_visible.extend_from_slice(&[0u8; 8]);
            }
        }
        visible_bytes.extend_from_slice(&cached_row_visible);
        let fresh_start = i32::try_from(from.saturating_sub(batch_pos))
            .map_err(|_| "fresh start exceeds i32")?;
        let fresh_end = i32::try_from(i + 1).map_err(|_| "fresh end exceeds i32")?;
        fresh_bytes.extend_from_slice(&fresh_start.to_le_bytes());
        fresh_bytes.extend_from_slice(&fresh_end.to_le_bytes());
    }
    Ok((dest_bytes, visible_bytes, fresh_bytes))
}

fn recycle_row_class_graphs(g: &mut ShardedRowClassGraphs) -> Result<(), String> {
    recycle_outputs(&mut g.entry.outputs, &g.entry.plan)?;
    if let Some(widen) = &mut g.hc_widen {
        widen.recycle()?;
    }
    if let Some(bar) = &mut g.bar_row_class {
        bar.recycle()?;
    }
    for layer in &mut g.layers {
        layer.mixer.recycle()?;
        if let Some(ffn) = &mut layer.ffn {
            ffn.recycle()?;
        }
        if let Some(ng) = &mut layer.ngram {
            ng.recycle()?;
        }
    }
    if let Some(collapse) = &mut g.hc_collapse {
        collapse.recycle()?;
    }
    if let Some(readout) = &mut g.readout {
        recycle_outputs(&mut readout.outputs, &readout.plan)?;
    }
    Ok(())
}

/// Single-owner row-class admission gate (`m6737t`, zero shadow state):
/// - Always runs `ensure_all_ranks` so per-rank LRU `last_used_epoch` stays
///   exact on steady-state hits.
/// - Runs `validate` (`validate_rank_ffn_symmetry`) iff `!all_ranks_have_class`
///   (zero per-decode layer scan on already-admitted classes).
/// - On ANY failure (graph build, BAR setup, or symmetry validation), evicts
///   `key` from every rank before returning `Err`, so presence on all `P` ranks
///   is itself the single-owner admission certificate.
fn admit_row_class<K: Copy, S: ?Sized>(
    state: &mut S,
    key: K,
    all_ranks_have_class: bool,
    ensure_all_ranks: impl FnOnce(&mut S) -> Result<(), String>,
    validate: impl FnOnce(&S) -> Result<(), String>,
    evict_all_ranks: impl FnOnce(&mut S, K),
) -> Result<(), String> {
    let res = ensure_all_ranks(state).and_then(|()| {
        if !all_ranks_have_class {
            validate(state)
        } else {
            Ok(())
        }
    });
    if res.is_err() {
        evict_all_ranks(state, key);
    }
    res
}

/// Validate that all `P` ranks built identical FFN variants (`Option<(sharded,
/// grouped_streamed)>`) for every layer in `class_key`. Enforces rank-symmetric
/// FFN dispatch by construction before any device submission.
fn validate_rank_ffn_symmetry(ranks: &[ShardedRank], class_key: (u64, u64)) -> Result<(), String> {
    if ranks.len() <= 1 {
        return Ok(());
    }
    let g0 = ranks[0].graphs.get(&class_key).expect("rank 0 graphs ensured");
    for rank in &ranks[1..] {
        let gr = rank.graphs.get(&class_key).expect("rank graphs ensured");
        if gr.layers.len() != g0.layers.len() {
            return Err(format!(
                "rank {} layer count {} disagrees with rank 0 ({})",
                rank.rank,
                gr.layers.len(),
                g0.layers.len()
            ));
        }
        for (l_idx, (l0, lr)) in g0.layers.iter().zip(&gr.layers).enumerate() {
            let sig0 = l0
                .ffn
                .as_ref()
                .map(|f| (f.sharded(), f.is_grouped_streamed(), f.has_bank_ports()));
            let sigr = lr
                .ffn
                .as_ref()
                .map(|f| (f.sharded(), f.is_grouped_streamed(), f.has_bank_ports()));
            if sigr != sig0 {
                return Err(format!(
                    "rank {} layer {l_idx} FFN variant {sigr:?} disagrees with rank 0 ({sig0:?})",
                    rank.rank
                ));
            }
        }
    }
    Ok(())
}

enum GroupedFrontEvent {
    Issued(usize),
    Uncertain(usize),
    Visible(usize),
}

enum GroupedPassAction<C> {
    Accept(C),
    CloseEmpty,
    Quarantine,
}

/// Whether a grouped streamed `GeneralRouted` FFN must export its `[M, H]`
/// `site.input` from `Front` so `Combine` binds `[M, H]` (instead of the
/// `[M, S * H]` HyperConnections stream carry) into its shared-expert input.
fn should_export_grouped_shared_input(has_streams: bool, has_shared: bool) -> bool {
    has_streams && has_shared
}

/// Select the `[M, H]` tensor bound into `Combine`'s `combine_hidden_in` port:
/// prefers `Front`'s exported `site.input` (`shared_input_out`, present for
/// `GeneralRouted` + shared expert + `S > 1`), falling back to `ffn_input`.
fn resolve_grouped_combine_hidden<'a>(
    shared_input: Option<&'a Tensor>,
    ffn_input: &'a Tensor,
) -> &'a Tensor {
    shared_input.unwrap_or(ffn_input)
}

/// Submit ALL `p` ranks' grouped `Front` sequences first, then wait on the
/// subset requiring host-visible `Front` completion (`mrcp25`).
///
/// Enforces `m23hja` & `m8xrsg`:
/// - Unconditionally checks `has_issue_failure` after every `Front` submit and
///   drains its committed prefix before returning `Err` (never advancing to
///   `take_prefill_sync` when `routed_scratch_request` may not have issued).
/// - On ANY error exit, drains EVERY already-accepted `Front` completion in
///   `visibility_waits` via `wait_comp`, setting `*any_unfenced = true` and
///   preserving any wait fault detail so accepted completions are never dropped
///   unobserved.
/// - Sets `*any_unfenced = true` on any uncertain submit error OR any `Front`
///   visibility `wait` error so outer cleanup never recycles live GPU state.
fn submit_and_wait_grouped_fronts<C>(
    p: usize,
    completions: &mut Vec<C>,
    any_unfenced: &mut bool,
    mut submit_rank: impl FnMut(usize) -> Result<Option<(C, bool, bool)>, (FailedRankDisposition, String)>,
    mut wait_comp: impl FnMut(C) -> Result<(), (FailedRankDisposition, String)>,
    mut on_event: impl FnMut(GroupedFrontEvent),
) -> Result<(), String> {
    let mut visibility_waits: Vec<(usize, C)> = Vec::new();
    let drain_accepted = |waits: Vec<(usize, C)>,
                              wait_fn: &mut dyn FnMut(C) -> Result<(), (FailedRankDisposition, String)>,
                              unfenced: &mut bool,
                              base_err: String|
     -> String {
        let mut first_wait_err: Option<String> = None;
        for (r, comp) in waits {
            if let Err((_, e)) = wait_fn(comp) {
                *unfenced = true;
                if first_wait_err.is_none() {
                    first_wait_err = Some(format!("rank {r} accepted front wait failed: {e}"));
                }
            }
        }
        match first_wait_err {
            Some(we) => format!("{base_err}; {we}"),
            None => base_err,
        }
    };

    for r_idx in 0..p {
        match submit_rank(r_idx) {
            Ok(None) => {}
            Ok(Some((comp, true, _))) => {
                on_event(GroupedFrontEvent::Issued(r_idx));
                let err_msg = match wait_comp(comp) {
                    Ok(()) => format!(
                        "rank {r_idx} grouped front sequence had an issue failure"
                    ),
                    Err((disp, e)) => {
                        if matches!(disp, FailedRankDisposition::Uncertain) {
                            *any_unfenced = true;
                            on_event(GroupedFrontEvent::Uncertain(r_idx));
                        }
                        format!("rank {r_idx} grouped front issue failure: {e}")
                    }
                };
                return Err(drain_accepted(
                    visibility_waits,
                    &mut wait_comp,
                    any_unfenced,
                    err_msg,
                ));
            }
            Ok(Some((comp, false, needs_visibility))) => {
                on_event(GroupedFrontEvent::Issued(r_idx));
                if needs_visibility {
                    visibility_waits.push((r_idx, comp));
                } else {
                    completions.push(comp);
                }
            }
            Err((disp, e)) => {
                if matches!(disp, FailedRankDisposition::Uncertain) {
                    *any_unfenced = true;
                    on_event(GroupedFrontEvent::Uncertain(r_idx));
                }
                return Err(drain_accepted(
                    visibility_waits,
                    &mut wait_comp,
                    any_unfenced,
                    format!("submit grouped front sequence: {e}"),
                ));
            }
        }
    }
    let mut waits_iter = visibility_waits.into_iter();
    while let Some((r_idx, comp)) = waits_iter.next() {
        match wait_comp(comp) {
            Ok(()) => on_event(GroupedFrontEvent::Visible(r_idx)),
            Err((_, e)) => {
                *any_unfenced = true;
                let remaining: Vec<(usize, C)> = waits_iter.collect();
                return Err(drain_accepted(
                    remaining,
                    &mut wait_comp,
                    any_unfenced,
                    format!("wait grouped front completion: {e}"),
                ));
            }
        }
    }
    Ok(())
}

/// Finalize a tracked DMA `Pass` submission (`m23hja`):
/// - `Ok((comp, _, true))` (`has_issue_failure`): quarantine generation, drain
///   committed prefix, set `*any_unfenced = true` if uncertain, return `Err`.
/// - `Ok((comp, fence, false))`: hand `comp` to transport and retain `fence`
///   so any subsequent rank refusal can fence this accepted pass.
/// - `Err((NotSubmitted, _))`: close reader admission cleanly WITHOUT
///   quarantining its generation or setting `*any_unfenced`.
/// - `Err((Uncertain, _))`: quarantine generation and set `*any_unfenced = true`.
fn finalize_tracked_dma_pass_submit<C, F>(
    layer_idx: usize,
    outcome: Result<(C, F, bool), (FailedRankDisposition, String)>,
    accepted_fences: &mut Vec<F>,
    any_unfenced: &mut bool,
    on_action: impl FnOnce(GroupedPassAction<C>),
    wait_comp: impl FnOnce(C) -> Result<(), (FailedRankDisposition, String)>,
) -> Result<(), String> {
    match outcome {
        Ok((comp, _fence, true)) => {
            on_action(GroupedPassAction::Quarantine);
            let err_msg = match wait_comp(comp) {
                Ok(()) => format!("grouped ffn pass {layer_idx} had an issue failure"),
                Err((disp, e)) => {
                    if matches!(disp, FailedRankDisposition::Uncertain) {
                        *any_unfenced = true;
                    }
                    format!("grouped ffn pass {layer_idx} issue failure: {e}")
                }
            };
            Err(err_msg)
        }
        Ok((comp, fence, false)) => {
            on_action(GroupedPassAction::Accept(comp));
            accepted_fences.push(fence);
            Ok(())
        }
        Err((FailedRankDisposition::NotSubmitted, e)) => {
            on_action(GroupedPassAction::CloseEmpty);
            Err(format!("submit grouped ffn pass {layer_idx}: {e}"))
        }
        Err((FailedRankDisposition::Uncertain, e)) => {
            on_action(GroupedPassAction::Quarantine);
            *any_unfenced = true;
            Err(format!("submit grouped ffn pass {layer_idx}: {e}"))
        }
    }
}

/// Fence every already-accepted DMA `Pass` on an error exit before returning
/// `Err` to the outer cleanup path (`m23hja`). Sets `*any_unfenced = true` if
/// any fence times out or errors so live GPU memory is never recycled.
fn fence_accepted_dma_passes<F>(
    fences: Vec<F>,
    mut wait_fence: impl FnMut(F) -> Result<bool, String>,
    any_unfenced: &mut bool,
) {
    for fence in fences {
        match wait_fence(fence) {
            Ok(true) => {}
            Ok(false) | Err(_) => {
                *any_unfenced = true;
            }
        }
    }
}

/// Execute one grouped streamed routed FFN layer across all `P` ranks:
/// `Split::Front` (routing + `routed_scratch_request`), `Front` flush when
/// non-whole (`!serving.layer_whole(layer)`), per-window `OnceStage::Fill` (or
/// hardware `tier_copy_dma` `take_prefill_sync` + `follow_transfer`) +
/// `OnceStage::Pass` (with `track_pass_completion` on DMA passes), and
/// `Split::Combine`, exporting local `[M, H]` F32 partial FFN outputs into
/// `partial_ptrs` for the immediately following `AllReduce`.
#[allow(clippy::too_many_arguments)]
fn queue_grouped_streamed_ffn_layer(
    ranks: &mut [ShardedRank],
    class_key: (u64, u64),
    layer_idx: usize,
    rows: u64,
    ffn_inputs: &[Tensor],
    mut pre_tensors: Option<&mut [Option<Tensor>]>,
    mut ffn_joins: Option<&mut [Option<Tensor>]>,
    partial_ptrs: &mut [u64],
    bank_steps: &[Option<crate::experts::ExpertStep>],
    bank_servings: &[Option<crate::experts::ChainServing>],
    pending: &mut [Option<NativeGraphSequence>],
    pending_ngram_indices: &mut [Vec<usize>],
    completions: &mut Vec<NativeGraphCompletion>,
    accepted_dma_pass_fences: &mut Vec<seismic::TransferSync>,
    queued_ngram_reads: &mut QueuedNGramReads,
    any_unfenced: &mut bool,
) -> Result<(), String> {
    let p = ranks.len();
    let mut rank_filled = Vec::with_capacity(p);
    let mut rank_windows = Vec::with_capacity(p);
    let mut rank_layer_idx = Vec::with_capacity(p);
    let mut front_shared_inputs: Vec<Option<Tensor>> = vec![None; p];

        // Phase (i): Queue `Split::Front` on all `P` ranks.
        for (r_idx, rank) in ranks.iter_mut().enumerate() {
            let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
            let ShardedFfnGraph::GroupedStreamed(grouped) =
                g.layers[layer_idx].ffn.as_mut().expect("grouped ffn present")
            else {
                return Err(format!(
                    "rank {r_idx} layer {layer_idx}: expected GroupedStreamed FFN"
                ));
            };
            let split_view = grouped
                .split_view
                .as_ref()
                .expect("grouped split_view allocated");
            let bank = rank.bank.as_ref().expect("streamed rank bank");
            let step_seq = bank_steps[r_idx]
                .as_ref()
                .expect("bank step")
                .sequence();
            let serving = bank_servings[r_idx].as_ref().expect("bank serving");
            let filled = !serving.layer_whole(grouped.layer_index);
            let windows = if filled { bank.plan().windows() } else { 1 };
            rank_filled.push(filled);
            rank_windows.push(windows);
            rank_layer_idx.push(grouped.layer_index);

            let mut bindings = grouped.front.bound.bindings();
            bindings
                .set(&rank.charges, &grouped.front_hidden_in, &ffn_inputs[r_idx])
                .map_err(|e| format!("bind grouped ffn front hidden: {e}"))?;
            if let (Some(p_port), Some(pre_slice)) =
                (&grouped.front_pre_in, pre_tensors.as_deref())
            {
                if let Some(p_val) = &pre_slice[r_idx] {
                    bindings
                        .set(&rank.charges, p_port, p_val)
                        .map_err(|e| format!("bind grouped ffn front pre: {e}"))?;
                }
            }
            for (port, buf) in grouped
                .front_crossing
                .iter()
                .zip(split_view.crossing.iter())
            {
                bindings
                    .set(&rank.charges, port, buf)
                    .map_err(|e| format!("bind grouped ffn front crossing: {e}"))?;
            }
            grouped.front.bank_ports.bind_step(
                &rank.charges,
                bank,
                &mut grouped.front.slot,
                &mut bindings,
                step_seq,
                rows,
                None,
            )?;
            let out_slot = grouped
                .front
                .outputs
                .take()
                .expect("grouped ffn front outputs available");
            let seq = pending[r_idx]
                .get_or_insert_with(|| rank.device.native_sequence(NativeQueue::Compute));
            let out = grouped
                .front
                .slot
                .attach(bindings, out_slot)
                .map_err(|e| format!("attach grouped ffn front {layer_idx}: {e}"))?
                .queue(seq)
                .map_err(|e| format!("queue grouped ffn front {layer_idx}: {e}"))?;
            grouped
                .front
                .bank_ports
                .register_parks(bank, step_seq, None, &out)?;
            if let Some(shared_in) = &grouped.shared_input_out {
                front_shared_inputs[r_idx] = out.exported(shared_in);
            }
            if let Some(joins) = ffn_joins.as_deref_mut() {
                joins[r_idx] = grouped.join_out.as_ref().and_then(|j| out.exported(j));
            }
            if let (Some(p_out), Some(pre_slice)) = (&grouped.pre_out, pre_tensors.as_deref_mut()) {
                pre_slice[r_idx] = out.exported(p_out);
            }
            grouped.front.outputs = Some(out);
        }

        // Flush ALL ranks' `Front` sequences first, then wait on any subset
        // needing host-visible `Front` completion (`mrcp25`, `m23hja`).
        if rank_filled.iter().any(|&f| f) {
            let mut rank_ngrams: Vec<Vec<usize>> = pending_ngram_indices
                .iter_mut()
                .map(std::mem::take)
                .collect();
            submit_and_wait_grouped_fronts(
                p,
                completions,
                any_unfenced,
                |r_idx| {
                    let Some(seq) = pending[r_idx].take() else {
                        return Ok(None);
                    };
                    if seq.is_empty() {
                        return Ok(None);
                    }
                    let comp = seq
                        .submit()
                        .map_err(|e| (classify_launch_error(&e), e.to_string()))?;
                    let has_issue_failure = comp.has_issue_failure();
                    let bank = ranks[r_idx].bank.as_ref().expect("streamed rank bank");
                    let step_seq = bank_steps[r_idx]
                        .as_ref()
                        .expect("bank step")
                        .sequence();
                    let needs_visibility = rank_filled[r_idx]
                        && bank.tier_copy_dma()
                        && bank.parks().kept()
                        && bank.parks().prefill_front_visible(rank_layer_idx[r_idx]) < step_seq;
                    Ok(Some((comp, has_issue_failure, needs_visibility)))
                },
                |comp| {
                    comp.wait()
                        .map_err(|e| (classify_launch_error(&e), e.to_string()))
                },
                |event| match event {
                    GroupedFrontEvent::Issued(r_idx) => {
                        queued_ngram_reads.mark_issued(&rank_ngrams[r_idx]);
                    }
                    GroupedFrontEvent::Uncertain(r_idx) => {
                        let ngrams = std::mem::take(&mut rank_ngrams[r_idx]);
                        queued_ngram_reads.mark_uncertain(&ngrams);
                    }
                    GroupedFrontEvent::Visible(r_idx) => {
                        let bank = ranks[r_idx].bank.as_ref().expect("streamed rank bank");
                        let step_seq = bank_steps[r_idx]
                            .as_ref()
                            .expect("bank step")
                            .sequence();
                        bank.parks()
                            .mark_prefill_front_visible(rank_layer_idx[r_idx], step_seq);
                    }
                },
            )?;
        }

        // Phase (ii): Per-window `Fill`/DMA + `Pass` on all `P` ranks.
        let max_windows = rank_windows.iter().copied().max().unwrap_or(1);
        for window in 0..max_windows {
            for (r_idx, rank) in ranks.iter_mut().enumerate() {
                if window >= rank_windows[r_idx] {
                    continue;
                }
                let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
                let ShardedFfnGraph::GroupedStreamed(grouped) =
                    g.layers[layer_idx].ffn.as_mut().expect("grouped ffn present")
                else {
                    unreachable!();
                };
                let split_view = grouped
                    .split_view
                    .as_ref()
                    .expect("grouped split_view allocated");
                let bank = rank.bank.as_ref().expect("streamed rank bank");
                let step_seq = bank_steps[r_idx]
                    .as_ref()
                    .expect("bank step")
                    .sequence();
                let filled = rank_filled[r_idx];
                let tier_copy_dma = bank.tier_copy_dma();

                if filled && !tier_copy_dma {
                    bank.fill_followed(step_seq, grouped.layer_index, window, false);
                    let mut bindings = grouped.fill.bound.bindings();
                    grouped.fill.bank_ports.bind_step(
                        &rank.charges,
                        bank,
                        &mut grouped.fill.slot,
                        &mut bindings,
                        step_seq,
                        rows,
                        Some(window),
                    )?;
                    let fill_outputs = grouped
                        .fill
                        .plan
                        .new_outputs(&rank.charges)
                        .map_err(|e| format!("grouped ffn fill outputs: {e}"))?;
                    let ready = grouped
                        .fill
                        .slot
                        .attach(bindings, fill_outputs)
                        .map_err(|e| format!("attach grouped ffn fill {layer_idx}: {e}"))?;
                    if rank.device.backend() == seismic::BackendName::Cuda
                        && rank.device.has_side_queue()
                    {
                        // Flush any pending Compute work (e.g. untracked
                        // `Pass(window - 1)`) BEFORE submitting side-queue
                        // `Fill(window)` (`mcq3jv`, matching `StepSubmitter::fill`).
                        if let Some(prev_seq) = pending[r_idx].take() {
                            if !prev_seq.is_empty() {
                                let seq_ngrams =
                                    std::mem::take(&mut pending_ngram_indices[r_idx]);
                                match prev_seq.submit() {
                                    Ok(comp) if comp.has_issue_failure() => {
                                        queued_ngram_reads.mark_issued(&seq_ngrams);
                                        if let Err(e) = comp.wait() {
                                            if matches!(
                                                classify_launch_error(&e),
                                                FailedRankDisposition::Uncertain
                                            ) {
                                                *any_unfenced = true;
                                                queued_ngram_reads.mark_uncertain(&seq_ngrams);
                                            }
                                            return Err(format!(
                                                "grouped ffn pre-fill compute flush issue failure: {e}"
                                            ));
                                        }
                                        return Err(
                                            "grouped ffn pre-fill compute flush had an issue failure"
                                                .into(),
                                        );
                                    }
                                    Ok(comp) => {
                                        queued_ngram_reads.mark_issued(&seq_ngrams);
                                        completions.push(comp);
                                    }
                                    Err(e) => {
                                        if matches!(
                                            classify_launch_error(&e),
                                            FailedRankDisposition::Uncertain
                                        ) {
                                            *any_unfenced = true;
                                            queued_ngram_reads.mark_uncertain(&seq_ngrams);
                                        }
                                        return Err(format!(
                                            "submit grouped ffn pre-fill compute flush: {e}"
                                        ));
                                    }
                                }
                            }
                        }
                        let mut fill_seq = rank.device.native_sequence(NativeQueue::Fill);
                        let out = ready
                            .queue(&mut fill_seq)
                            .map_err(|e| format!("queue grouped ffn fill {layer_idx}: {e}"))?;
                        grouped
                            .fill
                            .bank_ports
                            .register_parks(bank, step_seq, Some(window), &out)?;
                        match fill_seq.submit() {
                            Ok(comp) if comp.has_issue_failure() => {
                                if let Err(e) = comp.wait() {
                                    if matches!(
                                        classify_launch_error(&e),
                                        FailedRankDisposition::Uncertain
                                    ) {
                                        *any_unfenced = true;
                                    }
                                    return Err(format!(
                                        "grouped ffn fill {layer_idx} issue failure: {e}"
                                    ));
                                }
                                return Err(format!(
                                    "grouped ffn fill {layer_idx} had an issue failure"
                                ));
                            }
                            Ok(comp) => completions.push(comp),
                            Err(e) => {
                                if matches!(
                                    classify_launch_error(&e),
                                    FailedRankDisposition::Uncertain
                                ) {
                                    *any_unfenced = true;
                                }
                                return Err(format!(
                                    "submit grouped ffn fill {layer_idx}: {e}"
                                ));
                            }
                        }
                    } else {
                        let seq = pending[r_idx]
                            .get_or_insert_with(|| rank.device.native_sequence(NativeQueue::Compute));
                        let out = ready
                            .queue(seq)
                            .map_err(|e| format!("queue grouped ffn fill {layer_idx}: {e}"))?;
                        grouped
                            .fill
                            .bank_ports
                            .register_parks(bank, step_seq, Some(window), &out)?;
                    }
                }

                let mut tracked_pass: Option<ShardedTrackedPrefillPass> = None;
                if filled && tier_copy_dma {
                    let ready = bank
                        .transport()
                        .take_prefill_sync(grouped.layer_index, step_seq, window)
                        .map_err(|e| {
                            format!(
                                "rank {r_idx} layer {layer_idx} window {window} take_prefill_sync: {e}"
                            )
                        })?;
                    tracked_pass = Some(ShardedTrackedPrefillPass::new(
                        Arc::clone(bank),
                        crate::experts::transport::PassKey {
                            generation: ready.generation,
                            group: step_seq,
                            layer: grouped.layer_index,
                            set_start: 0,
                            window,
                        },
                    ));
                    let seq = pending[r_idx]
                        .get_or_insert_with(|| rank.device.native_sequence(NativeQueue::Compute));
                    for sync in ready.syncs {
                        seq.follow_transfer(sync)
                            .map_err(|e| format!("grouped ffn pass follow_transfer: {e}"))?;
                    }
                }

                let mut bindings = grouped.pass.bound.bindings();
                for (port, buf) in grouped
                    .pass_ports
                    .crossing
                    .iter()
                    .zip(split_view.crossing.pass().iter())
                {
                    bindings
                        .set(&rank.charges, port, buf)
                        .map_err(|e| format!("bind grouped ffn pass crossing: {e}"))?;
                }
                bindings
                    .set(
                        &rank.charges,
                        &grouped.pass_ports.experts,
                        &split_view.merged.experts,
                    )
                    .map_err(|e| format!("bind grouped ffn pass experts: {e}"))?;
                bindings
                    .set(
                        &rank.charges,
                        &grouped.pass_ports.inverse,
                        &split_view.merged.inverse,
                    )
                    .map_err(|e| format!("bind grouped ffn pass inverse: {e}"))?;
                let rows_t = split_view
                    .merged
                    .table
                    .slice_leading(rows, rows + 1)
                    .map_err(|e| format!("slice grouped pass rows: {e}"))?;
                let first_t = split_view
                    .merged
                    .table
                    .slice_leading(0, 1)
                    .map_err(|e| format!("slice grouped pass first: {e}"))?;
                bindings
                    .set(&rank.charges, &grouped.pass_ports.rows, &rows_t)
                    .map_err(|e| format!("bind grouped ffn pass rows: {e}"))?;
                bindings
                    .set(&rank.charges, &grouped.pass_ports.first, &first_t)
                    .map_err(|e| format!("bind grouped ffn pass first: {e}"))?;
                grouped.pass.bank_ports.bind_step(
                    &rank.charges,
                    bank,
                    &mut grouped.pass.slot,
                    &mut bindings,
                    step_seq,
                    rows,
                    Some(window),
                )?;
                let pass_outputs = grouped
                    .pass
                    .plan
                    .new_outputs(&rank.charges)
                    .map_err(|e| format!("grouped ffn pass outputs: {e}"))?;
                let seq = pending[r_idx]
                    .get_or_insert_with(|| rank.device.native_sequence(NativeQueue::Compute));
                let out = grouped
                    .pass
                    .slot
                    .attach(bindings, pass_outputs)
                    .map_err(|e| format!("attach grouped ffn pass {layer_idx}: {e}"))?
                    .queue(seq)
                    .map_err(|e| format!("queue grouped ffn pass {layer_idx}: {e}"))?;
                grouped
                    .pass
                    .bank_ports
                    .register_parks(bank, step_seq, Some(window), &out)?;

                if let Some(mut tracked) = tracked_pass {
                    let pass_seq = pending[r_idx]
                        .take()
                        .expect("pass sequence present after queueing Pass");
                    let outcome = pass_seq
                        .submit_signaled()
                        .map(|(comp, fence)| {
                            let issue_fail = comp.has_issue_failure();
                            (comp, fence, issue_fail)
                        })
                        .map_err(|e| (classify_launch_error(&e), e.to_string()));
                    finalize_tracked_dma_pass_submit(
                        layer_idx,
                        outcome,
                        accepted_dma_pass_fences,
                        any_unfenced,
                        |action| match action {
                            GroupedPassAction::Accept(comp) => {
                                tracked.submitted = true;
                                tracked.bank.track_pass_completion(tracked.key, comp);
                                tracked.finalized = true;
                            }
                            GroupedPassAction::CloseEmpty => tracked.close_empty(),
                            GroupedPassAction::Quarantine => tracked.quarantine(),
                        },
                        |comp| {
                            comp.wait()
                                .map_err(|e| (classify_launch_error(&e), e.to_string()))
                        },
                    )?;
                }
            }
        }

        // Phase (iii): Queue `Split::Combine` on all `P` ranks, exporting local
        // `[M, H]` F32 partial FFN outputs for the layer's `AllReduce`.
        for (r_idx, rank) in ranks.iter_mut().enumerate() {
            let g = rank.graphs.get_mut(&class_key).expect("graphs ensured");
            let ShardedFfnGraph::GroupedStreamed(grouped) =
                g.layers[layer_idx].ffn.as_mut().expect("grouped ffn present")
            else {
                unreachable!();
            };
            let split_view = grouped
                .split_view
                .as_ref()
                .expect("grouped split_view allocated");
            let bank = rank.bank.as_ref().expect("streamed rank bank");
            let step_seq = bank_steps[r_idx]
                .as_ref()
                .expect("bank step")
                .sequence();
            let mut bindings = grouped.combine.bound.bindings();
            if let Some(h_port) = &grouped.combine_hidden_in {
                let shared_in = resolve_grouped_combine_hidden(
                    front_shared_inputs[r_idx].as_ref(),
                    &ffn_inputs[r_idx],
                );
                bindings
                    .set(&rank.charges, h_port, shared_in)
                    .map_err(|e| format!("bind grouped ffn combine hidden: {e}"))?;
            }
            for (port, buf) in grouped
                .combine_back_ports
                .crossing
                .iter()
                .zip(split_view.crossing.back().iter())
            {
                bindings
                    .set(&rank.charges, port, buf)
                    .map_err(|e| format!("bind grouped ffn combine crossing: {e}"))?;
            }
            bindings
                .set(
                    &rank.charges,
                    &grouped.combine_back_ports.experts,
                    &split_view.merged.experts,
                )
                .map_err(|e| format!("bind grouped ffn combine experts: {e}"))?;
            bindings
                .set(
                    &rank.charges,
                    &grouped.combine_back_ports.inverse,
                    &split_view.merged.inverse,
                )
                .map_err(|e| format!("bind grouped ffn combine inverse: {e}"))?;
            grouped.combine.bank_ports.bind_step(
                &rank.charges,
                bank,
                &mut grouped.combine.slot,
                &mut bindings,
                step_seq,
                rows,
                None,
            )?;
            let out_slot = grouped
                .combine
                .outputs
                .take()
                .expect("grouped ffn combine outputs available");
            let seq = pending[r_idx]
                .get_or_insert_with(|| rank.device.native_sequence(NativeQueue::Compute));
            let out = grouped
                .combine
                .slot
                .attach(bindings, out_slot)
                .map_err(|e| format!("attach grouped ffn combine {layer_idx}: {e}"))?
                .queue(seq)
                .map_err(|e| format!("queue grouped ffn combine {layer_idx}: {e}"))?;
            grouped
                .combine
                .bank_ports
                .register_parks(bank, step_seq, None, &out)?;
            let out_t = out
                .exported(&grouped.combine_output)
                .ok_or("grouped ffn combine did not export output")?;
            partial_ptrs[r_idx] = out_t.device_address();
            grouped.combine.outputs = Some(out);
        }

        Ok(())
}

fn classify_launch_error(e: &seismic::CallError) -> FailedRankDisposition {
    match e {
        seismic::CallError::Unfenced { .. }
        | seismic::CallError::Execution(
            seismic::ExecutionError::DeviceLost(_)
            | seismic::ExecutionError::IssueAndCompletionFailed { .. },
        ) => FailedRankDisposition::Uncertain,
        _ => FailedRankDisposition::NotSubmitted,
    }
}

/// Reduce per-shard `(rank, vocab_start, max_val, local_idx)` device argmax
/// outputs into the global argmax token id.
///
/// Validates `local_idx != u32::MAX` and `local_val.is_finite()` BEFORE adding
/// `vocab_start` so all-NaN, partial-NaN, all-`-inf`, `+inf`, and empty shards
/// never overflow or silently emit token 0.
fn reduce_shard_argmax(shards: &[(usize, u64, f32, u32)]) -> Result<u32, String> {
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
            || local_val > best_val
            || (local_val == best_val && global_tok < best_token)
        {
            best_val = local_val;
            best_token = global_tok;
        }
    }
    Ok(best_token)
}

/// Build a [`ResourceLimits`] suitable for sharded per-rank state planning.
pub fn default_sharded_limits(max_rows: u64) -> ResourceLimits {
    let rows = max_rows as usize;
    ResourceLimits {
        max_launch_rows: rows,
        max_prefill_rows: rows,
        max_launch_slots: 1,
        max_selected_rows: 1,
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
    ResourcePlanner::state_plan(
        sharded_def,
        sharded_load,
        PlannedMethod::Plain,
        kv_codec,
        default_sharded_limits(max_rows),
        ResourceCapacity {
            domain_bytes,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
    .map_err(|e| format!("plan sharded state: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::Arc;

    enum FakeRankBehavior {
        Launch(usize),
        NotSubmitted(&'static str),
        Panic(&'static str),
    }

    struct FakeLauncher {
        behavior: FakeRankBehavior,
        settled: Arc<AtomicBool>,
    }

    impl RankLauncher for FakeLauncher {
        type Completion = usize;

        fn launch_rank(&self) -> RankLaunchOutcome<usize> {
            match self.behavior {
                FakeRankBehavior::Launch(id) => {
                    self.settled.store(true, Ordering::Release);
                    RankLaunchOutcome::Launched(id)
                }
                FakeRankBehavior::NotSubmitted(msg) => {
                    self.settled.store(true, Ordering::Release);
                    RankLaunchOutcome::NotSubmitted(msg.into())
                }
                FakeRankBehavior::Panic(msg) => {
                    self.settled.store(true, Ordering::Release);
                    panic!("{msg}");
                }
            }
        }
    }

    #[test]
    fn rank_launch_pool_rank0_not_submitted_recovers_without_quarantine() {
        let pool = RankLaunchPool::<FakeLauncher>::try_new(2).expect("spawn 2-rank pool");
        let r0_settled = Arc::new(AtomicBool::new(false));
        let r1_settled = Arc::new(AtomicBool::new(false));
        let r0 = Arc::new(FakeLauncher {
            behavior: FakeRankBehavior::NotSubmitted("rank 0 refused before submit"),
            settled: Arc::clone(&r0_settled),
        });
        let r1 = Arc::new(FakeLauncher {
            behavior: FakeRankBehavior::Launch(11),
            settled: Arc::clone(&r1_settled),
        });

        let outcomes = pool.launch_all(vec![
            RankLaunchJob::Execute(r0),
            RankLaunchJob::Execute(r1),
        ]);
        assert!(r0_settled.load(Ordering::Acquire));
        assert!(r1_settled.load(Ordering::Acquire));

        match classify_launch_outcomes(outcomes) {
            LaunchBatchSummary::PartialNotSubmitted {
                launched,
                not_submitted_ranks,
                error,
            } => {
                assert_eq!(launched, vec![(1, 11)]);
                assert_eq!(not_submitted_ranks, vec![0]);
                assert!(error.contains("rank 0"));
            }
            LaunchBatchSummary::AllLaunched(_) => panic!("expected PartialNotSubmitted"),
            LaunchBatchSummary::Uncertain { error, .. } => {
                panic!("rank 0 NotSubmitted + rank 1 Launched must NOT quarantine: {error}")
            }
        }
    }

    #[test]
    fn rank_launch_pool_rank0_panic_settles_worker_and_quarantines() {
        let pool = RankLaunchPool::<FakeLauncher>::try_new(2).expect("spawn 2-rank pool");
        let r0_settled = Arc::new(AtomicBool::new(false));
        let r1_settled = Arc::new(AtomicBool::new(false));
        let r0 = Arc::new(FakeLauncher {
            behavior: FakeRankBehavior::Panic("simulated rank 0 panic"),
            settled: Arc::clone(&r0_settled),
        });
        let r1 = Arc::new(FakeLauncher {
            behavior: FakeRankBehavior::Launch(22),
            settled: Arc::clone(&r1_settled),
        });

        let outcomes = pool.launch_all(vec![
            RankLaunchJob::Execute(r0),
            RankLaunchJob::Execute(r1),
        ]);
        assert!(r0_settled.load(Ordering::Acquire));
        assert!(
            r1_settled.load(Ordering::Acquire),
            "worker 1 must be settled even when rank 0 panics"
        );

        match classify_launch_outcomes(outcomes) {
            LaunchBatchSummary::Uncertain { launched, error } => {
                assert_eq!(launched, vec![(1, 22)]);
                assert!(error.contains("rank 0 panicked"));
            }
            _ => panic!("rank 0 panic must produce Uncertain"),
        }
    }

    #[test]
    fn rank_launch_pool_partial_spawn_failure_joins_started_workers() {
        let exited = Arc::new(AtomicUsize::new(0));
        let mut calls = 0usize;
        let exited_for_spawner = Arc::clone(&exited);
        let pool = RankLaunchPool::<FakeLauncher>::try_new_with_spawner(3, move |name, f| {
            calls += 1;
            if calls == 1 {
                let exited_clone = Arc::clone(&exited_for_spawner);
                std::thread::Builder::new().name(name).spawn(move || {
                    f();
                    exited_clone.fetch_add(1, Ordering::Release);
                })
            } else {
                Err(std::io::Error::new(
                    std::io::ErrorKind::WouldBlock,
                    "simulated spawn failure on worker 2",
                ))
            }
        });
        assert!(pool.is_none(), "partial spawn failure must return None");
        assert_eq!(
            exited.load(Ordering::Acquire),
            1,
            "already-started worker 0 must be signaled and joined before returning None"
        );
    }

    #[test]
    fn reduce_shard_argmax_rejects_nan_and_neg_inf_before_vocab_offset() {
        // All-NaN shard on nonzero `vocab_start` with sentinel `u32::MAX` MUST
        // return Err without overflowing `vocab_start + u32::MAX`.
        let err = reduce_shard_argmax(&[(0, 0, 1.5, 3), (1, 16384, f32::NAN, u32::MAX)])
            .expect_err("all-NaN shard must fail");
        assert!(err.contains("non-finite or empty shard"));

        // Partial-NaN shard (`val = NaN, local_idx = u32::MAX`) must fail.
        assert!(reduce_shard_argmax(&[(0, 0, f32::NAN, u32::MAX)]).is_err());

        // All-`-inf` shard must fail rather than silently emitting token 0.
        assert!(reduce_shard_argmax(&[(0, 0, f32::NEG_INFINITY, 0)]).is_err());
        assert!(reduce_shard_argmax(&[(1, 32768, f32::NEG_INFINITY, 0)]).is_err());

        // `+inf` shard must fail.
        assert!(reduce_shard_argmax(&[(1, 32768, f32::INFINITY, 5)]).is_err());

        // Valid finite shards with tie-break pick lowest global token id.
        assert_eq!(
            reduce_shard_argmax(&[(0, 0, 4.25, 10), (1, 16384, 4.25, 2)]).unwrap(),
            10
        );
        assert_eq!(
            reduce_shard_argmax(&[(0, 0, 4.25, 10), (1, 16384, 5.0, 2)]).unwrap(),
            16386
        );
    }

    #[test]
    fn whole_step_cache_key_mismatches_on_equal_address_grow() {
        // Older row class compiled under layout_generation = 1 at base addrs
        // (start_gate = 0x1000, flags = 0x2000, staging = 0x4000).
        let before_grow = WholeStepCacheKey {
            collect_full_logits: false,
            wire_precision: CollectiveWirePrecision::ExactF32,
            kv_plane_addrs: vec![0x8000],
            rec_arena_addrs: vec![0x9000],
            whole_step_addrs: (1, 0x1000, 0x2000, 0x4000),
        };
        // A larger row class grew staging/flags and the allocator reused the
        // EXACT same base addresses (0x1000, 0x2000, 0x4000), bumping
        // `layout_generation` to 2. Revisiting the older row class MUST miss
        // and force recompile instead of replaying stale stride/peer tables.
        let after_grow_same_addrs = WholeStepCacheKey {
            collect_full_logits: false,
            wire_precision: CollectiveWirePrecision::ExactF32,
            kv_plane_addrs: vec![0x8000],
            rec_arena_addrs: vec![0x9000],
            whole_step_addrs: (2, 0x1000, 0x2000, 0x4000),
        };
        assert_ne!(
            before_grow, after_grow_same_addrs,
            "layout_generation mismatch must invalidate WholeStepCacheKey even when base addresses match"
        );
    }

    #[test]
    fn sequential_launch_earlier_success_later_panic_quarantines_without_unwinding() {
        let mut rank2_called = false;
        let outcomes = launch_ranks_sequential(3, None, |r_idx| match r_idx {
            0 => RankLaunchOutcome::Launched(100usize),
            1 => panic!("simulated rank 1 panic after rank 0 launched"),
            2 => {
                rank2_called = true;
                RankLaunchOutcome::Launched(200usize)
            }
            _ => unreachable!(),
        });

        assert!(
            !rank2_called,
            "later ranks must be skipped after a prior rank panics in sequential launch"
        );
        assert_eq!(outcomes.len(), 3);
        assert!(matches!(outcomes[2], RankLaunchOutcome::NotSubmitted(_)));

        match classify_launch_outcomes(outcomes) {
            LaunchBatchSummary::Uncertain { launched, error } => {
                assert_eq!(launched, vec![(0, 100)]);
                assert!(
                    error.contains("rank 1") && error.contains("panicked"),
                    "unexpected error: {error}"
                );
            }
            LaunchBatchSummary::AllLaunched(_) => panic!("expected Uncertain quarantine"),
            LaunchBatchSummary::PartialNotSubmitted { .. } => {
                panic!("later-rank panic must quarantine via Uncertain, not PartialNotSubmitted")
            }
        }
    }

    #[test]
    fn encode_attention_domain_controls_pipelined_matches_ordinary_fragmented_and_sliding_window() {
        // Nonzero-position fragmented continuation:
        // Committed logical positions 0..19 live across 3 non-contiguous
        // physical slabs: [100..107) (7 rows), [40..45) (5 rows), [210..217) (7 rows).
        let position = 19usize;
        let committed_phys: Vec<usize> = (100..107)
            .chain(40..45)
            .chain(210..217)
            .collect();
        assert_eq!(committed_phys.len(), position);

        let visible_ranges_fn = |from: usize| -> Vec<(usize, usize)> {
            if from >= committed_phys.len() {
                return Vec::new();
            }
            coalesce_physical_ranges(&committed_phys[from..])
        };

        // Fragmented physical destinations for M = 16 new tokens (half = 8):
        // Half A (0..8) spans 3 non-contiguous physical runs: 300..303, 50..53, 88..90.
        // Half B (8..16) spans 2 non-contiguous physical runs: 400..404, 12..16.
        let dest_rows: Vec<usize> = (300..303)
            .chain(50..53)
            .chain(88..90)
            .chain(400..404)
            .chain(12..16)
            .collect();
        let m = dest_rows.len();
        let half = m / 2;
        assert_eq!(m, 16);

        let decode_i32_pairs = |bytes: &[u8]| -> Vec<(i32, i32)> {
            bytes
                .chunks_exact(8)
                .map(|c| {
                    (
                        i32::from_le_bytes([c[0], c[1], c[2], c[3]]),
                        i32::from_le_bytes([c[4], c[5], c[6], c[7]]),
                    )
                })
                .collect()
        };

        let attended_phys_rows = |vis_bytes: &[u8],
                                  fresh_bytes: &[u8],
                                  segments: usize,
                                  tok_start: usize,
                                  row_idx: usize|
         -> Vec<usize> {
            let vis_pairs = decode_i32_pairs(vis_bytes);
            let fresh_pairs = decode_i32_pairs(fresh_bytes);
            let mut out = Vec::new();
            for &(s, e) in &vis_pairs[row_idx * segments..(row_idx + 1) * segments] {
                assert!(e >= s, "encoded visible range must be (start, end) with end >= start");
                for p in s..e {
                    out.push(p as usize);
                }
            }
            let (fs, fe) = fresh_pairs[row_idx];
            assert!(
                fs >= 0 && fe > fs && (fe as usize) <= m,
                "fresh range [{fs}, {fe}) must be microbatch-local causal indices"
            );
            for local in fs..fe {
                out.push(dest_rows[tok_start + local as usize]);
            }
            out
        };

        // Test full causal + 3 sliding-window sizes:
        // - Window(5)  < half (crosses A/B boundary inside B, and drops A completely for late B rows)
        // - Window(12) > half and < position + half (crosses committed + A + B)
        // - Window(64) > position + M (sees all committed + A + B)
        for kind in [
            magnitude_state::HistoryDomainKind::Token,
            magnitude_state::HistoryDomainKind::Window { rows: 5 },
            magnitude_state::HistoryDomainKind::Window { rows: 12 },
            magnitude_state::HistoryDomainKind::Window { rows: 64 },
        ] {
            let ord_segs = required_visible_segments_for_slice(
                visible_ranges_fn,
                kind,
                &dest_rows,
                position,
                0,
                m,
            )
            .next_power_of_two()
            .max(1);
            let (_, ord_vis, ord_fresh) = encode_attention_domain_controls(
                visible_ranges_fn,
                kind,
                &dest_rows,
                position,
                0,
                m,
                ord_segs,
            )
            .expect("ordinary control encoding");

            let pipe_segs = required_visible_segments_for_slice(
                visible_ranges_fn,
                kind,
                &dest_rows,
                position,
                0,
                half,
            )
            .max(required_visible_segments_for_slice(
                visible_ranges_fn,
                kind,
                &dest_rows,
                position,
                half,
                half,
            ))
            .next_power_of_two()
            .max(1);

            let (dest_a, vis_a, fresh_a) = encode_attention_domain_controls(
                visible_ranges_fn,
                kind,
                &dest_rows,
                position,
                0,
                half,
                pipe_segs,
            )
            .expect("pipelined bank A control encoding");
            let (dest_b, vis_b, fresh_b) = encode_attention_domain_controls(
                visible_ranges_fn,
                kind,
                &dest_rows,
                position,
                half,
                half,
                pipe_segs,
            )
            .expect("pipelined bank B control encoding");

            // Check destination bytes match dest_rows[0..half] and dest_rows[half..m].
            assert_eq!(dest_a.len(), half * 4);
            assert_eq!(dest_b.len(), half * 4);

            // Check EVERY row of BOTH halves A and B attends to the EXACT same
            // ordered sequence of physical KV rows as ordinary prefill!
            for row in 0..m {
                let ord_attended = attended_phys_rows(&ord_vis, &ord_fresh, ord_segs, 0, row);
                let pipe_attended = if row < half {
                    attended_phys_rows(&vis_a, &fresh_a, pipe_segs, 0, row)
                } else {
                    attended_phys_rows(&vis_b, &fresh_b, pipe_segs, half, row - half)
                };
                assert_eq!(
                    pipe_attended, ord_attended,
                    "kind={kind:?} row={row}: pipelined attended physical rows diverged from ordinary prefill"
                );
            }
        }
    }

    /// Astra `m74gqf` #3: `normalize_mesh_rates` must use strictly comparable
    /// `experts/sec` (`1e9 / weights_ns`) units across all ranks, never mixing
    /// `1/ns` with slot counts or calibrated values with synthetic reference
    /// constants, and must explicitly tag `Measured` vs `Reference`.
    #[test]
    fn mesh_rate_normalization_unit_consistent_and_tagged() {
        // 1. All-calibrated heterogeneous GPUs (e.g. 5090 @ 2500 ns vs 3090 @ 5000 ns):
        //    exact 2:1 speed ratio -> [4/3, 2/3], tagged Measured.
        let all_cal = normalize_mesh_rates(&[(Some(2_500.0), 5_000.0), (Some(5_000.0), 5_000.0)]);
        assert_eq!(all_cal.source, MeshRateSource::Measured);
        assert_eq!(all_cal.rates.len(), 2);
        assert!((all_cal.rates[0] - (4.0 / 3.0)).abs() < 1e-12);
        assert!((all_cal.rates[1] - (2.0 / 3.0)).abs() < 1e-12);
        assert!(((all_cal.rates[0] / all_cal.rates[1]) - 2.0).abs() < 1e-12);

        // 2. Mixed calibrated/uncalibrated (rank 0 calibrated @ 1000 ns, rank 1 uncalibrated):
        //    falls back uniformly to reference `1e9 / ref_ns` across all ranks,
        //    yielding exact [1.0, 1.0] for identical reference weights and tagged Reference.
        let mixed = normalize_mesh_rates(&[(Some(1_000.0), 5_000.0), (None, 5_000.0)]);
        assert_eq!(mixed.source, MeshRateSource::Reference);
        assert!((mixed.rates[0] - 1.0).abs() < 1e-12);
        assert!((mixed.rates[1] - 1.0).abs() < 1e-12);

        // 3. All-uncalibrated with distinct reference record weights (2500 ns vs 5000 ns):
        //    strictly comparable `1e9 / ref_ns` 2:1 ratio, tagged Reference.
        let all_ref = normalize_mesh_rates(&[(None, 2_500.0), (None, 5_000.0)]);
        assert_eq!(all_ref.source, MeshRateSource::Reference);
        assert!(((all_ref.rates[0] / all_ref.rates[1]) - 2.0).abs() < 1e-12);
    }

    /// Astra `mxq8pf`: `QueuedNGramReads` must:
    /// 1. Abandon unissued queued reads cleanly on pre-submit failure so
    ///    subsequent requests never wedge on the `StoredTable` read timeline.
    /// 2. Detect `StoredTable::failure(value)` on issued reads BEFORE returning
    ///    `Ok(())` (so outputs are never consumed and sequence state is never
    ///    committed on a stored-row failure).
    /// 3. Abort the table on uncertain/unfenced failure without silently
    ///    calling `retire`.
    #[test]
    fn queued_ngram_reads_abandons_unissued_detects_failure_and_aborts_uncertain() {
        use crate::planning::DirectoryForm;
        use crate::stored_table::{RowRange, StepRows, StoredSlots, StoredTable};
        use magnitude_family_contracts::WeightDescriptor;
        use seismic_io::{CachePolicy, Reader};
        use std::time::Duration;

        const ROWS: u64 = 16;
        const WIDTH: u64 = 160;
        const ROW_BYTES: usize = 90;
        let stored = seismic::Element::named("gguf_iq4_nl").unwrap();
        let resident = seismic::Element::named("iq4g32s@rows16").unwrap();

        let make_table = |tag: &str, slots: u64| -> (std::path::PathBuf, Arc<StoredTable>) {
            let path = std::env::temp_dir().join(format!(
                "magnitude-queued-ngram-{tag}-{}.bin",
                std::process::id()
            ));
            let mut bytes = vec![0u8; 64 + (ROWS as usize) * ROW_BYTES];
            for row in 0..ROWS {
                let raw: Vec<u8> = (0..ROW_BYTES)
                    .map(|b| (row as usize * 7 + b * 13) as u8)
                    .collect();
                let encoded = resident.repack_source(stored, &[1, WIDTH], raw).unwrap();
                let off = 64 + (row as usize) * ROW_BYTES;
                bytes[off..off + ROW_BYTES].copy_from_slice(&encoded);
            }
            std::fs::write(&path, bytes).unwrap();

            let device = crate::test_support::open_backend(
                &seismic::Devices::discover(&[]).unwrap(),
                seismic::BackendName::Cpu,
            )
            .unwrap();
            let charges = seismic::Charges::tally(&device);
            let regions = [seismic::SlabRegion {
                element: resident,
                row_shape: vec![slots, WIDTH],
            }];
            let slab = seismic::SlabLayout::for_regions(1, 1, &regions).unwrap();
            let granule = slab.slab_bytes.next_multiple_of(slab.slab_alignment);
            let entry: Arc<dyn seismic::memory::Entry> =
                Arc::new(seismic::memory::Tally::unbounded(seismic::StoreIdentity::HostRam));
            let pool = seismic::Pool::open(
                &seismic::PoolCharges::one(&device.charges_in(seismic::Contract::Shared, entry)),
                seismic::Contract::Shared,
                granule,
                2 * granule,
            )
            .unwrap();
            let table = StoredTable::new(
                &charges,
                &WeightDescriptor::stored("ngram_test", [ROWS, WIDTH]),
                stored,
                resident,
                ROWS,
                WIDTH,
                StoredSlots::Whole {
                    pool,
                    records: 1,
                    record_rows: slots,
                },
                DirectoryForm::Hashed,
                vec![RowRange {
                    source: Reader::open(&path, CachePolicy::Uncached).unwrap(),
                    first: 64,
                    bytes: ROW_BYTES,
                }],
                None,
            )
            .unwrap();
            (path, Arc::new(table))
        };

        // 1. Post-queue pre-submit refusal -> abandon -> clean retry (zero wedge!).
        {
            let (path, table) = make_table("abandon-retry", 4);
            let mut guard = QueuedNGramReads::new();
            let (step1, _idx1) = guard
                .queue(&table, StepRows::Known(vec![vec![1, 2, 3, 4]]))
                .unwrap();
            // Simulate pre-submit failure right after `table.queue()` without
            // marking issued: `finish(true, ...)` must abandon step 1 cleanly.
            guard.finish(true, "pre-submit refusal").unwrap();
            assert!(
                step1.read.reached(step1.value).unwrap(),
                "abandoned step must advance the read timeline"
            );

            // Subsequent request needing all 4 slots must succeed immediately!
            let mut retry_guard = QueuedNGramReads::new();
            let (step2, idx2) = retry_guard
                .queue(&table, StepRows::Known(vec![vec![5, 6, 7, 8]]))
                .unwrap();
            retry_guard.mark_issued(&[idx2]);
            assert!(
                step2.gate.wait_signalled(step2.value, Duration::from_secs(5)).unwrap(),
                "retry step gate must open without wedging"
            );
            step2.read.reach(step2.value).unwrap();
            retry_guard.finish(true, "unused").unwrap();

            drop(table);
            let _ = std::fs::remove_file(path);
        }

        // 2. Injected StoredTable stored-row failure (out-of-range row) ->
        //    detected by `finish(true, ...)` BEFORE consuming outputs / committing!
        {
            let (path, table) = make_table("stored-failure", 4);
            let mut guard = QueuedNGramReads::new();
            let (step, idx) = guard
                .queue(&table, StepRows::Known(vec![vec![ROWS + 5]]))
                .unwrap();
            guard.mark_issued(&[idx]);
            assert!(
                step.gate.wait_signalled(step.value, Duration::from_secs(5)).unwrap(),
                "failed step gate still opens so device drains"
            );
            step.read.reach(step.value).unwrap();
            let err = guard
                .finish(true, "unused")
                .expect_err("stored-row failure must return Err before commit");
            assert!(
                err.contains("stored table step"),
                "unexpected error message: {err}"
            );
            // Failure was retired and table remains usable for clean subsequent steps.
            let mut ok_guard = QueuedNGramReads::new();
            let (step2, idx2) = ok_guard
                .queue(&table, StepRows::Known(vec![vec![1, 2]]))
                .unwrap();
            ok_guard.mark_issued(&[idx2]);
            assert!(step2.gate.wait_signalled(step2.value, Duration::from_secs(5)).unwrap());
            step2.read.reach(step2.value).unwrap();
            ok_guard.finish(true, "unused").unwrap();

            drop(table);
            let _ = std::fs::remove_file(path);
        }

        // 3. Uncertain submission -> aborts table without silently calling retire!
        {
            let (path, table) = make_table("uncertain-abort", 4);
            let mut guard = QueuedNGramReads::new();
            let (_step, idx) = guard
                .queue(&table, StepRows::Known(vec![vec![1, 2]]))
                .unwrap();
            guard.mark_uncertain(&[idx]);
            guard.finish(true, "uncertain launch fault").unwrap();
            assert!(
                table.queue(StepRows::Known(vec![vec![3]])).is_err(),
                "uncertain failure must abort the StoredTable"
            );
            drop(table);
            let _ = std::fs::remove_file(path);
        }
    }

    fn test_mesh_shard_plan(
        p: usize,
        decoder_vocab: u64,
        vocab_ranges: Vec<magnitude_cost_model::IndexRange>,
        full_model_overlap_funded: bool,
    ) -> MeshShardPlan {
        use magnitude_cost_model::{
            solve_placement, DeviceCapability, InterconnectKind, LinkCurve, ModelGeometry,
            PlacementInput, WorkloadPrior,
        };
        const GIB: u64 = 1024 * 1024 * 1024;
        let link = LinkCurve::single_regime(InterconnectKind::PcieP2p, 10e-6, 24e9, 12e-6);
        let rtx5090 = DeviceCapability::measured(1792e9, 419e12, 30 * GIB, 10e-6);
        let geom = ModelGeometry::dense(256, 512, 4, 4, 4, decoder_vocab, 0.5625, 32);
        let input = if p == 1 {
            PlacementInput::single_device(rtx5090, geom.clone(), 256 << 20, WorkloadPrior::default())
        } else {
            PlacementInput::two_device(
                [rtx5090.clone(), rtx5090],
                link,
                geom.clone(),
                256 << 20,
                WorkloadPrior::default(),
            )
        };
        let mut placement = solve_placement(&input).expect("solve test placement");
        placement.active_devices = (0..p).collect();
        placement.decode_active_devices = (0..p).collect();
        placement.prefill_active_devices = (0..p).collect();
        placement.full_model_overlap_funded = full_model_overlap_funded;
        if placement.sublayers.ffn.residency.len() < p {
            let tmpl = placement.sublayers.ffn.residency[0];
            placement.sublayers.ffn.residency = vec![tmpl; p];
            for d in &mut placement.sublayers.ffn.dispatch_by_row_class {
                let per = geom.ffn_intermediate / (p as u64);
                d.ranges = (0..p)
                    .map(|r| {
                        let s = (r as u64) * per;
                        let e = if r + 1 == p {
                            geom.ffn_intermediate
                        } else {
                            s + per
                        };
                        magnitude_cost_model::IndexRange::new(s, e)
                    })
                    .collect();
                d.cuts = d.ranges.iter().take(p - 1).map(|r| r.end).collect();
            }
            placement.sublayers.attention.q_head_ranges = (0..p)
                .map(|r| {
                    let per = geom.q_heads / (p as u64);
                    let s = (r as u64) * per;
                    let e = if r + 1 == p { geom.q_heads } else { s + per };
                    magnitude_cost_model::IndexRange::new(s, e)
                })
                .collect();
            placement.sublayers.attention.kv_head_ranges =
                placement.sublayers.attention.q_head_ranges.clone();
        }
        placement.sublayers.vocab.ranges = vocab_ranges;
        placement.sublayers.vocab.alignment = 32;
        MeshShardPlan::from_placement(
            &placement,
            geom.q_heads,
            geom.kv_heads,
            geom.effective_head_dim(),
            geom.ffn_intermediate,
            geom.vocab,
        )
        .expect("MeshShardPlan from test placement")
    }

    fn test_output_weight_plan(
        rows: u64,
        hidden: u64,
        slice: crate::mesh::AxisSlice,
    ) -> crate::planning::WeightPlan {
        let bytes = rows * hidden * 4;
        crate::planning::WeightPlan {
            role: WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            },
            component: crate::planning::ArtifactComponent {
                kind: crate::planning::ArtifactComponentKind::Target,
                identity: magnitude_artifacts::ArtifactIdentity([0; 32]),
            },
            source: Element::f32(),
            upload: Element::f32(),
            resident: Element::f32(),
            shape: vec![rows, hidden],
            descriptor: magnitude_family_contracts::WeightDescriptor::stored(
                "output.weight",
                [rows, hidden],
            ),
            source_bytes: bytes,
            resident_bytes: bytes,
            scale: None,
            bound: 0,
            holding: crate::planning::Holding::Whole,
            slice,
        }
    }

    #[test]
    fn compute_sharded_full_output_tied_and_resident_greedy_tiebreak_and_full_logits() {
        use magnitude_cost_model::IndexRange;

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let charges = seismic::Charges::tally(&device);

        // Uneven physical output.weight rows: physical_vocab = 195 < decoder.vocabulary = 256.
        let decoder_vocab = 256u64;
        let physical_vocab = 195u64;
        let hidden = 8u64;

        // Build deterministic F32 weight matrix [195, 8] and hidden vector [8]
        // with a deliberate exact tie between rank 0 (token 17) and rank 1
        // (token 128 + 3 = 131), plus a second hidden vector where rank 1
        // strictly wins at token 128 + 42 = 170.
        let mut weights_host = vec![0.0f32; (physical_vocab * hidden) as usize];
        for v in 0..physical_vocab as usize {
            for h in 0..hidden as usize {
                weights_host[v * hidden as usize + h] =
                    (((v * 13 + h * 7) % 19) as f32 - 9.0) * 0.05;
            }
        }
        // Force row 17 (rank 0) and row 131 (rank 1) to identical high dot product
        // with hidden_tie = [1, 0, ...], and row 170 (rank 1) to win on hidden_r1 = [0, 1, ...].
        for h in 0..hidden as usize {
            weights_host[17 * hidden as usize + h] = if h == 0 { 10.0 } else { 0.0 };
            weights_host[131 * hidden as usize + h] = if h == 0 { 10.0 } else { 0.0 };
            weights_host[170 * hidden as usize + h] = if h == 1 { 12.5 } else { 0.0 };
        }
        let weight_bytes: Vec<u8> = weights_host
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let mut full_weight_tensor =
            Tensor::zeros(&charges, Element::f32(), &[physical_vocab, hidden]).unwrap();
        full_weight_tensor.write_from_host(&weight_bytes).unwrap();

        let matvec_from_tensor = |t: &Tensor, hidden_vec: &[f32]| -> Vec<f32> {
            let rows = t.extents()[0] as usize;
            let cols = t.extents()[1] as usize;
            let raw = t.read_to_host().unwrap();
            let vals: Vec<f32> = raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            (0..rows)
                .map(|r| {
                    (0..cols)
                        .map(|c| vals[r * cols + c] * hidden_vec[c])
                        .sum::<f32>()
                })
                .collect()
        };

        let hidden_tie = [1.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let hidden_r1 = [0.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let p1_logits_tie = matvec_from_tensor(&full_weight_tensor, &hidden_tie);
        let p1_logits_r1 = matvec_from_tensor(&full_weight_tensor, &hidden_r1);
        assert_eq!(p1_logits_tie.len(), physical_vocab as usize);

        // Test BOTH tied-embedding (full_model_overlap_funded = false, Full output)
        // AND full_model_resident (full_model_overlap_funded = true, Full output).
        for full_model_overlap_funded in [false, true] {
            // Deliberately un-clamped shard_plan (256 > 195) to verify clamping!
            let mut shard_plan = test_mesh_shard_plan(
                2,
                decoder_vocab,
                vec![IndexRange::new(0, 128), IndexRange::new(128, 256)],
                full_model_overlap_funded,
            );
            let wp0 = test_output_weight_plan(physical_vocab, hidden, crate::mesh::AxisSlice::Full);
            let wp1 = test_output_weight_plan(physical_vocab, hidden, crate::mesh::AxisSlice::Full);
            let (vocab, assignments) =
                resolve_readout_vocab(&mut shard_plan, &[&wp0, &wp1], |_r, s, e| {
                    full_weight_tensor.slice_leading(s, e).is_ok()
                })
                .expect("resolve_readout_vocab");

            assert_eq!(vocab, physical_vocab);
            assert_eq!(shard_plan.total_vocab, physical_vocab);
            assert_eq!(
                assignments,
                vec![
                    RankReadoutVocab {
                        vocab_start: 0,
                        vocab_len: 128,
                        vocab_sharded: true,
                        slice_output_weight_view: true,
                    },
                    RankReadoutVocab {
                        vocab_start: 128,
                        vocab_len: 67,
                        vocab_sharded: true,
                        slice_output_weight_view: true,
                    },
                ]
            );
            assert_eq!(
                assignments.iter().map(|a| a.vocab_len).sum::<u64>(),
                physical_vocab
            );

            // Slice the full weight tensor zero-copy per rank and verify BOTH
            // ordinary greedy argmax AND full-logit GlobalLogitReduction parity with P=1.
            for (hidden_vec, ref_logits, expected_tok) in [
                (&hidden_tie, &p1_logits_tie, 17u32),
                (&hidden_r1, &p1_logits_r1, 170u32),
            ] {
                let mut argmax_shards = Vec::new();
                let mut summaries = Vec::new();
                let mut assembled_full = vec![0.0f32; vocab as usize];

                for (r_idx, a) in assignments.iter().enumerate() {
                    let sliced = full_weight_tensor
                        .slice_leading(a.vocab_start, a.vocab_start + a.vocab_len)
                        .expect("zero-copy slice_leading");
                    assert_eq!(sliced.extents(), &[a.vocab_len, hidden]);
                    let local_logits = matvec_from_tensor(&sliced, hidden_vec);
                    assert_eq!(local_logits.len(), a.vocab_len as usize);

                    // Local argmax with lowest-index tie-break (matching device kernel).
                    let mut best_val = f32::NEG_INFINITY;
                    let mut best_idx = 0u32;
                    for (i, &v) in local_logits.iter().enumerate() {
                        if v > best_val {
                            best_val = v;
                            best_idx = i as u32;
                        }
                    }
                    argmax_shards.push((r_idx, a.vocab_start, best_val, best_idx));

                    let shard = crate::mesh::VocabShard {
                        range: IndexRange::new(a.vocab_start, a.vocab_start + a.vocab_len),
                        alignment: shard_plan.ranks[r_idx].vocab.alignment,
                        total_vocab: vocab,
                    };
                    summaries.push(
                        LocalLogitSummary::from_local_logits(r_idx, &shard, &local_logits, 1.0, 64)
                            .unwrap(),
                    );
                    let start = a.vocab_start as usize;
                    let end = start + local_logits.len();
                    assembled_full[start..end].copy_from_slice(&local_logits);
                }

                // 1. Greedy readout matches expected global token ID (and lowest-ID tie-break).
                let greedy_tok = reduce_shard_argmax(&argmax_shards).unwrap();
                assert_eq!(greedy_tok, expected_tok);

                // 2. Full logits match P=1 exact length and bit-for-bit values.
                assert_eq!(assembled_full.len(), physical_vocab as usize);
                assert_eq!(assembled_full, *ref_logits);

                // 3. GlobalLogitReduction matches P=1 reference.
                let ref_shard = crate::mesh::VocabShard {
                    range: IndexRange::new(0, physical_vocab),
                    alignment: 32,
                    total_vocab: physical_vocab,
                };
                let ref_summary =
                    LocalLogitSummary::from_local_logits(0, &ref_shard, ref_logits, 1.0, 64)
                        .unwrap();
                let ref_red = GlobalLogitReduction::reduce(&[ref_summary], 1.0, 64).unwrap();
                let sharded_red = GlobalLogitReduction::reduce(&summaries, 1.0, 64).unwrap();
                assert_eq!(sharded_red.argmax_token(), Some(expected_tok));
                assert_eq!(sharded_red.argmax_token(), ref_red.argmax_token());
                assert!((sharded_red.global_max - ref_red.global_max).abs() < 1e-6);
                assert!((sharded_red.global_sum_exp - ref_red.global_sum_exp).abs() < 1e-9);
                assert_eq!(sharded_red.top_k, ref_red.top_k);
            }
        }

        // Also verify Inkling-2-Mini scale uneven physical vocab (200058 < 201024).
        let mut inkling_plan = test_mesh_shard_plan(
            2,
            201_024,
            vec![IndexRange::new(0, 100_512), IndexRange::new(100_512, 201_024)],
            false,
        );
        let wp0 = test_output_weight_plan(200_058, 64, crate::mesh::AxisSlice::Full);
        let wp1 = test_output_weight_plan(200_058, 64, crate::mesh::AxisSlice::Full);
        let (vocab, assignments) =
            resolve_readout_vocab(&mut inkling_plan, &[&wp0, &wp1], |_, _, _| true).unwrap();
        assert_eq!(vocab, 200_058);
        assert_eq!(inkling_plan.total_vocab, 200_058);
        assert_eq!(assignments[0].vocab_start, 0);
        assert_eq!(assignments[0].vocab_len, 100_512);
        assert_eq!(assignments[1].vocab_start, 100_512);
        assert_eq!(assignments[1].vocab_len, 99_546);
        assert!(assignments.iter().all(|a| a.vocab_sharded && a.slice_output_weight_view));
    }

    #[test]
    fn compute_sharded_full_output_fallbacks_and_p1_invariance() {
        use magnitude_cost_model::IndexRange;

        // 1. P = 1: completely unchanged (not sharded, no view slice).
        let mut p1_plan = test_mesh_shard_plan(1, 256, vec![IndexRange::new(0, 256)], true);
        let wp0 = test_output_weight_plan(256, 64, crate::mesh::AxisSlice::Full);
        let (vocab, assign) =
            resolve_readout_vocab(&mut p1_plan, &[&wp0], |_, _, _| true).unwrap();
        assert_eq!(vocab, 256);
        assert_eq!(
            assign,
            vec![RankReadoutVocab {
                vocab_start: 0,
                vocab_len: 256,
                vocab_sharded: false,
                slice_output_weight_view: false,
            }]
        );

        // 2. P = 2 with physical_vocab < 64: falls back cleanly to rank-0-only.
        let mut tiny_plan = test_mesh_shard_plan(
            2,
            48,
            vec![IndexRange::new(0, 32), IndexRange::new(32, 48)],
            false,
        );
        let wp_tiny = test_output_weight_plan(48, 64, crate::mesh::AxisSlice::Full);
        let (vocab, assign) =
            resolve_readout_vocab(&mut tiny_plan, &[&wp_tiny, &wp_tiny], |_, _, _| true).unwrap();
        assert_eq!(vocab, 48);
        assert_eq!(
            assign,
            vec![
                RankReadoutVocab {
                    vocab_start: 0,
                    vocab_len: 48,
                    vocab_sharded: false,
                    slice_output_weight_view: false,
                },
                RankReadoutVocab {
                    vocab_start: 0,
                    vocab_len: 0,
                    vocab_sharded: false,
                    slice_output_weight_view: false,
                },
            ]
        );

        // 3. P = 2 with unsupported layout on rank 1 (can_slice returns false):
        //    falls back UNIFORMLY across all ranks to rank-0-only.
        let mut exotic_plan = test_mesh_shard_plan(
            2,
            256,
            vec![IndexRange::new(0, 128), IndexRange::new(128, 256)],
            false,
        );
        let wp_full = test_output_weight_plan(256, 64, crate::mesh::AxisSlice::Full);
        let (vocab, assign) =
            resolve_readout_vocab(&mut exotic_plan, &[&wp_full, &wp_full], |r, _, _| r == 0)
                .unwrap();
        assert_eq!(vocab, 256);
        assert!(!assign[0].vocab_sharded && !assign[0].slice_output_weight_view);
        assert_eq!(assign[0].vocab_len, 256);
        assert!(!assign[1].vocab_sharded && !assign[1].slice_output_weight_view);
        assert_eq!(assign[1].vocab_len, 0);

        // 4. P = 2 with physically row-sliced output.weight (AxisSlice::Rows):
        //    keeps slice_output_weight_view = false and clamps total_vocab to summed rows.
        let mut sliced_plan = test_mesh_shard_plan(
            2,
            256,
            vec![IndexRange::new(0, 128), IndexRange::new(128, 256)],
            false,
        );
        let wp_r0 = test_output_weight_plan(
            128,
            64,
            crate::mesh::AxisSlice::Rows {
                start: 0,
                len: 128,
            },
        );
        let wp_r1 = test_output_weight_plan(
            67,
            64,
            crate::mesh::AxisSlice::Rows {
                start: 128,
                len: 67,
            },
        );
        let (vocab, assign) =
            resolve_readout_vocab(&mut sliced_plan, &[&wp_r0, &wp_r1], |_, _, _| false).unwrap();
        assert_eq!(vocab, 195);
        assert_eq!(sliced_plan.total_vocab, 195);
        assert_eq!(
            assign,
            vec![
                RankReadoutVocab {
                    vocab_start: 0,
                    vocab_len: 128,
                    vocab_sharded: true,
                    slice_output_weight_view: false,
                },
                RankReadoutVocab {
                    vocab_start: 128,
                    vocab_len: 67,
                    vocab_sharded: true,
                    slice_output_weight_view: false,
                },
            ]
        );
    }

    #[test]
    fn readout_vocab_sole_nonzero_rank_survivor_and_malformed_partition_rejection() {
        use crate::mesh::AxisSlice;
        use magnitude_cost_model::IndexRange;

        // 1. Sole nonzero-rank survivor: rank 0 has Rows [0, 0), rank 1 has Rows [0, 128).
        //    Participation is derived solely from `RankReadoutVocab` (`vocab_len > 0`),
        //    so rank 1 (and ONLY rank 1) runs readout and produces exact greedy + full logits.
        let vocab_v = 128u64;
        let mut plan = test_mesh_shard_plan(
            2,
            vocab_v,
            vec![IndexRange::new(0, 0), IndexRange::new(0, vocab_v)],
            false,
        );
        let wp_r0 = test_output_weight_plan(0, 64, AxisSlice::Rows { start: 0, len: 0 });
        let wp_r1 = test_output_weight_plan(
            vocab_v,
            64,
            AxisSlice::Rows {
                start: 0,
                len: vocab_v,
            },
        );
        let (vocab, assign) =
            resolve_readout_vocab(&mut plan, &[&wp_r0, &wp_r1], |_, _, _| false)
                .expect("sole nonzero-rank survivor must resolve cleanly");
        assert_eq!(vocab, vocab_v);
        assert_eq!(assign[0].vocab_len, 0);
        assert_eq!(assign[1].vocab_start, 0);
        assert_eq!(assign[1].vocab_len, vocab_v);
        assert!(!assign[1].vocab_sharded);
        assert!(!assign[1].slice_output_weight_view);

        // Simulate runtime readout over participating ranks only (`vocab_len > 0`):
        // rank 0 skipped, rank 1 supplies all 128 logits with peak at token 93.
        let mut ref_logits = vec![-1.0f32; vocab_v as usize];
        ref_logits[93] = 7.25;
        let mut argmax_shards = Vec::new();
        let mut summaries = Vec::new();
        let mut full = vec![0.0f32; vocab as usize];
        for (r_idx, a) in assign.iter().enumerate() {
            if a.vocab_len == 0 {
                continue;
            }
            let local = &ref_logits[a.vocab_start as usize..(a.vocab_start + a.vocab_len) as usize];
            let (best_idx, &best_val) = local
                .iter()
                .enumerate()
                .max_by(|(ia, va), (ib, vb)| va.total_cmp(vb).then_with(|| ib.cmp(ia)))
                .unwrap();
            argmax_shards.push((r_idx, a.vocab_start, best_val, best_idx as u32));
            let shard = crate::mesh::VocabShard {
                range: IndexRange::new(a.vocab_start, a.vocab_start + a.vocab_len),
                alignment: 32,
                total_vocab: vocab,
            };
            summaries.push(LocalLogitSummary::from_local_logits(r_idx, &shard, local, 1.0, 64).unwrap());
            full[a.vocab_start as usize..(a.vocab_start + a.vocab_len) as usize]
                .copy_from_slice(local);
        }
        assert_eq!(argmax_shards.len(), 1);
        assert_eq!(argmax_shards[0].0, 1);
        assert_eq!(reduce_shard_argmax(&argmax_shards).unwrap(), 93);
        assert_eq!(full, ref_logits);
        let red = GlobalLogitReduction::reduce(&summaries, 1.0, 64).unwrap();
        assert_eq!(red.argmax_token(), Some(93));

        // 2. Malformed physical partitions MUST return explicit Err:
        let base_plan = || {
            test_mesh_shard_plan(
                2,
                128,
                vec![IndexRange::new(0, 64), IndexRange::new(64, 128)],
                false,
            )
        };

        // 2a. Gap: [0, 64) + [96, 128).
        let wp_gap0 = test_output_weight_plan(64, 64, AxisSlice::Rows { start: 0, len: 64 });
        let wp_gap1 = test_output_weight_plan(32, 64, AxisSlice::Rows { start: 96, len: 32 });
        let err = resolve_readout_vocab(&mut base_plan(), &[&wp_gap0, &wp_gap1], |_, _, _| true)
            .expect_err("gap must fail");
        assert!(err.contains("breaks contiguous partition"), "unexpected: {err}");

        // 2b. Overlap: [0, 96) + [64, 128).
        let wp_ov0 = test_output_weight_plan(96, 64, AxisSlice::Rows { start: 0, len: 96 });
        let wp_ov1 = test_output_weight_plan(64, 64, AxisSlice::Rows { start: 64, len: 64 });
        let err = resolve_readout_vocab(&mut base_plan(), &[&wp_ov0, &wp_ov1], |_, _, _| true)
            .expect_err("overlap must fail");
        assert!(err.contains("breaks contiguous partition"), "unexpected: {err}");

        // 2c. Mixed Full + Rows.
        let wp_full = test_output_weight_plan(128, 64, AxisSlice::Full);
        let wp_rows = test_output_weight_plan(64, 64, AxisSlice::Rows { start: 64, len: 64 });
        let err = resolve_readout_vocab(&mut base_plan(), &[&wp_full, &wp_rows], |_, _, _| true)
            .expect_err("mixed Full + Rows must fail");
        assert!(err.contains("invalid slice"), "unexpected: {err}");

        // 2d. Non-Rows slice (Cols).
        let wp_cols = test_output_weight_plan(64, 32, AxisSlice::Cols { start: 0, len: 32 });
        let err = resolve_readout_vocab(&mut base_plan(), &[&wp_gap0, &wp_cols], |_, _, _| true)
            .expect_err("Cols slice must fail");
        assert!(err.contains("invalid slice"), "unexpected: {err}");

        // 2e. Extent mismatch (shape[0] != Rows.len).
        let wp_mismatch = test_output_weight_plan(32, 64, AxisSlice::Rows { start: 0, len: 64 });
        let err =
            resolve_readout_vocab(&mut base_plan(), &[&wp_mismatch, &wp_rows], |_, _, _| true)
                .expect_err("extent mismatch must fail");
        assert!(err.contains("!= AxisSlice::Rows len"), "unexpected: {err}");

        // 2f. Zero total vocab (all Full with 0 rows, and all Rows with 0 len).
        let wp_zero_full = test_output_weight_plan(0, 64, AxisSlice::Full);
        let err = resolve_readout_vocab(
            &mut base_plan(),
            &[&wp_zero_full, &wp_zero_full],
            |_, _, _| true,
        )
        .expect_err("zero-row Full must fail");
        assert!(err.contains("0 rows"), "unexpected: {err}");

        let wp_zero_rows = test_output_weight_plan(0, 64, AxisSlice::Rows { start: 0, len: 0 });
        let err = resolve_readout_vocab(
            &mut base_plan(),
            &[&wp_zero_rows, &wp_zero_rows],
            |_, _, _| true,
        )
        .expect_err("zero-row Rows must fail");
        assert!(err.contains("0 total rows"), "unexpected: {err}");
    }

    #[test]
    fn compute_sharded_tied_and_resident_readout_seals_and_matches_p1_on_cpu() {
        use magnitude_cost_model::IndexRange;

        let device = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).unwrap(),
            seismic::BackendName::Cpu,
        )
        .unwrap();
        let charges = seismic::Charges::tally(&device);

        // 1. Verify `shard_model_definition` propagates per-rank `active_vocabulary()`
        //    for BOTH tied-embedding (`full_model_overlap_funded = false`) and
        //    `full_model_resident` (`full_model_overlap_funded = true`) while keeping
        //    `decoder.vocabulary` full-size for `token_embd` lookup.
        let base_def = crate::planning::fixtures::fixture_definition();
        let full_vocab = base_def.decoder.vocabulary;
        let shard_vocab = full_vocab / 2;
        assert!(
            shard_vocab >= 32 && shard_vocab.is_multiple_of(32),
            "fixture vocab {full_vocab} must split on 32-token boundary"
        );
        let hidden = base_def.decoder.hidden;
        for full_model_overlap_funded in [false, true] {
            let mut shard_plan = test_mesh_shard_plan(
                2,
                full_vocab,
                vec![
                    IndexRange::new(0, shard_vocab),
                    IndexRange::new(shard_vocab, full_vocab),
                ],
                full_model_overlap_funded,
            );
            let wp0 = test_output_weight_plan(full_vocab, hidden, crate::mesh::AxisSlice::Full);
            let wp1 = test_output_weight_plan(full_vocab, hidden, crate::mesh::AxisSlice::Full);
            let (resolved_v, readout_vocabs) =
                resolve_readout_vocab(&mut shard_plan, &[&wp0, &wp1], |r, s, e| {
                    let wp = if r == 0 { &wp0 } else { &wp1 };
                    wp.resident.can_slice_leading(&wp.shape, s, e)
                })
                .expect("resolve_readout_vocab");
            assert_eq!(resolved_v, full_vocab);
            let base_exit_desc =
                crate::operators::exit_output_descriptor(&base_def.decoder).unwrap();
            for (rank, &rv) in readout_vocabs.iter().enumerate() {
                let sharded_def = shard_model_definition(&base_def, &shard_plan, rank)
                    .expect("shard_model_definition");
                // Physical weight-import definition MUST keep `exit_output_descriptor`
                // identical to `base_def` so banked `load_target_with_placement` and
                // non-banked weight import match the admitted `WeightPlan` descriptor.
                assert_eq!(
                    crate::operators::exit_output_descriptor(&sharded_def.decoder).unwrap(),
                    base_exit_desc,
                    "shard_model_definition must not alter exit_output_descriptor identity"
                );
                let prepare_def = definition_for_readout_prepare(&sharded_def, rv)
                    .expect("definition_for_readout_prepare");
                assert_eq!(
                    prepare_def.decoder.vocabulary, full_vocab,
                    "decoder.vocabulary must remain full-size for token_embd lookup"
                );
                assert_eq!(
                    prepare_def.decoder.active_vocabulary(),
                    shard_vocab,
                    "prepare active_vocabulary() must match rank {rank} compute-sharded readout V"
                );
            }
        }

        // 2. Prepare REAL CPU `readout_head_rows` kernel, seal & execute both
        //    zero-copy `slice_leading` sharded graphs (`V = shard_vocab`) over a
        //    single tied `AxisSlice::Full` `[full_vocab, hidden]` weight tensor,
        //    and verify bit-for-bit parity with the unsharded `V = full_vocab` graph.
        let entry = readout_head_rows::native_entry_with(readout_head_rows::Elements {
            NW: Element::f32(),
            OW: Element::f32(),
            A: Element::f32(),
        });
        let statics = seismic::NativeSpecialization::new().with_static("WS", 0);
        let spec = entry
            .default_specialization(&device, &statics)
            .expect("default_specialization")
            .unwrap_or(statics);
        let kernel = entry
            .prepare(&device, &spec)
            .expect("prepare CPU readout_head_rows");

        let build_readout_graph = |v_rows: u64| -> Result<_, String> {
            let mut g = device.native_graph();
            let rows_dim = Dim::from(1u64);
            let hidden_dim = Dim::from(hidden);
            let v_dim = Dim::from(v_rows);
            let scale_dim = Dim::from(0u64);
            let hidden_p = GraphDraft::port(&mut g, Element::f32(), &[&rows_dim, &hidden_dim])
                .map_err(|e| e.to_string())?;
            let out_rows_p = GraphDraft::port(&mut g, Element::i32(), &[&Dim::from(1u64)])
                .map_err(|e| e.to_string())?;
            let norm_p = GraphDraft::port(&mut g, Element::f32(), &[&hidden_dim])
                .map_err(|e| e.to_string())?;
            let weight_p = GraphDraft::port(&mut g, Element::f32(), &[&v_dim, &hidden_dim])
                .map_err(|e| e.to_string())?;
            let scale_p = GraphDraft::port(&mut g, Element::f32(), &[&scale_dim])
                .map_err(|e| e.to_string())?;
            let dims = [
                ("M", rows_dim),
                ("O", Dim::from(1u64)),
                ("V", v_dim),
                ("D", hidden_dim),
                ("PT", Dim::from(1u64)),
                ("NM", Dim::from(hidden)),
                ("WS", scale_dim),
            ];
            let logits = GraphDraft::enqueue(
                &mut g,
                &kernel,
                &dims,
                readout_head_rows::WorkflowArgs {
                    hidden: hidden_p.tensor().into(),
                    norm: norm_p.tensor().into(),
                    weight: weight_p.tensor().into(),
                    out_rows: out_rows_p.tensor().into(),
                    weight_scale: scale_p.tensor().into(),
                    epsilon: seismic::Argument::from(1e-5f32),
                    softcap: seismic::Argument::from(0.0f32),
                },
            )
            .map_err(|e| e.to_string())?
            .value;
            g.export(&logits).map_err(|e| e.to_string())?;
            let plan = g.seal().map_err(|e| e.to_string())?;
            Ok((plan, hidden_p, norm_p, weight_p, out_rows_p, scale_p, logits))
        };

        let mut full_weight = Tensor::zeros(&charges, Element::f32(), &[full_vocab, hidden]).unwrap();
        let w_bytes: Vec<u8> = (0..(full_vocab * hidden) as usize)
            .map(|i| (((i * 17 + 3) % 29) as f32 - 14.0) * 0.05)
            .flat_map(f32::to_le_bytes)
            .collect();
        full_weight.write_from_host(&w_bytes).unwrap();

        let mut hidden_t = Tensor::zeros(&charges, Element::f32(), &[1, hidden]).unwrap();
        let h_bytes: Vec<u8> = (0..hidden as usize)
            .map(|i| ((i as f32) * 0.13) - 1.5)
            .flat_map(f32::to_le_bytes)
            .collect();
        hidden_t.write_from_host(&h_bytes).unwrap();

        let mut norm_t = Tensor::zeros(&charges, Element::f32(), &[hidden]).unwrap();
        let n_bytes: Vec<u8> = (0..hidden as usize)
            .map(|i| 0.8 + (i as f32) * 0.02)
            .flat_map(f32::to_le_bytes)
            .collect();
        norm_t.write_from_host(&n_bytes).unwrap();

        let mut out_rows_t = Tensor::zeros(&charges, Element::i32(), &[1]).unwrap();
        out_rows_t.write_from_host(&0i32.to_le_bytes()).unwrap();
        let empty_scale = Tensor::zeros(&charges, Element::f32(), &[0]).unwrap();

        let run_readout = |v_rows: u64, weight_view: &Tensor| -> Vec<f32> {
            let (plan, hidden_p, norm_p, weight_p, out_rows_p, scale_p, logits_ref) =
                build_readout_graph(v_rows).expect("seal readout graph");
            let bound = plan
                .bind_static(
                    &charges,
                    &[
                        (&weight_p, weight_view),
                        (&norm_p, &norm_t),
                        (&out_rows_p, &out_rows_t),
                        (&scale_p, &empty_scale),
                    ],
                )
                .expect("bind static readout");
            let mut bindings = bound.bindings();
            bindings.set(&charges, &hidden_p, &hidden_t).unwrap();
            let mut slot = plan.new_slot(&charges).unwrap();
            let outputs = make_reusable_outputs(&plan, &charges).unwrap();
            let mut seq = device.native_sequence(NativeQueue::Compute);
            let out = slot.attach(bindings, outputs).unwrap().queue(&mut seq).unwrap();
            let logits_t = out.exported(&logits_ref).unwrap();
            seq.submit().unwrap().wait().unwrap();
            let raw = logits_t.read_to_host().unwrap();
            raw.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        };

        let ref_logits = run_readout(full_vocab, &full_weight);
        let view0 = full_weight.slice_leading(0, shard_vocab).unwrap();
        let view1 = full_weight.slice_leading(shard_vocab, full_vocab).unwrap();
        let sharded0 = run_readout(shard_vocab, &view0);
        let sharded1 = run_readout(shard_vocab, &view1);
        assert_eq!(ref_logits.len(), full_vocab as usize);
        assert_eq!(sharded0.len(), shard_vocab as usize);
        assert_eq!(sharded1.len(), shard_vocab as usize);
        let mut combined = Vec::with_capacity(full_vocab as usize);
        combined.extend_from_slice(&sharded0);
        combined.extend_from_slice(&sharded1);
        assert_eq!(combined, ref_logits);

        // 3. Astra `myfr9j` Hold #1a: forced unsliceable `Full` weight (`can_slice`
        //    returns `false` on rank 1) MUST fall back to rank-0 full `V` in BOTH
        //    prepare (`active_vocabulary()`) AND seal/execute (`readout_head_rows`)!
        {
            let mut plan = test_mesh_shard_plan(
                2,
                full_vocab,
                vec![
                    IndexRange::new(0, shard_vocab),
                    IndexRange::new(shard_vocab, full_vocab),
                ],
                false,
            );
            let wp = test_output_weight_plan(full_vocab, hidden, crate::mesh::AxisSlice::Full);
            let (resolved_v, vocabs) =
                resolve_readout_vocab(&mut plan, &[&wp, &wp], |r, _, _| r == 0).unwrap();
            assert_eq!(resolved_v, full_vocab);
            assert_eq!(vocabs[0].vocab_len, full_vocab);
            assert!(!vocabs[0].slice_output_weight_view);
            assert_eq!(vocabs[1].vocab_len, 0);

            let sharded0 = shard_model_definition(&base_def, &plan, 0).unwrap();
            let def0 = definition_for_readout_prepare(&sharded0, vocabs[0]).unwrap();
            assert_eq!(
                def0.decoder.active_vocabulary(),
                full_vocab,
                "unsliceable fallback must prepare rank 0 for full V, not V/2"
            );
            let fallback_logits = run_readout(def0.decoder.active_vocabulary(), &full_weight);
            assert_eq!(fallback_logits, ref_logits);
        }

        // 4. Astra `myfr9j` Hold #1b: `physical_vocab < decoder.vocabulary`
        //    end-to-end prepare (`active_vocabulary()`) + seal/execute on CPU!
        {
            let physical_vocab = shard_vocab + 32; // e.g. 96 < 128 (or full_vocab/2 + 32)
            assert!(physical_vocab < full_vocab);
            let mut plan = test_mesh_shard_plan(
                2,
                full_vocab,
                vec![
                    IndexRange::new(0, shard_vocab),
                    IndexRange::new(shard_vocab, full_vocab),
                ],
                false,
            );
            let wp = test_output_weight_plan(physical_vocab, hidden, crate::mesh::AxisSlice::Full);
            let (resolved_v, vocabs) =
                resolve_readout_vocab(&mut plan, &[&wp, &wp], |_, s, e| {
                    wp.resident.can_slice_leading(&wp.shape, s, e)
                })
                .unwrap();
            assert_eq!(resolved_v, physical_vocab);
            assert_eq!(vocabs[0].vocab_len, shard_vocab);
            assert_eq!(vocabs[1].vocab_len, 32);

            let sharded0 = shard_model_definition(&base_def, &plan, 0).unwrap();
            let sharded1 = shard_model_definition(&base_def, &plan, 1).unwrap();
            let def0 = definition_for_readout_prepare(&sharded0, vocabs[0]).unwrap();
            let def1 = definition_for_readout_prepare(&sharded1, vocabs[1]).unwrap();
            assert_eq!(def0.decoder.vocabulary, full_vocab);
            assert_eq!(def0.decoder.active_vocabulary(), shard_vocab);
            assert_eq!(def1.decoder.vocabulary, full_vocab);
            assert_eq!(def1.decoder.active_vocabulary(), 32);

            let phys_weight = full_weight.slice_leading(0, physical_vocab).unwrap();
            let phys_ref = run_readout(physical_vocab, &phys_weight);
            let v0 = phys_weight.slice_leading(0, shard_vocab).unwrap();
            let v1 = phys_weight.slice_leading(shard_vocab, physical_vocab).unwrap();
            let s0 = run_readout(def0.decoder.active_vocabulary(), &v0);
            let s1 = run_readout(def1.decoder.active_vocabulary(), &v1);
            let mut phys_combined = Vec::with_capacity(physical_vocab as usize);
            phys_combined.extend_from_slice(&s0);
            phys_combined.extend_from_slice(&s1);
            assert_eq!(phys_combined, phys_ref);
        }
    }

    #[test]
    fn bank_step_classification_preserves_caller_launch_work_independent_of_rows() {
        use crate::experts::StepRoute;
        use crate::operation::{LaunchWork, WorkKind};

        // 1-row prompt tail: Decode route, Prompt work (never Generation!).
        assert_eq!(
            bank_step_classification(1, LaunchWork::of([WorkKind::Prefill])),
            (StepRoute::Decode, LaunchWork::Prompt)
        );
        // Multi-row verify: Generation work (never Prompt!), route from `decodes(rows)`.
        let verify_rows = 4usize;
        let expected_verify_route =
            if crate::operators::routed::fused_graph::decodes(verify_rows as u64) {
                StepRoute::Decode
            } else {
                StepRoute::Grouped
            };
        assert_eq!(
            bank_step_classification(verify_rows, LaunchWork::of([WorkKind::Verify])),
            (expected_verify_route, LaunchWork::Generation)
        );
        // Wide verify (> decode max rows): Grouped route, still Generation work.
        assert_eq!(
            bank_step_classification(64, LaunchWork::of([WorkKind::Verify])),
            (StepRoute::Grouped, LaunchWork::Generation)
        );
        // Wide prompt: Grouped route, Prompt work.
        assert_eq!(
            bank_step_classification(64, LaunchWork::of([WorkKind::Prefill])),
            (StepRoute::Grouped, LaunchWork::Prompt)
        );
        // Single-row decode: Decode route, Generation work.
        assert_eq!(
            bank_step_classification(1, LaunchWork::of([WorkKind::Decode])),
            (StepRoute::Decode, LaunchWork::Generation)
        );
    }

    #[test]
    fn streamed_decode_chunk_size_bounds_prompt_tail_to_bank_decode_rows() {
        // `M > VERIFY_ROWS` (`!decodes(M)`): returns `None` -> runs directly
        // through `StepRoute::Grouped` (`Split::Front / Fill / Pass / Combine`).
        assert_eq!(streamed_decode_chunk_size_for(64, Some(1)), None);
        assert_eq!(streamed_decode_chunk_size_for(17, Some(1)), None);
        assert_eq!(streamed_decode_chunk_size_for(64, Some(32)), None);
        // `decode_rows < M <= VERIFY_ROWS`: returns `Some(decode_rows)` ->
        // transactional decode-tail chunking (`StepRoute::Decode`).
        assert_eq!(streamed_decode_chunk_size_for(16, Some(1)), Some(1));
        assert_eq!(streamed_decode_chunk_size_for(10, Some(4)), Some(4));
        // Within decode_rows or non-streamed/resident (None): no chunking.
        assert_eq!(streamed_decode_chunk_size_for(1, Some(1)), None);
        assert_eq!(streamed_decode_chunk_size_for(4, Some(4)), None);
        assert_eq!(streamed_decode_chunk_size_for(64, None), None);
        assert_eq!(streamed_decode_chunk_size_for(16, None), None);
    }

    #[test]
    fn grouped_streamed_split_route_and_ports_match_row_regime() {
        use crate::experts::StepRoute;
        use crate::operation::{LaunchWork, WorkKind};
        use crate::operators::routed::split::{PassPorts, RunStage, SplitBuild, SplitForm, SplitLayer, SplitPorts};

        let verify_rows = magnitude_kernels::constants::VERIFY_ROWS;
        let grouped_rows = verify_rows + 1; // 17
        let tail_rows = verify_rows; // 16

        // 1. Route + chunk selection:
        //    M > VERIFY_ROWS -> StepRoute::Grouped, no decode-tail chunking,
        //    RunStage::served(true, M) == [Front, Combine].
        assert_eq!(
            bank_step_classification(grouped_rows as usize, LaunchWork::of([WorkKind::Prefill])),
            (StepRoute::Grouped, LaunchWork::Prompt)
        );
        assert_eq!(streamed_decode_chunk_size_for(grouped_rows as usize, Some(1)), None);
        assert_eq!(
            RunStage::served(true, grouped_rows),
            &[RunStage::Front, RunStage::Combine]
        );

        //    decode_rows < M <= VERIFY_ROWS -> StepRoute::Decode, chunked to
        //    decode_rows, RunStage::served(true, M) == [Whole].
        assert_eq!(
            bank_step_classification(tail_rows as usize, LaunchWork::of([WorkKind::Prefill])),
            (StepRoute::Decode, LaunchWork::Prompt)
        );
        assert_eq!(streamed_decode_chunk_size_for(tail_rows as usize, Some(1)), Some(1));
        assert_eq!(RunStage::served(true, tail_rows), &[RunStage::Whole]);

        // 2. Verify Split::Front / PassPorts / Split::Combine port construction
        //    on CPU NativeGraph for M = 64 (fused & general routed forms).
        let cpu = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).expect("discover devices"),
            seismic::BackendName::Cpu,
        )
        .expect("CPU device for split-port test");
        let rows = 64u64;
        let rows_dim = Dim::from(rows);
        let layer_dim = constant(SplitLayer {
            experts: 64u64,
            selected: 8u64,
            width: 1024u64,
            shared: 512u64,
            hidden: 1024u64,
        });
        for fused in [true, false] {
            let form = SplitForm {
                activation: Element::bf16(),
                fused,
                join_width: 0,
                pre_width: 0,
            };
            let mut front_g = cpu.native_graph();
            let front = SplitPorts::of(
                &mut front_g,
                RunStage::Front,
                Some((&form, &layer_dim)),
                &rows_dim,
                &rows_dim,
            )
            .expect("front split ports")
            .expect("front SplitBuild");
            assert!(matches!(front, SplitBuild::Front(_)));
            if let SplitBuild::Front(c) = front {
                assert_eq!(c.coefficient.is_some(), fused);
            }

            let mut pass_g = cpu.native_graph();
            let (pass_ports, blocks_dim) =
                PassPorts::of(&mut pass_g, &form, &layer_dim, &rows_dim, &rows_dim)
                    .expect("pass ports");
            assert!(blocks_dim.fixed() > 0);
            assert_eq!(pass_ports.crossing.iter().count(), 2);

            let mut combine_g = cpu.native_graph();
            let combine = SplitPorts::of(
                &mut combine_g,
                RunStage::Combine,
                Some((&form, &layer_dim)),
                &rows_dim,
                &rows_dim,
            )
            .expect("combine split ports")
            .expect("combine SplitBuild");
            assert!(matches!(combine, SplitBuild::Back(_, _)));
            if let SplitBuild::Back(bp, blocks) = combine {
                assert_eq!(bp.crossing.shared.is_some(), fused);
                assert_eq!(blocks.fixed(), blocks_dim.fixed());
            }
        }
    }

    #[test]
    fn grouped_front_partial_issue_and_visibility_ordering() {
        use std::cell::RefCell;

        // 1. Partial issue failure on rank 0 Front (`m23hja`): drains committed
        //    prefix and returns Err immediately before submitting rank 1 (never
        //    advancing to `take_prefill_sync`).
        {
            let mut comps: Vec<usize> = Vec::new();
            let mut any_unfenced = false;
            let events = RefCell::new(Vec::<String>::new());
            let err = submit_and_wait_grouped_fronts(
                2,
                &mut comps,
                &mut any_unfenced,
                |r| {
                    events.borrow_mut().push(format!("submit:{r}"));
                    Ok(Some((r, r == 0, false)))
                },
                |r| {
                    events.borrow_mut().push(format!("wait:{r}"));
                    Err((FailedRankDisposition::NotSubmitted, "issue failed".into()))
                },
                |ev| match ev {
                    GroupedFrontEvent::Issued(r) => events.borrow_mut().push(format!("issued:{r}")),
                    GroupedFrontEvent::Uncertain(r) => {
                        events.borrow_mut().push(format!("uncertain:{r}"))
                    }
                    GroupedFrontEvent::Visible(r) => {
                        events.borrow_mut().push(format!("visible:{r}"))
                    }
                },
            )
            .expect_err("partial issue failure on rank 0 must fail");
            assert!(err.contains("issue failure"));
            assert!(!any_unfenced, "drained IssueFailed prefix is not unfenced");
            assert_eq!(*events.borrow(), vec!["submit:0", "issued:0", "wait:0"]);
            assert!(comps.is_empty());
        }

        // 2. Partial issue failure whose prefix drain fails with Uncertain sets
        //    `any_unfenced = true` and marks ngrams uncertain.
        {
            let mut comps: Vec<usize> = Vec::new();
            let mut any_unfenced = false;
            let mut uncertain_ranks = Vec::new();
            let _ = submit_and_wait_grouped_fronts(
                2,
                &mut comps,
                &mut any_unfenced,
                |r| Ok(Some((r, r == 0, false))),
                |_| Err((FailedRankDisposition::Uncertain, "device lost".into())),
                |ev| {
                    if let GroupedFrontEvent::Uncertain(r) = ev {
                        uncertain_ranks.push(r);
                    }
                },
            )
            .expect_err("uncertain prefix drain must fail");
            assert!(any_unfenced);
            assert_eq!(uncertain_ranks, vec![0]);
        }

        // 3. Multi-rank visibility ordering (`mrcp25`): ALL ranks submit Front
        //    BEFORE ANY rank waits for visibility.
        {
            let mut comps: Vec<usize> = Vec::new();
            let mut any_unfenced = false;
            let events = RefCell::new(Vec::<String>::new());
            submit_and_wait_grouped_fronts(
                2,
                &mut comps,
                &mut any_unfenced,
                |r| {
                    events.borrow_mut().push(format!("submit:{r}"));
                    Ok(Some((r, false, true)))
                },
                |r| {
                    events.borrow_mut().push(format!("wait:{r}"));
                    Ok(())
                },
                |ev| match ev {
                    GroupedFrontEvent::Issued(r) => events.borrow_mut().push(format!("issued:{r}")),
                    GroupedFrontEvent::Uncertain(r) => {
                        events.borrow_mut().push(format!("uncertain:{r}"))
                    }
                    GroupedFrontEvent::Visible(r) => {
                        events.borrow_mut().push(format!("visible:{r}"))
                    }
                },
            )
            .expect("multi-rank front visibility succeeds");
            assert!(!any_unfenced);
            assert!(comps.is_empty());
            assert_eq!(
                *events.borrow(),
                vec![
                    "submit:0",
                    "issued:0",
                    "submit:1",
                    "issued:1",
                    "wait:0",
                    "visible:0",
                    "wait:1",
                    "visible:1",
                ]
            );
        }

        // 4. Front visibility `wait` failure sets `any_unfenced = true` (`m23hja`).
        {
            let mut comps: Vec<usize> = Vec::new();
            let mut any_unfenced = false;
            let err = submit_and_wait_grouped_fronts(
                2,
                &mut comps,
                &mut any_unfenced,
                |r| Ok(Some((r, false, true))),
                |r| {
                    if r == 1 {
                        Err((FailedRankDisposition::NotSubmitted, "wait failed".into()))
                    } else {
                        Ok(())
                    }
                },
                |_| {},
            )
            .expect_err("visibility wait error must fail");
            assert!(err.contains("wait grouped front completion"));
            assert!(
                any_unfenced,
                "Front visibility wait error must set any_unfenced = true"
            );
        }

        // 5. Rank-0 Front accepted into `visibility_waits`, rank-1 refuses
        //    (`NotSubmitted`), and draining rank-0's accepted Front faults
        //    (`m8xrsg`): rank-0 MUST be waited, its fault reported, and
        //    `any_unfenced` set to `true`.
        {
            let mut comps: Vec<usize> = Vec::new();
            let mut any_unfenced = false;
            let waited = RefCell::new(Vec::<usize>::new());
            let err = submit_and_wait_grouped_fronts(
                2,
                &mut comps,
                &mut any_unfenced,
                |r| {
                    if r == 0 {
                        Ok(Some((0usize, false, true)))
                    } else {
                        Err((FailedRankDisposition::NotSubmitted, "rank 1 refused".into()))
                    }
                },
                |r| {
                    waited.borrow_mut().push(r);
                    Err((FailedRankDisposition::Uncertain, "rank 0 front fault".into()))
                },
                |_| {},
            )
            .expect_err("rank 1 refusal + rank 0 wait fault must fail");
            assert_eq!(*waited.borrow(), vec![0], "rank 0 accepted Front must be waited");
            assert!(err.contains("rank 1 refused"));
            assert!(err.contains("rank 0 accepted front wait failed"));
            assert!(
                any_unfenced,
                "wait fault while draining accepted rank 0 Front must set any_unfenced = true"
            );
        }
    }

    #[test]
    fn grouped_dma_pass_disposition_and_later_rank_refusal_fencing() {
        // 1. Definitely NotSubmitted DMA Pass closes cleanly WITHOUT quarantining
        //    its generation and WITHOUT setting `any_unfenced` (`m23hja`).
        {
            let mut accepted_fences: Vec<usize> = Vec::new();
            let mut any_unfenced = false;
            let mut closed_empty = false;
            let mut quarantined = false;
            let err = finalize_tracked_dma_pass_submit::<usize, usize>(
                0,
                Err((FailedRankDisposition::NotSubmitted, "rejected".into())),
                &mut accepted_fences,
                &mut any_unfenced,
                |action| match action {
                    GroupedPassAction::Accept(_) => panic!("must not accept"),
                    GroupedPassAction::CloseEmpty => closed_empty = true,
                    GroupedPassAction::Quarantine => quarantined = true,
                },
                |_| Ok(()),
            )
            .expect_err("NotSubmitted must return Err");
            assert!(err.contains("submit grouped ffn pass 0"));
            assert!(closed_empty, "NotSubmitted must close reader admission cleanly");
            assert!(!quarantined, "NotSubmitted must NOT quarantine generation");
            assert!(!any_unfenced, "NotSubmitted must NOT set any_unfenced");
            assert!(accepted_fences.is_empty());
        }

        // 2. Rank 0 Pass accepted, then Rank 1 refuses -> Rank 0's accepted
        //    Pass fence MUST be waited before returning Err (`m23hja`).
        {
            let mut accepted_fences: Vec<usize> = Vec::new();
            let mut any_unfenced = false;
            let mut r0_accepted = false;
            let mut r1_closed = false;
            let mut r1_quarantined = false;

            // Rank 0 accepts.
            finalize_tracked_dma_pass_submit::<usize, usize>(
                0,
                Ok((100, 77, false)),
                &mut accepted_fences,
                &mut any_unfenced,
                |action| match action {
                    GroupedPassAction::Accept(comp) => {
                        assert_eq!(comp, 100);
                        r0_accepted = true;
                    }
                    _ => panic!("rank 0 accepted"),
                },
                |_| Ok(()),
            )
            .expect("rank 0 pass accepted");
            assert!(r0_accepted);
            assert_eq!(accepted_fences, vec![77]);

            // Rank 1 refuses with NotSubmitted.
            let _ = finalize_tracked_dma_pass_submit::<usize, usize>(
                0,
                Err((FailedRankDisposition::NotSubmitted, "rank 1 refused".into())),
                &mut accepted_fences,
                &mut any_unfenced,
                |action| match action {
                    GroupedPassAction::CloseEmpty => r1_closed = true,
                    GroupedPassAction::Quarantine => r1_quarantined = true,
                    GroupedPassAction::Accept(_) => panic!("rank 1 refused"),
                },
                |_| Ok(()),
            )
            .expect_err("rank 1 refusal");
            assert!(r1_closed && !r1_quarantined);

            // Cleanup fences rank 0's accepted pass before returning Err.
            let mut fenced = Vec::new();
            fence_accepted_dma_passes(
                accepted_fences,
                |f| {
                    fenced.push(f);
                    Ok(true)
                },
                &mut any_unfenced,
            );
            assert_eq!(fenced, vec![77]);
            assert!(!any_unfenced, "fenced rank 0 pass proves quiescence");
        }

        // 3. If fencing an earlier accepted pass times out or errors,
        //    `any_unfenced` MUST flip to `true` so outer cleanup quarantines.
        {
            let mut any_unfenced = false;
            fence_accepted_dma_passes(vec![99usize], |_| Ok(false), &mut any_unfenced);
            assert!(any_unfenced, "timed-out pass fence must mark any_unfenced");
        }

        // 4. Step-scoped `accepted_dma_pass_fences` across `Combine` flush
        //    refusal (`m8xrsg`): both ranks accept `Pass`, `queue_grouped_streamed_ffn_layer`
        //    returns `Ok(())`, then the subsequent `Combine` flush refuses before
        //    issuing -> outer step cleanup STILL drains BOTH accepted pass fences.
        {
            let mut step_accepted_fences: Vec<usize> = Vec::new();
            let mut any_unfenced = false;
            for (r, fence_id) in [(0usize, 101usize), (1usize, 102usize)] {
                finalize_tracked_dma_pass_submit::<usize, usize>(
                    0,
                    Ok((r, fence_id, false)),
                    &mut step_accepted_fences,
                    &mut any_unfenced,
                    |_| {},
                    |_| Ok(()),
                )
                .expect("pass accepted");
            }
            // Simulate subsequent `Combine` flush refusing before GPU issue.
            let combine_flush_res: Result<(), String> = Err("combine flush refused".into());
            assert!(combine_flush_res.is_err());
            let mut drained = Vec::new();
            if combine_flush_res.is_err() && !step_accepted_fences.is_empty() {
                fence_accepted_dma_passes(
                    step_accepted_fences,
                    |f| {
                        drained.push(f);
                        Ok(true)
                    },
                    &mut any_unfenced,
                );
            }
            assert_eq!(drained, vec![101, 102]);
            assert!(!any_unfenced);
        }
    }

    #[test]
    fn grouped_general_routed_shared_expert_with_hyper_connections_exports_site_input() {
        // Witness for `mw6usx`: under HyperConnections (`S > 1`), `Front` takes
        // `[M, S * H]` stream carry and computes `[M, H]` `site.input`. Exporting
        // `site.input` from `Front` lets `Combine` bind `[M, H]` (not `[M, S*H]`)
        // to its shared-expert hidden input port with exact shape & value parity.
        let cpu = crate::test_support::open_backend(
            &seismic::Devices::discover(&[]).expect("discover devices"),
            seismic::BackendName::Cpu,
        )
        .expect("CPU device");
        let charges = seismic::Charges::tally(&cpu);
        let (rows, streams, hidden) = (2u64, 4u64, 8u64);
        let rows_dim = Dim::from(rows);
        let streams_w = Dim::from(streams * hidden);
        let hidden_dim = Dim::from(hidden);

        let f32_copy = crate::programs::native_target_graph::block_attn_res::prepare_kernel(
            &cpu,
            feature_copy::native_entry_with(feature_copy::Elements { A: Element::f32() }),
            &[],
        )
        .expect("prepare f32 feature_copy");

        // Front graph: takes `[M, S * H]` stream carry, extracts `[M, H]`
        // site.input (leading rows), copies into a fresh `[M, H]` local tensor,
        // and exports it.
        let mut front_g = cpu.native_graph();
        let streams_in =
            GraphDraft::port(&mut front_g, Element::f32(), &[&rows_dim, &streams_w]).unwrap();
        let site_input = streams_in
            .tensor()
            .reshape(&[rows * streams, hidden])
            .slice_leading(0, rows);
        let mut site_out_local = front_g
            .local_for(&f32_copy, "out", &[("M", rows), ("D", hidden)])
            .unwrap();
        front_g
            .enqueue(
                &f32_copy,
                feature_copy::WorkflowArgs {
                    input: (&site_input).into(),
                    out: site_out_local.tensor_mut().into(),
                },
            )
            .unwrap();
        let copied_site_in = site_out_local.tensor().clone();
        front_g.export(&copied_site_in).unwrap();
        let front_plan = front_g.seal().unwrap();

        // Combine graph: declares `[M, H]` shared-expert hidden input port
        // (matching `GeneralRouted` with `routed_op.shared.is_some()`).
        let mut combine_g = cpu.native_graph();
        let combine_hidden_in =
            GraphDraft::port(&mut combine_g, Element::f32(), &[&rows_dim, &hidden_dim]).unwrap();
        let mut combine_out_local = combine_g
            .local_for(&f32_copy, "out", &[("M", rows), ("D", hidden)])
            .unwrap();
        combine_g
            .enqueue(
                &f32_copy,
                feature_copy::WorkflowArgs {
                    input: combine_hidden_in.tensor().into(),
                    out: combine_out_local.tensor_mut().into(),
                },
            )
            .unwrap();
        let combine_out = combine_out_local.tensor().clone();
        combine_g.export(&combine_out).unwrap();
        let combine_plan = combine_g.seal().unwrap();

        let stream_data: Vec<f32> = (0..(rows * streams * hidden))
            .map(|i| (i as f32) * 0.25 + 1.0)
            .collect();
        let stream_bytes: Vec<u8> = stream_data.iter().flat_map(|v| v.to_le_bytes()).collect();
        let stream_tensor =
            Tensor::from_host(&charges, Element::f32(), &[rows, streams * hidden], &stream_bytes)
                .unwrap();

        // Exercise production export-decision & Combine hidden-input resolution:
        // reverting `should_export_grouped_shared_input` or
        // `resolve_grouped_combine_hidden` immediately breaks this test.
        assert!(should_export_grouped_shared_input(true, true));
        assert!(!should_export_grouped_shared_input(false, true));
        assert!(!should_export_grouped_shared_input(true, false));

        // Run Front -> export `[M, H]` site_input when production decision says so.
        let front_bound = front_plan.bind_static(&charges, &[]).unwrap();
        let mut front_slot = front_plan.new_slot(&charges).unwrap();
        let mut fb = front_bound.bindings();
        fb.set(&charges, &streams_in, &stream_tensor).unwrap();
        let (front_out, front_comp) = front_slot
            .attach(fb, front_plan.new_outputs(&charges).unwrap())
            .unwrap()
            .submit()
            .unwrap();
        front_comp.wait().unwrap();
        let exported_site_in = should_export_grouped_shared_input(true, true)
            .then(|| front_out.exported(&copied_site_in).unwrap());
        assert_eq!(
            exported_site_in.as_ref().unwrap().extents(),
            &[rows, hidden]
        );

        // Binding without exported `site.input` (what happens if the `[M, H]`
        // export is reverted) resolves to `[M, S * H]` and MUST fail to bind
        // into `[M, H]` Combine; with the production export it succeeds with
        // exact value parity.
        let combine_bound = combine_plan.bind_static(&charges, &[]).unwrap();
        let mut cb_wrong = combine_bound.bindings();
        let fallback_unexported = resolve_grouped_combine_hidden(None, &stream_tensor);
        assert!(
            cb_wrong
                .set(&charges, &combine_hidden_in, fallback_unexported)
                .is_err(),
            "binding unexported [M, S*H] stream carry to [M, H] combine_hidden_in must fail"
        );
        let resolved_shared_in =
            resolve_grouped_combine_hidden(exported_site_in.as_ref(), &stream_tensor);
        let mut cb = combine_bound.bindings();
        cb.set(&charges, &combine_hidden_in, resolved_shared_in)
            .expect("binding production-resolved [M, H] site.input to combine_hidden_in must succeed");
        let mut combine_slot = combine_plan.new_slot(&charges).unwrap();
        let (comb_out, comb_comp) = combine_slot
            .attach(cb, combine_plan.new_outputs(&charges).unwrap())
            .unwrap()
            .submit()
            .unwrap();
        comb_comp.wait().unwrap();
        let got_bytes: Vec<u8> = comb_out
            .exported(&combine_out)
            .unwrap()
            .read_to_host()
            .unwrap();
        let got: Vec<f32> = got_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(got, stream_data[..(rows * hidden) as usize]);
    }

    #[test]
    fn sharded_bar_submission_honors_direct_from_and_pipelined_override() {
        use crate::programs::graph::PrefillSubmission;
        use crate::programs::native_target_graph::block_attn_res_graph::resolve_sharded_bar_submission;
        use std::num::NonZeroUsize;

        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 8,
            max_selected_rows: 8,
            max_drafting_slots: 8,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: NonZeroUsize::MIN,
            conversations: NonZeroUsize::MIN,
        };
        let policy = PrefillSubmission::DirectFrom { min_rows: 64 };
        // Ordinary `ensure_bar_row_class` (`None`): wide M = 64 -> Direct, M = 1 -> Graphed.
        assert_eq!(
            resolve_sharded_bar_submission(policy, 64, limits, None),
            SubmissionMode::Direct
        );
        assert_eq!(
            resolve_sharded_bar_submission(policy, 1, limits, None),
            SubmissionMode::Graphed
        );
        // Pipelined `ensure_pipelined_bar_row_class` (`Some(Direct)`): always Direct.
        assert_eq!(
            resolve_sharded_bar_submission(
                PrefillSubmission::Graphed,
                32,
                limits,
                Some(SubmissionMode::Direct)
            ),
            SubmissionMode::Direct
        );
    }

    #[test]
    fn row_class_admission_evicts_on_rejection_and_preserves_lru_epoch() {
        use std::collections::BTreeMap;

        // Per-rank LRU cache with capacity 2 (`key -> last_used_epoch`).
        struct RankLru {
            epoch: u64,
            entries: BTreeMap<(u64, u64), u64>,
        }
        impl RankLru {
            fn ensure(&mut self, key: (u64, u64), cap: usize) {
                self.epoch += 1;
                if let Some(ep) = self.entries.get_mut(&key) {
                    *ep = self.epoch;
                    return;
                }
                if self.entries.len() >= cap {
                    let victim = *self
                        .entries
                        .iter()
                        .min_by_key(|(_, ep)| **ep)
                        .expect("non-empty")
                        .0;
                    self.entries.remove(&victim);
                }
                self.entries.insert(key, self.epoch);
            }
        }

        let mut ranks = [
            RankLru { epoch: 0, entries: BTreeMap::new() },
            RankLru { epoch: 0, entries: BTreeMap::new() },
        ];
        let mut validations = 0usize;

        // 1. Run the exact same mismatched shape TWICE through `admit_row_class`:
        //    BOTH attempts must validate, fail, evict every rank, and refuse!
        let bad_key = (64u64, 1u64);
        for attempt in 1..=2 {
            let all_present = ranks.iter().all(|r| r.entries.contains_key(&bad_key));
            let err = admit_row_class(
                &mut ranks,
                bad_key,
                all_present,
                |rs| {
                    for r in rs.iter_mut() {
                        r.ensure(bad_key, 2);
                    }
                    Ok(())
                },
                |_| {
                    validations += 1;
                    Err("rank 1 layer 0 FFN variant disagrees with rank 0".into())
                },
                |rs, k| {
                    for r in rs.iter_mut() {
                        r.entries.remove(&k);
                    }
                },
            )
            .expect_err("mismatched shape must refuse");
            assert!(err.contains("disagrees with rank 0"));
            assert_eq!(validations, attempt);
            assert!(
                ranks.iter().all(|r| !r.entries.contains_key(&bad_key)),
                "rejected shape must be evicted from all ranks on attempt {attempt}"
            );
        }

        // 2. Access sequence `A, B, A, C` at capacity 2 (`m6737t`):
        //    - Second `A` skips validation (zero per-decode scan) while STILL
        //      touching `last_used_epoch` via `ensure_all_ranks`,
        //    - Inserting `C` therefore evicts cold `B`, NOT hot `A`!
        let (a, b, c) = ((16u64, 1u64), (32u64, 1u64), (128u64, 1u64));
        for (key, expect_validate) in [(a, true), (b, true), (a, false), (c, true)] {
            let before_v = validations;
            let all_present = ranks.iter().all(|r| r.entries.contains_key(&key));
            admit_row_class(
                &mut ranks,
                key,
                all_present,
                |rs| {
                    for r in rs.iter_mut() {
                        r.ensure(key, 2);
                    }
                    Ok(())
                },
                |_| {
                    validations += 1;
                    Ok(())
                },
                |_, _| panic!("must not evict on Ok"),
            )
            .expect("symmetric class admits cleanly");
            assert_eq!(
                validations - before_v,
                usize::from(expect_validate),
                "unexpected validation count for key {key:?}"
            );
        }
        for (r_idx, r) in ranks.iter().enumerate() {
            assert!(
                r.entries.contains_key(&a),
                "rank {r_idx}: hot A must remain resident after A, B, A, C"
            );
            assert!(
                !r.entries.contains_key(&b),
                "rank {r_idx}: cold B must be evicted after A, B, A, C"
            );
            assert!(
                r.entries.contains_key(&c),
                "rank {r_idx}: newly inserted C must be resident"
            );
        }
    }

    #[test]
    fn transactional_multi_chunk_validates_rolls_back_on_refusal_and_aggregates_timings() {
        // 1. Whole-call validation rejects empty tokens, short/extra coords,
        //    and context overflow BEFORE any chunking or slice indexing.
        assert!(validate_step_inputs(0, 64, &[], None).is_err());
        assert!(
            validate_step_inputs(0, 64, &[1, 2, 3, 4], Some(&[[0; 3]; 2])).is_err(),
            "short coords must fail before chunking"
        );
        assert!(
            validate_step_inputs(0, 64, &[1, 2], Some(&[[0; 3]; 4])).is_err(),
            "extra coords must fail before chunking"
        );
        assert!(
            validate_step_inputs(62, 64, &[1, 2, 3, 4], None).is_err(),
            "context overflow must fail before committing any chunk prefix"
        );
        assert!(validate_step_inputs(5, 64, &[1, 2, 3, 4, 5, 6], Some(&[[0; 3]; 6])).is_ok());

        // 2. Real 2-rank CPU MeshStateStore at non-page-aligned initial position 5
        //    with committed NGram tokens [10, 20, 30, 40, 50]:
        //    Inject refusal on chunk 2 of a 3-chunk step, verify `seq` is 100%
        //    unmutated (position, NGram committed_tokens, occupied rows), then
        //    retry the exact same input and verify exact parity with an
        //    uninterrupted run plus additive timing aggregation.
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let (dev0, tally0) = seismic::testing::open_backend_tallied(
            &catalog,
            seismic::BackendName::Cpu,
            Default::default(),
        )
        .unwrap();
        let (dev1, tally1) = seismic::testing::open_backend_tallied(
            &catalog,
            seismic::BackendName::Cpu,
            Default::default(),
        )
        .unwrap();
        let base_def = crate::planning::fixtures::fixture_definition();
        let manifest = crate::planning::fixtures::fixture_manifest(&base_def);
        let load = ModelLoadPlan::derive(
            &manifest,
            &base_def,
            crate::ComponentSelection {
                head: false,
                vision: false,
            },
            crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cpu),
            crate::PlannedMethod::Plain,
            default_sharded_limits(64),
        )
        .unwrap();
        let state_plan =
            plan_sharded_state(&base_def, &load, KvCodec::Dense, 64, 64 << 20).unwrap();
        let make_cpu_store = |dev: &Device, base_tally: &seismic::memory::Tally| {
            let entry: Arc<dyn seismic::memory::Entry> = Arc::new(base_tally.clone());
            let charges = dev.charges_in(Contract::DeviceOnly, entry);
            let pool_charges = PoolCharges::one(&charges);
            let target_state = state_plan.target_state();
            let granule = target_state.granule;
            let mut sized_domains = Vec::with_capacity(target_state.history.len());
            for mut dom in target_state.history.clone() {
                dom.logical_rows = 2048;
                sized_domains.push(dom);
            }
            let history_pool =
                Pool::open(&pool_charges, Contract::DeviceOnly, granule, granule * 64).unwrap();
            let (_store, bindings) = StateStore::new(
                &charges,
                StatePools {
                    history: history_pool,
                    recurrent: None,
                },
                2048,
                2048,
                sized_domains,
                target_state.recurrent_components.clone(),
                target_state.bank_capacity,
            )
            .unwrap();
            bindings
        };
        let mut mesh_state = MeshStateStore::new(vec![
            make_cpu_store(&dev0, &tally0),
            make_cpu_store(&dev1, &tally1),
        ])
        .unwrap();

        let commit_adv = |ms: &MeshStateStore, adv: magnitude_state::MeshOwnedAdvance| {
            match ms.commit_all(adv) {
                Ok(magnitude_state::MeshAdvanceResolution::Committed(s)) => s,
                Ok(magnitude_state::MeshAdvanceResolution::Aborted(_)) => {
                    panic!("unexpected abort")
                }
                Err((_, e)) => panic!("commit_all failed: {e}"),
            }
        };

        // Advance initial sequence to non-page-aligned position 5 with NGram history,
        // and write deterministic sentinel bytes into both ranks' KV plane rows 0..5.
        let init_tokens = [10i32, 20, 30, 40, 50];
        let mut seq = mesh_state.create().unwrap();
        mesh_state.provision(&seq.demands(init_tokens.len()), 0).unwrap();
        let adv0 = match mesh_state.prepare_advance(seq, init_tokens.len()) {
            Ok(a) => a,
            Err((_, e)) => panic!("prepare_advance init: {e}"),
        };
        let mut sentinel_rows: Vec<Vec<u8>> = Vec::with_capacity(2);
        for r_idx in 0..2 {
            let b = adv0.bindings(r_idx);
            let plane = &b.history[0].buffer;
            let dests = &b.destinations[0];
            let start_row = dests[0] as u64;
            let end_row = start_row + (dests.len() as u64);
            let mut slice = plane.physical_slab_slice(start_row, end_row).unwrap();
            let bytes: Vec<u8> = (0..slice.byte_len() as usize)
                .map(|i| {
                    let b = ((r_idx * 37 + i * 13 + 7) & 0xFF) as u8;
                    if i % 2 == 1 { b & 0x3B } else { b }
                })
                .collect();
            slice.write_from_host(&bytes).unwrap();
            sentinel_rows.push(bytes);
        }
        seq = commit_adv(&mesh_state, adv0);
        seq.record_committed_tokens(&init_tokens);
        assert_eq!(seq.position(), 5);
        assert_eq!(seq.committed_tokens(), &[10, 20, 30, 40, 50]);

        // Also build an uninterrupted reference sequence starting at the same state,
        // AND verify that copying an ENTIRE slab (`[0..slab_rows)`) via
        // `physical_slab_slice` + `submit_fill_copies` succeeds and preserves every
        // sentinel byte (whereas `slice_leading(0, slab_rows)` stays a slab view
        // that `submit_fill_copies` refuses!).
        let slab_rows = mesh_state.history_page_rows(magnitude_state::HistoryDomainId(0)) as u64;
        let mut ref_seq = mesh_state.create().unwrap();
        mesh_state.provision(&ref_seq.demands(init_tokens.len()), 0).unwrap();
        let adv_ref0 = match mesh_state.prepare_advance(ref_seq, init_tokens.len()) {
            Ok(a) => a,
            Err((_, e)) => panic!("prepare_advance ref init: {e}"),
        };
        {
            let b = adv_ref0.bindings(0);
            let plane = &b.history[0].buffer;
            let dst_slab_start = ((b.destinations[0][0] as u64) / slab_rows) * slab_rows;
            assert_ne!(dst_slab_start, 0, "ref_seq must occupy a distinct slab from seq");
            let mut full_src = plane.physical_slab_slice(0, slab_rows).unwrap();
            let full_slab_bytes: Vec<u8> = (0..full_src.byte_len() as usize)
                .map(|i| {
                    let b = ((i * 29 + 11) & 0xFF) as u8;
                    if i % 2 == 1 { b & 0x3B } else { b }
                })
                .collect();
            full_src.write_from_host(&full_slab_bytes).unwrap();
            let full_dst = plane
                .physical_slab_slice(dst_slab_start, dst_slab_start + slab_rows)
                .unwrap();
            // Whole-slab `slice_leading` stays a slab view and is refused by `submit_fill_copies`.
            let slab_view_src = plane.slice_leading(0, slab_rows).unwrap();
            let slab_view_dst = plane
                .slice_leading(dst_slab_start, dst_slab_start + slab_rows)
                .unwrap();
            assert!(
                dev0.submit_fill_copies(&[seismic::TransferRun {
                    source: &slab_view_src,
                    source_offset: 0,
                    destination: &slab_view_dst,
                    destination_offset: 0,
                    bytes: full_src.byte_len(),
                }])
                .is_err(),
                "whole-slab slice_leading must remain a slab view refused by submit_fill_copies"
            );
            // `physical_slab_slice` succeeds on the exact same full-slab run and copies bit-for-bit!
            dev0.submit_fill_copies(&[seismic::TransferRun {
                source: &full_src,
                source_offset: 0,
                destination: &full_dst,
                destination_offset: 0,
                bytes: full_src.byte_len(),
            }])
            .unwrap()
            .wait()
            .unwrap();
            assert_eq!(full_dst.read_to_host().unwrap(), full_slab_bytes);
            // Restore seq's sentinel bytes in rows 0..5 on rank 0 after full-slab witness.
            let mut restore = plane.physical_slab_slice(0, init_tokens.len() as u64).unwrap();
            restore.write_from_host(&sentinel_rows[0]).unwrap();
        }
        ref_seq = commit_adv(&mesh_state, adv_ref0);
        ref_seq.record_committed_tokens(&init_tokens);

        let step_tokens = [101i32, 102, 103, 104, 105, 106];
        let step_coords: Vec<[i32; 3]> = (5..11).map(|p| [p, p, p]).collect();

        struct ChunkCtx<'a> {
            mesh_state: &'a mut MeshStateStore,
            devices: [&'a Device; 2],
            fail_on_chunk: Option<usize>,
            chunks_seen: usize,
        }

        let exec_chunk = |ctx: &mut ChunkCtx<'_>,
                          s: MeshSequenceState,
                          toks: &[i32],
                          _coords: Option<&[[i32; 3]]>,
                          want_full: bool|
         -> Result<(MeshSequenceState, MeshStepOutput), (MeshSequenceState, String)> {
            let chunk_idx = ctx.chunks_seen;
            ctx.chunks_seen += 1;
            if ctx.fail_on_chunk == Some(chunk_idx) {
                return Err((s, format!("injected refusal on chunk {chunk_idx}")));
            }
            if let Err(e) = ctx.mesh_state.provision(&s.demands(toks.len()), 0) {
                return Err((s, e.to_string()));
            }
            let adv = match ctx.mesh_state.prepare_advance(s, toks.len()) {
                Ok(a) => a,
                Err((sb, e)) => return Err((sb, e.to_string())),
            };
            let mut committed = commit_adv(ctx.mesh_state, adv);
            committed.record_committed_tokens(toks);
            let last_tok = *toks.last().unwrap() as u32;
            let timing = MeshStepTiming {
                host_enqueue_ms: 1.5,
                host_upload_ms: 0.25,
                host_queue_ms: 0.75,
                host_submit_ms: 0.5,
                device_drain_ms: 2.0,
                first_launch_to_last_done_ms: 2.5,
                readout_ms: 0.5,
                other_host_ms: 0.25,
                wall_ms: 4.25,
            };
            let out = MeshStepOutput {
                argmax_token: last_tok + 1000,
                reduction: None,
                full_logits: want_full.then(|| vec![last_tok as f32; 4]),
                timing,
            };
            Ok((committed, out))
        };

        // 2a. Inject refusal on chunk 2 (index 1): MUST roll back cleanly and
        //     return original `seq` unmutated (position=5, NGram=[10..50]),
        //     retiring the aborted ephemeral working fork's request_id without
        //     retiring or committing into the caller's request_id.
        let orig_caller_id = seq.request_id();
        let mut ctx_fail = ChunkCtx {
            mesh_state: &mut mesh_state,
            devices: [&dev0, &dev1],
            fail_on_chunk: Some(1),
            chunks_seen: 0,
        };
        let (seq_after_fail, err) = match run_transactional_chunks(
            &mut ctx_fail,
            Instant::now(),
            seq,
            &step_tokens,
            Some(&step_coords),
            2,
            true,
            |ctx, forked| relocate_mesh_blocked_tails(ctx.mesh_state, &ctx.devices, forked),
            exec_chunk,
        ) {
            Ok(_) => panic!("chunk 2 refusal must fail whole call"),
            Err(e) => e,
        };
        assert!(err.contains("injected refusal on chunk 1"), "unexpected: {err}");
        assert_eq!(seq_after_fail.request_id(), orig_caller_id);
        assert_eq!(seq_after_fail.position(), 5, "original seq position must stay unmutated");
        assert_eq!(
            seq_after_fail.committed_tokens(),
            &[10, 20, 30, 40, 50],
            "original seq NGram history must stay unmutated"
        );

        // 2b. Retry exact same 3-chunk input on `seq_after_fail` without refusal,
        //     with a consistent outer duration (`outer_wall_ms >= 15.0 > 12.0` sum
        //     of chunk phases) and verifying relocated KV sentinel bytes on BOTH ranks!
        let mut ctx_retry = ChunkCtx {
            mesh_state: &mut mesh_state,
            devices: [&dev0, &dev1],
            fail_on_chunk: None,
            chunks_seen: 0,
        };
        let outer_start = Instant::now()
            .checked_sub(std::time::Duration::from_millis(15))
            .unwrap_or_else(Instant::now);
        let (retried_seq, retried_out) = match run_transactional_chunks(
            &mut ctx_retry,
            outer_start,
            seq_after_fail,
            &step_tokens,
            Some(&step_coords),
            2,
            true,
            |ctx, forked| relocate_mesh_blocked_tails(ctx.mesh_state, &ctx.devices, forked),
            exec_chunk,
        ) {
            Ok(v) => v,
            Err((_, e)) => panic!("retry after rollback must succeed: {e}"),
        };
        assert_eq!(retried_seq.request_id(), orig_caller_id);
        // Verify relocated KV rows 0..5 on BOTH ranks preserved the exact sentinel bytes!
        {
            mesh_state.provision(&retried_seq.demands(1), 0).unwrap();
            let probe = match mesh_state.prepare_advance(retried_seq, 1) {
                Ok(a) => a,
                Err((_, e)) => panic!("probe advance failed: {e}"),
            };
            for (r_idx, expected) in sentinel_rows.iter().enumerate() {
                let b = probe.bindings(r_idx);
                let plane = &b.history[0].buffer;
                let (vis_start, vis_len) = probe
                    .rank(r_idx)
                    .unwrap()
                    .visible_ranges(magnitude_state::HistoryDomainId(0), 0)[0];
                assert!(vis_len >= init_tokens.len());
                let readback = plane
                    .physical_slab_slice(vis_start as u64, (vis_start + init_tokens.len()) as u64)
                    .unwrap()
                    .read_to_host()
                    .unwrap();
                assert_eq!(
                    &readback, expected,
                    "rank {r_idx} relocated KV tail sentinel bytes did not match"
                );
            }
            let retried_seq_back = mesh_state.abort(probe);

            // 2c. Run uninterrupted reference on `ref_seq`.
            let mut ctx_ref = ChunkCtx {
                mesh_state: &mut mesh_state,
                devices: [&dev0, &dev1],
                fail_on_chunk: None,
                chunks_seen: 0,
            };
            let (ref_final_seq, ref_out) = match run_transactional_chunks(
                &mut ctx_ref,
                outer_start,
                ref_seq,
                &step_tokens,
                Some(&step_coords),
                2,
                true,
                |ctx, forked| relocate_mesh_blocked_tails(ctx.mesh_state, &ctx.devices, forked),
                exec_chunk,
            ) {
                Ok(v) => v,
                Err((_, e)) => panic!("uninterrupted reference run must succeed: {e}"),
            };

            // Verify exact parity between retried run and uninterrupted run.
            assert_eq!(retried_seq_back.position(), 11);
            assert_eq!(retried_seq_back.position(), ref_final_seq.position());
            assert_eq!(
                retried_seq_back.committed_tokens(),
                &[10, 20, 30, 40, 50, 101, 102, 103, 104, 105, 106]
            );
            assert_eq!(
                retried_seq_back.committed_tokens(),
                ref_final_seq.committed_tokens()
            );
            assert_eq!(retried_out.argmax_token, 1106);
            assert_eq!(retried_out.argmax_token, ref_out.argmax_token);
            assert_eq!(retried_out.full_logits, ref_out.full_logits);

            // 3. Verify additive timing aggregation across 3 chunks without wall_ms inflation.
            let t = retried_out.timing;
            assert!((t.host_enqueue_ms - 4.5).abs() < 1e-9);
            assert!((t.host_upload_ms - 0.75).abs() < 1e-9);
            assert!((t.host_queue_ms - 2.25).abs() < 1e-9);
            assert!((t.host_submit_ms - 1.5).abs() < 1e-9);
            assert!((t.device_drain_ms - 6.0).abs() < 1e-9);
            assert!((t.first_launch_to_last_done_ms - 7.5).abs() < 1e-9);
            assert!((t.readout_ms - 1.5).abs() < 1e-9);
            assert!(t.wall_ms >= 15.0, "wall_ms must preserve measured outer duration");
            assert!(t.other_host_ms >= 3.0 - 1e-6);
            assert!(
                ((t.host_enqueue_ms + t.device_drain_ms + t.readout_ms + t.other_host_ms)
                    - t.wall_ms)
                    .abs()
                    < 1e-9,
                "4-row timing invariant violated: {t:?}"
            );
            retried_seq_back.close();
            ref_final_seq.close();
        }
    }

    #[test]
    fn finalize_with_wall_ms_preserves_outer_wall_when_phase_sum_exceeds_outer() {
        let mut agg = MeshStepTiming::default();
        agg.accumulate_chunk(MeshStepTiming {
            host_enqueue_ms: 4.0,
            host_upload_ms: 1.0,
            host_queue_ms: 1.5,
            host_submit_ms: 1.5,
            device_drain_ms: 6.0,
            first_launch_to_last_done_ms: 7.0,
            readout_ms: 2.0,
            other_host_ms: 0.5,
            wall_ms: 12.5,
        });
        // Phase sum (4 + 6 + 2 = 12.0 ms) exceeds outer_wall_ms (9.5 ms):
        // finalize_with_wall_ms must preserve outer_wall_ms without max() inflation.
        let fin = agg.finalize_with_wall_ms(9.5);
        assert!((fin.wall_ms - 9.5).abs() < 1e-9);
        assert!((fin.other_host_ms - 0.0).abs() < 1e-9);
    }
}
