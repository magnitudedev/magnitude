//! Live execution of `ResidualForm::BlockAttention` (Inkling 2) decoders inside
//! `PreparedTargetGraphs` / `BoundTargetGraphs` / `NativeTargetProgram`.
//!
//! All residual sources (`blocks`, `partial`, `prelude`, `bank`) stay in F32
//! to prevent correlated rounding error accumulation across looped core passes.
//! Supports resident weights (BF16/F16/Q8/NVFP4 with `weight_scale`/`weight_bound`/
//! `expert_scale`) and `ExpertBank` (both whole-home and streamed with Lane B's
//! decoupled `physical_stack` vs `visit_layer`).

use crate::native::{AttestedFeedForward, AttestedTarget, RangedKernels};
pub(super) use crate::native::{ProjectRowsKey, ProjectSegmentsKey};
#[cfg(test)]
use crate::operators;
use crate::operators::{
    block_attn_res::BlockAttnResPlan,
    routed::{
        GeneralRoutedShape,
        fused_graph::decodes,
        graph::{
            GeneralRoutedGraphEntries, GeneralRoutedOptions, RoutedSum, RoutedTarget,
            general_pass, general_routed,
            split as general_split,
        },
        split::{PassPorts, RunStage, SplitBuild, SplitPorts, split as split_shape},
        streamed::{
            BankGraph, BankGraphEntries, LayerBank, StepInputs, UnifiedDecodePorts, scratch_fill,
        },
    },
};
use crate::programs::graph::{
    GraphError,
    draft::GraphDraft,
    facts::{Numbers, constant},
};
use crate::programs::native_constants::{ConstantTensors, GraphConstant};
use crate::{ModelLoadPlan, ResidentTarget, ResidentWeight};
#[cfg(test)]
use magnitude_family_contracts::ExitNorm;
use magnitude_family_contracts::{
    AttentionSinks, BlockAttentionStream, CrossPassInput, Decoder, EntryNorm, InputNorm, Operator,
    SublayerIndex, TapPoint, WeightKind, WeightRole, WeightScope,
};
use magnitude_kernels::{
    attention_rel_bias, block_attn_res_mix, block_attn_res_mix_norm, causal_short_conv,
    embedding_rows, feature_copy, head_l2_clip, inkling_head_prep, message_gate_mix,
    message_gate_mix_norm, post_norm_residual, project_rows, project_segments,
    readout_features_rows, rel_bias_project, rms_concat, rms_concat_project, stream_join,
    tap_rows, vision_norm,
};
#[cfg(test)]
use seismic::NativeGraphFamilySlot;
use seismic::{
    Argument, BoundNativeGraphPlan, Charges, Device, Dim, Element, NativeGraphPlan, NativeKernel,
    NativePort, NativeSpecialization, NativeTimelinePort, Tensor,
};
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

/// Bound weight tensor with optional NVFP4 second-level scale and packing bound.
#[derive(Clone)]
pub(crate) struct BoundWeight {
    pub tensor: Tensor,
    pub scale: Option<Tensor>,
    pub bound: Option<Tensor>,
}

impl std::ops::Deref for BoundWeight {
    type Target = Tensor;
    fn deref(&self) -> &Tensor {
        &self.tensor
    }
}

impl BoundWeight {
    #[cfg(test)]
    fn plain(tensor: Tensor) -> Self {
        Self {
            tensor,
            scale: None,
            bound: None,
        }
    }

    pub(crate) fn from_resident(w: &ResidentWeight) -> Self {
        Self {
            tensor: w.tensor().clone(),
            scale: w.scale().cloned(),
            bound: w.bound().cloned(),
        }
    }

    pub(crate) fn element(&self) -> Element {
        self.tensor.element()
    }

    pub(crate) fn scale_extent(&self) -> u64 {
        self.scale.as_ref().map_or(0, |t| t.extents()[0])
    }

    pub(crate) fn bound_extent(&self) -> u64 {
        self.bound.as_ref().map_or(0, |t| t.extents()[0])
    }
}

/// Per-layer persistent KV history and causal short-conv state arenas.
#[derive(Clone)]
pub(crate) struct BlockAttnResLayerState {
    pub history_key: Tensor,
    pub history_value: Tensor,
    pub key_conv_window: Option<Tensor>,
    pub value_conv_window: Option<Tensor>,
    pub attn_post_conv_window: Option<Tensor>,
    pub ffn_post_conv_window: Option<Tensor>,
    pub slab_rows: u32,
    pub slab_banks: u32,
}

/// A single sealed streamed-routed graph stage (decode, grouped front/pass/back,
/// or scratch fill) built via `operators::routed` so `BlockAttnRes` shares the
/// exact streaming/landing protocol with `NativeTargetGraph`.
#[derive(Clone)]
pub(super) struct PreparedStreamedStage {
    pub(super) plan: NativeGraphPlan,
    pub(super) residual: Option<NativePort>,
    pub(super) output: Option<NativePort>,
    pub(super) weights: Vec<(super::WeightPort, NativePort)>,
    pub(super) banks: Vec<(super::BankPort, NativePort)>,
    pub(super) parks: Vec<(
        super::GraphTimeline,
        NativeTimelinePort<seismic::timeline::Parks>,
    )>,
    pub(super) constants: Vec<GraphConstant>,
    pub(super) step_inputs: Option<StepInputs>,
    pub(super) split: Option<SplitPorts>,
    pub(super) pass_ports: Option<PassPorts>,
    pub(super) unified_decode: Option<UnifiedDecodePorts>,
}

/// Prepared `operators::routed` FFN graphs for one `BlockAttnRes` block
/// (either streamed `ExpertBank`, whole-bank `Home`, or resident `Held`).
#[derive(Clone)]
pub(super) struct PreparedStreamedRoutedBlock {
    pub(super) decode: BTreeMap<u64, PreparedStreamedStage>,
    pub(super) resident: BTreeMap<u64, PreparedStreamedStage>,
    pub(super) grouped: BTreeMap<
        u64,
        (
            PreparedStreamedStage,
            PreparedStreamedStage,
            PreparedStreamedStage,
        ),
    >,
    pub(super) fill: Option<PreparedStreamedStage>,
}

/// Statically bound `operators::routed` FFN plans for one `BlockAttnRes` block.
pub(super) struct BoundStreamedRoutedBlock {
    pub(super) decode: BTreeMap<u64, BoundNativeGraphPlan>,
    pub(super) resident: BTreeMap<u64, BoundNativeGraphPlan>,
    pub(super) grouped: BTreeMap<
        u64,
        (
            BoundNativeGraphPlan,
            BoundNativeGraphPlan,
            BoundNativeGraphPlan,
        ),
    >,
    pub(super) fill: Option<BoundNativeGraphPlan>,
}

/// Active `ExpertBank` step context for one `BlockAttnRes` launch.
pub(crate) struct BlockAttnResBankRun<'a> {
    pub bank: &'a Arc<crate::experts::ExpertBank>,
    pub sequence: u64,
    pub front: u32,
    pub place: usize,
    pub group_reads: Option<usize>,
    pub guesses: Option<&'a Tensor>,
    pub host_guesses: &'a [[i32; 2]],
    pub serving: &'a crate::experts::ChainServing,
}

impl BlockAttnResBankRun<'_> {
    /// Whether block `index`'s streamed layer runs its fused `Home` resident
    /// graph in this chain, matching [`super::bound::BankRun::block_decode_resident`].
    pub(crate) fn block_decode_resident(&self, index: usize) -> bool {
        let Some(layer) = self.bank.plan().block_layer(index) else {
            return false;
        };
        self.serving.decode_resident(layer, self.bank.plan().sets_step(layer))
    }

    /// Whether block `index`'s streamed layer is whole (`POLICY_WHOLE == 1`)
    /// in this chain, so a grouped prompt skips `routed_scratch_request`,
    /// `FlushFront`, `Fill`, and `DmaPass` on it, matching
    /// [`super::bound::BankRun::block_whole`].
    pub(crate) fn block_whole(&self, index: usize) -> bool {
        let Some(layer) = self.bank.plan().block_layer(index) else {
            return false;
        };
        self.serving.layer_whole(layer)
    }
}

/// Prepared kernels for live execution of a `ResidualForm::BlockAttention`
/// decoder on any Seismic device (Metal, CUDA, Vulkan, CPU).
#[derive(Clone)]
pub(crate) struct PreparedBlockAttnRes {
    pub(super) hidden: u64,
    pub(super) activation: Element,
    pub(super) fuse_controller_gates: bool,
    pub(super) prefill_submission: crate::programs::graph::PrefillSubmission,
    pub(super) limits: crate::ResourceLimits,
    pub(crate) plan: BlockAttnResPlan,
    pub(super) schedule: super::block_attn_res_graph::BarSchedule,
    pub(crate) tap_points: Vec<TapPoint>,
    pub(super) mix: NativeKernel<block_attn_res_mix::Entry>,
    pub(super) mix_norm: NativeKernel<block_attn_res_mix_norm::Entry>,
    pub(super) mix_norm_elem: Element,
    pub(super) rms_concat: NativeKernel<rms_concat::Entry>,
    pub(super) rms_concat_project: Option<NativeKernel<rms_concat_project::Entry>>,
    pub(super) message_gate_mix: HashMap<Element, NativeKernel<message_gate_mix::Entry>>,
    pub(super) message_gate_mix_norm:
        HashMap<(Element, Element), NativeKernel<message_gate_mix_norm::Entry>>,
    pub(super) conv_aa: NativeKernel<causal_short_conv::Entry>,
    pub(super) conv_af: NativeKernel<causal_short_conv::Entry>,
    pub(super) conv_ff: NativeKernel<causal_short_conv::Entry>,
    pub(super) head_l2_clip: NativeKernel<head_l2_clip::Entry>,
    pub(super) inkling_head_prep: NativeKernel<inkling_head_prep::Entry>,
    pub(super) attention_rel_bias: NativeKernel<attention_rel_bias::Entry>,
    pub(super) stream_join: NativeKernel<stream_join::Entry>,
    pub(super) entry_norm: Option<NativeKernel<post_norm_residual::Entry>>,
    pub(super) out_norm: NativeKernel<post_norm_residual::Entry>,
    pub(super) embedding: NativeKernel<embedding_rows::Entry>,
    pub(super) norm_rows: NativeKernel<readout_features_rows::Entry>,
    pub(super) f32_copy: NativeKernel<feature_copy::Entry>,
    pub(super) tap_rows: HashMap<Element, NativeKernel<tap_rows::Entry>>,
    pub(super) rel_bias_projects: HashMap<(Element, Element), NativeKernel<rel_bias_project::Entry>>,
    pub(super) v_norms: HashMap<(u64, u64), NativeKernel<vision_norm::Entry>>,
    /// Tuned ranged `project_rows` kernels keyed by `(A, W, Y, G, K, N, WS, WB)`.
    pub(super) projects: HashMap<ProjectRowsKey, RangedKernels<project_rows::Entry>>,
    /// Tuned ranged segmented projections (`gain + forget`, `Q + G + R`, `K + V`).
    pub(super) project_segments:
        HashMap<ProjectSegmentsKey, RangedKernels<project_segments::Entry>>,
    /// Sealed streamed-`ExpertBank` routed FFN graphs, keyed by target block index.
    pub(super) streamed_routed: BTreeMap<usize, PreparedStreamedRoutedBlock>,
    /// Unique `(SplitLayer, SplitForm)` pairs across banked routed blocks, used
    /// by `PreparedTargetGraphs::group_bytes` to reserve prefill crossing and
    /// merged buffer headroom on elastic bank admission.
    pub(super) split_shapes: HashMap<
        crate::operators::routed::split::SplitLayer<u64>,
        crate::operators::routed::split::SplitForm,
    >,
    /// Deduplicated static fused-weight specifications eagerly materialized at
    /// `BoundBlockAttnRes::bind` and budgeted in `binding_constant_allocations`.
    pub(super) fused_weight_specs: Vec<super::block_attn_res_graph::BarFusedWeightSpec>,
    /// Exact pre-allocated shared `workspace_arena` size (bytes) computed by
    /// `bar_workspace_arena_bytes` at `limits.max_launch_rows`.
    pub(super) workspace_arena_bytes: u64,
}

/// Weight-bound `ResidualForm::BlockAttention` executor owned by `BoundTargetGraphs`.
pub(crate) struct BoundBlockAttnRes {
    pub(crate) prepared: Arc<PreparedBlockAttnRes>,
    pub(crate) weights: HashMap<WeightRole, BoundWeight>,
    pub(super) streamed_routed: BTreeMap<usize, BoundStreamedRoutedBlock>,
    _streamed_constants: Vec<Tensor>,
    pub(super) prefill_rows: u64,
    pub(super) prefill_bufs: Vec<super::block_attn_res_graph::BarStepBuffers>,
    /// Pre-allocated 1-place floor streamed grouped-prefill buffers at
    /// `prefill_rows` (committed in `CommittedKind::Arena` so single-place
    /// prefill never lazily OOMs against elastic expert-bank growth).
    pub(super) prefill_floor_grouped: HashMap<
        crate::operators::routed::split::SplitLayer<u64>,
        super::block_attn_res_graph::GroupedStepBuf,
    >,
    pub(super) prefill_floor_merged: HashMap<
        crate::operators::routed::split::SplitLayer<u64>,
        super::block_attn_res_graph::GroupedMergedBuf,
    >,
    /// Single pre-allocated workspace arena shared by every prefill, tail, and
    /// decode `BoundBarFamily` slot via `NativeGraphFamily::new_slot_in` so
    /// `queue_sealed_chain` never lazily allocates device workspaces at
    /// request time.
    pub(super) workspace_arena: seismic::NativeExecutionArena,
    /// Pre-allocated decode row capacity (`prefill_rows.min(VERIFY_ROWS)`) and
    /// 2 reusable decode `BarStepBuffers` shared via zero-copy prefix views
    /// across all decode widths and KV generations.
    pub(super) decode_rows: u64,
    pub(super) decode_bufs: Vec<super::block_attn_res_graph::BarStepBuffers>,
    /// Unique eagerly materialized fused static weight tensors (visited once
    /// each by `constant_tensors()` to match `binding_constant_bytes()`).
    pub(super) fused_proj_tensors: Vec<Tensor>,
    /// Elastic `places - 1` streamed grouped-prefill `Crossing` + `Merged`
    /// buffers at `prefill_rows`, allocated in `hold_group` against the
    /// `GroupClass` `Charges` and released in `take_group`.
    pub(super) prefill_group_split: std::sync::Mutex<
        Option<Arc<super::block_attn_res_graph::BarGroupSplitBuffers>>,
    >,
    pub(super) families: std::sync::Mutex<super::block_attn_res_graph::BarFamilyCache>,
    pub(super) fused_proj_cache: std::sync::Mutex<
        HashMap<Vec<super::block_attn_res_graph::FusedWeightKey>, Tensor>,
    >,
    pub(super) empty_tensor_cache: std::sync::Mutex<HashMap<(Element, Vec<u64>), Tensor>>,
    pub(crate) charges: Charges,
}

/// Per-step inputs for `BoundBlockAttnRes::step_hidden`.
#[cfg(test)]
pub(crate) struct BlockAttnResStepInput<'a> {
    pub tokens: &'a [i32],
    /// Position coordinate for each token (`[M, 4] i32`, col 0 = position).
    pub coordinates: &'a [i32],
    /// Optional `(start_row, end_row, features_f32)` media overlays that bypass
    /// `EntryNorm::Rms { text_only: true }`.
    pub media_overlays: &'a [(usize, usize, &'a [f32])],
    /// Visible history ranges `[M, R, 2]` per layer (in `0..T`).
    pub visible_per_layer: &'a [Vec<i32>],
    /// Number of visible spans `R` per row.
    pub spans: u64,
    /// Fresh ranges `[M, 2]` (same for every layer).
    pub fresh: &'a [i32],
    /// Destination KV slots `[M]` per layer (`-1` to skip append).
    pub destinations: &'a [i32],
    /// Recurrent slot controls for `causal_short_conv`.
    pub conv_segments: &'a [i32],
    pub conv_stop: &'a [i32],
    pub conv_prev_bank: &'a [i32],
    pub conv_prev_tape: &'a [i32],
    pub conv_next_bank: &'a [i32],
    /// Optional DSpark target tap points to capture (`state.partial`).
    pub tap_points: &'a [TapPoint],
    /// Active streamed `ExpertBank` step context (when non-whole streamed).
    pub bank_run: Option<BlockAttnResBankRun<'a>>,
}

/// Output of `BoundBlockAttnRes::step_hidden`.
#[cfg(test)]
pub(crate) struct BlockAttnResStepOutput {
    /// Final F32 `[M, hidden]` hidden state after `ExitNorm::BlockAttention`,
    /// ready for `BoundTargetReadoutGraphs`.
    pub exit_hidden: Tensor,
    /// Captured F32 `[M, hidden]` residuals (`state.partial`) in `tap_points` order.
    pub taps: Vec<Tensor>,
}

/// Shared 1-node `NativeGraphFamily` builder for `BlockAttnRes` target and
/// RNN DSpark draft programs so they satisfy `NativeGraphFamily`'s non-empty
/// family invariant without sealing per-block graphs.
pub(crate) fn minimal_stream_join_family(
    device: &Device,
    hidden: u64,
) -> Result<seismic::NativeGraphFamily, String> {
    let join = prepare_kernel(
        device,
        stream_join::native_entry(),
        &[("H", hidden), ("SN", 1), ("IN", 0)],
    )?;
    let mut graph = device.native_graph();
    let dims = [("M", 1u64), ("H", hidden), ("SN", 1u64), ("IN", 0u64)];
    let residual = graph
        .input_for(&join, "residual", &dims)
        .map_err(|e| e.to_string())?;
    let y = graph
        .input_for(&join, "y", &dims)
        .map_err(|e| e.to_string())?;
    let inject = graph
        .input_for(&join, "inject", &dims)
        .map_err(|e| e.to_string())?;
    let _ = graph
        .enqueue::<stream_join::Entry>(
            &join,
            stream_join::WorkflowArgs {
                residual: residual.tensor().into(),
                y: y.tensor().into(),
                inject: inject.tensor().into(),
            },
        )
        .map_err(|e| e.to_string())?;
    let plan = graph.seal().map_err(|e| e.to_string())?;
    seismic::NativeGraphFamily::with_launches(
        std::slice::from_ref(&plan),
        &[vec![plan.clone()]],
        1,
        &[],
    )
    .map_err(|e| e.to_string())
}

pub(crate) fn prepare_kernel<E: seismic::Entry>(
    device: &Device,
    entry: seismic::BoundEntry<E>,
    statics: &[(&str, u64)],
) -> Result<NativeKernel<E>, String> {
    let implementation = entry
        .offered(device)
        .map_err(|e| format!("offered {}: {e}", E::NAME))?
        .ok_or_else(|| format!("no implementation for {} on device", E::NAME))?;
    let mut spec = NativeSpecialization::new();
    for name in &implementation.statics {
        let value = statics
            .iter()
            .find(|(candidate, _)| *candidate == name.as_str())
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("prepare {}: missing required static `{name}`", E::NAME))?;
        spec = spec.with_static(name.clone(), value);
    }
    let full_spec = implementation
        .default_specialization(&spec)
        .map_err(|e| format!("default_specialization {}: {e}", E::NAME))?;
    entry
        .prepare(device, &full_spec)
        .map_err(|error| format!("prepare {}: {error}", E::NAME))
}

#[cfg(test)]
fn f32_tensor(charges: &Charges, shape: &[u64], values: &[f32]) -> Result<Tensor, String> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Tensor::from_host(charges, Element::f32(), shape, &bytes).map_err(|e| e.to_string())
}

#[cfg(test)]
fn i32_tensor(charges: &Charges, shape: &[u64], values: &[i32]) -> Result<Tensor, String> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    Tensor::from_host(charges, Element::i32(), shape, &bytes).map_err(|e| e.to_string())
}

#[cfg(test)]
fn read_f32(tensor: &Tensor) -> Result<Vec<f32>, String> {
    let bytes = tensor.read_to_host().map_err(|e| e.to_string())?;
    if tensor.element() == Element::f32() {
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    } else if tensor.element() == Element::bf16() {
        Ok(bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect())
    } else if tensor.element() == Element::f16() {
        Ok(bytes
            .chunks_exact(2)
            .map(|b| seismic::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect())
    } else {
        Err(format!("unsupported element {:?} in read_f32", tensor.element()))
    }
}

/// Weight metadata used at preparation time (either from `ModelLoadPlan` or
/// directly from uploaded test tensors).
#[derive(Clone, Copy)]
struct WeightMeta {
    element: Element,
    n: u64,
    k: u64,
    scale_extent: u64,
    bound_extent: u64,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_non_streamed_routed_block(
    device: &Device,
    load: &ModelLoadPlan,
    limits: crate::ResourceLimits,
    ffn_scope: WeightScope,
    hidden: u64,
    ffn_eps: f32,
    is_whole: bool,
    shape: &GeneralRoutedShape,
    input_basis: Option<magnitude_family_contracts::RoutedInputBasis>,
    gr_entries: GeneralRoutedGraphEntries<'_, seismic::NativeGraph>,
    row_classes: &[u64],
) -> Result<PreparedStreamedRoutedBlock, GraphError> {
    let (topology, numbers) = {
        let bank: LayerBank<'_, '_, seismic::NativeGraph> =
            if is_whole { LayerBank::Home } else { LayerBank::Held };
        let (top, nums) = general_split(load, ffn_scope, shape, input_basis, None, &bank)?;
        (Numbers::map(top, &mut Argument::from), constant(nums))
    };
    let mut decode_map = BTreeMap::new();
    for &m in row_classes {
        let rows_dim = Dim::from(m);
        let mut graph = device.native_graph();
        let residual = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
        let out_port = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
        let mut weights = Vec::new();
        let mut constants = Vec::new();
        let bank: LayerBank<'_, '_, seismic::NativeGraph> =
            if is_whole { LayerBank::Home } else { LayerBank::Held };
        let (output, step_inputs) = general_routed(
            &mut graph,
            gr_entries,
            bank,
            &topology,
            &numbers,
            load,
            ffn_scope,
            &mut weights,
            &mut constants,
            Some(residual.tensor()),
            RoutedTarget::Full(RoutedSum::Branch),
            &rows_dim,
            Argument::from(ffn_eps),
            GeneralRoutedOptions::default(),
        )?;
        // Non-streamed (`Home`/`Held`) routed layers never call `graph.share`
        // on `output`, so `graph.store` writes directly into `out_port` with
        // zero copy launches.
        graph
            .store(&output, &out_port)
            .map_err(|e| GraphError::from(e.to_string()))?;
        let plan = crate::programs::graph::seal_plan_with_mode(
            graph,
            load.target_prefill_submission(m, limits),
        )
        .map_err(|e| GraphError::from(e.to_string()))?;
        decode_map.insert(
            m,
            PreparedStreamedStage {
                plan,
                residual: Some(residual),
                output: Some(out_port),
                weights,
                banks: Vec::new(),
                parks: Vec::new(),
                constants,
                step_inputs,
                split: None,
                pass_ports: None,
                unified_decode: None,
            },
        );
    }
    Ok(PreparedStreamedRoutedBlock {
        decode: decode_map,
        resident: BTreeMap::new(),
        grouped: BTreeMap::new(),
        fill: None,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_streamed_fill_stage(
    device: &Device,
    load: &ModelLoadPlan,
    ffn_scope: WeightScope,
    bank_entries: BankGraphEntries<'_, seismic::NativeGraph>,
    bank_form: &crate::operators::routed::streamed::BankForm,
    bank_numbers: Option<&crate::operators::routed::streamed::BankNumbers>,
) -> Result<PreparedStreamedStage, GraphError> {
    let mut graph = device.native_graph();
    let mut weights = Vec::new();
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut constants = Vec::new();
    let bank = LayerBank::Streamed(BankGraph {
        entries: bank_entries,
        ports: &mut banks,
        parks: &mut parks,
        unified: None,
    });
    let _ = scratch_fill(
        &mut graph,
        bank,
        bank_form,
        bank_numbers,
        load,
        ffn_scope,
        &mut weights,
        &mut constants,
    )?;
    let plan = graph.seal().map_err(|e| GraphError::from(e.to_string()))?;
    Ok(PreparedStreamedStage {
        plan,
        residual: None,
        output: None,
        weights,
        banks,
        parks,
        constants,
        step_inputs: None,
        split: None,
        pass_ports: None,
        unified_decode: None,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_streamed_decode_stage<'a>(
    device: &Device,
    load: &ModelLoadPlan,
    ffn_scope: WeightScope,
    m: u64,
    hidden: u64,
    ffn_eps: f32,
    gr_entries: GeneralRoutedGraphEntries<'a, seismic::NativeGraph>,
    bank_entries: BankGraphEntries<'a, seismic::NativeGraph>,
    topology: &crate::operators::routed::graph::GeneralRoutedTopology,
    numbers: &crate::operators::routed::graph::GeneralRoutedLayer,
    f32_copy: &NativeKernel<magnitude_kernels::feature_copy::Entry>,
) -> Result<PreparedStreamedStage, GraphError> {
    let rows_dim = Dim::from(m);
    let mut graph = device.native_graph();
    let residual = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
    let mut out_port = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
    let mut weights = Vec::new();
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut constants = Vec::new();
    let mut unified_decode = None;
    let use_unified = decodes(m)
        && load
            .expert_bank()
            .is_some_and(|b| b.decode_dma(device.backend()));
    let bank = LayerBank::Streamed(BankGraph {
        entries: bank_entries,
        ports: &mut banks,
        parks: &mut parks,
        unified: use_unified.then_some(&mut unified_decode),
    });
    let (output, step_inputs) = general_routed(
        &mut graph,
        gr_entries,
        bank,
        topology,
        numbers,
        load,
        ffn_scope,
        &mut weights,
        &mut constants,
        Some(residual.tensor()),
        RoutedTarget::Full(RoutedSum::Branch),
        &rows_dim,
        Argument::from(ffn_eps),
        GeneralRoutedOptions::default(),
    )?;
    // Streamed routed decode calls `graph.share(&summed, &resident)` on
    // `output`, so `graph.store(&output, &out_port)` cannot alias it directly;
    // keep `feature_copy` to copy into `out_port`.
    graph
        .enqueue(
            f32_copy,
            magnitude_kernels::feature_copy::WorkflowArgs {
                input: (&output).into(),
                out: out_port.tensor_mut().into(),
            },
        )
        .map_err(|e| GraphError::from(e.to_string()))?;
    if let Some(unified) = &mut unified_decode {
        unified.completed_gen = Some(graph.timeline(seismic::timeline::Signal));
    }
    let plan = graph.seal().map_err(|e| GraphError::from(e.to_string()))?;
    Ok(PreparedStreamedStage {
        plan,
        residual: Some(residual),
        output: Some(out_port),
        weights,
        banks,
        parks,
        constants,
        step_inputs,
        split: None,
        pass_ports: None,
        unified_decode,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_streamed_grouped_front_stage<'a>(
    device: &Device,
    load: &ModelLoadPlan,
    ffn_scope: WeightScope,
    m: u64,
    hidden: u64,
    ffn_eps: f32,
    submission: crate::programs::graph::SubmissionMode,
    split_form: &crate::operators::routed::split::SplitForm,
    split_layer_dim: &crate::operators::routed::split::SplitLayer<Dim>,
    gr_entries: GeneralRoutedGraphEntries<'a, seismic::NativeGraph>,
    bank_entries: BankGraphEntries<'a, seismic::NativeGraph>,
    topology: &crate::operators::routed::graph::GeneralRoutedTopology,
    numbers: &crate::operators::routed::graph::GeneralRoutedLayer,
) -> Result<PreparedStreamedStage, GraphError> {
    let rows_dim = Dim::from(m);
    let mut graph = device.native_graph();
    let residual = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
    let mut split_build = SplitPorts::of(
        &mut graph,
        RunStage::Front,
        Some((split_form, split_layer_dim)),
        &rows_dim,
        &rows_dim,
    )?
    .ok_or("expected Front SplitBuild")?;
    let mut weights = Vec::new();
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut constants = Vec::new();
    let bank = LayerBank::Streamed(BankGraph {
        entries: bank_entries,
        ports: &mut banks,
        parks: &mut parks,
        unified: None,
    });
    let (_, step_inputs) = general_routed(
        &mut graph,
        gr_entries,
        bank,
        topology,
        numbers,
        load,
        ffn_scope,
        &mut weights,
        &mut constants,
        Some(residual.tensor()),
        RoutedTarget::Full(RoutedSum::Branch),
        &rows_dim,
        Argument::from(ffn_eps),
        GeneralRoutedOptions {
            split: Some(split_build.split()),
            ..Default::default()
        },
    )?;
    let plan = crate::programs::graph::seal_plan_with_mode(graph, submission)
        .map_err(|e| GraphError::from(e.to_string()))?;
    Ok(PreparedStreamedStage {
        plan,
        residual: Some(residual),
        output: None,
        weights,
        banks,
        parks,
        constants,
        step_inputs,
        split: Some(split_build.into_ports()),
        pass_ports: None,
        unified_decode: None,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_streamed_grouped_pass_stage<'a>(
    device: &Device,
    load: &ModelLoadPlan,
    ffn_scope: WeightScope,
    m: u64,
    submission: crate::programs::graph::SubmissionMode,
    split_form: &crate::operators::routed::split::SplitForm,
    split_layer_dim: &crate::operators::routed::split::SplitLayer<Dim>,
    gr_entries: GeneralRoutedGraphEntries<'a, seismic::NativeGraph>,
    bank_entries: BankGraphEntries<'a, seismic::NativeGraph>,
    topology: &crate::operators::routed::graph::GeneralRoutedTopology,
    numbers: &crate::operators::routed::graph::GeneralRoutedLayer,
) -> Result<PreparedStreamedStage, GraphError> {
    let rows_dim = Dim::from(m);
    let mut graph = device.native_graph();
    let (mut pass_ports, blocks_dim) = PassPorts::of(
        &mut graph,
        split_form,
        split_layer_dim,
        &rows_dim,
        &rows_dim,
    )?;
    let mut weights = Vec::new();
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut constants = Vec::new();
    let bank = LayerBank::Streamed(BankGraph {
        entries: bank_entries,
        ports: &mut banks,
        parks: &mut parks,
        unified: None,
    });
    let _ = general_pass(
        &mut graph,
        gr_entries,
        bank,
        topology,
        numbers,
        load,
        ffn_scope,
        &mut weights,
        &mut constants,
        &mut pass_ports,
        &blocks_dim,
        &rows_dim,
    )?;
    let plan = crate::programs::graph::seal_plan_with_mode(graph, submission)
        .map_err(|e| GraphError::from(e.to_string()))?;
    Ok(PreparedStreamedStage {
        plan,
        residual: None,
        output: None,
        weights,
        banks,
        parks,
        constants,
        step_inputs: None,
        split: None,
        pass_ports: Some(pass_ports),
        unified_decode: None,
    })
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn prepare_streamed_grouped_back_stage<'a>(
    device: &Device,
    load: &ModelLoadPlan,
    ffn_scope: WeightScope,
    m: u64,
    hidden: u64,
    ffn_eps: f32,
    has_shared: bool,
    submission: crate::programs::graph::SubmissionMode,
    split_form: &crate::operators::routed::split::SplitForm,
    split_layer_dim: &crate::operators::routed::split::SplitLayer<Dim>,
    gr_entries: GeneralRoutedGraphEntries<'a, seismic::NativeGraph>,
    bank_entries: BankGraphEntries<'a, seismic::NativeGraph>,
    topology: &crate::operators::routed::graph::GeneralRoutedTopology,
    numbers: &crate::operators::routed::graph::GeneralRoutedLayer,
) -> Result<PreparedStreamedStage, GraphError> {
    let rows_dim = Dim::from(m);
    let mut graph = device.native_graph();
    let residual_port = if has_shared {
        Some(GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?)
    } else {
        None
    };
    let out_port = GraphDraft::port(&mut graph, Element::f32(), &[m, hidden])?;
    let mut split_build = SplitPorts::of(
        &mut graph,
        RunStage::Combine,
        Some((split_form, split_layer_dim)),
        &rows_dim,
        &rows_dim,
    )?
    .ok_or("expected Combine SplitBuild")?;
    let residual_tensor = match &residual_port {
        Some(port) => port.tensor().clone(),
        None => match &split_build {
            SplitBuild::Back(bp, _) => bp.crossing.weights.tensor().clone(),
            _ => unreachable!(),
        },
    };
    let mut weights = Vec::new();
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut constants = Vec::new();
    let bank = LayerBank::Streamed(BankGraph {
        entries: bank_entries,
        ports: &mut banks,
        parks: &mut parks,
        unified: None,
    });
    let (output, step_inputs) = general_routed(
        &mut graph,
        gr_entries,
        bank,
        topology,
        numbers,
        load,
        ffn_scope,
        &mut weights,
        &mut constants,
        Some(&residual_tensor),
        RoutedTarget::Full(RoutedSum::Branch),
        &rows_dim,
        Argument::from(ffn_eps),
        GeneralRoutedOptions {
            split: Some(split_build.split()),
            ..Default::default()
        },
    )?;
    GraphDraft::store(&mut graph, &output, &out_port)?;
    let plan = crate::programs::graph::seal_plan_with_mode(graph, submission)
        .map_err(|e| GraphError::from(e.to_string()))?;
    Ok(PreparedStreamedStage {
        plan,
        residual: residual_port,
        output: Some(out_port),
        weights,
        banks,
        parks,
        constants,
        step_inputs,
        split: Some(split_build.into_ports()),
        pass_ports: None,
        unified_decode: None,
    })
}

fn prepare_streamed_routed_blocks(
    device: &Device,
    load: &ModelLoadPlan,
    limits: crate::ResourceLimits,
    decoder: &Decoder,
    handles: &AttestedTarget,
    row_classes: &[u64],
) -> Result<BTreeMap<usize, PreparedStreamedRoutedBlock>, GraphError> {
    let bank_plan = load.expert_bank();
    let hidden = decoder.hidden;
    let f32_copy = prepare_kernel(
        device,
        magnitude_kernels::feature_copy::native_entry_with(
            magnitude_kernels::feature_copy::Elements { A: Element::f32() },
        ),
        &[],
    )
    .map_err(GraphError::from)?;
    let mut blocks = BTreeMap::new();
    for (b_idx, block) in decoder.blocks.iter().enumerate() {
        let Some(ffn_sub) = block.sublayers.get(1) else {
            continue;
        };
        let Operator::RoutedFfn(routed) = &ffn_sub.op else {
            continue;
        };
        let ffn_scope = WeightScope::TargetSublayer(SublayerIndex {
            block: b_idx as u32,
            sublayer: 1,
        });
        let has_bank = bank_plan.is_some_and(|b| b.layer(ffn_scope).is_some());
        let has_homes = bank_plan.is_some_and(|b| b.may_hold_homes() && b.layer(ffn_scope).is_some());
        let gr_kernels = match handles
            .blocks
            .get(b_idx)
            .and_then(|b| b.feed_forward.as_ref())
        {
            Some(AttestedFeedForward::GeneralRouted(k)) => k,
            _ => {
                return Err(format!(
                    "missing GeneralRoutedKernels for routed block {b_idx}"
                )
                .into());
            }
        };
        let ffn_eps = match &ffn_sub.input {
            InputNorm::BlockAttention(ba) => ba.norm.epsilon() as f32,
            InputNorm::Rms(r) => r.epsilon as f32,
            InputNorm::RmsUnweighted(r) => r.epsilon as f32,
            InputNorm::HyperConnectionMix(_) | InputNorm::None => 1e-6,
        };
        let shape = GeneralRoutedShape::of(hidden, routed)
            .map_err(|e| GraphError::from(e.to_string()))?;
        let gr_entries = GeneralRoutedGraphEntries::from(gr_kernels);

        if !has_bank {
            // Resident (`Held`) routed FFN with no expert bank.
            let built = prepare_non_streamed_routed_block(
                device,
                load,
                limits,
                ffn_scope,
                hidden,
                ffn_eps,
                false,
                &shape,
                routed.input_basis,
                gr_entries,
                row_classes,
            )?;
            blocks.insert(b_idx, built);
            continue;
        }

        // Elastic expert banks can start whole (`has_homes`) and shrink below
        // `whole()` at runtime when KV cache grows. Always seal the streamed
        // graphs so runtime shrink works seamlessly, and also seal `Home`
        // fast-path graphs when the bank has home views (`has_homes`).
        let resident_map = if has_homes {
            prepare_non_streamed_routed_block(
                device,
                load,
                limits,
                ffn_scope,
                hidden,
                ffn_eps,
                true,
                &shape,
                routed.input_basis,
                gr_entries,
                row_classes,
            )?
            .decode
        } else {
            BTreeMap::new()
        };

        let bank_kernels = handles
            .blocks
            .get(b_idx)
            .and_then(|b| b.bank.as_ref())
            .ok_or_else(|| {
                GraphError::from(format!(
                    "missing ExpertBankKernels for streamed block {b_idx}"
                ))
            })?;
        let (split_form, split_layer) = split_shape(routed, decoder);
        let split_layer_dim = constant(split_layer);
        let bank_entries = BankGraphEntries::for_backend(bank_kernels, device.backend());

        // Compute topology & numbers once per block.
        let (topology, numbers) = {
            let mut dummy_ports = Vec::new();
            let mut dummy_parks = Vec::new();
            let bank = LayerBank::Streamed(BankGraph {
                entries: bank_entries,
                ports: &mut dummy_ports,
                parks: &mut dummy_parks,
                unified: None,
            });
            let (top, nums) =
                general_split(load, ffn_scope, &shape, routed.input_basis, None, &bank)?;
            (Numbers::map(top, &mut Argument::from), constant(nums))
        };

        // 1. Scratch fill graph (independent of row count).
        let fill = prepare_streamed_fill_stage(
            device,
            load,
            ffn_scope,
            bank_entries,
            &topology.bank,
            numbers.bank.as_ref(),
        )?;

        // 2. Decode (m <= VERIFY_ROWS) and Grouped (m > VERIFY_ROWS) graphs per row class.
        let mut decode_map = BTreeMap::new();
        let mut grouped_map = BTreeMap::new();
        for &m in row_classes {
            if decodes(m) {
                let stage = prepare_streamed_decode_stage(
                    device,
                    load,
                    ffn_scope,
                    m,
                    hidden,
                    ffn_eps,
                    gr_entries,
                    bank_entries,
                    &topology,
                    &numbers,
                    &f32_copy,
                )?;
                decode_map.insert(m, stage);
            } else {
                let submission = load.target_prefill_submission(m, limits);
                let front = prepare_streamed_grouped_front_stage(
                    device,
                    load,
                    ffn_scope,
                    m,
                    hidden,
                    ffn_eps,
                    submission,
                    &split_form,
                    &split_layer_dim,
                    gr_entries,
                    bank_entries,
                    &topology,
                    &numbers,
                )?;
                let pass = prepare_streamed_grouped_pass_stage(
                    device,
                    load,
                    ffn_scope,
                    m,
                    submission,
                    &split_form,
                    &split_layer_dim,
                    gr_entries,
                    bank_entries,
                    &topology,
                    &numbers,
                )?;
                let back = prepare_streamed_grouped_back_stage(
                    device,
                    load,
                    ffn_scope,
                    m,
                    hidden,
                    ffn_eps,
                    routed.shared.is_some(),
                    submission,
                    &split_form,
                    &split_layer_dim,
                    gr_entries,
                    bank_entries,
                    &topology,
                    &numbers,
                )?;
                grouped_map.insert(m, (front, pass, back));
            }
        }
        blocks.insert(
            b_idx,
            PreparedStreamedRoutedBlock {
                decode: decode_map,
                resident: resident_map,
                grouped: grouped_map,
                fill: Some(fill),
            },
        );
    }
    Ok(blocks)
}

impl PreparedBlockAttnRes {
    /// Prepare all kernels required for live `ResidualForm::BlockAttention`
    /// execution from `ModelLoadPlan` and `AttestedTarget`.
    pub(crate) fn prepare_from_load(
        device: &Device,
        load: &ModelLoadPlan,
        limits: crate::ResourceLimits,
        decoder: &Decoder,
        handles: &AttestedTarget,
        row_classes: &[u64],
        tap_points: Vec<TapPoint>,
    ) -> Result<Self, String> {
        Self::prepare_from_load_inner(
            device,
            load,
            limits,
            decoder,
            handles,
            row_classes,
            tap_points,
            false,
        )
    }

    /// Sharded multi-GPU variant that also compiles F32-output `AttentionOutput`
    /// projections for `post_conv` layers (so `AllReduce` sums exact F32 partials).
    pub(crate) fn prepare_from_load_sharded(
        device: &Device,
        load: &ModelLoadPlan,
        limits: crate::ResourceLimits,
        decoder: &Decoder,
        handles: &AttestedTarget,
        row_classes: &[u64],
        tap_points: Vec<TapPoint>,
    ) -> Result<Self, String> {
        Self::prepare_from_load_inner(
            device,
            load,
            limits,
            decoder,
            handles,
            row_classes,
            tap_points,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_from_load_inner(
        device: &Device,
        load: &ModelLoadPlan,
        limits: crate::ResourceLimits,
        decoder: &Decoder,
        handles: &AttestedTarget,
        row_classes: &[u64],
        tap_points: Vec<TapPoint>,
        sharded_f32_attn_out: bool,
    ) -> Result<Self, String> {
        let streamed_routed =
            prepare_streamed_routed_blocks(device, load, limits, decoder, handles, row_classes)
                .map_err(|e| e.to_string())?;
        let meta = |role: WeightRole| -> Result<WeightMeta, String> {
            if let Some(wp) = load.weight_by_role(role) {
                let scale_extent = wp.scale_extent();
                let (n, k) = match wp.shape.as_slice() {
                    [rows, cols] => (*rows, *cols),
                    [_, rows, cols] => (*rows, *cols),
                    [len] => (*len, 1),
                    _ => (0, 0),
                };
                return Ok(WeightMeta {
                    element: wp.resident,
                    n,
                    k,
                    scale_extent,
                    bound_extent: wp.bound,
                });
            }
            // Streamed expert weights live in `ExpertBankPlan` rather than target_weights.
            if let Some(bank) = load.expert_bank() {
                if let Some((_, layer)) = bank.layer(role.scope) {
                    let kind = match role.kind {
                        WeightKind::ExpertGate => Some(crate::planning::RoutedTensor::Gate),
                        WeightKind::ExpertUp => Some(crate::planning::RoutedTensor::Up),
                        WeightKind::ExpertDown => Some(crate::planning::RoutedTensor::Down),
                        _ => None,
                    };
                    if let Some(rt) = kind {
                        if let Some(wp) = layer.resident.get(rt) {
                            let scale_extent = wp.scale_extent();
                            let (n, k) = match wp.shape.as_slice() {
                                [_, rows, cols] => (*rows, *cols),
                                [rows, cols] => (*rows, *cols),
                                _ => (0, 0),
                            };
                            return Ok(WeightMeta {
                                element: wp.resident,
                                n,
                                k,
                                scale_extent,
                                bound_extent: wp.bound,
                            });
                        }
                    }
                }
            }
            Err(format!("missing planned weight {role:?}"))
        };
        let has_attention = decoder.blocks.iter().any(|b| {
            b.sublayers
                .first()
                .is_some_and(|s| matches!(s.op, Operator::Attention(_)))
        });
        let attested_rel_bias = if has_attention {
            Some(
                handles
                    .attention_rel_bias
                    .clone()
                    .ok_or_else(|| "missing attested attention_rel_bias kernel".to_owned())?,
            )
        } else {
            handles.attention_rel_bias.clone()
        };
        let mut prepared = Self::prepare_with(
            device,
            load.prefill_submission(),
            limits,
            decoder,
            &meta,
            streamed_routed,
            tap_points,
            attested_rel_bias,
            Some(&handles.block_attn_res_projects),
            Some(&handles.block_attn_res_segments),
            sharded_f32_attn_out,
        )?;
        prepared.fused_weight_specs = super::block_attn_res_graph::bar_fused_weight_specs(
            load,
            decoder,
            &prepared.schedule,
        );
        Ok(prepared)
    }

    #[cfg(test)]
    fn test_limits() -> crate::ResourceLimits {
        crate::ResourceLimits {
            max_launch_rows: 1,
            max_prefill_rows: 1,
            max_launch_slots: 1,
            max_selected_rows: 1,
            max_drafting_slots: 1,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        }
    }

    #[cfg(test)]
    pub(crate) fn prepare_from_weights(
        device: &Device,
        decoder: &Decoder,
        weights: &HashMap<WeightRole, Tensor>,
        tap_points: Vec<TapPoint>,
    ) -> Result<Self, String> {
        let meta = |role: WeightRole| -> Result<WeightMeta, String> {
            weights
                .get(&role)
                .map(|t| {
                    let (n, k) = match t.extents() {
                        [rows, cols] => (*rows, *cols),
                        [_, rows, cols] => (*rows, *cols),
                        [len] => (*len, 1),
                        _ => (0, 0),
                    };
                    WeightMeta {
                        element: t.element(),
                        n,
                        k,
                        scale_extent: 0,
                        bound_extent: 0,
                    }
                })
                .ok_or_else(|| format!("missing weight {role:?}"))
        };
        let mut prepared = Self::prepare_with(
            device,
            crate::programs::graph::PrefillSubmission::Graphed,
            Self::test_limits(),
            decoder,
            &meta,
            BTreeMap::new(),
            tap_points,
            None,
            None,
            None,
            false,
        )?;
        prepared.fused_weight_specs =
            super::block_attn_res_graph::bar_fused_weight_specs_from_tensors(
                weights,
                decoder,
                &prepared.schedule,
            );
        Ok(prepared)
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_with(
        device: &Device,
        prefill_submission: crate::programs::graph::PrefillSubmission,
        limits: crate::ResourceLimits,
        decoder: &Decoder,
        weight_meta: &dyn Fn(WeightRole) -> Result<WeightMeta, String>,
        streamed_routed: BTreeMap<usize, PreparedStreamedRoutedBlock>,
        tap_points: Vec<TapPoint>,
        attested_rel_bias: Option<NativeKernel<attention_rel_bias::Entry>>,
        attested_projects: Option<&HashMap<ProjectRowsKey, RangedKernels<project_rows::Entry>>>,
        attested_segments: Option<
            &HashMap<ProjectSegmentsKey, RangedKernels<project_segments::Entry>>,
        >,
        sharded_f32_attn_out: bool,
    ) -> Result<Self, String> {
        let plan = BlockAttnResPlan::of(decoder).map_err(|e| e.to_string())?;
        let schedule = super::block_attn_res_graph::BarSchedule::of(decoder, &plan)?;
        let activation = Element::dense(crate::planning::activation_dtype(decoder.activation_dtype));
        let hidden = decoder.hidden;

        let emb_elem = weight_meta(WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::Embedding,
        })?
        .element;
        let out_norm_elem = weight_meta(WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::OutputNorm,
        })?
        .element;
        let out_meta = weight_meta(WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::Output,
        })?;

        let mix = prepare_kernel(device, block_attn_res_mix::native_entry(), &[])?;
        let mix_norm = prepare_kernel(
            device,
            block_attn_res_mix_norm::native_entry_with(block_attn_res_mix_norm::Elements {
                NW: out_norm_elem,
                A: activation,
            }),
            &[],
        )?;
        let rms_concat = prepare_kernel(
            device,
            rms_concat::native_entry_with(rms_concat::Elements { A: activation }),
            &[],
        )?;
        let fuse_controller_gates = device.backend() == seismic::BackendName::Cuda;
        let rms_concat_project = if fuse_controller_gates && activation == Element::bf16() {
            Some(prepare_kernel(
                device,
                rms_concat_project::native_entry_with(rms_concat_project::Elements {
                    A: activation,
                    W: activation,
                }),
                &[],
            )?)
        } else {
            None
        };
        let mut message_gate_mix_map = HashMap::new();
        let mut message_gate_mix_norm_map = HashMap::new();
        let mut ensure_message_gate_mix = |w_elem: Element| -> Result<(), String> {
            let eff_w = if w_elem.logical_group().is_some() {
                activation
            } else {
                w_elem
            };
            if !message_gate_mix_map.contains_key(&eff_w) {
                let k = prepare_kernel(
                    device,
                    message_gate_mix::native_entry_with(message_gate_mix::Elements {
                        A: activation,
                        W: eff_w,
                    }),
                    &[],
                )?;
                message_gate_mix_map.insert(eff_w, k);
            }
            Ok(())
        };
        let mut ensure_message_gate_mix_norm =
            |nw_elem: Element, w_elem: Element| -> Result<(), String> {
                let eff_w = if w_elem.logical_group().is_some() {
                    activation
                } else {
                    w_elem
                };
                if !message_gate_mix_norm_map.contains_key(&(nw_elem, eff_w)) {
                    let k = prepare_kernel(
                        device,
                        message_gate_mix_norm::native_entry_with(message_gate_mix_norm::Elements {
                            NW: nw_elem,
                            A: activation,
                            W: eff_w,
                        }),
                        &[],
                    )?;
                    message_gate_mix_norm_map.insert((nw_elem, eff_w), k);
                }
                Ok(())
            };
        ensure_message_gate_mix(activation)?;
        ensure_message_gate_mix_norm(out_norm_elem, activation)?;
        let conv_aa = prepare_kernel(
            device,
            causal_short_conv::native_entry_with(causal_short_conv::Elements {
                A: activation,
                Y: activation,
            }),
            &[],
        )?;
        let conv_af = prepare_kernel(
            device,
            causal_short_conv::native_entry_with(causal_short_conv::Elements {
                A: activation,
                Y: Element::f32(),
            }),
            &[],
        )?;
        let conv_ff = prepare_kernel(
            device,
            causal_short_conv::native_entry_with(causal_short_conv::Elements {
                A: Element::f32(),
                Y: Element::f32(),
            }),
            &[],
        )?;
        let head_l2_clip = prepare_kernel(
            device,
            head_l2_clip::native_entry_with(head_l2_clip::Elements {
                A: activation,
                Y: activation,
            }),
            &[],
        )?;
        let inkling_head_prep = prepare_kernel(
            device,
            inkling_head_prep::native_entry_with(inkling_head_prep::Elements {
                A: activation,
                Y: activation,
            }),
            &[],
        )?;
        let attention_rel_bias = match attested_rel_bias {
            Some(kernel) => kernel,
            None => prepare_kernel(
                device,
                attention_rel_bias::native_entry_with(attention_rel_bias::Elements {
                    A: activation,
                }),
                &[],
            )?,
        };
        let stream_join = prepare_kernel(
            device,
            stream_join::native_entry(),
            &[("H", hidden), ("SN", 1), ("IN", 0)],
        )?;
        let entry_norm = match &decoder.entry.norm {
            Some(EntryNorm::Rms { .. }) => {
                let nw = weight_meta(WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::EntryNorm,
                })?
                .element;
                Some(prepare_kernel(
                    device,
                    post_norm_residual::native_entry_with(post_norm_residual::Elements { NW: nw }),
                    &[],
                )?)
            }
            _ => None,
        };
        let out_norm = prepare_kernel(
            device,
            post_norm_residual::native_entry_with(post_norm_residual::Elements {
                NW: out_norm_elem,
            }),
            &[],
        )?;
        let emb_rht_mode = crate::programs::native_target_graph::entry::embedding_rht_mode(
            decoder,
            emb_elem,
        );
        let embedding = prepare_kernel(
            device,
            embedding_rows::native_entry_with(embedding_rows::Elements {
                EW: emb_elem,
                A: activation,
            }),
            &[("D", hidden), ("RHT", emb_rht_mode)],
        )?;
        let norm_rows = prepare_kernel(
            device,
            readout_features_rows::native_entry_with(readout_features_rows::Elements {
                NW: out_norm_elem,
                A: activation,
            }),
            &[("D", hidden), ("PT", 1), ("NM", hidden)],
        )?;
        let f32_copy = prepare_kernel(
            device,
            feature_copy::native_entry_with(feature_copy::Elements { A: Element::f32() }),
            &[],
        )?;
        let mut tap_rows_map = HashMap::new();
        for tap_elem in [activation, Element::f32()] {
            if !tap_rows_map.contains_key(&tap_elem) {
                if let Ok(k) = prepare_kernel(
                    device,
                    tap_rows::native_entry_with(tap_rows::Elements { A: tap_elem }),
                    &[],
                ) {
                    tap_rows_map.insert(tap_elem, k);
                }
            }
        }
        let mut rel_bias_projects = HashMap::new();

        let mut v_norms = HashMap::new();
        let mut projects: HashMap<ProjectRowsKey, RangedKernels<project_rows::Entry>> =
            HashMap::new();
        let mut project_segments_map: HashMap<
            ProjectSegmentsKey,
            RangedKernels<project_segments::Entry>,
        > = HashMap::new();

        let mut ensure_project_g =
            |a: Element, w: WeightMeta, y: Element, g: u64| -> Result<(), String> {
                let key = ProjectRowsKey {
                    activation: a,
                    weight: w.element,
                    output: y,
                    groups: g,
                    k: w.k,
                    n: w.n,
                    scale_extent: w.scale_extent,
                    bound_extent: w.bound_extent,
                };
                if projects.contains_key(&key) {
                    return Ok(());
                }
                let ranged = match attested_projects {
                    Some(map) => map
                        .get(&key)
                        .cloned()
                        .ok_or_else(|| format!("missing attested project_rows kernel for {key:?}"))?,
                    None => RangedKernels::new(vec![(
                        1..u64::MAX,
                        prepare_kernel(
                            device,
                            project_rows::native_entry_with(project_rows::Elements {
                                A: a,
                                W: w.element,
                                Y: y,
                            }),
                            &[
                                ("G", g),
                                ("K", w.k),
                                ("N", w.n),
                                ("WS", w.scale_extent),
                                ("WB", w.bound_extent),
                                ("RHT", 0),
                            ],
                        )?,
                    )]),
                };
                projects.insert(key, ranged);
                Ok(())
            };
        let mut ensure_project_segments =
            |a: Element, segs: &[WeightMeta], y: Element| -> Result<(), String> {
                if segs.len() < 2 || segs.len() > 4 {
                    return Ok(());
                }
                let k_dim = segs[0].k;
                if !segs.iter().all(|w| w.k == k_dim && w.n > 0) {
                    return Ok(());
                }
                let pad_elem = segs[0].element;
                let mut slot = [(pad_elem, 0u64, 0u64, 0u64); 4];
                for (i, w) in segs.iter().enumerate() {
                    slot[i] = (w.element, w.n, w.scale_extent, w.bound_extent);
                }
                let key = ProjectSegmentsKey {
                    activation: a,
                    output: y,
                    k: k_dim,
                    segments: slot,
                };
                if project_segments_map.contains_key(&key) {
                    return Ok(());
                }
                match attested_segments {
                    Some(map) => {
                        let ranged = map.get(&key).cloned().ok_or_else(|| {
                            format!("missing attested project_segments kernel for {key:?}")
                        })?;
                        project_segments_map.insert(key, ranged);
                    }
                    None => {
                        if let Ok(kernel) = prepare_kernel(
                            device,
                            project_segments::native_entry_with(project_segments::Elements {
                                A: a,
                                W0: slot[0].0,
                                W1: slot[1].0,
                                W2: slot[2].0,
                                W3: slot[3].0,
                                Y: y,
                            }),
                            &[
                                ("K", k_dim),
                                ("N0", slot[0].1),
                                ("N1", slot[1].1),
                                ("N2", slot[2].1),
                                ("N3", slot[3].1),
                                ("WS0", slot[0].2),
                                ("WS1", slot[1].2),
                                ("WS2", slot[2].2),
                                ("WS3", slot[3].2),
                                ("WB0", slot[0].3),
                                ("WB1", slot[1].3),
                                ("WB2", slot[2].3),
                                ("WB3", slot[3].3),
                            ],
                        ) {
                            project_segments_map
                                .insert(key, RangedKernels::new(vec![(1..u64::MAX, kernel)]));
                        }
                    }
                }
                Ok(())
            };
        ensure_project_g(activation, out_meta, Element::f32(), 1)?;

        for (b_idx, block) in decoder.blocks.iter().enumerate() {
            let b_u32 = b_idx as u32;
            for (s_idx, sublayer) in block.sublayers.iter().enumerate() {
                let scope = WeightScope::TargetSublayer(SublayerIndex {
                    block: b_u32,
                    sublayer: s_idx as u32,
                });
                // Cross-pass message controller projections
                if let InputNorm::BlockAttention(input) = &sublayer.input {
                    let streams: &[BlockAttentionStream] = match &input.cross_pass {
                        CrossPassInput::None => &[],
                        CrossPassInput::Single(_) => &[BlockAttentionStream::Shared],
                        CrossPassInput::SplitQkv { .. } => &[
                            BlockAttentionStream::Query,
                            BlockAttentionStream::Key,
                            BlockAttentionStream::Value,
                        ],
                    };
                    let mut split_metas: Vec<(WeightMeta, WeightMeta, WeightMeta)> =
                        Vec::with_capacity(streams.len());
                    for &stream in streams {
                        let down_w = weight_meta(WeightRole {
                            scope,
                            kind: WeightKind::MessageController {
                                stream,
                                part: magnitude_family_contracts::MessageControllerPart::Down,
                            },
                        })?;
                        let gain_w = weight_meta(WeightRole {
                            scope,
                            kind: WeightKind::MessageController {
                                stream,
                                part: magnitude_family_contracts::MessageControllerPart::Gain,
                            },
                        })?;
                        let forget_w = weight_meta(WeightRole {
                            scope,
                            kind: WeightKind::MessageController {
                                stream,
                                part: magnitude_family_contracts::MessageControllerPart::Forget,
                            },
                        })?;
                        ensure_project_g(activation, down_w, activation, 1)?;
                        ensure_project_g(activation, gain_w, Element::f32(), 1)?;
                        ensure_project_g(activation, forget_w, Element::f32(), 1)?;
                        ensure_project_segments(activation, &[gain_w, forget_w], Element::f32())?;
                        let stream_norm_elem = match &input.norm {
                            magnitude_family_contracts::BlockAttentionNorm::Shared(_) => {
                                weight_meta(WeightRole {
                                    scope,
                                    kind: WeightKind::InputNorm,
                                })
                                .map(|w| w.element)
                                .unwrap_or(out_norm_elem)
                            }
                            magnitude_family_contracts::BlockAttentionNorm::SplitQkv { .. } => {
                                weight_meta(WeightRole {
                                    scope,
                                    kind: WeightKind::BlockAttentionInputNorm(stream),
                                })
                                .map(|w| w.element)
                                .unwrap_or(out_norm_elem)
                            }
                        };
                        ensure_message_gate_mix(gain_w.element)?;
                        ensure_message_gate_mix_norm(stream_norm_elem, gain_w.element)?;
                        ensure_message_gate_mix_norm(out_norm_elem, gain_w.element)?;
                        split_metas.push((down_w, gain_w, forget_w));
                    }
                    // Prepare `G = 3` grouped `project_rows` kernels for `SplitQkv` cross-pass
                    // controllers (`W_down` and stacked `[gain; forget]`) when all 3 streams
                    // share unscaled, unbounded, group-compatible (dense or quantized) weights.
                    if split_metas.len() == 3 {
                        let resolved = |w: WeightMeta| {
                            crate::operators::block_attn_res::ResolvedWeightMeta {
                                element: w.element,
                                rank: 2,
                                rows: w.n,
                                cols: w.k,
                                unscaled_unbounded: w.scale_extent == 0 && w.bound_extent == 0,
                            }
                        };
                        let down_metas: Vec<_> =
                            split_metas.iter().map(|(d, _, _)| resolved(*d)).collect();
                        if crate::operators::block_attn_res::dense_unscaled_group_compat(&down_metas) {
                            ensure_project_g(activation, split_metas[0].0, activation, 3)?;
                        }
                        let gf_metas: Vec<_> = split_metas
                            .iter()
                            .flat_map(|(_, g, f)| [resolved(*g), resolved(*f)])
                            .collect();
                        if crate::operators::block_attn_res::dense_unscaled_group_compat(&gf_metas) {
                            let g0 = split_metas[0].1;
                            let gf_meta = WeightMeta { n: g0.n * 2, ..g0 };
                            ensure_project_g(activation, gf_meta, Element::f32(), 3)?;
                        }
                    }
                }
                match &sublayer.op {
                    Operator::Attention(attn) => {
                        let v_key = (attn.kv_heads, attn.width);
                        if !v_norms.contains_key(&v_key) {
                            let vn = prepare_kernel(
                                device,
                                vision_norm::native_entry_with(vision_norm::Elements {
                                    NWE: Element::f32(),
                                    NBE: Element::f32(),
                                    Y: activation,
                                }),
                                &[
                                    ("G", attn.kv_heads),
                                    ("H", attn.width),
                                    ("NW", 0),
                                    ("NB", 0),
                                    ("NO", 0),
                                ],
                            )?;
                            v_norms.insert(v_key, vn);
                        }
                        for kind in [
                            WeightKind::Query,
                            WeightKind::Key,
                            WeightKind::Value,
                            WeightKind::AttentionGate,
                            WeightKind::RelativeQuery,
                        ] {
                            if let Ok(w) = weight_meta(WeightRole { scope, kind }) {
                                ensure_project_g(activation, w, activation, 1)?;
                            }
                        }
                        if let Ok(w) = weight_meta(WeightRole {
                            scope,
                            kind: WeightKind::AttentionOutput,
                        }) {
                            let out_elem = if sublayer.post_conv.is_some() && !sharded_f32_attn_out {
                                activation
                            } else {
                                Element::f32()
                            };
                            ensure_project_g(activation, w, out_elem, 1)?;
                        }
                        // Prepare segmented attention input projections (`Q + Gate + RelQuery`
                        // reused across all passes, plus `Key + Value` on Pass 1) for all M and
                        // weight encodings (including scaled weights and bounds).
                        if let (Ok(wq), Ok(wg), Ok(wr)) = (
                            weight_meta(WeightRole { scope, kind: WeightKind::Query }),
                            weight_meta(WeightRole { scope, kind: WeightKind::AttentionGate }),
                            weight_meta(WeightRole { scope, kind: WeightKind::RelativeQuery }),
                        ) {
                            ensure_project_segments(activation, &[wq, wg, wr], activation)?;
                        }
                        if let (Ok(wk), Ok(wv)) = (
                            weight_meta(WeightRole { scope, kind: WeightKind::Key }),
                            weight_meta(WeightRole { scope, kind: WeightKind::Value }),
                        ) {
                            ensure_project_segments(activation, &[wk, wv], activation)?;
                        }
                        if matches!(attn.sinks, AttentionSinks::Dynamic(_)) {
                            if let Ok(w) = weight_meta(WeightRole {
                                scope,
                                kind: WeightKind::AttentionSinks,
                            }) {
                                ensure_project_g(activation, w, Element::f32(), 1)?;
                            }
                        }
                        for kind in [
                            WeightKind::KeyShortConvDynamic,
                            WeightKind::ValueShortConvDynamic,
                        ] {
                            if let Ok(w) = weight_meta(WeightRole { scope, kind }) {
                                ensure_project_g(activation, w, Element::f32(), 1)?;
                            }
                        }
                        if let Ok(w) = weight_meta(WeightRole {
                            scope,
                            kind: WeightKind::RelativeBiasProjection,
                        }) {
                            let rb_key = (activation, w.element);
                            if !rel_bias_projects.contains_key(&rb_key) {
                                let k = prepare_kernel(
                                    device,
                                    rel_bias_project::native_entry_with(rel_bias_project::Elements {
                                        A: activation,
                                        W: w.element,
                                    }),
                                    &[],
                                )?;
                                rel_bias_projects.insert(rb_key, k);
                            }
                            if attested_projects.is_none() {
                                let _ = ensure_project_g(activation, w, Element::f32(), 1);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        drop(ensure_project_g);

        let mut split_shapes = HashMap::new();
        for (&b_idx, block) in &streamed_routed {
            if block.fill.is_some() {
                if let Some(sub) = decoder.blocks.get(b_idx).and_then(|b| b.sublayers.get(1)) {
                    if let Operator::RoutedFfn(routed) = &sub.op {
                        let (sf, sl) = split_shape(routed, decoder);
                        split_shapes.entry(sl).or_insert(sf);
                    }
                }
            }
        }

        let workspace_arena_bytes = super::block_attn_res_graph::bar_workspace_arena_bytes(
            device.backend(),
            decoder,
            limits.max_launch_rows as u64,
            &|role| {
                weight_meta(role)
                    .ok()
                    .map(|m| (m.element, m.scale_extent == 0 && m.bound_extent == 0))
            },
        )?;

        Ok(Self {
            hidden: decoder.hidden,
            activation,
            fuse_controller_gates,
            prefill_submission,
            limits,
            plan,
            schedule,
            tap_points,
            mix,
            mix_norm,
            mix_norm_elem: out_norm_elem,
            rms_concat,
            rms_concat_project,
            message_gate_mix: message_gate_mix_map,
            message_gate_mix_norm: message_gate_mix_norm_map,
            conv_aa,
            conv_af,
            conv_ff,
            head_l2_clip,
            inkling_head_prep,
            attention_rel_bias,
            stream_join,
            entry_norm,
            out_norm,
            embedding,
            norm_rows,
            f32_copy,
            tap_rows: tap_rows_map,
            rel_bias_projects,
            v_norms,
            projects,
            project_segments: project_segments_map,
            streamed_routed,
            split_shapes,
            fused_weight_specs: Vec::new(),
            workspace_arena_bytes,
        })
    }

    /// Stored target-prefill submission mode for `m` rows under the load's
    /// limits.
    pub(super) fn prefill_submission_for(&self, m: u64) -> crate::programs::graph::SubmissionMode {
        self.prefill_submission
            .mode_for_target_prefill(m, self.limits)
    }

    /// Build a `NativeGraphFamily` covering all sealed entry + streamed-routed
    /// plans (or a minimal 1-node `stream_join` fallback when empty) so
    /// `TargetGraphWorkspaceLease` is sized to activate any entry or routed stage.
    pub(crate) fn minimal_family(
        &self,
        device: &Device,
        hidden: u64,
        entries: &BTreeMap<(u64, super::EntryTokens), super::entry::PreparedTargetEntryGraph>,
    ) -> Result<seismic::NativeGraphFamily, String> {
        if self.streamed_routed.is_empty() && entries.is_empty() {
            return minimal_stream_join_family(device, hidden);
        }
        let mut plans = Vec::new();
        let mut by_m_decode: BTreeMap<u64, Vec<NativeGraphPlan>> = BTreeMap::new();
        let mut by_m_resident_decode: BTreeMap<u64, Vec<NativeGraphPlan>> = BTreeMap::new();
        let mut by_m_prefill: BTreeMap<u64, Vec<NativeGraphPlan>> = BTreeMap::new();
        let mut by_m_resident_prefill: BTreeMap<u64, Vec<NativeGraphPlan>> = BTreeMap::new();
        let mut fill_plans: Vec<NativeGraphPlan> = Vec::new();
        for (&(m, _), entry) in entries {
            plans.push(entry.plan.clone());
            if crate::operators::routed::fused_graph::decodes(m) {
                by_m_decode.entry(m).or_default().push(entry.plan.clone());
                by_m_resident_decode.entry(m).or_default().push(entry.plan.clone());
            } else {
                by_m_prefill.entry(m).or_default().push(entry.plan.clone());
                by_m_resident_prefill.entry(m).or_default().push(entry.plan.clone());
            }
        }
        for block in self.streamed_routed.values() {
            if let Some(fill) = &block.fill {
                plans.push(fill.plan.clone());
                fill_plans.push(fill.plan.clone());
            }
            for (&m, stage) in &block.decode {
                plans.push(stage.plan.clone());
                if crate::operators::routed::fused_graph::decodes(m) {
                    by_m_decode.entry(m).or_default().push(stage.plan.clone());
                } else {
                    by_m_prefill.entry(m).or_default().push(stage.plan.clone());
                }
            }
            for (&m, stage) in &block.resident {
                plans.push(stage.plan.clone());
                if crate::operators::routed::fused_graph::decodes(m) {
                    by_m_resident_decode.entry(m).or_default().push(stage.plan.clone());
                } else {
                    by_m_resident_prefill.entry(m).or_default().push(stage.plan.clone());
                }
            }
            for (&m, (front, pass, back)) in &block.grouped {
                plans.push(front.plan.clone());
                plans.push(pass.plan.clone());
                plans.push(back.plan.clone());
                let entry = by_m_prefill.entry(m).or_default();
                entry.push(front.plan.clone());
                entry.push(pass.plan.clone());
                entry.push(back.plan.clone());
            }
        }
        let mut sequences: Vec<Vec<NativeGraphPlan>> = by_m_decode.into_values().collect();
        sequences.extend(by_m_resident_decode.into_values());
        let decodes_count = sequences.len();
        sequences.extend(by_m_prefill.into_values());
        sequences.extend(by_m_resident_prefill.into_values());
        if !fill_plans.is_empty() {
            sequences.push(fill_plans);
        }
        seismic::NativeGraphFamily::with_launches(&plans, &sequences, decodes_count, &[])
            .map_err(|e| e.to_string())
    }

    #[cfg(test)]
    fn project(
        &self,
        charges: &Charges,
        source: &Tensor,
        weight: &BoundWeight,
        output: Element,
    ) -> Result<Tensor, String> {
        let ws = weight.scale_extent();
        let wb = weight.bound_extent();
        let [n, k] = match weight.extents() {
            [n, k] => [*n, *k],
            other => return Err(format!("project_rows weight expects 2D shape, got {other:?}")),
        };
        let key = ProjectRowsKey {
            activation: source.element(),
            weight: weight.element(),
            output,
            groups: 1,
            k,
            n,
            scale_extent: ws,
            bound_extent: wb,
        };
        if let Some(ranged) = self.projects.get(&key) {
            let kernel = ranged.for_static_rows(source.extents()[0]);
            let empty_scale = f32_tensor(charges, &[0], &[])?;
            let empty_bound = f32_tensor(charges, &[0], &[])?;
            let empty_rht = Tensor::from_host(charges, Element::i32(), &[0, 0], &[])
                .map_err(|e| format!("project_rows rht: {e}"))?;
            let scale_t = weight.scale.as_ref().unwrap_or(&empty_scale);
            let bound_t = weight.bound.as_ref().unwrap_or(&empty_bound);
            return Ok(kernel
                .call(
                    charges,
                    project_rows::Args {
                        source,
                        weight: &weight.tensor,
                        weight_scale: scale_t,
                        weight_bound: bound_t,
                        rht: &empty_rht,
                    },
                )
                .map_err(|e| format!("project_rows: {e}"))?
                .value);
        }
        // Fallback for small non-multiple-of-64 K (e.g. `attn_rel_bias` with d_rel = 16
        // on CUDA/Vulkan where `project_rows` requires K % 64 == 0).
        let m = source.extents()[0] as usize;
        let (k_us, n_us) = (k as usize, n as usize);
        let a_vals = read_f32(source)?;
        let w_vals = read_f32(&weight.tensor)?;
        let mut out = vec![0.0f32; m * n_us];
        for row in 0..m {
            let a_row = &a_vals[row * k_us..(row + 1) * k_us];
            let out_row = &mut out[row * n_us..(row + 1) * n_us];
            for col in 0..n_us {
                let w_row = &w_vals[col * k_us..(col + 1) * k_us];
                let mut acc = 0.0f32;
                for i in 0..k_us {
                    acc = a_row[i].mul_add(w_row[i], acc);
                }
                out_row[col] = acc;
            }
        }
        if output == Element::f32() {
            f32_tensor(charges, &[m as u64, n], &out)
        } else {
            Err(format!("missing project_rows kernel for {key:?}"))
        }
    }

    #[cfg(test)]
    fn rms_norm_rows(
        &self,
        charges: &Charges,
        x: &Tensor,
        norm: &Tensor,
        m: u64,
        h: u64,
        epsilon: f32,
    ) -> Result<Tensor, String> {
        let x3 = x.reshape(&[m, 1, h]).map_err(|e| e.to_string())?;
        let out_rows = i32_tensor(charges, &[m], &(0..m as i32).collect::<Vec<_>>())?;
        Ok(self
            .norm_rows
            .call(
                charges,
                readout_features_rows::Args {
                    hidden: &x3,
                    norm,
                    out_rows: &out_rows,
                    epsilon,
                },
            )
            .map_err(|e| format!("readout_features_rows: {e}"))?
            .value)
    }

}

fn bind_streamed_stage(
    stage: &PreparedStreamedStage,
    b_idx: usize,
    resident: &ResidentTarget,
    charges: &Charges,
    constants: &mut ConstantTensors,
) -> Result<BoundNativeGraphPlan, String> {
    let constant_tensors = stage
        .constants
        .iter()
        .map(|c| Ok((c.port(), constants.tensor(c)?)))
        .collect::<Result<Vec<_>, String>>()?;
    let fixed = stage
        .weights
        .iter()
        .map(|(w, port)| Ok((port, resident.bound(w.role, w.part)?)))
        .chain(
            stage
                .banks
                .iter()
                .filter(|(b, _)| !b.part.placed() && !b.part.windowed())
                .map(|(b, port)| Ok((port, resident.bank_part(*b)?))),
        )
        .chain(constant_tensors.iter().map(|(port, t)| Ok((*port, t))))
        .collect::<Result<Vec<_>, String>>()?;
    stage
        .plan
        .bind_static(charges, &fixed)
        .map_err(|e| format!("BlockAttnRes streamed routed binding block {b_idx}: {e}"))
}

impl BoundBlockAttnRes {
    /// Bind `prepared` to the live `ResidentTarget` (zero-copy `Tensor::clone`
    /// handles + optional `ExpertBank` + statically bound streamed routed plans).
    pub(crate) fn bind(
        prepared: Arc<PreparedBlockAttnRes>,
        charges: &Charges,
        resident: &ResidentTarget,
        prefill_rows: u64,
        prefill_places: usize,
    ) -> Result<Self, String> {
        let mut weights = HashMap::new();
        weights.insert(
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Embedding,
            },
            BoundWeight::from_resident(&resident.embedding),
        );
        for (&role, w) in resident.sublayers.iter() {
            weights.insert(role, BoundWeight::from_resident(w));
        }
        if let Some(out_norm) = &resident.output_norm {
            weights.insert(
                WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::OutputNorm,
                },
                BoundWeight::from_resident(out_norm),
            );
        }
        if let crate::ResidentOutput::Packed(out_w) = &resident.output {
            weights.insert(
                WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::Output,
                },
                BoundWeight::from_resident(out_w),
            );
        }
        let mut constants = ConstantTensors::new(charges);
        let mut streamed_routed = BTreeMap::new();
        for (&b_idx, block) in &prepared.streamed_routed {
            let fill = block
                .fill
                .as_ref()
                .map(|f| bind_streamed_stage(f, b_idx, resident, charges, &mut constants))
                .transpose()?;
            let mut decode = BTreeMap::new();
            for (&m, stage) in &block.decode {
                decode.insert(
                    m,
                    bind_streamed_stage(stage, b_idx, resident, charges, &mut constants)?,
                );
            }
            let mut resident_bound = BTreeMap::new();
            for (&m, stage) in &block.resident {
                resident_bound.insert(
                    m,
                    bind_streamed_stage(stage, b_idx, resident, charges, &mut constants)?,
                );
            }
            let mut grouped = BTreeMap::new();
            for (&m, (front, pass, back)) in &block.grouped {
                grouped.insert(
                    m,
                    (
                        bind_streamed_stage(front, b_idx, resident, charges, &mut constants)?,
                        bind_streamed_stage(pass, b_idx, resident, charges, &mut constants)?,
                        bind_streamed_stage(back, b_idx, resident, charges, &mut constants)?,
                    ),
                );
            }
            streamed_routed.insert(
                b_idx,
                BoundStreamedRoutedBlock {
                    decode,
                    resident: resident_bound,
                    grouped,
                    fill,
                },
            );
        }
        let mut prefill_bufs = Vec::with_capacity(prefill_places);
        for _ in 0..prefill_places {
            prefill_bufs.push(super::block_attn_res_graph::BarStepBuffers::allocate(
                charges,
                &prepared.schedule,
                prefill_rows,
                prepared.hidden,
            )?);
        }
        let floor_split = super::block_attn_res_graph::allocate_bar_split_buffers(
            charges,
            &prepared.split_shapes,
            prefill_rows,
            1,
        )
        .map_err(|e| format!("bar floor split buffers(m={prefill_rows}): {e}"))?;
        let prefill_floor_grouped: HashMap<_, _> = floor_split
            .grouped
            .into_iter()
            .filter_map(|(k, mut v)| v.pop().map(|b| (k, b)))
            .collect();
        let prefill_floor_merged: HashMap<_, _> = floor_split
            .merged
            .into_iter()
            .filter_map(|(k, mut v)| v.pop().map(|b| (k, b)))
            .collect();
        let (fused_proj_tensors, fused_proj_cache_map) =
            super::block_attn_res_graph::materialize_fused_weights(
                charges,
                &prepared.fused_weight_specs,
                &weights,
            )?;
        let workspace_arena_bytes = prepared.workspace_arena_bytes;
        let workspace_arena = seismic::NativeExecutionArena::new(charges, workspace_arena_bytes)
            .map_err(|e| format!("bar workspace_arena({workspace_arena_bytes} B): {e}"))?;
        let decode_rows = prefill_rows.min(magnitude_kernels::constants::VERIFY_ROWS);
        let mut decode_bufs = Vec::with_capacity(if decode_rows > 0 { 2 } else { 0 });
        if decode_rows > 0 {
            for _ in 0..2 {
                decode_bufs.push(super::block_attn_res_graph::BarStepBuffers::allocate(
                    charges,
                    &prepared.schedule,
                    decode_rows,
                    prepared.hidden,
                )?);
            }
        }
        Ok(Self {
            prepared,
            weights,
            streamed_routed,
            _streamed_constants: constants.into_tensors(),
            prefill_rows,
            prefill_bufs,
            prefill_floor_grouped,
            prefill_floor_merged,
            workspace_arena,
            decode_rows,
            decode_bufs,
            fused_proj_tensors,
            prefill_group_split: std::sync::Mutex::new(None),
            families: std::sync::Mutex::new(super::block_attn_res_graph::BarFamilyCache::new()),
            fused_proj_cache: std::sync::Mutex::new(fused_proj_cache_map),
            empty_tensor_cache: std::sync::Mutex::new(HashMap::new()),
            charges: charges.share(),
        })
    }

    /// Hold the elastic `places - 1` streamed grouped-prefill `Crossing` +
    /// `Merged` buffers and the extra `places - prefill_bufs.len()` prefill
    /// `BarStepBuffers` at `prefill_rows`, charged to the prompt group's
    /// `GroupClass` `charges`. A failure leaves any previously held buffers
    /// untouched.
    pub(super) fn hold_group(
        &self,
        charges: &Charges,
        places: std::num::NonZeroUsize,
    ) -> Result<(), crate::resources::AllocationError> {
        let extra_step_bufs = if self.prefill_rows > 0 {
            places.get().saturating_sub(self.prefill_bufs.len())
        } else {
            0
        };
        let need_split = places.get() > 1
            && self.prefill_rows > 0
            && !self.prepared.split_shapes.is_empty();
        let next = if need_split || extra_step_bufs > 0 {
            let mut group = if need_split {
                super::block_attn_res_graph::allocate_bar_split_buffers(
                    charges,
                    &self.prepared.split_shapes,
                    self.prefill_rows,
                    places.get() - 1,
                )?
            } else {
                super::block_attn_res_graph::BarGroupSplitBuffers {
                    grouped: HashMap::new(),
                    merged: HashMap::new(),
                    step_bufs: Vec::new(),
                }
            };
            group.step_bufs.reserve(extra_step_bufs);
            for _ in 0..extra_step_bufs {
                group.step_bufs.push(
                    super::block_attn_res_graph::BarStepBuffers::allocate_checked(
                        charges,
                        &self.prepared.schedule,
                        self.prefill_rows,
                        self.prepared.hidden,
                    )?,
                );
            }
            Some(Arc::new(group))
        } else {
            None
        };
        *self
            .prefill_group_split
            .lock()
            .expect("bar prefill_group_split lock") = next;
        Ok(())
    }

    /// Detach the held elastic group split buffers so the caller can drop them
    /// asynchronously on `Releases`.
    pub(super) fn take_group(
        &self,
    ) -> Option<Arc<super::block_attn_res_graph::BarGroupSplitBuffers>> {
        self.prefill_group_split
            .lock()
            .expect("bar prefill_group_split lock")
            .take()
    }

    pub(super) fn constant_tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.prefill_bufs
            .iter()
            .flat_map(|b| b.tensors())
            .chain(self.prefill_floor_grouped.values().flat_map(|c| c.iter()))
            .chain(
                self.prefill_floor_merged
                    .values()
                    .flat_map(|(experts, inverse, table)| [experts, inverse, table]),
            )
            .chain(self.fused_proj_tensors.iter())
            .chain(self.decode_bufs.iter().flat_map(|b| b.tensors()))
    }

    pub(super) fn workspace_arena_bytes(&self) -> u64 {
        self.workspace_arena.bytes()
    }

    #[cfg(test)]
    pub(crate) fn from_weights(
        device: &Device,
        prepared: Arc<PreparedBlockAttnRes>,
        raw_weights: HashMap<WeightRole, Tensor>,
    ) -> Self {
        let weights = raw_weights
            .into_iter()
            .map(|(k, t)| (k, BoundWeight::plain(t)))
            .collect();
        let charges = Charges::tally(device);
        let workspace_arena =
            seismic::NativeExecutionArena::new(&charges, 0).expect("empty test arena");
        Self {
            prepared,
            weights,
            streamed_routed: BTreeMap::new(),
            _streamed_constants: Vec::new(),
            prefill_rows: 0,
            prefill_bufs: Vec::new(),
            prefill_floor_grouped: HashMap::new(),
            prefill_floor_merged: HashMap::new(),
            workspace_arena,
            decode_rows: 0,
            decode_bufs: Vec::new(),
            fused_proj_tensors: Vec::new(),
            prefill_group_split: std::sync::Mutex::new(None),
            families: std::sync::Mutex::new(super::block_attn_res_graph::BarFamilyCache::new()),
            fused_proj_cache: std::sync::Mutex::new(HashMap::new()),
            empty_tensor_cache: std::sync::Mutex::new(HashMap::new()),
            charges,
        }
    }

    #[cfg(test)]
    pub(crate) fn step_hidden(
        &self,
        decoder: &Decoder,
        _graph_workspace: Option<&mut NativeGraphFamilySlot>,
        layers: &mut [BlockAttnResLayerState],
        input: &BlockAttnResStepInput<'_>,
    ) -> Result<BlockAttnResStepOutput, String> {
        use super::block_attn_res_graph::{BarChainStep, queue_sealed_chain};
        let device = self.charges.device();
        let fam = self
            .prepared
            .minimal_family(&device, decoder.hidden, &BTreeMap::new())?;
        let mut dummy_slot = fam.new_slot(&self.charges, &[]).map_err(|e| e.to_string())?;
        let emb_w = self
            .weights
            .get(&WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Embedding,
            })
            .ok_or("missing Embedding weight")?;
        let m = input.tokens.len() as u64;
        let tok_pairs: Vec<i32> = input.tokens.iter().flat_map(|&t| [t, 0]).collect();
        let tok_t = i32_tensor(&self.charges, &[m, 2], &tok_pairs)?;
        let dir_t = i32_tensor(&self.charges, &[0, 1], &[])?;
        let emb_scale = match decoder.entry.scale {
            magnitude_family_contracts::EmbeddingScale::Unit => 1.0f32,
            magnitude_family_contracts::EmbeddingScale::SqrtHidden => (decoder.hidden as f32).sqrt(),
        };
        let empty_scale = f32_tensor(&self.charges, &[0], &[])?;
        let emb_table_scale = emb_w.scale.as_ref().unwrap_or(&empty_scale);
        let emb_rht_mode = crate::programs::native_target_graph::entry::embedding_rht_mode(
            decoder,
            emb_w.tensor.element(),
        );
        let rht_t = i32_tensor(&self.charges, &[0, emb_rht_mode], &[])?;
        let emb_out = self
            .prepared
            .embedding
            .call(
                &self.charges,
                embedding_rows::Args {
                    table: &emb_w.tensor,
                    tokens: &tok_t,
                    directory: &dir_t,
                    table_scale: emb_table_scale,
                    rht: &rht_t,
                    scale: emb_scale,
                    normalize: 0,
                    epsilon: 1e-6,
                },
            )
            .map_err(|e| e.to_string())?;
        let entry_hidden = if let (Some(EntryNorm::Rms { norm, .. }), Some(norm_k)) =
            (&decoder.entry.norm, &self.prepared.entry_norm)
        {
            let nw = self
                .weights
                .get(&WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::EntryNorm,
                })
                .ok_or("missing EntryNorm weight")?;
            let zero = f32_tensor(
                &self.charges,
                &[m, decoder.hidden],
                &vec![0.0f32; (m * decoder.hidden) as usize],
            )?;
            let out_rows = i32_tensor(&self.charges, &[m], &(0..m as i32).collect::<Vec<_>>())?;
            norm_k
                .call(
                    &self.charges,
                    post_norm_residual::Args {
                        residual: &zero,
                        projected: &emb_out.r1,
                        norm: &nw.tensor,
                        out_rows: &out_rows,
                        epsilon: norm.epsilon as f32,
                        scale: 1.0f32,
                    },
                )
                .map_err(|e| e.to_string())?
                .value
        } else {
            emb_out.r0
        };
        let tap_count = self.prepared.tap_points.len() as u64;
        let tap_buf = if !input.tap_points.is_empty() && tap_count > 0 {
            Some(
                Tensor::zeros(
                    &self.charges,
                    self.prepared.activation,
                    &[m, tap_count * decoder.hidden],
                )
                .map_err(|e| e.to_string())?,
            )
        } else {
            None
        };
        let mut history_reads: Vec<super::block_attn_res_graph::BarHistoryRead<'_>> = Vec::new();
        let mut history_read_for_layer: Vec<usize> = Vec::with_capacity(input.visible_per_layer.len());
        for vis in input.visible_per_layer {
            let vis_slice = vis.as_slice();
            if let Some(idx) = history_reads.iter().position(|prev| prev.visible == vis_slice) {
                history_read_for_layer.push(idx);
            } else {
                let idx = history_reads.len();
                history_reads.push(super::block_attn_res_graph::BarHistoryRead {
                    visible: vis_slice,
                    fresh: input.fresh,
                    destinations: input.destinations,
                });
                history_read_for_layer.push(idx);
            }
        }
        let mut step = BarChainStep {
            routed_slot: &mut dummy_slot,
            routed_slot_id: 0,
            layers: layers.to_vec(),
            entry_hidden,
            coordinates: input.coordinates,
            media_overlays: input
                .media_overlays
                .iter()
                .map(|&(s, e, d)| (s, e, d.to_vec()))
                .collect(),
            history_reads,
            history_read_for_layer,
            spans: input.spans,
            conv_segments: input.conv_segments,
            conv_stop: input.conv_stop,
            conv_prev_bank: input.conv_prev_bank,
            conv_prev_tape: input.conv_prev_tape,
            conv_next_bank: input.conv_next_bank,
            tap_buf: tap_buf.clone(),
            bank_run: None,
        };
        let mut seq = device.native_sequence(seismic::NativeQueue::Compute);
        let mut queued_parks = crate::experts::QueuedParks::default();
        let (exits, _retained, _cold_prep) = queue_sealed_chain(
            self,
            decoder,
            std::slice::from_mut(&mut step),
            None,
            &[],
            |action| match action {
                super::block_attn_res_graph::BarComputeAction::Queue { ready, register } => {
                    let outputs = ready.queue(&mut seq).map_err(|e| e.to_string())?;
                    register(&outputs, &mut queued_parks)?;
                    Ok(())
                }
                _ => Ok(()),
            },
        )
        .map_err(|e| e.to_string())?;
        let active_parks = queued_parks.activate();
        let completion = seq.submit().map_err(|e| e.to_string())?;
        active_parks.commit();
        completion.wait().map_err(|e| e.to_string())?;
        let mut taps = Vec::new();
        if let Some(tb) = tap_buf {
            let flat = read_f32(&tb)?;
            let h = decoder.hidden as usize;
            let tc = tap_count as usize;
            let mu = m as usize;
            for tp in input.tap_points {
                if let Some(idx) = self.prepared.tap_points.iter().position(|p| p == tp) {
                    let mut one = vec![0.0f32; mu * h];
                    for r in 0..mu {
                        let src = &flat[(r * tc + idx) * h..(r * tc + idx + 1) * h];
                        one[r * h..(r + 1) * h].copy_from_slice(src);
                    }
                    taps.push(f32_tensor(&self.charges, &[m, decoder.hidden], &one)?);
                }
            }
        }
        Ok(BlockAttnResStepOutput {
            exit_hidden: exits.into_iter().next().unwrap(),
            taps,
        })
    }

    #[cfg(test)]
    fn compute_logits(
        &self,
        device: &Device,
        decoder: &Decoder,
        exit_hidden: &Tensor,
    ) -> Result<Tensor, String> {
        let charges = Charges::tally(device);
        let m = exit_hidden.extents()[0];
        let h = decoder.hidden;
        let ExitNorm::BlockAttention { norm: out_norm, .. } = &decoder.exit.norm else {
            return Err("expected ExitNorm::BlockAttention".into());
        };
        let out_norm_w = self
            .weights
            .get(&WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::OutputNorm,
            })
            .ok_or("missing OutputNorm")?;
        let out_w = self
            .weights
            .get(&WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            })
            .ok_or("missing Output")?;
        let exit_normed = self.prepared.rms_norm_rows(
            &charges,
            exit_hidden,
            out_norm_w,
            m,
            h,
            out_norm.epsilon as f32,
        )?;
        let active_vocab = decoder.active_vocabulary();
        let active_out_w = if out_w.extents()[0] > active_vocab {
            let bytes = out_w.read_to_host().map_err(|e| e.to_string())?;
            let row_bytes = bytes.len() / out_w.extents()[0] as usize;
            BoundWeight {
                tensor: Tensor::from_host(
                    &charges,
                    out_w.element(),
                    &[active_vocab, h],
                    &bytes[..active_vocab as usize * row_bytes],
                )
                .map_err(|e| e.to_string())?,
                scale: out_w.scale.clone(),
                bound: out_w.bound.clone(),
            }
        } else {
            out_w.clone()
        };
        let mut logits = self
            .prepared
            .project(&charges, &exit_normed, &active_out_w, Element::f32())?;
        if let Some(cap) = decoder.exit.softcap {
            let cap = cap as f32;
            let vals: Vec<f32> = read_f32(&logits)?
                .into_iter()
                .map(|v| cap * (v / cap).tanh())
                .collect();
            logits = f32_tensor(&charges, &[m, active_vocab], &vals)?;
        }
        Ok(logits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_family_contracts::*;
    use magnitude_state::{KvCodec, ModelStateLayout};
    use seismic::BackendName;

    fn pattern(count: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..count)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
            })
            .collect()
    }

    fn bf16_round(v: f32) -> f32 {
        let bits = v.to_bits();
        let lsb = (bits >> 16) & 1;
        let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
        f32::from_bits(rounded)
    }

    fn bf16_tensor(charges: &Charges, shape: &[u64], values: &[f32]) -> Tensor {
        let bytes: Vec<u8> = values
            .iter()
            .flat_map(|&v| ((bf16_round(v).to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        Tensor::from_host(charges, Element::bf16(), shape, &bytes).unwrap()
    }

    fn make_synthetic_inkling2(looped: bool) -> (Decoder, HashMap<WeightRole, Vec<f32>>) {
        make_synthetic_inkling2_sized(looped, false)
    }

    fn make_synthetic_inkling2_sized(
        looped: bool,
        cuda_aligned: bool,
    ) -> (Decoder, HashMap<WeightRole, Vec<f32>>) {
        let hidden = if cuda_aligned { 64u64 } else { 32u64 };
        make_synthetic_inkling2_with(looped, hidden, 8, cuda_aligned)
    }

    fn make_synthetic_inkling2_with(
        looped: bool,
        hidden: u64,
        gate_rank: u64,
        cuda_aligned: bool,
    ) -> (Decoder, HashMap<WeightRole, Vec<f32>>) {
        let heads = 4u64;
        let kv_heads = 2u64;
        let head_dim = if cuda_aligned { 64u64 } else { 8u64 };
        let d_rel = if cuda_aligned { 16u64 } else { 4u64 };
        let swa_window = if cuda_aligned { 64u64 } else { 8u64 };
        let rel_extent = if cuda_aligned { 64u64 } else { 8u64 };
        let conv_k = 4u64;
        let experts = 4u64;
        let selected = 2u64;
        let inter = if cuda_aligned { 128u64 } else { 16u64 };
        let vocab_padded = if cuda_aligned { 64u64 } else { 24u64 };
        let vocab_unpadded = if cuda_aligned { 64u64 } else { 20u64 };
        let eps = 1e-6f64;
        let qk_clip = 22.627417f64;
        let rel_clip = 8.0f64;
        let block_size = 1u64;

        let mut host_weights: HashMap<WeightRole, Vec<f32>> = HashMap::new();
        let mut seed = 100u32;
        let mut add_w = |role: WeightRole, shape: &[u64], scale: f32, is_f32: bool| {
            seed += 1;
            let s = seed;
            let n: u64 = shape.iter().product();
            let mut vals = pattern(n as usize, s, scale);
            if !is_f32 {
                for v in &mut vals {
                    *v = bf16_round(*v);
                }
            }
            host_weights.insert(role, vals);
            WeightDescriptor::stored(format!("w_{s}"), shape.to_vec())
        };

        let emb_desc = add_w(
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Embedding,
            },
            &[vocab_padded, hidden],
            0.5,
            false,
        );
        let entry_norm_desc = add_w(
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::EntryNorm,
            },
            &[hidden],
            1.0,
            false,
        );
        let out_q_desc = add_w(
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::BlockAttentionQuery(BlockAttentionStream::Shared),
            },
            &[hidden],
            0.3,
            true,
        );
        let out_norm_desc = add_w(
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::OutputNorm,
            },
            &[hidden],
            1.0,
            false,
        );
        let out_desc = add_w(
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            },
            &[vocab_padded, hidden],
            0.25,
            false,
        );

        // Non-looped: 2 blocks (0 = local SWA, 1 = global).
        // Looped: 4 visits (0 = prelude local, 1 = core pass 0 global [SnapshotPrelude],
        //                   2 = core pass 1 global [ResetToPreludeAndBank + CrossPass],
        //                   3 = coda local).
        let n_blocks = if looped { 4 } else { 2 };
        let mut blocks = Vec::new();
        for b in 0..n_blocks {
            let is_global = if looped { b == 1 || b == 2 } else { b == 1 };
            let has_cross_pass = looped && b == 2;
            let transition = if looped && b == 1 {
                Some(BlockTransition::SnapshotPrelude)
            } else if looped && b == 2 {
                Some(BlockTransition::ResetToPreludeAndBank)
            } else {
                None
            };
            let s0 = WeightScope::TargetSublayer(SublayerIndex {
                block: b as u32,
                sublayer: 0,
            });
            let s1 = WeightScope::TargetSublayer(SublayerIndex {
                block: b as u32,
                sublayer: 1,
            });

            let attn_queries = if b == 0 {
                BlockAttentionQueries::Partial
            } else if !is_global {
                BlockAttentionQueries::Single(add_w(
                    WeightRole {
                        scope: s0,
                        kind: WeightKind::BlockAttentionQuery(BlockAttentionStream::Shared),
                    },
                    &[hidden],
                    0.3,
                    true,
                ))
            } else {
                BlockAttentionQueries::SplitQkv {
                    query: add_w(
                        WeightRole {
                            scope: s0,
                            kind: WeightKind::BlockAttentionQuery(BlockAttentionStream::Query),
                        },
                        &[hidden],
                        0.3,
                        true,
                    ),
                    key: add_w(
                        WeightRole {
                            scope: s0,
                            kind: WeightKind::BlockAttentionQuery(BlockAttentionStream::Key),
                        },
                        &[hidden],
                        0.3,
                        true,
                    ),
                    value: add_w(
                        WeightRole {
                            scope: s0,
                            kind: WeightKind::BlockAttentionQuery(BlockAttentionStream::Value),
                        },
                        &[hidden],
                        0.3,
                        true,
                    ),
                }
            };

            let make_cp = |add_w: &mut dyn FnMut(WeightRole, &[u64], f32, bool) -> WeightDescriptor,
                           scope: WeightScope,
                           stream: BlockAttentionStream| {
                CrossPassMessage {
                    query: add_w(
                        WeightRole {
                            scope,
                            kind: WeightKind::CrossPassQuery(stream),
                        },
                        &[hidden],
                        0.3,
                        true,
                    ),
                    controller: MessageController {
                        rank: gate_rank,
                        down: add_w(
                            WeightRole {
                                scope,
                                kind: WeightKind::MessageController {
                                    stream,
                                    part: magnitude_family_contracts::MessageControllerPart::Down,
                                },
                            },
                            &[gate_rank, 2 * hidden],
                            0.2,
                            false,
                        ),
                        gain: add_w(
                            WeightRole {
                                scope,
                                kind: WeightKind::MessageController {
                                    stream,
                                    part: magnitude_family_contracts::MessageControllerPart::Gain,
                                },
                            },
                            &[hidden, gate_rank],
                            0.2,
                            false,
                        ),
                        forget: add_w(
                            WeightRole {
                                scope,
                                kind: WeightKind::MessageController {
                                    stream,
                                    part: magnitude_family_contracts::MessageControllerPart::Forget,
                                },
                            },
                            &[hidden, gate_rank],
                            0.2,
                            false,
                        ),
                    },
                }
            };

            let attn_cross_pass = if has_cross_pass {
                CrossPassInput::SplitQkv {
                    query: Box::new(make_cp(&mut add_w, s0, BlockAttentionStream::Query)),
                    key: Box::new(make_cp(&mut add_w, s0, BlockAttentionStream::Key)),
                    value: Box::new(make_cp(&mut add_w, s0, BlockAttentionStream::Value)),
                }
            } else {
                CrossPassInput::None
            };

            let attn_norm = if !is_global {
                BlockAttentionNorm::Shared(RmsNorm {
                    weight: add_w(
                        WeightRole {
                            scope: s0,
                            kind: WeightKind::InputNorm,
                        },
                        &[hidden],
                        1.0,
                        false,
                    ),
                    epsilon: eps,
                })
            } else {
                BlockAttentionNorm::SplitQkv {
                    query: RmsNorm {
                        weight: add_w(
                            WeightRole {
                                scope: s0,
                                kind: WeightKind::BlockAttentionInputNorm(
                                    BlockAttentionStream::Query,
                                ),
                            },
                            &[hidden],
                            1.0,
                            false,
                        ),
                        epsilon: eps,
                    },
                    key: RmsNorm {
                        weight: add_w(
                            WeightRole {
                                scope: s0,
                                kind: WeightKind::BlockAttentionInputNorm(
                                    BlockAttentionStream::Key,
                                ),
                            },
                            &[hidden],
                            1.0,
                            false,
                        ),
                        epsilon: eps,
                    },
                    value: RmsNorm {
                        weight: add_w(
                            WeightRole {
                                scope: s0,
                                kind: WeightKind::BlockAttentionInputNorm(
                                    BlockAttentionStream::Value,
                                ),
                            },
                            &[hidden],
                            1.0,
                            false,
                        ),
                        epsilon: eps,
                    },
                }
            };

            let q_rows = heads * head_dim;
            let kv_rows = kv_heads * head_dim;
            let wq = add_w(
                WeightRole {
                    scope: s0,
                    kind: WeightKind::Query,
                },
                &[q_rows, hidden],
                0.25,
                false,
            );
            let wk = add_w(
                WeightRole {
                    scope: s0,
                    kind: WeightKind::Key,
                },
                &[kv_rows, hidden],
                0.25,
                false,
            );
            let wv = add_w(
                WeightRole {
                    scope: s0,
                    kind: WeightKind::Value,
                },
                &[kv_rows, hidden],
                0.25,
                false,
            );
            let wo = add_w(
                WeightRole {
                    scope: s0,
                    kind: WeightKind::AttentionOutput,
                },
                &[hidden, q_rows],
                0.25,
                false,
            );
            let wgate = add_w(
                WeightRole {
                    scope: s0,
                    kind: WeightKind::AttentionGate,
                },
                &[q_rows, hidden],
                0.25,
                false,
            );
            let q_clip_w = add_w(
                WeightRole {
                    scope: s0,
                    kind: WeightKind::QueryNorm,
                },
                &[heads, head_dim],
                1.0,
                true,
            );
            let wsink = add_w(
                WeightRole {
                    scope: s0,
                    kind: WeightKind::AttentionSinks,
                },
                &[heads, hidden],
                0.2,
                false,
            );
            let wr = add_w(
                WeightRole {
                    scope: s0,
                    kind: WeightKind::RelativeQuery,
                },
                &[heads * d_rel, hidden],
                0.25,
                false,
            );
            let wr_clip = add_w(
                WeightRole {
                    scope: s0,
                    kind: WeightKind::RelativeQueryNorm,
                },
                &[heads, d_rel],
                1.0,
                true,
            );
            let wr_bias = add_w(
                WeightRole {
                    scope: s0,
                    kind: WeightKind::RelativeBiasProjection,
                },
                &[rel_extent, d_rel],
                0.2,
                false,
            );

            let (k_dyn, v_dyn, kv_scale) = if is_global {
                (
                    Some(DynamicConvTap {
                        proj: add_w(
                            WeightRole {
                                scope: s0,
                                kind: WeightKind::KeyShortConvDynamic,
                            },
                            &[kv_heads * conv_k, hidden],
                            0.2,
                            false,
                        ),
                        heads: kv_heads,
                    }),
                    Some(DynamicConvTap {
                        proj: add_w(
                            WeightRole {
                                scope: s0,
                                kind: WeightKind::ValueShortConvDynamic,
                            },
                            &[kv_heads * conv_k, hidden],
                            0.2,
                            false,
                        ),
                        heads: kv_heads,
                    }),
                    1.0 / ((2 * conv_k + 1) as f64).sqrt(),
                )
            } else {
                (None, None, 1.0 / ((conv_k + 1) as f64).sqrt())
            };

            let k_conv = CausalShortConv {
                kernel_size: conv_k,
                weight: add_w(
                    WeightRole {
                        scope: s0,
                        kind: WeightKind::KeyShortConv,
                    },
                    &[kv_rows, conv_k],
                    0.3,
                    true,
                ),
                dynamic: k_dyn,
                residual_scale: kv_scale,
            };
            let v_conv = CausalShortConv {
                kernel_size: conv_k,
                weight: add_w(
                    WeightRole {
                        scope: s0,
                        kind: WeightKind::ValueShortConv,
                    },
                    &[kv_rows, conv_k],
                    0.3,
                    true,
                ),
                dynamic: v_dyn,
                residual_scale: kv_scale,
            };
            let attn_post_conv = CausalShortConv {
                kernel_size: conv_k,
                weight: add_w(
                    WeightRole {
                        scope: s0,
                        kind: WeightKind::PostShortConv,
                    },
                    &[hidden, conv_k],
                    0.3,
                    true,
                ),
                dynamic: None,
                residual_scale: 1.0 / ((conv_k + 1) as f64).sqrt(),
            };

            let attention = Attention {
                heads,
                kv_heads,
                width: head_dim,
                query: QueryProjection::Full(wq),
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::Separate {
                    weight: wgate,
                    function: GateFunction::Sigmoid,
                    granularity: GateGranularity::Element,
                },
                query_norm: HeadNorm::L2Clip {
                    threshold: qk_clip,
                    epsilon: 1e-6,
                    scale: Some(q_clip_w),
                },
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: wk,
                        value: ValueSource::Projected(wv),
                        key_conv: Some(k_conv),
                        value_conv: Some(v_conv),
                        key_norm: HeadNorm::L2Clip {
                            threshold: qk_clip,
                            epsilon: 1e-6,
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
                    extent: rel_extent,
                    query_proj: wr,
                    rel_clip: HeadNorm::L2Clip {
                        threshold: rel_clip,
                        epsilon: 1e-6,
                        scale: Some(wr_clip),
                    },
                    bias_proj: wr_bias,
                }),
                log_scale: if is_global {
                    Some(LogScale {
                        floor: 2,
                        alpha: 0.1,
                    })
                } else {
                    None
                },
                scale: 1.0 / (head_dim as f64).sqrt(),
                media_rows: MediaRowAttention::Causal,
                sinks: AttentionSinks::Dynamic(wsink),
                output: OutputProjection::Full(wo),
            };

            // FFN sublayer (MoE with SITU)
            let ffn_q = add_w(
                WeightRole {
                    scope: s1,
                    kind: WeightKind::BlockAttentionQuery(BlockAttentionStream::Shared),
                },
                &[hidden],
                0.3,
                true,
            );
            let ffn_cp = if has_cross_pass {
                CrossPassInput::Single(Box::new(make_cp(
                    &mut add_w,
                    s1,
                    BlockAttentionStream::Shared,
                )))
            } else {
                CrossPassInput::None
            };
            let ffn_norm = RmsNorm {
                weight: add_w(
                    WeightRole {
                        scope: s1,
                        kind: WeightKind::InputNorm,
                    },
                    &[hidden],
                    1.0,
                    false,
                ),
                epsilon: eps,
            };
            let router_w = add_w(
                WeightRole {
                    scope: s1,
                    kind: WeightKind::Router,
                },
                &[experts, hidden],
                0.25,
                false,
            );
            let router_b = add_w(
                WeightRole {
                    scope: s1,
                    kind: WeightKind::RouterSelectionBias,
                },
                &[experts],
                0.1,
                true,
            );
            let eg = add_w(
                WeightRole {
                    scope: s1,
                    kind: WeightKind::ExpertGate,
                },
                &[experts, inter, hidden],
                0.25,
                false,
            );
            let eu = add_w(
                WeightRole {
                    scope: s1,
                    kind: WeightKind::ExpertUp,
                },
                &[experts, inter, hidden],
                0.25,
                false,
            );
            let ed = add_w(
                WeightRole {
                    scope: s1,
                    kind: WeightKind::ExpertDown,
                },
                &[experts, hidden, inter],
                0.25,
                false,
            );
            let ffn_post_conv = CausalShortConv {
                kernel_size: conv_k,
                weight: add_w(
                    WeightRole {
                        scope: s1,
                        kind: WeightKind::PostShortConv,
                    },
                    &[hidden, conv_k],
                    0.3,
                    true,
                ),
                dynamic: None,
                residual_scale: 1.0 / ((conv_k + 1) as f64).sqrt(),
            };

            let routed = RoutedFfn {
                experts,
                selected,
                intermediate: inter,
                routed_input: None,
                router: Router {
                    weight: router_w,
                    input: RouterInput::Operator,
                    score: ScoreFunction::Sigmoid,
                    selection: ExpertSelection::TopK {
                        bias: Some(router_b),
                        bias_space: magnitude_family_contracts::RouterBiasSpace::Score,
                    },
                    media_bias: None,
                    normalization: RouteNormalization::SumPlusEpsilon(1e-20),
                    scale: 8.0,
                },
                expert_up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: Some(GluLimit::softcap(4.0, 25.0).unwrap()),
                    gate: eg,
                    up: eu,
                },
                expert_down: ed,
                expert_scale: None,
                expert_output_norm: None,
                input_basis: None,
                latent: None,
                shared: None,
            };

            blocks.push(Block {
                transition,
                sublayers: vec![
                    Sublayer {
                        input: InputNorm::BlockAttention(BlockAttentionInput {
                            queries: attn_queries,
                            cross_pass: attn_cross_pass,
                            norm: attn_norm,
                        }),
                        op: Operator::Attention(Box::new(attention)),
                        post_conv: Some(attn_post_conv),
                        output: OutputForm::BlockCommit,
                    },
                    Sublayer {
                        input: InputNorm::BlockAttention(BlockAttentionInput {
                            queries: BlockAttentionQueries::Single(ffn_q),
                            cross_pass: ffn_cp,
                            norm: BlockAttentionNorm::Shared(ffn_norm),
                        }),
                        op: Operator::RoutedFfn(Box::new(routed)),
                        post_conv: Some(ffn_post_conv),
                        output: OutputForm::Residual,
                    },
                ],
            });
        }

        let decoder = Decoder {
            activation_dtype: ActivationDType::BF16,
            hidden,
            vocabulary: vocab_padded,
            context_limit: 64,
            residual: ResidualForm::BlockAttention {
                block_size,
                normalize_values: true,
                norm_epsilon: eps,
            },
            entry: EntryForm {
                embedding: emb_desc,
                scale: EmbeddingScale::Unit,
                norm: Some(EntryNorm::Rms {
                    norm: RmsNorm {
                        weight: entry_norm_desc,
                        epsilon: eps,
                    },
                    text_only: true,
                }),
                per_layer: None,
            },
            blocks,
            exit: ExitForm {
                norm: ExitNorm::BlockAttention {
                    query: out_q_desc,
                    norm: RmsNorm {
                        weight: out_norm_desc,
                        epsilon: eps,
                    },
                },
                output: out_desc,
                softcap: Some(30.0),
                unpadded_vocabulary: Some(vocab_unpadded),
            },
            input_basis: None,
        };
        decoder.validate(1).expect("synthetic inkling2 decoder validates");
        (decoder, host_weights)
    }

    fn upload_weights(
        device: &Device,
        decoder: &Decoder,
        host: &HashMap<WeightRole, Vec<f32>>,
    ) -> HashMap<WeightRole, Tensor> {
        let charges = Charges::tally(device);
        let mut all_descs: HashMap<WeightRole, WeightDescriptor> = HashMap::new();
        all_descs.insert(
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Embedding,
            },
            decoder.entry.embedding.clone(),
        );
        if let Some(EntryNorm::Rms { norm, .. }) = &decoder.entry.norm {
            all_descs.insert(
                WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::EntryNorm,
                },
                norm.weight.clone(),
            );
        }
        for (role, desc) in operators::decoder_weights(decoder) {
            all_descs.insert(role, desc.clone());
        }
        for (role, desc) in operators::exit_weights(decoder) {
            all_descs.insert(role, desc.clone());
        }
        all_descs.insert(
            WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            },
            operators::exit_output_descriptor(decoder)
                .unwrap()
                .into_owned(),
        );

        let mut gpu = HashMap::new();
        for (role, desc) in all_descs {
            let vals = host.get(&role).unwrap_or_else(|| panic!("missing host {role:?}"));
            let n = desc.shape.iter().product::<u64>() as usize;
            let vals = &vals[..n];
            let is_f32 = operators::is_fixed_dense_weight(role.kind, &desc);
            let tensor = if is_f32 {
                f32_tensor(&charges, &desc.shape, vals).unwrap()
            } else {
                bf16_tensor(&charges, &desc.shape, vals)
            };
            gpu.insert(role, tensor);
        }
        gpu
    }

    fn alloc_layers(
        device: &Device,
        decoder: &Decoder,
    ) -> (Vec<seismic::SlabTensor>, Vec<BlockAttnResLayerState>) {
        let charges = Charges::tally(device);
        let t_cap = 16u64;
        let banks = 4u64;
        let pool = seismic::Pool::open(
            &seismic::PoolCharges::one(&charges),
            seismic::Contract::DeviceOnly,
            1 << 20,
            64 << 20,
        )
        .unwrap();
        let mut slabs = Vec::new();
        let layers = decoder
            .blocks
            .iter()
            .map(|block| {
                let Operator::Attention(attn) = &block.sublayers[0].op else {
                    unreachable!()
                };
                let kv_dim = attn.kv_heads * attn.width;
                let kv_regions = [
                    seismic::SlabRegion {
                        element: Element::bf16(),
                        row_shape: vec![attn.kv_heads, attn.width],
                    },
                    seismic::SlabRegion {
                        element: Element::bf16(),
                        row_shape: vec![attn.kv_heads, attn.width],
                    },
                ];
                let kv_slab =
                    seismic::SlabTensor::in_pool(&charges, &pool, t_cap, t_cap, &kv_regions)
                        .unwrap();
                kv_slab.add_slab(seismic::SlabFill::Zeroed).unwrap();
                let history_key = kv_slab.logical_region(0).unwrap();
                let history_value = kv_slab.logical_region(1).unwrap();
                slabs.push(kv_slab);

                let conv_regions = [
                    seismic::SlabRegion {
                        element: Element::f32(),
                        row_shape: vec![4, kv_dim],
                    },
                    seismic::SlabRegion {
                        element: Element::f32(),
                        row_shape: vec![4, kv_dim],
                    },
                    seismic::SlabRegion {
                        element: Element::f32(),
                        row_shape: vec![4, decoder.hidden],
                    },
                    seismic::SlabRegion {
                        element: Element::f32(),
                        row_shape: vec![4, decoder.hidden],
                    },
                ];
                let conv_slab =
                    seismic::SlabTensor::in_pool(&charges, &pool, banks, banks, &conv_regions)
                        .unwrap();
                conv_slab.add_slab(seismic::SlabFill::Zeroed).unwrap();
                let key_conv_window = Some(conv_slab.logical_region(0).unwrap());
                let value_conv_window = Some(conv_slab.logical_region(1).unwrap());
                let attn_post_conv_window = Some(conv_slab.logical_region(2).unwrap());
                let ffn_post_conv_window = Some(conv_slab.logical_region(3).unwrap());
                slabs.push(conv_slab);

                BlockAttnResLayerState {
                    history_key,
                    history_value,
                    key_conv_window,
                    value_conv_window,
                    attn_post_conv_window,
                    ffn_post_conv_window,
                    slab_rows: t_cap as u32,
                    slab_banks: banks as u32,
                }
            })
            .collect();
        (slabs, layers)
    }

    #[test]
    fn inkling2_non_looped_and_looped_forward_end_to_end() {
        let catalog = seismic::Devices::discover(&[]).expect("devices discover");
        let mut cpu_ref_logits: HashMap<(bool, &'static str), Vec<f32>> = HashMap::new();
        for backend in [BackendName::Cpu, BackendName::Metal] {
            let Ok(device) = crate::test_support::open_backend(&catalog, backend) else {
                continue;
            };
            for looped in [false, true] {
                let (decoder, host_w) = make_synthetic_inkling2(looped);

                // Verify state layout derives KV dense history + 4 ConvWindow arenas per block!
                let layout = ModelStateLayout::derive(&decoder, &[], KvCodec::Dense, 1)
                    .expect("state layout derives");
                assert_eq!(
                    layout.target_recurrent.len(),
                    decoder.blocks.len() * 4,
                    "4 CausalShortConv windows per logical visit (looped={looped})"
                );

                // Verify static schedule.
                let plan = BlockAttnResPlan::of(&decoder).expect("schedule builds");
                if looped {
                    assert_eq!(plan.max_bank, 1);
                    assert_eq!(plan.blocks[1].transition, Some(BlockTransition::SnapshotPrelude));
                    assert_eq!(
                        plan.blocks[2].transition,
                        Some(BlockTransition::ResetToPreludeAndBank)
                    );
                } else {
                    assert_eq!(plan.max_bank, 0);
                    assert_eq!(plan.final_sources, 3);
                }

                let gpu_w = upload_weights(&device, &decoder, &host_w);
                let prepared = Arc::new(
                    PreparedBlockAttnRes::prepare_from_weights(
                        &device,
                        &decoder,
                        &gpu_w,
                        vec![
                            TapPoint::Sublayer(SublayerIndex {
                                block: 1,
                                sublayer: 0,
                            }),
                            TapPoint::Exit,
                        ],
                    )
                    .expect("PreparedBlockAttnRes prepares"),
                );
                let bound = BoundBlockAttnRes::from_weights(&device, prepared, gpu_w);
                let (_slabs, mut layers) = alloc_layers(&device, &decoder);

                let assert_exit_tap_matches_rms_norm =
                    |label: &str, exit_hidden: &Tensor, exit_tap: &Tensor| {
                        let ExitNorm::BlockAttention { norm: out_norm, .. } = &decoder.exit.norm
                        else {
                            panic!("expected ExitNorm::BlockAttention");
                        };
                        let out_norm_w = bound
                            .weights
                            .get(&WeightRole {
                                scope: WeightScope::Target,
                                kind: WeightKind::OutputNorm,
                            })
                            .expect("missing OutputNorm");
                        let hidden_vals = read_f32(exit_hidden).unwrap();
                        let tap_vals = read_f32(exit_tap).unwrap();
                        let norm_vals = read_f32(&out_norm_w.tensor).unwrap();
                        let h = decoder.hidden as usize;
                        assert_eq!(hidden_vals.len(), tap_vals.len());
                        assert_eq!(norm_vals.len(), h);
                        let eps = out_norm.epsilon as f32;
                        for (row_idx, (h_row, t_row)) in hidden_vals
                            .chunks_exact(h)
                            .zip(tap_vals.chunks_exact(h))
                            .enumerate()
                        {
                            let mean_sq =
                                h_row.iter().map(|&v| v * v).sum::<f32>() / (h as f32);
                            let inv_rms = 1.0f32 / (mean_sq + eps).sqrt();
                            for c in 0..h {
                                let expected = h_row[c] * inv_rms * norm_vals[c];
                                let err = (t_row[c] - expected).abs();
                                let tol = 1e-2 * expected.abs().max(1.0);
                                assert!(
                                    err <= tol,
                                    "{label} ({backend:?}, looped={looped}) row {row_idx} col {c}: \
                                     tap={} expected={} err={err} tol={tol}",
                                    t_row[c],
                                    expected
                                );
                            }
                        }
                    };

                // Step 1: 3-token prefill (with 1 media overlay on token 1 bypassing EntryNorm)
                let media_row = pattern(decoder.hidden as usize, 999, 0.4);
                let vis_prefill: Vec<Vec<i32>> = vec![vec![0, 0, 0, 0, 0, 0]; decoder.blocks.len()];
                let prefill_out = bound
                    .step_hidden(
                        &decoder,
                        None,
                        &mut layers,
                        &BlockAttnResStepInput {
                            tokens: &[1, 2, 3],
                            coordinates: &[0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0],
                            media_overlays: &[(1, 2, &media_row)],
                            visible_per_layer: &vis_prefill,
                            spans: 1,
                            fresh: &[0, 1, 0, 2, 0, 3],
                            destinations: &[0, 1, 2],
                            conv_segments: &[0, 3, 3, 3],
                            conv_stop: &[3],
                            conv_prev_bank: &[0],
                            conv_prev_tape: &[0],
                            conv_next_bank: &[1],
                            tap_points: &[
                                TapPoint::Sublayer(SublayerIndex {
                                    block: 1,
                                    sublayer: 0,
                                }),
                                TapPoint::Exit,
                            ],
                            bank_run: None,
                        },
                    )
                    .expect("prefill step succeeds");
                let prefill_logits_t = bound
                    .compute_logits(&device, &decoder, &prefill_out.exit_hidden)
                    .expect("prefill logits");
                let prefill_logits = read_f32(&prefill_logits_t).unwrap();
                assert_eq!(
                    prefill_logits.len(),
                    3 * decoder.active_vocabulary() as usize,
                    "logits sliced to unpadded_vocabulary"
                );
                assert!(
                    prefill_logits.iter().all(|v| v.is_finite() && v.abs() <= 30.001),
                    "all logits finite and within softcap=30 ({backend:?}, looped={looped})"
                );
                assert_eq!(prefill_out.taps.len(), 2);
                assert_exit_tap_matches_rms_norm(
                    "prefill exit tap",
                    &prefill_out.exit_hidden,
                    &prefill_out.taps[1],
                );

                // Step 2: 1-token decode attending KV [0..3] + fresh [0..1], continuing conv bank 1 -> 2
                let vis_decode: Vec<Vec<i32>> = vec![vec![0, 3]; decoder.blocks.len()];
                let decode_out = bound
                    .step_hidden(
                        &decoder,
                        None,
                        &mut layers,
                        &BlockAttnResStepInput {
                            tokens: &[4],
                            coordinates: &[3, 0, 0, 0],
                            media_overlays: &[],
                            visible_per_layer: &vis_decode,
                            spans: 1,
                            fresh: &[0, 1],
                            destinations: &[3],
                            conv_segments: &[0, 1, 1, 1],
                            conv_stop: &[1],
                            conv_prev_bank: &[1],
                            conv_prev_tape: &[0],
                            conv_next_bank: &[2],
                            tap_points: &[TapPoint::Exit],
                            bank_run: None,
                        },
                    )
                    .expect("decode step succeeds");
                let decode_logits_t = bound
                    .compute_logits(&device, &decoder, &decode_out.exit_hidden)
                    .expect("decode logits");
                let decode_logits = read_f32(&decode_logits_t).unwrap();
                assert_eq!(decode_logits.len(), decoder.active_vocabulary() as usize);
                assert!(
                    decode_logits.iter().all(|v| v.is_finite() && v.abs() <= 30.001),
                    "decode logits finite and within softcap=30 ({backend:?}, looped={looped})"
                );
                assert_eq!(decode_out.taps.len(), 1);
                assert_exit_tap_matches_rms_norm(
                    "decode exit tap",
                    &decode_out.exit_hidden,
                    &decode_out.taps[0],
                );
                // Step 3: 16-row prefill (10 real tokens + 6 padded rows) to exercise M > VERIFY_ROWS
                // (`attention_rel_bias_prefill`, `routed_select_select`, padded row handling).
                let m16_tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 0, 0, 0, 0, 0, 0];
                let mut m16_coords = Vec::with_capacity(16 * 4);
                let mut m16_fresh = Vec::with_capacity(16 * 2);
                let mut m16_dest = Vec::with_capacity(16);
                for r in 0..16i32 {
                    m16_coords.extend_from_slice(&[r.min(9), 0, 0, 0]);
                    if r < 10 {
                        m16_fresh.extend_from_slice(&[0, r + 1]);
                        m16_dest.push(4 + r);
                    } else {
                        m16_fresh.extend_from_slice(&[0, 0]);
                        m16_dest.push(-1);
                    }
                }
                let vis_m16: Vec<Vec<i32>> = vec![vec![0; 16 * 2]; decoder.blocks.len()];
                let m16_out = bound
                    .step_hidden(
                        &decoder,
                        None,
                        &mut layers,
                        &BlockAttnResStepInput {
                            tokens: &m16_tokens,
                            coordinates: &m16_coords,
                            media_overlays: &[],
                            visible_per_layer: &vis_m16,
                            spans: 1,
                            fresh: &m16_fresh,
                            destinations: &m16_dest,
                            conv_segments: &[0, 10, 10, 10],
                            conv_stop: &[10],
                            conv_prev_bank: &[0],
                            conv_prev_tape: &[0],
                            conv_next_bank: &[3],
                            tap_points: &[TapPoint::Exit],
                            bank_run: None,
                        },
                    )
                    .expect("16-row prefill succeeds");
                let m16_logits_t = bound
                    .compute_logits(&device, &decoder, &m16_out.exit_hidden)
                    .expect("m16 logits");
                let m16_logits = read_f32(&m16_logits_t).unwrap();
                assert!(
                    m16_logits.iter().all(|v| v.is_finite() && v.abs() <= 30.001),
                    "16-row prefill logits finite ({backend:?}, looped={looped})"
                );
                assert_eq!(m16_out.taps.len(), 1);
                assert_exit_tap_matches_rms_norm(
                    "m16 exit tap",
                    &m16_out.exit_hidden,
                    &m16_out.taps[0],
                );

                // Step 4: 8-row verify (`M = 8`) with rolling-state rollback to conv bank 1
                // and partial stop=4 (exercises multi-row verify + direct-slot conv + rollback).
                let m8_tokens = [4, 5, 6, 7, 8, 9, 10, 11];
                let mut m8_coords = Vec::with_capacity(8 * 4);
                let mut m8_fresh = Vec::with_capacity(8 * 2);
                let mut m8_dest = Vec::with_capacity(8);
                for r in 0..8i32 {
                    m8_coords.extend_from_slice(&[3 + r, 0, 0, 0]);
                    m8_fresh.extend_from_slice(&[0, r + 1]);
                    m8_dest.push(3 + r);
                }
                let vis_m8: Vec<Vec<i32>> =
                    vec![(0..8).flat_map(|_| [0i32, 3]).collect(); decoder.blocks.len()];
                let m8_out = bound
                    .step_hidden(
                        &decoder,
                        None,
                        &mut layers,
                        &BlockAttnResStepInput {
                            tokens: &m8_tokens,
                            coordinates: &m8_coords,
                            media_overlays: &[],
                            visible_per_layer: &vis_m8,
                            spans: 1,
                            fresh: &m8_fresh,
                            destinations: &m8_dest,
                            conv_segments: &[0, 8, 8, 8],
                            conv_stop: &[4],
                            conv_prev_bank: &[1],
                            conv_prev_tape: &[0],
                            conv_next_bank: &[2],
                            tap_points: &[TapPoint::Exit],
                            bank_run: None,
                        },
                    )
                    .expect("8-row verify succeeds");
                let m8_logits_t = bound
                    .compute_logits(&device, &decoder, &m8_out.exit_hidden)
                    .expect("m8 logits");
                let m8_logits = read_f32(&m8_logits_t).unwrap();
                assert!(
                    m8_logits.iter().all(|v| v.is_finite() && v.abs() <= 30.001),
                    "8-row verify logits finite ({backend:?}, looped={looped})"
                );
                assert_eq!(m8_out.taps.len(), 1);
                assert_exit_tap_matches_rms_norm(
                    "m8 exit tap",
                    &m8_out.exit_hidden,
                    &m8_out.taps[0],
                );

                // Cross-backend CPU vs Metal parity across all 4 step classes.
                for (label, logits) in [
                    ("prefill3", &prefill_logits),
                    ("decode1", &decode_logits),
                    ("prefill16", &m16_logits),
                    ("verify8", &m8_logits),
                ] {
                    if backend == BackendName::Cpu {
                        cpu_ref_logits.insert((looped, label), logits.clone());
                    } else if let Some(expected) = cpu_ref_logits.get(&(looped, label)) {
                        assert_eq!(logits.len(), expected.len());
                        for (idx, (&got, &exp)) in logits.iter().zip(expected.iter()).enumerate() {
                            let err = (got - exp).abs();
                            let tol = 5e-2 * exp.abs().max(1.0);
                            assert!(
                                err <= tol,
                                "CPU vs {backend:?} parity mismatch on {label} (looped={looped}) \
                                 idx={idx}: got={got} exp={exp} err={err} tol={tol}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// Proves that `PreparedBlockAttnRes` carries an admitted tuned
    /// `attention_rel_bias` specialization into its served kernel (rather than
    /// bypassing the tuner with `prepare_kernel(..., &[])`), and falls back to
    /// the canonical default when no choice is admitted.
    #[test]
    fn prepared_block_attn_res_carries_admitted_attention_rel_bias_choice() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let backend = if crate::test_support::available(&catalog, BackendName::Cuda) {
            BackendName::Cuda
        } else {
            BackendName::Cpu
        };
        let device = crate::test_support::open_backend(&catalog, backend)
            .expect("available backend opens");
        let (decoder, host_w) = make_synthetic_inkling2_sized(false, true);
        let weights = upload_weights(&device, &decoder, &host_w);
        let activation = Element::dense(crate::planning::activation_dtype(decoder.activation_dtype));
        let meta = |role: WeightRole| -> Result<WeightMeta, String> {
            weights
                .get(&role)
                .map(|t| {
                    let (n, k) = match t.extents() {
                        [rows, cols] => (*rows, *cols),
                        [_, rows, cols] => (*rows, *cols),
                        [len] => (*len, 1),
                        _ => (0, 0),
                    };
                    WeightMeta {
                        element: t.element(),
                        n,
                        k,
                        scale_extent: 0,
                        bound_extent: 0,
                    }
                })
                .ok_or_else(|| format!("missing weight {role:?}"))
        };

        let entry =
            attention_rel_bias::native_entry_with(attention_rel_bias::Elements { A: activation });
        // 1. Admitted tuner choice (ACC_F16=1 on CUDA; canonical on CPU) is carried into served kernel.
        let admitted_spec = if backend == BackendName::Cuda {
            NativeSpecialization::new().with_param("ACC_F16", 1)
        } else {
            NativeSpecialization::new()
        };
        let admitted_kernel = entry
            .prepare(&device, &admitted_spec)
            .expect("admitted attention_rel_bias prepares");
        let expected_admitted_spec = admitted_kernel.specialization().clone();
        if backend == BackendName::Cuda {
            assert_eq!(
                expected_admitted_spec.params().get("ACC_F16"),
                Some(&1),
                "CUDA admitted specialization must bind ACC_F16=1"
            );
        }
        let prepared_admitted = PreparedBlockAttnRes::prepare_with(
            &device,
            crate::programs::graph::PrefillSubmission::Graphed,
            PreparedBlockAttnRes::test_limits(),
            &decoder,
            &meta,
            BTreeMap::new(),
            vec![],
            Some(admitted_kernel),
            None,
            None,
            false,
        )
        .expect("prepare_with carries admitted kernel");
        assert_eq!(
            prepared_admitted.attention_rel_bias.specialization(),
            &expected_admitted_spec,
            "served attention_rel_bias must retain the admitted tuner specialization"
        );

        // 2. Canonical fallback when no choice is admitted (test-only `None` path).
        let canonical_spec = entry
            .default_specialization(&device, &NativeSpecialization::new())
            .expect("default specialization resolves")
            .expect("attention_rel_bias has a default specialization");
        let prepared_default = PreparedBlockAttnRes::prepare_with(
            &device,
            crate::programs::graph::PrefillSubmission::Graphed,
            PreparedBlockAttnRes::test_limits(),
            &decoder,
            &meta,
            BTreeMap::new(),
            vec![],
            None,
            None,
            None,
            false,
        )
        .expect("prepare_with falls back to canonical default");
        assert_eq!(
            prepared_default.attention_rel_bias.specialization(),
            &canonical_spec,
            "canonical fallback must match the entry's declared default specialization"
        );
    }

    /// Proves that `PreparedBlockAttnRes` consumes attested ranged `project_rows`
    /// and `project_segments` specializations (e.g. `INT8=0` for decode/verify
    /// `M <= 16` and `INT8=1` for prefill `M >= 17` on CUDA), dispatches each
    /// row count `M` to its admitted range via `for_static_rows(M)`, and rejects
    /// missing attested kernels in production rather than silently bypassing the
    /// tuner.
    #[test]
    fn prepared_block_attn_res_carries_admitted_ranged_projections() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let backend = if crate::test_support::available(&catalog, BackendName::Cuda) {
            BackendName::Cuda
        } else {
            BackendName::Cpu
        };
        let device = crate::test_support::open_backend(&catalog, backend)
            .expect("available backend opens");
        let (decoder, host_w) = make_synthetic_inkling2_sized(false, true);
        let weights = upload_weights(&device, &decoder, &host_w);
        let meta = |role: WeightRole| -> Result<WeightMeta, String> {
            weights
                .get(&role)
                .map(|t| {
                    let (n, k) = match t.extents() {
                        [rows, cols] => (*rows, *cols),
                        [_, rows, cols] => (*rows, *cols),
                        [len] => (*len, 1),
                        _ => (0, 0),
                    };
                    WeightMeta {
                        element: t.element(),
                        n,
                        k,
                        scale_extent: 0,
                        bound_extent: 0,
                    }
                })
                .ok_or_else(|| format!("missing weight {role:?}"))
        };

        // 1. Seed baseline canonical maps from test-only path, then replace a
        //    representative `project_rows` (AttentionOutput) and `project_segments`
        //    (`Q + Gate + RelQuery`) entry with a two-range specialization
        //    (`1..17` vs `17..u64::MAX`).
        let baseline = PreparedBlockAttnRes::prepare_with(
            &device,
            crate::programs::graph::PrefillSubmission::Graphed,
            PreparedBlockAttnRes::test_limits(),
            &decoder,
            &meta,
            BTreeMap::new(),
            vec![],
            None,
            None,
            None,
            false,
        )
        .expect("baseline prepares");
        let mut attested_projects = baseline.projects.clone();
        let mut attested_segments = baseline.project_segments.clone();

        let (pr_key, pr_base) = attested_projects
            .iter()
            .find(|(k, _)| k.groups == 1 && k.output == baseline.activation)
            .map(|(k, v)| (*k, v.first().clone()))
            .expect("has at least one activation project_rows key");
        let pr_entry = project_rows::native_entry_with(project_rows::Elements {
            A: pr_key.activation,
            W: pr_key.weight,
            Y: pr_key.output,
        });
        let pr_decode_spec = pr_base.specialization().clone();
        let pr_prefill_kernel = if backend == BackendName::Cuda {
            let spec = pr_decode_spec.clone().with_param("INT8", 1);
            pr_entry
                .prepare(&device, &spec)
                .expect("CUDA INT8=1 project_rows prepares")
        } else {
            pr_base.clone()
        };
        let pr_prefill_spec = pr_prefill_kernel.specialization().clone();
        if backend == BackendName::Cuda {
            assert_eq!(pr_prefill_spec.params().get("INT8"), Some(&1));
            assert_ne!(pr_decode_spec.params().get("INT8"), Some(&1));
        }
        attested_projects.insert(
            pr_key,
            RangedKernels::new(vec![(1..17, pr_base), (17..u64::MAX, pr_prefill_kernel)]),
        );

        let (ps_key, ps_base) = attested_segments
            .iter()
            .next()
            .map(|(k, v)| (*k, v.first().clone()))
            .expect("has at least one project_segments key");
        let ps_entry = project_segments::native_entry_with(project_segments::Elements {
            A: ps_key.activation,
            W0: ps_key.segments[0].0,
            W1: ps_key.segments[1].0,
            W2: ps_key.segments[2].0,
            W3: ps_key.segments[3].0,
            Y: ps_key.output,
        });
        let ps_decode_spec = ps_base.specialization().clone();
        let ps_prefill_kernel = if backend == BackendName::Cuda {
            let spec = ps_decode_spec.clone().with_param("INT8", 1);
            ps_entry
                .prepare(&device, &spec)
                .expect("CUDA INT8=1 project_segments prepares")
        } else {
            ps_base.clone()
        };
        let ps_prefill_spec = ps_prefill_kernel.specialization().clone();
        attested_segments.insert(
            ps_key,
            RangedKernels::new(vec![(1..17, ps_base), (17..u64::MAX, ps_prefill_kernel)]),
        );

        let prepared = PreparedBlockAttnRes::prepare_with(
            &device,
            crate::programs::graph::PrefillSubmission::Graphed,
            PreparedBlockAttnRes::test_limits(),
            &decoder,
            &meta,
            BTreeMap::new(),
            vec![],
            None,
            Some(&attested_projects),
            Some(&attested_segments),
            false,
        )
        .expect("prepare_with carries attested ranged projections");

        let served_pr = prepared.projects.get(&pr_key).expect("served project_rows present");
        assert_eq!(served_pr.for_static_rows(1).specialization(), &pr_decode_spec);
        assert_eq!(served_pr.for_static_rows(16).specialization(), &pr_decode_spec);
        assert_eq!(served_pr.for_static_rows(17).specialization(), &pr_prefill_spec);
        assert_eq!(served_pr.for_static_rows(256).specialization(), &pr_prefill_spec);

        let served_ps = prepared
            .project_segments
            .get(&ps_key)
            .expect("served project_segments present");
        assert_eq!(served_ps.for_static_rows(1).specialization(), &ps_decode_spec);
        assert_eq!(served_ps.for_static_rows(16).specialization(), &ps_decode_spec);
        assert_eq!(served_ps.for_static_rows(17).specialization(), &ps_prefill_spec);
        assert_eq!(served_ps.for_static_rows(256).specialization(), &ps_prefill_spec);

        // 2. Production path (`Some(empty)`) fails loudly instead of silently
        //    bypassing the tuner with canonical defaults.
        let empty_projects = HashMap::new();
        let err = PreparedBlockAttnRes::prepare_with(
            &device,
            crate::programs::graph::PrefillSubmission::Graphed,
            PreparedBlockAttnRes::test_limits(),
            &decoder,
            &meta,
            BTreeMap::new(),
            vec![],
            None,
            Some(&empty_projects),
            Some(&attested_segments),
            false,
        )
        .err()
        .expect("missing attested project_rows must fail in production");
        assert!(
            err.contains("missing attested project_rows"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn streamed_block_attn_res_certified_and_prepared_group_demand_and_backing() {
        use crate::operators::routed::split::{Crossing, Merged};
        use crate::planning::fixtures::streamed_experts_manifest;
        use crate::planning::{ModelLoadPlan, PassLaunches, ResourceLimits};
        use crate::programs::native_target_graph::block_attn_res_graph::{
            bar_floor_split_bytes, bar_split_shapes,
        };
        use crate::programs::native_target_graph::certify::checked_target_family;
        use crate::programs::native_target_graph::{PreparedTargetGraphs, extents_bytes};
        use magnitude_family_contracts::{
            ArtifactIdentity, FamilyId, InputSemantics, ModelDefinition, PackageIdentity,
        };
        use seismic::{BackendName, Dim};
        use std::num::NonZeroUsize;

        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device_backend = if crate::test_support::available(&catalog, BackendName::Cuda) {
            BackendName::Cuda
        } else {
            BackendName::Cpu
        };
        let device = crate::test_support::open_backend(&catalog, device_backend)
            .expect("available backend opens");
        let plan_backend = BackendName::Cuda;
        let (decoder, host_w) = make_synthetic_inkling2_sized(false, true);
        let weights = upload_weights(&device, &decoder, &host_w);
        let meta = |role: WeightRole| -> Result<WeightMeta, String> {
            weights
                .get(&role)
                .map(|t| {
                    let (n, k) = match t.extents() {
                        [rows, cols] => (*rows, *cols),
                        [_, rows, cols] => (*rows, *cols),
                        [len] => (*len, 1),
                        _ => (0, 0),
                    };
                    WeightMeta {
                        element: t.element(),
                        n,
                        k,
                        scale_extent: 0,
                        bound_extent: 0,
                    }
                })
                .ok_or_else(|| format!("missing weight {role:?}"))
        };
        let definition = ModelDefinition {
            family: FamilyId("inkling2-fixture".into()),
            artifact_identity: PackageIdentity {
                target: ArtifactIdentity([9; 32]),
                projector: None,
            },
            inputs: InputSemantics { coordinate_axes: 1 },
            decoder: decoder.clone(),
            head: None,
            draft: None,
            vision: None,
        };
        let mut manifest = streamed_experts_manifest(&definition);
        if let Some(EntryNorm::Rms { norm, .. }) = &decoder.entry.norm {
            let offset = manifest
                .target
                .tensors
                .last()
                .map_or(0, |t| t.offset + t.nbytes);
            let nbytes = norm.weight.shape.iter().product::<u64>() * 2;
            let mut desc = manifest.target.tensors[0].clone();
            desc.name = norm.weight.name.clone();
            desc.shape = norm.weight.shape.clone();
            desc.offset = offset;
            desc.nbytes = nbytes;
            manifest.target.tensors.push(desc);
        }
        let limits = ResourceLimits {
            max_launch_rows: 64,
            max_prefill_rows: 64,
            max_launch_slots: 64,
            max_selected_rows: 64,
            max_drafting_slots: 64,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: NonZeroUsize::MIN,
            conversations: NonZeroUsize::MIN,
        };
        let selection = crate::ComponentSelection {
            head: false,
            vision: false,
        };
        let resident = ModelLoadPlan::derive(
            &manifest,
            &definition,
            selection,
            crate::resident_layout(crate::ExecutionPath::Native, plan_backend),
            crate::PlannedMethod::Plain,
            limits,
        )
        .expect("resident load plan");
        let host = crate::planning::HostTier::Unified(crate::planning::Parking::InKernels);
        let substrate = crate::planning::bank_substrate(
            plan_backend,
            seismic::NativeAllocations::EXACT,
            Some(host),
            plan_backend.fills_beside_compute(),
            false,
            &definition,
        )
        .expect("bank substrate");
        let load = resident
            .with_expert_bank_at_floor(&definition, substrate)
            .expect("streamed load plan");
        let codec = magnitude_state::KvCodec::Dense;
        let state = crate::ResourcePlanner::state_plan(
            &definition,
            &load,
            crate::PlannedMethod::Plain,
            codec,
            limits,
            crate::ResourceCapacity {
                domain_bytes: 1 << 30,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .expect("state plan");
        let plan = load.program_plan(&definition, codec).expect("program plan");
        let pass = PassLaunches::new(NonZeroUsize::new(4).unwrap());
        let pass1 = PassLaunches::new(NonZeroUsize::MIN);

        // 1. Certified vs Prepared group_demand must agree at places == 1 and places == 4,
        //    with the 1-place floor charged once (0 elastic at places == 1) and
        //    (places - 1) * (Crossing + Merged) included in both at places == 4.
        let certified = checked_target_family(
            plan_backend,
            &load,
            &decoder,
            &state,
            plan.target(),
            limits,
            pass,
        )
        .expect("checked_target_family");

        let split_shapes = bar_split_shapes(&load, &decoder);
        assert!(
            !split_shapes.is_empty(),
            "streamed fixture must produce non-empty split_shapes"
        );
        let max_rows = limits.max_launch_rows as u64;
        let mut prepared_bar = PreparedBlockAttnRes::prepare_with(
            &device,
            crate::programs::graph::PrefillSubmission::Graphed,
            limits,
            &decoder,
            &meta,
            BTreeMap::new(),
            vec![],
            None,
            None,
            None,
            false,
        )
        .expect("prepare bar");
        prepared_bar.split_shapes = split_shapes.clone();
        let prepared_bar = Arc::new(prepared_bar);
        let prepared_graphs = PreparedTargetGraphs::for_bar_group_demand_test(
            &device,
            &load,
            &decoder,
            plan.target(),
            max_rows,
            pass,
            Arc::clone(&prepared_bar),
        )
        .expect("prepared target graphs");

        let cert_p1 = *certified.group_demand.at(pass1);
        let prep_p1 = prepared_graphs.group_demand(1).expect("prepared p=1");
        assert_eq!(cert_p1, crate::memory::ClaimDemand::default());
        assert_eq!(prep_p1, cert_p1);

        let cert_p4 = *certified.group_demand.at(pass);
        let prep_p4 = prepared_graphs.group_demand(4).expect("prepared p=4");
        assert_eq!(
            cert_p4, prep_p4,
            "certified and prepared group_demand must agree at places=4"
        );

        let floor_split = bar_floor_split_bytes(&split_shapes, max_rows).expect("floor split");
        let mut crossing_only = 0u64;
        let mut merged_only = 0u64;
        let rows_dim = Dim::from(max_rows);
        for (sl, sf) in &split_shapes {
            let sl_dim = crate::programs::graph::facts::constant(sl.clone());
            for (elem, dims) in Crossing::at(sf, &sl_dim, &rows_dim).iter() {
                let shape: Vec<u64> = dims.iter().map(Dim::fixed).collect();
                crossing_only += extents_bytes(std::iter::once(&(*elem, shape))).unwrap();
            }
            let merged_ext = Merged::at(sf, &sl_dim, &rows_dim).unwrap();
            for (elem, dims) in [&merged_ext.experts, &merged_ext.inverse, &merged_ext.table] {
                let shape: Vec<u64> = dims.iter().map(Dim::fixed).collect();
                merged_only += extents_bytes(std::iter::once(&(*elem, shape))).unwrap();
            }
        }
        assert!(merged_only > 0);
        assert_eq!(floor_split, crossing_only + merged_only);
        assert!(
            cert_p4.device >= 3 * floor_split,
            "places=4 elastic demand {} must cover 3 * (crossing+merged) {}",
            cert_p4.device,
            3 * floor_split
        );

        // 2. Verify GroupClass allocation ownership AND partial-chunk prefix
        //    borrowing on the actual queue split-buffer path:
        //    - floor (1 place) allocated on `bound_bar.charges`
        //    - hold_group(4) allocates 3 full sets on `GroupClass` `Charges`
        //    - a 4-place full-plus-short chain ([64, 64, 64, 17]) borrows
        //      shape-correct prefix views for the m=17 tail with ZERO extra
        //      allocations on `bound_bar.charges` or `GroupClass` `Charges`,
        //      and take_group + drop releases all GroupClass backing back to 0.
        let mut bound = BoundBlockAttnRes::from_weights(&device, prepared_bar, HashMap::new());
        bound.prefill_rows = max_rows;
        let bound_tallies: std::sync::Mutex<Vec<Arc<seismic::memory::Tally>>> =
            std::sync::Mutex::new(Vec::new());
        bound.charges = device.charges(|store| {
            let t = Arc::new(seismic::memory::Tally::unbounded(store.clone()));
            bound_tallies.lock().unwrap().push(t.clone());
            t
        });
        let bound_held_bytes = || -> u64 {
            bound_tallies.lock().unwrap().iter().map(|t| t.held()).sum()
        };
        bound.prefill_bufs.push(
            super::super::block_attn_res_graph::BarStepBuffers::allocate(
                &bound.charges,
                &bound.prepared.schedule,
                max_rows,
                bound.prepared.hidden,
            )
            .expect("allocate 1-place floor BarStepBuffers"),
        );
        let floor_bufs = super::super::block_attn_res_graph::allocate_bar_split_buffers(
            &bound.charges,
            &split_shapes,
            max_rows,
            1,
        )
        .expect("allocate 1-place floor split buffers");
        bound.prefill_floor_grouped = floor_bufs
            .grouped
            .into_iter()
            .filter_map(|(k, mut v)| v.pop().map(|b| (k, b)))
            .collect();
        bound.prefill_floor_merged = floor_bufs
            .merged
            .into_iter()
            .filter_map(|(k, mut v)| v.pop().map(|b| (k, b)))
            .collect();
        let bound_after_floor = bound_held_bytes();
        assert!(bound_after_floor >= floor_split);

        let tallies: std::sync::Mutex<Vec<Arc<seismic::memory::Tally>>> =
            std::sync::Mutex::new(Vec::new());
        let group_charges = device.charges(|store| {
            let t = Arc::new(seismic::memory::Tally::unbounded(store.clone()));
            tallies.lock().unwrap().push(t.clone());
            t
        });
        let held_bytes = || -> u64 {
            tallies.lock().unwrap().iter().map(|t| t.held()).sum()
        };

        bound
            .hold_group(&group_charges, NonZeroUsize::new(4).unwrap())
            .expect("hold_group(4)");
        let allocated = held_bytes();
        assert!(
            allocated >= 3 * floor_split,
            "hold_group(4) must charge >= 3 * floor_split ({}) to GroupClass charges, got {allocated}",
            3 * floor_split
        );
        {
            let held_guard = bound.prefill_group_split.lock().unwrap();
            let held = held_guard.as_ref().expect("prefill_group_split populated");
            let logical_held: u64 = held
                .grouped
                .values()
                .flat_map(|v| v.iter().flat_map(|c| c.iter()))
                .chain(
                    held.merged
                        .values()
                        .flat_map(|v| v.iter().flat_map(|(e, i, t)| [e, i, t])),
                )
                .chain(
                    held.step_bufs
                        .iter()
                        .flat_map(|b| b.tensors().chain(std::iter::once(&b.host_guesses))),
                )
                .map(Tensor::storage_bytes)
                .sum();
            assert_eq!(
                logical_held, cert_p4.device,
                "group reservation ({}) must match exact logical GroupClass buffers ({logical_held})",
                cert_p4.device
            );
            // Physical CPU allocations are carved from 256 KiB host blocks.
            assert!(
                allocated <= cert_p4.device.saturating_add(256 << 10),
                "physical GroupClass backing ({allocated}) must stay within one 256 KiB CPU block of reservation ({})",
                cert_p4.device
            );
        }
        {
            let held_guard = bound.prefill_group_split.lock().unwrap();
            let held = held_guard.as_ref().expect("prefill_group_split populated");
            for sl in split_shapes.keys() {
                assert_eq!(held.grouped[sl].len(), 3);
                assert_eq!(held.merged[sl].len(), 3);
            }
            assert_eq!(
                held.step_bufs.len(),
                3,
                "hold_group(4) with 1 floor prefill_bufs must pre-allocate 3 extra BarStepBuffers"
            );
        }

        // Exercise a 4-place full-plus-short chain ([64, 64, 64, 17]) on the
        // actual queue split-buffer acquisition path (both 1 merge set 0..4 and
        // 2 merge sets [0..2, 2..4]).
        let routed = decoder
            .blocks
            .iter()
            .find_map(|b| match &b.sublayers.get(1)?.op {
                Operator::RoutedFfn(r) => Some(r.as_ref()),
                _ => None,
            })
            .expect("fixture has RoutedFfn");
        let (sl, sf) = split_shapes.iter().next().expect("non-empty split_shapes");
        let tail_m = 17u64;
        let full_grouped_pool = std::sync::Mutex::new(HashMap::new());
        let full_merged_pool = std::sync::Mutex::new(HashMap::new());
        let tail_grouped_pool = std::sync::Mutex::new(HashMap::new());
        let tail_merged_pool = std::sync::Mutex::new(HashMap::new());
        let full_tag = 1usize;
        let tail_tag = 2usize;
        let step_specs = [
            super::super::block_attn_res_graph::ChainStepSplit {
                m: max_rows,
                fid: full_tag,
                family: &full_tag,
                grouped_pool: &full_grouped_pool,
                merged_pool: &full_merged_pool,
            },
            super::super::block_attn_res_graph::ChainStepSplit {
                m: max_rows,
                fid: full_tag,
                family: &full_tag,
                grouped_pool: &full_grouped_pool,
                merged_pool: &full_merged_pool,
            },
            super::super::block_attn_res_graph::ChainStepSplit {
                m: max_rows,
                fid: full_tag,
                family: &full_tag,
                grouped_pool: &full_grouped_pool,
                merged_pool: &full_merged_pool,
            },
            super::super::block_attn_res_graph::ChainStepSplit {
                m: tail_m,
                fid: tail_tag,
                family: &tail_tag,
                grouped_pool: &tail_grouped_pool,
                merged_pool: &tail_merged_pool,
            },
        ];
        {
            let group_split = bound.prefill_group_split.lock().unwrap().clone();
            let crossings = super::super::block_attn_res_graph::acquire_chain_crossing_bufs(
                &bound,
                group_split.as_deref(),
                &bound.charges,
                sf,
                sl,
                &step_specs,
            )
            .expect("acquire_chain_crossing_bufs([64, 64, 64, 17])");
            assert_eq!(crossings.len(), 4);
            for (idx, (_, owned)) in crossings.iter().enumerate() {
                assert!(
                    !*owned,
                    "step {idx} crossing must borrow reserved floor/GroupClass buffer, not allocate lazily"
                );
            }
            let tail_crossing = &crossings[3].0;
            assert_eq!(tail_crossing.routes.extents(), &[tail_m, sl.selected]);
            assert_eq!(tail_crossing.weights.extents(), &[tail_m, sl.selected]);
            assert_eq!(tail_crossing.normalized.extents(), &[tail_m, sl.width]);

            for pass_ranges in [vec![0..4], vec![0..2, 2..4]] {
                let mut merged_map = HashMap::new();
                super::super::block_attn_res_graph::ensure_chain_merged_bufs(
                    &bound,
                    group_split.as_deref(),
                    &bound.charges,
                    routed,
                    &decoder,
                    sl,
                    &pass_ranges,
                    &step_specs,
                    &mut merged_map,
                )
                .expect("ensure_chain_merged_bufs([64, 64, 64, 17])");
                for (&(fid, slot), (_, _, owned)) in &merged_map {
                    assert!(
                        !*owned,
                        "merged ({fid}, {slot}) must borrow reserved floor/GroupClass buffer"
                    );
                }
                let tail_slot = pass_ranges.last().unwrap().len() - 1;
                let (_, (tail_experts, tail_inverse, tail_table), _) =
                    &merged_map[&(tail_tag, tail_slot)];
                let expected_tail = Merged::of(routed, &decoder, tail_m).unwrap();
                assert_eq!(tail_experts.extents(), expected_tail.experts.1.as_slice());
                assert_eq!(tail_inverse.extents(), expected_tail.inverse.1.as_slice());
                assert_eq!(tail_table.extents(), expected_tail.table.1.as_slice());
                let raw_table = tail_table.read_to_host().expect("read tail_table");
                let table_vals: Vec<i32> = raw_table
                    .chunks_exact(4)
                    .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let expected_vals: Vec<i32> = (0..=tail_m as i32).collect();
                assert_eq!(table_vals, expected_vals);
            }

            // Exercise zero-allocation BarStepBuffers borrowing + prefix_view
            // across the same 4-place full-plus-short chain ([64, 64, 64, 17]):
            // - step 0 (m=64) borrows floor prefill_bufs[0] directly
            // - steps 1..3 (m=64) borrow GroupClass step_bufs[0..2]
            // - step 3 (tail m=17) borrows a contiguous prefix_view of step_bufs[2]
            //   with exact shapes and 0 new bytes on either charges!
            let group_step_bufs = group_split.as_deref().map(|g| g.step_bufs.as_slice());
            let (s0_buf, s0_idx) = super::super::block_attn_res_graph::borrow_reserved_step_bufs(
                &bound,
                group_step_bufs,
                max_rows,
                0,
            )
            .expect("borrow step 0")
            .expect("step 0 hits floor prefill_bufs[0]");
            assert!(s0_buf.is_none() && s0_idx == Some(0));

            for s_idx in 1..=2 {
                let (buf, pidx) = super::super::block_attn_res_graph::borrow_reserved_step_bufs(
                    &bound,
                    group_step_bufs,
                    max_rows,
                    s_idx,
                )
                .expect("borrow full group step")
                .expect("full group step hits GroupClass step_bufs");
                assert!(pidx.is_none());
                let buf = buf.expect("group step returns cloned BarStepBuffers");
                assert_eq!(
                    buf.sources_buf.extents(),
                    &[bound.prepared.schedule.max_sources, max_rows, bound.prepared.hidden]
                );
                assert_eq!(buf.ffn_in_buf.extents(), &[max_rows, bound.prepared.hidden]);
                assert_eq!(buf.ffn_in_3d.extents(), &[1, max_rows, bound.prepared.hidden]);
                assert_eq!(buf.ffn_out_buf.extents(), &[max_rows, bound.prepared.hidden]);
                assert_eq!(buf.host_guesses.extents(), &[max_rows, 2]);
            }

            let (tail_buf, tail_pidx) =
                super::super::block_attn_res_graph::borrow_reserved_step_bufs(
                    &bound,
                    group_step_bufs,
                    tail_m,
                    3,
                )
                .expect("borrow tail step 3")
                .expect("tail step 3 hits GroupClass step_bufs[2] prefix_view");
            assert!(tail_pidx.is_none());
            let tail_buf = tail_buf.expect("tail step returns prefix_view");
            assert_eq!(
                tail_buf.sources_buf.extents(),
                &[bound.prepared.schedule.max_sources, tail_m, bound.prepared.hidden]
            );
            if let Some(bank_buf) = &tail_buf.bank_buf {
                assert_eq!(
                    bank_buf.extents(),
                    &[bound.prepared.schedule.max_bank, tail_m, bound.prepared.hidden]
                );
            }
            if let Some(prelude) = &tail_buf.prelude_partial {
                assert_eq!(prelude.extents(), &[tail_m, bound.prepared.hidden]);
            }
            assert!(tail_buf.cp_msgs_buf.is_none());
            assert_eq!(tail_buf.ffn_in_buf.extents(), &[tail_m, bound.prepared.hidden]);
            assert_eq!(tail_buf.ffn_in_3d.extents(), &[1, tail_m, bound.prepared.hidden]);
            assert_eq!(tail_buf.ffn_out_buf.extents(), &[tail_m, bound.prepared.hidden]);
            assert_eq!(tail_buf.host_guesses.extents(), &[tail_m, 2]);

            // Floor tail (s_idx = 0, m = 17) also borrows prefix_view of floor prefill_bufs[0].
            let (floor_tail, floor_tail_pidx) =
                super::super::block_attn_res_graph::borrow_reserved_step_bufs(
                    &bound,
                    group_step_bufs,
                    tail_m,
                    0,
                )
                .expect("borrow floor tail")
                .expect("floor tail borrows prefix_view of prefill_bufs[0]");
            assert!(floor_tail_pidx.is_none());
            let floor_tail = floor_tail.expect("floor tail prefix_view");
            assert_eq!(
                floor_tail.sources_buf.extents(),
                &[bound.prepared.schedule.max_sources, tail_m, bound.prepared.hidden]
            );
            assert_eq!(floor_tail.ffn_in_buf.extents(), &[tail_m, bound.prepared.hidden]);

            // Out-of-range m > prefill_rows returns None (and prefix_view rejects it).
            assert!(
                super::super::block_attn_res_graph::borrow_reserved_step_bufs(
                    &bound,
                    group_step_bufs,
                    max_rows + 1,
                    0,
                )
                .expect("borrow m > prefill_rows")
                .is_none()
            );
            assert!(
                bound.prefill_bufs[0]
                    .prefix_view(&bound.prepared.schedule, max_rows + 1)
                    .is_err()
            );
        }
        assert_eq!(
            bound_held_bytes(),
            bound_after_floor,
            "full-plus-short chain must allocate 0 bytes from bound_bar.charges"
        );
        assert_eq!(
            held_bytes(),
            allocated,
            "full-plus-short chain must allocate 0 extra bytes from GroupClass charges"
        );

        let drop_it = bound.take_group().expect("take_group returns held buffers");
        drop(drop_it);
        assert_eq!(
            held_bytes(),
            0,
            "take_group + drop must release all GroupClass split backing"
        );
    }

    /// Regression test for Issue #370 (Root Causes 1, 2, 3):
    /// - Pre-allocated `workspace_arena` + 2-slot `decode_bufs` + eagerly
    ///   materialized `fused_proj_cache` mean `queue_sealed_chain` allocates
    ///   ZERO fresh device workspace bytes for `shared_slot` (even across full
    ///   prefill, tail prefill, and decode) and ZERO fresh `BarStepBuffers` or
    ///   fused weights at request time.
    /// - Across repeated KV `history_rows` growths (`16 -> 32 -> 64 -> 128`),
    ///   `bound.families` evicts EVERY stale KV-generation `BoundBarFamily`
    ///   and tail prefill family, keeping cached families and device memory
    ///   strictly O(1).
    #[test]
    fn bar_kv_growth_evicts_stale_families_and_reuses_preallocated_arena() {
        let catalog = seismic::Devices::discover(&[]).expect("devices discover");
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu)
            .expect("CPU device opens");
        let (decoder, host_w) = make_synthetic_inkling2(true);
        let gpu_w = upload_weights(&device, &decoder, &host_w);
        let prepared = Arc::new(
            PreparedBlockAttnRes::prepare_from_weights(&device, &decoder, &gpu_w, Vec::new())
                .expect("prepare looped BAR"),
        );

        let max_rows = 32u64;
        let decode_rows = max_rows.min(magnitude_kernels::constants::VERIFY_ROWS);
        let tallies: std::sync::Mutex<Vec<Arc<seismic::memory::Tally>>> =
            std::sync::Mutex::new(Vec::new());
        let charges = device.charges(|store| {
            let t = Arc::new(seismic::memory::Tally::unbounded(store.clone()));
            tallies.lock().unwrap().push(t.clone());
            t
        });
        let held_bytes = || -> u64 { tallies.lock().unwrap().iter().map(|t| t.held()).sum() };

        let arena_bytes = super::super::block_attn_res_graph::bar_workspace_arena_bytes(
            device.backend(),
            &decoder,
            max_rows,
            &|role| gpu_w.get(&role).map(|t| (t.element(), true)),
        )
        .unwrap();
        let workspace_arena =
            seismic::NativeExecutionArena::new(&charges, arena_bytes).expect("workspace arena");
        let prefill_bufs = vec![
            super::super::block_attn_res_graph::BarStepBuffers::allocate(
                &charges,
                &prepared.schedule,
                max_rows,
                decoder.hidden,
            )
            .unwrap(),
        ];
        let decode_bufs = (0..2)
            .map(|_| {
                super::super::block_attn_res_graph::BarStepBuffers::allocate(
                    &charges,
                    &prepared.schedule,
                    decode_rows,
                    decoder.hidden,
                )
                .unwrap()
            })
            .collect();
        let mut bound = BoundBlockAttnRes::from_weights(&device, prepared, gpu_w);
        let (fused_tensors, fused_cache_map) =
            super::super::block_attn_res_graph::materialize_fused_weights(
                &charges,
                &bound.prepared.fused_weight_specs,
                &bound.weights,
            )
            .expect("materialize BAR fused weights");
        let budgeted_fused_bytes: u64 =
            super::super::block_attn_res_graph::bar_fused_weight_allocations(
                &bound.prepared.fused_weight_specs,
            )
            .unwrap()
            .into_iter()
            .sum();
        let actual_fused_bytes: u64 = fused_tensors.iter().map(|t| t.byte_len()).sum();
        assert!(
            !fused_tensors.is_empty(),
            "looped Inkling 2 decoder must produce non-empty fused static weights"
        );
        assert_eq!(
            actual_fused_bytes, budgeted_fused_bytes,
            "eagerly materialized fused weights must match budgeted bytes exactly"
        );
        let eager_fused_entries = fused_cache_map.len();
        bound.prefill_rows = max_rows;
        bound.prefill_bufs = prefill_bufs;
        bound.workspace_arena = workspace_arena;
        bound.decode_rows = decode_rows;
        bound.decode_bufs = decode_bufs;
        bound.fused_proj_tensors = fused_tensors;
        bound.fused_proj_cache = std::sync::Mutex::new(fused_cache_map);
        bound.charges = charges;

        // Warm up once at KV gen 0 so one-time fused weights & empty caches settle.
        let alloc_kv_gen = |t_cap: u64| -> (Vec<seismic::SlabTensor>, Vec<BlockAttnResLayerState>) {
            let kv_charges = Charges::tally(&device);
            let banks = 4u64;
            let pool = seismic::Pool::open(
                &seismic::PoolCharges::one(&kv_charges),
                seismic::Contract::DeviceOnly,
                1 << 20,
                64 << 20,
            )
            .unwrap();
            let mut slabs = Vec::new();
            let layers = decoder
                .blocks
                .iter()
                .map(|block| {
                    let Operator::Attention(attn) = &block.sublayers[0].op else {
                        unreachable!()
                    };
                    let kv_dim = attn.kv_heads * attn.width;
                    let kv_regions = [
                        seismic::SlabRegion {
                            element: Element::bf16(),
                            row_shape: vec![attn.kv_heads, attn.width],
                        },
                        seismic::SlabRegion {
                            element: Element::bf16(),
                            row_shape: vec![attn.kv_heads, attn.width],
                        },
                    ];
                    let kv_slab = seismic::SlabTensor::in_pool(
                        &kv_charges,
                        &pool,
                        t_cap,
                        t_cap,
                        &kv_regions,
                    )
                    .unwrap();
                    kv_slab.add_slab(seismic::SlabFill::Zeroed).unwrap();
                    let history_key = kv_slab.logical_region(0).unwrap();
                    let history_value = kv_slab.logical_region(1).unwrap();
                    slabs.push(kv_slab);

                    let conv_regions = [
                        seismic::SlabRegion {
                            element: Element::f32(),
                            row_shape: vec![4, kv_dim],
                        },
                        seismic::SlabRegion {
                            element: Element::f32(),
                            row_shape: vec![4, kv_dim],
                        },
                        seismic::SlabRegion {
                            element: Element::f32(),
                            row_shape: vec![4, decoder.hidden],
                        },
                        seismic::SlabRegion {
                            element: Element::f32(),
                            row_shape: vec![4, decoder.hidden],
                        },
                    ];
                    let conv_slab = seismic::SlabTensor::in_pool(
                        &kv_charges,
                        &pool,
                        banks,
                        banks,
                        &conv_regions,
                    )
                    .unwrap();
                    conv_slab.add_slab(seismic::SlabFill::Zeroed).unwrap();
                    let key_conv_window = Some(conv_slab.logical_region(0).unwrap());
                    let value_conv_window = Some(conv_slab.logical_region(1).unwrap());
                    let attn_post_conv_window = Some(conv_slab.logical_region(2).unwrap());
                    let ffn_post_conv_window = Some(conv_slab.logical_region(3).unwrap());
                    slabs.push(conv_slab);
                    BlockAttnResLayerState {
                        history_key,
                        history_value,
                        key_conv_window,
                        value_conv_window,
                        attn_post_conv_window,
                        ffn_post_conv_window,
                        slab_rows: t_cap as u32,
                        slab_banks: banks as u32,
                    }
                })
                .collect();
            (slabs, layers)
        };

        let run_step = |layers: &mut [BlockAttnResLayerState], m: usize| {
            let tokens: Vec<i32> = (0..m).map(|i| (i % 7) as i32).collect();
            let coords: Vec<i32> = (0..m).flat_map(|i| [i as i32, 0, 0, 0]).collect();
            let visible = vec![vec![0i32; m * 2]; decoder.blocks.len()];
            let fresh: Vec<i32> = (0..m).flat_map(|i| [0, (i + 1) as i32]).collect();
            let dests: Vec<i32> = (0..m).map(|i| i as i32).collect();
            let conv_segments = [0i32, m as i32, m as i32, m as i32];
            let conv_stop = [m as i32];
            let conv_prev_bank = [0i32];
            let conv_prev_tape = [0i32];
            let conv_next_bank = [1i32];
            let out = bound
                .step_hidden(
                    &decoder,
                    None,
                    layers,
                    &BlockAttnResStepInput {
                        tokens: &tokens,
                        coordinates: &coords,
                        media_overlays: &[],
                        visible_per_layer: &visible,
                        spans: 1,
                        fresh: &fresh,
                        destinations: &dests,
                        conv_segments: &conv_segments,
                        conv_stop: &conv_stop,
                        conv_prev_bank: &conv_prev_bank,
                        conv_prev_tape: &conv_prev_tape,
                        conv_next_bank: &conv_next_bank,
                        tap_points: &[],
                        bank_run: None,
                    },
                )
                .expect("BAR step succeeds");
            assert_eq!(out.exit_hidden.extents(), &[m as u64, decoder.hidden]);
        };

        // Run across 8 KV generations: full prefill (32), tail prefill (19), and decode (1).
        // Record steady-state `baseline_held` and `empty_tensor_cache` count after the first
        // eviction cycle (`t_cap = 48`) so one-time caches (`fused_proj_cache`,
        // `empty_tensor_cache`) and steady-state pool blocks have settled, then verify
        // O(1) bounded memory across 6 further KV growths (`64..=160`) — allowing at most
        // one 64 KiB CPU pool-block fragmentation oscillation while forbidding any monotonic
        // growth or cache leak — and full reclamation once `bound.families` is cleared.
        let pre_loop_held = held_bytes();
        let mut baseline_held = None;
        let mut baseline_empty = None;
        const CPU_POOL_BLOCK_SLACK: u64 = 65_536;
        for (gen_idx, t_cap) in [32u64, 48, 64, 80, 96, 112, 128, 160].into_iter().enumerate() {
            let (_slabs, mut layers) = alloc_kv_gen(t_cap);
            run_step(&mut layers, 32); // full prefill chunk (m == prefill_rows)
            run_step(&mut layers, 19); // tail prefill chunk (m != prefill_rows)
            run_step(&mut layers, 1);  // decode step (m == 1)

            // Verify every cached family matches the live KV generation `t_cap`
            // and tail prefill (m=19) was evicted.
            let cache = bound.families.lock().unwrap();
            assert!(
                !cache.entries.is_empty(),
                "live KV generation must have cached family"
            );
            for key in cache.entries.keys() {
                assert!(
                    key.layer_shapes.iter().all(|&(hist, ..)| hist == t_cap),
                    "stale KV generation family leaked in bound_bar.families: {key:?} (live t_cap={t_cap})"
                );
                assert_ne!(
                    key.m, 19,
                    "tail prefill family (m=19) must be evicted on subsequent step"
                );
            }
            assert!(
                cache.entries.len() <= 2,
                "expected at most 2 families (full prefill + decode), got {}",
                cache.entries.len()
            );
            drop(cache);

            // Live device bytes on `bound.charges` must stay strictly O(1)
            // across all KV growths (0 workspace allocation for shared_slot,
            // 0 BarStepBuffers allocation for decode_ring, 0 leaked families).
            let now_held = held_bytes();
            let ws_max: u64 = bound
                .families
                .lock()
                .unwrap()
                .entries
                .values()
                .filter_map(|e| e.slot.ready())
                .map(|f| f.workspace_bytes())
                .max()
                .unwrap_or(0);
            let per_tally: Vec<u64> = tallies.lock().unwrap().iter().map(|t| t.held()).collect();
            let now_empty = bound.empty_tensor_cache.lock().unwrap().len();
            assert_eq!(
                bound.fused_proj_cache.lock().unwrap().len(),
                eager_fused_entries,
                "queue_sealed_chain must perform ZERO lazy fused_proj_cache allocations at runtime"
            );
            assert!(
                ws_max <= bound.workspace_arena.bytes(),
                "BoundBarFamily workspace ({ws_max} B) must fit inside pre-allocated workspace_arena ({} B) with 0 standalone slot fallback",
                bound.workspace_arena.bytes()
            );
            if gen_idx >= 1 {
                match baseline_empty {
                    None => baseline_empty = Some(now_empty),
                    Some(base_empty) => assert_eq!(
                        now_empty, base_empty,
                        "KV growth to t_cap={t_cap} grew empty_tensor_cache: {now_empty} != {base_empty}"
                    ),
                }
                match baseline_held {
                    None => baseline_held = Some(now_held),
                    Some(base) => assert!(
                        now_held <= base + CPU_POOL_BLOCK_SLACK,
                        "KV growth to t_cap={t_cap} leaked device memory on bound_bar.charges: {now_held} > baseline {base} + {CPU_POOL_BLOCK_SLACK} (per_tally={per_tally:?}, ws_max={ws_max}, arena={}, fused={}, empty={now_empty})",
                        bound.workspace_arena.bytes(),
                        bound.fused_proj_cache.lock().unwrap().len(),
                    ),
                }
            }
        }
        // Clearing cached families must reclaim all family-owned allocations
        // back to the permanent pre-loop floor (plus at most one pool block
        // for the steady-state `empty_tensor_cache` entries).
        bound.families.lock().unwrap().entries.clear();
        let after_clear = held_bytes();
        assert!(
            after_clear <= pre_loop_held + CPU_POOL_BLOCK_SLACK,
            "clearing bound_bar.families left leaked device memory: {after_clear} > pre_loop {pre_loop_held} + {CPU_POOL_BLOCK_SLACK}"
        );
    }

    /// Regression test for Issue #370 (Root Cause 2 `bar_group_elastic_bytes`):
    /// elastic demand must match exact `(places - 1) * (BarStepBuffers +
    /// host_guesses + bar_floor_split_bytes)` without the obsolete 576 MiB hack.
    #[test]
    fn bar_group_elastic_bytes_has_no_unbacked_inflation() {
        let split_shapes = HashMap::new();
        let max_rows = 512u64;
        let hidden = 2048u64;
        let max_sources = 10u64;
        let max_bank = 8u64;
        let p1 = super::super::block_attn_res_graph::bar_group_elastic_bytes(
            max_sources,
            max_bank,
            max_rows,
            hidden,
            &split_shapes,
            1,
        )
        .unwrap();
        assert_eq!(p1, 0);

        let p2 = super::super::block_attn_res_graph::bar_group_elastic_bytes(
            max_sources,
            max_bank,
            max_rows,
            hidden,
            &split_shapes,
            2,
        )
        .unwrap();
        let expected_slot = super::super::extents_bytes(
            super::super::block_attn_res_graph::BarStepBuffers::extents(
                max_sources,
                max_bank,
                max_rows,
                hidden,
            )
            .iter(),
        )
        .unwrap()
            + max_rows * 2 * 4;
        assert_eq!(p2, expected_slot);
        let p4 = super::super::block_attn_res_graph::bar_group_elastic_bytes(
            max_sources,
            max_bank,
            max_rows,
            hidden,
            &split_shapes,
            4,
        )
        .unwrap();
        assert_eq!(p4, 3 * expected_slot);
    }

    /// Regression test for CPU `BF16_TILES == 1` (AMX / AVX-512 BF16) tiled
    /// projection scratch sizing (`dense.seismic`): AMX A-tiles take
    /// `ceil_div(M, 16) * ceil_div(K, 32) * 1024` bytes (`amx::a_tiles_bytes`),
    /// never rounded up to `Q8_VALUES = 256` (`ceil_div(K, 256) * 512`), while
    /// still covering the `Q8_BYTES` fallback when `K < 256`. This keeps
    /// `BoundBarFamily` workspaces strictly inside `bar_workspace_arena_bytes`.
    #[test]
    fn cpu_bf16_tiles_project_rows_quantized_scratch_matches_amx_tiles() {
        use seismic::device::DeviceValues;
        use seismic_lang::bundle::decode_checked_bundle;
        use seismic_lang::cpu::{CPU_Q8_BYTES, CPU_Q8_ROWS, CPU_Q8_VALUES};
        use seismic_lang::entry::ElementBindings;

        struct Bf16TilesCpu;
        impl DeviceValues for Bf16TilesCpu {
            fn value(&self, name: &str) -> u64 {
                if name == "bf16_tiles" {
                    return 1;
                }
                seismic::device::BackendFloor(BackendName::Cpu).value(name)
            }
            fn measured(&self, name: &str) -> Option<u64> {
                if name == "bf16_tiles" {
                    return Some(1);
                }
                seismic::device::BackendFloor(BackendName::Cpu).measured(name)
            }
        }

        let module = decode_checked_bundle(magnitude_kernels::bundle_bytes())
            .expect("embedded kernel bundle decodes");
        let entry = module
            .entries()
            .iter()
            .find(|e| e.name == "project_rows")
            .expect("project_rows entry exists");
        let bf16 = Element::bf16().id();
        let bindings = ElementBindings::new()
            .bind("A", bf16)
            .bind("W", bf16)
            .bind("Y", bf16);
        let native = module
            .native_implementation_at(entry.id, BackendName::Cpu, &bindings)
            .expect("project_rows CPU native implementation");

        for (m, g, k, n) in [(32u64, 3u64, 64u64, 8u64), (512, 3, 4096, 128)] {
            let dims = [
                ("M", m),
                ("G", g),
                ("K", k),
                ("N", n),
                ("WS", 0),
                ("WB", 0),
            ];
            let dim_fn = |name: &str| dims.iter().find(|&&(d, _)| d == name).map(|&(_, v)| v);
            let regions = native
                .at_device(&Bf16TilesCpu)
                .scratch_bound(&dim_fn)
                .expect("scratch_bound succeeds");
            let q8_bytes = m.div_ceil(CPU_Q8_ROWS) * CPU_Q8_ROWS * CPU_Q8_BYTES * k.div_ceil(CPU_Q8_VALUES);
            let amx_bytes = m.div_ceil(16) * k.div_ceil(32) * 1024;
            let expected_quantized = g * q8_bytes.max(amx_bytes);
            let expected_rows = g * m * k * 4;
            assert_eq!(
                regions.iter().copied().sum::<u64>(),
                expected_quantized + expected_rows,
                "CPU BF16_TILES project_rows(M={m}, G={g}, K={k}, N={n}) scratch {regions:?} must equal max(q8, a_tiles_bytes) ({expected_quantized}) + rows ({expected_rows})"
            );
        }
    }

    /// End-to-end numerical parity for batched `G = 3` quantized `SplitQkv` cross-pass
    /// controllers (`Q6_K` `W_down` + `Q8_0` `gain`/`forget`, repacked into each backend's
    /// native weight layout: `rows32` on Metal, `mma16` on CUDA, `rows16` on Vulkan,
    /// `rows8` on CPU).
    ///
    /// Compares the batched `G = 3` quantized path directly against the unbatched per-stream
    /// quantized path (identical quantized weights; K input norm promoted from exact BF16
    /// values to bit-identical F32 to force per-stream fallback without changing any math)
    /// across prefill (`M = 3`, `M = 16`) and decode (`M = 1`) on every available backend.
    #[test]
    fn split_qkv_quantized_controller_batching_parity() {
        use seismic::Layout;

        let catalog = seismic::Devices::discover(&[]).expect("devices discover");
        let hidden = 128u64;
        let gate_rank = 64u64;
        let (decoder, host_w) = make_synthetic_inkling2_with(true, hidden, gate_rank, true);

        let quantize_tensor = |charges: &Charges,
                               source: Element,
                               resident: Element,
                               shape: &[u64],
                               seed: u32|
         -> Tensor {
            let stored_bytes = source
                .canonical_byte_len(shape)
                .expect("canonical byte len") as usize;
            let raw: Vec<u8> = (0..stored_bytes)
                .map(|at| {
                    ((at as u32)
                        .wrapping_mul(2_654_435_761)
                        .wrapping_add(seed)
                        >> 24) as u8
                })
                .collect();
            let finite = resident
                .finite_source(source, shape, raw)
                .expect("finite_source succeeds");
            let repacked = resident
                .repack_host(source, shape, &finite)
                .expect("repack_host succeeds");
            Tensor::from_host(charges, resident, shape, &repacked)
                .expect("quantized Tensor::from_host succeeds")
        };

        let mut tested_backends = 0usize;
        for backend in [BackendName::Cpu, BackendName::Metal, BackendName::Cuda] {
            let Ok(device) = crate::test_support::open_backend(&catalog, backend) else {
                continue;
            };
            let layout = match backend {
                BackendName::Metal => Layout::Rows32,
                BackendName::Cuda => Layout::Mma16,
                BackendName::Vulkan => Layout::Rows16,
                BackendName::Cpu => Layout::Rows8,
            };
            let q6k_src = Element::named("gguf_q6_k").expect("gguf_q6_k");
            let q8_src = Element::named("gguf_q8_0").expect("gguf_q8_0");
            let q6k_res = Element::stored("q6k", layout).expect("q6k resident layout");
            let q8_res = Element::stored("q8g32s", layout).expect("q8g32s resident layout");

            let charges = Charges::tally(&device);
            let mut batched_w = upload_weights(&device, &decoder, &host_w);

            // Replace SplitQkv MessageController weights (block 2, sublayer 0) with
            // realistic quantized weights: Q6_K for W_down [64, 256], Q8_0 for gain/forget [128, 64].
            let cp_scope = WeightScope::TargetSublayer(SublayerIndex {
                block: 2,
                sublayer: 0,
            });
            for (s_idx, stream) in [
                BlockAttentionStream::Query,
                BlockAttentionStream::Key,
                BlockAttentionStream::Value,
            ]
            .into_iter()
            .enumerate()
            {
                let base_seed = 7000 + (s_idx as u32) * 100;
                batched_w.insert(
                    WeightRole {
                        scope: cp_scope,
                        kind: WeightKind::MessageController {
                            stream,
                            part: magnitude_family_contracts::MessageControllerPart::Down,
                        },
                    },
                    quantize_tensor(
                        &charges,
                        q6k_src,
                        q6k_res,
                        &[gate_rank, 2 * hidden],
                        base_seed + 1,
                    ),
                );
                batched_w.insert(
                    WeightRole {
                        scope: cp_scope,
                        kind: WeightKind::MessageController {
                            stream,
                            part: magnitude_family_contracts::MessageControllerPart::Gain,
                        },
                    },
                    quantize_tensor(
                        &charges,
                        q8_src,
                        q8_res,
                        &[hidden, gate_rank],
                        base_seed + 2,
                    ),
                );
                batched_w.insert(
                    WeightRole {
                        scope: cp_scope,
                        kind: WeightKind::MessageController {
                            stream,
                            part: magnitude_family_contracts::MessageControllerPart::Forget,
                        },
                    },
                    quantize_tensor(
                        &charges,
                        q8_src,
                        q8_res,
                        &[hidden, gate_rank],
                        base_seed + 3,
                    ),
                );
            }

            // Build an identical weight map whose K input norm is F32 holding the exact
            // same BF16-rounded values, forcing `split_qkv_controller_batchable == false`
            // (unbatched per-stream reference on the same backend) with bit-identical inputs.
            let mut unbatched_w = batched_w.clone();
            let k_norm_role = WeightRole {
                scope: cp_scope,
                kind: WeightKind::BlockAttentionInputNorm(BlockAttentionStream::Key),
            };
            let k_norm_vals = host_w
                .get(&k_norm_role)
                .expect("missing K input norm host values");
            unbatched_w.insert(
                k_norm_role,
                f32_tensor(&charges, &[hidden], k_norm_vals).expect("F32 K norm tensor"),
            );

            let batched_prepared = Arc::new(
                PreparedBlockAttnRes::prepare_from_weights(&device, &decoder, &batched_w, vec![])
                    .expect("batched quantized PreparedBlockAttnRes prepares"),
            );
            // Verify both G=3 quantized project_rows kernels were prepared!
            assert!(
                batched_prepared.projects.contains_key(&ProjectRowsKey {
                    activation: Element::bf16(),
                    weight: q6k_res,
                    output: Element::bf16(),
                    groups: 3,
                    k: 2 * hidden,
                    n: gate_rank,
                    scale_extent: 0,
                    bound_extent: 0,
                }),
                "{backend:?}: batched G=3 Q6_K W_down project_rows must be prepared"
            );
            assert!(
                batched_prepared.projects.contains_key(&ProjectRowsKey {
                    activation: Element::bf16(),
                    weight: q8_res,
                    output: Element::f32(),
                    groups: 3,
                    k: gate_rank,
                    n: 2 * hidden,
                    scale_extent: 0,
                    bound_extent: 0,
                }),
                "{backend:?}: batched G=3 Q8_0 gain+forget project_rows must be prepared"
            );
            assert!(
                batched_prepared
                    .fused_weight_specs
                    .iter()
                    .any(|spec| spec.element == q6k_res && spec.shape == vec![3 * gate_rank, 2 * hidden]),
                "{backend:?}: eager fused weight specs must account for quantized G=3 W_down"
            );
            assert!(
                batched_prepared
                    .fused_weight_specs
                    .iter()
                    .any(|spec| spec.element == q8_res && spec.shape == vec![3 * (2 * hidden), gate_rank]),
                "{backend:?}: eager fused weight specs must account for quantized G=3 gain+forget"
            );

            let unbatched_prepared = Arc::new(
                PreparedBlockAttnRes::prepare_from_weights(
                    &device,
                    &decoder,
                    &unbatched_w,
                    vec![],
                )
                .expect("unbatched quantized PreparedBlockAttnRes prepares"),
            );

            let run_steps = |bound: &BoundBlockAttnRes| -> (Vec<f32>, Vec<f32>, Vec<f32>) {
                let (_slabs, mut layers) = alloc_layers(&device, &decoder);
                let vis_prefill: Vec<Vec<i32>> = vec![vec![0, 0, 0, 0, 0, 0]; decoder.blocks.len()];
                let prefill_in = BlockAttnResStepInput {
                    tokens: &[1, 2, 3],
                    coordinates: &[0, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0],
                    media_overlays: &[],
                    visible_per_layer: &vis_prefill,
                    spans: 1,
                    fresh: &[0, 1, 0, 2, 0, 3],
                    destinations: &[0, 1, 2],
                    conv_segments: &[0, 3, 3, 3],
                    conv_stop: &[3],
                    conv_prev_bank: &[0],
                    conv_prev_tape: &[0],
                    conv_next_bank: &[1],
                    tap_points: &[],
                    bank_run: None,
                };
                let p = bound
                    .step_hidden(&decoder, None, &mut layers, &prefill_in)
                    .expect("prefill succeeds");

                let vis_decode: Vec<Vec<i32>> = vec![vec![0, 3]; decoder.blocks.len()];
                let decode_in = BlockAttnResStepInput {
                    tokens: &[4],
                    coordinates: &[3, 0, 0, 0],
                    media_overlays: &[],
                    visible_per_layer: &vis_decode,
                    spans: 1,
                    fresh: &[0, 1],
                    destinations: &[3],
                    conv_segments: &[0, 1, 1, 1],
                    conv_stop: &[1],
                    conv_prev_bank: &[1],
                    conv_prev_tape: &[0],
                    conv_next_bank: &[2],
                    tap_points: &[],
                    bank_run: None,
                };
                let d = bound
                    .step_hidden(&decoder, None, &mut layers, &decode_in)
                    .expect("decode succeeds");

                let m8_tokens = [5, 6, 7, 8, 9, 10, 11, 12];
                let mut m8_coords = Vec::with_capacity(8 * 4);
                let mut m8_fresh = Vec::with_capacity(8 * 2);
                let mut m8_dest = Vec::with_capacity(8);
                for r in 0..8i32 {
                    m8_coords.extend_from_slice(&[4 + r, 0, 0, 0]);
                    m8_fresh.extend_from_slice(&[0, r + 1]);
                    m8_dest.push(4 + r);
                }
                let vis_m8: Vec<Vec<i32>> = vec![[0, 4].repeat(8); decoder.blocks.len()];
                let verify_in = BlockAttnResStepInput {
                    tokens: &m8_tokens,
                    coordinates: &m8_coords,
                    media_overlays: &[],
                    visible_per_layer: &vis_m8,
                    spans: 1,
                    fresh: &m8_fresh,
                    destinations: &m8_dest,
                    conv_segments: &[0, 8, 8, 8],
                    conv_stop: &[8],
                    conv_prev_bank: &[2],
                    conv_prev_tape: &[0],
                    conv_next_bank: &[3],
                    tap_points: &[],
                    bank_run: None,
                };
                let v = bound
                    .step_hidden(&decoder, None, &mut layers, &verify_in)
                    .expect("M=8 verify succeeds");
                (
                    read_f32(&p.exit_hidden).unwrap(),
                    read_f32(&d.exit_hidden).unwrap(),
                    read_f32(&v.exit_hidden).unwrap(),
                )
            };

            let check_parity = |label: &str, got: &[f32], expected: &[f32]| {
                assert_eq!(got.len(), expected.len(), "{backend:?} {label}: len mismatch");
                let mut max_abs = 0.0f32;
                let mut max_rel = 0.0f32;
                for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
                    assert!(
                        a.is_finite() && b.is_finite(),
                        "{backend:?} {label}[{i}]: non-finite a={a} b={b}"
                    );
                    let diff = (a - b).abs();
                    let rel = diff / b.abs().max(1e-3);
                    max_abs = max_abs.max(diff);
                    max_rel = max_rel.max(rel);
                }
                assert!(
                    max_abs <= 2e-2 && max_rel <= 2e-2,
                    "{backend:?} {label}: quantized batched G=3 diverged from same-backend unbatched ref \
                     (max_abs={max_abs:.6}, max_rel={max_rel:.6})"
                );
            };

            let batched_bound = BoundBlockAttnRes::from_weights(&device, batched_prepared, batched_w);
            let unbatched_bound =
                BoundBlockAttnRes::from_weights(&device, unbatched_prepared, unbatched_w);
            let (b_p, b_d, b_v) = run_steps(&batched_bound);
            let (u_p, u_d, u_v) = run_steps(&unbatched_bound);
            check_parity("prefill M=3 hidden", &b_p, &u_p);
            check_parity("decode M=1 hidden", &b_d, &u_d);
            check_parity("verify M=8 hidden", &b_v, &u_v);

            tested_backends += 1;
        }
        assert!(tested_backends > 0, "at least CPU backend must be tested");

        // Direct G=3 vs 3x G=1 quantized project_rows kernel parity on Vulkan (and all
        // available backends) without recompiling all 30+ full-decoder BlockAttnRes shaders.
        if let Ok(device) = crate::test_support::open_backend(&catalog, BackendName::Vulkan) {
            let charges = Charges::tally(&device);
            let q6k_src = Element::named("gguf_q6_k").expect("gguf_q6_k");
            let q6k_res = Element::stored("q6k", Layout::Rows16).expect("q6k@rows16");
            let k_dim = 2 * hidden;
            let n_dim = gate_rank;
            let parts: Vec<Tensor> = (0..3u32)
                .map(|g| quantize_tensor(&charges, q6k_src, q6k_res, &[n_dim, k_dim], 9100 + g))
                .collect();
            let mut fused_raw = Vec::new();
            for t in &parts {
                fused_raw.extend_from_slice(&t.read_to_host().unwrap());
            }
            let fused_w =
                Tensor::from_host(&charges, q6k_res, &[3 * n_dim, k_dim], &fused_raw).unwrap();
            let k_g3 = prepare_kernel(
                &device,
                project_rows::native_entry_with(project_rows::Elements {
                    A: Element::bf16(),
                    W: q6k_res,
                    Y: Element::f32(),
                }),
                &[("G", 3), ("K", k_dim), ("N", n_dim), ("WS", 0), ("WB", 0), ("RHT", 0)],
            )
            .expect("Vulkan G=3 Q6_K project_rows prepares");
            let k_g1 = prepare_kernel(
                &device,
                project_rows::native_entry_with(project_rows::Elements {
                    A: Element::bf16(),
                    W: q6k_res,
                    Y: Element::f32(),
                }),
                &[("G", 1), ("K", k_dim), ("N", n_dim), ("WS", 0), ("WB", 0), ("RHT", 0)],
            )
            .expect("Vulkan G=1 Q6_K project_rows prepares");
            let empty_f32 = Tensor::from_host(&charges, Element::f32(), &[0], &[]).unwrap();
            let empty_rht = Tensor::from_host(&charges, Element::i32(), &[0, 0], &[]).unwrap();
            for m in [1u64, 4, 8] {
                let src_vals = pattern((m * 3 * k_dim) as usize, 500 + m as u32, 0.4);
                let src = bf16_tensor(&charges, &[m, 3 * k_dim], &src_vals);
                let got_t = k_g3
                    .call(
                        &charges,
                        project_rows::Args {
                            source: &src,
                            weight: &fused_w,
                            weight_scale: &empty_f32,
                            weight_bound: &empty_f32,
                            rht: &empty_rht,
                        },
                    )
                    .expect("Vulkan G=3 Q6_K call")
                    .value;
                let got = read_f32(&got_t).unwrap();
                for g in 0..3usize {
                    let mut g_src = Vec::with_capacity((m * k_dim) as usize);
                    for row in 0..m as usize {
                        let base = row * (3 * k_dim as usize) + g * k_dim as usize;
                        g_src.extend_from_slice(&src_vals[base..base + k_dim as usize]);
                    }
                    let src_g = bf16_tensor(&charges, &[m, k_dim], &g_src);
                    let ref_t = k_g1
                        .call(
                            &charges,
                            project_rows::Args {
                                source: &src_g,
                                weight: &parts[g],
                                weight_scale: &empty_f32,
                                weight_bound: &empty_f32,
                                rht: &empty_rht,
                            },
                        )
                        .expect("Vulkan G=1 Q6_K call")
                        .value;
                    let expected = read_f32(&ref_t).unwrap();
                    for row in 0..m as usize {
                        for col in 0..n_dim as usize {
                            let a = got[row * (3 * n_dim as usize) + g * n_dim as usize + col];
                            let b = expected[row * n_dim as usize + col];
                            let diff = (a - b).abs();
                            assert!(
                                diff <= 1e-4 * b.abs().max(1.0),
                                "Vulkan G=3 Q6_K M={m} g={g} row={row} col={col}: got={a} ref={b} diff={diff}"
                            );
                        }
                    }
                }
            }
        }
    }
}
