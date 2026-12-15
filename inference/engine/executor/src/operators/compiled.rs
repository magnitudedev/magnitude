//! Seismic operator spec & [`ComposedStepGraph`] stage builders.
//!
//! Single-owner mapping from executor operator bindings (`EmbeddingBinding`,
//! `ShortConvBinding`, `AttentionBinding`, `RecurrentBinding`, `DenseBinding`,
//! `RoutedBinding`, `GeneralRoutedBinding`, `NGramBinding`, `BlockStreams`,
//! `SublayerTail`, `ReadoutBinding`) to `magnitude_kernels::entries::*::Spec` and
//! composable [`StepGraphComposer`] operator stages.

mod picked;
pub use picked::*;

use magnitude_family_contracts::GluLimit;
use magnitude_kernels::entries;
use magnitude_state::{Codec, CodecSpec, HistoryValue};
use seismic::kernel::{
    CertInputEdge, F32Bits, IndirectGridSpec, NodeWorkloadMetrics, ResolvedObligation,
    ScratchSlotId, ScratchWriteSpec, SharedPrefixGroup, StepGraphError, StepNodeId,
    WriteCoverageProof,
};
use seismic::{Element, PrecisionContract};
use seismic::step::ViewGeometryKey;

use crate::native::{KernelNodeSpec, StepGraphComposer};
use crate::operators::routed::GeneralRoutedBinding;
use crate::operators::short_conv::ShortConvBinding;
use crate::operators::streams::{MixDownBinding, MixUpBinding, SinkhornBinding, SinkhornExit};
use crate::planning::{
    AttentionBinding, DenseBinding, EmbeddingBinding, GateSpec, NGramBinding, NGramGateForm,
    ReadoutBinding, RecurrentBinding, RoutedBinding, SelectionBinding, SublayerTail,
};

// ---------------------------------------------------------------------------
// Entry & Conditioning specs & stages (Wave 1)
// ---------------------------------------------------------------------------

pub fn embedding_rows_spec(
    binding: &EmbeddingBinding,
    normalize: bool,
    has_directory: bool,
    precision: PrecisionContract,
) -> entries::embedding_rows::Spec {
    entries::embedding_rows::Spec {
        normalize,
        a: binding.activation,
        ew: binding.table,
        has_directory,
        precision,
    }
}

pub(crate) fn target_embedding_spec(
    plan: &crate::TargetProgramPlan,
    precision: PrecisionContract,
) -> entries::embedding_rows::Spec {
    embedding_rows_spec(
        &plan.embedding(),
        matches!(plan.entry_norm(), Some(crate::EntryNormBinding::Unweighted)),
        false,
        precision,
    )
}

pub fn conditioning_overlay_spec(
    precision: PrecisionContract,
) -> entries::conditioning_overlay::Spec {
    entries::conditioning_overlay::Spec { precision }
}

/// Weighted entry RMS consumes the widened embedding and publishes an F32
/// residual. The activation conversion already happened in `embedding_rows`.
pub fn entry_norm_spec(
    weight: Element,
    precision: PrecisionContract,
) -> entries::readout_features_rows::Spec {
    readout_features_spec(Element::f32(), weight, true, precision)
}

pub struct WeightedEntryNorm {
    pub text_only: bool,
    pub workload: NodeWorkloadMetrics,
}

/// Node handles emitted by [`append_entry_stage`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EntryStageNodes {
    pub embedding: StepNodeId,
    pub norm: Option<StepNodeId>,
    pub conditioning: Vec<StepNodeId>,
    tail: StepNodeId,
}

impl EntryStageNodes {
    /// Final node produced by the entry stage.
    pub fn tail(&self) -> StepNodeId {
        self.tail
    }

    /// The norm writes the alternate residual. An overlay following the
    /// norm must update that buffer, while an earlier one updates its input.
    pub fn conditioning_follows_norm(&self) -> bool {
        self.norm.is_some_and(|node| node != self.tail)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_entry_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    hidden_slot: Option<ScratchSlotId>,
    embedding_workload: NodeWorkloadMetrics,
    weighted_norm: Option<WeightedEntryNorm>,
    overlays: usize,
) -> Result<EntryStageNodes, StepGraphError> {
    let mut emb_spec = KernelNodeSpec::new(
        format!("{prefix}_embedding_rows"),
        composer.device_id(),
        predecessors,
        embedding_workload,
    );
    if let Some(slot) = hidden_slot {
        emb_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let embedding = composer.add_kernel_node(emb_spec)?;

    // Media rows bypass text-only RMS. An all-row RMS sees the overlaid
    // media values. Both precede stream widening and per-layer projection.
    let mut cursor = embedding;
    let mut append = |name, workload| -> Result<StepNodeId, StepGraphError> {
        let mut spec = KernelNodeSpec::new(name, composer.device_id(), vec![cursor], workload);
        if let Some(slot) = hidden_slot {
            spec.scratch_reads.push(slot);
            spec.scratch_writes.push(ScratchWriteSpec {
                slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        cursor = composer.add_kernel_node(spec)?;
        Ok(cursor)
    };
    let (before, after) = match weighted_norm {
        Some(norm) if norm.text_only => (Some(norm.workload), None),
        Some(norm) => (None, Some(norm.workload)),
        None => (None, None),
    };
    let text_norm = before.map(|work| append(format!("{prefix}_entry_norm"), work)).transpose()?;
    let conditioning = (0..overlays)
        .map(|i| append(format!("{prefix}_conditioning_overlay_{i}"), NodeWorkloadMetrics::default()))
        .collect::<Result<_, _>>()?;
    let all_norm = after.map(|work| append(format!("{prefix}_entry_norm"), work)).transpose()?;

    Ok(EntryStageNodes {
        embedding,
        norm: text_norm.or(all_norm),
        conditioning,
        tail: cursor,
    })
}

#[test]
fn weighted_entry_orders_media_and_selects_the_matching_residual() {
    for text_only in [false, true] {
        let mut composer = StepGraphComposer::new(seismic::DeviceId(0), false);
        let entry = append_entry_stage(
            &mut composer,
            "entry",
            Vec::new(),
            None,
            NodeWorkloadMetrics::default(),
            Some(WeightedEntryNorm { text_only, workload: NodeWorkloadMetrics::default() }),
            2,
        ).expect("weighted entry with two conditioning spans");
        let norm = entry.norm.expect("weighted norm");
        let [first, last] = entry.conditioning[..] else { panic!("two overlays") };
        assert!(entry.embedding < first && first < last);
        assert_eq!(entry.conditioning_follows_norm(), text_only);
        if text_only {
            assert!(entry.embedding < norm && norm < first);
            assert_eq!(entry.tail(), last);
        } else {
            assert!(last < norm);
            assert_eq!(entry.tail(), norm);
        }
    }
}

// ---------------------------------------------------------------------------
// Norm / Residual / SublayerTail specs & stages (Wave 1 & 2)
// ---------------------------------------------------------------------------

pub fn post_norm_residual_spec(
    norm: Element,
    precision: PrecisionContract,
) -> entries::post_norm_residual::Spec {
    entries::post_norm_residual::Spec {
        nw: norm,
        precision,
    }
}

pub fn gated_post_norm_residual_spec(
    norm: Element,
    gate: Element,
    precision: PrecisionContract,
) -> entries::gated_post_norm_residual::Spec {
    entries::gated_post_norm_residual::Spec {
        nw: norm,
        gw: gate,
        precision,
    }
}

pub fn moe_tail_spec(norm: Element, precision: PrecisionContract) -> entries::moe_tail::Spec {
    entries::moe_tail::Spec {
        nw: norm,
        precision,
    }
}

pub fn sublayer_tail_post_norm_spec(
    tail: &SublayerTail,
    precision: PrecisionContract,
) -> Option<entries::post_norm_residual::Spec> {
    match tail {
        SublayerTail::PostNorm { norm, .. } => Some(post_norm_residual_spec(*norm, precision)),
        SublayerTail::Residual | SublayerTail::GatedPostNorm { .. } => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_post_norm_residual_stage(
    composer: &mut StepGraphComposer,
    name: impl Into<String>,
    predecessors: Vec<StepNodeId>,
    workload: NodeWorkloadMetrics,
    scratch_reads: Vec<ScratchSlotId>,
    scratch_writes: Vec<ScratchWriteSpec>,
    external_writes: Vec<ViewGeometryKey>,
    cert_inputs: Vec<CertInputEdge>,
) -> Result<StepNodeId, StepGraphError> {
    let mut node = KernelNodeSpec::new(name, composer.device_id(), predecessors, workload);
    node.scratch_reads = scratch_reads;
    node.scratch_writes = scratch_writes;
    node.external_writes = external_writes;
    node.cert_inputs = cert_inputs;
    composer.add_kernel_node(node)
}

#[allow(clippy::too_many_arguments)]
pub fn append_gated_post_norm_residual_stage(
    composer: &mut StepGraphComposer,
    name: impl Into<String>,
    predecessors: Vec<StepNodeId>,
    workload: NodeWorkloadMetrics,
    scratch_reads: Vec<ScratchSlotId>,
    scratch_writes: Vec<ScratchWriteSpec>,
    external_writes: Vec<ViewGeometryKey>,
    cert_inputs: Vec<CertInputEdge>,
) -> Result<StepNodeId, StepGraphError> {
    let mut node = KernelNodeSpec::new(name, composer.device_id(), predecessors, workload);
    node.scratch_reads = scratch_reads;
    node.scratch_writes = scratch_writes;
    node.external_writes = external_writes;
    node.cert_inputs = cert_inputs;
    composer.add_kernel_node(node)
}

#[allow(clippy::too_many_arguments)]
pub fn append_moe_tail_stage(
    composer: &mut StepGraphComposer,
    name: impl Into<String>,
    predecessors: Vec<StepNodeId>,
    workload: NodeWorkloadMetrics,
    scratch_reads: Vec<ScratchSlotId>,
    scratch_writes: Vec<ScratchWriteSpec>,
    external_writes: Vec<ViewGeometryKey>,
    cert_inputs: Vec<CertInputEdge>,
    indirect_grid: Option<IndirectGridSpec>,
) -> Result<StepNodeId, StepGraphError> {
    let mut node = KernelNodeSpec::new(name, composer.device_id(), predecessors, workload);
    node.scratch_reads = scratch_reads;
    node.scratch_writes = scratch_writes;
    node.external_writes = external_writes;
    node.cert_inputs = cert_inputs;
    node.indirect_grid = indirect_grid;
    composer.add_kernel_node(node)
}

// ---------------------------------------------------------------------------
// ShortConv mixer specs & stages (Wave 1: LFM3-1.7B-Q8_0)
// ---------------------------------------------------------------------------

pub fn short_conv_project_spec(
    binding: &ShortConvBinding,
    has_b_scale: bool,
    has_c_scale: bool,
    has_x_scale: bool,
    precision: PrecisionContract,
) -> entries::short_conv_project::Spec {
    entries::short_conv_project::Spec {
        a: binding.activation,
        nw: binding.norm,
        bw: binding.input_gate,
        cw: binding.output_gate,
        xw: binding.value,
        has_b_scale,
        has_c_scale,
        has_x_scale,
        precision,
    }
}

pub fn short_conv_rows_spec(
    binding: &ShortConvBinding,
    precision: PrecisionContract,
) -> entries::short_conv_rows::Spec {
    entries::short_conv_rows::Spec {
        a: binding.activation,
        precision,
    }
}

pub fn short_conv_output_spec(
    binding: &ShortConvBinding,
    unrounded: bool,
    has_output_scale: bool,
    precision: PrecisionContract,
) -> entries::attention_output::Spec {
    attention_output_spec(
        binding.activation,
        binding.output,
        unrounded,
        has_output_scale,
        precision,
    )
}

/// Node handles emitted by [`append_short_conv_stage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShortConvStageNodes {
    pub project: StepNodeId,
    pub conv: StepNodeId,
    pub output: StepNodeId,
    pub tail: Option<StepNodeId>,
}

impl ShortConvStageNodes {
    pub fn tail(self) -> StepNodeId {
        self.tail.unwrap_or(self.output)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_short_conv_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    proj_slot: Option<ScratchSlotId>,
    conv_slot: Option<ScratchSlotId>,
    has_tail_norm: bool,
    project_workload: NodeWorkloadMetrics,
    conv_workload: NodeWorkloadMetrics,
    output_workload: NodeWorkloadMetrics,
    tail_workload: Option<NodeWorkloadMetrics>,
) -> Result<ShortConvStageNodes, StepGraphError> {
    let mut proj_spec = KernelNodeSpec::new(
        format!("{prefix}_short_conv_project"),
        composer.device_id(),
        predecessors,
        project_workload,
    );
    if let Some(slot) = proj_slot {
        proj_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let project = composer.add_kernel_node(proj_spec)?;

    let mut conv_spec = KernelNodeSpec::new(
        format!("{prefix}_short_conv_rows"),
        composer.device_id(),
        vec![project],
        conv_workload,
    );
    if let Some(slot) = proj_slot {
        conv_spec.scratch_reads.push(slot);
    }
    if let Some(slot) = conv_slot {
        conv_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let conv = composer.add_kernel_node(conv_spec)?;

    let mut out_spec = KernelNodeSpec::new(
        format!("{prefix}_short_conv_output"),
        composer.device_id(),
        vec![conv],
        output_workload,
    );
    if let Some(slot) = conv_slot {
        out_spec.scratch_reads.push(slot);
    }
    let output = composer.add_kernel_node(out_spec)?;

    let tail = if has_tail_norm {
        let tail_node = KernelNodeSpec::new(
            format!("{prefix}_short_conv_tail"),
            composer.device_id(),
            vec![output],
            tail_workload.unwrap_or_default(),
        );
        Some(composer.add_kernel_node(tail_node)?)
    } else {
        None
    };

    Ok(ShortConvStageNodes {
        project,
        conv,
        output,
        tail,
    })
}

// ---------------------------------------------------------------------------
// Dense FFN specs & stages (Wave 1)
// ---------------------------------------------------------------------------

fn glu_activation_of(code: i32) -> entries::dense_expand::GluActivation {
    match code {
        1 => entries::dense_expand::GluActivation::Gelu,
        2 => entries::dense_expand::GluActivation::Relu,
        0 => entries::dense_expand::GluActivation::Silu,
        _ => unreachable!("invalid gated activation {code}"),
    }
}

/// Project the family's sum type at the staged scalar ABI. The entry's
/// `where` predicates enforce the same alternatives for direct callers.
pub(crate) fn glu_limits(
    limit: Option<GluLimit>,
) -> (Option<F32Bits>, Option<F32Bits>, Option<F32Bits>) {
    match limit {
        None => (None, None, None),
        Some(GluLimit::Clamp(cap)) => (Some(F32Bits(cap.bits_f32() as u32)), None, None),
        Some(GluLimit::Softcap { gate_cap, up_cap }) => (
            None,
            Some(F32Bits(gate_cap.bits_f32() as u32)),
            Some(F32Bits(up_cap.bits_f32() as u32)),
        ),
    }
}

pub fn dense_expand_spec(
    binding: &DenseBinding,
    has_norm: bool,
    precision: PrecisionContract,
) -> entries::dense_expand::Spec {
    let (glu_limit, gate_cap, up_cap) = glu_limits(binding.limit);
    entries::dense_expand::Spec {
        act: glu_activation_of(binding.function),
        glu_limit,
        gate_cap,
        up_cap,
        a: binding.activation,
        nw: binding.norm,
        gw: binding.gate.unwrap_or(binding.up),
        uw: binding.up,
        has_norm,
        has_gate_scale: binding.scales.gate > 0,
        has_up_scale: binding.scales.up > 0,
        has_gate_bound: false,
        has_up_bound: false,
        precision,
    }
}

pub fn dense_output_spec(
    binding: &DenseBinding,
    has_inject: bool,
    precision: PrecisionContract,
) -> entries::dense_output::Spec {
    entries::dense_output::Spec {
        a: binding.activation,
        dw: binding.down,
        has_inject,
        has_down_scale: binding.scales.down > 0,
        has_down_bound: false,
        precision,
    }
}

pub fn dense_up_spec(
    binding: &DenseBinding,
    has_norm: bool,
    precision: PrecisionContract,
) -> entries::dense_up::Spec {
    let act = match binding.function {
        1 => entries::dense_up::UnaryActivation::Gelu,
        2 => entries::dense_up::UnaryActivation::ReluSq,
        _ => entries::dense_up::UnaryActivation::Silu,
    };
    entries::dense_up::Spec {
        act,
        a: binding.activation,
        nw: binding.norm,
        uw: binding.up,
        has_norm,
        has_up_scale: binding.scales.up > 0,
        precision,
    }
}

pub fn project_rows_spec(
    activation: Element,
    weight: Element,
    output: Element,
    has_weight_scale: bool,
    precision: PrecisionContract,
) -> entries::project_rows::Spec {
    entries::project_rows::Spec {
        a: activation,
        w: weight,
        y: output,
        has_weight_scale,
        has_weight_bound: false,
        precision,
    }
}

/// Node handles emitted by [`append_dense_ffn_stage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DenseFfnStageNodes {
    pub expand: StepNodeId,
    pub output: StepNodeId,
}

#[allow(clippy::too_many_arguments)]
pub fn append_dense_ffn_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    product_slot: Option<ScratchSlotId>,
    expand_workload: NodeWorkloadMetrics,
    output_workload: NodeWorkloadMetrics,
) -> Result<DenseFfnStageNodes, StepGraphError> {
    let mut expand_spec = KernelNodeSpec::new(
        format!("{prefix}_dense_expand"),
        composer.device_id(),
        predecessors,
        expand_workload,
    );
    if let Some(slot) = product_slot {
        expand_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let expand = composer.add_kernel_node(expand_spec)?;

    let mut output_spec = KernelNodeSpec::new(
        format!("{prefix}_dense_output"),
        composer.device_id(),
        vec![expand],
        output_workload,
    );
    if let Some(slot) = product_slot {
        output_spec.scratch_reads.push(slot);
    }
    let output = composer.add_kernel_node(output_spec)?;

    Ok(DenseFfnStageNodes { expand, output })
}

// ---------------------------------------------------------------------------
// Attention specs & stages (Wave 1: full AttentionBinding coverage)
// ---------------------------------------------------------------------------

/// Map a KV history [`Codec`] to its Seismic [`Element`], failing closed on
/// unregistered or unsupported codecs.
pub fn kv_codec_element(codec: Codec) -> Element {
    match codec {
        Codec::Dense { dtype } => Element::dense(dtype),
        Codec::Affine { bits: 8, .. } => Element::named("AffineK8")
            .expect("AffineK8 element must be registered for 8-bit affine KV codec"),
        Codec::Affine { bits: 4, .. } => Element::named("AffineV4")
            .expect("AffineV4 element must be registered for 4-bit affine KV codec"),
        other => panic!("unsupported KV history codec: {other:?}"),
    }
}

/// Resolve the `(K, V)` storage [`Element`]s for an attention layer's KV history.
pub fn kv_history_elements(history: &CodecSpec, fallback: Element) -> (Element, Element) {
    let k = kv_codec_element(history.key);
    let v = match history.value {
        HistoryValue::Own { codec, .. } => kv_codec_element(codec),
        HistoryValue::Key => k,
        HistoryValue::None => fallback,
    };
    (k, v)
}

pub fn attention_project_spec(
    binding: &AttentionBinding,
    mode: entries::attention_project::ProjectMode,
    has_input_norm: bool,
    precision: PrecisionContract,
) -> entries::attention_project::Spec {
    let has_query = !binding.key_value_only;
    let has_gate = !binding.key_value_only && binding.gate().is_some();
    let has_key = binding.key().is_some();
    let has_value = binding.value().is_some();
    let has_iq = binding.indexer_query_rows() > 0;
    let has_ik = binding.indexer_key_rows() > 0;
    entries::attention_project::Spec {
        mode,
        a: binding.activation,
        nw: binding.norm,
        y: binding.activation,
        iy: binding.indexer_key_output(),
        qw: binding.query_segment(),
        gw: binding.gate_segment(),
        kw: binding.key_segment(),
        vw: binding.value_segment(),
        iqw: binding.indexer_query_segment(),
        ikw: binding.indexer_key_segment(),
        has_input_norm,
        has_query_weight: has_query,
        has_gate_weight: has_gate,
        has_key_weight: has_key,
        has_value_weight: has_value,
        has_indexer_query_weight: has_iq,
        has_indexer_key_weight: has_ik,
        has_query_scale: false,
        has_gate_scale: false,
        has_key_scale: false,
        has_value_scale: false,
        has_query_bound: false,
        has_gate_bound: false,
        has_key_bound: false,
        has_value_bound: false,
        has_query_out: has_query,
        has_gate_out: has_gate,
        has_key_out: has_key,
        has_value_out: has_value,
        has_indexer_query_out: has_iq,
        has_indexer_key_out: has_ik,
        precision,
    }
}

/// The selected-read query projects from exactly one normalized input.
pub(crate) fn rank_indexer_query(binding: &AttentionBinding) -> Option<Element> {
    binding.selection
        .filter(|sel| matches!(sel.indexer.input, magnitude_family_contracts::IndexerInput::QueryRank))
        .map(|sel| sel.indexer.query)
}

/// Secondary `attention_project` spec for a low-rank query's `up` projection
/// (`QueryProjection::LowRank`), normalizing the widened `qr` row by `lr.norm`.
pub fn attention_low_rank_query_up_spec(
    binding: &AttentionBinding,
    precision: PrecisionContract,
) -> Option<entries::attention_project::Spec> {
    let lr = binding.low_rank_query?;
    let iq = rank_indexer_query(binding);
    Some(entries::attention_project::Spec {
        mode: entries::attention_project::ProjectMode::Full,
        a: binding.activation,
        nw: lr.norm,
        y: binding.activation,
        iy: binding.activation,
        qw: binding.query,
        gw: binding.query,
        kw: binding.query,
        vw: binding.query,
        iqw: iq.unwrap_or(binding.query),
        ikw: binding.query,
        has_input_norm: true,
        has_query_weight: true,
        has_gate_weight: false,
        has_key_weight: false,
        has_value_weight: false,
        has_indexer_query_weight: iq.is_some(),
        has_indexer_key_weight: false,
        has_query_scale: false,
        has_gate_scale: false,
        has_key_scale: false,
        has_value_scale: false,
        has_query_bound: false,
        has_gate_bound: false,
        has_key_bound: false,
        has_value_bound: false,
        has_query_out: true,
        has_gate_out: false,
        has_key_out: false,
        has_value_out: false,
        has_indexer_query_out: iq.is_some(),
        has_indexer_key_out: false,
        precision,
    })
}

pub fn attention_append_spec_from_binding(
    binding: &AttentionBinding,
    precision: PrecisionContract,
) -> entries::attention_append::Spec {
    let form = &binding.shape.form;
    let (k, v) = kv_history_elements(&binding.history, binding.activation);
    let rotary_layout = if form.rotary_adjacent {
        entries::attention_append::RotaryLayout::Adjacent
    } else {
        entries::attention_append::RotaryLayout::HalfSplit
    };
    let rotary_placement = if form.rotary_trailing {
        entries::attention_append::RotaryPlacement::Trailing
    } else {
        entries::attention_append::RotaryPlacement::Leading
    };
    entries::attention_append::Spec {
        rotary_layout,
        rotary_placement,
        stored_key_value: form.stored_key(),
        key_rounding: binding.shape.key_rounding.rounds(),
        a: binding.activation,
        k,
        v,
        has_fresh_v: form.projects_values(),
        has_key_norm: form.key_norm,
        has_value_norm: form.value_norm,
        has_history_v: !form.stored_key(),
        precision,
    }
}

/// Derive a complete `attention_kv::Spec` directly from [`AttentionBinding`]
/// with zero hardcoded placeholders: rotary layout/placement, output rotary,
/// stored-key values, key rounding, KV codec reprs, Q/K/V head norms, gate,
/// sinks, selection, and picked-row reads.
pub fn attention_kv_spec_from_binding(
    binding: &AttentionBinding,
    precision: PrecisionContract,
) -> entries::attention_kv::Spec {
    let form = &binding.shape.form;
    let (k, v) = kv_history_elements(&binding.history, binding.activation);
    let rotary_layout = if form.rotary_adjacent {
        entries::attention_kv::RotaryLayout::Adjacent
    } else {
        entries::attention_kv::RotaryLayout::HalfSplit
    };
    let rotary_placement = if form.rotary_trailing {
        entries::attention_kv::RotaryPlacement::Trailing
    } else {
        entries::attention_kv::RotaryPlacement::Leading
    };
    entries::attention_kv::Spec {
        rotary_layout,
        rotary_placement,
        output_rotary: form.output_rotary,
        stored_key_value: form.stored_key(),
        key_rounding: binding.shape.key_rounding.rounds(),
        gate_fn: entries::attention_kv::GateFunction::Sigmoid,
        interleaved_gate: matches!(form.gate, GateSpec::Interleaved),
        a: binding.activation,
        k,
        v,
        has_gate: matches!(form.gate, GateSpec::Separate(..)),
        has_fresh_k: form.is_fresh(),
        has_fresh_v: form.projects_values(),
        has_query_norm: form.query_norm,
        has_key_norm: form.key_norm,
        has_value_norm: form.value_norm,
        has_sinks: form.sinks,
        has_selection: binding.selection.is_some(),
        has_selected_rows: binding.picked.is_some(),
        has_selected: binding.picked.is_some(),
        has_history_v: !form.stored_key(),
        precision,
    }
}

pub fn attention_output_spec(
    activation: Element,
    output_weight: Element,
    unrounded: bool,
    has_output_scale: bool,
    precision: PrecisionContract,
) -> entries::attention_output::Spec {
    entries::attention_output::Spec {
        unrounded,
        a: activation,
        ow: output_weight,
        has_output_scale,
        has_output_bound: false,
        precision,
    }
}

pub fn attention_output_spec_from_binding(
    binding: &AttentionBinding,
    unrounded: bool,
    has_output_scale: bool,
    precision: PrecisionContract,
) -> entries::attention_output::Spec {
    attention_output_spec(
        binding.activation,
        binding.output,
        unrounded,
        has_output_scale,
        precision,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn attention_kv_spec(
    activation: Element,
    key_repr: Element,
    value_repr: Element,
    rotary_layout: entries::attention_kv::RotaryLayout,
    rotary_placement: entries::attention_kv::RotaryPlacement,
    has_gate: bool,
    has_sinks: bool,
    has_selection: bool,
    precision: PrecisionContract,
) -> entries::attention_kv::Spec {
    entries::attention_kv::Spec {
        rotary_layout,
        rotary_placement,
        output_rotary: false,
        stored_key_value: false,
        key_rounding: false,
        gate_fn: entries::attention_kv::GateFunction::Sigmoid,
        interleaved_gate: false,
        a: activation,
        k: key_repr,
        v: value_repr,
        has_gate,
        has_fresh_k: true,
        has_fresh_v: true,
        has_query_norm: false,
        has_key_norm: false,
        has_value_norm: false,
        has_sinks,
        has_selection,
        has_selected_rows: false,
        has_selected: false,
        has_history_v: true,
        precision,
    }
}

/// Node handles emitted by [`append_attention_stage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionStageNodes {
    pub project: StepNodeId,
    pub kv: StepNodeId,
    pub output: StepNodeId,
}

#[allow(clippy::too_many_arguments)]
pub fn append_attention_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    cascade_groups: Vec<SharedPrefixGroup>,
    project_workload: NodeWorkloadMetrics,
    kv_workload: NodeWorkloadMetrics,
    output_workload: NodeWorkloadMetrics,
) -> Result<AttentionStageNodes, StepGraphError> {
    let project = composer.add_kernel_node(KernelNodeSpec::new(
        format!("{prefix}_attention_project"),
        composer.device_id(),
        predecessors,
        project_workload,
    ))?;

    let mut kv_spec = KernelNodeSpec::new(
        format!("{prefix}_attention_kv"),
        composer.device_id(),
        vec![project],
        kv_workload,
    );
    kv_spec.cascade_groups = cascade_groups;
    let kv = composer.add_kernel_node(kv_spec)?;

    let out_spec = KernelNodeSpec::new(
        format!("{prefix}_attention_output"),
        composer.device_id(),
        vec![kv],
        output_workload,
    );
    let output = composer.add_kernel_node(out_spec)?;

    Ok(AttentionStageNodes {
        project,
        kv,
        output,
    })
}

/// Standalone `attention_project` spec for a selected read's indexer Q & K
/// projections when not fused into the main 6-segment `attention_project`
/// (`!binding.fuses_selection_projections()`).
pub fn attention_selection_project_spec(
    binding: &AttentionBinding,
    has_input_norm: bool,
    precision: PrecisionContract,
) -> Option<entries::attention_project::Spec> {
    let sel = binding.selection?;
    if binding.fuses_selection_projections() {
        return None;
    }
    indexer_projection_spec(
        binding,
        has_input_norm,
        rank_indexer_query(binding).is_none().then_some(sel.indexer.query),
        Some(sel.keys.projection),
        precision,
    )
}

/// Project the optional per-head scores and per-key gate together. They share
/// the normalized hidden row. IQ produces activations, IK produces F32.
pub fn attention_selection_auxiliary_spec(
    binding: &AttentionBinding,
    has_input_norm: bool,
    precision: PrecisionContract,
) -> Option<entries::attention_project::Spec> {
    let sel = binding.selection?;
    indexer_projection_spec(
        binding,
        has_input_norm,
        sel.indexer.head_weights,
        sel.keys.gate,
        precision,
    )
}

fn indexer_projection_spec(
    binding: &AttentionBinding,
    has_input_norm: bool,
    iq: Option<Element>,
    ik: Option<Element>,
    precision: PrecisionContract,
) -> Option<entries::attention_project::Spec> {
    projection_pair_spec(binding, has_input_norm, ProjectionPair::Indexer(iq, ik), precision)
}

// The Q/G pair admits scaled and bounded weights. IQ/IK independently
// select the output element, but cannot apply either weight correction.
enum ProjectionPair {
    Scaled(Option<Element>, Option<Element>),
    Indexer(Option<Element>, Option<Element>),
}

fn projection_pair_spec(
    binding: &AttentionBinding,
    has_input_norm: bool,
    pair: ProjectionPair,
    precision: PrecisionContract,
) -> Option<entries::attention_project::Spec> {
    let (q, g, iq, ik) = match pair {
        ProjectionPair::Scaled(q, g) => (q, g, None, None),
        ProjectionPair::Indexer(iq, ik) => (None, None, iq, ik),
    };
    let present = q.or(g).or(iq).or(ik)?;
    Some(entries::attention_project::Spec {
        mode: entries::attention_project::ProjectMode::Full,
        a: binding.activation,
        nw: binding.norm,
        y: binding.activation,
        iy: Element::f32(),
        qw: q.unwrap_or(present),
        gw: g.unwrap_or(present),
        kw: present,
        vw: present,
        iqw: iq.unwrap_or(present),
        ikw: ik.unwrap_or(present),
        has_input_norm,
        has_query_weight: q.is_some(),
        has_gate_weight: g.is_some(),
        has_key_weight: false,
        has_value_weight: false,
        has_indexer_query_weight: iq.is_some(),
        has_indexer_key_weight: ik.is_some(),
        has_query_scale: false,
        has_gate_scale: false,
        has_key_scale: false,
        has_value_scale: false,
        has_query_bound: false,
        has_gate_bound: false,
        has_key_bound: false,
        has_value_bound: false,
        has_query_out: q.is_some(),
        has_gate_out: g.is_some(),
        has_key_out: false,
        has_value_out: false,
        has_indexer_query_out: iq.is_some(),
        has_indexer_key_out: ik.is_some(),
        precision,
    })
}

/// Derive `pool_rows::Spec` for a selected read's pooled indexer keys.
pub fn pool_rows_spec_from_selection(
    binding: &AttentionBinding,
    sel: &SelectionBinding,
    precision: PrecisionContract,
) -> entries::pool_rows::Spec {
    let mode = if sel.keys.gate.is_some() {
        entries::pool_rows::PoolMode::SoftmaxGated
    } else {
        entries::pool_rows::PoolMode::Mean
    };
    let norm = if sel.keys.token_norm {
        entries::pool_rows::PoolNorm::Token
    } else {
        entries::pool_rows::PoolNorm::Pooled
    };
    let layout = if binding.shape.form.rotary_adjacent {
        entries::pool_rows::RotaryLayout::Adjacent
    } else {
        entries::pool_rows::RotaryLayout::HalfSplit
    };
    let placement = if binding.shape.form.rotary_trailing {
        entries::pool_rows::RotaryPlacement::Trailing
    } else {
        entries::pool_rows::RotaryPlacement::Leading
    };
    entries::pool_rows::Spec {
        rate: sel.shape.block as u32,
        mode,
        norm,
        layout,
        placement,
        round_in_act: sel.indexer.key_rounding.rounds(),
        a: binding.activation,
        y: Element::f32(),
        has_g: sel.keys.gate.is_some(),
        has_position: sel.keys.place,
        has_bias: sel.keys.token_norm,
        precision,
    }
}

/// Derive `indexer_score::Spec` for a selected read's pooled-key indexer.
pub fn indexer_score_spec_from_selection(
    binding: &AttentionBinding,
    sel: &SelectionBinding,
    precision: PrecisionContract,
) -> entries::indexer_score::Spec {
    indexer_score_spec(binding, &sel.indexer, precision)
}

fn indexer_score_spec(
    binding: &AttentionBinding,
    indexer: &crate::IndexerBinding,
    precision: PrecisionContract,
) -> entries::indexer_score::Spec {
    let layout = if binding.shape.form.rotary_adjacent {
        entries::indexer_score::RotaryLayout::Adjacent
    } else {
        entries::indexer_score::RotaryLayout::HalfSplit
    };
    let placement = if binding.shape.form.rotary_trailing {
        entries::indexer_score::RotaryPlacement::Trailing
    } else {
        entries::indexer_score::RotaryPlacement::Leading
    };
    entries::indexer_score::Spec {
        layout,
        placement,
        rounding: indexer.query_rounding.rounds(),
        a: binding.activation,
        has_query_norm: indexer.query_norm > 0,
        has_head_weights: indexer.head_weights.is_some(),
        precision,
    }
}

/// Derive `rows_topk::Spec` for a selected read's top-K unit selection.
pub fn rows_topk_spec_from_selection(
    sel: &SelectionBinding,
    precision: PrecisionContract,
) -> entries::rows_topk::Spec {
    entries::rows_topk::Spec {
        k: sel.indexer.top as u32,
        precision,
    }
}

/// Derive `unit_reads::Spec` for converting picked units into a WorkList bitmap.
pub fn unit_reads_spec(has_bitmap: bool, precision: PrecisionContract) -> entries::unit_reads::Spec {
    entries::unit_reads::Spec {
        has_bitmap,
        precision,
    }
}

/// Node handles for a QSA pooled indexer selection sub-stage preceding `attention_kv`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionSelectionStageNodes {
    /// Separate `attention_project` for indexer Q/K when not fused into the main projection.
    pub project: Option<StepNodeId>,
    /// A single projection for whichever of the pool gate and head weights exist.
    pub auxiliary: Option<StepNodeId>,
    pub pool: StepNodeId,
    pub score: StepNodeId,
    pub topk: StepNodeId,
    pub reads: StepNodeId,
}

/// Logical slots and physical buffers use the same declaration. A shape can
/// occur in several blocks with different optional channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectionAuxiliary<T> {
    pub gate: Option<T>,
    pub head_weights: Option<T>,
}

impl<T> Default for SelectionAuxiliary<T> {
    fn default() -> Self {
        Self {
            gate: None,
            head_weights: None,
        }
    }
}

impl<T> SelectionAuxiliary<T> {
    pub(crate) fn reserve<E>(
        &mut self,
        sel: &SelectionBinding,
        activation: Element,
        mut allocate: impl FnMut(Element, u64) -> Result<T, E>,
    ) -> Result<(), E> {
        if sel.keys.gate.is_some() && self.gate.is_none() {
            self.gate = Some(allocate(Element::f32(), sel.indexer.width)?);
        }
        if sel.indexer.head_weights.is_some() && self.head_weights.is_none() {
            self.head_weights = Some(allocate(activation, sel.indexer.heads)?);
        }
        Ok(())
    }

    pub(crate) fn for_block(&self, sel: &SelectionBinding) -> SelectionAuxiliary<&T> {
        SelectionAuxiliary {
            gate: sel
                .keys
                .gate
                .map(|_| self.gate.as_ref().expect("reserved indexer gate")),
            head_weights: sel.indexer.head_weights.map(|_| {
                self.head_weights
                    .as_ref()
                    .expect("reserved indexer head weights")
            }),
        }
    }
}

/// Configuration for appending a QSA pooled indexer selection sub-stage inside
/// [`append_attention_full_stage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionSelectionStageConfig {
    pub rank_query: Option<ScratchSlotId>,
    pub separate_project: bool,
    pub selection_slot: Option<ScratchSlotId>,
    pub auxiliary: SelectionAuxiliary<ScratchSlotId>,
}

/// Intermediate rows shared by the logical graph, sizing, and live allocation.
/// Rank rows cross the activation boundary before widening for RMS normalization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryRankScratch<T> {
    pub down: T,
    pub wide: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionStaging<T> {
    pub rank: Option<QueryRankScratch<T>>,
    pub projected: Option<T>,
    pub attended_query: Option<T>,
    pub grouped_output: Option<T>,
}

impl<T> AttentionStaging<T> {
    pub(crate) fn allocate<E>(
        binding: &AttentionBinding,
        mut allocate: impl FnMut(Element, u64) -> Result<T, E>,
    ) -> Result<Self, E> {
        let a = binding.activation;
        Ok(Self {
            rank: binding.low_rank_query.map(|lr| Ok(QueryRankScratch {
                down: allocate(a, lr.rank)?,
                wide: allocate(Element::f32(), lr.rank)?,
            })).transpose()?,
            projected: binding.absorbed().map(|_| allocate(a, binding.query_rows())).transpose()?,
            attended_query: (binding.low_rank_query.is_some() || binding.absorbed().is_some())
                .then(|| allocate(a, binding.shape.query_rows())).transpose()?,
            grouped_output: binding.grouped.map(|out| {
                allocate(a, out.shape.groups * out.shape.rank)
            }).transpose()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryRankNodes {
    pub down: StepNodeId,
    pub wide: StepNodeId,
    pub up: StepNodeId,
}

/// Full attention stage node handles (with optional explicit append, selection, and tail).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AttentionFullStageNodes {
    pub project: StepNodeId,
    pub rank: Option<QueryRankNodes>,
    pub absorb: Option<StepNodeId>,
    pub grouped_output: Option<StepNodeId>,
    pub selection: Option<AttentionSelectionStageNodes>,
    pub picked: Option<PickedStageNodes>,
    pub append: Option<StepNodeId>,
    pub kv: StepNodeId,
    pub output: StepNodeId,
    pub tail: Option<StepNodeId>,
}

impl AttentionFullStageNodes {
    pub fn tail(self) -> StepNodeId {
        self.tail.unwrap_or(self.output)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_attention_full_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    qkv_slot: Option<ScratchSlotId>,
    attended_slot: Option<ScratchSlotId>,
    binding: &AttentionBinding,
    staging: AttentionStaging<ScratchSlotId>,
    selection_cfg: Option<AttentionSelectionStageConfig>,
    picked_cfg: Option<PickedStageConfig>,
    cascade_groups: Vec<SharedPrefixGroup>,
    has_append: bool,
    has_tail_norm: bool,
    project_workload: NodeWorkloadMetrics,
    append_workload: Option<NodeWorkloadMetrics>,
    kv_workload: NodeWorkloadMetrics,
    output_workload: NodeWorkloadMetrics,
    tail_workload: Option<NodeWorkloadMetrics>,
) -> Result<AttentionFullStageNodes, StepGraphError> {
    let picked_inputs = match picked_cfg {
        Some(PickedStageConfig::Index { .. }) => predecessors.clone(),
        _ => Vec::new(),
    };
    let auxiliary_inputs = selection_cfg.and_then(|cfg| {
        cfg.auxiliary
            .gate
            .or(cfg.auxiliary.head_weights)
            .map(|_| predecessors.clone())
    });
    let mut proj_spec = KernelNodeSpec::new(
        format!("{prefix}_attention_project"),
        composer.device_id(),
        predecessors,
        project_workload,
    );
    if let Some(slot) = qkv_slot {
        proj_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    if let Some(cfg) = selection_cfg {
        if !cfg.separate_project {
            if let Some(slot) = cfg.selection_slot {
                proj_spec.scratch_writes.push(ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            }
        }
    }
    let write = |slot| ScratchWriteSpec {
        slot,
        coverage: WriteCoverageProof::FullDenseRange,
        publish_obligation: None,
    };
    if let Some(rank) = staging.rank {
        proj_spec.scratch_writes.push(write(rank.down));
    } else if let Some(projected) = staging.projected {
        proj_spec.scratch_writes.push(write(projected));
    }
    let project = composer.add_kernel_node(proj_spec)?;
    let rank = if let Some(slots) = staging.rank {
        let mut widen = KernelNodeSpec::new(
            format!("{prefix}_query_widen"), composer.device_id(), vec![project],
            NodeWorkloadMetrics::default(),
        );
        widen.scratch_reads.push(slots.down);
        widen.scratch_writes.push(write(slots.wide));
        let wide = composer.add_kernel_node(widen)?;
        let mut up = KernelNodeSpec::new(
            format!("{prefix}_query_up"), composer.device_id(), vec![wide],
            NodeWorkloadMetrics::default(),
        );
        up.scratch_reads.push(slots.wide);
        up.scratch_writes.extend(selection_cfg.and_then(|cfg| cfg.rank_query).map(write));
        up.scratch_writes.extend(staging.projected.or(staging.attended_query).map(write));
        Some(QueryRankNodes { down: project, wide, up: composer.add_kernel_node(up)? })
    } else {
        None
    };
    let query = rank.map_or(project, |r| r.up);
    let absorb = if let Some(projected) = staging.projected {
        let mut spec = KernelNodeSpec::new(
            format!("{prefix}_query_keys"), composer.device_id(), vec![query],
            NodeWorkloadMetrics::default(),
        );
        spec.scratch_reads.push(projected);
        spec.scratch_writes.extend(staging.attended_query.map(write));
        Some(composer.add_kernel_node(spec)?)
    } else {
        None
    };

    let selection = if let Some(cfg) = selection_cfg {
        let sel_project = if cfg.separate_project {
            let mut sp_spec = KernelNodeSpec::new(
                format!("{prefix}_indexer_project"),
                composer.device_id(),
                vec![project],
                NodeWorkloadMetrics::default(),
            );
            if let Some(slot) = cfg.selection_slot {
                sp_spec.scratch_writes.push(ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            }
            Some(composer.add_kernel_node(sp_spec)?)
        } else {
            None
        };

        let auxiliary = if let Some(inputs) = auxiliary_inputs {
            let mut spec = KernelNodeSpec::new(
                format!("{prefix}_indexer_auxiliary"),
                composer.device_id(),
                inputs,
                NodeWorkloadMetrics::default(),
            );
            for slot in [cfg.auxiliary.gate, cfg.auxiliary.head_weights]
                .into_iter()
                .flatten()
            {
                spec.scratch_writes.push(ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            }
            Some(composer.add_kernel_node(spec)?)
        } else {
            None
        };

        let mut pool_inputs = vec![sel_project.unwrap_or(project)];
        if cfg.auxiliary.gate.is_some() {
            pool_inputs.extend(auxiliary);
        }
        let mut pool_spec = KernelNodeSpec::new(
            format!("{prefix}_pool_rows"),
            composer.device_id(),
            pool_inputs,
            NodeWorkloadMetrics::default(),
        );
        pool_spec.scratch_reads.extend(cfg.auxiliary.gate);
        if let Some(slot) = cfg.selection_slot {
            pool_spec.scratch_reads.push(slot);
            pool_spec.scratch_writes.push(ScratchWriteSpec {
                slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        let pool = composer.add_kernel_node(pool_spec)?;

        let mut score_inputs = vec![pool];
        if rank_indexer_query(binding).is_some() {
            score_inputs.push(rank.expect("indexer consumes the normalized rank").up);
        }
        if cfg.auxiliary.head_weights.is_some() && cfg.auxiliary.gate.is_none() {
            score_inputs.extend(auxiliary);
        }
        let mut score_spec = KernelNodeSpec::new(
            format!("{prefix}_indexer_score"),
            composer.device_id(),
            score_inputs,
            NodeWorkloadMetrics::default(),
        );
        score_spec.scratch_reads.extend(cfg.auxiliary.head_weights);
        score_spec.scratch_reads.extend(cfg.rank_query);
        if let Some(slot) = cfg.selection_slot {
            score_spec.scratch_reads.push(slot);
            score_spec.scratch_writes.push(ScratchWriteSpec {
                slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        let score = composer.add_kernel_node(score_spec)?;

        let mut topk_spec = KernelNodeSpec::new(
            format!("{prefix}_rows_topk"),
            composer.device_id(),
            vec![score],
            NodeWorkloadMetrics::default(),
        );
        if let Some(slot) = cfg.selection_slot {
            topk_spec.scratch_reads.push(slot);
            topk_spec.scratch_writes.push(ScratchWriteSpec {
                slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        let topk = composer.add_kernel_node(topk_spec)?;

        let mut reads_spec = KernelNodeSpec::new(
            format!("{prefix}_unit_reads"),
            composer.device_id(),
            vec![topk],
            NodeWorkloadMetrics::default(),
        );
        if let Some(slot) = cfg.selection_slot {
            reads_spec.scratch_reads.push(slot);
            reads_spec.scratch_writes.push(ScratchWriteSpec {
                slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        let reads = composer.add_kernel_node(reads_spec)?;

        Some(AttentionSelectionStageNodes {
            project: sel_project,
            auxiliary,
            pool,
            score,
            topk,
            reads,
        })
    } else {
        None
    };

    let append = if has_append {
        let mut app_spec = KernelNodeSpec::new(
            format!("{prefix}_attention_append"),
            composer.device_id(),
            vec![project],
            append_workload.unwrap_or_default(),
        );
        if let Some(slot) = qkv_slot {
            app_spec.scratch_reads.push(slot);
        }
        Some(composer.add_kernel_node(app_spec)?)
    } else {
        None
    };

    let mut kv_preds = vec![absorb.unwrap_or(query)];
    kv_preds.extend(append);
    if let Some(sel_nodes) = selection {
        kv_preds.push(sel_nodes.reads);
    }
    let picked = match picked_cfg {
        Some(cfg) => cfg.append(
            composer,
            prefix,
            picked_inputs,
            rank.zip(staging.rank).map(|(nodes, slots)| (nodes.wide, slots.wide)),
        )?,
        None => None,
    };
    if let Some(nodes) = picked {
        kv_preds.push(nodes.topk);
        // The next block may restrict its indexer to this producer's pool.
        kv_preds.extend(nodes.candidates.map(|c| c.rows));
    }
    let mut kv_spec = KernelNodeSpec::new(
        format!("{prefix}_attention_kv"),
        composer.device_id(),
        kv_preds,
        kv_workload,
    );
    kv_spec.cascade_groups = cascade_groups;
    kv_spec.scratch_reads.extend(staging.attended_query);
    kv_spec.scratch_reads.extend(picked_cfg.map(PickedStageConfig::picks));
    if let Some(slot) = qkv_slot {
        kv_spec.scratch_reads.push(slot);
    }
    if let Some(cfg) = selection_cfg {
        if let Some(slot) = cfg.selection_slot {
            kv_spec.scratch_reads.push(slot);
        }
    }
    if let Some(slot) = attended_slot {
        kv_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let kv = composer.add_kernel_node(kv_spec)?;

    let grouped_output = if let Some(slot) = staging.grouped_output {
        let mut spec = KernelNodeSpec::new(
            format!("{prefix}_grouped_output"), composer.device_id(), vec![kv],
            NodeWorkloadMetrics::default(),
        );
        spec.scratch_reads.extend(attended_slot);
        spec.scratch_writes.push(write(slot));
        Some(composer.add_kernel_node(spec)?)
    } else {
        None
    };
    let mut out_spec = KernelNodeSpec::new(
        format!("{prefix}_attention_output"),
        composer.device_id(),
        vec![grouped_output.unwrap_or(kv)],
        output_workload,
    );
    out_spec.scratch_reads.extend(staging.grouped_output.or(attended_slot));
    let output = composer.add_kernel_node(out_spec)?;

    let tail = if has_tail_norm {
        let tail_node = KernelNodeSpec::new(
            format!("{prefix}_attention_tail"),
            composer.device_id(),
            vec![output],
            tail_workload.unwrap_or_default(),
        );
        Some(composer.add_kernel_node(tail_node)?)
    } else {
        None
    };

    Ok(AttentionFullStageNodes {
        project,
        rank,
        absorb,
        grouped_output,
        selection,
        picked,
        append,
        kv,
        output,
        tail,
    })
}

// ---------------------------------------------------------------------------
// Gated Delta / Recurrent specs & stages (Wave 2: Qwen3.5-4B)
// ---------------------------------------------------------------------------

pub fn gated_delta_project_spec(
    binding: &RecurrentBinding,
    has_input_norm: bool,
    precision: PrecisionContract,
) -> entries::gated_delta_project::Spec {
    entries::gated_delta_project::Spec {
        a: binding.activation,
        nw: binding.norm,
        qw: binding.qkv,
        gw: binding.gate,
        aw: binding.alpha,
        bw: binding.beta,
        has_input_norm,
        has_qkv_bound: false,
        has_gate_bound: false,
        precision,
    }
}

pub fn gated_delta_spec(
    grouped: bool,
    gate_fn: entries::gated_delta::GateFunction,
    activation: Element,
    recurrent_norm: Element,
    precision: PrecisionContract,
) -> entries::gated_delta::Spec {
    entries::gated_delta::Spec {
        grouped,
        gate_fn,
        a: activation,
        rn: recurrent_norm,
        precision,
    }
}

pub fn gated_delta_spec_from_binding(
    binding: &RecurrentBinding,
    precision: PrecisionContract,
) -> entries::gated_delta::Spec {
    let gate_fn = if binding.gate_function == 1 {
        entries::gated_delta::GateFunction::Sigmoid
    } else {
        entries::gated_delta::GateFunction::Silu
    };
    gated_delta_spec(
        binding.grouped,
        gate_fn,
        binding.activation,
        binding.recurrent_norm,
        precision,
    )
}

pub fn kimi_delta_spec_from_binding(
    binding: &RecurrentBinding,
    precision: PrecisionContract,
) -> entries::kimi_delta::Spec {
    let gate_fn = if binding.gate_function == 1 {
        entries::kimi_delta::GateFunction::Sigmoid
    } else {
        entries::kimi_delta::GateFunction::Silu
    };
    entries::kimi_delta::Spec {
        grouped: binding.grouped,
        gate_fn,
        a: binding.activation,
        rn: binding.recurrent_norm,
        precision,
    }
}

pub fn recurrent_output_spec(
    binding: &RecurrentBinding,
    unrounded: bool,
    has_output_scale: bool,
    precision: PrecisionContract,
) -> entries::attention_output::Spec {
    attention_output_spec(
        binding.activation,
        binding.output,
        unrounded,
        has_output_scale,
        precision,
    )
}

/// Node handles emitted by [`append_gated_delta_stage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatedDeltaStageNodes {
    pub project: StepNodeId,
    pub step: StepNodeId,
}

pub fn append_gated_delta_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    project_workload: NodeWorkloadMetrics,
    step_workload: NodeWorkloadMetrics,
) -> Result<GatedDeltaStageNodes, StepGraphError> {
    let project = composer.add_kernel_node(KernelNodeSpec::new(
        format!("{prefix}_gated_delta_project"),
        composer.device_id(),
        predecessors,
        project_workload,
    ))?;
    let step_spec = KernelNodeSpec::new(
        format!("{prefix}_gated_delta"),
        composer.device_id(),
        vec![project],
        step_workload,
    );
    let step = composer.add_kernel_node(step_spec)?;
    Ok(GatedDeltaStageNodes { project, step })
}

/// Full recurrent stage node handles (`project -> delta_step -> output`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrentExpansionNodes {
    pub gate: StepNodeId,
    pub decay: StepNodeId,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrentStageNodes {
    pub project: StepNodeId,
    pub expand: Option<RecurrentExpansionNodes>,
    pub step: StepNodeId,
    pub output: StepNodeId,
}

#[allow(clippy::too_many_arguments)]
pub fn append_recurrent_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    proj_slot: Option<ScratchSlotId>,
    state_out_slot: Option<ScratchSlotId>,
    expansion: Option<[ScratchSlotId; 2]>,
    project_workload: NodeWorkloadMetrics,
    step_workload: NodeWorkloadMetrics,
    output_workload: NodeWorkloadMetrics,
) -> Result<RecurrentStageNodes, StepGraphError> {
    let entry = if expansion.is_some() { "kimi_delta" } else { "gated_delta" };
    let mut proj_spec = KernelNodeSpec::new(
        format!("{prefix}_{entry}_project"),
        composer.device_id(),
        predecessors,
        project_workload,
    );
    if let Some(slot) = proj_slot {
        proj_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let project = composer.add_kernel_node(proj_spec)?;

    let mut inputs = vec![project];
    let expand = if let Some([gate, decay]) = expansion {
        let mut project_up = |label: &str, slot| {
            let mut up = KernelNodeSpec::new(
                format!("{prefix}_{entry}_{label}"),
                composer.device_id(),
                vec![project],
                NodeWorkloadMetrics::default(),
            );
            up.scratch_reads.extend(proj_slot);
            up.scratch_writes.push(ScratchWriteSpec {
                slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
            composer.add_kernel_node(up)
        };
        let gate = project_up("gate", gate)?;
        let decay = project_up("decay", decay)?;
        inputs.extend([gate, decay]);
        Some(RecurrentExpansionNodes { gate, decay })
    } else {
        None
    };
    let mut step_spec = KernelNodeSpec::new(
        format!("{prefix}_{entry}"),
        composer.device_id(),
        inputs,
        step_workload,
    );
    step_spec.scratch_reads.extend(expansion.into_iter().flatten());
    if let Some(slot) = proj_slot {
        step_spec.scratch_reads.push(slot);
    }
    if let Some(slot) = state_out_slot {
        step_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let step = composer.add_kernel_node(step_spec)?;

    let mut out_spec = KernelNodeSpec::new(
        format!("{prefix}_recurrent_output"),
        composer.device_id(),
        vec![step],
        output_workload,
    );
    if let Some(slot) = state_out_slot {
        out_spec.scratch_reads.push(slot);
    }
    let output = composer.add_kernel_node(out_spec)?;

    Ok(RecurrentStageNodes {
        project,
        expand,
        step,
        output,
    })
}

// ---------------------------------------------------------------------------
// Routed & GeneralRouted MoE specs & stages (Wave 3: Qwen4-35B-A3B-NVFP4)
// ---------------------------------------------------------------------------

pub fn routed_route_spec(
    binding: &RoutedBinding,
    has_norm: bool,
    precision: PrecisionContract,
) -> entries::routed_route::Spec {
    entries::routed_route::Spec {
        k: u32::try_from(binding.selected).expect("selected experts fit the staged route width"),
        normalize: binding.normalize_selected,
        a: binding.activation,
        nw: binding.norm,
        rw: binding.router,
        srw: binding.router,
        has_norm,
        has_expert_scale: binding.scales.down > 0,
        precision,
    }
}

pub fn routed_route_shared_spec(
    binding: &RoutedBinding,
    has_norm: bool,
    precision: PrecisionContract,
) -> entries::routed_route_shared::Spec {
    entries::routed_route_shared::Spec {
        k: u32::try_from(binding.selected).expect("selected experts fit the staged route width"),
        normalize: binding.normalize_selected,
        a: binding.activation,
        nw: binding.norm,
        rw: binding.router,
        srw: binding.router,
        sgw: binding.shared_gate,
        suw: binding.shared_up,
        has_norm,
        has_expert_scale: binding.scales.down > 0,
        precision,
    }
}

pub fn routed_route_streamed_spec(
    binding: &RoutedBinding,
    has_norm: bool,
    precision: PrecisionContract,
) -> entries::routed_route_streamed::Spec {
    entries::routed_route_streamed::Spec {
        k: u32::try_from(binding.selected).expect("selected experts fit the staged route width"),
        normalize: binding.normalize_selected,
        a: binding.activation,
        nw: binding.norm,
        rw: binding.router,
        srw: binding.router,
        sg: binding.expert_gate,
        su: binding.expert_up,
        sd: binding.expert_down,
        has_norm,
        has_forced_routes: false,
        has_expert_scale: binding.scales.down > 0,
        precision,
    }
}

pub fn routed_expand_spec(
    binding: &RoutedBinding,
    precision: PrecisionContract,
) -> entries::routed_expand::Spec {
    entries::routed_expand::Spec {
        a: binding.activation,
        egw: binding.expert_gate,
        euw: binding.expert_up,
        sgw: binding.shared_gate,
        suw: binding.shared_up,
        has_gate_scale: binding.scales.gate > 0,
        has_up_scale: binding.scales.up > 0,
        precision,
    }
}

pub fn routed_group_spec(precision: PrecisionContract) -> entries::routed_group::Spec {
    entries::routed_group::Spec { precision }
}

#[allow(clippy::too_many_arguments)]
pub fn routed_experts_spec(
    act: entries::routed_experts::GluActivation,
    glu_limit: Option<GluLimit>,
    activation: Element,
    expert_gate: Element,
    expert_up: Element,
    expert_down: Element,
    has_records: bool,
    precision: PrecisionContract,
) -> entries::routed_experts::Spec {
    let (glu_limit, gate_cap, up_cap) = glu_limits(glu_limit);
    entries::routed_experts::Spec {
        act,
        glu_limit,
        gate_cap,
        up_cap,
        a: activation,
        egw: expert_gate,
        euw: expert_up,
        edw: expert_down,
        has_records_gate: has_records,
        has_records_up: has_records,
        has_records_down: has_records,
        has_gate_scale: false,
        has_up_scale: false,
        precision,
    }
}

pub fn routed_experts_spec_from_routed(
    binding: &RoutedBinding,
    has_records: bool,
    precision: PrecisionContract,
) -> entries::routed_experts::Spec {
    entries::routed_experts::Spec {
        act: entries::routed_experts::GluActivation::Silu,
        glu_limit: None,
        gate_cap: None,
        up_cap: None,
        a: binding.activation,
        egw: binding.expert_gate,
        euw: binding.expert_up,
        edw: binding.expert_down,
        has_records_gate: has_records,
        has_records_up: has_records,
        has_records_down: has_records,
        has_gate_scale: binding.scales.gate > 0,
        has_up_scale: binding.scales.up > 0,
        precision,
    }
}

pub fn routed_output_spec(
    activation: Element,
    expert_down: Element,
    shared_down: Element,
    has_inject: bool,
    has_tier_down: bool,
    precision: PrecisionContract,
) -> entries::routed_output::Spec {
    entries::routed_output::Spec {
        a: activation,
        edw: expert_down,
        sdw: shared_down,
        has_inject,
        has_tier_down,
        precision,
    }
}

pub fn routed_output_streamed_spec(
    binding: &RoutedBinding,
    has_inject: bool,
    has_tier_down: bool,
    has_site_ticket: bool,
    precision: PrecisionContract,
) -> entries::routed_output_streamed::Spec {
    entries::routed_output_streamed::Spec {
        a: binding.activation,
        edw: binding.expert_down,
        sdw: binding.shared_down,
        has_inject,
        has_tier_down,
        has_site_ticket,
        precision,
    }
}

pub fn routed_combine_spec(
    binding: &RoutedBinding,
    has_inject: bool,
    precision: PrecisionContract,
) -> entries::routed_combine::Spec {
    entries::routed_combine::Spec {
        a: binding.activation,
        sgw: binding.shared_gate,
        suw: binding.shared_up,
        sdw: binding.shared_down,
        has_inject,
        precision,
    }
}

fn router_score_of(code: i32) -> entries::routed_select::RouterScore {
    match code {
        1 => entries::routed_select::RouterScore::Sigmoid,
        2 => entries::routed_select::RouterScore::SqrtSoftplus,
        _ => entries::routed_select::RouterScore::Softmax,
    }
}

fn weight_norm_of(code: i32) -> entries::routed_select::WeightNorm {
    match code {
        1 => entries::routed_select::WeightNorm::Sum,
        2 => entries::routed_select::WeightNorm::SumEps,
        3 => entries::routed_select::WeightNorm::MaxEps,
        _ => entries::routed_select::WeightNorm::None,
    }
}

fn routed_select_streamed_score_of(code: i32) -> entries::routed_select_streamed::RouterScore {
    match code {
        1 => entries::routed_select_streamed::RouterScore::Sigmoid,
        2 => entries::routed_select_streamed::RouterScore::SqrtSoftplus,
        _ => entries::routed_select_streamed::RouterScore::Softmax,
    }
}

fn routed_select_streamed_norm_of(code: i32) -> entries::routed_select_streamed::WeightNorm {
    match code {
        1 => entries::routed_select_streamed::WeightNorm::Sum,
        2 => entries::routed_select_streamed::WeightNorm::SumEps,
        3 => entries::routed_select_streamed::WeightNorm::MaxEps,
        _ => entries::routed_select_streamed::WeightNorm::None,
    }
}

fn routed_gate_up_act_of(code: i32) -> entries::routed_gate_up::GluActivation {
    match code {
        1 => entries::routed_gate_up::GluActivation::Gelu,
        2 => entries::routed_gate_up::GluActivation::Relu,
        0 => entries::routed_gate_up::GluActivation::Silu,
        _ => unreachable!("invalid gated activation {code}"),
    }
}

fn routed_experts_act_of(code: i32) -> entries::routed_experts::GluActivation {
    match code {
        1 => entries::routed_experts::GluActivation::Gelu,
        2 => entries::routed_experts::GluActivation::Relu,
        0 => entries::routed_experts::GluActivation::Silu,
        _ => unreachable!("invalid gated activation {code}"),
    }
}

fn routed_up_act_of(code: i32) -> entries::routed_up::UpActivation {
    match code {
        1 => entries::routed_up::UpActivation::Gelu,
        2 => entries::routed_up::UpActivation::Relu2,
        _ => entries::routed_up::UpActivation::Silu,
    }
}

fn routed_experts_up_act_of(code: i32) -> entries::routed_experts_up::UpActivation {
    match code {
        1 => entries::routed_experts_up::UpActivation::Gelu,
        2 => entries::routed_experts_up::UpActivation::Relu2,
        _ => entries::routed_experts_up::UpActivation::Silu,
    }
}

pub fn routed_select_spec(
    binding: &GeneralRoutedBinding,
    precision: PrecisionContract,
) -> entries::routed_select::Spec {
    entries::routed_select::Spec {
        k: u32::try_from(binding.shape.selected).expect("selected experts fit the staged route width"),
        score: router_score_of(binding.shape.score),
        norm_kind: weight_norm_of(binding.shape.normalization),
        a: binding.activation,
        nw: binding.norm,
        rnw: binding.router_norm,
        rw: binding.router,
        has_norm: !binding.plain_input,
        has_router_norm: !binding.plain_input || binding.shape.router_norm,
        has_bias: binding.shape.bias,
        has_media_bias: binding.shape.media_bias,
        has_media_mask: binding.shape.media_bias,
        has_expert_scale: binding.shape.expert_scale || binding.scales.experts.down > 0,
        precision,
    }
}

pub fn routed_select_streamed_spec(
    binding: &GeneralRoutedBinding,
    precision: PrecisionContract,
) -> entries::routed_select_streamed::Spec {
    entries::routed_select_streamed::Spec {
        k: u32::try_from(binding.shape.selected).expect("selected experts fit the staged route width"),
        score: routed_select_streamed_score_of(binding.shape.score),
        norm_kind: routed_select_streamed_norm_of(binding.shape.normalization),
        a: binding.activation,
        nw: binding.norm,
        rnw: binding.router_norm,
        rw: binding.router,
        sg: binding.expert_gate.unwrap_or(binding.expert_up),
        su: binding.expert_up,
        sd: binding.expert_down,
        has_norm: !binding.plain_input,
        has_router_norm: !binding.plain_input || binding.shape.router_norm,
        has_bias: binding.shape.bias,
        has_media_bias: binding.shape.media_bias,
        has_media_mask: binding.shape.media_bias,
        has_forced_routes: false,
        has_expert_scale: binding.shape.expert_scale || binding.scales.experts.down > 0,
        precision,
    }
}

pub fn routed_gate_up_spec(
    binding: &GeneralRoutedBinding,
    has_tier: bool,
    precision: PrecisionContract,
) -> entries::routed_gate_up::Spec {
    let (glu_limit, gate_cap, up_cap) = glu_limits(binding.shape.experts_expansion.limit);
    entries::routed_gate_up::Spec {
        act: routed_gate_up_act_of(binding.shape.experts_expansion.activation),
        glu_limit,
        gate_cap,
        up_cap,
        a: binding.activation,
        egw: binding.expert_gate.unwrap_or(binding.expert_up),
        euw: binding.expert_up,
        has_tier_gate: has_tier,
        has_tier_up: has_tier,
        has_gate_scale: binding.scales.experts.gate > 0,
        has_up_scale: binding.scales.experts.up > 0,
        precision,
    }
}

pub fn routed_up_spec(
    binding: &GeneralRoutedBinding,
    has_tier: bool,
    precision: PrecisionContract,
) -> entries::routed_up::Spec {
    entries::routed_up::Spec {
        act: routed_up_act_of(binding.shape.experts_expansion.activation),
        a: binding.activation,
        euw: binding.expert_up,
        has_tier_up: has_tier,
        has_up_scale: binding.scales.experts.up > 0,
        precision,
    }
}

pub fn routed_experts_spec_from_general(
    binding: &GeneralRoutedBinding,
    has_records: bool,
    precision: PrecisionContract,
) -> entries::routed_experts::Spec {
    let (glu_limit, gate_cap, up_cap) = glu_limits(binding.shape.experts_expansion.limit);
    entries::routed_experts::Spec {
        act: routed_experts_act_of(binding.shape.experts_expansion.activation),
        glu_limit,
        gate_cap,
        up_cap,
        a: binding.activation,
        egw: binding.expert_gate.unwrap_or(binding.expert_up),
        euw: binding.expert_up,
        edw: binding.expert_down,
        has_records_gate: has_records,
        has_records_up: has_records,
        has_records_down: has_records,
        has_gate_scale: binding.scales.experts.gate > 0,
        has_up_scale: binding.scales.experts.up > 0,
        precision,
    }
}

pub fn routed_experts_up_spec_from_general(
    binding: &GeneralRoutedBinding,
    has_records: bool,
    precision: PrecisionContract,
) -> entries::routed_experts_up::Spec {
    entries::routed_experts_up::Spec {
        act: routed_experts_up_act_of(binding.shape.experts_expansion.activation),
        use_rht: binding.shape.input_basis,
        a: binding.activation,
        euw: binding.expert_up,
        edw: binding.expert_down,
        has_records_up: has_records,
        has_records_down: has_records,
        has_up_scale: binding.scales.experts.up > 0,
        precision,
    }
}

pub fn routed_down_spec(
    binding: &GeneralRoutedBinding,
    residual: Element,
    has_tier_down: bool,
    precision: PrecisionContract,
) -> entries::routed_down::Spec {
    entries::routed_down::Spec {
        a: binding.activation,
        r: residual,
        edw: binding.expert_down,
        has_tier_down,
        precision,
    }
}

pub fn routed_down_project_spec(
    binding: &GeneralRoutedBinding,
    pass: entries::routed_down_project::DecodePass,
    has_tier_down: bool,
    precision: PrecisionContract,
) -> entries::routed_down_project::Spec {
    entries::routed_down_project::Spec {
        pass,
        a: binding.activation,
        edw: binding.expert_down,
        has_tier_down,
        precision,
    }
}

pub fn routed_down_sited_spec(
    binding: &GeneralRoutedBinding,
    residual: Element,
    has_site_ticket: bool,
    precision: PrecisionContract,
) -> entries::routed_down_sited::Spec {
    entries::routed_down_sited::Spec {
        a: binding.activation,
        r: residual,
        has_site_ticket,
        precision,
    }
}

pub fn routed_scatter_spec(
    binding: &GeneralRoutedBinding,
    residual: Element,
    precision: PrecisionContract,
) -> entries::routed_scatter::Spec {
    entries::routed_scatter::Spec {
        a: binding.activation,
        r: residual,
        precision,
    }
}

pub fn routed_expert_norm_spec(
    binding: &GeneralRoutedBinding,
    norm: Element,
    precision: PrecisionContract,
) -> entries::routed_expert_norm::Spec {
    entries::routed_expert_norm::Spec {
        a: binding.activation,
        nw: norm,
        precision,
    }
}

pub fn routed_down_norm_combine_spec(
    binding: &GeneralRoutedBinding,
    residual: Element,
    norm: Element,
    precision: PrecisionContract,
) -> entries::routed_down_norm_combine::Spec {
    entries::routed_down_norm_combine::Spec {
        a: binding.activation,
        r: residual,
        nw: norm,
        precision,
    }
}

/// Node handles emitted by [`append_routed_stage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedStageNodes {
    pub group: StepNodeId,
    pub experts: StepNodeId,
    pub output: StepNodeId,
}

#[allow(clippy::too_many_arguments)]
pub fn append_routed_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    group_slot: ScratchSlotId,
    published_obligation: ResolvedObligation,
    max_expert_grid: [u32; 3],
    group_workload: NodeWorkloadMetrics,
    experts_workload: NodeWorkloadMetrics,
    output_workload: NodeWorkloadMetrics,
) -> Result<RoutedStageNodes, StepGraphError> {
    let mut group_spec = KernelNodeSpec::new(
        format!("{prefix}_routed_group"),
        composer.device_id(),
        predecessors,
        group_workload,
    );
    group_spec.scratch_writes.push(ScratchWriteSpec {
        slot: group_slot,
        coverage: WriteCoverageProof::FullDenseRange,
        publish_obligation: Some(published_obligation.clone()),
    });
    let group = composer.add_kernel_node(group_spec)?;

    let mut experts_spec = KernelNodeSpec::new(
        format!("{prefix}_routed_experts"),
        composer.device_id(),
        vec![group],
        experts_workload,
    );
    experts_spec.scratch_reads.push(group_slot);
    experts_spec.cert_inputs.push(CertInputEdge::CrossLaunchHandoff {
        producer: group,
        published_slot: group_slot,
        required_obligation: published_obligation,
    });
    experts_spec.indirect_grid = Some(IndirectGridSpec {
        command_slot: Some(group_slot),
        command_param: None,
        max_grid: max_expert_grid,
        producer: Some(group),
    });
    let experts = composer.add_kernel_node(experts_spec)?;

    let output_spec = KernelNodeSpec::new(
        format!("{prefix}_routed_output"),
        composer.device_id(),
        vec![experts],
        output_workload,
    );
    let output = composer.add_kernel_node(output_spec)?;

    Ok(RoutedStageNodes {
        group,
        experts,
        output,
    })
}

/// What consumes the resolved choices before expert expansion. Grouping
/// belongs to prefill, CPU service to decode and verification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AfterLanding {
    Expand,
    Group(StepNodeId),
    Site(StepNodeId),
}

/// Translation from global router choices to expert addresses. Only resident
/// ownership rebases IDs. Streamed routing resolves ownership before a miss.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouteDispatch {
    Direct,
    Owned(StepNodeId),
    Streamed { land: StepNodeId, after: AfterLanding },
}

impl RouteDispatch {
    pub(crate) fn site(self) -> Option<StepNodeId> {
        match self {
            Self::Streamed { after: AfterLanding::Site(node), .. } => Some(node),
            _ => None,
        }
    }

    fn append(
        composer: &mut StepGraphComposer,
        prefix: &str,
        route: StepNodeId,
        routes_slot: Option<ScratchSlotId>,
        bank: Option<crate::BankBinding>,
        owned: bool,
        grouped: bool,
    ) -> Result<(Self, StepNodeId), StepGraphError> {
        let mut append = |op: &str, predecessor| {
            let mut spec = KernelNodeSpec::new(
                format!("{prefix}_routed_{op}"),
                composer.device_id(),
                vec![predecessor],
                NodeWorkloadMetrics::default(),
            );
            if let Some(slot) = routes_slot {
                spec.scratch_reads.push(slot);
                spec.scratch_writes.push(ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            }
            composer.add_kernel_node(spec)
        };
        if let Some(bank) = bank.filter(|binding| !binding.resident) {
            let land = append("land", route)?;
            let after = if grouped {
                AfterLanding::Group(append("group_sources", land)?)
            } else if bank.cpu_site {
                AfterLanding::Site(append("site_request", land)?)
            } else {
                AfterLanding::Expand
            };
            let ready = match after {
                AfterLanding::Group(node) | AfterLanding::Site(node) => node,
                AfterLanding::Expand => land,
            };
            Ok((Self::Streamed { land, after }, ready))
        } else if owned {
            let node = append(if grouped { "own_routes" } else { "own_sources" }, route)?;
            Ok((Self::Owned(node), node))
        } else {
            Ok((Self::Direct, route))
        }
    }
}

/// Full fused-MoE (`FeedForwardProgramSlot::Routed`) stage node handles.
///
/// - Decode/Verify (`group == None`): `routed_route -> routed_expand -> routed_output`.
/// - Prefill (`group == Some(_)`): `routed_route -> routed_group -> routed_experts -> routed_combine`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoutedFullStageNodes {
    pub route: StepNodeId,
    pub dispatch: RouteDispatch,
    pub group: Option<StepNodeId>,
    pub shared_expand: Option<StepNodeId>,
    pub experts: StepNodeId,
    pub output: StepNodeId,
}

impl RoutedFullStageNodes {
    pub fn tail(self) -> StepNodeId {
        self.output
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_routed_full_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    hidden_slot: ScratchSlotId,
    routes_slot: Option<ScratchSlotId>,
    bank: Option<crate::BankBinding>,
    owned: bool,
    group_slot: Option<(ScratchSlotId, ResolvedObligation, [u32; 3])>,
    product_slot: Option<ScratchSlotId>,
    route_workload: NodeWorkloadMetrics,
    group_workload: Option<NodeWorkloadMetrics>,
    experts_workload: NodeWorkloadMetrics,
    output_workload: NodeWorkloadMetrics,
) -> Result<RoutedFullStageNodes, StepGraphError> {
    let banked = bank.is_some_and(|binding| !binding.resident);
    let shared_predecessors = (banked && group_slot.is_none()).then(|| predecessors.clone());
    let mut route_spec = KernelNodeSpec::new(
        format!("{prefix}_routed_route"),
        composer.device_id(),
        predecessors,
        route_workload,
    );
    if let Some(slot) = routes_slot {
        route_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let route = composer.add_kernel_node(route_spec)?;

    let (dispatch, ready) = RouteDispatch::append(
        composer, prefix, route, routes_slot, bank, owned, group_slot.is_some(),
    )?;
    let shared_expand = if let Some(preds) = shared_predecessors {
        let mut spec = KernelNodeSpec::new(
            format!("{prefix}_routed_shared_expand"),
            composer.device_id(),
            preds,
            NodeWorkloadMetrics::default(),
        );
        spec.scratch_reads.push(hidden_slot);
        Some(composer.add_kernel_node(spec)?)
    } else {
        None
    };
    let (group, experts) = if let Some((g_slot, obligation, max_grid)) = group_slot {
        let mut g_spec = KernelNodeSpec::new(
            format!("{prefix}_routed_group"),
            composer.device_id(),
            vec![ready],
            group_workload.unwrap_or_default(),
        );
        if let Some(r_slot) = routes_slot {
            g_spec.scratch_reads.push(r_slot);
        }
        g_spec.scratch_writes.push(ScratchWriteSpec {
            slot: g_slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: Some(obligation.clone()),
        });
        let g = composer.add_kernel_node(g_spec)?;

        let mut e_spec = KernelNodeSpec::new(
            format!("{prefix}_routed_experts"),
            composer.device_id(),
            vec![g],
            experts_workload,
        );
        e_spec.scratch_reads.push(g_slot);
        if let Some(p_slot) = product_slot {
            e_spec.scratch_writes.push(ScratchWriteSpec {
                slot: p_slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        e_spec.cert_inputs.push(CertInputEdge::CrossLaunchHandoff {
            producer: g,
            published_slot: g_slot,
            required_obligation: obligation,
        });
        e_spec.indirect_grid = Some(IndirectGridSpec {
            command_slot: Some(g_slot),
            command_param: None,
            max_grid,
            producer: Some(g),
        });
        let e = composer.add_kernel_node(e_spec)?;
        (Some(g), e)
    } else {
        let mut e_spec = KernelNodeSpec::new(
            if owned || banked {
                format!("{prefix}_routed_gate_up")
            } else {
                format!("{prefix}_routed_expand")
            },
            composer.device_id(),
            vec![ready],
            experts_workload,
        );
        if let Some(r_slot) = routes_slot {
            e_spec.scratch_reads.push(r_slot);
        }
        if let Some(p_slot) = product_slot {
            e_spec.scratch_writes.push(ScratchWriteSpec {
                slot: p_slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        let e = composer.add_kernel_node(e_spec)?;
        (None, e)
    };

    let out_name = if group.is_some() {
        format!("{prefix}_routed_combine")
    } else {
        format!("{prefix}_routed_output")
    };
    let mut out_spec = KernelNodeSpec::new(
        out_name,
        composer.device_id(),
        std::iter::once(experts).chain(shared_expand).collect(),
        output_workload,
    );
    if let Some(p_slot) = product_slot {
        out_spec.scratch_reads.push(p_slot);
    }
    let output = composer.add_kernel_node(out_spec)?;

    Ok(RoutedFullStageNodes {
        route,
        dispatch,
        group,
        shared_expand,
        experts,
        output,
    })
}

/// Full general-routed MoE stage node handles.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GeneralRoutedStageNodes {
    pub shared_expand: Option<StepNodeId>,
    pub shared_output: Option<StepNodeId>,
    pub shared_norm: Option<StepNodeId>,
    pub select: StepNodeId,
    pub dispatch: RouteDispatch,
    pub latent_down: Option<StepNodeId>,
    pub rotate_input: Option<StepNodeId>,
    pub group: Option<StepNodeId>,
    pub experts: StepNodeId,
    pub rotate_product: Option<StepNodeId>,
    /// Per-choice publication before either device normalization or a site join.
    pub project: Option<StepNodeId>,
    pub group_norm: Option<StepNodeId>,
    pub combine: StepNodeId,
    pub latent_up: Option<StepNodeId>,
}

impl GeneralRoutedStageNodes {
    /// The node reading the expert down weights. Grouped expansion includes
    /// the down product. A separately published product leaves only the
    /// normalization or site join for the combine node.
    pub(crate) fn down_projection(self) -> StepNodeId {
        if self.group.is_some() {
            self.experts
        } else {
            self.project.unwrap_or(self.combine)
        }
    }

    /// The full hidden-width contribution. The decoder owns any post-fold tail.
    pub fn tail(self) -> StepNodeId {
        self.latent_up.unwrap_or(self.combine)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_general_routed_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    routes_slot: Option<ScratchSlotId>,
    bank: Option<crate::BankBinding>,
    owned: bool,
    group_slot: Option<(ScratchSlotId, ResolvedObligation, [u32; 3])>,
    product_slot: Option<ScratchSlotId>,
    binding: &GeneralRoutedBinding,
) -> Result<GeneralRoutedStageNodes, StepGraphError> {
    let append = |composer: &mut StepGraphComposer, op: &str, predecessor,
                  reads: &[Option<ScratchSlotId>]| {
        let mut spec = KernelNodeSpec::new(
            format!("{prefix}_{op}"),
            composer.device_id(),
            vec![predecessor],
            NodeWorkloadMetrics::default(),
        );
        spec.scratch_reads.extend(reads.iter().flatten().copied());
        composer.add_kernel_node(spec)
    };
    let (shared_expand, shared_output, shared_norm, route_preds) = if binding.shared.is_some() {
        let expand = composer.add_kernel_node(KernelNodeSpec::new(
            format!("{prefix}_shared_expand"),
            composer.device_id(),
            predecessors,
            NodeWorkloadMetrics::default(),
        ))?;
        let output = append(composer, "shared_output", expand, &[])?;
        let norm = binding.shared_output_norm
            .map(|_| append(composer, "shared_norm", output, &[])).transpose()?;
        (Some(expand), Some(output), norm, vec![norm.unwrap_or(output)])
    } else {
        (None, None, None, predecessors)
    };

    let mut select_spec = KernelNodeSpec::new(
        format!("{prefix}_routed_select"),
        composer.device_id(),
        route_preds,
        NodeWorkloadMetrics::default(),
    );
    if let Some(slot) = routes_slot {
        select_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let select = composer.add_kernel_node(select_spec)?;

    let (dispatch, ready) = RouteDispatch::append(
        composer, prefix, select, routes_slot, bank, owned, group_slot.is_some(),
    )?;
    // Routing and shared expansion always consume the original basis.
    let latent_down = binding.latent
        .map(|_| append(composer, "latent_down", ready, &[routes_slot])).transpose()?;
    let rotate_input = binding.shape.input_basis
        .then(|| append(composer, "rotate_input", latent_down.unwrap_or(ready), &[routes_slot]))
        .transpose()?;
    let ready = rotate_input.or(latent_down).unwrap_or(ready);
    let group_records = group_slot.as_ref().map(|(slot, _, _)| *slot);
    let (group, experts) = if let Some((g_slot, obligation, max_grid)) = group_slot {
        let mut g_spec = KernelNodeSpec::new(
            format!("{prefix}_routed_group"),
            composer.device_id(),
            vec![ready],
            NodeWorkloadMetrics::default(),
        );
        if let Some(r_slot) = routes_slot {
            g_spec.scratch_reads.push(r_slot);
        }
        g_spec.scratch_writes.push(ScratchWriteSpec {
            slot: g_slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: Some(obligation.clone()),
        });
        let g = composer.add_kernel_node(g_spec)?;

        let mut e_spec = KernelNodeSpec::new(
            format!("{prefix}_routed_experts"),
            composer.device_id(),
            vec![g],
            NodeWorkloadMetrics::default(),
        );
        e_spec.scratch_reads.push(g_slot);
        e_spec.scratch_reads.extend(routes_slot);
        if let Some(p_slot) = product_slot {
            e_spec.scratch_writes.push(ScratchWriteSpec {
                slot: p_slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        e_spec.cert_inputs.push(CertInputEdge::CrossLaunchHandoff {
            producer: g,
            published_slot: g_slot,
            required_obligation: obligation,
        });
        e_spec.indirect_grid = Some(IndirectGridSpec {
            command_slot: Some(g_slot),
            command_param: None,
            max_grid,
            producer: Some(g),
        });
        let e = composer.add_kernel_node(e_spec)?;
        (Some(g), e)
    } else {
        let mut e_spec = KernelNodeSpec::new(
            format!("{prefix}_routed_gate_up"),
            composer.device_id(),
            vec![ready],
            NodeWorkloadMetrics::default(),
        );
        if let Some(r_slot) = routes_slot {
            e_spec.scratch_reads.push(r_slot);
        }
        if let Some(p_slot) = product_slot {
            e_spec.scratch_writes.push(ScratchWriteSpec {
                slot: p_slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        let e = composer.add_kernel_node(e_spec)?;
        (None, e)
    };

    // Grouped up/down computes the product rotation inside each used tile.
    // Decode publishes a separate product, then the complete projected rows.
    let rotate_product = (group.is_none() && binding.shape.input_basis)
        .then(|| append(composer, "rotate_product", experts, &[product_slot]))
        .transpose()?;
    let product = rotate_product.unwrap_or(experts);
    let normalize = binding.expert_output_norm.is_some();
    let project = (group.is_none() && (normalize || dispatch.site().is_some()))
        .then(|| append(composer, "routed_down_project", product, &[product_slot, routes_slot]))
        .transpose()?;
    let group_norm = (group.is_some() && normalize)
        .then(|| append(composer, "routed_expert_norm", experts, &[product_slot, group_records]))
        .transpose()?;
    let combine = append(
        composer, "routed_combine", project.or(group_norm).unwrap_or(product),
        &[product_slot, routes_slot, group_records],
    )?;
    let latent_up = binding.latent
        .map(|_| append(composer, "latent_up", combine, &[product_slot])).transpose()?;

    Ok(GeneralRoutedStageNodes {
        shared_expand,
        shared_output,
        shared_norm,
        select,
        dispatch,
        latent_down,
        rotate_input,
        group,
        experts,
        rotate_product,
        project,
        group_norm,
        combine,
        latent_up,
    })
}

// ---------------------------------------------------------------------------
// NGram specs & stages (Wave 3)
// ---------------------------------------------------------------------------

pub fn ngram_rows_spec(
    rule: crate::planning::NGramRowRule,
    precision: PrecisionContract,
) -> entries::ngram_rows::Spec {
    entries::ngram_rows::Spec {
        has_media_mask: rule.media_blocking,
        has_map: rule.mapped > 0,
        precision,
    }
}

pub fn stored_rows_spec(
    activation: Element,
    table: Element,
    has_directory: bool,
    precision: PrecisionContract,
) -> entries::stored_rows::Spec {
    entries::stored_rows::Spec {
        a: activation,
        e: table,
        has_directory,
        precision,
    }
}

pub fn ngram_gate_spec(
    binding: &NGramBinding,
    precision: PrecisionContract,
) -> entries::ngram_gate::Spec {
    entries::ngram_gate::Spec {
        nw: binding.norm,
        has_query_norm: matches!(binding.gate, NGramGateForm::Norms),
        has_media_mask: binding.rule.media_blocking,
        precision,
    }
}

pub fn ngram_add_spec(precision: PrecisionContract) -> entries::ngram_add::Spec {
    entries::ngram_add::Spec { precision }
}

pub fn ngram_inject_spec(
    binding: &NGramBinding,
    precision: PrecisionContract,
) -> entries::ngram_inject::Spec {
    entries::ngram_inject::Spec {
        nw: binding.norm,
        precision,
    }
}

/// Node handles emitted by [`append_ngram_stage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NGramStageNodes {
    pub rows: StepNodeId,
    pub lookup: StepNodeId,
    pub project_key: StepNodeId,
    pub project_value: StepNodeId,
    pub gate: StepNodeId,
    pub apply: StepNodeId,
}

impl NGramStageNodes {
    pub fn tail(self) -> StepNodeId {
        self.apply
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_ngram_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    indices_slot: Option<ScratchSlotId>,
    gathered_slot: Option<ScratchSlotId>,
    gated_slot: Option<ScratchSlotId>,
    convolved: bool,
    rows_workload: NodeWorkloadMetrics,
    lookup_workload: NodeWorkloadMetrics,
    project_workload: NodeWorkloadMetrics,
    gate_workload: NodeWorkloadMetrics,
    apply_workload: NodeWorkloadMetrics,
) -> Result<NGramStageNodes, StepGraphError> {
    let mut rows_spec = KernelNodeSpec::new(
        format!("{prefix}_ngram_rows"),
        composer.device_id(),
        predecessors,
        rows_workload,
    );
    if let Some(slot) = indices_slot {
        rows_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let rows = composer.add_kernel_node(rows_spec)?;

    let mut lookup_spec = KernelNodeSpec::new(
        format!("{prefix}_stored_rows"),
        composer.device_id(),
        vec![rows],
        lookup_workload,
    );
    if let Some(slot) = indices_slot {
        lookup_spec.scratch_reads.push(slot);
    }
    if let Some(slot) = gathered_slot {
        lookup_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let lookup = composer.add_kernel_node(lookup_spec)?;

    let mut proj_key_spec = KernelNodeSpec::new(
        format!("{prefix}_ngram_project_key"),
        composer.device_id(),
        vec![lookup],
        project_workload.clone(),
    );
    if let Some(slot) = gathered_slot {
        proj_key_spec.scratch_reads.push(slot);
    }
    let project_key = composer.add_kernel_node(proj_key_spec)?;

    let mut proj_val_spec = KernelNodeSpec::new(
        format!("{prefix}_ngram_project_value"),
        composer.device_id(),
        vec![lookup],
        project_workload,
    );
    if let Some(slot) = gathered_slot {
        proj_val_spec.scratch_reads.push(slot);
    }
    let project_value = composer.add_kernel_node(proj_val_spec)?;

    let mut gate_spec = KernelNodeSpec::new(
        format!("{prefix}_ngram_gate"),
        composer.device_id(),
        vec![project_key, project_value],
        gate_workload,
    );
    if let Some(slot) = gated_slot {
        gate_spec.scratch_writes.push(ScratchWriteSpec {
            slot,
            coverage: WriteCoverageProof::FullDenseRange,
            publish_obligation: None,
        });
    }
    let gate = composer.add_kernel_node(gate_spec)?;

    let apply_name = if convolved {
        format!("{prefix}_ngram_inject")
    } else {
        format!("{prefix}_ngram_add")
    };
    let mut apply_spec = KernelNodeSpec::new(
        apply_name,
        composer.device_id(),
        vec![gate],
        apply_workload,
    );
    if let Some(slot) = gated_slot {
        apply_spec.scratch_reads.push(slot);
    }
    let apply = composer.add_kernel_node(apply_spec)?;

    Ok(NGramStageNodes {
        rows,
        lookup,
        project_key,
        project_value,
        gate,
        apply,
    })
}

// ---------------------------------------------------------------------------
// Hyper-Connection Streams specs & stages (Wave 3)
// ---------------------------------------------------------------------------

pub fn repeat_rows_spec(precision: PrecisionContract) -> entries::repeat_rows::Spec {
    entries::repeat_rows::Spec { precision }
}

pub fn stream_mix_down_spec(
    binding: &MixDownBinding,
    has_inject: bool,
    precision: PrecisionContract,
) -> entries::stream_mix_down::Spec {
    entries::stream_mix_down::Spec {
        a: binding.activation,
        nw: binding.norm,
        dw: binding.down,
        iw: binding.inject_element(),
        has_inject_weight: binding.injected(),
        has_inject,
        precision,
    }
}

pub fn stream_mix_up_spec(
    binding: &MixUpBinding,
    precision: PrecisionContract,
) -> entries::stream_mix_up::Spec {
    entries::stream_mix_up::Spec {
        a: binding.activation,
        nw: binding.norm,
        uw: binding.up,
        precision,
    }
}

pub fn stream_mix_sinkhorn_spec(
    binding: &SinkhornBinding,
    precision: PrecisionContract,
) -> entries::stream_mix_sinkhorn::Spec {
    let carried = binding.carried() > 0;
    entries::stream_mix_sinkhorn::Spec {
        has_previous: carried,
        has_carried: carried,
        precision,
    }
}

pub fn stream_collapse_spec(
    exit: SinkhornExit,
    precision: PrecisionContract,
) -> entries::stream_collapse::Spec {
    entries::stream_collapse::Spec {
        has_pre: exit.previous() > 0,
        precision,
    }
}

pub fn stream_join_spec(
    mode: entries::stream_join::StreamJoinMode,
    has_post: bool,
    has_comb: bool,
    precision: PrecisionContract,
) -> entries::stream_join::Spec {
    entries::stream_join::Spec {
        mode,
        has_post,
        has_comb,
        precision,
    }
}

/// Node handles emitted by [`append_stream_mix_stage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamMixStageNodes {
    pub primary: StepNodeId,
    pub up: Option<StepNodeId>,
}

impl StreamMixStageNodes {
    pub fn tail(self) -> StepNodeId {
        self.up.unwrap_or(self.primary)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_stream_mix_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    sinkhorn: bool,
    mid_slot: Option<ScratchSlotId>,
    out_slot: Option<ScratchSlotId>,
    primary_workload: NodeWorkloadMetrics,
    up_workload: Option<NodeWorkloadMetrics>,
) -> Result<StreamMixStageNodes, StepGraphError> {
    if sinkhorn {
        let mut node = KernelNodeSpec::new(
            format!("{prefix}_stream_mix_sinkhorn"),
            composer.device_id(),
            predecessors,
            primary_workload,
        );
        if let Some(slot) = out_slot {
            node.scratch_writes.push(ScratchWriteSpec {
                slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        let primary = composer.add_kernel_node(node)?;
        Ok(StreamMixStageNodes { primary, up: None })
    } else {
        let mut down_node = KernelNodeSpec::new(
            format!("{prefix}_stream_mix_down"),
            composer.device_id(),
            predecessors,
            primary_workload,
        );
        if let Some(slot) = mid_slot {
            down_node.scratch_writes.push(ScratchWriteSpec {
                slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        let primary = composer.add_kernel_node(down_node)?;

        let mut up_node = KernelNodeSpec::new(
            format!("{prefix}_stream_mix_up"),
            composer.device_id(),
            vec![primary],
            up_workload.unwrap_or_default(),
        );
        if let Some(slot) = mid_slot {
            up_node.scratch_reads.push(slot);
        }
        if let Some(slot) = out_slot {
            up_node.scratch_writes.push(ScratchWriteSpec {
                slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        let up = composer.add_kernel_node(up_node)?;
        Ok(StreamMixStageNodes {
            primary,
            up: Some(up),
        })
    }
}

pub fn append_stream_join_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    workload: NodeWorkloadMetrics,
) -> Result<StepNodeId, StepGraphError> {
    let node = KernelNodeSpec::new(
        format!("{prefix}_stream_join"),
        composer.device_id(),
        predecessors,
        workload,
    );
    composer.add_kernel_node(node)
}

pub fn append_stream_collapse_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    workload: NodeWorkloadMetrics,
) -> Result<StepNodeId, StepGraphError> {
    composer.add_kernel_node(KernelNodeSpec::new(
        format!("{prefix}_stream_collapse"),
        composer.device_id(),
        predecessors,
        workload,
    ))
}

// ---------------------------------------------------------------------------
// Readout & Sampling specs & stages (Wave 1)
// ---------------------------------------------------------------------------

pub fn readout_features_spec(
    activation: Element,
    norm: Element,
    has_norm: bool,
    precision: PrecisionContract,
) -> entries::readout_features_rows::Spec {
    entries::readout_features_rows::Spec {
        a: activation,
        nw: norm,
        has_norm,
        precision,
    }
}

pub fn readout_head_spec(
    activation: Element,
    norm: Element,
    weight: Element,
    has_norm: bool,
    has_weight_scale: bool,
    softcap: Option<f32>,
    precision: PrecisionContract,
) -> entries::readout_head_rows::Spec {
    entries::readout_head_rows::Spec {
        softcap: softcap.map(F32Bits::from_f32),
        a: activation,
        nw: norm,
        ow: weight,
        has_norm,
        has_weight_scale,
        precision,
    }
}

pub fn readout_head_spec_from_binding(
    binding: &ReadoutBinding,
    has_norm: bool,
    softcap: Option<f32>,
    precision: PrecisionContract,
) -> entries::readout_head_rows::Spec {
    let packed = binding.head.packed();
    readout_head_spec(
        binding.activation,
        binding.norm,
        packed.element,
        has_norm,
        packed.scale > 0,
        softcap,
        precision,
    )
}

pub fn readout_selected_spec(
    activation: Element,
    norm: Element,
    weight: Element,
    has_norm: bool,
    softcap: Option<f32>,
    precision: PrecisionContract,
) -> entries::readout_selected_rows::Spec {
    entries::readout_selected_rows::Spec {
        softcap: softcap.map(F32Bits::from_f32),
        a: activation,
        nw: norm,
        ow: weight,
        has_norm,
        precision,
    }
}

pub fn readout_top_spec(
    activation: Element,
    norm: Element,
    has_norm: bool,
    has_mask: bool,
    softcap: Option<f32>,
    precision: PrecisionContract,
) -> entries::readout_top_rows::Spec {
    entries::readout_top_rows::Spec {
        softcap: softcap.map(F32Bits::from_f32),
        a: activation,
        nw: norm,
        has_norm,
        has_mask,
        precision,
    }
}

pub fn readout_refine_spec(
    activation: Element,
    has_mask: bool,
    softcap: Option<f32>,
    precision: PrecisionContract,
) -> entries::readout_refine_rows::Spec {
    entries::readout_refine_rows::Spec {
        softcap: softcap.map(F32Bits::from_f32),
        a: activation,
        has_mask,
        precision,
    }
}

pub fn readout_exact_spec(
    activation: Element,
    has_mask: bool,
    softcap: Option<f32>,
    precision: PrecisionContract,
) -> entries::readout_exact_rows::Spec {
    entries::readout_exact_rows::Spec {
        softcap: softcap.map(F32Bits::from_f32),
        a: activation,
        has_mask,
        precision,
    }
}

pub fn readout_planes_spec(
    activation: Element,
    norm: Element,
    has_norm: bool,
    softcap: Option<f32>,
    precision: PrecisionContract,
) -> entries::readout_planes_rows::Spec {
    entries::readout_planes_rows::Spec {
        softcap: softcap.map(F32Bits::from_f32),
        a: activation,
        nw: norm,
        has_norm,
        precision,
    }
}

pub(crate) fn rank_max_spec() -> entries::rank_max::Spec {
    entries::rank_max::Spec { precision: PrecisionContract::Exact }
}

pub fn sample_rows_spec(has_mask: bool, precision: PrecisionContract) -> entries::sample_rows::Spec {
    entries::sample_rows::Spec {
        has_mask,
        precision,
    }
}

pub fn append_readout_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    workload: NodeWorkloadMetrics,
) -> Result<StepNodeId, StepGraphError> {
    composer.add_kernel_node(KernelNodeSpec::new(
        format!("{prefix}_readout"),
        composer.device_id(),
        predecessors,
        workload,
    ))
}

/// Which head projection topology [`append_readout_sample_stage`] emits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadoutHeadKind {
    /// Single-pass projection (`readout_head_rows` for packed weights, or
    /// `readout_planes_rows` for progressive weights when full logits are
    /// demanded or `O > 8`).
    Single,
    /// Certified 3-level progressive bit-plane readout
    /// (`readout_top_rows -> readout_refine_rows -> readout_exact_rows`).
    Certified,
}

/// Node handles for the vocabulary head projection inside
/// [`ReadoutSampleStageNodes`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadoutHeadStageNodes {
    Single(StepNodeId),
    Certified {
        top: StepNodeId,
        refine: StepNodeId,
        exact: StepNodeId,
    },
}

impl ReadoutHeadStageNodes {
    pub fn tail(self) -> StepNodeId {
        match self {
            Self::Single(id) => id,
            Self::Certified { exact, .. } => exact,
        }
    }
}

/// Node handles emitted by [`append_readout_sample_stage`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReadoutSampleStageNodes {
    pub features: Option<StepNodeId>,
    pub head: Option<ReadoutHeadStageNodes>,
    pub sample: Option<StepNodeId>,
}

impl ReadoutSampleStageNodes {
    pub fn tail(self) -> Option<StepNodeId> {
        self.sample
            .or_else(|| self.head.map(ReadoutHeadStageNodes::tail))
            .or(self.features)
    }
}

#[allow(clippy::too_many_arguments)]
pub fn append_readout_sample_stage(
    composer: &mut StepGraphComposer,
    prefix: &str,
    predecessors: Vec<StepNodeId>,
    features_slot: Option<ScratchSlotId>,
    progressive_slot: Option<ScratchSlotId>,
    logits_slot: Option<ScratchSlotId>,
    include_features: bool,
    head_kind: Option<ReadoutHeadKind>,
    include_sample: bool,
    features_workload: Option<NodeWorkloadMetrics>,
    head_workload: NodeWorkloadMetrics,
    sample_workload: Option<NodeWorkloadMetrics>,
) -> Result<ReadoutSampleStageNodes, StepGraphError> {
    let features = if include_features {
        let mut feat_spec = KernelNodeSpec::new(
            format!("{prefix}_readout_features"),
            composer.device_id(),
            predecessors.clone(),
            features_workload.unwrap_or_default(),
        );
        if let Some(slot) = features_slot {
            feat_spec.scratch_writes.push(ScratchWriteSpec {
                slot,
                coverage: WriteCoverageProof::FullDenseRange,
                publish_obligation: None,
            });
        }
        Some(composer.add_kernel_node(feat_spec)?)
    } else {
        None
    };

    let head_preds = match features {
        Some(f) => vec![f],
        None => predecessors,
    };

    let head = match head_kind {
        None => None,
        Some(ReadoutHeadKind::Single) => {
            let mut head_spec = KernelNodeSpec::new(
                format!("{prefix}_readout_head"),
                composer.device_id(),
                head_preds,
                head_workload,
            );
            if let Some(slot) = features_slot {
                head_spec.scratch_reads.push(slot);
            }
            if let Some(slot) = logits_slot {
                head_spec.scratch_writes.push(ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            }
            Some(ReadoutHeadStageNodes::Single(
                composer.add_kernel_node(head_spec)?,
            ))
        }
        Some(ReadoutHeadKind::Certified) => {
            let mut top_spec = KernelNodeSpec::new(
                format!("{prefix}_readout_top"),
                composer.device_id(),
                head_preds,
                head_workload,
            );
            if let Some(slot) = features_slot {
                top_spec.scratch_writes.push(ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            }
            if let Some(slot) = progressive_slot {
                top_spec.scratch_writes.push(ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            }
            let top = composer.add_kernel_node(top_spec)?;

            let mut refine_spec = KernelNodeSpec::new(
                format!("{prefix}_readout_refine"),
                composer.device_id(),
                vec![top],
                NodeWorkloadMetrics::default(),
            );
            if let Some(slot) = features_slot {
                refine_spec.scratch_reads.push(slot);
            }
            if let Some(slot) = progressive_slot {
                refine_spec.scratch_reads.push(slot);
                refine_spec.scratch_writes.push(ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            }
            let refine = composer.add_kernel_node(refine_spec)?;

            let mut exact_spec = KernelNodeSpec::new(
                format!("{prefix}_readout_exact"),
                composer.device_id(),
                vec![refine],
                NodeWorkloadMetrics::default(),
            );
            if let Some(slot) = features_slot {
                exact_spec.scratch_reads.push(slot);
            }
            if let Some(slot) = progressive_slot {
                exact_spec.scratch_reads.push(slot);
            }
            if let Some(slot) = logits_slot {
                exact_spec.scratch_writes.push(ScratchWriteSpec {
                    slot,
                    coverage: WriteCoverageProof::FullDenseRange,
                    publish_obligation: None,
                });
            }
            let exact = composer.add_kernel_node(exact_spec)?;
            Some(ReadoutHeadStageNodes::Certified { top, refine, exact })
        }
    };

    let sample = if include_sample {
        let sample_pred = head
            .map(ReadoutHeadStageNodes::tail)
            .expect("include_sample requires a readout head node");
        let mut samp_spec = KernelNodeSpec::new(
            format!("{prefix}_sample_rows"),
            composer.device_id(),
            vec![sample_pred],
            sample_workload.unwrap_or_default(),
        );
        if let Some(slot) = logits_slot {
            samp_spec.scratch_reads.push(slot);
        }
        Some(composer.add_kernel_node(samp_spec)?)
    } else {
        None
    };

    Ok(ReadoutSampleStageNodes {
        features,
        head,
        sample,
    })
}
