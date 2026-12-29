//! The native separate-draft program (DFlash, DSpark, DFlash2, LiLiCorr;
//! plan §3.8). One sealed
//! graph per class runs a draft transaction in one device submission:
//!
//! - **Injection.** For every draft layer, the layer's attention over the
//!   entry rows with the target's fused taps (widened to F32) as its hidden
//!   rows and the draft's fusion norm as its input norm, each row attending
//!   only itself: the entry K/V norm, rotary and append every attention
//!   layer uses write the context K/V at the rows' destinations. The
//!   attention's own output is not read.
//! - **Block.** When drafting, one pass over each slot's block
//!   `[anchor, mask, …]`: the raw token embedding, every draft layer's
//!   attention (over the domain's accepted and injected rows, and the block
//!   through the reading row or wholly, per the layer's block attention) and
//!   dense feed-forward, then the output norm and the target's
//!   vocabulary projection of the proposing rows and position-keyed
//!   selection. DSpark then chains its slots: slot `k`'s logits gain the
//!   Markov projection of the token before it, its selection feeds slot
//!   `k + 1`. The service uses a zero confidence threshold, so no confidence
//!   evaluation or additional normalized-feature extraction is needed.
//! - **Confidence.** A method that samples its proposals (DFlash, DSpark)
//!   publishes each one's probability under the logits it sampled it from
//!   (`readout::select`), beside the selections: the host verifies a block
//!   by it. DFlash2 and LiLiCorr choose by path scores, which give no
//!   probability, and publish none.
//!
//! Selections are step-major: proposal `k` of slot `s` is result row
//! `k · slots + s`.

use super::{DeviceSubmission, HeadOutput, HeadProgram, HeadSelected, HeadSelections};
use crate::device_table::SelectedRead;
use crate::operators::{
    self,
    block::{
        CheckedFeedForwardEntries, FeedForwardEntries, FeedForwardNumbers, FeedForwardTopology,
    },
    routed::{
        fused_graph as routed_graph,
        graph::{general_routed, split as general_split, GeneralRoutedOptions, RoutedSum, RoutedTarget},
        streamed::{BankGraph, BankGraphEntries, CheckedBankEntries, LayerBank, StepInputs},
        GeneralRoutedShape,
    },
    streams::{
        graph::{
            collapse as stream_collapse_op, join as stream_join_op, sinkhorn_site,
            widen as stream_widen, SinkhornEntries,
        },
        ResidualCarry, SinkhornExit, SinkhornTopology, StreamsGeometry, StreamsMixing,
    },
    InputForm, Join, Mixer, SublayerInput,
};
use crate::{
    completion::CompletionWaiter,
    native::{AttestedDraft, AttestedLanding},
    operators::attention::graph::{
        self as attention_graph, AttentionControlPorts,
        AttentionGraphEntries, AttentionHistoryEntries, AttentionWeights, CheckedAttentionEntries, ProjectedRows,
    },
    operators::attention::split::{split, AttentionBlock, AttentionSite, AttentionTopology},
    operators::dense_ffn::graph::{self as dense_graph, DenseGraphEntries},
    programs::{
        graph::facts::{constant, constant_reals, FactIndex, FactSink, Facts, Numbers, RealIndex, TableIndex},
        graph::readout::{self, shapes, write_selection_rows, SelectionPorts},
        graph::{
            draft::{Certified, ElementBoundDraft, GraphDraft},
            sizing::SizingOutline,
            GraphError, RowForm,
        },
        native_constants::{
            distinct_storage_bytes, CheckedGraphFamilyResources, CheckedGraphResources,
            ConstantTensors, GraphConstant,
        },
        native_target_graph::{
            weight, weight_scale_port, BankPort, CheckedLandingEntries, GatheredTable, GraphPark,
            GraphTimeline, GraphWeights, LandedReadPorts, LandingEntries, PackingBound,
            PlannedWeights, RowDirectory, WeightOperands, WeightPart, WeightPort, WeightView,
        },
    },
    DraftProgramPlan, HeadLaunchCore, InvariantError,
    ModelLoadPlan, NativeGraphOutputLease, NativeGraphWorkspaceLease, ResidentHead, ResidentOutput,
    ResidentWeight, ResourceLimits, StateStorePlan, SubmitError, ValidatedHeadLaunch,
};
use magnitude_batching::{row_class, TargetBatchUpload};
use magnitude_family_contracts::{
    ActivationDType, AffinePart, BlockAttention, CorrectorSite, CorrectorWeight, DraftDefinition,
    DraftEmbedding, DraftMethod, EntryNorm, InputBasis, ModelDefinition,
    ProjectedRows as ProjectedSource, SelectorSoftcapMode, SublayerIndex, TokenDomain, WeightKind,
    WeightRole, WeightScope,
};
use magnitude_kernels::{
    block_fwht_256, corrector_attention, corrector_factors, corrector_features, corrector_nodes,
    corrector_path, corrector_rows, dense_expand, dense_output, draft_convolve_input,
    draft_convolve_residual, draft_convolve_residual_norm, draft_gated_rows, draft_select_chain,
    draft_top_k, embedding_rows, place_logits_rows, post_norm_residual, project_rows,
    project_segments, readout_features_rows, readout_project_rows, repeat_rows, sample_rows,
    select_compact_rows, shape_rows, shortlist_token_rows, token_confidence, widen_rows,
};
use magnitude_state::LayerRef;
use seismic::{
    Argument, BackendName, BoundNativeGraphPlan, Device, Dim, Element, NativeGraph,
    NativeGraphFamily, NativeGraphLayout, NativeGraphMetadata, NativeGraphPlan, NativePort,
    NativeQueue, NativeTimelinePort, Table, Tensor, WorkflowTensor,
};
use std::{collections::BTreeMap, rc::Rc, sync::Arc};

fn invalid(detail: impl Into<String>) -> SubmitError {
    SubmitError::Invariant(InvariantError {
        context: "native draft program",
        detail: detail.into(),
    })
}
fn i32_bytes(values: impl IntoIterator<Item = i32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}
fn activation(dtype: ActivationDType) -> Element {
    match dtype {
        ActivationDType::F16 => Element::f16(),
        ActivationDType::BF16 => Element::bf16(),
    }
}

/// One draft graph: the entry rows' class, and when drafting the class of
/// the drafting slots and whether selection is shaped first. Every drafting
/// class records its exact physical proposal count.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct DraftGraphClass {
    pub entry_rows: u64,
    /// 0 for an injection-only transaction.
    pub slots: u64,
    pub proposals: u64,
    pub shaped: bool,
    /// Whether windowed history layers inject the entry rows. Always for a
    /// drafting class; an injection-only class may skip them when every
    /// entry row falls before the first draft's windows
    /// (`HeadState::Owned`).
    pub windowed: bool,
    /// Whether an injection-only entry reads its conditioning from a target
    /// feature output on the device (a prompt chunk's entry drafted behind
    /// the chunk) rather than host-written rows.
    pub device: bool,
}

/// Per draft layer, whether an injection may skip it: a windowed layer
/// narrower than the draft's widest history, which keeps reading the rows
/// the narrower window drops. Layers as wide as the widest are never
/// skipped, so a draft whose layers share one reach injects every layer.
pub(crate) fn skippable_layers(draft: &DraftDefinition) -> Result<Vec<bool>, String> {
    // A layer's reach: its window, or `None` for a history of every row.
    let reaches = (0..draft.blocks.len())
        .map(|index| {
            let paired =
                operators::draft::draft_block(draft, index).map_err(|error| error.to_string())?;
            let Mixer::Attention(attention) = paired.mixer else {
                return Err("draft layers attend".to_owned());
            };
            Ok(match operators::attention::fresh_rows(attention) {
                operators::attention::FreshRows::Own(ProjectedSource {
                    domain: TokenDomain::Window { tokens },
                    ..
                }) => Some(*tokens),
                _ => None,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let widest = if reaches.contains(&None) {
        None
    } else {
        reaches.iter().flatten().max().copied()
    };
    Ok(reaches
        .iter()
        .map(|reach| reach.is_some_and(|tokens| widest.is_none_or(|widest| tokens < widest)))
        .collect())
}

/// Whether an injection can skip some of the draft's layers
/// ([`skippable_layers`]).
pub(crate) fn skips_windowed_layers(draft: &DraftDefinition) -> Result<bool, String> {
    Ok(skippable_layers(draft)?.contains(&true))
}

/// Maximum block rows (`slots * draft.block_rows(proposals)`) a drafting
/// launch may run: capped at [`VERIFY_ROWS`](magnitude_kernels::constants::VERIFY_ROWS)
/// when the draft's routed MoE layers stream through the expert bank so every
/// drafting pass uses the streamed decode form.
pub(crate) fn draft_block_row_bound(limits: ResourceLimits, banked: bool) -> Option<u64> {
    let max_rows = row_class(limits.max_launch_rows)? as u64;
    Some(if banked {
        max_rows.min(magnitude_kernels::constants::VERIFY_ROWS)
    } else {
        max_rows
    })
}

/// Entry-row class upper bound for a drafting class of `slots_class` slots and
/// `proposals > 0` proposals, or `None` if that slot/proposal combination is
/// not admitted under `limits`, `draft`, and `banked`.
pub(crate) fn draft_entry_bound(
    limits: ResourceLimits,
    max_proposals: usize,
    draft: &DraftDefinition,
    banked: bool,
    slots_class: u64,
    proposals: u64,
) -> Option<u64> {
    let max_rows = row_class(limits.max_launch_rows)? as u64;
    let max_slot_class = row_class(limits.max_drafting_slots)? as u64;
    let block_row_bound = draft_block_row_bound(limits, banked)?;
    if proposals == 0 || slots_class == 0 || slots_class > max_slot_class {
        return None;
    }
    let block_rows = slots_class.checked_mul(draft.block_rows(proposals))?;
    if block_rows > block_row_bound {
        return None;
    }
    row_class(
        (slots_class as usize)
            .saturating_mul(max_proposals + 1)
            .min(max_rows as usize),
    )
    .map(|rows| rows as u64)
}

/// Whether a `(slots_class, entry_rows_class, proposals)` draft graph class is
/// prepared under `limits`, `max_proposals`, `draft`, and `banked`.
pub(crate) fn draft_class_admits(
    limits: ResourceLimits,
    max_proposals: usize,
    draft: &DraftDefinition,
    banked: bool,
    slots_class: u64,
    entry_rows_class: u64,
    proposals: u64,
) -> bool {
    let Some(max_rows) = row_class(limits.max_launch_rows).map(|rows| rows as u64) else {
        return false;
    };
    if entry_rows_class == 0 || entry_rows_class > max_rows {
        return false;
    }
    if proposals == 0 {
        return slots_class == 0;
    }
    let Some(entry_bound) =
        draft_entry_bound(limits, max_proposals, draft, banked, slots_class, proposals)
    else {
        return false;
    };
    entry_rows_class >= slots_class && entry_rows_class <= entry_bound
}

/// Single-owner launch-fit predicate for a separate draft (DFlash / DSpark):
/// whether a launch of `actual_slots` requests entering `entry_tokens` total
/// rows and drafting `proposals` tokens per slot (`0` for injection-only) fits
/// both the launch bounds and a prepared [`DraftGraphClass`].
pub(crate) fn draft_admits_launch(
    limits: ResourceLimits,
    max_proposals: usize,
    draft: &DraftDefinition,
    banked: bool,
    actual_slots: usize,
    entry_tokens: usize,
    proposals: usize,
) -> bool {
    if actual_slots == 0
        || actual_slots > limits.max_launch_slots
        || entry_tokens == 0
        || entry_tokens > limits.max_launch_rows
    {
        return false;
    }
    let Some(entry_rows_class) = row_class(entry_tokens).map(|rows| rows as u64) else {
        return false;
    };
    if proposals == 0 {
        return draft_class_admits(limits, max_proposals, draft, banked, 0, entry_rows_class, 0);
    }
    if actual_slots > limits.max_drafting_slots {
        return false;
    }
    let Some(slots_class) = row_class(actual_slots).map(|slots| slots as u64) else {
        return false;
    };
    draft_class_admits(
        limits,
        max_proposals,
        draft,
        banked,
        slots_class,
        entry_rows_class,
        proposals as u64,
    )
}

/// The admitted draft classes: every entry row class injecting only, and
/// every slot class whose blocks fit a launch drafting one of the
/// `generated` proposal counts after entry rows up to its proposal rows. A
/// load generating none admits no drafting class. Admissibility is governed by
/// [`draft_class_admits`], shared with [`draft_admits_launch`].
pub(crate) fn draft_graph_classes(
    limits: ResourceLimits,
    proposals: usize,
    generated: &[u8],
    draft: &DraftDefinition,
    banked: bool,
) -> Result<Vec<DraftGraphClass>, String> {
    let skips = skips_windowed_layers(draft)?;
    let row_classes = magnitude_batching::row_classes(limits.max_launch_rows)
        .into_iter()
        .map(|rows| rows as u64)
        .collect::<Vec<_>>();
    if row_classes.is_empty() {
        return Err(format!(
            "launch row bound {} has no row class",
            limits.max_launch_rows
        ));
    }
    // Drafting classes project the draft vocabulary per proposing row: their
    // slots are bounded by the selection bound.
    let slot_classes = magnitude_batching::row_classes(limits.max_drafting_slots)
        .into_iter()
        .map(|slots| slots as u64)
        .collect::<Vec<_>>();
    let mut classes = row_classes
        .iter()
        .filter(|&&entry_rows| draft_class_admits(limits, proposals, draft, banked, 0, entry_rows, 0))
        .flat_map(|&entry_rows| {
            [(true, false), (false, false), (true, true), (false, true)]
                .into_iter()
                .filter(move |(windowed, _)| *windowed || skips)
                .map(move |(windowed, device)| DraftGraphClass {
                    entry_rows,
                    slots: 0,
                    proposals: 0,
                    shaped: false,
                    windowed,
                    device,
                })
        })
        .collect::<Vec<_>>();
    for &generated in generated {
        let generated_u64 = generated as u64;
        for &slots in &slot_classes {
            for &entry_rows in row_classes.iter().filter(|&&entry_rows| {
                draft_class_admits(limits, proposals, draft, banked, slots, entry_rows, generated_u64)
            }) {
                for shaped in [false, true] {
                    for device in [false, true] {
                        if device && slots != 1 {
                            continue;
                        }
                        classes.push(DraftGraphClass {
                            entry_rows,
                            slots,
                            proposals: generated_u64,
                            shaped,
                            windowed: true,
                            device,
                        });
                    }
                }
            }
        }
    }
    Ok(classes)
}

/// The token table the draft's block embeds tokens of: the target's, or the
/// draft's own.
pub(crate) fn token_table(draft: &DraftDefinition) -> WeightRole {
    WeightRole {
        scope: match &draft.embedding {
            DraftEmbedding::Target => WeightScope::Target,
            DraftEmbedding::Own(_) => WeightScope::Draft,
        },
        kind: WeightKind::Embedding,
    }
}

/// Every class's fixed geometry: the draft, each layer's history rows and
/// slab rows, the block pass's visible spans, and the proposals drafted.
pub(crate) struct DraftGeometry<'d> {
    pub definition: &'d ModelDefinition,
    pub draft: &'d DraftDefinition,
    /// Per draft layer, its resolved history rows and slab rows.
    pub layers: Vec<(u64, u32)>,
    pub segments: u64,
}

impl<'d> DraftGeometry<'d> {
    pub(crate) fn new(
        definition: &'d ModelDefinition,
        state: &StateStorePlan,
    ) -> Result<Self, String> {
        let draft = definition
            .draft
            .as_ref()
            .ok_or("draft graphs require a draft")?;
        let layers = (0..draft.blocks.len())
            .map(|index| {
                let layer = LayerRef::Head(u32::try_from(index).map_err(|_| "draft layer index")?);
                let history = state
                    .layer_history(layer)
                    .ok_or("a draft layer has no history in the draft store")?;
                Ok((
                    u64::try_from(history.store.rows).map_err(|_| "draft history rows")?,
                    history.store.slab_rows,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let segments = u64::try_from(
            state
                .span_limit()
                .checked_next_power_of_two()
                .ok_or("draft segment class overflows")?,
        )
        .map_err(|_| "draft segment class exceeds u64")?;
        Ok(Self {
            definition,
            draft,
            layers,
            segments,
        })
    }
}

/// The draft's entries in the graph's binding form.
pub(crate) struct DraftGraphEntries<'a, G: GraphDraft + 'a> {
    pub layers: Vec<DraftLayerEntries<'a, G>>,
    pub streams: Option<DraftStreamsEntries<'a, G>>,
    pub embedding: G::Binding<'a, embedding_rows::Entry>,
    /// Target weighted entry RMSNorm (`EntryNorm::Rms`), when the draft shares
    /// the target's embedding table.
    pub entry_norm: Option<G::Binding<'a, post_norm_residual::Entry>>,
    /// The landing entries of the block's token table, when it has landing
    /// slots.
    pub landing: Option<LandingEntries<'a, G>>,
    pub head: readout::ProjectionEntries<'a, G>,
    pub projection_features: Option<G::Binding<'a, readout_features_rows::Entry>>,
    pub projection_rht: Option<G::Binding<'a, block_fwht_256::Entry>>,
    pub shortlist: Option<DraftShortlistEntries<'a, G>>,
    pub shape: G::Binding<'a, shape_rows::Entry>,
    pub sample: G::Binding<'a, sample_rows::Entry>,
    /// Each proposal's probability under the readout logits it was selected
    /// from.
    pub confidence: G::Binding<'a, token_confidence::Entry>,
    /// Widens a device-conditioned entry's target features to F32.
    pub widen: G::Binding<'a, widen_rows::Entry>,
    pub convolved: Option<ConvolvedEntries<'a, G>>,
    pub method: MethodEntries<'a, G>,
}

/// Separate-draft 2-bit shortlist readout stages: output-norm feature
/// extraction, coarse vocabulary projection, top-64 candidate selection,
/// global token ID extraction, compact selection (unshaped DFlash), and
/// exact-score scatter into full logits.
pub(crate) struct DraftShortlistEntries<'a, G: GraphDraft + 'a> {
    pub coarse: G::Ranged<'a, readout_project_rows::Entry>,
    pub selection: G::Binding<'a, draft_top_k::Entry>,
    pub rows: G::Binding<'a, shortlist_token_rows::Entry>,
    pub compact_select: G::Binding<'a, select_compact_rows::Entry>,
    pub placement: G::Binding<'a, place_logits_rows::Entry>,
}

/// The method-specific entries of a draft graph.
pub(crate) enum MethodEntries<'a, G: GraphDraft + 'a> {
    DFlash,
    DSpark(MarkovEntries<'a, G>),
    DFlash2(SelectorEntries<'a, G>),
    LiLiCorr(CorrectorEntries<'a, G>),
}

/// A convolved backbone's layer entries.
pub(crate) struct ConvolvedEntries<'a, G: GraphDraft + 'a> {
    pub layers: Vec<ConvolvedLayerEntries<'a, G>>,
    pub convolve_input: G::Binding<'a, draft_convolve_input::Entry>,
    pub convolve_input_f32: G::Binding<'a, draft_convolve_input::Entry>,
    pub convolve_residual: G::Binding<'a, draft_convolve_residual::Entry>,
    pub gated: G::Binding<'a, draft_gated_rows::Entry>,
    pub rht: Option<G::Binding<'a, block_fwht_256::Entry>>,
}

/// DFlash2's candidate path.
pub(crate) struct SelectorEntries<'a, G: GraphDraft + 'a> {
    pub features: G::Binding<'a, readout_features_rows::Entry>,
    pub hidden: G::Ranged<'a, project_rows::Entry>,
    pub rht: Option<G::Binding<'a, block_fwht_256::Entry>>,
    pub top_k: G::Binding<'a, draft_top_k::Entry>,
    pub successor: G::Binding<'a, embedding_rows::Entry>,
    pub chain: G::Binding<'a, draft_select_chain::Entry>,
}

/// LiLiCorr's corrector, in graph order (`AttestedCorrector`).
pub(crate) struct CorrectorEntries<'a, G: GraphDraft + 'a> {
    pub pass_norm: G::Binding<'a, readout_features_rows::Entry>,
    pub anchor_rows: G::Binding<'a, readout_features_rows::Entry>,
    pub top_k: G::Binding<'a, draft_top_k::Entry>,
    pub features: G::Binding<'a, corrector_features::Entry>,
    pub feature_down: G::Ranged<'a, project_rows::Entry>,
    pub token: Option<G::Ranged<'a, project_rows::Entry>>,
    pub pass: G::Ranged<'a, project_rows::Entry>,
    pub nodes: G::Binding<'a, corrector_nodes::Entry>,
    pub context: G::Ranged<'a, project_rows::Entry>,
    pub context_bias: G::Binding<'a, corrector_rows::Entry>,
    pub anchor_norm: G::Binding<'a, readout_features_rows::Entry>,
    pub attention: G::Binding<'a, corrector_attention::Entry>,
    pub layers: Vec<CorrectorLayerEntries<'a, G>>,
    pub output_norm: G::Binding<'a, readout_features_rows::Entry>,
    pub factors: G::Binding<'a, corrector_factors::Entry>,
    pub factor_input: G::Ranged<'a, project_rows::Entry>,
    pub factor_activated: G::Binding<'a, corrector_rows::Entry>,
    pub outgoing: G::Ranged<'a, project_rows::Entry>,
    pub incoming: G::Ranged<'a, project_rows::Entry>,
    pub anchor: G::Ranged<'a, project_rows::Entry>,
    pub unit: G::Binding<'a, corrector_rows::Entry>,
    pub path: G::Binding<'a, corrector_path::Entry>,
}

pub(crate) struct CorrectorLayerEntries<'a, G: GraphDraft + 'a> {
    pub attention_norm: G::Binding<'a, readout_features_rows::Entry>,
    pub attention_input: G::Ranged<'a, project_rows::Entry>,
    pub attention_output: G::Ranged<'a, project_rows::Entry>,
    pub attention_residual: G::Binding<'a, corrector_rows::Entry>,
    pub mlp_norm: G::Binding<'a, readout_features_rows::Entry>,
    pub up: G::Ranged<'a, project_rows::Entry>,
    pub activated: G::Binding<'a, corrector_rows::Entry>,
    pub down: G::Ranged<'a, project_rows::Entry>,
    pub down_residual: G::Binding<'a, corrector_rows::Entry>,
}

pub(crate) enum ConvolvedQkvEntries<'a, G: GraphDraft + 'a> {
    Fused(G::Ranged<'a, project_segments::Entry>),
    Separate {
        query: G::Ranged<'a, project_rows::Entry>,
        key: G::Ranged<'a, project_rows::Entry>,
        value: G::Ranged<'a, project_rows::Entry>,
    },
}

pub(crate) enum ConvolvedGateUpEntries<'a, G: GraphDraft + 'a> {
    Expanded(G::Ranged<'a, dense_expand::Entry>),
    Segmented(G::Ranged<'a, project_segments::Entry>),
    Separate {
        gate: G::Ranged<'a, project_rows::Entry>,
        up: G::Ranged<'a, project_rows::Entry>,
    },
}

pub(crate) struct ConvolvedLayerEntries<'a, G: GraphDraft + 'a> {
    pub attention_norm: G::Binding<'a, readout_features_rows::Entry>,
    pub attention_coefficients: G::Ranged<'a, project_rows::Entry>,
    pub qkv: ConvolvedQkvEntries<'a, G>,
    pub output: G::Ranged<'a, project_rows::Entry>,
    pub attention_residual_norm: G::Binding<'a, draft_convolve_residual_norm::Entry>,
    pub feed_forward_norm: G::Binding<'a, readout_features_rows::Entry>,
    pub feed_forward_coefficients: G::Ranged<'a, project_rows::Entry>,
    pub gate_up: ConvolvedGateUpEntries<'a, G>,
    pub down: G::Ranged<'a, project_rows::Entry>,
    pub feed_forward_residual_norm: Option<G::Binding<'a, draft_convolve_residual_norm::Entry>>,
}

pub(crate) struct DraftLayerEntries<'a, G: GraphDraft + 'a> {
    pub attention: AttentionGraphEntries<'a, G>,
    pub injection: AttentionGraphEntries<'a, G>,
    pub feed_forward: FeedForwardEntries<'a, G>,
    pub bank: Option<BankGraphEntries<'a, G>>,
}

/// Sinkhorn hyper-connection stream entries for a multi-stream draft backbone.
#[derive(Clone, Copy)]
pub(crate) struct DraftStreamsEntries<'a, G: GraphDraft + 'a> {
    pub repeat: G::Binding<'a, repeat_rows::Entry>,
    pub sinkhorn: SinkhornEntries<'a, G>,
}

pub(crate) struct MarkovEntries<'a, G: GraphDraft + 'a> {
    pub embedding: G::Binding<'a, embedding_rows::Entry>,
    pub projection: G::Ranged<'a, dense_output::Entry>,
}

impl<'a> DraftGraphEntries<'a, NativeGraph> {
    fn prepared(
        draft: &'a AttestedDraft,
        landing: Option<&'a AttestedLanding>,
    ) -> Result<Self, GraphError> {
        let method = match (&draft.markov, &draft.selector, &draft.corrector) {
            (None, None, None) => MethodEntries::DFlash,
            (Some(markov), None, None) => MethodEntries::DSpark(MarkovEntries {
                embedding: &markov.embedding,
                projection: &markov.projection,
            }),
            (None, Some(selector), None) => MethodEntries::DFlash2(SelectorEntries {
                features: &selector.features,
                hidden: &selector.hidden,
                rht: selector.rht.as_ref(),
                top_k: &selector.top_k,
                successor: &selector.successor,
                chain: &selector.chain,
            }),
            (None, None, Some(corrector)) => MethodEntries::LiLiCorr(CorrectorEntries {
                pass_norm: &corrector.pass_norm,
                anchor_rows: &corrector.anchor_rows,
                top_k: &corrector.top_k,
                features: &corrector.features,
                feature_down: &corrector.feature_down,
                token: corrector.token.as_ref(),
                pass: &corrector.pass,
                nodes: &corrector.nodes,
                context: &corrector.context,
                context_bias: &corrector.context_bias,
                anchor_norm: &corrector.anchor_norm,
                attention: &corrector.attention,
                layers: corrector
                    .layers
                    .iter()
                    .map(|layer| CorrectorLayerEntries {
                        attention_norm: &layer.attention_norm,
                        attention_input: &layer.attention_input,
                        attention_output: &layer.attention_output,
                        attention_residual: &layer.attention_residual,
                        mlp_norm: &layer.mlp_norm,
                        up: &layer.up,
                        activated: &layer.activated,
                        down: &layer.down,
                        down_residual: &layer.down_residual,
                    })
                    .collect(),
                output_norm: &corrector.output_norm,
                factors: &corrector.factors,
                factor_input: &corrector.factor_input,
                factor_activated: &corrector.factor_activated,
                outgoing: &corrector.outgoing,
                incoming: &corrector.incoming,
                anchor: &corrector.anchor,
                unit: &corrector.unit,
                path: &corrector.path,
            }),
            _ => return Err("attested draft specifies multiple draft methods".into()),
        };
        Ok(Self {
            landing: landing.map(LandingEntries::native),
            layers: draft
                .blocks
                .iter()
                .map(|block| DraftLayerEntries {
                    attention: (&block.attention).into(),
                    injection: (&block.injection).into(),
                    feed_forward: (&block.feed_forward).into(),
                    bank: block
                        .bank
                        .as_ref()
                        .map(|bank| BankGraphEntries::for_backend(bank, seismic::BackendName::Cpu)),
                })
                .collect(),
            streams: draft.streams.as_ref().map(|streams| DraftStreamsEntries {
                repeat: &streams.repeat,
                sinkhorn: SinkhornEntries {
                    site: &streams.sinkhorn.site,
                    collapse: &streams.sinkhorn.collapse,
                    join: &streams.sinkhorn.join,
                },
            }),
            embedding: &draft.embedding,
            entry_norm: draft.entry_norm.as_ref(),
            head: readout::ProjectionEntries::prepared(&draft.head),
            projection_features: draft.shortlist_features.as_ref(),
            projection_rht: draft.projection_rht.as_ref(),
            shortlist: draft.shortlist.as_ref().map(|shortlist| DraftShortlistEntries {
                coarse: &shortlist.coarse,
                selection: &shortlist.selection,
                rows: &shortlist.rows,
                compact_select: &shortlist.compact_select,
                placement: &shortlist.placement,
            }),
            shape: &draft.shape,
            sample: &draft.sample,
            confidence: &draft.confidence,
            widen: &draft.widen,
            convolved: draft.convolved.as_ref().map(|convolved| ConvolvedEntries {
                layers: convolved
                    .layers
                    .iter()
                    .map(|layer| ConvolvedLayerEntries {
                        attention_norm: &layer.attention_norm,
                        attention_coefficients: &layer.attention_coefficients,
                        qkv: match &layer.qkv {
                            crate::native::ConvolvedQkvKernels::Fused(fused) => {
                                ConvolvedQkvEntries::Fused(fused)
                            }
                            crate::native::ConvolvedQkvKernels::Separate {
                                query,
                                key,
                                value,
                            } => ConvolvedQkvEntries::Separate { query, key, value },
                        },
                        output: &layer.output,
                        attention_residual_norm: &layer.attention_residual_norm,
                        feed_forward_norm: &layer.feed_forward_norm,
                        feed_forward_coefficients: &layer.feed_forward_coefficients,
                        gate_up: match &layer.gate_up {
                            crate::native::ConvolvedGateUpKernels::Expanded(expand) => {
                                ConvolvedGateUpEntries::Expanded(expand)
                            }
                            crate::native::ConvolvedGateUpKernels::Segmented(seg) => {
                                ConvolvedGateUpEntries::Segmented(seg)
                            }
                            crate::native::ConvolvedGateUpKernels::Separate { gate, up } => {
                                ConvolvedGateUpEntries::Separate { gate, up }
                            }
                        },
                        down: &layer.down,
                        feed_forward_residual_norm: layer.feed_forward_residual_norm.as_ref(),
                    })
                    .collect(),
                convolve_input: &convolved.convolve_input,
                convolve_input_f32: &convolved.convolve_input_f32,
                convolve_residual: &convolved.convolve_residual,
                gated: &convolved.gated,
                rht: convolved.rht.as_ref(),
            }),
            method,
        })
    }
}

/// The draft's entries as element assignments of its program plan, for the
/// metadata-only (checked) graphs: part of every draft graph's topology key
/// ([`DraftModelTopology`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckedDraftEntries {
    layers: Vec<(
        Box<CheckedAttentionEntries>,
        Box<CheckedAttentionEntries>,
        Box<CheckedFeedForwardEntries>,
        Option<Box<CheckedBankEntries>>,
    )>,
    streams: bool,
    embedding: Assignments<2>,
    entry_norm: Option<Assignments<1>>,
    landing: Option<CheckedLandingEntries>,
    head: readout::CheckedProjectionEntries,
    projection_features: Option<Assignments<2>>,
    projection_rht: Option<Assignments<1>>,
    shortlist: Option<CheckedDraftShortlistEntries>,
    selection: Assignments<0>,
    widen: Assignments<1>,
    convolved: Option<CheckedConvolvedEntries>,
    method: CheckedMethodEntries,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckedDraftShortlistEntries {
    coarse: Assignments<2>,
    none: Assignments<0>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CheckedMethodEntries {
    DFlash,
    DSpark(CheckedMarkovEntries),
    DFlash2(CheckedSelectorEntries),
    LiLiCorr(CheckedCorrectorEntries),
}


type Assignments<const N: usize> = [(&'static str, Element); N];

/// A projection's element assignments: activation rows, weight, published.
fn projected(activation: Element, weight: Element, output: Element) -> Assignments<3> {
    [("A", activation), ("W", weight), ("Y", output)]
}

/// A norm's element assignments.
fn normed(norm: Element, activation: Element) -> Assignments<2> {
    [("NW", norm), ("A", activation)]
}

/// A segmented projection's element assignments: activation, 4 weights, published.
fn segmented(activation: Element, weight: Element, output: Element) -> Assignments<6> {
    [
        ("A", activation),
        ("W0", weight),
        ("W1", weight),
        ("W2", weight),
        ("W3", weight),
        ("Y", output),
    ]
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CheckedConvolvedQkv {
    Fused(Assignments<6>),
    Separate {
        query: Assignments<3>,
        key: Assignments<3>,
        value: Assignments<3>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CheckedConvolvedGateUp {
    Expanded(Assignments<4>),
    Segmented(Assignments<6>),
    Separate {
        gate: Assignments<3>,
        up: Assignments<3>,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckedConvolvedEntries {
    layers: Vec<CheckedConvolvedLayer>,
    convolve_input: Assignments<2>,
    convolve_input_f32: Assignments<2>,
    activation: Assignments<1>,
    rht: Option<Assignments<1>>,
    none: Assignments<0>,
}

impl CheckedConvolvedEntries {
    fn new(plan: &DraftProgramPlan, binding: &crate::ConvolutionBinding) -> Self {
        let (a, f32) = (plan.activation(), Element::f32());
        Self {
            layers: binding
                .layers
                .iter()
                .enumerate()
                .map(|(index, layer)| {
                    let qkv = if layer.query.element == layer.key.element
                        && layer.key.element == layer.value.element
                    {
                        CheckedConvolvedQkv::Fused(segmented(a, layer.query.element, a))
                    } else {
                        CheckedConvolvedQkv::Separate {
                            query: projected(a, layer.query.element, a),
                            key: projected(a, layer.key.element, a),
                            value: projected(a, layer.value.element, a),
                        }
                    };
                    let gate_up = if layer.uses_fused_expand(binding.input_basis) {
                        CheckedConvolvedGateUp::Expanded([
                            ("NW", f32),
                            ("GW", layer.gate.element),
                            ("UW", layer.up.element),
                            ("A", a),
                        ])
                    } else if layer.uses_segmented_gate_up(binding.input_basis) {
                        CheckedConvolvedGateUp::Segmented(segmented(a, layer.gate.element, a))
                    } else {
                        CheckedConvolvedGateUp::Separate {
                            gate: projected(a, layer.gate.element, a),
                            up: projected(a, layer.up.element, a),
                        }
                    };
                    let feed_forward_residual_norm = binding
                        .layers
                        .get(index + 1)
                        .map(|next| normed(next.attention_norm, a));
                    CheckedConvolvedLayer {
                        attention_norm: normed(layer.attention_norm, a),
                        attention_coefficients: projected(
                            a,
                            layer.attention_coefficients.element,
                            f32,
                        ),
                        qkv,
                        output: projected(a, layer.output.element, f32),
                        attention_residual_norm: normed(layer.feed_forward_norm, a),
                        feed_forward_norm: normed(layer.feed_forward_norm, a),
                        feed_forward_coefficients: projected(
                            a,
                            layer.feed_forward_coefficients.element,
                            f32,
                        ),
                        gate_up,
                        down: projected(a, layer.down.element, f32),
                        feed_forward_residual_norm,
                    }
                })
                .collect(),
            convolve_input: [("A", a), ("Y", a)],
            convolve_input_f32: [("A", a), ("Y", f32)],
            activation: [("A", a)],
            rht: binding.input_basis.map(|_| [("A", a)]),
            none: [],
        }
    }

    fn entries<G: ElementBoundDraft>(&self) -> ConvolvedEntries<'_, G> {
        ConvolvedEntries {
            layers: self
                .layers
                .iter()
                .map(|layer| ConvolvedLayerEntries {
                    attention_norm: G::bind(&layer.attention_norm[..]),
                    attention_coefficients: G::bind_ranged(&layer.attention_coefficients[..]),
                    qkv: match &layer.qkv {
                        CheckedConvolvedQkv::Fused(seg) => {
                            ConvolvedQkvEntries::Fused(G::bind_ranged(&seg[..]))
                        }
                        CheckedConvolvedQkv::Separate { query, key, value } => {
                            ConvolvedQkvEntries::Separate {
                                query: G::bind_ranged(&query[..]),
                                key: G::bind_ranged(&key[..]),
                                value: G::bind_ranged(&value[..]),
                            }
                        }
                    },
                    output: G::bind_ranged(&layer.output[..]),
                    attention_residual_norm: G::bind(&layer.attention_residual_norm[..]),
                    feed_forward_norm: G::bind(&layer.feed_forward_norm[..]),
                    feed_forward_coefficients: G::bind_ranged(&layer.feed_forward_coefficients[..]),
                    gate_up: match &layer.gate_up {
                        CheckedConvolvedGateUp::Expanded(expand) => {
                            ConvolvedGateUpEntries::Expanded(G::bind_ranged(&expand[..]))
                        }
                        CheckedConvolvedGateUp::Segmented(seg) => {
                            ConvolvedGateUpEntries::Segmented(G::bind_ranged(&seg[..]))
                        }
                        CheckedConvolvedGateUp::Separate { gate, up } => {
                            ConvolvedGateUpEntries::Separate {
                                gate: G::bind_ranged(&gate[..]),
                                up: G::bind_ranged(&up[..]),
                            }
                        }
                    },
                    down: G::bind_ranged(&layer.down[..]),
                    feed_forward_residual_norm: layer
                        .feed_forward_residual_norm
                        .as_ref()
                        .map(|norm| G::bind(&norm[..])),
                })
                .collect(),
            convolve_input: G::bind(&self.convolve_input[..]),
            convolve_input_f32: G::bind(&self.convolve_input_f32[..]),
            convolve_residual: G::bind(&self.none[..]),
            gated: G::bind(&self.activation[..]),
            rht: self.rht.as_ref().map(|rht| G::bind(&rht[..])),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckedSelectorEntries {
    features: Assignments<2>,
    hidden: Assignments<3>,
    rht: Option<Assignments<1>>,
    none: Assignments<0>,
    chain: Assignments<2>,
    successor: Assignments<2>,
}

impl CheckedSelectorEntries {
    fn new(plan: &DraftProgramPlan, binding: crate::SelectorBinding) -> Self {
        let a = plan.activation();
        Self {
            features: normed(plan.output_norm(), a),
            hidden: projected(a, binding.hidden, a),
            rht: binding.input_basis.map(|_| [("A", a)]),
            none: [],
            chain: [("EW", binding.predecessor), ("A", a)],
            successor: [("EW", binding.successor), ("A", a)],
        }
    }

    fn entries<G: ElementBoundDraft>(&self) -> SelectorEntries<'_, G> {
        SelectorEntries {
            features: G::bind(&self.features[..]),
            hidden: G::bind_ranged(&self.hidden[..]),
            rht: self.rht.as_ref().map(|rht| G::bind(&rht[..])),
            top_k: G::bind(&self.none[..]),
            successor: G::bind(&self.successor[..]),
            chain: G::bind(&self.chain[..]),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckedCorrectorEntries {
    pass_norm: Assignments<2>,
    anchor_rows: Assignments<2>,
    feature_down: Assignments<3>,
    token: Option<Assignments<3>>,
    pass: Assignments<3>,
    context: Assignments<3>,
    anchor_norm: Assignments<2>,
    layers: Vec<CheckedCorrectorLayer>,
    output_norm: Assignments<2>,
    factor_input: Assignments<3>,
    outgoing: Assignments<3>,
    incoming: Assignments<3>,
    anchor: Assignments<3>,
    f32_rows: Assignments<1>,
    activated_rows: Assignments<1>,
    activation: Assignments<1>,
    none: Assignments<0>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckedCorrectorLayer {
    attention_norm: Assignments<2>,
    attention_input: Assignments<3>,
    attention_output: Assignments<3>,
    mlp_norm: Assignments<2>,
    up: Assignments<3>,
    down: Assignments<3>,
}

impl CheckedCorrectorEntries {
    fn new(plan: &DraftProgramPlan, binding: &crate::CorrectorBinding) -> Self {
        let (a, f32) = (plan.activation(), Element::f32());
        let map = |weight: crate::ScalableWeight| projected(a, weight.element, f32);
        Self {
            pass_norm: normed(plan.output_norm(), a),
            anchor_rows: normed(plan.fusion_norm(), a),
            feature_down: map(binding.feature_down),
            token: binding.token.map(map),
            pass: map(binding.pass),
            context: map(binding.context),
            anchor_norm: normed(binding.anchor_norm, a),
            layers: binding
                .layers
                .iter()
                .map(|layer| CheckedCorrectorLayer {
                    attention_norm: normed(layer.attention_norm, a),
                    attention_input: map(layer.attention_input),
                    attention_output: map(layer.attention_output),
                    mlp_norm: normed(layer.mlp_norm, a),
                    up: map(layer.up),
                    down: map(layer.down),
                })
                .collect(),
            output_norm: normed(binding.output_norm, a),
            factor_input: map(binding.factor_input),
            outgoing: map(binding.outgoing),
            incoming: map(binding.incoming),
            anchor: map(binding.anchor),
            f32_rows: [("Y", f32)],
            activated_rows: [("Y", a)],
            activation: [("A", a)],
            none: [],
        }
    }

    fn entries<G: ElementBoundDraft>(&self) -> CorrectorEntries<'_, G> {
        CorrectorEntries {
            pass_norm: G::bind(&self.pass_norm[..]),
            anchor_rows: G::bind(&self.anchor_rows[..]),
            top_k: G::bind(&self.none[..]),
            features: G::bind(&self.activation[..]),
            feature_down: G::bind_ranged(&self.feature_down[..]),
            token: self.token.as_ref().map(|token| G::bind_ranged(&token[..])),
            pass: G::bind_ranged(&self.pass[..]),
            nodes: G::bind(&self.none[..]),
            context: G::bind_ranged(&self.context[..]),
            context_bias: G::bind(&self.f32_rows[..]),
            anchor_norm: G::bind(&self.anchor_norm[..]),
            attention: G::bind(&self.activation[..]),
            layers: self
                .layers
                .iter()
                .map(|layer| CorrectorLayerEntries {
                    attention_norm: G::bind(&layer.attention_norm[..]),
                    attention_input: G::bind_ranged(&layer.attention_input[..]),
                    attention_output: G::bind_ranged(&layer.attention_output[..]),
                    attention_residual: G::bind(&self.f32_rows[..]),
                    mlp_norm: G::bind(&layer.mlp_norm[..]),
                    up: G::bind_ranged(&layer.up[..]),
                    activated: G::bind(&self.activated_rows[..]),
                    down: G::bind_ranged(&layer.down[..]),
                    down_residual: G::bind(&self.f32_rows[..]),
                })
                .collect(),
            output_norm: G::bind(&self.output_norm[..]),
            factors: G::bind(&self.activation[..]),
            factor_input: G::bind_ranged(&self.factor_input[..]),
            factor_activated: G::bind(&self.activated_rows[..]),
            outgoing: G::bind_ranged(&self.outgoing[..]),
            incoming: G::bind_ranged(&self.incoming[..]),
            anchor: G::bind_ranged(&self.anchor[..]),
            unit: G::bind(&self.f32_rows[..]),
            path: G::bind(&self.none[..]),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckedConvolvedLayer {
    attention_norm: Assignments<2>,
    attention_coefficients: Assignments<3>,
    qkv: CheckedConvolvedQkv,
    output: Assignments<3>,
    attention_residual_norm: Assignments<2>,
    feed_forward_norm: Assignments<2>,
    feed_forward_coefficients: Assignments<3>,
    gate_up: CheckedConvolvedGateUp,
    down: Assignments<3>,
    feed_forward_residual_norm: Option<Assignments<2>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckedMarkovEntries {
    embedding: [(&'static str, Element); 2],
    projection: [(&'static str, Element); 2],
}

impl CheckedMethodEntries {
    fn new(plan: &DraftProgramPlan, activation: Element) -> Result<Self, String> {
        match (plan.markov(), plan.selector(), plan.corrector()) {
            (None, None, None) => Ok(Self::DFlash),
            (Some(markov), None, None) => Ok(Self::DSpark(CheckedMarkovEntries {
                embedding: [("EW", markov.embedding), ("A", activation)],
                projection: [("DW", markov.projection), ("A", activation)],
            })),
            (None, Some(binding), None) => Ok(Self::DFlash2(CheckedSelectorEntries::new(plan, binding))),
            (None, None, Some(binding)) => Ok(Self::LiLiCorr(CheckedCorrectorEntries::new(plan, binding))),
            _ => Err("draft program plan specifies multiple draft methods".into()),
        }
    }

    fn entries<G: ElementBoundDraft>(&self) -> MethodEntries<'_, G> {
        match self {
            Self::DFlash => MethodEntries::DFlash,
            Self::DSpark(markov) => MethodEntries::DSpark(MarkovEntries {
                embedding: G::bind(&markov.embedding[..]),
                projection: G::bind_ranged(&markov.projection[..]),
            }),
            Self::DFlash2(selector) => MethodEntries::DFlash2(selector.entries::<G>()),
            Self::LiLiCorr(corrector) => MethodEntries::LiLiCorr(corrector.entries::<G>()),
        }
    }
}

impl CheckedDraftEntries {
    /// `landing`: of the block's token table, when it has landing slots.
    fn new(plan: &DraftProgramPlan, backend: BackendName, landing: Option<CheckedLandingEntries>) -> Result<Self, String> {
        let activation = plan.activation();
        Ok(Self {
            landing,
            layers: plan
                .blocks()
                .iter()
                .map(|block| {
                    Ok((
                        Box::new(CheckedAttentionEntries::new(block.attention, backend, false)?),
                        Box::new(CheckedAttentionEntries::new(block.injection, backend, false)?),
                        Box::new(CheckedFeedForwardEntries::new(block.feed_forward, backend)?),
                        block
                            .bank()
                            .map(|(feed_forward, bank)| {
                                CheckedBankEntries::new(feed_forward, bank, backend).map(Box::new)
                            })
                            .transpose()?,
                    ))
                })
                .collect::<Result<_, String>>()?,
            streams: plan.streams().is_some(),
            embedding: [("EW", plan.embedding().table), ("A", activation)],
            entry_norm: plan.entry_norm().map(|nw| [("NW", nw)]),
            head: readout::CheckedProjectionEntries::new(
                plan.projection(),
                plan.output_norm(),
                activation,
                plan.shortlist().is_some()
                    || plan
                        .projection_input_basis()
                        .is_some_and(|b| b.static_rht_mode().is_none()),
            ),
            projection_features: (plan.shortlist().is_some()
                || plan
                    .projection_input_basis()
                    .is_some_and(|b| b.static_rht_mode().is_none()))
            .then(|| normed(plan.output_norm(), activation)),
            projection_rht: plan
                .projection_input_basis()
                .filter(|b| b.static_rht_mode().is_none())
                .map(|_| [("A", activation)]),
            shortlist: plan.shortlist().map(|shortlist| CheckedDraftShortlistEntries {
                coarse: [("OW", shortlist.coarse_element()), ("A", activation)],
                none: [],
            }),
            selection: [],
            widen: [("A", activation)],
            convolved: plan.convolutions().map(|binding| CheckedConvolvedEntries::new(plan, binding)),
            method: CheckedMethodEntries::new(plan, activation)?,
        })
    }

    fn entries<G: ElementBoundDraft + 'static>(&self) -> Result<DraftGraphEntries<'_, G>, String> {
        Ok(DraftGraphEntries {
            layers: self
                .layers
                .iter()
                .map(|(attention, injection, feed_forward, bank)| {
                    Ok(DraftLayerEntries {
                        attention: attention.entries()?,
                        injection: injection.entries()?,
                        feed_forward: feed_forward.entries(),
                        bank: bank.as_deref().map(CheckedBankEntries::entries::<G>),
                    })
                })
                .collect::<Result<Vec<_>, String>>()?,
            streams: self.streams.then(|| DraftStreamsEntries {
                repeat: G::bind(&self.selection[..]),
                sinkhorn: SinkhornEntries {
                    site: G::bind(&self.selection[..]),
                    collapse: G::bind(&self.selection[..]),
                    join: G::bind(&self.selection[..]),
                },
            }),
            embedding: G::bind(&self.embedding[..]),
            entry_norm: self.entry_norm.as_ref().map(|entry| G::bind(&entry[..])),
            landing: self.landing.as_ref().map(CheckedLandingEntries::entries::<G>),
            head: self.head.entries(),
            projection_features: self
                .projection_features
                .as_ref()
                .map(|entry| G::bind(&entry[..])),
            projection_rht: self.projection_rht.as_ref().map(|entry| G::bind(&entry[..])),
            shortlist: self.shortlist.as_ref().map(|shortlist| DraftShortlistEntries {
                coarse: G::bind_ranged(&shortlist.coarse[..]),
                selection: G::bind(&shortlist.none[..]),
                rows: G::bind(&shortlist.none[..]),
                compact_select: G::bind(&shortlist.none[..]),
                placement: G::bind(&shortlist.none[..]),
            }),
            shape: G::bind(&self.selection[..]),
            sample: G::bind(&self.selection[..]),
            confidence: G::bind(&self.selection[..]),
            widen: G::bind(&self.widen[..]),
            convolved: self.convolved.as_ref().map(CheckedConvolvedEntries::entries::<G>),
            method: self.method.entries::<G>(),
        })
    }
}

/// The model numbers a draft's graphs are built of beside its topology
/// ([`DraftModelTopology`]), the same in every class.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DraftModelNumbers<D> {
    /// The decoder's (and the draft's) hidden width.
    hidden: D,
    /// The decoder's vocabulary: the readout's rows and the codebooks'.
    vocabulary: D,
    /// Per draft layer, its feed-forward's numbers (dense or routed).
    feed_forward: Vec<FeedForwardNumbers<D>>,
    /// Sinkhorn hyper-connection stream geometry, when the draft uses them.
    streams: Option<StreamsGeometry<D, D>>,
    /// A convolved backbone's taps and coefficient group width.
    convolution: Option<[D; 2]>,
    method: MethodNumbers<D>,
    /// The weights the graphs read.
    weights: GraphWeights<D>,
}

/// The method and what its selection reads beside the readout.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum MethodNumbers<D> {
    DFlash,
    /// DSpark and its Markov table width.
    DSpark { rank: D },
    /// DFlash2, its selector's top-k and its codebook width.
    DFlash2 { top_k: D, rank: D },
    /// LiLiCorr, its corrector's top-k and epsilons, and its widths.
    LiLiCorr { topology: CorrectorTopology<RealIndex>, widths: CorrectorNumbers<D> },
}

/// LiLiCorr's corrector widths.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CorrectorNumbers<D> {
    width: D,
    heads: D,
    factor: D,
    mlp: D,
}

impl<D> Numbers<D> for DraftModelNumbers<D> {
    type Of<E> = DraftModelNumbers<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> DraftModelNumbers<E> {
        DraftModelNumbers {
            hidden: f(self.hidden),
            vocabulary: f(self.vocabulary),
            feed_forward: self
                .feed_forward
                .into_iter()
                .map(|ffn| ffn.map(&mut *f))
                .collect(),
            streams: self.streams.map(|streams| streams.map(&mut *f)),
            convolution: self.convolution.map(|pair| pair.map(&mut *f)),
            method: match self.method {
                MethodNumbers::DFlash => MethodNumbers::DFlash,
                MethodNumbers::DSpark { rank } => MethodNumbers::DSpark { rank: f(rank) },
                MethodNumbers::DFlash2 { top_k, rank } => MethodNumbers::DFlash2 { top_k: f(top_k), rank: f(rank) },
                MethodNumbers::LiLiCorr { topology, widths } => MethodNumbers::LiLiCorr {
                    topology,
                    widths: CorrectorNumbers {
                        width: f(widths.width),
                        heads: f(widths.heads),
                        factor: f(widths.factor),
                        mlp: f(widths.mlp),
                    },
                },
            },
            weights: self.weights.map(&mut *f),
        }
    }
}

/// A class's part of its graph's key, at `D` its numbers and `A` its
/// attention topologies (indexed in a key, resolved in a builder): its
/// topology, its entry rows (every injection's rows, the one fact the
/// classes of a topology vary) and its layers' attention in each pass it
/// runs.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DraftClass<D, A = AttentionTopology<RealIndex, TableIndex>> {
    topology: ClassTopology,
    entry_rows: D,
    slots: u64,
    passes: ClassPasses<AttentionPass<D, A>>,
}

impl<D, A> DraftClass<D, A> {
    /// It with each pass's attention topology `f` of its own.
    fn resolve<B>(self, mut f: impl FnMut(A) -> B) -> DraftClass<D, B> {
        DraftClass {
            topology: self.topology,
            entry_rows: self.entry_rows,
            slots: self.slots,
            passes: self.passes.map(|pass| AttentionPass { topology: f(pass.topology), numbers: pass.numbers }),
        }
    }
}

/// One layer's attention in one pass as a class's split gives it, before
/// its numbers and reals are a key's or a builder's.
type SplitPass = AttentionPass<u64, AttentionTopology<f64, Arc<[u8]>>>;

/// A class's passes over the draft's layers: an injection-only class
/// injects the layers it does not skip; a drafting class injects every
/// layer and runs each in its block pass.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum ClassPasses<A> {
    Injection(Vec<Option<A>>),
    Drafting(Vec<DraftingLayer<A>>),
}

/// One layer's attention in a drafting class's injection and block passes.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DraftingLayer<A> {
    injection: A,
    block: A,
}

/// One layer's attention in one pass: its topology (its reals and tables
/// indexed in a key, as arguments and tables in a builder) and its numbers.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct AttentionPass<D, A = AttentionTopology<RealIndex, TableIndex>> {
    topology: A,
    numbers: AttentionBlock<D>,
}

impl<A> ClassPasses<A> {
    fn map<B>(self, mut f: impl FnMut(A) -> B) -> ClassPasses<B> {
        self.map_passes(|pass, _| f(pass))
    }

    /// It with each pass `f` of its own and whether it is an injection.
    fn map_passes<B>(self, mut f: impl FnMut(A, bool) -> B) -> ClassPasses<B> {
        match self {
            Self::Injection(layers) => {
                ClassPasses::Injection(layers.into_iter().map(|layer| layer.map(|pass| f(pass, true))).collect())
            }
            Self::Drafting(layers) => ClassPasses::Drafting(
                layers
                    .into_iter()
                    .map(|layer| DraftingLayer { injection: f(layer.injection, true), block: f(layer.block, false) })
                    .collect(),
            ),
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Injection(layers) => layers.len(),
            Self::Drafting(layers) => layers.len(),
        }
    }

    /// Each layer's injection pass, none where the class skips it.
    fn injection(&self, index: usize) -> Option<&A> {
        match self {
            Self::Injection(layers) => layers[index].as_ref(),
            Self::Drafting(layers) => Some(&layers[index].injection),
        }
    }
}

impl<D, A> Numbers<D> for DraftClass<D, A> {
    type Of<E> = DraftClass<E, A>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> DraftClass<E, A> {
        DraftClass {
            topology: self.topology,
            entry_rows: f(self.entry_rows),
            slots: self.slots,
            passes: self
                .passes
                .map(|pass| AttentionPass { topology: pass.topology, numbers: pass.numbers.map(&mut *f) }),
        }
    }
}

/// What decides a draft class's graph beside its model's: the classes a
/// topology's template certifies differ only in their entry rows and drafting
/// slots, whose attention forms (`RowForm`) it fixes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct ClassTopology {
    proposals: u64,
    /// Rows of each slot's block (`DraftDefinition::block_rows`).
    block_rows: u64,
    shaped: bool,
    windowed: bool,
    device: bool,
    rows: RowForm,
    /// The block pass's attention form (`RowForm::of(slots * block_rows)`),
    /// `None` for an injection-only class (`slots == 0`).
    block_form: Option<RowForm>,
}

impl ClassTopology {
    fn of(class: DraftGraphClass, draft: &DraftDefinition) -> Self {
        let block_rows = draft.block_rows(class.proposals);
        Self {
            proposals: class.proposals,
            block_rows,
            shaped: class.shaped,
            windowed: class.windowed,
            device: class.device,
            rows: RowForm::of(class.entry_rows),
            block_form: (class.slots > 0).then(|| RowForm::of(class.slots * block_rows)),
        }
    }
}

/// A corrector's top-k (which sizes its norms' identity constants) and,
/// at `R`, its epsilons: each layer's attention and MLP norms', its
/// feature, output and anchor norms', and its unit vectors'.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CorrectorTopology<R> {
    top_k: u64,
    layers: Vec<[R; 2]>,
    feature: R,
    output: R,
    anchor: R,
    vector: R,
}

impl<R> Numbers<R> for CorrectorTopology<R> {
    type Of<E> = CorrectorTopology<E>;
    fn map<E>(self, f: &mut impl FnMut(R) -> E) -> CorrectorTopology<E> {
        CorrectorTopology {
            top_k: self.top_k,
            layers: self.layers.into_iter().map(|pair| pair.map(&mut *f)).collect(),
            feature: f(self.feature),
            output: f(self.output),
            anchor: f(self.anchor),
            vector: f(self.vector),
        }
    }
}

/// A draft's own scalars, at `R`: the output norm's epsilon (every draft
/// norm's), the block embedding's scale, the target entry norm's epsilon (when
/// `DraftEmbedding::Target` + `EntryNorm::Rms`), and the readout's logit softcap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DraftScalars<R> {
    epsilon: R,
    embedding_scale: R,
    entry_norm_epsilon: R,
    softcap: R,
}

impl<R> Numbers<R> for DraftScalars<R> {
    type Of<E> = DraftScalars<E>;
    fn map<E>(self, f: &mut impl FnMut(R) -> E) -> DraftScalars<E> {
        DraftScalars {
            epsilon: f(self.epsilon),
            embedding_scale: f(self.embedding_scale),
            entry_norm_epsilon: f(self.entry_norm_epsilon),
            softcap: f(self.softcap),
        }
    }
}

/// A draft's topology beside its classes': everything its graphs are built
/// of that no model number is.
/// Per-weight input-basis rotation flags for one convolved draft layer,
/// gated strictly on `weight.element.is_trellis()`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
struct ConvolvedLayerRht {
    attention_coefficients: bool,
    query: bool,
    key: bool,
    value: bool,
    output: bool,
    feed_forward_coefficients: bool,
    gate: bool,
    up: bool,
    down: bool,
}

impl ConvolvedLayerRht {
    fn of(layer: &crate::ConvolvedLayerBinding, basis: Option<InputBasis>) -> Self {
        Self {
            attention_coefficients: layer.rht_attention_coefficients(basis),
            query: layer.rht_query(basis),
            key: layer.rht_key(basis),
            value: layer.rht_value(basis),
            output: layer.rht_output(basis),
            feed_forward_coefficients: layer.rht_feed_forward_coefficients(basis),
            gate: layer.rht_gate(basis),
            up: layer.rht_up(basis),
            down: layer.rht_down(basis),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DraftModelTopology {
    backend: BackendName,
    activation: Element,
    /// The block's mask rows (`DraftDefinition::max_proposals`), which its
    /// constants and views are sized by.
    mask_rows: u64,
    /// Each layer's feed-forward topology (dense or resident routed MoE).
    feed_forward: Vec<FeedForwardTopology<RealIndex>>,
    /// Sinkhorn hyper-connection mixing epsilons and exit collapse, when
    /// the draft backbone uses them.
    streams: Option<(SinkhornTopology<RealIndex>, SinkhornExit)>,
    /// The draft's element assignments.
    entries: CheckedDraftEntries,
    token_scope: WeightScope,
    embedding_rht_mode: u64,
    /// The vocabulary projection as stored: the packed projection, or the
    /// planes of a scope another reader selected a class of
    /// (`ModelLoadPlan::finalize_readout`), read through their full pass.
    projection: readout::StoredHead,
    projection_input_basis: Option<InputBasis>,
    /// Planned shortlist readout strategy (`Separate` or zero-VRAM `InPlaceElastic`).
    shortlist: Option<crate::DraftShortlist>,
    /// Active draft input basis for trellis projections in convolved layers.
    convolved_input_basis: Option<InputBasis>,
    /// Per-layer trellis rotation flags for convolved layers.
    convolved_rht: Vec<ConvolvedLayerRht>,
    /// Active draft input basis when `selector_hidden.weight` is trellis.
    selector_input_basis: Option<InputBasis>,
    scalars: DraftScalars<RealIndex>,
}

/// A draft's topology and its numbers' facts: one per model and backend
/// ([`DraftSplit::of`]), in every class's key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DraftModel {
    topology: DraftModelTopology,
    numbers: DraftModelNumbers<FactIndex>,
}

/// A draft graph's topology key ([`record_draft_graph`]).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct DraftKey {
    model: Arc<DraftModel>,
    class: DraftClass<FactIndex>,
}

/// The weights a draft graph reads: the drafter's, and the target's token
/// table and readout it shares.
fn draft_reads(role: WeightRole) -> bool {
    match role.scope {
        WeightScope::Draft | WeightScope::DraftSublayer(_) | WeightScope::CorrectorLayer(_) => true,
        WeightScope::Target => {
            matches!(
                role.kind,
                WeightKind::Embedding
                    | WeightKind::EntryNorm
                    | WeightKind::Output
                    | WeightKind::OutputPlane(_)
            )
        }
        _ => false,
    }
}

/// A draft planned on a backend, split once into what every class's graph
/// is built of ([`Self::class`]): the only reading of the model behind a
/// draft graph.
struct DraftSplit<'d> {
    draft: &'d DraftDefinition,
    /// Each layer's history rows and slab rows, and the history's visible
    /// spans (`DraftGeometry`).
    histories: &'d [(u64, u32)],
    segments: u64,
    model: Arc<DraftModel>,
    /// The model numbers' facts, which every class's extend.
    facts: FactSink,
    /// Each layer's attention operator and shape, and whether an injection
    /// may skip it (`skippable_layers`).
    attentions: Vec<(&'d magnitude_family_contracts::Attention, crate::AttentionShape, bool)>,
    /// Per draft layer, its sublayers' weight views normalized to block 0,
    /// used to prove two layers have identical weight plans.
    layer_weights: Vec<Vec<WeightView<u64>>>,
}

impl<'d> DraftSplit<'d> {
    fn of(
        backend: BackendName,
        load: &ModelLoadPlan,
        plan: &DraftProgramPlan,
        geometry: &'d DraftGeometry<'d>,
    ) -> Result<Self, GraphError> {
        let decoder = &geometry.definition.decoder;
        let draft = geometry.draft;
        if geometry.layers.len() != draft.blocks.len() {
            return Err("draft geometry disagrees with the draft's layers".into());
        }
        let skippable = skippable_layers(draft)?;
        let checked_entries = CheckedDraftEntries::new(
            plan,
            backend,
            CheckedLandingEntries::of(load, token_table(draft))?,
        )?;
        let mut facts = FactSink::new();
        let (mut feed_forward_topologies, mut attentions, mut feed_forward_numbers) =
            (Vec::new(), Vec::new(), Vec::new());
        for index in 0..draft.blocks.len() {
            let paired = operators::draft::draft_block(draft, index).map_err(|error| error.to_string())?;
            let Mixer::Attention(attention) = paired.mixer else {
                return Err("draft layers attend".into());
            };
            let shape =
                operators::attention::shape(decoder.hidden, attention, None).map_err(|error| error.to_string())?;
            let scope = draft_sublayer(index, 1)?;
            let ffn_sublayer = paired
                .feed_forward
                .ok_or("draft layers have a feed-forward")?;
            let (mut split_banks, mut split_parks) = (Vec::new(), Vec::new());
            let layer_bank = match checked_entries.layers[index].3.as_ref() {
                Some(checked_bank) => LayerBank::Streamed(BankGraph {
                    entries: checked_bank.entries::<NativeGraphMetadata>(),
                    ports: &mut split_banks,
                    parks: &mut split_parks,
                    unified: None,
                }),
                None => LayerBank::<NativeGraphMetadata>::Held,
            };
            let (ffn_topology, ffn_numbers) = match ffn_sublayer.op {
                operators::FeedForward::Dense(dense) => {
                    let (expansion, widths) = dense_graph::split(load, scope, &dense.up)?;
                    (
                        FeedForwardTopology::Dense {
                            expansion,
                            post_norm: None,
                        },
                        FeedForwardNumbers::Dense(widths),
                    )
                }
                operators::FeedForward::Routed(shape) => {
                    let (topology, numbers) = routed_graph::split(
                        load,
                        scope,
                        routed_graph::RoutedSource::Operator {
                            routed: shape,
                            hidden: decoder.hidden,
                        },
                        &layer_bank,
                    )?;
                    (
                        FeedForwardTopology::Routed(topology),
                        FeedForwardNumbers::Routed(numbers),
                    )
                }
                operators::FeedForward::GeneralRouted(operator) => {
                    let shape = GeneralRoutedShape::of(decoder.hidden, operator)
                        .map_err(|error| error.to_string())?;
                    let (topology, numbers) =
                        general_split(load, scope, &shape, operator.input_basis, None, &layer_bank)?;
                    (
                        FeedForwardTopology::GeneralRouted(topology),
                        FeedForwardNumbers::GeneralRouted(numbers),
                    )
                }
                operators::FeedForward::Parallel(_) => {
                    return Err("draft layers run no parallel feed-forward form".into());
                }
            };
            feed_forward_topologies.push(facts.index_reals(ffn_topology));
            attentions.push((attention, shape, skippable[index]));
            feed_forward_numbers.push(ffn_numbers);
        }
        let (streams_numbers, streams_topology) =
            match StreamsGeometry::from_residual(decoder.hidden, &draft.residual)
                .map_err(|error| error.to_string())?
            {
                None => (None, None),
                Some(geometry) => {
                    let StreamsMixing::Sinkhorn { input, numerics } = geometry.mixing else {
                        return Err("draft layers admit Sinkhorn hyper-connections only".into());
                    };
                    let exit = match input {
                        magnitude_family_contracts::SinkhornInput::PreviousSite => {
                            SinkhornExit::LastPre
                        }
                        magnitude_family_contracts::SinkhornInput::OwnSite => SinkhornExit::Mean,
                    };
                    let numbers = StreamsGeometry {
                        hidden: geometry.hidden,
                        streams: geometry.streams,
                        mixing: StreamsMixing::Sinkhorn {
                            input,
                            numerics: u64::from(numerics.iterations),
                        },
                    };
                    let topology = facts.index_reals(numerics.topology());
                    (Some(numbers), Some((topology, exit)))
                }
            };
        let mut real = |value: f64| facts.real(value);
        let method = match &draft.method {
            DraftMethod::DFlash => MethodNumbers::DFlash,
            DraftMethod::DSpark { markov, .. } => MethodNumbers::DSpark { rank: markov.rank() },
            DraftMethod::DFlash2 { selector } => MethodNumbers::DFlash2 { top_k: selector.top_k, rank: selector.rank },
            DraftMethod::LiLiCorr { corrector } => MethodNumbers::LiLiCorr {
                topology: CorrectorTopology {
                    top_k: corrector.top_k,
                    layers: corrector
                        .layers
                        .iter()
                        .map(|layer| [real(layer.attention_norm.epsilon), real(layer.mlp_norm.epsilon)])
                        .collect(),
                    feature: real(corrector.feature_norm.epsilon),
                    output: real(corrector.output_norm.epsilon),
                    anchor: real(corrector.anchor_norm.epsilon),
                    vector: real(corrector.vector_epsilon),
                },
                widths: CorrectorNumbers {
                    width: corrector.width,
                    heads: corrector.heads,
                    factor: corrector.factor,
                    mlp: corrector.mlp(),
                },
            },
        };
        let numbers = DraftModelNumbers {
            hidden: decoder.hidden,
            vocabulary: decoder.active_vocabulary(),
            feed_forward: feed_forward_numbers,
            streams: streams_numbers,
            convolution: draft.convolutions.as_ref().map(|convolutions| [convolutions.kernel, convolutions.group]),
            method,
            weights: GraphWeights::of_draft(load, draft_reads)?,
        };
        let topology = DraftModelTopology {
            backend,
            activation: activation(decoder.activation_dtype),
            mask_rows: draft.max_proposals(),
            feed_forward: feed_forward_topologies,
            streams: streams_topology,
            entries: checked_entries,
            token_scope: token_table(draft).scope,
            embedding_rht_mode: plan.embedding().rht_mode(),
            projection: readout::HeadPlans::of(
                load,
                match draft.output {
                    Some(_) => WeightScope::Draft,
                    None => WeightScope::Target,
                },
            )?
            .selected(),
            projection_input_basis: plan.projection_input_basis(),
            shortlist: plan.shortlist(),
            convolved_input_basis: plan.convolutions().and_then(|c| c.input_basis),
            convolved_rht: plan
                .convolutions()
                .map(|c| {
                    c.layers
                        .iter()
                        .map(|layer| ConvolvedLayerRht::of(layer, c.input_basis))
                        .collect()
                })
                .unwrap_or_default(),
            selector_input_basis: plan.selector().and_then(|s| s.input_basis),
            scalars: facts.index_reals(DraftScalars {
                epsilon: draft.output_norm.epsilon,
                embedding_scale: draft.embedding_scale,
                entry_norm_epsilon: match (&draft.embedding, &decoder.entry.norm) {
                    (DraftEmbedding::Target, Some(EntryNorm::Rms { norm, .. })) => norm.epsilon,
                    _ => 0.0,
                },
                softcap: match &draft.method {
                    // `cap * tanh(score / cap)` is strictly monotonic for `cap > 0`, so
                    // greedy `argmax_c` over post-correction softcapped scores equals
                    // `argmax_c` over raw `unary + correction`. Skipping readout softcap
                    // passes uncapped logits into `draft_top_k` and `draft_path_step`.
                    DraftMethod::DFlash2 { selector }
                        if selector.softcap_mode == SelectorSoftcapMode::AfterCorrection =>
                    {
                        0.0
                    }
                    _ => draft.logit_softcap.unwrap_or(0.0),
                },
            }),
        };
        let mut layer_weights = vec![Vec::new(); draft.blocks.len()];
        for weight_plan in load.weights() {
            if let WeightScope::DraftSublayer(SublayerIndex { block, sublayer }) =
                weight_plan.role.scope
            {
                if let Some(slot) = layer_weights.get_mut(block as usize) {
                    let mut view = WeightView::of(load, weight_plan);
                    view.role.scope = WeightScope::DraftSublayer(SublayerIndex {
                        block: 0,
                        sublayer,
                    });
                    slot.push(view);
                }
            }
        }
        Ok(Self {
            draft,
            histories: &geometry.layers,
            segments: geometry.segments,
            model: Arc::new(DraftModel { numbers: facts.index(numbers), topology }),
            facts,
            attentions,
            layer_weights,
        })
    }

    /// The attention site of a draft layer's pass over `rows` rows in
    /// `segments` visible spans of its history (`history`: its rows and
    /// slab rows); an injection (`inject_only`) appends the entry rows'
    /// keys and values alone.
    fn site(
        operator: &'d magnitude_family_contracts::Attention,
        shape: crate::AttentionShape,
        (epsilon, activation): (f32, Element),
        rows: u64,
        segments: u64,
        (history_rows, slab_rows): (u64, u32),
        inject_only: bool,
    ) -> AttentionSite<'d> {
        AttentionSite {
            rows,
            segments,
            history_rows,
            slab_rows,
            // The draft's classes list no history row tiles.
            history_tiles: 0,
            shape,
            operator,
            epsilon,
            head_epsilon: epsilon,
            post_norm: None,
            activation,
            inject_only,
            causal_cache: false,
            selection: None,
            picked: None,
            controls: crate::programs::graph::draft::ControlSource::Uploaded,
        }
    }

    /// Class `class`'s topology and each layer's attention in each pass it
    /// runs, split: every injection over the class's entry rows.
    fn split_class(&self, class: DraftGraphClass) -> Result<(ClassTopology, ClassPasses<SplitPass>), GraphError> {
        let topology = ClassTopology::of(class, self.draft);
        let scalars = (self.draft.output_norm.epsilon as f32, self.model.topology.activation);
        let pass = |index: usize, rows: u64, segments: u64, inject_only: bool| -> Result<SplitPass, GraphError> {
            let (operator, shape, _) = self.attentions[index];
            let site = Self::site(operator, shape, scalars, rows, segments, self.histories[index], inject_only);
            let (topology, numbers) = split(&site)?;
            Ok(AttentionPass { topology, numbers })
        };
        let layers = 0..self.attentions.len();
        let passes = match class.slots {
            0 => ClassPasses::Injection(
                layers
                    .map(|index| {
                        let skippable = self.attentions[index].2;
                        (!skippable || class.windowed)
                            .then(|| pass(index, class.entry_rows, 1, true))
                            .transpose()
                    })
                    .collect::<Result<_, _>>()?,
            ),
            slots => ClassPasses::Drafting(
                layers
                    .map(|index| {
                        Ok(DraftingLayer {
                            injection: pass(index, class.entry_rows, 1, true)?,
                            block: pass(index, slots * topology.block_rows, self.segments, false)?,
                        })
                    })
                    .collect::<Result<_, GraphError>>()?,
            ),
        };
        Ok((topology, passes))
    }

    /// Class `class`'s key and facts: the model's, its entry rows and each
    /// layer's attention in each pass the class runs.
    fn class(&self, class: DraftGraphClass) -> Result<(DraftKey, FactSink), GraphError> {
        let (key, facts, _) = self.class_with_passes(class)?;
        Ok((key, facts))
    }

    /// Like [`Self::class`], also returning whether every active layer's raw
    /// attention passes are identical (avoiding a second [`Self::split_class`]).
    fn class_with_passes(
        &self,
        class: DraftGraphClass,
    ) -> Result<(DraftKey, FactSink, bool), GraphError> {
        let (topology, passes) = self.split_class(class)?;
        let raw_passes_identical = match &passes {
            ClassPasses::Injection(layers) => {
                let mut active = layers.iter().flatten();
                match active.next() {
                    Some(first) => active.all(|layer| layer == first),
                    None => true,
                }
            }
            ClassPasses::Drafting(layers) => {
                layers.first().is_none_or(|first| layers[1..].iter().all(|layer| layer == first))
            }
        };
        let mut facts = self.facts.clone();
        let entry_rows = facts.fact(class.entry_rows);
        let passes = passes.map_passes(|pass, injection| {
            let topology = facts.index_reals(pass.topology).tables(|bytes| facts.table(bytes));
            // Every injection's rows are the entry rows' one fact.
            let numbers = match injection {
                true => pass
                    .numbers
                    .map(&mut Some)
                    .at_rows(None)
                    .map(&mut |number: Option<u64>| number.map_or(entry_rows, |number| facts.fact(number))),
                false => facts.index(pass.numbers),
            };
            AttentionPass { topology, numbers }
        });
        let key = DraftKey {
            model: Arc::clone(&self.model),
            class: DraftClass { topology, entry_rows, slots: class.slots, passes },
        };
        Ok((key, facts, raw_passes_identical))
    }
}

/// Direct contract sizing records zero traces.
#[cfg(test)]
pub(crate) fn draft_traces_recorded() -> usize {
    0
}

/// The storage and bound constants of the draft's graph family over
/// `classes`, from direct contract sizing (`certify_draft_family`).
#[cfg(test)]
pub(crate) fn checked_draft_family_storage(
    backend: BackendName,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry<'_>,
    classes: impl IntoIterator<Item = DraftGraphClass>,
) -> Result<CheckedGraphResources, GraphError> {
    checked_draft_family_with_kernels(backend, load, plan, geometry, classes)
        .map(|(resources, _, _)| resources)
}

/// Whether `draft` uses the admitted Inkling 2 RNN DSpark form
/// (`DraftFusion::SoftmaxMix`, `DraftMask::Learned`, and
/// `MarkovHead::RnnHidden`). Partial combinations are rejected by
/// `operators::draft::admit`.
pub(crate) fn is_rnn_dspark(draft: &DraftDefinition) -> bool {
    matches!(
        draft.fusion,
        magnitude_family_contracts::DraftFusion::SoftmaxMix { .. }
    ) && matches!(
        draft.mask,
        magnitude_family_contracts::DraftMask::Learned(_)
    ) && matches!(
        draft.method,
        DraftMethod::DSpark {
            markov: magnitude_family_contracts::MarkovHead::RnnHidden(_),
            ..
        }
    )
}

pub(crate) fn checked_draft_family_with_kernels(
    backend: BackendName,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry<'_>,
    classes: impl IntoIterator<Item = DraftGraphClass>,
) -> Result<
    (
        CheckedGraphResources,
        std::collections::HashSet<seismic::KernelRequest>,
        crate::programs::graph::sizing::DraftFamilySizingCensus,
    ),
    GraphError,
> {
    let classes = classes.into_iter().collect::<Vec<_>>();
    if is_rnn_dspark(geometry.draft) {
        let max_entry = classes.iter().map(|c| c.entry_rows).max().unwrap_or(1);
        let max_slots = classes.iter().map(|c| c.slots).max().unwrap_or(1);
        let max_proposals = classes.iter().map(|c| c.proposals).max().unwrap_or(1);
        let hidden = geometry.definition.decoder.hidden;
        let budget = super::native_draft_rnn::RnnDraftBudget::of(
            geometry.draft,
            hidden,
            max_entry,
            max_slots,
            max_proposals,
            geometry.segments,
        );
        let binding_constant_allocations = budget.allocations();
        let binding_constant_bytes = budget.total_bytes().map_err(GraphError::from)?;
        let output = max_slots
            .saturating_mul(max_proposals)
            .saturating_mul(12)
            .max(64);
        let upload = max_entry.saturating_mul(64).max(64);
        // `BoundRnnDraft` eagerly allocates its Markov GPU tensors and shared
        // workspace arena directly from its binding `Charges`
        // (`binding_constant_bytes`), not from the shared workspace arena.
        let resources = CheckedGraphResources {
            storage: seismic::NativeGraphStorageBytes {
                workspace: 0,
                sync: 0,
                output,
                upload,
                recorded: Default::default(),
            },
            graphs: seismic::LaunchGraphs::default(),
            binding_constant_bytes,
            binding_constant_allocations,
            host_heap: seismic::HostHeap::default(),
        };
        return Ok((resources, std::collections::HashSet::new(), Default::default()));
    }
    let split = DraftSplit::of(backend, load, plan, geometry)?;
    DraftFamilyComposition::evaluate(&split, &classes)
}

/// Single-owner partitioner of draft graph classes into topology-identical
/// certification groups, shared by [`certify_draft_family`] and
/// [`DraftFamilyComposition`].
fn partition_draft_groups(
    split: &DraftSplit<'_>,
    classes: &[DraftGraphClass],
) -> Result<Vec<(ClassTopology, Vec<DraftGraphClass>)>, GraphError> {
    let mut groups: BTreeMap<ClassTopology, Vec<DraftGraphClass>> = BTreeMap::new();
    for &class in classes {
        let group = groups.entry(ClassTopology::of(class, split.draft)).or_default();
        if group.contains(&class) {
            return Err("draft graph class is duplicated".into());
        }
        group.push(class);
    }
    if groups.is_empty() {
        return Err("draft graph family has no classes".into());
    }
    Ok(groups.into_iter().collect())
}

fn certify_draft_group<L: Certified>(
    split: &DraftSplit<'_>,
    numbers: &DraftModelNumbers<Dim>,
    topology: ClassTopology,
    group: &[DraftGraphClass],
) -> Result<(L, Vec<GraphConstant>), GraphError> {
    let model = &split.model.topology;
    let entries = &model.entries;
    let (layout, all_constants) = L::certify_group(model.backend, group, |draft, class| {
        let parts = split
            .build(draft, entries.entries()?, numbers, class)
            .map_err(|error| error.context(format!("draft graph topology {topology:?}")))?;
        Ok((parts.plan, parts.constants))
    })?;
    let constants = all_constants.into_iter().flatten().collect();
    Ok((layout, constants))
}

struct DraftGroupOut {
    storage: seismic::NativeGraphStorageBytes,
    constants: Vec<GraphConstant>,
    plan_heap: seismic::HostHeap,
    topology_heap: seismic::HostHeap,
    plan_count: usize,
    decodes: bool,
    kernels: Vec<seismic::KernelRequest>,
    draft_width: Option<(bool, crate::programs::graph::sizing::DraftWidthSizingCensus)>,
}

/// Single-owner composition of a draft graph family's resources and kernel set,
/// used by both assessment and load reservation.
pub(crate) struct DraftFamilyComposition;

impl DraftFamilyComposition {
    pub(crate) fn evaluate(
        split: &DraftSplit<'_>,
        classes: &[DraftGraphClass],
    ) -> Result<
        (
            CheckedGraphResources,
            std::collections::HashSet<seismic::KernelRequest>,
            crate::programs::graph::sizing::DraftFamilySizingCensus,
        ),
        GraphError,
    > {
        let groups = partition_draft_groups(split, classes)?;
        let numbers = split.numbers();

        let group_outputs: Vec<DraftGroupOut> =
            crate::assessment::pool::par_for_results(&groups, |(topology, group)| {
                let (layout, constants) =
                    certify_draft_group::<SizingOutline>(split, &numbers, *topology, group)?;
                let draft_width = u8::try_from(topology.proposals).ok().and_then(|proposals| {
                    let proposing = proposals > 0
                        && !topology.shaped
                        && !topology.device
                        && topology.windowed
                        && topology.rows == RowForm::of(1)
                        && topology.block_form.is_some();
                    proposing.then(|| {
                        let decode_block =
                            topology.block_form == Some(RowForm::of(topology.block_rows));
                        (
                            decode_block,
                            crate::programs::graph::sizing::DraftWidthSizingCensus {
                                proposals,
                                rows_per_sequence: topology.block_rows,
                                calls: layout.launches().to_vec(),
                                timelines: layout.timeline_count(),
                            },
                        )
                    })
                });
                Ok::<_, GraphError>(DraftGroupOut {
                    storage: layout.storage_bytes(),
                    constants,
                    plan_heap: layout.plan_heap(),
                    topology_heap: layout.topology_heap(),
                    plan_count: group.len(),
                    decodes: group.iter().any(|class| class.slots > 0),
                    kernels: layout.kernels().to_vec(),
                    draft_width,
                })
            })?;

        let mut family = CheckedGraphFamilyResources::new();
        let mut kernels = std::collections::HashSet::with_capacity(64);
        let mut widths: std::collections::BTreeMap<
            u8,
            (bool, crate::programs::graph::sizing::DraftWidthSizingCensus),
        > = std::collections::BTreeMap::new();
        for out in group_outputs {
            family.include(out.storage, out.constants);
            family.include_graph(out.storage.recorded, out.decodes);
            if out.plan_count > 0 {
                family.include_plan(out.topology_heap)?;
            }
            for _ in 0..out.plan_count {
                family.include_plan(out.plan_heap)?;
            }
            kernels.extend(out.kernels);
            if let Some((decode_block, width)) = out.draft_width {
                let replace = widths
                    .get(&width.proposals)
                    .is_none_or(|(existing_decode, _)| decode_block && !*existing_decode);
                if replace {
                    widths.insert(width.proposals, (decode_block, width));
                }
            }
        }

        let census = crate::programs::graph::sizing::DraftFamilySizingCensus {
            widths: widths.into_values().map(|(_, width)| width).collect(),
        };
        let mut resources = family.finish()?;
        include_conditioning_scratch(&mut resources, split, numbers.hidden.fixed(), classes)?;
        Ok((resources, kernels, census))
    }
}

/// The family's storage and each class's layout. Every class field but
/// Fixed device conditioning scratch `[rows, hidden]` for CUDA proposing
/// flights so `DraftConditioning::Features` binds a single invariant
/// allocation instead of rotating Target's `GraphOutputTensor` slots.
fn conditioning_scratch_spec(
    backend: BackendName,
    activation: Element,
    hidden: u64,
    classes: &[DraftGraphClass],
) -> Option<(Element, u64, u64)> {
    if backend != BackendName::Cuda {
        return None;
    }
    let rows = classes
        .iter()
        .filter(|class| class.device && class.slots > 0)
        .map(|class| class.entry_rows)
        .max()?;
    (rows > 0 && hidden > 0).then_some((activation, rows, hidden))
}

fn conditioning_scratch_bytes(spec: Option<(Element, u64, u64)>) -> Result<u64, String> {
    let Some((element, rows, hidden)) = spec else {
        return Ok(0);
    };
    element
        .canonical_byte_len(&[rows, hidden])
        .map_err(|error| format!("draft conditioning scratch charge: {error}"))
}

fn include_conditioning_scratch(
    resources: &mut CheckedGraphResources,
    split: &DraftSplit<'_>,
    hidden: u64,
    classes: &[DraftGraphClass],
) -> Result<(), GraphError> {
    let scratch_bytes = conditioning_scratch_bytes(conditioning_scratch_spec(
        split.model.topology.backend,
        split.model.topology.activation,
        hidden,
        classes,
    ))?;
    if scratch_bytes > 0 {
        resources.binding_constant_allocations.push(scratch_bytes);
        resources.binding_constant_bytes = resources
            .binding_constant_bytes
            .checked_add(scratch_bytes)
            .ok_or("draft binding constant charge overflows")?;
    }
    Ok(())
}

/// `entry_rows` and `slots` fixes a graph's topology ([`ClassTopology`]), as do
/// the attention forms (`RowForm`) of its injection and block passes. Each
/// topology group is certified directly over all of its concrete classes.
fn certify_draft_family<L: Certified>(
    split: &DraftSplit<'_>,
    classes: &[DraftGraphClass],
) -> Result<(CheckedGraphResources, BTreeMap<DraftGraphClass, L>), GraphError> {
    let groups = partition_draft_groups(split, classes)?;
    let numbers = split.numbers();
    let mut family = CheckedGraphFamilyResources::new();
    let mut layouts = BTreeMap::new();
    for (topology, group) in groups {
        let (layout, constants) = certify_draft_group::<L>(split, &numbers, topology, &group)?;
        let decodes = group.iter().any(|class| class.slots > 0);
        family.include(layout.storage_bytes(), constants);
        family.include_graph(layout.storage_bytes().recorded, decodes);
        if !group.is_empty() {
            family.include_plan(layout.topology_heap())?;
        }
        for class in group {
            family.include_plan(layout.plan_heap())?;
            layouts.insert(class, layout.clone());
        }
    }
    let mut resources = family.finish()?;
    include_conditioning_scratch(&mut resources, split, numbers.hidden.fixed(), classes)?;
    Ok((resources, layouts))
}

/// The draft family over `classes` as `L` certifies it
/// ([`certify_draft_family`]): the load's layouts, or assessment's outlines.
#[cfg(test)]
pub(crate) fn certified_draft_family<L: Certified>(
    backend: BackendName,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry<'_>,
    classes: &[DraftGraphClass],
) -> Result<(CheckedGraphResources, BTreeMap<DraftGraphClass, L>), GraphError> {
    certify_draft_family(&DraftSplit::of(backend, load, plan, geometry)?, classes)
}

/// Every class's exact graph seals into the layout it is certified into, at
/// that layout's storage, and holds no nonempty constant the family does
/// not charge.
#[cfg(test)]
pub(crate) fn verify_draft_family_certificates(
    backend: BackendName,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry<'_>,
    classes: &[DraftGraphClass],
) -> Result<(), GraphError> {
    let split = DraftSplit::of(backend, load, plan, geometry)?;
    let (resources, layouts) = certify_draft_family::<NativeGraphLayout>(&split, classes)?;
    let entries = &split.model.topology.entries;
    let numbers = split.numbers();
    let mut exact = CheckedGraphFamilyResources::new();
    for &class in classes {
        let parts = split.build(NativeGraphMetadata::new(backend), entries.entries()?, &numbers, class)?;
        let charged = parts
            .plan
            .seal_with_layout(&layouts[&class])
            .map_err(|error| GraphError::from(error).context(format!("draft class {class:?}")))?;
        if !charged.within(layouts[&class].storage_bytes()) {
            return Err(format!("draft class {class:?} charged outside its certified layout").into());
        }
        exact.include(seismic::NativeGraphStorageBytes::default(), parts.constants);
    }
    let mut exact = exact.finish()?;
    include_conditioning_scratch(&mut exact, &split, numbers.hidden.fixed(), classes)?;
    if exact.binding_constant_bytes != resources.binding_constant_bytes {
        return Err(format!(
            "the draft family charges {} constant bytes, its classes hold {}",
            resources.binding_constant_bytes, exact.binding_constant_bytes
        )
        .into());
    }
    Ok(())
}

impl DraftSplit<'_> {
    /// The model's numbers at its own values, which every class a load
    /// builds reads ([`Self::build`]).
    fn numbers(&self) -> DraftModelNumbers<Dim> {
        let facts = self.facts.values().iter().copied().map(Dim::from).collect::<Vec<_>>();
        Facts::new(&facts, self.facts.reals()).dims(self.model.numbers.clone())
    }

    /// Class `class`'s graph at the model's own `numbers` ([`Self::numbers`])
    /// and the class's, as a load builds it: every number a constant, every
    /// table the model's own bytes.
    fn build<'a, G: GraphDraft + 'a>(
        &self,
        graph: G,
        entries: DraftGraphEntries<'a, G>,
        numbers: &DraftModelNumbers<Dim>,
        class: DraftGraphClass,
    ) -> Result<DraftGraphParts<G>, GraphError> {
        let (topology, passes) = self.split_class(class)?;
        let class = DraftClass {
            topology,
            entry_rows: Dim::from(class.entry_rows),
            slots: class.slots,
            passes: passes.map(|pass| AttentionPass {
                topology: constant_reals(pass.topology).tables(Table::from),
                numbers: constant(pass.numbers),
            }),
        };
        let dims = self.facts.values().iter().copied().map(Dim::from).collect::<Vec<_>>();
        draft_graph(graph, entries, &self.model.topology, (numbers, &class), &Facts::new(&dims, self.facts.reals()))
    }
}

/// One layer's per-run ports in one pass: its attention controls and its
/// history planes, in plane-descriptor order.
struct LayerPorts {
    controls: AttentionControlPorts,
    planes: Vec<NativePort>,
}

struct BlockPorts {
    /// `[slots · block, 2]` (token, status) rows.
    tokens: NativePort,
    /// The block row of each projected row: each proposal's, step-major, or
    /// (a corrector's) every mask row, slot-major.
    head_rows: NativePort,
    layers: Vec<LayerPorts>,
    method: MethodPorts,
    /// Weights whose rows are vocabulary entries of the readout (the target's
    /// projection, DSpark's Markov projection), bound to their leading
    /// `readout_vocabulary` rows.
    leading: Vec<(WeightRole, NativePort)>,
    readout_vocabulary: Dim,
}

/// A head projection's ports over its leading `vocabulary` rows, kept as
/// `leading` ports, and its scale registered as the weight part it binds
/// (`readout::StoredHead::ports`).
struct VocabularyPrefix<'p> {
    planned: &'p GraphWeights,
    vocabulary: &'p Dim,
    leading: &'p mut Vec<(WeightRole, NativePort)>,
    weights: &'p mut Vec<(WeightPort, NativePort)>,
    constants: &'p mut Vec<GraphConstant>,
}

impl<G: GraphDraft> readout::ProjectionBinding<G> for VocabularyPrefix<'_> {
    fn weight(&mut self, graph: &mut G, role: WeightRole) -> Result<NativePort, GraphError> {
        let plan = self.planned.weight(role)?;
        let mut shape = plan.shape;
        shape[0] = self.vocabulary.clone();
        let port = graph.port(plan.resident, &shape)?;
        self.leading.push((role, port.clone()));
        Ok(port)
    }

    fn scale(&mut self, graph: &mut G, role: WeightRole) -> Result<(NativePort, Dim), GraphError> {
        weight_scale_port(graph, self.planned, role, self.weights, self.constants)
    }
}

/// A port over the leading `rows` rows of `role`'s planned weight, whose
/// rows are `width` wide.
fn leading_port<G: GraphDraft>(
    graph: &mut G,
    planned: &GraphWeights,
    role: WeightRole,
    rows: &Dim,
    width: &Dim,
    leading: &mut Vec<(WeightRole, NativePort)>,
) -> Result<WorkflowTensor, GraphError> {
    let port = graph.port(planned.weight(role)?.resident, &[rows, width])?;
    let tensor = port.tensor().clone();
    leading.push((role, port));
    Ok(tensor)
}

/// Where a draft graph's `[entry rows, hidden]` conditioning comes from.
#[derive(Clone)]
enum DraftConditioning {
    /// F32 rows the host writes.
    Rows(NativePort),
    /// A bound target feature output (activation rows), widened in the
    /// graph.
    Features(NativePort),
}

struct DraftGraphParts<P> {
    plan: P,
    conditioning: DraftConditioning,
    /// Per draft layer, its injection pass; `None` for a windowed layer an
    /// injection-only class without windowed layers skips.
    injection: Vec<Option<LayerPorts>>,
    block: Option<BlockPorts>,
    constants: Vec<GraphConstant>,
    weights: Vec<(WeightPort, NativePort)>,
    banks: Vec<(BankPort, NativePort)>,
    parks: Vec<(GraphTimeline, NativeTimelinePort<seismic::timeline::Parks>)>,
    step_inputs: Option<StepInputs>,
    /// Selections `[proposals · slots, 2]` when drafting; otherwise the
    /// last injection's rows, exported so the graph has a result.
    output: WorkflowTensor,
}

fn draft_sublayer(block: usize, sublayer: u32) -> Result<WeightScope, String> {
    Ok(WeightScope::DraftSublayer(SublayerIndex {
        block: u32::try_from(block).map_err(|_| "draft block index exceeds u32")?,
        sublayer,
    }))
}

/// The graph of draft class `draft_class` of the draft `model` at its
/// `numbers`, the model's scalars read as arguments from `reals`: its only
/// inputs beside its entries, so a recording ([`record_draft_graph`]) and a
/// load ([`DraftSplit::build`]) build the same graph. Each pass's attention
/// topology comes resolved: its tables a recording's facts or a load's
/// bytes.
fn draft_graph<'a, G: GraphDraft + 'a>(
    mut graph: G,
    entries: DraftGraphEntries<'a, G>,
    model: &DraftModelTopology,
    (numbers, draft_class): (&DraftModelNumbers<Dim>, &DraftClass<Dim, AttentionTopology>),
    reals: &Facts<'_>,
) -> Result<DraftGraphParts<G>, GraphError> {
    let class = draft_class.topology;
    let passes = &draft_class.passes;
    let planned = &numbers.weights;
    let layer_count = model.feed_forward.len();
    if [entries.layers.len(), passes.len(), numbers.feed_forward.len()]
        .iter()
        .any(|&count| count != layer_count)
    {
        return Err("draft entries disagree with the draft's layers".into());
    }
    let mut weights = Vec::new();
    let mut constants = Vec::new();
    let fusion_norm = weight(&mut graph, planned, WeightScope::Draft, WeightKind::DraftFusionNorm, &mut weights)?;
    // Each layer's attention weights for injection, whose input norm is the
    // fusion norm; the block pass reads the same weights with the layer's
    // own input norm.
    let mut layer_weights = Vec::with_capacity(layer_count);
    for index in 0..layer_count {
        // An injection-only class skips the layers it does not inject.
        let planned_layer = match passes.injection(index) {
                Some(pass) => {
                    let aw = AttentionWeights::planned(
                        &mut graph,
                        planned,
                        draft_sublayer(index, 0)?,
                        (&pass.topology, &pass.numbers),
                        (
                            InputForm::SINGLE,
                            class.block_form.is_some(),
                            !pass.topology.inject_only
                                && entries.layers[index].injection.fuses_indexer_query(),
                        ),
                        Some(&fusion_norm),
                        (&mut weights, &mut constants),
                    )?;
                    Some(aw)
                }
                None => None,
        };
        layer_weights.push(planned_layer);
    }
    let (conditioning, conditioning_rows) =
        draft_conditioning(&mut graph, &entries, model.activation, (numbers, draft_class), &layer_weights)?;
    let (injection, injected) = inject(
        &mut graph,
        &entries.layers,
        passes,
        &layer_weights,
        &conditioning_rows,
        &mut constants,
    )?;
    let ClassPasses::Drafting(drafting) = passes else {
        graph.export(&injected)?;
        return Ok(DraftGraphParts {
            plan: graph,
            conditioning,
            injection,
            block: None,
            constants,
            weights,
            banks: Vec::new(),
            parks: Vec::new(),
            step_inputs: None,
            output: injected,
        });
    };
    let mut banks = Vec::new();
    let mut parks = Vec::new();
    let mut step_inputs = None;
    let pass = BlockPass::of(&entries, (model, numbers), draft_class, reals, (&fusion_norm, &conditioning_rows))?;
    let (block, output) = pass.build(
        &mut graph,
        &layer_weights,
        &injection,
        drafting,
        &mut weights,
        &mut constants,
        &mut banks,
        &mut parks,
        &mut step_inputs,
    )?;
    Ok(DraftGraphParts {
        plan: graph,
        conditioning,
        injection,
        block: Some(block),
        constants,
        weights,
        banks,
        parks,
        step_inputs,
        output,
    })
}

/// Where a class's injection reads its `[entry rows, hidden]` conditioning:
/// rows the host writes (an input of the first injection's projection;
/// every layer's projection reads the same rows), or, of a
/// device-conditioned class, its bound target features widened in the
/// graph. Returns them and the rows the injection reads.
fn draft_conditioning<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: &DraftGraphEntries<'a, G>,
    activation: Element,
    (numbers, draft_class): (&DraftModelNumbers<Dim>, &DraftClass<Dim, AttentionTopology>),
    layer_weights: &[Option<AttentionWeights>],
) -> Result<(DraftConditioning, WorkflowTensor), GraphError> {
    let (first, first_weights) = layer_weights
        .iter()
        .enumerate()
        .find_map(|(index, layer)| layer.as_ref().map(|layer| (index, layer)))
        .ok_or("a draft has no injected layers")?;
    let first_pass = draft_class.passes.injection(first).expect("an injected layer has its injection");
    let (entry_rows, hidden) = (&draft_class.entry_rows, &numbers.hidden);
    if draft_class.topology.device {
        let features = graph.port(activation, &[entry_rows, hidden])?;
        let widened = graph
            .enqueue(
                entries.widen,
                &[("M", entry_rows), ("D", hidden)],
                widen_rows::WorkflowArgs { rows: features.tensor().into() },
            )?
            .value;
        return Ok((DraftConditioning::Features(features), widened));
    }
    let injection_rht = entries.layers[first]
        .injection
        .rht
        .map_or(0u64, |r| r.fused_in);
    let rows = graph.input_for(
        G::first(entries.layers[first].injection.project),
        "hidden",
        &[
            first_pass
                .numbers
                .widths
                .key_value_dimensions(&first_pass.topology.form, first_pass.numbers.rows.clone())
                .as_slice(),
            first_weights.project_dimensions(true).as_slice(),
            &[
                ("IQ", Dim::from(0)),
                ("IK", Dim::from(0)),
                ("IQB", Dim::from(0)),
                ("IKB", Dim::from(0)),
                ("RHT", Dim::from(injection_rht)),
            ],
            &InputForm::SINGLE.dimensions(first_pass.numbers.widths.hidden.clone()),
        ]
        .concat(),
    )?;
    let tensor = rows.tensor().clone();
    Ok((DraftConditioning::Rows(rows), tensor))
}

/// The injection: each entry row appends its context K/V at its
/// destination in every layer the class injects (`layer_weights`'), from
/// the `conditioning` rows. Returns each layer's ports, none of a skipped
/// one, and the last injection's rows.
fn inject<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    layers: &[DraftLayerEntries<'a, G>],
    passes: &ClassPasses<AttentionPass<Dim, AttentionTopology>>,
    layer_weights: &[Option<AttentionWeights>],
    conditioning: &WorkflowTensor,
    constants: &mut Vec<GraphConstant>,
) -> Result<(Vec<Option<LayerPorts>>, WorkflowTensor), GraphError> {
    let mut injection = Vec::with_capacity(layers.len());
    let mut injected = None;
    for (index, (layer_weight, layer)) in layer_weights.iter().zip(layers).enumerate() {
        let (Some(weights_of), Some(pass)) = (layer_weight, passes.injection(index)) else {
            injection.push(None);
            continue;
        };
        let (mixed, state, controls) = attention_graph::attention(
            graph,
            layer.injection,
            &pass.topology,
            &pass.numbers,
            weights_of,
            constants,
            SublayerInput::single(conditioning),
            conditioning,
            &Join::single(None),
            None,
        )?;
        injection.push(Some(LayerPorts { controls, planes: state.planes }));
        injected = Some(mixed);
    }
    Ok((injection, injected.ok_or("a draft has no layers")?))
}

/// The draft method's numbers paired with its graph entries, validated once
/// when constructing [`BlockPass`].
enum BlockMethod<'r, 'a, G: GraphDraft + 'a> {
    DFlash,
    DSpark {
        rank: &'r Dim,
        entries: &'r MarkovEntries<'a, G>,
    },
    DFlash2 {
        top_k: &'r Dim,
        rank: &'r Dim,
        entries: &'r SelectorEntries<'a, G>,
    },
    LiLiCorr {
        topology: &'r CorrectorTopology<RealIndex>,
        widths: &'r CorrectorNumbers<Dim>,
        entries: &'r CorrectorEntries<'a, G>,
    },
}

/// A drafting class's block pass: what each of its phases reads beside the
/// graph, its weights and its constants. Its rows, proposals and selections
/// are counts of the class and the draft's block (its topology's), its
/// widths the model's. Its unscaled weights bind the graph's absent operand
/// (`GraphConstant::absent`).
struct BlockPass<'r, 'a, G: GraphDraft + 'a> {
    entries: &'r DraftGraphEntries<'a, G>,
    model: &'r DraftModelTopology,
    numbers: &'r DraftModelNumbers<Dim>,
    method: BlockMethod<'r, 'a, G>,
    reals: &'r Facts<'r>,
    class: ClassTopology,
    slots: u64,
    epsilon: Argument<f32>,
    embedding_scale: Argument<f32>,
    entry_norm_epsilon: Argument<f32>,
    softcap: Argument<f32>,
    /// The injection's entry rows, its fusion norm and its F32
    /// conditioning rows, which a corrector reads again.
    entry_rows: &'r Dim,
    fusion_norm: &'r WorkflowTensor,
    conditioning: &'r WorkflowTensor,
    /// The block rows: each slot's block.
    rows: u64,
    /// The selections, step-major.
    selected: u64,
    /// The projected rows: a corrector's every mask row of every slot
    /// (slot-major), the rest each proposing row.
    outputs: u64,
}

/// Readout logits as either full `[outputs, V]` or compact `[outputs, S]`
/// shortlist scores + canonical token IDs (bypassing `[outputs, V]` scatter
/// when unshaped `DFlash` selects directly via `select_compact_rows`).
enum ReadoutLogits {
    Full(WorkflowTensor),
    Compact {
        scores: WorkflowTensor,
        token_rows: WorkflowTensor,
    },
}

impl ReadoutLogits {
    fn full(&self) -> &WorkflowTensor {
        match self {
            Self::Full(logits) => logits,
            Self::Compact { .. } => panic!("full logits requested for compact shortlist readout"),
        }
    }

    fn full_mut(&mut self) -> &mut WorkflowTensor {
        match self {
            Self::Full(logits) => logits,
            Self::Compact { .. } => panic!("full logits requested for compact shortlist readout"),
        }
    }
}

/// A drafting class's readout: its block's last residual, output-normed and
/// projected to logits over the readout vocabulary, and where its
/// selections are written.
struct BlockReadout {
    residual: WorkflowTensor,
    output_norm: WorkflowTensor,
    /// Pre-computed output-normed features `[outputs, hidden]` when the readout
    /// already materialized them (shortlist or external-RHT paths), reused by
    /// `DFlash2` / `LiLiCorr` to avoid a duplicate `readout_features_rows` pass.
    features: Option<WorkflowTensor>,
    /// The block row of each projected row.
    head_rows: NativePort,
    /// The projected rows' logits (full `[outputs, V]` or compact shortlist).
    logits: ReadoutLogits,
    /// The selections `[proposals · slots, 2]`, step-major.
    result: NativePort,
    /// Weights whose rows are vocabulary entries of the readout, bound to
    /// their leading readout vocabulary rows.
    leading: Vec<(WeightRole, NativePort)>,
}

/// What a drafting class's method selects with: its selections, path inputs,
/// and proposal confidences, by draft method.
enum MethodPorts {
    DFlash {
        /// One selection for every proposal, step-major.
        selection: SelectionPorts,
        /// `[proposals · slots]`, step-major: each proposal's probability under
        /// the logits it was sampled from.
        confidence: WorkflowTensor,
    },
    DSpark {
        /// One selection per step.
        selections: Vec<SelectionPorts>,
        /// Each slot's anchor, the token its first step conditions on.
        anchors: NativePort,
        /// `[proposals · slots]`, step-major: each proposal's probability under
        /// the Markov-biased logits it was sampled from.
        confidence: WorkflowTensor,
    },
    DFlash2 {
        /// Each slot's anchor, the token its first step conditions on.
        anchors: NativePort,
    },
    LiLiCorr {
        /// Each slot's last entry row, whose conditioning row is the fused
        /// feature that selected its anchor.
        anchor_rows: NativePort,
        /// Landed read of candidates' token-table rows, of a table with
        /// landing slots.
        landed: Option<LandedReadPorts>,
    },
}

impl MethodPorts {
    /// Each proposal's probability under the logits it was sampled from;
    /// absent for a method choosing by path scores.
    fn confidence(&self) -> Option<&WorkflowTensor> {
        match self {
            Self::DFlash { confidence, .. } | Self::DSpark { confidence, .. } => Some(confidence),
            Self::DFlash2 { .. } | Self::LiLiCorr { .. } => None,
        }
    }

    /// The landed read ports, when the method reads device-selected rows of a
    /// table with landing slots.
    fn landed(&self) -> Option<&LandedReadPorts> {
        match self {
            Self::LiLiCorr { landed, .. } => landed.as_ref(),
            Self::DFlash { .. } | Self::DSpark { .. } | Self::DFlash2 { .. } => None,
        }
    }
}

impl<'r, 'a, G: GraphDraft + 'a> BlockPass<'r, 'a, G> {
    /// The block pass of `draft_class` of the draft `model` at its
    /// `numbers`, the model's scalars read from `reals`, after an injection
    /// through `fusion_norm` of the `conditioning` rows.
    fn of(
        entries: &'r DraftGraphEntries<'a, G>,
        (model, numbers): (&'r DraftModelTopology, &'r DraftModelNumbers<Dim>),
        draft_class: &'r DraftClass<Dim, AttentionTopology>,
        reals: &'r Facts<'r>,
        (fusion_norm, conditioning): (&'r WorkflowTensor, &'r WorkflowTensor),
    ) -> Result<Self, GraphError> {
        let class = draft_class.topology;
        let method = match (&numbers.method, &entries.method) {
            (MethodNumbers::DFlash, MethodEntries::DFlash) => BlockMethod::DFlash,
            (MethodNumbers::DSpark { rank }, MethodEntries::DSpark(entries)) => {
                BlockMethod::DSpark { rank, entries }
            }
            (MethodNumbers::DFlash2 { top_k, rank }, MethodEntries::DFlash2(entries)) => {
                BlockMethod::DFlash2 { top_k, rank, entries }
            }
            (MethodNumbers::LiLiCorr { topology, widths }, MethodEntries::LiLiCorr(entries)) => {
                BlockMethod::LiLiCorr { topology, widths, entries }
            }
            _ => return Err("draft method and entries disagree".into()),
        };
        // The selections, step-major; a corrector projects every mask row of
        // every slot (slot-major), the rest each proposing row.
        let slots = draft_class.slots;
        let selected = class.proposals * slots;
        let outputs = match method {
            BlockMethod::LiLiCorr { .. } => slots * model.mask_rows,
            BlockMethod::DFlash | BlockMethod::DSpark { .. } | BlockMethod::DFlash2 { .. } => selected,
        };
        let scalars = reals.arguments(model.scalars);
        Ok(Self {
            entries,
            model,
            numbers,
            method,
            reals,
            class,
            slots,
            epsilon: scalars.epsilon.f32(),
            embedding_scale: scalars.embedding_scale.f32(),
            entry_norm_epsilon: scalars.entry_norm_epsilon.f32(),
            softcap: scalars.softcap.f32(),
            entry_rows: &draft_class.entry_rows,
            fusion_norm,
            conditioning,
            rows: slots * class.block_rows,
            selected,
            outputs,
        })
    }

    /// The block pass over the `drafting` layers, whose attention weights
    /// are their injections' (`layer_weights`): its ports, its result
    /// (the selections), and the count of constants through its backbone.
    #[allow(clippy::too_many_arguments)]
    fn build(
        &self,
        graph: &mut G,
        layer_weights: &[Option<AttentionWeights>],
        injection: &[Option<LayerPorts>],
        drafting: &[DraftingLayer<AttentionPass<Dim, AttentionTopology>>],
        weights: &mut Vec<(WeightPort, NativePort)>,
        constants: &mut Vec<GraphConstant>,
        banks: &mut Vec<(BankPort, NativePort)>,
        parks: &mut Vec<(GraphTimeline, NativeTimelinePort<seismic::timeline::Parks>)>,
        step_inputs: &mut Option<StepInputs>,
    ) -> Result<(BlockPorts, WorkflowTensor), GraphError> {
        // The block's tokens are the host's (`BoundDraftGraphs::embedding`).
        let mut table = GatheredTable::of(
            graph,
            &self.numbers.weights,
            self.model.token_scope,
            WeightKind::Embedding,
            weights,
        )?;
        // The empty directory: every table this graph gathers, it gathers by
        // the host's rows or the rows of a table held whole (`gathered_table`).
        let direct = table.by_rows(graph, constants)?;
        let (tokens, residual, layers) = self.backbone(
            graph,
            (&mut table, &direct),
            layer_weights,
            injection,
            drafting,
            weights,
            constants,
            banks,
            parks,
            step_inputs,
        )?;
        let mut projected = self.project(graph, residual, weights, constants)?;
        let method = self.select(graph, (&mut table, &direct), &mut projected, weights, constants)?;
        // A selector's or corrector's proposals are chosen by path scores over
        // a few candidates, which give no probability: they carry none.
        if let Some(confidence) = method.confidence() {
            graph.export(confidence)?;
        }
        let output = projected.result.tensor().clone();
        graph.export(&output)?;
        Ok((
            BlockPorts {
                tokens,
                head_rows: projected.head_rows,
                layers,
                method,
                leading: projected.leading,
                readout_vocabulary: self.numbers.vocabulary.clone(),
            },
            output,
        ))
    }

    /// The block's tokens embedded from `table` (through `direct`), then
    /// every layer: its tokens' input port, its last residual and each
    /// layer's ports.
    #[allow(clippy::too_many_arguments)]
    fn backbone(
        &self,
        graph: &mut G,
        (table, direct): (&mut GatheredTable, &RowDirectory),
        layer_weights: &[Option<AttentionWeights>],
        injection: &[Option<LayerPorts>],
        drafting: &[DraftingLayer<AttentionPass<Dim, AttentionTopology>>],
        weights: &mut Vec<(WeightPort, NativePort)>,
        constants: &mut Vec<GraphConstant>,
        banks: &mut Vec<(BankPort, NativePort)>,
        parks: &mut Vec<(GraphTimeline, NativeTimelinePort<seismic::timeline::Parks>)>,
        step_inputs: &mut Option<StepInputs>,
    ) -> Result<(NativePort, WorkflowTensor, Vec<LayerPorts>), GraphError> {
        let (entries, numbers, planned) = (self.entries, self.numbers, &self.numbers.weights);
        let (hidden, rows, block_rows, epsilon) = (&numbers.hidden, self.rows, self.class.block_rows, self.epsilon);
        let (table_scale, scale_extent) = table.scale(graph, planned, weights, constants)?;
        let rht_tag = GraphConstant::empty_of(
            graph,
            Element::i32(),
            &[0, self.model.embedding_rht_mode],
            constants,
        )?;
        let embedding_dims = [
            ("M", Dim::from(rows)),
            ("V", table.rows.clone()),
            ("D", hidden.clone()),
            ("R", direct.shape[0].clone()),
            ("F", direct.shape[1].clone()),
            ("WS", scale_extent.clone()),
            ("RHT", Dim::from(self.model.embedding_rht_mode)),
        ];
        let tokens = graph.input_for(entries.embedding, "tokens", &embedding_dims)?;
        let embedded = graph
            .enqueue(
                entries.embedding,
                &embedding_dims,
                embedding_rows::WorkflowArgs {
                    table: (&table.table).into(),
                    tokens: tokens.tensor().into(),
                    directory: (&direct.tensor).into(),
                    table_scale: (&table_scale).into(),
                    rht: (&rht_tag).into(),
                    scale: self.embedding_scale,
                    normalize: 0.into(),
                    epsilon,
                },
            )?
            .r1;
        let embedded = match entries.entry_norm {
            Some(entry_norm) => apply_entry_norm(
                graph,
                entry_norm,
                planned,
                weights,
                constants,
                &embedded,
                Dim::from(rows),
                hidden,
                self.entry_norm_epsilon,
            )?,
            None => embedded,
        };
        let streams = match (&entries.streams, &numbers.streams, self.model.streams) {
            (Some(entries), Some(geometry), Some((topology, exit))) => Some((
                entries,
                geometry.clone(),
                self.reals.arguments(topology),
                exit,
            )),
            (None, None, None) => None,
            _ => return Err("draft streams entries and topology disagree".into()),
        };
        let mut carry = match &streams {
            Some((stream_entries, geometry, _, _)) => stream_widen(
                graph,
                stream_entries.repeat,
                geometry.clone(),
                &embedded,
                Dim::from(rows),
                constants,
            )?,
            None => ResidualCarry::rows(embedded),
        };
        let mut layers = Vec::with_capacity(drafting.len());
        // A convolved backbone's unfused layers read their normed rows through
        // the identity row map of the block rows.
        let convolved = match (&numbers.convolution, &entries.convolved) {
            (Some([kernel, group]), Some(stages)) => {
                let identity = GraphConstant::row_identity(graph, rows, None)?;
                let rows_map = identity.port().tensor().clone();
                constants.push(identity);
                Some((stages, kernel, group, rows_map))
            }
            (None, None) => None,
            _ => return Err("draft convolutions and entries disagree".into()),
        };
        let mut convolved_normed: Option<WorkflowTensor> = None;
        for (index, ((layer_weight, layer), drafting)) in
            layer_weights.iter().zip(&entries.layers).zip(drafting).enumerate()
        {
            let Some(injection_weights) = layer_weight.as_ref() else {
                continue;
            };
            let shared_planes = injection
                .get(index)
                .and_then(|ports| ports.as_ref())
                .map(|ports| ports.planes.as_slice());
            let (topology, block) = (&drafting.block.topology, &drafting.block.numbers);
            if let Some((stages, kernel, group, rows_map)) = &convolved {
                let FeedForwardNumbers::Dense(dense_numbers) = &numbers.feed_forward[index] else {
                    return Err("convolved draft layers require a dense feed-forward".into());
                };
                if self.model.convolved_rht.len() != stages.layers.len() {
                    return Err("convolved draft rht metadata length mismatch".into());
                }
                let (next, next_normed, ports) = convolved_layer(
                    graph,
                    ConvolvedLayer {
                        entries: &stages.layers[index],
                        convolve_input: stages.convolve_input,
                        convolve_input_f32: stages.convolve_input_f32,
                        convolve_residual: stages.convolve_residual,
                        gated: stages.gated,
                        rht_entry: stages.rht,
                        input_basis: self.model.convolved_input_basis,
                        rht: self.model.convolved_rht[index],
                        mix: layer.attention.history,
                        topology,
                        block,
                        shared_planes,
                        epsilon,
                        index,
                        attention_weights: injection_weights,
                        rows_map,
                        block_rows,
                        kernel,
                        group,
                        hidden,
                        intermediate: &dense_numbers.features,
                    },
                    planned,
                    weights,
                    constants,
                    &carry.rows,
                    convolved_normed.take(),
                )?;
                carry = ResidualCarry::rows(next);
                convolved_normed = next_normed;
                layers.push(ports);
                continue;
            }
            let attn_scope = draft_sublayer(index, 0)?;
            let input_norm = weight(graph, planned, attn_scope, WeightKind::InputNorm, weights)?;
            let (attn_input, attn_pre, attn_join) = match &streams {
                Some((stream_entries, geometry, mixing, _)) => {
                    let site = sinkhorn_site(
                        graph,
                        stream_entries.sinkhorn.site,
                        planned,
                        attn_scope,
                        geometry.clone(),
                        *mixing,
                        &carry,
                        Dim::from(rows),
                        weights,
                        constants,
                    )?;
                    (site.input, site.pre, Join::streams(geometry, site.join, None))
                }
                None => (carry.rows.clone(), None, Join::single(None)),
            };
            let (mixed, state, controls) = attention_graph::attention(
                graph,
                layer.attention,
                topology,
                block,
                &injection_weights.for_block(input_norm),
                constants,
                SublayerInput::single(&attn_input),
                &carry.rows,
                &attn_join,
                shared_planes,
            )?;
            layers.push(LayerPorts { controls, planes: state.planes });
            carry = ResidualCarry { rows: mixed, pre: attn_pre };

            let ffn_scope = draft_sublayer(index, 1)?;
            let ffn_topology = self.reals.arguments(self.model.feed_forward[index].clone());
            let ffn_numbers = &numbers.feed_forward[index];
            match (&layer.feed_forward, ffn_topology, ffn_numbers) {
                (
                    FeedForwardEntries::Dense(dense_entries),
                    FeedForwardTopology::Dense { expansion, .. },
                    FeedForwardNumbers::Dense(dense_numbers),
                ) => match &streams {
                    Some((stream_entries, geometry, mixing, _)) => {
                        let site = sinkhorn_site(
                            graph,
                            stream_entries.sinkhorn.site,
                            planned,
                            ffn_scope,
                            geometry.clone(),
                            *mixing,
                            &carry,
                            Dim::from(rows),
                            weights,
                            constants,
                        )?;
                        let join = crate::operators::Join::streams(geometry, site.join, None);
                        let joined = dense_graph::dense(
                            graph,
                            DenseGraphEntries {
                                expand: dense_entries.expand,
                                output: dense_entries.output,
                                rht: dense_entries.rht,
                            },
                            expansion,
                            dense_numbers,
                            planned,
                            ffn_scope,
                            weights,
                            constants,
                            crate::operators::SublayerInput::single(&site.input),
                            &carry.rows,
                            &join,
                            &Dim::from(rows),
                            None,
                            epsilon,
                            None,
                        )?;
                        carry = ResidualCarry { rows: joined, pre: site.pre };
                    }
                    None => {
                        let next = dense_graph::dense(
                            graph,
                            DenseGraphEntries {
                                expand: dense_entries.expand,
                                output: dense_entries.output,
                                rht: dense_entries.rht,
                            },
                            expansion,
                            dense_numbers,
                            planned,
                            ffn_scope,
                            weights,
                            constants,
                            crate::operators::SublayerInput::single(&carry.rows),
                            &carry.rows,
                            &crate::operators::Join::single(None),
                            &Dim::from(rows),
                            None,
                            epsilon,
                            None,
                        )?;
                        carry = ResidualCarry::rows(next);
                    }
                },
                (
                    FeedForwardEntries::Routed(routed_entries),
                    FeedForwardTopology::Routed(routed_topology),
                    FeedForwardNumbers::Routed(routed_numbers),
                ) => {
                    let (ffn_input, ffn_pre, ffn_join) = match &streams {
                        Some((stream_entries, geometry, mixing, _)) => {
                            let site = sinkhorn_site(
                                graph,
                                stream_entries.sinkhorn.site,
                                planned,
                                ffn_scope,
                                geometry.clone(),
                                *mixing,
                                &carry,
                                Dim::from(rows),
                                weights,
                                constants,
                            )?;
                            (site.input, site.pre, Join::streams(geometry, site.join, None))
                        }
                        None => (carry.rows.clone(), None, Join::single(None)),
                    };
                    let layer_bank = match layer.bank {
                        Some(entries) => LayerBank::Streamed(BankGraph {
                            entries,
                            ports: banks,
                            parks,
                            unified: None,
                        }),
                        None => LayerBank::Held,
                    };
                    let (next, step) = routed_graph::routed(
                        graph,
                        *routed_entries,
                        layer_bank,
                        &routed_topology,
                        routed_numbers,
                        planned,
                        ffn_scope,
                        weights,
                        constants,
                        SublayerInput::single(&ffn_input),
                        &carry.rows,
                        &ffn_join,
                        &Dim::from(rows),
                        epsilon,
                        None,
                        None,
                    )?;
                    if let Some(inputs) = step {
                        *step_inputs = Some(inputs);
                    }
                    carry = ResidualCarry { rows: next, pre: ffn_pre };
                }
                (
                    FeedForwardEntries::GeneralRouted(routed_entries),
                    FeedForwardTopology::GeneralRouted(routed_topology),
                    FeedForwardNumbers::GeneralRouted(routed_numbers),
                ) => match &streams {
                    Some((stream_entries, geometry, mixing, _)) => {
                        let site = sinkhorn_site(
                            graph,
                            stream_entries.sinkhorn.site,
                            planned,
                            ffn_scope,
                            geometry.clone(),
                            *mixing,
                            &carry,
                            Dim::from(rows),
                            weights,
                            constants,
                        )?;
                        let layer_bank = match layer.bank {
                            Some(entries) => LayerBank::Streamed(BankGraph {
                                entries,
                                ports: banks,
                                parks,
                                unified: None,
                            }),
                            None => LayerBank::Held,
                        };
                        let (branch, step) = general_routed(
                            graph,
                            *routed_entries,
                            layer_bank,
                            &routed_topology,
                            routed_numbers,
                            planned,
                            ffn_scope,
                            weights,
                            constants,
                            Some(&site.input),
                            RoutedTarget::Full(RoutedSum::Branch),
                            &Dim::from(rows),
                            epsilon,
                            GeneralRoutedOptions::default(),
                        )?;
                        if let Some(inputs) = step {
                            *step_inputs = Some(inputs);
                        }
                        let joined = stream_join_op(
                            graph,
                            stream_entries.sinkhorn.join,
                            geometry.clone(),
                            &carry.rows,
                            &branch,
                            &site.join,
                            Dim::from(rows),
                        )?;
                        carry = ResidualCarry { rows: joined, pre: site.pre };
                    }
                    None => {
                        let layer_bank = match layer.bank {
                            Some(entries) => LayerBank::Streamed(BankGraph {
                                entries,
                                ports: banks,
                                parks,
                                unified: None,
                            }),
                            None => LayerBank::Held,
                        };
                        let (next, step) = general_routed(
                            graph,
                            *routed_entries,
                            layer_bank,
                            &routed_topology,
                            routed_numbers,
                            planned,
                            ffn_scope,
                            weights,
                            constants,
                            Some(&carry.rows),
                            RoutedTarget::Full(RoutedSum::Residual),
                            &Dim::from(rows),
                            epsilon,
                            GeneralRoutedOptions::default(),
                        )?;
                        if let Some(inputs) = step {
                            *step_inputs = Some(inputs);
                        }
                        carry = ResidualCarry::rows(next);
                    }
                },
                _ => return Err("draft feed-forward topology and kernel entries disagree".into()),
            }
        }
        let residual = match &streams {
            Some((stream_entries, geometry, _, exit)) => stream_collapse_op(
                graph,
                stream_entries.sinkhorn.collapse,
                geometry.clone(),
                &carry,
                *exit,
                Dim::from(rows),
                constants,
            )?,
            None => carry.rows,
        };
        Ok((tokens, residual, layers))
    }

    /// The block's last `residual`, output-normed and projected over the
    /// readout vocabulary, and the ports its selections are written to.
    fn project(
        &self,
        graph: &mut G,
        residual: WorkflowTensor,
        weights: &mut Vec<(WeightPort, NativePort)>,
        constants: &mut Vec<GraphConstant>,
    ) -> Result<BlockReadout, GraphError> {
        let (entries, planned) = (self.entries, &self.numbers.weights);
        let (hidden, vocabulary) = (&self.numbers.hidden, &self.numbers.vocabulary);
        let (rows, outputs, selected) = (self.rows, self.outputs, self.selected);
        let output_norm = weight(graph, planned, WeightScope::Draft, WeightKind::OutputNorm, weights)?;
        let mut leading = Vec::new();
        // Full draft logits read the projection's vocabulary prefix as it is
        // stored: the packed projection, or the planes of a scope another reader
        // selected a class of (`ModelLoadPlan::finalize_readout`), through their
        // full pass.
        let projection = self.model.projection.ports(
            graph,
            false,
            &mut VocabularyPrefix {
                planned,
                vocabulary,
                leading: &mut leading,
                weights: &mut *weights,
                constants: &mut *constants,
            },
        )?;
        let (head_rows, features, logits) = if let Some(shortlist) = &entries.shortlist {
            let features_entry = entries
                .projection_features
                .ok_or("draft shortlist readout missing readout_features_rows entry")?;
            let feature_dims = [
                ("M", Dim::from(rows)),
                ("O", Dim::from(outputs)),
                ("D", hidden.clone()),
                ("PT", Dim::from(1)),
                ("NM", hidden.clone()),
            ];
            let head_rows = graph.input_for(features_entry, "out_rows", &feature_dims)?;
            let features = graph
                .enqueue(
                    features_entry,
                    &feature_dims,
                    readout_features_rows::WorkflowArgs {
                        hidden: (&residual.reshape(&[&Dim::from(rows), &Dim::from(1), hidden])).into(),
                        norm: (&output_norm).into(),
                        out_rows: head_rows.tensor().into(),
                        epsilon: self.epsilon,
                    },
                )?
                .value;
            let fused_projection_rht = self
                .model
                .projection_input_basis
                .and_then(|b| b.static_rht_mode())
                .unwrap_or(0);
            let rotated_features = match (
                self.model
                    .projection_input_basis
                    .filter(|_| fused_projection_rht == 0),
                entries.projection_rht,
            ) {
                (Some(basis), Some(rht_entry)) => {
                    let (seed, layer, role) = basis.dense_fwht_args();
                    Some(crate::operators::routed::graph::apply_rht_2d(
                        graph,
                        rht_entry,
                        &features,
                        &Dim::from(outputs),
                        hidden,
                        seed.into(),
                        layer.into(),
                        role,
                    )?)
                }
                (None, None) => None,
                _ => {
                    return Err(
                        "draft projection rht entries disagree with projection input basis".into(),
                    );
                }
            };
            let projection_features = rotated_features.as_ref().unwrap_or(&features);
            let shortlist_plan = self
                .model
                .shortlist
                .ok_or("draft shortlist entries present without shortlist plan")?;
            let (coarse_ports_owned, coarse_mode) = match shortlist_plan {
                crate::DraftShortlist::Separate(_) => {
                    let shortlist_role = WeightRole {
                        scope: WeightScope::Draft,
                        kind: WeightKind::DraftOutput,
                    };
                    let shortlist_weight = {
                        use readout::ProjectionBinding;
                        let mut prefix = VocabularyPrefix {
                            planned,
                            vocabulary,
                            leading: &mut leading,
                            weights: &mut *weights,
                            constants: &mut *constants,
                        };
                        prefix.weight(graph, shortlist_role)?
                    };
                    let empty_scale = GraphConstant::f32(graph, &[])?;
                    let ports = readout::ProjectionPorts::Packed {
                        weight: shortlist_weight,
                        scale: empty_scale.port().clone(),
                        scale_extent: Dim::from(0),
                    };
                    constants.push(empty_scale);
                    (Some(ports), 0u64)
                }
                crate::DraftShortlist::InPlaceElastic(_) => (None, 1u64),
            };
            let shortlist_ports = coarse_ports_owned.as_ref().unwrap_or(&projection);
            let coarse_logits = readout::project_readout(
                graph,
                readout::ProjectionEntries::PreparedPacked(shortlist.coarse),
                shortlist_ports,
                readout::ReadoutInput::PreparedFeatures {
                    features: projection_features,
                    canonical_rows: None,
                    rht_mode: fused_projection_rht,
                    coarse_mode,
                },
                readout::ProjectionGeometry {
                    rows: Dim::from(outputs),
                    projected: Dim::from(outputs),
                    selected: Dim::from(0),
                    vocabulary: vocabulary.clone(),
                    hidden: hidden.clone(),
                    columns: vocabulary.clone(),
                },
                Argument::from(0.0),
                None,
                constants,
            )?
            .logits;
            let k = Dim::from(crate::shortlist::SHORTLIST_K);
            let top_dims = [
                ("M", Dim::from(outputs)),
                ("V", vocabulary.clone()),
                ("K", k.clone()),
            ];
            let mut candidates = graph.local_for(shortlist.selection, "candidates", &top_dims)?;
            let mut unary = graph.local_for(shortlist.selection, "unary", &top_dims)?;
            graph.enqueue(
                shortlist.selection,
                &top_dims,
                draft_top_k::WorkflowArgs {
                    logits: (&coarse_logits).into(),
                    candidates: candidates.tensor_mut().into(),
                    unary: unary.tensor_mut().into(),
                },
            )?;
            let token_rows = graph
                .enqueue(
                    shortlist.rows,
                    &[("M", Dim::from(outputs)), ("K", k.clone())],
                    shortlist_token_rows::WorkflowArgs {
                        selected: (&candidates
                            .tensor()
                            .reshape(&[Dim::from(outputs), k.clone(), Dim::from(2)]))
                            .into(),
                    },
                )?
                .value;
            let compact = readout::project_readout(
                graph,
                entries.head.borrowed(),
                &projection,
                readout::ReadoutInput::PreparedFeatures {
                    features: projection_features,
                    canonical_rows: Some(&token_rows),
                    rht_mode: fused_projection_rht,
                    coarse_mode: 0,
                },
                readout::ProjectionGeometry {
                    rows: Dim::from(outputs),
                    projected: Dim::from(outputs),
                    selected: Dim::from(0),
                    vocabulary: vocabulary.clone(),
                    hidden: hidden.clone(),
                    columns: k.clone(),
                },
                self.softcap,
                None,
                constants,
            )?
            .logits;
            let logits = if matches!(self.method, BlockMethod::DFlash) && !self.class.shaped {
                ReadoutLogits::Compact {
                    scores: compact,
                    token_rows,
                }
            } else {
                let placement_dims = [
                    ("M", Dim::from(outputs)),
                    ("V", vocabulary.clone()),
                    ("S", k),
                ];
                let mut placed = graph.local_for(shortlist.placement, "logits", &placement_dims)?;
                graph.enqueue(
                    shortlist.placement,
                    &placement_dims,
                    place_logits_rows::WorkflowArgs {
                        scores: (&compact).into(),
                        token_rows: (&token_rows).into(),
                        logits: placed.tensor_mut().into(),
                    },
                )?;
                ReadoutLogits::Full(placed.tensor().clone())
            };
            (head_rows, Some(features), logits)
        } else if let Some(basis) = self
            .model
            .projection_input_basis
            .filter(|b| b.static_rht_mode().is_none())
        {
            let features_entry = entries
                .projection_features
                .ok_or("draft rht readout missing readout_features_rows entry")?;
            let rht_entry = entries
                .projection_rht
                .ok_or("draft rht readout missing block_fwht_256 entry")?;
            let feature_dims = [
                ("M", Dim::from(rows)),
                ("O", Dim::from(outputs)),
                ("D", hidden.clone()),
                ("PT", Dim::from(1)),
                ("NM", hidden.clone()),
            ];
            let head_rows = graph.input_for(features_entry, "out_rows", &feature_dims)?;
            let features = graph
                .enqueue(
                    features_entry,
                    &feature_dims,
                    readout_features_rows::WorkflowArgs {
                        hidden: (&residual.reshape(&[&Dim::from(rows), &Dim::from(1), hidden])).into(),
                        norm: (&output_norm).into(),
                        out_rows: head_rows.tensor().into(),
                        epsilon: self.epsilon,
                    },
                )?
                .value;
            let (seed, layer, role) = basis.dense_fwht_args();
            let feat_rot = crate::operators::routed::graph::apply_rht_2d(
                graph,
                rht_entry,
                &features,
                &Dim::from(outputs),
                hidden,
                seed.into(),
                layer.into(),
                role,
            )?;
            let logits = readout::project_readout(
                graph,
                entries.head.borrowed(),
                &projection,
                readout::ReadoutInput::PreparedFeatures {
                    features: &feat_rot,
                    canonical_rows: None,
                    rht_mode: 0,
                    coarse_mode: 0,
                },
                readout::ProjectionGeometry {
                    rows: Dim::from(rows),
                    projected: Dim::from(outputs),
                    selected: Dim::from(0),
                    vocabulary: vocabulary.clone(),
                    hidden: hidden.clone(),
                    columns: vocabulary.clone(),
                },
                self.softcap,
                Some(entries.sample),
                constants,
            )?
            .logits;
            (head_rows, Some(features), ReadoutLogits::Full(logits))
        } else {
            let fused_projection_rht = self
                .model
                .projection_input_basis
                .and_then(|b| b.static_rht_mode())
                .unwrap_or(0);
            let mut dimensions = vec![
                ("M", Dim::from(rows)),
                ("O", Dim::from(outputs)),
                ("V", vocabulary.clone()),
                ("D", hidden.clone()),
                ("PT", Dim::from(1)),
                ("NM", hidden.clone()),
            ];
            match &projection {
                readout::ProjectionPorts::Packed { scale_extent, .. } => {
                    dimensions.push(("WS", scale_extent.clone()));
                    dimensions.push(("RHT", Dim::from(fused_projection_rht)));
                }
                readout::ProjectionPorts::Progressive { depth, .. } => {
                    dimensions.push(("P", Dim::from(u64::from(depth.rest_planes()))));
                }
            }
            let head_rows = entries.head.raw_out_rows(graph, &projection, &dimensions)?;
            let logits = readout::project_readout(
                graph,
                entries.head.borrowed(),
                &projection,
                readout::ReadoutInput::RawRms {
                    hidden: &residual,
                    norm: &output_norm,
                    form: InputForm::SINGLE,
                    out_rows: head_rows.tensor(),
                    epsilon: self.epsilon,
                    rht_mode: fused_projection_rht,
                },
                readout::ProjectionGeometry {
                    rows: Dim::from(rows),
                    projected: Dim::from(outputs),
                    selected: Dim::from(0),
                    vocabulary: vocabulary.clone(),
                    hidden: hidden.clone(),
                    columns: vocabulary.clone(),
                },
                self.softcap,
                Some(entries.sample),
                constants,
            )?
            .logits;
            (head_rows, None, ReadoutLogits::Full(logits))
        };
        let result =
            graph.local_for(entries.sample, "result", &[("M", Dim::from(selected)), ("V", vocabulary.clone())])?;
        Ok(BlockReadout { residual, output_norm, features, head_rows, logits, result, leading })
    }

    /// Each proposal's probability under the logits it was sampled from,
    /// step-major beside the selections.
    fn confidence_local(&self, graph: &mut G) -> Result<WorkflowTensor, GraphError> {
        Ok(graph
            .local_for(
                self.entries.confidence,
                "confidence",
                &[
                    ("M", Dim::from(self.selected)),
                    ("N", Dim::from(self.outputs)),
                    ("V", self.numbers.vocabulary.clone()),
                ],
            )?
            .tensor()
            .clone())
    }

    /// The selections of the draft's method from `projected`, its tokens'
    /// codebooks or candidates read from `table` (through `direct`).
    fn select(
        &self,
        graph: &mut G,
        (table, direct): (&mut GatheredTable, &RowDirectory),
        projected: &mut BlockReadout,
        weights: &mut Vec<(WeightPort, NativePort)>,
        constants: &mut Vec<GraphConstant>,
    ) -> Result<MethodPorts, GraphError> {
        let (entries, numbers, planned) = (self.entries, self.numbers, &self.numbers.weights);
        let (slots, proposals) = (self.slots, self.class.proposals);
        let (hidden, vocabulary) = (&numbers.hidden, &numbers.vocabulary);
        Ok(match &self.method {
            BlockMethod::DFlash => {
                let (selection, confidence) = self.dflash(graph, projected, constants)?;
                MethodPorts::DFlash { selection, confidence }
            }
            BlockMethod::DSpark { rank, entries: chain } => {
                let (selections, anchors, confidence) =
                    self.dspark(graph, (*chain, *rank), (direct, projected), weights, constants)?;
                MethodPorts::DSpark { selections, anchors, confidence }
            }
            BlockMethod::DFlash2 { top_k, rank, entries: stages } => {
                let anchors = selector_path(
                    graph,
                    *stages,
                    planned,
                    weights,
                    constants,
                    SelectorPath {
                        direct,
                        residual: &projected.residual,
                        output_norm: &projected.output_norm,
                        features: projected.features.as_ref(),
                        head_rows: projected.head_rows.tensor(),
                        logits: projected.logits.full(),
                        result: projected.result.tensor(),
                        rows: self.rows,
                        slots,
                        proposals,
                        readout_vocabulary: vocabulary,
                        hidden,
                        rank: *rank,
                        top_k: *top_k,
                        epsilon: self.epsilon,
                        input_basis: self.model.selector_input_basis,
                    },
                )?;
                MethodPorts::DFlash2 { anchors }
            }
            BlockMethod::LiLiCorr { topology, widths, entries: stages } => {
                let (anchor_rows, landed) = correct_candidates(
                    graph,
                    *stages,
                    entries.embedding,
                    entries.entry_norm,
                    entries.landing,
                    planned,
                    weights,
                    constants,
                    CorrectorPath {
                        topology: self.reals.arguments((*topology).clone()),
                        widths: *widths,
                        table,
                        embedding_rht_mode: self.model.embedding_rht_mode,
                        conditioning: self.conditioning,
                        entry_rows: self.entry_rows,
                        fusion_norm: self.fusion_norm,
                        residual: &projected.residual,
                        output_norm: &projected.output_norm,
                        features: projected.features.as_ref(),
                        head_rows: projected.head_rows.tensor(),
                        logits: projected.logits.full(),
                        result: projected.result.tensor(),
                        rows: self.rows,
                        slots,
                        mask_rows: self.model.mask_rows,
                        proposals,
                        readout_vocabulary: vocabulary,
                        hidden,
                        embedding_scale: self.embedding_scale,
                        entry_norm_epsilon: self.entry_norm_epsilon,
                        epsilon: self.epsilon,
                    },
                )?;
                MethodPorts::LiLiCorr { anchor_rows, landed }
            }
        })
    }

    /// The selection's entries.
    fn selection_entries(&self) -> readout::SelectionEntries<'a, G> {
        readout::SelectionEntries {
            shape: self.entries.shape,
            sample: self.entries.sample,
            confidence: self.entries.confidence,
        }
    }

    /// DFlash's selection: every proposal from its own row's logits (or
    /// directly from compact shortlist scores when unshaped).
    fn dflash(
        &self,
        graph: &mut G,
        projected: &mut BlockReadout,
        constants: &mut Vec<GraphConstant>,
    ) -> Result<(SelectionPorts, WorkflowTensor), GraphError> {
        let confidence = self.confidence_local(graph)?;
        let (outputs, vocabulary) = (self.outputs, &self.numbers.vocabulary);
        let mut all = projected.result.tensor().slice_leading(0, outputs);
        let mut all_confidence = confidence.slice_leading(0, outputs);
        let inputs = readout::selection_inputs(graph, self.entries.sample, &Dim::from(outputs), vocabulary)?;
        if let ReadoutLogits::Compact { scores, token_rows } = &projected.logits {
            let shortlist = self
                .entries
                .shortlist
                .as_ref()
                .ok_or("compact shortlist selection missing shortlist entries")?;
            let select_dims = [
                ("M", Dim::from(outputs)),
                ("W", (vocabulary + 31u64) / 32u64),
                ("S", Dim::from(crate::shortlist::SHORTLIST_K)),
            ];
            graph.enqueue(
                shortlist.compact_select,
                &select_dims,
                select_compact_rows::WorkflowArgs {
                    scores: scores.into(),
                    token_rows: token_rows.into(),
                    mask: inputs.mask.tensor().into(),
                    constrained: inputs.constrained.tensor().into(),
                    draws: inputs.draws.tensor().into(),
                    result: (&mut all).into(),
                    confidence: (&mut all_confidence).into(),
                },
            )?;
            return Ok((
                SelectionPorts {
                    shaping: None,
                    constrained: inputs.constrained,
                    mask: inputs.mask,
                    draws: inputs.draws,
                    temperature: inputs.temperature,
                },
                confidence,
            ));
        }
        let identity = GraphConstant::identity(graph, outputs)?;
        let selection = readout::select(
            graph,
            self.selection_entries(),
            vocabulary,
            projected.logits.full_mut(),
            None,
            identity.port().tensor(),
            &Dim::from(outputs),
            self.class.shaped,
            inputs,
            &mut all,
            &mut all_confidence,
        )?;
        constants.push(identity);
        Ok((selection, confidence))
    }

    /// DSpark's selections: each step's from its logits biased by the
    /// Markov memory (`chain`, of `rank` columns) of the token each slot
    /// follows, its anchor and then its previous selection. Returns them,
    /// the anchors' input port, and the proposals' confidences.
    fn dspark(
        &self,
        graph: &mut G,
        (chain, rank): (&MarkovEntries<'a, G>, &Dim),
        (direct, projected): (&RowDirectory, &mut BlockReadout),
        weights: &mut Vec<(WeightPort, NativePort)>,
        constants: &mut Vec<GraphConstant>,
    ) -> Result<(Vec<SelectionPorts>, NativePort, WorkflowTensor), GraphError> {
        let confidence = self.confidence_local(graph)?;
        let planned = &self.numbers.weights;
        let (slots, proposals, outputs) = (self.slots, self.class.proposals, self.outputs);
        let vocabulary = &self.numbers.vocabulary;
        let markov_table = weight(graph, planned, WeightScope::Draft, WeightKind::MarkovEmbedding, weights)?;
        let markov_table_rows = planned
            .weight(WeightRole {
                scope: WeightScope::Draft,
                kind: WeightKind::MarkovEmbedding,
            })?
            .shape[0]
            .clone();
        let markov_role = WeightRole { scope: WeightScope::Draft, kind: WeightKind::MarkovProjection };
        // Its bias adds one logit per readout vocabulary row.
        let markov_projection = leading_port(graph, planned, markov_role, vocabulary, rank, &mut projected.leading)?;
        let empty_scale = GraphConstant::absent(graph, constants)?;
        let empty_scale_tensor = empty_scale.tensor().clone();
        let zero_rht = GraphConstant::empty_of(graph, Element::i32(), &[0, 0], constants)?;
        let memory_dims = [
            ("M", Dim::from(slots)),
            ("V", markov_table_rows),
            ("D", rank.clone()),
            ("R", direct.shape[0].clone()),
            ("F", direct.shape[1].clone()),
            ("WS", Dim::from(0)),
            ("RHT", Dim::from(0)),
        ];
        let anchors = graph.input_for(chain.embedding, "tokens", &memory_dims)?;
        // The projection's packing bound (a bound of all its rows bounds
        // the readout vocabulary's).
        let markov_bound = PackingBound::planned(graph, planned, markov_role, weights, constants)?;
        // An NVFP4 projection's second-level scale (absent otherwise).
        let (markov_scale, markov_scale_extent) = weight_scale_port(graph, planned, markov_role, weights, constants)?;
        // A step selects from its own biased rows, row `s` slot `s`.
        let identity = GraphConstant::identity(graph, slots)?;
        let mut selections = Vec::new();
        for step in 0..proposals {
            let rows_of_step = GraphConstant::i32(
                graph,
                &(step * slots..(step + 1) * slots)
                    .map(|row| i32::try_from(row).map_err(|_| "draft output row exceeds i32"))
                    .collect::<Result<Vec<_>, _>>()?,
            )?;
            let previous = match step {
                0 => anchors.tensor().slice_leading(0, slots),
                _ => projected.result.tensor().slice_leading((step - 1) * slots, step * slots),
            };
            let memory = graph
                .enqueue(
                    chain.embedding,
                    &memory_dims,
                    embedding_rows::WorkflowArgs {
                        table: (&markov_table).into(),
                        tokens: (&previous).into(),
                        directory: (&direct.tensor).into(),
                        table_scale: (&empty_scale_tensor).into(),
                        rht: (&zero_rht).into(),
                        scale: 1.0.into(),
                        normalize: 0.into(),
                        epsilon: self.epsilon,
                    },
                )?
                .r0;
            let inject = GraphConstant::absent_rows(graph, &Dim::from(slots), None, constants)?;
            let mut biased = graph
                .enqueue(
                    G::pick(chain.projection, &Dim::from(outputs)),
                    &[
                        ("M", Dim::from(outputs)),
                        ("O", Dim::from(slots)),
                        ("H", vocabulary.clone()),
                        ("SN", Dim::from(1)),
                        ("IN", Dim::from(0)),
                        ("F", rank.clone()),
                        ("DS", markov_scale_extent.clone()),
                        ("DB", markov_bound.extent.clone()),
                    ],
                    dense_output::WorkflowArgs {
                        residual: projected.logits.full().into(),
                        inject: (&inject).into(),
                        product: (&memory).into(),
                        down_weight: (&markov_projection).into(),
                        out_rows: rows_of_step.port().tensor().into(),
                        down_scale: markov_scale.tensor().into(),
                        down_bound: (&markov_bound.tensor).into(),
                    },
                )?
                .value;
            let mut step_result = projected.result.tensor().slice_leading(step * slots, (step + 1) * slots);
            let inputs = readout::selection_inputs(graph, self.entries.sample, &Dim::from(slots), vocabulary)?;
            let mut step_confidence = confidence.slice_leading(step * slots, (step + 1) * slots);
            // Its proposals' confidence is their probability under the
            // biased logits they are drawn from. DSpark's own confidence
            // head (sigmoid(score) < 0 at the service's fixed threshold)
            // cannot decline a selection (including a NaN score), so
            // neither its score nor its features are computed.
            selections.push(readout::select(
                graph,
                self.selection_entries(),
                vocabulary,
                &mut biased,
                None,
                identity.port().tensor(),
                &Dim::from(slots),
                self.class.shaped,
                inputs,
                &mut step_result,
                &mut step_confidence,
            )?);
            constants.push(rows_of_step);
        }
        constants.push(identity);
        Ok((selections, anchors, confidence))
    }
}

/// One `project_rows` of `rows` rows through `weight`, binding its planned
/// scale and packing bound (`operands`), by the kernel of the range `rows`
/// lie in.
fn project_planned<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: G::Ranged<'a, project_rows::Entry>,
    (weight, operands): (&WorkflowTensor, &WeightOperands),
    source: seismic::WorkflowTensorRef<'_>,
    (rows, inputs, outputs): (Dim, Dim, Dim),
    constants: &mut Vec<GraphConstant>,
) -> Result<WorkflowTensor, GraphError> {
    let no_rht = GraphConstant::empty_of(graph, Element::i32(), &[0, 0u64], constants)?;
    graph
        .enqueue(
            G::pick(entry, &rows),
            &[
                ("M", rows),
                ("G", Dim::from(1)),
                ("K", inputs),
                ("N", outputs),
                ("WS", operands.scale.extent.clone()),
                ("WB", operands.bound.extent.clone()),
                ("RHT", Dim::from(0u64)),
            ],
            project_rows::WorkflowArgs {
                source,
                weight: weight.into(),
                weight_scale: (&operands.scale.tensor).into(),
                weight_bound: (&operands.bound.tensor).into(),
                rht: (&no_rht).into(),
            },
        )
        .map(|projected| projected.value)
}

/// [`project_planned`] of the planned weight of `scope` and `kind`, loading
/// its ports.
#[allow(clippy::too_many_arguments)]
fn project_role<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: G::Ranged<'a, project_rows::Entry>,
    planned: &GraphWeights,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    (scope, kind): (WeightScope, WeightKind),
    source: seismic::WorkflowTensorRef<'_>,
    dims: (Dim, Dim, Dim),
) -> Result<WorkflowTensor, GraphError> {
    let weight_tensor = weight(graph, planned, scope, kind, weights)?;
    let operands = WeightOperands::planned(graph, planned, WeightRole { scope, kind }, weights, constants)?;
    project_planned(graph, entry, (&weight_tensor, &operands), source, dims, constants)
}

/// One convolved draft layer of the block pass and what it reads.
struct ConvolvedLayer<'a, 'o, G: GraphDraft + 'a> {
    entries: &'o ConvolvedLayerEntries<'a, G>,
    convolve_input: G::Binding<'a, draft_convolve_input::Entry>,
    convolve_input_f32: G::Binding<'a, draft_convolve_input::Entry>,
    convolve_residual: G::Binding<'a, draft_convolve_residual::Entry>,
    gated: G::Binding<'a, draft_gated_rows::Entry>,
    rht_entry: Option<G::Binding<'a, block_fwht_256::Entry>>,
    input_basis: Option<InputBasis>,
    rht: ConvolvedLayerRht,
    /// The layer's attention entry of its history codec.
    mix: AttentionHistoryEntries<'a, G>,
    /// The layer's attention in the block pass: its topology and its
    /// numbers (its rows the block rows).
    topology: &'o AttentionTopology,
    block: &'o AttentionBlock,
    /// Shared history plane ports from this layer's injection pass so injection
    /// writes and block reads share one port per plane (preserving DAG edges
    /// without cross-port aliasing).
    shared_planes: Option<&'o [NativePort]>,
    /// Its norms' epsilon.
    epsilon: Argument<f32>,
    index: usize,
    /// The layer's projection and head-norm weight ports.
    attention_weights: &'o AttentionWeights,
    /// The identity row map of the block rows.
    rows_map: &'o WorkflowTensor,
    /// Rows of each slot's block (`DraftDefinition::block_rows`).
    block_rows: u64,
    kernel: &'o Dim,
    group: &'o Dim,
    hidden: &'o Dim,
    /// The feed-forward's expansion width.
    intermediate: &'o Dim,
}

/// One convolved layer over the block rows (upstream
/// `Qwen3DFlashDecoderLayer` with its convolutions): for the attention and
/// then the feed-forward, the normed rows project to their convolution
/// coefficients, the half-0 convolution feeds the operator's plain
/// projections, and the half-1 convolution of the operator's F32 output
/// joins the residual. The attention appends nothing (its destinations are
/// the block pass's −1) and reads the injected context and the whole fresh
/// block.
#[allow(clippy::too_many_arguments)]
fn convolved_layer<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    layer: ConvolvedLayer<'a, '_, G>,
    planned: &GraphWeights,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    residual: &WorkflowTensor,
    pre_normed: Option<WorkflowTensor>,
) -> Result<(WorkflowTensor, Option<WorkflowTensor>, LayerPorts), GraphError> {
    let ConvolvedLayer { entries, hidden, kernel, group, rht_entry, input_basis, rht, .. } = layer;
    let rows = &layer.block.rows;
    let epsilon = layer.epsilon;
    let groups = hidden / group;
    let coefficients = kernel * 2 * &groups;
    let convolution_dims = [("M", rows.clone()), ("G", groups.clone()), ("C", group.clone()), ("K", kernel.clone())];
    let block = u32::try_from(layer.block_rows).map_err(|_| "draft block exceeds u32")?;
    let rotate = |graph: &mut G, input: &WorkflowTensor, width: &Dim| -> Result<WorkflowTensor, GraphError> {
        let basis = input_basis.ok_or("convolved rht projection missing input basis")?;
        let entry = rht_entry.ok_or("convolved rht projection missing block_fwht_256 entry")?;
        let (seed, rht_layer, role) = basis.dense_fwht_args();
        crate::operators::routed::graph::apply_rht_2d(
            graph,
            entry,
            input,
            rows,
            width,
            seed.into(),
            rht_layer.into(),
            role,
        )
    };
    // A projection of the block rows binds its weight's planned scale and
    // packing bound: the attention's through its loaded weights and
    // operands, the rest loading theirs.
    let project_attention = |graph: &mut G,
                             constants: &mut Vec<GraphConstant>,
                             entry: G::Ranged<'a, project_rows::Entry>,
                             operand: &crate::programs::native_target_graph::PackedWeight,
                             source: seismic::WorkflowTensorRef<'_>,
                             (inputs, outputs): (Dim, Dim)| {
        project_planned(
            graph,
            entry,
            (&operand.weight, &operand.operands),
            source,
            (rows.clone(), inputs, outputs),
            constants,
        )
    };
    let project = |graph: &mut G,
                   weights: &mut Vec<(WeightPort, NativePort)>,
                   constants: &mut Vec<GraphConstant>,
                   entry: G::Ranged<'a, project_rows::Entry>,
                   role: (WeightScope, WeightKind),
                   source: seismic::WorkflowTensorRef<'_>,
                   (inputs, outputs): (Dim, Dim)| {
        project_role(graph, entry, planned, weights, constants, role, source, (rows.clone(), inputs, outputs))
    };
    // One sublayer's prologue: its normed rows (reused when already formed by
    // the previous sublayer's fused residual+norm), their coefficients and the
    // half-0 convolution the operator reads.
    let prologue = |graph: &mut G,
                    weights: &mut Vec<(WeightPort, NativePort)>,
                    constants: &mut Vec<GraphConstant>,
                    residual: &WorkflowTensor,
                    pre_normed: Option<WorkflowTensor>,
                    sublayer: u32,
                    norm_entry: G::Binding<'a, readout_features_rows::Entry>,
                    coefficient_entry: G::Ranged<'a, project_rows::Entry>,
                    convolve_entry: G::Binding<'a, draft_convolve_input::Entry>,
                    rotate_coefficients: bool| {
        let scope = draft_sublayer(layer.index, sublayer)?;
        let base = weight(graph, planned, scope, WeightKind::ConvolutionBase, weights)?;
        let normed = match pre_normed {
            Some(normed) => normed,
            None => {
                let norm = weight(graph, planned, scope, WeightKind::InputNorm, weights)?;
                graph
                    .enqueue(
                        norm_entry,
                        &[
                            ("M", rows.clone()),
                            ("O", rows.clone()),
                            ("D", hidden.clone()),
                            ("PT", Dim::from(1)),
                            ("NM", hidden.clone()),
                        ],
                        readout_features_rows::WorkflowArgs {
                            hidden: (&residual.reshape(&[rows, &Dim::from(1), hidden])).into(),
                            norm: (&norm).into(),
                            out_rows: layer.rows_map.into(),
                            epsilon,
                        },
                    )?
                    .value
            }
        };
        let coeff_rotated = if rotate_coefficients {
            Some(rotate(graph, &normed, hidden)?)
        } else {
            None
        };
        let coeff_source = coeff_rotated.as_ref().unwrap_or(&normed);
        let dynamic = project(
            graph,
            weights,
            constants,
            coefficient_entry,
            (scope, WeightKind::ConvolutionProjection),
            coeff_source.into(),
            (hidden.clone(), coefficients.clone()),
        )?;
        let dynamic = dynamic.reshape(&[rows, &Dim::from(2), kernel, &groups]);
        let convolved = graph
            .enqueue(
                convolve_entry,
                &convolution_dims,
                draft_convolve_input::WorkflowArgs {
                    input: (&normed).into(),
                    dynamic: (&dynamic).into(),
                    base: (&base).into(),
                    block: block.into(),
                },
            )?
            .value;
        Ok::<_, GraphError>((convolved, dynamic, base))
    };
    let finish =
        |graph: &mut G,
         residual: &WorkflowTensor,
         output: &WorkflowTensor,
         (dynamic, base): (&seismic::WorkflowTensorView, &WorkflowTensor)| {
            graph
                .enqueue(
                    layer.convolve_residual,
                    &convolution_dims,
                    draft_convolve_residual::WorkflowArgs {
                        residual: residual.into(),
                        output: output.into(),
                        dynamic: dynamic.into(),
                        base: base.into(),
                        block: block.into(),
                    },
                )
                .map(|finished| finished.value)
        };
    let finish_and_norm =
        |graph: &mut G,
         residual: &WorkflowTensor,
         output: &WorkflowTensor,
         (dynamic, base): (&seismic::WorkflowTensorView, &WorkflowTensor),
         next_norm: &WorkflowTensor,
         entry: G::Binding<'a, draft_convolve_residual_norm::Entry>| {
            graph
                .enqueue(
                    entry,
                    &convolution_dims,
                    draft_convolve_residual_norm::WorkflowArgs {
                        residual: residual.into(),
                        output: output.into(),
                        dynamic: dynamic.into(),
                        base: base.into(),
                        norm: next_norm.into(),
                        block: block.into(),
                        epsilon,
                    },
                )
                .map(|finished| (finished.r0, finished.r1))
        };

    // Attention: plain query, key and value projections of the convolved
    // rows, the history codec's attention, and the output projection.
    let (convolved, dynamic, base) = prologue(
        graph,
        weights,
        constants,
        residual,
        pre_normed,
        0,
        entries.attention_norm,
        entries.attention_coefficients,
        layer.convolve_input,
        rht.attention_coefficients,
    )?;
    let numbers = layer.block;
    let (heads, width) = (numbers.widths.heads(), &numbers.widths.width);
    let key_width = numbers.widths.key_width();
    let attention = layer.attention_weights;
    let crate::planning::KeyValueSpec::Fresh {
        key: key_weight,
        value: crate::planning::ValueSpec::Projected(value_weight),
    } = &attention.key_value
    else {
        return Err("a convolved draft layer projects its keys and values".into());
    };
    if attention.low_rank_query.is_some() || attention.absorbed.is_some() {
        return Err("a convolved draft layer projects its query whole".into());
    }
    let convolved_rot = if rht.query || rht.key || rht.value {
        Some(rotate(graph, &convolved, hidden)?)
    } else {
        None
    };
    let qkv_source = |rotated: bool| {
        if rotated {
            convolved_rot.as_ref().expect("rotated convolved qkv input")
        } else {
            &convolved
        }
    };
    let (query, key, value) = match entries.qkv {
        ConvolvedQkvEntries::Fused(qkv_entry) => {
            let empty_w = attention.query.weight.slice_leading(0, 0);
            let empty_s = attention.query.operands.scale.tensor.slice_leading(0, 0);
            let empty_b = attention.query.operands.bound.tensor.slice_leading(0, 0);
            let zero = Dim::from(0);
            let out = graph.enqueue(
                G::pick(qkv_entry, rows),
                &[
                    ("M", rows.clone()),
                    ("K", hidden.clone()),
                    ("N0", &heads * width),
                    ("N1", key_width.clone()),
                    ("N2", key_width.clone()),
                    ("N3", zero.clone()),
                    ("WS0", attention.query.operands.scale.extent.clone()),
                    ("WS1", key_weight.operands.scale.extent.clone()),
                    ("WS2", value_weight.operands.scale.extent.clone()),
                    ("WS3", zero.clone()),
                    ("WB0", attention.query.operands.bound.extent.clone()),
                    ("WB1", key_weight.operands.bound.extent.clone()),
                    ("WB2", value_weight.operands.bound.extent.clone()),
                    ("WB3", zero),
                ],
                project_segments::WorkflowArgs {
                    source: qkv_source(rht.query).into(),
                    w0: (&attention.query.weight).into(),
                    w1: (&key_weight.weight).into(),
                    w2: (&value_weight.weight).into(),
                    w3: (&empty_w).into(),
                    w0_scale: (&attention.query.operands.scale.tensor).into(),
                    w1_scale: (&key_weight.operands.scale.tensor).into(),
                    w2_scale: (&value_weight.operands.scale.tensor).into(),
                    w3_scale: (&empty_s).into(),
                    w0_bound: (&attention.query.operands.bound.tensor).into(),
                    w1_bound: (&key_weight.operands.bound.tensor).into(),
                    w2_bound: (&value_weight.operands.bound.tensor).into(),
                    w3_bound: (&empty_b).into(),
                },
            )?;
            (out.r0, out.r1, out.r2)
        }
        ConvolvedQkvEntries::Separate { query, key, value } => (
            project_attention(
                graph,
                constants,
                query,
                &attention.query,
                qkv_source(rht.query).into(),
                (hidden.clone(), &heads * width),
            )?,
            project_attention(
                graph,
                constants,
                key,
                key_weight,
                qkv_source(rht.key).into(),
                (hidden.clone(), key_width.clone()),
            )?,
            project_attention(
                graph,
                constants,
                value,
                value_weight,
                qkv_source(rht.value).into(),
                (hidden.clone(), key_width.clone()),
            )?,
        ),
    };
    let one = Dim::from(1);
    let (attended, state, controls) = attention_graph::mix(
        graph,
        layer.mix,
        (&attention.query_norm, &attention.key_norm),
        &attention.sinks,
        constants,
        &ProjectedRows {
            query: query.reshape(&[rows, &heads, width]),
            // No gate: zero columns of every row.
            gate: query.slice_leading(0, 0).reshape(&[rows, &heads, &Dim::from(0)]),
            key: key.reshape(&[&one, rows, &key_width]),
            value: value.reshape(&[&one, rows, &key_width]),
        },
        layer.topology,
        numbers,
        None,
        None,
        None,
        layer.shared_planes,
    )?;
    let attended = attended.ok_or("draft block attention result is absent")?;
    let attended_width = &heads * width;
    let attended_2d = attended.reshape(&[rows, &attended_width]);
    let output_source = if rht.output {
        let basis = input_basis.ok_or("convolved attn_output rht missing input basis")?;
        let entry = rht_entry.ok_or("convolved attn_output rht missing block_fwht_256 entry")?;
        let (seed, rht_layer, role) = basis.dense_fwht_args();
        let mut rotated = graph.local_for(
            entry,
            "result",
            &[("R", rows.clone()), ("W", attended_width.clone())],
        )?;
        graph.enqueue(
            entry,
            &[("R", rows.clone()), ("W", attended_width.clone())],
            block_fwht_256::WorkflowArgs {
                input: (&attended_2d).into(),
                seed: seed.into(),
                layer: rht_layer.into(),
                role: role.into(),
                block_offset: 0u32.into(),
                result: rotated.tensor_mut().into(),
            },
        )?;
        Some(rotated.tensor().clone())
    } else {
        None
    };
    let output = project_attention(
        graph,
        constants,
        entries.output,
        attention.output.as_ref().ok_or("draft block output weight is absent")?,
        match output_source.as_ref() {
            Some(rotated) => rotated.into(),
            None => (&attended_2d).into(),
        },
        (attended_width, hidden.clone()),
    )?;
    let ffn_scope = draft_sublayer(layer.index, 1)?;
    let ffn_norm = weight(graph, planned, ffn_scope, WeightKind::InputNorm, weights)?;
    let (residual, ffn_normed) = finish_and_norm(
        graph,
        residual,
        &output,
        (&dynamic, &base),
        &ffn_norm,
        entries.attention_residual_norm,
    )?;

    // Feed-forward: fused `dense_expand` (over F32 convolved input) when gate
    // and up are homogeneous and unrotated, fused 2-way `project_segments` +
    // `draft_gated_rows` over `block_fwht_256(convolved)` when homogeneous and
    // trellis-rotated, else separate projections + `draft_gated_rows`.
    let ffn_convolve = match entries.gate_up {
        ConvolvedGateUpEntries::Expanded(_) => layer.convolve_input_f32,
        ConvolvedGateUpEntries::Segmented(_) | ConvolvedGateUpEntries::Separate { .. } => {
            layer.convolve_input
        }
    };
    let (convolved, dynamic, base) = prologue(
        graph,
        weights,
        constants,
        &residual,
        Some(ffn_normed),
        1,
        entries.feed_forward_norm,
        entries.feed_forward_coefficients,
        ffn_convolve,
        rht.feed_forward_coefficients,
    )?;
    let scope = ffn_scope;
    let features = layer.intermediate;
    let product = match entries.gate_up {
        ConvolvedGateUpEntries::Expanded(expand_entry) => {
            let gate_w = weight(graph, planned, scope, WeightKind::DenseGate, weights)?;
            let gate_ops = WeightOperands::planned(
                graph,
                planned,
                WeightRole { scope, kind: WeightKind::DenseGate },
                weights,
                constants,
            )?;
            let up_w = weight(graph, planned, scope, WeightKind::DenseUp, weights)?;
            let up_ops = WeightOperands::planned(
                graph,
                planned,
                WeightRole { scope, kind: WeightKind::DenseUp },
                weights,
                constants,
            )?;
            let absent_norm = GraphConstant::absent(graph, constants)?.tensor().clone();
            graph
                .enqueue(
                    G::pick(expand_entry, rows),
                    &[
                        ("M", rows.clone()),
                        ("O", rows.clone()),
                        ("H", hidden.clone()),
                        ("F", features.clone()),
                        ("PT", Dim::from(1)),
                        ("NM", Dim::from(0)),
                        ("GS", gate_ops.scale.extent.clone()),
                        ("US", up_ops.scale.extent.clone()),
                        ("GB", gate_ops.bound.extent.clone()),
                        ("UB", up_ops.bound.extent.clone()),
                        ("LB", Dim::from(0)),
                        ("RHT", Dim::from(0u64)),
                    ],
                    dense_expand::WorkflowArgs {
                        residual: (&convolved).into(),
                        norm: (&absent_norm).into(),
                        gate_weight: (&gate_w).into(),
                        up_weight: (&up_w).into(),
                        out_rows: layer.rows_map.into(),
                        eps: epsilon,
                        activation: Argument::from(0i32),
                        gate_scale: (&gate_ops.scale.tensor).into(),
                        up_scale: (&up_ops.scale.tensor).into(),
                        gate_bound: (&gate_ops.bound.tensor).into(),
                        up_bound: (&up_ops.bound.tensor).into(),
                        glu_limit: (&crate::operators::glu_limit(layer.rows_map, None)).into(),
                        rht: (&crate::operators::rht_mode(layer.rows_map, 0)).into(),
                    },
                )?
                .value
        }
        ConvolvedGateUpEntries::Segmented(seg_entry) => {
            let convolved_rot = rotate(graph, &convolved, hidden)?;
            let gate_w = weight(graph, planned, scope, WeightKind::DenseGate, weights)?;
            let gate_ops = WeightOperands::planned(
                graph,
                planned,
                WeightRole { scope, kind: WeightKind::DenseGate },
                weights,
                constants,
            )?;
            let up_w = weight(graph, planned, scope, WeightKind::DenseUp, weights)?;
            let up_ops = WeightOperands::planned(
                graph,
                planned,
                WeightRole { scope, kind: WeightKind::DenseUp },
                weights,
                constants,
            )?;
            let empty_w = gate_w.slice_leading(0, 0);
            let empty_s = gate_ops.scale.tensor.slice_leading(0, 0);
            let empty_b = gate_ops.bound.tensor.slice_leading(0, 0);
            let zero = Dim::from(0);
            let out = graph.enqueue(
                G::pick(seg_entry, rows),
                &[
                    ("M", rows.clone()),
                    ("K", hidden.clone()),
                    ("N0", features.clone()),
                    ("N1", features.clone()),
                    ("N2", zero.clone()),
                    ("N3", zero.clone()),
                    ("WS0", gate_ops.scale.extent.clone()),
                    ("WS1", up_ops.scale.extent.clone()),
                    ("WS2", zero.clone()),
                    ("WS3", zero.clone()),
                    ("WB0", gate_ops.bound.extent.clone()),
                    ("WB1", up_ops.bound.extent.clone()),
                    ("WB2", zero.clone()),
                    ("WB3", zero),
                ],
                project_segments::WorkflowArgs {
                    source: (&convolved_rot).into(),
                    w0: (&gate_w).into(),
                    w1: (&up_w).into(),
                    w2: (&empty_w).into(),
                    w3: (&empty_w).into(),
                    w0_scale: (&gate_ops.scale.tensor).into(),
                    w1_scale: (&up_ops.scale.tensor).into(),
                    w2_scale: (&empty_s).into(),
                    w3_scale: (&empty_s).into(),
                    w0_bound: (&gate_ops.bound.tensor).into(),
                    w1_bound: (&up_ops.bound.tensor).into(),
                    w2_bound: (&empty_b).into(),
                    w3_bound: (&empty_b).into(),
                },
            )?;
            graph
                .enqueue(
                    layer.gated,
                    &[("M", rows.clone()), ("F", features.clone())],
                    draft_gated_rows::WorkflowArgs {
                        gate: (&out.r0).into(),
                        up: (&out.r1).into(),
                    },
                )?
                .value
        }
        ConvolvedGateUpEntries::Separate { gate, up } => {
            let convolved_rot = if rht.gate || rht.up {
                Some(rotate(graph, &convolved, hidden)?)
            } else {
                None
            };
            let gu_source = |rotated: bool| {
                if rotated {
                    convolved_rot.as_ref().expect("rotated convolved ffn input")
                } else {
                    &convolved
                }
            };
            let gate = project(
                graph,
                weights,
                constants,
                gate,
                (scope, WeightKind::DenseGate),
                gu_source(rht.gate).into(),
                (hidden.clone(), features.clone()),
            )?;
            let up = project(
                graph,
                weights,
                constants,
                up,
                (scope, WeightKind::DenseUp),
                gu_source(rht.up).into(),
                (hidden.clone(), features.clone()),
            )?;
            graph
                .enqueue(
                    layer.gated,
                    &[("M", rows.clone()), ("F", features.clone())],
                    draft_gated_rows::WorkflowArgs { gate: (&gate).into(), up: (&up).into() },
                )?
                .value
        }
    };
    let product_rot = if rht.down {
        Some(rotate(graph, &product, features)?)
    } else {
        None
    };
    let down_source = product_rot.as_ref().unwrap_or(&product);
    let down = project(
        graph,
        weights,
        constants,
        entries.down,
        (scope, WeightKind::DenseDown),
        down_source.into(),
        (features.clone(), hidden.clone()),
    )?;
    let (residual, next_normed) = match entries.feed_forward_residual_norm {
        Some(next_entry) => {
            let next_scope = draft_sublayer(layer.index + 1, 0)?;
            let next_norm = weight(graph, planned, next_scope, WeightKind::InputNorm, weights)?;
            let (next_res, normed) = finish_and_norm(
                graph,
                &residual,
                &down,
                (&dynamic, &base),
                &next_norm,
                next_entry,
            )?;
            (next_res, Some(normed))
        }
        None => (finish(graph, &residual, &down, (&dynamic, &base))?, None),
    };
    Ok((residual, next_normed, LayerPorts { controls, planes: state.planes }))
}

/// The block pass's rows DFlash2's candidate path reads.
struct SelectorPath<'t> {
    /// The empty directory the codebooks are read through.
    direct: &'t RowDirectory,
    residual: &'t WorkflowTensor,
    output_norm: &'t WorkflowTensor,
    /// Pre-computed output-normed features `[outputs, hidden]`, if already
    /// materialized by the readout path.
    features: Option<&'t WorkflowTensor>,
    /// The block row of each proposal, step-major.
    head_rows: &'t WorkflowTensor,
    /// The proposing rows' readout logits `[outputs, readout_vocabulary]`.
    logits: &'t WorkflowTensor,
    /// The selections `[outputs, 2]`, step-major.
    result: &'t WorkflowTensor,
    rows: u64,
    slots: u64,
    proposals: u64,
    readout_vocabulary: &'t Dim,
    hidden: &'t Dim,
    rank: &'t Dim,
    top_k: &'t Dim,
    epsilon: Argument<f32>,
    input_basis: Option<InputBasis>,
}

/// DFlash2's ordered candidate path (upstream `CandidateSelector.select`,
/// greedy): every proposing row's top-k candidates and their logits, its
/// output-normed row's selector projection and its candidates' successor
/// codes; then per step, the predecessor code of the token each slot
/// follows (its anchor, then its previous selection) and the step's
/// selection. Returns the anchors' input port.
fn selector_path<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: &SelectorEntries<'a, G>,
    planned: &GraphWeights,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    path: SelectorPath<'_>,
) -> Result<NativePort, GraphError> {
    let SelectorPath {
        slots,
        rank,
        top_k,
        readout_vocabulary,
        hidden,
        ..
    } = path;
    let outputs = path.proposals * slots;
    let selector_hidden = weight(
        graph,
        planned,
        WeightScope::Draft,
        WeightKind::SelectorHidden,
        weights,
    )?;
    let predecessor_codes = weight(
        graph,
        planned,
        WeightScope::Draft,
        WeightKind::SelectorPredecessor,
        weights,
    )?;
    let predecessor_rows = planned
        .weight(WeightRole {
            scope: WeightScope::Draft,
            kind: WeightKind::SelectorPredecessor,
        })?
        .shape[0]
        .clone();
    let successor_codes = weight(
        graph,
        planned,
        WeightScope::Draft,
        WeightKind::SelectorSuccessor,
        weights,
    )?;
    let successor_rows = planned
        .weight(WeightRole {
            scope: WeightScope::Draft,
            kind: WeightKind::SelectorSuccessor,
        })?
        .shape[0]
        .clone();
    let top_k_dims = [("M", Dim::from(outputs)), ("V", readout_vocabulary.clone()), ("K", top_k.clone())];
    let mut candidates = graph.local_for(entries.top_k, "candidates", &top_k_dims)?;
    let mut unary = graph.local_for(entries.top_k, "unary", &top_k_dims)?;
    graph.enqueue(
        entries.top_k,
        &top_k_dims,
        draft_top_k::WorkflowArgs {
            logits: path.logits.into(),
            candidates: candidates.tensor_mut().into(),
            unary: unary.tensor_mut().into(),
        },
    )?;
    let candidates = candidates.tensor().clone();
    let unary = unary.tensor().clone();
    let features = match path.features {
        Some(features) => features.clone(),
        None => graph
            .enqueue(
                entries.features,
                &[
                    ("M", Dim::from(path.rows)),
                    ("O", Dim::from(outputs)),
                    ("D", hidden.clone()),
                    ("PT", Dim::from(1)),
                    ("NM", hidden.clone()),
                ],
                readout_features_rows::WorkflowArgs {
                    hidden: (&path.residual.reshape(&[&Dim::from(path.rows), &Dim::from(1), hidden])).into(),
                    norm: path.output_norm.into(),
                    out_rows: path.head_rows.into(),
                    epsilon: path.epsilon,
                },
            )?
            .value,
    };
    let hidden_operands = WeightOperands::planned(
        graph,
        planned,
        WeightRole {
            scope: WeightScope::Draft,
            kind: WeightKind::SelectorHidden,
        },
        weights,
        constants,
    )?;
    let rotated_features = match (path.input_basis, entries.rht) {
        (Some(basis), Some(rht_entry)) => {
            let (seed, rht_layer, role) = basis.dense_fwht_args();
            Some(crate::operators::routed::graph::apply_rht_2d(
                graph,
                rht_entry,
                &features,
                &Dim::from(outputs),
                hidden,
                seed.into(),
                rht_layer.into(),
                role,
            )?)
        }
        (None, None) => None,
        _ => return Err("selector rht entries disagree with selector input basis".into()),
    };
    let selector_source = rotated_features.as_ref().unwrap_or(&features);
    let projected = project_planned(
        graph,
        entries.hidden,
        (&selector_hidden, &hidden_operands),
        selector_source.into(),
        (Dim::from(outputs), hidden.clone(), rank.clone()),
        constants,
    )?;
    let empty_scale = GraphConstant::absent(graph, constants)?;
    let empty_scale_tensor = empty_scale.tensor().clone();
    let zero_rht = GraphConstant::empty_of(graph, Element::i32(), &[0, 0], constants)?;
    let successors = graph
        .enqueue(
            entries.successor,
            &[
                ("M", top_k * outputs),
                ("V", successor_rows),
                ("D", rank.clone()),
                ("R", path.direct.shape[0].clone()),
                ("F", path.direct.shape[1].clone()),
                ("WS", Dim::from(0)),
                ("RHT", Dim::from(0)),
            ],
            embedding_rows::WorkflowArgs {
                table: (&successor_codes).into(),
                tokens: (&candidates).into(),
                directory: (&path.direct.tensor).into(),
                table_scale: (&empty_scale_tensor).into(),
                rht: (&zero_rht).into(),
                scale: 1.0.into(),
                normalize: 0.into(),
                epsilon: path.epsilon,
            },
        )?
        .r0;
    let chain_dims = [
        ("P", Dim::from(path.proposals)),
        ("S", Dim::from(slots)),
        ("K", top_k.clone()),
        ("R", rank.clone()),
        ("V", predecessor_rows),
    ];
    let anchors = graph.input_for(entries.chain, "anchors", &chain_dims)?;
    let mut selection = path.result.slice_leading(0, outputs);
    graph.enqueue(
        entries.chain,
        &chain_dims,
        draft_select_chain::WorkflowArgs {
            table: (&predecessor_codes).into(),
            anchors: anchors.tensor().into(),
            candidates: (&candidates).into(),
            unary: (&unary).into(),
            hidden: (&projected).into(),
            successor: (&successors).into(),
            selection: (&mut selection).into(),
        },
    )?;
    Ok(anchors)
}

/// The block pass's rows and tables LiLiCorr's corrector reads.
struct CorrectorPath<'t> {
    topology: CorrectorTopology<Argument<f64>>,
    widths: &'t CorrectorNumbers<Dim>,
    /// The block's token table, which the candidates' embeddings gather.
    table: &'t mut GatheredTable,
    embedding_rht_mode: u64,
    /// The entry rows' F32 conditioning `[entry_rows, hidden]`.
    conditioning: &'t WorkflowTensor,
    entry_rows: &'t Dim,
    fusion_norm: &'t WorkflowTensor,
    residual: &'t WorkflowTensor,
    output_norm: &'t WorkflowTensor,
    /// Pre-computed output-normed features `[outputs, hidden]`, if already
    /// materialized by the readout path.
    features: Option<&'t WorkflowTensor>,
    /// The block row of every mask row, slot-major.
    head_rows: &'t WorkflowTensor,
    /// The mask rows' readout logits `[slots · mask_rows, readout_vocabulary]`.
    logits: &'t WorkflowTensor,
    /// The selections `[proposals · slots, 2]`, step-major.
    result: &'t WorkflowTensor,
    rows: u64,
    slots: u64,
    mask_rows: u64,
    proposals: u64,
    readout_vocabulary: &'t Dim,
    hidden: &'t Dim,
    embedding_scale: Argument<f32>,
    entry_norm_epsilon: Argument<f32>,
    epsilon: Argument<f32>,
}

/// Applies the target's weighted entry RMSNorm (`EntryNorm::Rms`) to F32
/// embedded rows (`[rows, hidden]`) via `post_norm_residual` with a zero
/// residual.
#[allow(clippy::too_many_arguments)]
fn apply_entry_norm<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry_norm: G::Binding<'a, post_norm_residual::Entry>,
    planned: &GraphWeights,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    embedded: &WorkflowTensor,
    rows: Dim,
    hidden: &Dim,
    epsilon: Argument<f32>,
) -> Result<WorkflowTensor, GraphError> {
    let norm = weight(graph, planned, WeightScope::Target, WeightKind::EntryNorm, weights)?;
    let zero_residual =
        GraphConstant::row_zeros(graph, Element::f32(), rows.clone(), hidden.clone(), Some("O"))?;
    let identity_rows = GraphConstant::row_identity(graph, rows.clone(), Some("O"))?;
    let zero_res_view = zero_residual.port().tensor().clone();
    let identity_view = identity_rows.port().tensor().clone();
    constants.push(zero_residual);
    constants.push(identity_rows);
    Ok(graph
        .enqueue::<post_norm_residual::Entry>(
            entry_norm,
            &[("M", rows.clone()), ("O", rows), ("D", hidden.clone())],
            post_norm_residual::WorkflowArgs {
                residual: (&zero_res_view).into(),
                projected: embedded.into(),
                norm: (&norm).into(),
                out_rows: (&identity_view).into(),
                epsilon,
                scale: 1.0f32.into(),
            },
        )?
        .value)
}

/// The weight kind of a corrector weight.
fn corrector_weight(weight: CorrectorWeight) -> WeightKind {
    WeightKind::Corrector(weight)
}

/// The weight kind of part `part` of the corrector's affine map at `site`.
fn corrector_affine(site: CorrectorSite, part: AffinePart) -> WeightKind {
    corrector_weight(CorrectorWeight::Affine { site, part })
}

/// LiLiCorr's candidate correction (upstream `build_lilicorr_scores` and
/// its greedy walk): every mask row's top-k candidates; their nodes (the
/// candidate's token embedding, the mask row's output-normed pass row, the
/// candidate's softmax features, and slot and rank embeddings); the
/// corrector's layers over each slot's nodes; its output norm; each slot's
/// anchor state from the fused feature that selected its anchor; the
/// factored outgoing, incoming and anchor vectors; and the walk selecting
/// each slot's first `proposals` tokens. Returns the anchor rows' input port
/// and, of a token table with landing slots, the landed read of the
/// candidates' embeddings (rows the device selects).
#[allow(clippy::too_many_arguments)]
fn correct_candidates<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: &CorrectorEntries<'a, G>,
    embedding: G::Binding<'a, embedding_rows::Entry>,
    entry_norm: Option<G::Binding<'a, post_norm_residual::Entry>>,
    landing: Option<LandingEntries<'a, G>>,
    planned: &GraphWeights,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    path: CorrectorPath<'_>,
) -> Result<(NativePort, Option<LandedReadPorts>), GraphError> {
    let (slots, mask_rows, hidden, epsilon) = (path.slots, path.mask_rows, path.hidden, path.epsilon);
    let (width, heads, factor, mlp) = (&path.widths.width, &path.widths.heads, &path.widths.factor, &path.widths.mlp);
    let top_k = path.topology.top_k;
    let scalars = &path.topology;
    if entries.layers.len() != scalars.layers.len() {
        return Err("corrector entries disagree with its layers".into());
    }
    let head_width = width / heads;
    let outputs = slots * mask_rows;
    // Each block's nodes, and every node of every block.
    let nodes = mask_rows * top_k;
    let node_rows = slots * nodes;
    let draft = WeightScope::Draft;
    let (one, three) = (Dim::from(1), Dim::from(3));
    let load_weight = |graph: &mut G, weights: &mut Vec<(WeightPort, NativePort)>, scope: WeightScope, kind: WeightKind| {
        weight(graph, planned, scope, kind, weights)
    };
    let project = |graph: &mut G,
                   weights: &mut Vec<(WeightPort, NativePort)>,
                   constants: &mut Vec<GraphConstant>,
                   entry: G::Ranged<'a, project_rows::Entry>,
                   (scope, site): (WeightScope, CorrectorSite),
                   source: seismic::WorkflowTensorRef<'_>,
                   dims: (Dim, Dim, Dim)| {
        project_role(
            graph,
            entry,
            planned,
            weights,
            constants,
            (scope, corrector_affine(site, AffinePart::Weight)),
            source,
            dims,
        )
    };
    // One F32 row op after a projection (`corrector_rows`): its map's bias,
    // then the form's activation and the residual rows, if any.
    let finish = |graph: &mut G,
                  weights: &mut Vec<(WeightPort, NativePort)>,
                  constants: &mut Vec<GraphConstant>,
                  entry: G::Binding<'a, corrector_rows::Entry>,
                  (scope, site): (WeightScope, CorrectorSite),
                  values: &WorkflowTensor,
                  residual: Option<&WorkflowTensor>,
                  (form, epsilon): (i32, Argument<f32>),
                  (rows, columns): (Dim, Dim)| {
        let bias = weight(graph, planned, scope, corrector_affine(site, AffinePart::Bias), weights)?;
        let (residual, residual_rows) = match residual {
            Some(residual) => (residual.reshape(&[&Dim::from(1), &rows, &columns]), 1),
            None => (
                GraphConstant::absent(graph, constants)?.tensor().reshape(&[&Dim::from(0), &rows, &columns]),
                0,
            ),
        };
        graph
            .enqueue(
                entry,
                &[("M", rows), ("N", columns), ("R", Dim::from(residual_rows))],
                corrector_rows::WorkflowArgs {
                    values: values.into(),
                    bias: (&bias).into(),
                    residual: (&residual).into(),
                    form: form.into(),
                    epsilon,
                },
            )
            .map(|finished| finished.value)
    };
    // An RMS norm of every row of `rows` (`[count, columns]` F32).
    let norm = |graph: &mut G,
                constants: &mut Vec<GraphConstant>,
                entry: G::Binding<'a, readout_features_rows::Entry>,
                rows: &WorkflowTensor,
                weight: &WorkflowTensor,
                (count, columns): (u64, &Dim),
                epsilon: Argument<f32>| {
        let identity = GraphConstant::identity(graph, count)?;
        let out_rows = identity.port().tensor().clone();
        constants.push(identity);
        let count = Dim::from(count);
        graph
            .enqueue(
                entry,
                &[
                    ("M", count.clone()),
                    ("O", count.clone()),
                    ("D", columns.clone()),
                    ("PT", Dim::from(1)),
                    ("NM", columns.clone()),
                ],
                readout_features_rows::WorkflowArgs {
                    hidden: (&rows.reshape(&[&count, &Dim::from(1), columns])).into(),
                    norm: weight.into(),
                    out_rows: (&out_rows).into(),
                    epsilon,
                },
            )
            .map(|normed| normed.value)
    };

    // Every mask row's candidates, in descending logit order.
    let top_k_dims = [
        ("M", Dim::from(outputs)),
        ("V", path.readout_vocabulary.clone()),
        ("K", Dim::from(top_k)),
    ];
    let mut candidates = graph.local_for(entries.top_k, "candidates", &top_k_dims)?;
    let mut unary = graph.local_for(entries.top_k, "unary", &top_k_dims)?;
    graph.enqueue(
        entries.top_k,
        &top_k_dims,
        draft_top_k::WorkflowArgs {
            logits: path.logits.into(),
            candidates: candidates.tensor_mut().into(),
            unary: unary.tensor_mut().into(),
        },
    )?;
    let candidates = candidates.tensor().clone();
    let unary = unary.tensor().clone();

    // The candidates' feature rows.
    let feature_norm = (
        load_weight(graph, weights, draft, corrector_weight(CorrectorWeight::FeatureNorm(AffinePart::Weight)))?,
        load_weight(graph, weights, draft, corrector_weight(CorrectorWeight::FeatureNorm(AffinePart::Bias)))?,
    );
    let feature_up = (
        load_weight(graph, weights, draft, corrector_affine(CorrectorSite::FeatureUp, AffinePart::Weight))?,
        load_weight(graph, weights, draft, corrector_affine(CorrectorSite::FeatureUp, AffinePart::Bias))?,
    );
    let features = graph
        .enqueue(
            entries.features,
            &[
                ("M", Dim::from(outputs)),
                ("V", path.readout_vocabulary.clone()),
                ("K", Dim::from(top_k)),
                ("H", width.clone()),
            ],
            corrector_features::WorkflowArgs {
                logits: path.logits.into(),
                unary: (&unary).into(),
                norm_weight: (&feature_norm.0).into(),
                norm_bias: (&feature_norm.1).into(),
                up_weight: (&feature_up.0).into(),
                up_bias: (&feature_up.1).into(),
                epsilon: scalars.feature.f32(),
            },
        )?
        .value;
    let feature = project(
        graph,
        weights,
        constants,
        entries.feature_down,
        (draft, CorrectorSite::FeatureDown),
        (&features).into(),
        (Dim::from(node_rows), width.clone(), width.clone()),
    )?;

    // The candidates' token rows (rows the device selects, a landed read of
    // a table with landing slots): their embeddings, projected into the
    // corrector width unless it is the draft's.
    let (table_scale, scale_extent) = path.table.scale(graph, planned, weights, constants)?;
    let (gathered, table_rows) = (path.table.table.clone(), path.table.rows.clone());
    let rht_tag = GraphConstant::empty_of(
        graph,
        Element::i32(),
        &[0, path.embedding_rht_mode],
        constants,
    )?;
    let (embedded, landed) = path.table.read_selected(
        graph,
        planned,
        weights,
        constants,
        landing,
        (&candidates).into(),
        &Dim::from(node_rows),
        None,
        |graph, directory| {
            Ok(graph.enqueue(
                embedding,
                &[
                    ("M", Dim::from(node_rows)),
                    ("V", table_rows.clone()),
                    ("D", hidden.clone()),
                    ("R", directory.shape[0].clone()),
                    ("F", directory.shape[1].clone()),
                    ("WS", scale_extent.clone()),
                    ("RHT", Dim::from(path.embedding_rht_mode)),
                ],
                embedding_rows::WorkflowArgs {
                    table: (&gathered).into(),
                    tokens: (&candidates).into(),
                    directory: (&directory.tensor).into(),
                    table_scale: (&table_scale).into(),
                    rht: (&rht_tag).into(),
                    scale: path.embedding_scale,
                    normalize: 0.into(),
                    epsilon,
                },
            )?)
        },
    )?;
    let (token, token_bias, token_biases) = match &entries.token {
        Some(entry) => {
            if entry_norm.is_some() {
                return Err(
                    "LiLiCorr token projection with target EntryNorm::Rms is unsupported".into(),
                );
            }
            let token = project(
                graph,
                weights,
                constants,
                *entry,
                (draft, CorrectorSite::Token),
                (&embedded.r0).into(),
                (Dim::from(node_rows), hidden.clone(), width.clone()),
            )?;
            let bias = load_weight(graph, weights, draft, corrector_affine(CorrectorSite::Token, AffinePart::Bias))?;
            (token, bias.reshape(&[&one, width]), 1)
        }
        None => {
            let token_rows = match entry_norm {
                Some(entry_norm) => apply_entry_norm(
                    graph,
                    entry_norm,
                    planned,
                    weights,
                    constants,
                    &embedded.r1,
                    Dim::from(node_rows),
                    hidden,
                    path.entry_norm_epsilon,
                )?,
                None => embedded.r1,
            };
            (
                token_rows,
                GraphConstant::absent(graph, constants)?.tensor().reshape(&[&Dim::from(0), width]),
                0,
            )
        }
    };

    // The mask rows' pass rows (reusing readout's output-normed features when
    // already materialized).
    let pass_rows = match path.features {
        Some(features) => features.clone(),
        None => graph
            .enqueue(
                entries.pass_norm,
                &[
                    ("M", Dim::from(path.rows)),
                    ("O", Dim::from(outputs)),
                    ("D", hidden.clone()),
                    ("PT", Dim::from(1)),
                    ("NM", hidden.clone()),
                ],
                readout_features_rows::WorkflowArgs {
                    hidden: (&path.residual.reshape(&[&Dim::from(path.rows), &one, hidden])).into(),
                    norm: path.output_norm.into(),
                    out_rows: path.head_rows.into(),
                    epsilon,
                },
            )?
            .value,
    };
    let pass = project(
        graph,
        weights,
        constants,
        entries.pass,
        (draft, CorrectorSite::Pass),
        (&pass_rows).into(),
        (Dim::from(outputs), hidden.clone(), width.clone()),
    )?;

    // The nodes.
    let pass_bias = load_weight(graph, weights, draft, corrector_affine(CorrectorSite::Pass, AffinePart::Bias))?;
    let feature_bias =
        load_weight(graph, weights, draft, corrector_affine(CorrectorSite::FeatureDown, AffinePart::Bias))?;
    let slot_embedding = load_weight(graph, weights, draft, corrector_weight(CorrectorWeight::SlotEmbedding))?;
    let rank_embedding = load_weight(graph, weights, draft, corrector_weight(CorrectorWeight::RankEmbedding))?;
    let (slots_dim, mask_dim, top_k_dim) = (Dim::from(slots), Dim::from(mask_rows), Dim::from(top_k));
    let node_shape = [&slots_dim, &mask_dim, &top_k_dim, width];
    let mut stream = graph
        .enqueue(
            entries.nodes,
            &[
                ("S", slots_dim.clone()),
                ("J", mask_dim.clone()),
                ("K", top_k_dim.clone()),
                ("H", width.clone()),
                ("TB", Dim::from(token_biases)),
            ],
            corrector_nodes::WorkflowArgs {
                token: (&token.reshape(&node_shape)).into(),
                token_bias: (&token_bias).into(),
                pass: (&pass.reshape(&[&slots_dim, &mask_dim, width])).into(),
                pass_bias: (&pass_bias).into(),
                feature: (&feature.reshape(&node_shape)).into(),
                feature_bias: (&feature_bias).into(),
                slot: (&slot_embedding).into(),
                rank: (&rank_embedding).into(),
            },
        )?
        .value;

    // The corrector's layers.
    let attention_bias = load_weight(graph, weights, draft, corrector_weight(CorrectorWeight::AttentionBias))?;
    let (nodes_dim, node_rows_dim) = (Dim::from(nodes), Dim::from(node_rows));
    for (index, (&[attention_epsilon, mlp_epsilon], stages)) in
        scalars.layers.iter().zip(&entries.layers).enumerate()
    {
        let scope =
            WeightScope::CorrectorLayer(u32::try_from(index).map_err(|_| "corrector layer index exceeds u32")?);
        let attention_norm = load_weight(graph, weights, scope, corrector_weight(CorrectorWeight::AttentionNorm))?;
        let normed = norm(
            graph,
            constants,
            stages.attention_norm,
            &stream,
            &attention_norm,
            (node_rows, width),
            attention_epsilon.f32(),
        )?;
        let qkv = project(
            graph,
            weights,
            constants,
            stages.attention_input,
            (scope, CorrectorSite::AttentionInput),
            (&normed).into(),
            (node_rows_dim.clone(), width.clone(), width * 3),
        )?;
        let input_bias =
            load_weight(graph, weights, scope, corrector_affine(CorrectorSite::AttentionInput, AffinePart::Bias))?;
        let attended = graph
            .enqueue(
                entries.attention,
                &[
                    ("S", slots_dim.clone()),
                    ("N", nodes_dim.clone()),
                    ("NH", heads.clone()),
                    ("W", head_width.clone()),
                ],
                corrector_attention::WorkflowArgs {
                    qkv: (&qkv.reshape(&[&slots_dim, &nodes_dim, &three, heads, &head_width])).into(),
                    input_bias: (&input_bias.reshape(&[&three, heads, &head_width])).into(),
                    bias: (&attention_bias).into(),
                },
            )?
            .value;
        let output = project(
            graph,
            weights,
            constants,
            stages.attention_output,
            (scope, CorrectorSite::AttentionOutput),
            (&attended.reshape(&[&node_rows_dim, width])).into(),
            (node_rows_dim.clone(), width.clone(), width.clone()),
        )?;
        stream = finish(
            graph,
            weights,
            constants,
            stages.attention_residual,
            (scope, CorrectorSite::AttentionOutput),
            &output,
            Some(&stream),
            (0, 0.0.into()),
            (node_rows_dim.clone(), width.clone()),
        )?;
        let mlp_norm = load_weight(graph, weights, scope, corrector_weight(CorrectorWeight::MlpNorm))?;
        let normed = norm(graph, constants, stages.mlp_norm, &stream, &mlp_norm, (node_rows, width), mlp_epsilon.f32())?;
        let up = project(
            graph,
            weights,
            constants,
            stages.up,
            (scope, CorrectorSite::Up),
            (&normed).into(),
            (node_rows_dim.clone(), width.clone(), mlp.clone()),
        )?;
        let activated = finish(
            graph,
            weights,
            constants,
            stages.activated,
            (scope, CorrectorSite::Up),
            &up,
            None,
            (1, 0.0.into()),
            (node_rows_dim.clone(), mlp.clone()),
        )?;
        let down = project(
            graph,
            weights,
            constants,
            stages.down,
            (scope, CorrectorSite::Down),
            (&activated).into(),
            (node_rows_dim.clone(), mlp.clone(), width.clone()),
        )?;
        stream = finish(
            graph,
            weights,
            constants,
            stages.down_residual,
            (scope, CorrectorSite::Down),
            &down,
            Some(&stream),
            (0, 0.0.into()),
            (node_rows_dim.clone(), width.clone()),
        )?;
    }
    let output_norm = load_weight(graph, weights, draft, corrector_weight(CorrectorWeight::OutputNorm))?;
    let normed = norm(graph, constants, entries.output_norm, &stream, &output_norm, (node_rows, width), scalars.output.f32())?;

    // Each slot's anchor state: the fused feature of its last entry row (the
    // row that selected its anchor), its context projection and the anchor
    // norm.
    let anchor_dims = [
        ("M", path.entry_rows.clone()),
        ("O", slots_dim.clone()),
        ("D", hidden.clone()),
        ("PT", Dim::from(1)),
        ("NM", hidden.clone()),
    ];
    let anchor_rows = graph.input_for(entries.anchor_rows, "out_rows", &anchor_dims)?;
    let fused = graph
        .enqueue(
            entries.anchor_rows,
            &anchor_dims,
            readout_features_rows::WorkflowArgs {
                hidden: (&path.conditioning.reshape(&[path.entry_rows, &one, hidden])).into(),
                norm: path.fusion_norm.into(),
                out_rows: anchor_rows.tensor().into(),
                epsilon,
            },
        )?
        .value;
    let context = project(
        graph,
        weights,
        constants,
        entries.context,
        (draft, CorrectorSite::Context),
        (&fused).into(),
        (slots_dim.clone(), hidden.clone(), width.clone()),
    )?;
    let context = finish(
        graph,
        weights,
        constants,
        entries.context_bias,
        (draft, CorrectorSite::Context),
        &context,
        None,
        (0, 0.0.into()),
        (slots_dim.clone(), width.clone()),
    )?;
    let anchor_norm = load_weight(graph, weights, draft, corrector_weight(CorrectorWeight::AnchorNorm))?;
    let anchor_state =
        norm(graph, constants, entries.anchor_norm, &context, &anchor_norm, (slots, width), scalars.anchor.f32())?;

    // The factored vectors: each node's [x ; a ; x · a] through the factor
    // input, then the unit-length outgoing and incoming heads; the anchor
    // head of each slot's anchor state.
    let joined = graph
        .enqueue(
            entries.factors,
            &[("S", slots_dim.clone()), ("N", nodes_dim.clone()), ("H", width.clone())],
            corrector_factors::WorkflowArgs {
                nodes: (&normed.reshape(&[&slots_dim, &nodes_dim, width])).into(),
                anchor: (&anchor_state).into(),
            },
        )?
        .value;
    let factor_input = project(
        graph,
        weights,
        constants,
        entries.factor_input,
        (draft, CorrectorSite::FactorInput),
        (&joined.reshape(&[&node_rows_dim, &(width * 3)])).into(),
        (node_rows_dim.clone(), width * 3, width.clone()),
    )?;
    let factored = finish(
        graph,
        weights,
        constants,
        entries.factor_activated,
        (draft, CorrectorSite::FactorInput),
        &factor_input,
        None,
        (1, 0.0.into()),
        (node_rows_dim.clone(), width.clone()),
    )?;
    let head = |graph: &mut G,
                weights: &mut Vec<(WeightPort, NativePort)>,
                constants: &mut Vec<GraphConstant>,
                entry: G::Ranged<'a, project_rows::Entry>,
                site: CorrectorSite,
                source: &WorkflowTensor,
                count: &Dim| {
        let projected =
            project(graph, weights, constants, entry, (draft, site), source.into(), (count.clone(), width.clone(), factor.clone()))?;
        finish(
            graph,
            weights,
            constants,
            entries.unit,
            (draft, site),
            &projected,
            None,
            (2, scalars.vector.f32()),
            (count.clone(), factor.clone()),
        )
    };
    let outgoing = head(graph, weights, constants, entries.outgoing, CorrectorSite::Outgoing, &factored, &node_rows_dim)?;
    let incoming = head(graph, weights, constants, entries.incoming, CorrectorSite::Incoming, &factored, &node_rows_dim)?;
    let anchor = head(graph, weights, constants, entries.anchor, CorrectorSite::Anchor, &anchor_state, &slots_dim)?;

    // The greedy walk of each slot's lattice.
    let factor_shape = [&slots_dim, &mask_dim, &top_k_dim, factor];
    let mut selection = path.result.reshape(&[path.proposals, slots, 2]);
    graph.enqueue(
        entries.path,
        &[
            ("S", slots_dim.clone()),
            ("J", mask_dim.clone()),
            ("K", top_k_dim.clone()),
            ("F", factor.clone()),
            ("P", Dim::from(path.proposals)),
        ],
        corrector_path::WorkflowArgs {
            candidates: (&candidates.reshape(&[slots, mask_rows, top_k, 2])).into(),
            incoming: (&incoming.reshape(&factor_shape)).into(),
            outgoing: (&outgoing.reshape(&factor_shape)).into(),
            anchor: (&anchor).into(),
            selection: (&mut selection).into(),
        },
    )?;
    Ok((anchor_rows, landed))
}

type PreparedDraftGraph = DraftGraphParts<NativeGraphPlan>;

use super::native_draft_rnn::{BoundRnnDraft, PreparedRnnDraft};

pub struct PreparedDraftGraphs {
    classes: BTreeMap<DraftGraphClass, PreparedDraftGraph>,
    family: NativeGraphFamily,
    /// The block pass's visible spans.
    segments: u64,
    /// Fixed device conditioning scratch `(element, rows, hidden)` for CUDA
    /// proposing flights so `DraftConditioning::Features` binds one invariant
    /// allocation.
    conditioning_scratch: Option<(Element, u64, u64)>,
    dspark_rnn: Option<PreparedRnnDraft>,
}

pub(crate) struct BoundDraftGraphs {
    prepared: Rc<PreparedDraftGraphs>,
    bound: BTreeMap<DraftGraphClass, BoundNativeGraphPlan>,
    constants: Vec<Tensor>,
    /// Fixed device conditioning scratch on CUDA.
    conditioning_scratch: Option<Tensor>,
    /// The block embedding as the block's tokens gather it.
    embedding: crate::device_table::ResidentTable,
    dspark_rnn: Option<BoundRnnDraft>,
}

impl PreparedDraftGraphs {
    pub fn binding_constant_allocations(&self) -> Result<Vec<u64>, String> {
        if let Some(rnn) = &self.dspark_rnn {
            return Ok(rnn.binding_constant_allocations());
        }
        let mut allocations = crate::programs::native_constants::distinct_storage_allocations(
            self.classes
                .values()
                .flat_map(|graph| graph.constants.iter()),
        )?;
        let scratch = conditioning_scratch_bytes(self.conditioning_scratch)?;
        if scratch > 0 {
            allocations.push(scratch);
        }
        Ok(allocations)
    }

    pub fn binding_constant_bytes(&self) -> Result<u64, String> {
        if let Some(rnn) = &self.dspark_rnn {
            return rnn.binding_constant_bytes();
        }
        let base = distinct_storage_bytes(
            self.classes
                .values()
                .flat_map(|graph| graph.constants.iter()),
        )?;
        let scratch = conditioning_scratch_bytes(self.conditioning_scratch)?;
        base.checked_add(scratch)
            .ok_or_else(|| "draft binding constant charge overflows".to_owned())
    }

    /// Every class's graph, sealed into the layout its topology is certified
    /// into (`certify_draft_family`), so a load holds what its assessment
    /// charged. `landing`: of the block's token table, when it has landing
    /// slots.
    pub(crate) fn prepare(
        target_device: &Device,
        draft: &AttestedDraft,
        landing: Option<&AttestedLanding>,
        load: &ModelLoadPlan,
        plan: &DraftProgramPlan,
        geometry: &DraftGeometry<'_>,
        classes: impl IntoIterator<Item = DraftGraphClass>,
    ) -> Result<Self, SubmitError> {
        let _sizing = super::graph::sizing::SizingScope::enter_with_device(Some(
            *target_device.properties(),
        ));
        let classes = classes.into_iter().collect::<Vec<_>>();
        if is_rnn_dspark(geometry.draft) {
            let max_entry = classes.iter().map(|c| c.entry_rows).max().unwrap_or(1);
            let max_slots = classes.iter().map(|c| c.slots).max().unwrap_or(1);
            let max_proposals = classes.iter().map(|c| c.proposals).max().unwrap_or(1);
            let hidden = geometry.definition.decoder.hidden;
            let budget = super::native_draft_rnn::RnnDraftBudget::of(
                geometry.draft,
                hidden,
                max_entry,
                max_slots,
                max_proposals,
                geometry.segments,
            );
            let family = super::native_target_graph::block_attn_res::minimal_stream_join_family(
                target_device,
                hidden,
            )
            .map_err(invalid)?;
            return Ok(Self {
                classes: BTreeMap::new(),
                family,
                segments: geometry.segments,
                conditioning_scratch: None,
                dspark_rnn: Some(PreparedRnnDraft::new(
                    target_device,
                    geometry.draft.clone(),
                    geometry.definition.decoder.active_vocabulary(),
                    hidden,
                    plan.embedding().rht_mode(),
                    geometry.layers.clone(),
                    budget,
                )),
            });
        }
        let split = DraftSplit::of(target_device.backend(), load, plan, geometry)
            .map_err(|error| invalid(error.to_string()))?;
        let (resources, layouts) = certify_draft_family::<NativeGraphLayout>(&split, &classes)
            .map_err(|error| invalid(error.to_string()))?;
        let numbers = split.numbers();
        let conditioning_scratch = conditioning_scratch_spec(
            split.model.topology.backend,
            split.model.topology.activation,
            numbers.hidden.fixed(),
            &classes,
        );
        let mut prepared = BTreeMap::new();
        for class in classes {
            let class_error =
                |error: GraphError| invalid(format!("draft graph class {class:?}: {error}"));
            let parts = split
                .build(
                    target_device.native_graph_with_layout(&layouts[&class]),
                    DraftGraphEntries::prepared(draft, landing).map_err(class_error)?,
                    &numbers,
                    class,
                )
                .map_err(class_error)?;
            let plan = GraphDraft::seal(parts.plan).map_err(class_error)?;
            prepared.insert(
                class,
                DraftGraphParts {
                    plan,
                    conditioning: parts.conditioning,
                    injection: parts.injection,
                    block: parts.block,
                    constants: parts.constants,
                    weights: parts.weights,
                    banks: parts.banks,
                    parks: parts.parks,
                    step_inputs: parts.step_inputs,
                    output: parts.output,
                },
            );
        }
        let plans = prepared
            .iter()
            .map(|(class, graph)| (class.slots > 0, graph.plan.clone()));
        let family = super::graph::serial_family("drafter", plans, &resources.graphs).map_err(SubmitError::from)?;
        super::graph::assert_storage_eq("drafter", &family, resources.storage);
        Ok(Self {
            classes: prepared,
            family,
            segments: geometry.segments,
            conditioning_scratch,
            dspark_rnn: None,
        })
    }

    pub fn family(&self) -> &NativeGraphFamily {
        &self.family
    }

    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    pub(crate) fn bind_weights(
        self: &Rc<Self>,
        charges: &seismic::Charges,
        resident: &ResidentHead,
        bank: Option<&crate::experts::ExpertBank>,
    ) -> Result<BoundDraftGraphs, SubmitError> {
        if let Some(prepared_rnn) = &self.dspark_rnn {
            let bound_rnn = prepared_rnn.bind(charges, resident)?;
            return Ok(BoundDraftGraphs {
                prepared: self.clone(),
                bound: BTreeMap::new(),
                constants: Vec::new(),
                conditioning_scratch: None,
                embedding: resident.embedding.table().clone(),
                dspark_rnn: Some(bound_rnn),
            });
        }
        let mut uploaded = ConstantTensors::new(charges);
        let mut bound = BTreeMap::new();
        for (class, graph) in &self.classes {
            let constants = graph
                .constants
                .iter()
                .map(|constant| Ok((constant.port(), uploaded.tensor(constant).map_err(SubmitError::execution)?)))
                .collect::<Result<Vec<_>, SubmitError>>()?;
            // Readout-vocabulary weights bind their leading rows.
            let leading = graph
                .block
                .iter()
                .flat_map(|block| {
                    block.leading.iter().map(|(role, port)| {
                        let tensor = resident_draft_weight(resident, *role)?
                            .tensor()
                            .slice_leading(0, block.readout_vocabulary.fixed())
                            .map_err(SubmitError::from)?;
                        Ok((port, tensor))
                    })
                })
                .collect::<Result<Vec<_>, SubmitError>>()?;
            let fixed = graph
                .weights
                .iter()
                .map(|(weight, port)| {
                    let tensor = match (bank, weight.part) {
                        (Some(bank), WeightPart::Values) if bank.holds(weight.role) => {
                            bank.records(weight.role).map_err(invalid)?
                        }
                        (Some(bank), WeightPart::Home) if bank.holds(weight.role) => {
                            bank.home(weight.role).map_err(invalid)?
                        }
                        (Some(bank), WeightPart::Scale) if bank.holds(weight.role) => {
                            bank.expert_scale(weight.role).map_err(invalid)?
                        }
                        (_, part) => {
                            let resident = resident_draft_weight(resident, weight.role)?;
                            part.of(resident).map_err(invalid)?
                        }
                    };
                    Ok((port, tensor))
                })
                .chain(
                    graph
                        .banks
                        .iter()
                        .filter(|(bank_port, _)| {
                            !bank_port.part.placed() && !bank_port.part.windowed()
                        })
                        .map(|(bank_port, port)| {
                            let bank = bank.ok_or_else(|| {
                                invalid(format!(
                                    "draft bank port {bank_port:?} of a load without an expert bank"
                                ))
                            })?;
                            Ok((port, bank.part(bank_port.scope, bank_port.part).map_err(invalid)?))
                        }),
                )
                .chain(constants.iter().map(|(port, tensor)| Ok((*port, tensor))))
                .chain(leading.iter().map(|(port, tensor)| Ok((*port, tensor))))
                .collect::<Result<Vec<_>, SubmitError>>()?;
            bound.insert(*class, graph.plan.bind_static(charges, &fixed).map_err(SubmitError::from)?);
        }
        let conditioning_scratch = if let Some((element, rows, hidden)) = self.conditioning_scratch {
            let bytes = element
                .canonical_byte_len(&[rows, hidden])
                .map_err(|error| invalid(format!("draft conditioning scratch: {error}")))?;
            let bytes_usize = usize::try_from(bytes)
                .map_err(|_| invalid("draft conditioning scratch exceeds usize"))?;
            let zeros = vec![0u8; bytes_usize];
            let tensor =
                Tensor::from_host(charges, element, &[rows, hidden], &zeros).map_err(SubmitError::from)?;
            Some(tensor)
        } else {
            None
        };
        Ok(BoundDraftGraphs {
            prepared: self.clone(),
            bound,
            constants: uploaded.into_tensors(),
            conditioning_scratch,
            embedding: resident.embedding.table().clone(),
            dspark_rnn: None,
        })
    }
}

impl BoundDraftGraphs {
    fn constant_bytes(&self) -> Result<u64, &'static str> {
        if let Some(rnn) = &self.dspark_rnn {
            return rnn.constant_bytes();
        }
        let base = self.constants.iter().try_fold(0u64, |bytes, tensor| {
            bytes
                .checked_add(tensor.storage_bytes())
                .ok_or("draft graph constant charge overflows")
        })?;
        let scratch = self
            .conditioning_scratch
            .as_ref()
            .map_or(0, |tensor| tensor.storage_bytes());
        base.checked_add(scratch)
            .ok_or("draft graph constant charge overflows")
    }

    fn runtime_scratch_bytes(&self) -> u64 {
        self.dspark_rnn
            .as_ref()
            .map_or(0, BoundRnnDraft::runtime_scratch_bytes)
    }

    fn class(
        &self,
        class: DraftGraphClass,
    ) -> Result<(&PreparedDraftGraph, &BoundNativeGraphPlan), SubmitError> {
        let graph = self
            .prepared
            .classes
            .get(&class)
            .ok_or_else(|| invalid(format!("draft graph class {class:?} was not prepared")))?;
        let bound = self
            .bound
            .get(&class)
            .ok_or_else(|| invalid(format!("draft graph class {class:?} was not bound")))?;
        Ok((graph, bound))
    }
}

/// A draft graph's weight: the block's embedding table (the target's or the
/// draft's own), the target's projection as it is stored (packed, or its
/// planes), or a drafter weight.
fn resident_draft_weight(
    resident: &ResidentHead,
    role: WeightRole,
) -> Result<&ResidentWeight, SubmitError> {
    match (role.scope, role.kind) {
        (WeightScope::Target | WeightScope::Draft, WeightKind::Embedding) => {
            Ok(&resident.embedding)
        }
        (WeightScope::Target | WeightScope::Draft, WeightKind::Output) => match &resident.output {
            ResidentOutput::Packed(weight) => Ok(weight),
            ResidentOutput::Progressive(_) => Err(invalid(
                "the draft reads the packed projection of a load that stores its planes",
            )),
        },
        (WeightScope::Target, WeightKind::OutputPlane(plane)) => match &resident.output {
            ResidentOutput::Progressive(planes) => Ok(planes.plane(plane)),
            ResidentOutput::Packed(_) => Err(invalid(
                "the draft reads the planes of a load that stores its packed projection",
            )),
        },
        _ => resident.weights.get(role).map_err(invalid),
    }
}

/// One pass's attention controls for one layer's history domain, padded to
/// `rows` rows and `segments` spans: padding rows attend to nothing and
/// append nowhere. A block pass (`block` is the layer's block attention)
/// reads its history and its slot's block fresh, through the reading row
/// when causal and wholly when bidirectional; the entry pass reads nothing.
struct PassControls {
    coordinates: Vec<u8>,
    visible: Vec<u8>,
    fresh: Vec<u8>,
    destinations: Vec<u8>,
}

/// Fresh rows are contiguous within a slot. Intersect its causal or
/// bidirectional span with the layer's strict-distance window (|q-k| < W).
fn draft_fresh_span(span: [i32; 2], row: usize, window: Option<u64>) -> [i32; 2] {
    let Some(window) = window else { return span };
    let radius = window.saturating_sub(1).min(i32::MAX as u64) as i64;
    let query = row as i64;
    [
        i64::from(span[0]).max(query - radius) as i32,
        i64::from(span[1]).min(query + radius + 1) as i32,
    ]
}

impl PassControls {
    fn new(
        pass: &TargetBatchUpload<'_>,
        domain: usize,
        rows: usize,
        segments: usize,
        block: Option<BlockAttention>,
        window: Option<u64>,
        native_block_size: Option<usize>,
    ) -> Result<Self, SubmitError> {
        let actual = pass.actual_rows;
        if actual > rows {
            return Err(invalid("draft pass has more rows than its graph class"));
        }
        let history = pass
            .histories
            .get(domain)
            .ok_or_else(|| invalid("draft pass lacks a layer's history domain"))?;
        let mut visible = vec![0_i32; rows * segments * 2];
        // Entry rows only append their K/V. Their attention result does not
        // feed the block pass, so scanning the existing history here would
        // repeat a full-context decode for each draft layer.
        if block.is_some() {
            for (row, ranges) in history.visible[..actual].iter().enumerate() {
                let used = ranges
                    .iter()
                    .rposition(|range| range[1] > range[0])
                    .map_or(0, |last| last + 1);
                if used > segments {
                    return Err(invalid(format!(
                        "draft row attends {used} history spans; the draft admits {segments}"
                    )));
                }
                for (span, [start, end]) in ranges[..used].iter().enumerate() {
                    let at = (row * segments + span) * 2;
                    visible[at] = *start;
                    visible[at + 1] = *end;
                }
            }
        }
        let fresh = (0..rows).map(|row| {
            if row >= actual {
                return [0, 0];
            }
            let span = match block {
                Some(BlockAttention::Causal) => history.fresh[row],
                Some(BlockAttention::Bidirectional) => {
                    let [seg_start, seg_end] = pass.segments[pass.row_slots[row] as usize];
                    // Block-causal lookahead tail isolation: rows inside the
                    // native trained block `[0 .. native_block_size)` attend
                    // only within the native block so their outputs remain
                    // bit-for-bit identical; tail rows past `native_block_size`
                    // attend across the entire extended block.
                    match native_block_size {
                        Some(native) if (row as i32 - seg_start) < native as i32 => {
                            [seg_start, seg_end.min(seg_start + native as i32)]
                        }
                        _ => [seg_start, seg_end],
                    }
                }
                None => [0, 0],
            };
            draft_fresh_span(span, row, window)
        });
        Ok(Self {
            coordinates: i32_bytes((0..rows).flat_map(|row| {
                pass.coordinates
                    .get(row)
                    .filter(|_| row < actual)
                    .copied()
                    .unwrap_or([0; 4])
            })),
            visible: i32_bytes(visible),
            fresh: i32_bytes(fresh.flatten()),
            destinations: i32_bytes((0..rows).map(|row| {
                if row < actual {
                    history.destinations[row]
                } else {
                    -1
                }
            })),
        })
    }
}

/// Widen activation rows (bf16 or f16) to F32.
pub(crate) fn widen(bytes: &[u8], dtype: ActivationDType) -> Vec<u8> {
    bytes
        .chunks_exact(2)
        .flat_map(|pair| {
            let bits = u16::from_le_bytes([pair[0], pair[1]]);
            let value = match dtype {
                ActivationDType::BF16 => f32::from_bits(u32::from(bits) << 16),
                ActivationDType::F16 => seismic::f16_to_f32(bits),
            };
            value.to_le_bytes()
        })
        .collect()
}

pub struct NativeDraftProgram {
    definition: ModelDefinition,
    /// Immutable normalized per-layer window bounds, resolved once at load.
    windows: Vec<Option<u64>>,
    graphs: BoundDraftGraphs,
    /// The shared expert bank when draft routed MoE layers are streamed.
    bank: Option<Arc<crate::experts::ExpertBank>>,
    /// What a step binds its tensors through: charges that allocate
    /// nothing, as every storage a step binds is a load's, which formed any
    /// record table it needs (`seismic::NativeGraphBindings::set`).
    unallocating: seismic::Charges,
    waiter: CompletionWaiter,
}

impl NativeDraftProgram {
    pub(crate) fn constant_bytes(&self) -> Result<u64, &'static str> {
        self.graphs.constant_bytes()
    }

    pub(crate) fn runtime_scratch_bytes(&self) -> u64 {
        self.graphs.runtime_scratch_bytes()
    }

    /// `unallocating`: charges of its device that allocate nothing
    /// (`seismic::Charges::none`).
    pub(crate) fn new(
        definition: ModelDefinition,
        graphs: BoundDraftGraphs,
        bank: Option<Arc<crate::experts::ExpertBank>>,
        unallocating: seismic::Charges,
    ) -> Result<Self, SubmitError> {
        let draft = definition
            .draft
            .as_ref()
            .ok_or_else(|| invalid("the draft program's definition has no draft"))?;
        let windows = (0..draft.blocks.len())
            .map(|index| {
                let paired = operators::draft::draft_block(draft, index)
                    .map_err(|error| invalid(error.to_string()))?;
                match paired.mixer {
                    Mixer::Attention(attention) => {
                        Ok(match operators::attention::fresh_rows(attention) {
                            operators::attention::FreshRows::Own(ProjectedSource {
                                domain: TokenDomain::Window { tokens },
                                ..
                            }) => Some(*tokens),
                            _ => None,
                        })
                    }
                    _ => Err(invalid("draft layers attend")),
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let waiter = CompletionWaiter::spawn().map_err(SubmitError::execution)?;
        Ok(Self {
            definition,
            windows,
            graphs,
            bank,
            unallocating,
            waiter,
        })
    }

    /// Execute one Inkling 2 DSpark step on GPU via [`BoundRnnDraft`].
    fn execute_rnn_dspark(
        &self,
        rnn: &BoundRnnDraft,
        core: &HeadLaunchCore,
    ) -> Result<HeadOutput, SubmitError> {
        let slots = if core.batch().chain().next().is_some() {
            row_class(core.batch().actual_slots())
                .ok_or_else(|| invalid("draft slots have no class"))?
        } else {
            0
        };
        rnn.execute(core, &self.graphs.embedding, slots)
    }

    fn queue(
        &self,
        core: &HeadLaunchCore,
        workspace: &mut NativeGraphWorkspaceLease,
        output: &mut NativeGraphOutputLease,
    ) -> Result<(seismic::NativeGraphCompletion, HeadOutput), SubmitError> {
        let decoder = &self.definition.decoder;
        let draft = self
            .definition
            .draft
            .as_ref()
            .ok_or_else(|| invalid("the draft program's definition has no draft"))?;
        let batch = core.batch();
        let entry = batch.upload();
        let block = batch.chain().next();
        let steps = batch.steps();
        let actual_slots = batch.actual_slots();
        let (slots, shaped) = match &block {
            Some(block) => (
                row_class(actual_slots).ok_or_else(|| invalid("draft slots have no class"))?,
                block.shaping[..block.select_rows.len()].iter().any(shapes),
            ),
            None => (0, false),
        };
        let crate::HeadState::Owned {
            advances,
            conditioning,
            windowed,
        } = core.state()
        else {
            return Err(invalid("draft batch has no state advance"));
        };
        let use_conditioning_scratch = block.is_some()
            && matches!(
                conditioning,
                crate::HeadConditioning::Features { previous: None, .. }
            )
            && self
                .graphs
                .conditioning_scratch
                .as_ref()
                .is_some_and(|scratch| entry.actual_rows as u64 <= scratch.extents()[0]);
        let entry_rows = if block.is_some()
            && slots == 1
            && self.graphs.conditioning_scratch.is_some()
        {
            let pinned = self
                .graphs
                .conditioning_scratch
                .as_ref()
                .expect("conditioning scratch verified above")
                .extents()[0] as usize;
            let pinned_class = DraftGraphClass {
                entry_rows: pinned as u64,
                slots: slots as u64,
                proposals: steps as u64,
                shaped,
                windowed: true,
                device: matches!(conditioning, crate::HeadConditioning::Features { .. }),
            };
            if pinned >= entry.class.rows() && self.graphs.bound.contains_key(&pinned_class) {
                pinned
            } else {
                entry.class.rows()
            }
        } else {
            entry.class.rows()
        };
        let class = DraftGraphClass {
            entry_rows: entry_rows as u64,
            slots: slots as u64,
            proposals: steps as u64,
            shaped,
            windowed: block.is_some() || *windowed,
            device: matches!(
                conditioning,
                crate::HeadConditioning::Features { .. }
            ),
        };
        let (graph, bound) = self.graphs.class(class)?;
        let planes = advances
            .first()
            .ok_or_else(|| invalid("draft batch has no state advance"))?
            .bindings()
            .history;
        // Every pass binds each layer's planes, in plane-descriptor order.
        let mut bindings = bound.bindings();
        let mut layer_domains = Vec::with_capacity(draft.blocks.len());
        for layer in 0..draft.blocks.len() {
            let layer_ref = LayerRef::Head(layer as u32);
            let layer_planes = planes
                .iter()
                .filter(|plane| plane.layer == layer_ref)
                .collect::<Vec<_>>();
            let domain = layer_planes
                .first()
                .ok_or_else(|| invalid("a draft layer has no history plane"))?
                .domain
                .0;
            layer_domains.push(domain);
            // Injection and block passes share the same history plane ports per
            // layer when both exist, so binding the first present pass binds
            // every consumer in the layer without duplicate ports.
            let ports = graph.injection[layer]
                .as_ref()
                .or_else(|| graph.block.as_ref().map(|block| &block.layers[layer]));
            if let Some(ports) = ports {
                if ports.planes.len() != layer_planes.len() {
                    return Err(invalid(
                        "draft history planes differ from the attention entry",
                    ));
                }
                for (port, plane) in ports.planes.iter().zip(&layer_planes) {
                    bindings.set(&self.unallocating, port, &plane.buffer).map_err(SubmitError::from)?;
                }
            }
        }
        let mut active = workspace.slot_mut().activate(&graph.plan).map_err(SubmitError::from)?;
        let mut conditioning_copy: Option<(&Tensor, &Tensor, u64)> = None;
        match (&graph.conditioning, conditioning) {
            // Host rows in entry-row order, widened to F32 and padded.
            (DraftConditioning::Rows(port), crate::HeadConditioning::Rows(rows)) => {
                let mut conditioning = Vec::new();
                for rows in rows {
                    conditioning.extend(widen(rows.bytes(), decoder.activation_dtype));
                }
                let row_bytes = decoder.hidden as usize * 4;
                if conditioning.len() != entry.actual_rows * row_bytes {
                    return Err(invalid(
                        "draft conditioning bytes differ from the entry rows",
                    ));
                }
                conditioning.resize(entry_rows * row_bytes, 0);
                active.write_input(port, &conditioning).map_err(SubmitError::from)?;
            }
            // The target features' leading class rows; rows past the entry
            // rows condition padding rows, whose injection writes nothing.
            (
                DraftConditioning::Features(port),
                crate::HeadConditioning::Features {
                    current: features,
                    previous: None,
                },
            ) => {
                if use_conditioning_scratch {
                    let scratch = self
                        .graphs
                        .conditioning_scratch
                        .as_ref()
                        .expect("conditioning scratch verified above");
                    let copy_bytes = scratch
                        .element()
                        .canonical_byte_len(&[entry.actual_rows as u64, decoder.hidden])
                        .map_err(|error| invalid(format!("draft conditioning copy size: {error}")))?;
                    if copy_bytes > 0 {
                        conditioning_copy = Some((features.tensor(), scratch, copy_bytes));
                    }
                    let pinned_features = scratch
                        .slice_leading(0, entry_rows as u64)
                        .map_err(|error| invalid(format!("draft conditioning scratch: {error}")))?;
                    bindings
                        .set(&self.unallocating, port, &pinned_features)
                        .map_err(SubmitError::from)?;
                } else {
                    let features = features
                        .tensor()
                        .slice_leading(0, entry_rows as u64)
                        .map_err(|error| invalid(format!("draft conditioning features: {error}")))?;
                    bindings.set(&self.unallocating, port, &features).map_err(SubmitError::from)?;
                }
            }
            _ => return Err(invalid("draft conditioning differs from its graph class")),
        }
        for (ports, &domain) in graph.injection.iter().zip(&layer_domains) {
            let Some(ports) = ports else { continue };
            let controls = PassControls::new(&entry, domain, entry_rows, 1, None, None, None)?;
            write_controls(&mut active, &ports.controls, &controls)?;
        }
        if let (Some(ports), Some(block)) = (&graph.block, &block) {
            let block_rows = slots * draft.block_rows(steps as u64) as usize;
            let segments = self.graphs.prepared.segments as usize;
            // The block's tokens gather by table row: of a streamed table,
            // by the slots their rows are brought to. Padding rows past the
            // block's name no row (-1) and read zeros.
            let tokens = (0..block_rows)
                .map(|row| {
                    block
                        .tokens
                        .get(row)
                        .copied()
                        .filter(|_| row < block.actual_rows)
                        .unwrap_or(-1)
                })
                .collect::<Vec<_>>();
            let rows = self.graphs.embedding.indices(&tokens).map_err(invalid)?;
            active
                .write_input(
                    &ports.tokens,
                    &i32_bytes(rows.iter().flat_map(|row| [*row, 0])),
                )
                .map_err(SubmitError::from)?;
            let native_block_size = usize::try_from(draft.block_size).ok();
            for (index, ((layer, &domain), &attention)) in ports
                .layers
                .iter()
                .zip(&layer_domains)
                .zip(&draft.block_attention)
                .enumerate()
            {
                let controls = PassControls::new(
                    block,
                    domain,
                    block_rows,
                    segments,
                    Some(attention),
                    self.windows[index],
                    native_block_size,
                )?;
                write_controls(&mut active, &layer.controls, &controls)?;
            }
            // Proposal k of slot s: graph row k · slots + s, packed
            // selection s · steps + k; padding slots repeat selection 0.
            let packed = |step: usize, slot: usize| {
                if slot < actual_slots {
                    slot * steps + step
                } else {
                    0
                }
            };
            let slot_rows = draft.block_rows(steps as u64);
            let rows = match &ports.method {
                // A corrector projects every mask row of every slot,
                // slot-major.
                MethodPorts::LiLiCorr { .. } => (0..slots as u64)
                    .flat_map(|slot| {
                        (0..draft.max_proposals())
                            .map(move |mask| slot * slot_rows + draft.proposal_row(mask))
                    })
                    .map(|row| i32::try_from(row).map_err(|_| invalid("draft row exceeds i32")))
                    .collect::<Result<Vec<i32>, SubmitError>>()?,
                MethodPorts::DFlash { .. }
                | MethodPorts::DSpark { .. }
                | MethodPorts::DFlash2 { .. } => (0..steps)
                    .flat_map(|step| (0..slots).map(move |slot| (step, slot)))
                    .map(|(step, slot)| {
                        let index = packed(step, slot);
                        let output = *block
                            .select_rows
                            .get(index)
                            .ok_or_else(|| invalid("draft selection is absent"))?;
                        block
                            .out_rows
                            .get(output as usize)
                            .copied()
                            .ok_or_else(|| invalid("draft selection has no block row"))
                    })
                    .collect::<Result<Vec<i32>, SubmitError>>()?,
            };
            active
                .write_input(&ports.head_rows, &i32_bytes(rows))
                .map_err(SubmitError::from)?;
            let write_anchors = |active: &mut seismic::NativeGraphFamilyActive<'_>,
                                 anchors: &NativePort|
             -> Result<(), SubmitError> {
                let anchors_of = (0..slots).flat_map(|slot| {
                    let row = slot * draft.block_rows(steps as u64) as usize;
                    [
                        block
                            .tokens
                            .get(row)
                            .copied()
                            .filter(|_| slot < actual_slots)
                            .unwrap_or(-1),
                        0,
                    ]
                });
                active
                    .write_input(anchors, &i32_bytes(anchors_of))
                    .map_err(SubmitError::from)
            };
            let words = ports.readout_vocabulary.fixed().div_ceil(32) as usize;
            match &ports.method {
                MethodPorts::DFlash { selection, .. } => {
                    let order = (0..steps)
                        .flat_map(|step| (0..slots).map(move |slot| (step, slot)))
                        .map(|(step, slot)| packed(step, slot))
                        .collect::<Vec<_>>();
                    write_selection_rows(block, &mut active, selection, &order, words)?;
                }
                MethodPorts::DSpark { selections, anchors, .. } => {
                    for (step, selection) in selections.iter().enumerate() {
                        let order = (0..slots)
                            .map(|slot| packed(step, slot))
                            .collect::<Vec<_>>();
                        write_selection_rows(block, &mut active, selection, &order, words)?;
                    }
                    write_anchors(&mut active, anchors)?;
                }
                MethodPorts::DFlash2 { anchors } => {
                    write_anchors(&mut active, anchors)?;
                }
                MethodPorts::LiLiCorr { anchor_rows, .. } => {
                    // Each slot's last entry row, whose conditioning selected its
                    // anchor; padding slots read row 0.
                    let mut last = vec![0_i32; slots];
                    for (row, &slot) in entry.row_slots[..entry.actual_rows].iter().enumerate() {
                        let slot = usize::try_from(slot)
                            .map_err(|_| invalid("draft entry row has no slot"))?;
                        *last
                            .get_mut(slot)
                            .ok_or_else(|| invalid("draft entry row's slot exceeds the class"))? =
                            i32::try_from(row).map_err(|_| invalid("draft entry row exceeds i32"))?;
                    }
                    active
                        .write_input(anchor_rows, &i32_bytes(last))
                        .map_err(SubmitError::from)?;
                }
            }
        }
        // A corrector's candidates are table rows the device selects, a
        // landed read of a table with landing slots.
        let landed = graph
            .block
            .as_ref()
            .and_then(|block| block.method.landed())
            .map(|ports| ports.queue(&self.graphs.embedding, &self.unallocating, &mut bindings))
            .transpose()
            .map_err(invalid)?;
        let expert_step = if !graph.banks.is_empty() || !graph.parks.is_empty() {
            let bank = self
                .bank
                .as_ref()
                .ok_or_else(|| invalid("banked draft graph without an expert bank"))?;
            let (steps, _, _) = bank
                .begin(
                    crate::programs::Chain::one(()),
                    |_| crate::experts::StepRoute::DraftDecode,
                    |_| crate::operation::LaunchWork::Generation,
                )
                .map_err(|(error, _)| invalid(error))?;
            let (((), step), _) = steps.split_first();
            let bind_result: Result<(), SubmitError> = (|| {
                if let Some(inputs) = &graph.step_inputs {
                    let bytes: Vec<u8> = magnitude_kernels::step_words_for(step.sequence(), 0, entry.actual_rows as u32)
                        .iter()
                        .flat_map(|word| word.to_le_bytes())
                        .collect();
                    active.write_input(&inputs.sequence, &bytes).map_err(SubmitError::from)?;
                }
                for (bank_port, port) in graph.banks.iter().filter(|(b, _)| b.part.placed()) {
                    let words = bank
                        .placed(bank_port.scope, bank_port.part, 0)
                        .map_err(invalid)?;
                    bindings.set(&self.unallocating, port, &words).map_err(SubmitError::from)?;
                }
                for &(_, port) in &graph.parks {
                    bindings
                        .set_park(port, bank.parks().timeline())
                        .map_err(SubmitError::from)?;
                }
                Ok(())
            })();
            if let Err(error) = bind_result {
                let _ = step.refuse();
                return Err(error);
            }
            Some((Arc::clone(bank), step))
        } else {
            None
        };
        let active_output = match output
            .activate(&graph.plan)
            .map_err(SubmitError::Invariant)
        {
            Ok(active_output) => active_output,
            Err(error) => {
                if let Some((_, step)) = expert_step {
                    let _ = step.refuse();
                }
                return Err(error);
            }
        };
        let step_ref = expert_step
            .as_ref()
            .map(|(bank, step)| (Arc::clone(bank), step.sequence()));
        let mut registered = Ok(());
        let (active_output, completion) = match active_output.run(|outputs| {
            let ready = active.attach(bindings, outputs)?;
            if step_ref.is_some() || conditioning_copy.is_some() {
                let mut seq = self
                    .unallocating
                    .device()
                    .native_sequence(NativeQueue::Compute);
                if let Some((source, destination, bytes)) = conditioning_copy.take() {
                    seq.copy_device(source, destination, bytes)?;
                }
                let graph_outputs = ready.queue(&mut seq)?;
                if let Some((bank, sequence)) = &step_ref {
                    registered = register_draft_parks(bank, *sequence, &graph.parks, &graph_outputs);
                }
                let completion = seq.submit()?;
                Ok((graph_outputs, completion))
            } else {
                ready.submit()
            }
        }) {
            Ok(result) => result,
            Err(error) => {
                if let Some((_, step)) = expert_step {
                    let _ = step.refuse();
                }
                return Err(SubmitError::from(error));
            }
        };
        if let Err(error) = registered {
            let _ = completion.wait();
            if let Some((_, step)) = expert_step {
                let _ = step.refuse();
            }
            return Err(invalid(error));
        }
        let owner = active_output.publish();
        let selections = (steps > 0)
            .then(|| {
                let block = graph
                    .block
                    .as_ref()
                    .ok_or_else(|| invalid("a drafting draft graph has no block"))?;
                Ok::<_, SubmitError>(HeadSelections {
                    tokens: owner
                        .tensor(&graph.output)
                        .ok_or_else(|| invalid("draft graph omitted its selections"))?,
                    confidence: block
                        .method
                        .confidence()
                        .map(|confidence| {
                            owner
                                .tensor(confidence)
                                .ok_or_else(|| invalid("draft graph omitted its confidence"))
                        })
                        .transpose()?,
                })
            })
            .transpose()?;
        Ok((
            completion,
            HeadOutput {
                selected: selections.map_or(HeadSelected::Causal, HeadSelected::Proposals),
                landed_reads: landed.into_iter().map(SelectedRead::submitted).collect(),
                expert_steps: expert_step.into_iter().map(|(_, step)| step).collect(),
            },
        ))
    }
}

fn register_draft_parks(
    bank: &crate::experts::ExpertBank,
    sequence: u64,
    parks: &[(GraphTimeline, NativeTimelinePort<seismic::timeline::Parks>)],
    outputs: &seismic::NativeGraphOutputs,
) -> Result<(), String> {
    for &(node, port) in parks {
        let Some(value) = outputs.park(port) else {
            continue;
        };
        match node {
            GraphTimeline::Park(GraphPark { scope, kind }) => {
                let site = crate::experts::ParkSite {
                    layer: bank.streamed_layer(scope)?,
                    kind,
                };
                bank.parks().register(value, sequence, site);
            }
            GraphTimeline::Publish(scope) => {
                bank.parks()
                    .publish(value, bank.streamed_layer(scope)?, sequence);
            }
        }
    }
    Ok(())
}

fn write_controls(
    active: &mut seismic::NativeGraphFamilyActive<'_>,
    ports: &AttentionControlPorts,
    controls: &PassControls,
) -> Result<(), SubmitError> {
    active
        .write_input(&ports.coordinates, &controls.coordinates)
        .map_err(SubmitError::from)?;
    if let Some(read) = &ports.read {
        active
            .write_input(&read.visible, &controls.visible)
            .map_err(SubmitError::from)?;
        active
            .write_input(&read.fresh, &controls.fresh)
            .map_err(SubmitError::from)?;
    }
    active
        .write_input(&ports.destinations, &controls.destinations)
        .map_err(SubmitError::from)
}

impl HeadProgram for NativeDraftProgram {
    type Submission =
        DeviceSubmission<HeadLaunchCore, NativeGraphWorkspaceLease, HeadOutput>;

    fn submit(
        &mut self,
        mut launch: ValidatedHeadLaunch,
    ) -> Result<Self::Submission, (SubmitError, ValidatedHeadLaunch)> {
        if let Some(rnn) = &self.graphs.dspark_rnn {
            let outcome = {
                let (core, _, _) = launch.execution_parts_mut();
                self.execute_rnn_dspark(rnn, core)
            };
            let output = match outcome {
                Ok(out) => out,
                Err(error) => return Err((error, launch)),
            };
            let (core, workspace, _) = launch.into_submission_parts();
            return Ok(DeviceSubmission::new(
                self.waiter.completion(Vec::new()),
                core,
                workspace,
                output,
            ));
        }
        let queued = {
            let (core, workspace, output) = launch.execution_parts_mut();
            self.queue(core, workspace, output)
        };
        let (completion, output) = match queued {
            Ok(queued) => queued,
            Err(error) => return Err((error, launch)),
        };
        let (core, workspace, _) = launch.into_submission_parts();
        Ok(DeviceSubmission::new(
            self.waiter.completion(vec![completion]),
            core,
            workspace,
            output,
        ))
    }
}

#[cfg(test)]
mod window_tests {
    use super::draft_fresh_span;

    #[test]
    fn fresh_windows_clip_both_sides_without_crossing_slots() {
        for start in [0, 9] {
            for width in [1, 2, 4, 32] {
                for row in start..start + 8 {
                    for causal in [false, true] {
                        let end = if causal { row + 1 } else { start + 8 };
                        let span = draft_fresh_span([start as i32, end as i32], row, Some(width));
                        for key in 0usize..24 {
                            let expected =
                                key >= start && key < end && row.abs_diff(key) < width as usize;
                            assert_eq!(key as i32 >= span[0] && (key as i32) < span[1], expected);
                        }
                    }
                }
            }
        }
        assert_eq!(draft_fresh_span([9, 17], 12, None), [9, 17]);
    }
}

#[cfg(test)]
mod composition_tests {
    use super::*;

    fn multi_layer_dflash_fixture(layers: usize) -> (ModelDefinition, magnitude_artifacts::PackageManifest) {
        use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
        use magnitude_artifacts::{ArtifactIdentity, ComponentFile, ComponentManifest};
        use magnitude_family_contracts::{
            FeedForwardUp, HeadNorm, HistoryRows, InputNorm, Operator, OutputProjection,
            QueryProjection, RowProducer, ValueSource,
        };
        let (mut definition, mut manifest) = crate::planning::fixtures::separate_draft_fixture(false);
        let template = definition.draft.as_ref().unwrap().blocks[0].clone();
        let rename_block = |layer: usize| {
            let mut block = template.clone();
            let prefix = |name: &mut String| *name = format!("d{layer}_{name}");
            for sublayer in &mut block.sublayers {
                if let InputNorm::Rms(norm) = &mut sublayer.input {
                    prefix(&mut norm.weight.name);
                }
                match &mut sublayer.op {
                    Operator::Attention(attn) => {
                        if let QueryProjection::Full(w) = &mut attn.query {
                            prefix(&mut w.name);
                        }
                        if let HeadNorm::Rms(n) = &mut attn.query_norm {
                            prefix(&mut n.weight.name);
                        }
                        for source in &mut attn.history {
                            if let HistoryRows::Own(RowProducer::Projected(p)) = &mut source.rows {
                                prefix(&mut p.key.name);
                                if let ValueSource::Projected(v) = &mut p.value {
                                    prefix(&mut v.name);
                                }
                                if let HeadNorm::Rms(n) = &mut p.key_norm {
                                    prefix(&mut n.weight.name);
                                }
                            }
                        }
                        if let OutputProjection::Full(w) = &mut attn.output {
                            prefix(&mut w.name);
                        }
                    }
                    Operator::DenseFfn(dense) => {
                        if let FeedForwardUp::Gated { gate, up, .. } = &mut dense.up {
                            prefix(&mut gate.name);
                            prefix(&mut up.name);
                        }
                        prefix(&mut dense.down.name);
                    }
                    _ => unreachable!("fixture block has attention and dense sublayers"),
                }
            }
            block
        };
        let draft = definition.draft.as_mut().unwrap();
        draft.blocks = (0..layers).map(rename_block).collect();
        draft.block_attention = vec![BlockAttention::Bidirectional; layers];
        draft.block_size = 8;
        definition.validate().unwrap();

        let draft = definition.draft.as_ref().unwrap();
        let mut offset = 0u64;
        let tensors = crate::operators::draft::fusion_weights(draft)
            .into_iter()
            .chain(crate::operators::draft::draft_weights(draft).unwrap())
            .map(|(_, descriptor)| {
                let nbytes = descriptor.shape.iter().product::<u64>() * 2;
                let tensor = TensorDescriptor {
                    name: descriptor.name.clone(),
                    shape: descriptor.shape.clone(),
                    encoding: Encoding::F16,
                    offset,
                    nbytes,
                };
                offset += nbytes;
                tensor
            })
            .collect();
        manifest.draft = Some(ComponentManifest {
            files: vec![ComponentFile {
                path: "draft-5layer-fixture.gguf".into(),
                size: offset,
            }],
            identity: ArtifactIdentity([11; 32]),
            tensors,
        });
        (definition, manifest)
    }

    fn multi_layer_dflash2_fixture(
        layers: usize,
    ) -> (ModelDefinition, magnitude_artifacts::PackageManifest) {
        use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
        use magnitude_artifacts::{ArtifactIdentity, ComponentFile, ComponentManifest};
        use magnitude_family_contracts::{
            AttentionGate, BlockConvolutions, CandidateSelector, DynamicConvolution,
            FeedForwardUp, HeadNorm, HistoryRows, InputNorm, LayerConvolutions, Operator,
            OutputProjection, QueryProjection, RowProducer, ValueSource, WeightDescriptor,
        };
        let (mut definition, mut manifest) = crate::planning::fixtures::separate_draft_fixture(false);
        let hidden = definition.decoder.hidden;
        let vocabulary = definition.decoder.active_vocabulary();
        let template = definition.draft.as_ref().unwrap().blocks[0].clone();
        let rename_block = |layer: usize| {
            let mut block = template.clone();
            let prefix = |name: &mut String| *name = format!("d2_{layer}_{name}");
            for sublayer in &mut block.sublayers {
                if let InputNorm::Rms(norm) = &mut sublayer.input {
                    prefix(&mut norm.weight.name);
                }
                match &mut sublayer.op {
                    Operator::Attention(attn) => {
                        attn.gate = AttentionGate::None;
                        let q_rows = attn.heads * attn.width;
                        attn.query = QueryProjection::Full(WeightDescriptor::stored(
                            format!("d2_{layer}_q"),
                            &[q_rows, hidden],
                        ));
                        if let HeadNorm::Rms(n) = &mut attn.query_norm {
                            prefix(&mut n.weight.name);
                        }
                        for source in &mut attn.history {
                            if let HistoryRows::Own(RowProducer::Projected(p)) = &mut source.rows {
                                prefix(&mut p.key.name);
                                if let ValueSource::Projected(v) = &mut p.value {
                                    prefix(&mut v.name);
                                }
                                if let HeadNorm::Rms(n) = &mut p.key_norm {
                                    prefix(&mut n.weight.name);
                                }
                            }
                        }
                        if let OutputProjection::Full(w) = &mut attn.output {
                            prefix(&mut w.name);
                        }
                    }
                    Operator::DenseFfn(dense) => {
                        if let FeedForwardUp::Gated { gate, up, .. } = &mut dense.up {
                            prefix(&mut gate.name);
                            prefix(&mut up.name);
                        }
                        prefix(&mut dense.down.name);
                    }
                    _ => unreachable!("fixture block has attention and dense sublayers"),
                }
            }
            block
        };
        const CONV_KERNEL: u64 = 4;
        const CONV_GROUP: u64 = 16;
        let conv_coeffs = 2 * CONV_KERNEL * (hidden / CONV_GROUP);
        let conv_layers = (0..layers)
            .map(|layer| LayerConvolutions {
                attention: DynamicConvolution {
                    base: WeightDescriptor::stored(
                        format!("d2_{layer}_attn_conv_base"),
                        &[2, CONV_KERNEL, hidden],
                    ),
                    projection: WeightDescriptor::stored(
                        format!("d2_{layer}_attn_conv_proj"),
                        &[conv_coeffs, hidden],
                    ),
                },
                feed_forward: DynamicConvolution {
                    base: WeightDescriptor::stored(
                        format!("d2_{layer}_ffn_conv_base"),
                        &[2, CONV_KERNEL, hidden],
                    ),
                    projection: WeightDescriptor::stored(
                        format!("d2_{layer}_ffn_conv_proj"),
                        &[conv_coeffs, hidden],
                    ),
                },
            })
            .collect();
        const SELECTOR_RANK: u64 = 64;
        const SELECTOR_TOP_K: u64 = 8;
        let draft = definition.draft.as_mut().unwrap();
        draft.blocks = (0..layers).map(rename_block).collect();
        draft.block_attention = vec![BlockAttention::Bidirectional; layers];
        draft.block_size = 16;
        draft.convolutions = Some(BlockConvolutions {
            kernel: CONV_KERNEL,
            group: CONV_GROUP,
            layers: conv_layers,
        });
        draft.method = DraftMethod::DFlash2 {
            selector: CandidateSelector {
                rank: SELECTOR_RANK,
                top_k: SELECTOR_TOP_K,
                softcap_mode: SelectorSoftcapMode::BeforeCorrection,
                hidden: WeightDescriptor::stored("d2_sel_hidden", &[SELECTOR_RANK, hidden]),
                predecessor: WeightDescriptor::stored(
                    "d2_sel_pred",
                    &[vocabulary, SELECTOR_RANK],
                ),
                successor: WeightDescriptor::stored(
                    "d2_sel_succ",
                    &[vocabulary, SELECTOR_RANK],
                ),
            },
        };
        definition.validate().unwrap();

        let draft = definition.draft.as_ref().unwrap();
        let mut offset = 0u64;
        let tensors = crate::operators::draft::fusion_weights(draft)
            .into_iter()
            .chain(crate::operators::draft::draft_weights(draft).unwrap())
            .map(|(_, descriptor)| {
                let nbytes = descriptor.shape.iter().product::<u64>() * 2;
                let tensor = TensorDescriptor {
                    name: descriptor.name.clone(),
                    shape: descriptor.shape.clone(),
                    encoding: Encoding::F16,
                    offset,
                    nbytes,
                };
                offset += nbytes;
                tensor
            })
            .collect();
        manifest.draft = Some(ComponentManifest {
            files: vec![ComponentFile {
                path: "draft-dflash2-5layer-fixture.gguf".into(),
                size: offset,
            }],
            identity: ArtifactIdentity([12; 32]),
            tensors,
        });
        (definition, manifest)
    }

    fn setup_draft_fixture(
        definition: &ModelDefinition,
        manifest: &magnitude_artifacts::PackageManifest,
        proposals: u8,
    ) -> (ModelLoadPlan, crate::StateResourcePlan, Vec<DraftGraphClass>) {
        let method = crate::PlannedMethod::DFlash {
            proposals,
            widths: crate::DraftWidths::Adaptive,
        };
        let limits = ResourceLimits {
            max_launch_rows: 256,
            max_prefill_rows: 256,
            max_launch_slots: 16,
            max_selected_rows: 16,
            max_drafting_slots: 16,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let load = ModelLoadPlan::derive(
            manifest,
            definition,
            crate::ComponentSelection {
                head: true,
                vision: false,
            },
            seismic::Layout::Rows16,
            method,
            limits,
        )
        .unwrap();
        let state = crate::ResourcePlanner::state_plan(
            definition,
            &load,
            method,
            magnitude_state::KvCodec::Dense,
            limits,
            crate::ResourceCapacity {
                domain_bytes: 512 * 1024 * 1024,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        let classes = draft_graph_classes(
            limits,
            method.draft_rows(),
            &method.block_widths(),
            definition.draft.as_ref().unwrap(),
            false,
        )
        .unwrap();
        (load, state, classes)
    }

    fn assert_composition_matches_unrolled(
        definition: &ModelDefinition,
        manifest: &magnitude_artifacts::PackageManifest,
        proposals: u8,
    ) {
        let (load, state, classes) = setup_draft_fixture(definition, manifest, proposals);
        let plan = load
            .program_plan(definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        let draft_plan = plan.draft().unwrap();
        let geometry = DraftGeometry::new(definition, state.head_state().unwrap()).unwrap();
        assert!(classes
            .iter()
            .any(|c| c.proposals == u64::from(proposals) && c.shaped));
        assert!(classes
            .iter()
            .any(|c| c.proposals == u64::from(proposals) && !c.shaped));
        assert!(classes.iter().any(|c| c.slots == 0 && c.device));

        let split = DraftSplit::of(BackendName::Cpu, &load, draft_plan, &geometry).unwrap();
        let (composed_resources, composed_kernels, _census) =
            DraftFamilyComposition::evaluate(&split, &classes).unwrap();

        let (unrolled_resources, unrolled_outlines) =
            certify_draft_family::<SizingOutline>(&split, &classes).unwrap();
        let mut unrolled_kernels = std::collections::HashSet::new();
        for outline in unrolled_outlines.values() {
            unrolled_kernels.extend(outline.kernels().iter().cloned());
        }

        assert_eq!(composed_resources.storage, unrolled_resources.storage);
        assert_eq!(composed_resources.host_heap, unrolled_resources.host_heap);
        assert_eq!(
            composed_resources.binding_constant_bytes,
            unrolled_resources.binding_constant_bytes
        );
        assert_eq!(composed_resources.graphs, unrolled_resources.graphs);
        assert_eq!(composed_kernels, unrolled_kernels);

        // Independent equality witness: real sealed NativeGraphLayouts.
        let (laid_resources, _) =
            certify_draft_family::<NativeGraphLayout>(&split, &classes).unwrap();
        assert_eq!(composed_resources, laid_resources);
    }

    #[test]
    fn draft_family_composition_matches_unrolled_bit_for_bit() {
        let (definition, manifest) = multi_layer_dflash_fixture(5);
        assert_composition_matches_unrolled(&definition, &manifest, 7);
    }

    fn deepseek41_dspark_fixture(
        layers: usize,
    ) -> (ModelDefinition, magnitude_artifacts::PackageManifest) {
        deepseek41_dspark_fixture_with_experts(layers, 4)
    }

    fn deepseek41_dspark_fixture_with_experts(
        layers: usize,
        experts: u64,
    ) -> (ModelDefinition, magnitude_artifacts::PackageManifest) {
        use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
        use magnitude_artifacts::{
            ArtifactIdentity, ComponentFile, ComponentManifest, PackageIdentity, PackageManifest,
            TokenId,
        };
        use magnitude_family_contracts::{
            ActivationDType, ActivationFunction, Attention, AttentionGate, Block, BlockAttention,
            BlockElement, BlockLayout, BlockRounding, BlockScale, ConfidenceHead, Decoder,
            DraftDefinition, DraftEmbedding, DraftMethod, EmbeddingScale, EntryForm, ExitForm,
            ExitNorm, ExitSite, ExpertSelection, FamilyId, FeedForwardUp, GluLimit, HeadNorm,
            HistoryRows, HistorySource, HyperConnectionExit, HyperConnectionInput,
            HyperConnectionMixing, HyperConnectionWeights, HyperConnections, InputNorm,
            InputSemantics, MarkovHead, MediaRowAttention, Operator, OutputForm, OutputProjection,
            OutputRotary, ProjectedRows, QueryKeys, QueryProjection, ResidualForm, RmsNorm, Rotary,
            RotaryLayout, RotaryPair, RotaryPairing, RotaryPlacement, RouteNormalization,
            RoutedFfn, Router,
            RouterInput, RowProducer, RowRounding, ScoreFunction, SharedExpert, SharedExpertGate,
            SinkhornInput, SinkhornSite, Sublayer, SublayerIndex, TapPoint, TokenDomain,
            ValueNorm, ValueSource, WeightDescriptor,
        };

        let hidden = 256u64;
        let vocab = 256u64;
        let heads = 4u64;
        let width = 256u64;
        let q_rank = 256u64;
        let groups = 2u64;
        let o_rank = 128u64;
        let streams = 4u64;
        let mixes = (2 + streams) * streams;
        let selected = 2u64;
        let inter = 256u64;
        let markov_rank = 256u64;
        let cols = (heads * width) / groups;
        let ranks = groups * o_rank;
        let eps = 1e-6f64;

        let rms = |name: String, dim: u64| RmsNorm {
            weight: WeightDescriptor::stored(name, &[dim]),
            epsilon: eps,
        };
        let rotary = Rotary::Table {
            pairs: vec![
                RotaryPair {
                    frequency: 1.0,
                    amplitude: 1.0,
                };
                16
            ],
            layout: RotaryLayout {
                pairs: RotaryPairing::Adjacent,
                placement: RotaryPlacement::Trailing,
            },
            divisors: None,
            output: OutputRotary::Inverse,
        };
        let window_rounding = RowRounding::Block(BlockRounding {
            element: BlockElement::E4M3,
            block: 32,
            scale: BlockScale::Ue8m0,
            amax_floor: 1e-4,
        });
        let make_block = |prefix: &str, media_bias: bool| -> Block {
            let site = |kind: &str, norm_name: &str| {
                InputNorm::HyperConnectionMix(HyperConnectionInput {
                    site: HyperConnectionWeights::Sinkhorn(SinkhornSite {
                        function: WeightDescriptor::stored(
                            format!("{prefix}hc_{kind}_fn.weight"),
                            &[mixes, streams * hidden],
                        ),
                        base: WeightDescriptor::stored(
                            format!("{prefix}hc_{kind}_base.weight"),
                            &[mixes],
                        ),
                        scale: WeightDescriptor::stored(
                            format!("{prefix}hc_{kind}_scale.weight"),
                            &[3],
                        ),
                    }),
                    norm: Some(rms(format!("{prefix}{norm_name}.weight"), hidden)),
                })
            };
            let attention = Attention {
                heads,
                kv_heads: 1,
                width,
                query: QueryProjection::LowRank {
                    down: WeightDescriptor::stored(
                        format!("{prefix}attn_q_a.weight"),
                        &[q_rank, hidden],
                    ),
                    norm: rms(format!("{prefix}attn_q_a_norm.weight"), q_rank),
                    up: WeightDescriptor::stored(
                        format!("{prefix}attn_q_b.weight"),
                        &[heads * width, q_rank],
                    ),
                },
                query_keys: QueryKeys::Direct,
                gate: AttentionGate::None,
                query_norm: HeadNorm::None,
                history: vec![HistorySource::visible(HistoryRows::Own(
                    RowProducer::Projected(ProjectedRows {
                        key: WeightDescriptor::stored(
                            format!("{prefix}attn_kv.weight"),
                            &[width, hidden],
                        ),
                        value: ValueSource::StoredKey,
                        key_conv: None,
                        value_conv: None,
                        key_norm: HeadNorm::Rms(rms(format!("{prefix}attn_kv_a_norm.weight"), width)),
                        value_norm: ValueNorm::None,
                        domain: TokenDomain::Window { tokens: 128 },
                        rounding: window_rounding,
                    }),
                ))],
                rotary: rotary.clone(),
                relative_bias: None,
                log_scale: None,
                scale: (width as f64).powf(-0.5),
                media_rows: MediaRowAttention::Causal,
                sinks: magnitude_family_contracts::AttentionSinks::Static(
                    WeightDescriptor::stored(format!("{prefix}attn_sinks.weight"), &[heads]),
                ),
                output: OutputProjection::GroupedLowRank {
                    groups,
                    rank: o_rank,
                    a: WeightDescriptor::stored(
                        format!("{prefix}attn_output_a.weight"),
                        &[ranks, cols],
                    ),
                    b: WeightDescriptor::stored(
                        format!("{prefix}attn_output_b.weight"),
                        &[hidden, ranks],
                    ),
                },
            };
            let limit = Some(GluLimit::new(7.0).unwrap());
            let routed = RoutedFfn {
                experts,
                selected,
                intermediate: inter,
                routed_input: None,
                router: Router {
                    weight: WeightDescriptor::stored(
                        format!("{prefix}ffn_gate_inp.weight"),
                        &[experts, hidden],
                    ),
                    input: RouterInput::Operator,
                    score: ScoreFunction::SqrtSoftplus,
                    selection: ExpertSelection::TopK {
                        bias: Some(WeightDescriptor::stored(
                            format!("{prefix}exp_probs_b.bias"),
                            &[experts],
                        )),
                        bias_space: magnitude_family_contracts::RouterBiasSpace::Score,
                    },
                    media_bias: media_bias.then(|| {
                        WeightDescriptor::stored(
                            format!("{prefix}exp_probs_b_vl.bias"),
                            &[experts],
                        )
                    }),
                    normalization: RouteNormalization::SumPlusEpsilon(1e-20),
                    scale: 1.0,
                },
                expert_up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit,
                    gate: WeightDescriptor::stored(
                        format!("{prefix}ffn_gate_exps.weight"),
                        &[experts, inter, hidden],
                    ),
                    up: WeightDescriptor::stored(
                        format!("{prefix}ffn_up_exps.weight"),
                        &[experts, inter, hidden],
                    ),
                },
                expert_down: WeightDescriptor::stored(
                    format!("{prefix}ffn_down_exps.weight"),
                    &[experts, hidden, inter],
                ),
                expert_scale: None,
                expert_output_norm: None,
                input_basis: None,
                latent: None,
                shared: Some(SharedExpert {
                    intermediate: inter,
                    up: FeedForwardUp::Gated {
                        activation: ActivationFunction::Silu,
                        limit,
                        gate: WeightDescriptor::stored(
                            format!("{prefix}ffn_gate_shexp.weight"),
                            &[inter, hidden],
                        ),
                        up: WeightDescriptor::stored(
                            format!("{prefix}ffn_up_shexp.weight"),
                            &[inter, hidden],
                        ),
                    },
                    down: WeightDescriptor::stored(
                        format!("{prefix}ffn_down_shexp.weight"),
                        &[hidden, inter],
                    ),
                    gate: SharedExpertGate::None,
                    output_norm: None,
                    input_basis: None,
                }),
            };
            Block {
                sublayers: vec![
                    Sublayer {
                        input: site("attn", "attn_norm"),
                        op: Operator::Attention(Box::new(attention)),
                        post_conv: None,
                        output: OutputForm::Scatter,
                    },
                    Sublayer {
                        input: site("ffn", "ffn_norm"),
                        op: Operator::RoutedFfn(Box::new(routed)),
                        post_conv: None,
                        output: OutputForm::Scatter,
                    },
                ],
                transition: None,
            }
        };

        let residual = ResidualForm::HyperConnections(HyperConnections {
            streams,
            mixing: HyperConnectionMixing::Sinkhorn {
                iterations: 20,
                epsilon: eps,
                norm_epsilon: eps,
                input: SinkhornInput::PreviousSite,
            },
        });
        let target_blocks = (0..2)
            .map(|i| make_block(&format!("blk.{i}."), true))
            .collect();
        let draft_blocks = (0..layers)
            .map(|i| make_block(&format!("dspark.blk.{i}."), false))
            .collect();
        let definition = ModelDefinition {
            family: FamilyId("deepseek41".into()),
            artifact_identity: PackageIdentity {
                target: ArtifactIdentity([41; 32]),
                projector: None,
            },
            inputs: InputSemantics { coordinate_axes: 1 },
            decoder: Decoder {
                activation_dtype: ActivationDType::BF16,
                hidden,
                vocabulary: vocab,
                context_limit: 4096,
                residual: residual.clone(),
                entry: EntryForm {
                    embedding: WeightDescriptor::stored("token_embd.weight", &[vocab, hidden]),
                    scale: EmbeddingScale::Unit,
                    norm: None,
                    per_layer: None,
                },
                blocks: target_blocks,
                exit: ExitForm {
                    norm: ExitNorm::HyperConnectionHead(HyperConnectionExit {
                        site: ExitSite::PreviousSite,
                        norm: Some(rms("output_norm.weight".into(), hidden)),
                    }),
                    output: WeightDescriptor::stored("output.weight", &[vocab, hidden]),
                    unpadded_vocabulary: None,
                    softcap: None,
                },
                input_basis: None,
            },
            head: None,
            vision: None,
            draft: Some(DraftDefinition {
                method: DraftMethod::DSpark {
                    markov: MarkovHead::Bilinear {
                        rank: markov_rank,
                        embedding: WeightDescriptor::stored(
                            "markov_w1.weight",
                            &[vocab, markov_rank],
                        ),
                        projection: WeightDescriptor::stored(
                            "markov_w2.weight",
                            &[vocab, markov_rank],
                        ),
                    },
                    confidence: Some(ConfidenceHead {
                        weight: WeightDescriptor::stored(
                            "conf_proj.weight",
                            &[hidden + markov_rank],
                        ),
                        bias: None,
                    }),
                },
                taps: vec![TapPoint::Sublayer(SublayerIndex {
                    block: 1,
                    sublayer: 0,
                })],
                fusion: magnitude_family_contracts::DraftFusion::Linear {
                    projection: WeightDescriptor::stored("fc.weight", &[hidden, hidden]),
                    norm: rms("enc.output_norm.weight".into(), hidden),
                },
                embedding: DraftEmbedding::Target,
                output: None,
                embedding_scale: 1.0,
                residual,
                blocks: draft_blocks,
                context_projections: None,
                block_attention: vec![BlockAttention::Bidirectional; layers],
                convolutions: None,
                output_norm: rms("draft_output_norm.weight".into(), hidden),
                logit_softcap: None,
                block_size: 6,
                mask: magnitude_family_contracts::DraftMask::Token(TokenId(42)),
                layout: BlockLayout::AnchorFirst,
                input_basis: None,
            }),
        };
        definition.validate().unwrap();
        crate::operators::draft::admit(&definition).unwrap();

        let make_manifest = |weights: Vec<(WeightRole, &WeightDescriptor)>,
                             path: &str,
                             id: u8|
         -> ComponentManifest {
            let mut offset = 0u64;
            let tensors = weights
                .into_iter()
                .map(|(_, d)| {
                    let encoding = if d.name.contains("_exps.") {
                        Encoding::Mxfp4
                    } else if d.name.contains("hc_")
                        || d.name.contains("norm")
                        || d.name.contains("sinks")
                        || d.name.contains("gate_inp")
                        || d.name.contains("probs_b")
                    {
                        Encoding::F32
                    } else {
                        Encoding::BF16
                    };
                    let elems: u64 = d.shape.iter().product();
                    let nbytes = match encoding {
                        Encoding::F32 => elems * 4,
                        Encoding::BF16 => elems * 2,
                        Encoding::Mxfp4 => (elems / 32) * 17,
                        _ => unreachable!(),
                    };
                    let tensor = TensorDescriptor {
                        name: d.name.clone(),
                        shape: d.shape.clone(),
                        encoding,
                        offset,
                        nbytes,
                    };
                    offset += nbytes;
                    tensor
                })
                .collect();
            ComponentManifest {
                files: vec![ComponentFile {
                    path: path.into(),
                    size: offset,
                }],
                identity: ArtifactIdentity([id; 32]),
                tensors,
            }
        };

        let mut target_weights = vec![
            (
                WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::Embedding,
                },
                &definition.decoder.entry.embedding,
            ),
            (
                WeightRole {
                    scope: WeightScope::Target,
                    kind: WeightKind::Output,
                },
                &definition.decoder.exit.output,
            ),
        ];
        target_weights.extend(crate::operators::exit_weights(&definition.decoder));
        target_weights.extend(crate::operators::decoder_weights(&definition.decoder));
        let draft = definition.draft.as_ref().unwrap();
        let draft_weights: Vec<_> = crate::operators::draft::fusion_weights(draft)
            .into_iter()
            .chain(crate::operators::draft::draft_weights(draft).unwrap())
            .collect();
        let manifest = PackageManifest {
            identity: definition.artifact_identity.clone(),
            target: make_manifest(target_weights, "deepseek41-target.gguf", 41),
            projector: None,
            draft: Some(make_manifest(draft_weights, "deepseek41-dspark.gguf", 42)),
        };
        (definition, manifest)
    }

    #[test]
    fn dflash2_family_composition_matches_unrolled_bit_for_bit() {
        let (definition, manifest) = multi_layer_dflash2_fixture(5);
        assert_composition_matches_unrolled(&definition, &manifest, 15);
    }

    #[test]
    fn deepseek41_dspark_family_composition_matches_unrolled_bit_for_bit() {
        let (definition, manifest) = deepseek41_dspark_fixture(3);
        let (load, state, classes) = setup_draft_fixture(&definition, &manifest, 6);
        let plan = load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        assert_eq!(plan.target().taps().unwrap().streams, Some(4));
        let draft_plan = plan.draft().unwrap();
        let streams = draft_plan.streams().expect("DSpark draft has Sinkhorn streams");
        assert_eq!(streams.streams, 4);
        assert!(draft_plan
            .blocks()
            .iter()
            .all(|b| matches!(b.feed_forward, crate::FeedForwardProgramSlot::GeneralRouted(_))));

        // Certify tapped 4-stream Sinkhorn target graphs (exercising `tap_streams`
        // with `stream_collapse` P=0) and DSpark draft graphs on both CPU and CUDA.
        let limits = ResourceLimits {
            max_launch_rows: 256,
            max_prefill_rows: 256,
            max_launch_slots: 16,
            max_selected_rows: 16,
            max_drafting_slots: 16,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        for backend in [
            BackendName::Cpu,
            BackendName::Cuda,
            BackendName::Metal,
            BackendName::Vulkan,
        ] {
            crate::programs::native_target_graph::checked_target_family(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| panic!("tapped 4-stream target failed on {backend:?}: {e}"));
            let geometry = DraftGeometry::new(&definition, state.head_state().unwrap()).unwrap();
            let split = DraftSplit::of(backend, &load, draft_plan, &geometry).unwrap();
            DraftFamilyComposition::evaluate(&split, &classes)
                .unwrap_or_else(|e| panic!("DSpark draft failed on {backend:?}: {e}"));
        }

        assert_composition_matches_unrolled(&definition, &manifest, 6);
    }

    #[test]
    fn low_rank_streams_tapped_target_skips_stream_collapse_and_certifies_all_backends() {
        use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
        use magnitude_artifacts::{ArtifactIdentity, ComponentFile, ComponentManifest, PackageManifest};
        use magnitude_family_contracts::{
            BlockAttention, BlockLayout, DraftDefinition, DraftEmbedding, DraftMethod,
            ResidualForm, RmsNorm, SublayerIndex, TapPoint, TokenId, WeightDescriptor, WeightKind,
            WeightRole, WeightScope,
        };

        // Start from the low-rank gated hyper-connection fixture (Qwen4-style 4 streams)
        // and duplicate its block into a 2-block target with entry + exit taps.
        let mut definition = crate::planning::fixtures::hyper_connection_fixture_definition();
        let hidden = definition.decoder.hidden;
        let vocab = definition.decoder.active_vocabulary();
        let mut block1 = definition.decoder.blocks[0].clone();
        // Give block 1 distinct tensor names so the manifest has no duplicate names.
        for sublayer in &mut block1.sublayers {
            if let magnitude_family_contracts::InputNorm::HyperConnectionMix(hc) = &mut sublayer.input {
                if let magnitude_family_contracts::HyperConnectionWeights::LowRankGated(site) = &mut hc.site {
                    site.norm.weight.name = format!("b1_{}", site.norm.weight.name);
                    site.down.name = format!("b1_{}", site.down.name);
                    site.up.name = format!("b1_{}", site.up.name);
                    if let Some(inject) = &mut site.inject {
                        inject.name = format!("b1_{}", inject.name);
                    }
                }
            }
            if let magnitude_family_contracts::Operator::Attention(attn) = &mut sublayer.op {
                if let magnitude_family_contracts::QueryProjection::Full(w) = &mut attn.query {
                    w.name = format!("b1_{}", w.name);
                }
                if let magnitude_family_contracts::HeadNorm::Rms(n) = &mut attn.query_norm {
                    n.weight.name = format!("b1_{}", n.weight.name);
                }
                for source in &mut attn.history {
                    if let magnitude_family_contracts::HistoryRows::Own(
                        magnitude_family_contracts::RowProducer::Projected(p),
                    ) = &mut source.rows
                    {
                        p.key.name = format!("b1_{}", p.key.name);
                        if let magnitude_family_contracts::ValueSource::Projected(v) = &mut p.value {
                            v.name = format!("b1_{}", v.name);
                        }
                        if let magnitude_family_contracts::HeadNorm::Rms(n) = &mut p.key_norm {
                            n.weight.name = format!("b1_{}", n.weight.name);
                        }
                    }
                }
                if let magnitude_family_contracts::OutputProjection::Full(w) = &mut attn.output {
                    w.name = format!("b1_{}", w.name);
                }
            }
        }
        definition.decoder.blocks.push(block1);

        let (draft_ref, _) = multi_layer_dflash2_fixture(1);
        let mut draft_block = draft_ref.draft.as_ref().unwrap().blocks[0].clone();
        // Resize the single-layer draft fixture block to match the hyper-connection hidden width.
        let mut draft_def = DraftDefinition {
            method: DraftMethod::DFlash,
            taps: vec![
                TapPoint::Sublayer(SublayerIndex { block: 1, sublayer: 0 }),
                TapPoint::Exit,
            ],
            fusion: magnitude_family_contracts::DraftFusion::Linear {
                projection: WeightDescriptor::stored("fc.weight", &[hidden, 2 * hidden]),
                norm: RmsNorm {
                    weight: WeightDescriptor::stored("enc.output_norm.weight", &[hidden]),
                    epsilon: 1e-6,
                },
            },
            embedding: DraftEmbedding::Target,
            output: None,
            embedding_scale: 1.0,
            residual: ResidualForm::Single,
            blocks: Vec::new(),
            context_projections: None,
            block_attention: vec![BlockAttention::Causal],
            convolutions: None,
            output_norm: RmsNorm {
                weight: WeightDescriptor::stored("draft_output_norm.weight", &[hidden]),
                epsilon: 1e-6,
            },
            logit_softcap: None,
            block_size: 8,
            mask: magnitude_family_contracts::DraftMask::Token(TokenId(vocab as u32 - 1)),
            layout: BlockLayout::MaskSlots,
            input_basis: None,
        };
        if let magnitude_family_contracts::InputNorm::Rms(n) = &mut draft_block.sublayers[0].input {
            n.weight = WeightDescriptor::stored("draft_b0_attn_norm", &[hidden]);
        }
        if let magnitude_family_contracts::Operator::Attention(attn) = &mut draft_block.sublayers[0].op {
            let q_rows = attn.heads * attn.width;
            let kv_rows = attn.kv_heads * attn.width;
            attn.query = magnitude_family_contracts::QueryProjection::Full(
                WeightDescriptor::stored("draft_b0_q", &[q_rows, hidden]),
            );
            for source in &mut attn.history {
                if let magnitude_family_contracts::HistoryRows::Own(
                    magnitude_family_contracts::RowProducer::Projected(p),
                ) = &mut source.rows
                {
                    p.key = WeightDescriptor::stored("draft_b0_k", &[kv_rows, hidden]);
                    p.value = magnitude_family_contracts::ValueSource::Projected(
                        WeightDescriptor::stored("draft_b0_v", &[kv_rows, hidden]),
                    );
                }
            }
            attn.output = magnitude_family_contracts::OutputProjection::Full(
                WeightDescriptor::stored("draft_b0_o", &[hidden, q_rows]),
            );
        }
        if let magnitude_family_contracts::InputNorm::Rms(n) = &mut draft_block.sublayers[1].input {
            n.weight = WeightDescriptor::stored("draft_b0_ffn_norm", &[hidden]);
        }
        if let magnitude_family_contracts::Operator::DenseFfn(ffn) = &mut draft_block.sublayers[1].op {
            let inter = ffn.intermediate;
            if let magnitude_family_contracts::FeedForwardUp::Gated { gate, up, .. } = &mut ffn.up {
                *gate = WeightDescriptor::stored("draft_b0_gate", &[inter, hidden]);
                *up = WeightDescriptor::stored("draft_b0_up", &[inter, hidden]);
            }
            ffn.down = WeightDescriptor::stored("draft_b0_down", &[hidden, inter]);
        }
        draft_def.blocks.push(draft_block);
        definition.draft = Some(draft_def);
        definition.validate().unwrap();
        crate::operators::draft::admit(&definition).unwrap();

        let make_manifest = |weights: Vec<(WeightRole, &WeightDescriptor)>,
                             path: &str,
                             id: u8|
         -> ComponentManifest {
            let mut offset = 0u64;
            let mut seen = std::collections::HashSet::new();
            let tensors = weights
                .into_iter()
                .filter(|(_, d)| seen.insert(d.name.clone()))
                .map(|(_, d)| {
                    let encoding = Encoding::F16;
                    let nbytes = d.shape.iter().product::<u64>() * 2;
                    let tensor = TensorDescriptor {
                        name: d.name.clone(),
                        shape: d.shape.clone(),
                        encoding,
                        offset,
                        nbytes,
                    };
                    offset += nbytes;
                    tensor
                })
                .collect();
            ComponentManifest {
                files: vec![ComponentFile { path: path.into(), size: offset }],
                identity: ArtifactIdentity([id; 32]),
                tensors,
            }
        };

        let mut target_weights = vec![
            (
                WeightRole { scope: WeightScope::Target, kind: WeightKind::Embedding },
                &definition.decoder.entry.embedding,
            ),
            (
                WeightRole { scope: WeightScope::Target, kind: WeightKind::Output },
                &definition.decoder.exit.output,
            ),
        ];
        target_weights.extend(crate::operators::exit_weights(&definition.decoder));
        target_weights.extend(crate::operators::decoder_weights(&definition.decoder));
        let draft = definition.draft.as_ref().unwrap();
        let draft_weights: Vec<_> = crate::operators::draft::fusion_weights(draft)
            .into_iter()
            .chain(crate::operators::draft::draft_weights(draft).unwrap())
            .collect();
        let manifest = PackageManifest {
            identity: definition.artifact_identity.clone(),
            target: make_manifest(target_weights, "qwen4-target.gguf", 51),
            projector: None,
            draft: Some(make_manifest(draft_weights, "qwen4-dflash.gguf", 52)),
        };

        let (load, state, _) = setup_draft_fixture(&definition, &manifest, 8);
        let plan = load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        // Low-rank gated hyper-connections tap each sublayer's mixed `[M, H]` input
        // directly without `stream_collapse` (`P = 0`).
        assert_eq!(plan.target().taps().unwrap().streams, None);

        let limits = ResourceLimits {
            max_launch_rows: 256,
            max_prefill_rows: 256,
            max_launch_slots: 16,
            max_selected_rows: 16,
            max_drafting_slots: 16,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        for backend in [
            BackendName::Cpu,
            BackendName::Cuda,
            BackendName::Metal,
            BackendName::Vulkan,
        ] {
            crate::programs::native_target_graph::checked_target_family(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| panic!("tapped 4-stream low-rank target failed on {backend:?}: {e}"));
        }
    }

    #[test]
    fn deepseek41_dspark_banked_streams_draft_experts_with_per_layer_vram_slots_and_full_host_tier() {
        let (definition, manifest) = deepseek41_dspark_fixture_with_experts(3, 32);
        let (resident_load, state, _) = setup_draft_fixture(&definition, &manifest, 6);
        let resident_head_bytes = resident_load.weight_demands().unwrap()[1].device;

        let substrate = crate::planning::BankSubstrate::new(
            BackendName::Cuda,
            seismic::NativeAllocations::EXACT,
            crate::planning::HostTier::Linked,
        );
        let banked_load = resident_load
            .clone()
            .with_expert_bank(
                &definition,
                24,
                None,
                1,
                crate::planning::FlightDepth::SERIAL,
                substrate,
            )
            .expect("streamed DeepSeek + DSpark banks both target and draft routed layers");

        let bank = banked_load.expert_bank().expect("banked load has an expert bank");
        let draft_layers: Vec<(usize, &crate::planning::BankLayer)> = bank
            .layers()
            .iter()
            .enumerate()
            .filter(|(_, layer)| layer.is_draft())
            .collect();
        let target_layers: Vec<(usize, &crate::planning::BankLayer)> = bank
            .layers()
            .iter()
            .enumerate()
            .filter(|(_, layer)| !layer.is_draft())
            .collect();
        assert_eq!(draft_layers.len(), 3, "all 3 DSpark routed MoE layers are banked");
        assert!(!target_layers.is_empty());

        // Draft layers sit in their own dedicated BankGroup (isolated VRAM LRU).
        let target_group = target_layers[0].1.group;
        let draft_group = draft_layers[0].1.group;
        assert_ne!(target_group, draft_group);
        assert!(draft_layers.iter().all(|(_, layer)| layer.group == draft_group));

        // Under the unified marginal-value residency allocator, every single
        // step `s -> s + 1` in `0..max_slots()` is smooth (adds 1 slot to one
        // group), reaches whole at `max_slots()`, and disjointly sizes host
        // tier records to `E - V` (plus landing reserve / lent).
        assert_eq!(bank.max_slots(), 32 + 32, "2 groups of 32 experts -> 64 total steps");
        for s in 0..bank.max_slots() {
            let t_delta = bank.group_vram_slots(target_group, s + 1) - bank.group_vram_slots(target_group, s);
            let d_delta = bank.group_vram_slots(draft_group, s + 1) - bank.group_vram_slots(draft_group, s);
            assert_eq!(t_delta + d_delta, 1, "each step advances exactly one group by 1 slot");
        }
        assert!(bank.whole_at(bank.max_slots()), "bank must reach whole at max_slots");
        let draft_vram = bank.group_vram_slots(draft_group, bank.slots);
        let draft_rem = 32 - draft_vram;
        assert!(
            bank.host_records(draft_group, 32) >= 3 * draft_rem,
            "all remaining 3×{draft_rem} non-VRAM draft experts must be backed in pinned Host RAM"
        );

        // First draft layer sets its own step word.
        let first_draft_idx = draft_layers[0].0;
        assert!(bank.sets_step(first_draft_idx));

        // Every draft expert stack in head_weights is Holding::Banked with source_bytes = 0.
        let head_weights = banked_load.head().expect("head weights present");
        let banked_draft_stacks: Vec<_> = head_weights
            .iter()
            .filter(|w| {
                matches!(w.role.scope, WeightScope::DraftSublayer(_))
                    && matches!(
                        w.role.kind,
                        WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown
                    )
            })
            .collect();
        assert_eq!(banked_draft_stacks.len(), 3 * 3);
        for weight in &banked_draft_stacks {
            assert!(weight.banked().is_some(), "{:?} must be Holding::Banked", weight.role);
            assert_eq!(weight.source_bytes, 0, "{:?} must have source_bytes = 0", weight.role);
        }
        let banked_head_bytes = banked_load.weight_demands().unwrap()[1].device;
        assert!(
            banked_head_bytes < resident_head_bytes,
            "head_weights VRAM demand must drop when DSpark experts are banked ({banked_head_bytes} vs {resident_head_bytes})"
        );

        // Program plan and draft graph certification succeed with LayerBank::Streamed.
        let plan = banked_load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        let draft_plan = plan.draft().unwrap();
        assert!(
            draft_plan.blocks().iter().all(|block| block.bank().is_some()),
            "every banked DSpark block carries a DraftBlockBinding::bank()"
        );
        let geometry = DraftGeometry::new(&definition, state.head_state().unwrap()).unwrap();
        let split = DraftSplit::of(BackendName::Cuda, &banked_load, draft_plan, &geometry).unwrap();
        let method = crate::PlannedMethod::DFlash {
            proposals: 6,
            widths: crate::DraftWidths::Adaptive,
        };
        let limits = ResourceLimits {
            max_launch_rows: 256,
            max_prefill_rows: 256,
            max_launch_slots: 16,
            max_selected_rows: 16,
            max_drafting_slots: 16,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let banked_classes = draft_graph_classes(
            limits,
            method.draft_rows(),
            &method.block_widths(),
            definition.draft.as_ref().unwrap(),
            draft_plan.has_bank(),
        )
        .unwrap();
        assert!(
            banked_classes.iter().any(|c| c.slots > 0),
            "banked DSpark admits decode-sized drafting classes"
        );
        DraftFamilyComposition::evaluate(&split, &banked_classes)
            .expect("banked DSpark draft graphs certify cleanly");

        // Unbanking restores all draft expert stacks to Holding::Whole.
        let unbanked = banked_load.unbanked();
        assert!(unbanked.expert_bank().is_none());
        for weight in unbanked.head().unwrap().iter().filter(|w| {
            matches!(w.role.scope, WeightScope::DraftSublayer(_))
                && matches!(
                    w.role.kind,
                    WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown
                )
        }) {
            assert!(weight.banked().is_none());
            assert!(weight.source_bytes > 0);
        }
    }

    #[test]
    fn deepseek41_dspark_resident_keeps_draft_experts_held_in_vram() {
        let (definition, manifest) = deepseek41_dspark_fixture_with_experts(3, 32);
        let (load, _, _) = setup_draft_fixture(&definition, &manifest, 6);
        assert!(load.expert_bank().is_none());
        for weight in load.head().unwrap().iter().filter(|w| {
            matches!(w.role.scope, WeightScope::DraftSublayer(_))
                && matches!(
                    w.role.kind,
                    WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown
                )
        }) {
            assert!(weight.banked().is_none(), "resident load keeps draft experts Held");
            assert!(weight.source_bytes > 0);
        }
        let plan = load
            .program_plan(&definition, magnitude_state::KvCodec::Dense)
            .unwrap();
        assert!(
            plan.draft()
                .unwrap()
                .blocks()
                .iter()
                .all(|block| block.bank().is_none()),
            "resident load leaves DraftBlockBinding::bank() as None"
        );
    }

    #[test]
    fn draft_admits_launch_matches_draft_graph_classes_for_banked_dspark_and_wide_unbanked() {
        let (definition, _manifest) = deepseek41_dspark_fixture_with_experts(3, 32);
        let draft = definition.draft.as_ref().unwrap();
        assert_eq!(draft.block_rows(5), 5, "DSpark block_rows(5) == 5");

        // Exact #488 reproduction: banked DSpark with proposals = 5, VERIFY_ROWS = 16.
        let banked_limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 4,
            max_selected_rows: 16,
            max_drafting_slots: 4,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let method = crate::PlannedMethod::DFlash {
            proposals: 5,
            widths: crate::DraftWidths::Adaptive,
        };
        assert_eq!(draft_block_row_bound(banked_limits, true), Some(16));
        assert!(draft_admits_launch(banked_limits, method.draft_rows(), draft, true, 1, 1, 5));
        assert!(draft_admits_launch(banked_limits, method.draft_rows(), draft, true, 2, 2, 5));
        assert!(
            !draft_admits_launch(banked_limits, method.draft_rows(), draft, true, 3, 3, 5),
            "row_class(3) = 4, 4 * 5 = 20 > VERIFY_ROWS (16) must be rejected"
        );
        assert!(
            !draft_admits_launch(banked_limits, method.draft_rows(), draft, true, 4, 4, 5),
            "row_class(4) = 4, 4 * 5 = 20 > VERIFY_ROWS (16) must be rejected"
        );

        let banked_classes = draft_graph_classes(
            banked_limits,
            method.draft_rows(),
            &method.block_widths(),
            draft,
            true,
        )
        .unwrap();
        let banked_set: std::collections::BTreeSet<_> = banked_classes.iter().copied().collect();
        let widths: Vec<usize> = std::iter::once(0usize)
            .chain(method.block_widths().into_iter().map(usize::from))
            .collect();
        for actual_slots in 1..=6 {
            for entry_tokens in [1, 2, 3, 4, 6, 8, 12, 16, 17, 64, 512, 513] {
                for &proposals in &widths {
                    let admitted = draft_admits_launch(
                        banked_limits,
                        method.draft_rows(),
                        draft,
                        true,
                        actual_slots,
                        entry_tokens,
                        proposals,
                    );
                    let within_raw = actual_slots <= banked_limits.max_launch_slots
                        && entry_tokens <= banked_limits.max_launch_rows
                        && (proposals == 0 || actual_slots <= banked_limits.max_drafting_slots);
                    let has_class = within_raw
                        && row_class(entry_tokens).is_some_and(|entry_rows| {
                            let slots = if proposals == 0 {
                                0
                            } else {
                                row_class(actual_slots).unwrap() as u64
                            };
                            banked_set.contains(&DraftGraphClass {
                                entry_rows: entry_rows as u64,
                                slots,
                                proposals: proposals as u64,
                                shaped: false,
                                windowed: true,
                                device: false,
                            })
                        });
                    assert_eq!(
                        admitted, has_class,
                        "banked divergence at slots={actual_slots}, entry={entry_tokens}, proposals={proposals}"
                    );
                }
            }
        }

        // Sibling 1: unbanked wide-block draft where slots * block_rows(proposals) > max_launch_rows.
        let wide_limits = ResourceLimits {
            max_launch_rows: 16,
            max_prefill_rows: 16,
            max_launch_slots: 8,
            max_selected_rows: 8,
            max_drafting_slots: 8,
            ..banked_limits
        };
        assert_eq!(draft_block_row_bound(wide_limits, false), Some(16));
        assert!(draft_admits_launch(wide_limits, 5, draft, false, 2, 2, 5));
        assert!(!draft_admits_launch(wide_limits, 5, draft, false, 3, 3, 5));
        // Sibling 3: injection-only exceeding max_launch_rows or max_launch_slots.
        assert!(draft_admits_launch(wide_limits, 5, draft, false, 8, 16, 0));
        assert!(!draft_admits_launch(wide_limits, 5, draft, false, 8, 17, 0));
        assert!(!draft_admits_launch(wide_limits, 5, draft, false, 9, 9, 0));
    }

    #[test]
    fn elastic_dflash2_rht256_and_in_place_shortlist_certifies_all_backends() {
        use magnitude_artifacts::gguf::{Encoding, TensorDescriptor};
        use magnitude_artifacts::{ArtifactIdentity, ComponentFile, ComponentManifest};
        use magnitude_family_contracts::{
            AttentionGate, BlockConvolutions, BlockLayout, CandidateSelector, DraftDefinition,
            DraftEmbedding, DraftFusion, DraftMask, DynamicConvolution, FeedForwardUp, HeadNorm,
            HistoryRows, InputBasis, InputNorm, LayerConvolutions, Operator, OutputProjection,
            QueryProjection, ResidualForm, RmsNorm, RowProducer, TapPoint, TokenId, ValueSource,
            WeightDescriptor,
        };

        // Qwen4-35B-A3B-DFlash2-EQ4 / EQ6 geometry scaled down to minimal
        // 256-aligned dimensions with V >= MIN_VOCABULARY (4096) so the
        // zero-VRAM in-place Elastic Chunk-0 shortlist activates on Target::Output.
        const HIDDEN: u64 = 256;
        const INTER: u64 = 512;
        const VOCAB: u64 = crate::shortlist::MIN_VOCABULARY;
        const HEADS: u64 = 4;
        const KV_HEADS: u64 = 2;
        const HEAD_DIM: u64 = 64;
        const CONV_KERNEL: u64 = 2;
        const CONV_GROUP: u64 = 16;
        const SELECTOR_RANK: u64 = 64;
        const SELECTOR_TOP_K: u64 = 16;

        let mut definition = crate::planning::fixtures::fixture_definition_of(HIDDEN);
        definition.decoder.vocabulary = VOCAB;
        definition.decoder.entry.embedding = WeightDescriptor::stored("emb", &[VOCAB, HIDDEN]);
        definition.decoder.exit.output = WeightDescriptor::stored("out", &[VOCAB, HIDDEN]);
        let mut target_block = definition.decoder.blocks[0].clone();
        for sublayer in &mut target_block.sublayers {
            match &mut sublayer.op {
                Operator::Attention(attn) => {
                    attn.heads = HEADS;
                    attn.kv_heads = KV_HEADS;
                    attn.width = HEAD_DIM;
                    attn.gate = AttentionGate::None;
                    attn.query = QueryProjection::Full(WeightDescriptor::stored(
                        "q",
                        &[HEADS * HEAD_DIM, HIDDEN],
                    ));
                    for source in &mut attn.history {
                        if let HistoryRows::Own(RowProducer::Projected(p)) = &mut source.rows {
                            p.key = WeightDescriptor::stored("k", &[KV_HEADS * HEAD_DIM, HIDDEN]);
                            p.value = ValueSource::Projected(WeightDescriptor::stored(
                                "v",
                                &[KV_HEADS * HEAD_DIM, HIDDEN],
                            ));
                        }
                    }
                    attn.output = OutputProjection::Full(WeightDescriptor::stored(
                        "o",
                        &[HIDDEN, HEADS * HEAD_DIM],
                    ));
                }
                Operator::DenseFfn(dense) => {
                    dense.intermediate = INTER;
                    dense.up = FeedForwardUp::Gated {
                        gate: WeightDescriptor::stored("gate", &[INTER, HIDDEN]),
                        up: WeightDescriptor::stored("up", &[INTER, HIDDEN]),
                        activation: magnitude_family_contracts::ActivationFunction::Silu,
                        limit: None,
                    };
                    dense.down = WeightDescriptor::stored("down", &[HIDDEN, INTER]);
                }
                _ => unreachable!(),
            }
        }
        definition.decoder.blocks = vec![target_block.clone()];
        let norm = |name: &str| RmsNorm {
            weight: WeightDescriptor::stored(name, &[HIDDEN]),
            epsilon: 1e-6,
        };
        let rename_draft_block = |layer: usize| {
            let mut block = target_block.clone();
            let prefix = |name: &mut String| *name = format!("d2_{layer}_{name}");
            for sublayer in &mut block.sublayers {
                if let InputNorm::Rms(n) = &mut sublayer.input {
                    prefix(&mut n.weight.name);
                }
                match &mut sublayer.op {
                    Operator::Attention(attn) => {
                        if let QueryProjection::Full(w) = &mut attn.query {
                            prefix(&mut w.name);
                        }
                        if let HeadNorm::Rms(n) = &mut attn.query_norm {
                            prefix(&mut n.weight.name);
                        }
                        for source in &mut attn.history {
                            if let HistoryRows::Own(RowProducer::Projected(p)) = &mut source.rows {
                                prefix(&mut p.key.name);
                                if let ValueSource::Projected(v) = &mut p.value {
                                    prefix(&mut v.name);
                                }
                                if let HeadNorm::Rms(n) = &mut p.key_norm {
                                    prefix(&mut n.weight.name);
                                }
                            }
                        }
                        if let OutputProjection::Full(w) = &mut attn.output {
                            prefix(&mut w.name);
                        }
                    }
                    Operator::DenseFfn(dense) => {
                        if let FeedForwardUp::Gated { gate, up, .. } = &mut dense.up {
                            prefix(&mut gate.name);
                            prefix(&mut up.name);
                        }
                        prefix(&mut dense.down.name);
                    }
                    _ => unreachable!(),
                }
            }
            block
        };
        let conv_coeffs = 2 * CONV_KERNEL * (HIDDEN / CONV_GROUP);
        let layers = 2usize;
        let conv_layers = (0..layers)
            .map(|layer| LayerConvolutions {
                attention: DynamicConvolution {
                    base: WeightDescriptor::stored(
                        format!("d2_{layer}_attn_conv_base"),
                        &[2, CONV_KERNEL, HIDDEN],
                    ),
                    projection: WeightDescriptor::stored(
                        format!("d2_{layer}_attn_conv_proj"),
                        &[conv_coeffs, HIDDEN],
                    ),
                },
                feed_forward: DynamicConvolution {
                    base: WeightDescriptor::stored(
                        format!("d2_{layer}_ffn_conv_base"),
                        &[2, CONV_KERNEL, HIDDEN],
                    ),
                    projection: WeightDescriptor::stored(
                        format!("d2_{layer}_ffn_conv_proj"),
                        &[conv_coeffs, HIDDEN],
                    ),
                },
            })
            .collect();
        definition.draft = Some(DraftDefinition {
            method: DraftMethod::DFlash2 {
                selector: CandidateSelector {
                    rank: SELECTOR_RANK,
                    top_k: SELECTOR_TOP_K,
                    softcap_mode: SelectorSoftcapMode::BeforeCorrection,
                    hidden: WeightDescriptor::stored("d2_sel_hidden", &[SELECTOR_RANK, HIDDEN]),
                    predecessor: WeightDescriptor::stored(
                        "d2_sel_pred",
                        &[VOCAB, SELECTOR_RANK],
                    ),
                    successor: WeightDescriptor::stored("d2_sel_succ", &[VOCAB, SELECTOR_RANK]),
                },
            },
            convolutions: Some(BlockConvolutions {
                kernel: CONV_KERNEL,
                group: CONV_GROUP,
                layers: conv_layers,
            }),
            taps: vec![TapPoint::Exit],
            fusion: DraftFusion::Linear {
                projection: WeightDescriptor::stored("draft_fusion", &[HIDDEN, HIDDEN]),
                norm: norm("draft_fusion_norm"),
            },
            context_projections: None,
            embedding: DraftEmbedding::Target,
            output: None,
            embedding_scale: 1.0,
            residual: ResidualForm::Single,
            blocks: (0..layers).map(rename_draft_block).collect(),
            block_attention: vec![BlockAttention::Bidirectional; layers],
            output_norm: norm("draft_output_norm"),
            logit_softcap: None,
            block_size: 16,
            mask: DraftMask::Token(TokenId(0)),
            layout: BlockLayout::MaskSlots,
            input_basis: Some(InputBasis::Rht256 { seed: 0x5248_5432 }),
        });
        definition.validate().unwrap();

        let block_nbytes = |shape: &[u64], enc: Encoding| -> u64 {
            let elems: u64 = shape.iter().product();
            match enc {
                Encoding::Elastic6 => (elems / 256) * u64::from(enc.block_bytes()),
                Encoding::Elastic4 => (elems / 256) * 134,
                Encoding::Q8_0 => (elems / 32) * 34,
                Encoding::Iq4Nl => (elems / 32) * 18,
                _ => elems * 2,
            }
        };

        // Target manifest with Elastic6 `output.weight` (`out`), triggering the
        // zero-VRAM in-place Elastic Chunk-0 draft shortlist.
        let mut manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let mut target_offset = 0u64;
        for tensor in &mut manifest.target.tensors {
            if tensor.name == "out" {
                tensor.encoding = Encoding::Elastic6;
                tensor.nbytes = block_nbytes(&tensor.shape, Encoding::Elastic6);
            }
            tensor.offset = target_offset;
            target_offset += tensor.nbytes;
        }
        manifest.target.files[0].size = target_offset;

        // Draft manifest: Elastic4 trellis on `fc.weight` + backbone (`q/k/v/o`,
        // `gate/up/down`); unrotated BF16 `conv_proj`, Q8_0 `selector_hidden`,
        // IQ4_NL selector codebooks.
        let draft = definition.draft.as_ref().unwrap();
        let mut draft_offset = 0u64;
        let draft_tensors = crate::operators::draft::fusion_weights(draft)
            .into_iter()
            .chain(crate::operators::draft::draft_weights(draft).unwrap())
            .map(|(role, descriptor)| {
                let enc = match role.kind {
                    WeightKind::DraftFusion
                    | WeightKind::Query
                    | WeightKind::Key
                    | WeightKind::Value
                    | WeightKind::AttentionOutput
                    | WeightKind::DenseGate
                    | WeightKind::DenseUp
                    | WeightKind::DenseDown => Encoding::Elastic4,
                    WeightKind::SelectorHidden => Encoding::Q8_0,
                    WeightKind::SelectorPredecessor | WeightKind::SelectorSuccessor => {
                        Encoding::Iq4Nl
                    }
                    _ => Encoding::BF16,
                };
                let nbytes = block_nbytes(&descriptor.shape, enc);
                let tensor = TensorDescriptor {
                    name: descriptor.name.clone(),
                    shape: descriptor.shape.clone(),
                    encoding: enc,
                    offset: draft_offset,
                    nbytes,
                };
                draft_offset += nbytes;
                tensor
            })
            .collect();
        manifest.draft = Some(ComponentManifest {
            files: vec![ComponentFile {
                path: "draft-dflash2-elastic-fixture.gguf".into(),
                size: draft_offset,
            }],
            identity: ArtifactIdentity([19; 32]),
            tensors: draft_tensors,
        });

        let limits = ResourceLimits {
            max_launch_rows: 256,
            max_prefill_rows: 256,
            max_launch_slots: 16,
            max_selected_rows: 16,
            max_drafting_slots: 16,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let method = crate::PlannedMethod::DFlash {
            proposals: 15,
            widths: crate::DraftWidths::Adaptive,
        };
        for backend in [
            BackendName::Cpu,
            BackendName::Cuda,
            BackendName::Metal,
            BackendName::Vulkan,
        ] {
            let layout = crate::planning::resident_layout(crate::ExecutionPath::Native, backend);
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                crate::ComponentSelection {
                    head: true,
                    vision: false,
                },
                layout,
                method,
                limits,
            )
            .unwrap_or_else(|e| panic!("plan failed on {backend:?}: {e}"));
            // Zero-VRAM invariant: no separate `DraftOutput` copy is allocated.
            assert!(
                !load.has_draft_shortlist(),
                "Elastic6 target output must not allocate a separate DraftOutput copy on {backend:?}"
            );
            assert_eq!(load.draft_shortlist_bytes(), Ok(0));

            let state = crate::ResourcePlanner::state_plan(
                &definition,
                &load,
                method,
                magnitude_state::KvCodec::Dense,
                limits,
                crate::ResourceCapacity {
                    domain_bytes: 512 * 1024 * 1024,
                    tensor_operations: crate::TensorOperations::Absent,
                    allocations: seismic::NativeAllocations::EXACT,
                },
            )
            .unwrap();
            let plan = load
                .program_plan(&definition, magnitude_state::KvCodec::Dense)
                .unwrap_or_else(|e| panic!("program_plan failed on {backend:?}: {e}"));

            // 1. Tap fusion `fc.weight` gets RHT256.
            assert_eq!(
                plan.target().taps().unwrap().input_basis,
                Some(InputBasis::Rht256 { seed: 0x5248_5432 })
            );

            let draft_plan = plan.draft().unwrap();
            // 2. Convolved backbone gets RHT256 strictly on trellis projections;
            //    `conv_proj` (BF16) stays unrotated and homogeneous trellis gate/up
            //    uses fused 2-way `project_segments`.
            let conv = draft_plan.convolutions().expect("DFlash2 has convolutions");
            assert_eq!(conv.input_basis, Some(InputBasis::Rht256 { seed: 0x5248_5432 }));
            for layer in &conv.layers {
                assert!(!layer.rht_attention_coefficients(conv.input_basis));
                assert!(!layer.rht_feed_forward_coefficients(conv.input_basis));
                assert!(layer.rht_query(conv.input_basis));
                assert!(layer.rht_key(conv.input_basis));
                assert!(layer.rht_value(conv.input_basis));
                assert!(layer.rht_output(conv.input_basis));
                assert!(layer.rht_gate(conv.input_basis));
                assert!(layer.rht_up(conv.input_basis));
                assert!(layer.rht_down(conv.input_basis));
                assert!(layer.uses_segmented_gate_up(conv.input_basis));
                assert!(!layer.uses_fused_expand(conv.input_basis));
            }

            // 3. `selector_hidden` (Q8_0) stays unrotated.
            let selector = draft_plan.selector().expect("DFlash2 has selector");
            assert_eq!(selector.input_basis, None);

            // 4. Zero-VRAM in-place Elastic Chunk-0 shortlist activates on Target::Output.
            let shortlist = draft_plan
                .shortlist()
                .expect("Elastic6 Target::Output activates in-place shortlist");
            assert!(shortlist.is_in_place());
            assert_eq!(shortlist.coarse_mode(), 1);
            assert!(shortlist.coarse_element().has_trellis_residual());

            // 5. Certify tapped target graphs AND DFlash2 draft graphs on every backend.
            crate::programs::native_target_graph::checked_target_family(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
                crate::PassLaunches::whole_chain(limits),
            )
            .unwrap_or_else(|e| panic!("tapped target graph failed on {backend:?}: {e}"));

            let classes = draft_graph_classes(
                limits,
                method.draft_rows(),
                &method.block_widths(),
                definition.draft.as_ref().unwrap(),
                false,
            )
            .unwrap();
            let geometry = DraftGeometry::new(&definition, state.head_state().unwrap()).unwrap();
            let split = DraftSplit::of(backend, &load, draft_plan, &geometry).unwrap();
            DraftFamilyComposition::evaluate(&split, &classes)
                .unwrap_or_else(|e| panic!("Elastic DFlash2 draft graph failed on {backend:?}: {e}"));
        }

        // Non-Elastic BF16 DFlash2 keeps `input_basis == None` and fused `dense_expand`.
        let (bf16_def, bf16_manifest) = multi_layer_dflash2_fixture(2);
        let (bf16_load, _, _) = setup_draft_fixture(&bf16_def, &bf16_manifest, 15);
        let bf16_plan = bf16_load
            .program_plan(&bf16_def, magnitude_state::KvCodec::Dense)
            .unwrap();
        assert_eq!(bf16_plan.target().taps().unwrap().input_basis, None);
        let bf16_conv = bf16_plan.draft().unwrap().convolutions().unwrap();
        assert_eq!(bf16_conv.input_basis, None);
        assert!(bf16_conv.layers[0].uses_fused_expand(bf16_conv.input_basis));
        assert!(!bf16_conv.layers[0].uses_segmented_gate_up(bf16_conv.input_basis));
    }

}
