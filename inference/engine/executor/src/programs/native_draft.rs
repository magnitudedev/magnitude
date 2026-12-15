//! The separate draft program (DFlash, DSpark, DFlash2, LiLiCorr).
//! One typed transaction is built for each admitted shape.
//!
//! - **Injection.** For every draft layer, the layer's attention over the
//!   entry rows with the target's fused taps (widened to F32) as its hidden
//!   rows and the draft's fusion norm as its input norm. A key and value
//!   projection, rotary and append populate the context at the rows'
//!   destinations without scanning the preceding history.
//! - **Block.** When drafting, one pass over each slot's block
//!   `[anchor, mask, …]`: the planned token embedding, every draft layer's
//!   attention (over the domain's accepted and injected rows, and the block
//!   through the reading row or wholly, per the layer's block attention) and
//!   dense or routed feed-forward, then the output norm and the draft
//!   or shared vocabulary projection of the proposing rows and position-keyed
//!   selection. DSpark then chains its slots: slot `k`'s logits gain the
//!   Markov projection of the token before it, its selection feeds slot
//!   `k + 1`.
//! - **Confidence.** A method that samples its proposals (DFlash, DSpark)
//!   publishes each one's probability under the logits it sampled it from
//!   (`readout::select`), beside the selections: the host verifies a block
//!   by it. DFlash2 and LiLiCorr choose by path scores, which give no
//!   probability, and publish none.
//!
//! Selections are step-major: proposal `k` of slot `s` is result row
//! `k · slots + s`.

mod convolved;
mod corrector;

use super::graph::{
    attention::{self, AttentionControls, History, Rotary, StreamResidual, identity},
    draft::{Arg::*, DraftBindings, DraftCensus, DraftGraph, DraftPlan, DraftRun, Port},
    readout::{self, SelectionPorts, shapes},
    routed,
    weights::{self, WeightPorts},
};
use super::native_draft_rnn::{BoundRnnDraft, PreparedRnnDraft};
use crate::{
    DraftProgramPlan, FeedForwardProgramSlot, HeadLaunchCore, InvariantError, ModelLoadPlan,
    OutputLease, ProgramStorage, ResidentHead, ResourceLimits, StateStorePlan, SubmitError,
    ValidatedHeadLaunch, WorkspaceLease,
    completion::{CompletionWaiter, DeviceCompletion},
    native::TargetCatalog,
    operators::{self, Mixer, compiled, streams::SinkhornBinding},
};
use magnitude_batching::{TargetBatchUpload, row_class};
use magnitude_family_contracts::{
    ActivationDType, AttentionGate, BlockAttention, DraftDefinition, DraftEmbedding, DraftMethod,
    EntryNorm, ModelDefinition, ProjectedRows as ProjectedSource, SelectorSoftcapMode,
    SublayerIndex, TokenDomain, WeightKind, WeightRole, WeightScope,
};
use magnitude_kernels::entries;
use magnitude_state::LayerRef;
use seismic::{Element, Tensor};
use std::{collections::BTreeMap, sync::Arc};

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

fn history_windows(draft: &DraftDefinition) -> Result<Vec<Option<u64>>, String> {
    // A layer's reach: its window, or `None` for a history of every row.
    (0..draft.blocks.len())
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
        .collect()
}

/// Per draft layer, whether an injection may skip it: a windowed layer
/// narrower than the draft's widest history, which keeps reading the rows
/// the narrower window drops. Layers as wide as the widest are never
/// skipped, so a draft whose layers share one reach injects every layer.
pub(crate) fn skippable_layers(draft: &DraftDefinition) -> Result<Vec<bool>, String> {
    let reaches = history_windows(draft)?;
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
/// launch may run: capped at [`VERIFY_ROWS`](magnitude_kernels::entries::constants::VERIFY_ROWS)
/// when the draft's routed MoE layers stream through the expert bank so every
/// drafting pass uses the streamed decode form.
pub(crate) fn draft_block_row_bound(limits: ResourceLimits, banked: bool) -> Option<u64> {
    let max_rows = row_class(limits.max_launch_rows)? as u64;
    Some(if banked {
        max_rows.min(magnitude_kernels::entries::constants::VERIFY_ROWS)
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
        .filter(|&&entry_rows| {
            draft_class_admits(limits, proposals, draft, banked, 0, entry_rows, 0)
        })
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
                draft_class_admits(
                    limits,
                    proposals,
                    draft,
                    banked,
                    slots,
                    entry_rows,
                    generated_u64,
                )
            }) {
                // Path-scored proposals have no distribution to shape.
                // Both requests share the same selector or corrector graph.
                for shaped in [false, true] {
                    if shaped && !draft.method.variant().samples_proposals() {
                        continue;
                    }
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
    skippable: Vec<bool>,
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
            skippable: skippable_layers(draft)?,
            segments,
        })
    }
}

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

fn draft_sublayer(block: usize, sublayer: u32) -> Result<WeightScope, String> {
    Ok(WeightScope::DraftSublayer(SublayerIndex {
        block: u32::try_from(block).map_err(|_| "draft block index exceeds u32")?,
        sublayer,
    }))
}

/// One pass's attention controls for one layer's history domain, padded to
/// `rows` rows and `segments` spans: padding rows attend to nothing and
/// append nowhere. A block pass (`block` is the layer's block attention)
/// reads its history and its slot's block fresh, through the reading row
/// when causal and wholly when bidirectional; the entry pass reads nothing.
pub(super) struct PassControls {
    pub(super) coordinates: Vec<u8>,
    pub(super) visible: Vec<u8>,
    pub(super) fresh: Vec<u8>,
    pub(super) destinations: Vec<u8>,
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
    pub(super) fn new(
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
        let mut visible = vec![
            0_i32;
            if block.is_some() {
                rows * segments * 2
            } else {
                0
            }
        ];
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

use super::{DeviceSubmission, HeadOutput, HeadProgram, HeadSelections};

fn role(kind: WeightKind) -> WeightRole {
    WeightRole {
        scope: WeightScope::Draft,
        kind,
    }
}

struct Layer {
    injection: AttentionControls,
    block: Option<AttentionControls>,
    history: History,
    rotary: Rotary,
    scale: f32,
}

pub(super) struct BlockLayer {
    pub(super) controls: AttentionControls,
    pub(super) history: History,
    pub(super) rotary: Rotary,
    pub(super) scale: f32,
}

pub(super) fn controls(
    g: &mut DraftGraph,
    m: u64,
    segments: u64,
    gate: &AttentionGate,
) -> AttentionControls {
    use magnitude_family_contracts::GateFunction::Softplus;
    AttentionControls {
        m,
        segments,
        coordinates: g.input(Element::i32(), &[m, 4]),
        visible: (segments > 0).then(|| g.input(Element::u64(), &[m, segments])),
        fresh: (segments > 0).then(|| g.input(Element::u64(), &[m])),
        destinations: g.input(Element::i32(), &[m]),
        selection: None,
        softplus_gate: matches!(
            gate,
            AttentionGate::Interleaved { function: Softplus }
                | AttentionGate::Separate {
                    function: Softplus,
                    ..
                }
        ),
    }
}

/// A history codec declares K and V in plane order. The state store may
/// interleave them; bind each to its own sequence within the same domain.
pub(super) fn bind_history(
    bindings: &mut DraftBindings,
    history: &History,
    planes: &[magnitude_state::PlaneBuffer],
    index: usize,
) -> Result<usize, SubmitError> {
    let layer = LayerRef::Head(u32::try_from(index).map_err(|_| invalid("draft layer overflow"))?);
    let mut keys = history.k.iter();
    let mut values = history.v.iter();
    let mut domain = None;
    for plane in planes.iter().filter(|plane| plane.layer == layer) {
        if *domain.get_or_insert(plane.domain) != plane.domain {
            return Err(invalid("draft layer spans different history domains"));
        }
        let port = match plane.vector {
            magnitude_state::VectorKind::Key => keys.next(),
            magnitude_state::VectorKind::Value => values.next(),
        }
        .ok_or_else(|| invalid("unexpected draft history plane"))?;
        bindings.set(*port, &plane.buffer);
    }
    if keys.next().is_some() || values.next().is_some() {
        return Err(invalid("missing draft history plane"));
    }
    domain
        .map(|domain| domain.0)
        .ok_or_else(|| invalid("missing draft history"))
}

pub(super) fn write_controls(
    b: &mut DraftBindings,
    ports: AttentionControls,
    values: PassControls,
) -> Result<(), SubmitError> {
    b.write(ports.coordinates, &values.coordinates)
        .map_err(invalid)?;
    b.write(ports.destinations, &values.destinations)
        .map_err(invalid)?;
    if let (Some(vis), Some(fresh)) = (ports.visible, ports.fresh) {
        b.write(vis, &values.visible).map_err(invalid)?;
        b.write(fresh, &values.fresh).map_err(invalid)?;
    }
    Ok(())
}

enum Selection {
    Parallel(SelectionPorts),
    Markov {
        stages: Vec<SelectionPorts>,
        anchors: Port,
    },
    Path {
        anchors: Port,
    },
    Corrected {
        anchor_rows: Port,
    },
}

struct Proposals {
    inputs: Port,
    rows: Port,
    selection: Selection,
    packed: Port,
    tokens: Port,
    status: Option<Port>,
    confidence: Option<Port>,
}

struct Ports {
    weights: WeightPorts,
    conditioning: Port,
    layers: Vec<Option<Layer>>,
    proposals: Option<Proposals>,
}

fn build(
    g: &mut DraftGraph,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry,
    class: DraftGraphClass,
) -> Result<Ports, String> {
    let draft = geometry.draft;
    let d = plan.hidden();
    let m = class.entry_rows;
    let eps = draft.output_norm.epsilon as f32;
    let mut weights = WeightPorts::default();
    let fusion = weights.weight(g, role(WeightKind::DraftFusionNorm));
    let (conditioning, hidden) = if class.device {
        let source = g.external();
        let out = g.local(Element::f32(), &[m, d]);
        g.call::<entries::widen_rows::Entry>(
            &entries::widen_rows::Spec {
                a: plan.activation(),
                precision: g.precision(),
            },
            &[
                ("M", Dim(m)),
                ("D", Dim(d)),
                ("rows", Read(source)),
                ("widened", Write(out)),
            ],
        )?;
        (source, out)
    } else {
        let source = g.input(Element::f32(), &[m, d]);
        (source, source)
    };
    let mut layers = Vec::with_capacity(plan.blocks().len());
    for (index, layer) in plan.blocks().iter().enumerate() {
        if geometry.skippable[index] && !class.windowed && class.slots == 0 {
            layers.push(None);
            continue;
        }
        let op = operators::draft::draft_block(draft, index).map_err(|e| e.to_string())?;
        let Mixer::Attention(a) = op.mixer else {
            return Err("draft block has no attention".into());
        };
        let (rows, slab) = geometry.layers[index];
        let history = History::external(g, &layer.injection, rows, slab.into())?;
        let rotary = Rotary::new(g, &a.rotary)?;
        let injection = controls(g, m, 0, &a.gate);
        let scale = a.scale as f32;
        let appended = attention::attention_with_input(
            g,
            &mut weights,
            draft_sublayer(index, 0)?,
            &layer.injection,
            hidden,
            injection,
            history.clone(),
            rotary,
            eps,
            eps,
            scale,
            eps,
            None,
            Some(fusion),
            load,
        )?;
        assert!(
            appended.is_none(),
            "append-only attention cannot return residual rows"
        );
        let block = (class.slots > 0).then(|| {
            controls(
                g,
                class.slots * draft.block_rows(class.proposals),
                geometry.segments,
                &a.gate,
            )
        });
        layers.push(Some(Layer {
            injection,
            block,
            history,
            rotary,
            scale,
        }));
    }
    let proposals = if class.slots == 0 {
        None
    } else {
        let (inputs, residual) = backbone(g, &mut weights, load, plan, geometry, class, &layers)?;
        Some(readout(
            g,
            &mut weights,
            load,
            plan,
            geometry,
            class,
            inputs,
            residual,
            hidden,
        )?)
    };
    Ok(Ports {
        weights,
        conditioning,
        layers,
        proposals,
    })
}

pub(super) enum TokenRows {
    /// Already translated by the submission's resident table binding.
    Slots(Port),
    /// Device selections still name the logical vocabulary.
    Candidates(Port),
}

pub(super) enum TokenOutput {
    Activation,
    /// F32 residual, optionally published directly into a preallocated slice.
    Residual(Option<Port>),
}

pub(super) fn draft_token_rows(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry,
    source: TokenRows,
    m: u64,
    output: TokenOutput,
) -> Result<Port, String> {
    let role = token_table(geometry.draft);
    let table_plan = load.weight_by_role(role).ok_or("missing draft embedding")?;
    let ids = match source {
        TokenRows::Slots(port) => port,
        TokenRows::Candidates(port) if table_plan.streamed().is_some() => {
            g.land_device_rows(role, port, m)?
        }
        TokenRows::Candidates(port) => g.reshape(port, &[m]),
    };
    let table = weights.weight(g, role);
    let d = plan.hidden();
    let (gather_eps, weighted) = match (plan.entry_norm(), &geometry.definition.decoder.entry.norm) {
        (None, _) => (None, None),
        (Some(crate::EntryNormBinding::Unweighted), Some(EntryNorm::Unweighted(norm))) => {
            (Some(norm.epsilon as f32), None)
        }
        (Some(crate::EntryNormBinding::Weighted(nw)), Some(EntryNorm::Rms { norm, .. })) => {
            (None, Some((nw, norm)))
        }
        _ => return Err("draft entry normalization does not match the target".into()),
    };
    let (element, destination) = match output {
        TokenOutput::Activation => (plan.activation(), None),
        TokenOutput::Residual(destination) => (Element::f32(), destination),
    };
    // Without a weighted transform the gather can publish the residual
    // directly. Otherwise only RMS writes the requested destination.
    let widened = destination
        .filter(|_| weighted.is_none())
        .unwrap_or_else(|| g.local(Element::f32(), &[m, d]));
    let activation = weights::gather_into(
        g,
        table,
        &plan.embedding(),
        ids,
        m,
        table_plan.table_slots(),
        d,
        geometry.draft.embedding_scale as f32,
        gather_eps,
        widened,
    )?;
    let Some((nw, norm)) = weighted else {
        return Ok(match output {
            TokenOutput::Activation => activation,
            TokenOutput::Residual(_) => widened,
        });
    };
    let weight = weights.weight(
        g,
        WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::EntryNorm,
        },
    );
    let rows = identity(g, m);
    let hidden = g.reshape(widened, &[m, 1, d]);
    let out = destination.unwrap_or_else(|| g.local(element, &[m, d]));
    readout::features_into(
        g,
        hidden,
        Some((weight, nw)),
        rows,
        m,
        m,
        d,
        1,
        element,
        norm.epsilon as f32,
        out,
    )?;
    Ok(out)
}

/// Fused stream mixing carries just the previous post-mix terms and
/// publishes the next ones in the same launch.
struct Streams {
    binding: SinkhornBinding,
    previous: Option<Port>,
}
impl Streams {
    fn widen(
        g: &mut DraftGraph,
        binding: SinkhornBinding,
        input: Port,
        m: u64,
    ) -> Result<(Self, Port), String> {
        let (s, h) = (binding.streams, binding.hidden);
        let scales = g.constant(
            Element::f32(),
            &[s],
            (0..s).flat_map(|_| 1f32.to_le_bytes()).collect(),
        );
        let result = g.local(Element::f32(), &[m, s * h]);
        g.call::<entries::repeat_rows::Entry>(
            &compiled::repeat_rows_spec(g.precision()),
            &[
                ("M", Dim(m)),
                ("H", Dim(h)),
                ("S", Dim(s)),
                ("rows", Read(input)),
                ("scales", Read(scales)),
                ("result", Write(result)),
            ],
        )?;
        let previous = if binding.carried() > 0 {
            let seed = crate::operators::streams::initial_pre(m, s)?;
            Some(g.constant(Element::f32(), &[m, s], seed))
        } else {
            None
        };
        Ok((Self { binding, previous }, g.reshape(result, &[m, s, h])))
    }
    fn mix(
        &mut self,
        g: &mut DraftGraph,
        weights: &mut WeightPorts,
        scope: WeightScope,
        hidden: Port,
        m: u64,
    ) -> Result<(Port, StreamResidual), String> {
        let b = self.binding;
        let (h, s) = (b.hidden, b.streams);
        let hidden = g.reshape(hidden, &[m, s, h]);
        let mut weight = |kind| weights.weight(g, WeightRole { scope, kind });
        let function = weight(WeightKind::HyperConnectionFunction);
        let base = weight(WeightKind::HyperConnectionBase);
        let scale = weight(WeightKind::HyperConnectionScale);
        let input = g.local(Element::f32(), &[m, h]);
        let post = g.local(Element::f32(), &[m, s]);
        let comb = g.local(Element::f32(), &[m, s, s]);
        let carried = self.previous.map(|_| g.local(Element::f32(), &[m, s]));
        g.call::<entries::stream_mix_sinkhorn::Entry>(
            &compiled::stream_mix_sinkhorn_spec(&b, g.precision()),
            &[
                ("M", Dim(m)),
                ("H", Dim(h)),
                ("S", Dim(s)),
                ("hidden", Read(hidden)),
                ("previous", self.previous.map_or(Absent, Read)),
                ("function", Read(function)),
                ("base", Read(base)),
                ("scale", Read(scale)),
                ("eps", F32(b.mixing.epsilon)),
                ("norm_eps", F32(b.mixing.norm_epsilon)),
                ("iterations", U32(b.mixing.iterations)),
                ("input", Write(input)),
                ("carried", carried.map_or(Absent, Write)),
                ("join_post", Write(post)),
                ("join_comb", Write(comb)),
            ],
        )?;
        self.previous = carried;
        Ok((
            input,
            StreamResidual {
                streams: hidden,
                count: s,
                inject: post,
                comb: Some(comb),
            },
        ))
    }
    fn collapse(self, g: &mut DraftGraph, hidden: Port, m: u64) -> Result<Port, String> {
        let b = self.binding;
        let result = g.local(Element::f32(), &[m, b.hidden]);
        let pre = if b.exit.previous() > 0 {
            Read(self.previous.ok_or("missing final stream carry")?)
        } else {
            Absent
        };
        let hidden = g.reshape(hidden, &[m, b.streams, b.hidden]);
        g.call::<entries::stream_collapse::Entry>(
            &compiled::stream_collapse_spec(b.exit, g.precision()),
            &[
                ("M", Dim(m)),
                ("S", Dim(b.streams)),
                ("H", Dim(b.hidden)),
                ("hidden", Read(hidden)),
                ("pre", pre),
                ("result", Write(result)),
            ],
        )?;
        Ok(result)
    }
}

fn mix_input(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    streams: &mut Option<Streams>,
    scope: WeightScope,
    hidden: Port,
    m: u64,
) -> Result<(Port, Option<StreamResidual>), String> {
    match streams {
        Some(streams) => {
            let (x, carry) = streams.mix(g, weights, scope, hidden, m)?;
            Ok((x, Some(carry)))
        }
        None => Ok((hidden, None)),
    }
}

fn backbone(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry,
    class: DraftGraphClass,
    layers: &[Option<Layer>],
) -> Result<(Port, Port), String> {
    let draft = geometry.draft;
    let rows_per_slot = draft.block_rows(class.proposals);
    let m = class.slots * rows_per_slot;
    let tokens = g.input(Element::i32(), &[m]);
    let hidden = draft_token_rows(
        g,
        weights,
        load,
        plan,
        geometry,
        TokenRows::Slots(tokens),
        m,
        TokenOutput::Residual(None),
    )?;
    let blocks = layers.iter().map(|ports| {
        let layer = ports
            .as_ref()
            .expect("only a history-only pass skips a layer");
        BlockLayer {
            controls: layer.block.expect("a backbone pass has proposal controls"),
            history: layer.history.clone(),
            rotary: layer.rotary,
            scale: layer.scale,
        }
    });
    let hidden = backbone_layers(
        g,
        weights,
        load,
        plan,
        geometry,
        rows_per_slot,
        m,
        hidden,
        blocks,
    )?;
    Ok((tokens, hidden))
}

pub(super) fn backbone_layers(
    g: &mut DraftGraph,
    weights: &mut WeightPorts,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry,
    rows_per_slot: u64,
    m: u64,
    mut hidden: Port,
    layers: impl IntoIterator<Item = BlockLayer>,
) -> Result<Port, String> {
    let draft = geometry.draft;
    let d = plan.hidden();
    let eps = draft.output_norm.epsilon as f32;
    let mut streams = if let Some(binding) = plan.streams() {
        let (carry, widened) = Streams::widen(g, binding, hidden, m)?;
        hidden = widened;
        Some(carry)
    } else {
        None
    };
    let mut pre_normed = None;
    let mut layers = layers.into_iter();
    for (index, binding) in plan.blocks().iter().enumerate() {
        let layer = layers.next().expect("one control binding per draft block");
        let controls = layer.controls;
        if plan.convolutions().is_some() {
            hidden = convolved::layer(
                g,
                weights,
                load,
                plan,
                geometry,
                index,
                hidden,
                controls,
                layer.history,
                layer.rotary,
                layer.scale,
                rows_per_slot,
                &mut pre_normed,
            )?;
            continue;
        }
        let scope = draft_sublayer(index, 0)?;
        let (x, carry) = mix_input(g, weights, &mut streams, scope, hidden, m)?;
        let norm = weights.weight(
            g,
            WeightRole {
                scope,
                kind: WeightKind::InputNorm,
            },
        );
        hidden = attention::attention_layer(
            g,
            weights,
            scope,
            &binding.attention,
            x,
            controls,
            layer.history,
            layer.rotary,
            eps,
            eps,
            layer.scale,
            eps,
            None,
            Some(norm),
            carry,
            eps,
            None,
            load,
        )?
        .ok_or("a drafting pass must produce attention rows")?;
        let scope = draft_sublayer(index, 1)?;
        let (x, carry) = mix_input(g, weights, &mut streams, scope, hidden, m)?;
        hidden = match &binding.feed_forward {
            FeedForwardProgramSlot::Dense(dense) => {
                let bounds = [
                    WeightKind::DenseGate,
                    WeightKind::DenseUp,
                    WeightKind::DenseDown,
                ]
                .map(|kind| {
                    let role = WeightRole { scope, kind };
                    load.weight_by_role(role)
                        .is_some_and(|w| w.bound > 0)
                        .then(|| weights.bound(g, role))
                });
                attention::dense_layer(
                    g, weights, scope, dense, x, m, d, eps, eps, None, carry, bounds,
                )?
            }
            ffn => routed::routed(
                g,
                weights,
                scope,
                ffn,
                binding.bank(),
                x,
                m,
                d,
                eps,
                eps,
                None,
                carry,
                routed::input_basis(
                    operators::draft::draft_block(draft, index)
                        .map_err(|e| e.to_string())?
                        .feed_forward
                        .ok_or("missing routed feed-forward")?
                        .op,
                ),
            )?,
        };
    }
    if let Some(streams) = streams {
        hidden = streams.collapse(g, hidden, m)?;
    }
    assert!(layers.next().is_none(), "extra block binding");
    Ok(hidden)
}

/// Project the actual vocabulary prefix. With a shortlist, the coarse
/// projection determines only which canonical rows are read at full precision.
fn logits(
    g: &mut DraftGraph,
    w: &mut WeightPorts,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry,
    hidden: Port,
    norm: Port,
    rows: Port,
    m: u64,
    o: u64,
) -> Result<(Option<Port>, Port), String> {
    let (a, d, v) = (
        plan.activation(),
        plan.hidden(),
        geometry.definition.decoder.active_vocabulary(),
    );
    let eps = geometry.draft.output_norm.epsilon as f32;
    let softcap = match &geometry.draft.method {
        DraftMethod::DFlash2 { selector }
            if selector.softcap_mode == SelectorSoftcapMode::AfterCorrection =>
        {
            0.
        }
        _ => geometry.draft.logit_softcap.unwrap_or(0.) as f32,
    };
    let hidden = g.reshape(hidden, &[m, 1, d]);
    let scope = plan.projection_scope();
    let projection = WeightRole {
        scope,
        kind: WeightKind::Output,
    };
    let weight = plan.projection().packed();
    let progressive = matches!(plan.projection(), crate::ReadoutHead::Qualified { .. });
    let needs_features = !progressive || plan.selector().is_some() || plan.corrector().is_some();
    let features = needs_features
        .then(|| {
            readout::features(
                g,
                hidden,
                Some((norm, plan.output_norm())),
                rows,
                m,
                o,
                d,
                1,
                a,
                eps,
            )
        })
        .transpose()?;
    if progressive {
        let planes = weights::progressive_planes(g, w, load, scope, v, d)?;
        let logits = readout::planes(
            g,
            hidden,
            Some((norm, plan.output_norm())),
            rows,
            m,
            o,
            v,
            d,
            1,
            a,
            eps,
            softcap,
            planes,
        )?;
        return Ok((features, logits));
    }
    let x = features.expect("packed projection uses features");
    let output = w.weight(g, projection);
    let scale = (weight.scale > 0).then(|| w.scale(g, projection));
    let logits = if let Some(element) = plan.shortlist() {
        let coarse = role(WeightKind::DraftOutput);
        let coarse_projection = w.weight(g, coarse);
        let coarse_scale = load
            .weight_by_role(coarse)
            .is_some_and(|p| p.scale.is_some())
            .then(|| w.scale(g, coarse));
        let coarse_logits = readout::project(
            g,
            x,
            coarse_projection,
            coarse_scale,
            None,
            o,
            v,
            d,
            v,
            a,
            element,
            0.,
        )?;
        let k = crate::shortlist::SHORTLIST_K;
        let (candidates, _) = readout::top(g, coarse_logits, o, v, k, None)?;
        let scores = readout::project(
            g,
            x,
            output,
            scale,
            Some(candidates),
            o,
            v,
            d,
            k,
            a,
            weight.element,
            softcap,
        )?;
        readout::place(g, scores, candidates, o, v, k)?
    } else {
        readout::project(
            g,
            x,
            output,
            scale,
            None,
            o,
            v,
            d,
            v,
            a,
            weight.element,
            softcap,
        )?
    };
    Ok((features, logits))
}

fn readout(
    g: &mut DraftGraph,
    w: &mut WeightPorts,
    load: &ModelLoadPlan,
    plan: &DraftProgramPlan,
    geometry: &DraftGeometry,
    class: DraftGraphClass,
    inputs: Port,
    residual: Port,
    conditioning: Port,
) -> Result<Proposals, String> {
    let d = plan.hidden();
    let v = geometry.definition.decoder.active_vocabulary();
    let draft = geometry.draft;
    let a = plan.activation();
    let (s, p) = (class.slots, class.proposals);
    let n = s * p;
    let m = s * draft.block_rows(p);
    let o = if plan.corrector().is_some() {
        s * draft.max_proposals()
    } else {
        n
    };
    let rows = g.input(Element::u32(), &[o]);
    let norm = w.weight(g, role(WeightKind::OutputNorm));
    let (features, logits) = logits(g, w, load, plan, geometry, residual, norm, rows, m, o)?;
    let packed = g.output(Element::i32(), &[n, 2]);
    let tokens = g.output(Element::i32(), &[n]);
    let (selection, status, confidence) = match &draft.method {
        DraftMethod::DFlash => {
            let status = g.output(Element::u32(), &[n]);
            let confidence = g.output(Element::f32(), &[n]);
            let idx = identity(g, n);
            let selection = readout::select(
                g,
                logits,
                idx,
                tokens,
                status,
                Some(confidence),
                n,
                v,
                class.shaped,
            )?;
            (
                Selection::Parallel(selection),
                Some(status),
                Some(confidence),
            )
        }
        DraftMethod::DSpark { .. } => {
            let b = plan.markov().ok_or("DSpark without Markov table")?;
            let status = g.output(Element::u32(), &[n]);
            let confidence = g.output(Element::f32(), &[n]);
            let table = w.weight(g, role(WeightKind::MarkovEmbedding));
            let table = g.view(table, b.embedding, &[v, b.rank], 0);
            let projection = role(b.projection_kind);
            let binding = load
                .weight_by_role(projection)
                .ok_or("DSpark lacks Markov projection")?;
            let weight = w.weight(g, projection);
            let weight = g.view(weight, b.projection, &[v, b.rank], 0);
            let scale = binding.scale.is_some().then(|| w.scale(g, projection));
            let bound = (binding.bound > 0).then(|| w.bound(g, projection));
            let spec = entries::dense_output::Spec {
                a,
                dw: b.projection,
                has_inject: false,
                has_down_scale: scale.is_some(),
                has_down_bound: bound.is_some(),
                precision: g.precision(),
            };
            let anchors = g.input(Element::i32(), &[s]);
            let mut prev = anchors;
            let mut stages = Vec::with_capacity(p as usize);
            let idx = identity(g, s);
            for i in 0..p {
                let (memory, _) = weights::gather(
                    g,
                    table,
                    &crate::EmbeddingBinding {
                        table: b.embedding,
                        activation: a,
                    },
                    prev,
                    s,
                    v,
                    b.rank,
                    1.,
                    None,
                )?;
                let slice = g.slice_leading(logits, i * s, (i + 1) * s);
                let residual = g.reshape(slice, &[s, 1, v]);
                let out = g.local(Element::f32(), &[s, 1, v]);
                g.call::<entries::dense_output::Entry>(
                    &spec,
                    &[
                        ("M", Dim(s)),
                        ("O", Dim(s)),
                        ("H", Dim(v)),
                        ("SN", Dim(1)),
                        ("IN", Dim(0)),
                        ("F", Dim(b.rank)),
                        ("residual", Read(residual)),
                        ("inject", Absent),
                        ("product", Read(memory)),
                        ("down_weight", Read(weight)),
                        ("out_rows", Read(idx)),
                        ("down_scale", scale.map_or(Absent, Read)),
                        ("down_bound", bound.map_or(Absent, Read)),
                        ("out", Write(out)),
                    ],
                )?;
                let biased = g.reshape(out, &[s, v]);
                let step_tokens = g.slice_leading(tokens, i * s, (i + 1) * s);
                let step_status = g.slice_leading(status, i * s, (i + 1) * s);
                let step_confidence = g.slice_leading(confidence, i * s, (i + 1) * s);
                stages.push(readout::select(
                    g,
                    biased,
                    idx,
                    step_tokens,
                    step_status,
                    Some(step_confidence),
                    s,
                    v,
                    class.shaped,
                )?);
                prev = step_tokens;
            }
            (
                Selection::Markov { stages, anchors },
                Some(status),
                Some(confidence),
            )
        }
        DraftMethod::DFlash2 { .. } => {
            let b = plan.selector().ok_or("DFlash2 missing selector")?;
            let (k, r) = (b.top_k, b.rank);
            let anchors = g.input(Element::i32(), &[s]);
            let (candidates, unary) = readout::top(g, logits, n, v, k, None)?;
            let pred = w.weight(g, role(WeightKind::SelectorPredecessor));
            let pred = g.view(pred, b.predecessor, &[v, r], 0);
            let succ = w.weight(g, role(WeightKind::SelectorSuccessor));
            let succ = g.view(succ, b.successor, &[v, r], 0);
            let source = g.reshape(candidates, &[n * k]);
            let (successor, _) = weights::gather(
                g,
                succ,
                &crate::EmbeddingBinding {
                    table: b.successor,
                    activation: a,
                },
                source,
                n * k,
                v,
                r,
                1.,
                None,
            )?;
            let projection = role(WeightKind::SelectorHidden);
            let binding = load
                .weight_by_role(projection)
                .ok_or("missing selector projection")?;
            let weight = w.weight(g, projection);
            let scale = binding.scale.is_some().then(|| w.scale(g, projection));
            let bound = (binding.bound > 0).then(|| w.bound(g, projection));
            let hidden = attention::project_bound(
                g,
                features.expect("selector features"),
                weight,
                scale,
                bound,
                n,
                1,
                d,
                r,
                a,
                b.hidden,
                a,
            )?;
            let args = [
                ("P", Dim(p)),
                ("S", Dim(s)),
                ("K", Dim(k)),
                ("R", Dim(r)),
                ("V", Dim(v)),
                ("table", Read(pred)),
                ("anchors", Read(anchors)),
                ("candidates", Read(g.reshape(candidates, &[p, s, k]))),
                ("unary", Read(g.reshape(unary, &[p, s, k]))),
                ("hidden", Read(g.reshape(hidden, &[p, s, r]))),
                ("successor", Read(g.reshape(successor, &[p, s, k, r]))),
                ("selection", Write(g.reshape(tokens, &[p, s]))),
            ];
            g.call::<entries::draft_select_chain::Entry>(
                &entries::draft_select_chain::Spec {
                    a,
                    ew: b.predecessor,
                    precision: g.precision(),
                },
                &args,
            )?;
            (Selection::Path { anchors }, None, None)
        }
        DraftMethod::LiLiCorr { .. } => {
            let b = plan
                .corrector()
                .ok_or("LiLiCorr missing candidate corrector")?;
            let (candidates, unary) = readout::top(g, logits, o, v, b.top_k, None)?;
            let anchor_rows = g.input(Element::u32(), &[s]);
            corrector::correct(
                g,
                w,
                load,
                plan,
                geometry,
                class,
                conditioning,
                features.expect("corrector features"),
                logits,
                candidates,
                unary,
                anchor_rows,
                tokens,
            )?;
            (Selection::Corrected { anchor_rows }, None, None)
        }
    };
    Ok(Proposals {
        inputs,
        rows,
        selection,
        packed,
        tokens,
        status,
        confidence,
    })
}

struct PreparedClass {
    plan: DraftPlan,
    ports: Ports,
}

enum Preparation {
    Rnn(Box<PreparedRnnDraft>),
    Blocks(BTreeMap<DraftGraphClass, PreparedClass>),
}

pub struct PreparedDraftGraphs {
    preparation: Preparation,
    count: usize,
    storage: ProgramStorage,
}

impl PreparedDraftGraphs {
    pub(crate) fn census(
        catalog: &mut DraftCensus,
        load: &ModelLoadPlan,
        plan: &DraftProgramPlan,
        geometry: &DraftGeometry,
        classes: impl IntoIterator<Item = DraftGraphClass>,
    ) -> Result<(ProgramStorage, usize), SubmitError> {
        if is_rnn_dspark(geometry.draft) {
            return PreparedRnnDraft::census(
                catalog,
                load,
                plan,
                geometry,
                &classes.into_iter().collect::<Vec<_>>(),
            );
        }
        let mut peak = ProgramStorage::default();
        let mut max_launches = 0;
        for class in classes {
            let start = catalog.calls.len();
            let mut graph = DraftGraph::new(&mut *catalog);
            build(&mut graph, load, plan, geometry, class).map_err(invalid)?;
            max_launches = max_launches.max(graph.launches());
            peak = peak.most(graph.storage().map_err(invalid)?);
            if class.proposals > 0
                && class.slots == class.entry_rows
                && !class.device
                && !class.shaped
            {
                catalog.proposals.push((
                    class
                        .proposals
                        .try_into()
                        .map_err(|_| invalid("draft width exceeds u8"))?,
                    geometry.draft.block_rows(class.proposals),
                    class.slots,
                    start..catalog.calls.len(),
                ));
            }
        }
        Ok((peak, max_launches))
    }
    pub(crate) fn prepare(
        catalog: &mut TargetCatalog,
        load: &ModelLoadPlan,
        plan: &DraftProgramPlan,
        geometry: &DraftGeometry,
        classes: Vec<DraftGraphClass>,
    ) -> Result<Self, SubmitError> {
        let count = classes.len();
        let (preparation, storage) = if is_rnn_dspark(geometry.draft) {
            let prepared = PreparedRnnDraft::prepare(catalog, load, plan, geometry, &classes)?;
            let storage = prepared.storage();
            (Preparation::Rnn(Box::new(prepared)), storage)
        } else {
            let mut prepared = BTreeMap::new();
            let mut peak = ProgramStorage::default();
            for class in classes {
                let mut graph = DraftGraph::new(&mut *catalog);
                let ports = build(&mut graph, load, plan, geometry, class)
                    .map_err(|e| invalid(format!("draft class {class:?}: {e}")))?;
                let plan = graph.finish().map_err(invalid)?;
                peak = peak.most(plan.storage());
                prepared.insert(class, PreparedClass { plan, ports });
            }
            (Preparation::Blocks(prepared), peak)
        };
        Ok(Self {
            preparation,
            count,
            storage,
        })
    }

    pub fn class_count(&self) -> usize {
        self.count
    }
    pub(crate) fn recordings(&self) -> Result<seismic::GraphCensus, String> {
        match &self.preparation {
            Preparation::Rnn(rnn) => rnn.recordings(),
            Preparation::Blocks(classes) => DraftPlan::recordings(classes.values().map(|class| &class.plan)),
        }
    }

    pub fn storage(&self) -> ProgramStorage {
        self.storage
    }
    pub fn binding_constant_allocations(&self) -> Result<Vec<u64>, String> {
        Ok(match &self.preparation {
            Preparation::Rnn(rnn) => rnn.binding_constant_allocations(),
            Preparation::Blocks(_) => Vec::new(),
        })
    }
    pub fn binding_constant_bytes(&self) -> Result<u64, String> {
        match &self.preparation {
            Preparation::Rnn(rnn) => rnn.binding_constant_bytes(),
            Preparation::Blocks(_) => Ok(0),
        }
    }
    pub(crate) fn bind_weights(
        self: &Arc<Self>,
        charges: &seismic::Charges,
        resident: &ResidentHead,
        bank: Option<&crate::experts::ExpertBank>,
    ) -> Result<BoundDraftGraphs, SubmitError> {
        let executable = match &self.preparation {
            Preparation::Rnn(rnn) => Executable::Rnn(Box::new(rnn.bind(charges, resident, bank)?)),
            Preparation::Blocks(classes) => {
                let mut runs = BTreeMap::new();
                for (&class, prepared) in classes {
                    let fixed = prepared.ports.weights.resolve(resident, bank)?;
                    runs.insert(
                        class,
                        BoundClass {
                            run: prepared.plan.bind(charges),
                            fixed,
                        },
                    );
                }
                Executable::Blocks {
                    prepared: self.clone(),
                    runs,
                }
            }
        };
        Ok(BoundDraftGraphs {
            executable,
            charges: charges.share(),
            embedding: resident.embedding.table().clone(),
        })
    }
}

struct BoundClass {
    run: DraftRun,
    fixed: Vec<(Port, Tensor)>,
}
enum Executable {
    Rnn(Box<BoundRnnDraft>),
    Blocks {
        prepared: Arc<PreparedDraftGraphs>,
        runs: BTreeMap<DraftGraphClass, BoundClass>,
    },
}
pub(crate) struct BoundDraftGraphs {
    executable: Executable,
    charges: seismic::Charges,
    embedding: crate::device_table::ResidentTable,
}

pub struct NativeDraftProgram {
    definition: ModelDefinition,
    graphs: BoundDraftGraphs,
    bank: Option<Arc<crate::experts::ExpertBank>>,
    windows: Vec<Option<u64>>,
    waiter: CompletionWaiter,
}

impl NativeDraftProgram {
    pub(crate) fn constant_bytes(&self) -> Result<u64, &'static str> {
        match &self.graphs.executable {
            Executable::Rnn(rnn) => rnn.constant_bytes(),
            Executable::Blocks { .. } => Ok(0),
        }
    }
    pub(crate) fn new(
        definition: ModelDefinition,
        graphs: BoundDraftGraphs,
        bank: Option<Arc<crate::experts::ExpertBank>>,
    ) -> Result<Self, SubmitError> {
        let draft = definition
            .draft
            .as_ref()
            .ok_or_else(|| invalid("missing draft"))?;
        let windows = history_windows(draft).map_err(invalid)?;
        Ok(Self {
            definition,
            graphs,
            bank,
            windows,
            waiter: CompletionWaiter::spawn().map_err(SubmitError::execution)?,
        })
    }

    fn queue(
        &mut self,
        core: &HeadLaunchCore,
        workspace: &WorkspaceLease,
        output: &OutputLease,
    ) -> Result<(DeviceCompletion, HeadOutput), SubmitError> {
        let decoder = &self.definition.decoder;
        let draft = self
            .definition
            .draft
            .as_ref()
            .expect("draft program definition");
        let batch = core.batch();
        let entry = batch.upload();
        let block = batch.chain().next();
        let steps = batch.steps();
        let actual_slots = batch.actual_slots();
        let slots = if block.is_some() {
            row_class(actual_slots).ok_or_else(|| invalid("draft slots have no class"))?
        } else {
            0
        };
        let (prepared, runs) = match &mut self.graphs.executable {
            Executable::Rnn(rnn) => {
                return rnn.execute(
                    core,
                    &self.graphs.embedding,
                    slots,
                    workspace,
                    output,
                    &self.windows,
                    &self.waiter,
                    self.bank.as_ref(),
                    &self.graphs.charges,
                );
            }
            Executable::Blocks { prepared, runs } => (prepared, runs),
        };
        let crate::HeadState::Owned {
            advances,
            conditioning,
            windowed,
        } = core.state()
        else {
            return Err(invalid("draft batch has no state advance"));
        };
        let class = DraftGraphClass {
            entry_rows: entry.class.rows() as u64,
            slots: slots as u64,
            proposals: steps as u64,
            shaped: draft.method.variant().samples_proposals()
                && block
                    .as_ref()
                    .is_some_and(|b| b.shaping[..b.select_rows.len()].iter().any(shapes)),
            windowed: block.is_some() || *windowed,
            device: matches!(conditioning, crate::HeadConditioning::Features { .. }),
        };
        let Preparation::Blocks(classes) = &prepared.preparation else {
            unreachable!("non-RNN binding")
        };
        let ports = &classes
            .get(&class)
            .ok_or_else(|| invalid(format!("draft class {class:?} was not prepared")))?
            .ports;
        let bound = runs.get_mut(&class).expect("every prepared class bound");
        let mut bindings = bound.run.bind(workspace, output).map_err(invalid)?;
        for (p, tensor) in &bound.fixed {
            bindings.set(*p, tensor)
        }
        if class.slots > 0
            && matches!(&draft.method, DraftMethod::LiLiCorr { .. })
            && self.graphs.embedding.device().is_some()
        {
            bindings.set_table(token_table(draft), &self.graphs.embedding);
        }
        match conditioning {
            crate::HeadConditioning::Rows(rows) => {
                let mut bytes =
                    Vec::with_capacity((class.entry_rows * decoder.hidden * 4) as usize);
                for row in rows {
                    bytes.extend(widen(row.bytes(), decoder.activation_dtype));
                }
                if bytes.len() != entry.actual_rows * decoder.hidden as usize * 4 {
                    return Err(invalid("draft conditioning bytes differ from entry rows"));
                }
                bytes.resize((class.entry_rows * decoder.hidden * 4) as usize, 0);
                bindings
                    .write(ports.conditioning, &bytes)
                    .map_err(invalid)?;
            }
            crate::HeadConditioning::Features {
                current,
                previous: None,
            } => {
                let features = current
                    .tensor()
                    .slice_leading(0, class.entry_rows)
                    .map_err(SubmitError::from)?;
                bindings.set(ports.conditioning, &features);
            }
            _ => return Err(invalid("draft conditioning differs from its class")),
        }
        let planes = advances
            .first()
            .ok_or_else(|| invalid("draft batch has no state advance"))?
            .bindings()
            .history;
        for (i, layer) in ports.layers.iter().enumerate() {
            let Some(layer) = layer else { continue };
            let domain = bind_history(&mut bindings, &layer.history, planes, i)?;
            let controls = PassControls::new(
                &entry,
                domain,
                class.entry_rows as usize,
                1,
                None,
                None,
                None,
            )?;
            write_controls(&mut bindings, layer.injection, controls)?;
            if let (Some(pass), Some(upload)) = (layer.block, block.as_ref()) {
                let controls = PassControls::new(
                    upload,
                    domain,
                    pass.m as usize,
                    pass.segments as usize,
                    Some(draft.block_attention[i]),
                    self.windows[i],
                    usize::try_from(draft.block_size).ok(),
                )?;
                write_controls(&mut bindings, pass, controls)?;
            }
        }
        let selected = if let (Some(proposals), Some(block)) = (&ports.proposals, block.as_ref()) {
            let m = slots * draft.block_rows(class.proposals) as usize;
            let tokens = (0..m)
                .map(|i| {
                    block
                        .tokens
                        .get(i)
                        .copied()
                        .filter(|_| i < block.actual_rows)
                        .unwrap_or(-1)
                })
                .collect::<Vec<_>>();
            let rows = self.graphs.embedding.indices(&tokens).map_err(invalid)?;
            bindings
                .write(proposals.inputs, &i32_bytes(rows))
                .map_err(invalid)?;
            proposals.bind(
                &mut bindings,
                draft,
                &entry,
                block,
                steps,
                slots,
                actual_slots,
            )?;
            HeadOutput::Proposals(HeadSelections {
                tokens: output.publish_selection(
                    bindings.tensor(proposals.packed).clone(),
                    bindings.tensor(proposals.tokens).clone(),
                    proposals.status.map(|port| bindings.tensor(port).clone()),
                ),
                confidence: proposals
                    .confidence
                    .map(|port| output.publish(bindings.tensor(port).clone())),
            })
        } else {
            HeadOutput::Causal
        };
        let completion = ports
            .weights
            .submit(
                &mut bound.run,
                bindings,
                &self.waiter,
                self.bank.as_ref(),
                &self.graphs.charges,
            )?;
        Ok((completion, selected))
    }
}

/// The entry segment of every actual slot is nonempty by batch
/// construction. Its last token anchors the corresponding proposal block.
pub(super) fn anchor_rows(segments: &[[i32; 2]]) -> impl Iterator<Item = i32> + '_ {
    segments.iter().map(|&[start, end]| {
        assert!(
            start >= 0 && start < end,
            "a draft anchor requires a nonempty segment"
        );
        end - 1
    })
}

impl Proposals {
    /// Convert slot-major host metadata to step-major selections. Padded
    /// slots repeat row zero and never enter the returned active prefix.
    fn bind(
        &self,
        b: &mut DraftBindings,
        draft: &DraftDefinition,
        entry: &TargetBatchUpload<'_>,
        block: &TargetBatchUpload<'_>,
        steps: usize,
        slots: usize,
        actual: usize,
    ) -> Result<(), SubmitError> {
        let packed = |k: usize, s: usize| if s < actual { s * steps + k } else { 0 };
        let order = (0..steps)
            .flat_map(|k| (0..slots).map(move |s| packed(k, s)))
            .collect::<Vec<_>>();
        let width = draft.block_rows(steps as u64);
        let rows = if matches!(self.selection, Selection::Corrected { .. }) {
            (0..slots as u64)
                .flat_map(|slot| {
                    (0..draft.max_proposals()).map(move |k| slot * width + draft.proposal_row(k))
                })
                .map(|i| i32::try_from(i).map_err(|_| invalid("proposal row overflow")))
                .collect::<Result<Vec<_>, _>>()?
        } else {
            order
                .iter()
                .map(|&i| {
                    let out = *block
                        .select_rows
                        .get(i)
                        .ok_or_else(|| invalid("missing draft selection"))?;
                    block
                        .out_rows
                        .get(out as usize)
                        .copied()
                        .ok_or_else(|| invalid("missing draft output row"))
                })
                .collect::<Result<Vec<_>, _>>()?
        };
        b.write(self.rows, &i32_bytes(rows)).map_err(invalid)?;
        match &self.selection {
            Selection::Parallel(selection) => selection.write(b, block, &order).map_err(invalid)?,
            Selection::Markov { anchors, .. } | Selection::Path { anchors } => {
                let values = (0..slots).map(|s| {
                    block
                        .tokens
                        .get(s * width as usize)
                        .copied()
                        .filter(|_| s < actual)
                        .unwrap_or(-1)
                });
                b.write(*anchors, &i32_bytes(values)).map_err(invalid)?;
                if let Selection::Markov { stages, .. } = &self.selection {
                    for (stage, indices) in stages.iter().zip(order.chunks_exact(slots)) {
                        stage.write(b, block, indices).map_err(invalid)?;
                    }
                }
            }
            Selection::Corrected { anchor_rows: port } => {
                let last = anchor_rows(&entry.segments[..actual])
                    .chain(std::iter::repeat_n(0, slots - actual));
                b.write(*port, &i32_bytes(last)).map_err(invalid)?;
            }
        }
        Ok(())
    }
}

impl HeadProgram for NativeDraftProgram {
    type Submission = DeviceSubmission<HeadLaunchCore, (WorkspaceLease, OutputLease), HeadOutput>;
    fn submit(
        &mut self,
        mut launch: ValidatedHeadLaunch,
    ) -> Result<Self::Submission, (SubmitError, ValidatedHeadLaunch)> {
        let queued = {
            let (core, workspace, output) = launch.execution_parts_mut();
            self.queue(core, workspace, output)
        };
        match queued {
            Err(error) => Err((error, launch)),
            Ok((completion, output)) => {
                let (core, workspace, lease) = launch.into_submission_parts();
                Ok(DeviceSubmission::new(
                    completion,
                    core,
                    (workspace, lease),
                    output,
                ))
            }
        }
    }
}

#[cfg(test)]
mod tests;
