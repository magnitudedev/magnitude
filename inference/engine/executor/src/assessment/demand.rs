//! Logical work of the serving graph. A region may execute several entries or
//! split one entry over multiple launches. Launch pricing follows the selected
//! region plan independently of this census.

use super::AssessmentError;
use super::launches::{
    Kernel, Launches, QuoteTarget, routed_nodes, target_inputs, target_launches,
};
use crate::operators::compiled::ReadoutHeadStageNodes;
use crate::operators::streams::{BlockStreams, SinkhornBinding};
use crate::programs::decoder::{
    BlockRecurrentSlots, BlockStageNodes, FfnStageNodes, MixerStageNodes, StepGraphLayout,
    block_ngram_slots, block_recurrent_slots,
};
use crate::{
    AssessmentGraphResourceBounds, CandidatesBinding, GraphError, MixerProgramSlot, ModelLoadPlan,
    PlannedMethod, ResourceCapacity, ResourceLimits, ResourcePlanner, TargetProgramPlan,
    WeightPlan,
};
use magnitude_cost_model::{Census, LayerCall, RoutedCall};
use magnitude_family_contracts::{ModelDefinition, ProgressivePlane, WeightKind, WeightScope};
use magnitude_state::{HistoryDomainLayout, KvCodec, LayerRef, ModelStateLayout};
use seismic::kernel::StepNodeId;
use seismic::measure::pricing::{Bytes, Flops, Format, HistoryRead, Layout, RoutedSlabs, Work};
use seismic::{BackendName, Element, PrecisionContract};

mod draft;
pub(crate) use draft::draft_demand_direct;
pub use draft::{DraftDemand, DraftWidthDemand};

/// An amount of one weight format's, summed per format.
trait PerFormat {
    /// What the amounts are, as an overflow names them.
    const WHAT: &'static str;
    fn format(&self) -> Format;
    fn amount(&mut self) -> &mut u64;
}

impl PerFormat for Bytes {
    const WHAT: &'static str = "weight bytes";
    fn format(&self) -> Format {
        self.format
    }
    fn amount(&mut self) -> &mut u64 {
        &mut self.bytes
    }
}

impl PerFormat for Flops {
    const WHAT: &'static str = "matmul FLOPs";
    fn format(&self) -> Format {
        self.format
    }
    fn amount(&mut self) -> &mut u64 {
        &mut self.flops
    }
}

/// `item` added to `into`'s entry of its format.
fn add<T: PerFormat>(into: &mut Vec<T>, mut item: T) -> Result<(), AssessmentError> {
    match into
        .iter_mut()
        .find(|entry| entry.format() == item.format())
    {
        Some(entry) => {
            let sum = entry
                .amount()
                .checked_add(*item.amount())
                .ok_or_else(|| demand_error(format!("{} overflow", T::WHAT)))?;
            *entry.amount() = sum;
        }
        None => into.push(item),
    }
    Ok(())
}

/// One call of the step: its entry, its work, and where it is a streamed
/// layer's call its gates price (its routed picks or its hint launch),
/// that layer's ([`LayerCall`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub kernel: Kernel,
    pub work: Work,
    pub layer: Option<LayerCall>,
}

/// One plain target decode step, call by call.
#[derive(Clone, Debug, PartialEq)]
pub struct DecodeDemand {
    pub calls: Vec<Call>,
    pub launches: Launches,
    /// The submissions the step's calls end beyond its own: its streamed
    /// layers' parks and publications where the backend's parks are
    /// submission boundaries, each a submit and a wait beside device time.
    pub boundaries: u64,
}

impl DecodeDemand {
    /// Clone the shared, class-lazy dispatch quotes with the work census.
    pub fn census(&self) -> Census {
        Census::new(
            self.calls
                .iter()
                .map(|call| (call.work.clone(), call.layer)),
            self.boundaries,
            self.launches.clone(),
        )
    }
}

/// A weight format as the cost model keys it: its element's storage name.
pub fn format_of(element: Element) -> Format {
    Format(element.name())
}

/// The element a weight format names: its storage, registered under the
/// name [`format_of`] keys it by.
///
/// # Panics
/// Where no storage is registered under the name: every format is one
/// [`format_of`] named.
pub(crate) fn element_of(format: Format) -> Element {
    Element::named(format.0).unwrap_or_else(|| {
        panic!(
            "invariant violated: format {:?} names no registered storage",
            format.0
        )
    })
}

/// A history layout as the cost model keys it: its codec's identity.
pub fn layout_of(codec: KvCodec) -> Layout {
    Layout(codec.identity())
}

fn demand_error(message: impl Into<String>) -> AssessmentError {
    AssessmentError::Demand(message.into())
}

fn usize_bytes(bytes: usize) -> Result<u64, AssessmentError> {
    u64::try_from(bytes).map_err(|_| demand_error("state bytes exceed u64"))
}

fn product(left: u64, right: u64, what: &str) -> Result<u64, AssessmentError> {
    left.checked_mul(right)
        .ok_or_else(|| demand_error(format!("{what} overflow")))
}

/// The bytes of one row of `layer`'s component in `domain`, when it has one.
fn component_row_bytes(
    domain: &HistoryDomainLayout,
    layer: LayerRef,
) -> Result<Option<u64>, AssessmentError> {
    domain
        .components()
        .iter()
        .find(|component| component.layer == layer)
        .map(|component| {
            component.planes().iter().try_fold(0u64, |total, plane| {
                total
                    .checked_add(usize_bytes(plane.row_bytes)?)
                    .ok_or_else(|| demand_error("history row bytes overflow"))
            })
        })
        .transpose()
}

/// What one decode row of `layer`'s attention reads: its history's bytes per
/// token and, for a window domain, the most tokens it reads.
fn history_read(
    domains: &[HistoryDomainLayout],
    layer: LayerRef,
) -> Result<(u64, Option<u64>), AssessmentError> {
    for domain in domains {
        let window = match domain {
            HistoryDomainLayout::Token { .. } => None,
            HistoryDomainLayout::Window { rows, .. } => Some(usize_bytes(*rows)?),
            HistoryDomainLayout::Block { .. } => continue,
            HistoryDomainLayout::Shared { source, layers } => {
                if layers.contains(&layer) {
                    return history_read(domains, *source);
                }
                continue;
            }
        };
        if let Some(row_bytes) = component_row_bytes(domain, layer)? {
            return Ok((row_bytes, window));
        }
    }
    Err(demand_error(format!(
        "attention layer {layer:?} has no history"
    )))
}

fn block_component(
    domains: &[HistoryDomainLayout],
    layer: LayerRef,
) -> Result<(u64, u64), AssessmentError> {
    for domain in domains {
        if let HistoryDomainLayout::Shared { source, layers } = domain {
            if layers.contains(&layer) {
                return block_component(domains, *source);
            }
        }
        if let HistoryDomainLayout::Block { rate, .. } = domain {
            if let Some(row_bytes) = component_row_bytes(domain, layer)? {
                let rate = u64::try_from(*rate)
                    .map_err(|_| demand_error("Block domain rate exceeds u64"))?;
                return Ok((row_bytes, rate));
            }
        }
    }
    Err(demand_error(format!("{layer:?} has no Block-domain rows")))
}

fn bank_bytes(
    layout: &ModelStateLayout,
    first: usize,
    count: usize,
    index: usize,
) -> Result<u64, AssessmentError> {
    layout
        .target_recurrent
        .get(first..first + count)
        .ok_or_else(|| demand_error(format!("block {index} has no recurrent state")))?
        .iter()
        .try_fold(0u64, |total, component| {
            total
                .checked_add(usize_bytes(component.bytes().map_err(demand_error)?)?)
                .ok_or_else(|| demand_error("recurrent state bytes overflow"))
        })
}

fn accumulate(value: &mut u64, increment: u64, what: &str) -> Result<(), AssessmentError> {
    *value = value
        .checked_add(increment)
        .ok_or_else(|| demand_error(format!("{what} overflow")))?;
    Ok(())
}

/// A table access pays for the gathered rows. A host-fed import additionally
/// transfers those rows in the upload representation.
fn add_table_rows(work: &mut Work, weight: &WeightPlan, rows: u64) -> Result<(), AssessmentError> {
    let row = |element: Element| {
        element
            .canonical_byte_len(&[1, weight.table_width()])
            .map_err(|error| demand_error(format!("{:?} row: {error}", weight.role)))
    };
    accumulate(
        &mut work.row_bytes,
        product(row(weight.resident)?, rows, "table rows")?,
        "table bytes",
    )?;
    if weight.streamed().is_some() && !weight.stored_in_slots() {
        accumulate(
            &mut work.upload_row_bytes,
            product(row(weight.upload)?, rows, "uploaded rows")?,
            "upload bytes",
        )?;
    }
    Ok(())
}

/// The leading axis of every routed port indexes an expert. The backing
/// store may hold only a subset, so charge a record in the selected format
/// independently of the number of physical slots.
fn add_expert(
    work: &mut Work,
    element: Element,
    shape: &[u64],
    matmul: bool,
    scale: Option<&crate::WeightScalePlan>,
    (experts, selected): (u64, u64),
) -> Result<(), AssessmentError> {
    let (_, record) = shape
        .split_first()
        .ok_or_else(|| demand_error("expert weight has no record axis"))?;
    let mut slab = vec![1];
    slab.extend_from_slice(record);
    let bytes = element
        .canonical_byte_len(&slab)
        .map_err(|error| demand_error(format!("expert record: {error}")))?;
    let slabs = work.experts.get_or_insert_with(|| RoutedSlabs {
        experts,
        selected,
        slab_bytes: vec![],
        slab_flops: vec![],
    });
    if (slabs.experts, slabs.selected) != (experts, selected) {
        return Err(demand_error("one call mixes two routed domains"));
    }
    let format = format_of(element);
    add(&mut slabs.slab_bytes, Bytes { format, bytes })?;
    if let Some(scale) = scale {
        let bytes = scale
            .resident_bytes
            .checked_div(scale.extent)
            .ok_or_else(|| demand_error("empty expert scale"))?;
        add(
            &mut slabs.slab_bytes,
            Bytes {
                format: format_of(Element::f32()),
                bytes,
            },
        )?;
    }
    if matmul {
        let elements = crate::planning::elements(record)
            .ok_or_else(|| demand_error("expert matrix overflow"))?;
        add(
            &mut slabs.slab_flops,
            Flops {
                format,
                flops: product(2, elements, "expert FLOPs")?,
            },
        )?;
    }
    Ok(())
}

/// Charge only contracting roles as matrix work. Tables, normalization,
/// biases and per-expert scales can also have rank two.
fn contracts(kind: WeightKind) -> bool {
    use WeightKind::*;
    matches!(
        kind,
        Query
            | QueryGate
            | QueryDown
            | QueryKeys
            | AttentionGate
            | Key
            | Value
            | RelativeQuery
            | MessageController { .. }
            | KeyShortConvDynamic
            | ValueShortConvDynamic
            | AttentionOutput
            | AttentionOutputGrouped
            | PooledProjection
            | PooledGate
            | IndexerQuery
            | IndexerKey
            | IndexerKeyGate
            | IndexerHeadWeights
            | RecurrentQueryKeyValue
            | RecurrentGate
            | RecurrentGateUp
            | RecurrentAlpha
            | RecurrentAlphaUp
            | RecurrentBeta
            | RecurrentOutput
            | ShortConvInputGate
            | ShortConvValue
            | ShortConvOutputGate
            | StateSpaceProjection
            | DenseGate
            | DenseUp
            | DenseDown
            | Router
            | SharedRouter
            | ExpertGate
            | ExpertUp
            | ExpertDown
            | LatentDown
            | LatentUp
            | SharedGate
            | SharedUp
            | SharedDown
            | PerLayerGate
            | PerLayerModelProjection
            | PerLayerProjection
            | NGramKey
            | NGramValue
            | NGramGate
            | Output
            | OutputCentroids
            | DraftOutput
            | HyperConnectionDown
            | HyperConnectionUp
            | HyperConnectionInject
            | HyperConnectionFunction
            | HeadCombine
            | HeadInputProjection
            | HeadChainProjection
            | DraftFusion
            | DraftContextKey
            | DraftContextValue
            | MarkovProjection
            | MarkovRnnWeight
            | MarkovHiddenOutWeight
            | ConfidenceWeight
            | ConvolutionProjection
            | SelectorHidden
    )
}

pub(super) fn add_weight(
    work: &mut Work,
    weight: &WeightPlan,
    routed: Option<(u64, u64)>,
) -> Result<(), AssessmentError> {
    use WeightKind::*;
    let kind = weight.role.kind;
    match kind {
        Embedding | PerLayerTable | MarkovEmbedding | DraftMaskEmbedding | SelectorPredecessor
        | SelectorSuccessor => return add_table_rows(work, weight, 1),
        ExpertGate | ExpertUp | ExpertDown | ExpertOutputNorm | ExpertScale => {
            let domain =
                routed.ok_or_else(|| demand_error(format!("{kind:?} without routed geometry")))?;
            return add_expert(
                work,
                weight.resident,
                &weight.shape,
                contracts(kind),
                weight.scale.as_ref(),
                domain,
            );
        }
        _ => {}
    }
    add_weight_read(work, weight, &weight.shape, weight.resident_bytes)
}

/// Charge the projected view, including any accumulator-scale buffer.
fn add_weight_read(
    work: &mut Work,
    weight: &WeightPlan,
    shape: &[u64],
    bytes: u64,
) -> Result<(), AssessmentError> {
    let format = format_of(weight.resident);
    add(&mut work.weights, Bytes { format, bytes })?;
    if let Some(scale) = &weight.scale {
        add(
            &mut work.weights,
            Bytes {
                format: format_of(Element::f32()),
                bytes: scale.resident_bytes,
            },
        )?;
    }
    if contracts(weight.role.kind) || weight.role.kind == WeightKind::AttentionSinks && shape.len() == 2 {
        add_projection(work, format, shape)?;
    }
    Ok(())
}

fn add_projection(work: &mut Work, format: Format, shape: &[u64]) -> Result<(), AssessmentError> {
    let elements =
        crate::planning::elements(shape).ok_or_else(|| demand_error("matrix size overflow"))?;
    add(
        &mut work.row_flops,
        Flops {
            format,
            flops: product(2, elements, "matmul FLOPs")?,
        },
    )
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct DecodeGraph {
    layout: StepGraphLayout,
    entries: Vec<Kernel>,
}

/// Both execution forms are built from the same logical step as serving.
/// A bank placement may switch from streamed to resident after assessment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TargetCensus {
    limits: ResourceLimits,
    backend: BackendName,
    pub(crate) precision: PrecisionContract,
    graph: DecodeGraph,
    resident: Option<DecodeGraph>,
}

impl TargetCensus {
    pub(crate) fn derive(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &TargetProgramPlan,
        limits: ResourceLimits,
        backend: BackendName,
        precision: PrecisionContract,
    ) -> Result<Self, GraphError> {
        // The alternative placement affects demand estimates only. It has no
        // authority to add unselected programs to the load's inventory.
        let build = |resident| -> Result<DecodeGraph, GraphError> {
            let plan = plan.clone().with_expert_residency(resident);
            let inputs = target_inputs(
                &definition.decoder,
                &plan,
                load,
                limits,
                1,
                &precision,
            )
            .map_err(GraphError::Invalid)?;
            let entries = inputs
                .regions
                .entry_specs
                .iter()
                .map(|region| Kernel::named(&region.entry_name))
                .collect();
            Ok(DecodeGraph {
                layout: inputs.layout,
                entries,
            })
        };
        let graph = build(false)?;
        let resident = plan
            .blocks()
            .iter()
            .any(|block| block.bank().is_some())
            .then(|| build(true))
            .transpose()?;
        Ok(Self {
            limits,
            backend,
            precision,
            graph,
            resident,
        })
    }
}

fn mixer_projection(nodes: MixerStageNodes) -> StepNodeId {
    match nodes {
        MixerStageNodes::BlockAttention(n) => n.query,
        MixerStageNodes::Attention(n) => n.project,
        MixerStageNodes::Recurrent(n) => n.project,
        MixerStageNodes::StateSpace(n) => n.project,
        MixerStageNodes::ShortConv(n) => n.project,
    }
}

/// Resolve an input's consumer by its model role and typed stage handles.
/// In particular a rank-three nonexpert projection stays a whole weight.
fn block_consumer(
    block: &BlockStageNodes,
    kind: WeightKind,
    sublayer: u32,
    branch: Option<u32>,
) -> Option<StepNodeId> {
    use WeightKind::*;
    let mixer = block.mixer;
    if let MixerStageNodes::BlockAttention(n) = mixer {
        use magnitude_family_contracts::{BlockAttentionStream, MessageControllerPart};
        let streams = if sublayer == 0 { n.input } else { n.ffn_input };
        let stream = |s| streams[match s {
            BlockAttentionStream::Shared | BlockAttentionStream::Query => 0,
            BlockAttentionStream::Key => 1,
            BlockAttentionStream::Value => 2,
        }];
        match kind {
            BlockAttentionQuery(s) => return stream(s)?.mix,
            BlockAttentionInputNorm(s) => return stream(s)?.norm,
            CrossPassQuery(s) => return Some(stream(s)?.controller?.message),
            MessageController { stream: s, part } => {
                let c = stream(s)?.controller?;
                return Some(match part {
                    MessageControllerPart::Down => c.down,
                    MessageControllerPart::Gain => c.gain,
                    MessageControllerPart::Forget => c.forget,
                });
            }
            PostShortConv if sublayer == 1 => return block.ffn_post,
            _ if sublayer == 0 => return Some(match kind {
                InputNorm => n.input[0]?.norm?,
                Query => n.query,
                Key => n.key,
                Value => n.value,
                KeyShortConv => n.key_conv,
                ValueShortConv => n.value_conv,
                KeyShortConvDynamic => n.key_taps?,
                ValueShortConvDynamic => n.value_taps?,
                AttentionGate => n.gate,
                AttentionSinks => n.sinks,
                RelativeQuery => n.relative,
                QueryNorm | RelativeQueryNorm => n.prep,
                RelativeBiasProjection => n.kv,
                AttentionOutput => n.output,
                PostShortConv => n.post,
                _ => return None,
            }),
            _ => {}
        }
    }
    if matches!(
        kind,
        HyperConnectionNorm
            | HyperConnectionDown
            | HyperConnectionUp
            | HyperConnectionInject
            | HyperConnectionFunction
            | HyperConnectionBase
            | HyperConnectionScale
    ) {
        let nodes = if sublayer == 0 {
            block.mixer_stream_mix
        } else {
            block.ffn_stream_mix
        }?;
        return Some(if kind == HyperConnectionUp {
            nodes.tail()
        } else {
            nodes.primary
        });
    }
    if sublayer == 0 {
        if matches!(kind, PostNorm | ResidualScale | LayerScale) {
            return Some(block.mixer_tail.unwrap_or_else(|| mixer.tail_node()));
        }
        return Some(match (mixer, kind) {
            (MixerStageNodes::Attention(n), AttentionOutput) => n.output,
            (MixerStageNodes::Attention(n), AttentionOutputGrouped) => n.grouped_output?,
            (MixerStageNodes::Attention(n), QueryDown) => n.rank?.down,
            (MixerStageNodes::Attention(n), QueryDownNorm) => n.rank?.up,
            (MixerStageNodes::Attention(n), Query | QueryGate) => n.rank.map_or(n.project, |rank| rank.up),
            (MixerStageNodes::Attention(n), QueryKeys) => n.absorb?,
            (MixerStageNodes::Attention(n), KeyNorm) => n.append.unwrap_or(n.kv),
            (MixerStageNodes::Attention(n), AttentionSinks | QueryNorm) => n.kv,
            (MixerStageNodes::Attention(n), PooledProjection | PooledGate) => n.picked?.own?.project,
            (MixerStageNodes::Attention(n), PooledNorm) => n.picked?.own?.pool,
            (MixerStageNodes::Attention(n), IndexerQuery) => match n.picked {
                Some(picked) => picked.query,
                None => n.selection?.project.unwrap_or(n.project),
            },
            (MixerStageNodes::Attention(n), IndexerKey) => match n.picked {
                Some(picked) => picked.own?.key_project,
                None => n.selection?.project.unwrap_or(n.project),
            },
            (MixerStageNodes::Attention(n), IndexerQueryNorm) => match n.picked {
                Some(picked) => picked.score,
                None => n.selection?.score,
            },
            (MixerStageNodes::Attention(n), IndexerHeadWeights) => match n.picked {
                Some(picked) => picked.heads?,
                None => n.selection?.auxiliary?,
            },
            (MixerStageNodes::Attention(n), IndexerKeyNorm | IndexerKeyNormBias) => match n.picked {
                Some(picked) => picked.own?.keys,
                None => n.selection?.pool,
            },
            (MixerStageNodes::Attention(n), IndexerKeyGate) => n.selection?.auxiliary?,
            (MixerStageNodes::Attention(n), IndexerKeyGatePosition) => n.selection?.pool,
            (MixerStageNodes::ShortConv(n), RecurrentConvolution | RecurrentConvolutionBias) => {
                n.conv
            }
            (MixerStageNodes::ShortConv(n), RecurrentOutput) => n.output,
            (MixerStageNodes::Recurrent(n), RecurrentGateUp) => n.expand?.gate,
            (MixerStageNodes::Recurrent(n), RecurrentAlphaUp) => n.expand?.decay,
            (MixerStageNodes::Recurrent(n), RecurrentOutput) => n.output,
            (
                MixerStageNodes::Recurrent(n),
                RecurrentConvolution
                | RecurrentConvolutionBias
                | RecurrentDecay
                | RecurrentTimeBias
                | RecurrentNorm,
            ) => n.step,
            (MixerStageNodes::StateSpace(n), RecurrentOutput) => n.output,
            (MixerStageNodes::StateSpace(n), StateSpaceNorm) => n.gate,
            (
                MixerStageNodes::StateSpace(n),
                RecurrentConvolution
                | RecurrentConvolutionBias
                | RecurrentDecay
                | RecurrentTimeBias
                | StateSpaceSkip,
            ) => n.step,
            _ => mixer_projection(mixer),
        });
    }
    match kind {
        NGramTable => return Some(block.ngram?.lookup),
        NGramKey => return Some(block.ngram?.project_key),
        NGramValue => return Some(block.ngram?.project_value),
        NGramGate | NGramKeyNorm | NGramQueryNorm => return Some(block.ngram?.gate),
        NGramConvolutionNorm | NGramConvolution => return Some(block.ngram?.apply),
        PerLayerGate => return Some(block.per_layer?.gate),
        PerLayerProjection => return Some(block.per_layer?.project),
        PostNorm if sublayer > 1 => return Some(block.per_layer?.post_norm),
        _ => {}
    }
    let ffn = block.ffn?;
    if matches!(kind, PostNorm | ResidualScale | LayerScale) {
        return Some(block.ffn_tail.unwrap_or_else(|| ffn.tail_node()));
    }
    let general = match ffn {
        FfnStageNodes::Dense(n) => {
            return Some(if kind == DenseDown {
                n.output
            } else {
                n.expand
            });
        }
        FfnStageNodes::Parallel(n)
            if branch == Some(0) || matches!(kind, DenseGate | DenseUp | DenseDown) =>
        {
            return Some(if kind == DenseDown {
                n.dense_down
            } else {
                n.dense_expand
            });
        }
        FfnStageNodes::Routed(n) => {
            return Some(match kind {
                ExpertUp | ExpertGate => n.experts,
                ExpertDown | ExpertScale | ExpertOutputNorm | SharedDown | SharedOutputNorm => {
                    n.output
                }
                SharedGate | SharedUp => n.shared_expand.unwrap_or(n.experts),
                _ => n.route,
            });
        }
        FfnStageNodes::GeneralRouted(n) => n,
        FfnStageNodes::Parallel(n) => n.routed,
    };
    Some(match kind {
        ExpertUp | ExpertGate => general.experts,
        ExpertDown => general.down_projection(),
        ExpertOutputNorm => general.group_norm.unwrap_or(general.combine),
        LatentDown => general.latent_down?,
        LatentUp => general.latent_up?,
        SharedUp | SharedGate => general.shared_expand?,
        SharedDown => general.shared_output?,
        SharedOutputNorm => general.shared_norm?,
        InputNorm => general.shared_expand.unwrap_or(general.select),
        _ => general.select,
    })
}

fn entry_consumer(layout: &StepGraphLayout, kind: WeightKind) -> Option<StepNodeId> {
    use WeightKind::*;
    match kind {
        Embedding => Some(layout.entry.embedding),
        EntryNorm => layout.entry.norm,
        BlockAttentionQuery(_) => layout.block_attention.as_ref()?.exit,
        PerLayerTable | PerLayerProjectionNorm => layout.entry_per_layer_inputs,
        PerLayerModelProjection => layout.entry_per_layer_proj,
        HyperConnectionUp => layout.exit_stream_mix.map(|n| n.tail()),
        HyperConnectionNorm
        | HyperConnectionDown
        | HyperConnectionInject
        | HyperConnectionFunction
        | HyperConnectionBase
        | HyperConnectionScale => layout.exit_stream_mix.map(|n| n.primary),
        OutputNorm => layout.readout_sample?.features.or(layout.readout_node),
        Output | OutputCentroids => layout.readout_node,
        OutputPlane(plane) => Some(match layout.readout_sample?.head? {
            ReadoutHeadStageNodes::Single(node) => node,
            ReadoutHeadStageNodes::Certified { top, refine, exact } => match plane {
                ProgressivePlane::Top | ProgressivePlane::Scales | ProgressivePlane::Radius => top,
                ProgressivePlane::Next => refine,
                ProgressivePlane::Rest => exact,
            },
        }),
        RotaryDivisors => layout.blocks.first().map(|b| mixer_projection(b.mixer)),
        _ => None,
    }
}
fn add_f32_rows(work: &mut Work, count: u64) -> Result<(), AssessmentError> {
    accumulate(
        &mut work.row_bytes,
        product(4, count, "F32 row bytes")?,
        "row bytes",
    )
}

fn add_stream_rows(
    work: &mut Work,
    streams: u64,
    hidden: u64,
    join: bool,
) -> Result<(), AssessmentError> {
    let copies = if join { 2 } else { 1 };
    let mut channels = product(copies, streams, "stream copies")?;
    accumulate(&mut channels, 1, "residual row")?;
    add_f32_rows(work, product(channels, hidden, "stream elements")?)
}

fn sinkhorn(work: &mut Work, binding: SinkhornBinding) -> Result<(), AssessmentError> {
    let SinkhornBinding {
        hidden,
        streams,
        mixing,
        ..
    } = binding;
    let ss = product(streams, streams, "sinkhorn combinations")?;
    for elements in [
        product(streams, hidden, "sinkhorn stream elements")?,
        hidden,
        product(binding.carried(), streams, "sinkhorn pre elements")?,
        streams,
        ss,
    ] {
        add_f32_rows(work, elements)?;
    }
    let normalizations =
        product(2, u64::from(mixing.iterations), "sinkhorn normalizations")?.saturating_sub(1);
    let flops = product(
        product(2, normalizations, "sinkhorn FLOPs")?,
        ss,
        "sinkhorn FLOPs",
    )?;
    add(
        &mut work.row_flops,
        Flops {
            format: format_of(Element::f32()),
            flops,
        },
    )
}

fn attention(
    calls: &mut [Call],
    nodes: crate::programs::decoder::AttentionFullStageNodes,
    binding: crate::AttentionBinding,
    layer: u32,
    layout: &ModelStateLayout,
    codec: KvCodec,
) -> Result<(), AssessmentError> {
    let (bytes_per_token, window) =
        history_read(&layout.target_history, LayerRef::Target(layer))?;
    let widths = binding.shape.widths;
    let heads = product(widths.kv_heads, widths.group, "attention heads")?;
    let flops_per_token = product(
        product(4, heads, "QK and PV")?,
        widths.width,
        "attention FLOPs",
    )?;
    // Model-rounded history remains dense even under a compressed store policy.
    let codec = if binding.history.encoding() == magnitude_state::HistoryEncoding::Dense {
        KvCodec::Dense
    } else {
        codec
    };
    let mut read = HistoryRead::dense(layout_of(codec), bytes_per_token, flops_per_token, window);
    let mut indexer = |idx: crate::IndexerBinding, keys, score: StepNodeId, topk: StepNodeId| {
        let (key_row, rate) = block_component(&layout.target_history, keys)?;
        let limit = match idx.candidates {
            CandidatesBinding::All | CandidatesBinding::Produce(_) => None,
            CandidatesBinding::Restrict(pool) => Some(pool.units()),
        };
        let ops = product(product(2, idx.heads, "indexer heads")?, idx.width, "indexer score FLOPs")?;
        let bytes = key_row.checked_add(4).ok_or_else(|| demand_error("indexer bytes overflow"))?;
        calls[score.0 as usize].work.history = Some(HistoryRead::units(bytes, ops, rate, limit));
        calls[topk.0 as usize].work.history = Some(HistoryRead::units(4, 0, rate, limit));
        Ok::<_, AssessmentError>(rate)
    };
    if let Some(sel) = binding.selection {
        read = read.selected(sel.shape.block, sel.indexer.top);
        let index = nodes.selection.ok_or_else(|| demand_error("missing attention indexer stage"))?;
        let keys = LayerRef::IndexKeys { block: layer, part: 0 };
        indexer(sel.indexer, keys, index.score, index.topk)?;
    }
    if let Some(source) = binding.picked {
        let (bytes, rate) = block_component(
            &layout.target_history, LayerRef::Pooled { block: layer, part: source.part() },
        )?;
        read = read.with_picks(rate, widths.picks, bytes);
        if let Some(idx) = source.indexer() {
            let index = nodes.picked.ok_or_else(|| demand_error("missing picked indexer stage"))?;
            let keys = match source {
                crate::PickedBinding::Own(pool) => LayerRef::IndexKeys { block: layer, part: pool.part },
                crate::PickedBinding::Reindex { source, part, .. } => LayerRef::IndexKeys { block: source, part },
                crate::PickedBinding::Reused => unreachable!(),
            };
            let key_rate = indexer(idx, keys, index.score, index.topk)?;
            if key_rate != rate {
                return Err(demand_error("pooled index keys and rows disagree on rate"));
            }
            if let CandidatesBinding::Produce(pool) = idx.candidates {
                let stages = index.candidates.ok_or_else(|| demand_error("missing candidate producer"))?;
                calls[stages.blocks.0 as usize].work.history = Some(HistoryRead::units(4, 0, rate, None));
                calls[stages.topk.0 as usize].work.history =
                    Some(HistoryRead::candidate_blocks(rate, pool.block_units));
                add_f32_rows(&mut calls[stages.rows.0 as usize].work, pool.blocks)?;
            }
        }
    }
    calls[nodes.kv.0 as usize].work.history = Some(read);
    Ok(())
}

impl DecodeGraph {
    fn calls(
        &self,
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &TargetProgramPlan,
        codec: KvCodec,
        resident: bool,
    ) -> Result<Vec<Call>, AssessmentError> {
        let layout = &self.layout;
        let routed = routed_nodes(layout, load, resident);
        let mut calls = self
            .entries
            .iter()
            .enumerate()
            .map(|(index, kernel)| Call {
                kernel: kernel.clone(),
                work: Work::default(),
                layer: routed
                    .get(&index)
                    .map(|&(kind, layer)| LayerCall::Routed(RoutedCall { kind, layer })),
            })
            .collect::<Vec<_>>();
        let decoder = &definition.decoder;
        for &node in &layout.entry.conditioning {
            add_f32_rows(&mut calls[node.0 as usize].work, decoder.hidden)?;
        }
        if let Some(node) = layout.sample_node {
            add_f32_rows(
                &mut calls[node.0 as usize].work,
                load.target_readout_vocabulary(decoder),
            )?;
        }

        // Materialized weight plans are indexed by physical block. Repeated
        // logical visits each read their own inputs, even when storage aliases.
        let mut weights = vec![Vec::new(); decoder.blocks.len()];
        for weight in load.target() {
            let role = weight.role;
            let (sublayer, branch) = match role.scope {
                WeightScope::Target => {
                    // The packed head is retained as the reference of a
                    // qualified head. Its planes supply the physical bytes.
                    if role.kind == WeightKind::Output
                        && matches!(
                            plan.readout().head,
                            crate::planning::ReadoutHead::Qualified { .. }
                        )
                    {
                        continue;
                    }
                    if role.kind == WeightKind::OutputPlane(ProgressivePlane::Radius)
                        && matches!(
                            layout.readout_sample.and_then(|n| n.head),
                            Some(ReadoutHeadStageNodes::Single(_))
                        )
                    {
                        continue;
                    }
                    let node = entry_consumer(layout, role.kind)
                        .ok_or_else(|| demand_error(format!("no target stage for {role:?}")))?;
                    let work = &mut calls[node.0 as usize].work;
                    add_weight(work, weight, None)?;
                    // A progressive head still projects one logical matrix.
                    // The first pass covers every row. Subsequent refinements
                    // are data-dependent and have no static candidate count.
                    if role.kind == WeightKind::OutputPlane(ProgressivePlane::Top) {
                        let output = load
                            .planned_output(WeightScope::Target)
                            .ok_or_else(|| demand_error("missing progressive output descriptor"))?;
                        add_projection(work, format_of(output.resident), &output.shape)?;
                    }
                    continue;
                }
                WeightScope::TargetSublayer(index) => (index, None),
                WeightScope::TargetBranch { sublayer, branch } => (sublayer, Some(branch)),
                _ => continue,
            };
            weights
                .get_mut(sublayer.block as usize)
                .ok_or_else(|| demand_error(format!("weight outside decoder: {role:?}")))?
                .push((weight, sublayer.sublayer, branch));
        }

        let state = ModelStateLayout::derive(decoder, &[], codec, 0).map_err(demand_error)?;
        let recurrent = block_recurrent_slots(decoder);
        let ngrams = block_ngram_slots(decoder);
        for block in &layout.blocks {
            let index = block.block_index;
            let slot = &plan.blocks()[index];
            let routed = decoder.blocks[index]
                .sublayers
                .get(1)
                .and_then(|sublayer| crate::operators::routed::routed_ffn(&sublayer.op))
                .map(|ffn| (ffn.experts, ffn.selected));
            for &(weight, sublayer, branch) in &weights[index] {
                // A single descriptor can be consumed by multiple real
                // projection calls. Charge each read, including hidden-input
                // auxiliary projections and the picked query's rank norm.
                if sublayer == 0 {
                    if let (MixerStageNodes::Attention(n), MixerProgramSlot::Attention(binding)) =
                        (block.mixer, slot.mixer())
                    {
                        let mut charge = |node: StepNodeId| {
                            add_weight(&mut calls[node.0 as usize].work, weight, routed)
                        };
                        match weight.role.kind {
                            WeightKind::InputNorm => {
                                if let Some(sel) = n.selection {
                                    for node in sel.project.into_iter().chain(sel.auxiliary) { charge(node)?; }
                                }
                                if let Some(picked) = n.picked {
                                    for node in picked.heads.into_iter().chain(picked.own.map(|o| o.project)) {
                                        charge(node)?;
                                    }
                                }
                            }
                            WeightKind::QueryDownNorm => {
                                if let Some(picked) = n.picked { charge(picked.query)?; }
                            }
                            WeightKind::IndexerQuery if crate::operators::compiled::rank_indexer_query(&binding).is_some() => {
                                charge(n.rank.expect("query rank indexer").up)?;
                                continue;
                            }
                            _ => {}
                        }
                    }
                }
                let node = block_consumer(block, weight.role.kind, sublayer, branch)
                    .ok_or_else(|| demand_error(format!("no block stage for {:?}", weight.role)))?;
                if let MixerStageNodes::BlockAttention(n) = block.mixer {
                    match weight.role.kind {
                        // The inline relative projection reads only the visible prefix.
                        // Its bytes and dot products follow history depth below.
                        WeightKind::RelativeBiasProjection => continue,
                        WeightKind::InputNorm if sublayer == 0 => {
                            for stream in n.input.into_iter().flatten() {
                                let norm = stream.norm.expect("attention stream norm");
                                add_weight(&mut calls[norm.0 as usize].work, weight, routed)?;
                            }
                            continue;
                        }
                        _ => {}
                    }
                }
                let work = &mut calls[node.0 as usize].work;
                if weight.role.kind == WeightKind::NGramTable {
                    let binding = slot
                        .ngram()
                        .ok_or_else(|| demand_error("no n-gram table geometry"))?;
                    add_table_rows(work, weight, binding.heads())?;
                } else {
                    add_weight(work, weight, routed)?;
                }
            }

            let mut state_at = |node: StepNodeId, start, count| {
                let bytes = bank_bytes(&state, start, count, index)?;
                accumulate(
                    &mut calls[node.0 as usize].work.sequence_bytes,
                    bytes,
                    "recurrent state bytes",
                )
            };
            if let (Some(nodes), Some(slots)) = (block.ngram, ngrams[index]) {
                state_at(nodes.rows, slots.token_window, 1)?;
                if let Some(conv_window) = slots.conv_window {
                    state_at(nodes.apply, conv_window, 1)?;
                }
            }
            match (block.mixer, slot.mixer(), recurrent[index]) {
                (
                    MixerStageNodes::BlockAttention(n),
                    MixerProgramSlot::Attention(_),
                    BlockRecurrentSlots::BlockAttention { key, value, attention_post, ffn_post },
                ) => {
                    state_at(n.key_conv, key, 1)?;
                    state_at(n.value_conv, value, 1)?;
                    state_at(n.post, attention_post, 1)?;
                    state_at(block.ffn_post.expect("routed post-convolution"), ffn_post, 1)?;
                    let layer = u32::try_from(index).map_err(|_| demand_error("block index exceeds u32"))?;
                    let (bytes, window) = history_read(&state.target_history, LayerRef::Target(layer))?;
                    let magnitude_family_contracts::Operator::Attention(attn) =
                        &decoder.blocks[index].sublayers[0].op else { unreachable!() };
                    let flops = product(4, product(attn.heads, attn.width, "QK and PV")?, "attention FLOPs")?;
                    let rel = attn.relative_bias.as_ref().expect("admitted relative attention");
                    let rel_bytes = product(rel.d_rel, decoder.activation_dtype.bytes() as u64, "relative table row")?;
                    let rel_flops = product(2, product(attn.heads, rel.d_rel, "relative width")?, "relative projection")?;
                    calls[n.kv.0 as usize].work.history = Some(
                        HistoryRead::dense(layout_of(codec), bytes, flops, window)
                            .with_relative(rel.extent, rel_bytes, rel_flops),
                    );
                }
                (
                    MixerStageNodes::Attention(nodes),
                    MixerProgramSlot::Attention(binding),
                    BlockRecurrentSlots::None,
                ) => {
                    let layer = u32::try_from(index)
                        .map_err(|_| demand_error("block index exceeds u32"))?;
                    attention(&mut calls, nodes, binding, layer, &state, codec)?;
                }
                (
                    MixerStageNodes::Recurrent(n),
                    MixerProgramSlot::Recurrent(_),
                    BlockRecurrentSlots::GatedDelta { window, .. },
                ) => state_at(n.step, window, 3)?,
                (
                    MixerStageNodes::StateSpace(n),
                    MixerProgramSlot::StateSpace(_),
                    BlockRecurrentSlots::StateSpace { window, .. },
                ) => state_at(n.step, window, 3)?,
                (
                    MixerStageNodes::ShortConv(n),
                    MixerProgramSlot::ShortConv(_),
                    BlockRecurrentSlots::ShortConv { window },
                ) => state_at(n.conv, window, 1)?,
                _ => {
                    return Err(demand_error(format!(
                        "mixer and state disagree for block {index}"
                    )));
                }
            }
            if let Some(streams) = slot.block_streams() {
                let count = match streams {
                    BlockStreams::LowRank(binding) => binding.geometry.streams,
                    BlockStreams::Sinkhorn(binding) => {
                        for mix in [block.mixer_stream_mix, block.ffn_stream_mix]
                            .into_iter()
                            .flatten()
                        {
                            sinkhorn(&mut calls[mix.primary.0 as usize].work, binding)?;
                        }
                        binding.streams
                    }
                };
                for join in [block.mixer_stream_join, block.ffn_stream_join]
                    .into_iter()
                    .flatten()
                {
                    add_stream_rows(
                        &mut calls[join.0 as usize].work,
                        count,
                        decoder.hidden,
                        true,
                    )?;
                }
            }
        }
        if let Some(collapse) = layout.exit_stream_collapse {
            let binding = plan
                .blocks()
                .last()
                .and_then(|slot| slot.block_streams())
                .ok_or_else(|| demand_error("exit collapse without stream geometry"))?;
            let streams = match binding {
                BlockStreams::LowRank(binding) => binding.geometry.streams,
                BlockStreams::Sinkhorn(binding) => binding.streams,
            };
            add_stream_rows(
                &mut calls[collapse.0 as usize].work,
                streams,
                decoder.hidden,
                false,
            )?;
        }
        Ok(calls)
    }
}

impl DecodeDemand {
    pub(crate) fn from_census(
        definition: &ModelDefinition,
        draft: &crate::ExecutionPlanDraft,
        graph: &AssessmentGraphResourceBounds,
        target: QuoteTarget,
        resident: bool,
    ) -> Result<Self, AssessmentError> {
        Self::from_target(
            definition,
            draft.load(),
            draft.programs().target(),
            draft.policy().codec(),
            &graph.target.census,
            target,
            resident,
        )
    }

    fn from_target(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        plan: &TargetProgramPlan,
        codec: KvCodec,
        census: &TargetCensus,
        target: QuoteTarget,
        resident: bool,
    ) -> Result<Self, AssessmentError> {
        if target.backend() != census.backend {
            return Err(demand_error(
                "decode work and target use different backends",
            ));
        }
        let graph = if resident {
            census.resident.as_ref().unwrap_or(&census.graph)
        } else {
            &census.graph
        };
        let calls = graph.calls(definition, load, plan, codec, resident)?;
        let histories = graph.layout.blocks.iter().filter_map(|block| {
            let kv = block.mixer.history_node()?;
            let read = calls[kv.0 as usize].work.history.expect("attention stage has a history demand");
            Some((block.block_index, read))
        }).collect();
        let launches = target_launches(&definition.decoder, plan, load, census.limits, target, resident, histories);
        let boundaries = if census.backend.parks_in_kernels() {
            0
        } else {
            // Every streamed route publishes a file request. An optional
            // CPU expert site publishes a second, dependent request.
            graph
                .layout
                .blocks
                .iter()
                .map(|block| {
                    use crate::operators::compiled::RouteDispatch;
                    let dispatch = match block.ffn {
                        Some(FfnStageNodes::Routed(n)) => n.dispatch,
                        Some(FfnStageNodes::GeneralRouted(n)) => n.dispatch,
                        Some(FfnStageNodes::Parallel(n)) => n.routed.dispatch,
                        _ => return 0,
                    };
                    match dispatch {
                        RouteDispatch::Streamed { .. } => 1 + u64::from(dispatch.site().is_some()),
                        RouteDispatch::Direct | RouteDispatch::Owned(_) => 0,
                    }
                })
                .sum()
        };
        Ok(Self {
            calls,
            launches,
            boundaries,
        })
    }
}

/// Header-only demand uses the same one-row decoder as the retained census.
/// Neither prefill capacity nor the size of a proposed bank changes these calls.
pub(crate) fn decode_demand_direct(
    definition: &ModelDefinition,
    load: &ModelLoadPlan,
    codec: KvCodec,
    method: PlannedMethod,
    limits: ResourceLimits,
    _capacity: ResourceCapacity,
    device: impl Into<QuoteTarget>,
    resident: bool,
) -> Result<DecodeDemand, AssessmentError> {
    let target = device.into();
    let plan = AssessmentGraphResourceBounds::program_plan(definition, load, method, codec)
        .map_err(AssessmentError::Graph)?;
    let census = TargetCensus::derive(definition, load, plan.target(), limits, target.backend(), target.precision().clone())
        .map_err(AssessmentError::Graph)?;
    DecodeDemand::from_target(
        definition,
        load,
        plan.target(),
        codec,
        &census,
        target,
        resident,
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// The decode demand of `definition` under `codec` on `backend`, derived
    /// from the same graph as serving.
    pub(crate) fn demand_on(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        codec: KvCodec,
        backend: BackendName,
    ) -> Result<DecodeDemand, AssessmentError> {
        let limits = crate::assessment::assess::tests::LIMITS;
        let capacity = ResourceCapacity {
            domain_bytes: 64 * 1024 * 1024 * 1024,
            tensor_operations: crate::TensorOperations::of(false),
            allocations: seismic::NativeAllocations::EXACT,
        };
        decode_demand_direct(
            definition,
            load,
            codec,
            PlannedMethod::Plain,
            limits,
            capacity,
            backend,
            false,
        )
    }

    /// The decode demand of `definition` under `codec` on the CPU backend.
    pub(crate) fn demand(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        codec: KvCodec,
    ) -> Result<DecodeDemand, AssessmentError> {
        demand_on(definition, load, codec, BackendName::Cpu)
    }

    /// The bytes one row of one sequence streams, weights and expert slabs
    /// included, beside history.
    pub(crate) fn streamed(demand: &DecodeDemand) -> u64 {
        demand
            .calls
            .iter()
            .map(|call| {
                let work = &call.work;
                let bytes = |bytes: &[Bytes]| bytes.iter().map(|bytes| bytes.bytes).sum::<u64>();
                bytes(&work.weights)
                    + work.row_bytes
                    + work.sequence_bytes
                    + work
                        .experts
                        .as_ref()
                        .map_or(0, |experts| experts.selected * bytes(&experts.slab_bytes))
            })
            .sum()
    }

    #[test]
    fn kimi_delta_charges_each_low_rank_projection() {
        use crate::planning::fixtures::{LIMITS, fixture_manifest, glm_slice_fixture_definition};
        let definition = glm_slice_fixture_definition();
        let load = ModelLoadPlan::derive(
            &fixture_manifest(&definition),
            &definition,
            crate::ComponentSelection { head: false, vision: false },
            crate::resident_layout(crate::ExecutionPath::Native, BackendName::Cuda),
            PlannedMethod::Plain,
            LIMITS,
        ).unwrap();
        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let target = QuoteTarget::from(BackendName::Cuda);
        let census = TargetCensus::derive(
            &definition, &load, plan.target(), LIMITS, target.backend(), target.precision().clone(),
        ).unwrap();
        let MixerStageNodes::Recurrent(nodes) = census.graph.layout.blocks[0].mixer else {
            panic!("GLM slice A requires KimiDelta");
        };
        let calls = census.graph.calls(&definition, &load, plan.target(), KvCodec::Dense, false).unwrap();
        let expand = nodes.expand.unwrap();
        // Slice A has two independent 64 -> 4 * 128 expansions. Their
        // weight traffic and products belong to the expanding calls.
        for id in [expand.gate, expand.decay] {
            let call = &calls[id.0 as usize];
            assert_eq!(call.kernel.name(), "project_rows");
            assert_eq!(call.work.weights.iter().map(|b| b.bytes).sum::<u64>(), 2 * 64 * 512);
            assert_eq!(call.work.row_flops.iter().map(|f| f.flops).sum::<u64>(), 2 * 64 * 512);
        }
        let step = &calls[nodes.step.0 as usize];
        assert_eq!(step.kernel.name(), "kimi_delta");
        assert!(step.work.sequence_bytes > 0);
    }

    #[test]
    fn picked_history_reads_follow_owner_and_indexer() {
        use crate::operators::attention::tests::selected::{compressed, CompressedForm, SMALL_POOL};
        for (form, pickers, rate) in [(CompressedForm::FullAndReuse, 1, 2), (SMALL_POOL, 2, 1)] {
            let (definition, manifest) = compressed(form);
            let load = ModelLoadPlan::derive(
                &manifest, &definition, crate::ComponentSelection { head: false, vision: false },
                crate::resident_layout(crate::ExecutionPath::Native, BackendName::Cpu),
                PlannedMethod::Plain, crate::planning::fixtures::LIMITS,
            ).unwrap();
            let census = demand(&definition, &load, KvCodec::Dense).unwrap();
            let reads: Vec<_> = census.calls.iter().filter_map(|call| call.work.history)
                .filter(|read| read.layout.is_some()).collect();
            assert_eq!(reads.len(), 2);
            for read in reads {
                assert!(read.observation(1, 128, false).is_none());
            }
            let scores: Vec<_> = census.calls.iter().filter(|call| call.kernel.name() == "indexer_score")
                .map(|call| call.work.history.expect("each local picker reads keys")).collect();
            assert_eq!(scores.len(), pickers);
            for score in scores {
                assert_eq!(score.tokens_at(rate - 1), 0);
                assert_eq!(score.tokens_at(rate), 1);
                assert!(score.flops_per_token > 0);
            }
            assert_eq!(census.calls.iter().filter(|call| call.kernel.name() == "indexer_keys").count(), 1);
        }
    }

    #[test]
    fn routed_stage_projects_real_weight_consumers_before_the_residual() {
        use crate::planning::fixtures::{RoutedShape, descriptor, fixture_manifest, routed_fixture_definition};
        use crate::programs::decoder::{RowClass, build_target_step_graph};
        use magnitude_batching::Demand;
        use magnitude_family_contracts::{
            ActivationFunction, FeedForwardUp, LatentExperts, Operator, OutputForm, RmsNorm,
            RoutedInputBasis, SharedExpert, SharedExpertGate,
        };
        let norm = |name, shape: &[u64]| RmsNorm {
            weight: descriptor(name, shape),
            epsilon: 1e-6,
        };
        let up = |name, shape: &[u64]| FeedForwardUp::Plain {
            up: descriptor(name, shape),
            activation: ActivationFunction::ReluSquared,
        };
        for (latent, rotate) in [(true, false), (false, false), (false, true)] {
            let mut def = routed_fixture_definition(RoutedShape {
                layers: 1, experts: 4, selected: 2, hidden: 256, intermediate: 256,
            });
            let ff = &mut def.decoder.blocks[0].sublayers[1];
            let Operator::RoutedFfn(routed) = &mut ff.op else { unreachable!() };
            let width = if latent { 128 } else { 256 };
            routed.expert_up = up("expert_up", &[4, 256, width]);
            routed.expert_down = descriptor("expert_down", &[4, width, 256]);
            routed.shared = Some(SharedExpert {
                intermediate: 256,
                up: up("shared_up", &[256, 256]),
                down: descriptor("shared_down", &[256, 256]),
                gate: SharedExpertGate::None,
                output_norm: (!latent).then(|| norm("shared_norm", &[256])),
            });
            if latent {
                routed.latent = Some(LatentExperts {
                    width,
                    down: descriptor("latent_down", &[width, 256]),
                    up: descriptor("latent_up", &[256, width]),
                });
            } else {
                routed.expert_output_norm = Some(norm("expert_norm", &[4, 256]));
                routed.input_basis = rotate.then_some(RoutedInputBasis::Rht256 { seed: 42, layer: 9 });
                ff.output = OutputForm::GatedPostNorm {
                    norm: norm("post", &[256]),
                    residual_scale: descriptor("residual_scale", &[256]),
                };
            }
            let load = ModelLoadPlan::derive(
                &fixture_manifest(&def), &def,
                crate::ComponentSelection { head: false, vision: false },
                crate::resident_layout(crate::ExecutionPath::Native, BackendName::Cuda),
                PlannedMethod::Plain, crate::assessment::assess::tests::LIMITS,
            ).unwrap();
            let plan = AssessmentGraphResourceBounds::program_plan(
                &def, &load, PlannedMethod::Plain, KvCodec::Dense,
            ).unwrap();
            for rows in [1, 4, magnitude_kernels::entries::constants::VERIFY_ROWS as usize + 1] {
                let class = RowClass::from_shape(rows, 1);
                let (graph, layout) = build_target_step_graph(
                    seismic::DeviceId(0), &def.decoder, plan.target(), None, class, Demand::ALL, true,
                ).unwrap();
                let block = &layout.blocks[0];
                let Some(FfnStageNodes::GeneralRouted(n)) = block.ffn else { panic!("missing routed FFN") };
                let consumer = |kind| block_consumer(block, kind, 1, None);
                let follows = |a, b| assert_eq!(graph.node(b).unwrap().predecessors, [a]);
                assert_eq!(n.group.is_some(), class.is_prefill());
                assert_eq!(n.rotate_input.is_some(), rotate);
                assert_eq!(n.rotate_product.is_some(), rotate && !class.is_prefill());
                assert_eq!(n.project.is_some(), !latent && !class.is_prefill());
                assert_eq!(n.group_norm.is_some(), !latent && class.is_prefill());
                assert_eq!(consumer(WeightKind::ExpertDown),
                    Some(if class.is_prefill() { n.experts } else { n.project.unwrap_or(n.combine) }));
                if latent {
                    follows(n.select, n.latent_down.unwrap());
                    follows(n.combine, n.latent_up.unwrap());
                    assert_eq!(consumer(WeightKind::LatentDown), n.latent_down);
                    assert_eq!(consumer(WeightKind::LatentUp), n.latent_up);
                    assert!(block.ffn_tail.is_none());
                } else {
                    follows(n.shared_output.unwrap(), n.shared_norm.unwrap());
                    follows(n.project.or(n.group_norm).unwrap(), n.combine);
                    follows(n.combine, block.ffn_tail.unwrap());
                    assert_eq!(consumer(WeightKind::SharedOutputNorm), n.shared_norm);
                    assert_eq!(consumer(WeightKind::ExpertOutputNorm), Some(n.group_norm.unwrap_or(n.combine)));
                    assert_eq!(consumer(WeightKind::ResidualScale), block.ffn_tail);
                }
            }
        }
    }

    #[test]
    fn census_decode_demand_runs_on_every_backend() {
        let definition = crate::planning::fixtures::fixture_definition();
        let manifest = crate::planning::fixtures::fixture_manifest(&definition);
        for backend in BackendName::ALL {
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                crate::ComponentSelection {
                    head: false,
                    vision: false,
                },
                crate::resident_layout(crate::ExecutionPath::Native, backend),
                PlannedMethod::Plain,
                crate::assessment::assess::tests::LIMITS,
            )
            .unwrap();
            let demand = demand_on(&definition, &load, KvCodec::Dense, backend).unwrap();
            assert!(!demand.calls.is_empty(), "{backend:?}");
            assert!(streamed(&demand) > 0, "{backend:?}");
            for rows in [1, magnitude_kernels::entries::constants::VERIFY_ROWS] {
                assert!(
                    demand
                        .launches
                        .at(rows)
                        .unwrap_or_else(|error| { panic!("{backend:?} at {rows} rows: {error}") })
                        .launches()
                        > 0
                );
            }
        }
    }

    #[test]
    fn banked_mtp_drafter_quotes_its_physical_launches() {
        let (definition, manifest) = crate::planning::fixtures::glm_slice_b_mtp_fixture();
        let selection = crate::ComponentSelection {
            head: true,
            vision: false,
        };
        let method = PlannedMethod::Mtp {
            greedy_proposals: 1,
            sampled_proposals: 1,
            widths: crate::DraftWidths::Adaptive,
        };
        let limits = crate::assessment::assess::tests::LIMITS;
        let capacity = ResourceCapacity {
            domain_bytes: 64 * 1024 * 1024 * 1024,
            tensor_operations: crate::TensorOperations::of(false),
            allocations: seismic::NativeAllocations::EXACT,
        };
        for backend in [BackendName::Metal, BackendName::Cuda, BackendName::Vulkan] {
            let resident = ModelLoadPlan::derive(
                &manifest,
                &definition,
                selection,
                crate::resident_layout(crate::ExecutionPath::Native, backend),
                method,
                limits,
            )
            .unwrap();
            let host_tier = if backend == BackendName::Metal {
                crate::planning::HostTier::Unified(crate::planning::Parking::of(backend))
            } else {
                crate::planning::HostTier::Linked
            };
            let substrate = crate::planning::BankSubstrate::new(
                backend,
                seismic::NativeAllocations::EXACT,
                host_tier,
            );
            let banked = resident
                .with_decode_rows(1)
                .with_expert_bank(
                    &definition,
                    32,
                    Some(8),
                    1,
                    crate::planning::FlightDepth::SERIAL,
                    substrate,
                )
                .unwrap();
            let draft = draft_demand_direct(
                &definition,
                &banked,
                KvCodec::Dense,
                method,
                limits,
                capacity,
                backend,
            )
            .unwrap()
            .expect("MTP plan produces a draft demand");
            assert!(!draft.widths.is_empty());
            for width in &draft.widths {
                assert!(!width.demand.calls.is_empty());
                for rows in [1, 2] {
                    assert!(
                        width
                            .demand
                            .launches
                            .at(rows)
                            .unwrap_or_else(|error| {
                                panic!("{backend:?} drafter at {rows} rows: {error}")
                            })
                            .launches()
                            > 0
                    );
                }
            }
        }
    }

    fn routed_windows_fixture(
        layers: u64,
    ) -> (ModelDefinition, magnitude_artifacts::PackageManifest) {
        use crate::planning::fixtures::{
            RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition,
        };
        use magnitude_family_contracts::{HistoryRows, Operator, RowProducer, TokenDomain};
        let mut definition = routed_fixture_definition(RoutedShape {
            layers,
            experts: 16,
            selected: 2,
            hidden: 256,
            intermediate: 128,
        });
        for (i, block) in definition.decoder.blocks.iter_mut().enumerate() {
            if i != 0 && (layers <= 2 || i + 1 != layers as usize) {
                continue;
            }
            let Operator::Attention(attention) = &mut block.sublayers[0].op else {
                panic!("expected an attention fixture");
            };
            let HistoryRows::Own(RowProducer::Projected(rows)) = &mut attention.history[0].rows
            else {
                panic!("expected projected attention history");
            };
            rows.domain = TokenDomain::Window { tokens: 128 };
        }
        let manifest = gemma_moe_fixture_manifest(&definition);
        (definition, manifest)
    }

    #[test]
    fn inkling2_residual_schedule_binds_real_visit_nodes_and_state() {
        use crate::operators::block_attn_res::tests::make_test_inkling2_decoder;
        use crate::planning::fixtures::{fixture_definition, fixture_manifest};
        use crate::programs::decoder::{RowClass, build_target_step_graph};
        use magnitude_batching::Demand;
        for looped in [false, true] {
            let mut def = fixture_definition();
            def.decoder = make_test_inkling2_decoder(looped);
            let load = ModelLoadPlan::derive(
                &fixture_manifest(&def), &def,
                crate::ComponentSelection { head: false, vision: false },
                crate::resident_layout(crate::ExecutionPath::Native, BackendName::Cuda),
                PlannedMethod::Plain, crate::assessment::assess::tests::LIMITS,
            ).unwrap();
            let plan = AssessmentGraphResourceBounds::program_plan(
                &def, &load, PlannedMethod::Plain, KvCodec::Dense,
            ).unwrap();
            let specs = crate::native::target_specializations(
                &def.decoder, &load, plan.target(), seismic::PrecisionContract::default(),
            ).unwrap();
            let has = |entry: &str| specs.iter().any(|s| s.entry() == entry);
            assert!(has("attention_rel_bias") && has("inkling_head_prep") && has("causal_short_conv"));
            assert_eq!(has("message_gate_mix"), looped);
            for rows in [1, magnitude_kernels::entries::constants::VERIFY_ROWS as usize + 1] {
                let (graph, layout) = build_target_step_graph(
                    seismic::DeviceId(0), &def.decoder, plan.target(), None,
                    RowClass::from_shape(rows, 1), Demand::ALL, true,
                ).unwrap();
                let stack = layout.block_attention.as_ref().unwrap();
                assert_eq!(stack.plan.max_bank, usize::from(looped));
                assert_eq!(stack.plan.final_sources, if looped { 4 } else { 3 });
                let mut previous = stack.enter;
                for b in &layout.blocks {
                    let MixerStageNodes::BlockAttention(n) = b.mixer else { panic!("missing stack") };
                    let Some(FfnStageNodes::GeneralRouted(r)) = b.ffn else { panic!("missing routed FFN") };
                    assert_eq!(graph.node(r.select).unwrap().predecessors, [n.tail()]);
                    assert_eq!(n.input[0].unwrap().controller.is_some(), b.block_index == 2);
                    assert_eq!(block_consumer(b, WeightKind::PostShortConv, 1, None), b.ffn_post);
                    assert!(n.kv.0 > previous.0 && n.post.0 > n.kv.0);
                    previous = b.ffn_post.unwrap();
                    assert_eq!(graph.node(previous).unwrap().predecessors, [r.tail()]);
                }
                assert_eq!(graph.node(stack.exit.unwrap()).unwrap().predecessors, [previous]);
            }
            let census = demand_on(&def, &load, KvCodec::Dense, BackendName::Cuda).unwrap();
            let visits = def.decoder.blocks.len();
            assert_eq!(census.calls.iter().filter(|c| c.work.history.is_some()).count(), visits);
            assert_eq!(census.calls.iter().filter(|c| c.work.sequence_bytes != 0).count(), 4 * visits);
        }
    }

    #[test]
    fn routed_decode_demand_emits_attention_history_and_window_bounds() {
        let (definition, manifest) = routed_windows_fixture(2);
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            crate::ComponentSelection {
                head: false,
                vision: false,
            },
            crate::resident_layout(crate::ExecutionPath::Native, BackendName::Cpu),
            PlannedMethod::Plain,
            crate::assessment::assess::tests::LIMITS,
        )
        .unwrap();
        let demand = demand(&definition, &load, KvCodec::Dense).unwrap();

        let histories: Vec<HistoryRead> =
            demand.calls.iter().filter_map(|c| c.work.history).collect();
        assert_eq!(
            histories.len(),
            2,
            "every attention layer must report HistoryRead"
        );
        // Layer 0 is SWA (window = 128); layer 1 is full attention (window = None -> scales with depth).
        assert_eq!(histories[0].window, Some(128));
        assert!(histories[0].bytes_per_token > 0);
        assert!(histories[0].flops_per_token > 0);
        assert_eq!(histories[1].window, None);
        assert!(histories[1].bytes_per_token > 0);
        assert!(histories[1].flops_per_token > 0);

        for rows in [1, magnitude_kernels::entries::constants::VERIFY_ROWS] {
            let quote = demand.launches.at(rows).unwrap_or_else(|error| {
                panic!("requires a composed launch quote at {rows} rows: {error}")
            });
            assert!(quote.launches() > 0);
        }

        // Verify the two bank placements produce distinct serving steps.
        let substrate = crate::planning::BankSubstrate::new(
            BackendName::Metal,
            seismic::NativeAllocations::EXACT,
            crate::planning::HostTier::Unified(crate::planning::Parking::of(BackendName::Metal)),
        );
        let metal_resident = ModelLoadPlan::derive(
            &manifest,
            &definition,
            crate::ComponentSelection {
                head: false,
                vision: false,
            },
            crate::resident_layout(crate::ExecutionPath::Native, BackendName::Metal),
            PlannedMethod::Plain,
            crate::assessment::assess::tests::LIMITS,
        )
        .unwrap();
        let banked = metal_resident
            .with_decode_rows(1)
            .with_expert_bank(
                &definition,
                6,
                None,
                1,
                crate::planning::FlightDepth::SERIAL,
                substrate,
            )
            .unwrap();
        let limits = crate::assessment::assess::tests::LIMITS;
        let capacity = ResourceCapacity {
            domain_bytes: 64 * 1024 * 1024 * 1024,
            tensor_operations: crate::TensorOperations::of(false),
            allocations: seismic::NativeAllocations::EXACT,
        };
        let streamed_demand = decode_demand_direct(
            &definition,
            &banked,
            KvCodec::Dense,
            PlannedMethod::Plain,
            limits,
            capacity,
            BackendName::Metal,
            false,
        )
        .unwrap();
        let resident_demand = decode_demand_direct(
            &definition,
            &banked,
            KvCodec::Dense,
            PlannedMethod::Plain,
            limits,
            capacity,
            BackendName::Metal,
            true,
        )
        .unwrap();
        assert!(
            streamed_demand
                .calls
                .iter()
                .any(|c| matches!(c.layer, Some(LayerCall::Routed(_)))),
            "banked streamed demand must tag routed layer calls"
        );
        assert!(
            streamed_demand
                .calls
                .iter()
                .any(|c| c.kernel.name() == "routed_land"),
            "banked streamed demand must include `routed_land`"
        );
        assert!(
            resident_demand
                .calls
                .iter()
                .all(|c| c.kernel.name() != "routed_land"),
            "banked resident demand must use resident census without `routed_land`"
        );
        assert!(
            resident_demand
                .calls
                .iter()
                .any(|c| c.work.experts.is_some()),
            "banked resident demand must still account for expert slab work"
        );
    }

    #[test]
    fn decode_demand_charges_each_routed_block() {
        let (definition, manifest) = routed_windows_fixture(4);
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            crate::ComponentSelection {
                head: false,
                vision: false,
            },
            crate::resident_layout(crate::ExecutionPath::Native, BackendName::Cpu),
            PlannedMethod::Plain,
            crate::assessment::assess::tests::LIMITS,
        )
        .unwrap();
        let demand = demand(&definition, &load, KvCodec::Dense).unwrap();

        let histories: Vec<HistoryRead> =
            demand.calls.iter().filter_map(|c| c.work.history).collect();
        assert_eq!(
            histories.len(),
            4,
            "every attention block reads its own history"
        );
        assert_eq!(histories[0].window, Some(128));
        assert_eq!(histories[1].window, None);
        assert_eq!(histories[2].window, None);
        assert_eq!(histories[3].window, Some(128));

        // Expert work must be counted for all 4 logical visits (2 calls per visit: gate_up + down = 8).
        let expert_calls = demand
            .calls
            .iter()
            .filter(|c| c.work.experts.is_some())
            .count();
        assert_eq!(
            expert_calls, 8,
            "each of the four blocks reads its selected up and down projections"
        );
    }

    #[test]
    fn selected_expert_projection_charges_one_record_and_one_scale() {
        let scale = crate::WeightScalePlan {
            tensor: "test.accumulator".to_owned(),
            stored: 1,
            extent: 8,
            resident_bytes: 32,
        };
        let mut work = Work::default();
        add_expert(
            &mut work,
            Element::bf16(),
            &[8, 128, 256],
            true,
            Some(&scale),
            (64, 2),
        )
        .unwrap();
        let slabs = work.experts.unwrap();
        assert_eq!((slabs.experts, slabs.selected), (64, 2));
        assert_eq!(
            slabs
                .slab_bytes
                .iter()
                .map(|charge| charge.bytes)
                .sum::<u64>(),
            128 * 256 * 2 + 4
        );
        assert_eq!(slabs.slab_flops[0].flops, 128 * 256 * 2);
    }

    #[test]
    fn selected_expert_norm_and_scale_read_one_record_without_matmul() {
        let (experts, selected, hidden) = (64u64, 6u64, 256u64);
        let elem = Element::bf16();
        let one_row_bytes = elem.canonical_byte_len(&[1, hidden]).unwrap();
        for kind in [WeightKind::ExpertOutputNorm, WeightKind::ExpertScale] {
            let entry = format!("{kind:?}");
            let mut work = Work::default();
            add_expert(
                &mut work,
                elem,
                &[experts, hidden],
                contracts(kind),
                None,
                (experts, selected),
            )
            .unwrap();
            assert!(
                work.weights.is_empty(),
                "{entry}: [E, H] norm weight must not be priced as reading all E rows"
            );
            assert!(
                work.row_flops.is_empty(),
                "{entry}: [E, H] norm weight must not be priced as a dense matmul"
            );
            let exp = work
                .experts
                .as_ref()
                .unwrap_or_else(|| panic!("{entry}: expected per-selected-expert slab work"));
            assert_eq!(exp.experts, experts);
            assert_eq!(exp.selected, selected);
            assert_eq!(exp.slab_bytes.len(), 1);
            assert_eq!(exp.slab_bytes[0].bytes, one_row_bytes);
            assert!(
                exp.slab_flops.is_empty(),
                "{entry}: elementwise RMSNorm must add zero matmul FLOPs"
            );
        }
    }

    /// Regression for BUG-019: `decode_demand_direct` on an unsettled 1M-context
    /// whole-bank template (`places = 2048`, `chain_capacity = 2048`,
    /// `bank.pass = 2048`) with >32 distinct `BlockGraphShape`s (matching
    /// Qwen4 35B-A3B `IQ2_S` + DFlash2's 40 layers) must not certify 2048
    /// throwaway `OnceStage::Pass` layouts or panic on `distinct graphed layouts`,
    /// and must produce the exact same `DecodeDemand` as `chain_capacity = 1`.
    #[test]
    fn decode_demand_direct_1m_context_bank_template_matches_floor() {
        use crate::planning::fixtures::{
            LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition,
        };
        use magnitude_family_contracts::Operator;
        use std::num::NonZeroUsize;

        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 36,
            experts: 16,
            selected: 2,
            hidden: 256,
            intermediate: 128,
        });
        definition.decoder.context_limit = 1_048_576;
        // Give each block a distinct attention scale so all 36 blocks have
        // distinct `BlockGraphShape`s (36 * 2048 = 73,728 > u16::MAX if
        // `decode_demand_direct` certified `bank.pass = 2048`).
        for (i, block) in definition.decoder.blocks.iter_mut().enumerate() {
            if let Operator::Attention(attn) = &mut block.sublayers[0].op {
                attn.scale *= 1.0 + (i as f64) * 1e-4;
            }
        }
        let manifest = gemma_moe_fixture_manifest(&definition);
        let backend = BackendName::Cuda;
        let selection = crate::ComponentSelection {
            head: false,
            vision: false,
        };
        let places = 2048u64;
        let wide_limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            chain_capacity: NonZeroUsize::new(places as usize).unwrap(),
            ..LIMITS
        };
        let floor_limits = ResourceLimits {
            chain_capacity: NonZeroUsize::MIN,
            ..wide_limits
        };
        let capacity = ResourceCapacity {
            domain_bytes: 32u64 << 30,
            tensor_operations: crate::TensorOperations::of(true),
            allocations: seismic::NativeAllocations::EXACT,
        };
        let substrate = crate::planning::BankSubstrate::new(
            backend,
            seismic::NativeAllocations::EXACT,
            crate::planning::HostTier::Linked,
        );
        let resident_wide = ModelLoadPlan::derive(
            &manifest,
            &definition,
            selection,
            crate::resident_layout(crate::ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            wide_limits,
        )
        .unwrap();
        let whole_bank_wide = resident_wide
            .with_whole_expert_bank(&definition, None, places, wide_limits.flights(), substrate)
            .unwrap();
        assert_eq!(whole_bank_wide.pass(wide_limits).get(), places as usize);

        let resident_floor = ModelLoadPlan::derive(
            &manifest,
            &definition,
            selection,
            crate::resident_layout(crate::ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            floor_limits,
        )
        .unwrap();
        let whole_bank_floor = resident_floor
            .with_whole_expert_bank(&definition, None, 1, floor_limits.flights(), substrate)
            .unwrap();

        let wide_demand = decode_demand_direct(
            &definition,
            &whole_bank_wide,
            KvCodec::Dense,
            PlannedMethod::Plain,
            wide_limits,
            capacity,
            backend,
            false,
        )
        .unwrap();
        let floor_demand = decode_demand_direct(
            &definition,
            &whole_bank_floor,
            KvCodec::Dense,
            PlannedMethod::Plain,
            floor_limits,
            capacity,
            backend,
            false,
        )
        .unwrap();

        assert_eq!(wide_demand.boundaries, floor_demand.boundaries);
        assert_eq!(wide_demand.calls.len(), floor_demand.calls.len());
        assert_eq!(streamed(&wide_demand), streamed(&floor_demand));
    }
}
