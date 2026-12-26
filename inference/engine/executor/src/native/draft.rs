use super::{
    AttentionKernels, AttestedFeedForward, DenseKernels, GeneralRoutedKernels, RangedKernels,
    RoutedKernels, SinkhornKernels, StreamsEntryKernels,
};
use crate::{AttentionBinding, DenseBinding, GeneralRoutedBinding, RoutedBinding, ScalableWeight};
use magnitude_family_contracts::{
    AffinePart, CorrectorSite, CorrectorWeight, SublayerIndex, WeightKind, WeightScope,
};
use magnitude_kernels::{
    block_fwht_256, corrector_attention, corrector_factors, corrector_features, corrector_nodes,
    corrector_path, corrector_rows, dense_expand, dense_output, draft_convolve_input,
    draft_convolve_residual, draft_convolve_residual_norm, draft_gated_rows, draft_select_chain,
    draft_top_k, embedding_rows, post_norm_residual, project_rows, project_segments,
    readout_features_rows, repeat_rows, sample_rows, shape_rows, widen_rows,
};
use seismic::{Element, NativeKernel};
use std::collections::HashMap;

/// Immutable specializations of a separate draft (DFlash, DSpark, DFlash2,
/// LiLiCorr), one per distinct binding. Token selection runs over the full
/// target vocabulary.
#[derive(Debug, Default)]
pub struct DraftKernels {
    /// The layers' block attention and their context injection (the same
    /// attention with the fusion norm as its input norm).
    pub(super) attention: HashMap<AttentionBinding, AttentionKernels>,
    pub(super) dense: HashMap<DenseBinding, DenseKernels>,
    pub(super) routed: HashMap<RoutedBinding, RoutedKernels>,
    pub(super) general_routed: HashMap<GeneralRoutedBinding, GeneralRoutedKernels>,
    pub(super) banks: HashMap<(crate::planning::BankedFeedForward, crate::BankBinding), super::ExpertBankKernels>,
    pub(super) streams: StreamsEntryKernels,
    /// Embeds the block's tokens (raw rows), and a corrector's candidates.
    pub(super) embedding: Option<NativeKernel<embedding_rows::Entry>>,
    /// Weighted target entry RMSNorm (`EntryNorm::Rms`), when the draft shares
    /// the target's embedding table.
    pub(super) entry_norm: Option<NativeKernel<post_norm_residual::Entry>>,
    /// The output norm and the target's vocabulary projection of the
    /// proposing rows.
    pub(super) head: Option<super::ProjectionKernels>,
    /// Output-norm feature extraction (`readout_features_rows`) used by
    /// shortlist drafting or online `RHT256`/`WHT256` vocabulary projection.
    pub(super) shortlist_features: Option<NativeKernel<readout_features_rows::Entry>>,
    /// Block-256 Walsh-Hadamard transform applied ahead of a rotated target
    /// vocabulary projection (`DraftProgramPlan::projection_input_basis`).
    pub(super) projection_rht: Option<NativeKernel<block_fwht_256::Entry>>,
    pub(super) shortlist: Option<super::ShortlistReadoutKernels>,
    /// Token selection over the readout vocabulary.
    pub(super) shape: Option<NativeKernel<shape_rows::Entry>>,
    pub(super) sample: Option<NativeKernel<sample_rows::Entry>>,
    /// Widens a device-conditioned entry's target features to F32.
    pub(super) widen: Option<NativeKernel<widen_rows::Entry>>,
    pub(super) markov: Option<MarkovKernels>,
    /// The unfused stages' projections and norms (`stage_entries`), shared
    /// by the convolved layers, the selector and the corrector.
    pub(super) projections: DraftProjections,
    pub(super) segments: DraftSegments,
    pub(super) norms: DraftNorms,
    pub(super) convolved: Option<ConvolvedKernels>,
    pub(super) selector: Option<SelectorKernels>,
    pub(super) corrector: Option<CorrectorKernels>,
}

/// An unfused draft projection's specialization: its weight kind, weight
/// element and published element. Every scope sharing it has one
/// accumulator-scale extent.
pub type DraftProjectionKey = (WeightKind, Element, Element);

/// A plain `project_rows` per [`DraftProjectionKey`], prepared once for
/// every scope that shares it.
pub type DraftProjections = HashMap<DraftProjectionKey, RangedKernels<project_rows::Entry>>;

/// A fused `project_segments` specialization for convolved draft layers:
/// active weight kinds, weight elements (trailing unused slots repeat slot 0),
/// and published element.
pub type DraftSegmentKey = ([Option<WeightKind>; 4], [Element; 4], Element);

pub type DraftSegments = HashMap<DraftSegmentKey, RangedKernels<project_segments::Entry>>;

/// A norm over rows (`readout_features_rows`): its weight element and width.
pub type DraftNormKey = (Element, u64);

pub type DraftNorms = HashMap<DraftNormKey, NativeKernel<readout_features_rows::Entry>>;

/// A convolved backbone's entries beside its projections and norms: the
/// convolution halves (publishing A for QKV/separate and F32 for fused
/// `dense_expand`), fused residual+RMSNorm, fused pre-normed `dense_expand`,
/// and the fallback gated product.
#[derive(Clone, Debug)]
pub struct ConvolvedKernels {
    pub convolve_input: NativeKernel<draft_convolve_input::Entry>,
    pub convolve_input_f32: NativeKernel<draft_convolve_input::Entry>,
    pub convolve_residual: NativeKernel<draft_convolve_residual::Entry>,
    pub convolve_residual_norm: HashMap<Element, NativeKernel<draft_convolve_residual_norm::Entry>>,
    pub expand: HashMap<(Element, Element), RangedKernels<dense_expand::Entry>>,
    pub gated: NativeKernel<draft_gated_rows::Entry>,
    /// Block-256 Walsh-Hadamard transform applied ahead of rotated trellis
    /// projections in convolved draft layers.
    pub rht: Option<NativeKernel<block_fwht_256::Entry>>,
}

/// DFlash2's candidate path: the top-k, the successor codebook gather (at the
/// selector rank) and the fused ordered chain kernel.
#[derive(Clone, Debug)]
pub struct SelectorKernels {
    pub top_k: NativeKernel<draft_top_k::Entry>,
    pub successor: NativeKernel<embedding_rows::Entry>,
    pub chain: NativeKernel<draft_select_chain::Entry>,
    /// Block-256 Walsh-Hadamard transform applied ahead of a rotated trellis
    /// `selector_hidden.weight` projection.
    pub rht: Option<NativeKernel<block_fwht_256::Entry>>,
}

/// A `corrector_rows` specialization: its row width, residual rows and
/// published element.
pub type CorrectorRowsKey = (u64, u64, Element);

/// LiLiCorr's corrector entries beside its projections and norms (its
/// candidates' embedding rows are the block embedding's entry).
#[derive(Clone, Debug)]
pub struct CorrectorKernels {
    pub top_k: NativeKernel<draft_top_k::Entry>,
    pub features: NativeKernel<corrector_features::Entry>,
    pub rows: HashMap<CorrectorRowsKey, NativeKernel<corrector_rows::Entry>>,
    pub nodes: NativeKernel<corrector_nodes::Entry>,
    pub attention: NativeKernel<corrector_attention::Entry>,
    pub factors: NativeKernel<corrector_factors::Entry>,
    pub path: NativeKernel<corrector_path::Entry>,
}

/// One draft layer's entries.
#[derive(Clone, Debug)]
pub struct DraftBlockKernels {
    pub attention: AttentionKernels,
    pub injection: AttentionKernels,
    pub feed_forward: AttestedFeedForward,
    pub bank: Option<super::ExpertBankKernels>,
}

/// Sinkhorn hyper-connection stream entries for a multi-stream draft backbone.
#[derive(Clone, Debug)]
pub struct AttestedDraftStreams {
    pub repeat: NativeKernel<repeat_rows::Entry>,
    pub sinkhorn: SinkhornKernels,
}

/// DSpark's chain: the Markov memory of the previous token, its projection
/// onto the slot logits. The fixed zero confidence threshold needs no kernel.
#[derive(Clone, Debug)]
pub struct MarkovKernels {
    pub embedding: NativeKernel<embedding_rows::Entry>,
    pub projection: RangedKernels<dense_output::Entry>,
}

/// Query/Key/Value projections of a convolved draft layer: fused 3-way
/// `project_segments` when all three share one weight element, else separate
/// `project_rows`.
#[derive(Clone, Debug)]
pub enum ConvolvedQkvKernels {
    Fused(RangedKernels<project_segments::Entry>),
    Separate {
        query: RangedKernels<project_rows::Entry>,
        key: RangedKernels<project_rows::Entry>,
        value: RangedKernels<project_rows::Entry>,
    },
}

/// Gate/Up projections of a convolved draft layer: fused `dense_expand` when
/// homogeneous and unrotated, fused 2-way `project_segments` (+ `draft_gated_rows`)
/// when homogeneous and trellis-rotated, else separate `project_rows`.
#[derive(Clone, Debug)]
pub enum ConvolvedGateUpKernels {
    Expanded(RangedKernels<dense_expand::Entry>),
    Segmented(RangedKernels<project_segments::Entry>),
    Separate {
        gate: RangedKernels<project_rows::Entry>,
        up: RangedKernels<project_rows::Entry>,
    },
}

/// One convolved draft layer's entries, in graph order: the attention norm,
/// its coefficient projection, the query/key/value and output projections,
/// fused attention residual + FFN norm, FFN coefficient projection, gate/up
/// (fused `dense_expand` or separate) and down projections, and optional fused
/// FFN residual + next layer's attention norm.
#[derive(Clone, Debug)]
pub struct ConvolvedLayerKernels {
    pub attention_norm: NativeKernel<readout_features_rows::Entry>,
    pub attention_coefficients: RangedKernels<project_rows::Entry>,
    pub qkv: ConvolvedQkvKernels,
    pub output: RangedKernels<project_rows::Entry>,
    pub attention_residual_norm: NativeKernel<draft_convolve_residual_norm::Entry>,
    pub feed_forward_norm: NativeKernel<readout_features_rows::Entry>,
    pub feed_forward_coefficients: RangedKernels<project_rows::Entry>,
    pub gate_up: ConvolvedGateUpKernels,
    pub down: RangedKernels<project_rows::Entry>,
    pub feed_forward_residual_norm: Option<NativeKernel<draft_convolve_residual_norm::Entry>>,
}

/// A convolved backbone's entries resolved in draft order.
#[derive(Clone, Debug)]
pub struct AttestedConvolved {
    pub layers: Vec<ConvolvedLayerKernels>,
    pub convolve_input: NativeKernel<draft_convolve_input::Entry>,
    pub convolve_input_f32: NativeKernel<draft_convolve_input::Entry>,
    pub convolve_residual: NativeKernel<draft_convolve_residual::Entry>,
    pub gated: NativeKernel<draft_gated_rows::Entry>,
    pub rht: Option<NativeKernel<block_fwht_256::Entry>>,
}

/// DFlash2's candidate path resolved: the output norm of the proposing rows
/// the selector projects, its hidden projection and its path entries.
#[derive(Clone, Debug)]
pub struct AttestedSelector {
    pub features: NativeKernel<readout_features_rows::Entry>,
    pub hidden: RangedKernels<project_rows::Entry>,
    pub rht: Option<NativeKernel<block_fwht_256::Entry>>,
    pub top_k: NativeKernel<draft_top_k::Entry>,
    pub successor: NativeKernel<embedding_rows::Entry>,
    pub chain: NativeKernel<draft_select_chain::Entry>,
}

/// One corrector layer's entries resolved.
#[derive(Clone, Debug)]
pub struct CorrectorLayerKernels {
    pub attention_norm: NativeKernel<readout_features_rows::Entry>,
    pub attention_input: RangedKernels<project_rows::Entry>,
    pub attention_output: RangedKernels<project_rows::Entry>,
    pub attention_residual: NativeKernel<corrector_rows::Entry>,
    pub mlp_norm: NativeKernel<readout_features_rows::Entry>,
    pub up: RangedKernels<project_rows::Entry>,
    pub activated: NativeKernel<corrector_rows::Entry>,
    pub down: RangedKernels<project_rows::Entry>,
    pub down_residual: NativeKernel<corrector_rows::Entry>,
}

/// LiLiCorr's corrector resolved: the output norm of the block's mask rows
/// (its pass rows) and the fusion norm of the anchors' context rows, then
/// every stage of the corrector in graph order.
#[derive(Clone, Debug)]
pub struct AttestedCorrector {
    pub pass_norm: NativeKernel<readout_features_rows::Entry>,
    pub anchor_rows: NativeKernel<readout_features_rows::Entry>,
    pub top_k: NativeKernel<draft_top_k::Entry>,
    pub features: NativeKernel<corrector_features::Entry>,
    pub feature_down: RangedKernels<project_rows::Entry>,
    pub token: Option<RangedKernels<project_rows::Entry>>,
    pub pass: RangedKernels<project_rows::Entry>,
    pub nodes: NativeKernel<corrector_nodes::Entry>,
    pub context: RangedKernels<project_rows::Entry>,
    pub context_bias: NativeKernel<corrector_rows::Entry>,
    pub anchor_norm: NativeKernel<readout_features_rows::Entry>,
    pub attention: NativeKernel<corrector_attention::Entry>,
    pub layers: Vec<CorrectorLayerKernels>,
    pub output_norm: NativeKernel<readout_features_rows::Entry>,
    pub factors: NativeKernel<corrector_factors::Entry>,
    pub factor_input: RangedKernels<project_rows::Entry>,
    pub factor_activated: NativeKernel<corrector_rows::Entry>,
    pub outgoing: RangedKernels<project_rows::Entry>,
    pub incoming: RangedKernels<project_rows::Entry>,
    pub anchor: RangedKernels<project_rows::Entry>,
    pub unit: NativeKernel<corrector_rows::Entry>,
    pub path: NativeKernel<corrector_path::Entry>,
}

/// The weight kind of a corrector map's matrix at `site`.
pub(crate) fn corrector_kind(site: CorrectorSite) -> WeightKind {
    WeightKind::Corrector(CorrectorWeight::Affine {
        site,
        part: AffinePart::Weight,
    })
}

/// The `corrector_rows` specializations a corrector runs (`(N, R, Y)`): its
/// residual joins (attention and down projections), its activated rows (the
/// layers' up projections and the factor input), its biased anchor context
/// and its unit-length heads.
pub(crate) fn corrector_rows_keys(
    binding: &crate::CorrectorBinding,
    activation: Element,
) -> Vec<CorrectorRowsKey> {
    let f32 = Element::f32();
    let keys = [
        (binding.width, 1, f32),
        (binding.mlp, 0, activation),
        (binding.width, 0, f32),
        (binding.width, 0, activation),
        (binding.factor, 0, f32),
    ];
    let mut distinct = Vec::new();
    for key in keys {
        if !distinct.contains(&key) {
            distinct.push(key);
        }
    }
    distinct
}

impl DraftKernels {
    /// Resolve the stage catalog for `plan`'s convolved layers; an error
    /// names the first missing entry.
    pub(crate) fn attest_convolved(
        &self,
        plan: &crate::DraftProgramPlan,
        binding: &crate::ConvolutionBinding,
    ) -> Result<AttestedConvolved, String> {
        let kernels = self.convolved.as_ref().ok_or("convolved draft stages")?;
        let (activation, f32) = (plan.activation(), Element::f32());
        let hidden = plan.hidden();
        let layers = binding
            .layers
            .iter()
            .enumerate()
            .map(|(index, layer)| {
                let qkv = if layer.query.element == layer.key.element
                    && layer.key.element == layer.value.element
                {
                    let e = layer.query.element;
                    ConvolvedQkvKernels::Fused(self.segment(
                        [Some(WeightKind::Query), Some(WeightKind::Key), Some(WeightKind::Value), None],
                        [e, e, e, e],
                        activation,
                    )?)
                } else {
                    ConvolvedQkvKernels::Separate {
                        query: self.projection(WeightKind::Query, layer.query, activation)?,
                        key: self.projection(WeightKind::Key, layer.key, activation)?,
                        value: self.projection(WeightKind::Value, layer.value, activation)?,
                    }
                };
                let gate_up = if layer.uses_fused_expand(binding.input_basis) {
                    let expand = kernels
                        .expand
                        .get(&(layer.gate.element, layer.up.element))
                        .cloned()
                        .ok_or_else(|| {
                            format!(
                                "convolved dense_expand GW={} UW={}",
                                layer.gate.element.name(),
                                layer.up.element.name()
                            )
                        })?;
                    ConvolvedGateUpKernels::Expanded(expand)
                } else if layer.uses_segmented_gate_up(binding.input_basis) {
                    let e = layer.gate.element;
                    ConvolvedGateUpKernels::Segmented(self.segment(
                        [Some(WeightKind::DenseGate), Some(WeightKind::DenseUp), None, None],
                        [e, e, e, e],
                        activation,
                    )?)
                } else {
                    ConvolvedGateUpKernels::Separate {
                        gate: self.projection(WeightKind::DenseGate, layer.gate, activation)?,
                        up: self.projection(WeightKind::DenseUp, layer.up, activation)?,
                    }
                };
                let attention_residual_norm = kernels
                    .convolve_residual_norm
                    .get(&layer.feed_forward_norm)
                    .cloned()
                    .ok_or_else(|| {
                        format!(
                            "draft_convolve_residual_norm NW={}",
                            layer.feed_forward_norm.name()
                        )
                    })?;
                let feed_forward_residual_norm = binding
                    .layers
                    .get(index + 1)
                    .map(|next| {
                        kernels
                            .convolve_residual_norm
                            .get(&next.attention_norm)
                            .cloned()
                            .ok_or_else(|| {
                                format!(
                                    "draft_convolve_residual_norm NW={}",
                                    next.attention_norm.name()
                                )
                            })
                    })
                    .transpose()?;
                Ok(ConvolvedLayerKernels {
                    attention_norm: self.norm(layer.attention_norm, hidden)?,
                    attention_coefficients: self.projection(
                        WeightKind::ConvolutionProjection,
                        layer.attention_coefficients,
                        f32,
                    )?,
                    qkv,
                    output: self.projection(WeightKind::AttentionOutput, layer.output, f32)?,
                    attention_residual_norm,
                    feed_forward_norm: self.norm(layer.feed_forward_norm, hidden)?,
                    feed_forward_coefficients: self.projection(
                        WeightKind::ConvolutionProjection,
                        layer.feed_forward_coefficients,
                        f32,
                    )?,
                    gate_up,
                    down: self.projection(WeightKind::DenseDown, layer.down, f32)?,
                    feed_forward_residual_norm,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let rht = binding
            .input_basis
            .map(|_| {
                kernels
                    .rht
                    .clone()
                    .ok_or_else(|| "convolved block_fwht_256".to_owned())
            })
            .transpose()?;
        Ok(AttestedConvolved {
            layers,
            convolve_input: kernels.convolve_input.clone(),
            convolve_input_f32: kernels.convolve_input_f32.clone(),
            convolve_residual: kernels.convolve_residual.clone(),
            gated: kernels.gated.clone(),
            rht,
        })
    }

    /// Resolve DFlash2's candidate path.
    pub(crate) fn attest_selector(
        &self,
        plan: &crate::DraftProgramPlan,
        binding: crate::SelectorBinding,
    ) -> Result<AttestedSelector, String> {
        let kernels = self.selector.as_ref().ok_or("selector draft stages")?;
        let rht = binding
            .input_basis
            .map(|_| {
                kernels
                    .rht
                    .clone()
                    .ok_or_else(|| "selector block_fwht_256".to_owned())
            })
            .transpose()?;
        Ok(AttestedSelector {
            features: self.norm(plan.output_norm(), plan.hidden())?,
            hidden: self.projection(
                WeightKind::SelectorHidden,
                ScalableWeight {
                    element: binding.hidden,
                    scale: 0,
                    scale_rows: 0,
                },
                plan.activation(),
            )?,
            rht,
            top_k: kernels.top_k.clone(),
            successor: kernels.successor.clone(),
            chain: kernels.chain.clone(),
        })
    }

    /// Resolve LiLiCorr's corrector.
    pub(crate) fn attest_corrector(
        &self,
        plan: &crate::DraftProgramPlan,
        binding: &crate::CorrectorBinding,
    ) -> Result<AttestedCorrector, String> {
        let kernels = self.corrector.as_ref().ok_or("corrector draft stages")?;
        let (activation, f32) = (plan.activation(), Element::f32());
        let hidden = plan.hidden();
        let width = binding.width;
        let projection =
            |site, weight| self.projection(corrector_kind(site), weight, f32);
        let rows = |key: CorrectorRowsKey| {
            kernels.rows.get(&key).cloned().ok_or_else(|| {
                format!(
                    "corrector_rows N={} R={} Y={}",
                    key.0,
                    key.1,
                    key.2.name()
                )
            })
        };
        let layers = binding
            .layers
            .iter()
            .map(|layer| {
                Ok(CorrectorLayerKernels {
                    attention_norm: self.norm(layer.attention_norm, width)?,
                    attention_input: projection(
                        CorrectorSite::AttentionInput,
                        layer.attention_input,
                    )?,
                    attention_output: projection(
                        CorrectorSite::AttentionOutput,
                        layer.attention_output,
                    )?,
                    attention_residual: rows((width, 1, f32))?,
                    mlp_norm: self.norm(layer.mlp_norm, width)?,
                    up: projection(CorrectorSite::Up, layer.up)?,
                    activated: rows((binding.mlp, 0, activation))?,
                    down: projection(CorrectorSite::Down, layer.down)?,
                    down_residual: rows((width, 1, f32))?,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(AttestedCorrector {
            pass_norm: self.norm(plan.output_norm(), hidden)?,
            anchor_rows: self.norm(plan.fusion_norm(), hidden)?,
            top_k: kernels.top_k.clone(),
            features: kernels.features.clone(),
            feature_down: projection(CorrectorSite::FeatureDown, binding.feature_down)?,
            token: binding
                .token
                .map(|token| projection(CorrectorSite::Token, token))
                .transpose()?,
            pass: projection(CorrectorSite::Pass, binding.pass)?,
            nodes: kernels.nodes.clone(),
            context: projection(CorrectorSite::Context, binding.context)?,
            context_bias: rows((width, 0, f32))?,
            anchor_norm: self.norm(binding.anchor_norm, width)?,
            attention: kernels.attention.clone(),
            layers,
            output_norm: self.norm(binding.output_norm, width)?,
            factors: kernels.factors.clone(),
            factor_input: projection(CorrectorSite::FactorInput, binding.factor_input)?,
            factor_activated: rows((width, 0, activation))?,
            outgoing: projection(CorrectorSite::Outgoing, binding.outgoing)?,
            incoming: projection(CorrectorSite::Incoming, binding.incoming)?,
            anchor: projection(CorrectorSite::Anchor, binding.anchor)?,
            unit: rows((binding.factor, 0, f32))?,
            path: kernels.path.clone(),
        })
    }

    fn norm(
        &self,
        element: Element,
        width: u64,
    ) -> Result<NativeKernel<readout_features_rows::Entry>, String> {
        self.norms
            .get(&(element, width))
            .cloned()
            .ok_or_else(|| format!("readout_features_rows NW={} D={width}", element.name()))
    }

    fn projection(
        &self,
        kind: WeightKind,
        weight: ScalableWeight,
        output: Element,
    ) -> Result<RangedKernels<project_rows::Entry>, String> {
        self.projections
            .get(&(kind, weight.element, output))
            .cloned()
            .ok_or_else(|| {
                format!(
                    "project_rows {kind:?} W={} Y={}",
                    weight.element.name(),
                    output.name()
                )
            })
    }

    fn segment(
        &self,
        kinds: [Option<WeightKind>; 4],
        weights: [Element; 4],
        output: Element,
    ) -> Result<RangedKernels<project_segments::Entry>, String> {
        self.segments
            .get(&(kinds, weights, output))
            .cloned()
            .ok_or_else(|| {
                format!(
                    "project_segments {kinds:?} W0={} Y={}",
                    weights[0].name(),
                    output.name()
                )
            })
    }
}

/// The unfused stages' distinct projections, each with the scopes that
/// share it, their distinct fused segmented projections, and their distinct
/// norms (element and width), in plan order: the convolved layers', the
/// selector's and the corrector's. Preparation, the planned workspace charge
/// and the attested census all derive these stages' entries from here.
pub(crate) fn stage_entries(
    plan: &crate::DraftProgramPlan,
) -> (
    Vec<(DraftProjectionKey, Vec<WeightScope>)>,
    Vec<(DraftSegmentKey, Vec<WeightScope>)>,
    Vec<DraftNormKey>,
) {
    let (activation, hidden) = (plan.activation(), plan.hidden());
    let f32 = Element::f32();
    let scope = |index: usize, sublayer: u32| {
        WeightScope::DraftSublayer(SublayerIndex {
            block: u32::try_from(index).expect("draft block count fits u32"),
            sublayer,
        })
    };
    let mut projections: Vec<(DraftProjectionKey, Vec<WeightScope>)> = Vec::new();
    let mut add = |kind: WeightKind, weight: ScalableWeight, output: Element, scope: WeightScope| {
        let key = (kind, weight.element, output);
        match projections.iter_mut().find(|(existing, _)| *existing == key) {
            Some((_, scopes)) => scopes.push(scope),
            None => projections.push((key, vec![scope])),
        }
    };
    let mut segments: Vec<(DraftSegmentKey, Vec<WeightScope>)> = Vec::new();
    let mut add_segment =
        |kinds: [Option<WeightKind>; 4], weights: [Element; 4], output: Element, scope: WeightScope| {
            let key = (kinds, weights, output);
            match segments.iter_mut().find(|(existing, _)| *existing == key) {
                Some((_, scopes)) => scopes.push(scope),
                None => segments.push((key, vec![scope])),
            }
        };
    let mut norms: Vec<DraftNormKey> = Vec::new();
    let mut norm = |key: DraftNormKey| {
        if !norms.contains(&key) {
            norms.push(key);
        }
    };
    if let Some(convolutions) = plan.convolutions() {
        for (index, layer) in convolutions.layers.iter().enumerate() {
            let (mixer, feed_forward) = (scope(index, 0), scope(index, 1));
            norm((layer.attention_norm, hidden));
            norm((layer.feed_forward_norm, hidden));
            if layer.query.element == layer.key.element
                && layer.key.element == layer.value.element
            {
                let e = layer.query.element;
                add_segment(
                    [Some(WeightKind::Query), Some(WeightKind::Key), Some(WeightKind::Value), None],
                    [e, e, e, e],
                    activation,
                    mixer,
                );
            } else {
                add(WeightKind::Query, layer.query, activation, mixer);
                add(WeightKind::Key, layer.key, activation, mixer);
                add(WeightKind::Value, layer.value, activation, mixer);
            }
            add(WeightKind::AttentionOutput, layer.output, f32, mixer);
            add(
                WeightKind::ConvolutionProjection,
                layer.attention_coefficients,
                f32,
                mixer,
            );
            add(
                WeightKind::ConvolutionProjection,
                layer.feed_forward_coefficients,
                f32,
                feed_forward,
            );
            if layer.uses_segmented_gate_up(convolutions.input_basis) {
                let e = layer.gate.element;
                add_segment(
                    [Some(WeightKind::DenseGate), Some(WeightKind::DenseUp), None, None],
                    [e, e, e, e],
                    activation,
                    feed_forward,
                );
            } else if !layer.uses_fused_expand(convolutions.input_basis) {
                add(WeightKind::DenseGate, layer.gate, activation, feed_forward);
                add(WeightKind::DenseUp, layer.up, activation, feed_forward);
            }
            add(WeightKind::DenseDown, layer.down, f32, feed_forward);
        }
    }
    if let Some(selector) = plan.selector() {
        norm((plan.output_norm(), hidden));
        add(
            WeightKind::SelectorHidden,
            ScalableWeight {
                element: selector.hidden,
                scale: 0,
                scale_rows: 0,
            },
            activation,
            WeightScope::Draft,
        );
    }
    if let Some(corrector) = plan.corrector() {
        let draft = WeightScope::Draft;
        norm((plan.output_norm(), hidden));
        norm((plan.fusion_norm(), hidden));
        norm((corrector.anchor_norm, corrector.width));
        norm((corrector.output_norm, corrector.width));
        let mut site = |site, weight, scope| add(corrector_kind(site), weight, f32, scope);
        site(CorrectorSite::FeatureDown, corrector.feature_down, draft);
        if let Some(token) = corrector.token {
            site(CorrectorSite::Token, token, draft);
        }
        site(CorrectorSite::Pass, corrector.pass, draft);
        site(CorrectorSite::Context, corrector.context, draft);
        for (index, layer) in corrector.layers.iter().enumerate() {
            let scope = WeightScope::CorrectorLayer(
                u32::try_from(index).expect("corrector layer count fits u32"),
            );
            site(CorrectorSite::AttentionInput, layer.attention_input, scope);
            site(CorrectorSite::AttentionOutput, layer.attention_output, scope);
            site(CorrectorSite::Up, layer.up, scope);
            site(CorrectorSite::Down, layer.down, scope);
        }
        site(CorrectorSite::FactorInput, corrector.factor_input, draft);
        site(CorrectorSite::Outgoing, corrector.outgoing, draft);
        site(CorrectorSite::Incoming, corrector.incoming, draft);
        site(CorrectorSite::Anchor, corrector.anchor, draft);
        for layer in &corrector.layers {
            norm((layer.attention_norm, corrector.width));
            norm((layer.mlp_norm, corrector.width));
        }
    }
    (projections, segments, norms)
}
