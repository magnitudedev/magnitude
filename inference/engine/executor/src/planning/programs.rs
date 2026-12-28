//! Ordered checked-entry topology. A slot is the requirement and the recipe;
//! there is no second kernel-key set or broad semantic coverage class here.

use super::weights::{
    NGramBinding, ParallelBinding, PerLayerBinding, PerLayerEntryBinding, TableFill,
    activation_dtype, planned_readout_recipe,
};
use super::{
    AttentionBinding, DenseBinding, EmbeddingBinding, FeaturesBinding, HeadBinding, HostTablePlan,
    ReadoutBinding, ReadoutHead, RecurrentBinding, RoutedBinding, ScalableWeight, WeightPlan,
    planned_element, planned_readout, planned_scalable,
};
use crate::error::PlanError;
use crate::operators::routed::GeneralRoutedBinding;
use crate::operators::short_conv::ShortConvBinding;
use crate::operators::state_space::StateSpaceBinding;
use crate::operators::streams::{BlockStreams, SinkhornBinding, SinkhornExit};
use crate::operators::vision::{VisionGeometry, VisionKernel, VisionProgram, VisionProjection};
use crate::operators::{
    self, CausalHeadBlock, attention_slot, feed_forward_slot, mixer_slot, paired_block,
};
use magnitude_family_contracts::{
    AffinePart, CandidateCorrector, CorrectorSite, CorrectorWeight, DraftDefinition,
    DraftEmbedding, DraftMethod, HistoryReads, ModelDefinition, Operator,
    ProposalReadoutPolicy, SublayerIndex, TapPoint, TokenId, WeightKind, WeightRole, WeightScope,
};
use magnitude_state::KvCodec;
use seismic::{DType, Element};
use std::collections::HashSet;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImportProgramSlot {
    Dense { source: DType, resident: DType },
    Repack { source: Element, resident: Element },
}

impl ImportProgramSlot {
    /// The import that makes `weight` resident from its upload.
    pub fn of(weight: &WeightPlan) -> Self {
        Self::between(weight.upload, weight.resident)
    }

    /// The import slot required to make `weight` resident, or `None` when
    /// `weight` is placed on the host or stored in slots and needs no import
    /// entry. Single owner of import eligibility across planning and retention.
    pub fn required_for(weight: &WeightPlan) -> Option<Self> {
        (!weight.placed_on_host() && !weight.stored_in_slots()).then(|| Self::of(weight))
    }

    /// The import that makes a weight resident as `resident` from its
    /// upload as `upload`.
    pub fn between(upload: Element, resident: Element) -> Self {
        match (upload.dtype(), resident.dtype()) {
            (Some(source), Some(resident_dtype)) => Self::Dense { source, resident: resident_dtype },
            _ => Self::Repack { source: upload, resident },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MixerProgramSlot {
    Attention(AttentionBinding),
    Recurrent(RecurrentBinding),
    StateSpace(StateSpaceBinding),
    ShortConv(ShortConvBinding),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FeedForwardProgramSlot {
    Dense(DenseBinding),
    Routed(RoutedBinding),
    GeneralRouted(GeneralRoutedBinding),
    Parallel(ParallelBinding),
}

/// A feed-forward whose routed experts an expert bank can hold: either
/// routed form, or a parallel block's routed branch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BankedFeedForward {
    Routed(RoutedBinding),
    GeneralRouted(GeneralRoutedBinding),
    Parallel(ParallelBinding),
}

impl BankedFeedForward {
    pub fn slot(self) -> FeedForwardProgramSlot {
        match self {
            Self::Routed(binding) => FeedForwardProgramSlot::Routed(binding),
            Self::GeneralRouted(binding) => FeedForwardProgramSlot::GeneralRouted(binding),
            Self::Parallel(binding) => FeedForwardProgramSlot::Parallel(binding),
        }
    }
}

impl FeedForwardProgramSlot {
    /// The feed-forward as a bank can hold its experts; none of a dense one.
    pub fn banked(self) -> Option<BankedFeedForward> {
        match self {
            Self::Routed(binding) => Some(BankedFeedForward::Routed(binding)),
            Self::GeneralRouted(binding) => Some(BankedFeedForward::GeneralRouted(binding)),
            Self::Parallel(binding) => Some(BankedFeedForward::Parallel(binding)),
            Self::Dense(_) => None,
        }
    }
}

/// A block's feed-forward: held whole, or its experts in a bank.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum BlockFeedForward {
    Whole(FeedForwardProgramSlot),
    Banked(BankedFeedForward, super::BankBinding),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TargetBlockProgramSlot {
    mixer: MixerProgramSlot,
    /// Absent for a lone mixer block.
    feed_forward: Option<BlockFeedForward>,
    /// The per-layer input sublayer after the feed-forward.
    per_layer: Option<PerLayerBinding>,
    /// The decoder's hyper-connection streams, which the block reads and
    /// writes through its mix sites, each low-rank site bound at its own
    /// weights' elements.
    streams: Option<BlockStreams>,
    /// The n-gram input after the feed-forward.
    ngram: Option<NGramBinding>,
}

impl TargetBlockProgramSlot {
    pub fn new(mixer: MixerProgramSlot, feed_forward: Option<FeedForwardProgramSlot>) -> Self {
        Self {
            mixer,
            feed_forward: feed_forward.map(BlockFeedForward::Whole),
            per_layer: None,
            streams: None,
            ngram: None,
        }
    }

    /// The block with its feed-forward's experts in `bank`; refused of a
    /// block without a feed-forward a bank can hold.
    pub fn with_bank(self, bank: super::BankBinding) -> Result<Self, PlanError> {
        let banked = self
            .feed_forward()
            .and_then(FeedForwardProgramSlot::banked)
            .ok_or(PlanError::Topology("an expert bank beside a block without routed experts"))?;
        Ok(Self {
            feed_forward: Some(BlockFeedForward::Banked(banked, bank)),
            ..self
        })
    }

    /// The feed-forward whose experts the load streams, and its bank.
    pub fn bank(&self) -> Option<(BankedFeedForward, super::BankBinding)> {
        match self.feed_forward? {
            BlockFeedForward::Banked(banked, bank) => Some((banked, bank)),
            BlockFeedForward::Whole(_) => None,
        }
    }

    pub fn with_per_layer(self, per_layer: Option<PerLayerBinding>) -> Self {
        Self { per_layer, ..self }
    }

    pub fn per_layer(&self) -> Option<PerLayerBinding> {
        self.per_layer
    }

    pub fn with_streams(self, streams: Option<BlockStreams>) -> Self {
        Self { streams, ..self }
    }

    /// The block's streams, as its kernels bind them: none of a single
    /// stream.
    pub fn block_streams(&self) -> Option<BlockStreams> {
        self.streams
    }

    pub fn with_ngram(self, ngram: Option<NGramBinding>) -> Self {
        Self { ngram, ..self }
    }

    pub fn ngram(&self) -> Option<NGramBinding> {
        self.ngram
    }

    pub fn mixer(&self) -> MixerProgramSlot {
        self.mixer
    }

    pub fn feed_forward(&self) -> Option<FeedForwardProgramSlot> {
        self.feed_forward.map(|feed_forward| match feed_forward {
            BlockFeedForward::Whole(slot) => slot,
            BlockFeedForward::Banked(banked, _) => banked.slot(),
        })
    }
}

/// Coarse-to-exact draft vocabulary shortlist readout strategy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DraftShortlist {
    /// Narrow separate 2-bit `q2g64` coarse copy stored at `DraftOutput`.
    Separate(Element),
    /// Zero-VRAM in-place coarse Chunk-0 readout directly over a resident
    /// residual Elastic `Target::Output` (`el6` -> `P0+P1`, `el8` -> `P0..P3`),
    /// skipping `codes_hi` residual bytes.
    InPlaceElastic(Element),
}

impl DraftShortlist {
    /// The weight element projected in the coarse shortlist scan.
    pub const fn coarse_element(self) -> Element {
        match self {
            Self::Separate(element) | Self::InPlaceElastic(element) => element,
        }
    }

    /// Whether the coarse scan reads the resident `Target::Output` in-place
    /// with zero extra VRAM.
    pub const fn is_in_place(self) -> bool {
        matches!(self, Self::InPlaceElastic(_))
    }

    /// Static `COARSE` mode passed to `readout_project_rows` (`0` = exact,
    /// `1` = residual-free Chunk-0 coarse).
    pub const fn coarse_mode(self) -> u64 {
        match self {
            Self::Separate(_) => 0,
            Self::InPlaceElastic(_) => 1,
        }
    }

    /// Zero-VRAM in-place Elastic Chunk-0 shortlist when the packed readout
    /// weight has a residual plane (`el6`, `el8`) and at least
    /// [`crate::shortlist::MIN_VOCABULARY`] rows.
    pub(crate) fn in_place_elastic(vocabulary: u64, weight: Element) -> Option<Self> {
        (vocabulary >= crate::shortlist::MIN_VOCABULARY && weight.has_trellis_residual())
            .then_some(Self::InPlaceElastic(weight))
    }
}

/// The target taps a separate draft reads: each tap rounds the residual rows
/// the readout publishes into its column block of the draft input rows, and
/// the readout's features are their fusion (`project_rows` into F32).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TapProgramPlan {
    pub points: Vec<TapPoint>,
    pub fusion: Element,
    /// The extent of the fusion projection's accumulator-scale port.
    pub fusion_scale: u64,
    pub activation: Element,
    /// True for `DraftFusion::Linear` (target-side `project_rows` matmul);
    /// false for `DraftFusion::SoftmaxMix` (fused inside the RNN draft).
    pub linear_fusion: bool,
    /// Active input basis when `DraftFusion::Linear`'s `fc.weight` is a
    /// trellis weight (`block_fwht_256` ahead of `project_rows`).
    pub input_basis: Option<magnitude_family_contracts::InputBasis>,
    /// Stream count when tapping a Sinkhorn hyper-connection target
    /// (`stream_collapse` with `P = 0` computes the per-row stream mean).
    /// `None` for single-stream targets, BlockAttnRes, and low-rank gated
    /// hyper-connections (which tap each sublayer's mixed `[M, H]` input directly).
    pub streams: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetProgramPlan {
    embedding: EmbeddingBinding,
    blocks: Vec<TargetBlockProgramSlot>,
    readout: ReadoutBinding,
    features: Option<FeaturesBinding>,
    taps: Option<TapProgramPlan>,
    selection: DType,
    /// The per-layer entry the blocks' per-layer inputs come from.
    per_layer: Option<PerLayerEntryBinding>,
    /// Weighted entry RMSNorm element (`EntryNorm::Rms`), when present.
    entry_norm: Option<Element>,
}

impl TargetProgramPlan {
    pub fn new(
        embedding: EmbeddingBinding,
        blocks: Vec<TargetBlockProgramSlot>,
        readout: ReadoutBinding,
        features: Option<FeaturesBinding>,
        taps: Option<TapProgramPlan>,
        selection: DType,
    ) -> Self {
        Self {
            embedding,
            blocks,
            readout,
            features,
            taps,
            selection,
            per_layer: None,
            entry_norm: None,
        }
    }

    pub fn with_per_layer(self, per_layer: Option<PerLayerEntryBinding>) -> Self {
        Self { per_layer, ..self }
    }

    pub fn with_entry_norm(self, entry_norm: Option<Element>) -> Self {
        Self { entry_norm, ..self }
    }

    /// The per-layer entry, when the model has per-layer inputs.
    pub fn per_layer(&self) -> Option<PerLayerEntryBinding> {
        self.per_layer
    }

    /// Weighted entry RMSNorm element (`EntryNorm::Rms`), when present.
    pub fn entry_norm(&self) -> Option<Element> {
        self.entry_norm
    }

    /// Whether any target block consumes a per-row media mask (`Router::media_bias`
    /// or `NGramMedia::Blocking`).
    pub fn has_media_mask(&self) -> bool {
        self.blocks.iter().any(|block| {
            matches!(
                block.feed_forward(),
                Some(FeedForwardProgramSlot::GeneralRouted(binding)) if binding.shape.media_bias
            ) || block.ngram().is_some_and(|ng| ng.rule.media_blocking != 0)
        })
    }

    /// The draft taps whose fusion replaces the readout's features.
    pub fn taps(&self) -> Option<&TapProgramPlan> {
        self.taps.as_ref()
    }

    pub fn embedding(&self) -> EmbeddingBinding {
        self.embedding
    }

    pub fn blocks(&self) -> &[TargetBlockProgramSlot] {
        &self.blocks
    }

    pub fn readout(&self) -> ReadoutBinding {
        self.readout
    }

    pub fn features(&self) -> Option<FeaturesBinding> {
        self.features
    }

    pub fn selection(&self) -> DType {
        self.selection
    }
}

/// One draft layer: its attention over the fresh block, the same attention
/// injecting context K/V (its input norm the draft's fusion norm), its
/// feed-forward (dense or routed MoE), and its bank binding when streamed.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DraftBlockBinding {
    pub attention: AttentionBinding,
    pub injection: AttentionBinding,
    pub feed_forward: FeedForwardProgramSlot,
    pub bank: Option<(BankedFeedForward, super::BankBinding)>,
}

impl DraftBlockBinding {
    /// The feed-forward whose experts the load streams, and its bank.
    pub fn bank(&self) -> Option<(BankedFeedForward, super::BankBinding)> {
        self.bank
    }
}

/// DSpark's Markov table (an embedding) and its projection onto the
/// vocabulary (a `dense_output` over the slot logits).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MarkovBinding {
    pub embedding: Element,
    pub projection: Element,
    pub projection_kind: WeightKind,
    /// The table's width.
    pub rank: u64,
}

/// DFlash2's candidate selector: the hidden projection (a `project_rows`
/// of the output-normed proposing rows) and its two codebooks (embedding
/// gathers of the predecessor and of every candidate).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SelectorBinding {
    pub hidden: Element,
    pub predecessor: Element,
    pub successor: Element,
    pub rank: u64,
    pub top_k: u64,
    /// Active input basis when `selector_hidden.weight` is a trellis weight.
    pub input_basis: Option<magnitude_family_contracts::InputBasis>,
}

/// One convolved draft layer's unfused projections (`project_rows`, each
/// with its accumulator scale) and norms: its attention's and its
/// feed-forward's coefficient projections and norms, the attention's query,
/// key, value and output, and the feed-forward's gate, up and down.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ConvolvedLayerBinding {
    pub attention_norm: Element,
    pub attention_coefficients: ScalableWeight,
    pub query: ScalableWeight,
    pub key: ScalableWeight,
    pub value: ScalableWeight,
    pub output: ScalableWeight,
    pub feed_forward_norm: Element,
    pub feed_forward_coefficients: ScalableWeight,
    pub gate: ScalableWeight,
    pub up: ScalableWeight,
    pub down: ScalableWeight,
}

impl ConvolvedLayerBinding {
    pub fn rht_attention_coefficients(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        basis.is_some() && self.attention_coefficients.element.is_trellis()
    }
    pub fn rht_query(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        basis.is_some() && self.query.element.is_trellis()
    }
    pub fn rht_key(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        basis.is_some() && self.key.element.is_trellis()
    }
    pub fn rht_value(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        basis.is_some() && self.value.element.is_trellis()
    }
    pub fn rht_output(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        basis.is_some() && self.output.element.is_trellis()
    }
    pub fn rht_feed_forward_coefficients(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        basis.is_some() && self.feed_forward_coefficients.element.is_trellis()
    }
    pub fn rht_gate(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        basis.is_some() && self.gate.element.is_trellis()
    }
    pub fn rht_up(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        basis.is_some() && self.up.element.is_trellis()
    }
    pub fn rht_down(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        basis.is_some() && self.down.element.is_trellis()
    }
    pub fn uses_rht(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        self.rht_attention_coefficients(basis)
            || self.rht_query(basis)
            || self.rht_key(basis)
            || self.rht_value(basis)
            || self.rht_output(basis)
            || self.rht_feed_forward_coefficients(basis)
            || self.rht_gate(basis)
            || self.rht_up(basis)
            || self.rht_down(basis)
    }
    /// Whether gate and up run through fused `dense_expand` (homogeneous and unrotated).
    pub fn uses_fused_expand(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        self.gate.element == self.up.element && !self.rht_gate(basis)
    }
    /// Whether gate and up run through fused 2-way `project_segments` + `draft_gated_rows`
    /// over `block_fwht_256(convolved)` (homogeneous and trellis-rotated).
    pub fn uses_segmented_gate_up(&self, basis: Option<magnitude_family_contracts::InputBasis>) -> bool {
        self.gate.element == self.up.element && self.rht_gate(basis)
    }
}

/// A convolved backbone's block pass: every draft sublayer runs unfused
/// (normed rows, half-0 convolution, plain projections, half-1 convolution
/// plus the residual).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ConvolutionBinding {
    /// Convolution taps and coefficient groups.
    pub kernel: u64,
    pub groups: u64,
    /// Active draft input basis when at least one convolved layer projection
    /// is trellis-encoded.
    pub input_basis: Option<magnitude_family_contracts::InputBasis>,
    /// One per draft layer.
    pub layers: Vec<ConvolvedLayerBinding>,
}

/// One corrector layer's norms and projections.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CorrectorLayerBinding {
    pub attention_norm: Element,
    pub attention_input: ScalableWeight,
    pub attention_output: ScalableWeight,
    pub mlp_norm: Element,
    pub up: ScalableWeight,
    pub down: ScalableWeight,
}

/// LiLiCorr's candidate corrector: its geometry, its projections (each a
/// `project_rows` with its accumulator scale) and its norms. Its biases,
/// feature norm and projection, embeddings and attention bias are F32.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct CorrectorBinding {
    /// The block's mask slots (`J`), every one of which the corrector reads.
    pub slots: u64,
    pub width: u64,
    pub top_k: u64,
    pub heads: u64,
    pub factor: u64,
    pub mlp: u64,
    /// The candidate embeddings' projection; none when the corrector is as
    /// wide as the draft and reads them directly.
    pub token: Option<ScalableWeight>,
    pub pass: ScalableWeight,
    pub context: ScalableWeight,
    pub feature_down: ScalableWeight,
    pub layers: Vec<CorrectorLayerBinding>,
    pub output_norm: Element,
    pub anchor_norm: Element,
    pub factor_input: ScalableWeight,
    pub outgoing: ScalableWeight,
    pub incoming: ScalableWeight,
    pub anchor: ScalableWeight,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DraftProgramPlan {
    blocks: Vec<DraftBlockBinding>,
    /// The block's token table: the draft's own or the target's.
    embedding: EmbeddingBinding,
    /// Target weighted entry RMSNorm element (`EntryNorm::Rms`) when the draft
    /// shares the target's embedding table.
    entry_norm: Option<Element>,
    output_norm: Element,
    /// The owned or target-shared vocabulary projection.
    projection: ReadoutHead,
    projection_scope: WeightScope,
    /// Active input basis when the vocabulary projection is a trellis weight.
    projection_input_basis: Option<magnitude_family_contracts::InputBasis>,
    /// Coarse-to-exact shortlist readout strategy when planned for this draft
    /// (separate `DraftOutput` or zero-VRAM in-place Elastic Chunk-0).
    shortlist: Option<DraftShortlist>,
    markov: Option<MarkovBinding>,
    convolutions: Option<ConvolutionBinding>,
    selector: Option<SelectorBinding>,
    corrector: Option<CorrectorBinding>,
    /// The draft's fusion norm, which the corrector's anchor state reads.
    fusion_norm: Element,
    /// Sinkhorn hyper-connection streams, when the draft backbone uses them.
    streams: Option<SinkhornBinding>,
    /// The draft's (and its target's) hidden width.
    hidden: u64,
    activation: Element,
}

impl DraftProgramPlan {
    /// Whether any block of this draft streams its experts through the bank.
    pub fn has_bank(&self) -> bool {
        self.blocks.iter().any(|block| block.bank().is_some())
    }

    pub fn streams(&self) -> Option<SinkhornBinding> {
        self.streams
    }

    pub fn hidden(&self) -> u64 {
        self.hidden
    }

    pub fn convolutions(&self) -> Option<&ConvolutionBinding> {
        self.convolutions.as_ref()
    }

    pub fn selector(&self) -> Option<SelectorBinding> {
        self.selector
    }

    pub fn corrector(&self) -> Option<&CorrectorBinding> {
        self.corrector.as_ref()
    }

    pub fn fusion_norm(&self) -> Element {
        self.fusion_norm
    }

    pub fn blocks(&self) -> &[DraftBlockBinding] {
        &self.blocks
    }

    pub fn embedding(&self) -> EmbeddingBinding {
        self.embedding
    }

    pub fn entry_norm(&self) -> Option<Element> {
        self.entry_norm
    }

    pub fn output_norm(&self) -> Element {
        self.output_norm
    }

    pub fn projection(&self) -> ReadoutHead {
        self.projection
    }

    pub fn projection_scope(&self) -> WeightScope {
        self.projection_scope
    }

    pub fn projection_input_basis(&self) -> Option<magnitude_family_contracts::InputBasis> {
        self.projection_input_basis
    }

    pub fn shortlist(&self) -> Option<DraftShortlist> {
        self.shortlist
    }

    pub fn markov(&self) -> Option<MarkovBinding> {
        self.markov
    }

    pub fn activation(&self) -> Element {
        self.activation
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadProgramPlan {
    blocks: Vec<HeadBinding>,
    banks: Vec<Option<(BankedFeedForward, super::BankBinding)>>,
}

impl HeadProgramPlan {
    pub fn new(
        blocks: Vec<HeadBinding>,
        banks: Vec<Option<(BankedFeedForward, super::BankBinding)>>,
    ) -> Self {
        assert_eq!(blocks.len(), banks.len(), "head blocks and bank bindings must align");
        Self { blocks, banks }
    }

    pub fn blocks(&self) -> &[HeadBinding] {
        &self.blocks
    }

    pub fn bank(&self, block: usize) -> Option<(BankedFeedForward, super::BankBinding)> {
        self.banks.get(block).copied().flatten()
    }

    pub fn has_bank(&self) -> bool {
        self.banks.iter().any(Option::is_some)
    }
}

/// A draft head reading target history (`operators::SharedHead`): its input
/// is the target's embedding rows and a hidden row, each written into its
/// half of the joined rows (`tap_rows`) and projected into the head's width
/// (`project_rows`); its blocks are decoder block slots at that width whose
/// attention reads target history planes; its normalized output reads out
/// through its own table and projects back to the target's width for the
/// next chained step.
/// The physical centroid operand and model-owned canonical candidate policy.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusteredReadoutPlan {
    pub centroids: ScalableWeight,
    pub clusters: u64,
    pub selected_clusters: u64,
    pub token_order: Vec<TokenId>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SharedHeadProgramPlan {
    /// The head's residual width.
    pub width: u64,
    /// The target's token table.
    pub embedding: EmbeddingBinding,
    pub input: ScalableWeight,
    pub blocks: Vec<TargetBlockProgramSlot>,
    pub output_norm: Element,
    /// The head's own vocabulary table.
    pub projection: ReadoutHead,
    pub clustered: Option<ClusteredReadoutPlan>,
    pub chain: ScalableWeight,
    pub activation: Element,
}

/// The projector's vision program (`operators::vision`): its distinct
/// kernel specializations in first-use order, the invocations of each
/// projecting one in program order (what its tuning case measures), and the
/// tower's rows of an image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VisionProgramPlan {
    kernels: Vec<VisionKernel>,
    projections: Vec<(VisionKernel, Vec<VisionProjection>)>,
    geometry: VisionGeometry,
}

impl VisionProgramPlan {
    pub(crate) fn new(program: &VisionProgram) -> Self {
        let mut projections: Vec<(VisionKernel, Vec<VisionProjection>)> = Vec::new();
        for op in &program.ops {
            let Some(projection) = op.operands.projection() else {
                continue;
            };
            match projections.iter_mut().find(|(kernel, _)| *kernel == op.kernel) {
                Some((_, invocations)) => invocations.push(projection),
                None => projections.push((op.kernel.clone(), vec![projection])),
            }
        }
        Self {
            kernels: program.kernels().into_iter().cloned().collect(),
            projections,
            geometry: VisionGeometry {
                cell_rows: program.cell_rows,
                registers: program.registers,
            },
        }
    }

    pub fn kernels(&self) -> &[VisionKernel] {
        &self.kernels
    }

    /// Each invocation of the projecting kernel `kernel`, in program order.
    ///
    /// # Panics
    ///
    /// When the program invokes no projecting kernel `kernel`.
    pub fn projections(&self, kernel: &VisionKernel) -> &[VisionProjection] {
        self.projections
            .iter()
            .find(|(planned, _)| planned == kernel)
            .map(|(_, invocations)| invocations.as_slice())
            .unwrap_or_else(|| panic!("vision kernel {kernel:?} projects nothing"))
    }

    pub fn geometry(&self) -> VisionGeometry {
        self.geometry
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateProgramPlan {
    copies: Vec<Element>,
}

impl StateProgramPlan {
    pub fn new(copies: Vec<Element>) -> Self {
        Self { copies }
    }

    pub fn copies(&self) -> &[Element] {
        &self.copies
    }
}

/// The active drafter's program, when the plan drafts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DrafterProgramPlan {
    /// An embedded draft head with its own history.
    Head(HeadProgramPlan),
    /// A draft head reading target history.
    SharedHead(SharedHeadProgramPlan),
    /// A separate draft model.
    Draft(DraftProgramPlan),
}

/// Exact program slots in execution order. The private constructor checks
/// family topology before any program factory can attest callable slots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramPlan {
    imports: Vec<ImportProgramSlot>,
    /// Whether its steps hold the token row copy (`selection_notice`): its
    /// entries do (`ModelLoadPlan::copies_token_rows`), or a landed read of
    /// rows the device selects copies its selection for the host.
    copies_token_rows: bool,
    target: TargetProgramPlan,
    drafter: Option<Box<DrafterProgramPlan>>,
    vision: Option<VisionProgramPlan>,
    state: StateProgramPlan,
}

impl ProgramPlan {
    pub(crate) fn new(
        definition: &ModelDefinition,
        imports: Vec<ImportProgramSlot>,
        copies_token_rows: bool,
        target: TargetProgramPlan,
        drafter: Option<DrafterProgramPlan>,
        vision: Option<VisionProgramPlan>,
        state: StateProgramPlan,
    ) -> Result<Self, PlanError> {
        let is_draft = matches!(drafter, Some(DrafterProgramPlan::Draft(_)));
        if let Some(DrafterProgramPlan::Draft(draft)) = &drafter {
            if definition
                .draft
                .as_ref()
                .map(|description| description.blocks.len())
                != Some(draft.blocks.len())
            {
                return Err(PlanError::Topology(
                    "draft program slots disagree with the draft and its taps",
                ));
            }
        }
        if is_draft != target.taps.is_some() {
            return Err(PlanError::Topology(
                "draft program slots disagree with the draft and its taps",
            ));
        }
        let drafter_matches = match &drafter {
            None | Some(DrafterProgramPlan::Draft(_)) => true,
            Some(DrafterProgramPlan::Head(head)) => {
                definition
                    .head
                    .as_ref()
                    .map(|description| description.blocks.len())
                    == Some(head.blocks.len())
            }
            Some(DrafterProgramPlan::SharedHead(shared)) => {
                definition.head.as_ref().map(|description| {
                    description
                        .blocks
                        .iter()
                        .map(|block| block.blocks.len())
                        .sum::<usize>()
                }) == Some(shared.blocks.len())
            }
        };
        if target.blocks.len() != definition.decoder.blocks.len()
            || target
                .blocks
                .iter()
                .zip(&definition.decoder.blocks)
                .any(|(slot, block)| {
                    paired_block(block)
                        .map_or(true, |paired| !operators::slot_matches(&paired, slot))
                })
            || !drafter_matches
            || vision.is_some() != definition.vision.is_some()
        {
            return Err(PlanError::Topology(
                "program slots disagree with model topology",
            ));
        }
        Ok(Self {
            imports,
            copies_token_rows,
            target,
            drafter: drafter.map(Box::new),
            vision,
            state,
        })
    }

    pub fn imports(&self) -> &[ImportProgramSlot] {
        &self.imports
    }

    /// Whether its steps hold the token row copy (`selection_notice`): its
    /// entries do (`ModelLoadPlan::copies_token_rows`), or a landed read of
    /// rows the device selects copies its selection for the host.
    pub fn copies_token_rows(&self) -> bool {
        self.copies_token_rows
    }

    pub fn target(&self) -> &TargetProgramPlan {
        &self.target
    }

    /// The active drafter's program, when the plan drafts.
    pub fn drafter(&self) -> Option<&DrafterProgramPlan> {
        self.drafter.as_deref()
    }

    /// The embedded draft head's program, when it drafts.
    pub fn head(&self) -> Option<&HeadProgramPlan> {
        match self.drafter.as_deref() {
            Some(DrafterProgramPlan::Head(head)) => Some(head),
            _ => None,
        }
    }

    /// The program of a draft head reading target history, when it drafts.
    pub fn shared_head(&self) -> Option<&SharedHeadProgramPlan> {
        match self.drafter.as_deref() {
            Some(DrafterProgramPlan::SharedHead(shared)) => Some(shared),
            _ => None,
        }
    }

    /// Whether a draft head of either form drafts (MTP).
    pub fn drafts_with_head(&self) -> bool {
        matches!(
            self.drafter.as_deref(),
            Some(DrafterProgramPlan::Head(_) | DrafterProgramPlan::SharedHead(_))
        )
    }

    /// The separate draft's program, when it drafts.
    pub fn draft(&self) -> Option<&DraftProgramPlan> {
        match self.drafter.as_deref() {
            Some(DrafterProgramPlan::Draft(draft)) => Some(draft),
            _ => None,
        }
    }

    pub fn vision(&self) -> Option<&VisionProgramPlan> {
        self.vision.as_ref()
    }

    pub fn state(&self) -> &StateProgramPlan {
        &self.state
    }
}

/// Build an [`EmbeddingBinding`] from a planned scalable embedding weight and
/// optional artifact input basis. Only trellis (`ELASTIC_1..8`) tables consume
/// `input_basis`, and they require a static universal basis (`rht256` fixed
/// seed or `wht256`) and hidden width divisible by 256.
#[inline(never)]
fn plan_embedding_binding(
    weight: super::ScalableWeight,
    activation: Element,
    hidden: u64,
    input_basis: Option<magnitude_family_contracts::InputBasis>,
) -> Result<EmbeddingBinding, PlanError> {
    let rht_mode = match input_basis.filter(|_| weight.element.is_trellis()) {
        None => 0u8,
        Some(basis) => {
            let Some(mode) = basis.static_rht_mode() else {
                return Err(PlanError::Unsupported(
                    "custom-seed rht256 input basis is unsupported for embedding tables",
                ));
            };
            if hidden == 0 || !hidden.is_multiple_of(256) {
                return Err(PlanError::Unsupported(
                    "rotated trellis embedding table requires hidden width divisible by 256",
                ));
            }
            mode as u8
        }
    };
    Ok(EmbeddingBinding {
        table: weight.element,
        activation,
        table_scale: weight.scale.min(2) as u8,
        rht_mode,
    })
}

pub(super) fn derive_program_plan(
    definition: &ModelDefinition,
    target: &[WeightPlan],
    head: Option<&[WeightPlan]>,
    vision: Option<&[WeightPlan]>,
    host_tables: &[HostTablePlan],
    readout_choices: &[super::ReadoutClassChoice],
    bank: Option<&super::ExpertBankPlan>,
    entry_copies_token_rows: bool,
    history: KvCodec,
) -> Result<ProgramPlan, PlanError> {
    operators::admit(definition, head.is_some())?;
    let lookup = |weights: &[WeightPlan], scope, kind| planned_element(weights, scope, kind);
    let mut seen_imports = HashSet::new();
    let mut imports = Vec::new();
    for slot in target
        .iter()
        .chain(head.unwrap_or_default())
        .chain(vision.unwrap_or_default())
        .filter_map(ImportProgramSlot::required_for)
    {
        if seen_imports.insert(slot) {
            imports.push(slot);
        }
    }
    // Steps hold the token row copy where their entries do
    // (`ModelLoadPlan::copies_token_rows`), and where a read of rows the
    // device selects from an imported table copies its selection for the
    // host, which lands them in the table's landing slots.
    let copies_token_rows = entry_copies_token_rows
        || target
            .iter()
            .chain(head.unwrap_or_default())
            .any(WeightPlan::lands_selected_rows);
    let activation = activation_dtype(definition.decoder.activation_dtype);
    let active_element = Element::dense(activation);
    let embedding = plan_embedding_binding(
        planned_scalable(target, WeightScope::Target, WeightKind::Embedding)?,
        active_element,
        definition.decoder.hidden,
        definition.decoder.input_basis,
    )?;
    let decoder = &definition.decoder;
    let has_vision = definition.vision.is_some();
    let streams = operators::streams::StreamsGeometry::of(decoder)?;
    let mut blocks = Vec::with_capacity(decoder.blocks.len());
    for (index, block) in decoder.blocks.iter().enumerate() {
        let index = u32::try_from(index)
            .map_err(|_| PlanError::Arithmetic("target block index exceeds u32"))?;
        let paired = paired_block(block)?;
        let [mixer, feed_forward] = paired_scopes(index, WeightScope::TargetSublayer);
        let slot = TargetBlockProgramSlot::new(
                mixer_slot(
                    &paired,
                    decoder.hidden,
                    decoder.context_limit,
                    |kind| lookup(target, mixer, kind),
                    |kind| planned_scalable(target, mixer, kind),
                    active_element,
                    history,
                    Some(operators::attention::DecoderSite {
                        decoder,
                        index: SublayerIndex { block: index, sublayer: 0 },
                    }),
                )?,
                paired
                    .feed_forward
                    .map(|sublayer| {
                        feed_forward_slot(
                            &sublayer,
                            decoder.hidden,
                            feed_forward,
                            |scope, kind| lookup(target, scope, kind),
                            |scope, kind| planned_scalable(target, scope, kind),
                            active_element,
                            has_vision,
                            decoder.input_basis,
                        )
                    })
                    .transpose()?,
            )
            .with_per_layer(
                paired
                    .per_layer
                    .map(|sublayer| {
                        let scope = WeightScope::TargetSublayer(SublayerIndex {
                            block: index,
                            sublayer: 2,
                        });
                        let entry = decoder.entry.per_layer.as_ref().ok_or(PlanError::Topology(
                            "a per-layer input sublayer without a per-layer entry",
                        ))?;
                        operators::per_layer::binding(
                            sublayer,
                            entry,
                            decoder.hidden,
                            |kind| lookup(target, scope, kind),
                            |kind| planned_scalable(target, scope, kind),
                            active_element,
                            decoder.input_basis,
                        )
                    })
                    .transpose()?,
            )
            .with_streams(
                streams
                    .map(|geometry| {
                        BlockStreams::of(
                            geometry,
                            |geometry| {
                                // The last block ends with the decoder's exit site.
                                let last = index as usize + 1 == decoder.blocks.len();
                                operators::streams::binding(
                                    geometry,
                                    mixer,
                                    paired.feed_forward.is_some().then_some(feed_forward),
                                    last.then_some(WeightScope::Target),
                                    |scope, kind| lookup(target, scope, kind),
                                    |scope, kind| planned_scalable(target, scope, kind),
                                    active_element,
                                    decoder.input_basis,
                                )
                            },
                            || SinkhornExit::of_decoder(decoder),
                        )
                    })
                    .transpose()?,
            )
            .with_ngram(
                paired
                    .ngram
                    .map(|sublayer| {
                        let scope = WeightScope::TargetSublayer(SublayerIndex {
                            block: index,
                            sublayer: 2,
                        });
                        // The table's slots, resident, filled by the host.
                        let table = target
                            .iter()
                            .find(|table| {
                                table.role
                                    == WeightRole {
                                        scope,
                                        kind: WeightKind::NGramTable,
                                    }
                            })
                            .and_then(|table| match table.streamed()?.fill {
                                TableFill::Stored => Some(table.resident),
                                TableFill::Imported(_) => None,
                            })
                            .ok_or(PlanError::Topology(
                                "an n-gram input without its stored table",
                            ))?;
                        operators::ngram::binding(
                            sublayer,
                            decoder,
                            |kind| lookup(target, scope, kind),
                            |kind| planned_scalable(target, scope, kind),
                            table,
                            active_element,
                            has_vision,
                        )
                    })
                    .transpose()?,
            );
        blocks.push(
            match bank.and_then(|bank| bank.feed_forward(feed_forward).map(|(layer, _)| bank.binding(layer))) {
                Some(bank) => slot.with_bank(bank.map_err(PlanError::ResourcePlanning)?)?,
                None => slot,
            },
        );
    }
    let per_layer_entry = decoder
        .entry
        .per_layer
        .as_ref()
        .map(|entry| {
            let table = host_tables
                .iter()
                .find(|table| table.role.kind == WeightKind::PerLayerTable)
                .ok_or(PlanError::Topology(
                    "a per-layer entry without its host table",
                ))?;
            let projection = planned_scalable(
                target,
                WeightScope::Target,
                WeightKind::PerLayerModelProjection,
            )?
            .element;
            if decoder.input_basis.is_some()
                && (table.resident.is_trellis() || projection.is_trellis())
            {
                return Err(PlanError::Unsupported(
                    "rotated trellis per-layer weights are unsupported",
                ));
            }
            Ok::<_, PlanError>(PerLayerEntryBinding {
                hidden: decoder.hidden,
                layers: entry.layers,
                width: entry.width,
                table_source: table.source,
                table: table.resident,
                // `project_rows` binds the projection's scale (WS).
                projection,
                norm: lookup(
                    target,
                    WeightScope::Target,
                    WeightKind::PerLayerProjectionNorm,
                )?,
                activation: active_element,
            })
        })
        .transpose()?;
    let readout_head = planned_readout_recipe(target, WeightScope::Target, readout_choices)?;
    let readout = ReadoutBinding {
        // A low-rank exit site's partials bind an empty F32 norm; every
        // other exit row the readout normalizes (`InputForm::exit`).
        norm: match operators::InputForm::exit(decoder).normalized {
            false => Element::f32(),
            true => lookup(target, WeightScope::Target, WeightKind::OutputNorm)?,
        },
        head: readout_head,
        activation: active_element,
        input_basis: decoder
            .input_basis
            .filter(|_| readout_head.packed().element.is_trellis()),
    };
    // A selected separate draft is the drafter; a draft head otherwise.
    let separate = head.and(definition.draft.as_ref());
    let taps = separate
        .map(|draft| {
            let fusion = planned_scalable(target, WeightScope::Draft, WeightKind::DraftFusion)?;
            let linear_fusion = matches!(
                draft.fusion,
                magnitude_family_contracts::DraftFusion::Linear { .. }
            );
            let input_basis = draft
                .input_basis
                .filter(|_| linear_fusion && fusion.element.is_trellis());
            if input_basis.is_some() {
                let fusion_k = (draft.taps.len() as u64)
                    .checked_mul(decoder.hidden)
                    .ok_or(PlanError::Arithmetic("draft fusion width overflows"))?;
                if fusion_k == 0 || !fusion_k.is_multiple_of(256) {
                    return Err(PlanError::Unsupported(
                        "rotated trellis draft fusion requires input width divisible by 256",
                    ));
                }
            }
            let streams = match &decoder.residual {
                magnitude_family_contracts::ResidualForm::HyperConnections(hc)
                    if matches!(
                        hc.mixing,
                        magnitude_family_contracts::HyperConnectionMixing::Sinkhorn { .. }
                    ) =>
                {
                    Some(hc.streams)
                }
                magnitude_family_contracts::ResidualForm::Single
                | magnitude_family_contracts::ResidualForm::BlockAttention { .. }
                | magnitude_family_contracts::ResidualForm::HyperConnections(_) => None,
            };
            Ok::<_, PlanError>(TapProgramPlan {
                points: draft.taps.clone(),
                fusion: fusion.element,
                fusion_scale: fusion.scale,
                activation: active_element,
                linear_fusion,
                input_basis,
                streams,
            })
        })
        .transpose()?;
    let entry_norm = match &decoder.entry.norm {
        Some(magnitude_family_contracts::EntryNorm::Rms { .. }) => {
            Some(lookup(target, WeightScope::Target, WeightKind::EntryNorm)?)
        }
        _ => None,
    };
    let target_program = TargetProgramPlan::new(
        embedding,
        blocks,
        readout,
        Some(FeaturesBinding {
            norm: readout.norm,
            activation: active_element,
        }),
        taps,
        activation,
    )
    .with_per_layer(per_layer_entry)
    .with_entry_norm(entry_norm);
    let drafter = match head {
        None => None,
        Some(weights) => match (definition.draft.as_ref(), definition.head.as_ref()) {
            (Some(draft), _) => Some(DrafterProgramPlan::Draft(draft_program_plan(
                draft,
                decoder.hidden,
                decoder.input_basis,
                entry_norm,
                target,
                weights,
                active_element,
                readout_choices,
                bank,
            )?)),
            (None, Some(head)) => match operators::head_form(head, decoder)? {
                operators::HeadForm::Shared(shared) => Some(DrafterProgramPlan::SharedHead(
                    shared_head_program_plan(
                        &shared,
                        embedding,
                        weights,
                        active_element,
                        readout_choices,
                        history,
                    )?,
                )),
                operators::HeadForm::Causal => {
                    let head_input_basis = (head.component
                        == magnitude_family_contracts::HeadComponent::Target)
                        .then_some(decoder.input_basis)
                        .flatten();
                    let mut slots = Vec::with_capacity(head.depth());
                    let mut banks = Vec::with_capacity(head.depth());
                    for (index, head_block) in head.blocks.iter().enumerate() {
                        let index = u32::try_from(index)
                            .map_err(|_| PlanError::Arithmetic("head block index exceeds u32"))?;
                        let scope = WeightScope::HeadBlock(index);
                        let paired = paired_block(CausalHeadBlock::of(head, head_block)?.block)?;
                        let [mixer, feed_forward] = paired_scopes(index, WeightScope::HeadSublayer);
                        let attention = attention_slot(
                            &paired,
                            decoder.hidden,
                            |kind| lookup(weights, mixer, kind),
                            |kind| planned_scalable(weights, mixer, kind),
                            active_element,
                            super::resources::drafter_kv_codec(definition, history),
                            Some(decoder.context_limit),
                            head_input_basis,
                        )?;
                        let streams = operators::streams::StreamsGeometry::from_residual(
                            decoder.hidden,
                            &head_block.residual,
                        )?
                        .map(|geometry| {
                            // Admission runs heads over low-rank streams only.
                            let geometry = geometry.low_rank().ok_or(PlanError::Unsupported(
                                operators::SINKHORN_HEAD,
                            ))?;
                            operators::streams::binding(
                                geometry,
                                mixer,
                                Some(feed_forward),
                                Some(scope),
                                |scope, kind| lookup(weights, scope, kind),
                                |scope, kind| planned_scalable(weights, scope, kind),
                                active_element,
                                head_input_basis,
                            )
                        })
                        .transpose()?;
                        let feed_forward_slot = feed_forward_slot(
                            &paired.feed_forward.ok_or(PlanError::Unsupported(
                                "draft head block without feed-forward",
                            ))?,
                            decoder.hidden,
                            feed_forward,
                            |scope, kind| lookup(weights, scope, kind),
                            |scope, kind| planned_scalable(weights, scope, kind),
                            active_element,
                            false,
                            head_input_basis,
                        )?;
                        let bank_binding = bank
                            .and_then(|bank| {
                                bank.layer(feed_forward).map(|(layer, _)| {
                                    let banked = feed_forward_slot
                                        .banked()
                                        .ok_or(PlanError::Topology("a banked head layer is not routed"))?;
                                    let binding = bank.binding(layer).map_err(PlanError::InvalidDefinition)?;
                                    Ok::<_, PlanError>((banked, binding))
                                })
                            })
                            .transpose()?;
                        banks.push(bank_binding);
                        let projection = planned_readout_recipe(
                            target,
                            WeightScope::Target,
                            readout_choices,
                        )?;
                        let projection_input_basis = decoder
                            .input_basis
                            .filter(|_| projection.packed().element.is_trellis());
                        let head_embedding = planned_scalable(
                            target,
                            WeightScope::Target,
                            WeightKind::Embedding,
                        )?;
                        if head_embedding.scale != 0
                            || (decoder.input_basis.is_some()
                                && head_embedding.element.is_trellis())
                        {
                            return Err(PlanError::Unsupported(
                                "scaled or rotated trellis token_embd.weight is unsupported by MTP draft_rows head",
                            ));
                        }
                        slots.push(HeadBinding {
                            streams,
                            conditioning: if head.residual_conditioning() {
                                Element::f32()
                            } else {
                                active_element
                            },
                            embedding_table: head_embedding.element,
                            embedding_norm: lookup(weights, scope, WeightKind::HeadEmbeddingNorm)?,
                            hidden_norm: lookup(weights, scope, WeightKind::HeadHiddenNorm)?,
                            combine: lookup(weights, scope, WeightKind::HeadCombine)?,
                            attention,
                            feed_forward: feed_forward_slot,
                            output_norm: if streams.is_some() {
                                active_element
                            } else {
                                lookup(weights, scope, WeightKind::OutputNorm)?
                            },
                            projection,
                            projection_input_basis,
                            shortlist: weights
                                .iter()
                                .find(|weight| {
                                    weight.role
                                        == WeightRole {
                                            scope,
                                            kind: WeightKind::DraftOutput,
                                        }
                                })
                                .map(|weight| DraftShortlist::Separate(weight.resident))
                                .or_else(|| {
                                    (index == 0 && CausalHeadBlock::of(head, head_block).is_ok())
                                        .then(|| in_place_elastic_shortlist(target, projection))
                                        .flatten()
                                }),
                            activation: active_element,
                        });
                    }
                    Some(DrafterProgramPlan::Head(HeadProgramPlan::new(slots, banks)))
                }
            },
            (None, None) => {
                return Err(PlanError::Topology(
                    "head weights without a head definition",
                ));
            }
        },
    };
    let vision_program = match (definition.vision.as_deref(), vision) {
        (Some(description), Some(weights)) => {
            let program = operators::vision::vision_program(description, &|role| {
                lookup(weights, role.scope, role.kind)
            })?;
            Some(VisionProgramPlan::new(&program))
        }
        (_, None) => None,
        _ => {
            return Err(PlanError::Topology(
                "vision component and definition disagree",
            ));
        }
    };
    let mut copies = vec![
        Element::f32(),
        Element::f16(),
        Element::bf16(),
        Element::u32(),
    ];
    // A selected read's indexer keeps its raw keys' coordinates as i32.
    if decoder.sublayers().any(|(_, sublayer)| {
        matches!(
            &sublayer.op,
            Operator::Attention(attention)
                if attention
                    .history
                    .iter()
                    .any(|source| matches!(source.reads, HistoryReads::Selected(_)))
        )
    }) {
        copies.push(Element::i32());
    }
    let state = StateProgramPlan::new(copies);
    ProgramPlan::new(
        definition,
        imports,
        copies_token_rows,
        target_program,
        drafter,
        vision_program,
        state,
    )
}

/// The program slots of a draft head reading target history, from its own
/// weights (`weights`) and the target's token table. Its attention reads the
/// target's history, so it binds the target's history codec.
fn shared_head_program_plan(
    head: &operators::SharedHead,
    embedding: EmbeddingBinding,
    weights: &[WeightPlan],
    activation: Element,
    readout_choices: &[super::ReadoutClassChoice],
    history: KvCodec,
) -> Result<SharedHeadProgramPlan, PlanError> {
    let lookup = |scope, kind| planned_element(weights, scope, kind);
    let scope = WeightScope::HeadBlock(0);
    let mut blocks = Vec::with_capacity(head.blocks.len());
    for (index, block) in head.blocks.iter().enumerate() {
        let index = u32::try_from(index)
            .map_err(|_| PlanError::Arithmetic("head block index exceeds u32"))?;
        let paired = paired_block(block)?;
        let [mixer, feed_forward] = paired_scopes(index, WeightScope::HeadSublayer);
        blocks.push(TargetBlockProgramSlot::new(
            // A Shared head reads every visible row (`admit_shared_head`).
            mixer_slot(
                &paired,
                head.width,
                0,
                |kind| lookup(mixer, kind),
                |kind| planned_scalable(weights, mixer, kind),
                activation,
                history,
                None,
            )?,
            paired
                .feed_forward
                .map(|sublayer| {
                    feed_forward_slot(
                        &sublayer,
                        head.width,
                        feed_forward,
                        lookup,
                        |scope, kind| planned_scalable(weights, scope, kind),
                        activation,
                        false,
                        None,
                    )
                })
                .transpose()?,
        ));
    }
    Ok(SharedHeadProgramPlan {
        width: head.width,
        embedding,
        input: planned_scalable(weights, scope, WeightKind::HeadInputProjection)?,
        blocks,
        output_norm: lookup(scope, WeightKind::OutputNorm)?,
        projection: planned_readout_recipe(weights, scope, readout_choices)?,
        clustered: match &head.readout.policy {
            ProposalReadoutPolicy::Full => None,
            ProposalReadoutPolicy::Clustered {
                centroids,
                token_order,
                selected_clusters,
            } => Some(ClusteredReadoutPlan {
                centroids: planned_scalable(weights, scope, WeightKind::OutputCentroids)?,
                clusters: centroids.shape[0],
                selected_clusters: *selected_clusters,
                token_order: token_order.clone(),
            }),
        },
        chain: planned_scalable(weights, scope, WeightKind::HeadChainProjection)?,
        activation,
    })
}

/// Zero-VRAM in-place Elastic coarse shortlist (`el6` -> `P0+P1`, `el8` -> `P0..P3`)
/// directly over the resident `Target::Output` tensor when `Target::Output` is a
/// packed residual Trellis weight of at least [`crate::shortlist::MIN_VOCABULARY`] rows.
fn in_place_elastic_shortlist(
    target: &[WeightPlan],
    projection: ReadoutHead,
) -> Option<DraftShortlist> {
    let output = target.iter().find(|weight| {
        weight.role
            == WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            }
    })?;
    let vocabulary = output.shape.first().copied().unwrap_or(0);
    match projection {
        ReadoutHead::Packed { weight, .. } => DraftShortlist::in_place_elastic(vocabulary, weight),
        _ => None,
    }
}

/// The separate draft's program slots from its weights (`weights`, the
/// drafter's own) and the target's (the fusion norm, the target's embedding
/// and vocabulary projection).
fn draft_program_plan(
    draft: &DraftDefinition,
    hidden: u64,
    target_input_basis: Option<magnitude_family_contracts::InputBasis>,
    target_entry_norm: Option<Element>,
    target: &[WeightPlan],
    weights: &[WeightPlan],
    activation: Element,
    readout_choices: &[super::ReadoutClassChoice],
    bank: Option<&super::ExpertBankPlan>,
) -> Result<DraftProgramPlan, PlanError> {
    let lookup = |weights: &[WeightPlan], scope, kind| planned_element(weights, scope, kind);
    let fusion_norm = lookup(target, WeightScope::Draft, WeightKind::DraftFusionNorm)?;
    let mut blocks = Vec::with_capacity(draft.blocks.len());
    for index in 0..draft.blocks.len() {
        let paired = operators::draft::draft_block(draft, index)?;
        let block = u32::try_from(index)
            .map_err(|_| PlanError::Arithmetic("draft block index exceeds u32"))?;
        let [mixer, feed_forward] = paired_scopes(block, WeightScope::DraftSublayer);
        // Draft history is dense, as a draft head's is.
        let attention = attention_slot(
            &paired,
            hidden,
            |kind| lookup(weights, mixer, kind),
            |kind| planned_scalable(weights, mixer, kind),
            activation,
            KvCodec::Dense,
            None,
            draft.input_basis,
        )?;
        let feed_forward_slot = feed_forward_slot(
            &paired
                .feed_forward
                .ok_or(PlanError::Unsupported("draft layer without feed-forward"))?,
            hidden,
            feed_forward,
            |scope, kind| lookup(weights, scope, kind),
            |scope, kind| planned_scalable(weights, scope, kind),
            activation,
            false,
            draft.input_basis,
        )?;
        let bank_binding = bank
            .and_then(|bank| {
                bank.layer(feed_forward).map(|(layer, _)| {
                    let banked = feed_forward_slot
                        .banked()
                        .ok_or(PlanError::Topology("a banked draft layer is not routed"))?;
                    let binding = bank.binding(layer).map_err(PlanError::InvalidDefinition)?;
                    Ok::<_, PlanError>((banked, binding))
                })
            })
            .transpose()?;
        blocks.push(DraftBlockBinding {
            attention,
            injection: attention.as_key_value_only(fusion_norm),
            feed_forward: feed_forward_slot,
            bank: bank_binding,
        });
    }
    let streams = operators::streams::StreamsGeometry::from_residual(hidden, &draft.residual)?
        .map(|geometry| {
            let (input, mixing) = match geometry.mixing {
                operators::streams::StreamsMixing::Sinkhorn { input, numerics } => {
                    (input, numerics)
                }
                operators::streams::StreamsMixing::LowRank { .. }
                | operators::streams::StreamsMixing::Static => {
                    return Err(PlanError::Unsupported(
                        "draft layers admit Sinkhorn hyper-connections only",
                    ));
                }
            };
            let exit = match input {
                magnitude_family_contracts::SinkhornInput::PreviousSite => {
                    operators::streams::SinkhornExit::LastPre
                }
                magnitude_family_contracts::SinkhornInput::OwnSite => {
                    operators::streams::SinkhornExit::Mean
                }
            };
            Ok(SinkhornBinding {
                hidden: geometry.hidden,
                streams: geometry.streams,
                input,
                mixing,
                exit,
            })
        })
        .transpose()?;
    // The draft's head entry binds the projection's scale port as the
    // target readout does; the target's projection is read as it is
    // stored, its planes when a reader of it selected a class.
    let (projection, projection_scope, projection_input_basis) = if draft.output.is_some() {
        let projection = planned_readout(weights, WeightScope::Draft)?;
        let basis = draft
            .input_basis
            .filter(|_| projection.packed().element.is_trellis());
        (projection, WeightScope::Draft, basis)
    } else {
        let projection = planned_readout_recipe(target, WeightScope::Target, readout_choices)?;
        let basis = target_input_basis.filter(|_| projection.packed().element.is_trellis());
        (projection, WeightScope::Target, basis)
    };
    let admits_in_place_shortlist = draft.output.is_none()
        && !matches!(
            draft.method,
            DraftMethod::DSpark {
                markov: magnitude_family_contracts::MarkovHead::RnnHidden(_),
                ..
            }
        )
        && match &draft.method {
            DraftMethod::DFlash2 { selector } => selector.top_k <= crate::shortlist::SHORTLIST_K,
            DraftMethod::LiLiCorr { corrector } => corrector.top_k <= crate::shortlist::SHORTLIST_K,
            _ => true,
        };
    let shortlist = weights
        .iter()
        .find(|weight| {
            weight.role
                == WeightRole {
                    scope: WeightScope::Draft,
                    kind: WeightKind::DraftOutput,
                }
        })
        .map(|weight| DraftShortlist::Separate(weight.resident))
        .or_else(|| {
            admits_in_place_shortlist
                .then(|| in_place_elastic_shortlist(target, projection))
                .flatten()
        });
    let convolutions = draft
        .convolutions
        .as_ref()
        .map(|convolutions| {
            let layers = (0..convolutions.layers.len())
                .map(|index| {
                    let block = u32::try_from(index)
                        .map_err(|_| PlanError::Arithmetic("draft block index exceeds u32"))?;
                    let [mixer, feed_forward] = paired_scopes(block, WeightScope::DraftSublayer);
                    let projection = |scope, kind| planned_scalable(weights, scope, kind);
                    let layer = ConvolvedLayerBinding {
                        attention_norm: lookup(weights, mixer, WeightKind::InputNorm)?,
                        attention_coefficients: projection(
                            mixer,
                            WeightKind::ConvolutionProjection,
                        )?,
                        query: projection(mixer, WeightKind::Query)?,
                        key: projection(mixer, WeightKind::Key)?,
                        value: projection(mixer, WeightKind::Value)?,
                        output: projection(mixer, WeightKind::AttentionOutput)?,
                        feed_forward_norm: lookup(weights, feed_forward, WeightKind::InputNorm)?,
                        feed_forward_coefficients: projection(
                            feed_forward,
                            WeightKind::ConvolutionProjection,
                        )?,
                        gate: projection(feed_forward, WeightKind::DenseGate)?,
                        up: projection(feed_forward, WeightKind::DenseUp)?,
                        down: projection(feed_forward, WeightKind::DenseDown)?,
                    };
                    if let Some(basis) = draft.input_basis {
                        let check_k = |enabled: bool, k: u64| {
                            if enabled && (k == 0 || !k.is_multiple_of(256)) {
                                return Err(PlanError::Unsupported(
                                    "rotated trellis draft projection requires input width divisible by 256",
                                ));
                            }
                            Ok(())
                        };
                        check_k(
                            layer.rht_attention_coefficients(Some(basis))
                                || layer.rht_query(Some(basis))
                                || layer.rht_key(Some(basis))
                                || layer.rht_value(Some(basis))
                                || layer.rht_feed_forward_coefficients(Some(basis))
                                || layer.rht_gate(Some(basis))
                                || layer.rht_up(Some(basis)),
                            hidden,
                        )?;
                        let widths = blocks[index].attention.shape.widths;
                        let attn_k = widths.kv_heads * widths.group * widths.width;
                        check_k(layer.rht_output(Some(basis)), attn_k)?;
                        let ffn_k = match blocks[index].feed_forward {
                            FeedForwardProgramSlot::Dense(dense) => dense.features,
                            _ => 0,
                        };
                        check_k(layer.rht_down(Some(basis)), ffn_k)?;
                    }
                    Ok(layer)
                })
                .collect::<Result<Vec<_>, PlanError>>()?;
            let input_basis = draft
                .input_basis
                .filter(|basis| layers.iter().any(|layer| layer.uses_rht(Some(*basis))));
            Ok::<_, PlanError>(ConvolutionBinding {
                kernel: convolutions.kernel,
                groups: hidden / convolutions.group,
                input_basis,
                layers,
            })
        })
        .transpose()?;
    let selector = match &draft.method {
        DraftMethod::DFlash2 { selector } => {
            let hidden_weight =
                planned_scalable(weights, WeightScope::Draft, WeightKind::SelectorHidden)?.element;
            let input_basis = draft.input_basis.filter(|_| hidden_weight.is_trellis());
            if input_basis.is_some() && (hidden == 0 || !hidden.is_multiple_of(256)) {
                return Err(PlanError::Unsupported(
                    "rotated trellis selector projection requires input width divisible by 256",
                ));
            }
            Some(SelectorBinding {
                // `project_rows` binds the projection's scale (WS).
                hidden: hidden_weight,
                predecessor: lookup(weights, WeightScope::Draft, WeightKind::SelectorPredecessor)?,
                successor: lookup(weights, WeightScope::Draft, WeightKind::SelectorSuccessor)?,
                rank: selector.rank,
                top_k: selector.top_k,
                input_basis,
            })
        }
        _ => None,
    };
    let draft_embedding = match &draft.embedding {
        DraftEmbedding::Target => plan_embedding_binding(
            planned_scalable(target, WeightScope::Target, WeightKind::Embedding)?,
            activation,
            hidden,
            target_input_basis,
        )?,
        DraftEmbedding::Own(_) => plan_embedding_binding(
            planned_scalable(weights, WeightScope::Draft, WeightKind::Embedding)?,
            activation,
            hidden,
            draft.input_basis,
        )?,
    };
    Ok(DraftProgramPlan {
        blocks,
        streams,
        embedding: draft_embedding,
        entry_norm: match &draft.embedding {
            DraftEmbedding::Target => target_entry_norm,
            DraftEmbedding::Own(_) => None,
        },
        output_norm: lookup(weights, WeightScope::Draft, WeightKind::OutputNorm)?,
        projection,
        projection_scope,
        projection_input_basis,
        shortlist,
        markov: match &draft.method {
            DraftMethod::DSpark { markov, .. } => {
                let (projection_kind, projection) = match markov {
                    magnitude_family_contracts::MarkovHead::Bilinear { .. } => (
                        WeightKind::MarkovProjection,
                        planned_scalable(weights, WeightScope::Draft, WeightKind::MarkovProjection)?
                            .element,
                    ),
                    magnitude_family_contracts::MarkovHead::RnnHidden(_) => (
                        WeightKind::MarkovHiddenOutWeight,
                        planned_scalable(
                            weights,
                            WeightScope::Draft,
                            WeightKind::MarkovHiddenOutWeight,
                        )?
                        .element,
                    ),
                };
                Some(MarkovBinding {
                    embedding: lookup(weights, WeightScope::Draft, WeightKind::MarkovEmbedding)?,
                    projection,
                    projection_kind,
                    rank: markov.rank(),
                })
            }
            _ => None,
        },
        convolutions,
        selector,
        corrector: match &draft.method {
            DraftMethod::LiLiCorr { corrector } => {
                Some(corrector_binding(corrector, draft.max_proposals(), weights)?)
            }
            _ => None,
        },
        fusion_norm,
        hidden,
        activation,
    })
}

/// The corrector's planned projections and norms.
fn corrector_binding(
    corrector: &CandidateCorrector,
    slots: u64,
    weights: &[WeightPlan],
) -> Result<CorrectorBinding, PlanError> {
    let affine = |scope, site| {
        planned_scalable(
            weights,
            scope,
            WeightKind::Corrector(CorrectorWeight::Affine {
                site,
                part: AffinePart::Weight,
            }),
        )
    };
    let norm = |scope, weight| planned_element(weights, scope, WeightKind::Corrector(weight));
    let draft = WeightScope::Draft;
    Ok(CorrectorBinding {
        slots,
        width: corrector.width,
        top_k: corrector.top_k,
        heads: corrector.heads,
        factor: corrector.factor,
        mlp: corrector.mlp(),
        token: corrector
            .token
            .as_ref()
            .map(|_| affine(draft, CorrectorSite::Token))
            .transpose()?,
        pass: affine(draft, CorrectorSite::Pass)?,
        context: affine(draft, CorrectorSite::Context)?,
        feature_down: affine(draft, CorrectorSite::FeatureDown)?,
        layers: (0..corrector.layers.len())
            .map(|index| {
                let scope = WeightScope::CorrectorLayer(
                    u32::try_from(index)
                        .map_err(|_| PlanError::Arithmetic("corrector layer index exceeds u32"))?,
                );
                Ok(CorrectorLayerBinding {
                    attention_norm: norm(scope, CorrectorWeight::AttentionNorm)?,
                    attention_input: affine(scope, CorrectorSite::AttentionInput)?,
                    attention_output: affine(scope, CorrectorSite::AttentionOutput)?,
                    mlp_norm: norm(scope, CorrectorWeight::MlpNorm)?,
                    up: affine(scope, CorrectorSite::Up)?,
                    down: affine(scope, CorrectorSite::Down)?,
                })
            })
            .collect::<Result<Vec<_>, PlanError>>()?,
        output_norm: norm(draft, CorrectorWeight::OutputNorm)?,
        anchor_norm: norm(draft, CorrectorWeight::AnchorNorm)?,
        factor_input: affine(draft, CorrectorSite::FactorInput)?,
        outgoing: affine(draft, CorrectorSite::Outgoing)?,
        incoming: affine(draft, CorrectorSite::Incoming)?,
        anchor: affine(draft, CorrectorSite::Anchor)?,
    })
}

/// The weight scopes of a paired block's mixer and feed-forward sublayers.
fn paired_scopes(block: u32, scope: fn(SublayerIndex) -> WeightScope) -> [WeightScope; 2] {
    [0, 1].map(|sublayer| scope(SublayerIndex { block, sublayer }))
}
