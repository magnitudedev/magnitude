//! The sublayer operators this executor implements (model-family plan §3.2).
//!
//! A model definition describes any decoder the family contract can express.
//! This module is the one place that decides which of those forms the
//! executor runs, and rejects every other form with a typed plan error, so
//! assessment reports it `Incompatible` rather than failing on a device.

pub(crate) mod attention;
pub(crate) mod block;
pub(crate) mod block_attn_res;
pub(crate) mod dense_ffn;
pub(crate) mod draft;
pub(crate) mod gated_delta;
pub(crate) mod ngram;
pub(crate) mod output;
pub(crate) mod parallel;
pub(crate) mod per_layer;
pub(crate) mod routed;
pub(crate) mod short_conv;
pub(crate) mod state_space;
pub(crate) mod streams;
pub(crate) mod vision;

use crate::SublayerTail;
use crate::error::PlanError;
use magnitude_family_contracts::{
    Attention, Block, BlockAttentionInput, BlockAttentionNorm, BlockAttentionQueries,
    BlockAttentionStream, BlockTransition, BranchOutput, CausalShortConv, CrossPassInput,
    CrossPassMessage, Decoder, DenseFfn, EntryNorm, ExitNorm, ExitSite, GluLimit,
    Head, HeadBlock, HeadChain, HeadComponent, HeadHistory, HeadInput, HeadReadout,
    HyperConnectionExit, HyperConnectionInput, HyperConnectionWeights, InputNorm, LayerNorm,
    LowRankGatedSite, MessageController, MessageControllerPart, ModelDefinition, Operator,
    OutputForm, ProposalReadoutPolicy, ResidualForm, RmsNorm, RoutedFfn, RouterInput, Sublayer,
    SublayerIndex, VisionWeight, VocabularyProjection, WeightDescriptor, WeightKind, WeightRole,
    WeightScope,
};
use magnitude_family_contracts::{HistoryReads, NGramGate, ShortConv, StateSpace};
use crate::programs::graph::GraphError;
use seismic::{Argument, ArgumentWord, Dim, Element};

/// The target store's recurrent bank as a graph of `N` of its components
/// reads it ([`split_bank`]): its banks, the banks a slab holds, and each
/// component's extents past its bank axis. Their elements are topology.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RecurrentBank<D, const N: usize> {
    pub banks: D,
    pub slab_banks: D,
    pub components: [Vec<D>; N],
}

impl<D: Clone, const N: usize> RecurrentBank<D, N> {
    /// The `[banks, ..]` extents of component `index` of the `N`.
    pub(crate) fn extents(&self, index: usize) -> Vec<D> {
        std::iter::once(self.banks.clone())
            .chain(self.components[index].iter().cloned())
            .collect()
    }
}

impl<D, const N: usize> crate::programs::graph::facts::Numbers<D> for RecurrentBank<D, N> {
    type Of<E> = RecurrentBank<E, N>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> RecurrentBank<E, N> {
        RecurrentBank {
            banks: f(self.banks),
            slab_banks: f(self.slab_banks),
            components: self.components.map(|component| component.into_iter().map(&mut *f).collect()),
        }
    }
}

/// The `N` recurrent components of the target store from `component_index`
/// on: their elements, and the bank they lie in ([`RecurrentBank`]).
pub(crate) fn split_bank<const N: usize>(
    state: &crate::StateResourcePlan,
    component_index: usize,
) -> Result<([Element; N], RecurrentBank<u64, N>), crate::programs::graph::GraphError> {
    let store = state.target_state();
    let banks = u64::try_from(store.bank_capacity.storage_total().map_err(|error| error.to_string())?)
        .map_err(|_| "recurrent bank count exceeds u64")?;
    let slab_banks = u64::from(store.bank_slab_banks()?);
    let components = store
        .recurrent_components
        .get(component_index..component_index + N)
        .ok_or_else(|| format!("recurrent state components {component_index}..+{N} are absent"))?;
    let elements = std::array::from_fn(|index| Element::dense(components[index].dtype));
    let extents = components
        .iter()
        .map(|component| {
            component
                .shape
                .iter()
                .map(|&extent| u64::try_from(extent).map_err(|_| "recurrent state extent exceeds u64".to_owned()))
                .collect::<Result<Vec<_>, String>>()
        })
        .collect::<Result<Vec<_>, String>>()?;
    let components = extents
        .try_into()
        .unwrap_or_else(|_| unreachable!("{N} components were taken"));
    Ok((elements, RecurrentBank { banks, slab_banks, components }))
}

/// How a sublayer's output joins the residual (`scatter`): into `streams`
/// hyper-connection streams by a mix site's join values (`[M, IN]`: a
/// low-rank site's inject values, `IN = streams`; a Sinkhorn site's post |
/// comb, `IN = streams + streams²`), or into one stream (`[M, 0]`, no
/// inject).
pub(crate) struct Join {
    /// The mix site's join values; none for one stream.
    pub values: Option<seismic::WorkflowTensor>,
    pub streams: Dim,
    /// The width `IN` of a row of the join values.
    pub width: Dim,
    /// The class dimension the joined rows follow in their graph, if any.
    pub class: Option<&'static str>,
    /// Whether `attention_output` skips `round_A` to emit an unrounded F32
    /// partial for a sharded `ExactF32` AllReduce that applies one `round_A`
    /// after summing across ranks and before adding the residual.
    pub unrounded: bool,
}

impl Join {
    /// The join of a single residual stream whose rows follow the graph's
    /// class dimension `class` (none: fixed rows).
    pub(crate) fn single(class: Option<&'static str>) -> Self {
        Self {
            values: None,
            streams: Dim::from(1),
            width: Dim::from(0),
            class,
            unrounded: false,
        }
    }

    /// The join into `geometry`'s streams by a site's join `values`, its
    /// rows following the class dimension `class`.
    pub(crate) fn streams<E: Clone>(
        geometry: &streams::StreamsGeometry<E, E>,
        values: seismic::WorkflowTensor,
        class: Option<&'static str>,
    ) -> Self {
        Self {
            values: Some(values),
            streams: Dim::from(geometry.streams),
            width: Dim::from(geometry.join_width()),
            class,
            unrounded: false,
        }
    }

    /// Emit unrounded F32 partials (skipping `round_A` in `attention_output`)
    /// so a sharded `ExactF32` AllReduce applies one `round_A` after summing.
    pub(crate) fn unrounded(mut self) -> Self {
        self.unrounded = true;
        self
    }

    /// The `unrounded` scalar argument for `attention_output`.
    pub(crate) fn unrounded_arg(&self) -> Argument<i32> {
        i32::from(self.unrounded).into()
    }

    /// The inject port an output entry over `rows` rows binds: the mix
    /// site's values, or for one stream an empty `[rows, 0]` constant of
    /// the class's rows, made only by an entry that binds it.
    pub(crate) fn inject<G: crate::programs::graph::draft::GraphDraft>(
        &self,
        graph: &mut G,
        rows: impl Into<Dim>,
        constants: &mut Vec<crate::programs::native_constants::GraphConstant>,
    ) -> Result<seismic::WorkflowTensor, crate::programs::graph::GraphError> {
        match &self.values {
            Some(values) => Ok(values.clone()),
            None => {
                crate::programs::native_constants::GraphConstant::absent_rows(
                    graph,
                    &rows.into(),
                    self.class,
                    constants,
                )
            }
        }
    }

    /// The output entries' join dimensions `SN` and `IN`.
    pub(crate) fn dimensions(&self) -> [(&'static str, Dim); 2] {
        [("SN", self.streams.clone()), ("IN", self.width.clone())]
    }
}

/// A sublayer's input as its consumer entry reads it: `rows` formed per
/// `form` (`form_input`), the residual under the sublayer's input norm or a
/// mix site's partials.
#[derive(Clone, Copy)]
pub(crate) struct SublayerInput<'t> {
    pub rows: &'t seismic::WorkflowTensor,
    pub form: InputForm,
}

impl<'t> SublayerInput<'t> {
    /// The single residual stream `rows` under the sublayer's input norm.
    pub(crate) fn single(rows: &'t seismic::WorkflowTensor) -> Self {
        Self {
            rows,
            form: InputForm::SINGLE,
        }
    }
}

/// The static `LB` extent word for a gated expansion's `limit`: 0 for no
/// limit, the F32 bit pattern for a hard clamp (`GluLimit::Clamp`), or the
/// packed `(gate_cap_bf16 << 16) | up_cap_bf16` word for SITU softcapping
/// (`GluLimit::Softcap`).
pub(crate) fn glu_limit_word(limit: Option<GluLimit>) -> u64 {
    match limit {
        None => 0,
        Some(GluLimit::Clamp(cap)) => u64::from((f64::from(cap) as f32).to_bits()),
        Some(GluLimit::Softcap { gate_cap, up_cap }) => magnitude_kernels::situ_limit_word(
            f64::from(gate_cap) as f32,
            f64::from(up_cap) as f32,
        ),
    }
}

/// The `limit: f32` scalar passed to `glu_rows`: `+inf` when unclamped, the
/// clamp cap for `GluLimit::Clamp`, or the packed BF16 cap bits for `Softcap`.
pub(crate) fn glu_limit_f32(limit: Option<GluLimit>) -> f32 {
    match limit {
        None => f32::INFINITY,
        Some(GluLimit::Clamp(cap)) => f64::from(cap) as f32,
        Some(GluLimit::Softcap { gate_cap, up_cap }) => {
            f32::from_bits(magnitude_kernels::situ_limit_word(
                f64::from(gate_cap) as f32,
                f64::from(up_cap) as f32,
            ) as u32)
        }
    }
}

/// A gated expansion's `LB` static dimension and bound `glu_limit` host port,
/// derived from one single [`glu_limit_word`] so specialization and the bound
/// argument extent cannot diverge.
pub(crate) struct GluLimitBinding {
    word: u64,
    port: seismic::WorkflowTensorView,
}

impl GluLimitBinding {
    /// Derives both `LB` and the `[0, LB]` `glu_limit` view from `limit`,
    /// backed by `table` (any i32 tensor of the call).
    pub(crate) fn new(table: &seismic::WorkflowTensor, limit: Option<GluLimit>) -> Self {
        let word = glu_limit_word(limit);
        let port = table.slice_leading(0, 0).reshape(&[0, word]);
        Self { word, port }
    }

    /// The `LB` dimension entry for the call's specialization/enqueue dimensions.
    pub(crate) fn dim(&self) -> (&'static str, Dim) {
        ("LB", Dim::from(self.word))
    }

    /// The bound `glu_limit` host port at extents `[0, LB]`.
    pub(crate) fn port(&self) -> &seismic::WorkflowTensorView {
        &self.port
    }
}

/// A gated expansion's host port `glu_limit` for `limit`: no values, at
/// extents `[0, LB]` (`glu_limit_word`, the static its kernels compile the
/// clamp or softcap from), viewed from `table`, any i32 tensor of the call.
pub(crate) fn glu_limit(
    table: &seismic::WorkflowTensor,
    limit: Option<GluLimit>,
) -> seismic::WorkflowTensorView {
    GluLimitBinding::new(table, limit).port
}

/// A grouped expert pass's host port `chunk_div` for `div`: no values, at
/// extents `[0, CD]` (`div.max(1)`), viewed from `table`, any i32 tensor of
/// the call.
pub(crate) fn chunk_div(
    table: &seismic::WorkflowTensor,
    div: u64,
) -> seismic::WorkflowTensorView {
    table.slice_leading(0, 0).reshape(&[0, div.max(1)])
}

/// A zero-row host marker carrying `RHT` (`0` or `1`) as its trailing static
/// dimension for `routed_experts_up`.
pub(crate) fn rht_flag(
    table: &seismic::WorkflowTensor,
    enabled: bool,
) -> seismic::WorkflowTensorView {
    table.slice_leading(0, 0).reshape(&[0, u64::from(enabled)])
}

/// A zero-row host marker carrying static basis mode (`0`: identity,
/// `1`: fixed `RHT256_NEG_MASK`, `2`: pure `WHT256`) as its trailing static
/// dimension.
pub(crate) fn rht_mode(
    table: &seismic::WorkflowTensor,
    mode: u64,
) -> seismic::WorkflowTensorView {
    table.slice_leading(0, 0).reshape(&[0, mode])
}

/// How a sublayer's consumer entry forms its input row (`form_input`):
/// the sum of `parts` partial rows, normalized by the sublayer's input norm
/// when `normalized`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct InputForm {
    pub parts: u64,
    pub normalized: bool,
}

impl InputForm {
    /// One residual row under the sublayer's input norm.
    pub(crate) const SINGLE: Self = Self {
        parts: 1,
        normalized: true,
    };

    /// One row read as it is, under no norm.
    pub(crate) const PLAIN: Self = Self {
        parts: 1,
        normalized: false,
    };

    /// How a sublayer's consumer entry forms its input: a low-rank mix site's
    /// collapsed plain row (`low_rank`), or one normalized row (the residual's,
    /// or a Sinkhorn site's input).
    pub(crate) fn read(low_rank: bool) -> Self {
        if low_rank { Self::PLAIN } else { Self::SINGLE }
    }

    /// The decoder readout's input form: a low-rank exit site's collapsed
    /// unnormalized row, or the final row under the exit norm (a Sinkhorn
    /// exit's collapse of the streams among them).
    pub(crate) fn exit(decoder: &Decoder) -> Self {
        match (&decoder.exit.norm, &decoder.residual) {
            (
                ExitNorm::HyperConnectionHead(HyperConnectionExit {
                    site: ExitSite::Own(_),
                    ..
                }),
                ResidualForm::HyperConnections(_),
            ) => Self::PLAIN,
            _ => Self::SINGLE,
        }
    }

    /// The consumer entries' input dimensions `PT` and `NM` over rows of
    /// `width`.
    pub(crate) fn dimensions<D: From<u64>>(&self, width: D) -> [(&'static str, D); 2] {
        [("PT", D::from(self.parts)), ("NM", self.norm_extent(width))]
    }

    /// The extent of the input norm over rows of `width`: 0 when the form
    /// normalizes nothing.
    pub(crate) fn norm_extent<D: From<u64>>(&self, width: D) -> D {
        if self.normalized { width } else { D::from(0) }
    }
}

/// An operator module's sink for the weights it binds, by semantic kind.
pub(super) type WeightPush<'p, 'a> = dyn FnMut(WeightKind, &'a WeightDescriptor) + 'p;

/// The tail of a sublayer with `output`; `lookup` resolves the planned
/// element of a role in the sublayer's scope.
pub(crate) fn tail(
    output: &OutputForm,
    lookup: &impl Fn(WeightKind) -> Result<Element, PlanError>,
) -> Result<SublayerTail, PlanError> {
    match output {
        // A scatter is the residual output joining the streams (`Join`);
        // a block commit starts a new block-attention partial.
        OutputForm::Residual | OutputForm::BlockCommit | OutputForm::Scatter => {
            Ok(SublayerTail::Residual)
        }
        OutputForm::PostNorm(_) => Ok(SublayerTail::PostNorm {
            norm: lookup(WeightKind::PostNorm)?,
            scaled: false,
        }),
        OutputForm::ScaledPostNorm { .. } => Ok(SublayerTail::PostNorm {
            norm: lookup(WeightKind::PostNorm)?,
            scaled: true,
        }),
        OutputForm::GatedPostNorm { .. } => Ok(SublayerTail::GatedPostNorm {
            norm: lookup(WeightKind::PostNorm)?,
            gate: lookup(WeightKind::ResidualScale)?,
        }),
    }
}

/// The logical descriptor for `decoder.exit.output`: sliced to
/// `unpadded_vocabulary` rows when padded, otherwise the stored descriptor.
pub(crate) fn exit_output_descriptor(
    decoder: &Decoder,
) -> Result<std::borrow::Cow<'_, WeightDescriptor>, PlanError> {
    match decoder.exit.unpadded_vocabulary {
        Some(active) if active < decoder.vocabulary => decoder
            .exit
            .output
            .slice_rows(0, active)
            .map(std::borrow::Cow::Owned)
            .map_err(|_| PlanError::Topology("exit output cannot be sliced to unpadded vocabulary")),
        _ => Ok(std::borrow::Cow::Borrowed(&decoder.exit.output)),
    }
}

/// The weights of the decoder's exit norm (`WeightScope::Target`): its norm
/// weight, or a hyper-connection exit site's weights in the order its mix
/// consumes them, or a block-attention exit's query and norm.
pub(crate) fn exit_weights(decoder: &Decoder) -> Vec<(WeightRole, &WeightDescriptor)> {
    match &decoder.exit.norm {
        ExitNorm::HyperConnectionHead(exit) => {
            let mut weights = Vec::new();
            exit_site_weights(exit, WeightScope::Target, &mut weights);
            weights
        }
        ExitNorm::BlockAttention { query, norm } => vec![
            (
                role(
                    WeightScope::Target,
                    WeightKind::BlockAttentionQuery(BlockAttentionStream::Shared),
                ),
                query,
            ),
            (role(WeightScope::Target, WeightKind::OutputNorm), &norm.weight),
        ],
        ExitNorm::Rms(RmsNorm { weight, .. }) | ExitNorm::Layer(LayerNorm { weight, .. }) => {
            vec![(role(WeightScope::Target, WeightKind::OutputNorm), weight)]
        }
    }
}

/// A hyper-connection exit's weights in the order its mix consumes them:
/// its own site's, then its norm's.
fn exit_site_weights<'a>(
    exit: &'a HyperConnectionExit,
    scope: WeightScope,
    weights: &mut Vec<(WeightRole, &'a WeightDescriptor)>,
) {
    match &exit.site {
        ExitSite::Own(site) => low_rank_weights(site, scope, weights),
        ExitSite::Static { read } => {
            weights.push((role(scope, WeightKind::HyperConnectionRead), read));
        }
        ExitSite::PreviousSite | ExitSite::Mean => {}
    }
    if let Some(norm) = &exit.norm {
        weights.push((role(scope, WeightKind::OutputNorm), &norm.weight));
    }
}

/// What a sublayer reads through its hyper-connection input, in the forms
/// the block graphs run: a low-rank site, unnormalized after its mix; a
/// Sinkhorn site or a static wide-residual site, whose input row the
/// sublayer's norm normalizes.
fn mix_source(input: &HyperConnectionInput) -> Result<SublayerSource<'_>, PlanError> {
    match input {
        HyperConnectionInput {
            site: HyperConnectionWeights::LowRankGated(site),
            norm: None,
        } => Ok(SublayerSource::Mix(site)),
        HyperConnectionInput {
            site: HyperConnectionWeights::LowRankGated(_),
            norm: Some(_),
        } => Err(PlanError::Unsupported("a normalized low-rank hyper-connection input")),
        HyperConnectionInput {
            site: HyperConnectionWeights::Sinkhorn(_),
            norm: Some(norm),
        } => Ok(SublayerSource::Sinkhorn(norm)),
        HyperConnectionInput {
            site: HyperConnectionWeights::Sinkhorn(_),
            norm: None,
        } => Err(PlanError::Unsupported("an unnormalized Sinkhorn hyper-connection input")),
        HyperConnectionInput {
            site: HyperConnectionWeights::Static(_),
            norm: Some(norm),
        } => Ok(SublayerSource::Static(norm)),
        HyperConnectionInput {
            site: HyperConnectionWeights::Static(_),
            norm: None,
        } => Err(PlanError::Unsupported("an unnormalized static hyper-connection input")),
    }
}

/// What a mixer or feed-forward sublayer reads through its `input`.
pub(crate) fn sublayer_source(input: &InputNorm) -> Result<SublayerSource<'_>, PlanError> {
    match input {
        InputNorm::Rms(norm) => Ok(SublayerSource::Norm(norm)),
        InputNorm::HyperConnectionMix(input) => mix_source(input),
        InputNorm::BlockAttention(input) => Ok(SublayerSource::BlockAttention(input)),
        _ => Err(PlanError::Unsupported("sublayer input normalization")),
    }
}

/// A head reading Sinkhorn streams: its graphs carry no `pre` through its
/// passes.
pub(crate) const SINKHORN_HEAD: &str = "a draft head over Sinkhorn hyper-connection streams";

/// How the readout reads hyper-connection streams, in the forms it runs.
#[derive(Clone, Copy, Debug)]
pub(crate) enum ExitMix<'a> {
    /// A low-rank site of its own, unnormalized after its mix, whose
    /// partials the readout sums.
    Own(&'a LowRankGatedSite),
    /// The streams collapsed by the last site's pre, which the readout
    /// normalizes by `norm`.
    Previous(&'a RmsNorm),
    /// The streams' mean, which the readout normalizes by `norm`.
    Mean(&'a RmsNorm),
    /// A static wide-residual read vector (`stream_read_static` with `W = 0`),
    /// which the readout normalizes by `norm`.
    Static(&'a RmsNorm),
}

impl ExitMix<'_> {
    pub(crate) fn of(exit: &HyperConnectionExit) -> Result<ExitMix<'_>, PlanError> {
        match exit {
            HyperConnectionExit {
                site: ExitSite::Own(site),
                norm: None,
            } => Ok(ExitMix::Own(site)),
            HyperConnectionExit {
                site: ExitSite::Own(_),
                norm: Some(_),
            } => Err(PlanError::Unsupported("a normalized low-rank hyper-connection exit")),
            HyperConnectionExit {
                site: ExitSite::PreviousSite,
                norm: Some(norm),
            } => Ok(ExitMix::Previous(norm)),
            HyperConnectionExit {
                site: ExitSite::PreviousSite,
                norm: None,
            } => Err(PlanError::Unsupported("an unnormalized previous-site hyper-connection exit")),
            HyperConnectionExit {
                site: ExitSite::Mean,
                norm: Some(norm),
            } => Ok(ExitMix::Mean(norm)),
            HyperConnectionExit {
                site: ExitSite::Mean,
                norm: None,
            } => Err(PlanError::Unsupported("an unnormalized mean hyper-connection exit")),
            HyperConnectionExit {
                site: ExitSite::Static { .. },
                norm: Some(norm),
            } => Ok(ExitMix::Static(norm)),
            HyperConnectionExit {
                site: ExitSite::Static { .. },
                norm: None,
            } => Err(PlanError::Unsupported("an unnormalized static hyper-connection exit")),
        }
    }

    /// The epsilon of the exit's norm: its site's, or the readout's.
    pub(crate) fn epsilon(&self) -> f64 {
        match self {
            Self::Own(site) => site.norm.epsilon,
            Self::Previous(norm) | Self::Mean(norm) | Self::Static(norm) => norm.epsilon,
        }
    }
}

/// Every weight of the decoder's sublayers with its semantic role, in model
/// order. Entry and exit weights are the caller's (`WeightScope::Target`).
pub(crate) fn decoder_weights(decoder: &Decoder) -> Vec<(WeightRole, &WeightDescriptor)> {
    let mut weights = Vec::new();
    for (index, sublayer) in decoder.sublayers() {
        sublayer_weights(
            sublayer,
            WeightScope::TargetSublayer(index),
            &mut weights,
            |branch| WeightScope::TargetBranch {
                sublayer: index,
                branch,
            },
        );
    }
    weights
}

/// The row rules of the decoder's n-gram inputs, by their blocks.
pub(crate) fn row_rules(decoder: &Decoder) -> Vec<(usize, &magnitude_family_contracts::NGramHash)> {
    decoder
        .sublayers()
        .filter_map(|(index, sublayer)| match &sublayer.op {
            Operator::NGramInput(input) => Some((index.block as usize, &input.hash)),
            _ => None,
        })
        .collect()
}

/// The preceding tokens the decoder's row rules read: 0 without one.
pub(crate) fn row_rule_context(decoder: &Decoder) -> usize {
    row_rules(decoder)
        .into_iter()
        .map(|(_, hash)| hash.context as usize)
        .max()
        .unwrap_or(0)
}

/// Every weight of a draft head, in model order.
pub(crate) fn head_weights(head: &Head) -> Result<Vec<(WeightRole, &WeightDescriptor)>, PlanError> {
    let mut weights = Vec::new();
    // `WeightScope::HeadSublayer` counts the decoder blocks of every head
    // block in order.
    let mut decoder_block = 0u32;
    for (block, head_block) in head.blocks.iter().enumerate() {
        let block = u32::try_from(block).map_err(|_| PlanError::Arithmetic("head block index"))?;
        let scope = WeightScope::HeadBlock(block);
        let role = |kind| WeightRole { scope, kind };
        match &head_block.input {
            HeadInput::Combine {
                embedding_norm,
                hidden_norm,
                combine,
            } => {
                weights.push((role(WeightKind::HeadEmbeddingNorm), &embedding_norm.weight));
                weights.push((role(WeightKind::HeadHiddenNorm), &hidden_norm.weight));
                weights.push((role(WeightKind::HeadCombine), combine));
            }
            HeadInput::Projected { pre, .. } => {
                weights.push((role(WeightKind::HeadInputProjection), pre));
            }
        }
        for value in &head_block.blocks {
            for (sublayer, value) in value.sublayers.iter().enumerate() {
                let index = SublayerIndex {
                    block: decoder_block,
                    sublayer: u32::try_from(sublayer)
                        .map_err(|_| PlanError::Arithmetic("head sublayer index"))?,
                };
                sublayer_weights(
                    value,
                    WeightScope::HeadSublayer(index),
                    &mut weights,
                    |branch| WeightScope::HeadBranch {
                        sublayer: index,
                        branch,
                    },
                );
            }
            decoder_block = decoder_block
                .checked_add(1)
                .ok_or(PlanError::Arithmetic("head block index"))?;
        }
        match &head_block.output_norm {
            ExitNorm::HyperConnectionHead(exit) => exit_site_weights(exit, scope, &mut weights),
            ExitNorm::BlockAttention { query, norm } => {
                weights.push((
                    role(WeightKind::BlockAttentionQuery(BlockAttentionStream::Shared)),
                    query,
                ));
                weights.push((role(WeightKind::OutputNorm), &norm.weight));
            }
            ExitNorm::Rms(RmsNorm { weight, .. }) | ExitNorm::Layer(LayerNorm { weight, .. }) => {
                weights.push((role(WeightKind::OutputNorm), weight))
            }
        }
        if let Some(table) = head_block.readout.own_table() {
            weights.push((role(WeightKind::Output), table));
        }
        if let ProposalReadoutPolicy::Clustered { centroids, .. } = &head_block.readout.policy {
            weights.push((role(WeightKind::OutputCentroids), centroids));
        }
        if let HeadChain::Projected { post } = &head_block.chain {
            weights.push((role(WeightKind::HeadChainProjection), post));
        }
    }
    Ok(weights)
}

/// A head block over its own causal history: combine the successor embedding
/// with conditioning, execute one decoder block, and share the target readout.
/// Conditioning is the normalized output or the raw residual streams.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CausalHeadBlock<'a> {
    pub embedding_norm: &'a RmsNorm,
    pub hidden_norm: &'a RmsNorm,
    pub block: &'a Block,
    pub residual: &'a ResidualForm,
    pub chain: &'a HeadChain,
}

impl<'a> CausalHeadBlock<'a> {
    pub fn of(head: &Head, block: &'a HeadBlock) -> Result<Self, PlanError> {
        match (
            head.history,
            &block.input,
            block.blocks.as_slice(),
            &block.readout,
            &block.chain,
        ) {
            (
                HeadHistory::Own,
                HeadInput::Combine {
                    embedding_norm,
                    hidden_norm,
                    ..
                },
                [decoder_block],
                HeadReadout {
                    projection: VocabularyProjection::Target,
                    policy: ProposalReadoutPolicy::Full,
                },
                HeadChain::Output | HeadChain::Residual,
            ) => Ok(Self {
                embedding_norm,
                hidden_norm,
                block: decoder_block,
                residual: &block.residual,
                chain: &block.chain,
            }),
            _ => Err(PlanError::Unsupported("draft head form")),
        }
    }
}

/// The draft head forms this executor runs.
#[derive(Clone, Copy, Debug)]
pub(crate) enum HeadForm<'a> {
    /// A head over its own history: every head block
    /// is an [`CausalHeadBlock`].
    Causal,
    /// A head of its own width reading the target's history.
    Shared(SharedHead<'a>),
}

/// A draft head that reads target history (`HeadHistory::Target`, stored in
/// the draft component): one head block whose input is the target's scaled
/// embedding beside a hidden row projected into the head's width, whose
/// decoder blocks attend only the target's accepted history, which reads out
/// through its own full-vocabulary table without a soft cap and chains
/// through a projection back to the target's width.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SharedHead<'a> {
    pub width: u64,
    pub blocks: &'a [Block],
    pub output_norm: &'a RmsNorm,
    pub readout: &'a HeadReadout,
}

impl SharedHead<'_> {
    /// The target sublayer whose history the head block `index` reads.
    pub fn source(&self, index: usize) -> Result<SublayerIndex, PlanError> {
        let block = self
            .blocks
            .get(index)
            .ok_or(PlanError::Topology("draft head block index"))?;
        match &paired_block(block)?.mixer {
            Mixer::Attention(attention) => match self::attention::fresh_rows(attention) {
                self::attention::FreshRows::Shared(source) => Ok(source),
                self::attention::FreshRows::Own(_) => Err(PlanError::Topology(
                    "a head reading target history owns none",
                )),
            },
            _ => Err(PlanError::Unsupported("draft head mixer")),
        }
    }
}

/// The form of `head` among those this executor runs.
pub(crate) fn head_form<'a>(head: &'a Head, decoder: &Decoder) -> Result<HeadForm<'a>, PlanError> {
    match head.history {
        HeadHistory::Own => {
            let blocks = head
                .blocks
                .iter()
                .map(|block| CausalHeadBlock::of(head, block))
                .collect::<Result<Vec<_>, _>>()?;
            // A selecting head's store holds its block's indexer state, and
            // its graphs address that one block's.
            let selects = |block: &CausalHeadBlock| {
                block.block.sublayers.iter().any(|sublayer| {
                    matches!(&sublayer.op, Operator::Attention(attention)
                        if !matches!(attention.fresh().reads, HistoryReads::Visible))
                })
            };
            if blocks.len() > 1 && blocks.iter().any(selects) {
                return Err(PlanError::Unsupported(
                    "a selecting causal draft head of more than one block",
                ));
            }
            Ok(HeadForm::Causal)
        }
        HeadHistory::Target => {
            let [block] = head.blocks.as_slice() else {
                return Err(PlanError::Unsupported(
                    "chained draft heads reading target history",
                ));
            };
            match (
                head.component,
                &block.input,
                &block.readout,
                &block.chain,
                &block.output_norm,
            ) {
                (
                    HeadComponent::Draft,
                    HeadInput::Projected {
                        embedding_scale, ..
                    },
                    HeadReadout {
                        projection: VocabularyProjection::Own { .. },
                        policy: _,
                    },
                    HeadChain::Projected { .. },
                    ExitNorm::Rms(output_norm),
                ) => {
                    // `embedding_rows` applies the target's entry transform.
                    if *embedding_scale != decoder.entry.scale {
                        return Err(PlanError::Unsupported(
                            "a draft head scaling the target's embedding differently",
                        ));
                    }
                    Ok(HeadForm::Shared(SharedHead {
                        width: block.width(decoder),
                        blocks: &block.blocks,
                        output_norm,
                        readout: &block.readout,
                    }))
                }
                _ => Err(PlanError::Unsupported("draft head form")),
            }
        }
    }
}

fn sublayer_weights<'a>(
    sublayer: &'a Sublayer,
    scope: WeightScope,
    weights: &mut Vec<(WeightRole, &'a WeightDescriptor)>,
    branch_scope: impl Fn(u32) -> WeightScope,
) {
    input_weights(&sublayer.input, scope, weights);
    if let Operator::Parallel(branches) = &sublayer.op {
        for (branch, value) in branches.iter().enumerate() {
            let scope = branch_scope(branch as u32);
            input_weights(&value.input, scope, weights);
            operator_weights(&value.op, scope, weights);
            if let BranchOutput::Norm(norm) = &value.output {
                weights.push((role(scope, WeightKind::PostNorm), &norm.weight));
            }
        }
    } else {
        operator_weights(&sublayer.op, scope, weights);
    }
    if let Some(conv) = &sublayer.post_conv {
        weights.push((role(scope, WeightKind::PostShortConv), &conv.weight));
        if let Some(dynamic) = &conv.dynamic {
            weights.push((role(scope, WeightKind::PostShortConvDynamic), &dynamic.proj));
        }
    }
    match &sublayer.output {
        OutputForm::Residual | OutputForm::BlockCommit | OutputForm::Scatter => {}
        OutputForm::PostNorm(norm) => {
            weights.push((role(scope, WeightKind::PostNorm), &norm.weight))
        }
        OutputForm::ScaledPostNorm { norm, layer_scale } => {
            weights.push((role(scope, WeightKind::PostNorm), &norm.weight));
            weights.push((role(scope, WeightKind::LayerScale), layer_scale));
        }
        OutputForm::GatedPostNorm {
            norm,
            residual_scale,
        } => {
            weights.push((role(scope, WeightKind::PostNorm), &norm.weight));
            weights.push((role(scope, WeightKind::ResidualScale), residual_scale));
        }
    }
}

fn role(scope: WeightScope, kind: WeightKind) -> WeightRole {
    WeightRole { scope, kind }
}

fn push_cross_pass_weights<'a>(
    message: &'a CrossPassMessage,
    stream: BlockAttentionStream,
    scope: WeightScope,
    weights: &mut Vec<(WeightRole, &'a WeightDescriptor)>,
) {
    weights.push((role(scope, WeightKind::CrossPassQuery(stream)), &message.query));
    let MessageController {
        down, gain, forget, ..
    } = &message.controller;
    weights.push((
        role(
            scope,
            WeightKind::MessageController {
                stream,
                part: MessageControllerPart::Down,
            },
        ),
        down,
    ));
    weights.push((
        role(
            scope,
            WeightKind::MessageController {
                stream,
                part: MessageControllerPart::Gain,
            },
        ),
        gain,
    ));
    weights.push((
        role(
            scope,
            WeightKind::MessageController {
                stream,
                part: MessageControllerPart::Forget,
            },
        ),
        forget,
    ));
}

fn input_weights<'a>(
    input: &'a InputNorm,
    scope: WeightScope,
    weights: &mut Vec<(WeightRole, &'a WeightDescriptor)>,
) {
    match input {
        InputNorm::Rms(norm) => weights.push((role(scope, WeightKind::InputNorm), &norm.weight)),
        InputNorm::HyperConnectionMix(input) => {
            hyper_connection_weights(&input.site, scope, weights);
            if let Some(norm) = &input.norm {
                weights.push((role(scope, WeightKind::InputNorm), &norm.weight));
            }
        }
        InputNorm::BlockAttention(input) => {
            match &input.queries {
                BlockAttentionQueries::Partial => {}
                BlockAttentionQueries::Single(query) => weights.push((
                    role(scope, WeightKind::BlockAttentionQuery(BlockAttentionStream::Shared)),
                    query,
                )),
                BlockAttentionQueries::SplitQkv { query, key, value } => {
                    weights.push((
                        role(scope, WeightKind::BlockAttentionQuery(BlockAttentionStream::Query)),
                        query,
                    ));
                    weights.push((
                        role(scope, WeightKind::BlockAttentionQuery(BlockAttentionStream::Key)),
                        key,
                    ));
                    weights.push((
                        role(scope, WeightKind::BlockAttentionQuery(BlockAttentionStream::Value)),
                        value,
                    ));
                }
            }
            match &input.cross_pass {
                CrossPassInput::None => {}
                CrossPassInput::Single(message) => {
                    push_cross_pass_weights(message, BlockAttentionStream::Shared, scope, weights);
                }
                CrossPassInput::SplitQkv { query, key, value } => {
                    push_cross_pass_weights(query, BlockAttentionStream::Query, scope, weights);
                    push_cross_pass_weights(key, BlockAttentionStream::Key, scope, weights);
                    push_cross_pass_weights(value, BlockAttentionStream::Value, scope, weights);
                }
            }
            match &input.norm {
                BlockAttentionNorm::Shared(norm) => {
                    weights.push((role(scope, WeightKind::InputNorm), &norm.weight));
                }
                BlockAttentionNorm::SplitQkv { query, key, value } => {
                    weights.push((
                        role(scope, WeightKind::BlockAttentionInputNorm(BlockAttentionStream::Query)),
                        &query.weight,
                    ));
                    weights.push((
                        role(scope, WeightKind::BlockAttentionInputNorm(BlockAttentionStream::Key)),
                        &key.weight,
                    ));
                    weights.push((
                        role(scope, WeightKind::BlockAttentionInputNorm(BlockAttentionStream::Value)),
                        &value.weight,
                    ));
                }
            }
        }
        InputNorm::RmsUnweighted(_) | InputNorm::None => {}
    }
}

/// A hyper-connection site's weights in the order its mix consumes them.
pub(crate) fn hyper_connection_weights<'a>(
    site: &'a HyperConnectionWeights,
    scope: WeightScope,
    weights: &mut Vec<(WeightRole, &'a WeightDescriptor)>,
) {
    match site {
        HyperConnectionWeights::LowRankGated(site) => low_rank_weights(site, scope, weights),
        HyperConnectionWeights::Sinkhorn(site) => weights.extend([
            (role(scope, WeightKind::HyperConnectionFunction), &site.function),
            (role(scope, WeightKind::HyperConnectionBase), &site.base),
            (role(scope, WeightKind::HyperConnectionScale), &site.scale),
        ]),
        HyperConnectionWeights::Static(site) => weights.extend([
            (role(scope, WeightKind::HyperConnectionRead), &site.read),
            (role(scope, WeightKind::HyperConnectionWrite), &site.write),
            (role(scope, WeightKind::HyperConnectionMix), &site.mix),
        ]),
    }
}

/// A low-rank site's weights in the order its mix consumes them.
fn low_rank_weights<'a>(
    site: &'a LowRankGatedSite,
    scope: WeightScope,
    weights: &mut Vec<(WeightRole, &'a WeightDescriptor)>,
) {
    weights.push((
        role(scope, WeightKind::HyperConnectionNorm),
        &site.norm.weight,
    ));
    weights.push((role(scope, WeightKind::HyperConnectionDown), &site.down));
    weights.push((role(scope, WeightKind::HyperConnectionUp), &site.up));
    if let Some(inject) = &site.inject {
        weights.push((role(scope, WeightKind::HyperConnectionInject), inject));
    }
}

/// The weights an operator binds, by semantic kind. The order is the order
/// the operator's kernels consume them.
fn operator_weights<'a>(
    op: &'a Operator,
    scope: WeightScope,
    weights: &mut Vec<(WeightRole, &'a WeightDescriptor)>,
) {
    let mut push = |kind, weight| weights.push((role(scope, kind), weight));
    match op {
        Operator::Attention(operator) => attention::weights(operator, &mut push),
        Operator::GatedDelta(operator) => gated_delta::weights(operator, &mut push),
        Operator::ShortConv(operator) => short_conv::weights(operator, &mut push),
        Operator::StateSpace(operator) => state_space::weights(operator, &mut push),
        Operator::DenseFfn(operator) => dense_ffn::weights(operator, &mut push),
        Operator::RoutedFfn(operator) => routed::weights(operator, &mut push),
        Operator::PerLayerInput(operator) => per_layer::weights(operator, &mut push),
        // The table is a gathered table (`gathered_table`).
        Operator::NGramInput(operator) => {
            push(WeightKind::NGramTable, &operator.table);
            push(WeightKind::NGramKey, &operator.key);
            push(WeightKind::NGramValue, &operator.value);
            match &operator.gate {
                NGramGate::Norms { key, query } => {
                    push(WeightKind::NGramKeyNorm, key);
                    push(WeightKind::NGramQueryNorm, query);
                }
                NGramGate::Product(weight) => push(WeightKind::NGramGate, weight),
            }
            if let Some(mixing) = &operator.mixing {
                push(WeightKind::NGramConvolutionNorm, &mixing.norm);
                push(WeightKind::NGramConvolution, &mixing.taps);
            }
        }
        Operator::Parallel(_) => {}
    }
}

/// Roles consumed by fixed-f32 kernel arguments. The resident representation
/// is part of the semantic kernel ABI, not a blanket model-wide preference:
/// every other weight follows the component activation dtype (or its
/// admitted packed format).
pub(crate) fn is_fixed_dense_role(kind: WeightKind) -> bool {
    matches!(
        kind,
        WeightKind::QueryNorm
            | WeightKind::KeyNorm
            | WeightKind::IndexerQueryNorm
            | WeightKind::IndexerKeyNorm
            // `pool_rows` normalizes the pooled rows in F32 (at rate 1,
            // `attention_append_dense` and the index keys' projection), and
            // reads a token norm's bias and the gate's place term in F32.
            | WeightKind::PooledNorm
            | WeightKind::IndexerKeyNormBias
            | WeightKind::IndexerKeyGatePosition
            | WeightKind::RecurrentConvolution
            | WeightKind::RecurrentConvolutionBias
            | WeightKind::NGramConvolution
            | WeightKind::RecurrentDecay
            | WeightKind::RecurrentTimeBias
            | WeightKind::StateSpaceSkip
            | WeightKind::StateSpaceNorm
            | WeightKind::RouterSelectionBias
            | WeightKind::RouterMediaSelectionBias
            | WeightKind::ExpertScale
            | WeightKind::SharedRouter
            | WeightKind::ConvolutionBase
            | WeightKind::AttentionSinks
            | WeightKind::BlockAttentionQuery(_)
            | WeightKind::CrossPassQuery(_)
            | WeightKind::RelativeQueryNorm
            | WeightKind::KeyShortConv
            | WeightKind::ValueShortConv
            | WeightKind::PostShortConv
            | WeightKind::DraftContextKeyNorm
            | WeightKind::MarkovRnnBias
            | WeightKind::MarkovHiddenOutBias
            // `stream_mix_sinkhorn` and `stream_read_static` read/mix in F32.
            | WeightKind::HyperConnectionFunction
            | WeightKind::HyperConnectionBase
            | WeightKind::HyperConnectionScale
            | WeightKind::HyperConnectionRead
            | WeightKind::HyperConnectionWrite
            | WeightKind::HyperConnectionMix
            | WeightKind::ShortcutStreamRead
            // `vision_attention` reads its head norms in F32, `vision_pool`
            // reads LayerScale gammas in F32, and `vision_clamp` and
            // `vision_linear` a clippable linear's bounds.
            | WeightKind::Vision(
                VisionWeight::QueryNorm
                    | VisionWeight::KeyNorm
                    | VisionWeight::OperatorLayerScale
                    | VisionWeight::FeedForwardLayerScale
                    | VisionWeight::FeatureStart
                    | VisionWeight::FeatureRowEnd
                    | VisionWeight::FeatureEnd
                    | VisionWeight::Linear {
                        part: magnitude_family_contracts::LinearPart::InputMinimum
                            | magnitude_family_contracts::LinearPart::InputMaximum
                            | magnitude_family_contracts::LinearPart::OutputMinimum
                            | magnitude_family_contracts::LinearPart::OutputMaximum,
                        ..
                    }
            )
    ) || matches!(kind, WeightKind::Corrector(weight) if draft::corrector_reads_f32(weight))
}

/// Whether a specific bound weight descriptor is consumed as a fixed-F32
/// tensor. Differs from [`is_fixed_dense_role`] only for polymorphic roles
/// where static vectors are F32 and 2D projection matrices follow the
/// activation/quantized representation (`AttentionSinks::Dynamic`).
pub(crate) fn is_fixed_dense_weight(kind: WeightKind, descriptor: &WeightDescriptor) -> bool {
    if kind == WeightKind::AttentionSinks {
        return descriptor.shape.len() == 1;
    }
    is_fixed_dense_role(kind) || crate::import_transforms::produces_f32(descriptor)
}

/// The dense element a role becomes resident in.
pub(crate) fn resident_dtype(kind: WeightKind, activation: seismic::DType) -> seismic::DType {
    if is_fixed_dense_role(kind) {
        seismic::DType::F32
    } else {
        activation
    }
}

/// The dense element a bound weight descriptor becomes resident in.
pub(crate) fn resident_dtype_for(
    kind: WeightKind,
    descriptor: &WeightDescriptor,
    activation: seismic::DType,
) -> seismic::DType {
    if is_fixed_dense_weight(kind, descriptor) {
        seismic::DType::F32
    } else {
        activation
    }
}

/// A mixer sublayer operator.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Mixer<'a> {
    Attention(&'a Attention),
    GatedDelta(gated_delta::AdmittedGatedDelta<'a>),
    StateSpace(&'a StateSpace),
    ShortConv(&'a ShortConv),
}

/// A feed-forward sublayer operator.
#[derive(Clone, Copy, Debug)]
pub(crate) enum FeedForward<'a> {
    Dense(&'a DenseFfn),
    /// Qwen's fused routed form (`routed::is_fused`).
    Routed(&'a RoutedFfn),
    /// Every other admitted routed form (`routed`).
    GeneralRouted(&'a RoutedFfn),
    /// A dense branch beside a general routed branch (Gemma 4 26B).
    Parallel(parallel::DenseBesideRouted<'a>),
}

/// A block of one pre-normalized mixer sublayer, followed by one
/// pre-normalized feed-forward sublayer unless the block is a lone mixer
/// (Nemotron-H), each adding its output to the residual, directly or
/// normalized first (`OutputForm::PostNorm`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct PairedBlock<'a> {
    pub transition: Option<BlockTransition>,
    pub mixer_input: SublayerSource<'a>,
    pub mixer: Mixer<'a>,
    pub mixer_post_conv: Option<&'a CausalShortConv>,
    pub mixer_output: &'a OutputForm,
    pub feed_forward: Option<FeedForwardSublayer<'a>>,
    /// The per-layer input sublayer after the feed-forward (Gemma E2B/E4B):
    /// unnormalized input, a post-norm tail.
    pub per_layer: Option<per_layer::PerLayerSublayer<'a>>,
    /// The n-gram input after the feed-forward, at the head of the next
    /// block's streams (qwen4exp).
    pub ngram: Option<ngram::NGramSublayer<'a>>,
}

/// What a sublayer reads: the residual under its RMS input norm, a low-rank
/// hyper-connection mix site's partials over the residual streams, a Sinkhorn
/// site's input row under the sublayer's norm, or a block-attention residual
/// mix (with optional cross-pass bank messages) under its RMS norm(s).
#[derive(Clone, Copy, Debug)]
pub(crate) enum SublayerSource<'a> {
    Norm(&'a RmsNorm),
    Mix(&'a LowRankGatedSite),
    Sinkhorn(&'a RmsNorm),
    Static(&'a RmsNorm),
    BlockAttention(&'a BlockAttentionInput),
}

impl SublayerSource<'_> {
    /// The epsilon of the source's norm.
    pub fn epsilon(&self) -> f64 {
        match self {
            Self::Norm(norm) | Self::Sinkhorn(norm) | Self::Static(norm) => norm.epsilon,
            Self::Mix(mix) => mix.norm.epsilon,
            Self::BlockAttention(input) => input.norm.epsilon(),
        }
    }

    /// The planned element of a role of the sublayer, from `lookup`: a mix
    /// site's sublayer has no input norm, and its consumer binds an empty
    /// F32 norm port.
    pub fn lookup(
        &self,
        kind: WeightKind,
        lookup: &impl Fn(WeightKind) -> Result<Element, PlanError>,
    ) -> Result<Element, PlanError> {
        match (self, kind) {
            (Self::Mix(_), WeightKind::InputNorm) => Ok(Element::f32()),
            (Self::BlockAttention(input), WeightKind::InputNorm) => match &input.norm {
                BlockAttentionNorm::Shared(_) => lookup(WeightKind::InputNorm),
                BlockAttentionNorm::SplitQkv { .. } => {
                    lookup(WeightKind::BlockAttentionInputNorm(BlockAttentionStream::Query))
                }
            },
            _ => lookup(kind),
        }
    }

    /// How the sublayer's consumer entry forms its input (`InputForm::read`).
    pub fn form(&self) -> InputForm {
        InputForm::read(matches!(self, Self::Mix(_)))
    }
}

/// The feed-forward sublayer of a [`PairedBlock`]. Its source is absent
/// only for parallel branches, which normalize their own inputs.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FeedForwardSublayer<'a> {
    pub input: Option<SublayerSource<'a>>,
    pub op: FeedForward<'a>,
    pub post_conv: Option<&'a CausalShortConv>,
    pub output: &'a OutputForm,
}

impl FeedForwardSublayer<'_> {
    /// The epsilons of every norm the sublayer's kernels share one epsilon
    /// with: its source's, or its branches' input and output norms.
    pub fn epsilons(&self) -> Vec<f64> {
        match self.op {
            FeedForward::Parallel(branches) => {
                branches.norms().iter().map(|norm| norm.epsilon).collect()
            }
            _ => self.input.iter().map(|input| input.epsilon()).collect(),
        }
    }
}

/// The state a block keeps, which decides the launch class axes of its
/// graphs: history segments for an attention mixer's history, request slots
/// for a recurrent bank (a recurrent mixer's windows, and an n-gram input's,
/// whose slot tables are exact per request slot). An attention block with an
/// n-gram input keeps both.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockKeeps {
    History,
    Bank,
    HistoryAndBank,
}

impl BlockKeeps {
    /// Whether the block reads a history, its graphs classed by segments.
    pub fn history(self) -> bool {
        matches!(self, Self::History | Self::HistoryAndBank)
    }

    /// Whether the block keeps a recurrent bank, its graphs classed by
    /// request slots.
    pub fn bank(self) -> bool {
        matches!(self, Self::Bank | Self::HistoryAndBank)
    }
}

impl Mixer<'_> {
    /// The components the mixer keeps in the state store's recurrent bank,
    /// consecutive in model order.
    pub fn bank_components(&self) -> usize {
        match self {
            Self::Attention(attention) => match attention::fresh_rows(attention) {
                attention::FreshRows::Own(rows) => {
                    usize::from(rows.key_conv.is_some()) + usize::from(rows.value_conv.is_some())
                }
                attention::FreshRows::Shared(_) => 0,
            },
            // Window, delta or state, tape.
            Self::GatedDelta(_) | Self::StateSpace(_) => 3,
            // The window alone: its rows are the tape.
            Self::ShortConv(_) => 1,
        }
    }
}

/// The index of block `index`'s first recurrent bank component: the
/// components of every earlier block come first.
pub(crate) fn bank_component_index(blocks: &[Block], index: usize) -> Result<usize, PlanError> {
    blocks[..index].iter().try_fold(0, |components, block| {
        Ok(components + paired_block(block)?.bank_components())
    })
}

impl PairedBlock<'_> {
    /// The state the block keeps: its mixer's history or bank, plus any
    /// causal short-convolution or n-gram bank windows.
    pub fn keeps(&self) -> BlockKeeps {
        match (&self.mixer, self.bank_components() > 0) {
            (Mixer::Attention(_), false) => BlockKeeps::History,
            (Mixer::Attention(_), true) => BlockKeeps::HistoryAndBank,
            (Mixer::GatedDelta(_) | Mixer::StateSpace(_) | Mixer::ShortConv(_), _) => {
                BlockKeeps::Bank
            }
        }
    }

    /// The components the block keeps in the state store's recurrent bank,
    /// consecutive in model order: its mixer's, its mixer post-conv's, its
    /// feed-forward post-conv's, then its n-gram input's.
    pub fn bank_components(&self) -> usize {
        self.mixer.bank_components()
            + usize::from(self.mixer_post_conv.is_some())
            + self
                .feed_forward
                .and_then(|ff| ff.post_conv)
                .map_or(0, |_| 1)
            + self.ngram.map_or(0, |ngram| ngram.bank_components())
    }

    /// The one normalization epsilon the block's kernels take.
    pub fn epsilon(&self) -> f64 {
        self.mixer_input.epsilon()
    }

    /// Every numerical parameter of the block apart from its weights, its
    /// attention's index-list source resolved at `site`. Blocks with equal
    /// keys and equal resident weight shapes seal equal graphs.
    pub fn shape_key(&self, site: Option<attention::DecoderSite<'_>>) -> Result<String, PlanError> {
        let mixer = match self.mixer {
            Mixer::Attention(operator) => attention::shape_key(operator, self.epsilon(), site)?,
            Mixer::GatedDelta(operator) => gated_delta::shape_key(operator),
            Mixer::StateSpace(operator) => state_space::shape_key(operator),
            Mixer::ShortConv(operator) => short_conv::shape_key(operator),
        };
        let feed_forward = self.feed_forward.map(|feed_forward| {
            let op = match feed_forward.op {
                FeedForward::Dense(operator) => dense_ffn::shape_key(operator),
                FeedForward::Routed(operator) => routed::fused_shape_key(operator),
                FeedForward::GeneralRouted(routed) => format!(
                    "general routed {:?}",
                    routed::GeneralRoutedShape::of(0, routed)
                ),
                FeedForward::Parallel(branches) => parallel::shape_key(branches),
            };
            format!("{op} {:?}", post_norm_epsilon(feed_forward.output))
        });
        let per_layer = self.per_layer.map(per_layer::shape_key);
        let ngram = self.ngram.map(ngram::shape_key);
        Ok(format!(
            "{mixer} {:?}; {feed_forward:?}; {per_layer:?}; {ngram:?}; {}",
            post_norm_epsilon(self.mixer_output),
            self.epsilon()
        ))
    }
}

/// The epsilon of a sublayer's post-norm, when its output is normalized
/// before it joins the residual.
pub(crate) fn post_norm_epsilon(output: &OutputForm) -> Option<f64> {
    match output {
        OutputForm::PostNorm(norm)
        | OutputForm::ScaledPostNorm { norm, .. }
        | OutputForm::GatedPostNorm { norm, .. } => Some(norm.epsilon),
        OutputForm::Residual | OutputForm::BlockCommit | OutputForm::Scatter => None,
    }
}

/// Admit a definition: every form it uses must be one this executor runs.
/// Its draft head counts only when `head` selects it: an unselected head's
/// form does not bear on the model.
pub(crate) fn admit(definition: &ModelDefinition, head: bool) -> Result<(), PlanError> {
    if let Some(form) = definition.deferred_forms().first() {
        return Err(PlanError::Deferred(*form));
    }
    let decoder = &definition.decoder;
    let streams = streams::StreamsGeometry::of(decoder)?;
    if matches!(
        decoder.entry.norm,
        Some(EntryNorm::Rms {
            text_only: false,
            ..
        })
    ) {
        return Err(PlanError::Unsupported("non-text-only weighted entry norm"));
    }
    // `embedding_rows` scales (`embedding_transform`) and normalizes text
    // rows. Media rows enter as their projector leaves them: a family whose
    // text rows are normalized at entry normalizes its media rows in its
    // projector (Muse's `perception_emb_norm`).
    attention::admit_media(decoder, definition.vision.is_some())?;
    routed::admit_media(decoder, definition.vision.is_some())?;
    ngram::admit_media(decoder, definition.vision.is_some())?;
    attention::admit_shared(decoder)?;
    // The final norm, or the exit site's (the contract pairs each with its
    // residual form).
    let exit_epsilon = match &decoder.exit.norm {
        ExitNorm::Rms(norm) => norm.epsilon,
        ExitNorm::BlockAttention { norm, .. } => norm.epsilon,
        ExitNorm::HyperConnectionHead(exit) => match ExitMix::of(exit)? {
            // The streams' collapse is a Sinkhorn streams' entry.
            ExitMix::Mean(_) if streams.is_some_and(|streams| streams.low_rank().is_some()) => {
                return Err(PlanError::Unsupported("a mean exit over low-rank hyper-connection streams"));
            }
            ExitMix::Mean(_) if streams.is_some_and(|streams| streams.sinkhorn().is_none()) => {
                return Err(PlanError::Unsupported("a mean exit over non-Sinkhorn hyper-connection streams"));
            }
            ExitMix::Static(_) if streams.is_some_and(|streams| streams.static_mix().is_none()) => {
                return Err(PlanError::Unsupported("a static exit over non-static hyper-connection streams"));
            }
            exit => exit.epsilon(),
        },
        _ => return Err(PlanError::Unsupported("readout normalization")),
    };
    for block in &decoder.blocks {
        let paired = paired_block(block)?;
        if paired.feed_forward.is_some_and(|feed_forward| {
            feed_forward
                .epsilons()
                .iter()
                .any(|epsilon| *epsilon != paired.epsilon())
        }) || exit_epsilon != paired.epsilon()
        {
            return Err(PlanError::Unsupported(
                "normalization epsilons differing within a decoder",
            ));
        }
    }
    if let Some(head) = definition.head.as_ref().filter(|_| head) {
        let form = head_form(head, decoder)?;
        if let HeadForm::Shared(shared) = form {
            admit_shared_head(&shared)?;
            // Its kernels are prepared with the decoder's one epsilon.
            if shared.output_norm.epsilon != exit_epsilon {
                return Err(PlanError::Unsupported(
                    "a draft head normalizing with another epsilon than its target",
                ));
            }
        }
        for head_block in head
            .blocks
            .iter()
            .filter(|_| matches!(form, HeadForm::Causal))
        {
            let block = CausalHeadBlock::of(head, head_block)?;
            if streams::StreamsGeometry::from_residual(decoder.hidden, block.residual)?
                .is_some_and(|geometry| geometry.sinkhorn().is_some())
            {
                return Err(PlanError::Unsupported(SINKHORN_HEAD));
            }
            let paired = paired_block(block.block)?;
            if !matches!(paired.mixer, Mixer::Attention(_)) {
                return Err(PlanError::Unsupported("draft head mixer"));
            }
            let Some(feed_forward) = paired.feed_forward else {
                return Err(PlanError::Unsupported(
                    "draft head block without feed-forward",
                ));
            };
            // A general routed form is the body's, over a single residual;
            // the parallel form has no head lowering.
            if matches!(feed_forward.op, FeedForward::Parallel(_)) {
                return Err(PlanError::Unsupported("draft head parallel feed-forward form"));
            }
            if matches!(feed_forward.op, FeedForward::GeneralRouted(_))
                && matches!(block.residual, ResidualForm::HyperConnections(_))
            {
                return Err(PlanError::Unsupported("draft head general routed feed-forward over low-rank streams"));
            }
            let expected = match block.residual {
                ResidualForm::Single => OutputForm::Residual,
                ResidualForm::HyperConnections(_) => OutputForm::Scatter,
                ResidualForm::BlockAttention { .. } => {
                    return Err(PlanError::Unsupported(
                        "draft head over block-attention residual",
                    ));
                }
            };
            if [paired.mixer_output, feed_forward.output]
                .iter()
                .any(|output| **output != expected)
            {
                return Err(PlanError::Unsupported("draft head sublayer output form"));
            }
            let output_epsilon = match &head_block.output_norm {
                ExitNorm::Rms(output) => output.epsilon,
                ExitNorm::BlockAttention { norm, .. } => norm.epsilon,
                ExitNorm::HyperConnectionHead(exit) => ExitMix::of(exit)?.epsilon(),
                _ => return Err(PlanError::Unsupported("draft head output normalization")),
            };
            if [
                block.embedding_norm.epsilon,
                block.hidden_norm.epsilon,
                output_epsilon,
            ]
            .into_iter()
            .chain(feed_forward.epsilons())
            .any(|epsilon| epsilon != paired.epsilon())
            {
                return Err(PlanError::Unsupported(
                    "normalization epsilons differing within a draft head",
                ));
            }
        }
    }
    draft::admit(definition)
}

/// Admit a head reading target history: every block is a Shared attention
/// followed by a dense feed-forward, under one normalization epsilon.
fn admit_shared_head(head: &SharedHead) -> Result<(), PlanError> {
    for (index, block) in head.blocks.iter().enumerate() {
        let paired = paired_block(block)?;
        head.source(index)?;
        let Some(feed_forward) = paired.feed_forward else {
            return Err(PlanError::Unsupported(
                "draft head block without feed-forward",
            ));
        };
        if !matches!(feed_forward.op, FeedForward::Dense(_)) || paired.per_layer.is_some() {
            return Err(PlanError::Unsupported("draft head feed-forward form"));
        }
        if feed_forward
            .epsilons()
            .into_iter()
            .chain([head.output_norm.epsilon])
            .any(|epsilon| epsilon != paired.epsilon())
        {
            return Err(PlanError::Unsupported(
                "normalization epsilons differing within a draft head",
            ));
        }
    }
    Ok(())
}

/// The attention binding of a block whose mixer must be attention (a draft
/// head's or a separate draft's); `lookup` resolves the planned element of a
/// role in the mixer sublayer's scope, `scalable` that of a projection bound
/// with an accumulator-scale port. `context` is the context a selected read
/// serves (its bitmap covers its units): a draft head's (the decoder's), and
/// none for a separate draft, whose graphs run no indexer.
pub(crate) fn attention_slot(
    paired: &PairedBlock,
    hidden: u64,
    lookup: impl Fn(WeightKind) -> Result<Element, PlanError>,
    scalable: impl Fn(WeightKind) -> Result<crate::ScalableWeight, PlanError>,
    activation: Element,
    history: magnitude_state::KvCodec,
    context: Option<u64>,
    input_basis: Option<magnitude_family_contracts::InputBasis>,
) -> Result<crate::AttentionBinding, PlanError> {
    let Mixer::Attention(operator) = paired.mixer else {
        return Err(PlanError::Unsupported(
            "a draft block mixer other than attention",
        ));
    };
    if operator.history.len() > 1 {
        return Err(PlanError::Unsupported("a draft block's attention over more than one source"));
    }
    if context.is_none() && !matches!(operator.fresh().reads, HistoryReads::Visible) {
        return Err(PlanError::Unsupported("a separate draft's selected attention"));
    }
    let lookup = |kind| paired.mixer_input.lookup(kind, &lookup);
    let plain_input = matches!(paired.mixer_input, SublayerSource::Mix(_));
    attention::binding(
        operator,
        paired.mixer_output,
        plain_input,
        hidden,
        context.unwrap_or(0),
        lookup,
        scalable,
        activation,
        history,
        None,
        input_basis,
    )
}

/// The dense binding of a feed-forward that must be dense (a separate
/// draft's); `lookup` resolves the planned element of a role in its scope,
/// `scalable` that of a projection bound with an accumulator-scale port.
pub(crate) fn dense_slot(
    sublayer: &FeedForwardSublayer,
    lookup: impl Fn(WeightKind) -> Result<Element, PlanError>,
    scalable: impl Fn(WeightKind) -> Result<crate::ScalableWeight, PlanError>,
    activation: Element,
) -> Result<crate::DenseBinding, PlanError> {
    let FeedForward::Dense(operator) = sublayer.op else {
        return Err(PlanError::Unsupported(
            "a draft feed-forward other than dense",
        ));
    };
    dense_ffn::binding(
        operator,
        sublayer.output,
        matches!(sublayer.input, Some(SublayerSource::Mix(_))),
        None,
        lookup,
        scalable,
        activation,
    )
}

/// Whether a planned block slot binds the operators of `paired`.
pub(crate) fn slot_matches(paired: &PairedBlock, slot: &crate::TargetBlockProgramSlot) -> bool {
    use crate::{FeedForwardProgramSlot as FeedForwardSlot, MixerProgramSlot as MixerSlot};
    matches!(
        (slot.mixer(), paired.mixer),
        (MixerSlot::Attention(_), Mixer::Attention(_))
            | (MixerSlot::Recurrent(_), Mixer::GatedDelta(_))
            | (MixerSlot::StateSpace(_), Mixer::StateSpace(_))
            | (MixerSlot::ShortConv(_), Mixer::ShortConv(_))
    ) && matches!(
        (
            slot.feed_forward(),
            paired.feed_forward.map(|sublayer| sublayer.op)
        ),
        (None, None)
            | (Some(FeedForwardSlot::Dense(_)), Some(FeedForward::Dense(_)))
            | (
                Some(FeedForwardSlot::Routed(_)),
                Some(FeedForward::Routed(_))
            )
            | (
                Some(FeedForwardSlot::GeneralRouted(_)),
                Some(FeedForward::GeneralRouted(_))
            )
            | (
                Some(FeedForwardSlot::Parallel(_)),
                Some(FeedForward::Parallel(_))
            )
    ) && slot.per_layer().is_some() == paired.per_layer.is_some()
        && slot.ngram().is_some() == paired.ngram.is_some()
}

/// The program slot of a paired block's mixer in a decoder serving
/// `context` tokens; `lookup` resolves the planned element of a role in the
/// mixer sublayer's scope, `scalable` that of a projection bound with an
/// accumulator-scale port. `site` places a target block's mixer in its
/// decoder, whose other layers its index-list source resolves.
pub(crate) fn mixer_slot(
    paired: &PairedBlock,
    hidden: u64,
    context: u64,
    lookup: impl Fn(WeightKind) -> Result<Element, PlanError>,
    scalable: impl Fn(WeightKind) -> Result<crate::ScalableWeight, PlanError>,
    activation: Element,
    history: magnitude_state::KvCodec,
    site: Option<attention::DecoderSite<'_>>,
) -> Result<crate::MixerProgramSlot, PlanError> {
    use crate::MixerProgramSlot as Slot;
    let lookup = |kind| paired.mixer_input.lookup(kind, &lookup);
    let plain_input = matches!(paired.mixer_input, SublayerSource::Mix(_));
    let input_basis = site.and_then(|s| s.decoder.input_basis);
    Ok(match paired.mixer {
        Mixer::Attention(operator) => Slot::Attention(attention::binding(
            operator,
            paired.mixer_output,
            plain_input,
            hidden,
            context,
            lookup,
            &scalable,
            activation,
            history,
            site,
            input_basis,
        )?),
        Mixer::GatedDelta(operator) => Slot::Recurrent(gated_delta::binding(
            operator,
            plain_input,
            input_basis,
            lookup,
            &scalable,
            activation,
        )?),
        Mixer::StateSpace(operator) => Slot::StateSpace(state_space::binding(
            operator,
            hidden,
            input_basis,
            lookup,
            scalable,
            activation,
        )?),
        Mixer::ShortConv(operator) => Slot::ShortConv(short_conv::binding(
            operator,
            paired.mixer_output,
            hidden,
            input_basis,
            lookup,
            &scalable,
            activation,
        )?),
    })
}

/// The program slot of a paired block's feed-forward in `scope`; `lookup`
/// resolves the planned element of a role in a scope, `scalable` that of a
/// projection bound with an accumulator-scale port.
pub(crate) fn feed_forward_slot(
    sublayer: &FeedForwardSublayer,
    hidden: u64,
    scope: WeightScope,
    lookup: impl Fn(WeightScope, WeightKind) -> Result<Element, PlanError>,
    scalable: impl Fn(WeightScope, WeightKind) -> Result<crate::ScalableWeight, PlanError>,
    activation: Element,
    vision: bool,
    input_basis: Option<magnitude_family_contracts::InputBasis>,
) -> Result<crate::FeedForwardProgramSlot, PlanError> {
    use crate::FeedForwardProgramSlot as Slot;
    let local = |kind| match sublayer.input {
        Some(input) => input.lookup(kind, &|kind| lookup(scope, kind)),
        None => lookup(scope, kind),
    };
    let local_scalable = |kind| scalable(scope, kind);
    let plain_input = matches!(sublayer.input, Some(SublayerSource::Mix(_)));
    Ok(match sublayer.op {
        FeedForward::Dense(operator) => Slot::Dense(dense_ffn::binding(
            operator,
            sublayer.output,
            plain_input,
            input_basis,
            local,
            local_scalable,
            activation,
        )?),
        FeedForward::Routed(operator) => Slot::Routed(routed::fused_binding(
            operator,
            hidden,
            input_basis,
            local,
            local_scalable,
            activation,
        )?),
        FeedForward::GeneralRouted(operator) => Slot::GeneralRouted(routed::binding(
            operator,
            sublayer.output,
            plain_input,
            hidden,
            input_basis,
            local,
            local_scalable,
            activation,
            vision,
        )?),
        FeedForward::Parallel(branches) => {
            let WeightScope::TargetSublayer(index) = scope else {
                return Err(PlanError::Unsupported(
                    "parallel branches outside the target",
                ));
            };
            Slot::Parallel(parallel::binding(
                branches,
                index,
                sublayer.output,
                hidden,
                input_basis,
                &lookup,
                &scalable,
                activation,
            )?)
        }
    })
}

/// The mixer and feed-forward of a block, or the typed reason the executor
/// cannot run it.
pub(crate) fn paired_block(block: &Block) -> Result<PairedBlock<'_>, PlanError> {
    let (mixer, feed_forward, trailing) = match block.sublayers.as_slice() {
        [mixer] => (mixer, None, None),
        [mixer, feed_forward] => (mixer, Some(feed_forward), None),
        [mixer, feed_forward, trailing] => (mixer, Some(feed_forward), Some(trailing)),
        _ => {
            return Err(PlanError::Unsupported(
                "block other than one mixer, at most one feed-forward and at most one per-layer \
                 or n-gram input sublayer",
            ));
        }
    };
    let (per_layer, ngram) = match trailing {
        None => (None, None),
        Some(sublayer) if matches!(sublayer.op, Operator::NGramInput(_)) => {
            (None, Some(ngram::admit(sublayer)?))
        }
        Some(sublayer) => (Some(per_layer::admit(sublayer)?), None),
    };
    // The residual joins: a residual add (or block commit or post-norm tail),
    // or the scatter of a mix site's sublayer into the streams.
    let joins = |output: &OutputForm| {
        matches!(
            output,
            OutputForm::Residual | OutputForm::BlockCommit | OutputForm::Scatter
        )
    };
    let mixer_input = sublayer_source(&mixer.input)?;
    let mixer_op = match &mixer.op {
        Operator::Attention(operator) => {
            attention::admit(operator, mixer_input.epsilon())?;
            Mixer::Attention(operator)
        }
        Operator::GatedDelta(operator) => {
            Mixer::GatedDelta(gated_delta::admit(operator, mixer_input.epsilon())?)
        }
        Operator::StateSpace(space) => {
            state_space::admit(space)?;
            Mixer::StateSpace(space)
        }
        Operator::ShortConv(conv) => {
            short_conv::admit(conv)?;
            Mixer::ShortConv(conv)
        }
        op => return Err(unsupported_operator(op, "mixer")),
    };
    // Attention and the gated delta read a site's input (`SublayerInput`)
    // and join their output through it (`attention_output`'s `Join`); the
    // state-space and short-convolution kernels read only the normalized
    // residual row.
    if matches!(
        mixer_input,
        SublayerSource::Sinkhorn(_) | SublayerSource::Static(_) | SublayerSource::Mix(_)
    ) && matches!(mixer_op, Mixer::StateSpace(_) | Mixer::ShortConv(_))
    {
        return Err(PlanError::Unsupported(
            "a hyper-connection input to a state-space or short-convolution mixer",
        ));
    }
    // Post-norm tails exist for the attention, short-convolution and dense
    // output projections.
    if !matches!(mixer_op, Mixer::Attention(_) | Mixer::ShortConv(_)) && !joins(&mixer.output) {
        return Err(PlanError::Unsupported(
            "sublayer post-norm after this operator",
        ));
    }
    let feed_forward = feed_forward
        .map(|feed_forward| {
            if let Operator::Parallel(branches) = &feed_forward.op {
                return Ok(FeedForwardSublayer {
                    input: None,
                    op: FeedForward::Parallel(parallel::admit(
                        branches,
                        &feed_forward.input,
                        &feed_forward.output,
                    )?),
                    post_conv: feed_forward.post_conv.as_ref(),
                    output: &feed_forward.output,
                });
            }
            let input = sublayer_source(&feed_forward.input)?;
            let op = match &feed_forward.op {
                Operator::DenseFfn(dense) => {
                    dense_ffn::admit(dense)?;
                    FeedForward::Dense(dense)
                }
                Operator::RoutedFfn(routed) => routed_feed_forward(routed, input.epsilon())?,
                op => return Err(unsupported_operator(op, "feed-forward")),
            };
            if !matches!(op, FeedForward::Dense(_) | FeedForward::GeneralRouted(_))
                && !joins(&feed_forward.output)
            {
                return Err(PlanError::Unsupported(
                    "sublayer post-norm after this operator",
                ));
            }
            // The dense and general routed forms read a Sinkhorn site's
            // input row and join their branch through the site
            // (`BlockSublayers::sinkhorn_branch`).
            if matches!(input, SublayerSource::Sinkhorn(_) | SublayerSource::Static(_))
                && (!matches!(op, FeedForward::Dense(_) | FeedForward::GeneralRouted(_))
                    || !joins(&feed_forward.output))
            {
                return Err(PlanError::Unsupported(
                    "a Sinkhorn or static hyper-connection input to a feed-forward other than a \
                     joined dense or general routed form",
                ));
            }
            Ok(FeedForwardSublayer {
                input: Some(input),
                op,
                post_conv: feed_forward.post_conv.as_ref(),
                output: &feed_forward.output,
            })
        })
        .transpose()?;
    Ok(PairedBlock {
        transition: block.transition,
        mixer_input,
        mixer: mixer_op,
        mixer_post_conv: mixer.post_conv.as_ref(),
        mixer_output: &mixer.output,
        feed_forward,
        per_layer,
        ngram,
    })
}

fn unsupported_operator(op: &Operator, position: &'static str) -> PlanError {
    PlanError::UnsupportedOperator {
        operator: op.name(),
        position,
    }
}

/// A routed operator in Qwen's fused form, else the general routed form
/// (`routed::admit`), whose router input norm must share the sublayer's
/// epsilon (`routed_select` takes one).
fn routed_feed_forward<'a>(
    routed: &'a RoutedFfn,
    input_epsilon: f64,
) -> Result<FeedForward<'a>, PlanError> {
    if routed::is_fused(routed) {
        return Ok(FeedForward::Routed(routed));
    }
    routed::admit(routed)?;
    if let RouterInput::Residual(norm) = &routed.router.input {
        if norm.epsilon != input_epsilon {
            return Err(PlanError::Unsupported(
                "expert router norm epsilon differing from its input norm",
            ));
        }
    }
    Ok(FeedForward::GeneralRouted(routed))
}

/// A non-negative code of a form (an activation, a gate function, a
/// rounding's element) as a graph's number, which reaches only its entries'
/// arguments ([`scalar`]).
pub(crate) fn code(code: i32) -> u64 {
    u64::try_from(code).expect("a form's code is non-negative")
}

/// A number a kernel's integer argument takes (a count, or a code of a
/// form the graph does not branch on): guarded to fit the argument's word.
pub(crate) fn scalar<T: ArgumentWord>(dim: &Dim, what: &str) -> Result<Argument<T>, GraphError> {
    dim.word::<T>().ok_or_else(|| format!("{what} exceeds its argument").into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_family_contracts::GluCap;
    use seismic::{BackendName, NativeGraphMetadata};

    #[test]
    fn glu_limit_binding_matches_specialization_and_port_for_all_variants() {
        let mut graph = NativeGraphMetadata::new(BackendName::Metal);
        let table = graph.port(Element::i32(), &[4, 2]).unwrap().tensor().clone();

        let clamp = GluLimit::Clamp(GluCap::new(7.0).unwrap());
        let softcap = GluLimit::Softcap {
            gate_cap: GluCap::new(15.0).unwrap(),
            up_cap: GluCap::new(10.0).unwrap(),
        };

        let cases = [
            (None, 0u64),
            (Some(clamp), u64::from(7.0f32.to_bits())),
            (Some(softcap), magnitude_kernels::situ_limit_word(15.0, 10.0)),
        ];

        for (limit, expected_word) in cases {
            let binding = GluLimitBinding::new(&table, limit);
            assert_eq!(binding.word, expected_word);
            assert_eq!(binding.dim(), ("LB", Dim::from(expected_word)));
            let _port: &seismic::WorkflowTensorView = binding.port();
        }

        // Softcap must carry a nonzero packed word (distinct from `GluLimit::word`, which is 0).
        let softcap_word = glu_limit_word(Some(softcap));
        assert_ne!(softcap_word, 0);
        assert_ne!(softcap_word, GluLimit::word(Some(softcap)));
    }
}
