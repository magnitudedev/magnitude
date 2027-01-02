//! The decoder as blocks of sublayers over a residual form (model-family plan
//! §3.1).
//!
//! A decoder is an entry form, an ordered list of blocks and an exit form over
//! one residual form. A block is an ordered list of sublayers; a sublayer
//! normalizes its residual input, applies one operator and writes its output
//! back through an output form. Every operator carries its own geometry and
//! its bound weights, so a definition cannot pair a geometry with weights of a
//! different operator.
//!
//! Some forms exist only as interface points for deferred families (plan §9):
//! hyper-connection mixing inside parallel branches and an n-gram input
//! outside the decoder. They are legal descriptions;
//! [`ModelDefinition::deferred_forms`](crate::ModelDefinition::deferred_forms)
//! names them so an executor rejects them with a typed error.

use crate::{DefinitionError, WeightDescriptor, checked_product, expect_shape};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Root-mean-square normalization with a stored per-channel multiplier.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RmsNorm {
    pub weight: WeightDescriptor,
    pub epsilon: f64,
}

/// Mean-subtracted normalization with a stored multiplier and no bias.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerNorm {
    pub weight: WeightDescriptor,
    pub epsilon: f64,
}

/// How the residual stream is carried between sublayers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ResidualForm {
    /// One F32 residual row per token.
    Single,
    /// `streams` F32 rows of `hidden` per token, entered as copies of the
    /// entry row. Every sublayer reads them through a
    /// [`InputNorm::HyperConnectionMix`] site and writes back through
    /// [`OutputForm::Scatter`]; the exit reads them through
    /// [`ExitNorm::HyperConnectionHead`].
    HyperConnections(HyperConnections),
    /// Depth-wise softmax attention over completed block summaries and the
    /// running intra-block partial sum (Block Attention Residuals: Kimi,
    /// Inkling 2). Each source is F32 `[hidden]`; keys are RMS-normalized
    /// with `norm_epsilon`, and values are RMS-normalized when
    /// `normalize_values` is true.
    BlockAttention {
        block_size: u64,
        normalize_values: bool,
        norm_epsilon: f64,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HyperConnections {
    pub streams: u64,
    pub mixing: HyperConnectionMixing,
}

/// How every mix site of a decoder forms its coefficients. A site over the
/// streams `X [S, H]` of a row gives the sublayer the input
/// `Σ_s A[s] ⊙ X[s]` and joins its output `y` back as
/// `X'[d] = Σ_s B[s, d]·X[s] + C[d]·y`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HyperConnectionMixing {
    /// Each site's mix passes through a `rank`-wide bottleneck
    /// ([`LowRankGatedSite`]): `A` a per-element gate over the per-stream
    /// normalized streams, `B = I`, `C` the inject values.
    LowRankGated { rank: u64 },
    /// Each site projects the flattened streams once ([`SinkhornSite`]),
    /// in a single pass: `A` per-stream scalars `pre`, whose site `input`
    /// names, `B` this site's doubly stochastic `comb` after `iterations`
    /// normalizations, `C` its `post` values. `epsilon` is added to `pre`,
    /// to `comb`'s softmax and to every normalization's denominator;
    /// `norm_epsilon` is the projection's RMS statistic's.
    Sinkhorn {
        iterations: u64,
        epsilon: f64,
        norm_epsilon: f64,
        input: SinkhornInput,
    },
    /// Each site applies static pre-activated per-stream read/write/mix
    /// weights ([`StaticSite`]) identically to every row (Mistral 5 wide
    /// residual).
    Static,
}

/// Whose `pre` a Sinkhorn site mixes its sublayer's input with.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SinkhornInput {
    /// The *previous* site's: a `[S]` F32 carry per row from one site to
    /// the next, across block boundaries; the one-hot `[1, 0, .., 0]`
    /// before the first site (DeepSeek V4.1).
    PreviousSite,
    /// The site's own, formed from the streams it mixes; nothing is carried
    /// between sites (GLM-5.3-Flash).
    OwnSite,
}

/// Normalization applied to entering rows before the first block.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum EntryNorm {
    /// Unweighted RMS normalization of every entering row (text and media).
    Unweighted(UnweightedRms),
    /// Weighted RMS normalization (`[hidden]`). When `text_only` is true,
    /// pre-encoded media rows bypass this norm.
    Rms {
        norm: RmsNorm,
        text_only: bool,
    },
}

/// How token rows enter the residual stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EntryForm {
    /// `[vocabulary, hidden]` token table.
    pub embedding: WeightDescriptor,
    /// Multiplier applied to text rows (media rows enter unscaled).
    pub scale: EmbeddingScale,
    /// Optional normalization of entering rows.
    pub norm: Option<EntryNorm>,
    /// Per-layer inputs gathered once per token (Gemma PLE).
    pub per_layer: Option<PerLayerEntry>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum EmbeddingScale {
    Unit,
    /// `sqrt(hidden)`, computed in F32.
    SqrtHidden,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct UnweightedRms {
    pub epsilon: f64,
}

/// The per-layer input table: for layer `l` and token `t`,
/// `ple[l] = (RMS(projection·h0)[l] + table[t][l]·table_scale) · combine_scale`,
/// where `projection·h0` is scaled by `projection_scale` and normalized per
/// `width`-wide chunk with one shared weight. `h0` is the scaled entry row.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerLayerEntry {
    /// Channels per layer (`P`).
    pub width: u64,
    /// Layers the table covers (`L`).
    pub layers: u64,
    /// `[vocabulary, L·P]` host-resident gathered table.
    pub table: WeightDescriptor,
    pub table_scale: f64,
    /// `[L·P, hidden]`.
    pub projection: WeightDescriptor,
    pub projection_scale: f64,
    /// `[P]`, shared by every chunk.
    pub projection_norm: RmsNorm,
    pub combine_scale: f64,
    /// The table row media rows read in place of a token.
    pub media_row: u64,
}

/// How the final residual becomes logits.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ExitForm {
    pub norm: ExitNorm,
    /// `[vocabulary, hidden]`; tied when it names the entry embedding.
    pub output: WeightDescriptor,
    /// `cap · tanh(z / cap)` in F32 on the logits.
    pub softcap: Option<f64>,
    /// True (unpadded) vocabulary size when embedding and output tables are
    /// padded to `decoder.vocabulary` (e.g., `201024 → 200058`). Logits at
    /// indices `>= unpadded_vocabulary` are masked/dropped at readout.
    pub unpadded_vocabulary: Option<u64>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ExitNorm {
    Rms(RmsNorm),
    Layer(LayerNorm),
    /// Collapses hyper-connection streams before readout.
    HyperConnectionHead(HyperConnectionExit),
    /// Mixes block-attention residual sources with `query` (`[hidden]`), then
    /// normalizes with `norm`.
    BlockAttention {
        query: WeightDescriptor,
        norm: RmsNorm,
    },
}

/// The decoder's exit over hyper-connection streams: the streams mixed by
/// `site`'s input coefficients, then normalized by `norm` when present.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HyperConnectionExit {
    pub site: ExitSite,
    pub norm: Option<RmsNorm>,
}

/// Whose input coefficients the exit mixes the streams with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ExitSite {
    /// A low-rank site of its own, without inject weights.
    Own(LowRankGatedSite),
    /// The last sublayer site's `pre`, under Sinkhorn mixing from the
    /// previous site's (`SinkhornInput::PreviousSite`), which carries it.
    PreviousSite,
    /// No site: the streams' unweighted mean `Σ_s X[s] / S`, under any
    /// mixing.
    Mean,
    /// Static per-stream read weights `Σ_s read[s] · X[s]` under
    /// [`HyperConnectionMixing::Static`].
    Static {
        /// `[S]` F32.
        read: WeightDescriptor,
    },
}

/// One hyper-connection mix site's weights, of the decoder's
/// [`HyperConnectionMixing`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HyperConnectionWeights {
    LowRankGated(LowRankGatedSite),
    Sinkhorn(SinkhornSite),
    Static(StaticSite),
}

/// One static hyper-connection site over `S` streams of `H` (Mistral 5 wide
/// residual): pre-activated F32 coefficients applied identically to every row:
///
/// ```text
/// input = Σ_s read[s] · X[s]
/// X'[d] = Σ_s mix[s, d] · X[s] + write[d] · y
/// ```
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StaticSite {
    /// `[S]` F32.
    pub read: WeightDescriptor,
    /// `[S]` F32.
    pub write: WeightDescriptor,
    /// `[S, S]` F32, source-stream major (diagonal for per-stream retention).
    pub mix: WeightDescriptor,
}

/// One low-rank gated hyper-connection site over `S` streams of `H`, in F32:
///
/// ```text
/// xn[s] = RMS(X[s]) · norm[s]                       (per stream)
/// g     = sigmoid(up · silu(down · xn / S))          ([S, H])
/// y     = mean_s(g[s] ⊙ xn[s])                       (the sublayer input)
/// i     = 2 · sigmoid(inject · xn / S)               ([S], when present)
/// ```
///
/// `y` is the operator's input as it is, not normalized again. A sublayer's
/// [`OutputForm::Scatter`] adds `out · i[s]` to each stream.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LowRankGatedSite {
    /// `[S·H]`, stream-major.
    pub norm: RmsNorm,
    /// `[rank, S·H]`.
    pub down: WeightDescriptor,
    /// `[S·H, rank]`.
    pub up: WeightDescriptor,
    /// `[S, S·H]`; absent at the exit site.
    pub inject: Option<WeightDescriptor>,
}

/// One Sinkhorn hyper-connection site over `S` streams of `H`, in F32, with
/// `x` a row's flattened streams `[S·H]` and the mixing's epsilons and
/// iterations `n`:
///
/// ```text
/// m    = (function · x) · rsqrt(mean(x²) + norm_epsilon)    ([(2+S)·S])
/// pre  = sigmoid(m[0:S]·scale[0] + base[0:S]) + epsilon
/// post = 2·sigmoid(m[S:2S]·scale[1] + base[S:2S])
/// comb = rowsoftmax(m[2S:]·scale[2] + base[2S:]) + epsilon   ([S, S], row s source stream)
/// comb = comb / (colsum(comb) + epsilon), then n - 1 times
///        comb / (rowsum(comb) + epsilon), comb / (colsum(comb) + epsilon)
/// ```
///
/// The sublayer input is `Σ_s pre[s]·X[s]` with the `pre` the mixing's
/// [`SinkhornInput`] names, normalized by its input's norm; the
/// sublayer's [`OutputForm::Scatter`] writes `post[d]·y + Σ_s comb[s, d]·X[s]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SinkhornSite {
    /// `[(2+S)·S, S·H]` F32.
    pub function: WeightDescriptor,
    /// `[(2+S)·S]` F32.
    pub base: WeightDescriptor,
    /// `[3]` F32.
    pub scale: WeightDescriptor,
}

/// A sublayer's input through its hyper-connection mix site: the streams
/// mixed by the site's input coefficients, then normalized by `norm` when
/// present.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HyperConnectionInput {
    pub site: HyperConnectionWeights,
    pub norm: Option<RmsNorm>,
}

/// State transition performed on the residual stream at the start of a
/// [`Block`], before its first sublayer runs (looped cores under
/// [`ResidualForm::BlockAttention`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockTransition {
    /// Snapshot the current `(blocks, partial)` state as the prelude state
    /// for subsequent loop passes.
    SnapshotPrelude,
    /// Build the cross-pass bank from the core blocks produced since the
    /// prelude snapshot (`(*blocks[prelude_blocks + 1..], partial)`) and
    /// reset `(blocks, partial)` back to the snapshotted prelude state.
    ResetToPreludeAndBank,
}

/// A low-rank cross-pass message controller over a destination row `dest` and
/// a cross-pass message `msg` (each `[hidden]`):
///
/// ```text
/// h   = down · [RMS(dest) ‖ RMS(msg)]               ([rank])
/// out = (1 − tanh(forget · h)) ⊙ dest + tanh(gain · h) ⊙ msg
/// ```
///
/// with unweighted RMS using the decoder's `BlockAttention::norm_epsilon`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct MessageController {
    pub rank: u64,
    /// `[rank, 2·hidden]`.
    pub down: WeightDescriptor,
    /// `[hidden, rank]`.
    pub gain: WeightDescriptor,
    /// `[hidden, rank]`.
    pub forget: WeightDescriptor,
}

/// One cross-pass read from the previous pass's block bank, mixed into a
/// destination row by a low-rank [`MessageController`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CrossPassMessage {
    /// `[hidden]`, F32 query attending the cross-pass bank.
    pub query: WeightDescriptor,
    pub controller: MessageController,
}

/// How a sublayer under [`ResidualForm::BlockAttention`] mixes the current
/// `(blocks, partial)` sources.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BlockAttentionQueries {
    /// Read the running `partial` directly without mixing (e.g., layer 0
    /// before any block summary exists).
    Partial,
    /// Mix `[...blocks, partial]` with one `[hidden]` query into a single row.
    Single(WeightDescriptor),
    /// Mix `[...blocks, partial]` with three separate `[hidden]` queries into
    /// distinct `(x_q, x_k, x_v)` rows (only on [`Operator::Attention`]).
    SplitQkv {
        query: WeightDescriptor,
        key: WeightDescriptor,
        value: WeightDescriptor,
    },
}

/// Cross-pass bank messages injected into a sublayer's mixed input(s) before
/// its input normalization.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum CrossPassInput {
    None,
    /// One cross-pass message mixed into a single destination row.
    Single(Box<CrossPassMessage>),
    /// Three cross-pass messages mixed into `(x_q, x_k, x_v)` (splitting a
    /// single mixed row into three streams when `queries` is `Single` or
    /// `Partial`; only on [`Operator::Attention`]).
    SplitQkv {
        query: Box<CrossPassMessage>,
        key: Box<CrossPassMessage>,
        value: Box<CrossPassMessage>,
    },
}

/// Input RMS normalization(s) applied after block-attention residual mixing
/// (and optional cross-pass injection).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BlockAttentionNorm {
    /// One shared `[hidden]` RMSNorm applied to the single stream (or to each
    /// of `(x_q, x_k, x_v)` on local looped layers).
    Shared(RmsNorm),
    /// Three separate `[hidden]` RMSNorms applied to `(x_q, x_k, x_v)` on
    /// global attention layers (only valid on [`Operator::Attention`]).
    SplitQkv {
        query: RmsNorm,
        key: RmsNorm,
        value: RmsNorm,
    },
}

impl BlockAttentionNorm {
    pub fn epsilon(&self) -> f64 {
        match self {
            Self::Shared(norm) => norm.epsilon,
            Self::SplitQkv { query, .. } => query.epsilon,
        }
    }
}

/// A sublayer's input under [`ResidualForm::BlockAttention`]: mix sources via
/// `queries`, optionally inject `cross_pass` messages, then apply `norm` to
/// the resulting row(s).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockAttentionInput {
    pub queries: BlockAttentionQueries,
    pub cross_pass: CrossPassInput,
    pub norm: BlockAttentionNorm,
}

/// Input-dependent per-head dynamic taps for a [`CausalShortConv`]:
/// `taps = proj · x_in` (`[heads, kernel_size]`), broadcast across each head's
/// channels (`channels / heads`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DynamicConvTap {
    /// `[heads·kernel_size, input_width]`.
    pub proj: WeightDescriptor,
    pub heads: u64,
}

/// Depthwise causal short convolution with residual connection and variance
/// normalization:
///
/// ```text
/// y = residual_scale · (x + conv_static(x) + conv_dyn(x, x_in))
/// ```
///
/// Usable on projected keys/values (`ProjectedRows`) and on sublayer outputs
/// (`Sublayer::post_conv`, e.g., post-attention and post-FFN).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CausalShortConv {
    /// Number of taps `K >= 2` (the current frame included; state holds `K - 1`
    /// past frames).
    pub kernel_size: u64,
    /// Static depthwise taps `[channels, kernel_size]`.
    pub weight: WeightDescriptor,
    /// Optional input-dependent per-head dynamic taps.
    pub dynamic: Option<DynamicConvTap>,
    /// Output variance-normalization factor (e.g., `1 / sqrt(K + 1)` static,
    /// `1 / sqrt(2·K + 1)` dynamic).
    pub residual_scale: f64,
}

/// One decoder layer: usually `[mixer, feed-forward]`, possibly a lone mixer
/// or with further sublayers (Gemma per-layer input).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Block {
    pub sublayers: Vec<Sublayer>,
    /// Optional residual-state transition at the start of this block, before
    /// its first sublayer runs.
    #[serde(default)]
    pub transition: Option<BlockTransition>,
}

/// `residual ← output(residual, post_conv(op(input(residual))))`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Sublayer {
    pub input: InputNorm,
    pub op: Operator,
    /// Optional causal short convolution applied to the operator's output
    /// before joining the residual stream.
    #[serde(default)]
    pub post_conv: Option<CausalShortConv>,
    pub output: OutputForm,
}

/// Structural address of one sublayer inside a block list.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SublayerIndex {
    pub block: u32,
    pub sublayer: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum InputNorm {
    Rms(RmsNorm),
    RmsUnweighted(UnweightedRms),
    /// Mixes hyper-connection streams into the sublayer input.
    HyperConnectionMix(HyperConnectionInput),
    /// Mixes block-attention residual sources (and optional cross-pass bank
    /// messages) into the sublayer input(s), then applies RMSNorm.
    BlockAttention(BlockAttentionInput),
    /// The operator reads the raw residual: every stream, under
    /// hyper-connections.
    None,
}

impl InputNorm {
    pub fn epsilon(&self) -> Option<f64> {
        match self {
            Self::Rms(norm) => Some(norm.epsilon),
            Self::RmsUnweighted(norm) => Some(norm.epsilon),
            Self::BlockAttention(input) => Some(input.norm.epsilon()),
            Self::HyperConnectionMix(_) | Self::None => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum OutputForm {
    /// `residual + y`; under hyper-connections `y` has a row per stream;
    /// under block-attention residuals `partial ← partial + y`.
    Residual,
    /// Under [`ResidualForm::BlockAttention`]: push the current `partial` to
    /// `blocks` as a completed block summary and start a new `partial ← y`.
    BlockCommit,
    /// `Σ_s B[s, d]·X[s] + C[d]·y` for every hyper-connection stream `d`,
    /// with `B` and `C` the output coefficients of the sublayer's own mix
    /// site ([`HyperConnectionMixing`]).
    Scatter,
    /// `residual + RMS(y)·w`.
    PostNorm(RmsNorm),
    /// `(residual + RMS(y)·w) · layer_scale`, scaling the whole stream.
    ScaledPostNorm {
        norm: RmsNorm,
        /// `[1]`.
        layer_scale: WeightDescriptor,
    },
    /// Per-channel spherical gated post-norm residual:
    /// `sigmoid(scale) · RMS(y)·w + sqrt(1 - sigmoid(scale)^2) · residual`.
    GatedPostNorm {
        norm: RmsNorm,
        /// `[hidden]`.
        residual_scale: WeightDescriptor,
    },
}

/// The operator of one sublayer, each carrying its geometry and weights.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Operator {
    Attention(Box<Attention>),
    GatedDelta(Box<GatedDelta>),
    ShortConv(Box<ShortConv>),
    StateSpace(Box<StateSpace>),
    DenseFfn(Box<DenseFfn>),
    RoutedFfn(Box<RoutedFfn>),
    PerLayerInput(Box<PerLayerInput>),
    /// Hashed n-gram rows gated into hyper-connection streams. The main
    /// decoder's n-gram input runs (`Decoder::deferred_forms` filters it
    /// out); in a draft head it is still deferred (§9).
    NGramInput(Box<NGramInput>),
    /// Independent branches over the same residual input whose outputs sum.
    Parallel(Vec<Branch>),
}

impl Operator {
    /// Stable operator name, for diagnostics and typed rejections.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Attention(_) => "attention",
            Self::GatedDelta(_) => "gated delta",
            Self::ShortConv(_) => "short convolution",
            Self::StateSpace(_) => "state space",
            Self::DenseFfn(_) => "dense feed-forward",
            Self::RoutedFfn(_) => "routed feed-forward",
            Self::PerLayerInput(_) => "per-layer input",
            Self::NGramInput(_) => "n-gram input",
            Self::Parallel(_) => "parallel branches",
        }
    }
}

/// One branch of a [`Operator::Parallel`] sublayer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Branch {
    pub input: InputNorm,
    pub op: Operator,
    pub output: BranchOutput,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum BranchOutput {
    Plain,
    Norm(RmsNorm),
}

// --- attention ---------------------------------------------------------------

/// Learned relative-position attention bias (NoPE relative bias):
///
/// ```text
/// r     = rel_clip(query_proj · x_q)               ([heads, d_rel])
/// table = r · bias_projᵀ                           ([heads, extent])
/// ```
///
/// Query head `h` at position `pos_q` adds `table[h, d]` to the attention
/// logit of key at `pos_k` for distance `d = pos_q − pos_k < extent` (and `0`
/// for `d ≥ extent`). When [`LogScale`] is present, `r` is scaled by
/// `τ(pos_q)` before `bias_proj`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RelativeBias {
    pub d_rel: u64,
    pub extent: u64,
    /// `[heads·d_rel, hidden]`.
    pub query_proj: WeightDescriptor,
    /// Per-head normalization or L2 clipping over `d_rel`.
    pub rel_clip: HeadNorm,
    /// `[extent, d_rel]`.
    pub bias_proj: WeightDescriptor,
}

/// Position-dependent logarithmic attention scaling applied to queries (and
/// relative-bias queries when present):
/// `τ(pos) = 1 + alpha · ln(max(1, (pos + 1) / floor))`.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct LogScale {
    pub floor: u64,
    pub alpha: f64,
}

/// Per-head attention sink logits: query head `h`'s softmax gains one sink
/// logit `s[h]` (compared with the scaled scores) whose value is zero, so its
/// output is `Σ e^{s_k}·v_k / (e^{s[h]} + Σ e^{s_k}) = σ(LSE − s[h]) · softmax(s)·v`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AttentionSinks {
    None,
    /// Static per-head sink logits `[heads]`.
    Static(WeightDescriptor),
    /// Per-token per-head sink logits `weight · x_q`, `[heads, hidden]`,
    /// folded via post-attention LSE.
    Dynamic(WeightDescriptor),
}

/// Softmax attention over history spans. `W` is the head width of the
/// queries the softmax reads, of keys and of values alike; with absorbed
/// query keys ([`QueryKeys::Absorbed`]) the query projection's heads have
/// their own width.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Attention {
    pub heads: u64,
    pub kv_heads: u64,
    pub width: u64,
    pub query: QueryProjection,
    pub query_keys: QueryKeys,
    pub gate: AttentionGate,
    pub query_norm: HeadNorm,
    /// The history sources one softmax reads, never empty. The first is the
    /// one this layer's fresh rows join: a projected source (its own or a
    /// shared one). Every later source is read as an index list into its
    /// rows: key `o` of the softmax is row `o` of source 0's visible rows,
    /// then the selected rows of each later source in source order.
    pub history: Vec<HistorySource>,
    pub rotary: Rotary,
    /// Optional learned relative-position bias table (NoPE relative bias).
    #[serde(default)]
    pub relative_bias: Option<RelativeBias>,
    /// Optional position-dependent logarithmic scaling on queries (and
    /// relative-bias queries).
    #[serde(default)]
    pub log_scale: Option<LogScale>,
    /// Multiplier on `q·k` before the softmax, the same for every source.
    pub scale: f64,
    /// Whether media rows of one span see each other.
    pub media_rows: MediaRowAttention,
    /// Per-head attention sinks (none, static, or per-token dynamic).
    pub sinks: AttentionSinks,
    pub output: OutputProjection,
}

/// The projection of the normed input `x` to the query heads (and, when the
/// gate is interleaved, their gate rows): `Q` rows, `heads·W`, or `2·heads·W`
/// when the gate is interleaved with each head's query rows, or
/// `heads·width` before an absorption ([`QueryKeys`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum QueryProjection {
    /// `[Q, hidden]`.
    Full(WeightDescriptor),
    /// `qr = RMS(down·x)·norm`, then `up·qr`: `down` `[rank, hidden]`, `norm`
    /// `[rank]`, `up` `[Q, rank]`. The normalized `qr` row is an
    /// intermediate a later stage may read.
    LowRank {
        down: WeightDescriptor,
        norm: RmsNorm,
        up: WeightDescriptor,
    },
}

/// How each projected query head meets the keys: directly, or through its
/// own projection into the keys' space, the query-side twin of a grouped
/// output ([`OutputProjection::GroupedLowRank`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum QueryKeys {
    /// The query projection yields `heads·W` rows (with an interleaved gate,
    /// `2·heads·W`): each head is the `W`-wide query the softmax reads.
    Direct,
    /// The query projection yields `heads·width` rows; head `h`'s query is
    /// `q'_h = weight[h·W .. (h+1)·W] · q_h`, `weight` `[heads·W, width]`,
    /// accumulated in F32 at run time. Each history row is one latent `c`
    /// every head reads as its key and value through its own projections
    /// (`k_h = W_UK_h c`, `v_h = W_UV_h c`): `weight`'s block `h` is
    /// `W_UK_hᵀ`, so `q_h · k_h = q'_h · c`, and `W_UV_h` is a grouped
    /// output's block `h` (multi-head latent attention, absorbed).
    ///
    /// The rows are the layer's own projected key rows, stored as their
    /// values ([`ValueSource::StoredKey`]), one key head, with neither a
    /// rotary nor a query norm. A rotary part (partial-RoPE latent
    /// attention) would follow the latent in each row and keep its own
    /// query columns after each head's `q'_h`.
    Absorbed { weight: WeightDescriptor, width: u64 },
}

/// The columns of each of a grouped low-rank output's `groups` runs over
/// its `head_rows` (`heads·W`) attended columns
/// ([`OutputProjection::GroupedLowRank`]), or the refusal of a grouping
/// that doesn't split them evenly.
pub fn grouped_output_columns(head_rows: u64, groups: u64) -> Result<u64, DefinitionError> {
    if groups == 0 || !head_rows.is_multiple_of(groups) {
        return Err(DefinitionError::new("invalid grouped attention output"));
    }
    Ok(head_rows / groups)
}

/// The projection of the `heads·W` attended (and gated) row back to the
/// hidden width.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum OutputProjection {
    /// `[hidden, heads·W]`.
    Full(WeightDescriptor),
    /// The attended row splits into `groups` consecutive runs of
    /// `heads·W / groups` columns; run `g` projects through its own block
    /// `a[g·rank .. (g+1)·rank]` of `a` `[groups·rank, heads·W / groups]`
    /// (block-diagonal), and the `groups·rank` row through `b`
    /// `[hidden, groups·rank]`.
    GroupedLowRank {
        groups: u64,
        rank: u64,
        a: WeightDescriptor,
        b: WeightDescriptor,
    },
}

/// A rotation of each query head's attended row, before the gate and the
/// output projection, by its rotary table at the row's own coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OutputRotary {
    None,
    /// The inverse rotation (negated angles) of the one applied to queries
    /// and keys, in the table's layout.
    Inverse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GateFunction {
    Sigmoid,
    Softplus,
    Silu,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GateGranularity {
    /// One gate value per attention output element.
    Element,
    /// One gate value per head, broadcast over its width.
    Head,
}

/// Multiplicative gate on the attention output before the output projection.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum AttentionGate {
    None,
    /// Per-element gate rows follow each head's query rows in `query`.
    Interleaved {
        function: GateFunction,
    },
    /// Gate from its own projection: `[heads·W, hidden]` per element, or
    /// `[heads, hidden]` per head.
    Separate {
        weight: WeightDescriptor,
        function: GateFunction,
        granularity: GateGranularity,
    },
}

/// Per-head normalization over the head width with one shared weight.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HeadNorm {
    /// No normalization (unit RMS is not the identity).
    None,
    Rms(RmsNorm),
    /// Optional per-head per-channel `scale` (`[heads, width]`), followed by
    /// per-head L2 norm clipping:
    /// `x' = x · min(1, threshold / (||x||_2 + epsilon))`.
    L2Clip {
        threshold: f64,
        epsilon: f64,
        scale: Option<WeightDescriptor>,
    },
}

/// Unweighted per-head normalization of values before they are stored.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum ValueNorm {
    None,
    RmsUnweighted(UnweightedRms),
}

/// One source of rows an attention softmax reads, and which of them a query
/// reads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct HistorySource {
    pub rows: HistoryRows,
    pub reads: HistoryReads,
}

impl HistorySource {
    /// Every visible row of `rows`.
    pub fn visible(rows: HistoryRows) -> Self {
        Self {
            rows,
            reads: HistoryReads::Visible,
        }
    }
}

/// Where a source's rows come from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HistoryRows {
    /// The layer produces and stores the rows itself.
    Own(RowProducer),
    /// The layer stores nothing for this source and reads source `part` of
    /// an earlier attention sublayer `source` (a target's, for a head
    /// reading target history), which owns it, with equal row geometry and
    /// key rotary ([`Rotary::of_keys`]).
    Shared { source: SublayerIndex, part: u64 },
}

/// How a source's rows are made from the layer's normed input `x`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RowProducer {
    /// One row of `kv_heads` keys (and values) per token.
    Projected(ProjectedRows),
    /// One row of one `W`-wide head per `rate` tokens, read as both key and
    /// value.
    Pooled(PooledRows),
}

impl RowProducer {
    /// The domain of the rows it produces.
    pub fn domain(&self) -> HistoryDomain {
        match self {
            Self::Projected(rows) => rows.domain.into(),
            Self::Pooled(rows) => HistoryDomain::Block { rate: rows.rate },
        }
    }
}

impl Attention {
    /// The source this layer's fresh rows join: its first.
    pub fn fresh(&self) -> &HistorySource {
        &self.history[0]
    }
}

/// Per-token keys and values: key `rotary(key_norm(key_conv(key·x)))`, then
/// `rounding`; the value by `value` (optionally through `value_conv` and
/// `value_norm`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ProjectedRows {
    /// `[kv_heads·W, hidden]`.
    pub key: WeightDescriptor,
    pub value: ValueSource,
    /// Optional causal short convolution applied to projected keys before
    /// `key_norm`.
    #[serde(default)]
    pub key_conv: Option<CausalShortConv>,
    /// Optional causal short convolution applied to projected values before
    /// `value_norm`.
    #[serde(default)]
    pub value_conv: Option<CausalShortConv>,
    pub key_norm: HeadNorm,
    pub value_norm: ValueNorm,
    pub domain: TokenDomain,
    /// The trained rounding of each stored row, after norm and rotary:
    /// the row attention reads, fresh or from history.
    pub rounding: RowRounding,
}

/// The token-rate domains a projected source keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TokenDomain {
    /// One row per token for the whole context.
    Token,
    /// One row per token, keeping only the last `tokens` rows.
    Window { tokens: u64 },
}

impl From<TokenDomain> for HistoryDomain {
    fn from(domain: TokenDomain) -> Self {
        match domain {
            TokenDomain::Token => Self::Token,
            TokenDomain::Window { tokens } => Self::Window { tokens },
        }
    }
}

/// One row per complete group of `rate` tokens, `[t·rate, (t+1)·rate)`:
///
/// ```text
/// u_i     = token_norm(projection·x_i)           (F32, per token i of the group)
/// pooled  = pool(u)                              (per channel)
/// latent  = pooled_norm(pooled)
/// row     = rounding(rotary(latent, coordinates(first token of the group)))
/// ```
///
/// with the one norm `norm` places ([`PoolNorm`]) and the other the
/// identity. The rotary is the reading attention's key rotary in its layout
/// over `W`. A group's row exists once its last token has been seen, so a
/// query at `t` reads rows `b < (t + 1) / rate`. The tokens of the
/// incomplete group are producer state: their F32 projections (and gate
/// scores) in a `Window(rate − 1)` domain, which rollback, fork and
/// checkpoints treat as any window.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PooledRows {
    pub rate: u64,
    /// `[W, hidden]`.
    pub projection: WeightDescriptor,
    pub pool: Pool,
    pub norm: PoolNorm,
    pub rounding: RowRounding,
}

/// Where a pooled source's norm sits, and its kind.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum PoolNorm {
    /// On the pooled row: `RMS(pooled)·weight`, `weight` `[W]` (DeepSeek
    /// V4.1, Qwen4exp).
    Pooled(RmsNorm),
    /// On each token's projection before pooling:
    /// `(u − mean(u)) · rsqrt(var(u) + epsilon) · norm.weight + bias`,
    /// `norm.weight` and `bias` `[W]` (GLM-5.3-Flash's indexer keys).
    Token {
        norm: LayerNorm,
        bias: WeightDescriptor,
    },
}

/// How a group's per-token projections become one row, per channel `d`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Pool {
    /// `rate == 1`: the token's projection itself.
    Identity,
    /// `rate >= 2`: `Σ_i u_i[d] / rate`.
    Mean,
    /// `rate >= 2`: `Σ_i softmax_i(g_i[d])·u_i[d]`, with
    /// `g_i = gate·x_i (+ position[i])` (`gate` `[W, hidden]`, F32), `i` the
    /// token's place in its group, and the softmax over the group's tokens.
    /// `position` `[rate, W]` is an additive per-place gate term
    /// (GLM-5.3-Flash's `ape`).
    SoftmaxGated {
        gate: WeightDescriptor,
        position: Option<WeightDescriptor>,
    },
}

/// A trained rounding of a row's values, part of the model's numerics: the
/// row is computed, then rounded, and every reader sees the rounded values.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RowRounding {
    None,
    Block(BlockRounding),
}

/// Each run of `block` consecutive values `x` is rounded to
/// `element(clamp(x / s, ±m)) · s`, `element` rounding to the nearest code,
/// ties to even, `m` the element's largest finite value, with one scale per
/// run, computed in F32 from `a = max(max|x|, amax_floor)`:
/// - [`BlockScale::Ue8m0`]: `s = 2^ceil(log2(a · f32(1/m)))`;
/// - [`BlockScale::E4M3`]: `s = e4m3(a / m)`, to the nearest code.
///
/// `amax_floor` is the model's own (it keeps an all-zero run's scale
/// finite and nonzero: validation refuses a floor whose scale rounds to
/// zero). Every value it yields is exact in BF16.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct BlockRounding {
    pub element: BlockElement,
    pub block: u64,
    pub scale: BlockScale,
    pub amax_floor: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockElement {
    /// FP8 E4M3 (`m = 448`).
    E4M3,
    /// FP4 E2M1 (`m = 6`).
    E2M1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BlockScale {
    /// A power of two.
    Ue8m0,
    /// An FP8 E4M3 value.
    E4M3,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ValueSource {
    /// `[kv_heads·W, hidden]`.
    Projected(WeightDescriptor),
    /// Values are the raw key projection, before key norm and rotary.
    RawKey,
    /// Values are the stored key row, after key norm and rotary: the history
    /// holds one plane, read as both. Takes no value norm.
    StoredKey,
}

/// The set of token rows a layer's history keeps (plan §3.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum HistoryDomain {
    /// One row per token for the whole context.
    Token,
    /// One row per token, keeping only the last `tokens` rows.
    Window { tokens: u64 },
    /// One row per `rate` tokens, committed at block boundaries: a pooled
    /// source's rows, and the keys of an indexer over them.
    Block { rate: u64 },
}

/// Which rows of a source a query reads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HistoryReads {
    /// Every visible row of the source.
    Visible,
    /// The rows a selection picks.
    Selected(Selection),
}

/// Where a selected read's picks come from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Selection {
    /// The layer's own indexer.
    Own(Box<Indexer>),
    /// The picks of source `part`'s own indexer in the earlier attention
    /// sublayer `source`, over the same rows (the latest index source a
    /// Reuse layer follows): read by reference, computed once.
    Reuse { source: SublayerIndex, part: u64 },
}

/// Scores the units of a source's rows and selects the best, in F32:
///
/// ```text
/// q[h]    = rounding(rotary(norm(query·input)[h], coordinates(t)))
/// K[u]    = the keys' row u                               (one per unit)
/// s[t, u] = scale · Σ_h relu(q[h] · K[u]) · w[h]
/// ```
///
/// with `w[h] = 1` ([`HeadWeights::Uniform`]) or `(weight·x)[h]`. The
/// rotary is the attention's own, in its layout over each `width`.
///
/// A unit is the run of the read source's rows one key covers: key `u`
/// covers rows `[u·n, (u + 1)·n)`, `n` the keys' rate over the source's
/// (a pooled key over a token source: its group of tokens; a key per row
/// of a pooled source: that row). A row at `t` has `c` complete units.
/// While `c <= top` it reads every visible row of the source; past it, the
/// rows of its `top` best-scoring complete units (ties select the lower
/// unit) and the visible rows no complete unit covers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Indexer {
    pub heads: u64,
    pub width: u64,
    pub query: IndexerQuery,
    pub keys: IndexerKeys,
    pub head_weights: HeadWeights,
    /// Multiplier on the summed head scores.
    pub scale: f64,
    pub top: u64,
    pub candidates: Candidates,
}

/// Which complete units of its row an indexer scores: a two-level top-k,
/// whose first level one layer produces and later layers restrict to.
///
/// A pool of `blocks` blocks of `block_units` consecutive units, per row of
/// `c` complete units: block `b` holds the units `[b·block_units,
/// (b + 1)·block_units)` below `c` and scores the largest of their scores;
/// the row's newest block (the one holding unit `c − 1`) scores `+inf`; the
/// pool is the `blocks` best blocks, ties to the lower block. A restricted
/// row scores every unit outside the pool `−inf`, then takes its `top` best
/// units as any row does (ties to the lower unit), so a pool holding fewer
/// than `min(top, c)` units adds the lowest units outside it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Candidates {
    /// Every complete unit.
    All,
    /// Every complete unit, and the indexer's scores make the pool that later
    /// indexers over the same rows restrict to.
    Produce { blocks: u64, block_units: u64 },
    /// The units of the pool produced by source `part`'s indexer in the
    /// earlier attention sublayer `source`, over the same rows.
    Restrict { source: SublayerIndex, part: u64 },
}

/// The indexer's query heads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct IndexerQuery {
    pub input: IndexerInput,
    /// Optional centered LayerNorm (weight + bias) applied to the indexer
    /// query input before `projection` (`[input_width]`, Mistral 5).
    #[serde(default)]
    pub pre_norm: Option<crate::CenteredNorm>,
    /// `[heads·width, input width]`.
    pub projection: WeightDescriptor,
    /// Per head, over `width`.
    pub norm: HeadNorm,
    pub rounding: RowRounding,
}

/// The row an indexer's query projects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IndexerInput {
    /// The layer's normed input `x` (`hidden` wide).
    Hidden,
    /// The attention's normalized low-rank query row `qr`
    /// ([`QueryProjection::LowRank`], `rank` wide).
    QueryRank,
}

/// The rows an indexer scores, one per unit.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum IndexerKeys {
    /// Its own pooled rows of `x`, one head `width` wide, over a token
    /// source.
    Pooled(PooledRows),
    /// Per row of the read source (a pooled one, which this layer owns):
    /// `rounding(rotary(RMS(projection·latent)·norm, coordinates(first token
    /// of the row)))`, `latent` the source's row before its rotary and
    /// rounding. `projection` `[width, W]`, `norm` `[width]`.
    Latent {
        projection: WeightDescriptor,
        norm: RmsNorm,
        rounding: RowRounding,
    },
    /// The keys of source `part`'s own indexer in the earlier attention
    /// sublayer `source`, which owns the rows this source reads (its
    /// [`IndexerKeys::Latent`] keys): read by reference, computed once. The
    /// layer projects its own query and head weights.
    Shared { source: SublayerIndex, part: u64 },
}

/// The per-head weights of an indexer's summed scores.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum HeadWeights {
    /// Every head weighs 1.
    Uniform,
    /// `w = weight·x`, `weight` `[heads, hidden]`.
    Projected(WeightDescriptor),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum MediaRowAttention {
    Causal,
    /// Media rows of one span attend to every row of that span.
    Bidirectional,
}

/// Rotary position embedding of queries and keys.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Rotary {
    /// No rotary embedding (NoPE).
    None,
    /// Partial rotary embedding with pair axes selected by a repeating
    /// pattern over the input coordinates.
    Interleaved {
        width: u64,
        base: f64,
        sections: Vec<u64>,
        axis_pattern: Vec<u8>,
    },
    /// Pair `p` rotates its two dimensions (by `layout`) by
    /// `position·frequency_p` scaled by `amplitude_p`; the other `W − 2P`
    /// dimensions pass through.
    Table {
        pairs: Vec<RotaryPair>,
        layout: RotaryLayout,
        /// A stored tensor the frequencies were derived from, which the
        /// importer checks at load.
        divisors: Option<RotaryDivisors>,
        output: OutputRotary,
    },
}

impl Rotary {
    /// The rotary as it rotates queries and keys, without what it does to
    /// the attended row: what a layer's stored history rows depend on.
    pub fn of_keys(&self) -> Self {
        match self {
            Self::Table { pairs, layout, divisors, output: _ } => Self::Table {
                pairs: pairs.clone(),
                layout: *layout,
                divisors: divisors.clone(),
                output: OutputRotary::None,
            },
            Self::None | Self::Interleaved { .. } => self.clone(),
        }
    }
}

/// Which dimensions of a `W`-wide head a rotary table's `P` pairs rotate:
/// the rotated `2P` dimensions are the head's first (`Leading`) or last
/// (`Trailing`) `2P`, and within them pair `p` is `(p, p + P)` (`HalfSplit`)
/// or `(2p, 2p + 1)` (`Adjacent`). The layout is the checkpoint's own, kept in
/// the kernels: permuting weight rows at import would move dimensions across
/// a stored row's rounding blocks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RotaryLayout {
    pub pairs: RotaryPairing,
    pub placement: RotaryPlacement,
}

impl RotaryLayout {
    /// Pairs `(p, p + P)` over the first `2P` dimensions.
    pub const HALF_SPLIT_LEADING: Self = Self {
        pairs: RotaryPairing::HalfSplit,
        placement: RotaryPlacement::Leading,
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RotaryPairing {
    HalfSplit,
    Adjacent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RotaryPlacement {
    Leading,
    Trailing,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct RotaryPair {
    pub frequency: f64,
    pub amplitude: f64,
}

/// Stored per-pair frequency divisors (`rope_freqs`, `[P]` F32): pair `p`'s
/// frequency is `bases[p] / d_p`. The family derives the table from headers
/// alone; the importer checks the stored values reproduce it at load and
/// rejects the artifact otherwise: a nonzero frequency must equal
/// `bases[p] / d_p` rounded to f32, and a zero frequency (an unrotated pair)
/// needs `bases[p] / d_p ≤ 1e-20`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RotaryDivisors {
    pub weight: WeightDescriptor,
    pub bases: Vec<f64>,
}

// --- recurrent mixers --------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RecurrentHeadMapping {
    Grouped,
    Tiled,
}

fn default_one() -> u64 {
    1
}

/// Order of output gating and RMS normalization in [`GatedDelta`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateNormOrder {
    /// `RMS(o) · norm ⊙ gate(z)` (Gated DeltaNet, Kimi Delta Attention).
    #[default]
    NormBeforeGate,
    /// `RMS(o ⊙ gate(z)) · norm` (Mamba-2 / Mistral 5 Gated DeltaProduct).
    GateBeforeNorm,
}

/// The gated delta rule over `value_heads` heads of `[value_width, width]`
/// state (Gated DeltaNet, Kimi Delta Attention, and Gated DeltaProduct).
/// Per row: `q | k | v` channels are projected, convolved (depthwise, causal,
/// `convolution_width` taps, then SiLU), `q` and each `k_p` L2-normalized per
/// head (`x / sqrt(Σx² + key_norm_epsilon)`, `q` then scaled by `width^-1/2`);
/// with `β_p = sigmoid(beta_p·x)` per head and update `p ∈ 0..householder_steps`
/// and the decay `d` (one log-decay per head or per key channel,
/// [`RecurrentDecay`]), each head's state (rows by value, columns by key)
/// decays once `S ← S·diag(d)`, runs `p = 0..householder_steps` sequential
/// rank-1 updates `S ← S + β_p (v_p − S k_p) k_pᵀ`, and outputs `S q`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GatedDelta {
    pub convolution_width: u64,
    pub key_heads: u64,
    pub value_heads: u64,
    /// Key head width (`DK`).
    pub width: u64,
    /// Value head width (`DV`); `None` means square state (`DV = width`).
    #[serde(default)]
    pub value_width: Option<u64>,
    /// Number of sequential Householder delta-rule updates per token (`P`).
    #[serde(default = "default_one")]
    pub householder_steps: u64,
    pub head_mapping: RecurrentHeadMapping,
    /// `[channels, hidden]`: `q [NK, DK]`, then `k [P, NK, DK]`, then `v [P, NV, DV]`.
    pub query_key_value: WeightDescriptor,
    /// `[channels, convolution_width]`.
    pub convolution: WeightDescriptor,
    /// `[P · value_heads, hidden]` (`P`-outer over `value_heads`).
    pub beta: WeightDescriptor,
    pub decay: RecurrentDecay,
    /// The epsilon of the q and k L2 norms.
    pub key_norm_epsilon: f64,
    /// Gated normalization of each head's output: `[DV]` shared across heads
    /// under `NormBeforeGate`, or `[value_heads · DV]` per-head under
    /// `GateBeforeNorm`.
    pub norm: RmsNorm,
    #[serde(default)]
    pub gate_norm_order: GateNormOrder,
    pub output_gate: RecurrentGate,
    /// `[hidden, value_heads · DV]`.
    pub output: WeightDescriptor,
}

impl GatedDelta {
    /// Value head width (`DV`), defaulting to `width` for square states.
    pub fn value_width(&self) -> u64 {
        self.value_width.unwrap_or(self.width)
    }

    /// Whether this layer uses the multi-step / rectangular / gate-before-norm
    /// Gated DeltaProduct form (`delta_product_*` kernels).
    pub fn is_delta_product(&self) -> bool {
        self.householder_steps > 1
            || self.value_width.is_some_and(|dv| dv != self.width)
            || self.gate_norm_order == GateNormOrder::GateBeforeNorm
    }

    /// Convolved channels: `q [NK, DK]`, `k [P, NK, DK]`, `v [P, NV, DV]`.
    pub fn channels(&self) -> Result<u64, DefinitionError> {
        let p = self.householder_steps;
        let qk = p
            .checked_add(1)
            .and_then(|count| count.checked_mul(self.key_heads))
            .and_then(|count| count.checked_mul(self.width));
        let v = p
            .checked_mul(self.value_heads)
            .and_then(|count| count.checked_mul(self.value_width()));
        qk.zip(v)
            .and_then(|(qk, v)| qk.checked_add(v))
            .ok_or_else(|| DefinitionError::new("gated delta dimensions overflow"))
    }

    /// Log-decays per value head and row: one, or one per key channel.
    pub fn decay_width(&self) -> u64 {
        match self.decay {
            RecurrentDecay::PerHead { .. } => 1,
            RecurrentDecay::PerChannel { .. } => self.width,
        }
    }
}

/// `up·(down·x)`: `down` `[rank, input]`, `up` `[output, rank]`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LowRank {
    pub down: WeightDescriptor,
    pub up: WeightDescriptor,
}

/// A gated delta rule's decay, as its natural log `log d ≤ 0`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RecurrentDecay {
    /// One per head (Gated DeltaNet / Gated DeltaProduct):
    /// `log d_h = max(decay[h]·softplus(alpha·x + time_bias[h]), decay_min)`,
    /// `alpha` `[value_heads, hidden]`, `time_bias` and `decay` (`−exp(A_log)`)
    /// `[value_heads]`.
    PerHead {
        alpha: WeightDescriptor,
        time_bias: WeightDescriptor,
        decay: WeightDescriptor,
        /// Optional lower clamp on log-decay (`None` = unclamped; Flash = `-20.0`).
        #[serde(default)]
        decay_min: Option<f64>,
    },
    /// One per key channel of each head (Kimi Delta Attention):
    /// `log d_{h,c} = gate(−decay[h]·(projection·x + bias)_{h,c})`,
    /// `projection` `[value_heads·W]` rows, `bias` `[value_heads·W]`, `decay`
    /// (`−exp(A_log)`) `[value_heads]`.
    PerChannel {
        projection: LowRank,
        bias: WeightDescriptor,
        decay: WeightDescriptor,
        gate: DecayGate,
    },
}

/// The map from a per-channel decay's scaled input to its log-decay.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum DecayGate {
    /// `lower·sigmoid(z)`, `lower < 0`: each step's log-decay is in
    /// `(lower, 0)`.
    BoundedSigmoid { lower: f64 },
}

/// The gate of a gated delta rule's normalized output: `function` of the
/// `[value_heads·W]` row `projection` makes of `x`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RecurrentGate {
    pub projection: GateProjection,
    pub function: GateFunction,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum GateProjection {
    /// `[value_heads·W, hidden]`.
    Full(WeightDescriptor),
    LowRank(LowRank),
}

/// Gated short convolution (LFM2): `y = C ⊙ conv(B ⊙ X)` with a depthwise
/// causal convolution and no bias or activation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShortConv {
    pub channels: u64,
    /// Taps, the current row included.
    pub width: u64,
    /// `B`, `[channels, hidden]`.
    pub input_gate: WeightDescriptor,
    /// `X`, `[channels, hidden]`.
    pub value: WeightDescriptor,
    /// `C`, `[channels, hidden]`.
    pub output_gate: WeightDescriptor,
    /// `[channels, width]`.
    pub convolution: WeightDescriptor,
    /// `[hidden, channels]`.
    pub output: WeightDescriptor,
}

/// Mamba-2 selective state space.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StateSpace {
    pub heads: u64,
    pub head_width: u64,
    pub state: u64,
    pub groups: u64,
    pub convolution_width: u64,
    /// The input projection, `[inner + channels + heads, hidden]`, rows
    /// `z (inner) | x (inner) | B (groups·state) | C (groups·state) | dt
    /// (heads)`: the gate, the convolved channels and the time step. Head
    /// `h`'s rows are `h·head_width + p`, group `g`'s `g·state + n`. The
    /// state-space kernels consume the projected row whole.
    pub projection: WeightDescriptor,
    /// `[channels, convolution_width]`.
    pub convolution: WeightDescriptor,
    /// `[channels]`.
    pub convolution_bias: WeightDescriptor,
    /// `[heads]`.
    pub time_bias: WeightDescriptor,
    pub decay: WeightDescriptor,
    pub skip: WeightDescriptor,
    /// Normalization after the SiLU(z) gate, over groups of `norm_group`
    /// contiguous channels, `[heads·head_width]`.
    pub norm: RmsNorm,
    pub norm_group: u64,
    /// `[hidden, heads·head_width]`.
    pub output: WeightDescriptor,
}

impl StateSpace {
    pub fn inner(&self) -> Result<u64, DefinitionError> {
        checked_product(&[self.heads, self.head_width])
    }

    /// Convolved channels: `x`, then `B` and `C` of every group.
    pub fn channels(&self) -> Result<u64, DefinitionError> {
        checked_product(&[2, self.groups, self.state])?
            .checked_add(self.inner()?)
            .ok_or_else(|| DefinitionError::new("state space dimensions overflow"))
    }

    /// Rows of the input projection: `z`, the convolved channels and `dt`.
    pub fn projection_rows(&self) -> Result<u64, DefinitionError> {
        self.inner()?
            .checked_add(self.channels()?)
            .and_then(|rows| rows.checked_add(self.heads))
            .ok_or_else(|| DefinitionError::new("state space dimensions overflow"))
    }
}

// --- feed-forward --------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ActivationFunction {
    Silu,
    GeluTanh,
    ReluSquared,
}

/// A positive, finite-at-F32 bound scalar for gated feed-forward expansions,
/// by construction; a definition carrying any other value does not
/// deserialize. Equal by bits, which is equality for these values.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(try_from = "f64", into = "f64")]
pub struct GluCap(f64);

impl GluCap {
    pub fn new(limit: f64) -> Result<Self, DefinitionError> {
        let word = limit as f32;
        if word > 0.0 && word.is_finite() {
            Ok(Self(limit))
        } else {
            Err(DefinitionError::new(format!("invalid expansion limit {limit}")))
        }
    }

    pub fn bits_f32(self) -> u64 {
        u64::from((self.0 as f32).to_bits())
    }

    /// Top 16 bits of the F32 representation (BF16 bit pattern).
    pub fn bf16_bits(self) -> u16 {
        ((self.0 as f32).to_bits() >> 16) as u16
    }
}

impl TryFrom<f64> for GluCap {
    type Error = DefinitionError;

    fn try_from(limit: f64) -> Result<Self, DefinitionError> {
        Self::new(limit)
    }
}

impl From<GluCap> for f64 {
    fn from(limit: GluCap) -> f64 {
        limit.0
    }
}

impl PartialEq for GluCap {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for GluCap {}

impl std::hash::Hash for GluCap {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

/// A bound on a gated feed-forward expansion's gate and up projections:
/// positive and finite at F32 by construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GluLimit {
    /// Hard clamp `L` (DeepSeek V4.1's `swiglu_limit`):
    /// `act(min(g, L)) ⊙ clamp(u, -L, L)` (gate above only, up on both sides).
    Clamp(GluCap),
    /// Smooth tanh softcap (Inkling 2's SITU, with `ActivationFunction::Silu`):
    /// `(gate_cap · tanh(g / gate_cap)) · σ(g) · (up_cap · tanh(u / up_cap))`,
    /// where `σ(g)` is evaluated on the uncapped gate `g`.
    Softcap {
        gate_cap: GluCap,
        up_cap: GluCap,
    },
}

impl GluLimit {
    /// Construct a hard clamp [`Self::Clamp`].
    pub fn new(limit: f64) -> Result<Self, DefinitionError> {
        Ok(Self::Clamp(GluCap::new(limit)?))
    }

    /// Construct a smooth tanh softcap [`Self::Softcap`] (SITU).
    pub fn softcap(gate_cap: f64, up_cap: f64) -> Result<Self, DefinitionError> {
        Ok(Self::Softcap {
            gate_cap: GluCap::new(gate_cap)?,
            up_cap: GluCap::new(up_cap)?,
        })
    }

    /// The static `LB` of the kernels' clamped gated expansions
    /// (`functions.seismic`'s `glu`): the bits of `L` at F32 for
    /// [`Self::Clamp`], or `0` for none or [`Self::Softcap`].
    pub fn word(limit: Option<Self>) -> u64 {
        match limit {
            Some(Self::Clamp(cap)) => cap.bits_f32(),
            None | Some(Self::Softcap { .. }) => 0,
        }
    }

    /// The `(gate_cap, up_cap)` F32 bit words for [`Self::Softcap`], or `None`.
    pub fn softcap_words(limit: Option<Self>) -> Option<(u64, u64)> {
        match limit {
            Some(Self::Softcap { gate_cap, up_cap }) => Some((gate_cap.bits_f32(), up_cap.bits_f32())),
            None | Some(Self::Clamp(_)) => None,
        }
    }
}

/// The expanding half of a feed-forward. A stored fused gate‖up tensor is
/// split into `gate` and `up` by import row ranges.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum FeedForwardUp {
    /// `act(gate·x) ⊙ (up·x)`, optionally bounded by [`GluLimit`] (hard
    /// clamp or SITU tanh softcap).
    Gated {
        activation: ActivationFunction,
        limit: Option<GluLimit>,
        gate: WeightDescriptor,
        up: WeightDescriptor,
    },
    /// `act(up·x)`, optionally pre-clamped by `cap · tanh(x / cap)` when
    /// `limit` is present (Mistral 5 clamped ReLU² with `cap = 16`).
    Plain {
        activation: ActivationFunction,
        #[serde(default)]
        limit: Option<GluCap>,
        up: WeightDescriptor,
    },
}

impl FeedForwardUp {
    pub fn activation(&self) -> ActivationFunction {
        match self {
            Self::Gated { activation, .. } | Self::Plain { activation, .. } => *activation,
        }
    }

    pub fn up(&self) -> &WeightDescriptor {
        match self {
            Self::Gated { up, .. } | Self::Plain { up, .. } => up,
        }
    }

    pub fn gate(&self) -> Option<&WeightDescriptor> {
        match self {
            Self::Gated { gate, .. } => Some(gate),
            Self::Plain { .. } => None,
        }
    }

    /// The gated expansion's clamp (`Gated`'s `limit`); an up-only one has
    /// none.
    pub fn limit(&self) -> Option<GluLimit> {
        match self {
            Self::Gated { limit, .. } => *limit,
            Self::Plain { .. } => None,
        }
    }

    /// The plain expansion's tanh softcap (`Plain`'s `limit`); a gated one has
    /// none.
    pub fn plain_limit(&self) -> Option<GluCap> {
        match self {
            Self::Plain { limit, .. } => *limit,
            Self::Gated { .. } => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct DenseFfn {
    pub intermediate: u64,
    /// `[intermediate, hidden]` each.
    pub up: FeedForwardUp,
    /// `[hidden, intermediate]`.
    pub down: WeightDescriptor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScoreFunction {
    Softmax,
    Sigmoid,
    /// `sqrt(softplus(logit))`, in F32.
    SqrtSoftplus,
}

/// Space in which a selection-only router bias is added before top-k ranking.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouterBiasSpace {
    /// Rank on `score(logit) + bias` (DeepSeek, NemoChonk Nano).
    #[default]
    Score,
    /// Rank on `logit + bias`, while combine weights remain `score(logit)`
    /// (NemoChonk Flash).
    Logit,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum ExpertSelection {
    /// The `selected` highest scores, ranked on `score + bias` (or
    /// `logit + bias` when `bias_space == Logit`) when a selection-only bias
    /// (`[experts]`) is present.
    TopK {
        bias: Option<WeightDescriptor>,
        #[serde(default)]
        bias_space: RouterBiasSpace,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum RouterInput {
    /// The routed operator's own normalized input.
    Operator,
    /// Its own normalization of the sublayer's raw residual input, `[hidden]`.
    Residual(RmsNorm),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Router {
    /// `[experts, hidden]`.
    pub weight: WeightDescriptor,
    pub input: RouterInput,
    pub score: ScoreFunction,
    pub selection: ExpertSelection,
    /// The selection-only bias (`[experts]`) media rows rank on in place of
    /// the selection's own (DeepSeek V4.1's `bias_vl`); text rows never
    /// read it.
    pub media_bias: Option<WeightDescriptor>,
    /// How the selected (unbiased) scores become combine weights, as the
    /// model definition states it.
    pub normalization: RouteNormalization,
    /// Multiplier on the final combine weights.
    pub scale: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum RouteNormalization {
    /// The selected scores as they are.
    None,
    /// Divided by their sum.
    Sum,
    /// Divided by `sum + epsilon`.
    SumPlusEpsilon(f64),
    /// Divided by `max(sum, epsilon)`.
    ClampedSum(f64),
}

/// Experts that act in a narrower latent width between a down and an up
/// projection around the routed experts.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LatentExperts {
    pub width: u64,
    /// `[width, hidden]`.
    pub down: WeightDescriptor,
    /// Optional RMSNorm applied to the weighted expert sum in latent space
    /// before `up` (`[width]`, Mistral 5).
    #[serde(default)]
    pub norm: Option<RmsNorm>,
    /// `[hidden, width]`.
    pub up: WeightDescriptor,
}

/// Alternate pre-mixer input path for a routed feed-forward's router and
/// routed experts (Mistral 5 shortcut MoE): reads the block's residual state
/// before the preceding mixer sublayer runs. Under static hyper-connections,
/// `stream_read` (`[S]` F32) collapses the pre-mixer streams before `norm`;
/// under a single residual (e.g. Nano MTP), `stream_read` is `None`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ShortcutInput {
    /// `[S]` F32 under hyper-connections; `None` under a single residual.
    pub stream_read: Option<WeightDescriptor>,
    /// `[hidden]`.
    pub norm: RmsNorm,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum SharedExpertGate {
    /// Plain sum with the routed output.
    None,
    /// `sigmoid(w·x)` coefficient, `[hidden]`.
    Sigmoid(WeightDescriptor),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SharedExpert {
    pub intermediate: u64,
    pub up: FeedForwardUp,
    pub down: WeightDescriptor,
    pub gate: SharedExpertGate,
    /// Optional RMSNorm applied to the shared expert output before adding to the routed sum.
    #[serde(default)]
    pub output_norm: Option<RmsNorm>,
    /// Optional model-wide input-basis rotation active on Elastic shared-expert weights.
    #[serde(default)]
    pub input_basis: Option<InputBasis>,
}

/// Model-wide online block-256 input-basis rotation declared by `magnitude.input_basis.*`.
/// Every dense projection whose weight is stored in an Elastic/Trellis encoding rotates its
/// input activation vector with this basis before the projection, while non-Elastic weights
/// remain unrotated.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InputBasis {
    /// Block-256 randomized Walsh-Hadamard transform (`rht256`, version 1).
    Rht256 { seed: u64 },
    /// Self-inverse block-256 Walsh-Hadamard transform (`wht256`, `D = +1`, version 1).
    Wht256,
}

impl InputBasis {
    /// `(seed, layer, role)` passed to `block_fwht_256` for dense projections.
    /// Universal fixed `RHT256` (`seed = 0x52485432`) and `WHT256` (`role = 2`)
    /// are layer- and role-independent.
    pub const fn dense_fwht_args(self) -> (u64, u32, u32) {
        match self {
            Self::Rht256 { seed } => (seed, 0, 0),
            Self::Wht256 => (0, 0, 2),
        }
    }

    /// Compile-time static basis mode (`1`: universal fixed `RHT256_NEG_MASK`,
    /// `2`: pure `WHT256`) when the basis is layer- and role-independent and can
    /// be fused directly into kernel prologues; `None` for custom-seed `Rht256`.
    pub const fn static_rht_mode(self) -> Option<u64> {
        match self {
            Self::Rht256 { seed: 0x5248_5432 } => Some(1),
            Self::Wht256 => Some(2),
            Self::Rht256 { .. } => None,
        }
    }
}

/// Online input-basis rotation applied to activations entering rotated routed weights.
///
/// Row-vector convention: `R = (1/16) * D * H_256`, where `H_256 = H_2^{\otimes 8}`
/// in Sylvester order and `D` is generated deterministically via SplitMix64 over
/// `<QIBIB (seed: u64, layer: u32, role_id: u8, block_idx: u32, lane: u8)` with
/// `ROLE_UP = 0` and `ROLE_DOWN = 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RoutedInputBasis {
    /// Block-256 randomized Walsh-Hadamard transform (`rht256`, version 1).
    Rht256 { seed: u64, layer: u32 },
    /// Self-inverse block-256 Walsh-Hadamard transform (`wht256`, `D = +1`, version 1).
    Wht256,
}

impl RoutedInputBasis {
    /// Compile-time static basis mode (`1`: universal fixed `RHT256_NEG_MASK`,
    /// `2`: pure `WHT256`) when layer- and role-independent; `None` for custom-seed.
    pub const fn static_rht_mode(self) -> Option<u64> {
        match self {
            Self::Rht256 { seed: 0x5248_5432, .. } => Some(1),
            Self::Rht256 { layer, .. } if layer == u32::MAX - 1 => Some(1),
            Self::Wht256 => Some(2),
            Self::Rht256 { .. } => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct RoutedFfn {
    pub experts: u64,
    pub selected: u64,
    pub intermediate: u64,
    pub router: Router,
    /// `[experts, intermediate, expert hidden]` each, where the expert
    /// hidden width is the latent width when latent, else `hidden`.
    pub expert_up: FeedForwardUp,
    /// `[experts, expert hidden, intermediate]`.
    pub expert_down: WeightDescriptor,
    /// Per-expert output multiplier, `[experts]`.
    pub expert_scale: Option<WeightDescriptor>,
    /// Optional per-expert RMSNorm applied to each expert's down projection
    /// before routing-weight accumulation (`weight` shape `[experts, expert_hidden]`).
    #[serde(default)]
    pub expert_output_norm: Option<RmsNorm>,
    /// Optional online input-basis rotation for rotated routed expert weights.
    #[serde(default)]
    pub input_basis: Option<RoutedInputBasis>,
    pub latent: Option<LatentExperts>,
    pub shared: Option<SharedExpert>,
    /// Optional pre-mixer shortcut input path for the router and routed
    /// experts (Mistral 5 shortcut MoE; the shared expert still reads the
    /// sublayer's own post-mixer input).
    #[serde(default)]
    pub routed_input: Option<ShortcutInput>,
}

impl RoutedFfn {
    pub fn expert_hidden(&self, hidden: u64) -> u64 {
        self.latent.as_ref().map_or(hidden, |latent| latent.width)
    }
}

/// One layer's per-layer input sublayer (Gemma PLE):
/// `projection · (act(gate · x) ⊙ ple[layer])`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct PerLayerInput {
    /// Slice of the entry's per-layer table.
    pub layer: u64,
    pub width: u64,
    pub activation: ActivationFunction,
    /// `[width, hidden]`.
    pub gate: WeightDescriptor,
    /// `[hidden, width]`.
    pub projection: WeightDescriptor,
}

/// Hashed n-gram rows gated into each of `S` hyper-connection streams of
/// `H` (Qwen4's per-layer input, DeepSeek V4.1's Engram). It reads the raw
/// streams `X` and adds its `[S, H]` output to them, in F32:
///
/// ```text
/// e    = concat_h(table[row_h(t)])                        ([heads·width])
/// k[s] = RMS(key·e)[s];  q[s] = RMS(X[s])
/// g[s] = Σ_c k[s,c]·q[s,c]·w[s,c] / sqrt(H);  g = sign(g)·sqrt(max(|g|, 1e-6))
/// v[s] = sigmoid(g[s]) · (value·e)
/// y    = v                                    (no mixing)
/// y    = v + silu(conv(RMS(v)·norm))          (a convolution)
/// ```
///
/// `w` is the gate's weight (`NGramGate`). `conv` is depthwise and causal
/// over each stream channel:
/// `conv(x)[t] = Σ_j taps[j]·x[t − dilation·(kernel − 1 − j)]`, rows before
/// the sequence reading zero.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NGramInput {
    pub hash: NGramHash,
    /// Row width.
    pub width: u64,
    /// `[rows, width]`, gathered `hash.heads()` rows per position.
    pub table: WeightDescriptor,
    /// `[S·H, heads·width]`.
    pub key: WeightDescriptor,
    /// `[H, heads·width]`.
    pub value: WeightDescriptor,
    pub gate: NGramGate,
    /// The epsilon of every RMS the input takes.
    pub epsilon: f64,
    /// The convolution of the gated value, when the input mixes it.
    pub mixing: Option<NGramConvolution>,
}

/// The gate's per-column weight `w` (`[S·H]`, applied per stream).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum NGramGate {
    /// The key's and the query's RMS norm weights: `w = key·query`.
    Norms {
        key: WeightDescriptor,
        query: WeightDescriptor,
    },
    /// The product itself, stored as one weight.
    Product(WeightDescriptor),
}

/// The convolution an n-gram input mixes its gated value with.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NGramConvolution {
    /// `[S·H]`, the RMS norm weight of `v`.
    pub norm: WeightDescriptor,
    /// `[S·H, kernel]`.
    pub taps: WeightDescriptor,
    pub kernel: u64,
    pub dilation: u64,
}

/// The table rows of position `t`. A token hashes as `token_map[token]`, or
/// as itself without a map. With `c[0]` the hashed `token(t)` and `c[d]` its
/// `d`-th predecessor's, a predecessor that is missing or at or before the
/// latest `boundary` token preceding `t` reads as `fill` (a boundary at `t`
/// itself still reads its own predecessors). Order `n` (`2..=context + 1`)
/// hashes `m = XOR_{d < n} c[d]·multipliers[d]`, exact in `u64`; its
/// `heads_per_order` heads `h` read row `offsets[h] + m mod sizes[h]`.
/// Media rows hash as `media` states.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NGramHash {
    /// Predecessors read.
    pub context: u64,
    pub heads_per_order: u64,
    /// `[context + 1]`.
    pub multipliers: Vec<u64>,
    /// `[heads]` each, order-major.
    pub sizes: Vec<u64>,
    pub offsets: Vec<u64>,
    /// `[vocabulary]`: the hashed id of each raw token.
    pub token_map: Option<TokenMap>,
    /// The hashed id a missing or cut predecessor reads.
    pub fill: u64,
    /// The raw token that cuts the lookback of the positions after it.
    pub boundary: Option<u64>,
    pub media: NGramMedia,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(from = "Vec<u32>", into = "Vec<u32>")]
pub struct TokenMap(Arc<[u8]>);

impl TokenMap {
    pub fn vocabulary(&self) -> u64 {
        (self.0.len() / size_of::<u32>()) as u64
    }

    pub fn hashed(&self, token: u64) -> Option<u32> {
        let (words, _) = self.0.as_chunks();
        words.get(usize::try_from(token).ok()?).copied().map(u32::from_le_bytes)
    }

    pub fn ids(&self) -> impl Iterator<Item = u32> + '_ {
        let (words, _) = self.0.as_chunks();
        words.iter().copied().map(u32::from_le_bytes)
    }

    pub fn le_bytes(&self) -> &Arc<[u8]> {
        &self.0
    }
}

impl FromIterator<u32> for TokenMap {
    fn from_iter<I: IntoIterator<Item = u32>>(ids: I) -> Self {
        Self(ids.into_iter().flat_map(u32::to_le_bytes).collect())
    }
}

impl From<Vec<u32>> for TokenMap {
    fn from(ids: Vec<u32>) -> Self {
        ids.into_iter().collect()
    }
}

impl From<TokenMap> for Vec<u32> {
    fn from(map: TokenMap) -> Self {
        map.ids().collect()
    }
}

/// How a media row (a vision row in place of its token) hashes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NGramMedia {
    /// As the token that stands in its place.
    Hashed,
    /// As `fill`, with every older predecessor read as `fill` and the row's
    /// gate 0.
    Blocking,
}

impl NGramHash {
    pub fn heads(&self) -> Result<u64, DefinitionError> {
        checked_product(&[self.context, self.heads_per_order])
    }

    /// The ids tokens hash as: the map's, or a decoder `vocabulary`'s.
    pub fn hashed_vocabulary(&self, vocabulary: u64) -> u64 {
        match &self.token_map {
            Some(map) => map.ids().max().map_or(0, |id| u64::from(id) + 1),
            None => vocabulary,
        }
    }

    /// The table rows of every position of `tokens`, `heads()` per position
    /// in head order. `preceding` is the sequence's tokens before the first,
    /// oldest first: its last `context` tokens, or every token of a sequence
    /// that has fewer.
    pub fn rows(&self, preceding: &[u64], tokens: &[u64]) -> Vec<u64> {
        let preceding = preceding.iter().copied().map(Some).collect::<Vec<_>>();
        let tokens = tokens.iter().copied().map(Some).collect::<Vec<_>>();
        self.rows_with_media(&preceding, &tokens)
    }

    /// The table rows of every non-blocked position of `tokens`, `heads()` per
    /// active position in head order. `None` marks a blocked media position
    /// (`NGramMedia::Blocking`): it emits no table rows (matching `ngram_rows`'s
    /// `(-1, 0)` output on device) and cuts lookback for every following
    /// position, filling that and older predecessors with `fill`.
    pub fn rows_with_media(&self, preceding: &[Option<u64>], tokens: &[Option<u64>]) -> Vec<u64> {
        let context = self.context as usize;
        let heads_per_order = self.heads_per_order as usize;
        let preceding = &preceding[preceding.len().saturating_sub(context)..];
        let history = preceding.iter().chain(tokens).copied().collect::<Vec<_>>();
        let hashed = |token: u64| match &self.token_map {
            Some(map) => u64::from(map.hashed(token).expect("a token map covers the vocabulary")),
            None => token,
        };
        let is_cut = |entry: Option<u64>| match entry {
            None => true,
            Some(token) => Some(token) == self.boundary,
        };
        let mut rows = Vec::with_capacity(tokens.len() * context * heads_per_order);
        // The latest boundary or blocked media position strictly before the position.
        let mut latest = preceding.iter().rposition(|entry| is_cut(*entry));
        let mut c = vec![0u64; context + 1];
        for at in preceding.len()..history.len() {
            if at > preceding.len() && is_cut(history[at - 1]) {
                latest = Some(at - 1);
            }
            let Some(current) = history[at] else {
                continue;
            };
            c[0] = hashed(current);
            for distance in 1..=context {
                c[distance] = match at.checked_sub(distance) {
                    Some(source) if latest.is_none_or(|cut| source > cut) => {
                        hashed(history[source].expect("positions after latest cut are non-media"))
                    }
                    _ => self.fill,
                };
            }
            for order in 2..=context + 1 {
                let mixed = (0..order).fold(0u64, |mixed, distance| {
                    mixed ^ c[distance].wrapping_mul(self.multipliers[distance])
                });
                let first = (order - 2) * heads_per_order;
                rows.extend(
                    (first..first + heads_per_order)
                        .map(|head| self.offsets[head] + mixed % self.sizes[head]),
                );
            }
        }
        rows
    }
}

/// Forms a model may use that no engine path implements yet (plan §9).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeferredForm {
    HyperConnectionMix,
    HyperConnectionHead,
    NGramInput,
}

impl DeferredForm {
    pub fn name(self) -> &'static str {
        match self {
            Self::HyperConnectionMix => "hyper-connection input mixing",
            Self::HyperConnectionHead => "hyper-connection readout head",
            Self::NGramInput => "n-gram input",
        }
    }
}

/// The text decoder: entry, blocks and exit over one residual form.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Decoder {
    pub activation_dtype: crate::ActivationDType,
    pub hidden: u64,
    pub vocabulary: u64,
    pub context_limit: u64,
    pub residual: ResidualForm,
    pub entry: EntryForm,
    pub blocks: Vec<Block>,
    pub exit: ExitForm,
    /// Optional model-wide online block-256 input-basis rotation (`magnitude.input_basis.*`).
    /// Active on every dense projection whose weight is stored as an Elastic/Trellis encoding.
    #[serde(default)]
    pub input_basis: Option<InputBasis>,
}

impl Decoder {
    /// Every sublayer with its structural address, in execution order.
    pub fn sublayers(&self) -> impl Iterator<Item = (SublayerIndex, &Sublayer)> {
        indexed_sublayers(&self.blocks)
    }

    /// The operator the attention sublayer `index` names, if it is one.
    pub fn attention(&self, index: SublayerIndex) -> Option<&Attention> {
        sublayer(&self.blocks, index).and_then(|sublayer| match &sublayer.op {
            Operator::Attention(attention) => Some(attention.as_ref()),
            _ => None,
        })
    }

    /// The domain of the source the attention sublayer `index`'s fresh rows
    /// join (its first): its own, or that of the layer it shares.
    pub fn history_domain(&self, index: SublayerIndex) -> Option<HistoryDomain> {
        source_producer(&self.blocks, index, 0).map(RowProducer::domain)
    }

    /// The producer of source `part` of the attention sublayer `index`: its
    /// own, or that of the layer it shares.
    pub fn source_producer(&self, index: SublayerIndex, part: u64) -> Option<&RowProducer> {
        source_producer(&self.blocks, index, part)
    }

    /// The active (unpadded) vocabulary size for logit readout and sampling.
    pub fn active_vocabulary(&self) -> u64 {
        self.exit.unpadded_vocabulary.unwrap_or(self.vocabulary)
    }

    pub fn validate(&self, coordinate_axes: u8) -> Result<(), DefinitionError> {
        if [self.hidden, self.vocabulary, self.context_limit].contains(&0) {
            return Err(DefinitionError::new("invalid decoder dimensions"));
        }
        if self.blocks.is_empty() {
            return Err(DefinitionError::new("decoder has no blocks"));
        }
        match &self.residual {
            ResidualForm::Single => {}
            ResidualForm::HyperConnections(form) => {
                let invalid = match form.mixing {
                    HyperConnectionMixing::LowRankGated { rank } => rank == 0,
                    HyperConnectionMixing::Sinkhorn {
                        iterations,
                        epsilon,
                        norm_epsilon,
                        ..
                    } => {
                        iterations == 0
                            || positive_epsilon(epsilon).is_err()
                            || positive_epsilon(norm_epsilon).is_err()
                    }
                    HyperConnectionMixing::Static => false,
                };
                if form.streams < 2 || invalid {
                    return Err(DefinitionError::new("invalid hyper-connection geometry"));
                }
            }
            ResidualForm::BlockAttention {
                block_size,
                norm_epsilon,
                ..
            } => {
                if *block_size == 0 || positive_epsilon(*norm_epsilon).is_err() {
                    return Err(DefinitionError::new(
                        "invalid block-attention residual geometry",
                    ));
                }
            }
        }
        self.validate_entry()?;
        let context = Context {
            hidden: self.hidden,
            vocabulary: self.vocabulary,
            coordinate_axes,
            residual: &self.residual,
            per_layer: self.entry.per_layer.as_ref(),
            shared_sources: None,
        };
        validate_blocks(&self.blocks, &context)?;
        validate_exit_norm(&self.exit.norm, &context, "decoder output norm")?;
        expect_shape(
            &self.exit.output,
            &[self.vocabulary, self.hidden],
            "decoder output projection",
        )?;
        if self
            .exit
            .softcap
            .is_some_and(|cap| !cap.is_finite() || cap <= 0.0)
        {
            return Err(DefinitionError::new("invalid logit softcap"));
        }
        if let Some(unpadded) = self.exit.unpadded_vocabulary {
            if unpadded == 0 || unpadded > self.vocabulary {
                return Err(DefinitionError::new("invalid unpadded vocabulary size"));
            }
        }
        Ok(())
    }

    fn validate_entry(&self) -> Result<(), DefinitionError> {
        let entry = &self.entry;
        expect_shape(
            &entry.embedding,
            &[self.vocabulary, self.hidden],
            "token embedding",
        )?;
        match &entry.norm {
            None => {}
            Some(EntryNorm::Unweighted(norm)) => positive_epsilon(norm.epsilon)?,
            Some(EntryNorm::Rms { norm, .. }) => validate_rms(norm, self.hidden, "entry norm")?,
        }
        if let Some(per_layer) = &entry.per_layer {
            let rows = checked_product(&[per_layer.layers, per_layer.width])?;
            if per_layer.width == 0
                || per_layer.layers == 0
                || per_layer.media_row >= self.vocabulary
                || [
                    per_layer.table_scale,
                    per_layer.projection_scale,
                    per_layer.combine_scale,
                ]
                .iter()
                .any(|scale| !scale.is_finite() || *scale <= 0.0)
            {
                return Err(DefinitionError::new("invalid per-layer input table"));
            }
            expect_shape(
                &per_layer.table,
                &[self.vocabulary, rows],
                "per-layer input table",
            )?;
            expect_shape(
                &per_layer.projection,
                &[rows, self.hidden],
                "per-layer input projection",
            )?;
            validate_rms(
                &per_layer.projection_norm,
                per_layer.width,
                "per-layer input norm",
            )?;
        }
        Ok(())
    }

    pub(crate) fn deferred_forms(&self, forms: &mut Vec<DeferredForm>) {
        for block in &self.blocks {
            for sublayer in &block.sublayers {
                let mut operator = Vec::new();
                operator_deferred_forms(&sublayer.op, &mut operator);
                // The decoder's n-gram input runs (`ngram.seismic`).
                forms.extend(
                    operator
                        .into_iter()
                        .filter(|form| *form != DeferredForm::NGramInput),
                );
            }
        }
    }
}

pub(crate) fn indexed_sublayers(
    blocks: &[Block],
) -> impl Iterator<Item = (SublayerIndex, &Sublayer)> {
    blocks.iter().enumerate().flat_map(|(block, value)| {
        value
            .sublayers
            .iter()
            .enumerate()
            .map(move |(sublayer, value)| {
                (
                    SublayerIndex {
                        block: block as u32,
                        sublayer: sublayer as u32,
                    },
                    value,
                )
            })
    })
}

fn sublayer(blocks: &[Block], index: SublayerIndex) -> Option<&Sublayer> {
    blocks
        .get(index.block as usize)
        .and_then(|block| block.sublayers.get(index.sublayer as usize))
}

/// The deferred operators of a draft's or head's blocks.
pub(crate) fn blocks_deferred_forms(blocks: &[Block], forms: &mut Vec<DeferredForm>) {
    for block in blocks {
        for sublayer in &block.sublayers {
            operator_deferred_forms(&sublayer.op, forms);
        }
    }
}

fn operator_deferred_forms(op: &Operator, forms: &mut Vec<DeferredForm>) {
    match op {
        Operator::Attention(_) => {}
        Operator::NGramInput(_) => forms.push(DeferredForm::NGramInput),
        Operator::Parallel(branches) => {
            for branch in branches {
                if matches!(branch.input, InputNorm::HyperConnectionMix(_)) {
                    forms.push(DeferredForm::HyperConnectionMix);
                }
                operator_deferred_forms(&branch.op, forms);
            }
        }
        Operator::GatedDelta(_)
        | Operator::ShortConv(_)
        | Operator::StateSpace(_)
        | Operator::DenseFfn(_)
        | Operator::RoutedFfn(_)
        | Operator::PerLayerInput(_) => {}
    }
}

/// What operator validation needs to know about its decoder.
pub(crate) struct Context<'a> {
    pub hidden: u64,
    pub vocabulary: u64,
    pub coordinate_axes: u8,
    pub residual: &'a ResidualForm,
    pub per_layer: Option<&'a PerLayerEntry>,
    /// The blocks a `HistoryRows::Shared` source names when they are not the
    /// validated blocks themselves: the target decoder's, for a draft head
    /// reading target history. Every attention source is then Shared.
    pub shared_sources: Option<&'a [Block]>,
}

fn attention_at(blocks: &[Block], index: SublayerIndex) -> Option<&Attention> {
    sublayer(blocks, index).and_then(|sublayer| match &sublayer.op {
        Operator::Attention(attention) => Some(attention.as_ref()),
        _ => None,
    })
}

fn attention_source_owner<'a>(
    blocks: &'a [Block],
    index: SublayerIndex,
    attention: &'a Attention,
    part: u64,
) -> Option<(SublayerIndex, u64, &'a Attention)> {
    match &attention.history.get(part as usize)?.rows {
        HistoryRows::Own(_) => Some((index, part, attention)),
        HistoryRows::Shared { source, part } => {
            let owner = attention_at(blocks, *source)?;
            matches!(owner.history.get(*part as usize)?.rows, HistoryRows::Own(_))
                .then_some((*source, *part, owner))
        }
    }
}

/// The owner of source `part` of the attention sublayer `index` in
/// `blocks`, with the owner's attention: `(index, part)` itself when it owns
/// the rows, or the owned source a Shared one names.
pub(crate) fn source_owner(
    blocks: &[Block],
    index: SublayerIndex,
    part: u64,
) -> Option<(SublayerIndex, u64, &Attention)> {
    let attention = attention_at(blocks, index)?;
    attention_source_owner(blocks, index, attention, part)
}

/// The producer of source `part` of the attention sublayer `index`.
pub(crate) fn source_producer(
    blocks: &[Block],
    index: SublayerIndex,
    part: u64,
) -> Option<&RowProducer> {
    let (_, part, owner) = source_owner(blocks, index, part)?;
    match &owner.history[part as usize].rows {
        HistoryRows::Own(producer) => Some(producer),
        HistoryRows::Shared { .. } => None,
    }
}

pub(crate) fn validate_blocks(blocks: &[Block], context: &Context) -> Result<(), DefinitionError> {
    let mut prelude_snapshotted = false;
    let mut bank_ready = false;
    for (block_idx, block) in blocks.iter().enumerate() {
        if block.sublayers.is_empty() {
            return Err(DefinitionError::new("block has no sublayers"));
        }
        match block.transition {
            None => {}
            Some(BlockTransition::SnapshotPrelude) => {
                if !matches!(context.residual, ResidualForm::BlockAttention { .. }) {
                    return Err(DefinitionError::new(
                        "block transition requires block-attention residuals",
                    ));
                }
                prelude_snapshotted = true;
            }
            Some(BlockTransition::ResetToPreludeAndBank) => {
                if !matches!(context.residual, ResidualForm::BlockAttention { .. }) {
                    return Err(DefinitionError::new(
                        "block transition requires block-attention residuals",
                    ));
                }
                if !prelude_snapshotted {
                    return Err(DefinitionError::new(
                        "reset-to-prelude transition without an earlier prelude snapshot",
                    ));
                }
                bank_ready = true;
            }
        }
        for (sublayer_idx, sublayer) in block.sublayers.iter().enumerate() {
            let index = SublayerIndex {
                block: block_idx as u32,
                sublayer: sublayer_idx as u32,
            };
            validate_residual_use(sublayer, context.residual, bank_ready)?;
            validate_input(&sublayer.input, context, "sublayer input norm")?;
            validate_operator(&sublayer.op, context)?;
            if let Some(conv) = &sublayer.post_conv {
                validate_causal_short_conv(
                    conv,
                    context.hidden,
                    context.hidden,
                    "sublayer post short convolution",
                )?;
            }
            match &sublayer.output {
                OutputForm::Residual | OutputForm::BlockCommit | OutputForm::Scatter => {}
                OutputForm::PostNorm(norm) => {
                    validate_rms(norm, context.hidden, "sublayer post norm")?
                }
                OutputForm::ScaledPostNorm { norm, layer_scale } => {
                    validate_rms(norm, context.hidden, "sublayer post norm")?;
                    expect_shape(layer_scale, &[1], "sublayer layer scale")?;
                }
                OutputForm::GatedPostNorm {
                    norm,
                    residual_scale,
                } => {
                    validate_rms(norm, context.hidden, "sublayer post norm")?;
                    expect_shape(residual_scale, &[context.hidden], "sublayer residual scale")?;
                }
            }
            match &sublayer.op {
                Operator::Attention(attention) => {
                    validate_shared_sources(blocks, index, attention, context)?;
                    validate_output_rotary(blocks, attention, context)?;
                }
                Operator::Parallel(branches) => {
                    for branch in branches {
                        if let Operator::Attention(attention) = &branch.op {
                            validate_shared_sources(blocks, index, attention, context)?;
                            validate_output_rotary(blocks, attention, context)?;
                        }
                    }
                }
                _ => {}
            }
        }
    }
    Ok(())
}

/// An inverse output rotary undoes the key rotation the attended values
/// carry: only stored-key values (the first source's, own or shared) are
/// rotated keys. Pooled sources, which follow the first, are always rotated.
fn validate_output_rotary(
    blocks: &[Block],
    attention: &Attention,
    context: &Context,
) -> Result<(), DefinitionError> {
    let Rotary::Table {
        output: OutputRotary::Inverse,
        ..
    } = &attention.rotary
    else {
        return Ok(());
    };
    let producer = match &attention.history[0].rows {
        HistoryRows::Own(producer) => Some(producer),
        HistoryRows::Shared { source, part } => {
            source_producer(context.shared_sources.unwrap_or(blocks), *source, *part)
        }
    };
    match producer {
        Some(RowProducer::Projected(ProjectedRows {
            value: ValueSource::StoredKey,
            ..
        })) => Ok(()),
        _ => Err(DefinitionError::new(
            "an inverse output rotary over values other than the stored keys",
        )),
    }
}

/// A layer's Shared sources and reused selections against the layers they
/// name: an earlier sublayer of `blocks` that owns the rows (or, for a head
/// reading target history, the target's owner of them), with equal row
/// geometry and key rotary.
fn validate_shared_sources(
    blocks: &[Block],
    index: SublayerIndex,
    attention: &Attention,
    context: &Context,
) -> Result<(), DefinitionError> {
    for (part, source) in attention.history.iter().enumerate() {
        let owner = match (&source.rows, context.shared_sources) {
            (HistoryRows::Own(_), None) => None,
            (HistoryRows::Own(_), Some(_)) => {
                return Err(DefinitionError::new(
                    "attention reading target history owns its own",
                ));
            }
            (HistoryRows::Shared { source, part }, None) => Some(
                (*source < index)
                    .then(|| attention_at(blocks, *source))
                    .flatten()
                    .and_then(|owner| {
                        let rows = &owner.history.get(*part as usize)?.rows;
                        matches!(rows, HistoryRows::Own(_)).then_some(owner)
                    })
                    .map(|owner| (owner, *part))
                    .ok_or_else(|| {
                        DefinitionError::new(
                            "shared attention history names no earlier attention sublayer",
                        )
                    })?,
            ),
            (HistoryRows::Shared { source, part }, Some(target)) => Some(
                source_owner(target, *source, *part)
                    .map(|(_, part, owner)| (owner, part))
                    .ok_or_else(|| {
                        DefinitionError::new(
                            "shared attention history names no target attention sublayer",
                        )
                    })?,
            ),
        };
        if let Some((owner, owned)) = owner {
            let agrees = match &owner.history[owned as usize].rows {
                HistoryRows::Own(RowProducer::Projected(_)) => {
                    part == 0 && owner.kv_heads == attention.kv_heads
                }
                HistoryRows::Own(RowProducer::Pooled(_)) => part > 0,
                HistoryRows::Shared { .. } => false,
            };
            if !agrees
                || owner.width != attention.width
                || owner.rotary.of_keys() != attention.rotary.of_keys()
            {
                return Err(DefinitionError::new(
                    "shared attention history disagrees with its source layer",
                ));
            }
        }
        if let HistoryReads::Selected(Selection::Reuse {
            source: reused,
            part: reused_part,
        }) = &source.reads
        {
            // Every layer reading these rows binds one launch-scoped picks
            // table and an own indexer overwrites it, so the reused picks
            // are the latest own indexer's over the rows this source reads.
            let rows = attention_source_owner(blocks, index, attention, part as u64)
                .map(|(a, ap, _)| (a, ap));
            let indexers: Vec<(SublayerIndex, u64)> = indexed_sublayers(blocks)
                .take_while(|(at, _)| *at < index)
                .filter_map(|(at, sublayer)| match &sublayer.op {
                    Operator::Attention(layer) => Some((at, layer)),
                    _ => None,
                })
                .flat_map(|(at, layer)| {
                    layer.history.iter().enumerate().filter_map(move |(at_part, picked)| {
                        matches!(picked.reads, HistoryReads::Selected(Selection::Own(_)))
                            .then_some((at, at_part as u64))
                    })
                })
                .filter(|(at, at_part)| {
                    rows.is_some()
                        && source_owner(blocks, *at, *at_part).map(|(b, bp, _)| (b, bp)) == rows
                })
                .collect();
            let named = (*reused, *reused_part);
            if context.shared_sources.is_some() || !indexers.contains(&named) {
                return Err(DefinitionError::new(
                    "reused selection names no earlier indexer over the same rows",
                ));
            }
            if indexers.last() != Some(&named) {
                return Err(DefinitionError::new(
                    "reused selection names an indexer other than the latest over the same rows",
                ));
            }
        }
        if let HistoryReads::Selected(Selection::Own(indexer)) = &source.reads {
            validate_shared_indexer(blocks, index, part as u64, attention, indexer, context)?;
        }
    }
    Ok(())
}

/// An own indexer's references to earlier indexers over the same rows: the
/// keys it shares (an indexer keeping its own), and the candidate pool it
/// restricts to (one that produces a pool of at least its `top` units).
fn validate_shared_indexer(
    blocks: &[Block],
    index: SublayerIndex,
    part: u64,
    attention: &Attention,
    indexer: &Indexer,
    context: &Context,
) -> Result<(), DefinitionError> {
    // The earlier own indexer at (`source`, `source_part`) over the rows this
    // source reads.
    let earlier = |source: SublayerIndex, source_part: u64| {
        let same_rows = attention_source_owner(blocks, index, attention, part)
            .zip(source_owner(blocks, source, source_part))
            .is_some_and(|((a, ap, _), (b, bp, _))| a == b && ap == bp);
        (context.shared_sources.is_none() && source < index && same_rows)
            .then(|| attention_at(blocks, source))
            .flatten()
            .and_then(|layer| Some((layer, &layer.history.get(source_part as usize)?.reads)))
            .and_then(|(layer, reads)| match reads {
                HistoryReads::Selected(Selection::Own(owner)) => Some((layer, owner.as_ref())),
                _ => None,
            })
    };
    if let IndexerKeys::Shared { source, part: source_part } = indexer.keys {
        let keys = earlier(source, source_part).filter(|(layer, owner)| {
            matches!(owner.keys, IndexerKeys::Latent { .. })
                && owner.width == indexer.width
                && layer.rotary.of_keys() == attention.rotary.of_keys()
        });
        if keys.is_none() {
            return Err(DefinitionError::new(
                "shared indexer keys name no earlier indexer keeping its own over the same rows",
            ));
        }
    }
    if let Candidates::Restrict { source, part: source_part } = indexer.candidates {
        let pool = earlier(source, source_part).and_then(|(_, owner)| match owner.candidates {
            Candidates::Produce { blocks, block_units } => blocks.checked_mul(block_units),
            _ => None,
        });
        match pool {
            None => {
                return Err(DefinitionError::new(
                    "a restricted indexer names no earlier candidate pool over the same rows",
                ));
            }
            Some(units) if units < indexer.top => {
                return Err(DefinitionError::new(format!(
                    "a candidate pool of {units} units is smaller than its restricted indexer's top {}",
                    indexer.top
                )));
            }
            Some(_) => {}
        }
    }
    Ok(())
}

/// Under hyper-connections a sublayer either mixes and scatters, or is an
/// n-gram input over the raw streams; under block-attention residuals a
/// sublayer reads through `InputNorm::BlockAttention` and writes through
/// `Residual` or `BlockCommit`; a single residual uses none of those.
fn validate_residual_use(
    sublayer: &Sublayer,
    residual: &ResidualForm,
    bank_ready: bool,
) -> Result<(), DefinitionError> {
    // A sublayer's site joins its output into the streams: a low-rank site
    // with inject weights, or any Sinkhorn site.
    let mixes = matches!(
        &sublayer.input,
        InputNorm::HyperConnectionMix(HyperConnectionInput {
            site: HyperConnectionWeights::LowRankGated(LowRankGatedSite {
                inject: Some(_),
                ..
            }) | HyperConnectionWeights::Sinkhorn(_)
                | HyperConnectionWeights::Static(_),
            ..
        })
    );
    let scatters = matches!(sublayer.output, OutputForm::Scatter);
    let commits = matches!(sublayer.output, OutputForm::BlockCommit);
    let ngram = matches!(sublayer.op, Operator::NGramInput(_));
    let attention = matches!(sublayer.op, Operator::Attention(_));
    let valid = match residual {
        ResidualForm::Single => {
            !ngram
                && !scatters
                && !commits
                && !matches!(
                    sublayer.input,
                    InputNorm::HyperConnectionMix(_) | InputNorm::BlockAttention(_)
                )
        }
        ResidualForm::HyperConnections(_) if ngram => {
            matches!(sublayer.input, InputNorm::None)
                && matches!(sublayer.output, OutputForm::Residual)
        }
        ResidualForm::HyperConnections(_) => {
            mixes && scatters && !matches!(sublayer.op, Operator::Parallel(_))
        }
        ResidualForm::BlockAttention { .. } => {
            let InputNorm::BlockAttention(ba) = &sublayer.input else {
                return Err(DefinitionError::new(format!(
                    "{} sublayer disagrees with the residual form",
                    sublayer.op.name()
                )));
            };
            let split_queries = matches!(ba.queries, BlockAttentionQueries::SplitQkv { .. });
            let split_cross = matches!(ba.cross_pass, CrossPassInput::SplitQkv { .. });
            let split_norm = matches!(ba.norm, BlockAttentionNorm::SplitQkv { .. });
            let uses_cross = !matches!(ba.cross_pass, CrossPassInput::None);
            let single_cross_on_split =
                split_queries && matches!(ba.cross_pass, CrossPassInput::Single(_));
            if uses_cross && !bank_ready {
                return Err(DefinitionError::new(
                    "cross-pass message input without an earlier reset-to-prelude bank transition",
                ));
            }
            if (split_queries || split_cross || split_norm) && !attention {
                return Err(DefinitionError::new(
                    "split Q/K/V block-attention inputs require an attention operator",
                ));
            }
            if single_cross_on_split {
                return Err(DefinitionError::new(
                    "a single cross-pass message cannot feed split Q/K/V queries",
                ));
            }
            !ngram
                && !matches!(sublayer.op, Operator::Parallel(_))
                && matches!(sublayer.output, OutputForm::Residual | OutputForm::BlockCommit)
        }
    };
    if !valid {
        return Err(DefinitionError::new(format!(
            "{} sublayer disagrees with the residual form",
            sublayer.op.name()
        )));
    }
    Ok(())
}

fn validate_input(input: &InputNorm, context: &Context, role: &str) -> Result<(), DefinitionError> {
    match input {
        InputNorm::Rms(norm) => validate_rms(norm, context.hidden, role),
        InputNorm::RmsUnweighted(norm) => positive_epsilon(norm.epsilon),
        InputNorm::HyperConnectionMix(input) => {
            validate_hyper_connection(&input.site, context, role)?;
            validate_mixed_norm(input.norm.as_ref(), context, role)
        }
        InputNorm::BlockAttention(input) => validate_block_attention_input(input, context, role),
        InputNorm::None => Ok(()),
    }
}

fn validate_block_attention_input(
    input: &BlockAttentionInput,
    context: &Context,
    role: &str,
) -> Result<(), DefinitionError> {
    let hidden = context.hidden;
    match &input.queries {
        BlockAttentionQueries::Partial => {}
        BlockAttentionQueries::Single(query) => {
            expect_shape(query, &[hidden], "block-attention query")?;
        }
        BlockAttentionQueries::SplitQkv { query, key, value } => {
            expect_shape(query, &[hidden], "block-attention query")?;
            expect_shape(key, &[hidden], "block-attention key query")?;
            expect_shape(value, &[hidden], "block-attention value query")?;
        }
    }
    match &input.cross_pass {
        CrossPassInput::None => {}
        CrossPassInput::Single(message) => validate_cross_pass_message(message, hidden)?,
        CrossPassInput::SplitQkv { query, key, value } => {
            validate_cross_pass_message(query, hidden)?;
            validate_cross_pass_message(key, hidden)?;
            validate_cross_pass_message(value, hidden)?;
        }
    }
    match &input.norm {
        BlockAttentionNorm::Shared(norm) => validate_rms(norm, hidden, role),
        BlockAttentionNorm::SplitQkv { query, key, value } => {
            validate_rms(query, hidden, "block-attention query input norm")?;
            validate_rms(key, hidden, "block-attention key input norm")?;
            validate_rms(value, hidden, "block-attention value input norm")
        }
    }
}

fn validate_cross_pass_message(
    message: &CrossPassMessage,
    hidden: u64,
) -> Result<(), DefinitionError> {
    expect_shape(&message.query, &[hidden], "cross-pass query")?;
    let controller = &message.controller;
    if controller.rank == 0 {
        return Err(DefinitionError::new("message controller has no rank"));
    }
    let two_hidden = checked_product(&[2, hidden])?;
    expect_shape(
        &controller.down,
        &[controller.rank, two_hidden],
        "message controller down projection",
    )?;
    expect_shape(
        &controller.gain,
        &[hidden, controller.rank],
        "message controller gain projection",
    )?;
    expect_shape(
        &controller.forget,
        &[hidden, controller.rank],
        "message controller forget projection",
    )
}

fn validate_causal_short_conv(
    conv: &CausalShortConv,
    channels: u64,
    input_width: u64,
    role: &str,
) -> Result<(), DefinitionError> {
    if conv.kernel_size < 2 || !conv.residual_scale.is_finite() || conv.residual_scale <= 0.0 {
        return Err(DefinitionError::new(format!("invalid {role} geometry")));
    }
    expect_shape(&conv.weight, &[channels, conv.kernel_size], role)?;
    if let Some(dynamic) = &conv.dynamic {
        if dynamic.heads == 0 || !channels.is_multiple_of(dynamic.heads) {
            return Err(DefinitionError::new(format!(
                "invalid {role} dynamic tap head count"
            )));
        }
        let rows = checked_product(&[dynamic.heads, conv.kernel_size])?;
        expect_shape(
            &dynamic.proj,
            &[rows, input_width],
            &format!("{role} dynamic tap projection"),
        )?;
    }
    Ok(())
}

/// The low-rank site's stream count and rank.
fn hyper_connection_geometry(context: &Context) -> Option<(u64, u64)> {
    match context.residual {
        ResidualForm::HyperConnections(HyperConnections {
            streams,
            mixing: HyperConnectionMixing::LowRankGated { rank },
        }) => Some((*streams, *rank)),
        _ => None,
    }
}

/// A sublayer site's weights against the decoder's mixing: the variant the
/// mixing names, at its shapes.
fn validate_hyper_connection(
    weights: &HyperConnectionWeights,
    context: &Context,
    role: &str,
) -> Result<(), DefinitionError> {
    let ResidualForm::HyperConnections(form) = context.residual else {
        return Err(DefinitionError::new(format!(
            "{role} mixes streams without hyper-connections"
        )));
    };
    let streams = form.streams;
    let wide = checked_product(&[streams, context.hidden])?;
    match weights {
        HyperConnectionWeights::LowRankGated(site) => {
            validate_low_rank(site, context, role)?;
            // A sublayer's site without inject weights joins nothing, which
            // its residual use refuses (`validate_residual_use`).
            site.inject
                .as_ref()
                .map_or(Ok(()), |inject| expect_shape(inject, &[streams, wide], role))
        }
        HyperConnectionWeights::Sinkhorn(site) => {
            if !matches!(form.mixing, HyperConnectionMixing::Sinkhorn { .. }) {
                return Err(disagreement(role));
            }
            // pre, post and comb.
            let mixes = checked_product(&[streams + 2, streams])?;
            expect_shape(&site.function, &[mixes, wide], role)?;
            expect_shape(&site.base, &[mixes], role)?;
            expect_shape(&site.scale, &[3], role)
        }
        HyperConnectionWeights::Static(site) => {
            if !matches!(form.mixing, HyperConnectionMixing::Static) {
                return Err(disagreement(role));
            }
            expect_shape(&site.read, &[streams], role)?;
            expect_shape(&site.write, &[streams], role)?;
            expect_shape(&site.mix, &[streams, streams], role)
        }
    }
}

/// A low-rank site's norm, down and up weights under low-rank mixing.
fn validate_low_rank(
    site: &LowRankGatedSite,
    context: &Context,
    role: &str,
) -> Result<(), DefinitionError> {
    let (streams, rank) = hyper_connection_geometry(context).ok_or_else(|| disagreement(role))?;
    let wide = checked_product(&[streams, context.hidden])?;
    validate_rms(&site.norm, wide, role)?;
    expect_shape(&site.down, &[rank, wide], role)?;
    expect_shape(&site.up, &[wide, rank], role)
}

fn disagreement(role: &str) -> DefinitionError {
    DefinitionError::new(format!(
        "{role}'s site disagrees with the decoder's hyper-connection mixing"
    ))
}

/// The norm of a mixed row, when present, over the hidden width.
fn validate_mixed_norm(
    norm: Option<&RmsNorm>,
    context: &Context,
    role: &str,
) -> Result<(), DefinitionError> {
    norm.map_or(Ok(()), |norm| validate_rms(norm, context.hidden, role))
}

fn validate_operator(op: &Operator, context: &Context) -> Result<(), DefinitionError> {
    let hidden = context.hidden;
    match op {
        Operator::Attention(attention) => validate_attention(attention, context),
        Operator::GatedDelta(delta) => validate_gated_delta(delta, hidden),
        Operator::ShortConv(conv) => {
            if conv.channels == 0 || conv.width < 2 {
                return Err(DefinitionError::new("invalid short convolution geometry"));
            }
            for (weight, role) in [
                (&conv.input_gate, "short convolution input gate"),
                (&conv.value, "short convolution value"),
                (&conv.output_gate, "short convolution output gate"),
            ] {
                expect_shape(weight, &[conv.channels, hidden], role)?;
            }
            expect_shape(
                &conv.convolution,
                &[conv.channels, conv.width],
                "short convolution taps",
            )?;
            expect_shape(
                &conv.output,
                &[hidden, conv.channels],
                "short convolution output",
            )
        }
        Operator::StateSpace(space) => validate_state_space(space, hidden),
        Operator::DenseFfn(dense) => {
            if dense.intermediate == 0 {
                return Err(DefinitionError::new("invalid dense feed-forward geometry"));
            }
            validate_up(
                &dense.up,
                &[dense.intermediate, hidden],
                "dense feed-forward",
            )?;
            expect_shape(
                &dense.down,
                &[hidden, dense.intermediate],
                "dense feed-forward down projection",
            )
        }
        Operator::RoutedFfn(routed) => validate_routed(routed, context),
        Operator::PerLayerInput(input) => {
            let per_layer = context.per_layer.ok_or_else(|| {
                DefinitionError::new("per-layer input sublayer without a per-layer entry table")
            })?;
            if input.width != per_layer.width || input.layer >= per_layer.layers {
                return Err(DefinitionError::new(
                    "per-layer input disagrees with its entry table",
                ));
            }
            expect_shape(&input.gate, &[input.width, hidden], "per-layer input gate")?;
            expect_shape(
                &input.projection,
                &[hidden, input.width],
                "per-layer input projection",
            )
        }
        Operator::NGramInput(input) => validate_ngram(input, context),
        Operator::Parallel(branches) => {
            if branches.len() < 2 {
                return Err(DefinitionError::new(
                    "parallel sublayer needs at least two branches",
                ));
            }
            for branch in branches {
                if matches!(branch.op, Operator::Parallel(_)) {
                    return Err(DefinitionError::new("parallel branches cannot nest"));
                }
                validate_input(&branch.input, context, "branch input norm")?;
                validate_operator(&branch.op, context)?;
                if let BranchOutput::Norm(norm) = &branch.output {
                    validate_rms(norm, hidden, "branch output norm")?;
                }
            }
            Ok(())
        }
    }
}

fn validate_attention(attention: &Attention, context: &Context) -> Result<(), DefinitionError> {
    let hidden = context.hidden;
    let width = attention.width;
    if attention.heads == 0
        || attention.kv_heads == 0
        || width == 0
        || !attention.heads.is_multiple_of(attention.kv_heads)
        || !attention.scale.is_finite()
        || attention.scale <= 0.0
    {
        return Err(DefinitionError::new("invalid attention geometry"));
    }
    let head_rows = checked_product(&[attention.heads, width])?;
    let query_rows = match &attention.query_keys {
        QueryKeys::Direct => match attention.gate {
            AttentionGate::Interleaved { .. } => checked_product(&[2, head_rows])?,
            _ => head_rows,
        },
        QueryKeys::Absorbed {
            weight,
            width: query_width,
        } => {
            validate_absorbed(attention)?;
            if *query_width == 0 {
                return Err(DefinitionError::new("invalid absorbed query width"));
            }
            expect_shape(weight, &[head_rows, *query_width], "absorbed query keys")?;
            checked_product(&[attention.heads, *query_width])?
        }
    };
    match &attention.query {
        QueryProjection::Full(query) => {
            expect_shape(query, &[query_rows, hidden], "attention query")?
        }
        QueryProjection::LowRank { down, norm, up } => {
            let [rank, _] = down.shape[..] else {
                return Err(DefinitionError::new("invalid attention query rank"));
            };
            if rank == 0 {
                return Err(DefinitionError::new("invalid attention query rank"));
            }
            expect_shape(down, &[rank, hidden], "attention query down")?;
            validate_rms(norm, rank, "attention query down norm")?;
            expect_shape(up, &[query_rows, rank], "attention query up")?;
        }
    }
    if let AttentionGate::Separate {
        weight,
        granularity,
        ..
    } = &attention.gate
    {
        let rows = match granularity {
            GateGranularity::Element => head_rows,
            GateGranularity::Head => attention.heads,
        };
        expect_shape(weight, &[rows, hidden], "attention gate")?;
    }
    validate_head_norm(
        &attention.query_norm,
        attention.heads,
        width,
        "attention query norm",
    )?;
    if attention.history.is_empty() {
        return Err(DefinitionError::new("attention reads no history"));
    }
    for (part, source) in attention.history.iter().enumerate() {
        match &source.rows {
            HistoryRows::Own(RowProducer::Projected(rows)) => {
                if part != 0 {
                    return Err(DefinitionError::new(
                        "a projected history source after the first",
                    ));
                }
                validate_projected(rows, attention, hidden)?;
            }
            HistoryRows::Own(RowProducer::Pooled(rows)) => {
                if part == 0 {
                    return Err(DefinitionError::new("a pooled first history source"));
                }
                validate_pooled(rows, width, hidden, "attention pooled rows")?;
            }
            HistoryRows::Shared { .. } => {}
        }
        if let HistoryReads::Selected(Selection::Own(indexer)) = &source.reads {
            validate_indexer(indexer, source, attention, hidden)?;
        }
    }
    match &attention.rotary {
        Rotary::None => {}
        Rotary::Interleaved {
            width: rotary,
            base,
            sections,
            axis_pattern,
        } => {
            let section_width = sections
                .iter()
                .try_fold(0u64, |sum, section| sum.checked_add(*section))
                .and_then(|sum| sum.checked_mul(2));
            if *rotary == 0
                || !rotary.is_multiple_of(2)
                || *rotary > width
                || !base.is_finite()
                || *base <= 0.0
                || section_width != Some(*rotary)
                || axis_pattern.is_empty()
            {
                return Err(DefinitionError::new("invalid rotary geometry"));
            }
            if axis_pattern
                .iter()
                .any(|axis| *axis >= context.coordinate_axes)
            {
                return Err(DefinitionError::new(
                    "rotary axis exceeds the declared input coordinates",
                ));
            }
        }
        Rotary::Table {
            pairs,
            layout: _,
            divisors,
            output: _,
        } => {
            let rotated = (pairs.len() as u64).checked_mul(2);
            if pairs.is_empty()
                || rotated.is_none_or(|rotated| rotated > width)
                || pairs.iter().any(|pair| {
                    !pair.frequency.is_finite()
                        || pair.frequency < 0.0
                        || !pair.amplitude.is_finite()
                        || pair.amplitude <= 0.0
                })
            {
                return Err(DefinitionError::new("invalid rotary table"));
            }
            if let Some(divisors) = divisors {
                expect_shape(
                    &divisors.weight,
                    &[pairs.len() as u64],
                    "rotary frequency divisors",
                )?;
                if divisors.bases.len() != pairs.len()
                    || divisors
                        .bases
                        .iter()
                        .any(|base| !base.is_finite() || *base <= 0.0)
                {
                    return Err(DefinitionError::new("invalid rotary divisor bases"));
                }
            }
        }
    }
    if let Some(rel) = &attention.relative_bias {
        if rel.d_rel == 0 || rel.extent == 0 {
            return Err(DefinitionError::new("invalid relative bias geometry"));
        }
        let rel_rows = checked_product(&[attention.heads, rel.d_rel])?;
        expect_shape(
            &rel.query_proj,
            &[rel_rows, hidden],
            "attention relative query",
        )?;
        validate_head_norm(
            &rel.rel_clip,
            attention.heads,
            rel.d_rel,
            "attention relative query norm",
        )?;
        expect_shape(
            &rel.bias_proj,
            &[rel.extent, rel.d_rel],
            "attention relative bias projection",
        )?;
    }
    if let Some(log_scale) = &attention.log_scale {
        if log_scale.floor == 0 || !log_scale.alpha.is_finite() || log_scale.alpha <= 0.0 {
            return Err(DefinitionError::new("invalid attention log scale"));
        }
    }
    match &attention.sinks {
        AttentionSinks::None => {}
        AttentionSinks::Static(sinks) => {
            expect_shape(sinks, &[attention.heads], "attention sinks")?;
        }
        AttentionSinks::Dynamic(sinks) => {
            expect_shape(sinks, &[attention.heads, hidden], "attention dynamic sinks")?;
        }
    }
    match &attention.output {
        OutputProjection::Full(output) => {
            expect_shape(output, &[hidden, head_rows], "attention output")
        }
        OutputProjection::GroupedLowRank { groups, rank, a, b } => {
            let columns = grouped_output_columns(head_rows, *groups)?;
            if *rank == 0 {
                return Err(DefinitionError::new("invalid grouped attention output"));
            }
            let low = checked_product(&[*groups, *rank])?;
            expect_shape(a, &[low, columns], "attention output a")?;
            expect_shape(b, &[hidden, low], "attention output b")
        }
    }
}

/// The form absorbed query keys read ([`QueryKeys::Absorbed`]): the layer's
/// own latent rows, stored as their own values, of one key head, without a
/// rotary, a query norm or gate rows interleaved with the query's.
fn validate_absorbed(attention: &Attention) -> Result<(), DefinitionError> {
    let refused = |what: &str| Err(DefinitionError::new(format!("absorbed query keys {what}")));
    if attention.kv_heads != 1 {
        return refused("over more than one key head");
    }
    if !matches!(attention.rotary, Rotary::None) {
        return refused("with a rotary");
    }
    if !matches!(attention.query_norm, HeadNorm::None) {
        return refused("with a query norm");
    }
    if matches!(attention.gate, AttentionGate::Interleaved { .. }) {
        return refused("with an interleaved gate");
    }
    match attention.history.first().map(|source| &source.rows) {
        Some(HistoryRows::Own(RowProducer::Projected(ProjectedRows {
            value: ValueSource::StoredKey,
            ..
        }))) => Ok(()),
        _ => refused("over rows other than the layer's own stored keys"),
    }
}

fn validate_projected(
    rows: &ProjectedRows,
    attention: &Attention,
    hidden: u64,
) -> Result<(), DefinitionError> {
    let width = attention.width;
    let kv_rows = checked_product(&[attention.kv_heads, width])?;
    expect_shape(&rows.key, &[kv_rows, hidden], "attention key")?;
    match &rows.value {
        ValueSource::Projected(value) => {
            expect_shape(value, &[kv_rows, hidden], "attention value")?
        }
        ValueSource::RawKey => {}
        ValueSource::StoredKey => {
            if !matches!(rows.value_norm, ValueNorm::None) {
                return Err(DefinitionError::new("stored-key values with a value norm"));
            }
            if rows.value_conv.is_some() {
                return Err(DefinitionError::new(
                    "stored-key values with a value short convolution",
                ));
            }
        }
    }
    if let Some(conv) = &rows.key_conv {
        validate_causal_short_conv(conv, kv_rows, hidden, "attention key short convolution")?;
    }
    if let Some(conv) = &rows.value_conv {
        validate_causal_short_conv(conv, kv_rows, hidden, "attention value short convolution")?;
    }
    validate_head_norm(
        &rows.key_norm,
        attention.kv_heads,
        width,
        "attention key norm",
    )?;
    if let ValueNorm::RmsUnweighted(norm) = rows.value_norm {
        positive_epsilon(norm.epsilon)?;
    }
    if rows.domain == (TokenDomain::Window { tokens: 0 }) {
        return Err(DefinitionError::new("invalid attention history domain"));
    }
    // A rounded row is read as both key and value: its value is the key.
    if !matches!(rows.rounding, RowRounding::None)
        && !matches!(rows.value, ValueSource::StoredKey)
    {
        return Err(DefinitionError::new(
            "a rounded history row whose value is not its key",
        ));
    }
    validate_rounding(rows.rounding, width, "attention key rounding")
}

fn validate_pooled(
    rows: &PooledRows,
    width: u64,
    hidden: u64,
    role: &str,
) -> Result<(), DefinitionError> {
    let pooled = match &rows.pool {
        Pool::Identity => rows.rate == 1,
        Pool::Mean => rows.rate >= 2,
        Pool::SoftmaxGated { gate, position } => {
            expect_shape(gate, &[width, hidden], role)?;
            if let Some(position) = position {
                expect_shape(position, &[rows.rate, width], role)?;
            }
            rows.rate >= 2
        }
    };
    if !pooled {
        return Err(DefinitionError::new(format!("{role}: pool and rate disagree")));
    }
    expect_shape(&rows.projection, &[width, hidden], role)?;
    match &rows.norm {
        PoolNorm::Pooled(norm) => validate_rms(norm, width, role)?,
        PoolNorm::Token { norm, bias } => {
            expect_shape(&norm.weight, &[width], role)?;
            positive_epsilon(norm.epsilon)?;
            expect_shape(bias, &[width], role)?;
        }
    }
    validate_rounding(rows.rounding, width, role)
}

fn validate_rounding(rounding: RowRounding, width: u64, role: &str) -> Result<(), DefinitionError> {
    match rounding {
        RowRounding::None => Ok(()),
        RowRounding::Block(block) => {
            let floor = block.amax_floor as f32;
            // The element's largest code (`rounding.seismic`).
            let m = match block.element {
                BlockElement::E4M3 => 448.0f32,
                BlockElement::E2M1 => 6.0f32,
            };
            // The floor's scale must be nonzero, or an all-zero run divides
            // 0 by 0. A power-of-two scale is the power of two at or above
            // floor / m, which must be a normal f32: the GPUs' arithmetic
            // flushes a subnormal quotient to zero before its power of two
            // is taken. An E4M3 scale is the
            // nearest E4M3 code of floor / m (ties to even), zero at or below
            // half the least subnormal code 2^-9.
            let scale_vanishes = match block.scale {
                BlockScale::Ue8m0 => floor / m < f32::MIN_POSITIVE,
                BlockScale::E4M3 => floor / m <= 2.0f32.powi(-10),
            };
            if block.block == 0
                || !width.is_multiple_of(block.block)
                || block.amax_floor <= 0.0
                // The kernels take the floor as f32: it must stay a normal one.
                || !floor.is_normal()
                || scale_vanishes
            {
                return Err(DefinitionError::new(format!("{role}: invalid block rounding")));
            }
            Ok(())
        }
    }
}

fn validate_indexer(
    indexer: &Indexer,
    source: &HistorySource,
    attention: &Attention,
    hidden: u64,
) -> Result<(), DefinitionError> {
    let rotary = match &attention.rotary {
        Rotary::None => 0,
        Rotary::Interleaved { width, .. } => *width,
        Rotary::Table { pairs, .. } => 2 * pairs.len() as u64,
    };
    if [indexer.top, indexer.heads, indexer.width].contains(&0)
        || rotary > indexer.width
        || !indexer.scale.is_finite()
        || indexer.scale <= 0.0
    {
        return Err(DefinitionError::new("invalid selected history geometry"));
    }
    let input = match (&indexer.query.input, &attention.query) {
        (IndexerInput::Hidden, _) => hidden,
        (IndexerInput::QueryRank, QueryProjection::LowRank { down, .. }) => down.shape[0],
        (IndexerInput::QueryRank, QueryProjection::Full(_)) => {
            return Err(DefinitionError::new(
                "indexer reading the query rank of a full-rank query",
            ));
        }
    };
    if let Some(pre_norm) = &indexer.query.pre_norm {
        expect_shape(&pre_norm.weight, &[input], "indexer query pre-norm weight")?;
        expect_shape(&pre_norm.bias, &[input], "indexer query pre-norm bias")?;
        positive_epsilon(pre_norm.epsilon)?;
    }
    expect_shape(
        &indexer.query.projection,
        &[checked_product(&[indexer.heads, indexer.width])?, input],
        "indexer query",
    )?;
    validate_head_norm(
        &indexer.query.norm,
        indexer.heads,
        indexer.width,
        "indexer query norm",
    )?;
    validate_rounding(indexer.query.rounding, indexer.width, "indexer query rounding")?;
    if let HeadWeights::Projected(weight) = &indexer.head_weights {
        expect_shape(weight, &[indexer.heads, hidden], "indexer head weights")?;
    }
    // A pool is produced over a pooled source's own rows by the indexer that
    // keeps their keys; its restrictions are checked against it
    // (`validate_shared_sources`).
    if let Candidates::Produce { blocks, block_units } = indexer.candidates {
        let owns_keys = matches!(indexer.keys, IndexerKeys::Latent { .. });
        let pooled = matches!(source.rows, HistoryRows::Own(RowProducer::Pooled(_)));
        if blocks == 0 || block_units == 0 || !owns_keys || !pooled {
            return Err(DefinitionError::new(
                "a candidate pool is produced over its own pooled rows and keys, in blocks of units",
            ));
        }
    }
    match (&indexer.keys, &source.rows) {
        // Pooled keys over a token source: each covers its group of tokens.
        (
            IndexerKeys::Pooled(keys),
            HistoryRows::Own(RowProducer::Projected(ProjectedRows {
                domain: TokenDomain::Token,
                ..
            })),
        ) => validate_pooled(keys, indexer.width, hidden, "indexer keys"),
        // One key per row of the layer's own pooled source.
        (
            IndexerKeys::Latent {
                projection,
                norm,
                rounding,
            },
            HistoryRows::Own(RowProducer::Pooled(_)),
        ) => {
            expect_shape(projection, &[indexer.width, attention.width], "indexer keys")?;
            validate_rms(norm, indexer.width, "indexer key norm")?;
            validate_rounding(*rounding, indexer.width, "indexer key rounding")
        }
        // Another layer's keys over the rows it owns and this layer shares
        // (`validate_shared_sources`).
        (IndexerKeys::Shared { .. }, HistoryRows::Shared { .. }) => Ok(()),
        _ => Err(DefinitionError::new(
            "indexer keys disagree with the rows they select",
        )),
    }
}

fn validate_ngram(input: &NGramInput, context: &Context) -> Result<(), DefinitionError> {
    let ResidualForm::HyperConnections(HyperConnections { streams, .. }) = context.residual else {
        return Err(DefinitionError::new("n-gram input without hyper-connections"));
    };
    let hash = &input.hash;
    let heads = hash.heads()?;
    let rows = input.table.shape.first().copied().unwrap_or(0);
    let heads_in_table = hash.sizes.iter().zip(&hash.offsets).all(|(size, offset)| {
        *size > 0 && offset.checked_add(*size).is_some_and(|end| end <= rows)
    });
    let mapped = hash
        .token_map
        .as_ref()
        .is_none_or(|map| map.vocabulary() == context.vocabulary);
    let hashed = hash.hashed_vocabulary(context.vocabulary);
    // Every product `id · multiplier` of a hashed id is exact in u64.
    let exact = hash
        .multipliers
        .iter()
        .all(|multiplier| *multiplier > 0 && multiplier.checked_mul(hashed).is_some());
    let mixing = input
        .mixing
        .as_ref()
        .is_none_or(|mixing| mixing.kernel >= 2 && mixing.dilation > 0);
    if heads == 0
        || input.width == 0
        || hash.multipliers.len() as u64 != hash.context + 1
        || hash.sizes.len() as u64 != heads
        || hash.offsets.len() as u64 != heads
        || !heads_in_table
        || !mapped
        || !exact
        || hash.fill >= hashed
        || hash.boundary.is_some_and(|boundary| boundary >= context.vocabulary)
        || !mixing
    {
        return Err(DefinitionError::new("invalid n-gram input geometry"));
    }
    positive_epsilon(input.epsilon)?;
    let embedding = checked_product(&[heads, input.width])?;
    let wide = checked_product(&[*streams, context.hidden])?;
    expect_shape(&input.table, &[rows, input.width], "n-gram table")?;
    expect_shape(&input.key, &[wide, embedding], "n-gram key")?;
    expect_shape(&input.value, &[context.hidden, embedding], "n-gram value")?;
    match &input.gate {
        NGramGate::Norms { key, query } => {
            expect_shape(key, &[wide], "n-gram key norm")?;
            expect_shape(query, &[wide], "n-gram query norm")?;
        }
        NGramGate::Product(weight) => expect_shape(weight, &[wide], "n-gram gate")?,
    }
    match &input.mixing {
        None => Ok(()),
        Some(mixing) => {
            expect_shape(&mixing.norm, &[wide], "n-gram convolution norm")?;
            expect_shape(&mixing.taps, &[wide, mixing.kernel], "n-gram convolution")
        }
    }
}

fn validate_gated_delta(delta: &GatedDelta, hidden: u64) -> Result<(), DefinitionError> {
    let dv = delta.value_width();
    let p = delta.householder_steps;
    if delta.convolution_width < 2
        || delta.key_heads == 0
        || delta.value_heads == 0
        || delta.width == 0
        || dv == 0
        || p == 0
        || !delta.value_heads.is_multiple_of(delta.key_heads)
    {
        return Err(DefinitionError::new("invalid gated delta geometry"));
    }
    positive_epsilon(delta.key_norm_epsilon)?;
    let channels = delta.channels()?;
    let inner = checked_product(&[delta.value_heads, dv])?;
    let heads = delta.value_heads;
    let beta_rows = checked_product(&[p, heads])?;
    expect_shape(
        &delta.query_key_value,
        &[channels, hidden],
        "gated delta query/key/value projection",
    )?;
    expect_shape(
        &delta.convolution,
        &[channels, delta.convolution_width],
        "gated delta convolution",
    )?;
    expect_shape(&delta.beta, &[beta_rows, hidden], "gated delta beta")?;
    match &delta.decay {
        RecurrentDecay::PerHead {
            alpha,
            time_bias,
            decay,
            decay_min,
        } => {
            if decay_min.is_some_and(|min| !min.is_finite() || min > 0.0) {
                return Err(DefinitionError::new(
                    "gated delta decay min must be finite and non-positive",
                ));
            }
            expect_shape(alpha, &[heads, hidden], "gated delta alpha")?;
            expect_shape(time_bias, &[heads], "gated delta time bias")?;
            expect_shape(decay, &[heads], "gated delta decay")?;
        }
        RecurrentDecay::PerChannel {
            projection,
            bias,
            decay,
            gate: DecayGate::BoundedSigmoid { lower },
        } => {
            if delta.is_delta_product() {
                return Err(DefinitionError::new(
                    "per-channel decay does not support delta-product extensions",
                ));
            }
            if !lower.is_finite() || *lower >= 0.0 {
                return Err(DefinitionError::new(
                    "gated delta decay lower bound must be finite and negative",
                ));
            }
            validate_low_rank_projection(projection, inner, hidden, "gated delta decay projection")?;
            expect_shape(bias, &[inner], "gated delta decay bias")?;
            expect_shape(decay, &[heads], "gated delta decay")?;
        }
    }
    match &delta.output_gate.projection {
        GateProjection::Full(gate) => expect_shape(gate, &[inner, hidden], "gated delta gate")?,
        GateProjection::LowRank(gate) => {
            validate_low_rank_projection(gate, inner, hidden, "gated delta gate")?
        }
    }
    let norm_width = match delta.gate_norm_order {
        GateNormOrder::NormBeforeGate => dv,
        GateNormOrder::GateBeforeNorm => inner,
    };
    validate_rms(&delta.norm, norm_width, "gated delta norm")?;
    expect_shape(&delta.output, &[hidden, inner], "gated delta output")
}

/// `projection` maps `input` columns to `output` rows through a nonzero rank.
fn validate_low_rank_projection(
    projection: &LowRank,
    output: u64,
    input: u64,
    role: &str,
) -> Result<(), DefinitionError> {
    let rank = projection.down.shape.first().copied().unwrap_or(0);
    if rank == 0 {
        return Err(DefinitionError::new(format!("{role} has no rank")));
    }
    expect_shape(&projection.down, &[rank, input], role)?;
    expect_shape(&projection.up, &[output, rank], role)
}

fn validate_state_space(space: &StateSpace, hidden: u64) -> Result<(), DefinitionError> {
    if [
        space.heads,
        space.head_width,
        space.state,
        space.groups,
        space.norm_group,
    ]
    .contains(&0)
        || space.convolution_width < 2
        || !space.heads.is_multiple_of(space.groups)
    {
        return Err(DefinitionError::new("invalid state space geometry"));
    }
    let inner = space.inner()?;
    let channels = space.channels()?;
    if !inner.is_multiple_of(space.norm_group) {
        return Err(DefinitionError::new("invalid state space norm group"));
    }
    expect_shape(
        &space.projection,
        &[space.projection_rows()?, hidden],
        "state space input projection",
    )?;
    expect_shape(
        &space.convolution,
        &[channels, space.convolution_width],
        "state space convolution",
    )?;
    expect_shape(
        &space.convolution_bias,
        &[channels],
        "state space convolution bias",
    )?;
    for (weight, role) in [
        (&space.time_bias, "state space time bias"),
        (&space.decay, "state space decay"),
        (&space.skip, "state space skip"),
    ] {
        expect_shape(weight, &[space.heads], role)?;
    }
    validate_rms(&space.norm, inner, "state space norm")?;
    expect_shape(&space.output, &[hidden, inner], "state space output")
}

fn validate_routed(routed: &RoutedFfn, context: &Context) -> Result<(), DefinitionError> {
    let hidden = context.hidden;
    if [routed.experts, routed.selected, routed.intermediate].contains(&0)
        || routed.selected > routed.experts
        || !routed.router.scale.is_finite()
        || routed.router.scale <= 0.0
    {
        return Err(DefinitionError::new("invalid expert geometry"));
    }
    let router = &routed.router;
    expect_shape(&router.weight, &[routed.experts, hidden], "expert router")?;
    if let RouterInput::Residual(norm) = &router.input {
        validate_rms(norm, hidden, "expert router input norm")?;
    }
    match &router.selection {
        ExpertSelection::TopK { bias, bias_space } => {
            if let Some(bias) = bias {
                expect_shape(bias, &[routed.experts], "expert selection bias")?;
            }
            if *bias_space == RouterBiasSpace::Logit {
                if bias.is_none() || router.score != ScoreFunction::Sigmoid {
                    return Err(DefinitionError::new(
                        "logit-space router bias requires sigmoid scoring and a selection bias",
                    ));
                }
            }
        }
    }
    if let Some(bias) = &router.media_bias {
        expect_shape(bias, &[routed.experts], "media-row expert selection bias")?;
    }
    let expert_hidden = routed.expert_hidden(hidden);
    validate_up(
        &routed.expert_up,
        &[routed.experts, routed.intermediate, expert_hidden],
        "routed expert",
    )?;
    expect_shape(
        &routed.expert_down,
        &[routed.experts, expert_hidden, routed.intermediate],
        "routed expert down projection",
    )?;
    if let Some(scale) = &routed.expert_scale {
        expect_shape(scale, &[routed.experts], "routed expert scale")?;
    }
    if let Some(norm) = &routed.expert_output_norm {
        if !norm.epsilon.is_finite() || norm.epsilon <= 0.0 {
            return Err(DefinitionError::new("invalid routed expert output norm epsilon"));
        }
        expect_shape(
            &norm.weight,
            &[routed.experts, expert_hidden],
            "routed expert output norm",
        )?;
    }
    if let Some(RoutedInputBasis::Rht256 { .. } | RoutedInputBasis::Wht256) = routed.input_basis {
        if !expert_hidden.is_multiple_of(256) || !routed.intermediate.is_multiple_of(256) {
            return Err(DefinitionError::new(format!(
                "input basis rotation requires expert hidden ({expert_hidden}) and intermediate ({}) to be divisible by 256",
                routed.intermediate
            )));
        }
    }
    if let Some(latent) = &routed.latent {
        if latent.width == 0 {
            return Err(DefinitionError::new("invalid latent expert width"));
        }
        expect_shape(&latent.down, &[latent.width, hidden], "latent expert down")?;
        if let Some(norm) = &latent.norm {
            validate_rms(norm, latent.width, "latent expert norm")?;
        }
        expect_shape(&latent.up, &[hidden, latent.width], "latent expert up")?;
    }
    if let Some(shared) = &routed.shared {
        if shared.intermediate == 0 {
            return Err(DefinitionError::new("invalid shared expert geometry"));
        }
        validate_up(&shared.up, &[shared.intermediate, hidden], "shared expert")?;
        expect_shape(
            &shared.down,
            &[hidden, shared.intermediate],
            "shared expert down projection",
        )?;
        if let SharedExpertGate::Sigmoid(gate) = &shared.gate {
            expect_shape(gate, &[hidden], "shared expert gate")?;
        }
        if let Some(norm) = &shared.output_norm {
            validate_rms(norm, hidden, "shared expert output norm")?;
        }
    }
    if let Some(shortcut) = &routed.routed_input {
        validate_rms(&shortcut.norm, hidden, "routed shortcut input norm")?;
        match (context.residual, &shortcut.stream_read) {
            (
                ResidualForm::HyperConnections(HyperConnections {
                    streams,
                    mixing: HyperConnectionMixing::Static,
                }),
                Some(read),
            ) => {
                expect_shape(read, &[*streams], "routed shortcut stream read")?;
            }
            (ResidualForm::Single, None) => {}
            _ => {
                return Err(DefinitionError::new(
                    "routed shortcut input disagrees with the residual form",
                ));
            }
        }
    }
    Ok(())
}

fn validate_up(up: &FeedForwardUp, shape: &[u64], role: &str) -> Result<(), DefinitionError> {
    if let FeedForwardUp::Gated {
        activation,
        limit: Some(GluLimit::Softcap { .. }),
        ..
    } = up
    {
        if *activation != ActivationFunction::Silu {
            return Err(DefinitionError::new(
                "softcapped gated expansion requires SiLU activation",
            ));
        }
    }
    if let FeedForwardUp::Plain {
        activation,
        limit: Some(cap),
        ..
    } = up
    {
        if *activation != ActivationFunction::ReluSquared {
            return Err(DefinitionError::new(
                "softcapped plain expansion requires ReLU² activation",
            ));
        }
        if (cap.bits_f32() & 0xFFFF) != 0 {
            return Err(DefinitionError::new(
                "softcapped plain expansion cap must be exact in BF16",
            ));
        }
    }
    if let Some(gate) = up.gate() {
        expect_shape(gate, shape, &format!("{role} gate projection"))?;
    }
    expect_shape(up.up(), shape, &format!("{role} up projection"))
}

pub(crate) fn validate_head_norm(
    norm: &HeadNorm,
    heads: u64,
    width: u64,
    role: &str,
) -> Result<(), DefinitionError> {
    match norm {
        HeadNorm::None => Ok(()),
        HeadNorm::Rms(norm) => validate_rms(norm, width, role),
        HeadNorm::L2Clip {
            threshold,
            epsilon,
            scale,
        } => {
            let t = *threshold as f32;
            if !threshold.is_finite() || *threshold <= 0.0 || !t.is_finite() || t <= 0.0 {
                return Err(DefinitionError::new("invalid L2 clip threshold"));
            }
            positive_epsilon(*epsilon)?;
            if let Some(scale) = scale {
                expect_shape(scale, &[heads, width], role)?;
            }
            Ok(())
        }
    }
}

pub(crate) fn validate_rms(norm: &RmsNorm, width: u64, role: &str) -> Result<(), DefinitionError> {
    expect_shape(&norm.weight, &[width], role)?;
    positive_epsilon(norm.epsilon)
}

pub(crate) fn validate_exit_norm(
    norm: &ExitNorm,
    context: &Context,
    role: &str,
) -> Result<(), DefinitionError> {
    match (norm, context.residual) {
        (ExitNorm::Rms(norm), ResidualForm::Single) => validate_rms(norm, context.hidden, role),
        (ExitNorm::Layer(norm), ResidualForm::Single) => {
            expect_shape(&norm.weight, &[context.hidden], role)?;
            positive_epsilon(norm.epsilon)
        }
        (ExitNorm::HyperConnectionHead(exit), ResidualForm::HyperConnections(_)) => {
            match &exit.site {
                ExitSite::Own(site) => {
                    validate_low_rank(site, context, role)?;
                    if site.inject.is_some() {
                        return Err(DefinitionError::new(format!(
                            "{role} injects into no stream"
                        )));
                    }
                }
                ExitSite::PreviousSite => {
                    if !matches!(
                        context.residual,
                        ResidualForm::HyperConnections(HyperConnections {
                            mixing: HyperConnectionMixing::Sinkhorn {
                                input: SinkhornInput::PreviousSite,
                                ..
                            },
                            ..
                        })
                    ) {
                        return Err(DefinitionError::new(format!(
                            "{role} reads the previous site's coefficients without Sinkhorn mixing that carries them"
                        )));
                    }
                }
                ExitSite::Mean => {}
                ExitSite::Static { read } => {
                    let ResidualForm::HyperConnections(HyperConnections {
                        streams,
                        mixing: HyperConnectionMixing::Static,
                    }) = context.residual
                    else {
                        return Err(disagreement(role));
                    };
                    expect_shape(read, &[*streams], role)?;
                }
            }
            validate_mixed_norm(exit.norm.as_ref(), context, role)
        }
        (ExitNorm::BlockAttention { query, norm }, ResidualForm::BlockAttention { .. }) => {
            expect_shape(query, &[context.hidden], "block-attention exit query")?;
            validate_rms(norm, context.hidden, role)
        }
        _ => Err(DefinitionError::new(format!(
            "{role} disagrees with the residual form"
        ))),
    }
}

fn positive_epsilon(epsilon: f64) -> Result<(), DefinitionError> {
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(DefinitionError::new("invalid normalization epsilon"));
    }
    Ok(())
}

#[cfg(test)]
mod ngram_hash_tests {
    use super::*;

    #[test]
    fn rows_with_media_blocks_lookback_and_matches_chunked_splits() {
        let hash = NGramHash {
            context: 2,
            heads_per_order: 2,
            multipliers: vec![31, 131, 521],
            sizes: vec![97, 101, 103, 107],
            offsets: vec![0, 97, 198, 301],
            token_map: None,
            fill: 7,
            boundary: None,
            media: NGramMedia::Blocking,
        };
        let seq_a = [Some(5), Some(11), Some(19), None, None, Some(23), Some(29), Some(31)];
        let seq_b = [Some(41), Some(43), Some(47), None, None, Some(23), Some(29), Some(31)];

        // Uninterrupted vs split right at the media->text transition.
        let whole = hash.rows_with_media(&[], &seq_a);
        let chunk1 = hash.rows_with_media(&[], &seq_a[..5]);
        let chunk2 = hash.rows_with_media(&seq_a[3..5], &seq_a[5..]);
        let mut combined = chunk1;
        combined.extend(chunk2);
        assert_eq!(combined, whole, "chunked split at media->text boundary must match uninterrupted");

        // Post-image rows match a fresh sequence starting at `[23, 29, 31]` and are
        // invariant to pre-image tokens (`seq_b`).
        let post_from_a = hash.rows_with_media(&seq_a[3..5], &seq_a[5..]);
        let post_from_b = hash.rows_with_media(&seq_b[3..5], &seq_b[5..]);
        let post_fresh = hash.rows(&[], &[23, 29, 31]);
        assert_eq!(post_from_a, post_fresh);
        assert_eq!(post_from_b, post_fresh);
    }
}
