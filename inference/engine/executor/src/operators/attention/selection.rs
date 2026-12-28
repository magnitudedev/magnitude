//! The graph of a layer's own indexer (`Selection::Own(Indexer)`) over a
//! pooled source whose key plane shares the source's `Block` domain: the
//! keys of the rows the producer completes (`indexer_keys`, from the key
//! projection of the producer's pre-rotary latent; none for keys shared
//! with the indexer that writes them), each row's scores over its row list
//! (`indexer_score`, from the query projection of `qr` or `x` and, when
//! projected, the head weights of `x`), and its picks (`rows_topk`): the
//! `selected_rows` port attention reads, `[rows, top]` plane rows ascending
//! by position, -1 padded, indexed by class row.
//!
//! A row's list is its visible spans of the Block read, or the candidate
//! pool an earlier indexer over the same rows produced from its scores
//! ([`candidate_pool`]: `candidate_blocks`, `rows_topk` over the blocks,
//! `candidate_rows`).
//!
//! Every projection is `attention_project`'s first segment over its own
//! input under its own norm (the query's `norm`, the input norm for `x`,
//! none for the latent, the producer's for rate-1 tokens), published in the activation element, from which
//! the indexer entries compute in F32.

use super::graph::{query_operand_dimensions, query_projection_dimensions};
use crate::operators::scalar;
use super::split::IndexedPart;
use crate::CandidatePool;
use crate::planning::axis;
use crate::operators::InputForm;
use crate::programs::graph::{GraphError, draft::GraphDraft};
use crate::programs::native_constants::GraphConstant;
use crate::programs::native_target_graph::WeightOperands;
use crate::planning::RoundingArguments;
use magnitude_kernels::{
    attention_project, block_fwht_256, candidate_blocks, candidate_rows, indexer_keys,
    indexer_score, rows_topk, vision_norm,
};
use magnitude_family_contracts::{IndexerInput, InputBasis};
use seismic::{Argument, Dim, Element, NativePort, WorkflowTensor, WorkflowTensorView};

/// The elements an indexer's projections are specialized at, the one
/// assignment preparation and the checked graphs share: its query over its
/// input (`x` under the input norm, or the low-rank query's `qr` under that
/// query's norm, of `query_rank` rows) and its head weights over `x`. Each
/// reads its input in A and is published in A, from which the indexer
/// entries compute in F32.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct IndexerElements {
    pub indexer: crate::IndexerBinding,
    /// The `qr` rows' width for a query over them; none over `x`.
    pub query_rank: Option<u64>,
    /// Optional `(input_norm, pre_norm_weight, pre_norm_bias)` elements when
    /// `IndexerQuery::pre_norm` is present.
    pub pre_norm: Option<(Element, Element, Element)>,
    /// Separate query projection elements; `None` when fused into the main
    /// 6-segment `attention_project`.
    pub query_project: Option<[(&'static str, Element); 10]>,
    pub weights_project: Option<[(&'static str, Element); 10]>,
}

impl IndexerElements {
    /// `indexer`'s elements in `binding`. A query over `qr` reads the
    /// low-rank query's rows, which `Decoder::validate` holds such an
    /// indexer to. When `query_fused` is true, the query projection runs as
    /// segment 4 of the main `attention_project` and needs no separate entry.
    pub(crate) fn of(
        binding: crate::AttentionBinding,
        indexer: crate::IndexerBinding,
        query_fused: bool,
    ) -> Self {
        let activation = binding.activation;
        let (query_rank, query_norm) = match indexer.input {
            IndexerInput::Hidden => (None, binding.norm),
            IndexerInput::QueryRank => {
                let low_rank = binding
                    .low_rank_query
                    .expect("a validated indexer over the query rank has a low-rank query");
                (Some(low_rank.rank), low_rank.norm)
            }
        };
        let pre_norm = indexer
            .pre_norm
            .map(|(weight, bias)| (query_norm, weight, bias));
        let query_project_norm = if pre_norm.is_some() || binding.needs_external_rht_iq() {
            Element::f32()
        } else {
            query_norm
        };
        Self {
            indexer,
            query_rank,
            pre_norm,
            query_project: (!query_fused)
                .then(|| segment(activation, query_project_norm, indexer.query, activation)),
            weights_project: indexer
                .head_weights
                .map(|weights| segment(activation, binding.norm, weights, activation)),
        }
    }

    /// Whether the indexer produces a candidate pool.
    pub(crate) fn produces(&self) -> bool {
        matches!(self.indexer.candidates, crate::CandidatesBinding::Produce(_))
    }
}

/// `attention_project`'s elements for one projection through `weight` under
/// the input norm `norm`, every absent segment a zero-row view of `weight`
/// at its element: its input in `activation`, published in `published`.
pub(crate) fn segment(
    activation: Element,
    norm: Element,
    weight: Element,
    published: Element,
) -> [(&'static str, Element); 10] {
    [
        ("NW", norm),
        ("QW", weight),
        ("GW", weight),
        ("KW", weight),
        ("VW", weight),
        ("IQW", weight),
        ("IKW", weight),
        ("A", activation),
        ("Y", published),
        ("IY", published),
    ]
}

/// Entries applying an indexer query's input RMSNorm (when the input arrives
/// un-normalized) followed by its centered LayerNorm (`IndexerQuery::pre_norm`).
pub(crate) struct IndexerPreNormEntries<'a, G: GraphDraft + 'a> {
    pub input_norm: G::Binding<'a, vision_norm::Entry>,
    pub pre_norm: G::Binding<'a, vision_norm::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for IndexerPreNormEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for IndexerPreNormEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The indexer's entries at one graph class.
pub(crate) struct IndexerEntries<'a, G: GraphDraft + 'a> {
    /// Optional pre-projection norms (`IndexerQuery::pre_norm`).
    pub query_pre_norm: Option<IndexerPreNormEntries<'a, G>>,
    /// Its projections, each bound to its own weight's and input norm's
    /// elements and by row range: the query's (`None` when fused into the
    /// main 6-segment `attention_project`) and, for projected head weights,
    /// the head weights'.
    pub query_project: Option<G::Ranged<'a, attention_project::Entry>>,
    pub weights_project: Option<G::Ranged<'a, attention_project::Entry>>,
    pub score: G::Binding<'a, indexer_score::Entry>,
    pub topk: G::Binding<'a, rows_topk::Entry>,
    /// A producing indexer's candidate pool ([`candidate_pool`]).
    pub candidates: Option<CandidateEntries<'a, G>>,
}

impl<'a, G: GraphDraft + 'a> Copy for IndexerEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for IndexerEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The candidate pool's entries: its block scores and its rows (the
/// blocks are picked by the indexer's `rows_topk`).
pub(crate) struct CandidateEntries<'a, G: GraphDraft + 'a> {
    pub blocks: G::Binding<'a, candidate_blocks::Entry>,
    pub rows: G::Binding<'a, candidate_rows::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for CandidateEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for CandidateEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// A projection's weight, its operands and the norm of its input rows
/// (`[width]`, or a zero-row view for none).
pub(crate) struct Projection<'v> {
    pub weight: &'v WorkflowTensor,
    pub operands: &'v WeightOperands,
    pub norm: &'v WorkflowTensorView,
    pub epsilon: Argument<f32>,
}

/// One projection input: F32 rows `[rows, parts · width]` in `form`.
pub(crate) struct ProjectionInput<'v> {
    pub rows: &'v WorkflowTensorView,
    pub width: Dim,
    pub form: InputForm,
}

/// The write of the keys of the rows a producer completes, by the indexer
/// keeping its own (`IndexerKeys::Latent`).
pub(crate) struct KeyWrite<'v, 'a, G: GraphDraft + 'a> {
    /// The key projection, bound to its weight's element, by row range,
    /// and the write.
    pub project: G::Ranged<'a, attention_project::Entry>,
    pub write: G::Binding<'a, indexer_keys::Entry>,
    /// The F32 rows `[rows, W]` the key projection forms the producer's
    /// pre-rotary latent from (the latent itself, or at rate 1 the tokens'
    /// rows, whose input norm is the producer's), the key-plane row each
    /// row completes (`[rows]`, -1 for none) and that unit's first token's
    /// coordinates (`[rows, 4]`).
    pub latent: ProjectionInput<'v>,
    pub latent_rows: &'v WorkflowTensorView,
    pub latent_coordinates: &'v WorkflowTensorView,
    /// The key projection (under the latent's input norm, if any) and the
    /// keys' norm `[1, width]`.
    pub key: Projection<'v>,
    pub key_norm: &'v WorkflowTensorView,
}

/// The indexer's inputs at one graph class.
pub(crate) struct IndexerInputs<'v, 'a, G: GraphDraft + 'a> {
    /// The query projection's input (`qr` or `x`, as the indexer's
    /// `IndexerInput` names) and its projection under the query's norm.
    pub query_input: ProjectionInput<'v>,
    pub query: Projection<'v>,
    /// Optional `(weight, bias)` for `IndexerQuery::pre_norm`.
    pub query_pre_norm: Option<(&'v WorkflowTensor, &'v WorkflowTensor)>,
    /// Optional F32 `block_fwht_256` rotation applied after `query_pre_norm` when
    /// `IndexerQuery` is a trellis weight with `pre_norm` and non-static basis.
    pub query_rht: Option<(G::Binding<'a, block_fwht_256::Entry>, InputBasis)>,
    /// Static `RHT` mode fused directly into unfused `IndexerQuery` `attention_project` (`0` = none).
    pub query_fused_rht: u64,
    /// Pre-projected query rows `[rows, heads * width]` in A when fused into
    /// the main 6-segment `attention_project`.
    pub preprojected_query: Option<WorkflowTensor>,
    /// The query heads' own norm `[1, width]` (`IndexerQuery::norm`), if any.
    pub query_norm: Option<&'v WorkflowTensorView>,
    /// The layer's input `x` and the head weights' projection under the
    /// input norm, for `HeadWeights::Projected`.
    pub head_weights: Option<(ProjectionInput<'v>, Projection<'v>)>,
    /// The keys' write; none for keys the indexer shares.
    pub write: Option<KeyWrite<'v, 'a, G>>,
    /// The query rows' coordinates `[rows, 4]` and the attention's rotary
    /// table (components, frequencies, amplitudes) in its layout.
    pub coordinates: &'v WorkflowTensorView,
    pub rotary: [&'v WorkflowTensor; 3],
    pub rotary_adjacent: bool,
    pub rotary_trailing: bool,
    /// The key plane, the pooled source's Block-domain component.
    pub keys: &'v mut NativePort,
    /// Each row's list over the key plane (`[rows, R, 2]` spans: the
    /// source's visible rows, or a candidate pool's) and its complete units
    /// (`[rows]`).
    pub spans: &'v WorkflowTensorView,
    pub complete: &'v WorkflowTensorView,
}

/// What an indexer's picks name: the key-plane rows of its list (a pooled
/// source's, which attention reads through `selected_rows`), or the
/// ordinals of a row's units, `rows_topk` over each row's unit list
/// (`[rows, 1, 2]`, `[0, c)`), which a token source's reads take
/// (`unit_reads`).
#[derive(Clone, Copy)]
pub(crate) enum Picks<'v> {
    Rows,
    Units(&'v WorkflowTensorView),
}

/// The extents of one class of the indexer `indexed`.
#[derive(Clone, Debug)]
pub(crate) struct IndexerClass<'s> {
    pub indexed: IndexedPart<'s>,
    pub rows: Dim,
    /// Spans per row of its lists (`R`).
    pub spans: Dim,
    /// Scores per row (`N`): at least the longest list a row of the class
    /// can have.
    pub scores: Dim,
    /// The rotary pairs of the attention's head width.
    pub rotary_pairs: Dim,
}

impl IndexerClass<'_> {
    /// `indexer_score`'s dimensions for this class: with a query norm
    /// (`NQ`), projected head weights (`HW`) and the rotary layout.
    pub(crate) fn score_dimensions(
        &self,
        query_norm: bool,
        head_weights: bool,
        rotary_adjacent: bool,
        rotary_trailing: bool,
    ) -> [(&'static str, Dim); 11] {
        let source = self.indexed.source;
        let (heads, width, pairs) = (&source.heads, &source.width, &self.rotary_pairs);
        [
            ("M", self.rows.clone()),
            ("H", heads.clone()),
            ("NQ", axis(query_norm)),
            ("HW", if head_weights { heads.clone() } else { Dim::from(0) }),
            ("TB", source.plane.rows.clone()),
            ("R", self.spans.clone()),
            ("N", self.scores.clone()),
            ("P", pairs.clone()),
            ("S", width - pairs * 2),
            ("RA", axis(rotary_adjacent)),
            ("RT", axis(rotary_trailing)),
        ]
    }
}

/// Target workspace budget for the sparse indexer's `[chunk_m, N]` F32 score
/// table. Chosen from problem geometry alone (no device-specific branches):
/// decode/verify (`M <= 16`) and short contexts (`<= 64K`) fit in 1 chunk
/// (`M * N * 4 <= INDEXER_SCORE_TILE_BUDGET_BYTES`) and emit the exact untiled
/// graph; long-context prefill tiles `0..M` in steps of `chunk_m` so every
/// chunk's score and candidate-block workspace aliases onto the same ~144 MiB
/// slice.
const INDEXER_SCORE_TILE_BUDGET_BYTES: u64 = 128 * 1024 * 1024;

const fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Smallest leading-row quantum whose byte stride is a multiple of
/// `seismic::sizing::BUFFER_ALIGNMENT` given a guaranteed byte divisor of one
/// row (`row_bytes_divisor > 0`).
const fn aligned_row_step(row_bytes_divisor: u64) -> u64 {
    let align = seismic::sizing::BUFFER_ALIGNMENT;
    align / gcd_u64(align, if row_bytes_divisor == 0 { 1 } else { row_bytes_divisor })
}

/// Minimum aligned row step for a pooled indexer's `store_slice` outputs:
/// `picks` (`[M, top]` i32) and, when producing a candidate pool, `pool`
/// (`[M, blocks + R, 2]` i32, whose row bytes are always a multiple of 8
/// regardless of `R`).
const fn pooled_align_rows(top: u64, produces: bool) -> u64 {
    let picks = aligned_row_step(top.saturating_mul(4));
    if produces {
        let pool = aligned_row_step(8);
        if picks > pool { picks } else { pool }
    } else {
        picks
    }
}

/// Minimum aligned row step for a selected token read's `store_slice` outputs:
/// `bitmap` (`[M, words]` u32) and `segments` (`[M, ..., 2]` i32).
const fn selected_align_rows(words: u64) -> u64 {
    let bitmap = aligned_row_step(words.saturating_mul(4));
    let segments = aligned_row_step(8);
    if bitmap > segments { bitmap } else { segments }
}

/// Row-tile step `chunk_m` for scoring `rows` query rows over `scores`
/// candidates per row, rounded to a power of two and aligned to `align_rows`
/// (itself a power-of-two divisor of `BUFFER_ALIGNMENT`).
fn indexer_row_tile(rows: u64, scores: u64, align_rows: u64) -> u64 {
    let align_rows = align_rows.max(1);
    let score_row_bytes = scores.saturating_mul(4);
    if rows == 0
        || score_row_bytes == 0
        || rows.saturating_mul(score_row_bytes) <= INDEXER_SCORE_TILE_BUDGET_BYTES
    {
        return rows;
    }
    let raw = INDEXER_SCORE_TILE_BUDGET_BYTES / score_row_bytes;
    let floored = if raw == 0 {
        1
    } else {
        1u64 << (63 - raw.leading_zeros())
    };
    floored.max(align_rows).next_multiple_of(align_rows).min(rows)
}

/// Row-tiling geometry for a sparse indexer (`scores` candidates per row and
/// minimum `BUFFER_ALIGNMENT`-aligned row step `align_rows`).
///
/// Single owner shared by graph builders (`attention::{graph, pooled}`) and
/// certified-group partitioners (`native_target_graph`, `native_head`) so
/// emitted tile loops and certification topology keys cannot drift.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct IndexerRowTiling {
    scores: u64,
    align_rows: u64,
}

impl IndexerRowTiling {
    /// Row-tiling geometry for a pooled index-list source (`attention::pooled`).
    pub(crate) const fn pooled(scores: u64, top: u64, produces: bool) -> Self {
        Self {
            scores,
            align_rows: pooled_align_rows(top, produces),
        }
    }

    /// Row-tiling geometry for a selected token read (`attention::graph::select`).
    pub(crate) const fn selected(words: u64, scores: u64) -> Self {
        Self {
            scores,
            align_rows: selected_align_rows(words),
        }
    }

    /// Row-tiling geometry for a selected read's [`crate::SelectionShape`].
    pub(crate) fn of_selection(shape: crate::SelectionShape) -> Self {
        Self::selected(shape.words, shape.units())
    }

    /// Row-tile step `chunk_m` emitted by the graph builder for `rows` query rows.
    pub(crate) fn row_tile(self, rows: u64) -> u64 {
        indexer_row_tile(rows, self.scores, self.align_rows)
    }

    /// Structural tile tag for certified-group partitioning: `0` when untiled
    /// (`chunks <= 1`), or `chunks` (`> 1`) when row-tiled.
    pub(crate) fn tile_tag(self, rows: u64) -> u64 {
        if rows == 0 {
            return 0;
        }
        let step = self.row_tile(rows);
        let chunks = rows.div_ceil(step);
        if chunks > 1 { chunks } else { 0 }
    }
}

/// What the indexer of one class computes: each row's scores over its list
/// (`[rows, N]` F32), and its picks (`[rows, top]` i32).
pub(crate) struct Indexed {
    pub scores: WorkflowTensor,
    pub picks: WorkflowTensor,
}

/// Full-batch projections and rotary/rounding inputs prepared once for a class,
/// ready to score either the whole batch (`0..M`) or aligned row chunks
/// (`start..end`) whose temporary score and candidate-block buffers alias in
/// Seismic's workspace arena.
pub(crate) struct PreparedScore<'s, 'v> {
    class: IndexerClass<'s>,
    query: WorkflowTensorView,
    has_head_weights: bool,
    head_weights: WorkflowTensorView,
    query_norm: WorkflowTensorView,
    query_epsilon: Argument<f32>,
    rotary: [&'v WorkflowTensor; 3],
    rotary_adjacent: bool,
    rotary_trailing: bool,
    coordinates: &'v WorkflowTensorView,
    keys: NativePort,
    spans: &'v WorkflowTensorView,
    complete: &'v WorkflowTensorView,
    form: WorkflowTensorView,
    none: WorkflowTensorView,
    query_rounding: RoundingArguments,
    slab_rows: Argument<u32>,
}

/// Writes the keys of the rows the producer completes (once for all `M` rows)
/// and projects the query and optional head weights once for all `M` rows.
pub(crate) fn prepare_score<'s, 'v, 'a, G: GraphDraft + 'a>(
    graph: &mut G,
    class: &IndexerClass<'s>,
    entries: IndexerEntries<'a, G>,
    inputs: IndexerInputs<'v, 'a, G>,
    constants: &mut Vec<GraphConstant>,
) -> Result<PreparedScore<'s, 'v>, GraphError> {
    let indexed = class.indexed;
    let source = indexed.source;
    let (rows, heads, width) = (&class.rows, &source.heads, &source.width);
    let pairs = &class.rotary_pairs;
    let slab_rows = scalar::<u32>(&source.plane.slab_rows, "slab rows")?;
    let rotary = [
        ("P", pairs.clone()),
        ("S", width - pairs * 2),
        ("RA", axis(inputs.rotary_adjacent)),
        ("RT", axis(inputs.rotary_trailing)),
    ];
    // Extent-only tensors: zero rows of the complete units' table.
    let none = inputs.complete.slice_leading(0, 0);
    let form = none.reshape(&[
        Dim::from(0),
        axis(inputs.rotary_adjacent),
        axis(inputs.rotary_trailing),
    ]);
    let [components, frequencies, amplitudes] = inputs.rotary;
    // The query heads' own norm (`[1, width]`) and its epsilon, or none
    // (zero rows of the absent F32 operand).
    let (query_norm, query_epsilon) = match (indexed.query_norm, inputs.query_norm) {
        (Some(epsilon), Some(weight)) => (weight.clone(), epsilon.f32()),
        (None, None) => (
            GraphConstant::absent(graph, constants)?
                .tensor()
                .reshape(&[Dim::from(0), width.clone()]),
            Argument::from(0.0),
        ),
        _ => return Err("an indexer's query norm and its weight disagree".into()),
    };
    // The completed rows' keys, before any row scores them: an indexer
    // keeping its own writes them, one sharing them reads its owner's.
    match (indexed.key_norm, &inputs.write) {
        (Some(key_epsilon), Some(write)) => {
            let rounding = RoundingArguments::of(indexed.key_rounding)?;
            let key = project(graph, write.project, rows, width.clone(), &write.latent, &write.key, 0, constants)?;
            graph.enqueue(
                write.write,
                &[
                    [("M", rows.clone()), ("TB", source.plane.rows.clone())].as_slice(),
                    &rotary,
                ]
                .concat(),
                indexer_keys::WorkflowArgs {
                    key: (&key).into(),
                    key_norm: write.key_norm.into(),
                    latent_rows: write.latent_rows.into(),
                    rotary_components: components.into(),
                    rotary_frequencies: frequencies.into(),
                    rotary_amplitudes: amplitudes.into(),
                    coordinates: write.latent_coordinates.into(),
                    keys: inputs.keys.tensor_mut().into(),
                    form: (&form).into(),
                    epsilon: key_epsilon.f32(),
                    block: rounding.block,
                    element: rounding.element,
                    scale: rounding.scale,
                    amax_floor: rounding.amax_floor,
                    slab_rows,
                },
            )?;
        }
        (None, None) => {}
        _ => return Err("an indexer's keys and their write disagree".into()),
    }
    let query = match inputs.preprojected_query {
        Some(query) => query,
        None => {
            let entry = entries
                .query_project
                .ok_or("an indexer without its query projection or preprojected query")?;
            match (entries.query_pre_norm, inputs.query_pre_norm, indexed.query_pre_norm) {
                (Some(pre_entries), Some((pn_weight, pn_bias)), Some(pn_eps)) => {
                    if inputs.query_input.form.parts != 1 {
                        return Err("indexer query pre_norm over multi-part mix partials is unsupported".into());
                    }
                    let in_width = &inputs.query_input.width;
                    let empty_order = GraphConstant::empty_of(
                        graph,
                        Element::i32(),
                        &[Dim::from(0u64), rows.clone()],
                        constants,
                    )?;
                    let normed_input = if inputs.query_input.form.normalized {
                        let empty_bias = GraphConstant::empty_of(
                            graph,
                            Element::f32(),
                            &[Dim::from(0u64), in_width.clone()],
                            constants,
                        )?;
                        let src = inputs
                            .query_input
                            .rows
                            .reshape(&[rows.clone(), Dim::from(1u64), in_width.clone()]);
                        let w = inputs.query.norm.reshape(&[Dim::from(1u64), in_width.clone()]);
                        graph
                            .enqueue(
                                pre_entries.input_norm,
                                &[
                                    ("C", rows.clone()),
                                    ("G", Dim::from(1u64)),
                                    ("H", in_width.clone()),
                                    ("NW", Dim::from(1u64)),
                                    ("NB", Dim::from(0u64)),
                                    ("NO", Dim::from(0u64)),
                                ],
                                vision_norm::WorkflowArgs {
                                    source: (&src).into(),
                                    weight: (&w).into(),
                                    bias: (&empty_bias).into(),
                                    order: (&empty_order).into(),
                                    epsilon: inputs.query.epsilon,
                                    centered: 0i32.into(),
                                    interleave: 0i32.into(),
                                    activation: 0i32.into(),
                                },
                            )?
                            .value
                            .reshape(&[rows.clone(), Dim::from(1u64), in_width.clone()])
                    } else {
                        inputs
                            .query_input
                            .rows
                            .reshape(&[rows.clone(), Dim::from(1u64), in_width.clone()])
                    };
                    let pre_normed = graph
                        .enqueue(
                            pre_entries.pre_norm,
                            &[
                                ("C", rows.clone()),
                                ("G", Dim::from(1u64)),
                                ("H", in_width.clone()),
                                ("NW", Dim::from(1u64)),
                                ("NB", Dim::from(1u64)),
                                ("NO", Dim::from(0u64)),
                            ],
                            vision_norm::WorkflowArgs {
                                source: (&normed_input).into(),
                                weight: (&pn_weight.reshape(&[Dim::from(1u64), in_width.clone()])).into(),
                                bias: (&pn_bias.reshape(&[Dim::from(1u64), in_width.clone()])).into(),
                                order: (&empty_order).into(),
                                epsilon: pn_eps.f32(),
                                centered: 1i32.into(),
                                interleave: 0i32.into(),
                                activation: 0i32.into(),
                            },
                        )?
                        .value;
                    let pre_normed = match inputs.query_rht {
                        Some((rht_f32, basis)) => {
                            let (seed, layer, role) = basis.dense_fwht_args();
                            let flat = pre_normed.reshape(&[rows.clone(), in_width.clone()]);
                            crate::operators::routed::graph::apply_rht_2d(
                                graph,
                                rht_f32,
                                &flat,
                                rows,
                                in_width,
                                seed.into(),
                                layer.into(),
                                role,
                            )?
                        }
                        None => pre_normed,
                    };
                    let empty_norm = GraphConstant::empty_of(
                        graph,
                        Element::f32(),
                        &[Dim::from(0u64)],
                        constants,
                    )?;
                    let pre_normed_view = pre_normed.reshape(&[rows.clone(), in_width.clone()]);
                    let empty_norm_view = empty_norm.reshape(&[Dim::from(0u64)]);
                    project(
                        graph,
                        entry,
                        rows,
                        heads * width,
                        &ProjectionInput {
                            rows: &pre_normed_view,
                            width: in_width.clone(),
                            form: InputForm::PLAIN,
                        },
                        &Projection {
                            weight: inputs.query.weight,
                            operands: inputs.query.operands,
                            norm: &empty_norm_view,
                            epsilon: Argument::from(0.0_f32),
                        },
                        inputs.query_fused_rht,
                        constants,
                    )?
                }
                (None, None, None) => {
                    project(
                        graph,
                        entry,
                        rows,
                        heads * width,
                        &inputs.query_input,
                        &inputs.query,
                        inputs.query_fused_rht,
                        constants,
                    )?
                }
                _ => return Err("an indexer's query pre_norm entries and weights disagree".into()),
            }
        }
    }
    .reshape(&[rows.clone(), heads.clone(), width.clone()]);
    let has_head_weights = inputs.head_weights.is_some();
    let head_weights = match (&inputs.head_weights, entries.weights_project) {
        (Some((input, projection)), Some(entry)) => {
            project(graph, entry, rows, heads.clone(), input, projection, 0, constants)?
                .reshape(&[rows.clone(), heads.clone()])
        }
        (None, None) => query
            .slice_leading(0, 0)
            .reshape(&[rows.clone(), Dim::from(0)]),
        _ => return Err("an indexer's head-weight projection and its inputs disagree".into()),
    };
    let query_rounding = RoundingArguments::of(indexed.query_rounding)?;
    Ok(PreparedScore {
        class: class.clone(),
        query,
        has_head_weights,
        head_weights,
        query_norm,
        query_epsilon,
        rotary: inputs.rotary,
        rotary_adjacent: inputs.rotary_adjacent,
        rotary_trailing: inputs.rotary_trailing,
        coordinates: inputs.coordinates,
        keys: inputs.keys.clone(),
        spans: inputs.spans,
        complete: inputs.complete,
        form,
        none,
        query_rounding,
        slab_rows,
    })
}

impl<'s, 'v> PreparedScore<'s, 'v> {
    fn chunk_class(&self, chunk_rows: u64) -> IndexerClass<'s> {
        IndexerClass {
            rows: Dim::from(chunk_rows),
            ..self.class.clone()
        }
    }

    /// Scores `[start..end)` rows over their visible/pool lists (`[end - start, N]` F32).
    pub(crate) fn score_chunk<'a, G: GraphDraft + 'a>(
        &self,
        graph: &mut G,
        entries: IndexerEntries<'a, G>,
        start: u64,
        end: u64,
    ) -> Result<WorkflowTensor, GraphError> {
        let total_rows = self.class.rows.fixed();
        let chunk_rows = end - start;
        let full = start == 0 && end == total_rows;
        let chunk_class = if full {
            self.class.clone()
        } else {
            self.chunk_class(chunk_rows)
        };
        let query = if full {
            self.query.clone()
        } else {
            self.query.slice_leading(start, end)
        };
        let head_weights = if full {
            self.head_weights.clone()
        } else if self.has_head_weights {
            self.head_weights.slice_leading(start, end)
        } else {
            self.query
                .slice_leading(0, 0)
                .reshape(&[Dim::from(chunk_rows), Dim::from(0)])
        };
        let coordinates = if full {
            self.coordinates.clone()
        } else {
            self.coordinates.slice_leading(start, end)
        };
        let spans = if full {
            self.spans.clone()
        } else {
            self.spans.slice_leading(start, end)
        };
        let [components, frequencies, amplitudes] = self.rotary;
        let score_slots = self.none.reshape(&[Dim::from(0), self.class.scores.clone()]);
        Ok(graph
            .enqueue(
                entries.score,
                &chunk_class.score_dimensions(
                    self.class.indexed.query_norm.is_some(),
                    self.has_head_weights,
                    self.rotary_adjacent,
                    self.rotary_trailing,
                ),
                indexer_score::WorkflowArgs {
                    query: (&query).into(),
                    query_norm: (&self.query_norm).into(),
                    head_weights: (&head_weights).into(),
                    rotary_components: components.into(),
                    rotary_frequencies: frequencies.into(),
                    rotary_amplitudes: amplitudes.into(),
                    coordinates: (&coordinates).into(),
                    keys: self.keys.tensor().into(),
                    spans: (&spans).into(),
                    score_slots: (&score_slots).into(),
                    form: (&self.form).into(),
                    scale: self.class.indexed.scale.f32(),
                    epsilon: self.query_epsilon,
                    block: self.query_rounding.block,
                    element: self.query_rounding.element,
                    rounding_scale: self.query_rounding.scale,
                    amax_floor: self.query_rounding.amax_floor,
                    slab_rows: self.slab_rows,
                },
            )?
            .value)
    }

    /// Picks top-k for `[start..end)` from `scores` (`[end - start, top]` i32).
    pub(crate) fn topk_chunk<'a, G: GraphDraft + 'a>(
        &self,
        graph: &mut G,
        entries: IndexerEntries<'a, G>,
        scores: &WorkflowTensor,
        picks: Picks<'_>,
        start: u64,
        end: u64,
    ) -> Result<WorkflowTensor, GraphError> {
        let total_rows = self.class.rows.fixed();
        let chunk_rows = end - start;
        let full = start == 0 && end == total_rows;
        let source = self.class.indexed.source;
        let complete = if full {
            self.complete.clone()
        } else {
            self.complete.slice_leading(start, end)
        };
        let (list, list_spans) = match picks {
            Picks::Rows => {
                let spans = if full {
                    self.spans.clone()
                } else {
                    self.spans.slice_leading(start, end)
                };
                (spans, self.class.spans.clone())
            }
            Picks::Units(units) => {
                let units = if full {
                    units.clone()
                } else {
                    units.slice_leading(start, end)
                };
                (units, Dim::from(1))
            }
        };
        let top_slots = self.none.reshape(&[Dim::from(0), source.top.clone()]);
        Ok(graph
            .enqueue(
                entries.topk,
                &[
                    ("M", Dim::from(chunk_rows)),
                    ("N", self.class.scores.clone()),
                    ("R", list_spans),
                    ("K", source.top.clone()),
                ],
                rows_topk::WorkflowArgs {
                    scores: scores.into(),
                    complete: (&complete).into(),
                    spans: (&list).into(),
                    top_slots: (&top_slots).into(),
                },
            )?
            .value)
    }

    /// Builds the candidate pool for `[start..end)` from `scores`
    /// (`[end - start, blocks + R, 2]` i32).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn candidate_pool_chunk<'a, G: GraphDraft + 'a>(
        &self,
        graph: &mut G,
        pool: &CandidatePool<Dim>,
        topk: G::Binding<'a, rows_topk::Entry>,
        entries: CandidateEntries<'a, G>,
        scores: &WorkflowTensor,
        start: u64,
        end: u64,
    ) -> Result<WorkflowTensor, GraphError> {
        let total_rows = self.class.rows.fixed();
        let chunk_rows = end - start;
        let full = start == 0 && end == total_rows;
        let chunk_class = if full {
            self.class.clone()
        } else {
            self.chunk_class(chunk_rows)
        };
        let spans = if full {
            self.spans.clone()
        } else {
            self.spans.slice_leading(start, end)
        };
        let complete = if full {
            self.complete.clone()
        } else {
            self.complete.slice_leading(start, end)
        };
        candidate_pool(
            graph,
            &chunk_class,
            pool,
            topk,
            entries,
            scores,
            &spans,
            &complete,
        )
    }
}

/// One projection of `input` through `attention_project`'s query segment:
/// `[rows, out]` in the activation element.
fn project<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: G::Ranged<'a, attention_project::Entry>,
    rows: &Dim,
    out: Dim,
    input: &ProjectionInput<'_>,
    projection: &Projection<'_>,
    rht_mode: u64,
    constants: &mut Vec<GraphConstant>,
) -> Result<WorkflowTensor, GraphError> {
    let empty = projection.weight.slice_leading(0, 0);
    let absent = GraphConstant::absent(graph, constants)?.tensor().clone();
    let rht_tag = GraphConstant::empty_of(graph, Element::i32(), &[0, rht_mode], constants)?;
    let operands = projection.operands;
    Ok(graph
        .enqueue(
            G::pick(entry, rows),
            &[
                query_projection_dimensions(rows.clone(), input.width.clone(), out).as_slice(),
                query_operand_dimensions(operands).as_slice(),
                &input.form.dimensions(input.width.clone()),
                &[("RHT", Dim::from(rht_mode))],
            ]
            .concat(),
            attention_project::WorkflowArgs {
                hidden: input.rows.into(),
                input_norm: projection.norm.into(),
                query_weight: projection.weight.into(),
                gate_weight: (&empty).into(),
                key_weight: (&empty).into(),
                value_weight: (&empty).into(),
                indexer_query_weight: (&empty).into(),
                indexer_key_weight: (&empty).into(),
                epsilon: projection.epsilon,
                project_mode: 0.into(),
                query_scale: (&operands.scale.tensor).into(),
                gate_scale: (&absent).into(),
                key_scale: (&absent).into(),
                value_scale: (&absent).into(),
                query_bound: (&operands.bound.tensor).into(),
                gate_bound: (&absent).into(),
                key_bound: (&absent).into(),
                value_bound: (&absent).into(),
                indexer_query_bound: (&absent).into(),
                indexer_key_bound: (&absent).into(),
                rht: (&rht_tag).into(),
            },
        )?
        .r0)
}

/// Writes the keys of the rows the producer completes (an indexer keeping its
/// own) and scores each row's list (`indexer_score`), returning `[rows, N]`
/// F32 scores.
pub(crate) fn score<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    class: &IndexerClass<'_>,
    entries: IndexerEntries<'a, G>,
    inputs: IndexerInputs<'_, 'a, G>,
    constants: &mut Vec<GraphConstant>,
) -> Result<WorkflowTensor, GraphError> {
    let total_rows = class.rows.fixed();
    let prepared = prepare_score(graph, class, entries, inputs, constants)?;
    prepared.score_chunk(graph, entries, 0, total_rows)
}

/// The indexer `index` of one class: writes the keys of the rows the
/// producer completes (an indexer keeping its own), scores each row's list
/// and picks from it, the `selected_rows` attention reads (`[rows, top]`
/// i32).
pub(crate) fn indexer<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    class: &IndexerClass<'_>,
    entries: IndexerEntries<'a, G>,
    inputs: IndexerInputs<'_, 'a, G>,
    picks: Picks<'_>,
    constants: &mut Vec<GraphConstant>,
) -> Result<Indexed, GraphError> {
    let total_rows = class.rows.fixed();
    let prepared = prepare_score(graph, class, entries, inputs, constants)?;
    let scores = prepared.score_chunk(graph, entries, 0, total_rows)?;
    let picks = prepared.topk_chunk(graph, entries, &scores, picks, 0, total_rows)?;
    Ok(Indexed { scores, picks })
}

/// The candidate pool of a producing indexer's class from its `scores`
/// over each row's list `spans` (`[rows, R, 2]`, its `complete` units in
/// order): the rows' blocks of `block_units` scored (`candidate_blocks`),
/// the pool's `blocks` best of them picked by the indexer's `topk` over each
/// row's block list, and the pool's spans of the list, filled to the
/// restricted indexers' `top` (`candidate_rows`): `[rows, blocks + R, 2]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn candidate_pool<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    class: &IndexerClass<'_>,
    pool: &CandidatePool<Dim>,
    topk: G::Binding<'a, rows_topk::Entry>,
    entries: CandidateEntries<'a, G>,
    scores: &WorkflowTensor,
    spans: &WorkflowTensorView,
    complete: &WorkflowTensorView,
) -> Result<WorkflowTensor, GraphError> {
    let rows = &class.rows;
    // The blocks a row's list of at most N units spans.
    let listed = class.scores.ceil_div(&pool.block_units);
    // Extent-only tensors: zero rows of the complete units' table.
    let none = complete.slice_leading(0, 0);
    let block_slots = none.reshape(&[Dim::from(0), listed.clone()]);
    let block_form = none.reshape(&[Dim::from(0), pool.block_units.clone()]);
    let scored = graph.enqueue(
        entries.blocks,
        &[
            ("M", rows.clone()),
            ("N", class.scores.clone()),
            ("NB", listed.clone()),
            ("BU", pool.block_units.clone()),
        ],
        candidate_blocks::WorkflowArgs {
            scores: scores.into(),
            complete: complete.into(),
            block_slots: (&block_slots).into(),
            form: (&block_form).into(),
        },
    )?;
    let top_slots = none.reshape(&[Dim::from(0), pool.blocks.clone()]);
    let picked = graph
        .enqueue(
            topk,
            &[
                ("M", rows.clone()),
                ("N", listed),
                ("R", Dim::from(1)),
                ("K", pool.blocks.clone()),
            ],
            rows_topk::WorkflowArgs {
                scores: (&scored.r0).into(),
                complete: complete.into(),
                spans: (&scored.r1).into(),
                top_slots: (&top_slots).into(),
            },
        )?
        .value;
    let rows_form = none.reshape(&[Dim::from(0), pool.block_units.clone(), pool.top.clone()]);
    Ok(graph
        .enqueue(
            entries.rows,
            &[
                ("M", rows.clone()),
                ("R", class.spans.clone()),
                ("B", pool.blocks.clone()),
                ("BU", pool.block_units.clone()),
                ("K", pool.top.clone()),
            ],
            candidate_rows::WorkflowArgs {
                blocks: (&picked).into(),
                spans: spans.into(),
                form: (&rows_form).into(),
            },
        )?
        .value)
}
