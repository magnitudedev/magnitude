#![allow(dead_code, unused_imports, unused_variables)]
//! Tuning cases of the attention block: the normed segmented projection, the
//! fused attention entries of each history codec (`attention_decode` and
//! `attention_decode_k8v4` up to [`VERIFY_ROWS`] rows, `attention_prefill` and
//! `attention_prefill_k8v4` beyond) and the output projection, in the form
//! of the layers a case binds.
//!
//! Attention points cross the rows an entry serves with the served history
//! lengths. Each point is one request: its rows see `context` accepted
//! history rows and append their keys and values right after them, as a
//! decode step, a speculative verification or a prefill chunk does. The
//! points of one history length read one shared set of pseudo-random
//! history planes through views that end at their appended rows; those rows
//! are the case state restored before each validation run. No point reads
//! rows another point appends, so every configuration sees the same inputs
//! whatever the point order.

use super::cases::{packing_statics, projection_shape, scale_extent, scale_statics};
use super::{
    EntryTuning, ModelInputs, PointShape, TuningLimits,
    row_points, };
use crate::operators;
use crate::operators::attention::graph::{
    query_projection_dimensions,
    rotary_amplitudes, rotary_components, rotary_frequencies, selected_segments,
};
use crate::programs::invocation_demand::Launch;
use magnitude_kernels::constants::VERIFY_ROWS;
use crate::operators::attention::{FreshRows, PickedSource, fresh_rows, picked_source, shared_rows};
use crate::{AttentionBinding, AttentionShape, LowRankQueryBinding, SelectionBinding};
use magnitude_family_contracts::{
    Attention, AttentionGate, AttentionSinks, GateFunction, HeadHistory, HistoryDomain, Operator,
    RelativeBias, WeightKind, WeightScope,
};
use magnitude_kernels::{
    attention_decode, attention_decode_k8v4, attention_output, attention_prefill,
    attention_prefill_k8v4, attention_project, attention_rel_bias,
};
use seismic::{BuildError, Element, Tensor};
use std::collections::BTreeMap;
use std::ops::Range;

/// `attention_project`: RMS prologue, one segmented query | gate | key |
/// value projection.
#[derive(Clone)]
pub(crate) struct AttentionProjectTuning {
    pub binding: AttentionBinding,
    pub scopes: Vec<WeightScope>,
    pub epsilon: f32,
}

impl AttentionProjectTuning {
    /// The segments' weight kinds whose scales the projection binds, in
    /// `attention_project`'s order; none for an absent segment (and for the
    /// query, gate and indexer query of a key-value-only projection), as the
    /// block's graph binds them.
    fn operand_kinds(&self, query: WeightKind) -> [Option<WeightKind>; 4] {
        let shape = self.binding.shape;
        let projects = !self.binding.key_value_only;
        [
            projects.then_some(query),
            (projects && shape.gate_rows() > 0).then_some(WeightKind::AttentionGate),
            (shape.key_rows() > 0).then_some(WeightKind::Key),
            (shape.value_rows() > 0).then_some(WeightKind::Value),
        ]
    }

    fn elements(&self) -> attention_project::Elements {
        let b = self.binding;
        attention_project::Elements {
            NW: b.norm,
            QW: b.query_segment(),
            GW: b.gate_segment(),
            KW: b.key_segment(),
            VW: b.value_segment(),
            IQW: b.indexer_query_segment(),
            IKW: b.indexer_key_segment(),
            A: b.activation,
            Y: b.activation,
            IY: b.indexer_key_output(),
        }
    }
}

/// The attention operator of the layers a case binds.
fn operator<'i>(
    inputs: &'i ModelInputs<'_>,
    scopes: &[WeightScope],
) -> Result<&'i Attention, String> {
    match inputs.operator(scopes)? {
        Operator::Attention(attention) => Ok(attention),
        other => Err(format!("a {} layer has no attention", other.name())),
    }
}

impl EntryTuning for AttentionProjectTuning {
    type Entry = attention_project::Entry;


    fn bindings(&self) -> String {
        let b = self.binding;
        format!(
            "NW={},QW={},GW={},KW={},VW={},IQW={},IKW={},A={},IY={}",
            b.norm.name(),
            b.query_segment().name(),
            b.gate_segment().name(),
            b.key_segment().name(),
            b.value_segment().name(),
            b.indexer_query_segment().name(),
            b.indexer_key_segment().name(),
            b.activation.name(),
            b.indexer_key_output().name(),
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.binding.shape;
        let query = operators::attention::query_segment_kind(operator(inputs, &self.scopes)?);
        let segment = self.binding.query_segment_rows();
        let [_, statics @ ..] = if self.binding.key_value_only {
            shape.key_value_dimensions(0)
        } else {
            shape.project_dimensions(0, segment)
        };
        if projection_shape(inputs, &self.scopes, query)? != (segment, shape.widths.hidden) {
            return Err("the query projection disagrees with the binding".into());
        }
        let mut statics = statics.to_vec();
        statics.extend([
            ("IQ", self.binding.indexer_query_rows()),
            ("IK", self.binding.indexer_key_rows()),
        ]);
        let [query, gate, key, value] = self.operand_kinds(query);
        statics.extend(scale_statics(
            inputs,
            &self.scopes,
            &[("QS", query), ("GS", gate), ("KS", key), ("VS", value)],
        )?);
        statics.extend(packing_statics(
            inputs,
            &self.scopes,
            &[("QB", query), ("GB", gate), ("KB", key), ("VB", value)],
        )?);
        let (parts, norm) = inputs.input_form(&self.scopes, shape.widths.hidden)?;
        statics.extend([("PT", parts), ("NM", norm)]);
        Ok(statics)
    }





    generated_entry!(attention_project, this => this.elements());
}

/// `attention_project` as a low-rank query's up projection: the F32 `qr`
/// rows (`rank` wide) normalized by their norm, then projected to the query
/// rows, with no gate, key or value rows.
#[derive(Clone)]
pub(crate) struct LowRankQueryProjectTuning {
    pub binding: AttentionBinding,
    pub low_rank: LowRankQueryBinding,
    pub scopes: Vec<WeightScope>,
}

impl LowRankQueryProjectTuning {
    /// The query weight's kind (`up`) as the only segment.
    fn operand_kinds(query: WeightKind) -> [Option<WeightKind>; 4] {
        [Some(query), None, None, None]
    }

    fn elements(&self) -> attention_project::Elements {
        let query = self.binding.query;
        attention_project::Elements {
            NW: self.low_rank.norm,
            QW: query,
            GW: query,
            KW: query,
            VW: query,
            IQW: query,
            IKW: query,
            A: self.binding.activation,
            Y: self.binding.activation,
            IY: self.binding.activation,
        }
    }
}

impl EntryTuning for LowRankQueryProjectTuning {
    type Entry = attention_project::Entry;


    fn bindings(&self) -> String {
        format!(
            "NW={},QW={},A={};low-rank query",
            self.low_rank.norm.name(),
            self.binding.query.name(),
            self.binding.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let rank = self.low_rank.rank;
        let rows = self.binding.query_rows();
        let query = operators::attention::query_kind(operator(inputs, &self.scopes)?);
        if projection_shape(inputs, &self.scopes, query)? != (rows, rank) {
            return Err("the low-rank query's up projection disagrees with the binding".into());
        }
        let [_, statics @ ..] = query_projection_dimensions(0, rank, rows);
        let mut statics = [statics.as_slice(), &[("PT", 1), ("NM", rank)]].concat();
        let [query, gate, key, value] = Self::operand_kinds(query);
        statics.extend(scale_statics(
            inputs,
            &self.scopes,
            &[("QS", query), ("GS", gate), ("KS", key), ("VS", value)],
        )?);
        statics.extend(packing_statics(
            inputs,
            &self.scopes,
            &[("QB", query), ("GB", gate), ("KB", key), ("VB", value)],
        )?);
        Ok(statics)
    }





    generated_entry!(attention_project, this => this.elements());
}

/// What one of an own index-list source's projections reads
/// (`operators::attention::pooled`).
#[derive(Clone, Copy, Debug)]
pub(crate) enum PooledProjectInput {
    /// The layer's input `x`, in the sublayer's input form under its input
    /// norm (the `u | g` and head-weight projections).
    Hidden { hidden: u64 },
    /// The low-rank query's F32 `qr` rows under their norm (the indexer's
    /// query).
    QueryRank { rank: u64 },
    /// F32 rows of `width` under no norm (the indexer's keys, over the
    /// pooled latent).
    Plain { width: u64 },
    /// The tokens' F32 `u` rows of `width` under the pooled rows' norm (the
    /// indexer's keys at rate 1, whose latent is that normed row).
    Tokens { width: u64 },
}

/// `attention_project` as one of an indexing index-list source's
/// projections: `segments`, a query segment and (for `u | g`) a gate
/// segment, over `input`, at the elements
/// `operators::attention::pooled::PickedElements` assigns.
#[derive(Clone)]
pub(crate) struct PooledProjectTuning {
    pub elements: [(&'static str, Element); 10],
    pub segments: [Option<WeightKind>; 2],
    pub input: PooledProjectInput,
    pub scopes: Vec<WeightScope>,
    /// The input norm's epsilon, for an `x` input.
    pub epsilon: f32,
}

impl PooledProjectTuning {
    fn operand_kinds(&self) -> [Option<WeightKind>; 4] {
        [self.segments[0], self.segments[1], None, None]
    }

    fn element(&self, name: &str) -> Element {
        self.elements
            .iter()
            .find(|(element, _)| *element == name)
            .map(|(_, element)| *element)
            .expect("an attention_project element assignment names every element")
    }

    fn elements(&self) -> attention_project::Elements {
        attention_project::Elements {
            NW: self.element("NW"),
            QW: self.element("QW"),
            GW: self.element("GW"),
            KW: self.element("KW"),
            VW: self.element("VW"),
            IQW: self.element("IQW"),
            IKW: self.element("IKW"),
            A: self.element("A"),
            Y: self.element("Y"),
            IY: self.element("IY"),
        }
    }

    /// The input's width, parts and norm extent (`D`, `PT`, `NM`).
    fn form(&self, inputs: &ModelInputs<'_>) -> Result<(u64, u64, u64), String> {
        Ok(match self.input {
            PooledProjectInput::Hidden { hidden } => {
                let (parts, norm) = inputs.input_form(&self.scopes, hidden)?;
                (hidden, parts, norm)
            }
            PooledProjectInput::QueryRank { rank } => (rank, 1, rank),
            PooledProjectInput::Plain { width } => (width, 1, 0),
            PooledProjectInput::Tokens { width } => (width, 1, width),
        })
    }

    /// The input norm's weight and epsilon.
    fn norm(&self, inputs: &ModelInputs<'_>) -> Result<(WeightKind, f32), String> {
        Ok(match self.input {
            PooledProjectInput::Hidden { .. } => (WeightKind::InputNorm, self.epsilon),
            PooledProjectInput::QueryRank { .. } => {
                let (_, epsilon) = operators::attention::low_rank_query(operator(inputs, &self.scopes)?)
                    .ok_or("an indexer over the low-rank query of a full query")?;
                (WeightKind::QueryDownNorm, epsilon as f32)
            }
            // Zero rows: no kind is read.
            PooledProjectInput::Plain { .. } => (WeightKind::IndexerKeyNorm, 0.0),
            PooledProjectInput::Tokens { .. } => {
                let Ok(Some(operators::attention::PickedSource::Own { rows, .. })) =
                    operators::attention::picked_source(operator(inputs, &self.scopes)?)
                else {
                    return Err("a rate-1 key projection of a layer without its own pooled rows".into());
                };
                let norm = operators::attention::pooled_norm(rows).map_err(|error| error.to_string())?;
                (WeightKind::PooledNorm, norm.epsilon as f32)
            }
        })
    }

    /// The segments' rows (`Q`, `GR`), each checked against the input.
    fn rows(&self, inputs: &ModelInputs<'_>, width: u64) -> Result<[u64; 2], String> {
        let mut rows = [0; 2];
        for (rows, kind) in rows.iter_mut().zip(self.segments) {
            if let Some(kind) = kind {
                let (out, columns) = projection_shape(inputs, &self.scopes, kind)?;
                if columns != width {
                    return Err(format!("{kind:?} disagrees with its projection's input"));
                }
                *rows = out;
            }
        }
        Ok(rows)
    }
}

impl EntryTuning for PooledProjectTuning {
    type Entry = attention_project::Entry;


    fn bindings(&self) -> String {
        format!(
            "NW={},QW={},GW={},A={};pooled {:?}",
            self.element("NW").name(),
            self.element("QW").name(),
            self.element("GW").name(),
            self.element("A").name(),
            self.segments,
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (width, parts, norm) = self.form(inputs)?;
        let [query_rows, gate_rows] = self.rows(inputs, width)?;
        let mut statics = vec![
            ("D", width),
            ("PT", parts),
            ("NM", norm),
            ("Q", query_rows),
            ("GR", gate_rows),
            ("K", 0),
            ("V", 0),
            ("IQ", 0),
            ("IK", 0),
        ];
        let [query, gate, key, value] = self.operand_kinds();
        statics.extend(scale_statics(
            inputs,
            &self.scopes,
            &[("QS", query), ("GS", gate), ("KS", key), ("VS", value)],
        )?);
        statics.extend(packing_statics(
            inputs,
            &self.scopes,
            &[("QB", query), ("GB", gate), ("KB", key), ("VB", value)],
        )?);
        Ok(statics)
    }





    generated_entry!(attention_project, this => this.elements());
}

/// `attention_output`: output projection plus residual.
#[derive(Clone)]
pub(crate) struct AttentionOutputTuning {
    pub output: Element,
    pub activation: Element,
    pub shape: AttentionShape,
    /// The projection's input rows, `(Q, W)` (`AttentionBinding::output_input`).
    pub input: (u64, u64),
    pub scopes: Vec<WeightScope>,
}


impl AttentionOutputTuning {
    fn elements(&self) -> attention_output::Elements {
        attention_output::Elements {
            OW: self.output,
            A: self.activation,
        }
    }
}

impl EntryTuning for AttentionOutputTuning {
    type Entry = attention_output::Entry;


    fn bindings(&self) -> String {
        format!("OW={},A={}", self.output.name(), self.activation.name())
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.shape;
        let (q, w) = self.input;
        if projection_shape(inputs, &self.scopes, WeightKind::AttentionOutput)?
            != (shape.widths.hidden, q * w)
        {
            return Err("the attention output projection disagrees with the binding".into());
        }
        let mut statics = vec![
            ("D", shape.widths.hidden),
            ("Q", q),
            ("W", w),
            (
                "OS",
                scale_extent(inputs, &self.scopes, WeightKind::AttentionOutput)?,
            ),
        ];
        statics.extend(packing_statics(
            inputs,
            &self.scopes,
            &[("OB", Some(WeightKind::AttentionOutput))],
        )?);
        let (streams, inject) = inputs.join(&self.scopes)?;
        statics.extend([("SN", streams), ("IN", inject)]);
        Ok(statics)
    }





    generated_entry!(attention_output, this => this.elements());
}

/// What every fused attention entry tunes over.
#[derive(Clone)]
pub(crate) struct AttentionMix {
    pub codec: magnitude_state::CodecSpec,
    pub activation: Element,
    pub shape: AttentionShape,
    pub scopes: Vec<WeightScope>,
    pub epsilon: f32,
    /// For the affine prefill: which of the layers' prefill launches the
    /// kernel serves, and whether it lists the history row tiles their rows
    /// see (the entry's `L`).
    pub listing: PrefillListing,
    /// The most history rows the layers the case binds keep
    /// ([`history_window`]): its points see no longer history.
    pub window: Option<u64>,
    /// A selected read's indexer: the prefill then reads through its
    /// WorkList bitmap (`B` static), tuned at the indexer's `top`
    /// block density plus each row's tail.
    pub selection: Option<SelectionBinding>,
    /// The index-list source the layers' picks read ([`picked_rows`]):
    /// present exactly when the shape picks rows (`KS > 0`).
    pub picked: Option<PickedRows>,
}

impl AttentionMix {
    /// The prefill's WorkList bitmap words `B`: 0 for a read of every
    /// visible row.
    fn words(&self) -> u64 {
        self.selection.map_or(0, |selection| selection.shape.words)
    }

    /// The keys `BR` of a WorkList bitmap's block: 1 for a read of every
    /// visible row.
    fn block_keys(&self) -> u64 {
        self.selection.map_or(1, |selection| selection.shape.block)
    }

    /// The prefill's WorkList selection bitmap (`[rows, B]`), matching
    /// `unit_reads`: a row reads every unit when its complete units are at
    /// most `top`; otherwise `top` complete units spaced by `complete / top`
    /// (so consecutive rows in a query tile share their selected blocks) plus
    /// every unit from its tail (`complete`) on.
    fn selection_bitmap(&self, row_keys: &[u64]) -> Vec<u32> {
        let Some(selection) = self.selection else {
            return Vec::new();
        };
        let words = selection.shape.words as usize;
        if words == 0 {
            return Vec::new();
        }
        let block = selection.shape.block;
        let top = selection.indexer.top;
        let total_units = selection.shape.units();
        let mut bitmap = vec![0u32; row_keys.len() * words];
        for (&keys, row_words) in row_keys.iter().zip(bitmap.chunks_exact_mut(words)) {
            let complete = (keys / block).min(total_units);
            if complete <= top {
                row_words.fill(u32::MAX);
                continue;
            }
            if top > 0 {
                let step = complete / top;
                for pick in 0..top {
                    let unit = (pick * step) as usize;
                    row_words[unit / 32] |= 1u32 << (unit % 32);
                }
            }
            if complete < total_units {
                let first_word = (complete / 32) as usize;
                let first_bit = (complete % 32) as u32;
                row_words[first_word] |= u32::MAX << first_bit;
                row_words[first_word + 1..].fill(u32::MAX);
            }
        }
        bitmap
    }
}

/// Which prefill launches of its layers an affine prefill kernel serves.
/// Where the layers' graphs list the history row tiles a launch's rows see
/// (`StateResourcePlan::lists_history_tiles`), a launch whose rows see at
/// most one request's history takes the listed kernel and any other the
/// unlisted one (`listed_tiles` in the target's step): the two are
/// alternatives for the same layers, each with its own admissible forms
/// (`L` is static where the forms differ by it), and a launch is demand of
/// the one that serves it alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillListing {
    /// Every launch, listing none: the layers' graphs list no tiles.
    Every,
    /// The launches whose rows see at most `capacity` history rows, one
    /// request's, listing the tiles they see.
    Listed { capacity: u64 },
    /// The launches whose rows see more than `capacity` history rows,
    /// listing none.
    Unlisted { capacity: u64 },
}

impl PrefillListing {
    /// Whether the kernel lists its rows' history row tiles.
    pub fn lists(self) -> bool {
        matches!(self, Self::Listed { .. })
    }

    /// Whether the kernel serves `launch`: by the history rows its rows
    /// see, each sequence's history and the rows it writes.
    pub fn serves(self, launch: &Launch) -> bool {
        let seen = launch.sequences * launch.history + launch.rows;
        match self {
            Self::Every => true,
            Self::Listed { capacity } => seen <= capacity,
            Self::Unlisted { capacity } => seen > capacity,
        }
    }
}

/// The most history rows the layers `scopes` name keep: the largest window
/// among them, none when any keeps the whole context. A Shared layer reads
/// its source's history and keeps what the source does; a head reading the
/// target's history names a target layer as its source.
pub(crate) fn history_window(
    inputs: &ModelInputs<'_>,
    scopes: &[WeightScope],
) -> Result<Option<u64>, String> {
    let mut windows = Vec::with_capacity(scopes.len());
    for scope in scopes {
        let domain = match fresh_rows(operator(inputs, &[*scope])?) {
            FreshRows::Own(rows) => HistoryDomain::from(rows.domain),
            FreshRows::Shared(source) => {
                let target_read = matches!(scope, WeightScope::HeadSublayer(_))
                    && inputs
                        .definition
                        .head
                        .as_ref()
                        .is_some_and(|head| head.history == HeadHistory::Target);
                if target_read {
                    // Through the target's own sharing to the owning layer.
                    inputs
                        .definition
                        .decoder
                        .history_domain(source)
                        .ok_or_else(|| format!("{scope:?} reads no target history"))?
                } else {
                    let owner = match scope {
                        WeightScope::TargetSublayer(_) => WeightScope::TargetSublayer(source),
                        WeightScope::HeadSublayer(_) => WeightScope::HeadSublayer(source),
                        WeightScope::DraftSublayer(_) => WeightScope::DraftSublayer(source),
                        other => return Err(format!("{other:?} names no sublayer")),
                    };
                    match fresh_rows(operator(inputs, &[owner])?) {
                        FreshRows::Own(rows) => HistoryDomain::from(rows.domain),
                        FreshRows::Shared(_) => {
                            return Err(format!("{owner:?} owns no history for {scope:?} to read"));
                        }
                    }
                }
            }
        };
        match domain {
            HistoryDomain::Window { tokens } => windows.push(tokens),
            HistoryDomain::Token | HistoryDomain::Block { .. } => return Ok(None),
        }
    }
    windows
        .into_iter()
        .max()
        .map(Some)
        .ok_or_else(|| "a tuning case needs at least one layer".to_owned())
}

/// The pooled rows an index-list source holds, as a unit's picks read them:
/// one row per `rate` tokens, up to the `context` limit, whatever window
/// the layers' first source keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PickedRows {
    pub rate: u64,
    pub context: u64,
}

impl PickedRows {
    /// The position the first row of a point with `context` history rows
    /// of layers keeping at most `window` stands for: `context`, but the
    /// longest history of a window shorter than the context limit stands
    /// for every longer prompt ([`with_contexts`]), whose pooled rows grow
    /// to the limit.
    fn reach(&self, window: Option<u64>, context: u64) -> u64 {
        match window {
            Some(window) if window < self.context && context >= window => self.context,
            _ => context,
        }
    }

    /// The pooled rows a row at `position` lists (within the context
    /// limit): the groups complete through it, as the store's Block domain
    /// holds them ([`magnitude_state::HistoryDomainKind::checkpoint_rows`],
    /// `(t + 1) / rate`).
    fn held(&self, position: u64) -> u64 {
        let through = (position + 1).min(self.context) as usize;
        magnitude_state::HistoryDomainKind::Block { rate: self.rate as usize }
            .checkpoint_rows(through)
            .expect("a Block domain references its complete groups") as u64
    }

    /// Pick `pick` of the `picks` of a row of sequence `sequence` of
    /// `sequences` whose source holds `held` rows: each held row while they
    /// are no more than the picks, then none (-1, as an indexer fills a
    /// short list), or else the picks spread evenly over them, the
    /// sequences' interleaved so that, where the rows allow, each reads
    /// rows of its own.
    fn pick(pick: u64, picks: u64, sequence: u64, sequences: u64, held: u64) -> i32 {
        let row = match held <= picks {
            true if pick < held => pick,
            true => return -1,
            false => (pick * sequences + sequence) * held / (picks * sequences),
        };
        i32::try_from(row).expect("a tuning plane's rows fit i32")
    }
}

/// The index-list source the layers at `scopes` read, up to the load's
/// context: the pooled rows of the fewest tokens per row among theirs,
/// which a step holds the most of (as [`history_window`] keeps the longest
/// window); none for layers reading one source.
pub(crate) fn picked_rows(
    inputs: &ModelInputs<'_>,
    scopes: &[WeightScope],
) -> Result<Option<PickedRows>, String> {
    let decoder = &inputs.definition.decoder;
    let mut rates = Vec::with_capacity(scopes.len());
    for scope in scopes {
        let rows = match picked_source(operator(inputs, &[*scope])?).map_err(|e| e.to_string())? {
            None => continue,
            Some(PickedSource::Own { rows, .. }) => rows,
            Some(
                PickedSource::Reindex { source, part, .. }
                | PickedSource::Reused { source, part, .. },
            ) => shared_rows(decoder, source, part).map_err(|e| e.to_string())?,
        };
        rates.push(rows.rate);
    }
    Ok(rates.into_iter().min().map(|rate| PickedRows {
        rate,
        context: inputs.limits.context_tokens,
    }))
}

/// `attention_decode`, for row classes up to [`VERIFY_ROWS`].
#[derive(Clone)]
pub(crate) struct AttentionDecodeTuning(pub AttentionMix);

/// `attention_prefill`, for the row classes `.1` names.
#[derive(Clone)]
pub(crate) struct AttentionPrefillTuning(pub AttentionMix, pub PrefillRows);

/// The row classes a dense prefill unit serves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PrefillRows {
    /// The classes past the decode rows.
    Prefill,
    /// Every decode row class, where the decode entry holds no form of the
    /// shape (`graph::dense_decodes`).
    Decode,
}

/// `attention_decode_k8v4`, for row classes up to [`VERIFY_ROWS`].
#[derive(Clone)]
pub(crate) struct AttentionDecodeK8V4Tuning(pub AttentionMix);

/// `attention_prefill_k8v4`, for row classes beyond [`VERIFY_ROWS`].
#[derive(Clone)]
pub(crate) struct AttentionPrefillK8V4Tuning(pub AttentionMix);

/// One argument set of a fused entry: the inputs every codec shares, and the
/// history planes of the entry's codec.

/// The history planes of one codec, as case state: views of the planes
/// shared by every point with the same history rows (one history length, in
/// any unit of the tuning), ending at a point's appended rows.

/// Dense key and value planes `[T, KV, W]` in the activation dtype; a
/// stored-key history (`VK`) has the key plane alone, and its entries bind
/// zero rows of a value plane.




/// Affine K8/V4 planes: code rows `[T, KV, W * B / 32]` u32 and group
/// (scale, zero) pairs `[T, KV, 2 * W / group]` f16 per vector kind. Codes are pseudo-random and
/// every pair decodes its codes into [-1, 1], as the dense planes hold.



impl AttentionMix {
    /// The index-list source the layers' picks read; none without picks.
    fn index_list(&self) -> Option<PickedRows> {
        match (self.shape.widths.picks, self.picked) {
            (0, None) => None,
            (picks, Some(picked)) if picks > 0 => Some(picked),
            _ => unreachable!("a unit's layers pick rows exactly when they read an index-list source"),
        }
    }



    /// Whether the mix is a dense history's, whose entries also take source
    /// 0's key rounding and an index-list source.
    fn dense(&self) -> bool {
        self.codec.encoding() == magnitude_state::HistoryEncoding::Dense
    }

    /// The dense entries' `KR` and `KS` statics; none for the affine ones.
    fn dense_statics(&self) -> Vec<(&'static str, u64)> {
        match self.dense() {
            true => vec![("KR", self.shape.rounds_keys()), ("KS", self.shape.widths.picks)],
            false => Vec::new(),
        }
    }


    fn bindings(&self) -> String {
        match () {
            _ if self.listing.lists() => format!("A={},L=1", self.activation.name()),
            _ if self.selection.is_some() => {
                format!(
                    "A={},B={},BR={}",
                    self.activation.name(),
                    self.words(),
                    self.block_keys()
                )
            }
            _ => format!("A={}", self.activation.name()),
        }
    }

    fn statics(&self) -> Vec<(&'static str, u64)> {
        crate::operators::attention::graph::form_statics(&self.shape, self.codec)
            .expect("a mix's codec is validated")
            .into_iter()
            .chain([("L", u64::from(self.listing.lists()))])
            .collect()
    }


}

/// The fused entries differ in the rows they serve and in their history
/// planes; they share every other argument.
macro_rules! mix_entry {
    ($tuning:ident, $module:ident, $history:ty, $serves:expr, rows |$this:ident| $rows:expr,
     statics |$mix:ident| $statics:expr,
     |$case:ident| { $($plane:ident: $state:expr),* $(,)? }) => {
        impl $tuning {
        }

        impl EntryTuning for $tuning {
            type Entry = $module::Entry;


            fn bindings(&self) -> String {
                let $this = self;
                format!("{}{};codec={:?}", self.0.bindings(), $rows, self.0.codec)
            }

            fn statics(
                &self,
                _inputs: &ModelInputs<'_>,
            ) -> Result<Vec<(&'static str, u64)>, String> {
                let $mix = &self.0;
                let extra: Vec<(&'static str, u64)> = $statics.into_iter().collect();
                Ok(self.0.statics().into_iter().chain(extra).collect())
            }









            generated_entry!($module, this => $module::Elements { A: this.0.activation });
        }
    };
}

/// The rows a decode entry serves: every decode row class, as one unit. Each
/// of its parameters sets a row's reduction order, and a row computes alike
/// whatever rows share its launch, so one unit owns that arithmetic for every
/// decode row and a verified row runs the arithmetic it runs alone.
fn decode_serves(rows: u64) -> bool {
    rows <= VERIFY_ROWS
}

// The prefills tune the form their binding reads: Visible (`B = 0`) or
// WorkList (`B` words).
mix_entry!(
    AttentionDecodeTuning,
    attention_decode,
    DenseMixHistory,
    |_: &AttentionDecodeTuning, rows| decode_serves(rows),
    rows |_this| "",
    statics |_mix| [],
    |case| {
        selected_rows: &case.selected_rows,
        selected: case.selected.tensor(),
        selected_slab_rows: case.selected.rows_per_slab(),
        key_block: case.key_rounding.block,
        key_element: case.key_rounding.element,
        key_scale: case.key_rounding.scale,
        key_amax_floor: case.key_rounding.amax_floor(),
        history_key: case.history.key.tensor_mut(),
        history_value: case.history.value.tensor_mut(),
    }
);
mix_entry!(
    AttentionPrefillTuning,
    attention_prefill,
    DenseMixHistory,
    |this: &AttentionPrefillTuning, rows| match this.1 {
        PrefillRows::Prefill => rows > VERIFY_ROWS,
        PrefillRows::Decode => rows <= VERIFY_ROWS,
    },
    rows |this| match this.1 {
        PrefillRows::Prefill => String::new(),
        PrefillRows::Decode => format!(",M=1..{}", VERIFY_ROWS + 1),
    },
    statics |mix| [("B", mix.words()), ("BR", mix.block_keys())],
    |case| {
        selection: &case.selection,
        block_slots: &case.block_slots,
        selected_rows: &case.selected_rows,
        selected: case.selected.tensor(),
        selected_slab_rows: case.selected.rows_per_slab(),
        key_block: case.key_rounding.block,
        key_element: case.key_rounding.element,
        key_scale: case.key_rounding.scale,
        key_amax_floor: case.key_rounding.amax_floor(),
        history_key: case.history.key.tensor_mut(),
        history_value: case.history.value.tensor_mut(),
    }
);
mix_entry!(
    AttentionDecodeK8V4Tuning,
    attention_decode_k8v4,
    AffineMixHistory,
    |_: &AttentionDecodeK8V4Tuning, rows| decode_serves(rows),
    rows |_this| "",
    statics |_mix| [],
    |case| {
        history_key_codes: case.history.key_codes.tensor_mut(),
        history_key_coefficients: case.history.key_coefficients.tensor_mut(),
        history_value_codes: case.history.value_codes.tensor_mut(),
        history_value_coefficients: case.history.value_coefficients.tensor_mut(),
    }
);
mix_entry!(
    AttentionPrefillK8V4Tuning,
    attention_prefill_k8v4,
    AffineMixHistory,
    |_: &AttentionPrefillK8V4Tuning, rows| rows > VERIFY_ROWS,
    rows |_this| "",
    statics |mix| [("B", mix.words()), ("BR", mix.block_keys())],
    |case| {
        selection: &case.selection,
        block_slots: &case.block_slots,
        history_tiles: &case.history_tiles,
        history_key_codes: case.history.key_codes.tensor_mut(),
        history_key_coefficients: case.history.key_coefficients.tensor_mut(),
        history_value_codes: case.history.value_codes.tensor_mut(),
        history_value_coefficients: case.history.value_coefficients.tensor_mut(),
    }
);

/// `attention_rel_bias`: Block-Attention-Residual (NoPE relative-position bias)
/// attention, tuned over its prefill rows (`M > VERIFY_ROWS`, where CUDA's
/// `ACC_F16` parameter applies). On backends whose `attention_rel_bias` declares
/// no tuning parameters, `Specializer::tuned` prepares the entry directly at
/// zero search cost.
#[derive(Clone)]
pub(crate) struct AttentionRelBiasTuning {
    pub activation: Element,
    pub scopes: Vec<WeightScope>,
    pub window: Option<u64>,
    pub kv_heads: u64,
    pub group: u64,
    pub head_dim: u64,
}


impl AttentionRelBiasTuning {
}

impl EntryTuning for AttentionRelBiasTuning {
    type Entry = attention_rel_bias::Entry;


    fn bindings(&self) -> String {
        format!("A={}", self.activation.name())
    }

    fn statics(&self, _inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        Ok(Vec::new())
    }








    generated_entry!(attention_rel_bias, this => attention_rel_bias::Elements { A: this.activation });
}

