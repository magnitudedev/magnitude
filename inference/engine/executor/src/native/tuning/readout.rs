//! Tuning cases of the readout: the final-norm vocabulary projections
//! (`readout_head_rows`, `readout_selected_rows`, the MTP head's
//! `readout_project_rows`) and token selection (`shape_rows`, `sample_rows`).
//!
//! Readout points are the projected-row counts the engine serves (bounded by
//! its projected-row limit, not its batch rows). The vocabulary projection
//! weight is one tensor far larger than any device cache, so each point has
//! a single argument set.

use super::cases::projection_shape;
use super::{
    CaseState, EntryTuning, Launch, ModelInputs, PointShape, TuningInputs, TuningLimits,
    UnitWork, row_points, served_row_points,
};
use std::collections::BTreeMap;
use magnitude_batching::{HISTORY_WIDTH, SHAPING_WIDTH};
use magnitude_family_contracts::{WeightKind, WeightScope};
use magnitude_kernels::{
    draft_rows, readout_head_rows, readout_project_rows, readout_selected_rows, sample_rows,
    shape_rows,
};
use seismic::{BuildError, Element, Tensor};

/// Deterministic sparse constraint mask (~6.25% of vocabulary bits set per row,
/// stride 16, offset by `row % 16`, with at least token 0 allowed for tiny
/// vocabularies) so constrained rows exercise realistic grammar sparsity
/// instead of a 100%-dense `u32::MAX` mask.
fn sparse_constraint_mask(rows: u64, vocabulary: u64) -> Vec<u32> {
    let words = vocabulary.div_ceil(32) as usize;
    let mut mask = vec![0u32; rows as usize * words];
    for row in 0..rows as usize {
        let base = row * words;
        let offset = row % 16;
        let mut set = false;
        let mut token = offset as u64;
        while token < vocabulary {
            mask[base + (token / 32) as usize] |= 1u32 << (token % 32);
            set = true;
            token += 16;
        }
        if !set && words > 0 {
            mask[base] |= 1u32;
        }
    }
    mask
}

/// Candidate tokens of a `readout_selected_rows` tuning point.
const SELECTED_TOKENS: u64 = 256;

/// The MTP input's fused embedding, two RMS norms and combine projection.
#[derive(Clone)]
pub(crate) struct DraftRowsTuning {
    pub conditioning: Element,
    pub streams: u64,
    pub embedding: Element,
    pub embedding_norm: Element,
    pub hidden_norm: Element,
    pub combine: Element,
    pub activation: Element,
    pub scopes: Vec<WeightScope>,
    pub epsilon: f32,
}

pub(crate) struct DraftRowsCase {
    tokens: Tensor,
    /// Empty: the tokens are the table's rows.
    directory: Tensor,
    table: Tensor,
    conditioning: Tensor,
    embedding_norm: Tensor,
    hidden_norm: Tensor,
    combine: Tensor,
    epsilon: f32,
}

impl EntryTuning for DraftRowsTuning {
    type Entry = draft_rows::Entry;
    type Case = DraftRowsCase;

    fn launches(&self) -> usize {
        self.scopes.len()
    }

    fn bindings(&self) -> String {
        format!(
            "EW={},EN={},HN={},CW={},A={},C={},S={}",
            self.embedding.name(),
            self.embedding_norm.name(),
            self.hidden_norm.name(),
            self.combine.name(),
            self.activation.name(),
            self.conditioning.name(),
            self.streams
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (hidden, joined) = projection_shape(inputs, &self.scopes, WeightKind::HeadCombine)?;
        if joined != 2 * hidden {
            return Err("the draft combine weight does not have two hidden inputs".into());
        }
        Ok(vec![("D", hidden)])
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        let d = statics.get("D").copied().unwrap_or(1).max(1);
        UnitWork::Dense {
            rows: d,
            cols: 2 * d,
            groups: 1,
            weights: vec![self.combine],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        row_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let table = inputs.weight(WeightScope::Target, WeightKind::Embedding)?;
        let [vocabulary, hidden] = table.extents()[..] else {
            return Err("the draft embedding table is not a matrix".into());
        };
        if vocabulary == 0 {
            return Err("the draft embedding table is empty".into());
        }
        TuningInputs::rotation_scopes(&self.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let tokens = (0..point.rows)
                    .map(|row| {
                        i32::try_from((row + index as u64) % vocabulary)
                            .map(|token| [token, 0])
                            .map_err(|_| "the draft vocabulary exceeds i32")
                    })
                    .collect::<Result<Vec<_>, _>>()?
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>();
                Ok(DraftRowsCase {
                    tokens: inputs.i32s(&[point.rows, 2], &tokens)?,
                    directory: inputs.i32s(&[0, 1], &[])?,
                    table: table.clone(),
                    conditioning: inputs.activation(
                        self.conditioning,
                        &[point.rows, self.streams * hidden],
                        index as u64 + 1,
                    )?,
                    embedding_norm: inputs.weight(scope, WeightKind::HeadEmbeddingNorm)?,
                    hidden_norm: inputs.weight(scope, WeightKind::HeadHiddenNorm)?,
                    combine: inputs.weight(scope, WeightKind::HeadCombine)?,
                    epsilon: self.epsilon,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> draft_rows::Args<'a> {
        draft_rows::Args {
            tokens: &case.tokens,
            directory: &case.directory,
            table: &case.table,
            conditioning: &case.conditioning,
            embedding_norm: &case.embedding_norm,
            hidden_norm: &case.hidden_norm,
            combine: &case.combine,
            epsilon: case.epsilon,
        }
    }

    generated_entry!(draft_rows, this => draft_rows::Elements {
        C: this.conditioning,
        EW: this.embedding,
        A: this.activation,
        EN: this.embedding_norm,
        HN: this.hidden_norm,
        CW: this.combine,
    });
}

/// The projected-row points of the readout.
fn projected_points(limits: TuningLimits) -> Vec<PointShape> {
    served_row_points(
        TuningLimits {
            max_rows: limits.max_projected_rows,
            ..limits
        },
        |_| true,
    )
}

/// `[V, D]` of the output projection.
fn vocabulary_shape(inputs: &ModelInputs<'_>) -> Result<(u64, u64), String> {
    projection_shape(inputs, &[WeightScope::Target], WeightKind::Output)
}

/// `readout_head_rows`: final RMS norm and vocabulary projection of the rows
/// `out_rows` selects.
#[derive(Clone)]
pub(crate) struct HeadRowsTuning {
    pub projection_scope: WeightScope,
    pub norm_scope: WeightScope,
    pub norm: Element,
    pub weight: Element,
    pub activation: Element,
    pub epsilon: f32,
    /// Optional declared output rows; `None` projects onto every row.
    pub rows: Option<u64>,
    /// Static `RHT` mode fused into `readout_head_rows` (`0` = none).
    pub rht: u64,
}

pub(crate) struct HeadRowsCase {
    hidden: Tensor,
    norm: Tensor,
    weight: Tensor,
    weight_scale: Tensor,
    out_rows: Tensor,
    rht: Tensor,
    epsilon: f32,
}

impl HeadRowsTuning {
    fn elements(&self) -> readout_head_rows::Elements {
        readout_head_rows::Elements {
            NW: self.norm,
            OW: self.weight,
            A: self.activation,
        }
    }
}

impl EntryTuning for HeadRowsTuning {
    type Entry = readout_head_rows::Entry;
    type Case = HeadRowsCase;
    fn row_dimension(&self) -> &'static str {
        "O"
    }
    /// A readout's call projects the launch's projected rows, which its
    /// kernel is bound by (`project_readout`).
    fn launch_rows(&self, launch: &Launch) -> u64 {
        launch.projected
    }

    fn launches(&self) -> usize {
        1
    }

    fn bindings(&self) -> String {
        format!(
            "NW={},OW={},A={}",
            self.norm.name(),
            self.weight.name(),
            self.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (vocabulary, hidden) =
            projection_shape(inputs, &[self.projection_scope], WeightKind::Output)?;
        let local_v = self.rows.map_or(vocabulary, |rows| rows.min(vocabulary));
        let (parts, norm) = inputs.readout_form(self.norm_scope, hidden)?;
        let raw_scale = inputs.scale_extent(self.projection_scope, WeightKind::Output)?;
        let scale_extent = if raw_scale > 1 { local_v } else { raw_scale };
        Ok(vec![
            ("V", local_v),
            ("D", hidden),
            ("PT", parts),
            ("NM", norm),
            ("WS", scale_extent),
            ("RHT", self.rht),
        ])
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Dense {
            rows: statics.get("V").copied().unwrap_or(1).max(1),
            cols: statics.get("D").copied().unwrap_or(1).max(1),
            groups: 1,
            weights: vec![self.weight],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        projected_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let weight = inputs.weight(self.projection_scope, WeightKind::Output)?;
        let [vocabulary, hidden] = weight.extents()[..] else {
            return Err("the output weight is not a matrix".into());
        };
        let local_v = self.rows.map_or(vocabulary, |rows| rows.min(vocabulary));
        let weight = weight
            .slice_leading(0, local_v)
            .map_err(|error| error.to_string())?;
        let (parts, norm) = inputs.readout_form(self.norm_scope, hidden)?;
        let raw_scale = inputs.scale_extent(self.projection_scope, WeightKind::Output)?;
        let scale_extent = if raw_scale > 1 { local_v } else { raw_scale };
        Ok(vec![HeadRowsCase {
            hidden: inputs.activation(Element::f32(), &[point.rows, parts * hidden], 1)?,
            norm: inputs.input_norm(self.norm_scope, WeightKind::OutputNorm, self.norm, norm)?,
            out_rows: inputs.every_row(point.rows)?,
            weight,
            weight_scale: inputs.unit_scale(scale_extent)?,
            rht: Tensor::from_host(inputs.charges, Element::i32(), &[0, self.rht], &[])
                .map_err(|error| error.to_string())?,
            epsilon: self.epsilon,
        }])
    }

    fn args<'a>(case: &'a mut Self::Case) -> readout_head_rows::Args<'a> {
        readout_head_rows::Args {
            hidden: &case.hidden,
            norm: &case.norm,
            weight: &case.weight,
            out_rows: &case.out_rows,
            epsilon: case.epsilon,
            softcap: 0.0,
            weight_scale: &case.weight_scale,
            rht: &case.rht,
        }
    }

    generated_entry!(readout_head_rows, this => this.elements());
}

/// `readout_selected_rows`: final RMS norm and the logits of a candidate token
/// set.
#[derive(Clone)]
pub(crate) struct SelectedRowsTuning {
    pub norm: Element,
    pub weight: Element,
    pub activation: Element,
    pub epsilon: f32,
    /// Optional declared output rows; `None` projects onto every row.
    pub rows: Option<u64>,
}

pub(crate) struct SelectedRowsCase {
    head: HeadRowsCase,
    selected: Tensor,
}

impl SelectedRowsTuning {
    fn elements(&self) -> readout_selected_rows::Elements {
        readout_selected_rows::Elements {
            NW: self.norm,
            OW: self.weight,
            A: self.activation,
        }
    }
}

impl EntryTuning for SelectedRowsTuning {
    type Entry = readout_selected_rows::Entry;
    type Case = SelectedRowsCase;
    fn row_dimension(&self) -> &'static str {
        "O"
    }
    /// A readout's call projects the launch's projected rows, which its
    /// kernel is bound by (`project_readout`).
    fn launch_rows(&self, launch: &Launch) -> u64 {
        launch.projected
    }

    fn launches(&self) -> usize {
        1
    }

    fn bindings(&self) -> String {
        format!(
            "NW={},OW={},A={}",
            self.norm.name(),
            self.weight.name(),
            self.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (vocabulary, hidden) = vocabulary_shape(inputs)?;
        let (parts, norm) = inputs.readout_form(WeightScope::Target, hidden)?;
        Ok(vec![
            (
                "V",
                self.rows.map_or(vocabulary, |rows| rows.min(vocabulary)),
            ),
            ("D", hidden),
            ("PT", parts),
            ("NM", norm),
        ])
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Dense {
            rows: statics.get("V").copied().unwrap_or(1).max(1),
            cols: statics.get("D").copied().unwrap_or(1).max(1),
            groups: 1,
            weights: vec![self.weight],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        projected_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let head = HeadRowsTuning {
            projection_scope: WeightScope::Target,
            norm_scope: WeightScope::Target,
            norm: self.norm,
            weight: self.weight,
            activation: self.activation,
            epsilon: self.epsilon,
            rows: self.rows,
            rht: 0,
        }
        .rotation(inputs, point)?;
        let (vocabulary, _) = vocabulary_shape(inputs)?;
        let vocabulary = self.rows.map_or(vocabulary, |rows| rows.min(vocabulary));
        // Candidates spread over the whole vocabulary, as a constrained or
        // speculative candidate set is.
        let stride = vocabulary / SELECTED_TOKENS;
        let tokens = (0..SELECTED_TOKENS)
            .map(|index| {
                i32::try_from((index * stride).min(vocabulary.saturating_sub(1)))
                    .map_err(|_| "vocabulary exceeds i32")
            })
            .collect::<Result<Vec<_>, _>>()?;
        head.into_iter()
            .map(|head| {
                Ok(SelectedRowsCase {
                    head,
                    selected: inputs.i32s(&[SELECTED_TOKENS], &tokens)?,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> readout_selected_rows::Args<'a> {
        readout_selected_rows::Args {
            hidden: &case.head.hidden,
            norm: &case.head.norm,
            weight: &case.head.weight,
            out_rows: &case.head.out_rows,
            selected: &case.selected,
            epsilon: case.head.epsilon,
            softcap: 0.0,
        }
    }

    generated_entry!(readout_selected_rows, this => this.elements());
}

/// A scope-owned vocabulary projection of prepared semantic feature rows.
/// Indexed forms return compact columns with the same dot and epilogue as Full.
#[derive(Clone)]
pub(crate) struct PreparedProjectionTuning {
    pub scope: WeightScope,
    pub kind: WeightKind,
    pub weight: Element,
    pub activation: Element,
    pub rows: Option<u64>,
    pub columns: Option<u64>,
    pub indexed: bool,
    pub softcap: f32,
    /// Static `RHT` mode fused into `readout_project_rows` (`0` = none).
    pub rht: u64,
    /// Static `COARSE` mode (`0` = exact, `1` = residual-free Elastic Chunk-0).
    pub coarse: u64,
}

pub(crate) struct PreparedProjectionCase {
    features: Tensor,
    weight: Tensor,
    token_rows: Tensor,
    weight_scale: Tensor,
    rht: Tensor,
    coarse: Tensor,
    softcap: f32,
}

impl EntryTuning for PreparedProjectionTuning {
    type Entry = readout_project_rows::Entry;
    type Case = PreparedProjectionCase;
    fn row_dimension(&self) -> &'static str {
        "O"
    }
    /// A readout's call projects the launch's projected rows, which its
    /// kernel is bound by (`project_readout`).
    fn launch_rows(&self, launch: &Launch) -> u64 {
        launch.projected
    }
    fn launches(&self) -> usize {
        6
    }
    fn bindings(&self) -> String {
        format!(
            "OW={},A={},kind={:?},cap={:08x},coarse={}",
            self.weight.name(),
            self.activation.name(),
            self.kind,
            self.softcap.to_bits(),
            self.coarse
        )
    }
    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (stored_vocabulary, hidden) = projection_shape(inputs, &[self.scope], self.kind)?;
        let vocabulary = self.rows.unwrap_or(stored_vocabulary);
        if vocabulary == 0 || vocabulary > stored_vocabulary {
            return Err("prepared projection rows exceed its vocabulary".into());
        }
        let columns = self.columns.unwrap_or(vocabulary);
        if columns == 0 || columns > vocabulary {
            return Err("prepared projection columns exceed its vocabulary".into());
        }
        let raw_scale = inputs.scale_extent(self.scope, self.kind)?;
        let scale_extent = if raw_scale > 1 { vocabulary } else { raw_scale };
        Ok(vec![
            ("V", vocabulary),
            ("D", hidden),
            ("S", columns),
            ("I", u64::from(self.indexed)),
            ("WS", scale_extent),
            ("RHT", self.rht),
            ("COARSE", self.coarse),
        ])
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        let vocabulary = self
            .rows
            .or_else(|| statics.get("V").copied())
            .unwrap_or(1)
            .max(1);
        let rows = if self.indexed {
            self.columns
                .or_else(|| statics.get("S").copied())
                .unwrap_or(vocabulary)
                .max(1)
        } else {
            vocabulary
        };
        UnitWork::Dense {
            rows,
            cols: statics.get("D").copied().unwrap_or(1).max(1),
            groups: 1,
            weights: vec![self.weight],
        }
    }
    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        projected_points(limits)
    }
    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let weight = inputs.weight(self.scope, self.kind)?;
        let [stored_vocabulary, hidden] = weight.extents()[..] else {
            return Err("prepared projection weight is not a matrix".into());
        };
        let vocabulary = self.rows.unwrap_or(stored_vocabulary);
        let weight = if vocabulary < stored_vocabulary {
            weight.slice_leading(0, vocabulary)?
        } else {
            weight
        };
        let columns = self.columns.unwrap_or(vocabulary);
        let tokens = if self.indexed {
            (0..point.rows)
                .flat_map(|row| {
                    (0..columns).map(move |col| {
                        (row * 17 + col * (vocabulary / columns).max(1)) % vocabulary
                    })
                })
                .map(|token| {
                    i32::try_from(token).map_err(|_| "canonical vocabulary ID exceeds i32")
                })
                .collect::<Result<Vec<_>, _>>()?
        } else {
            Vec::new()
        };
        let raw_scale = inputs.scale_extent(self.scope, self.kind)?;
        let scale_extent = if raw_scale > 1 { vocabulary } else { raw_scale };
        Ok(vec![PreparedProjectionCase {
            features: inputs.activation(self.activation, &[point.rows, hidden], 1)?,
            weight,
            token_rows: inputs.i32s(&[point.rows, u64::from(self.indexed), columns], &tokens)?,
            weight_scale: inputs.unit_scale(scale_extent)?,
            rht: Tensor::from_host(inputs.charges, Element::i32(), &[0, self.rht], &[])
                .map_err(|error| error.to_string())?,
            coarse: Tensor::from_host(inputs.charges, Element::i32(), &[0, self.coarse], &[])
                .map_err(|error| error.to_string())?,
            softcap: self.softcap,
        }])
    }
    fn args<'a>(case: &'a mut Self::Case) -> readout_project_rows::Args<'a> {
        readout_project_rows::Args {
            features: &case.features,
            weight: &case.weight,
            token_rows: &case.token_rows,
            weight_scale: &case.weight_scale,
            softcap: case.softcap,
            rht: &case.rht,
            coarse: &case.coarse,
        }
    }
    generated_entry!(readout_project_rows, this => readout_project_rows::Elements {
        OW: this.weight,
        A: this.activation,
    });
}

/// Pseudo-random logits of `rows` rows over `vocabulary` tokens.
fn logits(
    inputs: &TuningInputs<'_, '_>,
    rows: u64,
    vocabulary: u64,
    seed: u64,
) -> Result<Tensor, BuildError> {
    inputs.activation(Element::f32(), &[rows, vocabulary], seed)
}

/// `shape_rows`: constraint mask, penalties, temperature, top-k, min-p and top-p of each
/// selected row over `vocabulary` tokens (the target's, or the draft
/// head's). Its parameters partition the vocabulary without changing any
/// result.
#[derive(Clone)]
pub(crate) struct ShapeRowsTuning {
    pub vocabulary: u64,
}

pub(crate) struct ShapeRowsCase {
    /// Shaped in place, so every run restores the raw logits.
    logits: CaseState,
    mask: Tensor,
    constrained: Tensor,
    params: Tensor,
    history: Tensor,
}

impl EntryTuning for ShapeRowsTuning {
    type Entry = shape_rows::Entry;
    type Case = ShapeRowsCase;

    fn launches(&self) -> usize {
        1
    }

    fn bindings(&self) -> String {
        "fixed".into()
    }

    fn statics(&self, _: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        Ok(vec![("V", self.vocabulary), ("Hn", HISTORY_WIDTH as u64)])
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Elementwise {
            width: self.vocabulary,
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        projected_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let rows = point.rows;
        let vocabulary = self.vocabulary;
        // A typical sampling configuration with every stage active:
        // temperature, top-k, top-p, min-p, repetition, presence, frequency.
        let shaping: [f32; SHAPING_WIDTH] = [0.7, 20.0, 0.95, 0.05, 1.1, 0.2, 0.1, 0.0];
        let params = (0..rows).flat_map(|_| shaping).collect::<Vec<_>>();
        let history = (0..rows * HISTORY_WIDTH as u64)
            .map(|index| {
                i32::try_from(index * 7919 % vocabulary).map_err(|_| "vocabulary exceeds i32")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let words = vocabulary.div_ceil(32);
        Ok(vec![ShapeRowsCase {
            logits: inputs.state(logits(inputs, rows, vocabulary, 1)?, 0..rows)?,
            // Every other row constrained: both the masked and the free
            // path are measured.
            mask: inputs.u32s(&[rows, words], &sparse_constraint_mask(rows, vocabulary))?,
            constrained: inputs.i32s(
                &[rows],
                &(0..rows).map(|row| (row % 2) as i32).collect::<Vec<_>>(),
            )?,
            params: inputs.f32s(&[rows, SHAPING_WIDTH as u64], &params)?,
            history: inputs.i32s(&[rows, HISTORY_WIDTH as u64], &history)?,
        }])
    }

    fn args<'a>(case: &'a mut Self::Case) -> shape_rows::Args<'a> {
        shape_rows::Args {
            logits: case.logits.tensor_mut(),
            mask: &case.mask,
            constrained: &case.constrained,
            params: &case.params,
            history: &case.history,
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        vec![("logits", &case.logits)]
    }

    generated_entry!(shape_rows);
}

/// `sample_rows`: one draw per selected row over its shaped logits of
/// `vocabulary` tokens. Its parameters partition the vocabulary without
/// changing any draw.
#[derive(Clone)]
pub(crate) struct SampleRowsTuning {
    pub vocabulary: u64,
}

pub(crate) struct SampleRowsCase {
    logits: Tensor,
    mask: Tensor,
    constrained: Tensor,
    draws: Tensor,
    result: CaseState,
}

impl EntryTuning for SampleRowsTuning {
    type Entry = sample_rows::Entry;
    type Case = SampleRowsCase;

    fn launches(&self) -> usize {
        1
    }

    fn bindings(&self) -> String {
        "fixed".into()
    }

    fn statics(&self, _: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        Ok(vec![("V", self.vocabulary)])
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Elementwise {
            width: self.vocabulary,
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        projected_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let rows = point.rows;
        let words = self.vocabulary.div_ceil(32);
        let draws = (0..rows * 6)
            .map(|index| (index as u32).wrapping_mul(0x9e37_79b9))
            .collect::<Vec<_>>();
        let result = inputs.scratch(Element::i32(), &[rows, 2])?;
        Ok(vec![SampleRowsCase {
            logits: logits(inputs, rows, self.vocabulary, 2)?,
            mask: inputs.u32s(&[rows, words], &sparse_constraint_mask(rows, self.vocabulary))?,
            // Every other row constrained: both the masked and the free
            // path are measured.
            constrained: inputs.i32s(
                &[rows],
                &(0..rows).map(|row| (row % 2) as i32).collect::<Vec<_>>(),
            )?,
            draws: inputs.u32s(&[rows, 6], &draws)?,
            result: inputs.state(result, 0..rows)?,
        }])
    }

    fn args<'a>(case: &'a mut Self::Case) -> sample_rows::Args<'a> {
        sample_rows::Args {
            logits: &case.logits,
            mask: &case.mask,
            constrained: &case.constrained,
            draws: &case.draws,
            result: case.result.tensor_mut(),
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        vec![("result", &case.result)]
    }

    generated_entry!(sample_rows);
}
