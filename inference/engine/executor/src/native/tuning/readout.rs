#![allow(dead_code, unused_imports, unused_variables)]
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
    EntryTuning, ModelInputs, PointShape, TuningLimits,
    row_points, };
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


impl EntryTuning for DraftRowsTuning {
    type Entry = draft_rows::Entry;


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





    generated_entry!(draft_rows, this => draft_rows::Elements {
        C: this.conditioning,
        EW: this.embedding,
        A: this.activation,
        EN: this.embedding_norm,
        HN: this.hidden_norm,
        CW: this.combine,
    });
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
        let (parts, norm) = inputs.readout_form(self.norm_scope, hidden)?;
        Ok(vec![
            (
                "V",
                self.rows.map_or(vocabulary, |rows| rows.min(vocabulary)),
            ),
            ("D", hidden),
            ("PT", parts),
            ("NM", norm),
            (
                "WS",
                inputs.scale_extent(self.projection_scope, WeightKind::Output)?,
            ),
        ])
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
}


impl EntryTuning for PreparedProjectionTuning {
    type Entry = readout_project_rows::Entry;
    fn bindings(&self) -> String {
        format!(
            "OW={},A={},kind={:?},cap={:08x}",
            self.weight.name(),
            self.activation.name(),
            self.kind,
            self.softcap.to_bits()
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
        Ok(vec![
            ("V", vocabulary),
            ("D", hidden),
            ("S", columns),
            ("I", u64::from(self.indexed)),
            ("WS", inputs.scale_extent(self.scope, self.kind)?),
        ])
    }

    generated_entry!(readout_project_rows, this => readout_project_rows::Elements {
        OW: this.weight,
        A: this.activation,
    });
}


/// `shape_rows`: constraint mask, penalties, temperature, top-k, min-p and top-p of each
/// selected row over `vocabulary` tokens (the target's, or the draft
/// head's). Its parameters partition the vocabulary without changing any
/// result.
#[derive(Clone)]
pub(crate) struct ShapeRowsTuning {
    pub vocabulary: u64,
}


impl EntryTuning for ShapeRowsTuning {
    type Entry = shape_rows::Entry;


    fn bindings(&self) -> String {
        "fixed".into()
    }

    fn statics(&self, _: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        Ok(vec![("V", self.vocabulary), ("Hn", HISTORY_WIDTH as u64)])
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


impl EntryTuning for SampleRowsTuning {
    type Entry = sample_rows::Entry;


    fn bindings(&self) -> String {
        "fixed".into()
    }

    fn statics(&self, _: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        Ok(vec![("V", self.vocabulary)])
    }






    generated_entry!(sample_rows);
}
