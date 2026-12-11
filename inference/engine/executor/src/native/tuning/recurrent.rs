#![allow(dead_code, unused_imports, unused_variables)]
//! Tuning cases of the recurrent block: the normed segmented input
//! projection, the in-place state advance publishing the gated rows
//! (`gated_delta_step` below [`CHUNKED_ROWS`] rows, `gated_delta_chunk` from
//! there), and the plain residual output projection (`attention_output`); on
//! a backend of the convolved step form, `gated_delta_project_convolved` and
//! `gated_delta_step_convolved` below [`CHUNKED_ROWS`] rows. A Kimi Delta
//! Attention layer's cases are its own: its projection (`attention_project`),
//! and `kimi_delta_step` and `kimi_delta_chunk` over its per-channel decay
//! (its up projections are `ProjectRowsTuning`'s).
//!
//! The state entries write the layer's window and delta arenas in place. Each
//! argument set owns small arenas of three banks (the zero seed, the bank the
//! slot reads, the bank it publishes to), filled with pseudo-random state; the
//! published bank is the case state restored before each validation run.

use super::cases::{packing_statics, projection_shape, scale_extent, scale_statics};
use super::{
    EntryTuning, ModelInputs, PointShape, TuningLimits, row_points, };
use std::collections::BTreeMap;
use crate::operators::gated_delta::{self, graph::CHUNKED_ROWS};
use magnitude_family_contracts::{Operator, RecurrentHeadMapping, WeightKind, WeightScope};
use magnitude_kernels::{
    attention_output, attention_project, gated_delta_chunk, gated_delta_project,
    gated_delta_project_convolved, gated_delta_step, gated_delta_step_convolved, kimi_delta_chunk,
    kimi_delta_step,
};
use seismic::{BuildError, Element, Tensor};

/// Banks of a tuning arena: the zero seed, the bank the slot reads and the
/// bank it publishes to.
const TUNING_BANKS: u64 = 3;
/// The bank each tuning slot publishes to; the only bank a state entry writes.
const PUBLISHED_BANK: u64 = 2;

/// The recurrent geometry a specialization fixes, and every layer sharing it.
#[derive(Clone)]
pub(crate) struct RecurrentShape {
    pub key_heads: u64,
    pub value_heads: u64,
    pub width: u64,
    pub convolution_width: u64,
    /// Log-decays per value head and row (`GatedDelta::decay_width`).
    pub decay_width: u64,
    pub scopes: Vec<WeightScope>,
}

impl RecurrentShape {
    fn channels(&self) -> u64 {
        (2 * self.key_heads + self.value_heads) * self.width
    }

    fn projection_width(&self) -> u64 {
        self.channels() + self.value_heads * self.width + 2 * self.value_heads
    }

    /// `H`, `NK`, `NV`, `W`, with the hidden width read from every layer's
    /// qkv weight (`[rows, H]`).
    fn projection_statics(
        &self,
        inputs: &ModelInputs<'_>,
    ) -> Result<Vec<(&'static str, u64)>, String> {
        let (_, hidden) =
            projection_shape(inputs, &self.scopes, WeightKind::RecurrentQueryKeyValue)?;
        let (parts, norm) = inputs.input_form(&self.scopes, hidden)?;
        Ok(vec![
            ("H", hidden),
            ("NK", self.key_heads),
            ("NV", self.value_heads),
            ("W", self.width),
            ("PT", parts),
            ("NM", norm),
        ])
    }

    fn state_statics(&self) -> Vec<(&'static str, u64)> {
        vec![
            ("NK", self.key_heads),
            ("NV", self.value_heads),
            ("W", self.width),
            ("C", self.convolution_width),
        ]
    }
}

/// `gated_delta_project`: RMS prologue, segmented qkv | z | alpha | beta.
#[derive(Clone)]
pub(crate) struct RecurrentProjectTuning {
    pub norm: Element,
    pub qkv: Element,
    pub gate: Element,
    pub alpha: Element,
    pub beta: Element,
    pub activation: Element,
    pub shape: RecurrentShape,
    pub epsilon: f32,
}


impl RecurrentProjectTuning {
    fn elements(&self) -> gated_delta_project::Elements {
        gated_delta_project::Elements {
            NW: self.norm,
            QW: self.qkv,
            GW: self.gate,
            AW: self.alpha,
            BW: self.beta,
            A: self.activation,
        }
    }
}

impl EntryTuning for RecurrentProjectTuning {
    type Entry = gated_delta_project::Entry;


    fn bindings(&self) -> String {
        format!(
            "NW={},QW={},GW={},AW={},BW={},A={}",
            self.norm.name(),
            self.qkv.name(),
            self.gate.name(),
            self.alpha.name(),
            self.beta.name(),
            self.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let scopes = &self.shape.scopes;
        let mut statics = self.shape.projection_statics(inputs)?;
        statics.extend(packing_statics(
            inputs,
            scopes,
            &[
                ("QB", Some(WeightKind::RecurrentQueryKeyValue)),
                ("ZB", Some(WeightKind::RecurrentGate)),
            ],
        )?);
        Ok(statics)
    }





    generated_entry!(gated_delta_project, this => this.elements());
}

/// The recurrent output projection: `attention_output` over the gated rows
/// [M, NV, W] the state entries publish, plus the residual.
#[derive(Clone)]
pub(crate) struct RecurrentOutputTuning {
    pub output: Element,
    pub activation: Element,
    pub shape: RecurrentShape,
}


impl RecurrentOutputTuning {
    fn elements(&self) -> attention_output::Elements {
        attention_output::Elements {
            OW: self.output,
            A: self.activation,
        }
    }
}

impl EntryTuning for RecurrentOutputTuning {
    type Entry = attention_output::Entry;


    fn bindings(&self) -> String {
        format!("OW={},A={}", self.output.name(), self.activation.name())
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let (hidden, columns) =
            projection_shape(inputs, &self.shape.scopes, WeightKind::RecurrentOutput)?;
        if columns != self.shape.value_heads * self.shape.width {
            return Err("the recurrent output projection disagrees with the binding".into());
        }
        let (streams, inject) = inputs.join(&self.shape.scopes)?;
        let mut statics = vec![
            ("D", hidden),
            ("SN", streams),
            ("IN", inject),
            ("Q", self.shape.value_heads),
            ("W", self.shape.width),
            (
                "OS",
                scale_extent(inputs, &self.shape.scopes, WeightKind::RecurrentOutput)?,
            ),
        ];
        statics.extend(packing_statics(
            inputs,
            &self.shape.scopes,
            &[("OB", Some(WeightKind::RecurrentOutput))],
        )?);
        Ok(statics)
    }





    generated_entry!(attention_output, this => this.elements());
}

/// What both state entries tune over: the gated delta advance of one
/// request's rows from the bank it reads to the bank it publishes, and the
/// gating of its outputs.
#[derive(Clone)]
pub(crate) struct RecurrentState {
    pub recurrent_norm: Element,
    pub activation: Element,
    pub shape: RecurrentShape,
    pub epsilon: f32,
}

/// `gated_delta_step`, for row classes below [`CHUNKED_ROWS`]. Its
/// parameters are mappings: every configuration is bit-exact.
#[derive(Clone)]
pub(crate) struct RecurrentStepTuning(pub RecurrentState);

/// `gated_delta_chunk`, for row classes of [`CHUNKED_ROWS`] and more.
#[derive(Clone)]
pub(crate) struct RecurrentChunkTuning(pub RecurrentState);

/// One request slot's tables for a case of `rows` rows: it reads bank 1 with
/// no tape rows and publishes to the case's published bank after every row.
pub(crate) struct SlotTables {
    segments: Tensor,
    stop: Tensor,
    previous_bank: Tensor,
    previous_tape: Tensor,
    following_bank: Tensor,
}

impl SlotTables {
}



/// One argument set of either state entry; they share one contract.

/// The model's per-layer recurrent codes a state entry takes.
#[derive(Clone, Copy)]
struct RecurrentCodes {
    /// Whether the q/k heads map to value heads in groups.
    grouped: bool,
    gate_function: i32,
    /// The q/k L2-norm epsilon, as the layer states it.
    key_norm_epsilon: f32,
}

/// Tape rows of a tuning case's banks: one, the least a store holds. Cases
/// publish after every row (stop = rows), so the tape is never written and
/// its size does not change the cost.
const TUNING_TAPE_ROWS: u64 = 1;

impl RecurrentState {
    fn bindings(&self) -> String {
        format!(
            "RN={},A={}",
            self.recurrent_norm.name(),
            self.activation.name()
        )
    }



}

/// The two state entries differ only in the rows they serve; they share one
/// contract and argument set.
macro_rules! state_entry {
    ($tuning:ident, $module:ident, $serves:expr) => {
        impl EntryTuning for $tuning {
            type Entry = $module::Entry;


            fn bindings(&self) -> String {
                self.0.bindings()
            }

            fn statics(
                &self,
                _inputs: &ModelInputs<'_>,
            ) -> Result<Vec<(&'static str, u64)>, String> {
                Ok(self.0.shape.state_statics())
            }






            generated_entry!($module, this => $module::Elements {
                RN: this.0.recurrent_norm,
                A: this.0.activation,
            });
        }
    };
}

state_entry!(RecurrentStepTuning, gated_delta_step, |rows| rows
    < CHUNKED_ROWS);
state_entry!(RecurrentChunkTuning, gated_delta_chunk, |rows| rows
    >= CHUNKED_ROWS);

/// `gated_delta_project_convolved`, the convolved step form's projection,
/// for row classes below [`CHUNKED_ROWS`]: `gated_delta_project`'s
/// parameters, and the windows its launch publishes.
#[derive(Clone)]
pub(crate) struct RecurrentProjectConvolvedTuning(pub RecurrentProjectTuning);


impl EntryTuning for RecurrentProjectConvolvedTuning {
    type Entry = gated_delta_project_convolved::Entry;


    fn bindings(&self) -> String {
        self.0.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let mut statics = self.0.shape.projection_statics(inputs)?;
        statics.push(("C", self.0.shape.convolution_width));
        Ok(statics)
    }






    generated_entry!(gated_delta_project_convolved, this => gated_delta_project_convolved::Elements {
        NW: this.0.norm,
        QW: this.0.qkv,
        GW: this.0.gate,
        AW: this.0.alpha,
        BW: this.0.beta,
        A: this.0.activation,
    });
}

/// `gated_delta_step_convolved`, the convolved step form's state advance,
/// for row classes below [`CHUNKED_ROWS`]. Its parameters are mappings:
/// every configuration is bit-exact.
#[derive(Clone)]
pub(crate) struct RecurrentStepConvolvedTuning(pub RecurrentState);


impl EntryTuning for RecurrentStepConvolvedTuning {
    type Entry = gated_delta_step_convolved::Entry;


    fn bindings(&self) -> String {
        self.0.bindings()
    }

    fn statics(&self, _inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = &self.0.shape;
        Ok(vec![
            ("NK", shape.key_heads),
            ("NV", shape.value_heads),
            ("W", shape.width),
        ])
    }






    generated_entry!(gated_delta_step_convolved, this => gated_delta_step_convolved::Elements {
        RN: this.0.recurrent_norm,
        A: this.0.activation,
    });
}

/// The projection segments of a Kimi Delta Attention layer, in
/// `attention_project`'s order: q | k | v (query), the gate's down product
/// (gate), the decay's down product (key) and beta (value).
const KIMI_SEGMENTS: [WeightKind; 4] = [
    WeightKind::RecurrentQueryKeyValue,
    WeightKind::RecurrentGate,
    WeightKind::RecurrentAlpha,
    WeightKind::RecurrentBeta,
];

/// `attention_project` as a Kimi Delta Attention layer's projection: RMS
/// prologue, then q | k | v, the gate's and decay's down products and beta,
/// each with its accumulator scale.
#[derive(Clone)]
pub(crate) struct KimiProjectTuning {
    pub norm: Element,
    pub qkv: Element,
    pub gate: Element,
    pub alpha: Element,
    pub beta: Element,
    pub activation: Element,
    /// The gate's and decay's ranks (`RecurrentForm::PerChannel`).
    pub ranks: [u64; 2],
    pub shape: RecurrentShape,
    pub epsilon: f32,
}


impl KimiProjectTuning {
    fn elements(&self) -> attention_project::Elements {
        attention_project::Elements {
            NW: self.norm,
            QW: self.qkv,
            GW: self.gate,
            KW: self.alpha,
            VW: self.beta,
            IQW: self.qkv,
            IKW: self.qkv,
            A: self.activation,
            Y: self.activation,
            IY: self.activation,
        }
    }
}

impl EntryTuning for KimiProjectTuning {
    type Entry = attention_project::Entry;


    fn bindings(&self) -> String {
        format!(
            "NW={},QW={},GW={},KW={},VW={},A={}",
            self.norm.name(),
            self.qkv.name(),
            self.gate.name(),
            self.alpha.name(),
            self.beta.name(),
            self.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let scopes = &self.shape.scopes;
        let [qkv, gate, alpha, beta] =
            KIMI_SEGMENTS.map(|kind| projection_shape(inputs, scopes, kind));
        let ((channels, hidden), (gate_rows, _), (alpha_rows, _), (heads, _)) =
            (qkv?, gate?, alpha?, beta?);
        let [gate_rank, alpha_rank] = self.ranks;
        if (channels, gate_rows, alpha_rows, heads)
            != (self.shape.channels(), gate_rank, alpha_rank, self.shape.value_heads)
        {
            return Err("the recurrent projection disagrees with the binding".into());
        }
        let (parts, norm) = inputs.input_form(scopes, hidden)?;
        let mut statics = vec![
            ("D", hidden),
            ("Q", channels),
            ("GR", gate_rank),
            ("K", alpha_rank),
            ("V", heads),
            ("IQ", 0),
            ("IK", 0),
            ("PT", parts),
            ("NM", norm),
        ];
        let [query, gate, key, value] = KIMI_SEGMENTS.map(Some);
        statics.extend(scale_statics(
            inputs,
            scopes,
            &[("QS", query), ("GS", gate), ("KS", key), ("VS", value)],
        )?);
        statics.extend(packing_statics(
            inputs,
            scopes,
            &[("QB", query), ("GB", gate), ("KB", key), ("VB", value)],
        )?);
        Ok(statics)
    }





    generated_entry!(attention_project, this => this.elements());
}

/// What both Kimi Delta Attention state entries tune over: `RecurrentState`'s
/// advance with one decay per key channel.
#[derive(Clone)]
pub(crate) struct KimiState(pub RecurrentState);

/// `kimi_delta_step`, for row classes below [`CHUNKED_ROWS`].
#[derive(Clone)]
pub(crate) struct KimiStepTuning(pub KimiState);

/// `kimi_delta_chunk`, for row classes of [`CHUNKED_ROWS`] and more.
#[derive(Clone)]
pub(crate) struct KimiChunkTuning(pub KimiState);

/// One argument set of either Kimi Delta Attention state entry.

/// The model's per-layer Kimi Delta Attention codes a state entry takes.
#[derive(Clone, Copy)]
struct KimiCodes {
    recurrent: RecurrentCodes,
    /// The bounded decay's lower bound.
    decay_lower: f32,
}

impl KimiState {


}

/// The two Kimi Delta Attention state entries differ only in the rows they
/// serve; they share one contract and argument set.
macro_rules! kimi_state_entry {
    ($tuning:ident, $module:ident, $serves:expr) => {
        impl EntryTuning for $tuning {
            type Entry = $module::Entry;


            fn bindings(&self) -> String {
                self.0.0.bindings()
            }

            fn statics(
                &self,
                _inputs: &ModelInputs<'_>,
            ) -> Result<Vec<(&'static str, u64)>, String> {
                Ok(self.0.0.shape.state_statics())
            }






            generated_entry!($module, this => $module::Elements {
                RN: this.0.0.recurrent_norm,
                A: this.0.0.activation,
            });
        }
    };
}

kimi_state_entry!(KimiStepTuning, kimi_delta_step, |rows| rows < CHUNKED_ROWS);
kimi_state_entry!(KimiChunkTuning, kimi_delta_chunk, |rows| rows >= CHUNKED_ROWS);

