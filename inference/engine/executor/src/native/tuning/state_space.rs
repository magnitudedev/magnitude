#![allow(dead_code, unused_imports, unused_variables)]
//! Tuning cases of the state-space block (`operators::state_space`): the
//! normed projection row (`attention_project`, query segment only), the
//! in-place state advance (`state_space_step` below [`CHUNKED_ROWS`] rows,
//! `state_space_chunk` from there) and the output projection
//! (`attention_output` over `heads` heads). `state_space_gate` declares no
//! parameters.
//!
//! The state entries write the layer's window, state and tape in place.
//! Each argument set owns small arenas of three banks (the zero seed, the
//! bank the slot reads, the bank it publishes to), filled with pseudo-random
//! state; the published bank is the case state restored before each
//! validation run.

use super::cases::{packing_statics, projection_shape, scale_extent};
use super::{
    EntryTuning, ModelInputs, PointShape, TuningLimits, row_points, };
use std::collections::BTreeMap;
use crate::operators::InputForm;
use crate::operators::gated_delta::graph::CHUNKED_ROWS;
use crate::{StateSpaceBinding, StateSpaceShape};
use magnitude_family_contracts::{WeightKind, WeightScope};
use magnitude_kernels::{attention_output, attention_project, state_space_chunk, state_space_step};
use seismic::{BuildError, Element, Tensor};

/// Banks of a tuning arena: the zero seed, the bank the slot reads and the
/// bank it publishes to.
const TUNING_BANKS: u64 = 3;
/// The bank each tuning slot publishes to; the only bank a state entry writes.
const PUBLISHED_BANK: u64 = 2;
/// Tape rows of a tuning case's banks: one, the least a store holds. Cases
/// publish after every row (stop = rows), so the tape is never written and
/// its size does not change the cost.
const TUNING_TAPE_ROWS: u64 = 1;

/// `attention_project` as the state-space input projection.
#[derive(Clone)]
pub(crate) struct StateSpaceProjectTuning {
    pub binding: StateSpaceBinding,
    pub scopes: Vec<WeightScope>,
    pub epsilon: f32,
}


impl StateSpaceProjectTuning {
    fn elements(&self) -> attention_project::Elements {
        let b = self.binding;
        attention_project::Elements {
            NW: b.norm,
            QW: b.projection,
            GW: b.projection,
            KW: b.projection,
            VW: b.projection,
            IQW: b.projection,
            IKW: b.projection,
            A: b.activation,
            Y: b.activation,
            IY: b.activation,
        }
    }
}

impl EntryTuning for StateSpaceProjectTuning {
    type Entry = attention_project::Entry;


    fn bindings(&self) -> String {
        let b = self.binding;
        format!(
            "NW={},QW={},GW={},KW={},VW={},A={}",
            b.norm.name(),
            b.projection.name(),
            b.projection.name(),
            b.projection.name(),
            b.projection.name(),
            b.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.binding.shape;
        if projection_shape(inputs, &self.scopes, WeightKind::StateSpaceProjection)?
            != (shape.projection_width(), shape.hidden)
        {
            return Err("the state-space projection disagrees with the binding".into());
        }
        let [_, statics @ ..] = shape.project_dimensions(0);
        let mut statics = statics.to_vec();
        statics.extend([
            (
                "QS",
                scale_extent(inputs, &self.scopes, WeightKind::StateSpaceProjection)?,
            ),
            ("GS", 0),
            ("KS", 0),
            ("VS", 0),
        ]);
        statics.extend(packing_statics(
            inputs,
            &self.scopes,
            &[
                ("QB", Some(WeightKind::StateSpaceProjection)),
                ("GB", None),
                ("KB", None),
                ("VB", None),
            ],
        )?);
        statics.extend(InputForm::SINGLE.dimensions(shape.hidden));
        Ok(statics)
    }





    generated_entry!(attention_project, this => this.elements());
}

/// `attention_output` as the state-space output projection plus residual.
#[derive(Clone)]
pub(crate) struct StateSpaceOutputTuning {
    pub binding: StateSpaceBinding,
    pub scopes: Vec<WeightScope>,
}


impl EntryTuning for StateSpaceOutputTuning {
    type Entry = attention_output::Entry;


    fn bindings(&self) -> String {
        format!(
            "OW={},A={}",
            self.binding.output.name(),
            self.binding.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.binding.shape;
        if projection_shape(inputs, &self.scopes, WeightKind::RecurrentOutput)?
            != (shape.hidden, shape.inner())
        {
            return Err("the state-space output projection disagrees with the binding".into());
        }
        let [_, statics @ ..] = shape.output_dimensions(0);
        let mut statics = statics.to_vec();
        statics.push((
            "OS",
            scale_extent(inputs, &self.scopes, WeightKind::RecurrentOutput)?,
        ));
        statics.extend(packing_statics(
            inputs,
            &self.scopes,
            &[("OB", Some(WeightKind::RecurrentOutput))],
        )?);
        Ok(statics)
    }





    generated_entry!(attention_output, this => attention_output::Elements {
        OW: this.binding.output,
        A: this.binding.activation,
    });
}

/// What both state entries tune over: the advance of one request's rows from
/// the bank it reads to the bank it publishes.
#[derive(Clone)]
pub(crate) struct StateSpaceState {
    pub activation: Element,
    pub shape: StateSpaceShape,
    pub scopes: Vec<WeightScope>,
}

/// `state_space_step`, for row classes below [`CHUNKED_ROWS`]. Its
/// parameters are mappings: every configuration is bit-exact.
#[derive(Clone)]
pub(crate) struct StateSpaceStepTuning(pub StateSpaceState);

/// `state_space_chunk`, for row classes of [`CHUNKED_ROWS`] and more.
#[derive(Clone)]
pub(crate) struct StateSpaceChunkTuning(pub StateSpaceState);

/// One argument set of either state entry; they share one contract.

impl StateSpaceState {
}

/// The two state entries differ only in the rows they serve; they share one
/// contract and argument set.
macro_rules! state_entry {
    ($tuning:ident, $module:ident, $serves:expr) => {
        impl EntryTuning for $tuning {
            type Entry = $module::Entry;


            fn bindings(&self) -> String {
                format!("A={}", self.0.activation.name())
            }

            fn statics(
                &self,
                _inputs: &ModelInputs<'_>,
            ) -> Result<Vec<(&'static str, u64)>, String> {
                Ok(self.0.shape.state_statics().to_vec())
            }






            generated_entry!($module, this => $module::Elements { A: this.0.activation });
        }
    };
}

state_entry!(StateSpaceStepTuning, state_space_step, |rows| rows
    < CHUNKED_ROWS);
state_entry!(StateSpaceChunkTuning, state_space_chunk, |rows| rows
    >= CHUNKED_ROWS);
