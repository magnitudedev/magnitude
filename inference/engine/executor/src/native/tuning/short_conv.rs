#![allow(dead_code, unused_imports, unused_variables)]
//! Tuning cases of the short-convolution block (`operators::short_conv`):
//! the normed `u | C` projection (`short_conv_project`) and the output
//! projection (`attention_output` over one head of `channels`).
//! `short_conv_rows` declares no parameters.

use super::cases::{packing_statics, projection_shape, scale_extent, scale_statics};
use super::{
    EntryTuning, ModelInputs, PointShape, TuningLimits, row_points,
};
use std::collections::BTreeMap;
use crate::ShortConvBinding;
use magnitude_family_contracts::{WeightKind, WeightScope};
use magnitude_kernels::{attention_output, short_conv_project};
use seismic::{Element, Tensor};

/// `short_conv_project`: the input RMS and the `B`, `C`, `X` projections.
#[derive(Clone)]
pub(crate) struct ShortConvProjectTuning {
    pub binding: ShortConvBinding,
    pub scopes: Vec<WeightScope>,
    pub epsilon: f32,
}


/// The short convolution's projections, in `short_conv_project`'s order (its
/// B, C and X weights).
const PROJECTIONS: [WeightKind; 3] = [
    WeightKind::ShortConvInputGate,
    WeightKind::ShortConvOutputGate,
    WeightKind::ShortConvValue,
];

impl ShortConvProjectTuning {
    fn elements(&self) -> short_conv_project::Elements {
        let b = self.binding;
        short_conv_project::Elements {
            NW: b.norm,
            BW: b.input_gate,
            CW: b.output_gate,
            XW: b.value,
            A: b.activation,
        }
    }
}

impl EntryTuning for ShortConvProjectTuning {
    type Entry = short_conv_project::Entry;


    fn bindings(&self) -> String {
        let b = self.binding;
        format!(
            "NW={},BW={},CW={},XW={},A={}",
            b.norm.name(),
            b.input_gate.name(),
            b.output_gate.name(),
            b.value.name(),
            b.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.binding.shape;
        for kind in PROJECTIONS {
            if projection_shape(inputs, &self.scopes, kind)? != (shape.channels, shape.hidden) {
                return Err(format!(
                    "the short convolution {kind:?} projection disagrees with the binding"
                ));
            }
        }
        let [_, statics @ ..] = shape.project_dimensions(0);
        let mut statics = statics.to_vec();
        let [b, c, x] = PROJECTIONS;
        statics.extend(scale_statics(
            inputs,
            &self.scopes,
            &[("BS", Some(b)), ("CS", Some(c)), ("XS", Some(x))],
        )?);
        Ok(statics)
    }





    generated_entry!(short_conv_project, this => this.elements());
}

/// `attention_output` as the short-convolution output projection plus
/// residual.
#[derive(Clone)]
pub(crate) struct ShortConvOutputTuning {
    pub binding: ShortConvBinding,
    pub scopes: Vec<WeightScope>,
}


impl EntryTuning for ShortConvOutputTuning {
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
            != (shape.hidden, shape.channels)
        {
            return Err(
                "the short convolution output projection disagrees with the binding".into(),
            );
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
