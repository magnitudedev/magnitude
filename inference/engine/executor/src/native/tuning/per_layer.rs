#![allow(dead_code, unused_imports, unused_variables)]
//! Tuning case of the per-layer input gate (`per_layer_gate`, Gemma PLE): the
//! gate projection of the block's residual rows, its activation, and the
//! product with the layer's slice of the per-layer inputs.

use super::cases::{projection_shape, scale_extent};
use super::{
    EntryTuning, ModelInputs, PointShape, TuningLimits, row_points,
};
use std::collections::BTreeMap;
use crate::PerLayerBinding;
use magnitude_family_contracts::{Operator, WeightKind, WeightScope};
use magnitude_kernels::per_layer_gate;
use seismic::{Element, Tensor};

/// `per_layer_gate` of the per-layer sublayers of one binding.
#[derive(Clone)]
pub(crate) struct PerLayerGateTuning {
    pub binding: PerLayerBinding,
    /// Every layer prepared with this specialization.
    pub scopes: Vec<WeightScope>,
}


impl PerLayerGateTuning {
    fn elements(&self) -> per_layer_gate::Elements {
        per_layer_gate::Elements {
            GW: self.binding.gate,
            A: self.binding.activation,
        }
    }
}

impl EntryTuning for PerLayerGateTuning {
    type Entry = per_layer_gate::Entry;


    fn bindings(&self) -> String {
        format!(
            "GW={},A={}",
            self.binding.gate.name(),
            self.binding.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let b = self.binding;
        if projection_shape(inputs, &self.scopes, WeightKind::PerLayerGate)? != (b.width, b.hidden)
        {
            return Err("the per-layer gate disagrees with the binding".into());
        }
        Ok(vec![
            ("D", b.hidden),
            ("L", b.layers),
            ("P", b.width),
            (
                "GS",
                scale_extent(inputs, &self.scopes, WeightKind::PerLayerGate)?,
            ),
        ])
    }





    generated_entry!(per_layer_gate, this => this.elements());
}
