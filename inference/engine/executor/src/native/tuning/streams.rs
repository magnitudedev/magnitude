#![allow(dead_code, unused_imports, unused_variables)]
//! Tuning cases of a decoder's hyper-connection mix sites
//! (`operators::streams`): `stream_mix_down` at the sublayers' sites (with
//! inject values) or the exit site (without), and `stream_mix_up` at every
//! site. The widening (`repeat_rows`) has no tuning parameters.

use super::{
    EntryTuning, ModelInputs, PointShape, TuningLimits, row_points,
};
use std::collections::BTreeMap;
use crate::operators::streams::{LowRankGeometry, MixDownBinding, MixUpBinding, StreamsGeometry};
use magnitude_family_contracts::{WeightKind, WeightScope};
use magnitude_kernels::{stream_mix_down, stream_mix_up};
use seismic::{BuildError, Element, Tensor};

/// The low-rank streams' geometry of the tuned model, whose mix sites these
/// cases tune.
fn geometry(inputs: &ModelInputs<'_>) -> Result<LowRankGeometry, String> {
    StreamsGeometry::of(&inputs.definition.decoder)
        .map_err(|error| error.to_string())?
        .ok_or("the decoder has a single residual stream")?
        .low_rank()
        .ok_or_else(|| "the decoder's streams mix by Sinkhorn, not by low-rank sites".into())
}


/// `stream_mix_down` at the mix sites `scopes`: sublayers' sites, with
/// inject values, or exit sites, without.
#[derive(Clone)]
pub(crate) struct StreamMixDownTuning {
    pub binding: MixDownBinding,
    /// Every site prepared with this specialization.
    pub scopes: Vec<WeightScope>,
    pub epsilon: f32,
}


impl StreamMixDownTuning {
    fn elements(&self) -> stream_mix_down::Elements {
        stream_mix_down::Elements {
            NW: self.binding.norm,
            DW: self.binding.down,
            IW: self.binding.inject_element(),
            A: self.binding.activation,
        }
    }
}

impl EntryTuning for StreamMixDownTuning {
    type Entry = stream_mix_down::Entry;


    fn bindings(&self) -> String {
        let elements = self.elements();
        format!(
            "NW={},DW={},IW={},A={},C={}",
            elements.NW.name(),
            elements.DW.name(),
            elements.IW.name(),
            elements.A.name(),
            u64::from(self.binding.injected())
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let geometry = geometry(inputs)?;
        Ok(vec![
            ("H", geometry.hidden),
            ("S", geometry.streams),
            ("LR", geometry.rank),
            ("C", u64::from(self.binding.injected())),
        ])
    }





    generated_entry!(stream_mix_down, this => this.elements());
}

/// `stream_mix_up` at every mix site `scopes`.
#[derive(Clone)]
pub(crate) struct StreamMixUpTuning {
    pub binding: MixUpBinding,
    pub scopes: Vec<WeightScope>,
}


impl StreamMixUpTuning {
    fn elements(&self) -> stream_mix_up::Elements {
        stream_mix_up::Elements {
            UW: self.binding.up,
            NW: self.binding.norm,
            A: self.binding.activation,
        }
    }
}

impl EntryTuning for StreamMixUpTuning {
    type Entry = stream_mix_up::Entry;


    fn bindings(&self) -> String {
        format!(
            "UW={},NW={},A={}",
            self.binding.up.name(),
            self.binding.norm.name(),
            self.binding.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let geometry = geometry(inputs)?;
        Ok(vec![
            ("H", geometry.hidden),
            ("S", geometry.streams),
            ("LR", geometry.rank),
        ])
    }





    generated_entry!(stream_mix_up, this => this.elements());
}
