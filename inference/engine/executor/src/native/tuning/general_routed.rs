#![allow(dead_code, unused_imports, unused_variables)]
//! Tuning cases of the general routed entries (`operators::routed`):
//! `routed_select` at every row point; `routed_gate_up` / `routed_up` and
//! `routed_down` at the decode points; `routed_experts` /
//! `routed_experts_up` and `routed_scatter` at the grouped points
//! (`routed_group` is tuned by the fused form's case). Routing tables are
//! the fused cases' synthetic tables. The shared expert and latent
//! projections are the dense cases over their own weight kinds.

use super::cases::scale_extent;
use super::routed::{
    ExpansionScales, GroupedTables, MERGED_PASS_FROM, ResidentGateUp, RoutedShape,
    bank_statics, group, routes,
};
use super::{
    EntryTuning, ModelInputs, PointShape, TuningLimits,
    row_points,
};
use std::collections::BTreeMap;
use crate::GeneralRoutedBinding;
use crate::operators::routed::fused_graph::TILE_ROWS;
use crate::planning::BankBinding;
use magnitude_family_contracts::{WeightKind, WeightScope};
use magnitude_kernels::{
    routed_down, routed_down_project, routed_experts, routed_experts_up, routed_gate_up,
    routed_scatter, routed_select, routed_select_streamed, routed_up, routed_up_part,
};
use seismic::{BuildError, Element, Tensor};

/// The fused cases' routing shape for the synthetic tables (local expert-stack
/// extent, equal to `shape.experts` when all experts live on one rank).
pub(crate) fn routing_shape(binding: &GeneralRoutedBinding) -> RoutedShape {
    let shape = binding.shape;
    RoutedShape {
        hidden: shape.expert_hidden,
        experts: shape.local_experts,
        selected: shape.selected,
        features: shape.intermediate,
        shared: 0,
    }
}

/// The element the routed sum publishes in (`general_routed::sum_element`).
fn sum_element(binding: &GeneralRoutedBinding) -> Element {
    crate::operators::routed::graph::sum_element(binding)
}

/// `routed_select`: RMS prologues, router scores, biased top-k and the
/// normalized, scaled weights. Integer routes are compared exactly, so a
/// configuration that flips a near-tie choice on the tuning rows is not
/// chosen.
#[derive(Clone)]
pub(crate) struct RoutedSelectTuning {
    pub binding: GeneralRoutedBinding,
    pub scopes: Vec<WeightScope>,
    pub epsilon: f32,
}


impl EntryTuning for RoutedSelectTuning {
    type Entry = routed_select::Entry;


    fn bindings(&self) -> String {
        let b = self.binding;
        format!(
            "NW={},RNW={},RW={},A={}",
            b.norm.name(),
            b.router_norm.name(),
            b.router.name(),
            b.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.binding.shape;
        let [_, statics @ ..] = shape.select_dimensions(0);
        let down = scale_extent(inputs, &self.scopes, WeightKind::ExpertDown)?;
        Ok([statics.as_slice(), &[("ES", shape.expert_scale_extent(down))]].concat())
    }







    generated_entry!(routed_select, this => routed_select::Elements {
        NW: this.binding.norm,
        RNW: this.binding.router_norm,
        RW: this.binding.router,
        A: this.binding.activation,
    });
}

/// `routed_select_streamed`: a streamed layer's decode selection, its
/// resident selection's (`routed_select`) decode launches and parameters
/// with the resolve and, at `AHEAD` 1, the next layer's hints. It follows
/// the resident selection's unit (`Specializer::tuned_following`): SPLIT
/// (CUDA), which sets the order the logits' partial planes are summed in,
/// is the resident choice's, so its bits are the resident's; SIMDGROUPS,
/// which changes no bit, is searched for its own launch, which does more
/// than the resident's. Its points are the decode points over the layers
/// that launch it, its operands the resident's over them with the next
/// layer's hinted weights and a bank's ([`BankOperands`]).
#[derive(Clone)]
pub(crate) struct RoutedSelectStreamedTuning {
    /// The resident selection it follows, over every layer of the binding:
    /// its static values are the streamed selection's.
    pub resident: RoutedSelectTuning,
    /// The streamed layers that launch it.
    pub layers: Vec<WeightScope>,
    pub bank: BankBinding,
}


impl RoutedSelectStreamedTuning {
    fn elements(&self) -> routed_select_streamed::Elements {
        let b = self.resident.binding;
        routed_select_streamed::Elements {
            NW: b.norm,
            RNW: b.router_norm,
            RW: b.router,
            A: b.activation,
        }
    }
}

impl EntryTuning for RoutedSelectStreamedTuning {
    type Entry = routed_select_streamed::Entry;


    fn bindings(&self) -> String {
        self.resident.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let mut statics = self.resident.statics(inputs)?;
        statics.extend(bank_statics(self.bank));
        Ok(statics)
    }







    generated_entry!(routed_select_streamed, this => this.elements());
}

/// The decode expansion: `routed_gate_up` (gated experts) or `routed_up`.
#[derive(Clone)]
pub(crate) struct RoutedExpandDecodeTuning {
    pub binding: GeneralRoutedBinding,
    pub scopes: Vec<WeightScope>,
    /// The experts its launches read their stacks at
    /// ([`super::decode_experts`]): the bank's slots where the load serves
    /// them.
    pub experts: u64,
}



impl RoutedExpandDecodeTuning {

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.binding.shape;
        let [_, mut statics @ ..] = shape.expert_dimensions(0);
        statics[1] = ("E", self.experts);
        let scales = ExpansionScales::statics(inputs, &self.scopes, shape.experts_expansion.gated)?;
        Ok([statics.as_slice(), &scales].concat())
    }

}

/// `routed_gate_up` over [`RoutedExpandDecodeTuning`].
#[derive(Clone)]
pub(crate) struct RoutedGateUpTuning(pub RoutedExpandDecodeTuning);

/// `routed_up` over [`RoutedExpandDecodeTuning`].
#[derive(Clone)]
pub(crate) struct RoutedUpTuning(pub RoutedExpandDecodeTuning);

impl EntryTuning for RoutedGateUpTuning {
    type Entry = routed_gate_up::Entry;


    fn bindings(&self) -> String {
        let b = self.0.binding;
        format!(
            "EGW={},EUW={},A={}{}",
            b.expert_gate.unwrap_or(b.expert_up).name(),
            b.expert_up.name(),
            b.activation.name(),
            super::experts_text(self.0.experts, b.shape.local_experts)
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let limit = crate::operators::glu_limit_word(self.0.binding.shape.experts_expansion.limit);
        Ok([self.0.statics(inputs)?, vec![("LB", limit)]].concat())
    }






    generated_entry!(routed_gate_up, this => this.elements());
}

impl ResidentGateUp for RoutedGateUpTuning {
    fn over(&self, layers: &[WeightScope]) -> Self {
        Self(RoutedExpandDecodeTuning { scopes: layers.to_vec(), ..self.0.clone() })
    }

    fn routing(&self) -> RoutedShape {
        RoutedShape { experts: self.0.experts, ..routing_shape(&self.0.binding) }
    }

    fn elements(&self) -> routed_gate_up::Elements {
        let b = self.0.binding;
        routed_gate_up::Elements {
            EGW: b.expert_gate.unwrap_or(b.expert_up),
            EUW: b.expert_up,
            A: b.activation,
        }
    }
}

impl EntryTuning for RoutedUpTuning {
    type Entry = routed_up::Entry;


    fn bindings(&self) -> String {
        let b = self.0.binding;
        format!(
            "EUW={},A={}{}",
            b.expert_up.name(),
            b.activation.name(),
            super::experts_text(self.0.experts, b.shape.local_experts)
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        self.0.statics(inputs)
    }






    generated_entry!(routed_up, this => routed_up::Elements {
        EUW: this.0.binding.expert_up,
        A: this.0.binding.activation,
    });
}

/// `routed_up_part`: a streamed plain-expansion layer's up in passes over one
/// product, following its resident `routed_up` (`Specializer::tuned_following`).
#[derive(Clone)]
pub(crate) struct RoutedUpPartTuning {
    pub resident: RoutedUpTuning,
    pub layers: Vec<WeightScope>,
    pub bank: BankBinding,
}


impl EntryTuning for RoutedUpPartTuning {
    type Entry = routed_up_part::Entry;


    fn bindings(&self) -> String {
        self.resident.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        self.resident.statics(inputs)
    }







    generated_entry!(routed_up_part, this => routed_up_part::Elements {
        EUW: this.resident.0.binding.expert_up,
        A: this.resident.0.binding.activation,
    });
}

/// `routed_down`: the selected experts' down projections, weighted in slot
/// order, onto the base (decode rows).
#[derive(Clone)]
pub(crate) struct RoutedDownTuning {
    pub binding: GeneralRoutedBinding,
    pub scopes: Vec<WeightScope>,
    /// The experts its launches read their stack at
    /// ([`super::decode_experts`]).
    pub experts: u64,
}


impl EntryTuning for RoutedDownTuning {
    type Entry = routed_down::Entry;


    fn bindings(&self) -> String {
        let b = self.binding;
        format!(
            "EDW={},A={},R={}{}",
            b.expert_down.name(),
            b.activation.name(),
            sum_element(&b).name(),
            super::experts_text(self.experts, b.shape.local_experts)
        )
    }

    fn statics(&self, _: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let [_, mut statics @ ..] = self.binding.shape.expert_dimensions(0);
        statics[1] = ("E", self.experts);
        Ok(statics.to_vec())
    }






    generated_entry!(routed_down, this => routed_down::Elements {
        EDW: this.binding.expert_down,
        A: this.binding.activation,
        R: sum_element(&this.binding),
    });
}

/// `routed_down_project`: the device's projections of a streamed layer's
/// general combine, its resident down's (`routed_down`) launches and
/// parameters publishing the projections for `routed_down_sited`, following
/// the resident down's unit of each row range as `RoutedOutputProjectTuning`
/// follows its output's.
#[derive(Clone)]
pub(crate) struct RoutedDownProjectTuning {
    /// The resident down it follows, over every layer of the binding.
    pub resident: RoutedDownTuning,
    /// The streamed (or resident) layers that launch it.
    pub layers: Vec<WeightScope>,
    /// `Some(bank)` for streamed layers (`FLIGHT > 0`); `None` for resident
    /// layers using `expert_output_norm` (`FLIGHT = 0, P = 0`).
    pub bank: Option<crate::BankBinding>,
}


impl EntryTuning for RoutedDownProjectTuning {
    type Entry = routed_down_project::Entry;


    fn bindings(&self) -> String {
        self.resident.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        self.resident.statics(inputs)
    }







    generated_entry!(routed_down_project, this => routed_down_project::Elements {
        EDW: this.resident.binding.expert_down,
        A: this.resident.binding.activation,
    });
}

/// The grouped expert tiles: `routed_experts` (gated) or
/// `routed_experts_up`.
#[derive(Clone)]
pub(crate) struct RoutedExpertTilesTuning {
    pub binding: GeneralRoutedBinding,
    pub scopes: Vec<WeightScope>,
    pub chunk_div: u64,
}


impl RoutedExpertTilesTuning {

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.binding.shape;
        let mut statics = vec![
            ("H", shape.expert_hidden),
            ("E", shape.local_experts),
            ("F", shape.intermediate),
            ("T", TILE_ROWS),
            ("CD", self.chunk_div.max(1)),
        ];
        statics.extend(ExpansionScales::statics(
            inputs,
            &self.scopes,
            shape.experts_expansion.gated,
        )?);
        Ok(statics)
    }

}

/// `routed_experts` over [`RoutedExpertTilesTuning`].
#[derive(Clone)]
pub(crate) struct RoutedGatedTilesTuning(pub RoutedExpertTilesTuning);

/// `routed_experts_up` over [`RoutedExpertTilesTuning`].
#[derive(Clone)]
pub(crate) struct RoutedUpTilesTuning(pub RoutedExpertTilesTuning);

impl EntryTuning for RoutedGatedTilesTuning {
    type Entry = routed_experts::Entry;


    fn bindings(&self) -> String {
        let b = self.0.binding;
        format!(
            "EGW={},EUW={},EDW={},A={}",
            b.expert_gate.unwrap_or(b.expert_up).name(),
            b.expert_up.name(),
            b.expert_down.name(),
            b.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let limit = crate::operators::glu_limit_word(self.0.binding.shape.experts_expansion.limit);
        Ok([self.0.statics(inputs)?, vec![("LB", limit)]].concat())
    }







    generated_entry!(routed_experts, this => routed_experts::Elements {
        EGW: this.0.binding.expert_gate.unwrap_or(this.0.binding.expert_up),
        EUW: this.0.binding.expert_up,
        EDW: this.0.binding.expert_down,
        A: this.0.binding.activation,
    });
}

impl EntryTuning for RoutedUpTilesTuning {
    type Entry = routed_experts_up::Entry;


    fn bindings(&self) -> String {
        let b = self.0.binding;
        format!(
            "EUW={},EDW={},A={}",
            b.expert_up.name(),
            b.expert_down.name(),
            b.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let mut statics = self.0.statics(inputs)?;
        statics.push(("RHT", u64::from(self.0.binding.shape.input_basis)));
        Ok(statics)
    }







    generated_entry!(routed_experts_up, this => routed_experts_up::Elements {
        EUW: this.0.binding.expert_up,
        EDW: this.0.binding.expert_down,
        A: this.0.binding.activation,
    });
}

/// `routed_scatter`: the grouped outputs unpermuted and weighted onto the
/// base (grouped rows).
#[derive(Clone)]
pub(crate) struct RoutedScatterTuning {
    pub binding: GeneralRoutedBinding,
    /// Layers prepared with this specialization.
    pub layers: usize,
}


impl EntryTuning for RoutedScatterTuning {
    type Entry = routed_scatter::Entry;


    fn bindings(&self) -> String {
        format!(
            "A={},R={}",
            self.binding.activation.name(),
            sum_element(&self.binding).name()
        )
    }

    fn statics(&self, _: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.binding.shape;
        Ok(vec![("H", shape.expert_hidden), ("K", shape.selected)])
    }






    generated_entry!(routed_scatter, this => routed_scatter::Elements {
        A: this.binding.activation,
        R: sum_element(&this.binding),
    });
}
