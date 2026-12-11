#![allow(dead_code, unused_imports, unused_variables)]
//! Tuning cases of the routed (mixture-of-experts) entries. `routed_route`
//! serves every row class; the decode entries (`routed_expand`, or
//! `routed_route_shared` and `routed_gate_up` where the backend declares the
//! former, and `routed_output`) are tuned at the decode row points, the grouped
//! entries (`routed_group`, `routed_experts`,
//! `routed_combine`) at the grouped ones; each projecting entry is tuned
//! per row range of the rows it serves (`ranged::row_ranges` of
//! [`DECODE_SERVED`] or [`GROUPED_SERVED`]). Routing tables are synthetic:
//! every row selects distinct experts with the uneven expert loads of real
//! routing (`routes`), and the grouped tables are formed from them exactly as
//! `routed_group` forms them.
//!
//! Route and group write their tables through `&mut` parameters; each
//! argument set owns those tables as case state.

use super::cases::scale_extent;
use super::{
    EntryTuning, ModelInputs, PointShape, TuningLimits,
    row_points, };
use std::collections::BTreeMap;
use crate::operators::routed::fused_graph::{TILE_ROWS, grouped_blocks};
use crate::planning::{BankBinding, RoutedBinding};
use magnitude_family_contracts::{GluLimit, Operator, RouteNormalization, WeightKind, WeightScope};
use magnitude_kernels::constants::{
    MAP_RECORD, MAP_WORDS, POLICY_LINK_NS, POLICY_PRICED, POLICY_WORDS, SOURCE_ROWS, STEP_WORDS, VERIFY_ROWS,
};
use magnitude_kernels::{
    routed_combine, routed_expand, routed_experts, routed_gate_up, routed_gate_up_part, routed_group,
    routed_output, routed_output_project, routed_output_streamed, routed_route,
    routed_route_shared, routed_route_streamed,
};
use seismic::{BuildError, Element, Tensor};
use std::ops::Range;

/// The routed geometry every case of one binding shares.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RoutedShape {
    pub hidden: u64,
    pub experts: u64,
    pub selected: u64,
    pub features: u64,
    pub shared: u64,
}

impl RoutedShape {
    /// The geometry of the fused form's `binding`.
    pub(crate) fn of(binding: &RoutedBinding) -> Self {
        Self {
            hidden: binding.hidden,
            experts: binding.experts,
            selected: binding.selected,
            features: binding.features,
            shared: binding.shared,
        }
    }

    /// The local expert-stack geometry of the fused form's `binding`
    /// (`local_experts` equals `experts` when all experts live on one rank).
    pub(crate) fn local_of(binding: &RoutedBinding) -> Self {
        Self {
            experts: binding.local_experts,
            ..Self::of(binding)
        }
    }

}

/// The rows the decode form serves.
pub(crate) const DECODE_SERVED: Range<u64> = 1..VERIFY_ROWS + 1;

/// The rows the grouped form serves: every row past the decode form.
pub(crate) const GROUPED_SERVED: Range<u64> = VERIFY_ROWS + 1..u64::MAX;

/// The smallest row count of a merged-pass grouped expert invocation:
/// above `1024` rows, merged prompt passes amortize per-expert setup across
/// multiple blocks per expert and compete in a different form regime from
/// small-grouped launches (`9..1025`).
pub(crate) const MERGED_PASS_FROM: u64 = 1025;




/// Distinct experts per row with the uneven expert loads of real routing: the
/// expert of popularity rank r is (p r) mod E, p the first of 101, 103 and 107
/// that E is no multiple of (a permutation: p is prime; a bank's slot count
/// may be a multiple of 101), and each row draws its choices by popularity
/// without replacement from a fixed-seed generator.
///
/// Decode verify bursts (`rows <= VERIFY_ROWS`) use Zipf popularity
/// `1 / (r + 1)^1.4` so an 8-row burst (`M=8, K=10, E=256..512`) shares
/// ~45-55% of its picks (`U(8) ~ 38-42` unique experts out of 80).
/// Grouped prefill passes (`rows > VERIFY_ROWS`) span diverse tokens across
/// load-balanced experts and use `1 / (r + 1)^0.5`: `1.4` at `M=2048`
/// starves 86% of experts to `<= 32` rows (median 6) while keeping the top
/// experts L2-resident, inverting `BM=64, INT8=1` vs `BM=32, INT8=0`.
pub(crate) fn routes(rows: u64, shape: RoutedShape) -> Vec<i32> {
    assert!(
        shape.experts >= shape.selected,
        "invariant violated: tuning routes() needs at least {} distinct experts per row, got {}",
        shape.selected,
        shape.experts
    );
    let experts = shape.experts as usize;
    let stride = [101, 103, 107]
        .into_iter()
        .find(|prime| experts % prime != 0)
        .expect("an expert count is a multiple of none of 101, 103 and 107");
    let exponent = if rows <= VERIFY_ROWS { 1.4 } else { 0.5 };
    let popularity = (0..experts)
        .map(|rank| 1.0 / ((rank + 1) as f64).powf(exponent))
        .collect::<Vec<_>>();
    let total = popularity.iter().sum::<f64>();
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut routes = Vec::with_capacity(rows as usize * shape.selected as usize);
    for _ in 0..rows {
        let mut taken = vec![false; experts];
        let mut remaining = total;
        for _ in 0..shape.selected {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            let mut target = (state >> 11) as f64 / (1_u64 << 53) as f64 * remaining;
            // The last untaken expert absorbs the rounding of `remaining`.
            let mut rank = 0;
            for candidate in (0..experts).filter(|&candidate| !taken[candidate]) {
                rank = candidate;
                target -= popularity[candidate];
                if target < 0.0 {
                    break;
                }
            }
            taken[rank] = true;
            remaining -= popularity[rank];
            routes.push(((rank * stride) % experts) as i32);
        }
    }
    routes
}

/// The tables `routed_group` forms from `routes`: (order [B, T],
/// inverse [M, K], blocks [B]).
pub(crate) fn group(
    routes: &[i32],
    rows: u64,
    shape: RoutedShape,
) -> Result<(Vec<i32>, Vec<i32>, Vec<i32>), String> {
    let blocks = grouped_blocks(rows, shape.experts, shape.selected)?.fixed();
    let tile = TILE_ROWS as usize;
    let mut order = vec![-1; blocks as usize * tile];
    let mut inverse = vec![0; routes.len()];
    let mut table = vec![-1; blocks as usize];
    let mut block = 0usize;
    for expert in 0..shape.experts as i32 {
        let mut lane = 0usize;
        for (flat, route) in routes.iter().enumerate() {
            if *route != expert {
                continue;
            }
            table[block] = expert;
            order[block * tile + lane] = (flat / shape.selected as usize) as i32;
            inverse[flat] = (block * tile + lane) as i32;
            lane += 1;
            if lane == tile {
                lane = 0;
                block += 1;
            }
        }
        if lane > 0 {
            block += 1;
        }
    }
    Ok((order, inverse, table))
}


/// `routed_route`: RMS prologue, router softmax, top-k selection and the
/// shared expert's coefficient. `SIMDGROUPS` reassociates the router's
/// reductions (arithmetic); its integer routes are still compared exactly,
/// so a configuration that flips a near-tie choice on the tuning rows is
/// not chosen.
#[derive(Clone)]
pub(crate) struct RoutedRouteTuning {
    pub norm: Element,
    pub router: Element,
    pub activation: Element,
    pub shape: RoutedShape,
    pub scopes: Vec<WeightScope>,
    pub epsilon: f32,
    /// Whether the route serves the decode rows too (the expand form), or
    /// only the grouped rows (the shared-route form).
    pub decode: bool,
}


impl RoutedRouteTuning {
    fn elements(&self) -> routed_route::Elements {
        routed_route::Elements {
            NW: self.norm,
            RW: self.router,
            SRW: Element::f32(),
            A: self.activation,
        }
    }

}

impl EntryTuning for RoutedRouteTuning {
    type Entry = routed_route::Entry;


    fn bindings(&self) -> String {
        format!(
            "NW={},RW={},A={}",
            self.norm.name(),
            self.router.name(),
            self.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.shape;
        let (parts, norm) = inputs.input_form(&self.scopes, shape.hidden)?;
        Ok(vec![
            ("H", shape.hidden),
            ("E", shape.experts),
            ("K", shape.selected),
            ("PT", parts),
            ("NM", norm),
            ("ES", scale_extent(inputs, &self.scopes, WeightKind::ExpertDown)?),
        ])
    }







    generated_entry!(routed_route, this => this.elements());
}

/// `routed_route_shared`: `routed_route` with the shared expert's gate/up
/// (decode rows). SIMDGROUPS and ROWS never change bits; LANES reassociates
/// the shared expert's reductions (arithmetic). Routes are compared exactly,
/// as for `routed_route`.
#[derive(Clone)]
pub(crate) struct RoutedRouteSharedTuning {
    pub route: RoutedRouteTuning,
    pub shared_gate: Element,
    pub shared_up: Element,
}


impl EntryTuning for RoutedRouteSharedTuning {
    type Entry = routed_route_shared::Entry;


    fn bindings(&self) -> String {
        format!(
            "NW={},RW={},SGW={},SUW={},A={}",
            self.route.norm.name(),
            self.route.router.name(),
            self.shared_gate.name(),
            self.shared_up.name(),
            self.route.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.route.shape;
        let (parts, norm) = inputs.input_form(&self.route.scopes, shape.hidden)?;
        Ok(vec![
            ("H", shape.hidden),
            ("E", shape.experts),
            ("K", shape.selected),
            ("S", shape.shared),
            ("PT", parts),
            ("NM", norm),
            ("ES", scale_extent(inputs, &self.route.scopes, WeightKind::ExpertDown)?),
        ])
    }







    generated_entry!(routed_route_shared, this => routed_route_shared::Elements {
        NW: this.route.norm,
        RW: this.route.router,
        SRW: Element::f32(),
        SGW: this.shared_gate,
        SUW: this.shared_up,
        A: this.route.activation,
    });
}

/// The bank operands of a streamed layer's route or selection
/// (`routed_route_streamed`, `routed_select_streamed`) at one point of
/// `rows` rows, in the storage the bank holds each in
/// (`ExpertBankPlan::layout`: its words host-shared, the step's sources
/// the device's): a group map of the layer's experts alone
/// (`home` 0) that holds none of them, and where the bank has a host tier a
/// tier map that holds none either, so every choice is requested and, across
/// a link, assigned (the resolve's most work); policy words clear (no layer
/// whole), so the route resolves and, at an `AHEAD` above 0, hints the
/// layers ahead while the next lacks an expert (the launch with every piece of work); and the step's
/// sequence 1. The words it
/// writes are states.
pub(crate) fn tier_experts(bank: BankBinding) -> u64 {
    match bank.tier {
        0 => 0,
        _ => bank.experts,
    }
}




/// `routed_route_streamed`: a streamed layer's decode route, its resident
/// route's (`routed_route_shared`) launch and parameters with the resolve
/// and, at `AHEAD` 1, the next layer's hints. Each row range of it follows
/// the resident route's unit of that range
/// (`Specializer::tuned_ranges_following`): LANES (Metal) or KSPLIT
/// (CUDA), which set the shared expert's reduction order, are the resident
/// choice's, so its bits are the resident's; SIMDGROUPS and ROWS or TPW,
/// which change no bit, are searched for its own launch, which does more
/// than the resident's. Its points are the decode points over the layers
/// that launch it, its operands the resident's over them with the next
/// layer's hinted weights and a bank's ([`BankOperands`]).
#[derive(Clone)]
pub(crate) struct RoutedRouteStreamedTuning {
    /// The resident route it follows, over every layer of the binding: its
    /// static values are the streamed route's.
    pub resident: RoutedRouteSharedTuning,
    /// The streamed layers that launch it.
    pub layers: Vec<WeightScope>,
    pub bank: BankBinding,
}


impl RoutedRouteStreamedTuning {
    fn elements(&self) -> routed_route_streamed::Elements {
        let route = &self.resident.route;
        routed_route_streamed::Elements {
            NW: route.norm,
            RW: route.router,
            SRW: Element::f32(),
            SGW: self.resident.shared_gate,
            SUW: self.resident.shared_up,
            A: route.activation,
        }
    }
}

impl EntryTuning for RoutedRouteStreamedTuning {
    type Entry = routed_route_streamed::Entry;


    fn bindings(&self) -> String {
        self.resident.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let mut statics = self.resident.statics(inputs)?;
        statics.extend(bank_statics(self.bank));
        Ok(statics)
    }







    generated_entry!(routed_route_streamed, this => this.elements());
}

/// The static values a streamed layer's route or selection adds to its
/// resident entry's: its tier map's experts (`TM`, [`tier_experts`]).
pub(crate) fn bank_statics(bank: BankBinding) -> [(&'static str, u64); 1] {
    [("TM", tier_experts(bank))]
}

/// `routed_group`: the grouped form's expert tiles, formed from the
/// routes. Its parameters are mappings.
#[derive(Clone)]
pub(crate) struct RoutedGroupTuning {
    pub shape: RoutedShape,
    /// Layers prepared with this specialization.
    pub layers: usize,
}


impl EntryTuning for RoutedGroupTuning {
    type Entry = routed_group::Entry;


    fn bindings(&self) -> String {
        "fixed".into()
    }

    fn statics(&self, _: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        Ok(vec![("E", self.shape.experts), ("K", self.shape.selected)])
    }






    generated_entry!(routed_group);
}

/// Unit per-expert gate and up scale operands of an expansion at their
/// planned extents (the gate's absent for up-only experts).
pub(super) struct ExpansionScales {
    pub(super) gate: Tensor,
    pub(super) up: Tensor,
}

impl ExpansionScales {

    /// The statics of the gate and up scales `scopes` share: GS (gated
    /// experts only) and US.
    pub(super) fn statics(
        inputs: &ModelInputs<'_>,
        scopes: &[WeightScope],
        gated: bool,
    ) -> Result<Vec<(&'static str, u64)>, String> {
        let up = ("US", scale_extent(inputs, scopes, WeightKind::ExpertUp)?);
        Ok(match gated {
            true => vec![("GS", scale_extent(inputs, scopes, WeightKind::ExpertGate)?), up],
            false => vec![up],
        })
    }
}

/// What a grouped expert pass reads beside its `order` and `blocks`: the
/// grouped rows, the blocks they fill (`table`'s experts), and the absent map
/// and step, so every expert is read from the stacks by index (which also
/// bind as its records).
pub(super) struct GroupedTables {
    pub(super) first: Tensor,
    pub(super) rows: Tensor,
    pub(super) used: Tensor,
    pub(super) map: Tensor,
    pub(super) step: Tensor,
}

impl GroupedTables {
}


/// `routed_expand`: the selected experts' and the shared expert's
/// gate/up with SiLU·mul (decode rows).
#[derive(Clone)]
pub(crate) struct RoutedExpandTuning {
    pub expert_gate: Element,
    pub expert_up: Element,
    pub shared_gate: Element,
    pub shared_up: Element,
    pub activation: Element,
    pub shape: RoutedShape,
    pub scopes: Vec<WeightScope>,
    /// The experts its launches read their stacks at
    /// ([`super::decode_experts`]): the bank's slots where the load serves
    /// them.
    pub experts: u64,
}


impl RoutedExpandTuning {
    fn elements(&self) -> routed_expand::Elements {
        routed_expand::Elements {
            EGW: self.expert_gate,
            EUW: self.expert_up,
            SGW: self.shared_gate,
            SUW: self.shared_up,
            A: self.activation,
        }
    }
}

impl EntryTuning for RoutedExpandTuning {
    type Entry = routed_expand::Entry;


    fn bindings(&self) -> String {
        format!(
            "EGW={},EUW={},SGW={},SUW={},A={}{}",
            self.expert_gate.name(),
            self.expert_up.name(),
            self.shared_gate.name(),
            self.shared_up.name(),
            self.activation.name(),
            super::experts_text(self.experts, self.shape.experts)
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.shape;
        let mut statics = vec![
            ("H", shape.hidden),
            ("K", shape.selected),
            ("F", shape.features),
            ("S", shape.shared),
        ];
        statics.extend(ExpansionScales::statics(inputs, &self.scopes, true)?);
        Ok(statics)
    }






    generated_entry!(routed_expand, this => this.elements());
}



/// `routed_gate_up` (SiLU) of the shared-route form: the selected experts'
/// gate/up (decode rows).
#[derive(Clone)]
pub(crate) struct RoutedChoicesTuning {
    pub expert_gate: Element,
    pub expert_up: Element,
    pub activation: Element,
    pub shape: RoutedShape,
    pub scopes: Vec<WeightScope>,
    /// The experts its launches read their stacks at
    /// ([`super::decode_experts`]).
    pub experts: u64,
}


impl EntryTuning for RoutedChoicesTuning {
    type Entry = routed_gate_up::Entry;


    fn bindings(&self) -> String {
        format!(
            "EGW={},EUW={},A={}{}",
            self.expert_gate.name(),
            self.expert_up.name(),
            self.activation.name(),
            super::experts_text(self.experts, self.shape.experts)
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.shape;
        let mut statics = vec![
            ("H", shape.hidden),
            ("K", shape.selected),
            ("F", shape.features),
            ("LB", GluLimit::word(None)),
        ];
        statics.extend(ExpansionScales::statics(inputs, &self.scopes, true)?);
        Ok(statics)
    }






    generated_entry!(routed_gate_up, this => this.elements());
}

impl ResidentGateUp for RoutedChoicesTuning {
    fn over(&self, layers: &[WeightScope]) -> Self {
        Self { scopes: layers.to_vec(), ..self.clone() }
    }

    fn routing(&self) -> RoutedShape {
        RoutedShape { experts: self.experts, ..self.shape }
    }

    fn elements(&self) -> routed_gate_up::Elements {
        routed_gate_up::Elements {
            EGW: self.expert_gate,
            EUW: self.expert_up,
            A: self.activation,
        }
    }
}

/// `routed_output`: the selected experts' down projections in slot
/// order, the shared expert's, and the residual (decode rows).
#[derive(Clone)]
pub(crate) struct RoutedOutputTuning {
    pub expert_down: Element,
    pub shared_down: Element,
    /// The layer's norm's element, which its operand norm binds (`NW`).
    pub norm: Element,
    pub activation: Element,
    pub shape: RoutedShape,
    pub scopes: Vec<WeightScope>,
    /// The experts its launches read their stack at
    /// ([`super::decode_experts`]).
    pub experts: u64,
}


impl RoutedOutputTuning {
    fn elements(&self) -> routed_output::Elements {
        routed_output::Elements {
            EDW: self.expert_down,
            SDW: self.shared_down,
            A: self.activation,
            NW: self.norm,
        }
    }
}

impl EntryTuning for RoutedOutputTuning {
    type Entry = routed_output::Entry;


    fn bindings(&self) -> String {
        format!(
            "EDW={},SDW={},A={}{}",
            self.expert_down.name(),
            self.shared_down.name(),
            self.activation.name(),
            super::experts_text(self.experts, self.shape.experts)
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.shape;
        let (streams, inject) = inputs.join(&self.scopes)?;
        Ok(vec![
            ("H", shape.hidden),
            ("K", shape.selected),
            ("F", shape.features),
            ("S", shape.shared),
            ("SN", streams),
            ("IN", inject),
        ])
    }






    generated_entry!(routed_output, this => this.elements());
}


/// `routed_output_project`: the device's projections of a streamed layer's
/// fused combine, its resident output's (`routed_output`) launches and
/// parameters publishing the projections for the sum `routed_output_sited`
/// forms once the CPU site has answered. Each row range of it follows the
/// resident output's unit of that range
/// (`Specializer::tuned_ranges_following`), so it keeps that output's
/// arithmetic choice and its bits at every row, and is tuned in its launch
/// shape over the streamed layers.
#[derive(Clone)]
pub(crate) struct RoutedOutputProjectTuning {
    /// The resident output it follows, over every layer of the binding.
    pub resident: RoutedOutputTuning,
    /// The streamed layers that launch it.
    pub layers: Vec<WeightScope>,
}

impl EntryTuning for RoutedOutputProjectTuning {
    type Entry = routed_output_project::Entry;


    fn bindings(&self) -> String {
        self.resident.bindings()
    }

    /// The resident output's statics but its join's (`SN`, `IN`), which the
    /// sum takes.
    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        Ok(self.resident.statics(inputs)?.into_iter().filter(|(name, _)| !matches!(*name, "SN" | "IN")).collect())
    }






    generated_entry!(routed_output_project, this => routed_output_project::Elements {
        EDW: this.resident.expert_down,
        SDW: this.resident.shared_down,
        A: this.resident.activation,
    });
}

/// Tuning case for `routed_output_streamed`: wraps `RoutedOutputCase` with
/// empty site buffers (no choices CPU-sited during tuning so no wait occurs).

/// Single-launch streamed fused decode output (`routed_output_streamed`):
/// follows `resident`'s output arithmetic and launch tuning on backends that
/// park in kernels (CUDA).
#[derive(Clone)]
pub(crate) struct RoutedOutputStreamedTuning {
    /// The resident output it follows, over every layer of the binding.
    pub resident: RoutedOutputTuning,
    /// The streamed layers that launch it.
    pub layers: Vec<WeightScope>,
}

impl EntryTuning for RoutedOutputStreamedTuning {
    type Entry = magnitude_kernels::routed_output_streamed::Entry;


    fn bindings(&self) -> String {
        self.resident.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        self.resident.statics(inputs)
    }







    generated_entry!(routed_output_streamed, this => routed_output_streamed::Elements {
        EDW: this.resident.expert_down,
        SDW: this.resident.shared_down,
        A: this.resident.activation,
    });
}

/// A resident decode gate/up (`routed_gate_up`) whose unit a streamed
/// layer's gate/up passes follow ([`RoutedGateUpPartTuning`]): the fused
/// form's choices ([`RoutedChoicesTuning`]) or a general gated layer's
/// (`general_routed::RoutedGateUpTuning`).
pub(crate) trait ResidentGateUp: EntryTuning<Entry = routed_gate_up::Entry> {
    /// The same case over `layers` alone.
    fn over(&self, layers: &[WeightScope]) -> Self;
    /// Its routing geometry at the experts its launches read: the synthetic
    /// tables' and the product's.
    fn routing(&self) -> RoutedShape;
    fn elements(&self) -> routed_gate_up::Elements;
}

/// `routed_gate_up_part`: a streamed gated layer's gate/up in two passes,
/// its held choices before the tier wait and the choices the wait sourced
/// after it, each its resident gate/up's launches over one product. It
/// follows the resident gate/up's unit (`Specializer::tuned_following`):
/// its arithmetic parameters (Metal's LANES, CUDA's KSPLIT)
/// are the resident choice's, so each choice's product carries the
/// resident's bits; its launch shape is searched over the streamed layers.
/// Its cases are the resident's over those layers with every choice's
/// source its expert's record (`bank_sources`), timed in the early pass,
/// which computes every choice the route resolved: here all of them.
#[derive(Clone)]
pub(crate) struct RoutedGateUpPartTuning<R> {
    /// The resident gate/up it follows, over every layer of the binding: its
    /// static values are the passes'.
    pub resident: R,
    /// The streamed layers that launch it.
    pub layers: Vec<WeightScope>,
    pub bank: BankBinding,
}


impl<R: ResidentGateUp> EntryTuning for RoutedGateUpPartTuning<R> {
    type Entry = routed_gate_up_part::Entry;


    fn bindings(&self) -> String {
        self.resident.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        self.resident.statics(inputs)
    }







    generated_entry!(routed_gate_up_part, this => {
        let resident = this.resident.elements();
        routed_gate_up_part::Elements { EGW: resident.EGW, EUW: resident.EUW, A: resident.A }
    });
}

/// `routed_experts`: grouped expert tiles (grouped rows).
#[derive(Clone)]
pub(crate) struct RoutedExpertsTuning {
    pub expert_gate: Element,
    pub expert_up: Element,
    pub expert_down: Element,
    pub activation: Element,
    pub shape: RoutedShape,
    pub scopes: Vec<WeightScope>,
    pub chunk_div: u64,
}


impl RoutedExpertsTuning {
    fn elements(&self) -> routed_experts::Elements {
        routed_experts::Elements {
            EGW: self.expert_gate,
            EUW: self.expert_up,
            EDW: self.expert_down,
            A: self.activation,
        }
    }
}

impl EntryTuning for RoutedExpertsTuning {
    type Entry = routed_experts::Entry;


    fn bindings(&self) -> String {
        format!(
            "EGW={},EUW={},EDW={},A={}",
            self.expert_gate.name(),
            self.expert_up.name(),
            self.expert_down.name(),
            self.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let mut statics = vec![
            ("H", self.shape.hidden),
            ("F", self.shape.features),
            ("T", TILE_ROWS),
            ("LB", GluLimit::word(None)),
            ("CD", self.chunk_div.max(1)),
        ];
        statics.extend(ExpansionScales::statics(inputs, &self.scopes, true)?);
        Ok(statics)
    }







    generated_entry!(routed_experts, this => this.elements());
}

/// `routed_combine`: the shared expert over every row with the grouped
/// unpermute and the residual (grouped rows).
#[derive(Clone)]
pub(crate) struct RoutedCombineTuning {
    pub shared_gate: Element,
    pub shared_up: Element,
    pub shared_down: Element,
    pub activation: Element,
    pub shape: RoutedShape,
    pub scopes: Vec<WeightScope>,
}


impl RoutedCombineTuning {
    fn elements(&self) -> routed_combine::Elements {
        routed_combine::Elements {
            SGW: self.shared_gate,
            SUW: self.shared_up,
            SDW: self.shared_down,
            A: self.activation,
        }
    }
}

impl EntryTuning for RoutedCombineTuning {
    type Entry = routed_combine::Entry;


    fn bindings(&self) -> String {
        format!(
            "SGW={},SUW={},SDW={},A={}",
            self.shared_gate.name(),
            self.shared_up.name(),
            self.shared_down.name(),
            self.activation.name()
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.shape;
        let (streams, inject) = inputs.join(&self.scopes)?;
        Ok(vec![
            ("H", shape.hidden),
            ("K", shape.selected),
            ("S", shape.shared),
            ("SN", streams),
            ("IN", inject),
        ])
    }






    generated_entry!(routed_combine, this => this.elements());
}

