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

use super::cases::{down_epilogue_scale, down_route_scale_extent, scale_extent, scale_rows};
use super::{
    CaseState, EntryTuning, ModelInputs, PointShape, RoutedWork, TuningInputs, TuningLimits,
    UnitWork, experts_text, row_points, served_row_points, served_row_points_up_to,
};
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

    pub(crate) fn routed_work(&self, experts: u64, projections: u64) -> RoutedWork {
        RoutedWork {
            experts,
            selected: self.selected,
            projections,
            hidden: self.hidden,
            features: self.features,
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

/// The decode points: row counts the decode form serves.
pub(crate) fn decode_points(limits: TuningLimits) -> Vec<PointShape> {
    served_row_points(limits, |rows| DECODE_SERVED.contains(&rows))
}

/// The grouped points: row counts past the decode form, up to `limits.max_rows`.
pub(crate) fn grouped_points(limits: TuningLimits) -> Vec<PointShape> {
    served_row_points(limits, |rows| GROUPED_SERVED.contains(&rows))
}

/// The grouped points for entries that execute merged prompt passes
/// (`routed_experts`, `routed_experts_up`): row counts past the decode form,
/// up to `limits.max_pass_rows`.
pub(crate) fn grouped_pass_points(limits: TuningLimits) -> Vec<PointShape> {
    served_row_points_up_to(limits.max_pass_rows, |rows| GROUPED_SERVED.contains(&rows))
}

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

fn scores(
    inputs: &TuningInputs<'_, '_>,
    rows: u64,
    shape: RoutedShape,
    seed: u64,
) -> Result<Tensor, BuildError> {
    inputs.activation(Element::f32(), &[rows, shape.selected], seed)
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

pub(crate) struct RoutedRouteCase {
    residual: Tensor,
    norm: Tensor,
    router: Tensor,
    shared_router: Tensor,
    routes: CaseState,
    scores: CaseState,
    epsilon: f32,
    normalize: i32,
    /// The down weight's per-expert scales the scores fold in (ES).
    expert_scale: Tensor,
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

    /// Whether the model divides the selected scores by their sum.
    fn normalize(&self, inputs: &TuningInputs<'_, '_>) -> Result<bool, String> {
        match inputs.operator(&self.scopes)? {
            Operator::RoutedFfn(routed) => {
                Ok(routed.router.normalization == RouteNormalization::Sum)
            }
            other => Err(format!(
                "a {} layer has no routed feed-forward",
                other.name()
            )),
        }
    }
}

impl EntryTuning for RoutedRouteTuning {
    type Entry = routed_route::Entry;
    type Case = RoutedRouteCase;

    fn launches(&self) -> usize {
        self.scopes.len()
    }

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
            ("ES", down_route_scale_extent(inputs, &self.scopes)?),
        ])
    }

    fn routed_work(&self) -> Option<RoutedWork> {
        Some(RoutedWork {
            experts: 1,
            selected: 1,
            projections: 1,
            hidden: self.shape.hidden,
            features: self.shape.experts,
        })
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Routed {
            work: self.routed_work().expect("RoutedRouteTuning defines routed work"),
            weights: vec![self.router],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        if self.decode {
            row_points(limits)
        } else {
            grouped_points(limits)
        }
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let (shape, rows) = (self.shape, point.rows);
        let normalize = i32::from(self.normalize(inputs)?);
        let (parts, norm) = inputs.input_form(&self.scopes, shape.hidden)?;
        TuningInputs::rotation_scopes(&self.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let routes = inputs.scratch(Element::i32(), &[rows, shape.selected])?;
                let scores = inputs.scratch(Element::f32(), &[rows, shape.selected])?;
                Ok(RoutedRouteCase {
                    residual: inputs.activation(
                        Element::f32(),
                        &[rows, parts * shape.hidden],
                        index as u64 + 1,
                    )?,
                    norm: inputs.input_norm(scope, WeightKind::InputNorm, self.norm, norm)?,
                    router: inputs.weight(scope, WeightKind::Router)?,
                    shared_router: match inputs.weight(scope, WeightKind::SharedRouter) {
                        Ok(t) => t,
                        Err(_) => inputs.scratch(Element::f32(), &[shape.hidden])?,
                    },
                    routes: inputs.state(routes, 0..rows)?,
                    scores: inputs.state(scores, 0..rows)?,
                    epsilon: self.epsilon,
                    normalize,
                    expert_scale: inputs
                        .unit_scale(inputs.down_route_scale_extent(scope)?)?,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> routed_route::Args<'a> {
        routed_route::Args {
            residual: &case.residual,
            norm: &case.norm,
            router: &case.router,
            shared_router: &case.shared_router,
            routes: case.routes.tensor_mut(),
            scores: case.scores.tensor_mut(),
            eps: case.epsilon,
            normalize: case.normalize,
            expert_scale: &case.expert_scale,
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        vec![("routes", &case.routes), ("scores", &case.scores)]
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
    pub shared_rht: u64,
}

pub(crate) struct RoutedRouteSharedCase {
    route: RoutedRouteCase,
    shared_gate: Tensor,
    shared_up: Tensor,
    shared_gate_scale: Tensor,
    shared_up_scale: Tensor,
    srht: Tensor,
}

impl EntryTuning for RoutedRouteSharedTuning {
    type Entry = routed_route_shared::Entry;
    type Case = RoutedRouteSharedCase;

    fn launches(&self) -> usize {
        self.route.scopes.len()
    }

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
        let (sgs, sus) = if shape.shared == 0 {
            (0, 0)
        } else {
            (
                scale_extent(inputs, &self.route.scopes, WeightKind::SharedGate)?,
                scale_extent(inputs, &self.route.scopes, WeightKind::SharedUp)?,
            )
        };
        Ok(vec![
            ("H", shape.hidden),
            ("E", shape.experts),
            ("K", shape.selected),
            ("S", shape.shared),
            ("PT", parts),
            ("NM", norm),
            ("ES", down_route_scale_extent(inputs, &self.route.scopes)?),
            ("SGS", sgs),
            ("SUS", sus),
            ("SRHT", self.shared_rht),
        ])
    }

    fn routed_work(&self) -> Option<RoutedWork> {
        let shape = self.route.shape;
        Some(RoutedWork {
            experts: 1,
            selected: 1,
            projections: 1,
            hidden: shape.hidden,
            features: shape.experts + 2 * shape.shared,
        })
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Routed {
            work: self.routed_work().expect("RoutedRouteSharedTuning defines routed work"),
            weights: vec![self.route.router, self.shared_gate, self.shared_up],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        decode_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let scopes = TuningInputs::rotation_scopes(&self.route.scopes, point);
        let shape = self.route.shape;
        self.route
            .rotation(inputs, point)?
            .into_iter()
            .zip(scopes)
            .map(|(route, scope)| {
                let (shared_gate, shared_up, sgs, sus) = if shape.shared == 0 {
                    (
                        inputs.scratch(self.shared_gate, &[0, shape.hidden])?,
                        inputs.scratch(self.shared_up, &[0, shape.hidden])?,
                        0,
                        0,
                    )
                } else {
                    (
                        inputs.weight(scope, WeightKind::SharedGate)?,
                        inputs.weight(scope, WeightKind::SharedUp)?,
                        inputs.scale_extent(scope, WeightKind::SharedGate)?,
                        inputs.scale_extent(scope, WeightKind::SharedUp)?,
                    )
                };
                Ok(RoutedRouteSharedCase {
                    route,
                    shared_gate,
                    shared_up,
                    shared_gate_scale: inputs.unit_scale(sgs)?,
                    shared_up_scale: inputs.unit_scale(sus)?,
                    srht: inputs.i32s(&[0, self.shared_rht], &[])?,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> routed_route_shared::Args<'a> {
        let route = &mut case.route;
        routed_route_shared::Args {
            residual: &route.residual,
            norm: &route.norm,
            router: &route.router,
            shared_router: &route.shared_router,
            shared_gate: &case.shared_gate,
            shared_up: &case.shared_up,
            routes: route.routes.tensor_mut(),
            scores: route.scores.tensor_mut(),
            eps: route.epsilon,
            normalize: route.normalize,
            expert_scale: &route.expert_scale,
            shared_gate_scale: &case.shared_gate_scale,
            shared_up_scale: &case.shared_up_scale,
            srht: &case.srht,
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        RoutedRouteTuning::state(&case.route)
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
pub(crate) struct BankOperands {
    pub map: Tensor,
    pub tier: Tensor,
    pub policy: Tensor,
    /// The route's `sited`: a site's where the bank has a host tier (a
    /// sited layer, the route's costlier form), none without one.
    pub sited: i32,
    pub step: Tensor,
    /// The file table (`BankPart::FileTable`), whose step's slot the route
    /// requests.
    pub file: CaseState,
    pub sources: CaseState,
    pub routing: CaseState,
    /// The key records (`BankPart::Keys`), of its binding's experts.
    pub keys: CaseState,
    pub front: CaseState,
    /// The landing launch's grid the route writes, of `land_groups`
    /// threadgroups while it lands (`Placer::land_groups`).
    pub land_grid: CaseState,
    pub land_groups: i32,
}

impl BankOperands {
    pub fn new(
        inputs: &mut TuningInputs<'_, '_>,
        bank: BankBinding,
        rows: u64,
    ) -> Result<Self, BuildError> {
        let step = words(inputs, &[STEP_WORDS])?;
        for (word, value) in magnitude_kernels::step_words(1, 0).into_iter().enumerate() {
            step.store_release(4 * word as u64, u32::from_ne_bytes(value.to_ne_bytes()))?;
        }
        // Priced, with link > cpu: a sited route's assignment runs and offloads to CPU.
        let policy = words(inputs, &[POLICY_WORDS])?;
        policy.store_release(4 * POLICY_PRICED, 1)?;
        policy.store_release(4 * POLICY_LINK_NS, 1)?;
        let (flight, ring) = (bank.words.flight, bank.words.ring_words());
        Ok(Self {
            map: unmapped(inputs, &[bank.experts, MAP_WORDS], MAP_WORDS, MAP_RECORD)?,
            tier: unmapped(inputs, &[tier_experts(bank)], 1, 0)?,
            policy,
            sited: i32::from(bank.tier > 0),
            step,
            file: written(inputs, words(inputs, &bank.words.file().extents())?)?,
            sources: written(inputs, inputs.scratch(Element::i32(), &[SOURCE_ROWS, rows, bank.selected])?)?,
            routing: written(inputs, words(inputs, &[flight, bank.words.routing_words()])?)?,
            keys: written(inputs, words(inputs, &[flight, magnitude_kernels::constants::VERIFY_ROWS, bank.experts])?)?,
            front: written(inputs, words(inputs, &[ring])?)?,
            land_grid: written(inputs, words(inputs, &[3])?)?,
            land_groups: bank.placer.land_groups(),
        })
    }

    pub fn states(&self) -> [(&'static str, &CaseState); 6] {
        [
            ("file", &self.file),
            ("sources", &self.sources),
            ("routing", &self.routing),
            ("keys", &self.keys),
            ("front", &self.front),
            ("land_grid", &self.land_grid),
        ]
    }
}

/// The experts a streamed layer's tier map names (`TM`): its experts where
/// the bank has a host tier, none without one.
pub(crate) fn tier_experts(bank: BankBinding) -> u64 {
    match bank.tier {
        0 => 0,
        _ => bank.experts,
    }
}

/// Zeroed i32 words of `extents`, host-shared as the bank holds them.
pub(crate) fn words(inputs: &TuningInputs<'_, '_>, extents: &[u64]) -> Result<Tensor, BuildError> {
    Ok(Tensor::shared(inputs.charges, Element::i32(), extents)?)
}

/// Words of `extents` whose record word (`record` of each row of `width`
/// words) names none (-1): a map or tier map that holds nothing.
fn unmapped(inputs: &TuningInputs<'_, '_>, extents: &[u64], width: u64, record: u64) -> Result<Tensor, BuildError> {
    let map = words(inputs, extents)?;
    let rows = extents.iter().product::<u64>() / width;
    for row in 0..rows {
        map.store_release(4 * (row * width + record), u32::from_ne_bytes((-1_i32).to_ne_bytes()))?;
    }
    Ok(map)
}

/// `tensor` as a state the entry may write whole.
pub(crate) fn written(inputs: &TuningInputs<'_, '_>, tensor: Tensor) -> Result<CaseState, BuildError> {
    let rows = tensor.extents()[0];
    inputs.state(tensor, 0..rows)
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

pub(crate) struct RoutedRouteStreamedCase {
    route: RoutedRouteSharedCase,
    bank: BankOperands,
    site: Tensor,
    site_rows: Tensor,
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
    type Case = RoutedRouteStreamedCase;

    fn launches(&self) -> usize {
        self.layers.len()
    }

    fn bindings(&self) -> String {
        self.resident.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let mut statics = self.resident.statics(inputs)?;
        statics.extend(bank_statics(self.bank));
        Ok(statics)
    }

    fn routed_work(&self) -> Option<RoutedWork> {
        self.resident.routed_work()
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        self.resident.unit_work(statics)
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        decode_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let mut over = self.resident.clone();
        over.route.scopes = self.layers.clone();
        over.rotation(inputs, point)?
            .into_iter()
            .map(|route| {
                let bank = BankOperands::new(inputs, self.bank, point.rows)?;
                let site = Tensor::zeros(&inputs.charges, Element::i32(), &[0, 0])?;
                let site_rows = Tensor::zeros(
                    &inputs.charges,
                    Element::f32(),
                    &[0, magnitude_kernels::constants::VERIFY_ROWS, self.resident.route.shape.hidden],
                )?;
                Ok(RoutedRouteStreamedCase { bank, site, site_rows, route })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> routed_route_streamed::Args<'a> {
        let RoutedRouteStreamedCase {
            route: shared,
            bank,
            site,
            site_rows,
        } = case;
        let route = &mut shared.route;
        routed_route_streamed::Args {
            residual: &route.residual,
            norm: &route.norm,
            router: &route.router,
            shared_router: &route.shared_router,
            shared_gate: &shared.shared_gate,
            shared_up: &shared.shared_up,
            routes: route.routes.tensor_mut(),
            scores: route.scores.tensor_mut(),
            eps: route.epsilon,
            normalize: route.normalize,
            expert_scale: &route.expert_scale,
            shared_gate_scale: &shared.shared_gate_scale,
            shared_up_scale: &shared.shared_up_scale,
            srht: &shared.srht,
            map: &bank.map,
            tier: &bank.tier,
            policy: &bank.policy,
            sited: bank.sited,
            step: &bank.step,
            file: bank.file.tensor_mut(),
            sources: bank.sources.tensor_mut(),
            routing: bank.routing.tensor_mut(),
            keys: bank.keys.tensor_mut(),
            front: bank.front.tensor_mut(),
            land_grid: bank.land_grid.tensor_mut(),
            land_groups: bank.land_groups,
            site,
            site_rows,
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        let mut states = RoutedRouteSharedTuning::state(&case.route);
        states.extend(case.bank.states());
        states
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

pub(crate) struct RoutedGroupCase {
    first: Tensor,
    rows: Tensor,
    routes: Tensor,
    counts: CaseState,
    order: CaseState,
    inverse: CaseState,
    blocks: CaseState,
    used: CaseState,
}

impl EntryTuning for RoutedGroupTuning {
    type Entry = routed_group::Entry;
    type Case = RoutedGroupCase;

    fn launches(&self) -> usize {
        self.layers
    }

    fn bindings(&self) -> String {
        "fixed".into()
    }

    fn statics(&self, _: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        Ok(vec![("E", self.shape.experts), ("K", self.shape.selected)])
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Elementwise {
            width: self.shape.experts.max(self.shape.selected),
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        grouped_points(limits)
    }

    /// One argument set: the tables are small and stay cache resident in a
    /// real step as well.
    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let (shape, rows) = (self.shape, point.rows);
        let blocks = grouped_blocks(rows, shape.experts, shape.selected)?.fixed();
        let table = |extents: &[u64]| -> Result<CaseState, BuildError> {
            let tensor = inputs.scratch(Element::i32(), extents)?;
            inputs.state(tensor, 0..extents[0])
        };
        let (first, grouped) = grouped_rows(inputs, rows)?;
        Ok(vec![RoutedGroupCase {
            first,
            rows: grouped,
            routes: inputs.i32s(&[rows, shape.selected], &routes(rows, shape))?,
            counts: table(&[shape.experts])?,
            order: table(&[blocks, TILE_ROWS])?,
            inverse: table(&[rows, shape.selected])?,
            blocks: table(&[blocks])?,
            used: table(&[1])?,
        }])
    }

    fn args<'a>(case: &'a mut Self::Case) -> routed_group::Args<'a> {
        routed_group::Args {
            first: &case.first,
            rows: &case.rows,
            routes: &case.routes,
            counts: case.counts.tensor_mut(),
            order: case.order.tensor_mut(),
            inverse: case.inverse.tensor_mut(),
            blocks: case.blocks.tensor_mut(),
            used: case.used.tensor_mut(),
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        vec![
            ("counts", &case.counts),
            ("order", &case.order),
            ("inverse", &case.inverse),
            ("blocks", &case.blocks),
            ("used", &case.used),
        ]
    }

    generated_entry!(routed_group);
}

/// Unit per-expert gate and up scale operands of an expansion at their
/// planned extents (the gate's absent for up-only experts).
pub(super) struct ExpansionScales {
    pub(super) gate: Tensor,
    pub(super) up: Tensor,
    pub(super) down: Tensor,
}

impl ExpansionScales {
    pub(super) fn at(
        inputs: &TuningInputs<'_, '_>,
        scope: WeightScope,
        gated: bool,
    ) -> Result<Self, BuildError> {
        let (gs, gr) = match gated {
            true => (
                inputs.scale_extent(scope, WeightKind::ExpertGate)?,
                inputs.scale_rows(scope, WeightKind::ExpertGate)?,
            ),
            false => (0, 0),
        };
        let (us, ur) = (
            inputs.scale_extent(scope, WeightKind::ExpertUp)?,
            inputs.scale_rows(scope, WeightKind::ExpertUp)?,
        );
        let (ds, dr) = inputs.down_epilogue_scale(scope)?;
        Ok(Self {
            gate: inputs.unit_scale_2d(gs, gr)?,
            up: inputs.unit_scale_2d(us, ur)?,
            down: inputs.unit_scale_2d(ds, dr)?,
        })
    }

    /// The statics of the gate and up scales `scopes` share: GS, GR (gated
    /// experts only), US, and UR.
    pub(super) fn statics(
        inputs: &ModelInputs<'_>,
        scopes: &[WeightScope],
        gated: bool,
    ) -> Result<Vec<(&'static str, u64)>, String> {
        let up = [
            ("US", scale_extent(inputs, scopes, WeightKind::ExpertUp)?),
            ("UR", scale_rows(inputs, scopes, WeightKind::ExpertUp)?),
        ];
        Ok(match gated {
            true => vec![
                ("GS", scale_extent(inputs, scopes, WeightKind::ExpertGate)?),
                ("GR", scale_rows(inputs, scopes, WeightKind::ExpertGate)?),
                up[0],
                up[1],
            ],
            false => up.to_vec(),
        })
    }

    /// The statics of `ExpertDown`'s epilogue 2D scale (`DS`, `DR`).
    pub(super) fn down_statics(
        inputs: &ModelInputs<'_>,
        scopes: &[WeightScope],
    ) -> Result<[(&'static str, u64); 2], String> {
        let (ds, dr) = down_epilogue_scale(inputs, scopes)?;
        Ok([("DS", ds), ("DR", dr)])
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
    /// The tables of a pass over every one of `rows` rows, from row 0.
    pub(super) fn of(inputs: &TuningInputs<'_, '_>, rows: u64, table: &[i32]) -> Result<Self, BuildError> {
        let used = table.iter().filter(|expert| **expert >= 0).count();
        let used = i32::try_from(used).map_err(|_| String::from("grouped blocks exceed i32"))?;
        let (first, rows) = grouped_rows(inputs, rows)?;
        Ok(Self {
            first,
            rows,
            used: inputs.i32s(&[1], &[used])?,
            map: inputs.i32s(&[0, magnitude_kernels::constants::MAP_WORDS], &[])?,
            step: inputs.i32s(&[0], &[])?,
        })
    }
}

/// The `[1]` first row and row count of a grouped pass over every one of
/// `rows` rows, from row 0.
fn grouped_rows(inputs: &TuningInputs<'_, '_>, rows: u64) -> Result<(Tensor, Tensor), BuildError> {
    let rows = i32::try_from(rows).map_err(|_| String::from("grouped rows exceed i32"))?;
    Ok((inputs.i32s(&[1], &[0])?, inputs.i32s(&[1], &[rows])?))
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
    pub expert_rht: u64,
    pub shared_rht: u64,
}

pub(crate) struct RoutedExpandCase {
    normalized: Tensor,
    routes: Tensor,
    expert_gate: Tensor,
    expert_up: Tensor,
    shared_gate: Tensor,
    shared_up: Tensor,
    /// The experts' gate and up scales.
    scales: ExpansionScales,
    shared_gate_scale: Tensor,
    shared_up_scale: Tensor,
    rht: Tensor,
    srht: Tensor,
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
    type Case = RoutedExpandCase;

    fn launches(&self) -> usize {
        self.scopes.len()
    }

    fn bindings(&self) -> String {
        format!(
            "EGW={},EUW={},SGW={},SUW={},A={}{}",
            self.expert_gate.name(),
            self.expert_up.name(),
            self.shared_gate.name(),
            self.shared_up.name(),
            self.activation.name(),
            experts_text(self.experts, self.shape.experts)
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.shape;
        let mut statics = vec![
            ("H", shape.hidden),
            ("K", shape.selected),
            ("F", shape.features),
            ("S", shape.shared),
            ("SGS", scale_extent(inputs, &self.scopes, WeightKind::SharedGate)?),
            ("SUS", scale_extent(inputs, &self.scopes, WeightKind::SharedUp)?),
            ("RHT", self.expert_rht),
            ("SRHT", self.shared_rht),
        ];
        statics.extend(ExpansionScales::statics(inputs, &self.scopes, true)?);
        statics.extend(ExpansionScales::down_statics(inputs, &self.scopes)?);
        Ok(statics)
    }

    fn routed_work(&self) -> Option<RoutedWork> {
        Some(self.shape.routed_work(self.experts, 2))
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Routed {
            work: self.shape.routed_work(self.experts, 2),
            weights: vec![self.expert_gate, self.expert_up],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        decode_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let shape = self.shape;
        let routing = RoutedShape { experts: self.experts, ..shape };
        TuningInputs::rotation_scopes(&self.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                Ok(RoutedExpandCase {
                    normalized: inputs.activation(
                        self.activation,
                        &[point.rows, shape.hidden],
                        index as u64 + 1,
                    )?,
                    routes: inputs
                        .i32s(&[point.rows, shape.selected], &routes(point.rows, routing))?,
                    expert_gate: inputs.decode_weight(scope, WeightKind::ExpertGate)?,
                    expert_up: inputs.decode_weight(scope, WeightKind::ExpertUp)?,
                    shared_gate: inputs.weight(scope, WeightKind::SharedGate)?,
                    shared_up: inputs.weight(scope, WeightKind::SharedUp)?,
                    scales: ExpansionScales::at(inputs, scope, true)?,
                    shared_gate_scale: inputs.unit_scale(inputs.scale_extent(scope, WeightKind::SharedGate)?)?,
                    shared_up_scale: inputs.unit_scale(inputs.scale_extent(scope, WeightKind::SharedUp)?)?,
                    rht: inputs.i32s(&[0, self.expert_rht], &[])?,
                    srht: inputs.i32s(&[0, self.shared_rht], &[])?,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> routed_expand::Args<'a> {
        routed_expand::Args {
            normalized: &case.normalized,
            routes: &case.routes,
            expert_gate: &case.expert_gate,
            expert_up: &case.expert_up,
            shared_gate: &case.shared_gate,
            shared_up: &case.shared_up,
            gate_scale: &case.scales.gate,
            up_scale: &case.scales.up,
            shared_gate_scale: &case.shared_gate_scale,
            shared_up_scale: &case.shared_up_scale,
            rht: &case.rht,
            srht: &case.srht,
        }
    }

    generated_entry!(routed_expand, this => this.elements());
}

/// A resident decode case's sources of `rows` rows (`decode_source`): none
/// (`XS` 0), each choice reading its expert's stack row by index.
pub(crate) fn no_sources(inputs: &TuningInputs<'_, '_>, rows: u64, selected: u64) -> Result<Tensor, BuildError> {
    inputs.i32s(&[0, rows, selected], &[])
}

/// A resident decode case's host tier records of `stack`'s tensor: a view
/// of none of its records (`TR` 0).
pub(crate) fn no_tier(stack: &Tensor) -> Result<Tensor, BuildError> {
    Ok(stack.slice_leading(0, 0)?)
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
    pub expert_rht: u64,
}

pub(crate) struct RoutedChoicesCase {
    normalized: Tensor,
    routes: Tensor,
    /// No sources: every expert read from the stacks by index.
    sources: Tensor,
    expert_gate: Tensor,
    expert_up: Tensor,
    tier_gate: Tensor,
    tier_up: Tensor,
    /// The experts' gate and up scales.
    scales: ExpansionScales,
    /// No clamp: the host port `[0, LB]` at LB = 0.
    glu_limit: Tensor,
    rht: Tensor,
}

impl EntryTuning for RoutedChoicesTuning {
    type Entry = routed_gate_up::Entry;
    type Case = RoutedChoicesCase;

    fn launches(&self) -> usize {
        self.scopes.len()
    }

    fn bindings(&self) -> String {
        format!(
            "EGW={},EUW={},A={}{}",
            self.expert_gate.name(),
            self.expert_up.name(),
            self.activation.name(),
            experts_text(self.experts, self.shape.experts)
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.shape;
        let mut statics = vec![
            ("H", shape.hidden),
            ("K", shape.selected),
            ("F", shape.features),
            ("LB", GluLimit::word(None)),
            ("RHT", self.expert_rht),
        ];
        statics.extend(ExpansionScales::statics(inputs, &self.scopes, true)?);
        statics.extend(ExpansionScales::down_statics(inputs, &self.scopes)?);
        Ok(statics)
    }

    fn routed_work(&self) -> Option<RoutedWork> {
        Some(self.shape.routed_work(self.experts, 2))
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Routed {
            work: self.shape.routed_work(self.experts, 2),
            weights: vec![self.expert_gate, self.expert_up],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        decode_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let shape = self.shape;
        let routing = RoutedShape { experts: self.experts, ..shape };
        TuningInputs::rotation_scopes(&self.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let expert_gate = inputs.decode_weight(scope, WeightKind::ExpertGate)?;
                let expert_up = inputs.decode_weight(scope, WeightKind::ExpertUp)?;
                Ok(RoutedChoicesCase {
                    normalized: inputs.activation(
                        self.activation,
                        &[point.rows, shape.hidden],
                        index as u64 + 1,
                    )?,
                    routes: inputs
                        .i32s(&[point.rows, shape.selected], &routes(point.rows, routing))?,
                    sources: no_sources(inputs, point.rows, shape.selected)?,
                    tier_gate: no_tier(&expert_gate)?,
                    tier_up: no_tier(&expert_up)?,
                    expert_gate,
                    expert_up,
                    scales: ExpansionScales::at(inputs, scope, true)?,
                    glu_limit: inputs.i32s(&[0, GluLimit::word(None)], &[])?,
                    rht: inputs.i32s(&[0, self.expert_rht], &[])?,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> routed_gate_up::Args<'a> {
        routed_gate_up::Args {
            normalized: &case.normalized,
            routes: &case.routes,
            sources: &case.sources,
            expert_gate: &case.expert_gate,
            expert_up: &case.expert_up,
            tier_gate: &case.tier_gate,
            tier_up: &case.tier_up,
            // SiLU, unclamped: the fused Qwen form's experts.
            activation: 0,
            gate_scale: &case.scales.gate,
            up_scale: &case.scales.up,
            glu_limit: &case.glu_limit,
            rht: &case.rht,
        }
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
    pub expert_rht: u64,
    pub shared_rht: u64,
}

pub(crate) struct RoutedOutputCase {
    residual: Tensor,
    inject: Tensor,
    expert_product: Tensor,
    shared_product: Tensor,
    routes: Tensor,
    /// No sources: every expert read from the stack by index.
    sources: Tensor,
    scores: Tensor,
    coefficient: Tensor,
    expert_down: Tensor,
    tier_down: Tensor,
    down_scale: Tensor,
    shared_down: Tensor,
    /// No operand norm: a tuned call forms no operand for another.
    operand_norm: Tensor,
    shared_down_scale: Tensor,
    rht: Tensor,
    srht: Tensor,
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
    type Case = RoutedOutputCase;

    fn launches(&self) -> usize {
        self.scopes.len()
    }

    fn bindings(&self) -> String {
        format!(
            "EDW={},SDW={},A={}{}",
            self.expert_down.name(),
            self.shared_down.name(),
            self.activation.name(),
            experts_text(self.experts, self.shape.experts)
        )
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        let shape = self.shape;
        let (streams, inject) = inputs.join(&self.scopes)?;
        let (ds, dr) = down_epilogue_scale(inputs, &self.scopes)?;
        let sds = scale_extent(inputs, &self.scopes, WeightKind::SharedDown)?;
        Ok(vec![
            ("H", shape.hidden),
            ("K", shape.selected),
            ("F", shape.features),
            ("S", shape.shared),
            ("SN", streams),
            ("IN", inject),
            ("DS", ds),
            ("DR", dr),
            ("SDS", sds),
            ("RHT", self.expert_rht),
            ("SRHT", self.shared_rht),
        ])
    }

    fn routed_work(&self) -> Option<RoutedWork> {
        Some(self.shape.routed_work(self.experts, 1))
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Routed {
            work: self.shape.routed_work(self.experts, 1),
            weights: vec![self.expert_down],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        decode_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let (shape, rows) = (self.shape, point.rows);
        let routing = RoutedShape { experts: self.experts, ..shape };
        let (streams, inject) = inputs.join(&self.scopes)?;
        TuningInputs::rotation_scopes(&self.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let seed = 8 * index as u64;
                let expert_down = inputs.decode_weight(scope, WeightKind::ExpertDown)?;
                Ok(RoutedOutputCase {
                    residual: inputs.activation(
                        Element::f32(),
                        &[rows, streams * shape.hidden],
                        seed + 1,
                    )?,
                    inject: inputs.activation(Element::f32(), &[rows, inject], seed + 6)?,
                    expert_product: inputs.activation(
                        self.activation,
                        &[rows, shape.selected, shape.features],
                        seed + 2,
                    )?,
                    shared_product: inputs.activation(
                        self.activation,
                        &[rows, shape.shared],
                        seed + 3,
                    )?,
                    routes: inputs.i32s(&[rows, shape.selected], &routes(rows, routing))?,
                    sources: no_sources(inputs, rows, shape.selected)?,
                    scores: scores(inputs, rows, shape, seed + 4)?,
                    coefficient: inputs.activation(Element::f32(), &[rows], seed + 5)?,
                    tier_down: no_tier(&expert_down)?,
                    down_scale: {
                        let (ds, dr) = inputs.down_epilogue_scale(scope)?;
                        inputs.unit_scale_2d(ds, dr)?
                    },
                    expert_down,
                    shared_down: inputs.weight(scope, WeightKind::SharedDown)?,
                    operand_norm: inputs.activation(self.norm, &[0], seed + 7)?,
                    shared_down_scale: inputs.unit_scale(inputs.scale_extent(scope, WeightKind::SharedDown)?)?,
                    rht: inputs.i32s(&[0, self.expert_rht], &[])?,
                    srht: inputs.i32s(&[0, self.shared_rht], &[])?,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> routed_output::Args<'a> {
        routed_output::Args {
            residual: &case.residual,
            inject: &case.inject,
            expert_product: &case.expert_product,
            shared_product: &case.shared_product,
            routes: &case.routes,
            sources: &case.sources,
            scores: &case.scores,
            coefficient: &case.coefficient,
            expert_down: &case.expert_down,
            tier_down: &case.tier_down,
            down_scale: &case.down_scale,
            shared_down: &case.shared_down,
            operand_norm: &case.operand_norm,
            operand_epsilon: 0.0,
            shared_down_scale: &case.shared_down_scale,
            rht: &case.rht,
            srht: &case.srht,
        }
    }

    generated_entry!(routed_output, this => this.elements());
}

/// A streamed combine's projections' sources of `rows` rows over `routes`
/// (a decode case's): each choice sourced from the bank record of its
/// expert, none the CPU's, as the resolve writes them
/// (`magnitude_kernels::source_words`).
pub(crate) fn bank_sources(
    inputs: &TuningInputs<'_, '_>,
    rows: u64,
    selected: u64,
    routes: &[i32],
) -> Result<Tensor, BuildError> {
    let count = (rows * selected) as usize;
    inputs.i32s(&[SOURCE_ROWS, rows, selected], &magnitude_kernels::source_words(&routes[..count], &vec![-1; count]))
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
    type Case = RoutedOutputCase;

    fn launches(&self) -> usize {
        self.layers.len()
    }

    fn bindings(&self) -> String {
        self.resident.bindings()
    }

    /// The resident output's statics but its join's (`SN`, `IN`), which the
    /// sum takes.
    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        Ok(self.resident.statics(inputs)?.into_iter().filter(|(name, _)| !matches!(*name, "SN" | "IN")).collect())
    }

    fn routed_work(&self) -> Option<RoutedWork> {
        self.resident.routed_work()
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        self.resident.unit_work(statics)
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        decode_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let mut over = self.resident.clone();
        over.scopes = self.layers.clone();
        let shape = self.resident.shape;
        let table = routes(point.rows, RoutedShape { experts: self.resident.experts, ..shape });
        over.rotation(inputs, point)?
            .into_iter()
            .map(|mut output| {
                output.sources = bank_sources(inputs, point.rows, shape.selected, &table)?;
                Ok(output)
            })
            .collect()
    }

    fn args<'a>(output: &'a mut Self::Case) -> routed_output_project::Args<'a> {
        routed_output_project::Args {
            expert_product: &output.expert_product,
            shared_product: &output.shared_product,
            routes: &output.routes,
            sources: &output.sources,
            expert_down: &output.expert_down,
            tier_down: &output.tier_down,
            down_scale: &output.down_scale,
            shared_down: &output.shared_down,
            shared_down_scale: &output.shared_down_scale,
            rht: &output.rht,
            srht: &output.srht,
        }
    }

    generated_entry!(routed_output_project, this => routed_output_project::Elements {
        EDW: this.resident.expert_down,
        SDW: this.resident.shared_down,
        A: this.resident.activation,
    });
}

/// Tuning case for `routed_output_streamed`: wraps `RoutedOutputCase` with
/// empty site buffers (no choices CPU-sited during tuning so no wait occurs).
pub(crate) struct RoutedOutputStreamedCase {
    base: RoutedOutputCase,
    step: Tensor,
    site: CaseState,
    site_output: Tensor,
}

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
    type Case = RoutedOutputStreamedCase;

    fn launches(&self) -> usize {
        self.layers.len()
    }

    fn bindings(&self) -> String {
        self.resident.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        self.resident.statics(inputs)
    }

    fn routed_work(&self) -> Option<RoutedWork> {
        self.resident.routed_work()
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        self.resident.unit_work(statics)
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        decode_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let mut over = self.resident.clone();
        over.scopes = self.layers.clone();
        let shape = self.resident.shape;
        let table = routes(point.rows, RoutedShape { experts: self.resident.experts, ..shape });
        let step_words = magnitude_kernels::constants::STEP_WORDS;
        let sw = magnitude_kernels::constants::SLOT_PAYLOAD;
        let verify_rows = magnitude_kernels::constants::VERIFY_ROWS;
        over.rotation(inputs, point)?
            .into_iter()
            .map(|mut output| {
                output.sources = bank_sources(inputs, point.rows, shape.selected, &table)?;
                let step = Tensor::zeros(&inputs.charges, Element::i32(), &[step_words])?;
                let site = written(inputs, Tensor::zeros(&inputs.charges, Element::i32(), &[1, sw])?)?;
                let site_output = Tensor::zeros(
                    &inputs.charges,
                    Element::f32(),
                    &[1, verify_rows, shape.hidden],
                )?;
                Ok(RoutedOutputStreamedCase { base: output, step, site, site_output })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> magnitude_kernels::routed_output_streamed::Args<'a> {
        magnitude_kernels::routed_output_streamed::Args {
            residual: &case.base.residual,
            inject: &case.base.inject,
            expert_product: &case.base.expert_product,
            shared_product: &case.base.shared_product,
            routes: &case.base.routes,
            sources: &case.base.sources,
            scores: &case.base.scores,
            coefficient: &case.base.coefficient,
            expert_down: &case.base.expert_down,
            tier_down: &case.base.tier_down,
            down_scale: &case.base.down_scale,
            shared_down: &case.base.shared_down,
            shared_down_scale: &case.base.shared_down_scale,
            rht: &case.base.rht,
            srht: &case.base.srht,
            step: &case.step,
            site: case.site.tensor_mut(),
            site_output: &case.site_output,
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        vec![("site", &case.site)]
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

pub(crate) struct RoutedGateUpPartCase<C> {
    gate_up: C,
    /// Every choice's source the record of its expert.
    sources: Tensor,
    /// The step's routing record (`BankPart::Routing`) and its step.
    routing: Tensor,
    step: Tensor,
    product: CaseState,
}

impl<R: ResidentGateUp> EntryTuning for RoutedGateUpPartTuning<R> {
    type Entry = routed_gate_up_part::Entry;
    type Case = RoutedGateUpPartCase<R::Case>;

    fn launches(&self) -> usize {
        self.layers.len()
    }

    fn bindings(&self) -> String {
        self.resident.bindings()
    }

    fn statics(&self, inputs: &ModelInputs<'_>) -> Result<Vec<(&'static str, u64)>, String> {
        self.resident.statics(inputs)
    }

    fn routed_work(&self) -> Option<RoutedWork> {
        self.resident.routed_work()
    }

    fn unit_work(&self, statics: &BTreeMap<String, u64>) -> UnitWork {
        self.resident.unit_work(statics)
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        decode_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let shape = self.resident.routing();
        let rows = point.rows;
        let table = routes(rows, shape);
        let activation = self.resident.elements().A;
        let region = self.bank.words;
        self.resident
            .over(&self.layers)
            .rotation(inputs, point)?
            .into_iter()
            .map(|gate_up| {
                Ok(RoutedGateUpPartCase {
                    gate_up,
                    sources: bank_sources(inputs, rows, shape.selected, &table)?,
                    routing: words(inputs, &[region.flight, region.routing_words()])?,
                    step: words(inputs, &[STEP_WORDS])?,
                    product: written(inputs, inputs.scratch(activation, &[rows, shape.selected, shape.features])?)?,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> routed_gate_up_part::Args<'a> {
        let RoutedGateUpPartCase { gate_up, sources, routing, step, product } = case;
        let routed_gate_up::Args {
            normalized,
            routes,
            sources: _,
            expert_gate,
            expert_up,
            tier_gate,
            tier_up,
            activation,
            gate_scale,
            up_scale,
            glu_limit,
            rht,
        } = R::args(gate_up);
        routed_gate_up_part::Args {
            normalized,
            routes,
            sources,
            expert_gate,
            expert_up,
            tier_gate,
            tier_up,
            activation,
            gate_scale,
            up_scale,
            glu_limit,
            rht,
            routing,
            step,
            late: 0,
            product: product.tensor_mut(),
        }
    }

    fn state(case: &Self::Case) -> Vec<(&'static str, &CaseState)> {
        vec![("product", &case.product)]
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
    pub input_basis: bool,
}

pub(crate) struct RoutedExpertsCase {
    /// The grouped rows, the blocks they fill, and the absent slot map: the
    /// experts read from the stacks by index.
    tables: GroupedTables,
    normalized: Tensor,
    order: Tensor,
    blocks: Tensor,
    expert_gate: Tensor,
    expert_up: Tensor,
    expert_down: Tensor,
    /// The experts' gate and up scales.
    scales: ExpansionScales,
    /// No clamp: the host port `[0, LB]` at LB = 0.
    glu_limit: Tensor,
    /// Chunk divisor host port `[0, CD]`.
    chunk_div: Tensor,
    /// RHT host port `[0, RHT]`.
    rht: Tensor,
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
    type Case = RoutedExpertsCase;

    fn launches(&self) -> usize {
        self.scopes.len()
    }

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
            ("RHT", u64::from(self.input_basis)),
        ];
        statics.extend(ExpansionScales::statics(inputs, &self.scopes, true)?);
        statics.extend(ExpansionScales::down_statics(inputs, &self.scopes)?);
        Ok(statics)
    }

    fn routed_work(&self) -> Option<RoutedWork> {
        Some(self.shape.routed_work(self.shape.experts, 3))
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Routed {
            work: self.shape.routed_work(self.shape.experts, 3),
            weights: vec![self.expert_gate, self.expert_up, self.expert_down],
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        grouped_pass_points(limits)
    }

    fn row_regime_cuts(&self) -> &'static [u64] {
        &[MERGED_PASS_FROM]
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let (shape, rows) = (self.shape, point.rows);
        let (order, _, table) = group(&routes(rows, shape), rows, shape)?;
        let blocks = table.len() as u64;
        TuningInputs::rotation_scopes(&self.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                Ok(RoutedExpertsCase {
                    tables: GroupedTables::of(inputs, rows, &table)?,
                    normalized: inputs.activation(
                        self.activation,
                        &[rows, shape.hidden],
                        index as u64 + 1,
                    )?,
                    order: inputs.i32s(&[blocks, TILE_ROWS], &order)?,
                    blocks: inputs.i32s(&[blocks], &table)?,
                    expert_gate: inputs.weight(scope, WeightKind::ExpertGate)?,
                    expert_up: inputs.weight(scope, WeightKind::ExpertUp)?,
                    expert_down: inputs.weight(scope, WeightKind::ExpertDown)?,
                    scales: ExpansionScales::at(inputs, scope, true)?,
                    glu_limit: inputs.i32s(&[0, GluLimit::word(None)], &[])?,
                    chunk_div: inputs.i32s(&[0, self.chunk_div.max(1)], &[])?,
                    rht: inputs.i32s(&[0, u64::from(self.input_basis)], &[])?,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> routed_experts::Args<'a> {
        routed_experts::Args {
            first: &case.tables.first,
            rows: &case.tables.rows,
            normalized: &case.normalized,
            order: &case.order,
            blocks: &case.blocks,
            used: &case.tables.used,
            expert_gate: &case.expert_gate,
            expert_up: &case.expert_up,
            expert_down: &case.expert_down,
            map: &case.tables.map,
            step: &case.tables.step,
            records_gate: &case.expert_gate,
            records_up: &case.expert_up,
            records_down: &case.expert_down,
            activation: 0,
            gate_scale: &case.scales.gate,
            up_scale: &case.scales.up,
            down_scale: &case.scales.down,
            glu_limit: &case.glu_limit,
            chunk_div: &case.chunk_div,
            rht: &case.rht,
            rht_seed: 0,
            rht_layer: 0,
        }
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
    pub shared_rht_up: u64,
    pub shared_rht_down: u64,
}

pub(crate) struct RoutedCombineCase {
    residual: Tensor,
    inject: Tensor,
    expert_output: Tensor,
    inverse: Tensor,
    scores: Tensor,
    normalized: Tensor,
    coefficient: Tensor,
    shared_gate: Tensor,
    shared_up: Tensor,
    shared_down: Tensor,
    shared_gate_scale: Tensor,
    shared_up_scale: Tensor,
    shared_down_scale: Tensor,
    srht: Tensor,
    srht_down: Tensor,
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
    type Case = RoutedCombineCase;

    fn launches(&self) -> usize {
        self.scopes.len()
    }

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
            ("SGS", scale_extent(inputs, &self.scopes, WeightKind::SharedGate)?),
            ("SUS", scale_extent(inputs, &self.scopes, WeightKind::SharedUp)?),
            ("SDS", scale_extent(inputs, &self.scopes, WeightKind::SharedDown)?),
            ("SRHT", self.shared_rht_up),
            ("SRHTD", self.shared_rht_down),
        ])
    }

    fn routed_work(&self) -> Option<RoutedWork> {
        let shape = self.shape;
        Some(if shape.shared > 0 {
            RoutedWork {
                experts: 1,
                selected: 1,
                projections: 3,
                hidden: shape.hidden,
                features: shape.shared,
            }
        } else {
            RoutedWork {
                experts: 1,
                selected: shape.selected,
                projections: 0,
                hidden: shape.hidden,
                features: 0,
            }
        })
    }

    fn unit_work(&self, _statics: &BTreeMap<String, u64>) -> UnitWork {
        UnitWork::Routed {
            work: self.routed_work().expect("RoutedCombineTuning defines routed work"),
            weights: if self.shape.shared > 0 {
                vec![self.shared_gate, self.shared_up, self.shared_down]
            } else {
                Vec::new()
            },
        }
    }

    fn points(&self, limits: TuningLimits) -> Vec<PointShape> {
        grouped_points(limits)
    }

    fn rotation(
        &self,
        inputs: &mut TuningInputs<'_, '_>,
        point: &PointShape,
    ) -> Result<Vec<Self::Case>, BuildError> {
        let (shape, rows) = (self.shape, point.rows);
        let (_, inverse, table) = group(&routes(rows, shape), rows, shape)?;
        let blocks = table.len() as u64;
        let (streams, inject) = inputs.join(&self.scopes)?;
        TuningInputs::rotation_scopes(&self.scopes, point)
            .into_iter()
            .enumerate()
            .map(|(index, scope)| {
                let seed = 8 * index as u64;
                Ok(RoutedCombineCase {
                    residual: inputs.activation(
                        Element::f32(),
                        &[rows, streams * shape.hidden],
                        seed + 1,
                    )?,
                    inject: inputs.activation(Element::f32(), &[rows, inject], seed + 6)?,
                    expert_output: inputs.activation(
                        self.activation,
                        &[blocks, TILE_ROWS, shape.hidden],
                        seed + 2,
                    )?,
                    inverse: inputs.i32s(&[rows, shape.selected], &inverse)?,
                    scores: scores(inputs, rows, shape, seed + 3)?,
                    normalized: inputs.activation(
                        self.activation,
                        &[rows, shape.hidden],
                        seed + 4,
                    )?,
                    coefficient: inputs.activation(Element::f32(), &[rows], seed + 5)?,
                    shared_gate: inputs.weight(scope, WeightKind::SharedGate)?,
                    shared_up: inputs.weight(scope, WeightKind::SharedUp)?,
                    shared_down: inputs.weight(scope, WeightKind::SharedDown)?,
                    shared_gate_scale: inputs.unit_scale(inputs.scale_extent(scope, WeightKind::SharedGate)?)?,
                    shared_up_scale: inputs.unit_scale(inputs.scale_extent(scope, WeightKind::SharedUp)?)?,
                    shared_down_scale: inputs.unit_scale(inputs.scale_extent(scope, WeightKind::SharedDown)?)?,
                    srht: inputs.i32s(&[0, self.shared_rht_up], &[])?,
                    srht_down: inputs.i32s(&[0, self.shared_rht_down], &[])?,
                })
            })
            .collect()
    }

    fn args<'a>(case: &'a mut Self::Case) -> routed_combine::Args<'a> {
        routed_combine::Args {
            residual: &case.residual,
            inject: &case.inject,
            expert_output: &case.expert_output,
            inverse: &case.inverse,
            scores: &case.scores,
            normalized: &case.normalized,
            coefficient: &case.coefficient,
            shared_gate: &case.shared_gate,
            shared_up: &case.shared_up,
            shared_down: &case.shared_down,
            shared_gate_scale: &case.shared_gate_scale,
            shared_up_scale: &case.shared_up_scale,
            shared_down_scale: &case.shared_down_scale,
            srht: &case.srht,
            srht_down: &case.srht_down,
        }
    }

    generated_entry!(routed_combine, this => this.elements());
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(experts: u64, selected: u64) -> RoutedShape {
        RoutedShape {
            hidden: 64,
            features: 64,
            shared: 0,
            experts,
            selected,
        }
    }

    #[test]
    fn routes_draws_distinct_experts_per_row_at_minimum_experts() {
        let picked = routes(16, shape(8, 8));
        assert_eq!(picked.len(), 16 * 8);
        for row in picked.chunks_exact(8) {
            let mut seen = [false; 8];
            for &expert in row {
                let idx = usize::try_from(expert).expect("non-negative expert");
                assert!(idx < 8, "expert {idx} out of range");
                assert!(!std::mem::replace(&mut seen[idx], true), "duplicate expert {idx} in row {row:?}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "invariant violated")]
    fn routes_panics_when_experts_below_selected() {
        let _ = routes(4, shape(2, 8));
    }
}
