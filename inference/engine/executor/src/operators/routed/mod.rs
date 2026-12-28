//! The general routed feed-forward (`Operator::RoutedFfn` in every form but
//! Qwen's fused one, which `routed_route/expand/output/…` keep): the
//! projection lane's `routed_select` over any score, selection bias,
//! normalization, scale and per-expert scale; gated or up-only experts in
//! the hidden width or a latent width; an ungated shared expert.
//!
//! One sublayer runs, over the block's residual rows:
//!
//! 1. the shared expert, when present, as a dense feed-forward of the same
//!    normalized input (`dense_expand` or `dense_up`, then `dense_output`
//!    onto the residual): the `base` the routed sum adds to;
//! 2. `routed_select`: routes, weights and the normalized expert input;
//! 3. a latent operator projects the normalized input down
//!    (`project_rows` into activations);
//! 4. decode rows: `routed_gate_up` or `routed_up`, then `routed_down`;
//!    larger rows: `routed_group`, `routed_experts` or `routed_experts_up`,
//!    then `routed_scatter`. The sum lands on `base`, or for a latent
//!    operator on zeros in the latent width;
//! 5. a latent operator projects the latent sum up onto `base`
//!    (`dense_output`).

pub(crate) mod fused_graph;
pub(crate) mod graph;
pub(crate) mod grouped;
pub(crate) mod split;
pub(crate) mod streamed;

use crate::error::PlanError;
use crate::programs::graph::facts::Numbers;
use seismic::Argument;
use crate::{DenseScales, RoutedBinding, ScalableWeight, SublayerTail};
use magnitude_family_contracts::{
    ActivationFunction, Decoder, ExpertSelection, FeedForwardUp, GluLimit, Operator, OutputForm,
    RouteNormalization, RoutedFfn, RouterBiasSpace, RouterInput, ScoreFunction, SharedExpert,
    SharedExpertGate, WeightKind,
};
use seismic::{Dim, Element};

use super::dense_ffn::activation_code_for;

/// An expansion's form, activation code and clamp.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Expansion {
    /// Gated (`act(gate) · up`) or up-only (`act(up)`).
    pub gated: bool,
    pub activation: i32,
    /// The gated expansion's clamp or SITU softcap (`glu`'s, its entries' LB).
    pub limit: Option<GluLimit>,
}

impl Expansion {
    pub(crate) fn of(up: &FeedForwardUp) -> Self {
        Self {
            gated: up.gate().is_some(),
            activation: activation_code_for(up),
            limit: up.limit(),
        }
    }

    /// What its graph branches on: its form and clamp (the clamp sets its
    /// entries' `LB` static).
    pub(crate) fn form(self) -> ExpansionForm {
        ExpansionForm { gated: self.gated, limit: self.limit }
    }

    /// Its activation code as a number, which reaches only its entries'
    /// `activation` argument.
    pub(crate) fn activation_number(self) -> u64 {
        crate::operators::code(self.activation)
    }
}

/// An [`Expansion`]'s structure: gated or up-only, and its clamp. Its
/// activation code is a number of its graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ExpansionForm {
    pub gated: bool,
    pub limit: Option<GluLimit>,
}

/// Per-rank Expert Ownership (E-split) filter bindings for a routed layer:
/// keeps global `E` for routing and preserves global expert IDs in `[start, end)`
/// (remapping to local `[0, end - start)` when `rebase` is true for physically
/// sliced resident stacks, or preserving global IDs when `rebase` is false for
/// streamed expert banks), mapping unowned experts to `-1`.
pub(crate) struct OwnedExperts<'a, G: crate::programs::graph::draft::GraphDraft + 'a> {
    pub start: u64,
    pub end: u64,
    pub rebase: bool,
    pub own_routes: G::Binding<'a, magnitude_kernels::routed_own_routes::Entry>,
}

impl<'a, G: crate::programs::graph::draft::GraphDraft + 'a> OwnedExperts<'a, G> {
    /// Mask `routes` (`[rows, selected]`) to `[self.start, self.end)`, rebasing
    /// to local `[0, self.end - self.start)` when `self.rebase` is true or
    /// preserving global IDs otherwise, and mapping unowned choices to `-1`.
    pub(super) fn filter_routes(
        self,
        graph: &mut G,
        rows: &Dim,
        selected: &Dim,
        routes: &seismic::WorkflowTensor,
    ) -> Result<seismic::WorkflowTensor, crate::programs::graph::GraphError> {
        Ok(graph
            .enqueue(
                self.own_routes,
                &[("M", rows.clone()), ("K", selected.clone())],
                magnitude_kernels::routed_own_routes::WorkflowArgs {
                    routes: routes.into(),
                    e_start: (self.start as i32).into(),
                    e_end: (self.end as i32).into(),
                    rebase: i32::from(self.rebase).into(),
                },
            )?
            .value)
    }
}

impl<'a, G: crate::programs::graph::draft::GraphDraft + 'a> Copy for OwnedExperts<'a, G> {}
impl<'a, G: crate::programs::graph::draft::GraphDraft + 'a> Clone for OwnedExperts<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Opt-in router probe configuration for building a single routed layer graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub(crate) struct RoutedProbeHook {
    /// Export the router's computed `routes` (`[M, K] i32`) and `scores`/`weights`
    /// (`[M, K] f32`) local tensors after selection.
    pub export_routes: bool,
    /// Bind an external `[M, K] i32` input port for `routes` and feed it to
    /// downstream expert consumers instead of the router's computed `routes`.
    pub force_routes: bool,
    /// Bind an external `[M, K] f32` input port for `scores`/`weights` and feed
    /// it to downstream combine consumers instead of the router's computed values.
    pub force_scores: bool,
}

/// Optional graph ports and exported tensors captured while building one
/// routed FFN graph under [`RoutedProbeHook`].
#[derive(Clone, Default)]
pub(crate) struct RoutedProbePorts {
    pub forced_routes_in: Option<seismic::NativePort>,
    pub forced_scores_in: Option<seismic::NativePort>,
    pub routes_out: Option<seismic::WorkflowTensor>,
    pub scores_out: Option<seismic::WorkflowTensor>,
}

/// Optionally attach external forced `routes`/`scores` ports and record the
/// computed local `routes`/`scores` workflow tensors for export.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_routed_probe<'a, G: crate::programs::graph::draft::GraphDraft + 'a, E: seismic::EntryContract + 'a>(
    graph: &mut G,
    entry: G::Binding<'a, E>,
    dimensions: &[(&str, impl Clone + Into<Dim>)],
    routes_local: &seismic::NativePort,
    scores_local: &seismic::NativePort,
    weights_param: &str,
    probe: Option<RoutedProbeHook>,
    probe_out: Option<&mut Option<RoutedProbePorts>>,
) -> Result<(seismic::WorkflowTensor, seismic::WorkflowTensor), crate::programs::graph::GraphError> {
    let Some(hook) = probe else {
        return Ok((routes_local.tensor().clone(), scores_local.tensor().clone()));
    };
    let forced_routes_in = hook
        .force_routes
        .then(|| graph.port_for(entry, "routes", dimensions))
        .transpose()?;
    let forced_scores_in = hook
        .force_scores
        .then(|| graph.port_for(entry, weights_param, dimensions))
        .transpose()?;
    let effective_routes = forced_routes_in
        .as_ref()
        .map_or_else(|| routes_local.tensor().clone(), |p| p.tensor().clone());
    let effective_scores = forced_scores_in
        .as_ref()
        .map_or_else(|| scores_local.tensor().clone(), |p| p.tensor().clone());
    if let Some(slot) = probe_out {
        *slot = Some(RoutedProbePorts {
            forced_routes_in,
            forced_scores_in,
            routes_out: hook.export_routes.then(|| routes_local.tensor().clone()),
            scores_out: hook.export_routes.then(|| scores_local.tensor().clone()),
        });
    }
    Ok((effective_routes, effective_scores))
}

/// Every static axis and numerical parameter of a general routed operator
/// over a `hidden`-wide residual.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GeneralRoutedShape {
    pub hidden: u64,
    pub experts: u64,
    /// Physical local expert stack extent (`routed.expert_down.shape[0]`, equal
    /// to `experts` on `P=1` / `FeatureSplit`, or `owned.len()` on `ExpertOwned`).
    /// Included in `Eq`/`Hash` so preparation and kernel caches distinguish
    /// asymmetric expert ownership ranges.
    pub local_experts: u64,
    pub selected: u64,
    pub intermediate: u64,
    /// The width the experts act in: the latent width, or `hidden`.
    pub expert_hidden: u64,
    pub latent: bool,
    pub experts_expansion: Expansion,
    /// The shared expert's width and expansion.
    pub shared: Option<(u64, Expansion)>,
    /// Whether the shared expert is gated by `sigmoid(dot(x, shared_router))`.
    pub shared_gate: bool,
    /// `routed_select`'s `score` code: 0 softmax, 1 sigmoid, 2 sqrt(softplus).
    pub score: i32,
    /// `routed_select`'s `normalization` code: 0 none, 1 sum, 2 sum + ε,
    /// 3 max(sum, ε).
    pub normalization: i32,
    /// ε of the normalization, as F32 bits (0 when unused).
    pub normalization_epsilon: u32,
    /// The combine weights' multiplier, as F32 bits.
    pub scale: u32,
    /// Whether the router ranks on a stored selection bias.
    pub bias: bool,
    /// Whether the router ranks media rows on a separate selection bias
    /// (`Router::media_bias`, active when the load has a vision component).
    pub media_bias: bool,
    /// Whether per-expert output scales multiply the combine weights.
    pub expert_scale: bool,
    /// Whether the router reads its own normalization of the residual.
    pub router_norm: bool,
    /// Shared expert output RMSNorm epsilon as F32 bits, when present.
    pub shared_output_norm_epsilon: Option<u32>,
    /// Per-expert output RMSNorm epsilon as F32 bits, when present.
    pub expert_output_norm_epsilon: Option<u32>,
    /// Post-sum latent RMSNorm epsilon as F32 bits (`LatentExperts::norm`), when present.
    pub latent_norm_epsilon: Option<u32>,
    /// Pre-mixer shortcut input RMSNorm epsilon as F32 bits (`RoutedFfn::routed_input`),
    /// when routed experts read a pre-mixer shortcut row while `shared` reads the
    /// post-mixer sublayer input.
    pub shortcut_norm_epsilon: Option<u32>,
    /// Whether routed expert weights are stored in the `rht256` rotated input
    /// basis. The per-layer `(seed, layer)` parameters are runtime arguments
    /// supplied at graph-build / site-open time so all layers with the same
    /// shape share one binding, tuning, and qualification key.
    pub input_basis: bool,
}

impl GeneralRoutedShape {
    /// The shape of an admitted general routed operator (without a media-row
    /// selection bias; use [`Self::of_with_media`] on vision-capable targets).
    pub(crate) fn of(hidden: u64, routed: &RoutedFfn) -> Result<Self, PlanError> {
        Self::of_with_media(hidden, routed, false)
    }

    /// The shape of an admitted general routed operator; `media_bias` is
    /// enabled when `vision` is true and the router declares one.
    pub(crate) fn of_with_media(
        hidden: u64,
        routed: &RoutedFfn,
        vision: bool,
    ) -> Result<Self, PlanError> {
        admit(routed)?;
        let router = &routed.router;
        let (normalization, epsilon) = match router.normalization {
            RouteNormalization::None => (0, 0.0),
            RouteNormalization::Sum => (1, 0.0),
            RouteNormalization::SumPlusEpsilon(epsilon) => (2, epsilon),
            RouteNormalization::ClampedSum(epsilon) => (3, epsilon),
        };
        Ok(Self {
            hidden,
            experts: routed.experts,
            local_experts: routed.expert_down.shape.first().copied().unwrap_or(routed.experts),
            selected: routed.selected,
            intermediate: routed.intermediate,
            expert_hidden: routed.expert_hidden(hidden),
            latent: routed.latent.is_some(),
            experts_expansion: Expansion::of(&routed.expert_up),
            shared: routed
                .shared
                .as_ref()
                .map(|shared| (shared.intermediate, Expansion::of(&shared.up))),
            shared_gate: routed
                .shared
                .as_ref()
                .is_some_and(|shared| matches!(shared.gate, SharedExpertGate::Sigmoid(_))),
            score: match (router.score, &router.selection) {
                (ScoreFunction::Softmax, _) => 0,
                (
                    ScoreFunction::Sigmoid,
                    ExpertSelection::TopK {
                        bias_space: RouterBiasSpace::Logit,
                        ..
                    },
                ) => 3,
                (ScoreFunction::Sigmoid, _) => 1,
                (ScoreFunction::SqrtSoftplus, _) => 2,
            },
            normalization,
            normalization_epsilon: (epsilon as f32).to_bits(),
            scale: (router.scale as f32).to_bits(),
            bias: matches!(router.selection, ExpertSelection::TopK { bias: Some(_), .. }),
            media_bias: vision && router.media_bias.is_some(),
            expert_scale: routed.expert_scale.is_some(),
            router_norm: matches!(router.input, RouterInput::Residual(_)),
            shared_output_norm_epsilon: routed
                .shared
                .as_ref()
                .and_then(|shared| shared.output_norm.as_ref())
                .map(|norm| (norm.epsilon as f32).to_bits()),
            expert_output_norm_epsilon: routed
                .expert_output_norm
                .as_ref()
                .map(|norm| (norm.epsilon as f32).to_bits()),
            latent_norm_epsilon: routed
                .latent
                .as_ref()
                .and_then(|latent| latent.norm.as_ref())
                .map(|norm| (norm.epsilon as f32).to_bits()),
            shortcut_norm_epsilon: routed
                .routed_input
                .as_ref()
                .map(|shortcut| (shortcut.norm.epsilon as f32).to_bits()),
            input_basis: routed.input_basis.is_some(),
        })
    }

    /// The operator's numbers as constant dimensions.
    fn numbers(&self) -> GeneralRoutedNumbers {
        crate::programs::graph::facts::constant(self.split(None).1)
    }

    /// The operator's topology and its numbers: every static axis apart
    /// from its form.
    pub(crate) fn split(
        &self,
        input_basis: Option<magnitude_family_contracts::RoutedInputBasis>,
    ) -> (GeneralRoutedForm<f64>, GeneralRoutedNumbers<u64>) {
        let (rht_seed, rht_layer) = match input_basis {
            Some(magnitude_family_contracts::RoutedInputBasis::Rht256 { seed, layer }) => {
                (seed, u64::from(layer))
            }
            Some(magnitude_family_contracts::RoutedInputBasis::Wht256) => {
                (0, magnitude_kernels::constants::RHT_LAYER_WHT256)
            }
            None => (0, 0),
        };
        (
            GeneralRoutedForm {
                latent: self.latent,
                experts_expansion: self.experts_expansion.form(),
                shared: self.shared.map(|(_, expansion)| expansion.form()),
                shared_gate: self.shared_gate,
                normalization_epsilon: f64::from(f32::from_bits(self.normalization_epsilon)),
                scale: f64::from(f32::from_bits(self.scale)),
                bias: self.bias,
                media_bias: self.media_bias,
                expert_scale: self.expert_scale,
                router_norm: self.router_norm,
                shared_output_norm: self
                    .shared_output_norm_epsilon
                    .map(|bits| f64::from(f32::from_bits(bits))),
                expert_output_norm: self
                    .expert_output_norm_epsilon
                    .map(|bits| f64::from(f32::from_bits(bits))),
                latent_norm: self
                    .latent_norm_epsilon
                    .map(|bits| f64::from(f32::from_bits(bits))),
                shortcut_norm: self
                    .shortcut_norm_epsilon
                    .map(|bits| f64::from(f32::from_bits(bits))),
                input_basis: self.input_basis,
            },
            GeneralRoutedNumbers {
                hidden: self.hidden,
                experts: self.experts,
                selected: self.selected,
                intermediate: self.intermediate,
                expert_hidden: self.expert_hidden,
                activation: self.experts_expansion.activation_number(),
                score: crate::operators::code(self.score),
                normalization: crate::operators::code(self.normalization),
                rht_seed,
                rht_layer,
                shared: self.shared.map(|(features, expansion)| SharedExpertNumbers {
                    features,
                    activation: expansion.activation_number(),
                }),
            },
        )
    }

    /// [`GeneralRoutedNumbers::expert_scale_extent`] of the operator.
    pub fn expert_scale_extent(&self, down: u64) -> u64 {
        let (form, numbers) = (self.split(None).0, self.numbers());
        numbers.expert_scale_extent(&form, Dim::from(down)).fixed()
    }

    /// [`GeneralRoutedNumbers::select_dimensions`] of the operator.
    pub fn select_dimensions(&self, rows: u64) -> [(&'static str, u64); 4] {
        self.numbers().select_dimensions(&Dim::from(rows)).map(|(name, dim)| (name, dim.fixed()))
    }

    /// [`GeneralRoutedNumbers::expert_dimensions`] of the operator.
    pub fn expert_dimensions(&self, rows: u64) -> [(&'static str, u64); 5] {
        self.numbers().expert_dimensions(&Dim::from(rows)).map(|(name, dim)| (name, dim.fixed()))
    }
}

/// What decides a general routed operator's graph beside its numbers
/// ([`GeneralRoutedNumbers`]): every form of its [`GeneralRoutedShape`].
/// Its reals `R`: the model's (`f64`), a key's (`RealIndex`), or its
/// builder's arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GeneralRoutedForm<R = Argument<f64>> {
    pub latent: bool,
    pub experts_expansion: ExpansionForm,
    /// The shared expert's expansion, where it has one.
    pub shared: Option<ExpansionForm>,
    /// Whether the shared expert is sigmoid-gated (`SharedExpertGate::Sigmoid`).
    pub shared_gate: bool,
    pub normalization_epsilon: R,
    pub scale: R,
    pub bias: bool,
    pub media_bias: bool,
    pub expert_scale: bool,
    pub router_norm: bool,
    /// Shared expert output RMSNorm epsilon, when present.
    pub shared_output_norm: Option<R>,
    /// Per-expert output RMSNorm epsilon, when present.
    pub expert_output_norm: Option<R>,
    /// Post-sum latent RMSNorm epsilon (`LatentExperts::norm`), when present.
    pub latent_norm: Option<R>,
    /// Pre-mixer shortcut input RMSNorm epsilon (`RoutedFfn::routed_input`), when present.
    pub shortcut_norm: Option<R>,
    /// Whether online `rht256` input-basis rotation is active on routed experts.
    pub input_basis: bool,
}

impl<R> Numbers<R> for GeneralRoutedForm<R> {
    type Of<E> = GeneralRoutedForm<E>;
    fn map<E>(self, f: &mut impl FnMut(R) -> E) -> GeneralRoutedForm<E> {
        GeneralRoutedForm {
            latent: self.latent,
            experts_expansion: self.experts_expansion,
            shared: self.shared,
            shared_gate: self.shared_gate,
            normalization_epsilon: f(self.normalization_epsilon),
            scale: f(self.scale),
            bias: self.bias,
            media_bias: self.media_bias,
            expert_scale: self.expert_scale,
            router_norm: self.router_norm,
            shared_output_norm: self.shared_output_norm.map(&mut *f),
            expert_output_norm: self.expert_output_norm.map(&mut *f),
            latent_norm: self.latent_norm.map(&mut *f),
            shortcut_norm: self.shortcut_norm.map(f),
            input_basis: self.input_basis,
        }
    }
}

/// The numbers of a general routed operator ([`GeneralRoutedShape`]): its
/// residual's width, experts, selected experts, expert features, the width
/// its experts act in, the codes its entries take as arguments (the
/// experts' activation, `routed_select`'s `score` and `normalization`), and
/// its shared expert's.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GeneralRoutedNumbers<D = Dim> {
    pub hidden: D,
    pub experts: D,
    pub selected: D,
    pub intermediate: D,
    pub expert_hidden: D,
    pub activation: D,
    pub score: D,
    pub normalization: D,
    pub rht_seed: D,
    pub rht_layer: D,
    pub shared: Option<SharedExpertNumbers<D>>,
}

/// A shared expert's features and activation code.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SharedExpertNumbers<D = Dim> {
    pub features: D,
    pub activation: D,
}

/// A form's code as a number of its graph.
impl<D> Numbers<D> for GeneralRoutedNumbers<D> {
    type Of<E> = GeneralRoutedNumbers<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> GeneralRoutedNumbers<E> {
        GeneralRoutedNumbers {
            hidden: f(self.hidden),
            experts: f(self.experts),
            selected: f(self.selected),
            intermediate: f(self.intermediate),
            expert_hidden: f(self.expert_hidden),
            activation: f(self.activation),
            score: f(self.score),
            normalization: f(self.normalization),
            rht_seed: f(self.rht_seed),
            rht_layer: f(self.rht_layer),
            shared: self.shared.map(|shared| SharedExpertNumbers {
                features: f(shared.features),
                activation: f(shared.activation),
            }),
        }
    }
}

impl GeneralRoutedNumbers {
    /// The extent of the combine's per-expert scale port (`routed_select`'s
    /// ES) given the down weight's per-expert scale extent `down`: the stored
    /// output scales' (E) where the operator has them, else `down` (plan
    /// admission refuses both at once).
    pub fn expert_scale_extent<R>(&self, form: &GeneralRoutedForm<R>, down: Dim) -> Dim {
        match form.expert_scale {
            true => self.experts.clone(),
            false => down,
        }
    }

    /// `routed_select`'s dimensions.
    pub fn select_dimensions(&self, rows: &Dim) -> [(&'static str, Dim); 4] {
        [
            ("M", rows.clone()),
            ("H", self.hidden.clone()),
            ("E", self.experts.clone()),
            ("K", self.selected.clone()),
        ]
    }

    /// The decode expert entries' dimensions, in the experts' width.
    pub fn expert_dimensions(&self, rows: &Dim) -> [(&'static str, Dim); 5] {
        [
            ("M", rows.clone()),
            ("H", self.expert_hidden.clone()),
            ("E", self.experts.clone()),
            ("K", self.selected.clone()),
            ("F", self.intermediate.clone()),
        ]
    }
}

/// The resident elements of a general routed operator's weights that are
/// not fixed F32 (the selection bias and expert scales are).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GeneralRoutedBinding {
    pub shape: GeneralRoutedShape,
    /// The sublayer's input RMS weight (`Element::f32()` when `plain_input` is true).
    pub norm: Element,
    /// `true` iff the sublayer reads directly from a normless HyperConnection
    /// mix site (`InputForm::PLAIN`, no `WeightKind::InputNorm`).
    pub plain_input: bool,
    /// The router's own input norm, else `norm`.
    pub router_norm: Element,
    pub router: Element,
    /// Absent for up-only experts.
    pub expert_gate: Option<Element>,
    pub expert_up: Element,
    pub expert_down: Element,
    /// `(down, up)` of a latent operator.
    pub latent: Option<(Element, Element)>,
    /// Post-sum latent RMSNorm weight element (`LatentExperts::norm`), when present.
    pub latent_norm: Option<Element>,
    /// Pre-mixer shortcut input RMSNorm weight element (`RoutedFfn::routed_input`), when present.
    pub shortcut_norm: Option<Element>,
    /// `(gate, up, down)` of the shared expert; `gate` absent for up-only.
    pub shared: Option<(Option<Element>, Element, Element)>,
    /// Active input basis when any shared expert weight is a trellis weight.
    pub shared_input_basis: Option<magnitude_family_contracts::InputBasis>,
    /// Shared expert output RMSNorm weight element, when present.
    pub shared_output_norm: Option<Element>,
    /// Per-expert output RMSNorm weight element, when present.
    pub expert_output_norm: Option<Element>,
    /// How the sublayer joins the residual (`OutputForm`).
    pub tail: SublayerTail,
    pub activation: Element,
    pub scales: GeneralRoutedScales,
}

impl GeneralRoutedBinding {
    /// Whether the shared expert's `gate`/`up` consume rotated input.
    pub fn shared_rht_up(&self) -> bool {
        self.shared_input_basis.is_some()
            && self
                .shared
                .is_some_and(|(g, u, _)| g.is_some_and(|e| e.is_trellis()) || u.is_trellis())
    }

    /// Whether the shared expert's `down` consumes rotated product.
    pub fn shared_rht_down(&self) -> bool {
        self.shared_input_basis.is_some()
            && self.shared.is_some_and(|(_, _, d)| d.is_trellis())
    }

    /// Whether the shared expert runs `block_fwht_256`.
    pub fn shared_uses_rht(&self) -> bool {
        self.shared_rht_up() || self.shared_rht_down()
    }
}

/// The 2D extents `[experts, rows]` of one routed expert stack's scale port:
/// `(0, 0)` when absent, `(E, 1)` for per-expert scalar, `(E, N)` for per-row.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExpertScale {
    pub experts: u64,
    pub rows: u64,
}

impl ExpertScale {
    pub const fn of(weight: ScalableWeight) -> Self {
        Self { experts: weight.scale, rows: weight.scale_rows }
    }

    pub const fn is_per_row(self) -> bool {
        self.rows > 1
    }

    /// 1D extent folded into the router's `ES` port (scalar `down` scale only).
    pub const fn routed_down_extent(self) -> u64 {
        if self.experts != 0 && !self.is_per_row() { self.experts } else { 0 }
    }

    /// 2D `(DS, DR)` extents passed to down projection epilogues (per-row only).
    pub const fn epilogue_down(self) -> (u64, u64) {
        if self.is_per_row() { (self.experts, self.rows) } else { (0, 0) }
    }
}

/// The extents of the routed entries' expert scale ports (`[S, R] f32`,
/// `routed.seismic`): each stacked expert weight's resident second-level scales.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ExpertScales {
    /// The gate and up weights': the expansions scale each expert's
    /// accumulators (`GS, GR` and `US, UR`).
    pub gate: ExpertScale,
    pub up: ExpertScale,
    /// The down weight's: scalar `[E]` folds into router combine weights (`ES`);
    /// per-row `[E, H]` applies in the down projection epilogue (`DS, DR`).
    pub down: ExpertScale,
}

/// The extents of a general routed operator's accumulator-scale ports: its
/// projection weights' resident second-level scales, 0 where a weight has
/// none. The router binds no scale.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GeneralRoutedScales {
    pub experts: ExpertScales,
    /// The shared expert's dense entries.
    pub shared: DenseScales,
    /// A latent operator's `(down, up)` projections, per tensor.
    pub latent: (u64, u64),
}

/// The routed feed-forward of a feed-forward operator: its own, or a
/// parallel sublayer's routed branch's.
pub(crate) fn routed_ffn(op: &Operator) -> Option<&RoutedFfn> {
    match op {
        Operator::RoutedFfn(routed) => Some(routed),
        Operator::Parallel(branches) => branches.iter().find_map(|branch| routed_ffn(&branch.op)),
        _ => None,
    }
}

/// The expansion function of the fused form's experts (`is_fused`).
pub(crate) const FUSED_ACTIVATION: i32 = magnitude_kernels::cpu_library::cpu::lib::core::functions::SILU;

/// The routed form Qwen's fused entries implement: a softmax top-k router on
/// the normalized input without bias, the plain sum normalization, SiLU-gated
/// experts in the hidden width and one sigmoid-gated SiLU shared expert.
pub(crate) fn is_fused(routed: &RoutedFfn) -> bool {
    let router = &routed.router;
    let silu_gated = |up: &FeedForwardUp| {
        matches!(
            up,
            FeedForwardUp::Gated {
                activation: ActivationFunction::Silu,
                limit: None,
                ..
            }
        )
    };
    router.input == RouterInput::Operator
        && router.score == ScoreFunction::Softmax
        && matches!(router.selection, ExpertSelection::TopK { bias: None, .. })
        && matches!(
            router.normalization,
            RouteNormalization::None | RouteNormalization::Sum
        )
        && router.scale == 1.0
        && silu_gated(&routed.expert_up)
        && routed.expert_scale.is_none()
        && routed.expert_output_norm.is_none()
        && routed.latent.is_none()
        && routed.routed_input.is_none()
        && routed.shared.as_ref().is_some_and(|shared| {
            silu_gated(&shared.up)
                && matches!(shared.gate, SharedExpertGate::Sigmoid(_))
                && shared.output_norm.is_none()
                && match shared.input_basis {
                    None => true,
                    Some(basis) => {
                        basis.static_rht_mode().is_some()
                            && shared.intermediate >= 256
                            && shared.intermediate % 256 == 0
                            && shared
                                .down
                                .shape
                                .first()
                                .copied()
                                .is_some_and(|h| h >= 256 && h % 256 == 0)
                    }
                }
        })
}

/// The forms the general routed entries implement: every score function
/// with top-k selection, any normalization and finite scale, a router input
/// norm of the sublayer's epsilon, gated or up-only experts, and an ungated
/// or sigmoid-gated shared expert.
pub(crate) fn admit(routed: &RoutedFfn) -> Result<(), PlanError> {
    let router = &routed.router;
    if !router.scale.is_finite() {
        return Err(PlanError::Unsupported("expert router scale"));
    }
    Ok(())
}

/// Media rows of a decoder whose routers rank them on their own selection
/// bias (`Router::media_bias`): supported on the general routed path
/// (`routed_select` / `routed_select_streamed`), refused only if declared on a
/// fused router that does not read a selection bias.
pub(crate) fn admit_media(decoder: &Decoder, vision: bool) -> Result<(), PlanError> {
    let unsupported_fused = decoder.sublayers().any(|(_, sublayer)| {
        routed_ffn(&sublayer.op)
            .is_some_and(|routed| is_fused(routed) && routed.router.media_bias.is_some())
    });
    match vision && unsupported_fused {
        true => Err(PlanError::Unsupported(
            "media rows ranked on their own expert selection bias in a fused router",
        )),
        false => Ok(()),
    }
}

/// The weights the operator binds, in the order its entries consume them.
pub(super) fn weights<'a>(routed: &'a RoutedFfn, push: &mut super::WeightPush<'_, 'a>) {
    let router = &routed.router;
    push(WeightKind::Router, &router.weight);
    if let RouterInput::Residual(norm) = &router.input {
        push(WeightKind::RouterInputNorm, &norm.weight);
    }
    if let ExpertSelection::TopK { bias: Some(bias), .. } = &router.selection {
        push(WeightKind::RouterSelectionBias, bias);
    }
    if let Some(bias) = &router.media_bias {
        push(WeightKind::RouterMediaSelectionBias, bias);
    }
    if let Some(SharedExpert {
        gate: SharedExpertGate::Sigmoid(gate),
        ..
    }) = &routed.shared
    {
        push(WeightKind::SharedRouter, gate);
    }
    if let Some(gate) = routed.expert_up.gate() {
        push(WeightKind::ExpertGate, gate);
    }
    push(WeightKind::ExpertUp, routed.expert_up.up());
    push(WeightKind::ExpertDown, &routed.expert_down);
    if let Some(scale) = &routed.expert_scale {
        push(WeightKind::ExpertScale, scale);
    }
    if let Some(norm) = &routed.expert_output_norm {
        push(WeightKind::ExpertOutputNorm, &norm.weight);
    }
    if let Some(shortcut) = &routed.routed_input {
        if let Some(read) = &shortcut.stream_read {
            push(WeightKind::ShortcutStreamRead, read);
        }
        push(WeightKind::ShortcutInputNorm, &shortcut.norm.weight);
    }
    if let Some(latent) = &routed.latent {
        push(WeightKind::LatentDown, &latent.down);
        if let Some(norm) = &latent.norm {
            push(WeightKind::LatentNorm, &norm.weight);
        }
        push(WeightKind::LatentUp, &latent.up);
    }
    if let Some(shared) = &routed.shared {
        if let Some(gate) = shared.up.gate() {
            push(WeightKind::SharedGate, gate);
        }
        push(WeightKind::SharedUp, shared.up.up());
        push(WeightKind::SharedDown, &shared.down);
        if let Some(norm) = &shared.output_norm {
            push(WeightKind::SharedOutputNorm, &norm.weight);
        }
    }
}

/// Static 256-lane basis mode (`0`/`1`/`2`) fused into decode routed expert
/// kernels when `routed.input_basis` is static and dimensions are multiples of
/// 256 (`0` falls back to external `block_fwht_256`).
pub(crate) fn fused_expert_rht(routed: &RoutedFfn, hidden: u64) -> u64 {
    match routed
        .input_basis
        .and_then(magnitude_family_contracts::RoutedInputBasis::static_rht_mode)
    {
        Some(mode)
            if hidden >= 256
                && hidden % 256 == 0
                && routed.intermediate >= 256
                && routed.intermediate % 256 == 0 =>
        {
            mode
        }
        _ => 0,
    }
}

/// Static 256-lane basis modes `(shared_rht_up, shared_rht_down)` (`0`/`1`/`2`)
/// fused into shared expert gate/up and down kernels. Only trellis weights
/// consume the rotated basis (plain weights stay unrotated even when another
/// half of the shared expert is trellis); mixed trellis and non-trellis paired
/// gate/up under a shared input basis cannot share one `SRHT` and is refused.
pub(crate) fn fused_shared_rht_modes(
    routed: &RoutedFfn,
    hidden: u64,
    shared_gate: Element,
    shared_up: Element,
    shared_down: Element,
) -> Result<(u64, u64), PlanError> {
    let Some(shared) = routed.shared.as_ref() else {
        return Ok((0, 0));
    };
    let Some(mode) = shared
        .input_basis
        .and_then(magnitude_family_contracts::InputBasis::static_rht_mode)
    else {
        return Ok((0, 0));
    };
    if shared_gate.is_trellis() != shared_up.is_trellis() {
        return Err(PlanError::Unsupported(
            "mixed trellis and non-trellis shared expert gate/up with input basis",
        ));
    }
    let up = if shared_gate.is_trellis() && hidden >= 256 && hidden % 256 == 0 {
        mode
    } else {
        0
    };
    let down = if shared_down.is_trellis()
        && shared.intermediate >= 256
        && shared.intermediate % 256 == 0
    {
        mode
    } else {
        0
    };
    Ok((up, down))
}

/// Every numerical parameter of Qwen's fused form a sealed graph holds apart
/// from its weights.
pub(super) fn fused_shape_key(routed: &RoutedFfn) -> String {
    let local_experts = routed
        .expert_down
        .shape
        .first()
        .copied()
        .unwrap_or(routed.experts);
    format!(
        "routed {} {} {} {} {:?} {:?} {:?} {:?}",
        routed.experts,
        local_experts,
        routed.selected,
        routed.intermediate,
        routed.shared.as_ref().map(|shared| shared.intermediate),
        routed.router.normalization,
        routed.input_basis,
        routed.shared.as_ref().and_then(|shared| shared.input_basis),
    )
}

/// The program binding of Qwen's fused form (`is_fused`); `lookup` resolves
/// the planned element of a role in its scope that its entry binds without
/// an accumulator-scale port, `scalable` one it binds with one.
pub(super) fn fused_binding(
    routed: &RoutedFfn,
    hidden: u64,
    input_basis: Option<magnitude_family_contracts::InputBasis>,
    lookup: impl Fn(WeightKind) -> Result<Element, PlanError>,
    scalable: impl Fn(WeightKind) -> Result<ScalableWeight, PlanError>,
    activation: Element,
) -> Result<RoutedBinding, PlanError> {
    let router = lookup(WeightKind::Router)?;
    if input_basis.is_some()
        && (router.is_trellis()
            || (routed
                .shared
                .as_ref()
                .is_some_and(|s| matches!(s.gate, SharedExpertGate::Sigmoid(_)))
                && lookup(WeightKind::SharedRouter)?.is_trellis()))
    {
        return Err(PlanError::Unsupported(
            "rotated trellis MoE router weight is unsupported",
        ));
    }
    let (gate, up, down) = (
        scalable(WeightKind::ExpertGate)?,
        scalable(WeightKind::ExpertUp)?,
        scalable(WeightKind::ExpertDown)?,
    );
    let (shared_gate, shared_up, shared_down) = (
        scalable(WeightKind::SharedGate)?,
        scalable(WeightKind::SharedUp)?,
        scalable(WeightKind::SharedDown)?,
    );
    let local_experts = routed
        .expert_down
        .shape
        .first()
        .copied()
        .unwrap_or(routed.experts);
    Ok(RoutedBinding {
        hidden,
        experts: routed.experts,
        local_experts,
        selected: routed.selected,
        features: routed.intermediate,
        shared: routed
            .shared
            .as_ref()
            .ok_or(PlanError::Unsupported(
                "routed feed-forward without shared expert",
            ))?
            .intermediate,
        normalize_selected: routed.router.normalization == RouteNormalization::Sum,
        norm: lookup(WeightKind::InputNorm)?,
        router,
        expert_gate: gate.element,
        expert_up: up.element,
        expert_down: down.element,
        shared_gate: shared_gate.element,
        shared_up: shared_up.element,
        shared_down: shared_down.element,
        activation,
        scales: ExpertScales {
            gate: ExpertScale::of(gate),
            up: ExpertScale::of(up),
            down: ExpertScale::of(down),
        },
        shared_scales: [shared_gate.scale, shared_up.scale, shared_down.scale],
        input_basis: routed.input_basis.is_some(),
        expert_rht: fused_expert_rht(routed, hidden),
        shared_rht_up: {
            let (up, _) = fused_shared_rht_modes(
                routed,
                hidden,
                shared_gate.element,
                shared_up.element,
                shared_down.element,
            )?;
            up
        },
        shared_rht_down: {
            let (_, down) = fused_shared_rht_modes(
                routed,
                hidden,
                shared_gate.element,
                shared_up.element,
                shared_down.element,
            )?;
            down
        },
    })
}

/// The program binding of a general routed operator; `lookup` resolves the
/// planned element of a role in its scope that its entry binds without an
/// accumulator-scale port, `scalable` one it binds with one.
pub(super) fn binding(
    routed: &RoutedFfn,
    output: &OutputForm,
    plain_input: bool,
    hidden: u64,
    input_basis: Option<magnitude_family_contracts::InputBasis>,
    lookup: impl Fn(WeightKind) -> Result<Element, PlanError>,
    scalable: impl Fn(WeightKind) -> Result<ScalableWeight, PlanError>,
    activation: Element,
    vision: bool,
) -> Result<GeneralRoutedBinding, PlanError> {
    let shape = GeneralRoutedShape::of_with_media(hidden, routed, vision)?;
    let norm = if plain_input {
        Element::f32()
    } else {
        lookup(WeightKind::InputNorm)?
    };
    let mut scales = GeneralRoutedScales::default();
    let expert_gate = shape
        .experts_expansion
        .gated
        .then(|| scalable(WeightKind::ExpertGate))
        .transpose()?;
    let expert_up = scalable(WeightKind::ExpertUp)?;
    let expert_down = scalable(WeightKind::ExpertDown)?;
    // The route's one per-expert scale port holds either architectural
    // `expert_scale` or a router-folded scalar `expert_down` scale (per-row
    // `expert_down` scales apply in the down epilogue instead).
    if expert_down.scale != 0 && expert_down.scale_rows <= 1 && shape.expert_scale {
        return Err(PlanError::Unsupported(
            "a scaled expert down weight beside stored per-expert output scales",
        ));
    }
    scales.experts = ExpertScales {
        gate: expert_gate.map_or(ExpertScale::default(), ExpertScale::of),
        up: ExpertScale::of(expert_up),
        down: ExpertScale::of(expert_down),
    };
    let (expert_gate, expert_up) = (expert_gate.map(|gate| gate.element), expert_up.element);
    let latent = if shape.latent {
        let (down, up) = (
            scalable(WeightKind::LatentDown)?,
            scalable(WeightKind::LatentUp)?,
        );
        scales.latent = (down.scale, up.scale);
        Some((down.element, up.element))
    } else {
        None
    };
    let shared = match shape.shared {
        Some((_, expansion)) => {
            let gate = expansion
                .gated
                .then(|| scalable(WeightKind::SharedGate))
                .transpose()?;
            let (up, down) = (
                scalable(WeightKind::SharedUp)?,
                scalable(WeightKind::SharedDown)?,
            );
            scales.shared = DenseScales {
                gate: gate.map_or(0, |gate| gate.scale),
                up: up.scale,
                down: down.scale,
            };
            Some((gate.map(|gate| gate.element), up.element, down.element))
        }
        None => None,
    };
    let latent_norm = shape
        .latent_norm_epsilon
        .map(|_| lookup(WeightKind::LatentNorm))
        .transpose()?;
    let shortcut_norm = shape
        .shortcut_norm_epsilon
        .map(|_| lookup(WeightKind::ShortcutInputNorm))
        .transpose()?;
    let shared_output_norm = shape
        .shared_output_norm_epsilon
        .map(|_| lookup(WeightKind::SharedOutputNorm))
        .transpose()?;
    let expert_output_norm = shape
        .expert_output_norm_epsilon
        .map(|_| lookup(WeightKind::ExpertOutputNorm))
        .transpose()?;
    let shared_input_basis = routed
        .shared
        .as_ref()
        .and_then(|s| s.input_basis)
        .filter(|_| {
            shared.is_some_and(|(g, u, d)| {
                g.is_some_and(|e| e.is_trellis()) || u.is_trellis() || d.is_trellis()
            })
        });
    if shared_input_basis.is_some() {
        match shared {
            Some((Some(g), u, _)) if g.is_trellis() != u.is_trellis() => {
                return Err(PlanError::Unsupported(
                    "mixed trellis and non-trellis shared expert gate/up with input basis",
                ));
            }
            Some((None, u, _)) if u.is_trellis() => {
                return Err(PlanError::Unsupported(
                    "plain shared expert up projection with trellis weight and input basis",
                ));
            }
            _ => {}
        }
    }
    let router = lookup(WeightKind::Router)?;
    if input_basis.is_some()
        && (router.is_trellis()
            || (routed
                .shared
                .as_ref()
                .is_some_and(|s| matches!(s.gate, SharedExpertGate::Sigmoid(_)))
                && lookup(WeightKind::SharedRouter)?.is_trellis())
            || latent.is_some_and(|(d, u)| d.is_trellis() || u.is_trellis()))
    {
        return Err(PlanError::Unsupported(
            "rotated trellis MoE router or latent weight is unsupported",
        ));
    }
    let tail = super::tail(output, &lookup)?;
    Ok(GeneralRoutedBinding {
        shape,
        norm,
        plain_input,
        router_norm: if shape.router_norm {
            lookup(WeightKind::RouterInputNorm)?
        } else {
            shortcut_norm.unwrap_or(norm)
        },
        router,
        expert_gate,
        expert_up,
        expert_down: expert_down.element,
        latent,
        latent_norm,
        shortcut_norm,
        shared,
        shared_input_basis,
        shared_output_norm,
        expert_output_norm,
        tail,
        activation,
        scales,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::fixtures::descriptor;
    use magnitude_family_contracts::Router;

    /// DeepSeek V4.1 Flash's routed feed-forward (engine map §7): sqrt-softplus
    /// scores ranked with a selection bias, weights over sum + 1e-20 scaled by
    /// 1.5, 384 SiLU-gated experts clamped at 10 of which 6 are selected, and
    /// one ungated shared expert clamped the same.
    fn deepseek41() -> RoutedFfn {
        const HIDDEN: u64 = 5120;
        const EXPERTS: u64 = 384;
        const FEATURES: u64 = 2304;
        let silu = |gate, up| FeedForwardUp::Gated {
            activation: ActivationFunction::Silu,
            limit: Some(GluLimit::new(10.0).unwrap()),
            gate,
            up,
        };
        RoutedFfn {
            experts: EXPERTS,
            selected: 6,
            intermediate: FEATURES,
            router: Router {
                weight: descriptor("ffn_gate_inp", &[EXPERTS, HIDDEN]),
                input: RouterInput::Operator,
                score: ScoreFunction::SqrtSoftplus,
                selection: ExpertSelection::TopK {
                    bias: Some(descriptor("exp_probs_b", &[EXPERTS])),
                    bias_space: RouterBiasSpace::Score,
                },
                media_bias: None,
                normalization: RouteNormalization::SumPlusEpsilon(1e-20),
                scale: 1.5,
            },
            expert_up: silu(
                descriptor("ffn_gate_exps", &[EXPERTS, FEATURES, HIDDEN]),
                descriptor("ffn_up_exps", &[EXPERTS, FEATURES, HIDDEN]),
            ),
            expert_down: descriptor("ffn_down_exps", &[EXPERTS, HIDDEN, FEATURES]),
            expert_scale: None,
            expert_output_norm: None,
            input_basis: None,
            latent: None,
            routed_input: None,
            shared: Some(SharedExpert {
                intermediate: FEATURES,
                up: silu(
                    descriptor("ffn_gate_shexp", &[FEATURES, HIDDEN]),
                    descriptor("ffn_up_shexp", &[FEATURES, HIDDEN]),
                ),
                down: descriptor("ffn_down_shexp", &[HIDDEN, FEATURES]),
                gate: SharedExpertGate::None,
                output_norm: None,
                input_basis: None,
            }),
        }
    }

    /// A general router's media-row bias is admitted both with and without
    /// vision (active when vision is attached, ignored otherwise).
    #[test]
    fn a_media_row_bias_is_admitted_on_general_routers() {
        let mut definition = crate::planning::fixtures::sinkhorn_fixture_definition(1);
        let decoder = &mut definition.decoder;
        assert_eq!(admit_media(decoder, true), Ok(()));
        let Operator::RoutedFfn(routed) = &mut decoder.blocks[0].sublayers[1].op else {
            panic!("the fixture's feed-forward is routed");
        };
        routed.router.media_bias = Some(descriptor("exp_probs_b_vl", &[routed.experts]));
        assert_eq!(admit_media(decoder, false), Ok(()));
        assert_eq!(admit_media(decoder, true), Ok(()));
    }

    #[test]
    fn sqrt_softplus_routing_takes_the_general_path() {
        let routed = deepseek41();
        assert!(!is_fused(&routed));
        let silu_gated = Expansion {
            gated: true,
            activation: 0,
            limit: Some(GluLimit::new(10.0).unwrap()),
        };
        assert_eq!(
            GeneralRoutedShape::of(5120, &routed).unwrap(),
            GeneralRoutedShape {
                hidden: 5120,
                experts: 384,
                local_experts: 384,
                selected: 6,
                intermediate: 2304,
                expert_hidden: 5120,
                latent: false,
                experts_expansion: silu_gated,
                shared: Some((2304, silu_gated)),
                shared_gate: false,
                score: 2,
                normalization: 2,
                normalization_epsilon: 1e-20_f32.to_bits(),
                scale: 1.5_f32.to_bits(),
                bias: true,
                media_bias: false,
                expert_scale: false,
                router_norm: false,
                shared_output_norm_epsilon: None,
                expert_output_norm_epsilon: None,
                latent_norm_epsilon: None,
                shortcut_norm_epsilon: None,
                input_basis: false,
            }
        );
    }
}
