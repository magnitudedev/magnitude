//! The general routed feed-forward graph (`operators::routed`): the shared
//! expert's dense feed-forward onto the residual as the `base`, selection,
//! an optional latent down projection, the experts (decode form up to
//! `VERIFY_ROWS` rows, grouped form beyond) summed onto the base, and an
//! optional latent up projection. Row tables, the selection bias a model
//! lacks and a latent sum's zero base are graph constants; a scale it lacks
//! is the absent operand. A split layer's front selects and projects down,
//! its experts are grouped in its back or its group's pass, and its back
//! forms the sum: the shared expert, the scatter and the latent up
//! projection run at the launch's own rows.

use seismic::LaunchEncoding;
use super::fused_graph::{TILE_ROWS, decodes};
use super::grouped::{ExpertsPass, Grouped};
use super::split::{Crossing, PassPorts, Split};
use super::streamed::{
    BankCombineEntry, BankForm, BankNumbers, BankRoute, LayerBank, DecodeReads, ResidentGateUp, ResidentUp, RouteLocals, RoutedStep, StepChoices, StepInputs,
    StreamedLayer,
};
use super::{GeneralRoutedForm, GeneralRoutedNumbers, SharedExpertNumbers};
use crate::operators::output::{CheckedPostNormEntries, PostNorm, PostNormShape, TailEntries, post_norm};
use crate::operators::scalar;
use seismic::Argument;
use crate::planning::{BankPart, RecordTensors};
use crate::programs::graph::facts::Numbers;
use crate::native::{
    DenseExpansionKernel, ExpertKernels, ExpertOutputNormKernels, GeneralRoutedKernels,
    GeneralRoutedSelectKernel, GeneralRoutedTailKernel, SharedGateKernels, SharedRhtKernels,
};
use crate::programs::graph::{GraphError, draft::GraphDraft};
use crate::programs::native_constants::GraphConstant;
use crate::programs::native_target_graph::{
    PlannedWeights, WeightPart, WeightPort, WeightScale, packed_weight, scaled_weight, weight, weight_port,
};
use crate::{GeneralRoutedBinding, GeneralRoutedShape, ModelLoadPlan, SublayerTail};
use magnitude_family_contracts::{WeightKind, WeightRole, WeightScope};
use magnitude_kernels::{
    block_fwht_256, dense_expand, dense_output, dense_up, gated_post_norm_residual, glu_rows,
    post_norm_residual, project_rows, project_segments, readout_features_rows, routed_down,
    routed_down_norm_combine, routed_down_project, routed_down_sited, routed_expert_norm,
    routed_experts, routed_experts_up, routed_gate_up, routed_group, routed_route,
    routed_route_streamed, routed_scatter, routed_select, routed_select_streamed, routed_up,
    scale_inject,
};
use seismic::{Dim, Element, NativeGraph, NativePort, WorkflowTensor};

/// What decides a general routed layer's graph beside its numbers: its
/// operator's form and how it reads its experts.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GeneralRoutedTopology<R = Argument<f64>> {
    pub form: GeneralRoutedForm<R>,
    pub post_norm: Option<PostNorm<R>>,
    pub bank: BankForm,
    pub chunk_div: u64,
}

impl<R> Numbers<R> for GeneralRoutedTopology<R> {
    type Of<E> = GeneralRoutedTopology<E>;
    fn map<E>(self, f: &mut impl FnMut(R) -> E) -> GeneralRoutedTopology<E> {
        GeneralRoutedTopology {
            form: self.form.map(&mut *f),
            post_norm: self.post_norm.map(|post_norm| post_norm.map(&mut *f)),
            bank: self.bank,
            chunk_div: self.chunk_div,
        }
    }
}

/// The numbers of a general routed layer: its operator's, and a streamed
/// layer's bank's.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct GeneralRoutedLayer<D = Dim> {
    pub shape: GeneralRoutedNumbers<D>,
    pub bank: Option<BankNumbers<D>>,
}

impl<D> Numbers<D> for GeneralRoutedLayer<D> {
    type Of<E> = GeneralRoutedLayer<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> GeneralRoutedLayer<E> {
        GeneralRoutedLayer { shape: self.shape.map(&mut *f), bank: self.bank.map(|bank| bank.map(&mut *f)) }
    }
}

/// The topology and numbers of the general routed layer of `scope` of
/// `shape`, whose graph reads its experts as `bank` does.
pub(crate) fn split<G: GraphDraft>(
    load: &ModelLoadPlan,
    scope: WeightScope,
    shape: &GeneralRoutedShape,
    input_basis: Option<magnitude_family_contracts::RoutedInputBasis>,
    post_norm: Option<PostNorm<f64>>,
    bank: &LayerBank<'_, '_, G>,
) -> Result<(GeneralRoutedTopology<f64>, GeneralRoutedLayer<u64>), GraphError> {
    if shape.input_basis != input_basis.is_some() {
        return Err(GraphError::from(
            "general routed split input_basis disagrees with GeneralRoutedShape",
        ));
    }
    let (form, numbers) = shape.split(input_basis);
    let (bank, bank_numbers) = super::streamed::split(load, scope, bank)?;
    Ok((
        GeneralRoutedTopology { form, post_norm, bank, chunk_div: load.pass_chunk_div() },
        GeneralRoutedLayer { shape: numbers, bank: bank_numbers },
    ))
}

/// The experts' expansion entries, each by row range.
pub(crate) enum ExpertEntries<'a, G: GraphDraft + 'a> {
    Gated {
        decode: G::Ranged<'a, routed_gate_up::Entry>,
        grouped: G::Ranged<'a, routed_experts::Entry>,
    },
    Plain {
        decode: G::Ranged<'a, routed_up::Entry>,
        grouped: G::Ranged<'a, routed_experts_up::Entry>,
    },
}

/// What the routed sum accumulates onto.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoutedSum {
    /// The residual: the sublayer's output is the next residual.
    Residual,
    /// Zeros: the output is a branch's own, which a tail combines
    /// (`moe_tail`).
    Branch,
}

/// What a [`general_routed`] graph emits: either a full `[M, H]` output summed
/// onto a [`RoutedSum`] (residual or zeros), or only the rank's local routed
/// partial sum `[M, latent_width]` F32 onto zeros before latent-width EP
/// AllReduce and [`general_routed_latent_finish`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RoutedTarget {
    Full(RoutedSum),
    LatentPartial,
}

/// Routing input source for [`general_routed`]: either the sublayer's own
/// `residual`, an unrouted pre-mixer `shortcut` tensor (`RoutedFfn.routed_input`),
/// or a pre-built unified decode front hoisted ahead of the block mixer.
#[derive(Default)]
pub(crate) enum RoutedInput<'b> {
    #[default]
    Residual,
    Shortcut(&'b WorkflowTensor),
    Prepared(Box<UnifiedDecodeFront>),
}

impl<'b> RoutedInput<'b> {
    pub(crate) fn from_shortcut(shortcut: Option<&'b WorkflowTensor>) -> Self {
        match shortcut {
            Some(tensor) => Self::Shortcut(tensor),
            None => Self::Residual,
        }
    }
}

/// Optional per-call inputs and hooks for [`general_routed`].
pub(crate) struct GeneralRoutedOptions<'a, 'b, G: GraphDraft + 'a> {
    /// Routing input source (residual, pre-mixer shortcut, or hoisted unified front).
    pub input: RoutedInput<'b>,
    /// Split stage (`Front` / `Combine`) for streamed expert banks.
    pub split: Option<Split<'b>>,
    /// Expert-parallel local ownership filter.
    pub owned: Option<super::OwnedExperts<'a, G>>,
    /// Optional router probe hook (capture / forced routes & scores).
    pub probe: Option<super::RoutedProbeHook>,
    /// Destination receiving constructed router probe ports.
    pub probe_out: Option<&'b mut Option<super::RoutedProbePorts>>,
    /// Optional per-row media mask (`[M]` I32) for `media_bias`.
    pub media_mask: Option<&'b WorkflowTensor>,
}

impl<'a, 'b, G: GraphDraft + 'a> Default for GeneralRoutedOptions<'a, 'b, G> {
    fn default() -> Self {
        Self {
            input: RoutedInput::Residual,
            split: None,
            owned: None,
            probe: None,
            probe_out: None,
            media_mask: None,
        }
    }
}

/// A dense expansion entry, by row range.
pub(crate) enum ExpansionEntry<'a, G: GraphDraft + 'a> {
    Gated(G::Ranged<'a, dense_expand::Entry>),
    Plain(G::Ranged<'a, dense_up::Entry>),
}

/// Per-expert output RMSNorm and its unsited decode split-down + fused norm-combine entries.
pub(crate) struct ExpertOutputNormEntries<'a, G: GraphDraft + 'a> {
    pub norm: G::Binding<'a, routed_expert_norm::Entry>,
    pub project: G::Ranged<'a, routed_down_project::Entry>,
    pub combine: G::Binding<'a, routed_down_norm_combine::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for ExpertOutputNormEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for ExpertOutputNormEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Routing/selection entry of a general routed feed-forward: `routed_select`
/// when normalized, or `routed_route` (`PT = 1, NM = 0`) when reading directly
/// from a normless HyperConnection mix site (`InputForm::PLAIN`).
pub(crate) enum GeneralRoutedSelectEntry<'a, G: GraphDraft + 'a> {
    Select(G::Binding<'a, routed_select::Entry>),
    PlainRoute(G::Binding<'a, routed_route::Entry>),
}

impl<'a, G: GraphDraft + 'a> Copy for GeneralRoutedSelectEntry<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for GeneralRoutedSelectEntry<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, G: GraphDraft + 'a> GeneralRoutedSelectEntry<'a, G> {
    fn is_plain(&self) -> bool {
        matches!(self, Self::PlainRoute(_))
    }

    fn local_routes(
        self,
        graph: &mut G,
        dimensions: &[(&'static str, Dim)],
    ) -> Result<NativePort, GraphError> {
        match self {
            Self::Select(entry) => graph.local_for(entry, "routes", dimensions),
            Self::PlainRoute(entry) => graph.local_for(entry, "routes", dimensions),
        }
    }

    fn local_weights(
        self,
        graph: &mut G,
        dimensions: &[(&'static str, Dim)],
    ) -> Result<NativePort, GraphError> {
        match self {
            Self::Select(entry) => graph.local_for(entry, "weights", dimensions),
            Self::PlainRoute(entry) => graph.local_for(entry, "scores", dimensions),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_probe(
        self,
        graph: &mut G,
        dimensions: &[(&'static str, Dim)],
        routes: &NativePort,
        weights: &NativePort,
        probe: Option<super::RoutedProbeHook>,
        probe_out: Option<&mut Option<super::RoutedProbePorts>>,
    ) -> Result<(WorkflowTensor, WorkflowTensor), GraphError> {
        match self {
            Self::Select(entry) => super::apply_routed_probe(
                graph, entry, dimensions, routes, weights, "weights", probe, probe_out,
            ),
            Self::PlainRoute(entry) => super::apply_routed_probe(
                graph, entry, dimensions, routes, weights, "scores", probe, probe_out,
            ),
        }
    }
}

/// Post-norm or gated post-norm tail entry applied to a general routed branch's F32 output.
pub(crate) enum GeneralRoutedTailEntry<'a, G: GraphDraft + 'a> {
    PostNorm(G::Binding<'a, post_norm_residual::Entry>),
    GatedPostNorm(G::Binding<'a, gated_post_norm_residual::Entry>),
}

impl<'a, G: GraphDraft + 'a> Copy for GeneralRoutedTailEntry<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for GeneralRoutedTailEntry<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Online `RHT256`/`WHT256` entries for a general routed layer's shared expert.
pub(crate) struct SharedRhtEntries<'a, G: GraphDraft + 'a> {
    pub basis: magnitude_family_contracts::InputBasis,
    pub rht_up: bool,
    pub rht_down: bool,
    pub pre_norm: G::Binding<'a, readout_features_rows::Entry>,
    pub gated_up: Option<(
        G::Ranged<'a, project_segments::Entry>,
        G::Binding<'a, glu_rows::Entry>,
    )>,
}

impl<'a, G: GraphDraft + 'a> Copy for SharedRhtEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for SharedRhtEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Sigmoid shared-expert gate entries when `routed_route` didn't compute it.
pub(crate) struct SharedGateEntries<'a, G: GraphDraft + 'a> {
    pub pre_norm: G::Binding<'a, readout_features_rows::Entry>,
    pub project: G::Ranged<'a, project_rows::Entry>,
    pub scale_inject: G::Binding<'a, scale_inject::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for SharedGateEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for SharedGateEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// A general routed layer's entries; each projection's by row range.
pub(crate) struct GeneralRoutedGraphEntries<'a, G: GraphDraft + 'a> {
    pub select: GeneralRoutedSelectEntry<'a, G>,
    pub experts: ExpertEntries<'a, G>,
    pub down: G::Ranged<'a, routed_down::Entry>,
    pub group: G::Binding<'a, routed_group::Entry>,
    pub scatter: G::Binding<'a, routed_scatter::Entry>,
    pub shared: Option<(ExpansionEntry<'a, G>, TailEntries<'a, G, dense_output::Entry>)>,
    pub latent: Option<(
        G::Ranged<'a, project_rows::Entry>,
        G::Ranged<'a, dense_output::Entry>,
    )>,
    pub latent_norm: Option<G::Binding<'a, readout_features_rows::Entry>>,
    pub expert_norm: Option<ExpertOutputNormEntries<'a, G>>,
    pub rht: Option<G::Binding<'a, block_fwht_256::Entry>>,
    pub shared_rht: Option<SharedRhtEntries<'a, G>>,
    pub shared_gate: Option<SharedGateEntries<'a, G>>,
    pub tail: Option<GeneralRoutedTailEntry<'a, G>>,
}

impl<'a, G: GraphDraft + 'a> Copy for GeneralRoutedGraphEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for GeneralRoutedGraphEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<'a, G: GraphDraft + 'a> Copy for ExpertEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for ExpertEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<'a, G: GraphDraft + 'a> Copy for ExpansionEntry<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for ExpansionEntry<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a> From<&'a GeneralRoutedKernels> for GeneralRoutedGraphEntries<'a, NativeGraph> {
    fn from(kernels: &'a GeneralRoutedKernels) -> Self {
        Self {
            select: match &kernels.select {
                GeneralRoutedSelectKernel::Select(kernel) => {
                    GeneralRoutedSelectEntry::Select(kernel)
                }
                GeneralRoutedSelectKernel::PlainRoute(kernel) => {
                    GeneralRoutedSelectEntry::PlainRoute(kernel)
                }
            },
            experts: match &kernels.experts {
                ExpertKernels::Gated { decode, grouped } => {
                    ExpertEntries::Gated { decode, grouped }
                }
                ExpertKernels::Plain { decode, grouped } => {
                    ExpertEntries::Plain { decode, grouped }
                }
            },
            down: &kernels.down,
            group: &kernels.group,
            scatter: &kernels.scatter,
            shared: kernels.shared.as_ref().map(|(expansion, output)| {
                (
                    match expansion {
                        DenseExpansionKernel::Gated(kernel) => ExpansionEntry::Gated(kernel),
                        DenseExpansionKernel::Plain(kernel) => ExpansionEntry::Plain(kernel),
                    },
                    output.into(),
                )
            }),
            latent: kernels.latent.as_ref().map(|(down, up)| (down, up)),
            latent_norm: kernels.latent_norm.as_ref(),
            expert_norm: kernels.expert_norm.as_ref().map(
                |ExpertOutputNormKernels { norm, project, combine }| ExpertOutputNormEntries {
                    norm,
                    project,
                    combine,
                },
            ),
            rht: kernels.rht.as_ref(),
            shared_rht: kernels.shared_rht.as_ref().map(
                |SharedRhtKernels {
                     basis,
                     rht_up,
                     rht_down,
                     pre_norm,
                     gated_up,
                 }| SharedRhtEntries {
                    basis: *basis,
                    rht_up: *rht_up,
                    rht_down: *rht_down,
                    pre_norm,
                    gated_up: gated_up.as_ref().map(|(p, g)| (p, g)),
                },
            ),
            shared_gate: kernels.shared_gate.as_ref().map(
                |SharedGateKernels {
                     pre_norm,
                     project,
                     scale_inject,
                 }| SharedGateEntries {
                    pre_norm,
                    project,
                    scale_inject,
                },
            ),
            tail: kernels.tail.as_ref().map(|tail| match tail {
                GeneralRoutedTailKernel::PostNorm(kernel) => GeneralRoutedTailEntry::PostNorm(kernel),
                GeneralRoutedTailKernel::GatedPostNorm(kernel) => {
                    GeneralRoutedTailEntry::GatedPostNorm(kernel)
                }
            }),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CheckedGeneralRoutedTail {
    PostNorm([(&'static str, Element); 1]),
    GatedPostNorm([(&'static str, Element); 2]),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CheckedGeneralRoutedSelect {
    Select([(&'static str, Element); 4]),
    PlainRoute([(&'static str, Element); 4]),
}

/// Entry element assignments from the program binding.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedGeneralRoutedEntries {
    select: CheckedGeneralRoutedSelect,
    gate_up: [(&'static str, Element); 3],
    up: [(&'static str, Element); 2],
    experts: [(&'static str, Element); 4],
    experts_up: [(&'static str, Element); 3],
    down: [(&'static str, Element); 3],
    group: [(&'static str, Element); 0],
    scatter: [(&'static str, Element); 2],
    shared_expand: [(&'static str, Element); 4],
    shared_up: [(&'static str, Element); 3],
    shared_output: [(&'static str, Element); 2],
    shared_output_norm: Option<CheckedPostNormEntries>,
    latent_down: [(&'static str, Element); 3],
    latent_up: [(&'static str, Element); 2],
    latent_norm: Option<[(&'static str, Element); 2]>,
    expert_norm: Option<(
        [(&'static str, Element); 2],
        [(&'static str, Element); 2],
        [(&'static str, Element); 3],
    )>,
    rht: Option<[(&'static str, Element); 1]>,
    shared_rht: Option<(
        magnitude_family_contracts::InputBasis,
        bool,
        bool,
        [(&'static str, Element); 2],
        Option<([(&'static str, Element); 6], [(&'static str, Element); 1])>,
    )>,
    shared_gate: Option<(
        [(&'static str, Element); 2],
        [(&'static str, Element); 3],
        [(&'static str, Element); 0],
    )>,
    tail: Option<CheckedGeneralRoutedTail>,
    binding: GeneralRoutedBinding,
}

/// The element the routed sum publishes in: activations for a latent sum
/// without post-sum RMSNorm that feeds the latent up projection directly,
/// else F32 (either for post-sum latent RMSNorm or onto the residual).
pub(crate) fn sum_element(binding: &GeneralRoutedBinding) -> Element {
    if binding.shape.latent && binding.latent_norm.is_none() {
        binding.activation
    } else {
        Element::f32()
    }
}

impl CheckedGeneralRoutedEntries {
    pub(crate) fn new(binding: GeneralRoutedBinding) -> Self {
        let a = binding.activation;
        // An absent weight's element is never read: its entry is not built.
        let gate = binding.expert_gate.unwrap_or(binding.expert_up);
        let (shared_gate, shared_up, shared_down) = binding
            .shared
            .map(|(gate, up, down)| (gate.unwrap_or(up), up, down))
            .unwrap_or((a, a, a));
        let (latent_down, latent_up) = binding.latent.unwrap_or((a, a));
        Self {
            select: if binding.plain_input {
                CheckedGeneralRoutedSelect::PlainRoute([
                    ("NW", Element::f32()),
                    ("RW", binding.router),
                    ("SRW", Element::f32()),
                    ("A", a),
                ])
            } else {
                CheckedGeneralRoutedSelect::Select([
                    ("NW", binding.shortcut_norm.unwrap_or(binding.norm)),
                    ("RNW", binding.router_norm),
                    ("RW", binding.router),
                    ("A", a),
                ])
            },
            gate_up: [("EGW", gate), ("EUW", binding.expert_up), ("A", a)],
            up: [("EUW", binding.expert_up), ("A", a)],
            experts: [
                ("EGW", gate),
                ("EUW", binding.expert_up),
                ("EDW", binding.expert_down),
                ("A", a),
            ],
            experts_up: [
                ("EUW", binding.expert_up),
                ("EDW", binding.expert_down),
                ("A", a),
            ],
            down: [
                ("EDW", binding.expert_down),
                ("A", a),
                ("R", sum_element(&binding)),
            ],
            group: [],
            scatter: [("A", a), ("R", sum_element(&binding))],
            shared_expand: [
                ("NW", binding.norm),
                ("GW", shared_gate),
                ("UW", shared_up),
                ("A", a),
            ],
            shared_up: [("NW", binding.norm), ("UW", shared_up), ("A", a)],
            shared_output: [("DW", shared_down), ("A", a)],
            shared_output_norm: binding
                .shared_output_norm
                .map(|norm| CheckedPostNormEntries::new(shared_down, a, norm)),
            latent_down: [("A", a), ("W", latent_down), ("Y", a)],
            latent_up: [("DW", latent_up), ("A", a)],
            latent_norm: binding.latent_norm.map(|norm| [("NW", norm), ("A", a)]),
            expert_norm: binding.expert_output_norm.map(|norm| {
                (
                    [("A", a), ("NW", norm)],
                    [("EDW", binding.expert_down), ("A", a)],
                    [("A", a), ("NW", norm), ("R", sum_element(&binding))],
                )
            }),
            rht: (binding.shape.input_basis || binding.shared_uses_rht()).then_some([("A", a)]),
            shared_rht: binding
                .shared_input_basis
                .filter(|_| binding.shared_uses_rht())
                .map(|basis| {
                    let rht_up = binding.shared_rht_up();
                    let rht_down = binding.shared_rht_down();
                    let nw = if binding.plain_input {
                        Element::f32()
                    } else {
                        binding.norm
                    };
                    let gated_up = (rht_up
                        && binding.shape.shared.is_some_and(|(_, exp)| exp.gated))
                    .then_some((
                        [
                            ("A", a),
                            ("W0", shared_gate),
                            ("W1", shared_up),
                            ("W2", shared_gate),
                            ("W3", shared_gate),
                            ("Y", a),
                        ],
                        [("A", a)],
                    ));
                    (basis, rht_up, rht_down, [("NW", nw), ("A", a)], gated_up)
                }),
            shared_gate: binding.shape.shared_gate.then(|| {
                let nw = if binding.plain_input {
                    Element::f32()
                } else {
                    binding.norm
                };
                (
                    [("NW", nw), ("A", a)],
                    [("A", a), ("W", Element::f32()), ("Y", Element::f32())],
                    [],
                )
            }),
            tail: match binding.tail {
                SublayerTail::Residual => None,
                SublayerTail::PostNorm { norm, .. } => {
                    Some(CheckedGeneralRoutedTail::PostNorm([("NW", norm)]))
                }
                SublayerTail::GatedPostNorm { norm, gate } => Some(
                    CheckedGeneralRoutedTail::GatedPostNorm([("NW", norm), ("GW", gate)]),
                ),
            },
            binding,
        }
    }

    pub(crate) fn entries<G: crate::programs::graph::draft::ElementBoundDraft>(
        &self,
    ) -> GeneralRoutedGraphEntries<'_, G> {
        let shape = self.binding.shape;
        GeneralRoutedGraphEntries {
            select: match &self.select {
                CheckedGeneralRoutedSelect::Select(els) => {
                    GeneralRoutedSelectEntry::Select(G::bind(els))
                }
                CheckedGeneralRoutedSelect::PlainRoute(els) => {
                    GeneralRoutedSelectEntry::PlainRoute(G::bind(els))
                }
            },
            experts: if shape.experts_expansion.gated {
                ExpertEntries::Gated {
                    decode: G::bind_ranged(&self.gate_up),
                    grouped: G::bind_ranged(&self.experts),
                }
            } else {
                ExpertEntries::Plain {
                    decode: G::bind_ranged(&self.up),
                    grouped: G::bind_ranged(&self.experts_up),
                }
            },
            down: G::bind_ranged(&self.down),
            group: G::bind(&self.group),
            scatter: G::bind(&self.scatter),
            shared: shape.shared.map(|(_, expansion)| {
                (
                    if expansion.gated {
                        ExpansionEntry::Gated(G::bind_ranged(&self.shared_expand[..]))
                    } else {
                        ExpansionEntry::Plain(G::bind_ranged(&self.shared_up[..]))
                    },
                    match &self.shared_output_norm {
                        None => TailEntries::Residual(G::bind_ranged(&self.shared_output[..])),
                        Some(post_norm) => TailEntries::PostNorm(post_norm.entries()),
                    },
                )
            }),
            latent: shape
                .latent
                .then_some((G::bind_ranged(&self.latent_down[..]), G::bind_ranged(&self.latent_up[..]))),
            latent_norm: self.latent_norm.as_ref().map(|norm| G::bind(&norm[..])),
            expert_norm: self.expert_norm.as_ref().map(|(norm, project, combine)| {
                ExpertOutputNormEntries {
                    norm: G::bind(&norm[..]),
                    project: G::bind_ranged(&project[..]),
                    combine: G::bind(&combine[..]),
                }
            }),
            rht: self.rht.as_ref().map(|rht| G::bind(&rht[..])),
            shared_rht: self.shared_rht.as_ref().map(
                |(basis, rht_up, rht_down, pre_norm, gated_up)| SharedRhtEntries {
                    basis: *basis,
                    rht_up: *rht_up,
                    rht_down: *rht_down,
                    pre_norm: G::bind(&pre_norm[..]),
                    gated_up: gated_up
                        .as_ref()
                        .map(|(p, g)| (G::bind_ranged(&p[..]), G::bind(&g[..]))),
                },
            ),
            shared_gate: self.shared_gate.as_ref().map(|(pre_norm, project, si)| {
                SharedGateEntries {
                    pre_norm: G::bind(&pre_norm[..]),
                    project: G::bind_ranged(&project[..]),
                    scale_inject: G::bind(&si[..]),
                }
            }),
            tail: self.tail.as_ref().map(|tail| match tail {
                CheckedGeneralRoutedTail::PostNorm(norm) => {
                    GeneralRoutedTailEntry::PostNorm(G::bind(&norm[..]))
                }
                CheckedGeneralRoutedTail::GatedPostNorm(norm) => {
                    GeneralRoutedTailEntry::GatedPostNorm(G::bind(&norm[..]))
                }
            }),
        }
    }
}

/// A general layer's selection weights: its input norm, its router's
/// (the input norm where it has none of its own), its router, its
/// selection bias (zeros where it has none), and the combine's per-expert
/// scales (ES), the stored output scales or the down weight's second-level
/// scales (plan admission refuses both at once), else absent.
struct Selection {
    norm: WorkflowTensor,
    router_norm: WorkflowTensor,
    router: WorkflowTensor,
    bias: Option<WorkflowTensor>,
    media: Option<(WorkflowTensor, WorkflowTensor)>,
    media_bias_extent: Dim,
    expert_scale: WeightScale,
}

impl Selection {
    #[allow(clippy::too_many_arguments)]
    fn of<G: GraphDraft>(
        graph: &mut G,
        planned: &(impl PlannedWeights + ?Sized),
        scope: WeightScope,
        weights: &mut Vec<(WeightPort, NativePort)>,
        constants: &mut Vec<GraphConstant>,
        form: &GeneralRoutedForm,
        shape: &GeneralRoutedNumbers,
        plain_input: bool,
        media_mask: Option<&WorkflowTensor>,
    ) -> Result<Self, GraphError> {
        let mut weight = |graph: &mut G, kind| weight(graph, planned, scope, kind, weights);
        let (norm, router_norm) = if plain_input {
            let empty_norm = GraphConstant::f32_filled(graph, &[Dim::from(0u64)], 0.0)?;
            let norm_t = empty_norm.port().tensor().clone();
            constants.push(empty_norm);
            let shared_t = if form.shared_gate {
                weight(graph, WeightKind::SharedRouter)?
            } else {
                let zero_shared_router =
                    GraphConstant::f32_filled(graph, std::slice::from_ref(&shape.hidden), 0.0)?;
                let t = zero_shared_router.port().tensor().clone();
                constants.push(zero_shared_router);
                t
            };
            (norm_t, shared_t)
        } else {
            let norm_kind = if form.shortcut_norm.is_some() {
                WeightKind::ShortcutInputNorm
            } else {
                WeightKind::InputNorm
            };
            let norm = weight(graph, norm_kind)?;
            let router_norm = match form.router_norm {
                true => weight(graph, WeightKind::RouterInputNorm)?,
                false => norm.clone(),
            };
            (norm, router_norm)
        };
        let router = weight(graph, WeightKind::Router)?;
        let bias = if plain_input {
            None
        } else {
            Some(match form.bias {
                true => weight(graph, WeightKind::RouterSelectionBias)?,
                false => {
                    let constant =
                        GraphConstant::f32_filled(graph, std::slice::from_ref(&shape.experts), 0.0)?;
                    let tensor = constant.port().tensor().clone();
                    constants.push(constant);
                    tensor
                }
            })
        };
        let (media, media_bias_extent) = if plain_input {
            (None, Dim::from(0u64))
        } else if form.media_bias {
            let media_bias = weight(graph, WeightKind::RouterMediaSelectionBias)?;
            let media_mask = media_mask
                .cloned()
                .ok_or("general routed media_bias requires a media_mask port")?;
            (Some((media_bias, media_mask)), Dim::from(1u64))
        } else {
            (
                Some((
                    GraphConstant::empty_of(graph, Element::f32(), &[0], constants)?,
                    GraphConstant::empty_of(graph, Element::i32(), &[0], constants)?,
                )),
                Dim::from(0u64),
            )
        };
        let stored = form
            .expert_scale
            .then(|| weight(graph, WeightKind::ExpertScale))
            .transpose()?;
        let role = WeightRole { scope, kind: WeightKind::ExpertDown };
        let down = WeightScale::down_for_route(graph, planned, role, weights, constants)?;
        Ok(Self {
            norm,
            router_norm,
            router,
            bias,
            media,
            media_bias_extent,
            expert_scale: WeightScale {
                extent: shape.expert_scale_extent(form, down.extent),
                rows: Dim::from(0),
                tensor: stored.unwrap_or(down.tensor),
            },
        })
    }

    /// The selection's dimensions over `rows` rows.
    fn dimensions(&self, shape: &GeneralRoutedNumbers, rows: &Dim) -> Vec<(&'static str, Dim)> {
        [
            shape.select_dimensions(rows).as_slice(),
            &[
                ("ES", self.expert_scale.extent.clone()),
                ("MB", self.media_bias_extent.clone()),
            ],
        ]
        .concat()
    }

    /// The selection's dimensions over `rows` rows for `routed_route` (`PT = 1, NM = 0`).
    fn plain_route_dimensions(
        &self,
        shape: &GeneralRoutedNumbers,
        rows: &Dim,
    ) -> Vec<(&'static str, Dim)> {
        [
            shape.select_dimensions(rows).as_slice(),
            &[
                ("PT", Dim::from(1u64)),
                ("NM", Dim::from(0u64)),
                ("ES", self.expert_scale.extent.clone()),
            ],
        ]
        .concat()
    }

    /// The selection of `residual`'s rows into `routes` and their `weights`:
    /// the normalized rows and (on `PlainRoute` with `form.shared_gate`) the
    /// sigmoid shared-expert gate coefficients `[M] f32`.
    #[allow(clippy::too_many_arguments)]
    fn select<'a, G: GraphDraft + 'a>(
        &self,
        graph: &mut G,
        entry: GeneralRoutedSelectEntry<'a, G>,
        residual: &WorkflowTensor,
        [routes, weights]: [&mut NativePort; 2],
        form: &GeneralRoutedForm,
        shape: &GeneralRoutedNumbers,
        rows: &Dim,
        epsilon: Argument<f32>,
    ) -> Result<(WorkflowTensor, Option<WorkflowTensor>), GraphError> {
        match entry {
            GeneralRoutedSelectEntry::Select(entry) => {
                let bias = self
                    .bias
                    .as_ref()
                    .ok_or("routed_select requires selection bias")?;
                let (media_bias, media_mask) = self
                    .media
                    .as_ref()
                    .ok_or("routed_select requires media bias/mask ports")?;
                Ok((
                    graph
                        .enqueue(
                            entry,
                            &self.dimensions(shape, rows),
                            routed_select::WorkflowArgs {
                                residual: residual.into(),
                                norm: (&self.norm).into(),
                                router_norm: (&self.router_norm).into(),
                                router: (&self.router).into(),
                                bias: bias.into(),
                                media_bias: media_bias.into(),
                                media_mask: media_mask.into(),
                                expert_scale: (&self.expert_scale.tensor).into(),
                                routes: routes.tensor_mut().into(),
                                weights: weights.tensor_mut().into(),
                                epsilon,
                                score: scalar(&shape.score, "a route's score code")?,
                                normalization: scalar(
                                    &shape.normalization,
                                    "a route's normalization code",
                                )?,
                                normalization_epsilon: form.normalization_epsilon.f32(),
                                scale: form.scale.f32(),
                            },
                        )?
                        .value,
                    None,
                ))
            }
            GeneralRoutedSelectEntry::PlainRoute(entry) => {
                let normalize = Argument::from(i32::from(shape.normalization.pin() != 0));
                let routed = graph.enqueue(
                    entry,
                    &self.plain_route_dimensions(shape, rows),
                    routed_route::WorkflowArgs {
                        residual: residual.into(),
                        norm: (&self.norm).into(),
                        router: (&self.router).into(),
                        shared_router: (&self.router_norm).into(),
                        routes: routes.tensor_mut().into(),
                        scores: weights.tensor_mut().into(),
                        eps: epsilon,
                        normalize,
                        expert_scale: (&self.expert_scale.tensor).into(),
                    },
                )?;
                Ok((routed.r0, form.shared_gate.then_some(routed.r1)))
            }
        }
    }
}

/// A general layer's stacked expert weights (a streamed layer's are its
/// bank group's records, which its fills write, or in its resident form its
/// home records among them) and the per-expert scales
/// of their expansions, absent where they have none. Up-only experts have
/// no gate, nor its scale.
struct ExpertStacks {
    gate: Option<(NativePort, WeightScale)>,
    up: NativePort,
    down: NativePort,
    up_scale: WeightScale,
    down_scale: WeightScale,
    /// Per-expert output RMSNorm weight (`[experts, expert_hidden]`), always
    /// resident in Tier 0 when `RoutedFfn::expert_output_norm` is present.
    output_norm: Option<WorkflowTensor>,
}

impl ExpertStacks {
    /// The layer's stacks, each its `part` of the planned stack
    /// (`LayerBank::stacks`), and their scales.
    fn of<G: GraphDraft>(
        graph: &mut G,
        planned: &(impl PlannedWeights + ?Sized),
        scope: WeightScope,
        weights: &mut Vec<(WeightPort, NativePort)>,
        constants: &mut Vec<GraphConstant>,
        form: &GeneralRoutedForm,
        part: WeightPart,
    ) -> Result<Self, GraphError> {
        let role = |kind| WeightRole { scope, kind };
        let stack = |graph: &mut G, weights: &mut Vec<(WeightPort, NativePort)>, kind| {
            weight_port(graph, planned, role(kind), part, weights)
        };
        let gate = match form.experts_expansion.gated {
            true => Some((
                stack(graph, weights, WeightKind::ExpertGate)?,
                WeightScale::per_expert(graph, planned, role(WeightKind::ExpertGate), weights, constants)?,
            )),
            false => None,
        };
        let up = stack(graph, weights, WeightKind::ExpertUp)?;
        let down = stack(graph, weights, WeightKind::ExpertDown)?;
        let up_scale = WeightScale::per_expert(graph, planned, role(WeightKind::ExpertUp), weights, constants)?;
        let down_scale = WeightScale::down_for_epilogue(graph, planned, role(WeightKind::ExpertDown), weights, constants)?;
        let output_norm = form
            .expert_output_norm
            .is_some()
            .then(|| weight(graph, planned, scope, WeightKind::ExpertOutputNorm, weights))
            .transpose()?;
        Ok(Self { gate, up, down, up_scale, down_scale, output_norm })
    }

    /// The stacks' tensors.
    fn tensors(&self) -> RecordTensors<WorkflowTensor> {
        RecordTensors { gate: self.gate.as_ref().map(|(gate, _)| gate), up: &self.up, down: &self.down }
            .map(|_, port| port.tensor().clone())
    }

    /// The stacks' ports.
    fn records(&mut self) -> RecordTensors<&mut NativePort> {
        RecordTensors { gate: self.gate.as_mut().map(|(gate, _)| gate), up: &mut self.up, down: &mut self.down }
    }
}

/// What the experts act on of the `normalized` rows: a latent operator's
/// projection of them down into the latent width, else the rows.
#[allow(clippy::too_many_arguments)]
fn expert_input<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: Option<G::Ranged<'a, project_rows::Entry>>,
    planned: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    normalized: WorkflowTensor,
    rows: &Dim,
    form: &GeneralRoutedForm,
    shape: &GeneralRoutedNumbers,
) -> Result<WorkflowTensor, GraphError> {
    let entry = match (entry, form.latent) {
        (Some(entry), true) => entry,
        (None, false) => return Ok(normalized),
        _ => return Err("latent entries disagree with its weights".into()),
    };
    let down = packed_weight(graph, planned, scope, WeightKind::LatentDown, weights, constants)?;
    let no_rht = GraphConstant::empty_of(graph, Element::i32(), &[0, 0u64], constants)?;
    Ok(graph
        .enqueue(
            G::pick(entry, rows),
            &[
                ("M", rows.clone()),
                ("G", Dim::from(1)),
                ("K", shape.hidden.clone()),
                ("N", shape.expert_hidden.clone()),
                ("WS", down.operands.scale.extent.clone()),
                ("WB", down.operands.bound.extent.clone()),
                ("RHT", Dim::from(0u64)),
            ],
            project_rows::WorkflowArgs {
                source: (&normalized).into(),
                weight: (&down.weight).into(),
                weight_scale: (&down.operands.scale.tensor).into(),
                weight_bound: (&down.operands.bound.tensor).into(),
                rht: (&no_rht).into(),
            },
        )?
        .value)
}

/// Shared-expert execution context supplied to [`SumBase::of_base`] / [`SumBase::of`].
struct SharedContext<'a, 't, G: GraphDraft + 'a> {
    plain_input: bool,
    normalized: Option<&'t WorkflowTensor>,
    rotated_up: Option<&'t WorkflowTensor>,
    shared_coeff: Option<&'t WorkflowTensor>,
    rht: Option<G::Binding<'a, block_fwht_256::Entry>>,
    shared_rht: Option<SharedRhtEntries<'a, G>>,
    shared_gate: Option<SharedGateEntries<'a, G>>,
}

/// A routed sum's base over `rows` rows: the shared expert's output onto
/// the root (the residual, or a branch's zeros), and what the experts sum
/// onto: the base, or a latent operator's zeros in the latent width, whose
/// sum the latent up projection adds to the base (`finish`). The dense
/// projections' row table is a graph port only where one reads it (an
/// unread port is unbound).
struct SumBase {
    base: Option<WorkflowTensor>,
    onto: WorkflowTensor,
    row_table: Option<WorkflowTensor>,
    latent: bool,
}

impl SumBase {
    /// Compute only the base (`residual` or zeros, plus any shared expert),
    /// pushing every `GraphConstant` into `constants` immediately so no port
    /// can ever be dropped unbound. Used directly by `DecodeHits` (which never
    /// allocates `latent_zeros`) and by [`Self::of`].
    #[allow(clippy::too_many_arguments)]
    fn of_base<'a, G: GraphDraft + 'a>(
        graph: &mut G,
        shared: Option<(ExpansionEntry<'a, G>, TailEntries<'a, G, dense_output::Entry>)>,
        ctx: SharedContext<'a, '_, G>,
        planned: &(impl PlannedWeights + ?Sized),
        scope: WeightScope,
        weights: &mut Vec<(WeightPort, NativePort)>,
        constants: &mut Vec<GraphConstant>,
        residual: Option<&WorkflowTensor>,
        sum: RoutedSum,
        rows: &Dim,
        form: &GeneralRoutedForm,
        shape: &GeneralRoutedNumbers,
        epsilon: Argument<f32>,
        norm: Option<WorkflowTensor>,
        need_latent_table: bool,
    ) -> Result<(WorkflowTensor, Option<WorkflowTensor>), GraphError> {
        let row_table = if form.shared.is_some() || need_latent_table {
            let table = GraphConstant::row_identity(graph, rows, Some("M"))?;
            let tensor = table.port().tensor().clone();
            constants.push(table);
            Some(tensor)
        } else {
            None
        };
        let root = match sum {
            RoutedSum::Residual => residual
                .ok_or("a routed sum onto residual reads no residual")?
                .clone(),
            RoutedSum::Branch => {
                let zeros = GraphConstant::row_zeros(graph, Element::f32(), rows, &shape.hidden, Some("M"))?;
                let tensor = zeros.port().tensor().clone();
                constants.push(zeros);
                tensor
            }
        };
        let base = match (shared, form.shared, &shape.shared) {
            (Some((expansion, output)), Some(shared_form), Some(SharedExpertNumbers { features, activation })) => {
                let activation = scalar(activation, "a shared expert's activation code")?;
                let mut unrot_a: Option<WorkflowTensor> = ctx
                    .normalized
                    .filter(|_| form.shortcut_norm.is_none())
                    .cloned();
                let needs_dense_input = !(ctx
                    .shared_rht
                    .is_some_and(|r| r.rht_up && r.gated_up.is_some()));
                let norm = if unrot_a.is_none() || needs_dense_input {
                    Some(match norm {
                        Some(norm) => norm,
                        None if ctx.plain_input => {
                            GraphConstant::absent(graph, constants)?.tensor().clone()
                        }
                        None => weight(graph, planned, scope, WeightKind::InputNorm, weights)?,
                    })
                } else {
                    None
                };
                let nm_dim = if ctx.plain_input {
                    Dim::from(0u64)
                } else {
                    shape.hidden.clone()
                };
                let table = row_table.as_ref().ok_or("general routed row table is absent")?.clone();
                let dimensions =
                    [("M", rows.clone()), ("O", rows.clone()), ("H", shape.hidden.clone()), ("F", features.clone())];
                let mut ensure_unrot_a = |graph: &mut G,
                                          pre_norm: G::Binding<'a, readout_features_rows::Entry>|
                 -> Result<WorkflowTensor, GraphError> {
                    if let Some(a) = &unrot_a {
                        return Ok(a.clone());
                    }
                    let residual = residual.ok_or("a shared expert reads no residual")?;
                    let norm = norm.as_ref().ok_or("a shared expert reads no input norm")?;
                    let residual_3d =
                        residual.reshape(&[rows.clone(), Dim::from(1u64), shape.hidden.clone()]);
                    let normed = graph
                        .enqueue(
                            pre_norm,
                            &[
                                ("M", rows.clone()),
                                ("O", rows.clone()),
                                ("D", shape.hidden.clone()),
                                ("PT", Dim::from(1u64)),
                                ("NM", nm_dim.clone()),
                            ],
                            readout_features_rows::WorkflowArgs {
                                hidden: (&residual_3d).into(),
                                norm: norm.into(),
                                out_rows: (&table).into(),
                                epsilon,
                            },
                        )?
                        .value;
                    unrot_a = Some(normed.clone());
                    Ok(normed)
                };
                let product = if let Some(srht) = ctx.shared_rht.filter(|r| r.rht_up) {
                    let (seg_entry, glu_entry) = srht
                        .gated_up
                        .ok_or("shared_rht rht_up requires gated expansion")?;
                    let can_reuse_rot = form.input_basis
                        && form.shortcut_norm.is_none()
                        && matches!(
                            srht.basis,
                            magnitude_family_contracts::InputBasis::Rht256 { seed }
                                if seed == magnitude_kernels::constants::RHT_FIXED_SEED as u64
                        )
                        && shape.rht_seed.pin()
                            == magnitude_kernels::constants::RHT_FIXED_SEED;
                    let src_up = if let Some(rot) = ctx.rotated_up.filter(|_| can_reuse_rot) {
                        rot.clone()
                    } else {
                        let rht_entry =
                            ctx.rht.ok_or("shared_rht rht_up missing block_fwht_256 entry")?;
                        let a = ensure_unrot_a(graph, srht.pre_norm)?;
                        let (seed, layer, role) = srht.basis.dense_fwht_args();
                        apply_rht_2d(
                            graph,
                            rht_entry,
                            &a,
                            rows,
                            &shape.hidden,
                            seed.into(),
                            layer.into(),
                            role,
                        )?
                    };
                    let gate = packed_weight(graph, planned, scope, WeightKind::SharedGate, weights, constants)?;
                    let up = packed_weight(graph, planned, scope, WeightKind::SharedUp, weights, constants)?;
                    let empty_w = gate.weight.slice_leading(0, 0);
                    let absent = GraphConstant::absent(graph, constants)?.tensor().clone();
                    let proj = graph.enqueue(
                        G::pick(seg_entry, rows),
                        &[
                            ("M", rows.clone()),
                            ("K", shape.hidden.clone()),
                            ("N0", features.clone()),
                            ("N1", features.clone()),
                            ("N2", Dim::from(0)),
                            ("N3", Dim::from(0)),
                            ("WS0", gate.operands.scale.extent.clone()),
                            ("WS1", up.operands.scale.extent.clone()),
                            ("WS2", Dim::from(0)),
                            ("WS3", Dim::from(0)),
                            ("WB0", gate.operands.bound.extent.clone()),
                            ("WB1", up.operands.bound.extent.clone()),
                            ("WB2", Dim::from(0)),
                            ("WB3", Dim::from(0)),
                        ],
                        project_segments::WorkflowArgs {
                            source: (&src_up).into(),
                            w0: (&gate.weight).into(),
                            w1: (&up.weight).into(),
                            w2: (&empty_w).into(),
                            w3: (&empty_w).into(),
                            w0_scale: (&gate.operands.scale.tensor).into(),
                            w1_scale: (&up.operands.scale.tensor).into(),
                            w2_scale: (&absent).into(),
                            w3_scale: (&absent).into(),
                            w0_bound: (&gate.operands.bound.tensor).into(),
                            w1_bound: (&up.operands.bound.tensor).into(),
                            w2_bound: (&absent).into(),
                            w3_bound: (&absent).into(),
                        },
                    )?;
                    graph
                        .enqueue(
                            glu_entry,
                            &[("M", rows.clone()), ("F", features.clone())],
                            glu_rows::WorkflowArgs {
                                gate: (&proj.r0).into(),
                                up: (&proj.r1).into(),
                                activation,
                                limit: crate::operators::glu_limit_f32(shared_form.limit).into(),
                            },
                        )?
                        .value
                } else {
                    let residual = residual.ok_or("a shared expert reads no residual")?;
                    let norm = norm.as_ref().ok_or("a shared expert reads no input norm")?;
                    match (expansion, shared_form.gated) {
                        (ExpansionEntry::Gated(entry), true) => {
                            let gate = packed_weight(graph, planned, scope, WeightKind::SharedGate, weights, constants)?;
                            let up = packed_weight(graph, planned, scope, WeightKind::SharedUp, weights, constants)?;
                            let glu_limit = crate::operators::GluLimitBinding::new(&table, shared_form.limit);
                            graph
                                .enqueue(
                                    G::pick(entry, rows),
                                    &[
                                        dimensions.as_slice(),
                                        &[
                                            ("PT", Dim::from(1)),
                                            ("NM", nm_dim.clone()),
                                            ("GS", gate.operands.scale.extent.clone()),
                                            ("US", up.operands.scale.extent.clone()),
                                            ("GB", gate.operands.bound.extent.clone()),
                                            ("UB", up.operands.bound.extent.clone()),
                                            glu_limit.dim(),
                                            ("RHT", Dim::from(0u64)),
                                        ],
                                    ]
                                    .concat(),
                                    dense_expand::WorkflowArgs {
                                        residual: residual.into(),
                                        norm: norm.into(),
                                        gate_weight: (&gate.weight).into(),
                                        up_weight: (&up.weight).into(),
                                        out_rows: (&table).into(),
                                        eps: epsilon.into(),
                                        activation,
                                        gate_scale: (&gate.operands.scale.tensor).into(),
                                        up_scale: (&up.operands.scale.tensor).into(),
                                        gate_bound: (&gate.operands.bound.tensor).into(),
                                        up_bound: (&up.operands.bound.tensor).into(),
                                        glu_limit: glu_limit.port().into(),
                                        rht: (&crate::operators::rht_mode(&table, 0)).into(),
                                    },
                                )?
                                .value
                        }
                        (ExpansionEntry::Plain(entry), false) => {
                            let up = scaled_weight(graph, planned, scope, WeightKind::SharedUp, weights, constants)?;
                            graph
                                .enqueue(
                                    G::pick(entry, rows),
                                    &[dimensions.as_slice(), &[("US", up.scale.extent.clone())]].concat(),
                                    dense_up::WorkflowArgs {
                                        residual: residual.into(),
                                        norm: norm.into(),
                                        up_weight: (&up.weight).into(),
                                        out_rows: (&table).into(),
                                        eps: epsilon.into(),
                                        activation,
                                        up_scale: (&up.scale.tensor).into(),
                                    },
                                )?
                                .value
                        }
                        _ => return Err("shared expert entries disagree with its weights".into()),
                    }
                };
                let product = if let Some(srht) = ctx.shared_rht.filter(|r| r.rht_down) {
                    let rht_entry =
                        ctx.rht.ok_or("shared_rht rht_down missing block_fwht_256 entry")?;
                    let (seed, layer, role) = srht.basis.dense_fwht_args();
                    apply_rht_2d(
                        graph,
                        rht_entry,
                        &product,
                        rows,
                        features,
                        seed.into(),
                        layer.into(),
                        role,
                    )?
                } else {
                    product
                };
                let down = packed_weight(graph, planned, scope, WeightKind::SharedDown, weights, constants)?;
                match (output, form.shared_output_norm) {
                    (TailEntries::Residual(output), None) => {
                        let (inject_width, inject_t, inject_view) = if form.shared_gate {
                            let coeff = match ctx.shared_coeff {
                                Some(c) => c.clone(),
                                None => {
                                    let sg = ctx
                                        .shared_gate
                                        .ok_or("general routed shared_gate missing shared_gate entries")?;
                                    let a = ensure_unrot_a(graph, sg.pre_norm)?;
                                    let sr =
                                        weight(graph, planned, scope, WeightKind::SharedRouter, weights)?;
                                    let sr_2d =
                                        sr.reshape(&[Dim::from(1u64), shape.hidden.clone()]);
                                    let absent =
                                        GraphConstant::absent(graph, constants)?.tensor().clone();
                                    let no_rht =
                                        GraphConstant::empty_of(graph, Element::i32(), &[0, 0u64], constants)?;
                                    let logit = graph
                                        .enqueue(
                                            G::pick(sg.project, rows),
                                            &[
                                                ("M", rows.clone()),
                                                ("G", Dim::from(1)),
                                                ("K", shape.hidden.clone()),
                                                ("N", Dim::from(1)),
                                                ("WS", Dim::from(0)),
                                                ("WB", Dim::from(0)),
                                                ("RHT", Dim::from(0u64)),
                                            ],
                                            project_rows::WorkflowArgs {
                                                source: (&a).into(),
                                                weight: (&sr_2d).into(),
                                                weight_scale: (&absent).into(),
                                                weight_bound: (&absent).into(),
                                                rht: (&no_rht).into(),
                                            },
                                        )?
                                        .value;
                                    graph
                                        .enqueue(
                                            sg.scale_inject,
                                            &[("M", rows.clone()), ("S", Dim::from(1))],
                                            scale_inject::WorkflowArgs {
                                                inject: (&logit).into(),
                                                logit: (&logit).into(),
                                                use_inject: 0.into(),
                                            },
                                        )?
                                        .value
                                }
                            };
                            (
                                Dim::from(1u64),
                                None,
                                Some(coeff.reshape(&[rows.clone(), Dim::from(1u64)])),
                            )
                        } else {
                            (
                                Dim::from(0u64),
                                Some(GraphConstant::absent_rows(graph, rows, Some("M"), constants)?),
                                None,
                            )
                        };
                        let inject_arg: seismic::WorkflowTensorRef<'_> =
                            match (&inject_view, &inject_t) {
                                (Some(v), _) => v.into(),
                                (_, Some(t)) => t.into(),
                                _ => unreachable!(),
                            };
                        graph
                            .enqueue(
                                G::pick(output, rows),
                                &[
                                    dimensions.as_slice(),
                                    &[
                                        ("SN", Dim::from(1)),
                                        ("IN", inject_width),
                                        ("DS", down.operands.scale.extent.clone()),
                                        ("DB", down.operands.bound.extent.clone()),
                                    ],
                                ]
                                .concat(),
                                dense_output::WorkflowArgs {
                                    residual: (&root).into(),
                                    inject: inject_arg,
                                    product: (&product).into(),
                                    down_weight: (&down.weight).into(),
                                    out_rows: (&table).into(),
                                    down_scale: (&down.operands.scale.tensor).into(),
                                    down_bound: (&down.operands.bound.tensor).into(),
                                },
                            )?
                            .value
                    }
                    (TailEntries::PostNorm(entries), Some(shared_eps)) => {
                        if form.shared_gate {
                            return Err("general routed shared_gate with shared_output_norm is unsupported".into());
                        }
                        let shared_norm =
                            weight(graph, planned, scope, WeightKind::SharedOutputNorm, weights)?;
                        post_norm(
                            graph,
                            entries,
                            &root,
                            (&product).into(),
                            &down,
                            &shared_norm,
                            &table,
                            PostNormShape {
                                rows: rows.clone(),
                                out: rows.clone(),
                                inputs: features.clone(),
                                outputs: shape.hidden.clone(),
                            },
                            shared_eps.f32(),
                            1.0_f32.into(),
                            0,
                        )?
                    }
                    _ => return Err("shared expert output entries disagree with its output norm".into()),
                }
            }
            (None, None, None) => root,
            _ => return Err("shared expert entries disagree with its weights".into()),
        };
        Ok((base, row_table))
    }

    /// The base of `residual`'s rows; the shared expert reads `norm`, a
    /// whole layer's selection's, or else its own.
    #[allow(clippy::too_many_arguments)]
    fn of<'a, G: GraphDraft + 'a>(
        graph: &mut G,
        shared: Option<(ExpansionEntry<'a, G>, TailEntries<'a, G, dense_output::Entry>)>,
        ctx: SharedContext<'a, '_, G>,
        planned: &(impl PlannedWeights + ?Sized),
        scope: WeightScope,
        weights: &mut Vec<(WeightPort, NativePort)>,
        constants: &mut Vec<GraphConstant>,
        residual: Option<&WorkflowTensor>,
        sum: RoutedSum,
        rows: &Dim,
        form: &GeneralRoutedForm,
        shape: &GeneralRoutedNumbers,
        epsilon: Argument<f32>,
        norm: Option<WorkflowTensor>,
    ) -> Result<Self, GraphError> {
        let (base, row_table) = Self::of_base(
            graph, shared, ctx, planned, scope, weights, constants, residual, sum, rows, form, shape, epsilon, norm,
            form.latent,
        )?;
        let onto = if form.latent {
            let zeros = GraphConstant::row_zeros(graph, Element::f32(), rows, &shape.expert_hidden, Some("M"))?;
            let tensor = zeros.port().tensor().clone();
            constants.push(zeros);
            tensor
        } else {
            base.clone()
        };
        Ok(Self { base: Some(base), onto, row_table, latent: form.latent })
    }

    /// Accumulate only the routed experts' latent partial `[M, latent_width]`
    /// onto zeros without computing `shared` or `base`, for latent-width EP
    /// AllReduce before `general_routed_latent_finish`.
    fn latent_only<G: GraphDraft>(
        graph: &mut G,
        constants: &mut Vec<GraphConstant>,
        rows: &Dim,
        form: &GeneralRoutedForm,
        shape: &GeneralRoutedNumbers,
    ) -> Result<Self, GraphError> {
        if !form.latent || form.latent_norm.is_none() {
            return Err("latent-only partial sum requires latent experts with post-sum norm".into());
        }
        let zeros = GraphConstant::row_zeros(graph, Element::f32(), rows, &shape.expert_hidden, Some("M"))?;
        let onto = zeros.port().tensor().clone();
        constants.push(zeros);
        Ok(Self { base: None, onto, row_table: None, latent: true })
    }

    /// Reconstruct `SumBase` in `DecodeBack` from the `base` already computed
    /// (including any shared expert) by `DecodeHits`.
    fn from_crossed<G: GraphDraft>(
        graph: &mut G,
        constants: &mut Vec<GraphConstant>,
        base: WorkflowTensor,
        rows: &Dim,
        form: &GeneralRoutedForm,
        shape: &GeneralRoutedNumbers,
    ) -> Result<Self, GraphError> {
        let row_table = if form.latent {
            let table = GraphConstant::row_identity(graph, rows, Some("M"))?;
            let tensor = table.port().tensor().clone();
            constants.push(table);
            Some(tensor)
        } else {
            None
        };
        let onto = if form.latent {
            let zeros = GraphConstant::row_zeros(graph, Element::f32(), rows, &shape.expert_hidden, Some("M"))?;
            let tensor = zeros.port().tensor().clone();
            constants.push(zeros);
            tensor
        } else {
            base.clone()
        };
        Ok(Self { base: Some(base), onto, row_table, latent: form.latent })
    }

    /// The sum's output from the experts' `routed` sum: a latent operator's
    /// (optionally post-sum RMSNormed) projection up onto the base, else the sum itself.
    #[allow(clippy::too_many_arguments)]
    fn finish<'a, G: GraphDraft + 'a>(
        self,
        graph: &mut G,
        entry: Option<G::Ranged<'a, dense_output::Entry>>,
        latent_norm: Option<G::Binding<'a, readout_features_rows::Entry>>,
        planned: &(impl PlannedWeights + ?Sized),
        scope: WeightScope,
        weights: &mut Vec<(WeightPort, NativePort)>,
        constants: &mut Vec<GraphConstant>,
        routed: WorkflowTensor,
        rows: &Dim,
        form: &GeneralRoutedForm,
        shape: &GeneralRoutedNumbers,
    ) -> Result<WorkflowTensor, GraphError> {
        let Some(base) = self.base else {
            return Ok(routed);
        };
        let output = match (entry, self.latent) {
            (Some(entry), true) => {
                let table = self.row_table.as_ref().ok_or("general routed row table is absent")?.clone();
                let product = match (latent_norm, form.latent_norm) {
                    (Some(norm_entry), Some(norm_eps)) => {
                        let norm_weight = weight(graph, planned, scope, WeightKind::LatentNorm, weights)?;
                        graph
                            .enqueue(
                                norm_entry,
                                &[
                                    ("M", rows.clone()),
                                    ("O", rows.clone()),
                                    ("D", shape.expert_hidden.clone()),
                                    ("PT", Dim::from(1u64)),
                                    ("NM", shape.expert_hidden.clone()),
                                ],
                                readout_features_rows::WorkflowArgs {
                                    hidden: (&routed.reshape(&[
                                        rows.clone(),
                                        Dim::from(1u64),
                                        shape.expert_hidden.clone(),
                                    ]))
                                        .into(),
                                    norm: (&norm_weight).into(),
                                    out_rows: (&table).into(),
                                    epsilon: norm_eps.f32(),
                                },
                            )?
                            .value
                    }
                    (None, None) => routed,
                    _ => return Err("latent norm entries disagree with its weights".into()),
                };
                let up = packed_weight(graph, planned, scope, WeightKind::LatentUp, weights, constants)?;
                let inject = GraphConstant::absent_rows(graph, rows, Some("M"), constants)?;
                graph
                    .enqueue(
                        G::pick(entry, rows),
                        &[
                            ("M", rows.clone()),
                            ("O", rows.clone()),
                            ("H", shape.hidden.clone()),
                            ("SN", Dim::from(1)),
                            ("IN", Dim::from(0)),
                            ("F", shape.expert_hidden.clone()),
                            ("DS", up.operands.scale.extent.clone()),
                            ("DB", up.operands.bound.extent.clone()),
                        ],
                        dense_output::WorkflowArgs {
                            residual: (&base).into(),
                            inject: (&inject).into(),
                            product: (&product).into(),
                            down_weight: (&up.weight).into(),
                            out_rows: (&table).into(),
                            down_scale: (&up.operands.scale.tensor).into(),
                            down_bound: (&up.operands.bound.tensor).into(),
                        },
                    )?
                    .value
            }
            (None, false) => routed,
            _ => return Err("latent entries disagree with its weights".into()),
        };
        Ok(output)
    }
}

/// Apply `block_fwht_256` to a 2D `[R, W]` tensor or view, returning a fresh
/// rotated `[R, W]` tensor without mutating the canonical input.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_rht_2d<'a, 't, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: G::Binding<'a, block_fwht_256::Entry>,
    input: impl Into<seismic::WorkflowTensorRef<'t>>,
    rows: &Dim,
    width: &Dim,
    seed: Argument<u64>,
    layer: Argument<u32>,
    role: u32,
) -> Result<WorkflowTensor, GraphError> {
    let dims = [("R", rows.clone()), ("W", width.clone())];
    let mut result = graph.local_for(entry, "result", &dims)?;
    graph.enqueue(
        entry,
        &dims,
        block_fwht_256::WorkflowArgs {
            input: input.into(),
            seed,
            layer,
            role: role.into(),
            block_offset: 0u32.into(),
            result: result.tensor_mut().into(),
        },
    )?;
    Ok(result.tensor().clone())
}

/// Apply `block_fwht_256` to a 3D `[M, K, W]` tensor (viewed as `[M * K, W]`),
/// returning a fresh rotated `[M, K, W]` view without mutating the input.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_rht_3d<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: G::Binding<'a, block_fwht_256::Entry>,
    input: &WorkflowTensor,
    rows: &Dim,
    choices: &Dim,
    width: &Dim,
    seed: Argument<u64>,
    layer: Argument<u32>,
    role: u32,
) -> Result<seismic::WorkflowTensorView, GraphError> {
    let total = rows * choices;
    let flat_in = input.reshape(&[total.clone(), width.clone()]);
    let flat_out = apply_rht_2d(graph, entry, &flat_in, &total, width, seed, layer, role)?;
    Ok(flat_out.reshape(&[rows.clone(), choices.clone(), width.clone()]))
}

/// Resolve the optional `(entry, seed, layer)` triple for `rht256` input-basis rotation.
fn rht_params<'a, G: GraphDraft + 'a>(
    rht: Option<G::Binding<'a, block_fwht_256::Entry>>,
    form: &GeneralRoutedForm,
    shape: &GeneralRoutedNumbers,
) -> Result<Option<(G::Binding<'a, block_fwht_256::Entry>, Argument<u64>, Argument<u32>)>, GraphError> {
    match (rht, form.input_basis) {
        (Some(entry), true) => {
            let seed = scalar::<u64>(&shape.rht_seed, "rht256 seed")?;
            let layer = scalar::<u32>(&shape.rht_layer, "rht256 layer")?;
            Ok(Some((entry, seed, layer)))
        }
        (_, false) => Ok(None),
        (None, true) => Err("rht256 kernel entries disagree with input basis form".into()),
    }
}

/// A general layer's experts (gated `routed_experts` or up-only
/// `routed_experts_up`) over a grouping (`grouped`), with the `stacks`'
/// scales.
#[allow(clippy::too_many_arguments)]
fn expand<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: ExpertEntries<'a, G>,
    expert_norm: Option<G::Binding<'a, routed_expert_norm::Entry>>,
    rht: Option<G::Binding<'a, block_fwht_256::Entry>>,
    pre_rotated: Option<&WorkflowTensor>,
    stacks: &ExpertStacks,
    grouped: Grouped<'_, RecordTensors<WorkflowTensor>>,
    form: &GeneralRoutedForm,
    shape: &GeneralRoutedNumbers,
    chunk_div: u64,
) -> Result<WorkflowTensor, GraphError> {
    let Grouped { rows, blocks, first, rows_read, input, order, block_experts, used, reads, output_into } = grouped;
    let [mapped, step_words] = reads.map_dimensions();
    let chunk_div = chunk_div.max(1);
    let dimensions = [
        ("M", rows.clone()),
        ("H", shape.expert_hidden.clone()),
        ("E", reads.stacks_rows.clone()),
        ("F", shape.intermediate.clone()),
        ("B", blocks.clone()),
        ("T", Dim::from(TILE_ROWS)),
        ("CD", Dim::from(chunk_div)),
        mapped,
        step_words,
        ("R", reads.count.clone()),
    ];
    let activation = scalar(&shape.activation, "an expert activation code")?;
    let (map, step, records) = (&reads.map, &reads.step, &reads.records);
    let RecordTensors { gate, up, down } = &reads.stacks;
    let output = match (entries, gate, &records.gate, &stacks.gate) {
        (ExpertEntries::Gated { grouped, .. }, Some(gate), Some(records_gate), Some((_, gate_scale))) => {
            let (rotated_input, rht_enabled, rht_seed, rht_layer) =
                match rht_params::<G>(rht, form, shape)? {
                    Some((rht_entry, seed, layer)) => (
                        match pre_rotated {
                            Some(rot) => Some(rot.clone()),
                            None => Some(apply_rht_2d(
                                graph,
                                rht_entry,
                                input,
                                rows,
                                &shape.expert_hidden,
                                seed,
                                layer,
                                magnitude_kernels::constants::RHT_ROLE_UP as u32,
                            )?),
                        },
                        true,
                        seed,
                        layer,
                    ),
                    None => (None, false, 0u64.into(), 0u32.into()),
                };
            let normalized_for_up = rotated_input.as_ref().unwrap_or(input);
            let glu_limit = crate::operators::GluLimitBinding::new(first, form.experts_expansion.limit);
            graph
                .enqueue(
                    G::pick(grouped, rows),
                    &[
                        dimensions.as_slice(),
                        &[
                            ("GS", gate_scale.extent.clone()),
                            ("GR", gate_scale.rows.clone()),
                            ("US", stacks.up_scale.extent.clone()),
                            ("UR", stacks.up_scale.rows.clone()),
                            ("DS", stacks.down_scale.extent.clone()),
                            ("DR", stacks.down_scale.rows.clone()),
                            glu_limit.dim(),
                            ("RHT", Dim::from(u64::from(rht_enabled))),
                        ],
                    ]
                    .concat(),
                    routed_experts::WorkflowArgs {
                        first: first.into(),
                        rows: rows_read.into(),
                        normalized: normalized_for_up.into(),
                        order: order.into(),
                        blocks: block_experts.into(),
                        used: used.into(),
                        expert_gate: gate.into(),
                        expert_up: up.into(),
                        expert_down: down.into(),
                        map: map.into(),
                        step: step.into(),
                        records_gate: records_gate.into(),
                        records_up: (&records.up).into(),
                        records_down: (&records.down).into(),
                        activation,
                        gate_scale: (&gate_scale.tensor).into(),
                        up_scale: (&stacks.up_scale.tensor).into(),
                        down_scale: (&stacks.down_scale.tensor).into(),
                        glu_limit: glu_limit.port().into(),
                        chunk_div: (&crate::operators::chunk_div(first, chunk_div)).into(),
                        rht: (&crate::operators::rht_flag(first, rht_enabled)).into(),
                        rht_seed,
                        rht_layer,
                    },
                )?
                .value
        }
        (ExpertEntries::Plain { grouped, .. }, None, None, None) => {
            let (rotated_input, rht_enabled, rht_seed, rht_layer) =
                match rht_params::<G>(rht, form, shape)? {
                    Some((rht_entry, seed, layer)) => (
                        match pre_rotated {
                            Some(rot) => Some(rot.clone()),
                            None => Some(apply_rht_2d(
                                graph,
                                rht_entry,
                                input,
                                rows,
                                &shape.expert_hidden,
                                seed,
                                layer,
                                magnitude_kernels::constants::RHT_ROLE_UP as u32,
                            )?),
                        },
                        true,
                        seed,
                        layer,
                    ),
                    None => (None, false, 0u64.into(), 0u32.into()),
                };
            let normalized_for_up = rotated_input.as_ref().unwrap_or(input);
            graph
                .enqueue(
                    G::pick(grouped, rows),
                    &[
                        dimensions.as_slice(),
                        &[
                            ("US", stacks.up_scale.extent.clone()),
                            ("UR", stacks.up_scale.rows.clone()),
                            ("DS", stacks.down_scale.extent.clone()),
                            ("DR", stacks.down_scale.rows.clone()),
                            ("RHT", Dim::from(u64::from(rht_enabled))),
                        ],
                    ]
                    .concat(),
                    routed_experts_up::WorkflowArgs {
                        first: first.into(),
                        rows: rows_read.into(),
                        normalized: normalized_for_up.into(),
                        order: order.into(),
                        blocks: block_experts.into(),
                        used: used.into(),
                        expert_up: up.into(),
                        expert_down: down.into(),
                        map: map.into(),
                        step: step.into(),
                        records_up: (&records.up).into(),
                        records_down: (&records.down).into(),
                        up_scale: (&stacks.up_scale.tensor).into(),
                        down_scale: (&stacks.down_scale.tensor).into(),
                        activation,
                        chunk_div: (&crate::operators::chunk_div(first, chunk_div)).into(),
                        rht: (&crate::operators::rht_flag(first, rht_enabled)).into(),
                        rht_seed,
                        rht_layer,
                    },
                )?
                .value
        }
        _ => return Err("expert entries disagree with its weights".into()),
    };
    match (expert_norm, &stacks.output_norm, form.expert_output_norm) {
        (Some(entry), Some(norm), Some(epsilon)) => {
            let map_dims = reads.map_dimensions();
            let norm_dims = [
                ("B", blocks.clone()),
                ("T", Dim::from(TILE_ROWS)),
                ("H", shape.expert_hidden.clone()),
                ("E", shape.experts.clone()),
                map_dims[0].clone(),
                map_dims[1].clone(),
            ];
            if let Some((into, stored)) = output_into {
                graph.enqueue(
                    entry,
                    &norm_dims,
                    routed_expert_norm::WorkflowArgs {
                        rows: (&output).into(),
                        experts: block_experts.into(),
                        used: used.into(),
                        norm: norm.into(),
                        map: (&reads.map).into(),
                        step: (&reads.step).into(),
                        epsilon: epsilon.f32(),
                        result: into.tensor_mut().into(),
                    },
                )?;
                *stored = true;
                Ok(into.tensor().clone())
            } else {
                let mut normed = graph.local_for(entry, "result", &norm_dims)?;
                graph.enqueue(
                    entry,
                    &norm_dims,
                    routed_expert_norm::WorkflowArgs {
                        rows: (&output).into(),
                        experts: block_experts.into(),
                        used: used.into(),
                        norm: norm.into(),
                        map: (&reads.map).into(),
                        step: (&reads.step).into(),
                        epsilon: epsilon.f32(),
                        result: normed.tensor_mut().into(),
                    },
                )?;
                Ok(normed.tensor().clone())
            }
        }
        (None, None, None) => Ok(output),
        _ => Err("expert output norm entries disagree with its weights".into()),
    }
}

/// Apply per-expert RMSNorm to choice-published decode outputs `[M, K, H]`
/// using `routes` `[M, K]`, returning normalized `[M, K, H]`. Used only on
/// sited streamed decode layers (before `park_site` + `routed_down_sited`).
#[allow(clippy::too_many_arguments)]
fn apply_expert_norm_decode<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: G::Binding<'a, routed_expert_norm::Entry>,
    published: &WorkflowTensor,
    routes: &WorkflowTensor,
    norm: &WorkflowTensor,
    rows: &Dim,
    shape: &GeneralRoutedNumbers,
    epsilon: Argument<f32>,
    constants: &mut Vec<GraphConstant>,
) -> Result<seismic::WorkflowTensorView, GraphError> {
    let total = rows * &shape.selected;
    let rows_view = published.reshape(&[total.clone(), Dim::from(1u64), shape.expert_hidden.clone()]);
    let experts_view = routes.reshape(&[total.clone()]);
    let all_used = GraphConstant::i32(graph, &[i32::MAX])?;
    let used_tensor = all_used.port().tensor().clone();
    constants.push(all_used);
    let map = super::fused_graph::absent_map(graph, constants)?;
    let step = GraphConstant::empty_of(graph, seismic::Element::i32(), &[0], constants)?;
    let norm_dims = [
        ("B", total),
        ("T", Dim::from(1u64)),
        ("H", shape.expert_hidden.clone()),
        ("E", shape.experts.clone()),
        ("X", Dim::from(0u64)),
        ("QS", Dim::from(0u64)),
    ];
    let mut normed = graph.local_for(entry, "result", &norm_dims)?;
    graph.enqueue(
        entry,
        &norm_dims,
        routed_expert_norm::WorkflowArgs {
            rows: (&rows_view).into(),
            experts: (&experts_view).into(),
            used: (&used_tensor).into(),
            norm: norm.into(),
            map: (&map).into(),
            step: (&step).into(),
            epsilon,
            result: normed.tensor_mut().into(),
        },
    )?;
    Ok(normed.tensor().reshape(&[rows.clone(), shape.selected.clone(), shape.expert_hidden.clone()]))
}

/// Unsited decode down-projection + fused per-expert RMSNorm + weighted combine:
/// `routed_down_project(mode=0)` -> `routed_down_norm_combine`.
#[allow(clippy::too_many_arguments)]
fn decode_down_norm_unsited<'a, 't, G: GraphDraft + 'a>(
    graph: &mut G,
    project: G::Ranged<'a, routed_down_project::Entry>,
    combine: G::Binding<'a, routed_down_norm_combine::Entry>,
    down_dimensions: &[(&str, Dim)],
    flight: Dim,
    choices: Dim,
    routing: &WorkflowTensor,
    step: &WorkflowTensor,
    product: impl Into<seismic::WorkflowTensorRef<'t>>,
    routes: &WorkflowTensor,
    sources: &seismic::WorkflowTensorView,
    expert_down: &WorkflowTensor,
    tier_down: &seismic::WorkflowTensorView,
    down_scale: &WorkflowTensor,
    base_onto: &WorkflowTensor,
    weights: &WorkflowTensor,
    norm_weight: &WorkflowTensor,
    norm_experts: &Dim,
    norm_epsilon: Argument<f32>,
    rows: &Dim,
    shape: &GeneralRoutedNumbers,
) -> Result<WorkflowTensor, GraphError> {
    let project_dims = [down_dimensions, &[("FLIGHT", flight), ("P", choices)]].concat();
    let project_entry = G::pick(project, rows);
    let mut published = graph.local_for(project_entry, "published", &project_dims)?;
    graph.enqueue(
        project_entry,
        &project_dims,
        routed_down_project::WorkflowArgs {
            product: product.into(),
            routes: routes.into(),
            sources: sources.into(),
            expert_down: expert_down.into(),
            tier_down: tier_down.into(),
            down_scale: down_scale.into(),
            routing: routing.into(),
            step: step.into(),
            mode: 0.into(),
            published: published.tensor_mut().into(),
        },
    )?;
    Ok(graph
        .enqueue(
            combine,
            &[
                ("M", rows.clone()),
                ("H", shape.expert_hidden.clone()),
                ("K", shape.selected.clone()),
                ("E", norm_experts.clone()),
            ],
            routed_down_norm_combine::WorkflowArgs {
                base: base_onto.into(),
                published: published.tensor().into(),
                routes: routes.into(),
                weights: weights.into(),
                norm: norm_weight.into(),
                epsilon: norm_epsilon,
            },
        )?
        .value)
}

/// The routed sum of `rows` rows of `residual` after their experts'
/// grouped `pass`: the experts' rows read at the positions the pass names
/// for them, weighted by the choices' `route_weights` (`SumBase::of` reads
/// `norm`).
#[allow(clippy::too_many_arguments)]
fn combine<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    shared: Option<(ExpansionEntry<'a, G>, TailEntries<'a, G, dense_output::Entry>)>,
    ctx: SharedContext<'a, '_, G>,
    scatter: G::Binding<'a, routed_scatter::Entry>,
    latent_up: Option<G::Ranged<'a, dense_output::Entry>>,
    latent_norm: Option<G::Binding<'a, readout_features_rows::Entry>>,
    planned: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    residual: Option<&WorkflowTensor>,
    sum: RoutedSum,
    pass: &ExpertsPass,
    route_weights: &WorkflowTensor,
    rows: &Dim,
    form: &GeneralRoutedForm,
    shape: &GeneralRoutedNumbers,
    epsilon: Argument<f32>,
    norm: Option<WorkflowTensor>,
    latent_partial_only: bool,
) -> Result<WorkflowTensor, GraphError> {
    let base = if latent_partial_only {
        SumBase::latent_only(graph, constants, rows, form, shape)?
    } else {
        SumBase::of(graph, shared, ctx, planned, scope, weights, constants, residual, sum, rows, form, shape, epsilon, norm)?
    };
    let routed = graph
        .enqueue(
            scatter,
            &[
                ("M", rows.clone()),
                ("H", shape.expert_hidden.clone()),
                ("K", shape.selected.clone()),
                ("B", pass.blocks.clone()),
                ("T", Dim::from(TILE_ROWS)),
            ],
            routed_scatter::WorkflowArgs {
                base: (&base.onto).into(),
                expert_output: (&pass.output).into(),
                inverse: (&pass.inverse).into(),
                weights: route_weights.into(),
            },
        )?
        .value;
    base.finish(graph, latent_up, latent_norm, planned, scope, weights, constants, routed, rows, form, shape)
}

/// The general routed feed-forward of one block over `rows` rows of
/// `residual`: the new residual rows (F32), and the sequence input a run of
/// a streamed layer writes. A prompt launch of a split layer is built as
/// its front (selection into its crossing, the experts' input projected
/// down where latent, and, where scratch-served, its request), or its back
/// after its merge set's pass, which grouped the set's rows (`split`);
/// a front's output is the residual it read. A layer the load streams takes
/// its `bank` entries: a bank-served launch selects, resolves and assigns
/// (`routed_select_streamed`), lands the experts its host reads
/// (`routed_land`) and requests the CPU's choices
/// (`routed_site_request`), then the decode entries read each choice where
/// its source names, a bank record or a tier record in place (`X` = the
/// experts, `E` = `BANK`), and the sum adds the CPU's answer. Its resident
/// form (`LayerBank::Home`) decodes as a resident layer does, over its whole
/// bank's home records.
/// Unified CUDA 3-tier streamed decode for general routed feed-forward:
/// `routed_select_streamed` -> (`Shared Expert` + `DecodeHits` ∥ `routed_stage_host[4x256]`)
/// -> `BatchMemOp(WAIT_VALUE_32: land_gate >= g_L)` -> `DecodeBack` -> `routed_down_sited`.
#[inline(never)]
/// Enqueue `routed_route_streamed` (`S = 0`, `PT = 1`, `NM = 0`) for a
/// plain-input (`LowRankGated` `HyperConnections`) streamed general routed
/// decode layer, returning the normalized rows (`r0`) and (when `sources_in`
/// is `None`) the allocated `sources` local port.
#[allow(clippy::too_many_arguments)]
fn enqueue_plain_streamed_route<'a, G: GraphDraft + 'a, W: PlannedWeights + ?Sized>(
    graph: &mut G,
    layer: &StreamedLayer<'_, 'a, G, W>,
    ports: &mut super::streamed::DecodePorts,
    tier: &super::streamed::RouteTier,
    routing: &mut NativePort,
    keys: &mut NativePort,
    front: &mut NativePort,
    sources_in: Option<&mut NativePort>,
    selection: &Selection,
    plain_dims: &[(&'static str, Dim)],
    residual: &WorkflowTensor,
    routes: &mut NativePort,
    route_weights: &mut NativePort,
    rows: &Dim,
    form: &GeneralRoutedForm,
    shape: &GeneralRoutedNumbers,
    epsilon: Argument<f32>,
    sited_mode: i32,
    constants: &mut Vec<GraphConstant>,
) -> Result<(WorkflowTensor, Option<WorkflowTensor>, Option<NativePort>), GraphError> {
    if form.latent && ports.site.is_some() {
        return Err(
            "streamed plain-input routed layer with latent projection and CPU site is unsupported"
                .into(),
        );
    }
    let BankRoute::Fused { activation: route_act, route } = layer.route() else {
        return Err("a plain-input general layer's bank holds another form's route".into());
    };
    let route = G::pick(route, rows);
    let bank = layer.numbers();
    let (sf, sr) = match &ports.site {
        Some(_) => (bank.site_slots.clone(), bank.site_width.clone()),
        None => (Dim::from(0), Dim::from(0)),
    };
    let mut empty_site = ports
        .site
        .is_none()
        .then(|| GraphConstant::empty_port(graph, Element::i32(), &[Dim::from(0), Dim::from(0)], constants))
        .transpose()?;
    let mut empty_site_rows = ports
        .site
        .is_none()
        .then(|| {
            GraphConstant::empty_port(
                graph,
                Element::f32(),
                &[
                    Dim::from(0),
                    Dim::from(magnitude_kernels::constants::VERIFY_ROWS),
                    shape.hidden.clone(),
                ],
                constants,
            )
        })
        .transpose()?;
    let shared_gate =
        GraphConstant::empty_of(graph, route_act, &[Dim::from(0), shape.hidden.clone()], constants)?;
    let shared_up =
        GraphConstant::empty_of(graph, route_act, &[Dim::from(0), shape.hidden.clone()], constants)?;
    let route_dims = [
        plain_dims,
        &[
            ("S", Dim::from(0u64)),
            ("SGS", Dim::from(0u64)),
            ("SUS", Dim::from(0u64)),
            ("SRHT", Dim::from(0u64)),
            ("FW", bank.file_width.clone()),
            ("FLIGHT", bank.flight.clone()),
            ("RING", bank.ring_words.clone()),
            ("P", bank.choices.clone()),
            ("GM", bank.map_words.clone()),
            ("TM", tier.experts.clone()),
            ("SF", sf),
            ("SR", sr),
        ],
    ]
    .concat();
    let mut owned_sources = match sources_in {
        Some(_) => None,
        None => Some(graph.local_for(route, "sources", &route_dims)?),
    };
    let sources_port = match sources_in {
        Some(port) => port,
        None => owned_sources.as_mut().expect("allocated local sources"),
    };
    let (site_ref, site_rows_ref) = match ports.site.as_mut() {
        Some(site) => (site.table.tensor_mut().into(), site.rows.tensor_mut().into()),
        None => (
            empty_site.as_mut().expect("empty site").tensor_mut().into(),
            empty_site_rows
                .as_mut()
                .expect("empty site rows")
                .tensor_mut()
                .into(),
        ),
    };
    let Selection { norm, router_norm, router, expert_scale, .. } = selection;
    let normalize = Argument::from(i32::from(shape.normalization.pin() != 0));
    let empty_scale = GraphConstant::empty(graph, Element::f32(), constants)?;
    let srht_zero = crate::operators::rht_mode(routes.tensor(), 0);
    let routed = graph.enqueue(
        route,
        &route_dims,
        routed_route_streamed::WorkflowArgs {
            residual: residual.into(),
            norm: norm.into(),
            router: router.into(),
            shared_router: router_norm.into(),
            shared_gate: (&shared_gate).into(),
            shared_up: (&shared_up).into(),
            routes: routes.tensor_mut().into(),
            scores: route_weights.tensor_mut().into(),
            eps: epsilon,
            normalize,
            expert_scale: (&expert_scale.tensor).into(),
            shared_gate_scale: (&empty_scale).into(),
            shared_up_scale: (&empty_scale).into(),
            srht: (&srht_zero).into(),
            map: ports.map.tensor().into(),
            tier: (&tier.map).into(),
            policy: ports.policy.tensor().into(),
            sited: sited_mode.into(),
            step: ports.step.tensor().into(),
            file: ports.file.tensor_mut().into(),
            sources: sources_port.tensor_mut().into(),
            routing: routing.tensor_mut().into(),
            keys: keys.tensor_mut().into(),
            front: front.tensor_mut().into(),
            land_grid: ports.land_grid.tensor_mut().into(),
            land_groups: layer.land_groups().into(),
            site: site_ref,
            site_rows: site_rows_ref,
        },
    )?;
    Ok((routed.r0, form.shared_gate.then_some(routed.r1), owned_sources))
}

/// Pre-mixer (or inline) front half of a unified 3-tier streamed general
/// decode layer: `routed_select_streamed`, `ffn_latent_down`, `site_request`,
/// and `routed_stage_host`. For shortcut MoE layers, this depends solely on
/// the pre-mixer `shortcut_input` and is hoisted before the block mixer so
/// `DecodeReactor` CE DMA overlaps with the entire mixer.
pub(crate) struct UnifiedDecodeFront {
    stacks: ExpertStacks,
    selection_norm: WorkflowTensor,
    shared_coeff: Option<WorkflowTensor>,
    routes: NativePort,
    route_weights: NativePort,
    ports: super::streamed::DecodePorts,
    routing: NativePort,
    front_sources: NativePort,
    front_sources_host: NativePort,
    back_sources: NativePort,
    file_sources: NativePort,
    ready_slot: NativePort,
    input: WorkflowTensor,
    front_reads: super::streamed::DecodeReads,
    back_reads: super::streamed::DecodeReads,
    file_reads: super::streamed::DecodeReads,
    split_hits: bool,
    direct_tier: bool,
}

#[allow(clippy::too_many_arguments)]
fn begin_unified_decode_general<'a, G: GraphDraft + 'a, W: PlannedWeights + ?Sized>(
    graph: &mut G,
    layer: &mut StreamedLayer<'_, 'a, G, W>,
    select: GeneralRoutedSelectEntry<'a, G>,
    latent_down: Option<G::Ranged<'a, project_rows::Entry>>,
    planned: &W,
    scope: WeightScope,
    part: WeightPart,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    select_input: &WorkflowTensor,
    rows: &Dim,
    form: &GeneralRoutedForm,
    shape: &GeneralRoutedNumbers,
    epsilon: Argument<f32>,
    probe: Option<super::RoutedProbeHook>,
    probe_out: Option<&mut Option<super::RoutedProbePorts>>,
    media_mask: Option<&WorkflowTensor>,
) -> Result<UnifiedDecodeFront, GraphError> {
    if probe.is_some_and(|p| p.force_routes || p.force_scores) {
        return Err("streamed unified decode does not support forced router probe".into());
    }
    let mut stacks = ExpertStacks::of(graph, planned, scope, weights, constants, form, part)?;
    let plain_input = select.is_plain();
    let selection = Selection::of(
        graph,
        planned,
        scope,
        weights,
        constants,
        form,
        shape,
        plain_input,
        media_mask,
    )?;
    let dimensions = if plain_input {
        selection.plain_route_dimensions(shape, rows)
    } else {
        selection.dimensions(shape, rows)
    };
    let mut routes = select.local_routes(graph, &dimensions)?;
    let mut route_weights = select.local_weights(graph, &dimensions)?;
    let _ = select.apply_probe(
        graph,
        &dimensions,
        &routes,
        &route_weights,
        probe,
        probe_out,
    )?;
    let bank = layer.numbers();
    let mut ports = layer.decode_ports(graph, rows, constants)?;
    let mut routing = layer.part(graph, BankPart::Routing)?;
    let mut front = layer.part(graph, BankPart::Front)?;
    let tier = layer.route_tier(graph, &ports, constants)?;
    let mut keys = layer.route_keys(graph)?;
    let source_dims = [
        Dim::from(magnitude_kernels::constants::SOURCE_ROWS),
        rows.clone(),
        shape.selected.clone(),
    ];
    let mut front_sources = graph.port(Element::i32(), &source_dims)?;
    let mut front_sources_host = graph.port(Element::i32(), &source_dims)?;
    let mut back_sources = graph.port(Element::i32(), &source_dims)?;
    let mut file_sources = graph.port(Element::i32(), &source_dims)?;
    let mut ready_slot = graph.port(
        Element::i32(),
        &[Dim::from(magnitude_kernels::constants::READY_RING_WORDS)],
    )?;
    let select_epsilon = form.shortcut_norm.map(Argument::f32).unwrap_or(epsilon);
    let (normalized, shared_coeff) = if plain_input {
        let sited_mode = if ports.site.is_some() { 2 } else { 0 };
        let (normalized, shared_coeff, _) = enqueue_plain_streamed_route(
            graph,
            layer,
            &mut ports,
            &tier,
            &mut routing,
            &mut keys,
            &mut front,
            Some(&mut front_sources),
            &selection,
            &dimensions,
            select_input,
            &mut routes,
            &mut route_weights,
            rows,
            form,
            shape,
            select_epsilon,
            sited_mode,
            constants,
        )?;
        (normalized, shared_coeff)
    } else {
        let Selection {
            norm,
            router_norm,
            router,
            bias,
            media,
            expert_scale,
            ..
        } = &selection;
        let bias = bias
            .as_ref()
            .ok_or("streamed general routed select requires selection bias")?;
        let (media_bias, media_mask) = media
            .as_ref()
            .ok_or("streamed general routed select requires media bias/mask ports")?;
        let BankRoute::General { select: route, .. } = layer.route() else {
            return Err("a general layer's bank holds another form's route".into());
        };
        let select_dims = [
            dimensions.as_slice(),
            &[
                ("FW", bank.file_width.clone()),
                ("FLIGHT", bank.flight.clone()),
                ("RING", bank.ring_words.clone()),
                ("GM", bank.map_words.clone()),
                ("TM", tier.experts.clone()),
                ("P", bank.choices.clone()),
            ],
        ]
        .concat();
        let score = scalar(&shape.score, "a route's score code")?;
        let selected = graph.enqueue(
            route,
            &select_dims,
            routed_select_streamed::WorkflowArgs {
                residual: select_input.into(),
                norm: norm.into(),
                router_norm: router_norm.into(),
                router: router.into(),
                bias: bias.into(),
                media_bias: media_bias.into(),
                media_mask: media_mask.into(),
                expert_scale: (&expert_scale.tensor).into(),
                routes: routes.tensor_mut().into(),
                weights: route_weights.tensor_mut().into(),
                epsilon: select_epsilon,
                score,
                normalization: scalar(&shape.normalization, "a route's normalization code")?,
                normalization_epsilon: form.normalization_epsilon.f32(),
                scale: form.scale.f32(),
                map: ports.map.tensor().into(),
                tier: (&tier.map).into(),
                policy: ports.policy.tensor().into(),
                sited: (ports.sited()).into(),
                step: ports.step.tensor().into(),
                file: ports.file.tensor_mut().into(),
                sources: front_sources.tensor_mut().into(),
                routing: routing.tensor_mut().into(),
                keys: keys.tensor_mut().into(),
                front: front.tensor_mut().into(),
                land_grid: ports.land_grid.tensor_mut().into(),
                land_groups: layer.land_groups().into(),
            },
        )?;
        (selected.value, None)
    };
    let front_view = front_sources
        .tensor()
        .slice_leading(0, magnitude_kernels::constants::SOURCE_ROWS);
    let back_view = back_sources
        .tensor()
        .slice_leading(0, magnitude_kernels::constants::SOURCE_ROWS);
    let file_view = file_sources
        .tensor()
        .slice_leading(0, magnitude_kernels::constants::SOURCE_ROWS);
    let front_reads = layer.reads_for_sources(graph, &ports, front_view.clone(), constants)?;
    let back_reads = layer.reads_for_sources(graph, &ports, back_view, constants)?;
    let file_reads = layer.reads_for_sources(graph, &ports, file_view, constants)?;
    let split_hits = layer.can_split_hits();
    let direct_tier = split_hits && layer.direct_tier();
    // When no CPU site reads `input`, issue `routed_stage_host` immediately
    // after `routed_select_streamed` (before `ffn_latent_down`) so
    // `DecodeReactor` CE DMA starts as early as possible. When a CPU site is
    // active, compute `input` and publish CPU-sited choices before waking
    // `DecodeReactor`.
    let stage_host = |graph: &mut G,
                      layer: &mut StreamedLayer<'_, 'a, G, W>,
                      ports: &super::streamed::DecodePorts,
                      front_sources: &NativePort,
                      front_sources_host: &mut NativePort,
                      back_sources: &mut NativePort,
                      file_sources: &mut NativePort,
                      ready_slot: &mut NativePort,
                      stacks: &mut ExpertStacks,
                      constants: &mut Vec<GraphConstant>|
     -> Result<(), GraphError> {
        layer.enqueue_stage_host(
            graph,
            ports,
            rows,
            front_sources.tensor(),
            front_sources_host.tensor_mut(),
            back_sources.tensor_mut(),
            file_sources.tensor_mut(),
            ready_slot.tensor_mut(),
            RecordTensors {
                gate: stacks.gate.as_mut().map(|(g, _)| g),
                up: &mut stacks.up,
                down: &mut stacks.down,
            },
            direct_tier,
            constants,
        )
    };
    let input = if ports.site.is_none() {
        stage_host(
            graph,
            layer,
            &ports,
            &front_sources,
            &mut front_sources_host,
            &mut back_sources,
            &mut file_sources,
            &mut ready_slot,
            &mut stacks,
            constants,
        )?;
        expert_input(graph, latent_down, planned, scope, weights, constants, normalized, rows, form, shape)?
    } else {
        let input =
            expert_input(graph, latent_down, planned, scope, weights, constants, normalized, rows, form, shape)?;
        if plain_input {
            layer.publish_site_unless_whole(graph, &ports.policy)?;
        } else {
            layer.site_request(
                graph,
                &mut ports,
                routes.tensor(),
                route_weights.tensor(),
                &front_view,
                &input,
                &super::streamed::DecodeShape { rows },
            )?;
        }
        stage_host(
            graph,
            layer,
            &ports,
            &front_sources,
            &mut front_sources_host,
            &mut back_sources,
            &mut file_sources,
            &mut ready_slot,
            &mut stacks,
            constants,
        )?;
        input
    };
    Ok(UnifiedDecodeFront {
        stacks,
        selection_norm: selection.norm,
        shared_coeff,
        routes,
        route_weights,
        ports,
        routing,
        front_sources,
        front_sources_host,
        back_sources,
        file_sources,
        ready_slot,
        input,
        front_reads,
        back_reads,
        file_reads,
        split_hits,
        direct_tier,
    })
}

/// Hoist the unified 3-tier decode front (`routed_select_streamed` +
/// `ffn_latent_down` + `site_request` + `routed_stage_host`) ahead of the
/// block mixer for a shortcut MoE layer. Returns `Ok(None)` when the layer is
/// not a unified-streamed decode layer (e.g. resident or prefill).
#[allow(clippy::too_many_arguments)]
pub(crate) fn begin_shortcut_unified_decode<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: &GeneralRoutedGraphEntries<'a, G>,
    bank: LayerBank<'_, 'a, G>,
    topology: &GeneralRoutedTopology,
    numbers: &GeneralRoutedLayer,
    planned: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    shortcut_input: &WorkflowTensor,
    rows: &Dim,
    epsilon: Argument<f32>,
    media_mask: Option<&WorkflowTensor>,
) -> Result<Option<UnifiedDecodeFront>, GraphError> {
    if !decodes(rows) {
        return Ok(None);
    }
    let part = bank.stacks();
    let mut streamed = StreamedLayer::of(planned, &topology.bank, numbers.bank.as_ref(), scope, bank)?;
    let Some(layer) = streamed.as_mut().filter(|layer| layer.is_unified_decode()) else {
        return Ok(None);
    };
    let latent_down = entries.latent.map(|(down, _)| down);
    let front = begin_unified_decode_general(
        graph,
        layer,
        entries.select,
        latent_down,
        planned,
        scope,
        part,
        weights,
        constants,
        shortcut_input,
        rows,
        &topology.form,
        &numbers.shape,
        epsilon,
        None,
        None,
        media_mask,
    )?;
    Ok(Some(front))
}

#[allow(clippy::too_many_arguments)]
fn unified_decode_general<'a, G: GraphDraft + 'a, W: PlannedWeights + ?Sized>(
    graph: &mut G,
    layer: &mut StreamedLayer<'_, 'a, G, W>,
    select: GeneralRoutedSelectEntry<'a, G>,
    experts: ExpertEntries<'a, G>,
    down: G::Ranged<'a, routed_down::Entry>,
    shared: Option<(ExpansionEntry<'a, G>, TailEntries<'a, G, dense_output::Entry>)>,
    latent_down: Option<G::Ranged<'a, project_rows::Entry>>,
    latent_up: Option<G::Ranged<'a, dense_output::Entry>>,
    latent_norm: Option<G::Binding<'a, readout_features_rows::Entry>>,
    expert_norm: Option<ExpertOutputNormEntries<'a, G>>,
    rht: Option<G::Binding<'a, block_fwht_256::Entry>>,
    shared_rht: Option<SharedRhtEntries<'a, G>>,
    shared_gate: Option<SharedGateEntries<'a, G>>,
    planned: &W,
    scope: WeightScope,
    part: WeightPart,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    residual: &WorkflowTensor,
    routed_input: RoutedInput<'_>,
    sum: RoutedSum,
    rows: &Dim,
    form: &GeneralRoutedForm,
    shape: &GeneralRoutedNumbers,
    epsilon: Argument<f32>,
    probe: Option<super::RoutedProbeHook>,
    probe_out: Option<&mut Option<super::RoutedProbePorts>>,
    media_mask: Option<&WorkflowTensor>,
    latent_partial_only: bool,
) -> Result<(WorkflowTensor, Option<StepInputs>), GraphError> {
    let front = match routed_input {
        RoutedInput::Prepared(front) => *front,
        RoutedInput::Shortcut(_) | RoutedInput::Residual => {
            let select_input = match routed_input {
                RoutedInput::Shortcut(shortcut) => shortcut,
                RoutedInput::Residual => residual,
                RoutedInput::Prepared(_) => unreachable!(),
            };
            begin_unified_decode_general(
                graph,
                layer,
                select,
                latent_down,
                planned,
                scope,
                part,
                weights,
                constants,
                select_input,
                rows,
                form,
                shape,
                epsilon,
                probe,
                probe_out,
                media_mask,
            )?
        }
    };
    let UnifiedDecodeFront {
        stacks,
        selection_norm,
        shared_coeff,
        routes,
        route_weights,
        mut ports,
        routing,
        front_sources,
        front_sources_host,
        back_sources,
        file_sources,
        ready_slot,
        input,
        front_reads,
        back_reads,
        file_reads,
        split_hits,
        direct_tier,
    } = front;
    let rht_cfg = rht_params::<G>(rht, form, shape)?;
    let input_for_up = match rht_cfg {
        Some((rht_entry, seed, layer)) => apply_rht_2d(
            graph,
            rht_entry,
            &input,
            rows,
            &shape.expert_hidden,
            seed,
            layer,
            magnitude_kernels::constants::RHT_ROLE_UP as u32,
        )?,
        None => input.clone(),
    };
    let base = if latent_partial_only {
        SumBase::latent_only(graph, constants, rows, form, shape)?
    } else {
        SumBase::of(
            graph,
            shared,
            SharedContext {
                plain_input: select.is_plain(),
                normalized: (!form.latent).then_some(&input),
                rotated_up: (!form.latent && rht_cfg.is_some()).then_some(&input_for_up),
                shared_coeff: shared_coeff.as_ref(),
                rht,
                shared_rht,
                shared_gate,
            },
            planned,
            scope,
            weights,
            constants,
            Some(residual),
            sum,
            rows,
            form,
            shape,
            epsilon,
            form.shortcut_norm.is_none().then_some(selection_norm),
        )?
    };
    let experts_read = layer.numbers().records.clone();
    let activation = scalar(&shape.activation, "an expert activation code")?;
    let mut expert_dims = shape.expert_dimensions(rows);
    expert_dims[2] = ("E", experts_read);
    let map_dimension = back_reads.dimensions();
    if split_hits {
        let mut hits_expert_dims = expert_dims.clone();
        hits_expert_dims[2] = ("E", layer.numbers().stage_base.clone());
        // Disjoint resident slice `[0 .. stage_base)` so `DecodeHits` forks
        // concurrently with `routed_stage_host` writing `[stage_base .. records)`.
        let stage_base = layer.numbers().stage_base.clone();
        let expert_up_hits = stacks.up.tensor().slice_leading(0, &stage_base);
        let expert_down_hits = stacks.down.tensor().slice_leading(0, &stage_base);
        let expand_part = |graph: &mut G,
                           layer: &mut StreamedLayer<'_, 'a, G, W>,
                           reads: &DecodeReads,
                           e_dims: &[(&str, Dim)],
                           hits_slice: bool,
                           late: i32|
         -> Result<WorkflowTensor, GraphError> {
            match (experts, stacks.gate.as_ref()) {
                (ExpertEntries::Gated { .. }, Some((expert_gate, gate_scale))) => {
                    let glu_limit =
                        crate::operators::GluLimitBinding::new(routes.tensor(), form.experts_expansion.limit);
                    let gate_up_dims = [
                        e_dims,
                        &[
                            ("GS", gate_scale.extent.clone()),
                            ("GR", gate_scale.rows.clone()),
                            ("US", stacks.up_scale.extent.clone()),
                            ("UR", stacks.up_scale.rows.clone()),
                            glu_limit.dim(),
                            ("RHT", Dim::from(0u64)),
                        ],
                        &map_dimension,
                    ]
                    .concat();
                    let tier_gate = reads.tier.gate.as_ref().ok_or("a gated layer's reads lack its gate")?;
                    let rht_zero = crate::operators::rht_mode(routes.tensor(), 0);
                    let gate_view = hits_slice.then(|| expert_gate.tensor().slice_leading(0, &stage_base));
                    let expert_gate_arg = match &gate_view {
                        Some(view) => view.into(),
                        None => expert_gate.tensor().into(),
                    };
                    let expert_up_arg = if hits_slice {
                        (&expert_up_hits).into()
                    } else {
                        stacks.up.tensor().into()
                    };
                    layer.gate_up_part_mode(
                        graph,
                        routed_gate_up::WorkflowArgs {
                            normalized: (&input_for_up).into(),
                            routes: routes.tensor().into(),
                            sources: (&reads.sources).into(),
                            expert_gate: expert_gate_arg,
                            expert_up: expert_up_arg,
                            tier_gate: tier_gate.into(),
                            tier_up: (&reads.tier.up).into(),
                            activation,
                            gate_scale: (&gate_scale.tensor).into(),
                            up_scale: (&stacks.up_scale.tensor).into(),
                            glu_limit: glu_limit.port().into(),
                            rht: (&rht_zero).into(),
                        },
                        &gate_up_dims,
                        rows,
                        ports.step.tensor(),
                        routing.tensor(),
                        late,
                        None,
                    )
                }
                (ExpertEntries::Plain { .. }, None) => {
                    let up_dims = [
                        e_dims,
                        &[
                            ("US", stacks.up_scale.extent.clone()),
                            ("UR", stacks.up_scale.rows.clone()),
                        ],
                        &map_dimension,
                    ]
                    .concat();
                    let expert_up_arg = if hits_slice {
                        (&expert_up_hits).into()
                    } else {
                        stacks.up.tensor().into()
                    };
                    layer.up_part_mode(
                        graph,
                        routed_up::WorkflowArgs {
                            normalized: (&input_for_up).into(),
                            routes: routes.tensor().into(),
                            sources: (&reads.sources).into(),
                            expert_up: expert_up_arg,
                            tier_up: (&reads.tier.up).into(),
                            up_scale: (&stacks.up_scale.tensor).into(),
                            activation,
                        },
                        &up_dims,
                        rows,
                        ports.step.tensor(),
                        routing.tensor(),
                        late,
                        None,
                    )
                }
                _ => Err("general routed experts and their kernel entries disagree".into()),
            }
        };
        let hits_late = if direct_tier { 3 } else { 2 };
        let hit_product = expand_part(graph, layer, &front_reads, &hits_expert_dims, true, hits_late)?;
        let hit_product_rht = match rht_cfg {
            Some((rht_entry, seed, layer)) => Some(apply_rht_3d(
                graph,
                rht_entry,
                &hit_product,
                rows,
                &shape.selected,
                &shape.intermediate,
                seed,
                layer,
                magnitude_kernels::constants::RHT_ROLE_DOWN as u32,
            )?),
            None => None,
        };
        let hit_product_arg: seismic::WorkflowTensorRef<'_> = match &hit_product_rht {
            Some(view) => view.into(),
            None => (&hit_product).into(),
        };
        let Some((BankCombineEntry::General { project, sited }, site_dimensions)) = layer.site_combine() else {
            return Err("unified split-hits decode requires general site_combine entries".into());
        };
        let hit_down_dimensions = [
            hits_expert_dims.as_slice(),
            &[
                ("DS", stacks.down_scale.extent.clone()),
                ("DR", stacks.down_scale.rows.clone()),
            ],
            &map_dimension,
            &[("FLIGHT", layer.numbers().flight.clone()), ("P", layer.numbers().choices.clone())],
        ]
        .concat();
        let down_dimensions = [
            expert_dims.as_slice(),
            &[
                ("DS", stacks.down_scale.extent.clone()),
                ("DR", stacks.down_scale.rows.clone()),
            ],
            &map_dimension,
            &[("FLIGHT", layer.numbers().flight.clone()), ("P", layer.numbers().choices.clone())],
        ]
        .concat();
        let project_entry = G::pick(project, rows);
        let mut published = graph.local_for(project_entry, "published", &hit_down_dimensions)?;
        graph.enqueue(
            project_entry,
            &hit_down_dimensions,
            routed_down_project::WorkflowArgs {
                product: hit_product_arg,
                routes: routes.tensor().into(),
                sources: (&front_reads.sources).into(),
                expert_down: (&expert_down_hits).into(),
                tier_down: (&front_reads.tier.down).into(),
                down_scale: (&stacks.down_scale.tensor).into(),
                routing: routing.tensor().into(),
                step: ports.step.tensor().into(),
                mode: if direct_tier { 0 } else { 1 }.into(),
                published: published.tensor_mut().into(),
            },
        )?;
        if direct_tier {
            // Site publication was already emitted once in
            // `begin_unified_decode_general` (`publish_site_unless_whole` or
            // `site_request`); do not emit a duplicate `Publish` here.
            // Single-wave gate under `direct_tier`: `DecodeHits` (`late == 3`,
            // `mode == 0`) already computed both VRAM hits (`>= 0`) and direct
            // zero-copy HostTier misses (`<= -2`), so `DecodeReactor` lands
            // only NVMe file misses (`-1`) into `file_sources`.
            let front_done = layer.signal_decode_front_done(graph);
            let land_gate = graph.timeline(seismic::timeline::Wait);
            layer.record_unified_decode(
                front_sources,
                front_sources_host,
                back_sources,
                file_sources,
                ready_slot,
                front_done,
                land_gate,
                None,
                None,
                false,
                true,
            );
        } else {
            let front_done = layer.signal_decode_front_done(graph);
            // Stage 1 gate: opens immediately after Phase A (HostTier) CE DMA,
            // BEFORE Phase B NVMe reads complete so `DecodeBack_Host` overlaps
            // 100% with Phase B NVMe + PCIe H2D.
            let land_gate = graph.timeline(seismic::timeline::Wait);
            // DecodeBack_Host: Phase A HostTier misses only (`late == 3`, `mode == 2`,
            // early-return on `-1` for Hits & Phase B choices).
            let host_miss_product = expand_part(graph, layer, &back_reads, &expert_dims, false, 3)?;
            let host_miss_rht = match rht_cfg {
                Some((rht_entry, seed, layer)) => Some(apply_rht_3d(
                    graph,
                    rht_entry,
                    &host_miss_product,
                    rows,
                    &shape.selected,
                    &shape.intermediate,
                    seed,
                    layer,
                    magnitude_kernels::constants::RHT_ROLE_DOWN as u32,
                )?),
                None => None,
            };
            let host_miss_arg: seismic::WorkflowTensorRef<'_> = match &host_miss_rht {
                Some(view) => view.into(),
                None => (&host_miss_product).into(),
            };
            graph.enqueue(
                project_entry,
                &down_dimensions,
                routed_down_project::WorkflowArgs {
                    product: host_miss_arg,
                    routes: routes.tensor().into(),
                    sources: (&back_reads.sources).into(),
                    expert_down: stacks.down.tensor().into(),
                    tier_down: (&back_reads.tier.down).into(),
                    down_scale: (&stacks.down_scale.tensor).into(),
                    routing: routing.tensor().into(),
                    step: ports.step.tensor().into(),
                    mode: 2.into(),
                    published: published.tensor_mut().into(),
                },
            )?;
            // Wave 1 completion signal: proves `DecodeBack_Host` finished reading
            // all Wave 1 VRAM slots so `DecodeReactor` can safely reclaim and reuse
            // them for Wave 2 (`DecodeBack_File`) whenever a layer's misses exceed
            // available VRAM slots.
            let host_done = graph.timeline(seismic::timeline::Signal);
            // Stage 2 gate: opens after Phase B (NVMe) / Wave 2 CE DMA completes.
            let file_gate = graph.timeline(seismic::timeline::Wait);
            layer.record_unified_decode(
                front_sources,
                front_sources_host,
                back_sources,
                file_sources,
                ready_slot,
                front_done,
                land_gate,
                Some(host_done),
                Some(file_gate),
                true,
                false,
            );
        }
        // DecodeBack_File: Phase B NVMe misses only (`late == 3`, `mode == 2`,
        // early-return in <3 us when `!file_pending` and all entries are `-1`).
        let file_miss_product = expand_part(graph, layer, &file_reads, &expert_dims, false, 3)?;
        let file_miss_rht = match rht_cfg {
            Some((rht_entry, seed, layer)) => Some(apply_rht_3d(
                graph,
                rht_entry,
                &file_miss_product,
                rows,
                &shape.selected,
                &shape.intermediate,
                seed,
                layer,
                magnitude_kernels::constants::RHT_ROLE_DOWN as u32,
            )?),
            None => None,
        };
        let file_miss_arg: seismic::WorkflowTensorRef<'_> = match &file_miss_rht {
            Some(view) => view.into(),
            None => (&file_miss_product).into(),
        };
        graph.enqueue(
            project_entry,
            &down_dimensions,
            routed_down_project::WorkflowArgs {
                product: file_miss_arg,
                routes: routes.tensor().into(),
                sources: (&file_reads.sources).into(),
                expert_down: stacks.down.tensor().into(),
                tier_down: (&file_reads.tier.down).into(),
                down_scale: (&stacks.down_scale.tensor).into(),
                routing: routing.tensor().into(),
                step: ports.step.tensor().into(),
                mode: 2.into(),
                published: published.tensor_mut().into(),
            },
        )?;
        let normed = match (expert_norm, &stacks.output_norm, form.expert_output_norm) {
            (Some(norm_entries), Some(norm_weight), Some(norm_eps)) => Some(apply_expert_norm_decode(
                graph,
                norm_entries.norm,
                published.tensor(),
                routes.tensor(),
                norm_weight,
                rows,
                shape,
                norm_eps.f32(),
                constants,
            )?),
            (None, None, None) => None,
            _ => return Err("expert output norm entries disagree with its weights".into()),
        };
        let mut site = ports.site.expect("split-hits unified decode binds Site").into_combine();
        layer.park_site(graph);
        let published_arg = match &normed {
            Some(view) => view.into(),
            None => published.tensor().into(),
        };
        let routed = graph
            .enqueue(
                sited,
                &[
                    &[
                        expert_dims[0].clone(),
                        expert_dims[1].clone(),
                        expert_dims[3].clone(),
                        expert_dims[4].clone(),
                        map_dimension[0].clone(),
                    ],
                    site_dimensions.as_slice(),
                ]
                .concat(),
                routed_down_sited::WorkflowArgs {
                    base: (&base.onto).into(),
                    published: published_arg,
                    sources: (&back_reads.sources).into(),
                    weights: route_weights.tensor().into(),
                    step: ports.step.tensor().into(),
                    site: site.table.tensor_mut().into(),
                    site_output: site.output.tensor().into(),
                },
            )?
            .value;
        let output = base.finish(
            graph,
            latent_up,
            latent_norm,
            planned,
            scope,
            weights,
            constants,
            routed,
            rows,
            form,
            shape,
        )?;
        return Ok((output, ports.inputs.take()));
    }
    // Non-split-hits general routed (e.g. up-only or unsited): wait for `land_gate`,
    // then run expansion + combine over unmasked `back_sources`.
    let front_done = layer.signal_decode_front_done(graph);
    let land_gate = graph.timeline(seismic::timeline::Wait);
    layer.record_unified_decode(
        front_sources,
        front_sources_host,
        back_sources,
        file_sources,
        ready_slot,
        front_done,
        land_gate,
        None,
        None,
        false,
        false,
    );
    let product = match (experts, stacks.gate.as_ref()) {
        (ExpertEntries::Gated { decode, .. }, Some((expert_gate, gate_scale))) => {
            let glu_limit = crate::operators::GluLimitBinding::new(routes.tensor(), form.experts_expansion.limit);
            let gate_up_dims = [
                expert_dims.as_slice(),
                &[
                    ("GS", gate_scale.extent.clone()),
                    ("GR", gate_scale.rows.clone()),
                    ("US", stacks.up_scale.extent.clone()),
                    ("UR", stacks.up_scale.rows.clone()),
                    glu_limit.dim(),
                    ("RHT", Dim::from(0u64)),
                ],
                &map_dimension,
            ]
            .concat();
            let tier_gate = back_reads.tier.gate.as_ref().ok_or("a gated layer's reads lack its gate")?;
            let rht_zero = crate::operators::rht_mode(routes.tensor(), 0);
            graph
                .enqueue(
                    G::pick(decode, rows),
                    &gate_up_dims,
                    routed_gate_up::WorkflowArgs {
                        normalized: (&input_for_up).into(),
                        routes: routes.tensor().into(),
                        sources: (&back_reads.sources).into(),
                        expert_gate: expert_gate.tensor().into(),
                        expert_up: stacks.up.tensor().into(),
                        tier_gate: tier_gate.into(),
                        tier_up: (&back_reads.tier.up).into(),
                        activation,
                        gate_scale: (&gate_scale.tensor).into(),
                        up_scale: (&stacks.up_scale.tensor).into(),
                        glu_limit: glu_limit.port().into(),
                        rht: (&rht_zero).into(),
                    },
                )?
                .value
        }
        (ExpertEntries::Plain { decode, .. }, None) => {
            let up_dims = [
                expert_dims.as_slice(),
                &[
                    ("US", stacks.up_scale.extent.clone()),
                    ("UR", stacks.up_scale.rows.clone()),
                ],
                &map_dimension,
            ]
            .concat();
            graph
                .enqueue(
                    G::pick(decode, rows),
                    &up_dims,
                    routed_up::WorkflowArgs {
                        normalized: (&input_for_up).into(),
                        routes: routes.tensor().into(),
                        sources: (&back_reads.sources).into(),
                        expert_up: stacks.up.tensor().into(),
                        tier_up: (&back_reads.tier.up).into(),
                        activation,
                        up_scale: (&stacks.up_scale.tensor).into(),
                    },
                )?
                .value
        }
        _ => return Err("general routed experts and their kernel entries disagree".into()),
    };
    let product_rht = match rht_cfg {
        Some((rht_entry, seed, layer)) => Some(apply_rht_3d(
            graph,
            rht_entry,
            &product,
            rows,
            &shape.selected,
            &shape.intermediate,
            seed,
            layer,
            magnitude_kernels::constants::RHT_ROLE_DOWN as u32,
        )?),
        None => None,
    };
    let product_arg = || -> seismic::WorkflowTensorRef<'_> {
        match &product_rht {
            Some(view) => view.into(),
            None => (&product).into(),
        }
    };
    let down_dimensions = [
        expert_dims.as_slice(),
        &[
            ("DS", stacks.down_scale.extent.clone()),
            ("DR", stacks.down_scale.rows.clone()),
        ],
        &map_dimension,
    ]
    .concat();
    let policy_words = ports.policy.tensor().clone();
    let routed = match (
        expert_norm,
        &stacks.output_norm,
        form.expert_output_norm,
        ports.site,
        layer.site_combine(),
    ) {
        (Some(norm_entries), Some(norm_weight), Some(norm_eps), Some(site), Some((BankCombineEntry::General { project, sited }, site_dimensions))) => {
            let mut site = site.into_combine();
            let project_dims = [
                down_dimensions.as_slice(),
                &[("FLIGHT", layer.numbers().flight.clone()), ("P", layer.numbers().choices.clone())],
            ]
            .concat();
            let project_entry = G::pick(project, rows);
            let mut published = graph.local_for(project_entry, "published", &project_dims)?;
            graph.enqueue(
                project_entry,
                &project_dims,
                routed_down_project::WorkflowArgs {
                    product: product_arg(),
                    routes: routes.tensor().into(),
                    sources: (&back_reads.sources).into(),
                    expert_down: stacks.down.tensor().into(),
                    tier_down: (&back_reads.tier.down).into(),
                    down_scale: (&stacks.down_scale.tensor).into(),
                    routing: routing.tensor().into(),
                    step: ports.step.tensor().into(),
                    mode: 0.into(),
                    published: published.tensor_mut().into(),
                },
            )?;
            let normed = apply_expert_norm_decode(
                graph,
                norm_entries.norm,
                published.tensor(),
                routes.tensor(),
                norm_weight,
                rows,
                shape,
                norm_eps.f32(),
                constants,
            )?;
            layer.park_site(graph);
            graph
                .enqueue(
                    sited,
                    &[
                        &[
                            expert_dims[0].clone(),
                            expert_dims[1].clone(),
                            expert_dims[3].clone(),
                            expert_dims[4].clone(),
                            map_dimension[0].clone(),
                        ],
                        site_dimensions.as_slice(),
                    ]
                    .concat(),
                    routed_down_sited::WorkflowArgs {
                        base: (&base.onto).into(),
                        published: (&normed).into(),
                        sources: (&back_reads.sources).into(),
                        weights: route_weights.tensor().into(),
                        step: ports.step.tensor().into(),
                        site: site.table.tensor_mut().into(),
                        site_output: site.output.tensor().into(),
                    },
                )?
                .value
        }
        (Some(norm_entries), Some(norm_weight), Some(norm_eps), None, _) => {
            let project = layer
                .general_combine()
                .map_or(norm_entries.project, |(project, _)| project);
            decode_down_norm_unsited(
                graph,
                project,
                norm_entries.combine,
                &down_dimensions,
                layer.numbers().flight.clone(),
                layer.numbers().choices.clone(),
                routing.tensor(),
                ports.step.tensor(),
                product_arg(),
                routes.tensor(),
                &back_reads.sources,
                stacks.down.tensor(),
                &back_reads.tier.down,
                &stacks.down_scale.tensor,
                &base.onto,
                route_weights.tensor(),
                norm_weight,
                &shape.experts,
                norm_eps.f32(),
                rows,
                shape,
            )?
        }
        (None, None, None, Some(site), Some((BankCombineEntry::General { project, sited }, site_dimensions))) => {
            let mut site = site.into_combine();
            let project_dims = [
                down_dimensions.as_slice(),
                &[("FLIGHT", layer.numbers().flight.clone()), ("P", layer.numbers().choices.clone())],
            ]
            .concat();
            let project_entry = G::pick(project, rows);
            let mut published = graph.local_for(project_entry, "published", &project_dims)?;
            graph.enqueue(
                project_entry,
                &project_dims,
                routed_down_project::WorkflowArgs {
                    product: product_arg(),
                    routes: routes.tensor().into(),
                    sources: (&back_reads.sources).into(),
                    expert_down: stacks.down.tensor().into(),
                    tier_down: (&back_reads.tier.down).into(),
                    down_scale: (&stacks.down_scale.tensor).into(),
                    routing: routing.tensor().into(),
                    step: ports.step.tensor().into(),
                    mode: 0.into(),
                    published: published.tensor_mut().into(),
                },
            )?;
            layer.park_site(graph);
            graph
                .enqueue(
                    sited,
                    &[
                        &[
                            expert_dims[0].clone(),
                            expert_dims[1].clone(),
                            expert_dims[3].clone(),
                            expert_dims[4].clone(),
                            map_dimension[0].clone(),
                        ],
                        site_dimensions.as_slice(),
                    ]
                    .concat(),
                    routed_down_sited::WorkflowArgs {
                        base: (&base.onto).into(),
                        published: published.tensor().into(),
                        sources: (&back_reads.sources).into(),
                        weights: route_weights.tensor().into(),
                        step: ports.step.tensor().into(),
                        site: site.table.tensor_mut().into(),
                        site_output: site.output.tensor().into(),
                    },
                )?
                .value
        }
        (None, None, None, _, _) => graph
            .enqueue(
                G::pick(down, rows),
                &down_dimensions,
                routed_down::WorkflowArgs {
                    base: (&base.onto).into(),
                    product: product_arg(),
                    routes: routes.tensor().into(),
                    sources: (&back_reads.sources).into(),
                    weights: route_weights.tensor().into(),
                    expert_down: stacks.down.tensor().into(),
                    tier_down: (&back_reads.tier.down).into(),
                    down_scale: (&stacks.down_scale.tensor).into(),
                    policy: (&policy_words).into(),
                },
            )?
            .value,
        _ => return Err("expert output norm entries disagree with its weights".into()),
    };
    let output = base.finish(
        graph,
        latent_up,
        latent_norm,
        planned,
        scope,
        weights,
        constants,
        routed,
        rows,
        form,
        shape,
    )?;
    Ok((output, ports.inputs.take()))
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn general_split_combine<'a, G: GraphDraft + 'a, W: PlannedWeights + ?Sized>(
    graph: &mut G,
    layer: &mut StreamedLayer<'_, 'a, G, W>,
    mut ports: super::streamed::DecodePorts,
    down: G::Ranged<'a, routed_down::Entry>,
    down_dimensions: &[(&str, Dim)],
    dimensions: &[(&str, Dim)],
    resident_args: Option<routed_down::WorkflowArgs<'_>>,
    base_onto: &WorkflowTensor,
    published: &WorkflowTensor,
    routes: &WorkflowTensor,
    sources: &seismic::WorkflowTensorView,
    weights_tensor: &WorkflowTensor,
    expert_norm: Option<(
        ExpertOutputNormEntries<'a, G>,
        &WorkflowTensor,
        Argument<f32>,
    )>,
    shape: &GeneralRoutedNumbers,
    rows: &Dim,
    constants: &mut Vec<GraphConstant>,
) -> Result<(Option<StepInputs>, WorkflowTensor), GraphError> {
    let sequence = ports.inputs.take();
    let (_, sited_entry) = layer
        .general_combine()
        .ok_or("split_published requires general combine entries")?;
    let xs = down_dimensions
        .iter()
        .find(|(name, _)| *name == "XS")
        .cloned()
        .ok_or("routed_down_sited missing XS dimension")?;
    let expert_hidden = &shape.expert_hidden;
    if let Some((norm_entries, norm_weight, norm_epsilon)) = expert_norm {
        let summed = match &mut ports.site {
            Some(site) => {
                let normed = apply_expert_norm_decode(
                    graph,
                    norm_entries.norm,
                    published,
                    routes,
                    norm_weight,
                    rows,
                    shape,
                    norm_epsilon,
                    constants,
                )?;
                let site_dimensions = [
                    ("FLIGHT", layer.numbers().site_slots.clone()),
                    ("SW", layer.numbers().site_width.clone()),
                ];
                layer.park_site(graph);
                graph
                    .enqueue(
                        sited_entry,
                        &[
                            &[
                                dimensions[0].clone(),
                                dimensions[1].clone(),
                                dimensions[3].clone(),
                                dimensions[4].clone(),
                                xs,
                            ],
                            site_dimensions.as_slice(),
                        ]
                        .concat(),
                        routed_down_sited::WorkflowArgs {
                            base: base_onto.into(),
                            published: (&normed).into(),
                            sources: sources.into(),
                            weights: weights_tensor.into(),
                            step: ports.step.tensor().into(),
                            site: site.table.tensor_mut().into(),
                            site_output: site.output.tensor().into(),
                        },
                    )?
                    .value
            }
            None => graph
                .enqueue(
                    norm_entries.combine,
                    &[
                        ("M", rows.clone()),
                        ("H", shape.expert_hidden.clone()),
                        ("K", shape.selected.clone()),
                        ("E", shape.experts.clone()),
                    ],
                    routed_down_norm_combine::WorkflowArgs {
                        base: base_onto.into(),
                        published: published.into(),
                        routes: routes.into(),
                        weights: weights_tensor.into(),
                        norm: norm_weight.into(),
                        epsilon: norm_epsilon,
                    },
                )?
                .value,
        };
        return Ok((sequence, summed));
    }
    let combine_policy = if ports.site.is_some() {
        magnitude_kernels::constants::POLICY_WHOLE
    } else {
        magnitude_kernels::constants::POLICY_RESOLVED
    };
    let resident = graph
        .enqueue_under(
            G::pick(down, rows),
            down_dimensions,
            resident_args.ok_or("general_split_combine without expert_norm requires resident_args")?,
            &ports.policy,
            combine_policy,
            LaunchEncoding::WhileSet,
        )?
        .value;
    let (site_dimensions, mut empty_site, empty_site_output) = match &ports.site {
        Some(_) => (
            [("FLIGHT", layer.numbers().site_slots.clone()), ("SW", layer.numbers().site_width.clone())],
            None,
            None,
        ),
        None => (
            [("FLIGHT", Dim::from(0)), ("SW", Dim::from(0))],
            Some(GraphConstant::empty_port(graph, Element::i32(), &[Dim::from(0), Dim::from(0)], constants)?),
            Some(GraphConstant::empty_of(
                graph,
                Element::f32(),
                &[
                    Dim::from(0),
                    Dim::from(magnitude_kernels::constants::VERIFY_ROWS),
                    expert_hidden.clone(),
                ],
                constants,
            )?),
        ),
    };
    layer.park_site(graph);
    let (site_ref, site_output_ref) = match &mut ports.site {
        Some(site) => (site.table.tensor_mut().into(), site.output.tensor().into()),
        None => (
            empty_site.as_mut().unwrap().tensor_mut().into(),
            empty_site_output.as_ref().unwrap().into(),
        ),
    };
    let summed = graph
        .enqueue_under(
            sited_entry,
            &[
                &[
                    dimensions[0].clone(),
                    dimensions[1].clone(),
                    dimensions[3].clone(),
                    dimensions[4].clone(),
                    xs,
                ],
                site_dimensions.as_slice(),
            ]
            .concat(),
            routed_down_sited::WorkflowArgs {
                base: base_onto.into(),
                published: published.into(),
                sources: sources.into(),
                weights: weights_tensor.into(),
                step: ports.step.tensor().into(),
                site: site_ref,
                site_output: site_output_ref,
            },
            &ports.policy,
            combine_policy,
            LaunchEncoding::WhileClear,
        )?
        .value;
    graph.share(&summed, &resident)?;
    Ok((sequence, resident))
}

/// Finish a latent-width EP AllReduced routed sum `[M, latent_width] f32`:
/// compute the replicated `shared` expert onto `root` (`residual` for
/// `RoutedSum::Residual` or zeros for `RoutedSum::Branch`), apply `LatentNorm`,
/// and project up via `LatentUp` onto that base.
#[allow(clippy::too_many_arguments)]
pub(crate) fn general_routed_latent_finish<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: GeneralRoutedGraphEntries<'a, G>,
    topology: &GeneralRoutedTopology,
    numbers: &GeneralRoutedLayer,
    planned: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    residual: Option<&WorkflowTensor>,
    sum: RoutedSum,
    routed_latent: WorkflowTensor,
    rows: &Dim,
    epsilon: Argument<f32>,
) -> Result<WorkflowTensor, GraphError> {
    let (form, shape) = (&topology.form, &numbers.shape);
    let (base, row_table) = SumBase::of_base(
        graph,
        entries.shared,
        SharedContext {
            plain_input: entries.select.is_plain(),
            normalized: None,
            rotated_up: None,
            shared_coeff: None,
            rht: entries.rht,
            shared_rht: entries.shared_rht,
            shared_gate: entries.shared_gate,
        },
        planned,
        scope,
        weights,
        constants,
        residual,
        sum,
        rows,
        form,
        shape,
        epsilon,
        None,
        form.latent,
    )?;
    let sum_base = SumBase {
        base: Some(base),
        onto: routed_latent.clone(),
        row_table,
        latent: form.latent,
    };
    let latent_up = entries.latent.map(|(_, up)| up);
    sum_base.finish(
        graph,
        latent_up,
        entries.latent_norm,
        planned,
        scope,
        weights,
        constants,
        routed_latent,
        rows,
        form,
        shape,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn general_routed<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: GeneralRoutedGraphEntries<'a, G>,
    bank: LayerBank<'_, 'a, G>,
    topology: &GeneralRoutedTopology,
    numbers: &GeneralRoutedLayer,
    planned: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    residual: Option<&WorkflowTensor>,
    target: RoutedTarget,
    rows: &Dim,
    epsilon: Argument<f32>,
    options: GeneralRoutedOptions<'a, '_, G>,
) -> Result<(WorkflowTensor, Option<StepInputs>), GraphError> {
    let GeneralRoutedOptions {
        input: routed_input,
        split,
        owned,
        probe,
        probe_out,
        media_mask,
    } = options;
    let (sum, latent_partial_only) = match target {
        RoutedTarget::Full(sum) => (sum, false),
        RoutedTarget::LatentPartial => (RoutedSum::Branch, true),
    };
    let (form, shape) = (&topology.form, &numbers.shape);
    if form.shortcut_norm.is_some()
        && !matches!(split, Some(Split::Combine(..)))
        && matches!(routed_input, RoutedInput::Residual)
    {
        return Err("shortcut routed feed-forward requires a pre-mixer shortcut input".into());
    }
    let select_epsilon = form.shortcut_norm.map(Argument::f32).unwrap_or(epsilon);
    let part = bank.stacks();
    let mut streamed = StreamedLayer::of(planned, &topology.bank, numbers.bank.as_ref(), scope, bank)?;
    let decode = decodes(rows);
    let scratch = streamed.is_some() && !decode;
    let GeneralRoutedGraphEntries {
        select,
        experts,
        down,
        group,
        scatter,
        shared,
        latent,
        latent_norm,
        expert_norm,
        rht,
        shared_rht,
        shared_gate,
        ..
    } = entries;
    let (latent_down, latent_up) = (latent.map(|(down, _)| down), latent.map(|(_, up)| up));
    match (split, &mut streamed) {
        (None, _) if !scratch => {}
        (Some(Split::Front(crossing)), layer) if !decode => {
            let residual = residual.ok_or("a routed Front reads no residual")?;
            let select_input = match routed_input {
                RoutedInput::Residual => residual,
                RoutedInput::Shortcut(tensor) => tensor,
                RoutedInput::Prepared(_) => {
                    return Err("prepared unified decode front passed to non-decode routed Front".into());
                }
            };
            let selection = Selection::of(
                graph,
                planned,
                scope,
                weights,
                constants,
                form,
                shape,
                select.is_plain(),
                media_mask,
            )?;
            let Crossing { routes, weights: route_weights, normalized: into, .. } = crossing;
            let (masked_routes, normalized) = if let Some(own) = owned {
                if own.rebase {
                    return Err("streamed general routed Front requires global-ID ownership (rebase = false)".into());
                }
                let dimensions = if select.is_plain() {
                    selection.plain_route_dimensions(shape, rows)
                } else {
                    selection.dimensions(shape, rows)
                };
                let mut routes_local = select.local_routes(graph, &dimensions)?;
                let (normalized, _) = selection.select(
                    graph,
                    select,
                    select_input,
                    [&mut routes_local, route_weights],
                    form,
                    shape,
                    rows,
                    select_epsilon,
                )?;
                let masked = own.filter_routes(graph, rows, &shape.selected, routes_local.tensor())?;
                graph.store(&masked, routes)?;
                (masked, normalized)
            } else {
                let (normalized, _) = selection.select(
                    graph,
                    select,
                    select_input,
                    [routes, route_weights],
                    form,
                    shape,
                    rows,
                    select_epsilon,
                )?;
                (routes.tensor().clone(), normalized)
            };
            let input =
                expert_input(graph, latent_down, planned, scope, weights, constants, normalized, rows, form, shape)?;
            graph.store(&input, into)?;
            let sequence = match layer {
                Some(layer) => layer.request(graph, &masked_routes, rows, constants)?,
                None => None,
            };
            return Ok((residual.clone(), sequence));
        }
        // A back after its merge set's pass: its rows' experts are the pass's,
        // at the positions its rows of the merged positions name.
        (Some(Split::Combine(back, blocks)), _) if !decode => {
            let crossed_norm = (!form.latent)
                .then(|| back.crossing.shared_normalized.as_ref().map(|p| p.tensor()))
                .flatten();
            let shared_uses_crossed = crossed_norm.is_some()
                && form.shortcut_norm.is_none()
                && shared_rht.is_some_and(|r| r.rht_up && r.gated_up.is_some());
            if !latent_partial_only
                && residual.is_none()
                && ((!shared_uses_crossed && shared.is_some()) || !matches!(sum, RoutedSum::Branch))
            {
                return Err("a routed Combine reads no residual".into());
            }
            let output = combine(
                graph,
                shared,
                SharedContext {
                    plain_input: select.is_plain(),
                    normalized: crossed_norm,
                    rotated_up: None,
                    shared_coeff: None,
                    rht,
                    shared_rht,
                    shared_gate,
                },
                scatter,
                latent_up,
                latent_norm,
                planned,
                scope,
                weights,
                constants,
                residual,
                sum,
                &back.pass(blocks),
                back.crossing.weights.tensor(),
                rows,
                form,
                shape,
                epsilon,
                None,
                latent_partial_only,
            )?;
            return Ok((output, None));
        }
        _ => return Err("a routed layer's graph disagrees with how its experts are served".into()),
    };
    if decode {
        if let Some(layer) = streamed.as_mut().filter(|layer| layer.is_unified_decode()) {
            let residual = residual.ok_or("a routed unified decode layer reads no residual")?;
            return unified_decode_general(
                graph, layer, select, experts, down, shared, latent_down, latent_up, latent_norm,
                expert_norm, rht, shared_rht, shared_gate, planned, scope, part, weights, constants, residual,
                routed_input, sum, rows, form, shape, epsilon, probe, probe_out, media_mask,
                latent_partial_only,
            );
        }
    }
    let shortcut_input = match routed_input {
        RoutedInput::Residual => None,
        RoutedInput::Shortcut(tensor) => Some(tensor),
        RoutedInput::Prepared(_) => {
            return Err("prepared unified decode front passed to non-unified routed layer".into());
        }
    };
    let mut stacks = ExpertStacks::of(graph, planned, scope, weights, constants, form, part)?;
    if !decode {
        let residual = residual.ok_or("a routed prefill layer reads no residual")?;
        let select_input = shortcut_input.unwrap_or(residual);
        let selection = Selection::of(
            graph,
            planned,
            scope,
            weights,
            constants,
            form,
            shape,
            select.is_plain(),
            media_mask,
        )?;
        let dimensions = if select.is_plain() {
            selection.plain_route_dimensions(shape, rows)
        } else {
            selection.dimensions(shape, rows)
        };
        let mut routes = select.local_routes(graph, &dimensions)?;
        let mut route_weights = select.local_weights(graph, &dimensions)?;
        let (effective_routes, effective_weights) = select.apply_probe(
            graph,
            &dimensions,
            &routes,
            &route_weights,
            probe,
            probe_out,
        )?;
        let (normalized, shared_coeff) = selection.select(
            graph,
            select,
            select_input,
            [&mut routes, &mut route_weights],
            form,
            shape,
            rows,
            select_epsilon,
        )?;
        let input =
            expert_input(graph, latent_down, planned, scope, weights, constants, normalized, rows, form, shape)?;
        let pre_rotated = match rht_params::<G>(rht, form, shape)? {
            Some((rht_entry, seed, layer)) => Some(apply_rht_2d(
                graph,
                rht_entry,
                &input,
                rows,
                &shape.expert_hidden,
                seed,
                layer,
                magnitude_kernels::constants::RHT_ROLE_UP as u32,
            )?),
            None => None,
        };
        let (group_routes, group_experts) = if let Some(own) = owned {
            let local_routes = own.filter_routes(graph, rows, &shape.selected, &effective_routes)?;
            let group_experts = if own.rebase { Dim::from(own.end - own.start) } else { shape.experts.clone() };
            (local_routes, group_experts)
        } else {
            (effective_routes, shape.experts.clone())
        };
        let pass = super::grouped::class(
            graph,
            group,
            [&group_routes, &input],
            stacks.tensors(),
            rows,
            [&group_experts, &shape.selected],
            constants,
            |graph, grouped| {
                expand(
                    graph,
                    experts,
                    expert_norm.map(|e| e.norm),
                    rht,
                    pre_rotated.as_ref(),
                    &stacks,
                    grouped,
                    form,
                    shape,
                    topology.chunk_div,
                )
            },
        )?;
        let output = combine(
            graph,
            shared,
            SharedContext {
                plain_input: select.is_plain(),
                normalized: (!form.latent).then_some(&input),
                rotated_up: (!form.latent).then_some(pre_rotated.as_ref()).flatten(),
                shared_coeff: shared_coeff.as_ref(),
                rht,
                shared_rht,
                shared_gate,
            },
            scatter,
            latent_up,
            latent_norm,
            planned,
            scope,
            weights,
            constants,
            Some(residual),
            sum,
            &pass,
            &effective_weights,
            rows,
            form,
            shape,
            epsilon,
            form.shortcut_norm.is_none().then_some(selection.norm),
            latent_partial_only,
        )?;
        return Ok((output, None));
    }
    if streamed.is_some() && probe.is_some_and(|p| p.force_routes || p.force_scores) {
        return Err("streamed general routed decode does not support forced router probe".into());
    }
    let residual = residual.ok_or("a routed decode layer reads no residual")?;
    let select_input = shortcut_input.unwrap_or(residual);
    let rht_cfg = rht_params::<G>(rht, form, shape)?;
    let (routes_tensor, weights_tensor, base, input, input_for_up, reads, experts_read, mut waiting) = {
            let plain_input = select.is_plain();
            let selection = Selection::of(
                graph,
                planned,
                scope,
                weights,
                constants,
                form,
                shape,
                plain_input,
                media_mask,
            )?;
            let dimensions = if plain_input {
                selection.plain_route_dimensions(shape, rows)
            } else {
                selection.dimensions(shape, rows)
            };
            let mut routes = select.local_routes(graph, &dimensions)?;
            let mut route_weights = select.local_weights(graph, &dimensions)?;
            let (effective_routes, effective_weights) = select.apply_probe(
                graph,
                &dimensions,
                &routes,
                &route_weights,
                probe,
                probe_out,
            )?;
            // A bank-served launch selects, resolves and assigns each choice's
            // source, its landing launch sources the absent choices, and its decode reads
            // where the sources name (`E` = `BANK`); a resident one reads the expert
            // stacks by expert.
            // The streamed layer and what its route leaves its later entries.
            let (routes_tensor, normalized, shared_coeff, reads, experts_read, waiting) = match &mut streamed {
                Some(layer) => {
                    let bank = layer.numbers();
                    let mut ports = layer.decode_ports(graph, rows, constants)?;
                    let mut routing = layer.part(graph, BankPart::Routing)?;
                    let mut front = layer.part(graph, BankPart::Front)?;
                    let tier = layer.route_tier(graph, &ports, constants)?;
                    let mut keys = layer.route_keys(graph)?;
                    let (normalized, shared_coeff, locals) = if plain_input {
                        let sited_mode = ports.sited();
                        let (normalized, shared_coeff, owned_sources) = enqueue_plain_streamed_route(
                            graph,
                            layer,
                            &mut ports,
                            &tier,
                            &mut routing,
                            &mut keys,
                            &mut front,
                            None,
                            &selection,
                            &dimensions,
                            select_input,
                            &mut routes,
                            &mut route_weights,
                            rows,
                            form,
                            shape,
                            select_epsilon,
                            sited_mode,
                            constants,
                        )?;
                        layer.publish_site_early(graph, &ports.policy)?;
                        (
                            normalized,
                            shared_coeff,
                            RouteLocals {
                                sources: owned_sources.expect("allocated local sources"),
                            },
                        )
                    } else {
                        let Selection {
                            norm,
                            router_norm,
                            router,
                            bias,
                            media,
                            expert_scale,
                            ..
                        } = &selection;
                        let bias = bias
                            .as_ref()
                            .ok_or("streamed general routed select requires selection bias")?;
                        let (media_bias, media_mask) = media
                            .as_ref()
                            .ok_or("streamed general routed select requires media bias/mask ports")?;
                        let BankRoute::General { select: route, .. } = layer.route() else {
                            return Err("a general layer's bank holds another form's route".into());
                        };
                        let select_dims = [
                            dimensions.as_slice(),
                            &[
                                ("FW", bank.file_width.clone()),
                                ("FLIGHT", bank.flight.clone()),
                                ("RING", bank.ring_words.clone()),
                                ("GM", bank.map_words.clone()),
                                ("TM", tier.experts.clone()),
                                ("P", bank.choices.clone()),
                            ],
                        ]
                        .concat();
                        // The step's sources, which the selection writes and its later
                        // entries read.
                        let mut locals =
                            RouteLocals { sources: graph.local_for(route, "sources", &select_dims)? };
                        let score = scalar(&shape.score, "a route's score code")?;
                        let selected = graph.enqueue(
                            route,
                            &select_dims,
                            routed_select_streamed::WorkflowArgs {
                                residual: select_input.into(),
                                norm: norm.into(),
                                router_norm: router_norm.into(),
                                router: router.into(),
                                bias: bias.into(),
                                media_bias: media_bias.into(),
                                media_mask: media_mask.into(),
                                expert_scale: (&expert_scale.tensor).into(),
                                routes: routes.tensor_mut().into(),
                                weights: route_weights.tensor_mut().into(),
                                epsilon: select_epsilon,
                                score,
                                normalization: scalar(&shape.normalization, "a route's normalization code")?,
                                normalization_epsilon: form.normalization_epsilon.f32(),
                                scale: form.scale.f32(),
                                map: ports.map.tensor().into(),
                                tier: (&tier.map).into(),
                                policy: ports.policy.tensor().into(),
                                sited: (ports.sited()).into(),
                                step: ports.step.tensor().into(),
                                file: ports.file.tensor_mut().into(),
                                sources: locals.sources.tensor_mut().into(),
                                routing: routing.tensor_mut().into(),
                                keys: keys.tensor_mut().into(),
                                front: front.tensor_mut().into(),
                                land_grid: ports.land_grid.tensor_mut().into(),
                                land_groups: layer.land_groups().into(),
                            },
                        )?;
                        (selected.value, None, locals)
                    };
                    let reads = layer.reads(graph, &ports, &locals, constants)?;
                    (effective_routes, normalized, shared_coeff, reads, bank.records.clone(), Some((layer, RoutedStep { ports, locals, routing })))
                }
                None => {
                    let (normalized, shared_coeff) = selection.select(
                        graph,
                        select,
                        select_input,
                        [&mut routes, &mut route_weights],
                        form,
                        shape,
                        rows,
                        select_epsilon,
                    )?;
                    let stacks = RecordTensors {
                        gate: stacks.gate.as_ref().map(|(gate, _)| gate.tensor()),
                        up: stacks.up.tensor(),
                        down: stacks.down.tensor(),
                    };
                    let reads = DecodeReads::resident(graph, rows, &shape.selected, stacks, constants)?;
                    if let Some(own) = owned {
                        if !own.rebase {
                            return Err("resident ExpertOwned general decode requires rebase = true".into());
                        }
                        let local_routes = own.filter_routes(graph, rows, &shape.selected, &effective_routes)?;
                        (local_routes, normalized, shared_coeff, reads, Dim::from(own.end - own.start), None)
                    } else {
                        (effective_routes, normalized, shared_coeff, reads, shape.experts.clone(), None)
                    }
                }
            };
            let input =
                expert_input(graph, latent_down, planned, scope, weights, constants, normalized, rows, form, shape)?;
            let input_for_up = match rht_cfg {
                Some((rht_entry, seed, layer)) => apply_rht_2d(
                    graph,
                    rht_entry,
                    &input,
                    rows,
                    &shape.expert_hidden,
                    seed,
                    layer,
                    magnitude_kernels::constants::RHT_ROLE_UP as u32,
                )?,
                None => input.clone(),
            };
            // Enqueue the shared expert (`SumBase::of`) immediately after
            // `routed_select_streamed` and before `layer.gate_up` so the
            // shared expert overlaps 100% with the host's SSD read.
            let base = if latent_partial_only {
                SumBase::latent_only(graph, constants, rows, form, shape)?
            } else {
                SumBase::of(
                    graph,
                    shared,
                    SharedContext {
                        plain_input,
                        normalized: (!form.latent).then_some(&input),
                        rotated_up: (!form.latent && rht_cfg.is_some()).then_some(&input_for_up),
                        shared_coeff: shared_coeff.as_ref(),
                        rht,
                        shared_rht,
                        shared_gate,
                    },
                    planned,
                    scope,
                    weights,
                    constants,
                    Some(residual),
                    sum,
                    rows,
                    form,
                    shape,
                    epsilon,
                    form.shortcut_norm.is_none().then(|| selection.norm.clone()),
                )?
            };
            (
                routes_tensor,
                effective_weights,
                base,
                input,
                input_for_up,
                reads,
                experts_read,
                waiting,
            )
        };
    let activation = scalar(&shape.activation, "an expert activation code")?;
    let mut dimensions = shape.expert_dimensions(rows);
    dimensions[2] = ("E", experts_read);
    let map_dimension = reads.dimensions();
    let up_scale = stacks.up_scale.clone();
    let down_scale_tensor = stacks.down_scale.tensor.clone();
    let expert_up = stacks.up.tensor().clone();
    let expert_down = stacks.down.tensor().clone();
    let gate = stacks.gate.as_ref().map(|(gate, scale)| (gate.tensor().clone(), scale.clone()));
    let down_dimensions = [
        dimensions.as_slice(),
        &[
            ("DS", stacks.down_scale.extent.clone()),
            ("DR", stacks.down_scale.rows.clone()),
        ],
        &map_dimension,
    ]
    .concat();
    // A bank-served launch waits for its absent choices, then requests the
    // CPU's (`StreamedLayer::wait`): its gated experts' gate/up (and
    // down_project when split combine is available) in two passes around the
    // wait; its up-only experts' after it.
    let choices = StepChoices { routes: &routes_tensor, weights: &weights_tensor, input: &input, rows };
    let (product, product_rht, split_published) = match (experts, gate) {
        (ExpertEntries::Gated { decode, .. }, Some((expert_gate, gate_scale))) => {
            let glu_limit = crate::operators::GluLimitBinding::new(&routes_tensor, form.experts_expansion.limit);
            let dimensions = [
                dimensions.as_slice(),
                &[
                    ("GS", gate_scale.extent.clone()),
                    ("GR", gate_scale.rows.clone()),
                    ("US", up_scale.extent.clone()),
                    ("UR", up_scale.rows.clone()),
                    glu_limit.dim(),
                    ("RHT", Dim::from(0u64)),
                ],
                &map_dimension,
            ]
            .concat();
            let tier_gate = reads.tier.gate.as_ref().ok_or("a gated layer's reads lack its gate")?;
            let rht_zero = crate::operators::rht_mode(&routes_tensor, 0);
            let args = || routed_gate_up::WorkflowArgs {
                normalized: (&input_for_up).into(),
                routes: (&routes_tensor).into(),
                sources: (&reads.sources).into(),
                expert_gate: (&expert_gate).into(),
                expert_up: (&expert_up).into(),
                tier_gate: tier_gate.into(),
                tier_up: (&reads.tier.up).into(),
                activation,
                gate_scale: (&gate_scale.tensor).into(),
                up_scale: (&up_scale.tensor).into(),
                glu_limit: glu_limit.port().into(),
                rht: (&rht_zero).into(),
            };
            let (product, product_rht, published) = match &mut waiting {
                Some((layer, step)) if layer.general_combine().is_some() => {
                    let (product_view, published) = layer.gate_up_and_down_project(
                        graph,
                        step,
                        ResidentGateUp { args, dimensions: &dimensions },
                        &down_dimensions,
                        &expert_down,
                        &reads.tier.down,
                        &down_scale_tensor,
                        &reads.sources,
                        stacks.records(),
                        &choices,
                        form.expert_output_norm.is_some(),
                        rht_cfg.map(|(entry, seed, layer)| {
                            (entry, seed, layer, &shape.selected, &shape.intermediate)
                        }),
                        constants,
                    )?;
                    (None, Some(product_view), Some(published))
                }
                Some((layer, step)) => (
                    Some(layer.gate_up(graph, step, ResidentGateUp { args, dimensions: &dimensions }, stacks.records(), &choices, constants)?),
                    None,
                    None,
                ),
                None => (Some(graph.enqueue(G::pick(decode, rows), &dimensions, args())?.value), None, None),
            };
            let product_rht = match (product.as_ref(), product_rht, rht_cfg) {
                (Some(raw), None, Some((rht_entry, seed, layer))) => Some(apply_rht_3d(
                    graph,
                    rht_entry,
                    raw,
                    rows,
                    &shape.selected,
                    &shape.intermediate,
                    seed,
                    layer,
                    magnitude_kernels::constants::RHT_ROLE_DOWN as u32,
                )?),
                (_, existing, _) => existing,
            };
            (product, product_rht, published)
        }
        (ExpertEntries::Plain { decode, .. }, None) => {
            let up_dimensions = [
                dimensions.as_slice(),
                &[
                    ("US", up_scale.extent.clone()),
                    ("UR", up_scale.rows.clone()),
                ],
                &map_dimension,
            ]
            .concat();
            let args = || routed_up::WorkflowArgs {
                normalized: (&input_for_up).into(),
                routes: (&routes_tensor).into(),
                sources: (&reads.sources).into(),
                expert_up: (&expert_up).into(),
                tier_up: (&reads.tier.up).into(),
                up_scale: (&up_scale.tensor).into(),
                activation,
            };
            let (product, product_rht, published) = match &mut waiting {
                Some((layer, step)) if layer.general_combine().is_some() && layer.has_up_part() => {
                    let (product_view, published) = layer.up_and_down_project(
                        graph,
                        step,
                        ResidentUp { args, dimensions: &up_dimensions },
                        &down_dimensions,
                        &expert_down,
                        &reads.tier.down,
                        &down_scale_tensor,
                        &reads.sources,
                        stacks.records(),
                        &choices,
                        form.expert_output_norm.is_some(),
                        rht_cfg.map(|(entry, seed, layer)| {
                            (entry, seed, layer, &shape.selected, &shape.intermediate)
                        }),
                        constants,
                    )?;
                    (None, Some(product_view), Some(published))
                }
                Some((layer, step)) if layer.has_up_part() => (
                    Some(layer.up(
                        graph,
                        step,
                        ResidentUp { args, dimensions: &up_dimensions },
                        stacks.records(),
                        &choices,
                        constants,
                    )?),
                    None,
                    None,
                ),
                Some((layer, step)) => {
                    layer.settle(graph, step, stacks.records(), &choices, constants)?;
                    (Some(graph.enqueue(G::pick(decode, rows), &up_dimensions, args())?.value), None, None)
                }
                None => (Some(graph.enqueue(G::pick(decode, rows), &up_dimensions, args())?.value), None, None),
            };
            let product_rht = match (product.as_ref(), product_rht, rht_cfg) {
                (Some(raw), None, Some((rht_entry, seed, layer))) => Some(apply_rht_3d(
                    graph,
                    rht_entry,
                    raw,
                    rows,
                    &shape.selected,
                    &shape.intermediate,
                    seed,
                    layer,
                    magnitude_kernels::constants::RHT_ROLE_DOWN as u32,
                )?),
                (_, existing, _) => existing,
            };
            (product, product_rht, published)
        }
        _ => return Err("expert entries disagree with its weights".into()),
    };
    let product_arg = || -> seismic::WorkflowTensorRef<'_> {
        match (&product_rht, &product) {
            (Some(view), _) => view.into(),
            (None, Some(tensor)) => tensor.into(),
            (None, None) => unreachable!("product or product_rht is always present"),
        }
    };
    let norm_info = match (expert_norm, &stacks.output_norm, form.expert_output_norm) {
        (Some(entries), Some(weight), Some(eps)) => Some((entries, weight, eps.f32())),
        (None, None, None) => None,
        _ => return Err("expert output norm entries disagree with its weights".into()),
    };
    let policy_words = if norm_info.is_none() {
        Some(match &reads.policy {
            Some(policy) => policy.clone(),
            None => {
                let constant = GraphConstant::i32(graph, &[0; magnitude_kernels::constants::POLICY_WORDS as usize])?;
                let tensor = constant.port().tensor().clone();
                constants.push(constant);
                tensor
            }
        })
    } else {
        None
    };
    let resident_args = || {
        policy_words.as_ref().map(|policy_words| routed_down::WorkflowArgs {
            base: (&base.onto).into(),
            product: product_arg(),
            routes: (&routes_tensor).into(),
            sources: (&reads.sources).into(),
            weights: (&weights_tensor).into(),
            expert_down: stacks.down.tensor().into(),
            tier_down: (&reads.tier.down).into(),
            down_scale: (&stacks.down_scale.tensor).into(),
            policy: policy_words.into(),
        })
    };
    let (sequence, routed) = match (waiting, split_published) {
        (Some((layer, RoutedStep { ports, .. })), Some(published)) => general_split_combine(
            graph,
            layer,
            ports,
            down,
            &down_dimensions,
            &dimensions,
            resident_args(),
            &base.onto,
            &published,
            &routes_tensor,
            &reads.sources,
            &weights_tensor,
            norm_info,
            shape,
            rows,
            constants,
        )?,
        (waiting, _) => {
            if let Some((norm_entries, norm_weight, norm_eps)) = norm_info {
                match waiting {
                    Some((layer, RoutedStep { mut ports, routing, .. })) => {
                        let sequence = ports.inputs.take();
                        let routed = match (ports.site, layer.site_combine()) {
                            (
                                Some(site),
                                Some((BankCombineEntry::General { project, sited }, site_dimensions)),
                            ) => {
                                let mut site = site.into_combine();
                                let project_dims = [
                                    down_dimensions.as_slice(),
                                    &[
                                        ("FLIGHT", layer.numbers().flight.clone()),
                                        ("P", layer.numbers().choices.clone()),
                                    ],
                                ]
                                .concat();
                                let project_entry = G::pick(project, rows);
                                let mut published =
                                    graph.local_for(project_entry, "published", &project_dims)?;
                                graph.enqueue(
                                    project_entry,
                                    &project_dims,
                                    routed_down_project::WorkflowArgs {
                                        product: product_arg(),
                                        routes: (&routes_tensor).into(),
                                        sources: (&reads.sources).into(),
                                        expert_down: stacks.down.tensor().into(),
                                        tier_down: (&reads.tier.down).into(),
                                        down_scale: (&stacks.down_scale.tensor).into(),
                                        routing: routing.tensor().into(),
                                        step: ports.step.tensor().into(),
                                        mode: 0.into(),
                                        published: published.tensor_mut().into(),
                                    },
                                )?;
                                let normed = apply_expert_norm_decode(
                                    graph,
                                    norm_entries.norm,
                                    published.tensor(),
                                    &routes_tensor,
                                    norm_weight,
                                    rows,
                                    shape,
                                    norm_eps,
                                    constants,
                                )?;
                                layer.park_site(graph);
                                graph
                                    .enqueue(
                                        sited,
                                        &[
                                            &[
                                                dimensions[0].clone(),
                                                dimensions[1].clone(),
                                                dimensions[3].clone(),
                                                dimensions[4].clone(),
                                                map_dimension[0].clone(),
                                            ],
                                            site_dimensions.as_slice(),
                                        ]
                                        .concat(),
                                        routed_down_sited::WorkflowArgs {
                                            base: (&base.onto).into(),
                                            published: (&normed).into(),
                                            sources: (&reads.sources).into(),
                                            weights: (&weights_tensor).into(),
                                            step: ports.step.tensor().into(),
                                            site: site.table.tensor_mut().into(),
                                            site_output: site.output.tensor().into(),
                                        },
                                    )?
                                    .value
                            }
                            _ => {
                                let project = layer
                                    .general_combine()
                                    .map_or(norm_entries.project, |(project, _)| project);
                                decode_down_norm_unsited(
                                    graph,
                                    project,
                                    norm_entries.combine,
                                    &down_dimensions,
                                    layer.numbers().flight.clone(),
                                    layer.numbers().choices.clone(),
                                    routing.tensor(),
                                    ports.step.tensor(),
                                    product_arg(),
                                    &routes_tensor,
                                    &reads.sources,
                                    stacks.down.tensor(),
                                    &reads.tier.down,
                                    &stacks.down_scale.tensor,
                                    &base.onto,
                                    &weights_tensor,
                                    norm_weight,
                                    &shape.experts,
                                    norm_eps,
                                    rows,
                                    shape,
                                )?
                            }
                        };
                        (sequence, routed)
                    }
                    None => {
                        let resident_norm_experts = if let Some(own) = owned {
                            if own.rebase {
                                Dim::from(own.end - own.start)
                            } else {
                                shape.experts.clone()
                            }
                        } else {
                            shape.experts.clone()
                        };
                        let empty_routing = GraphConstant::empty_of(
                            graph,
                            Element::i32(),
                            &[
                                Dim::from(0),
                                Dim::from(magnitude_kernels::constants::ROUTING_WORDS(0)),
                            ],
                            constants,
                        )?;
                        let step_const = GraphConstant::i32(
                            graph,
                            &[0; magnitude_kernels::constants::STEP_WORDS as usize],
                        )?;
                        let step_tensor = step_const.port().tensor().clone();
                        constants.push(step_const);
                        let routed = decode_down_norm_unsited(
                            graph,
                            norm_entries.project,
                            norm_entries.combine,
                            &down_dimensions,
                            Dim::from(0),
                            Dim::from(0),
                            &empty_routing,
                            &step_tensor,
                            product_arg(),
                            &routes_tensor,
                            &reads.sources,
                            stacks.down.tensor(),
                            &reads.tier.down,
                            &stacks.down_scale.tensor,
                            &base.onto,
                            &weights_tensor,
                            norm_weight,
                            &resident_norm_experts,
                            norm_eps,
                            rows,
                            shape,
                        )?;
                        (None, routed)
                    }
                }
            } else {
            let (sequence, sited) = match waiting {
                Some((layer, RoutedStep { mut ports, routing, .. })) => {
                    let sequence = ports.inputs.take();
                    (sequence, ports.site.map(|site| (layer, site.into_combine(), ports.policy, ports.step, Some(routing))))
                }
                None => (None, None),
            };
            let combine = sited.and_then(|(layer, site, policy, step, routing)| {
                layer.site_combine().map(|combine| (layer, site, combine, policy, step, routing))
            });
            let routed = match combine {
                Some((layer, mut site, (BankCombineEntry::General { project, sited }, site_dimensions), policy, step, routing)) => {
                    let whole = magnitude_kernels::constants::POLICY_WHOLE;
                    let resident = graph
                        .enqueue_under(
                            G::pick(down, rows),
                            &down_dimensions,
                            resident_args().expect("policy_words present when norm_info is None"),
                            &policy,
                            whole,
                            LaunchEncoding::WhileSet,
                        )?
                        .value;
                    let routing = match routing {
                        Some(routing) => routing,
                        None => layer.part(graph, BankPart::Routing)?,
                    };
                    let project_dims = [
                        down_dimensions.as_slice(),
                        &[("FLIGHT", layer.numbers().flight.clone()), ("P", layer.numbers().choices.clone())],
                    ]
                    .concat();
                    let project_entry = G::pick(project, rows);
                    let mut published = graph.local_for(project_entry, "published", &project_dims)?;
                    graph.enqueue_under(
                        project_entry,
                        &project_dims,
                        routed_down_project::WorkflowArgs {
                            product: product_arg(),
                            routes: (&routes_tensor).into(),
                            sources: (&reads.sources).into(),
                            expert_down: stacks.down.tensor().into(),
                            tier_down: (&reads.tier.down).into(),
                            down_scale: (&stacks.down_scale.tensor).into(),
                            routing: routing.tensor().into(),
                            step: step.tensor().into(),
                            mode: 0.into(),
                            published: published.tensor_mut().into(),
                        },
                        &policy,
                        whole,
                        LaunchEncoding::WhileClear,
                    )?;
                    layer.park_site(graph);
                    let summed = graph
                        .enqueue_under(
                            sited,
                            &[
                                &[
                                    dimensions[0].clone(),
                                    dimensions[1].clone(),
                                    dimensions[3].clone(),
                                    dimensions[4].clone(),
                                    map_dimension[0].clone(),
                                ],
                                site_dimensions.as_slice(),
                            ]
                            .concat(),
                            routed_down_sited::WorkflowArgs {
                                base: (&base.onto).into(),
                                published: published.tensor().into(),
                                sources: (&reads.sources).into(),
                                weights: (&weights_tensor).into(),
                                step: step.tensor().into(),
                                site: site.table.tensor_mut().into(),
                                site_output: site.output.tensor().into(),
                            },
                            &policy,
                            whole,
                            LaunchEncoding::WhileClear,
                        )?
                        .value;
                    graph.share(&summed, &resident)?;
                    resident
                }
                Some((_, _, (BankCombineEntry::Fused { .. } | BankCombineEntry::FusedInline(_), _), _, _, _)) => {
                    return Err("a general layer's bank holds another form's combine".into());
                }
                None => graph
                    .enqueue(
                        G::pick(down, rows),
                        &down_dimensions,
                        resident_args().expect("policy_words present when norm_info is None"),
                    )?
                    .value,
            };
            (sequence, routed)
            }
        }
    };
    let output = base.finish(
        graph,
        latent_up,
        latent_norm,
        planned,
        scope,
        weights,
        constants,
        routed,
        rows,
        form,
        shape,
    )?;
    Ok((output, sequence))
}

/// A merge set's pass over a general layer of `scope` (`OnceStage::Pass`): the
/// experts of the crossed rows the merged count names from the merged first
/// row, of the pass's `rows`, read where they live (`grouped::pass`), into
/// the merged ports.
#[allow(clippy::too_many_arguments)]
pub(crate) fn general_pass<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: GeneralRoutedGraphEntries<'a, G>,
    bank: LayerBank<'_, 'a, G>,
    topology: &GeneralRoutedTopology,
    numbers: &GeneralRoutedLayer,
    planned: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    ports: &mut PassPorts,
    blocks: &Dim,
    rows: &Dim,
) -> Result<WorkflowTensor, GraphError> {
    let (form, shape) = (&topology.form, &numbers.shape);
    let part = bank.stacks();
    let mut layer = StreamedLayer::of(planned, &topology.bank, numbers.bank.as_ref(), scope, bank)?;
    let stacks = ExpertStacks::of(graph, planned, scope, weights, constants, form, part)?;
    super::grouped::pass(
        graph,
        entries.group,
        layer.as_mut(),
        ports,
        blocks,
        stacks.tensors(),
        |tier| Ok(tier.as_ref().map(|_, port| port.tensor().clone())),
        rows,
        [&shape.experts, &shape.selected],
        constants,
        |graph, grouped| {
            expand(
                graph,
                entries.experts,
                entries.expert_norm.map(|e| e.norm),
                entries.rht,
                None,
                &stacks,
                grouped,
                form,
                shape,
                topology.chunk_div,
            )
        },
    )
}

