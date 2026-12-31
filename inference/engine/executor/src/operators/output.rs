//! Sublayer output tails (the contract's `OutputForm`). A residual tail is the
//! operator's own output entry, which projects and adds in one. A post-norm
//! tail projects into F32 rows (`project_rows`) and adds them through the
//! row op that normalizes each row first (`post_norm_residual`), since the
//! norm spans a whole output row that a column-tiled epilogue cannot form.

use crate::native::{GatedPostNormKernels, PostNormKernels, RangedKernels, SublayerOutput};
use crate::programs::graph::facts::Numbers;
use crate::programs::graph::{GraphError, draft::GraphDraft};
use crate::programs::native_target_graph::{PackedWeight, WeightOperands};
use crate::SublayerTail;
use magnitude_kernels::{gated_post_norm_residual, post_norm_residual, project_rows};
use seismic::{
    Argument, Dim, Element, EntryContract, NativeGraph, WorkflowTensor, WorkflowTensorRef,
};

/// A sublayer's output entries, with `E` the operator's own output entry;
/// each projection's by row range.
pub(crate) enum TailEntries<'a, G: GraphDraft + 'a, E: EntryContract + 'a> {
    Residual(G::Ranged<'a, E>),
    PostNorm(PostNormEntries<'a, G>),
    GatedPostNorm(GatedPostNormEntries<'a, G>),
}

impl<'a, G: GraphDraft + 'a, E: EntryContract + 'a> Copy for TailEntries<'a, G, E> {}
impl<'a, G: GraphDraft + 'a, E: EntryContract + 'a> Clone for TailEntries<'a, G, E> {
    fn clone(&self) -> Self {
        *self
    }
}

pub(crate) struct PostNormEntries<'a, G: GraphDraft + 'a> {
    pub project: G::Ranged<'a, project_rows::Entry>,
    pub residual: G::Binding<'a, post_norm_residual::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for PostNormEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for PostNormEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

pub(crate) struct GatedPostNormEntries<'a, G: GraphDraft + 'a> {
    pub project: G::Ranged<'a, project_rows::Entry>,
    pub residual: G::Binding<'a, gated_post_norm_residual::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for GatedPostNormEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for GatedPostNormEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, E: EntryContract + 'a> From<&'a SublayerOutput<RangedKernels<E>>>
    for TailEntries<'a, NativeGraph, E>
{
    fn from(output: &'a SublayerOutput<RangedKernels<E>>) -> Self {
        match output {
            SublayerOutput::Residual(kernel) => Self::Residual(kernel),
            SublayerOutput::PostNorm(PostNormKernels { project, residual }) => {
                Self::PostNorm(PostNormEntries { project, residual })
            }
            SublayerOutput::GatedPostNorm(GatedPostNormKernels { project, residual }) => {
                Self::GatedPostNorm(GatedPostNormEntries { project, residual })
            }
        }
    }
}

/// Entry element assignments of a post-norm tail from the program binding:
/// the output projection's weight and activation elements, and the norm's.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedPostNormEntries {
    project: [(&'static str, Element); 3],
    residual: [(&'static str, Element); 1],
}

impl CheckedPostNormEntries {
    pub(crate) fn new(weight: Element, activation: Element, norm: Element) -> Self {
        Self {
            project: [("A", activation), ("W", weight), ("Y", Element::f32())],
            residual: [("NW", norm)],
        }
    }

    pub(crate) fn entries<G: crate::programs::graph::draft::ElementBoundDraft>(
        &self,
    ) -> PostNormEntries<'_, G> {
        PostNormEntries {
            project: G::bind_ranged(&self.project),
            residual: G::bind(&self.residual),
        }
    }
}

/// Entry element assignments of a gated post-norm tail from the program binding:
/// the output projection's weight and activation elements, the norm's, and the
/// residual-scale gate's.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedGatedPostNormEntries {
    project: [(&'static str, Element); 3],
    residual: [(&'static str, Element); 2],
}

impl CheckedGatedPostNormEntries {
    pub(crate) fn new(weight: Element, activation: Element, norm: Element, gate: Element) -> Self {
        Self {
            project: [("A", activation), ("W", weight), ("Y", Element::f32())],
            residual: [("NW", norm), ("GW", gate)],
        }
    }

    pub(crate) fn entries<G: crate::programs::graph::draft::ElementBoundDraft>(
        &self,
    ) -> GatedPostNormEntries<'_, G> {
        GatedPostNormEntries {
            project: G::bind_ranged(&self.project),
            residual: G::bind(&self.residual),
        }
    }
}

/// Checked tail entries for any non-residual `SublayerTail`.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CheckedTailEntries {
    PostNorm(CheckedPostNormEntries),
    GatedPostNorm(CheckedGatedPostNormEntries),
}

impl CheckedTailEntries {
    pub(crate) fn from_tail(
        tail: SublayerTail,
        weight: Element,
        activation: Element,
    ) -> Option<Self> {
        match tail {
            SublayerTail::Residual => None,
            SublayerTail::PostNorm { norm, .. } => {
                Some(Self::PostNorm(CheckedPostNormEntries::new(weight, activation, norm)))
            }
            SublayerTail::GatedPostNorm { norm, gate } => Some(Self::GatedPostNorm(
                CheckedGatedPostNormEntries::new(weight, activation, norm, gate),
            )),
        }
    }

    pub(crate) fn tail_entries<'a, G: crate::programs::graph::draft::ElementBoundDraft + 'a, E: EntryContract + 'a>(
        this: &'a Option<Self>,
        residual: &'a [(&'static str, Element)],
    ) -> TailEntries<'a, G, E> {
        match this {
            None => TailEntries::Residual(G::bind_ranged(residual)),
            Some(Self::PostNorm(post_norm)) => TailEntries::PostNorm(post_norm.entries()),
            Some(Self::GatedPostNorm(gated)) => TailEntries::GatedPostNorm(gated.entries()),
        }
    }
}

/// Apply `post_norm_residual` to an already-computed F32 `[out, outputs]`
/// `projected` tensor and `residual`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn post_norm_tail<'a, G: GraphDraft + 'a, D: Into<Dim>>(
    graph: &mut G,
    entry: G::Binding<'a, post_norm_residual::Entry>,
    residual: &WorkflowTensor,
    projected: &WorkflowTensor,
    norm: &WorkflowTensor,
    out_rows: &WorkflowTensor,
    rows: D,
    out: D,
    outputs: D,
    epsilon: Argument<f32>,
    scale: Argument<f32>,
) -> Result<WorkflowTensor, GraphError> {
    let [rows, out, outputs] = [rows, out, outputs].map(Into::<Dim>::into);
    Ok(graph
        .enqueue(
            entry,
            &[("M", &rows), ("O", &out), ("D", &outputs)],
            post_norm_residual::WorkflowArgs {
                residual: residual.into(),
                projected: projected.into(),
                norm: norm.into(),
                out_rows: out_rows.into(),
                epsilon,
                scale,
            },
        )?
        .value)
}

/// Apply `gated_post_norm_residual` to an already-computed F32 `[out, outputs]`
/// `projected` tensor and `residual`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_post_norm_tail<'a, G: GraphDraft + 'a, D: Into<Dim>>(
    graph: &mut G,
    entry: G::Binding<'a, gated_post_norm_residual::Entry>,
    residual: &WorkflowTensor,
    projected: &WorkflowTensor,
    norm: &WorkflowTensor,
    gate: &WorkflowTensor,
    out_rows: &WorkflowTensor,
    rows: D,
    out: D,
    outputs: D,
    epsilon: Argument<f32>,
) -> Result<WorkflowTensor, GraphError> {
    let [rows, out, outputs] = [rows, out, outputs].map(Into::<Dim>::into);
    Ok(graph
        .enqueue(
            entry,
            &[("M", &rows), ("O", &out), ("D", &outputs)],
            gated_post_norm_residual::WorkflowArgs {
                residual: residual.into(),
                projected: projected.into(),
                norm: norm.into(),
                gate: gate.into(),
                out_rows: out_rows.into(),
                epsilon,
            },
        )?
        .value)
}

/// Project `source` (`[out, inputs]` activation rows) through the
/// `[outputs, inputs]` output projection `weight` into F32 `[out, outputs]`
/// rows for a post-norm tail, optionally fusing static `RHT256`/`WHT256`
/// (`rht_mode`: `0` = none, `1` = fixed `RHT256`, `2` = pure `WHT256`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_output_rows<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: G::Ranged<'a, project_rows::Entry>,
    source: WorkflowTensorRef<'_>,
    weight: &PackedWeight,
    out: &Dim,
    inputs: &Dim,
    outputs: &Dim,
    rht_mode: u64,
    rht: WorkflowTensorRef<'_>,
) -> Result<WorkflowTensor, GraphError> {
    let PackedWeight {
        weight,
        operands:
            WeightOperands {
                scale: weight_scale,
                bound: weight_bound,
            },
    } = weight;
    Ok(graph
        .enqueue(
            G::pick(entry, out),
            &[
                ("M", out),
                ("G", &Dim::from(1)),
                ("K", inputs),
                ("N", outputs),
                ("WS", &weight_scale.extent),
                ("WB", &weight_bound.extent),
                ("RHT", &Dim::from(rht_mode)),
            ],
            project_rows::WorkflowArgs {
                source,
                weight: weight.into(),
                weight_scale: (&weight_scale.tensor).into(),
                weight_bound: (&weight_bound.tensor).into(),
                rht,
            },
        )?
        .value)
}

/// One post-norm tail over `source` (`[rows, K]` activation rows) with the
/// `[N, K]` output projection `weight` (and its accumulator-scale port):
/// the `out_rows` rows of `residual`
/// plus the normalized projection under `epsilon`, times `scale` (1, or the
/// layer's output scale of `OutputForm::ScaledPostNorm`), as `[out, N]` F32
/// rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn post_norm<'a, G: GraphDraft + 'a, D: Into<Dim>>(
    graph: &mut G,
    entries: PostNormEntries<'a, G>,
    residual: &WorkflowTensor,
    source: WorkflowTensorRef<'_>,
    weight: &PackedWeight,
    norm: &WorkflowTensor,
    out_rows: &WorkflowTensor,
    shape: PostNormShape<D>,
    epsilon: Argument<f32>,
    scale: Argument<f32>,
    rht_mode: u64,
) -> Result<WorkflowTensor, GraphError> {
    let PostNormShape {
        rows,
        out,
        inputs,
        outputs,
    } = shape;
    let [rows, out, inputs, outputs] = [rows, out, inputs, outputs].map(Into::<Dim>::into);
    let rht_tag = crate::operators::rht_mode(out_rows, rht_mode);
    let projected = project_output_rows(
        graph,
        entries.project,
        source,
        weight,
        &out,
        &inputs,
        &outputs,
        rht_mode,
        (&rht_tag).into(),
    )?;
    post_norm_tail(
        graph,
        entries.residual,
        residual,
        &projected,
        norm,
        out_rows,
        rows,
        out,
        outputs,
        epsilon,
        scale,
    )
}

/// One gated post-norm tail over `source` (`[rows, K]` activation rows) with
/// the `[N, K]` output projection `weight` (and its accumulator-scale port):
/// `gate * residual[out_rows] + RMS(projected) * norm`, as `[out, N]` F32 rows.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gated_post_norm<'a, G: GraphDraft + 'a, D: Into<Dim>>(
    graph: &mut G,
    entries: GatedPostNormEntries<'a, G>,
    residual: &WorkflowTensor,
    source: WorkflowTensorRef<'_>,
    weight: &PackedWeight,
    norm: &WorkflowTensor,
    gate: &WorkflowTensor,
    out_rows: &WorkflowTensor,
    shape: PostNormShape<D>,
    epsilon: Argument<f32>,
    rht_mode: u64,
) -> Result<WorkflowTensor, GraphError> {
    let PostNormShape {
        rows,
        out,
        inputs,
        outputs,
    } = shape;
    let [rows, out, inputs, outputs] = [rows, out, inputs, outputs].map(Into::<Dim>::into);
    let rht_tag = crate::operators::rht_mode(out_rows, rht_mode);
    let projected = project_output_rows(
        graph,
        entries.project,
        source,
        weight,
        &out,
        &inputs,
        &outputs,
        rht_mode,
        (&rht_tag).into(),
    )?;
    gated_post_norm_tail(
        graph,
        entries.residual,
        residual,
        &projected,
        norm,
        gate,
        out_rows,
        rows,
        out,
        outputs,
        epsilon,
    )
}

/// A post-norm tail's reals: either a scaled post-norm (`OutputForm::PostNorm`
/// or `OutputForm::ScaledPostNorm`, with norm epsilon and output scale), or a
/// per-channel gated post-norm (`OutputForm::GatedPostNorm`, with norm epsilon
/// and resident residual gate weights). A sublayer without a post-norm tail
/// has none (`Option<PostNorm>`). Its reals `R`: the model's (`f64`), a key's
/// (`RealIndex`), or its builder's arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum PostNorm<R = Argument<f64>> {
    Scaled { epsilon: R, scale: R },
    Gated { epsilon: R },
    /// Project the sublayer output into raw F32 `[out, outputs]` rows without
    /// applying the post-norm or residual add (for sharded TP before AllReduce).
    ProjectOnly,
}

impl<R> Numbers<R> for PostNorm<R> {
    type Of<E> = PostNorm<E>;
    fn map<E>(self, f: &mut impl FnMut(R) -> E) -> PostNorm<E> {
        match self {
            Self::Scaled { epsilon, scale } => PostNorm::Scaled {
                epsilon: f(epsilon),
                scale: f(scale),
            },
            Self::Gated { epsilon } => PostNorm::Gated {
                epsilon: f(epsilon),
            },
            Self::ProjectOnly => PostNorm::ProjectOnly,
        }
    }
}

/// The extents of one post-norm tail: residual rows, output rows (the rows
/// `source` holds), and the projection's input and output widths.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PostNormShape<D = Dim> {
    pub rows: D,
    pub out: D,
    pub inputs: D,
    pub outputs: D,
}

#[cfg(test)]
mod tests {
    use crate::assessment::demand::tests::demand_on;
    use crate::planning::fixtures::{fixture_definition, fixture_manifest};
    use crate::programs::native_target_graph::checked_target_family_storage;
    use crate::{
        ComponentSelection, ExecutionPath, FeedForwardProgramSlot, MixerProgramSlot, ModelLoadPlan,
        PlannedMethod, ResourceCapacity, ResourceLimits, ResourcePlanner, SublayerTail,
        resident_layout,
    };
    use magnitude_family_contracts::{
        ModelDefinition, OutputForm, RmsNorm, UnweightedRms, WeightDescriptor,
    };
    use magnitude_state::KvCodec;
    use seismic::BackendName;

    /// The fixture with sandwich post-norms on both sublayers, a weightless
    /// embedding RMS and a readout softcap (Muse Glimmer's forms).
    fn sandwich() -> ModelDefinition {
        let mut definition = fixture_definition();
        let hidden = definition.decoder.hidden;
        for (index, sublayer) in definition.decoder.blocks[0]
            .sublayers
            .iter_mut()
            .enumerate()
        {
            sublayer.output = OutputForm::PostNorm(RmsNorm {
                weight: WeightDescriptor::stored(format!("post_norm_{index}"), [hidden]),
                epsilon: 1e-8,
            });
        }
        definition.decoder.entry.norm =
            Some(magnitude_family_contracts::EntryNorm::Unweighted(UnweightedRms {
                epsilon: 1e-5,
            }));
        definition.decoder.exit.softcap = Some(20.0);
        definition
    }

    #[test]
    fn post_norm_sublayers_plan_seal_and_assess_on_every_backend() {
        let definition = sandwich();
        crate::operators::admit(&definition, false).unwrap();
        let manifest = fixture_manifest(&definition);
        let limits = ResourceLimits {
            max_launch_rows: 64,
            max_prefill_rows: 64,
            max_launch_slots: 64,
            max_selected_rows: 64,
            max_drafting_slots: 64,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        for backend in [
            BackendName::Cpu,
            BackendName::Metal,
            BackendName::Cuda,
            BackendName::Vulkan,
        ] {
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                ComponentSelection {
                    head: false,
                    vision: false,
                },
                resident_layout(ExecutionPath::Native, backend),
                crate::PlannedMethod::Plain,
                crate::planning::fixtures::LIMITS,
            )
            .unwrap();
            let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
            let block = plan.target().blocks()[0];
            let MixerProgramSlot::Attention(attention) = block.mixer() else {
                panic!("the fixture mixes with attention");
            };
            assert!(matches!(attention.tail, SublayerTail::PostNorm { .. }));
            assert!(matches!(
                block.feed_forward(),
                Some(FeedForwardProgramSlot::Dense(dense))
                    if matches!(dense.tail, SublayerTail::PostNorm { .. })
            ));
            let state = ResourcePlanner::state_plan(
                &definition,
                &load,
                PlannedMethod::Plain,
                KvCodec::Dense,
                limits,
                ResourceCapacity {
                    domain_bytes: 1024 * 1024 * 1024,
                    tensor_operations: crate::TensorOperations::Absent,
                    allocations: seismic::NativeAllocations::EXACT,
                },
            )
            .unwrap();
            checked_target_family_storage(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
            )
            .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
            // Each post-norm tail is a projection into F32 rows and a row
            // op: two sublayers add two calls to the plain fixture's nine.
            let demand = demand_on(&definition, &load, KvCodec::Dense, backend).unwrap();
            assert_eq!(demand.calls.len(), 11);
        }
    }

    #[test]
    fn scaled_post_norms_plan_a_scaled_tail_with_a_layer_scale_role() {
        let mut definition = sandwich();
        let hidden = definition.decoder.hidden;
        definition.decoder.blocks[0].sublayers[1].output = OutputForm::ScaledPostNorm {
            norm: RmsNorm {
                weight: WeightDescriptor::stored("post_norm_1", [hidden]),
                epsilon: 1e-8,
            },
            layer_scale: WeightDescriptor::stored("layer_scale", [1]),
        };
        crate::operators::admit(&definition, false).unwrap();
        let manifest = fixture_manifest(&definition);
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            resident_layout(ExecutionPath::Native, BackendName::Cpu),
            crate::PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
        )
        .unwrap();
        assert!(load.weights().any(|weight| weight.role.kind
            == magnitude_family_contracts::WeightKind::LayerScale
            && weight.shape == [1]));
        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let block = plan.target().blocks()[0];
        let MixerProgramSlot::Attention(attention) = block.mixer() else {
            panic!("the fixture mixes with attention");
        };
        assert!(matches!(
            attention.tail,
            SublayerTail::PostNorm { scaled: false, .. }
        ));
        assert!(matches!(
            block.feed_forward(),
            Some(FeedForwardProgramSlot::Dense(dense))
                if matches!(dense.tail, SublayerTail::PostNorm { scaled: true, .. })
        ));
    }

    #[test]
    fn gated_post_norm_and_routed_norms_plan_seal_and_assess_on_every_backend() {
        use magnitude_family_contracts::{
            ActivationFunction, ExpertSelection, FeedForwardUp, Operator, RouteNormalization,
            RoutedFfn, Router, RouterInput, ScoreFunction, SharedExpert, SharedExpertGate,
        };
        let mut definition = fixture_definition();
        let hidden = definition.decoder.hidden;
        let experts = 8u64;
        let features = 64u64;
        let rms = |name: &str, shape: &[u64]| RmsNorm {
            weight: WeightDescriptor::stored(name, shape.to_vec()),
            epsilon: 1e-6,
        };
        definition.decoder.blocks[0].sublayers[0].output = OutputForm::GatedPostNorm {
            norm: rms("post_attn_norm", &[hidden]),
            residual_scale: WeightDescriptor::stored("attn_residual_scale", [hidden]),
        };
        let routed = RoutedFfn {
            experts,
            selected: 2,
            intermediate: features,
            routed_input: None,
            router: Router {
                weight: WeightDescriptor::stored("router", [experts, hidden]),
                input: RouterInput::Operator,
                score: ScoreFunction::Softmax,
                selection: ExpertSelection::TopK {
                    bias: None,
                    bias_space: magnitude_family_contracts::RouterBiasSpace::Score,
                },
                media_bias: None,
                normalization: RouteNormalization::Sum,
                scale: 1.0,
            },
            expert_up: FeedForwardUp::Gated {
                activation: ActivationFunction::Silu,
                limit: None,
                gate: WeightDescriptor::stored("exp_gate", [experts, features, hidden]),
                up: WeightDescriptor::stored("exp_up", [experts, features, hidden]),
            },
            expert_down: WeightDescriptor::stored("exp_down", [experts, hidden, features]),
            expert_scale: None,
            expert_output_norm: Some(rms("exp_out_norm", &[experts, hidden])),
            input_basis: None,
            latent: None,
            shared: Some(SharedExpert {
                intermediate: features,
                up: FeedForwardUp::Gated {
                    activation: ActivationFunction::Silu,
                    limit: None,
                    gate: WeightDescriptor::stored("sh_gate", [features, hidden]),
                    up: WeightDescriptor::stored("sh_up", [features, hidden]),
                },
                down: WeightDescriptor::stored("sh_down", [hidden, features]),
                gate: SharedExpertGate::None,
                output_norm: Some(rms("sh_out_norm", &[hidden])),
                input_basis: None,
            }),
        };
        definition.decoder.blocks[0].sublayers[1].op = Operator::RoutedFfn(Box::new(routed));
        definition.decoder.blocks[0].sublayers[1].output = OutputForm::GatedPostNorm {
            norm: rms("post_ffn_norm", &[hidden]),
            residual_scale: WeightDescriptor::stored("ffn_residual_scale", [hidden]),
        };

        crate::operators::admit(&definition, false).unwrap();
        let manifest = fixture_manifest(&definition);
        let limits = ResourceLimits {
            max_launch_rows: 64,
            max_prefill_rows: 64,
            max_launch_slots: 64,
            max_selected_rows: 64,
            max_drafting_slots: 64,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        for backend in [
            BackendName::Cpu,
            BackendName::Metal,
            BackendName::Cuda,
            BackendName::Vulkan,
        ] {
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                ComponentSelection {
                    head: false,
                    vision: false,
                },
                resident_layout(ExecutionPath::Native, backend),
                crate::PlannedMethod::Plain,
                crate::planning::fixtures::LIMITS,
            )
            .unwrap();
            let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
            let block = plan.target().blocks()[0];
            let MixerProgramSlot::Attention(attention) = block.mixer() else {
                panic!("the fixture mixes with attention");
            };
            assert!(matches!(attention.tail, SublayerTail::GatedPostNorm { .. }));
            let Some(FeedForwardProgramSlot::GeneralRouted(routed_binding)) = block.feed_forward()
            else {
                panic!("expected GeneralRouted");
            };
            assert!(matches!(routed_binding.tail, SublayerTail::GatedPostNorm { .. }));
            assert!(routed_binding.shared_output_norm.is_some());
            assert!(routed_binding.expert_output_norm.is_some());
            let state = ResourcePlanner::state_plan(
                &definition,
                &load,
                PlannedMethod::Plain,
                KvCodec::Dense,
                limits,
                ResourceCapacity {
                    domain_bytes: 1024 * 1024 * 1024,
                    tensor_operations: crate::TensorOperations::Absent,
                    allocations: seismic::NativeAllocations::EXACT,
                },
            )
            .unwrap();
            checked_target_family_storage(
                backend,
                &load,
                &definition.decoder,
                &state,
                plan.target(),
                limits,
            )
            .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
            demand_on(&definition, &load, KvCodec::Dense, backend)
                .unwrap_or_else(|error| panic!("{backend:?}: {error}"));
        }
    }
}
