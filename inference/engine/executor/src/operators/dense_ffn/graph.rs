//! Dense feed-forward block graph: the RMS-normed paired gate/up projection
//! of the input rows with SiLU·mul, then the down projection summed onto the
//! sum rows (or, for a post-norm sublayer, the down projection into F32 rows
//! normalized onto them). A single stream's input and sum rows are the
//! residual; a Sinkhorn site's branch reads the site's input row and sums
//! onto zeros, which the site's join scatters into the streams. Every entry
//! gathers its rows through `out_rows`; a block that advances every row binds
//! the identity table as a graph constant, so no run uploads it.

use crate::operators::output::{
    CheckedTailEntries, GatedPostNormEntries, PostNorm, PostNormEntries, PostNormShape,
    TailEntries, gated_post_norm, post_norm, project_output_rows,
};
use crate::operators::routed::graph::ExpansionEntry;
use crate::operators::routed::{Expansion, ExpansionForm};
use crate::operators::{Join, SublayerInput, scalar};
use crate::programs::graph::facts::Numbers;
use crate::programs::graph::{GraphError, draft::GraphDraft};
use crate::programs::native_constants::GraphConstant;
use crate::programs::native_target_graph::{PlannedWeights, WeightPort, packed_weight, scaled_weight, weight};
use crate::{
    DenseBinding, ModelLoadPlan,
    native::{DenseExpansionKernel, DenseKernels},
};
use magnitude_family_contracts::{WeightKind, WeightRole, WeightScope};
use magnitude_kernels::{dense_expand, dense_output, dense_up};
use seismic::{Argument, Dim, Element, NativeGraph, NativePort, WorkflowTensor};

/// The same dense topology accepts prepared entries or checked metadata
/// bindings. The latter carries only element assignments, never shapes.
/// Each projection's entries are by row range.
pub(crate) struct DenseGraphEntries<'a, G: GraphDraft + 'a> {
    pub expand: ExpansionEntry<'a, G>,
    pub output: TailEntries<'a, G, dense_output::Entry>,
}

impl<'a> From<&'a DenseKernels> for DenseGraphEntries<'a, NativeGraph> {
    fn from(kernels: &'a DenseKernels) -> Self {
        Self {
            expand: match &kernels.expand {
                DenseExpansionKernel::Gated(kernel) => ExpansionEntry::Gated(kernel),
                DenseExpansionKernel::Plain(kernel) => ExpansionEntry::Plain(kernel),
            },
            output: (&kernels.output).into(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedDenseEntries {
    expand_gated: [(&'static str, Element); 4],
    expand_plain: [(&'static str, Element); 3],
    gated: bool,
    output: [(&'static str, Element); 2],
    tail: Option<CheckedTailEntries>,
}

impl CheckedDenseEntries {
    pub(crate) fn new(binding: DenseBinding) -> Self {
        let gate = binding.gate.unwrap_or(binding.up);
        Self {
            expand_gated: [
                ("NW", binding.norm),
                ("GW", gate),
                ("UW", binding.up),
                ("A", binding.activation),
            ],
            expand_plain: [
                ("NW", binding.norm),
                ("UW", binding.up),
                ("A", binding.activation),
            ],
            gated: binding.gate.is_some(),
            output: [("DW", binding.down), ("A", binding.activation)],
            tail: CheckedTailEntries::from_tail(binding.tail, binding.down, binding.activation),
        }
    }

    pub(crate) fn entries<G: crate::programs::graph::draft::ElementBoundDraft>(
        &self,
    ) -> DenseGraphEntries<'_, G> {
        DenseGraphEntries {
            expand: if self.gated {
                ExpansionEntry::Gated(G::bind_ranged(&self.expand_gated))
            } else {
                ExpansionEntry::Plain(G::bind_ranged(&self.expand_plain))
            },
            output: CheckedTailEntries::tail_entries(&self.tail, &self.output[..]),
        }
    }
}

/// The numbers of a dense feed-forward: its residual's width, its features
/// and its expansion's activation code (`dense_expand`'s `activation`).
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DenseNumbers<D = Dim> {
    pub hidden: D,
    pub features: D,
    pub activation: D,
}

impl<D> Numbers<D> for DenseNumbers<D> {
    type Of<E> = DenseNumbers<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> DenseNumbers<E> {
        DenseNumbers { hidden: f(self.hidden), features: f(self.features), activation: f(self.activation) }
    }
}

impl DenseNumbers {
    /// The expansion and output entries' dimensions over `rows` rows.
    pub(crate) fn dimensions(&self, rows: &Dim) -> [(&'static str, Dim); 4] {
        [("M", rows.clone()), ("O", rows.clone()), ("H", self.hidden.clone()), ("F", self.features.clone())]
    }
}

/// The topology (its expansion, `up`'s) and numbers of the dense
/// feed-forward of `scope`, the numbers from its resident gate weight's
/// `[features, hidden]` plan (both routes' plan): the only reading of the
/// model they make.
pub(crate) fn split(
    load: &ModelLoadPlan,
    scope: WeightScope,
    up: &magnitude_family_contracts::FeedForwardUp,
) -> Result<(ExpansionForm, DenseNumbers<u64>), GraphError> {
    let role = WeightRole {
        scope,
        kind: WeightKind::DenseUp,
    };
    let plan = load
        .weights()
        .find(|weight| weight.role == role)
        .ok_or_else(|| format!("missing planned weight {role:?}"))?;
    let [features, hidden] = plan.shape.as_slice() else {
        return Err("dense up weight is not rank two".into());
    };
    let expansion = Expansion::of(up);
    Ok((
        expansion.form(),
        DenseNumbers { hidden: *hidden, features: *features, activation: expansion.activation_number() },
    ))
}

/// `input` is the rows the expansion forms (`form_input`: the residual under
/// the sublayer's input norm, or a low-rank mix site's partials), `sum` the
/// rows the down projection joins onto per `join` (`scatter`). `tail` is the
/// sublayer's post-norm tail's reals, none for a residual/scatter tail. Its
/// row identity follows the class dimension `rows_class`
/// (`GraphConstant::row_identity`), or is fixed without one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn dense<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    kernels: DenseGraphEntries<'a, G>,
    expansion: ExpansionForm,
    numbers: &DenseNumbers,
    planned: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    weights: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    input: SublayerInput<'_>,
    sum: &WorkflowTensor,
    join: &Join,
    rows: &Dim,
    rows_class: Option<&'static str>,
    epsilon: Argument<f32>,
    tail: Option<&PostNorm>,
) -> Result<WorkflowTensor, GraphError> {
    let dimensions = numbers.dimensions(rows);
    let norm = if input.form.normalized {
        weight(graph, planned, scope, WeightKind::InputNorm, weights)?
    } else {
        GraphConstant::absent(graph, constants)?.tensor().clone()
    };
    let out_rows = GraphConstant::row_identity(graph, rows, rows_class)?;
    let activation = scalar(&numbers.activation, "a dense activation code")?;
    let product = match (kernels.expand, expansion.gated) {
        (ExpansionEntry::Gated(expand), true) => {
            let gate = packed_weight(graph, planned, scope, WeightKind::DenseGate, weights, constants)?;
            let up = packed_weight(graph, planned, scope, WeightKind::DenseUp, weights, constants)?;
            let expand_dimensions = [
                dimensions.as_slice(),
                &input.form.dimensions(numbers.hidden.clone()),
                &[
                    ("GS", gate.operands.scale.extent.clone()),
                    ("US", up.operands.scale.extent.clone()),
                    ("GB", gate.operands.bound.extent.clone()),
                    ("UB", up.operands.bound.extent.clone()),
                    ("LB", Dim::from(crate::operators::glu_limit_word(expansion.limit))),
                ],
            ]
            .concat();
            graph
                .enqueue(
                    G::pick(expand, rows),
                    &expand_dimensions,
                    dense_expand::WorkflowArgs {
                        residual: input.rows.into(),
                        norm: (&norm).into(),
                        gate_weight: (&gate.weight).into(),
                        up_weight: (&up.weight).into(),
                        out_rows: out_rows.port().tensor().into(),
                        eps: epsilon.into(),
                        activation,
                        gate_scale: (&gate.operands.scale.tensor).into(),
                        up_scale: (&up.operands.scale.tensor).into(),
                        gate_bound: (&gate.operands.bound.tensor).into(),
                        up_bound: (&up.operands.bound.tensor).into(),
                        glu_limit: (&crate::operators::glu_limit(out_rows.port().tensor(), expansion.limit)).into(),
                    },
                )?
                .value
        }
        (ExpansionEntry::Plain(expand), false) => {
            let up = scaled_weight(graph, planned, scope, WeightKind::DenseUp, weights, constants)?;
            let expand_dimensions =
                [dimensions.as_slice(), &[("US", up.scale.extent.clone())]].concat();
            graph
                .enqueue(
                    G::pick(expand, rows),
                    &expand_dimensions,
                    dense_up::WorkflowArgs {
                        residual: input.rows.into(),
                        norm: (&norm).into(),
                        up_weight: (&up.weight).into(),
                        out_rows: out_rows.port().tensor().into(),
                        eps: epsilon.into(),
                        activation,
                        up_scale: (&up.scale.tensor).into(),
                    },
                )?
                .value
        }
        _ => return Err("dense expansion entries disagree with its form".into()),
    };
    let down = packed_weight(graph, planned, scope, WeightKind::DenseDown, weights, constants)?;
    let output_dimensions = [
        dimensions.as_slice(),
        &join.dimensions(),
        &[("DS", down.operands.scale.extent.clone()), ("DB", down.operands.bound.extent.clone())],
    ]
    .concat();
    let output = match (kernels.output, tail) {
        (TailEntries::Residual(output), None) => {
            let inject = join.inject(graph, rows.clone(), constants)?;
            graph
                .enqueue(
                    G::pick(output, rows),
                    &output_dimensions,
                    dense_output::WorkflowArgs {
                        residual: sum.into(),
                        inject: (&inject).into(),
                        product: (&product).into(),
                        down_weight: (&down.weight).into(),
                        out_rows: out_rows.port().tensor().into(),
                        down_scale: (&down.operands.scale.tensor).into(),
                        down_bound: (&down.operands.bound.tensor).into(),
                    },
                )?
                .value
        }
        (TailEntries::PostNorm(entries), Some(PostNorm::Scaled { epsilon, scale })) if join.values.is_none() => {
            let post_norm_weight = weight(graph, planned, scope, WeightKind::PostNorm, weights)?;
            post_norm(
                graph,
                entries,
                sum,
                (&product).into(),
                &down,
                &post_norm_weight,
                out_rows.port().tensor(),
                PostNormShape {
                    rows: rows.clone(),
                    out: rows.clone(),
                    inputs: numbers.features.clone(),
                    outputs: numbers.hidden.clone(),
                },
                epsilon.f32(),
                scale.f32(),
            )?
        }
        (TailEntries::GatedPostNorm(entries), Some(PostNorm::Gated { epsilon })) => {
            let post_norm_weight = weight(graph, planned, scope, WeightKind::PostNorm, weights)?;
            let residual_scale = weight(graph, planned, scope, WeightKind::ResidualScale, weights)?;
            gated_post_norm(
                graph,
                entries,
                sum,
                (&product).into(),
                &down,
                &post_norm_weight,
                &residual_scale,
                out_rows.port().tensor(),
                PostNormShape {
                    rows: rows.clone(),
                    out: rows.clone(),
                    inputs: numbers.features.clone(),
                    outputs: numbers.hidden.clone(),
                },
                epsilon.f32(),
            )?
        }
        (
            TailEntries::PostNorm(PostNormEntries { project, .. })
            | TailEntries::GatedPostNorm(GatedPostNormEntries { project, .. }),
            Some(PostNorm::ProjectOnly),
        ) => project_output_rows(
            graph,
            project,
            (&product).into(),
            &down,
            rows,
            &numbers.features,
            &numbers.hidden,
        )?,
        _ => return Err("dense output entries disagree with its post-norm tail".into()),
    };
    constants.push(out_rows);
    Ok(output)
}
