//! Recurrent (gated delta rule) block graph: normed projection, the in-place
//! state advance publishing the gated rows, and the plain residual output
//! projection (`attention_output`). A Gated DeltaNet layer projects with
//! `gated_delta_project` and advances with the `gated_delta_*` entries; on a
//! backend of the convolved [`StepForm`], the step row classes' projection
//! also convolves and publishes the successor windows, and their step
//! advances from the convolved channels. A Kimi Delta Attention layer
//! projects with `attention_project` (q | k | v, the gate's and decay's down
//! products and beta), expands the down products with `project_rows` and
//! advances with the `kimi_delta_*` entries. State never moves: the
//! layer's window, delta and tape arenas are bound as ports, and per-slot
//! tables select which version (bank and tape rows) each slot reads and which
//! bank it publishes to.

use crate::operators::{Join, RecurrentBank, SublayerInput, scalar, split_bank};
use crate::programs::graph::facts::Numbers;
use seismic::Argument;
use crate::programs::graph::{
    GraphError,
    draft::{ControlSource, GraphDraft},
};
use crate::programs::native_constants::GraphConstant;
use crate::programs::native_target_graph::{
    PackedWeight, PackingBound, PlannedWeights, ScaledWeight, WeightPort, packed_weight,
    scaled_weight, weight,
};
use crate::{
    RecurrentBinding, RecurrentForm, StateResourcePlan,
    native::{
        DeltaProductStepKernels, RecurrentFormKernels, RecurrentKernels, RecurrentRhtKernels,
        RecurrentSpliceAbKernels, RecurrentStepKernels,
    },
};
use magnitude_family_contracts::{
    InputBasis, RecurrentHeadMapping, WeightKind, WeightRole, WeightScope,
};
use magnitude_kernels::{
    attention_output, attention_project, block_fwht_256, delta_product_chunk,
    delta_product_project, delta_product_project_convolved, delta_product_step,
    delta_product_step_convolved, gated_delta_chunk, gated_delta_project,
    gated_delta_project_convolved, gated_delta_splice_ab, gated_delta_step,
    gated_delta_step_convolved, kimi_delta_chunk, kimi_delta_step, project_rows, project_segments,
    readout_features_rows, widen_rows,
};
use seismic::{
    BackendName, Dim, Element, NativeGraph, NativePort, WorkflowTensor,
};

/// How a backend advances the row-sequential (step) row classes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StepForm {
    /// `gated_delta_project`, then `gated_delta_step`, which convolves and
    /// publishes the successor windows.
    Step,
    /// `gated_delta_project_convolved`, which also convolves and publishes the
    /// successor windows, then `gated_delta_step_convolved`.
    Convolved,
}

impl StepForm {
    /// The convolved form wherever the checked bundle declares both of its
    /// entries for `backend`, else the step form.
    pub(crate) fn of(backend: BackendName) -> Result<Self, String> {
        let project =
            <gated_delta_project_convolved::Entry as seismic::EntryContract>::contract_node_shape(
                backend,
            )
            .is_ok();
        let step =
            <gated_delta_step_convolved::Entry as seismic::EntryContract>::contract_node_shape(
                backend,
            )
            .is_ok();
        match (project, step) {
            (true, true) => Ok(Self::Convolved),
            (false, false) => Ok(Self::Step),
            _ => Err(format!(
                "backend {backend:?} declares only one entry of the convolved recurrent step form"
            )),
        }
    }

    /// The convolved DeltaProduct form wherever the checked bundle declares
    /// both `delta_product_project_convolved` and `delta_product_step_convolved`
    /// for `backend`, else the step form.
    pub(crate) fn delta_product(backend: BackendName) -> Result<Self, String> {
        let project = <delta_product_project_convolved::Entry as seismic::EntryContract>::contract_node_shape(
            backend,
        )
        .is_ok();
        let step = <delta_product_step_convolved::Entry as seismic::EntryContract>::contract_node_shape(
            backend,
        )
        .is_ok();
        match (project, step) {
            (true, true) => Ok(Self::Convolved),
            (false, false) => Ok(Self::Step),
            _ => Err(format!(
                "backend {backend:?} declares only one entry of the convolved delta_product step form"
            )),
        }
    }
}

/// Unrotated `(alpha, beta)` projection + splice entries when `qkv`/`gate` are
/// rotated while `alpha`/`beta` remain unrotated.
pub(crate) struct RecurrentSpliceAbEntries<'a, G: GraphDraft + 'a> {
    pub unrot_narrow: G::Binding<'a, readout_features_rows::Entry>,
    pub ab_project: G::Ranged<'a, project_segments::Entry>,
    pub splice: G::Binding<'a, gated_delta_splice_ab::Entry>,
}

impl<'a, G: GraphDraft + 'a> Copy for RecurrentSpliceAbEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for RecurrentSpliceAbEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// Online `RHT256`/`WHT256` entries for a recurrent layer.
pub(crate) struct RecurrentRhtEntries<'a, G: GraphDraft + 'a> {
    pub basis: InputBasis,
    pub rht_qkv_gate: bool,
    pub rht_out: bool,
    pub fused_in: (u64, u64),
    pub fused_out: u64,
    pub rht_f32: Option<G::Binding<'a, block_fwht_256::Entry>>,
    pub rht_act: Option<G::Binding<'a, block_fwht_256::Entry>>,
    pub pre_norm: Option<(
        G::Binding<'a, readout_features_rows::Entry>,
        G::Binding<'a, widen_rows::Entry>,
    )>,
    pub splice_ab: Option<RecurrentSpliceAbEntries<'a, G>>,
}

impl<'a, G: GraphDraft + 'a> Copy for RecurrentRhtEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for RecurrentRhtEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// A recurrent block's entries; each projection's by row range.
pub(crate) struct RecurrentGraphEntries<'a, G: GraphDraft + 'a> {
    pub form: RecurrentFormEntries<'a, G>,
    pub output: G::Ranged<'a, attention_output::Entry>,
    pub rht: Option<RecurrentRhtEntries<'a, G>>,
}

/// The entries of a layer's [`RecurrentForm`].
pub(crate) enum RecurrentFormEntries<'a, G: GraphDraft + 'a> {
    /// Gated DeltaNet.
    Gated {
        project: G::Ranged<'a, gated_delta_project::Entry>,
        step: RecurrentStepEntries<'a, G>,
        chunk: G::Binding<'a, gated_delta_chunk::Entry>,
    },
    /// Gated DeltaProduct (Mistral 5): rectangular `[NV, DV, DK]` state,
    /// `P` Householder steps, `GateBeforeNorm` with `[NV * DV]` recurrent norm.
    DeltaProduct {
        project: G::Ranged<'a, delta_product_project::Entry>,
        step: DeltaProductStepEntries<'a, G>,
        chunk: G::Binding<'a, delta_product_chunk::Entry>,
    },
    /// Kimi Delta Attention: the projection, the gate's and the decay's up
    /// projections, and the state entries.
    Kimi {
        project: G::Ranged<'a, attention_project::Entry>,
        gate_up: G::Ranged<'a, project_rows::Entry>,
        alpha_up: G::Ranged<'a, project_rows::Entry>,
        step: G::Binding<'a, kimi_delta_step::Entry>,
        chunk: G::Binding<'a, kimi_delta_chunk::Entry>,
    },
}

/// The step row classes' entries of a [`StepForm`].
pub(crate) enum RecurrentStepEntries<'a, G: GraphDraft + 'a> {
    Step(G::Binding<'a, gated_delta_step::Entry>),
    Convolved {
        project: G::Ranged<'a, gated_delta_project_convolved::Entry>,
        step: G::Binding<'a, gated_delta_step_convolved::Entry>,
    },
}

impl<'a, G: GraphDraft + 'a> Copy for RecurrentStepEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for RecurrentStepEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

/// The step row classes' entries for Gated DeltaProduct.
pub(crate) enum DeltaProductStepEntries<'a, G: GraphDraft + 'a> {
    Step(G::Binding<'a, delta_product_step::Entry>),
    Convolved {
        project: G::Ranged<'a, delta_product_project_convolved::Entry>,
        step: G::Binding<'a, delta_product_step_convolved::Entry>,
    },
}

impl<'a, G: GraphDraft + 'a> Copy for DeltaProductStepEntries<'a, G> {}
impl<'a, G: GraphDraft + 'a> Clone for DeltaProductStepEntries<'a, G> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a> From<&'a RecurrentKernels> for RecurrentGraphEntries<'a, NativeGraph> {
    fn from(kernels: &'a RecurrentKernels) -> Self {
        Self {
            form: match &kernels.form {
                RecurrentFormKernels::Gated {
                    project,
                    step,
                    chunk,
                } => RecurrentFormEntries::Gated {
                    project,
                    step: match step {
                        RecurrentStepKernels::Step(step) => RecurrentStepEntries::Step(step),
                        RecurrentStepKernels::Convolved { project, step } => {
                            RecurrentStepEntries::Convolved { project, step }
                        }
                    },
                    chunk,
                },
                RecurrentFormKernels::DeltaProduct {
                    project,
                    step,
                    chunk,
                } => RecurrentFormEntries::DeltaProduct {
                    project,
                    step: match step {
                        DeltaProductStepKernels::Step(step) => DeltaProductStepEntries::Step(step),
                        DeltaProductStepKernels::Convolved { project, step } => {
                            DeltaProductStepEntries::Convolved { project, step }
                        }
                    },
                    chunk,
                },
                RecurrentFormKernels::Kimi(kimi) => RecurrentFormEntries::Kimi {
                    project: &kimi.project,
                    gate_up: &kimi.gate_up,
                    alpha_up: &kimi.alpha_up,
                    step: &kimi.step,
                    chunk: &kimi.chunk,
                },
            },
            output: &kernels.output,
            rht: kernels.rht.as_ref().map(|rht| RecurrentRhtEntries {
                basis: rht.basis,
                rht_qkv_gate: rht.rht_qkv_gate,
                rht_out: rht.rht_out,
                fused_in: rht.fused_in,
                fused_out: rht.fused_out,
                rht_f32: rht.rht_f32.as_ref(),
                rht_act: rht.rht_act.as_ref(),
                pre_norm: rht.pre_norm.as_ref().map(|(f, w)| (f, w)),
                splice_ab: rht.splice_ab.as_ref().map(|s| RecurrentSpliceAbEntries {
                    unrot_narrow: &s.unrot_narrow,
                    ab_project: &s.ab_project,
                    splice: &s.splice,
                }),
            }),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckedRecurrentSpliceAb {
    unrot_narrow: [(&'static str, Element); 2],
    ab_project: [(&'static str, Element); 6],
    splice: [(&'static str, Element); 1],
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct CheckedRecurrentRht {
    basis: InputBasis,
    rht_qkv_gate: bool,
    rht_out: bool,
    fused_in: (u64, u64),
    fused_out: u64,
    rht_f32: Option<[(&'static str, Element); 1]>,
    rht_act: Option<[(&'static str, Element); 1]>,
    pre_norm: Option<([(&'static str, Element); 2], [(&'static str, Element); 1])>,
    splice_ab: Option<CheckedRecurrentSpliceAb>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedRecurrentEntries {
    form: CheckedForm,
    state: [(&'static str, Element); 2],
    output: [(&'static str, Element); 2],
    rht: Option<CheckedRecurrentRht>,
}

/// The element bindings of a [`RecurrentForm`]'s projection entries.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CheckedForm {
    Gated {
        project: [(&'static str, Element); 6],
        step: StepForm,
    },
    DeltaProduct {
        project: [(&'static str, Element); 6],
        step: StepForm,
    },
    Kimi {
        project: [(&'static str, Element); 10],
        up: [[(&'static str, Element); 3]; 2],
    },
}

impl CheckedRecurrentEntries {
    /// The entries of `binding` on `backend` (a Gated DeltaNet layer's of its
    /// [`StepForm`]).
    pub(crate) fn new(binding: RecurrentBinding, backend: BackendName) -> Result<Self, String> {
        let form = match binding.form {
            RecurrentForm::PerHead => CheckedForm::Gated {
                project: [
                    ("NW", binding.norm),
                    ("QW", binding.qkv),
                    ("GW", binding.gate),
                    ("AW", binding.alpha),
                    ("BW", binding.beta),
                    ("A", binding.activation),
                ],
                step: StepForm::of(backend)?,
            },
            RecurrentForm::DeltaProduct { .. } => CheckedForm::DeltaProduct {
                project: [
                    ("NW", binding.norm),
                    ("QW", binding.qkv),
                    ("GW", binding.gate),
                    ("AW", binding.alpha),
                    ("BW", binding.beta),
                    ("A", binding.activation),
                ],
                step: StepForm::delta_product(backend)?,
            },
            // The projection's segments q | k | v, the gate's and decay's
            // down products and beta, published in A, the state entries'
            // inputs, as the up projections publish theirs.
            RecurrentForm::PerChannel { gate_up, alpha_up, .. } => CheckedForm::Kimi {
                project: [
                    ("NW", binding.norm),
                    ("QW", binding.qkv),
                    ("GW", binding.gate),
                    ("KW", binding.alpha),
                    ("VW", binding.beta),
                    ("IQW", binding.qkv),
                    ("IKW", binding.qkv),
                    ("A", binding.activation),
                    ("Y", binding.activation),
                    ("IY", binding.activation),
                ],
                up: [gate_up, alpha_up].map(|weight| {
                    [("A", binding.activation), ("W", weight), ("Y", binding.activation)]
                }),
            },
        };
        let rht = binding.input_basis.filter(|_| binding.uses_rht()).map(|basis| {
            let rht_qkv_gate = binding.rht_qkv_gate();
            let rht_out = binding.rht_out();
            let fused_in = binding.fused_rht_in();
            let fused_out = binding.fused_rht_out();
            let ext_in = binding.needs_external_rht_in();
            let ext_out = binding.needs_external_rht_out();
            let need_pre_norm = ext_in && !binding.plain_input;
            let need_rht_f32 = ext_in && binding.plain_input;
            let need_rht_act = ext_out || need_pre_norm;
            CheckedRecurrentRht {
                basis,
                rht_qkv_gate,
                rht_out,
                fused_in,
                fused_out,
                rht_f32: need_rht_f32.then_some([("A", Element::f32())]),
                rht_act: need_rht_act.then_some([("A", binding.activation)]),
                pre_norm: need_pre_norm.then_some((
                    [("NW", binding.norm), ("A", binding.activation)],
                    [("A", binding.activation)],
                )),
                splice_ab: binding.needs_external_splice_ab().then_some(CheckedRecurrentSpliceAb {
                    unrot_narrow: [
                        ("NW", if binding.plain_input { Element::f32() } else { binding.norm }),
                        ("A", binding.activation),
                    ],
                    ab_project: [
                        ("A", binding.activation),
                        ("W0", binding.alpha),
                        ("W1", binding.beta),
                        ("W2", binding.alpha),
                        ("W3", binding.alpha),
                        ("Y", binding.activation),
                    ],
                    splice: [("A", binding.activation)],
                }),
            }
        });
        Ok(Self {
            form,
            state: [("RN", binding.recurrent_norm), ("A", binding.activation)],
            output: [("OW", binding.output), ("A", binding.activation)],
            rht,
        })
    }

    pub(crate) fn entries<G: crate::programs::graph::draft::ElementBoundDraft>(
        &self,
    ) -> RecurrentGraphEntries<'_, G> {
        RecurrentGraphEntries {
            form: match &self.form {
                CheckedForm::Gated { project, step } => RecurrentFormEntries::Gated {
                    project: G::bind_ranged(project),
                    step: match step {
                        StepForm::Step => RecurrentStepEntries::Step(G::bind(&self.state[..])),
                        StepForm::Convolved => RecurrentStepEntries::Convolved {
                            project: G::bind_ranged(&project[..]),
                            step: G::bind(&self.state[..]),
                        },
                    },
                    chunk: G::bind(&self.state),
                },
                CheckedForm::DeltaProduct { project, step } => RecurrentFormEntries::DeltaProduct {
                    project: G::bind_ranged(project),
                    step: match step {
                        StepForm::Step => DeltaProductStepEntries::Step(G::bind(&self.state[..])),
                        StepForm::Convolved => DeltaProductStepEntries::Convolved {
                            project: G::bind_ranged(&project[..]),
                            step: G::bind(&self.state[..]),
                        },
                    },
                    chunk: G::bind(&self.state),
                },
                CheckedForm::Kimi {
                    project,
                    up: [gate_up, alpha_up],
                } => RecurrentFormEntries::Kimi {
                    project: G::bind_ranged(project),
                    gate_up: G::bind_ranged(gate_up),
                    alpha_up: G::bind_ranged(alpha_up),
                    step: G::bind(&self.state),
                    chunk: G::bind(&self.state),
                },
            },
            output: G::bind_ranged(&self.output),
            rht: self.rht.as_ref().map(|rht| RecurrentRhtEntries {
                basis: rht.basis,
                rht_qkv_gate: rht.rht_qkv_gate,
                rht_out: rht.rht_out,
                fused_in: rht.fused_in,
                fused_out: rht.fused_out,
                rht_f32: rht.rht_f32.as_ref().map(|els| G::bind(&els[..])),
                rht_act: rht.rht_act.as_ref().map(|els| G::bind(&els[..])),
                pre_norm: rht
                    .pre_norm
                    .as_ref()
                    .map(|(f, w)| (G::bind(&f[..]), G::bind(&w[..]))),
                splice_ab: rht.splice_ab.as_ref().map(|s| RecurrentSpliceAbEntries {
                    unrot_narrow: G::bind(&s.unrot_narrow[..]),
                    ab_project: G::bind_ranged(&s.ab_project[..]),
                    splice: G::bind(&s.splice[..]),
                }),
            }),
        }
    }
}

/// Row classes at or above this size advance state with the chunked entry;
/// smaller classes use the row-sequential step. The chunked entry advances
/// slots of at most `SEQUENTIAL_ROWS` rows row-sequentially too (with the
/// step's bits), so smaller classes gain nothing from it and take the step.
pub(crate) const CHUNKED_ROWS: u64 = 9;

/// Whether a `rows`-row class advances state with the chunked entry.
pub(crate) fn chunked(rows: &Dim) -> bool {
    rows.at_least(CHUNKED_ROWS)
}

/// The slab banks a recurrent entry takes as its scalar argument: a trace
/// holds for this count alone.
pub(crate) fn slab_banks<const N: usize>(bank: &RecurrentBank<Dim, N>) -> Result<Argument<u32>, GraphError> {
    Ok(bank.slab_banks.word().ok_or("bank slab count exceeds u32")?)
}

/// Ports over a recurrent bank's components, of `elements`, each of the
/// store's banks of the component's extents.
pub(crate) fn bank_ports<G: GraphDraft, const N: usize>(
    graph: &mut G,
    elements: &[Element; N],
    bank: &RecurrentBank<Dim, N>,
) -> Result<[NativePort; N], GraphError> {
    let mut ports = Vec::with_capacity(N);
    for (index, &element) in elements.iter().enumerate() {
        ports.push(graph.port(element, &bank.extents(index))?);
    }
    Ok(ports
        .try_into()
        .unwrap_or_else(|_| unreachable!("one port per component")))
}

/// The layer's recurrent arenas, bound to the state store's tensors per run.
#[derive(Clone)]
pub(crate) struct RecurrentStatePorts {
    pub window: NativePort,
    pub delta: NativePort,
    pub tape: NativePort,
}

impl RecurrentStatePorts {
    /// The ports of a three-component bank (window, delta or state, tape)
    /// and its tape's rows.
    pub(crate) fn of<G: GraphDraft>(
        graph: &mut G,
        elements: &[Element; 3],
        bank: &RecurrentBank<Dim, 3>,
    ) -> Result<(Self, Dim), GraphError> {
        let [window, delta, tape] = bank_ports(graph, elements, bank)?;
        let tape_rows = bank.components[2]
            .first()
            .cloned()
            .ok_or("recurrent tape component has no row axis")?;
        Ok((Self { window, delta, tape }, tape_rows))
    }
}

/// Per-run slot tables: row segments, published row counts, the version each
/// slot reads (bank and tape rows) and the bank it publishes to.
#[derive(Clone)]
pub(crate) struct RecurrentControlPorts {
    pub segments: NativePort,
    pub stop: NativePort,
    pub previous_bank: NativePort,
    pub previous_tape: NativePort,
    pub following_bank: NativePort,
}

/// What decides a recurrent block's graph beside its entries: no model
/// number. Its reals `R`: the model's (`f64`), a key's (`RealIndex`), or
/// its builder's arguments.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RecurrentTopology<R = Argument<f64>> {
    /// Whether key heads are grouped (`RecurrentHeadMapping::Grouped`): the
    /// entries' `grouped` argument, a flag no number can carry unguarded.
    pub grouped: bool,
    pub epsilon: R,
    /// The q/k L2-norm epsilon.
    pub key_norm_epsilon: R,
    /// A Kimi Delta Attention layer's decay lower bound
    /// (`gated_delta::decay_lower`), the `kimi_delta_*` entries'
    /// `decay_lower`: none for Gated DeltaNet / DeltaProduct.
    pub decay_lower: Option<R>,
    /// A Gated DeltaProduct layer's log-decay floor (`gated_delta::decay_min`),
    /// `-inf` when unbounded: none for Gated DeltaNet / KDA.
    pub decay_min: Option<R>,
    /// The elements of the layer's window, delta and tape components.
    pub bank: [Element; 3],
    /// How the graph takes its launch's slot tables.
    pub controls: ControlSource,
}

impl<R> Numbers<R> for RecurrentTopology<R> {
    type Of<E> = RecurrentTopology<E>;
    fn map<E>(self, f: &mut impl FnMut(R) -> E) -> RecurrentTopology<E> {
        RecurrentTopology {
            grouped: self.grouped,
            epsilon: f(self.epsilon),
            key_norm_epsilon: f(self.key_norm_epsilon),
            decay_lower: self.decay_lower.map(&mut *f),
            decay_min: self.decay_min.map(&mut *f),
            bank: self.bank,
            controls: self.controls,
        }
    }
}

/// The numbers of one recurrent block at one graph class.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct RecurrentBlock<D = Dim> {
    pub rows: D,
    pub hidden: D,
    pub slots: D,
    pub key_heads: D,
    pub value_heads: D,
    pub width: D,
    /// Value head width (`DV`): equals `width` for GDN/KDA, distinct for rectangular DeltaProduct.
    pub value_width: D,
    /// Householder reflections per token (`P`): 1 for GDN/KDA, `householder_steps` for DeltaProduct.
    pub householder_steps: D,
    pub convolution_width: D,
    /// The output gate's code (`gated_delta::gate_function`), the entries'
    /// `gate_function` argument.
    pub gate_function: D,
    /// A Kimi Delta Attention layer's gate and decay ranks
    /// (`gated_delta::ranks`): none for Gated DeltaNet.
    pub ranks: Option<[D; 2]>,
    pub bank: RecurrentBank<D, 3>,
}

impl RecurrentBlock {
    /// The convolved q | k | v channels (`CH`).
    fn channels(&self) -> Dim {
        (&self.key_heads * (&self.householder_steps + 1) * &self.width)
            + (&self.value_heads * &self.householder_steps * &self.value_width)
    }
}

impl<D> Numbers<D> for RecurrentBlock<D> {
    type Of<E> = RecurrentBlock<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> RecurrentBlock<E> {
        RecurrentBlock {
            rows: f(self.rows),
            hidden: f(self.hidden),
            slots: f(self.slots),
            key_heads: f(self.key_heads),
            value_heads: f(self.value_heads),
            width: f(self.width),
            value_width: f(self.value_width),
            householder_steps: f(self.householder_steps),
            convolution_width: f(self.convolution_width),
            gate_function: f(self.gate_function),
            ranks: self.ranks.map(|ranks| ranks.map(&mut *f)),
            bank: self.bank.map(f),
        }
    }
}

/// The topology and numbers of the recurrent block of `delta` over a
/// `hidden`-wide residual at a class of `rows` rows and `slots` slots, its
/// bank `state`'s components from `component_index` on.
pub(crate) fn split(
    delta: super::AdmittedGatedDelta<'_>,
    hidden: u64,
    rows: u64,
    slots: u64,
    epsilon: f32,
    state: &StateResourcePlan,
    component_index: usize,
    controls: ControlSource,
) -> Result<(RecurrentTopology<f64>, RecurrentBlock<u64>), GraphError> {
    let operator = delta.operator();
    let (elements, bank) = split_bank(state, component_index)?;
    Ok((
        RecurrentTopology {
            grouped: matches!(operator.head_mapping, RecurrentHeadMapping::Grouped),
            epsilon: f64::from(epsilon),
            key_norm_epsilon: operator.key_norm_epsilon,
            decay_lower: delta.decay_lower().map(f64::from),
            decay_min: delta.decay_min().map(f64::from),
            bank: elements,
            controls,
        },
        RecurrentBlock {
            rows,
            hidden,
            slots,
            key_heads: operator.key_heads,
            value_heads: operator.value_heads,
            width: operator.width,
            value_width: operator.value_width(),
            householder_steps: operator.householder_steps,
            convolution_width: operator.convolution_width,
            gate_function: crate::operators::code(delta.gate_function().code()),
            ranks: delta.ranks(),
            bank,
        },
    ))
}

/// A layer's projection entries and weights, by its form.
enum Projected<'a, G: GraphDraft + 'a> {
    Gated {
        project: G::Ranged<'a, gated_delta_project::Entry>,
        step: RecurrentStepEntries<'a, G>,
        chunk: G::Binding<'a, gated_delta_chunk::Entry>,
        /// The packed projections' bounds, where `gated_delta_project` runs.
        bounds: Option<(PackingBound, PackingBound)>,
        qkv: ScaledWeight,
        gate: ScaledWeight,
        alpha: WorkflowTensor,
        beta: WorkflowTensor,
    },
    DeltaProduct {
        project: G::Ranged<'a, delta_product_project::Entry>,
        step: DeltaProductStepEntries<'a, G>,
        chunk: G::Binding<'a, delta_product_chunk::Entry>,
        bounds: Option<(PackingBound, PackingBound)>,
        qkv: WorkflowTensor,
        gate: WorkflowTensor,
        alpha: WorkflowTensor,
        beta: WorkflowTensor,
    },
    Kimi {
        project: G::Ranged<'a, attention_project::Entry>,
        gate_up: G::Ranged<'a, project_rows::Entry>,
        alpha_up: G::Ranged<'a, project_rows::Entry>,
        step: G::Binding<'a, kimi_delta_step::Entry>,
        chunk: G::Binding<'a, kimi_delta_chunk::Entry>,
        qkv: PackedWeight,
        gate: PackedWeight,
        alpha: PackedWeight,
        beta: PackedWeight,
    },
}

pub(crate) fn recurrent<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    kernels: RecurrentGraphEntries<'a, G>,
    topology: &RecurrentTopology,
    block: &RecurrentBlock,
    weights: &(impl PlannedWeights + ?Sized),
    scope: WeightScope,
    ports: &mut Vec<(WeightPort, NativePort)>,
    constants: &mut Vec<GraphConstant>,
    input: SublayerInput<'_>,
    residual: &WorkflowTensor,
    join: &Join,
) -> Result<(WorkflowTensor, RecurrentStatePorts, RecurrentControlPorts), GraphError> {
    let chunked = chunked(&block.rows);
    // GDN's packed projections' bounds. The convolved decode form has no
    // packed form and reads none, so the input projection's are only where
    // `gated_delta_project` runs (an unread port is unbound).
    let projects = match kernels.form {
        RecurrentFormEntries::Gated { step, .. } => {
            chunked || matches!(step, RecurrentStepEntries::Step(_))
        }
        RecurrentFormEntries::DeltaProduct { step, .. } => {
            chunked || matches!(step, DeltaProductStepEntries::Step(_))
        }
        RecurrentFormEntries::Kimi { .. } => false,
    };
    let mut bound = |graph: &mut G, kind| {
        PackingBound::planned(graph, weights, WeightRole { scope, kind }, ports, constants)
    };
    let mut projection_bounds = match projects {
        true => Some((
            bound(graph, WeightKind::RecurrentQueryKeyValue)?,
            bound(graph, WeightKind::RecurrentGate)?,
        )),
        false => None,
    };
    let output = packed_weight(
        graph,
        weights,
        scope,
        WeightKind::RecurrentOutput,
        ports,
        constants,
    )?;
    // A mix site's partials have no input norm: the port is empty.
    let input_norm = if input.form.normalized {
        weight(graph, weights, scope, WeightKind::InputNorm, ports)?
    } else {
        GraphConstant::absent(graph, constants)?.tensor().clone()
    };
    let projected = match kernels.form {
        RecurrentFormEntries::Gated {
            project,
            step,
            chunk,
        } => {
            Projected::Gated {
                project,
                step,
                chunk,
                bounds: projection_bounds.take(),
                qkv: scaled_weight(graph, weights, scope, WeightKind::RecurrentQueryKeyValue, ports, constants)?,
                gate: scaled_weight(graph, weights, scope, WeightKind::RecurrentGate, ports, constants)?,
                alpha: weight(graph, weights, scope, WeightKind::RecurrentAlpha, ports)?,
                beta: weight(graph, weights, scope, WeightKind::RecurrentBeta, ports)?,
            }
        }
        RecurrentFormEntries::DeltaProduct {
            project,
            step,
            chunk,
        } => {
            let mut weight = |graph: &mut G, kind| weight(graph, weights, scope, kind, ports);
            Projected::DeltaProduct {
                project,
                step,
                chunk,
                bounds: projection_bounds.take(),
                qkv: weight(graph, WeightKind::RecurrentQueryKeyValue)?,
                gate: weight(graph, WeightKind::RecurrentGate)?,
                alpha: weight(graph, WeightKind::RecurrentAlpha)?,
                beta: weight(graph, WeightKind::RecurrentBeta)?,
            }
        }
        RecurrentFormEntries::Kimi {
            project,
            gate_up,
            alpha_up,
            step,
            chunk,
        } => {
            let mut weight =
                |graph: &mut G, kind| packed_weight(graph, weights, scope, kind, ports, constants);
            Projected::Kimi {
                project,
                gate_up,
                alpha_up,
                step,
                chunk,
                qkv: weight(graph, WeightKind::RecurrentQueryKeyValue)?,
                gate: weight(graph, WeightKind::RecurrentGate)?,
                alpha: weight(graph, WeightKind::RecurrentAlpha)?,
                beta: weight(graph, WeightKind::RecurrentBeta)?,
            }
        }
    };
    let mut weight = |graph: &mut G, kind| weight(graph, weights, scope, kind, ports);
    let convolution = weight(graph, WeightKind::RecurrentConvolution)?;
    let rate = weight(graph, WeightKind::RecurrentDecay)?;
    let time_bias = weight(graph, WeightKind::RecurrentTimeBias)?;
    let recurrent_norm = weight(graph, WeightKind::RecurrentNorm)?;

    let (
        RecurrentStatePorts {
            mut window,
            mut delta,
            mut tape,
        },
        tape_rows,
    ) = RecurrentStatePorts::of(graph, &topology.bank, &block.bank)?;
    let banks = &block.bank.banks;
    let slab_banks = slab_banks(&block.bank)?;
    let gate_function = scalar::<i32>(&block.gate_function, "a recurrent gate code")?;

    let [parts, normalized] = input.form.dimensions(block.hidden.clone());
    let (fused_rht_in_mode, fused_rht_in_mask) =
        kernels.rht.map_or((0u64, 0u64), |r| r.fused_in);
    let fused_rht_out_mode = kernels.rht.map_or(0u64, |r| r.fused_out);
    // When `qkv`/`gate` require external (non-static) trellis rotation, build
    // `proj_hidden` (rotated once, Plain form `PT = 1, NM = 0`) and keep
    // `unrot_act` (if pre-normalized) so unrotated `alpha`/`beta` can splice
    // into `projection` cleanly. Static `RHT256`/`WHT256` fuses directly into
    // `gated_delta_project` / `gated_delta_project_convolved` via `(RHT, RHT_MASK)`.
    let (proj_hidden, proj_norm, proj_parts, proj_normalized, pre_unrot_act) =
        if let Some(rht) = kernels.rht.filter(|r| r.rht_qkv_gate && r.fused_in.0 == 0) {
            let (seed, layer, role) = rht.basis.dense_fwht_args();
            let (rotated, unrot_act) = if input.form.normalized {
                let (feat_entry, widen_entry) =
                    rht.pre_norm.ok_or("recurrent rht missing pre_norm entries")?;
                let rht_act = rht.rht_act.ok_or("recurrent rht missing rht_act entry")?;
                let out_rows = GraphConstant::row_identity(graph, &block.rows, Some("M"))?;
                let hidden_3d = input.rows.reshape(&[
                    block.rows.clone(),
                    parts.1.clone(),
                    block.hidden.clone(),
                ]);
                let normed = graph
                    .enqueue(
                        feat_entry,
                        &[
                            ("M", block.rows.clone()),
                            ("O", block.rows.clone()),
                            ("D", block.hidden.clone()),
                            parts.clone(),
                            normalized.clone(),
                        ],
                        readout_features_rows::WorkflowArgs {
                            hidden: (&hidden_3d).into(),
                            norm: (&input_norm).into(),
                            out_rows: out_rows.port().tensor().into(),
                            epsilon: topology.epsilon.f32(),
                        },
                    )?
                    .value;
                constants.push(out_rows);
                let normed_rot = crate::operators::routed::graph::apply_rht_2d(
                    graph,
                    rht_act,
                    &normed,
                    &block.rows,
                    &block.hidden,
                    seed.into(),
                    layer.into(),
                    role,
                )?;
                let widened = graph
                    .enqueue(
                        widen_entry,
                        &[("M", block.rows.clone()), ("D", block.hidden.clone())],
                        widen_rows::WorkflowArgs {
                            rows: (&normed_rot).into(),
                        },
                    )?
                    .value;
                (widened, Some(normed))
            } else {
                let rht_f32 = rht.rht_f32.ok_or("recurrent rht missing rht_f32 entry")?;
                let rotated = crate::operators::routed::graph::apply_rht_2d(
                    graph,
                    rht_f32,
                    input.rows,
                    &block.rows,
                    &block.hidden,
                    seed.into(),
                    layer.into(),
                    role,
                )?;
                (rotated, None)
            };
            let [p, n] = crate::operators::InputForm::PLAIN.dimensions(block.hidden.clone());
            let empty_norm = input_norm.slice_leading(0, 0);
            (Some(rotated), Some(empty_norm), p, n, unrot_act)
        } else {
            (None, None, parts, normalized, None)
        };
    let dimensions = [
        ("M", &block.rows),
        ("B", &block.slots),
        ("S", banks),
        ("NK", &block.key_heads),
        ("NV", &block.value_heads),
        ("W", &block.width),
        ("C", &block.convolution_width),
        ("T", &tape_rows),
    ];
    let dp_dimensions = [
        ("M", &block.rows),
        ("B", &block.slots),
        ("S", banks),
        ("NK", &block.key_heads),
        ("NV", &block.value_heads),
        ("DK", &block.width),
        ("DV", &block.value_width),
        ("P", &block.householder_steps),
        ("C", &block.convolution_width),
        ("T", &tape_rows),
    ];
    // Every entry that binds the slot tables gives them the chunk's geometry,
    // whichever advances this class.
    let table = |graph: &mut G, name: &str| match &projected {
        Projected::Gated { chunk, .. } => {
            graph.control_for(topology.controls, *chunk, name, &dimensions)
        }
        Projected::DeltaProduct { chunk, .. } => {
            graph.control_for(topology.controls, *chunk, name, &dp_dimensions)
        }
        Projected::Kimi { chunk, .. } => {
            graph.control_for(topology.controls, *chunk, name, &dimensions)
        }
    };
    let controls = RecurrentControlPorts {
        segments: table(graph, "segments")?,
        stop: table(graph, "stop")?,
        previous_bank: table(graph, "previous_bank")?,
        previous_tape: table(graph, "previous_tape")?,
        following_bank: table(graph, "following_bank")?,
    };
    // The L2-norm epsilon of the q/k prologue: a scalar argument, so the
    // trace holds for this value alone.
    let norm_epsilon = topology.key_norm_epsilon.f32();
    let gated = match projected {
        Projected::Gated {
            project: project_entry,
            step,
            chunk,
            bounds,
            qkv: qkv_weight,
            gate: gate_weight,
            alpha: alpha_weight,
            beta: beta_weight,
        } => {
            let project = |graph: &mut G, constants: &mut Vec<GraphConstant>| {
                let Some((qkv_bound, gate_bound)) = &bounds else {
                    return Err("the recurrent projection's packing bounds are absent".into());
                };
                let rht_in_tag = GraphConstant::empty_of(
                    graph,
                    Element::i32(),
                    &[0, fused_rht_in_mode, fused_rht_in_mask],
                    constants,
                )?;
                let mut proj = graph
                    .enqueue(
                        G::pick(project_entry, &block.rows),
                        &[
                            ("M", block.rows.clone()),
                            ("H", block.hidden.clone()),
                            ("NK", block.key_heads.clone()),
                            ("NV", block.value_heads.clone()),
                            ("W", block.width.clone()),
                            proj_parts.clone(),
                            proj_normalized.clone(),
                            ("QS", qkv_weight.scale.extent.clone()),
                            ("ZS", gate_weight.scale.extent.clone()),
                            ("QB", qkv_bound.extent.clone()),
                            ("ZB", gate_bound.extent.clone()),
                            ("RHT", Dim::from(fused_rht_in_mode)),
                            ("RHT_MASK", Dim::from(fused_rht_in_mask)),
                        ],
                        gated_delta_project::WorkflowArgs {
                            hidden: proj_hidden
                                .as_ref()
                                .map_or_else(|| input.rows.into(), |t| t.into()),
                            input_norm: proj_norm
                                .as_ref()
                                .map_or_else(|| (&input_norm).into(), |v| v.into()),
                            qkv_weight: (&qkv_weight.weight).into(),
                            gate_weight: (&gate_weight.weight).into(),
                            alpha_weight: (&alpha_weight).into(),
                            beta_weight: (&beta_weight).into(),
                            epsilon: topology.epsilon.f32(),
                            qkv_scale: (&qkv_weight.scale.tensor).into(),
                            gate_scale: (&gate_weight.scale.tensor).into(),
                            qkv_bound: (&qkv_bound.tensor).into(),
                            gate_bound: (&gate_bound.tensor).into(),
                            rht: (&rht_in_tag).into(),
                        },
                    )?
                    .value;
                if let Some(splice) = kernels.rht.and_then(|r| r.splice_ab) {
                    splice_unrotated_ab(
                        graph,
                        splice,
                        block,
                        input.rows,
                        &input_norm,
                        &parts,
                        &normalized,
                        topology.epsilon.f32(),
                        pre_unrot_act.as_ref(),
                        &alpha_weight,
                        &beta_weight,
                        &mut proj,
                        constants,
                    )?;
                }
                Ok::<_, GraphError>(proj)
            };
            if chunked {
                let projection = project(graph, constants)?;
                graph
                    .enqueue(
                        chunk,
                        &dimensions,
                        gated_delta_chunk::WorkflowArgs {
                            projection: (&projection).into(),
                            convolution: (&convolution).into(),
                            rate: (&rate).into(),
                            time_bias: (&time_bias).into(),
                            recurrent_norm: (&recurrent_norm).into(),
                            segments: controls.segments.tensor().into(),
                            stop: controls.stop.tensor().into(),
                            previous_bank: controls.previous_bank.tensor().into(),
                            previous_tape: controls.previous_tape.tensor().into(),
                            following_bank: controls.following_bank.tensor().into(),
                            window: window.tensor_mut().into(),
                            delta: delta.tensor_mut().into(),
                            tape: tape.tensor_mut().into(),
                            norm_epsilon,
                            epsilon: topology.epsilon.f32(),
                            grouped: topology.grouped.into(),
                            gate_function,
                            slab_banks,
                        },
                    )?
                    .value
            } else {
                match step {
                    RecurrentStepEntries::Step(step) => {
                        let projection = project(graph, constants)?;
                        graph
                            .enqueue(
                                step,
                                &dimensions,
                                gated_delta_step::WorkflowArgs {
                                    projection: (&projection).into(),
                                    convolution: (&convolution).into(),
                                    rate: (&rate).into(),
                                    time_bias: (&time_bias).into(),
                                    recurrent_norm: (&recurrent_norm).into(),
                                    segments: controls.segments.tensor().into(),
                                    stop: controls.stop.tensor().into(),
                                    previous_bank: controls.previous_bank.tensor().into(),
                                    previous_tape: controls.previous_tape.tensor().into(),
                                    following_bank: controls.following_bank.tensor().into(),
                                    window: window.tensor_mut().into(),
                                    delta: delta.tensor_mut().into(),
                                    tape: tape.tensor_mut().into(),
                                    norm_epsilon,
                                    epsilon: topology.epsilon.f32(),
                                    grouped: topology.grouped.into(),
                                    gate_function,
                                    slab_banks,
                                },
                            )?
                            .value
                    }
                    RecurrentStepEntries::Convolved { project, step } => {
                        // The projection launch convolves and publishes the
                        // successor windows; the step advances from its
                        // convolved channels.
                        let rht_in_tag = GraphConstant::empty_of(
                            graph,
                            Element::i32(),
                            &[0, fused_rht_in_mode, fused_rht_in_mask],
                            constants,
                        )?;
                        let mut projected = graph.enqueue(
                            G::pick(project, &block.rows),
                            &[
                                ("M", block.rows.clone()),
                                ("B", block.slots.clone()),
                                ("S", banks.clone()),
                                ("H", block.hidden.clone()),
                                ("NK", block.key_heads.clone()),
                                ("NV", block.value_heads.clone()),
                                ("W", block.width.clone()),
                                ("C", block.convolution_width.clone()),
                                ("T", tape_rows.clone()),
                                proj_parts,
                                proj_normalized,
                                ("QS", qkv_weight.scale.extent.clone()),
                                ("ZS", gate_weight.scale.extent.clone()),
                                ("RHT", Dim::from(fused_rht_in_mode)),
                                ("RHT_MASK", Dim::from(fused_rht_in_mask)),
                            ],
                            gated_delta_project_convolved::WorkflowArgs {
                                hidden: proj_hidden
                                    .as_ref()
                                    .map_or_else(|| input.rows.into(), |t| t.into()),
                                input_norm: proj_norm
                                    .as_ref()
                                    .map_or_else(|| (&input_norm).into(), |v| v.into()),
                                qkv_weight: (&qkv_weight.weight).into(),
                                gate_weight: (&gate_weight.weight).into(),
                                alpha_weight: (&alpha_weight).into(),
                                beta_weight: (&beta_weight).into(),
                                convolution: (&convolution).into(),
                                segments: controls.segments.tensor().into(),
                                stop: controls.stop.tensor().into(),
                                previous_bank: controls.previous_bank.tensor().into(),
                                previous_tape: controls.previous_tape.tensor().into(),
                                following_bank: controls.following_bank.tensor().into(),
                                window: window.tensor_mut().into(),
                                epsilon: topology.epsilon.f32(),
                                qkv_scale: (&qkv_weight.scale.tensor).into(),
                                gate_scale: (&gate_weight.scale.tensor).into(),
                                rht: (&rht_in_tag).into(),
                                slab_banks,
                            },
                        )?;
                        if let Some(splice) = kernels.rht.and_then(|r| r.splice_ab) {
                            splice_unrotated_ab(
                                graph,
                                splice,
                                block,
                                input.rows,
                                &input_norm,
                                &parts,
                                &normalized,
                                topology.epsilon.f32(),
                                pre_unrot_act.as_ref(),
                                &alpha_weight,
                                &beta_weight,
                                &mut projected.r0,
                                constants,
                            )?;
                        }
                        graph
                            .enqueue(
                                step,
                                &[
                                    ("M", &block.rows),
                                    ("B", &block.slots),
                                    ("S", banks),
                                    ("NK", &block.key_heads),
                                    ("NV", &block.value_heads),
                                    ("W", &block.width),
                                    ("T", &tape_rows),
                                ],
                                gated_delta_step_convolved::WorkflowArgs {
                                    projection: (&projected.r0).into(),
                                    convolved: (&projected.r1).into(),
                                    rate: (&rate).into(),
                                    time_bias: (&time_bias).into(),
                                    recurrent_norm: (&recurrent_norm).into(),
                                    segments: controls.segments.tensor().into(),
                                    stop: controls.stop.tensor().into(),
                                    previous_bank: controls.previous_bank.tensor().into(),
                                    previous_tape: controls.previous_tape.tensor().into(),
                                    following_bank: controls.following_bank.tensor().into(),
                                    delta: delta.tensor_mut().into(),
                                    tape: tape.tensor_mut().into(),
                                    norm_epsilon,
                                    epsilon: topology.epsilon.f32(),
                                    grouped: topology.grouped.into(),
                                    gate_function,
                                    slab_banks,
                                },
                            )?
                            .value
                    }
                }
            }
        }
        Projected::DeltaProduct {
            project: project_entry,
            step,
            chunk,
            bounds,
            qkv: qkv_weight,
            gate: gate_weight,
            alpha: alpha_weight,
            beta: beta_weight,
        } => {
            let decay_min = topology
                .decay_min
                .ok_or("delta_product topology missing decay_min")?
                .f32();
            let zero_i32 = controls.segments.tensor().slice_leading(0, 0);
            let project_form = zero_i32.reshape(&[
                Dim::from(0u64),
                block.key_heads.clone(),
                block.width.clone(),
                block.householder_steps.clone(),
            ]);
            let state_form = zero_i32.reshape(&[
                Dim::from(0u64),
                block.key_heads.clone(),
                block.householder_steps.clone(),
            ]);
            let project = |graph: &mut G| {
                let Some((qkv_bound, gate_bound)) = &bounds else {
                    return Err("delta_product projection packing bounds are absent".into());
                };
                graph
                    .enqueue(
                        G::pick(project_entry, &block.rows),
                        &[
                            ("M", block.rows.clone()),
                            ("H", block.hidden.clone()),
                            parts.clone(),
                            normalized.clone(),
                            ("NK", block.key_heads.clone()),
                            ("NV", block.value_heads.clone()),
                            ("DK", block.width.clone()),
                            ("DV", block.value_width.clone()),
                            ("P", block.householder_steps.clone()),
                            ("QB", qkv_bound.extent.clone()),
                            ("ZB", gate_bound.extent.clone()),
                        ],
                        delta_product_project::WorkflowArgs {
                            hidden: input.rows.into(),
                            input_norm: (&input_norm).into(),
                            qkv_weight: (&qkv_weight).into(),
                            gate_weight: (&gate_weight).into(),
                            alpha_weight: (&alpha_weight).into(),
                            beta_weight: (&beta_weight).into(),
                            form: (&project_form).into(),
                            epsilon: topology.epsilon.f32(),
                            qkv_bound: (&qkv_bound.tensor).into(),
                            gate_bound: (&gate_bound.tensor).into(),
                        },
                    )
                    .map(|projection| projection.value)
            };
            if chunked {
                let projection = project(graph)?;
                graph
                    .enqueue(
                        chunk,
                        &dp_dimensions,
                        delta_product_chunk::WorkflowArgs {
                            projection: (&projection).into(),
                            convolution: (&convolution).into(),
                            rate: (&rate).into(),
                            time_bias: (&time_bias).into(),
                            recurrent_norm: (&recurrent_norm).into(),
                            segments: controls.segments.tensor().into(),
                            stop: controls.stop.tensor().into(),
                            previous_bank: controls.previous_bank.tensor().into(),
                            previous_tape: controls.previous_tape.tensor().into(),
                            following_bank: controls.following_bank.tensor().into(),
                            window: window.tensor_mut().into(),
                            delta: delta.tensor_mut().into(),
                            tape: tape.tensor_mut().into(),
                            form: (&state_form).into(),
                            norm_epsilon,
                            epsilon: topology.epsilon.f32(),
                            decay_min,
                            grouped: topology.grouped.into(),
                            gate_function,
                            slab_banks,
                        },
                    )?
                    .value
            } else {
                match step {
                    DeltaProductStepEntries::Step(step) => {
                        let projection = project(graph)?;
                        graph
                            .enqueue(
                                step,
                                &dp_dimensions,
                                delta_product_step::WorkflowArgs {
                                    projection: (&projection).into(),
                                    convolution: (&convolution).into(),
                                    rate: (&rate).into(),
                                    time_bias: (&time_bias).into(),
                                    recurrent_norm: (&recurrent_norm).into(),
                                    segments: controls.segments.tensor().into(),
                                    stop: controls.stop.tensor().into(),
                                    previous_bank: controls.previous_bank.tensor().into(),
                                    previous_tape: controls.previous_tape.tensor().into(),
                                    following_bank: controls.following_bank.tensor().into(),
                                    window: window.tensor_mut().into(),
                                    delta: delta.tensor_mut().into(),
                                    tape: tape.tensor_mut().into(),
                                    form: (&state_form).into(),
                                    norm_epsilon,
                                    epsilon: topology.epsilon.f32(),
                                    decay_min,
                                    grouped: topology.grouped.into(),
                                    gate_function,
                                    slab_banks,
                                },
                            )?
                            .value
                    }
                    DeltaProductStepEntries::Convolved { project, step } => {
                        let projected = graph.enqueue(
                            G::pick(project, &block.rows),
                            &[
                                ("M", block.rows.clone()),
                                ("B", block.slots.clone()),
                                ("S", banks.clone()),
                                ("H", block.hidden.clone()),
                                ("NK", block.key_heads.clone()),
                                ("NV", block.value_heads.clone()),
                                ("DK", block.width.clone()),
                                ("DV", block.value_width.clone()),
                                ("P", block.householder_steps.clone()),
                                ("C", block.convolution_width.clone()),
                                ("T", tape_rows.clone()),
                                parts,
                                normalized,
                            ],
                            delta_product_project_convolved::WorkflowArgs {
                                hidden: input.rows.into(),
                                input_norm: (&input_norm).into(),
                                qkv_weight: (&qkv_weight).into(),
                                gate_weight: (&gate_weight).into(),
                                alpha_weight: (&alpha_weight).into(),
                                beta_weight: (&beta_weight).into(),
                                convolution: (&convolution).into(),
                                segments: controls.segments.tensor().into(),
                                stop: controls.stop.tensor().into(),
                                previous_bank: controls.previous_bank.tensor().into(),
                                previous_tape: controls.previous_tape.tensor().into(),
                                following_bank: controls.following_bank.tensor().into(),
                                window: window.tensor_mut().into(),
                                form: (&project_form).into(),
                                epsilon: topology.epsilon.f32(),
                                slab_banks,
                            },
                        )?;
                        graph
                            .enqueue(
                                step,
                                &[
                                    ("M", &block.rows),
                                    ("B", &block.slots),
                                    ("S", banks),
                                    ("NK", &block.key_heads),
                                    ("NV", &block.value_heads),
                                    ("DK", &block.width),
                                    ("DV", &block.value_width),
                                    ("P", &block.householder_steps),
                                    ("T", &tape_rows),
                                ],
                                delta_product_step_convolved::WorkflowArgs {
                                    projection: (&projected.r0).into(),
                                    convolved: (&projected.r1).into(),
                                    rate: (&rate).into(),
                                    time_bias: (&time_bias).into(),
                                    recurrent_norm: (&recurrent_norm).into(),
                                    segments: controls.segments.tensor().into(),
                                    stop: controls.stop.tensor().into(),
                                    previous_bank: controls.previous_bank.tensor().into(),
                                    previous_tape: controls.previous_tape.tensor().into(),
                                    following_bank: controls.following_bank.tensor().into(),
                                    delta: delta.tensor_mut().into(),
                                    tape: tape.tensor_mut().into(),
                                    form: (&state_form).into(),
                                    norm_epsilon,
                                    epsilon: topology.epsilon.f32(),
                                    decay_min,
                                    grouped: topology.grouped.into(),
                                    gate_function,
                                    slab_banks,
                                },
                            )?
                            .value
                    }
                }
            }
        }
        Projected::Kimi {
            project,
            gate_up,
            alpha_up,
            step,
            chunk,
            qkv,
            gate,
            alpha,
            beta,
        } => {
            let (Some([gate_rank, alpha_rank]), Some(decay_lower)) =
                (&block.ranks, &topology.decay_lower)
            else {
                unreachable!("a per-channel layer's block has its ranks and decay lower bound")
            };
            // q | k | v, the gate's and decay's down products and beta, in A.
            let empty = qkv.weight.slice_leading(0, 0);
            let no_rht = GraphConstant::empty_of(graph, Element::i32(), &[0, 0], constants)?;
            let absent = GraphConstant::absent(graph, constants)?.tensor().clone();
            let projection = graph.enqueue(
                G::pick(project, &block.rows),
                &[
                    ("M", block.rows.clone()),
                    ("D", block.hidden.clone()),
                    ("Q", block.channels()),
                    ("GR", gate_rank.clone()),
                    ("K", alpha_rank.clone()),
                    ("V", block.value_heads.clone()),
                    ("IQ", Dim::from(0)),
                    ("IK", Dim::from(0)),
                    ("QS", qkv.operands.scale.extent.clone()),
                    ("GS", gate.operands.scale.extent.clone()),
                    ("KS", alpha.operands.scale.extent.clone()),
                    ("VS", beta.operands.scale.extent.clone()),
                    ("QB", qkv.operands.bound.extent.clone()),
                    ("GB", gate.operands.bound.extent.clone()),
                    ("KB", alpha.operands.bound.extent.clone()),
                    ("VB", beta.operands.bound.extent.clone()),
                    ("IQB", Dim::from(0)),
                    ("IKB", Dim::from(0)),
                    parts,
                    normalized,
                    ("RHT", Dim::from(0u64)),
                ],
                attention_project::WorkflowArgs {
                    hidden: input.rows.into(),
                    input_norm: (&input_norm).into(),
                    query_weight: (&qkv.weight).into(),
                    gate_weight: (&gate.weight).into(),
                    key_weight: (&alpha.weight).into(),
                    value_weight: (&beta.weight).into(),
                    indexer_query_weight: (&empty).into(),
                    indexer_key_weight: (&empty).into(),
                    epsilon: topology.epsilon.f32(),
                    project_mode: 0.into(),
                    query_scale: (&qkv.operands.scale.tensor).into(),
                    gate_scale: (&gate.operands.scale.tensor).into(),
                    key_scale: (&alpha.operands.scale.tensor).into(),
                    value_scale: (&beta.operands.scale.tensor).into(),
                    query_bound: (&qkv.operands.bound.tensor).into(),
                    gate_bound: (&gate.operands.bound.tensor).into(),
                    key_bound: (&alpha.operands.bound.tensor).into(),
                    value_bound: (&beta.operands.bound.tensor).into(),
                    indexer_query_bound: (&absent).into(),
                    indexer_key_bound: (&absent).into(),
                    rht: (&no_rht).into(),
                },
            )?;
            // The gate and decay inputs: their down products through the up
            // projections, in A.
            let gate_up_weight =
                packed_weight(graph, weights, scope, WeightKind::RecurrentGateUp, ports, constants)?;
            let alpha_up_weight =
                packed_weight(graph, weights, scope, WeightKind::RecurrentAlphaUp, ports, constants)?;
            let no_rht = GraphConstant::empty_of(graph, Element::i32(), &[0, 0u64], constants)?;
            let expand = |graph: &mut G,
                              entry: G::Ranged<'a, project_rows::Entry>,
                              source: &WorkflowTensor,
                              rank: &Dim,
                              up: &PackedWeight| {
                graph
                    .enqueue(
                        G::pick(entry, &block.rows),
                        &[
                            ("M", block.rows.clone()),
                            ("G", Dim::from(1)),
                            ("K", rank.clone()),
                            ("N", &block.value_heads * &block.width),
                            ("WS", up.operands.scale.extent.clone()),
                            ("WB", up.operands.bound.extent.clone()),
                            ("RHT", Dim::from(0u64)),
                        ],
                        project_rows::WorkflowArgs {
                            source: source.into(),
                            weight: (&up.weight).into(),
                            weight_scale: (&up.operands.scale.tensor).into(),
                            weight_bound: (&up.operands.bound.tensor).into(),
                            rht: (&no_rht).into(),
                        },
                    )
                    .map(|expanded| expanded.value)
            };
            let gate_input = expand(graph, gate_up, &projection.r1, gate_rank, &gate_up_weight)?;
            let decay_input = expand(graph, alpha_up, &projection.r2, alpha_rank, &alpha_up_weight)?;
            let decay_lower = decay_lower.f32();
            if chunked {
                graph
                    .enqueue(
                        chunk,
                        &dimensions,
                        kimi_delta_chunk::WorkflowArgs {
                            projection: (&projection.r0).into(),
                            beta: (&projection.r3).into(),
                            gate: (&gate_input).into(),
                            decay: (&decay_input).into(),
                            convolution: (&convolution).into(),
                            rate: (&rate).into(),
                            time_bias: (&time_bias).into(),
                            recurrent_norm: (&recurrent_norm).into(),
                            segments: controls.segments.tensor().into(),
                            stop: controls.stop.tensor().into(),
                            previous_bank: controls.previous_bank.tensor().into(),
                            previous_tape: controls.previous_tape.tensor().into(),
                            following_bank: controls.following_bank.tensor().into(),
                            window: window.tensor_mut().into(),
                            delta: delta.tensor_mut().into(),
                            tape: tape.tensor_mut().into(),
                            norm_epsilon,
                            epsilon: topology.epsilon.f32(),
                            decay_lower,
                            grouped: topology.grouped.into(),
                            gate_function,
                            slab_banks,
                        },
                    )?
                    .value
            } else {
                graph
                    .enqueue(
                        step,
                        &dimensions,
                        kimi_delta_step::WorkflowArgs {
                            projection: (&projection.r0).into(),
                            beta: (&projection.r3).into(),
                            gate: (&gate_input).into(),
                            decay: (&decay_input).into(),
                            convolution: (&convolution).into(),
                            rate: (&rate).into(),
                            time_bias: (&time_bias).into(),
                            recurrent_norm: (&recurrent_norm).into(),
                            segments: controls.segments.tensor().into(),
                            stop: controls.stop.tensor().into(),
                            previous_bank: controls.previous_bank.tensor().into(),
                            previous_tape: controls.previous_tape.tensor().into(),
                            following_bank: controls.following_bank.tensor().into(),
                            window: window.tensor_mut().into(),
                            delta: delta.tensor_mut().into(),
                            tape: tape.tensor_mut().into(),
                            norm_epsilon,
                            epsilon: topology.epsilon.f32(),
                            decay_lower,
                            grouped: topology.grouped.into(),
                            gate_function,
                            slab_banks,
                        },
                    )?
                    .value
            }
        }
    };
    let gated = if let Some(rht) = kernels.rht.filter(|r| r.rht_out && r.fused_out == 0) {
        let rht_act = rht.rht_act.ok_or("recurrent output rht missing rht_act")?;
        let (seed, layer, role) = rht.basis.dense_fwht_args();
        let flat_width = &block.value_heads * &block.value_width;
        let flat_in = gated.reshape(&[block.rows.clone(), flat_width.clone()]);
        let flat_rot = crate::operators::routed::graph::apply_rht_2d(
            graph,
            rht_act,
            &flat_in,
            &block.rows,
            &flat_width,
            seed.into(),
            layer.into(),
            role,
        )?;
        flat_rot.reshape(&[
            block.rows.clone(),
            block.value_heads.clone(),
            block.value_width.clone(),
        ])
    } else {
        gated.reshape(&[
            block.rows.clone(),
            block.value_heads.clone(),
            block.value_width.clone(),
        ])
    };
    let inject = join.inject(graph, &block.rows, constants)?;
    let [streams, injected] = join.dimensions();
    let rht_out_tag = GraphConstant::empty_of(
        graph,
        Element::i32(),
        &[0, fused_rht_out_mode],
        constants,
    )?;
    let output = graph
        .enqueue(
            G::pick(kernels.output, &block.rows),
            &[
                ("M", block.rows.clone()),
                ("D", block.hidden.clone()),
                streams,
                injected,
                ("Q", block.value_heads.clone()),
                ("W", block.value_width.clone()),
                ("OS", output.operands.scale.extent.clone()),
                ("OB", output.operands.bound.extent.clone()),
                ("RHT", Dim::from(fused_rht_out_mode)),
            ],
            attention_output::WorkflowArgs {
                hidden: residual.into(),
                inject: (&inject).into(),
                gated: (&gated).into(),
                output_weight: (&output.weight).into(),
                unrounded: join.unrounded_arg(),
                output_scale: (&output.operands.scale.tensor).into(),
                output_bound: (&output.operands.bound.tensor).into(),
                rht: (&rht_out_tag).into(),
            },
        )?
        .value;
    Ok((
        output,
        RecurrentStatePorts {
            window,
            delta,
            tape,
        },
        controls,
    ))
}

/// Project unrotated `(alpha, beta)` through a single 2-way `project_segments`
/// and splice them into the trailing `2 * NV` columns of `projection`.
#[allow(clippy::too_many_arguments)]
fn splice_unrotated_ab<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    splice: RecurrentSpliceAbEntries<'a, G>,
    block: &RecurrentBlock,
    hidden_f32: &WorkflowTensor,
    input_norm: &WorkflowTensor,
    parts: &(&'static str, Dim),
    normalized: &(&'static str, Dim),
    epsilon: Argument<f32>,
    pre_unrot_act: Option<&WorkflowTensor>,
    alpha_weight: &WorkflowTensor,
    beta_weight: &WorkflowTensor,
    projection: &mut WorkflowTensor,
    constants: &mut Vec<GraphConstant>,
) -> Result<(), GraphError> {
    let owned_unrot;
    let unrot_a = match pre_unrot_act {
        Some(t) => t,
        None => {
            let out_rows = GraphConstant::row_identity(graph, &block.rows, Some("M"))?;
            let hidden_3d = hidden_f32.reshape(&[
                block.rows.clone(),
                parts.1.clone(),
                block.hidden.clone(),
            ]);
            owned_unrot = graph
                .enqueue(
                    splice.unrot_narrow,
                    &[
                        ("M", block.rows.clone()),
                        ("O", block.rows.clone()),
                        ("D", block.hidden.clone()),
                        parts.clone(),
                        normalized.clone(),
                    ],
                    readout_features_rows::WorkflowArgs {
                        hidden: (&hidden_3d).into(),
                        norm: input_norm.into(),
                        out_rows: out_rows.port().tensor().into(),
                        epsilon,
                    },
                )?
                .value;
            constants.push(out_rows);
            &owned_unrot
        }
    };
    let empty_w = alpha_weight.slice_leading(0, 0);
    let absent = GraphConstant::absent(graph, constants)?.tensor().clone();
    let ab = graph.enqueue(
        G::pick(splice.ab_project, &block.rows),
        &[
            ("M", block.rows.clone()),
            ("K", block.hidden.clone()),
            ("N0", block.value_heads.clone()),
            ("N1", block.value_heads.clone()),
            ("N2", Dim::from(0)),
            ("N3", Dim::from(0)),
            ("WS0", Dim::from(0)),
            ("WS1", Dim::from(0)),
            ("WS2", Dim::from(0)),
            ("WS3", Dim::from(0)),
            ("WB0", Dim::from(0)),
            ("WB1", Dim::from(0)),
            ("WB2", Dim::from(0)),
            ("WB3", Dim::from(0)),
        ],
        project_segments::WorkflowArgs {
            source: unrot_a.into(),
            w0: alpha_weight.into(),
            w1: beta_weight.into(),
            w2: (&empty_w).into(),
            w3: (&empty_w).into(),
            w0_scale: (&absent).into(),
            w1_scale: (&absent).into(),
            w2_scale: (&absent).into(),
            w3_scale: (&absent).into(),
            w0_bound: (&absent).into(),
            w1_bound: (&absent).into(),
            w2_bound: (&absent).into(),
            w3_bound: (&absent).into(),
        },
    )?;
    let p = block.channels() + &block.value_heads * &block.value_width + &block.value_heads * 2u64;
    graph.enqueue(
        splice.splice,
        &[
            ("M", block.rows.clone()),
            ("P", p),
            ("NV", block.value_heads.clone()),
        ],
        gated_delta_splice_ab::WorkflowArgs {
            projection: projection.into(),
            alpha: (&ab.r0).into(),
            beta: (&ab.r1).into(),
        },
    )?;
    Ok(())
}
