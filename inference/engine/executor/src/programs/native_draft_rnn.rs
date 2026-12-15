//! Inkling DSpark uses the draft graph builder for both context append and
//! proposal. The proposal keeps every intermediate on the device, including
//! the embedding indices selected by the recurrent steps. Projecting
//! `h_draft + hidden_out_w @ latent + hidden_out_b` through the resident head
//! avoids materializing a second vocabulary-sized weight.

use super::graph::attention::{
    AttentionControls, AttentionRows, HeadNorms, History, Rotary, attend,
};
use super::graph::draft::{
    Arg, Arg::*, DraftBindings, DraftCensus, DraftGraph, DraftPlan, DraftRun, Port,
};
use super::graph::weights::{WeightPorts, gather, progressive_planes};
use super::native_draft::{
    BlockLayer, DraftGeometry, DraftGraphClass, PassControls, TokenOutput, TokenRows,
    backbone_layers, bind_history, controls, draft_token_rows, write_controls,
};
use super::{HeadOutput, HeadSelections, TargetCatalog};
use crate::{
    DraftProgramPlan, HeadLaunchCore, InvariantError, ModelLoadPlan, OutputLease, ProgramStorage,
    ResidentHead, SubmitError, WorkspaceLease,
    completion::{CompletionWaiter, DeviceCompletion},
    experts::ExpertBank,
    operators::attention::{FreshRows, fresh_rows},
};
use magnitude_family_contracts::{
    DraftDefinition, DraftFusion, DraftMask, DraftMethod, HeadNorm, MarkovHead, Operator,
    SublayerIndex, WeightKind, WeightRole, WeightScope,
};
use magnitude_kernels::entries::{
    feature_rows, head_l2_clip, rnn_markov_gate, token_confidence, vision_linear, widen_rows,
};
use seismic::{Charges, Element, Tensor};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// Only recurrent weights and biases are owned here. The shared step graph
/// reserves temporary storage for the largest admitted launch.
#[derive(Clone, Debug, Default)]
pub(crate) struct RnnDraftBudget {
    pub(crate) markov_tensors: Vec<u64>,
}

impl RnnDraftBudget {
    pub(crate) fn of(draft: &DraftDefinition, hidden: u64) -> Self {
        let mut markov_tensors = Vec::new();
        if let DraftMethod::DSpark {
            markov: MarkovHead::RnnHidden(cfg),
            ..
        } = &draft.method
        {
            let r = cfg.rank;
            let r3 = r.saturating_mul(3);
            for bytes in [
                r3.saturating_mul(r).saturating_mul(2),      // w_h_gpu (BF16)
                r3.saturating_mul(r).saturating_mul(2),      // w_e_gpu (BF16)
                r3.saturating_mul(hidden).saturating_mul(2), // w_x_gpu (BF16)
                r3.saturating_mul(hidden).saturating_mul(2), // w_frnn_gpu (BF16)
                r3.saturating_mul(4),                        // rnn_b_gpu (F32)
                hidden.saturating_mul(r).saturating_mul(2),  // hidden_out_w_gpu (BF16)
                hidden.saturating_mul(4),                    // hidden_out_b_gpu (F32)
            ] {
                if bytes > 0 {
                    markov_tensors.push(bytes);
                }
            }
        }

        Self { markov_tensors }
    }
    pub(crate) fn allocations(&self) -> Vec<u64> {
        self.markov_tensors.clone()
    }
    pub(crate) fn total_bytes(&self) -> Result<u64, String> {
        self.allocations().into_iter().try_fold(0u64, |acc, b| {
            acc.checked_add(b)
                .ok_or_else(|| "RNN draft binding constant bytes overflow".to_owned())
        })
    }
}

fn invalid(message: impl Into<String>) -> SubmitError {
    SubmitError::Invariant(InvariantError {
        context: "native draft program",
        detail: message.into(),
    })
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn i32_bytes(values: &[i32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}
fn bf16_tensor(charges: &Charges, shape: &[u64], values: &[f32]) -> Result<Tensor, SubmitError> {
    Tensor::from_host(
        charges,
        Element::bf16(),
        shape,
        &act_bytes(Element::bf16(), values)?,
    )
    .map_err(SubmitError::from_tensor)
}
fn f32_tensor(charges: &Charges, shape: &[u64], values: &[f32]) -> Result<Tensor, SubmitError> {
    Tensor::from_host(charges, Element::f32(), shape, &f32_bytes(values))
        .map_err(SubmitError::from_tensor)
}
fn act_bytes(elem: Element, values: &[f32]) -> Result<Vec<u8>, SubmitError> {
    if elem == Element::bf16() {
        Ok(values
            .iter()
            .map(|v| (seismic::bf16_round(*v).to_bits() >> 16) as u16)
            .flat_map(|b| b.to_le_bytes())
            .collect())
    } else if elem == Element::f16() {
        Ok(values
            .iter()
            .map(|&v| seismic::f16_bits(v))
            .flat_map(|b| b.to_le_bytes())
            .collect())
    } else {
        Err(invalid(format!(
            "unsupported draft activation element {elem:?}"
        )))
    }
}

fn read_f32(t: &Tensor) -> Result<Vec<f32>, SubmitError> {
    let bytes = t.read_to_host().map_err(SubmitError::from)?;
    if t.element() == Element::f32() {
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    } else if t.element() == Element::bf16() {
        Ok(bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect())
    } else if t.element() == Element::f16() {
        Ok(bytes
            .chunks_exact(2)
            .map(|b| seismic::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect())
    } else {
        Err(invalid(format!(
            "unsupported draft tensor element {:?}",
            t.element()
        )))
    }
}

/// A proposal uses the same transaction's final accepted tap for each
/// sequence. Physical KV addresses can be recycled, copied or rolled back
/// without retaining another copy of the conditioning history.
fn anchor_features(fused: &[f32], segments: &[[i32; 2]], hidden: usize, slots: usize) -> Vec<f32> {
    let mut features = Vec::with_capacity(slots * hidden);
    for row in super::native_draft::anchor_rows(segments) {
        let at = row as usize * hidden;
        features.extend_from_slice(&fused[at..at + hidden]);
    }
    features.resize(slots * hidden, 0.0);
    features
}

pub(crate) struct PreparedRnnDraft {
    draft: DraftDefinition,
    hidden: u64,
    activation: Element,
    entries: BTreeMap<u64, PreparedPass<Injection>>,
    proposals: BTreeMap<(u64, u64), PreparedPass<Proposal>>,
    budget: RnnDraftBudget,
}

impl PreparedRnnDraft {
    pub(crate) fn prepare(
        catalog: &mut TargetCatalog,
        load: &ModelLoadPlan,
        program: &DraftProgramPlan,
        geometry: &DraftGeometry<'_>,
        classes: &[DraftGraphClass],
    ) -> Result<Self, SubmitError> {
        let draft = geometry.draft;
        let hidden = program.hidden();
        let mut entries = BTreeMap::new();
        let mut proposals = BTreeMap::new();
        let lookup = |role| Format::planned(load, role);
        let plan = || {
            RnnPlan::new(
                draft,
                hidden,
                geometry.definition.decoder.active_vocabulary(),
                &geometry.layers,
                &lookup,
            )
        };
        let (entry_shapes, proposal_shapes) = shapes(classes);
        for rows in entry_shapes {
            let mut graph = DraftGraph::new(&mut *catalog);
            let mut p = plan();
            let ports = p.inject(&mut graph, rows, program).map_err(invalid)?;
            entries.insert(rows, p.finish(graph, ports)?);
        }
        for (slots, steps) in proposal_shapes {
            let mut graph = DraftGraph::new(&mut *catalog);
            let mut p = plan();
            let ports = p
                .propose(&mut graph, slots, steps, load, program, geometry)
                .map_err(invalid)?;
            proposals.insert((slots, steps), p.finish(graph, ports)?);
        }
        Ok(Self {
            entries,
            proposals,
            draft: draft.clone(),
            hidden,
            activation: program.activation(),
            budget: RnnDraftBudget::of(draft, hidden),
        })
    }

    pub(crate) fn recordings(&self) -> Result<seismic::GraphCensus, String> {
        DraftPlan::recordings(self.entries.values().map(|pass| &pass.plan)
            .chain(self.proposals.values().map(|pass| &pass.plan)))
    }

    pub(crate) fn storage(&self) -> ProgramStorage {
        self.entries
            .values()
            .map(|p| p.plan.storage())
            .chain(self.proposals.values().map(|p| p.plan.storage()))
            .fold(ProgramStorage::default(), ProgramStorage::most)
    }

    pub(crate) fn binding_constant_allocations(&self) -> Vec<u64> {
        self.budget.allocations()
    }

    pub(crate) fn binding_constant_bytes(&self) -> Result<u64, String> {
        self.budget.total_bytes()
    }

    pub(crate) fn bind(
        &self,
        charges: &Charges,
        resident: &ResidentHead,
        bank: Option<&ExpertBank>,
    ) -> Result<BoundRnnDraft, SubmitError> {
        // Only the host tap fusion and the column-split recurrent matrices
        // need host access. Norms, projections and tables stay resident.
        let read_role = |scope: WeightScope, kind: WeightKind| -> Result<Vec<f32>, SubmitError> {
            let bw = resident
                .weights
                .get(WeightRole { scope, kind })
                .map_err(invalid)?;
            read_f32(bw.tensor())
        };

        if !matches!(self.draft.mask, DraftMask::Learned(_)) {
            return Err(invalid("RNN draft requires a learned mask"));
        }

        let (fuse_weights, fuse_norms) = match &self.draft.fusion {
            DraftFusion::SoftmaxMix { norms, .. } => {
                if norms.len() != self.draft.blocks.len() + 1 {
                    return Err(invalid(format!(
                        "BoundRnnDraft SoftmaxMix fusion requires {} norms (blocks + f_rnn), got {}",
                        self.draft.blocks.len() + 1,
                        norms.len(),
                    )));
                }
                let fw = read_role(WeightScope::Draft, WeightKind::DraftFusion)?;
                let mut fn_vecs = Vec::with_capacity(norms.len());
                for (i, n) in norms.iter().enumerate() {
                    let scope = if i < self.draft.blocks.len() {
                        WeightScope::DraftSublayer(SublayerIndex {
                            block: i as u32,
                            sublayer: 0,
                        })
                    } else {
                        WeightScope::Draft
                    };
                    fn_vecs.push((
                        read_role(scope, WeightKind::DraftFusionNorm)?,
                        n.epsilon as f32,
                    ));
                }
                (fw, fn_vecs)
            }
            DraftFusion::Linear { .. } => {
                return Err(invalid(
                    "BoundRnnDraft requires DraftFusion::SoftmaxMix (linear fusion is unsupported)",
                ));
            }
        };

        let markov = match &self.draft.method {
            DraftMethod::DSpark {
                markov: MarkovHead::RnnHidden(cfg),
                ..
            } => MarkovWeights::from_values(
                charges,
                cfg.rank,
                self.hidden,
                &read_role(WeightScope::Draft, WeightKind::MarkovRnnWeight)?,
                &read_role(WeightScope::Draft, WeightKind::MarkovRnnBias)?,
                &read_role(WeightScope::Draft, WeightKind::MarkovHiddenOutWeight)?,
                &read_role(WeightScope::Draft, WeightKind::MarkovHiddenOutBias)?,
            )?,
            _ => {
                return Err(invalid(
                    "BoundRnnDraft requires DraftMethod::DSpark with MarkovHead::RnnHidden",
                ));
            }
        };

        let mut inject_graphs = BTreeMap::new();
        for (&rows, pass) in &self.entries {
            inject_graphs.insert(rows, pass.bind(charges, resident, &markov, bank)?);
        }
        let mut proposals = BTreeMap::new();
        for (&key, pass) in &self.proposals {
            proposals.insert(key, pass.bind(charges, resident, &markov, bank)?);
        }
        Ok(BoundRnnDraft {
            draft: self.draft.clone(),
            activation: self.activation,
            hidden: self.hidden,
            inject_graphs,
            proposals,
            fuse_weights,
            fuse_norms,
            markov,
        })
    }
}

struct MarkovWeights {
    w_h_gpu: Tensor,
    w_e_gpu: Tensor,
    w_x_gpu: Tensor,
    w_frnn_gpu: Tensor,
    rnn_b_gpu: Tensor,
    hidden_out_w_gpu: Tensor,
    hidden_out_b_gpu: Tensor,
}

type MarkovBinding = (Port, fn(&MarkovWeights) -> &Tensor);

struct PreparedPass<P> {
    plan: DraftPlan,
    weights: Arc<WeightPorts>,
    markov: Vec<MarkovBinding>,
    ports: P,
}

impl<P: Clone> PreparedPass<P> {
    fn bind(
        &self,
        charges: &Charges,
        resident: &ResidentHead,
        markov: &MarkovWeights,
        bank: Option<&ExpertBank>,
    ) -> Result<BoundPass<P>, SubmitError> {
        let mut weights = self.weights.resolve(resident, bank)?;
        weights.extend(self.markov.iter().map(|(p, get)| (*p, get(markov).clone())));
        Ok(BoundPass {
            run: self.plan.bind(charges),
            layout: self.weights.clone(),
            weights,
            ports: self.ports.clone(),
        })
    }
}

struct BoundPass<P> {
    run: DraftRun,
    layout: Arc<WeightPorts>,
    weights: Vec<(Port, Tensor)>,
    ports: P,
}

impl<P> BoundPass<P> {
    fn bind(
        &self,
        workspace: &WorkspaceLease,
        output: &OutputLease,
    ) -> Result<DraftBindings, SubmitError> {
        let mut bindings = self.run.bind(workspace, output).map_err(invalid)?;
        for (port, tensor) in &self.weights {
            bindings.set(*port, tensor);
        }
        Ok(bindings)
    }
}

#[derive(Clone)]
struct LayerPorts {
    history: History,
    controls: AttentionControls,
}

#[derive(Clone)]
struct Injection {
    context: Vec<Port>,
    layers: Vec<LayerPorts>,
}

#[derive(Clone)]
struct Proposal {
    anchors: Port,
    embeddings: Port,
    layers: Vec<LayerPorts>,
    frnn: Port,
    selection: Selection,
}

#[derive(Clone)]
struct Selection {
    packed: Port,
    tokens: Port,
    confidence: Port,
}

enum Readout {
    Packed(Projection),
    Planes(super::graph::readout::Planes),
}

pub(crate) struct BoundRnnDraft {
    draft: DraftDefinition,
    hidden: u64,
    activation: Element,
    inject_graphs: BTreeMap<u64, BoundPass<Injection>>,
    proposals: BTreeMap<(u64, u64), BoundPass<Proposal>>,
    fuse_weights: Vec<f32>,
    fuse_norms: Vec<(Vec<f32>, f32)>,
    markov: MarkovWeights,
}

fn draft_scope(layer: usize, sublayer: u32) -> WeightScope {
    WeightScope::DraftSublayer(SublayerIndex {
        block: layer as u32,
        sublayer,
    })
}

/// The census and live compilation read the same planned formats. The
/// resulting plans name roles only. Bind resolves each role exactly once.
struct RnnPlan<'a> {
    draft: &'a DraftDefinition,
    hidden: u64,
    active_vocab: u64,
    history: &'a [(u64, u32)],
    lookup: &'a dyn Fn(WeightRole) -> Result<Format, String>,
    resident: WeightPorts,
    markov: Vec<MarkovBinding>,
}

struct Format {
    element: Element,
    scale: bool,
    bound: bool,
    rows: u64,
}

impl Format {
    fn planned(load: &crate::ModelLoadPlan, role: WeightRole) -> Result<Self, String> {
        let w = if role.kind == WeightKind::Output {
            load.planned_output(role.scope)
        } else {
            load.weight_by_role(role)
        }
        .ok_or_else(|| format!("missing DSpark weight {role:?}"))?;
        Ok(Self {
            element: w.resident,
            scale: w.scale_extent() > 0,
            bound: w.bound > 0,
            rows: match role.kind {
                WeightKind::Embedding | WeightKind::MarkovEmbedding => w.table_slots(),
                _ => 0,
            },
        })
    }
}

struct Projection {
    tensor: Port,
    element: Element,
    scale: Option<Port>,
    bound: Option<Port>,
}

fn optional_read(p: Option<Port>) -> Arg {
    p.map_or(Absent, Read)
}

fn shapes(classes: &[DraftGraphClass]) -> (BTreeSet<u64>, BTreeSet<(u64, u64)>) {
    let entries = classes
        .iter()
        .map(|c| c.entry_rows)
        .filter(|&rows| rows > 0)
        .collect();
    let proposals = classes
        .iter()
        .filter(|c| c.slots > 0 && c.proposals > 0)
        .map(|c| (c.slots, c.proposals))
        .collect();
    (entries, proposals)
}

impl PreparedRnnDraft {
    /// A launch that commits rows and proposes runs its two steps in order
    /// on the same leases. The arena high water is the componentwise maximum.
    pub(crate) fn census(
        catalog: &mut DraftCensus,
        load: &ModelLoadPlan,
        program: &DraftProgramPlan,
        geometry: &DraftGeometry<'_>,
        classes: &[DraftGraphClass],
    ) -> Result<(ProgramStorage, usize), SubmitError> {
        let draft = geometry.draft;
        let lookup = |role| Format::planned(load, role);
        let plan = || {
            RnnPlan::new(
                draft,
                program.hidden(),
                geometry.definition.decoder.active_vocabulary(),
                &geometry.layers,
                &lookup,
            )
        };
        let mut storage = ProgramStorage::default();
        let mut launches = 0usize;
        let mut account = |g: DraftGraph<'_>| -> Result<(), SubmitError> {
            launches = launches.max(g.launches());
            let bytes = g.storage().map_err(invalid)?;
            storage = storage.most(bytes);
            Ok(())
        };
        let (entries, proposals) = shapes(classes);
        let mut injection = BTreeMap::new();
        for rows in entries {
            let start = catalog.calls.len();
            let mut g = DraftGraph::new(&mut *catalog);
            plan().inject(&mut g, rows, program).map_err(invalid)?;
            account(g)?;
            injection.insert(rows, start..catalog.calls.len());
        }
        for (slots, steps) in proposals {
            let quote = classes.iter().any(|class| {
                !class.shaped
                    && !class.device
                    && class.entry_rows == slots
                    && class.slots == slots
                    && class.proposals == steps
            });
            let start = quote.then(|| catalog.begin_after(injection[&slots].clone()));
            let mut g = DraftGraph::new(&mut *catalog);
            plan()
                .propose(&mut g, slots, steps, load, program, geometry)
                .map_err(invalid)?;
            account(g)?;
            if let Some(start) = start {
                catalog.proposals.push((
                    steps
                        .try_into()
                        .map_err(|_| invalid("DSpark proposal count exceeds u8"))?,
                    draft.block_rows(steps),
                    slots,
                    start..catalog.calls.len(),
                ));
            }
        }
        Ok((storage, launches))
    }
}

impl<'a> RnnPlan<'a> {
    fn new(
        draft: &'a DraftDefinition,
        hidden: u64,
        active_vocab: u64,
        history: &'a [(u64, u32)],
        lookup: &'a dyn Fn(WeightRole) -> Result<Format, String>,
    ) -> Self {
        Self {
            draft,
            hidden,
            active_vocab,
            history,
            lookup,
            resident: WeightPorts::default(),
            markov: Vec::new(),
        }
    }

    fn finish<P>(self, g: DraftGraph<'_>, ports: P) -> Result<PreparedPass<P>, SubmitError> {
        Ok(PreparedPass {
            plan: g.finish().map_err(invalid)?,
            weights: Arc::new(self.resident),
            markov: self.markov,
            ports,
        })
    }

    fn weight(
        &mut self,
        g: &mut DraftGraph<'_>,
        scope: WeightScope,
        kind: WeightKind,
    ) -> Result<Projection, String> {
        let role = WeightRole { scope, kind };
        let w = (self.lookup)(role)?;
        Ok(Projection {
            tensor: self.resident.weight(g, role),
            element: w.element,
            scale: w.scale.then(|| self.resident.scale(g, role)),
            bound: w.bound.then(|| self.resident.bound(g, role)),
        })
    }

    fn output(&mut self, g: &mut DraftGraph<'_>) -> Result<Projection, String> {
        let scope = if self.draft.output.is_some() {
            WeightScope::Draft
        } else {
            WeightScope::Target
        };
        let mut lm = self.weight(g, scope, WeightKind::Output)?;
        lm.tensor = g.view(lm.tensor, lm.element, &[self.active_vocab, self.hidden], 0);
        Ok(lm)
    }

    fn markov(
        &mut self,
        g: &mut DraftGraph<'_>,
        kind: WeightKind,
        get: fn(&MarkovWeights) -> &Tensor,
    ) -> Port {
        let port = g.weight(WeightRole {
            scope: WeightScope::Draft,
            kind,
        });
        self.markov.push((port, get));
        port
    }

    /// Context weights can differ from the ordinary K/V projections.
    /// The append itself always uses the draft plan's history codec.
    fn inject(
        &mut self,
        g: &mut DraftGraph<'_>,
        rows: u64,
        program: &DraftProgramPlan,
    ) -> Result<Injection, String> {
        let activation = program.activation();
        let mut context = Vec::new();
        let mut layers = Vec::new();
        for (l, layer) in program.blocks().iter().enumerate() {
            let Operator::Attention(attn) = &self.draft.blocks[l].sublayers[0].op else {
                return Err("DSpark requires attention in sublayer 0".into());
            };
            let scope = draft_scope(l, 0);
            let binding = &layer.injection;
            let (kv, w) = (attn.kv_heads, attn.width);
            let (key_kind, value_kind, norm_kind, norm) =
                if let Some(projections) = &self.draft.context_projections {
                    (
                        WeightKind::DraftContextKey,
                        Some(WeightKind::DraftContextValue),
                        WeightKind::DraftContextKeyNorm,
                        &projections[l].key_norm,
                    )
                } else {
                    let FreshRows::Own(projected) = fresh_rows(attn) else {
                        return Err("DSpark injection requires locally owned history".into());
                    };
                    (
                        WeightKind::Key,
                        binding
                            .shape
                            .form
                            .projects_values()
                            .then_some(WeightKind::Value),
                        WeightKind::KeyNorm,
                        &projected.key_norm,
                    )
                };
            let input = g.input(activation, &[rows, self.hidden]);
            let mut project = |g: &mut DraftGraph<'_>, kind| {
                let wt = self.weight(g, scope, kind)?;
                let values = super::graph::attention::project_bound(
                    g,
                    input,
                    wt.tensor,
                    wt.scale,
                    wt.bound,
                    rows,
                    1,
                    self.hidden,
                    kv * w,
                    activation,
                    wt.element,
                    activation,
                )?;
                Ok::<_, String>(g.reshape(values, &[rows, kv, w]))
            };
            let mut key = project(g, key_kind)?;
            let value = match value_kind {
                Some(kind) => Some(project(g, kind)?),
                None if binding.shape.form.stored_key() => None,
                None => Some(key),
            };
            let controls = controls(g, rows, 0, &attn.gate);
            let norm_role = WeightRole {
                scope,
                kind: norm_kind,
            };
            let mut eps = self.draft.output_norm.epsilon as f32;
            let gamma = match norm {
                HeadNorm::Rms(norm) => {
                    eps = norm.epsilon as f32;
                    Some(self.resident.weight(g, norm_role))
                }
                HeadNorm::None => None,
                HeadNorm::L2Clip {
                    threshold,
                    epsilon,
                    scale,
                } => {
                    let scale = scale.as_ref().map(|_| self.resident.weight(g, norm_role));
                    let clipped = g.local(activation, &[rows, kv, w]);
                    g.call::<head_l2_clip::Entry>(
                        &head_l2_clip::Spec {
                            a: activation,
                            y: activation,
                            has_scale: scale.is_some(),
                            precision: g.precision(),
                        },
                        &[
                            ("M", Dim(rows)),
                            ("H", Dim(kv)),
                            ("W", Dim(w)),
                            ("SC", Dim(kv)),
                            ("x", Read(key)),
                            ("scale", optional_read(scale)),
                            ("coordinates", Read(controls.coordinates)),
                            ("threshold", F32(*threshold as f32)),
                            ("eps", F32(*epsilon as f32)),
                            ("log_floor", F32(1.0)),
                            ("log_alpha", F32(0.0)),
                            ("out", Write(clipped)),
                        ],
                    )?;
                    key = clipped;
                    None
                }
            };
            let value_norm = binding.shape.form.value_norm.then(|| {
                g.constant(
                    Element::f32(),
                    &[w],
                    (0..w).flat_map(|_| 1f32.to_le_bytes()).collect(),
                )
            });
            let (capacity, slab_rows) = self.history[l];
            let history = History::external(g, binding, capacity, slab_rows.into())?;
            let rotary = Rotary::new(g, &attn.rotary)?;
            let mut binding = *binding;
            binding.shape.form.key_norm = gamma.is_some();
            let out = attend(
                g,
                &binding,
                AttentionRows {
                    m: rows,
                    segments: 0,
                    q: None,
                    gate: None,
                    k: Some(key),
                    v: value,
                    coordinates: controls.coordinates,
                    visible: None,
                    fresh: None,
                    destinations: controls.destinations,
                    selection: None,
                },
                history.clone(),
                rotary,
                HeadNorms {
                    query: None,
                    key: gamma,
                    value: value_norm,
                    sinks: None,
                },
                eps,
                attn.scale as f32,
            )?;
            assert!(out.is_none(), "injection only writes history");
            layers.push(LayerPorts { history, controls });
            context.push(input);
        }
        Ok(Injection { context, layers })
    }

    /// One device transaction from gathered anchors to the last proposal.
    /// Gather the learned mask once and reuse it for all non-anchor rows.
    fn propose(
        &mut self,
        g: &mut DraftGraph<'_>,
        slots: u64,
        steps: u64,
        load: &ModelLoadPlan,
        program: &DraftProgramPlan,
        geometry: &DraftGeometry<'_>,
    ) -> Result<Proposal, String> {
        let h = self.hidden;
        let block = self.draft.block_rows(steps);
        let m = slots * block;
        let eps = self.draft.output_norm.epsilon as f32;
        let anchors = g.input(Element::i32(), &[slots]);
        let embeddings = g.input(Element::i32(), &[slots]);
        let frnn = g.input(Element::bf16(), &[slots, h]);
        let table = g.local(Element::f32(), &[slots + 1, h]);
        let widened = g.slice_leading(table, 0, slots);
        draft_token_rows(
            g,
            &mut self.resident,
            load,
            program,
            geometry,
            TokenRows::Slots(embeddings),
            slots,
            TokenOutput::Residual(Some(widened)),
        )?;
        let mask = self.weight(g, WeightScope::Draft, WeightKind::DraftMaskEmbedding)?;
        let source = g.view(mask.tensor, mask.element, &[1, h], 0);
        let dst = g.slice_leading(table, slots, slots + 1);
        g.call::<widen_rows::Entry>(
            &widen_rows::Spec {
                a: mask.element,
                precision: g.precision(),
            },
            &[
                ("M", Dim(1)),
                ("D", Dim(h)),
                ("rows", Read(source)),
                ("widened", Write(dst)),
            ],
        )?;
        let row_map = g.constant(
            Element::u32(),
            &[m],
            (0..m)
                .map(|i| if i % block == 0 { i / block } else { slots })
                .flat_map(|i| (i as u32).to_le_bytes())
                .collect(),
        );
        let hidden = g.local(Element::f32(), &[m, h]);
        g.call::<feature_rows::Entry>(
            &feature_rows::Spec {
                a: Element::f32(),
                precision: g.precision(),
            },
            &[
                ("M", Dim(slots + 1)),
                ("O", Dim(m)),
                ("D", Dim(h)),
                ("fused", Read(table)),
                ("out_rows", Read(row_map)),
                ("features", Write(hidden)),
            ],
        )?;
        let mut layers = Vec::new();
        let mut blocks = Vec::new();
        for (index, binding) in program.blocks().iter().enumerate() {
            let Operator::Attention(attn) = &self.draft.blocks[index].sublayers[0].op else {
                return Err("DSpark requires attention in sublayer 0".into());
            };
            let (capacity, slab) = self.history[index];
            let history = History::external(g, &binding.attention, capacity, slab.into())?;
            let controls = controls(g, m, geometry.segments.max(1), &attn.gate);
            layers.push(LayerPorts {
                history: history.clone(),
                controls,
            });
            blocks.push(BlockLayer {
                history,
                controls,
                rotary: Rotary::new(g, &attn.rotary)?,
                scale: attn.scale as f32,
            });
        }
        let hidden = backbone_layers(
            g,
            &mut self.resident,
            load,
            program,
            geometry,
            block,
            m,
            hidden,
            blocks,
        )?;
        // Gather just the rows that feed the recurrent head in step-major order.
        let count = slots * steps;
        let order = g.constant(
            Element::u32(),
            &[count],
            (0..count)
                .map(|i| i % slots * block + self.draft.proposal_row(i / slots))
                .flat_map(|row| (row as u32).to_le_bytes())
                .collect(),
        );
        let norm = self.weight(g, WeightScope::Draft, WeightKind::OutputNorm)?;
        let hidden = g.reshape(hidden, &[m, 1, h]);
        let residual = super::graph::readout::features(
            g,
            hidden,
            Some((norm.tensor, norm.element)),
            order,
            m,
            count,
            h,
            1,
            Element::f32(),
            eps,
        )?;
        let scope = program.projection_scope();
        let lm = if matches!(program.projection(), crate::ReadoutHead::Qualified { .. }) {
            Readout::Planes(progressive_planes(
                g,
                &mut self.resident,
                load,
                scope,
                self.active_vocab,
                h,
            )?)
        } else {
            Readout::Packed(self.output(g)?)
        };
        let selection = self.chain(g, frnn, residual, anchors, slots, steps, lm)?;
        Ok(Proposal {
            anchors,
            embeddings,
            layers,
            frnn,
            selection,
        })
    }

    fn linear(
        g: &mut DraftGraph<'_>,
        input: Port,
        weight: Port,
        bias: Option<Port>,
        residual: Option<Port>,
        rows: u64,
        input_width: u64,
        width: u64,
        result: Element,
    ) -> Result<Port, String> {
        let out = g.local(result, &[rows, width]);
        g.call::<vision_linear::Entry>(
            &vision_linear::Spec {
                act: vision_linear::VisionActivation::None,
                a: Element::bf16(),
                w: Element::bf16(),
                b: Element::f32(),
                y: result,
                has_bias: bias.is_some(),
                has_residual: residual.is_some(),
                has_gate: false,
                has_clamp_min: false,
                has_clamp_max: false,
                precision: g.precision(),
            },
            &[
                ("M", Dim(rows)),
                ("K", Dim(input_width)),
                ("N", Dim(width)),
                ("x", Read(input)),
                ("weight", Read(weight)),
                ("bias", optional_read(bias)),
                ("residual", optional_read(residual)),
                ("gate", Absent),
                ("clamp_min", Absent),
                ("clamp_max", Absent),
                ("out", Write(out)),
            ],
        )?;
        Ok(out)
    }

    /// Project the step-invariant recurrent terms once. The selected token
    /// at k is both the returned candidate and the embedding index at k+1.
    fn chain(
        &mut self,
        g: &mut DraftGraph<'_>,
        frnn: Port,
        residual: Port,
        anchors: Port,
        m: u64,
        steps: u64,
        lm: Readout,
    ) -> Result<Selection, String> {
        let DraftMethod::DSpark {
            markov: MarkovHead::RnnHidden(cfg),
            ..
        } = &self.draft.method
        else {
            return Err("DSpark requires an RNN Markov head".into());
        };
        let (rank, h, v) = (cfg.rank, self.hidden, self.active_vocab);
        let a = Element::bf16();
        let f = Element::f32();
        let r3 = 3 * rank;
        let total = m * steps;
        let tokens = g.output(Element::i32(), &[steps * m]);
        let packed = g.output(Element::i32(), &[steps, m, 2]);
        let confidence = g.output(f, &[steps * m]);
        let order = super::graph::attention::identity(g, total);
        let hidden = g.local(a, &[total, h]);
        g.call::<feature_rows::Entry>(
            &feature_rows::Spec {
                a,
                precision: g.precision(),
            },
            &[
                ("M", Dim(total)),
                ("O", Dim(total)),
                ("D", Dim(h)),
                ("fused", Read(residual)),
                ("out_rows", Read(order)),
                ("features", Write(hidden)),
            ],
        )?;
        let w_frnn = self.markov(g, WeightKind::MarkovRnnWeight, |w| &w.w_frnn_gpu);
        let bias = self.markov(g, WeightKind::MarkovRnnBias, |w| &w.rnn_b_gpu);
        let w_x = self.markov(g, WeightKind::MarkovRnnWeight, |w| &w.w_x_gpu);
        let w_e = self.markov(g, WeightKind::MarkovRnnWeight, |w| &w.w_e_gpu);
        let w_h = (steps > 1).then(|| self.markov(g, WeightKind::MarkovRnnWeight, |w| &w.w_h_gpu));
        let w_out = self.markov(g, WeightKind::MarkovHiddenOutWeight, |w| {
            &w.hidden_out_w_gpu
        });
        let b_out = self.markov(g, WeightKind::MarkovHiddenOutBias, |w| &w.hidden_out_b_gpu);
        let base = Self::linear(g, frnn, w_frnn, Some(bias), None, m, h, r3, f)?;
        let base = g.reshape(base, &[m, 3, rank]);
        let x = Self::linear(g, hidden, w_x, None, None, total, h, r3, f)?;
        let mut state = g.constant(f, &[m, rank], vec![0; (m * rank * 4) as usize]);
        let mut state_a = None;
        let indices = super::graph::attention::identity(g, m);
        let rows = g.view(indices, Element::i32(), &[m], 0);
        let mut current = anchors;
        let softcap = self.draft.logit_softcap.unwrap_or(0.0) as f32;
        let emb = WeightRole {
            scope: WeightScope::Draft,
            kind: WeightKind::MarkovEmbedding,
        };
        let format = (self.lookup)(emb)?;
        let table = self.resident.weight(g, emb);
        let embedding = crate::EmbeddingBinding {
            table: format.element,
            activation: a,
        };
        for step in 0..steps {
            let (embedding, _) = gather(
                g,
                table,
                &embedding,
                current,
                m,
                format.rows,
                rank,
                1.0,
                None,
            )?;
            let he_e = Self::linear(g, embedding, w_e, None, None, m, rank, r3, f)?;
            let he_e = g.reshape(he_e, &[m, 3, rank]);
            let he_h = if let Some(previous) = state_a {
                let projected = Self::linear(
                    g,
                    previous,
                    w_h.expect("previous state implies multiple steps"),
                    None,
                    None,
                    m,
                    rank,
                    r3,
                    f,
                )?;
                g.reshape(projected, &[m, 3, rank])
            } else {
                g.constant(f, &[m, 3, rank], vec![0; (m * r3 * 4) as usize])
            };
            let x_row = g.slice_leading(x, step * m, (step + 1) * m);
            let x_row = g.reshape(x_row, &[m, 3, rank]);
            let next = g.local(f, &[m, rank]);
            let next_a = g.local(a, &[m, rank]);
            let latent = g.local(a, &[m, rank]);
            g.call::<rnn_markov_gate::Entry>(
                &rnn_markov_gate::Spec {
                    a,
                    precision: g.precision(),
                },
                &[
                    ("S", Dim(m)),
                    ("R", Dim(rank)),
                    ("h_prev", Read(state)),
                    ("base_frnn", Read(base)),
                    ("base_x", Read(x_row)),
                    ("he_h", Read(he_h)),
                    ("he_e", Read(he_e)),
                    ("h_next", Write(next)),
                    ("h_next_a", Write(next_a)),
                    ("latent", Write(latent)),
                ],
            )?;
            state = next;
            state_a = Some(next_a);
            let residual = g.slice_leading(residual, step * m, (step + 1) * m);
            let y = match lm {
                Readout::Packed(_) => a,
                Readout::Planes(_) => f,
            };
            let features =
                Self::linear(g, latent, w_out, Some(b_out), Some(residual), m, rank, h, y)?;
            let logits = match &lm {
                Readout::Planes(planes) => {
                    let hidden = g.reshape(features, &[m, 1, h]);
                    super::graph::readout::planes(
                        g, hidden, None, indices, m, m, v, h, 1, a, 0.0, softcap, *planes,
                    )?
                }
                Readout::Packed(lm) if softcap == 0.0 && h % 32 == 0 => {
                    super::graph::attention::project_bound(
                        g, features, lm.tensor, lm.scale, lm.bound, m, 1, h, v, a, lm.element, f,
                    )?
                }
                Readout::Packed(lm) => super::graph::readout::project(
                    g, features, lm.tensor, lm.scale, None, m, v, h, v, a, lm.element, softcap,
                )?,
            };
            current = g.slice_leading(tokens, step * m, step * m + m);
            let candidates = g.reshape(current, &[m, 1]);
            super::graph::readout::top(g, logits, m, v, 1, Some(candidates))?;
            let conf = g.slice_leading(confidence, step * m, step * m + m);
            g.call::<token_confidence::Entry>(
                &token_confidence::Spec {
                    precision: g.precision(),
                },
                &[
                    ("M", Dim(m)),
                    ("N", Dim(m)),
                    ("V", Dim(v)),
                    ("logits", Read(logits)),
                    ("rows", Read(rows)),
                    ("selected", Read(current)),
                    ("confidence", Write(conf)),
                ],
            )?;
        }
        Ok(Selection {
            packed,
            tokens,
            confidence,
        })
    }
}

impl MarkovWeights {
    /// Keep the four column groups contiguous, so every step shares the
    /// f_rnn product and every draft row is projected in one contraction.
    fn from_values(
        charges: &Charges,
        rank: u64,
        hidden: u64,
        rnn: &[f32],
        bias: &[f32],
        out: &[f32],
        out_bias: &[f32],
    ) -> Result<Self, SubmitError> {
        let gates = 3 * rank;
        let width = 2 * (rank + hidden);
        if rnn.len() as u64 != gates * width {
            return Err(invalid(format!(
                "MarkovRnnWeight has {} values, expected [{gates}, {width}]",
                rnn.len()
            )));
        }
        let columns = |offset: u64, count: u64| {
            let range = offset as usize..(offset + count) as usize;
            let values = rnn
                .chunks_exact(width as usize)
                .flat_map(|row| row[range.clone()].iter().copied())
                .collect::<Vec<_>>();
            bf16_tensor(charges, &[gates, count], &values)
        };
        Ok(Self {
            w_h_gpu: columns(0, rank)?,
            w_e_gpu: columns(rank, rank)?,
            w_x_gpu: columns(2 * rank, hidden)?,
            w_frnn_gpu: columns(2 * rank + hidden, hidden)?,
            rnn_b_gpu: f32_tensor(charges, &[gates], bias)?,
            hidden_out_w_gpu: bf16_tensor(charges, &[hidden, rank], out)?,
            hidden_out_b_gpu: f32_tensor(charges, &[hidden], out_bias)?,
        })
    }
    fn constant_bytes(&self) -> Result<u64, &'static str> {
        let mut total = 0u64;
        for t in [
            &self.w_h_gpu,
            &self.w_e_gpu,
            &self.w_x_gpu,
            &self.w_frnn_gpu,
            &self.rnn_b_gpu,
            &self.hidden_out_w_gpu,
            &self.hidden_out_b_gpu,
        ] {
            total = total
                .checked_add(t.storage_bytes())
                .ok_or("RNN draft constant charge overflows")?;
        }
        Ok(total)
    }
}

impl BoundRnnDraft {
    pub(crate) fn constant_bytes(&self) -> Result<u64, &'static str> {
        self.markov.constant_bytes()
    }
    pub(crate) fn execute(
        &mut self,
        core: &HeadLaunchCore,
        embedding: &crate::device_table::ResidentTable,
        row_class_slots: usize,
        workspace: &WorkspaceLease,
        output: &OutputLease,
        windows: &[Option<u64>],
        waiter: &CompletionWaiter,
        bank: Option<&Arc<ExpertBank>>,
        charges: &Charges,
    ) -> Result<(DeviceCompletion, HeadOutput), SubmitError> {
        let draft = &self.draft;
        let h = self.hidden as usize;
        let batch = core.batch();
        let entry = batch.upload();
        let block = batch.chain().next();
        let steps = batch.steps();
        let actual_slots = batch.actual_slots();

        let crate::HeadState::Owned {
            advances,
            conditioning,
            ..
        } = core.state()
        else {
            return Err(invalid("a separate draft requires its own history"));
        };
        let planes = advances
            .first()
            .ok_or_else(|| invalid("missing DSpark advance"))?
            .bindings()
            .history;
        let slots = row_class_slots;
        if block.is_some() && actual_slots > slots {
            return Err(invalid("DSpark slot count exceeds its row class"));
        }
        let (block_upload, frnn) = {
            let t_cnt = draft.taps.len();
            let rows_in = entry.actual_rows;
            let raw_taps: Vec<f32> = match conditioning {
                crate::HeadConditioning::Features { current, .. } => read_f32(current.tensor())?,
                crate::HeadConditioning::Rows(rows) => {
                    let mut out = Vec::with_capacity(rows_in * t_cnt * h);
                    for r in rows {
                        let rb = r.row_bytes();
                        if rb == t_cnt * h * 2 {
                            for b in r.bytes().chunks_exact(2) {
                                let bits = u16::from_le_bytes([b[0], b[1]]);
                                out.push(if self.activation == Element::f16() {
                                    seismic::f16_to_f32(bits)
                                } else {
                                    f32::from_bits(u32::from(bits) << 16)
                                });
                            }
                        } else if rb == t_cnt * h * 4 {
                            for b in r.bytes().chunks_exact(4) {
                                out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
                            }
                        } else {
                            return Err(invalid(format!(
                                "unexpected DSpark tap FeatureRows row_bytes={rb} (expected {} or {} for t_cnt={t_cnt}, h={h})",
                                t_cnt * h * 2,
                                t_cnt * h * 4,
                            )));
                        }
                    }
                    out
                }
                crate::HeadConditioning::Front(reads) => match &reads.features {
                    crate::FrontFeatures::Rows(features) => read_f32(features.tensor())?,
                    crate::FrontFeatures::Boundary(boundary) => read_f32(
                        boundary
                            .allocation()
                            .tensor()
                            .map_err(|error| SubmitError::execution(error.to_string()))?,
                    )?,
                },
            };
            if t_cnt == 0 || raw_taps.len() < rows_in * t_cnt * h {
                return Err(invalid(format!(
                    "insufficient DSpark tap floats: got {}, need {} (rows_in={rows_in}, t_cnt={t_cnt}, h={h})",
                    raw_taps.len(),
                    rows_in * t_cnt * h,
                )));
            }
            let mut tap_slices: Vec<Vec<f32>> = vec![vec![0.0f32; rows_in * h]; t_cnt];
            for r in 0..rows_in {
                for t in 0..t_cnt {
                    let src = &raw_taps[(r * t_cnt + t) * h..(r * t_cnt + t + 1) * h];
                    tap_slices[t][r * h..(r + 1) * h].copy_from_slice(src);
                }
            }
            let tap_refs: Vec<&[f32]> = tap_slices.iter().map(|v| v.as_slice()).collect();
            let norm_refs: Vec<(&[f32], f32)> = self
                .fuse_norms
                .iter()
                .map(|(v, eps)| (v.as_slice(), *eps))
                .collect();
            let fused = crate::operators::draft::softmax_mix_fuse(
                &tap_refs,
                &self.fuse_weights,
                &norm_refs,
                rows_in,
                h,
            )
            .map_err(|e| invalid(e.to_string()))?;

            let rows = entry.class.rows() as usize;
            let pass = self
                .inject_graphs
                .get_mut(&(rows as u64))
                .ok_or_else(|| invalid("DSpark entry outside admitted classes"))?;
            let mut b = pass.bind(workspace, output)?;
            for (l, layer) in pass.ports.layers.iter().enumerate() {
                let domain = bind_history(&mut b, &layer.history, planes, l)?;
                let mut data = act_bytes(self.activation, &fused[l])?;
                data.resize(rows * h * 2, 0);
                b.write(pass.ports.context[l], &data).map_err(invalid)?;
                let controls = PassControls::new(&entry, domain, rows, 1, None, None, None)?;
                write_controls(&mut b, layer.controls, controls)?;
            }
            let completion = pass.run.submit(b).map_err(SubmitError::execution)?;
            let Some(block_upload) = block else {
                return Ok((waiter.completion(vec![completion]), HeadOutput::Causal));
            };
            // Gather and pack the anchors while the device appends history.
            let rows = anchor_features(
                &fused[draft.blocks.len()],
                &entry.segments[..actual_slots],
                h,
                slots,
            );
            let frnn = act_bytes(Element::bf16(), &rows);
            // The proposal reuses the injection lease after the KV writes.
            completion
                .wait()
                .map_err(|e| SubmitError::execution(format!("DSpark injection: {e:?}")))?;
            (block_upload, frnn?)
        };
        let block_size = draft.block_rows(steps as u64) as usize;
        let key = (row_class_slots as u64, steps as u64);
        let pass = self
            .proposals
            .get_mut(&key)
            .ok_or_else(|| invalid(format!("missing DSpark proposal class {key:?}")))?;
        let mut b = pass.bind(workspace, output)?;
        let rows = slots * block_size;
        let mut tokens = vec![-1; slots];
        if let crate::HeadConditioning::Front(reads) = conditioning {
            let selected = reads
                .selected
                .read_selected_to_host()
                .map_err(SubmitError::from)?;
            if selected.len() < actual_slots * 8 {
                return Err(invalid("missing DSpark front selections"));
            }
            for (dst, row) in tokens[..actual_slots]
                .iter_mut()
                .zip(selected.chunks_exact(8))
            {
                *dst = i32::from_le_bytes(row[..4].try_into().unwrap());
            }
        } else {
            for (slot, target) in tokens.iter_mut().enumerate().take(actual_slots) {
                *target = *block_upload
                    .tokens
                    .get(slot * block_size)
                    .ok_or_else(|| invalid("missing DSpark anchor"))?;
            }
        }
        b.write(pass.ports.anchors, &i32_bytes(&tokens))
            .map_err(invalid)?;
        let table = embedding.indices(&tokens).map_err(invalid)?;
        b.write(pass.ports.embeddings, &i32_bytes(&table))
            .map_err(invalid)?;
        for (i, layer) in pass.ports.layers.iter().enumerate() {
            let domain = bind_history(&mut b, &layer.history, planes, i)?;
            let mut controls = PassControls::new(
                &block_upload,
                domain,
                rows,
                layer.controls.segments as usize,
                Some(draft.block_attention[i]),
                windows[i],
                usize::try_from(draft.block_size).ok(),
            )?;
            // Proposal rows join the fresh range, never the committed KV history.
            controls.destinations.fill(0xff);
            write_controls(&mut b, layer.controls, controls)?;
        }

        b.write(pass.ports.frnn, &frnn).map_err(invalid)?;
        let selected = &pass.ports.selection;
        let result = HeadSelections {
            tokens: output.publish_selection(
                b.tensor(selected.packed).clone(),
                b.tensor(selected.tokens).clone(),
                None,
            ),
            confidence: Some(output.publish(b.tensor(selected.confidence).clone())),
        };
        let completion = pass
            .layout
            .submit(&mut pass.run, b, waiter, bank, charges)?;
        Ok((completion, HeadOutput::Proposals(result)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operators::draft::{precompute_rnn_frnn_bias, step_rnn_markov_gates_precomputed};
    use crate::{ResidentOutput, ResidentRoles, ResidentWeight};
    use std::collections::HashMap;

    fn run_markov_steps(
        f_rnn: &[f32],
        h_draft_steps: &[Vec<f32>],
        rank: usize,
        rnn_w: &[f32],
        rnn_b: &[f32],
        emb: &[f32],
    ) -> Vec<(Vec<f32>, Vec<f32>)> {
        let hidden = f_rnn.len();
        let base = precompute_rnn_frnn_bias(f_rnn, rank, hidden, rnn_w, rnn_b);
        let mut h_state = vec![0.0f32; rank];
        let mut out = Vec::with_capacity(h_draft_steps.len());
        for (step, hd) in h_draft_steps.iter().enumerate() {
            let prev_emb = &emb[(step % 4) * rank..((step % 4) + 1) * rank];
            let (h_next, latent) =
                step_rnn_markov_gates_precomputed(&h_state, prev_emb, hd, &base, rnn_w);
            h_state = h_next.clone();
            out.push((h_next, latent));
        }
        out
    }

    #[test]
    fn dspark_frnn_interleaved_fork_rollback_isolation() {
        let (hidden, rank) = (8, 4);
        let in_dim = 2 * rank + 2 * hidden;
        let rnn_w: Vec<f32> = (0..3 * rank * in_dim)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.03)
            .collect();
        let rnn_b: Vec<f32> = (0..3 * rank).map(|i| i as f32 * 0.005).collect();
        let emb: Vec<f32> = (0..4 * rank).map(|i| (i as f32 + 1.0) * 0.04).collect();
        let hd_steps: Vec<Vec<f32>> = (0..3)
            .map(|k| (0..hidden).map(|i| ((k * 7 + i) as f32) * 0.05).collect())
            .collect();

        let f_a0: Vec<f32> = (0..hidden).map(|i| 0.1 * (i as f32 + 1.0)).collect();
        let f_a1: Vec<f32> = (0..hidden).map(|i| 0.25 * (i as f32 + 1.0)).collect();
        let f_a2: Vec<f32> = (0..hidden).map(|i| -0.15 * (i as f32 + 1.0)).collect();
        let f_b0: Vec<f32> = (0..hidden).map(|i| -0.4 * (i as f32 + 1.0)).collect();
        let f_b1: Vec<f32> = (0..hidden).map(|i| 0.7 * (i as f32 + 1.0)).collect();

        // Isolated reference outputs for each committed f_rnn state.
        let ref_a0 = run_markov_steps(&f_a0, &hd_steps, rank, &rnn_w, &rnn_b, &emb);
        let ref_a1 = run_markov_steps(&f_a1, &hd_steps, rank, &rnn_w, &rnn_b, &emb);
        let ref_a2 = run_markov_steps(&f_a2, &hd_steps, rank, &rnn_w, &rnn_b, &emb);
        let ref_b0 = run_markov_steps(&f_b0, &hd_steps, rank, &rnn_w, &rnn_b, &emb);
        let ref_b1 = run_markov_steps(&f_b1, &hd_steps, rank, &rnn_w, &rnn_b, &emb);

        let launch = |input: &[&[f32]], segments: &[[i32; 2]]| {
            let fused = input.concat();
            let anchors = anchor_features(&fused, segments, hidden, 4);
            assert!(anchors[segments.len() * hidden..].iter().all(|&x| x == 0.));
            anchors[..segments.len() * hidden]
                .chunks_exact(hidden)
                .map(|anchor| run_markov_steps(anchor, &hd_steps, rank, &rnn_w, &rnn_b, &emb))
                .collect::<Vec<_>>()
        };

        // Two sequences, then their slots swap and their lengths differ.
        let first = launch(&[&f_a0, &f_b0], &[[0, 1], [1, 2]]);
        assert_eq!(first[0], ref_a0);
        assert_eq!(first[1], ref_b0);
        let swapped = launch(&[&f_b1, &f_a0, &f_a1], &[[0, 1], [1, 3]]);
        assert_eq!(swapped[0], ref_b1);
        assert_eq!(swapped[1], ref_a1);

        // Fork A at its second row. The two continuations have different
        // final anchors even when their visible prefix shares the same KV.
        let fork = launch(&[&f_a1, &f_a2, &f_a1], &[[0, 2], [2, 3]]);
        assert_eq!(fork[0], ref_a2);
        assert_eq!(fork[1], ref_a1);
        let rolled_back = launch(&[&f_a1, &f_b1], &[[0, 1], [1, 2]]);
        assert_eq!(rolled_back[0], ref_a1);
        assert_eq!(rolled_back[1], ref_b1);
    }

    #[test]
    #[should_panic(expected = "a draft anchor requires a nonempty segment")]
    fn empty_entry_cannot_reuse_an_old_anchor() {
        anchor_features(&[], &[[0, 0]], 8, 1);
    }

    #[test]
    fn dspark_sealed_markov_chain_parity() {
        let devices = seismic::Devices::discover(&[]).unwrap();
        let device = devices
            .open_backend(seismic::BackendName::Cuda)
            .or_else(|_| devices.open_backend(seismic::BackendName::Metal))
            .or_else(|_| devices.open_backend(seismic::BackendName::Cpu))
            .unwrap();
        let charges = Charges::tally(&device);
        let (slots, steps, hidden, rank, vocab) = (2usize, 7usize, 64usize, 32usize, 128usize);
        let in_dim = 2 * rank + 2 * hidden;

        let mut state = 0x1234_5678u32;
        let mut next_f32 = |scale: f32| -> f32 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        };

        let rnn_w: Vec<f32> = (0..3 * rank * in_dim).map(|_| next_f32(0.15)).collect();
        let rnn_b: Vec<f32> = (0..3 * rank).map(|_| next_f32(0.1)).collect();
        let hidden_out_w: Vec<f32> = (0..hidden * rank).map(|_| next_f32(0.2)).collect();
        let hidden_out_b: Vec<f32> = (0..hidden).map(|_| next_f32(0.05)).collect();
        let markov_emb: Vec<f32> = (0..vocab * rank).map(|_| next_f32(0.3)).collect();
        let lm_head_vals: Vec<f32> = (0..vocab * hidden).map(|_| next_f32(0.4)).collect();
        let f_rnn_rows: Vec<f32> = (0..slots * hidden).map(|_| next_f32(0.5)).collect();
        let h_draft_steps: Vec<f32> = (0..steps * slots * hidden).map(|_| next_f32(0.5)).collect();
        let anchor_tokens = vec![5i32, 42i32];

        let (hu, ru, r3, vu) = (hidden as u64, rank as u64, (3 * rank) as u64, vocab as u64);
        let lm_head_t = bf16_tensor(&charges, &[vu, hu], &lm_head_vals).unwrap();
        let markov_emb_t = bf16_tensor(&charges, &[vu, ru], &markov_emb).unwrap();
        let emb_t = bf16_tensor(&charges, &[vu, hu], &lm_head_vals).unwrap();
        let wd = |name: &str, shape: &[u64]| {
            magnitude_family_contracts::WeightDescriptor::stored(name, shape)
        };
        let draft_def = DraftDefinition {
            blocks: Vec::new(),
            block_attention: Vec::new(),
            taps: Vec::new(),
            fusion: DraftFusion::SoftmaxMix {
                weights: wd("fuse.weight", &[1, 1]),
                norms: Vec::new(),
            },
            embedding: magnitude_family_contracts::DraftEmbedding::Target,
            output: None,
            mask: DraftMask::Learned(wd("mask_embd.weight", &[hu])),
            context_projections: None,
            convolutions: None,
            residual: magnitude_family_contracts::ResidualForm::Single,
            output_norm: magnitude_family_contracts::RmsNorm {
                weight: wd("output_norm.weight", &[hu]),
                epsilon: 1e-6,
            },
            embedding_scale: 1.0,
            logit_softcap: None,
            block_size: (steps + 1) as u64,
            layout: magnitude_family_contracts::BlockLayout::AnchorFirst,
            method: DraftMethod::DSpark {
                markov: MarkovHead::RnnHidden(magnitude_family_contracts::RnnMarkovHead {
                    rank: ru,
                    embedding: wd("markov_w1.weight", &[vu, ru]),
                    rnn_proj: magnitude_family_contracts::Affine {
                        weight: wd("rnn_proj.weight", &[r3, 2 * ru + 2 * hu]),
                        bias: wd("rnn_proj.bias", &[r3]),
                    },
                    hidden_out: magnitude_family_contracts::Affine {
                        weight: wd("hidden_out.weight", &[hu, ru]),
                        bias: wd("hidden_out.bias", &[hu]),
                    },
                }),
                confidence: None,
            },
        };

        let resident = ResidentHead {
            embedding: ResidentWeight::from_tensor(wd("embedding.weight", &[vu, hu]), emb_t),
            output: ResidentOutput::Packed(ResidentWeight::from_tensor(
                wd("lm_head.weight", &[vu, hu]),
                lm_head_t,
            )),
            depth: 0,
            weights: ResidentRoles::from_map(HashMap::from([(
                WeightRole {
                    scope: WeightScope::Draft,
                    kind: WeightKind::MarkovEmbedding,
                },
                ResidentWeight::from_tensor(wd("markov_w1.weight", &[vu, ru]), markov_emb_t),
            )])),
        };
        let markov = MarkovWeights::from_values(
            &charges,
            ru,
            hu,
            &rnn_w,
            &rnn_b,
            &hidden_out_w,
            &hidden_out_b,
        )
        .unwrap();
        let lookup = |role| {
            let w = super::super::graph::weights::resident_weight(&resident, role)
                .map_err(|e| e.to_string())?;
            Ok(Format {
                element: w.element(),
                scale: w.scale().is_some(),
                bound: w.bound().is_some(),
                rows: w.tensor().extents()[0],
            })
        };
        let trace = |graph: &mut DraftGraph<'_>, depth: usize| {
            let mut plan = RnnPlan::new(&draft_def, hu, vu, &[], &lookup);
            let frnn = graph.input(Element::bf16(), &[slots as u64, hu]);
            let residual = graph.input(Element::f32(), &[(depth * slots) as u64, hu]);
            let anchors = graph.input(Element::i32(), &[slots as u64]);
            let lm = Readout::Packed(plan.output(graph).unwrap());
            let ports = plan
                .chain(
                    graph,
                    frnn,
                    residual,
                    anchors,
                    slots as u64,
                    depth as u64,
                    lm,
                )
                .unwrap();
            (plan, ports, frnn, residual, anchors)
        };
        let mut catalog = TargetCatalog::new(device.clone()).unwrap();
        catalog.set_precision(seismic::PrecisionContract::Exact);
        let mut run = |depth: usize| {
            let mut census =
                DraftCensus::for_backend(catalog.precision().clone(), device.backend());
            let mut quote = DraftGraph::new(&mut census);
            let _ = trace(&mut quote, depth);
            let expected = quote.storage().unwrap();
            let mut graph = DraftGraph::new(&mut catalog);
            let (plan, ports, frnn, residual, anchors) = trace(&mut graph, depth);
            let prepared = plan.finish(graph, ports).unwrap();
            assert_eq!(
                prepared.plan.storage(),
                expected,
                "quoted storage and actual plan must have identical placement"
            );
            let mut pass = prepared.bind(&charges, &resident, &markov, None).unwrap();
            let pool = crate::SlotPool::new_host_for_test(
                crate::ResourceDomainId::new("DSpark parity").unwrap(),
                pass.run.storage(),
                &charges,
            )
            .unwrap();
            let workspace = pool.acquire_workspace().unwrap();
            let output = pool.acquire_output().unwrap();
            let mut b = pass.bind(&workspace, &output).unwrap();
            b.write(frnn, &act_bytes(Element::bf16(), &f_rnn_rows).unwrap())
                .unwrap();
            b.write(
                residual,
                &f32_bytes(&h_draft_steps[..depth * slots * hidden]),
            )
            .unwrap();
            b.write(anchors, &i32_bytes(&anchor_tokens)).unwrap();
            let tokens = b.tensor(pass.ports.tokens).clone();
            let confidence = b.tensor(pass.ports.confidence).clone();
            pass.run.submit(b).unwrap().wait().unwrap();
            let values = tokens
                .read_to_host()
                .unwrap()
                .chunks_exact(4)
                .map(|bytes| u32::from_le_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>();
            (values, read_f32(&confidence).unwrap())
        };
        let (gpu_tokens, gpu_confs) = run(steps);
        assert_eq!(gpu_tokens.len(), steps * slots);
        assert_eq!(gpu_confs.len(), steps * slots);
        let (gpu_tokens_1, gpu_confs_1) = run(1);
        assert_eq!(gpu_tokens_1, gpu_tokens[..slots]);
        for s in 0..slots {
            assert!((gpu_confs_1[s] - gpu_confs[s]).abs() < 1e-4);
        }

        // CPU reference over all 7 steps.
        let mut h_states = vec![vec![0.0f32; rank]; slots];
        let mut prev_toks: Vec<usize> = anchor_tokens.iter().map(|&t| t as usize).collect();
        let bases: Vec<Vec<f32>> = (0..slots)
            .map(|s| {
                precompute_rnn_frnn_bias(
                    &f_rnn_rows[s * hidden..(s + 1) * hidden],
                    rank,
                    hidden,
                    &rnn_w,
                    &rnn_b,
                )
            })
            .collect();

        for k in 0..steps {
            for s in 0..slots {
                let prev_emb = &markov_emb[prev_toks[s] * rank..(prev_toks[s] + 1) * rank];
                let hd = &h_draft_steps[(k * slots + s) * hidden..(k * slots + s + 1) * hidden];
                let (h_next, latent) = step_rnn_markov_gates_precomputed(
                    &h_states[s],
                    prev_emb,
                    hd,
                    &bases[s],
                    &rnn_w,
                );
                h_states[s] = h_next;
                let mut h_eff = hd.to_vec();
                for j in 0..hidden {
                    h_eff[j] += hidden_out_b[j]
                        + crate::operators::draft::dot_f32_simd(
                            &hidden_out_w[j * rank..(j + 1) * rank],
                            &latent,
                        );
                }
                let mut best_tok = 0usize;
                let mut best_logit = f32::NEG_INFINITY;
                let mut logits = vec![0.0f32; vocab];
                for v in 0..vocab {
                    let l = crate::operators::draft::dot_f32_simd(
                        &lm_head_vals[v * hidden..(v + 1) * hidden],
                        &h_eff,
                    );
                    logits[v] = l;
                    if l > best_logit {
                        best_logit = l;
                        best_tok = v;
                    }
                }
                let sum_exp: f32 = logits.iter().map(|&l| (l - best_logit).exp()).sum();
                let exp_prob = 1.0 / sum_exp;
                let idx = k * slots + s;
                assert_eq!(
                    gpu_tokens[idx] as usize, best_tok,
                    "step {k} slot {s}: token mismatch"
                );
                assert!(
                    (gpu_confs[idx] - exp_prob).abs() < 5e-2,
                    "step {k} slot {s}: conf mismatch gpu={} ref={}",
                    gpu_confs[idx],
                    exp_prob
                );
                prev_toks[s] = best_tok;
            }
        }

        let budget = RnnDraftBudget::of(&draft_def, hu);
        assert_eq!(
            budget.markov_tensors.len(),
            7,
            "RnnDraftBudget must account for all 7 eagerly allocated Markov GPU tensors"
        );
        let markov_sum: u64 = budget.markov_tensors.iter().sum();
        assert_eq!(
            markov.constant_bytes().unwrap(),
            markov_sum,
            "MarkovWeights::constant_bytes must equal exact 7 Markov GPU tensor bytes"
        );
    }

    #[test]
    fn dspark_compiles_only_distinct_physical_passes() {
        let class = DraftGraphClass {
            entry_rows: 2,
            slots: 2,
            proposals: 3,
            shaped: false,
            windowed: true,
            device: false,
        };
        let (entries, proposals) = shapes(&[
            class,
            DraftGraphClass {
                shaped: true,
                ..class
            },
            DraftGraphClass {
                device: true,
                ..class
            },
            DraftGraphClass {
                entry_rows: 8,
                slots: 0,
                proposals: 0,
                ..class
            },
            DraftGraphClass {
                entry_rows: 4,
                slots: 4,
                proposals: 7,
                ..class
            },
        ]);
        assert_eq!(entries, BTreeSet::from([2, 4, 8]));
        assert_eq!(proposals, BTreeSet::from([(2, 3), (4, 7)]));
    }
}
