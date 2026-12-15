//! A shared head reads the accepted target state at a fixed anchor throughout
//! the proposal chain. Only the selected tokens and the projected conditioning
//! rows change between passes. The same declarations drive sizing and execution.

use super::{
    DeviceSubmission, HeadOutput, HeadProgram, HeadSelections,
    graph::{
        attention::{self, AttentionControls, History, Rotary},
        draft::{
            Arg::{Dim, Read, Write},
            DraftBindings, DraftCensus, DraftGraph, DraftPlan, DraftRun, Port,
        },
        readout::{self, SelectionPorts},
        weights::{self, WeightPorts},
    },
    native_draft::widen,
};
use crate::{
    FeedForwardProgramSlot, HeadLaunchCore, InvariantError, MixerProgramSlot, ModelLoadPlan,
    OutputLease, ProgramStorage, ResidentHead, ResourceLimits, SharedHeadProgramPlan,
    StateResourcePlan, SublayerTail, SubmitError, ValidatedHeadLaunch, WorkspaceLease,
    completion::CompletionWaiter,
    native::TargetCatalog,
    operators::{self, Mixer, SharedHead},
};
use magnitude_batching::{TargetBatchUpload, row_class};
use magnitude_family_contracts::{
    Decoder, ModelDefinition, SublayerIndex, WeightKind, WeightRole, WeightScope,
};
use magnitude_kernels::entries;
use magnitude_state::LayerRef;
use seismic::{Charges, Element, Tensor, kernel::StepCompletion};
use std::{collections::BTreeMap, sync::Arc};

fn invalid(detail: impl Into<String>) -> SubmitError {
    SubmitError::Invariant(InvariantError {
        context: "shared head program",
        detail: detail.into(),
    })
}
fn i32_bytes(values: impl IntoIterator<Item = i32>) -> Vec<u8> {
    values
        .into_iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// One graph of the head: its slot class (every pass has one row per slot),
/// its selections per slot and whether selection is shaped first.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct SharedHeadGraphClass {
    pub slots: u64,
    pub steps: u64,
    pub shaped: bool,
}

/// Maximum active drafting slots of a head reading target history.
pub(crate) fn shared_head_slot_bound(limits: ResourceLimits) -> usize {
    limits
        .max_launch_slots
        .min(limits.max_launch_rows)
        .min(limits.max_drafting_slots)
}

/// Whether a `(slots_class, steps)` shared-head graph class is prepared under
/// `limits` and `max_proposals`.
pub(crate) fn shared_head_class_admits(
    limits: ResourceLimits,
    max_proposals: usize,
    slots_class: u64,
    steps: u64,
) -> bool {
    let Some(max_slot_class) = row_class(shared_head_slot_bound(limits)).map(|slots| slots as u64)
    else {
        return false;
    };
    slots_class >= 1 && slots_class <= max_slot_class && steps >= 1 && steps <= max_proposals as u64
}

/// Single-owner launch-fit predicate for a shared head reading target history:
/// whether a launch of `actual_slots` requests drafting `steps` proposals per
/// slot fits both the launch bounds and a prepared [`SharedHeadGraphClass`].
pub(crate) fn shared_head_admits_launch(
    limits: ResourceLimits,
    max_proposals: usize,
    actual_slots: usize,
    steps: usize,
) -> bool {
    let slot_bound = shared_head_slot_bound(limits);
    if actual_slots == 0 || actual_slots > slot_bound {
        return false;
    }
    let Some(slots_class) = row_class(actual_slots).map(|slots| slots as u64) else {
        return false;
    };
    shared_head_class_admits(limits, max_proposals, slots_class, steps as u64)
}

/// The admitted classes used by both prepared formation and metadata
/// assessment: every drafting slot class with every proposal count up to the
/// method's bound. Admissibility is governed by [`shared_head_class_admits`],
/// shared with [`shared_head_admits_launch`].
pub(crate) fn shared_head_graph_classes(
    limits: ResourceLimits,
    proposals: usize,
) -> Result<Vec<SharedHeadGraphClass>, String> {
    let slot_classes = magnitude_batching::row_classes(shared_head_slot_bound(limits));
    if slot_classes.is_empty() || proposals == 0 {
        return Err("a head reading target history has no drafting class".into());
    }
    let mut classes = Vec::new();
    for slots in slot_classes {
        let slots = slots as u64;
        for steps in 1..=(proposals as u64) {
            if !shared_head_class_admits(limits, proposals, slots, steps) {
                continue;
            }
            for shaped in [false, true] {
                classes.push(SharedHeadGraphClass {
                    slots,
                    steps,
                    shaped,
                });
            }
        }
    }
    Ok(classes)
}

/// What the head's graphs are built over: the target decoder whose embedding
/// and history it reads, its own blocks as a decoder of its width, and the
/// state plan whose target store holds that history.
pub(crate) struct SharedHeadGeometry<'a> {
    target: &'a Decoder,
    /// The head's blocks at its width; its entry and exit are the target's
    /// and are not read.
    head: SharedHead<'a>,
    /// Per head block, the target block whose history it reads.
    sources: Vec<u32>,
    state: &'a StateResourcePlan,
    plan: &'a SharedHeadProgramPlan,
    /// The span class of every pass: the target store's span bound.
    segments: u64,
}

impl<'a> SharedHeadGeometry<'a> {
    pub(crate) fn new(
        definition: &'a ModelDefinition,
        state: &'a StateResourcePlan,
        plan: &'a SharedHeadProgramPlan,
    ) -> Result<Self, String> {
        let head = definition
            .head
            .as_ref()
            .ok_or("a shared head program without a head")?;
        let crate::operators::HeadForm::Shared(shared) =
            crate::operators::head_form(head, &definition.decoder)
                .map_err(|error| error.to_string())?
        else {
            return Err("a shared head program for a head with its own history".into());
        };
        let SharedHead {
            width,
            blocks,
            output_norm: _,
            readout: _,
        } = shared;
        if width != plan.width || blocks.len() != plan.blocks.len() {
            return Err("the shared head program disagrees with its head".into());
        }
        let sources = (0..blocks.len())
            .map(|index| {
                shared
                    .source(index)
                    .map(|source| source.block)
                    .map_err(|error| error.to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let segments = u64::try_from(
            state
                .target_state()
                .span_limit()
                .checked_next_power_of_two()
                .ok_or("head segment class overflows")?,
        )
        .map_err(|_| "head segment class exceeds u64")?;
        Ok(Self {
            target: &definition.decoder,
            head: shared,
            sources,
            state,
            plan,
            segments,
        })
    }
}

const HEAD: WeightScope = WeightScope::HeadBlock(0);
const EMBEDDING: WeightRole = WeightRole {
    scope: WeightScope::Target,
    kind: WeightKind::Embedding,
};

/// The permutation is model data. Upload it once per resident head, across
/// all proposal counts, row classes and shaping choices.
struct TokenOrder {
    shape: [u64; 2],
    bytes: Vec<u8>,
}

impl SharedHeadGeometry<'_> {
    pub(crate) fn constant_allocations(&self) -> Result<Vec<u64>, String> {
        self.plan
            .clustered
            .iter()
            .map(|c| {
                (c.token_order.len() as u64)
                    .checked_mul(4)
                    .ok_or_else(|| "cluster order size overflows".into())
            })
            .collect()
    }

    fn token_order(&self) -> Option<TokenOrder> {
        self.plan.clustered.as_ref().map(|policy| TokenOrder {
            shape: [policy.clusters, self.target.vocabulary / policy.clusters],
            bytes: policy
                .token_order
                .iter()
                .flat_map(|token| token.0.to_le_bytes())
                .collect(),
        })
    }
}

#[derive(Clone, Copy)]
struct Projection {
    weight: Port,
    scale: Option<Port>,
    element: Element,
    bound: Option<Port>,
}

impl Projection {
    fn new(
        g: &mut DraftGraph<'_>,
        weights: &mut WeightPorts,
        kind: WeightKind,
        info: crate::ScalableWeight,
    ) -> Self {
        let role = WeightRole { scope: HEAD, kind };
        Self {
            weight: weights.weight(g, role),
            scale: (info.scale > 0).then(|| weights.scale(g, role)),
            element: info.element,
            bound: None,
        }
    }

    fn matrix(
        g: &mut DraftGraph<'_>,
        weights: &mut WeightPorts,
        load: &ModelLoadPlan,
        kind: WeightKind,
        info: crate::ScalableWeight,
    ) -> Self {
        let mut matrix = Self::new(g, weights, kind, info);
        matrix.bound = packing_bound(g, weights, load, WeightRole { scope: HEAD, kind });
        matrix
    }

    fn rows(
        &self,
        g: &mut DraftGraph<'_>,
        source: Port,
        m: u64,
        k: u64,
        n: u64,
        activation: Element,
    ) -> Result<Port, String> {
        attention::project_bound(
            g,
            source,
            self.weight,
            self.scale,
            self.bound,
            m,
            1,
            k,
            n,
            activation,
            self.element,
            Element::f32(),
        )
    }
}

fn packing_bound(
    g: &mut DraftGraph<'_>,
    weights: &mut WeightPorts,
    load: &ModelLoadPlan,
    role: WeightRole,
) -> Option<Port> {
    load.weight_by_role(role)
        .is_some_and(|w| w.bound > 0)
        .then(|| weights.bound(g, role))
}

/// All passes attend to the same accepted rows. A domain's visibility and
/// every layer's planes are bound once, irrespective of the proposal count.
struct Anchor {
    coordinates: Port,
    visible: BTreeMap<usize, Port>,
    history: Vec<(usize, History)>,
    scales: BTreeMap<(u32, u32), Port>,
    fresh: Port,
    destinations: Port,
}

impl Anchor {
    fn new(
        g: &mut DraftGraph<'_>,
        geometry: &SharedHeadGeometry<'_>,
        m: u64,
    ) -> Result<Self, String> {
        let mut visible = BTreeMap::new();
        let mut history = Vec::with_capacity(geometry.sources.len());
        let mut scales = BTreeMap::new();
        for (index, (&source, block)) in geometry
            .sources
            .iter()
            .zip(&geometry.plan.blocks)
            .enumerate()
        {
            let (MixerProgramSlot::Attention(binding), Some(FeedForwardProgramSlot::Dense(dense))) =
                (block.mixer(), block.feed_forward())
            else {
                return Err("a shared head requires attention and dense feed-forward".into());
            };
            let target = geometry
                .state
                .target_state()
                .layer_history(LayerRef::Target(source))
                .ok_or("shared head has no target history")?;
            let domain = target.domain.0;
            visible
                .entry(domain)
                .or_insert_with(|| g.input(Element::u64(), &[m, geometry.segments]));
            history.push((
                domain,
                History::external(
                    g,
                    &binding,
                    target.store.rows as u64,
                    u64::from(target.store.slab_rows),
                )?,
            ));
            for (sublayer, tail) in [(0, binding.tail), (1, dense.tail)] {
                if matches!(tail, SublayerTail::PostNorm { scaled: true, .. }) {
                    scales.insert((index as u32, sublayer), g.scalar());
                }
            }
        }
        Ok(Self {
            coordinates: g.input(Element::i32(), &[m, 4]),
            visible,
            history,
            scales,
            // No fresh source or destination exists for a read-only head.
            fresh: g.constant(Element::u64(), &[m], vec![0; m as usize * 8]),
            destinations: g.constant(Element::i32(), &[m], vec![0xff; m as usize * 4]),
        })
    }

    fn decode(
        &self,
        g: &mut DraftGraph<'_>,
        weights: &mut WeightPorts,
        load: &ModelLoadPlan,
        geometry: &SharedHeadGeometry<'_>,
        m: u64,
        mut hidden: Port,
    ) -> Result<Port, String> {
        for (index, (block, slots)) in geometry
            .head
            .blocks
            .iter()
            .zip(&geometry.plan.blocks)
            .enumerate()
        {
            let paired = operators::paired_block(block).map_err(|e| e.to_string())?;
            let (
                Mixer::Attention(op),
                Some(ffn),
                MixerProgramSlot::Attention(attn),
                Some(FeedForwardProgramSlot::Dense(dense)),
            ) = (
                paired.mixer,
                paired.feed_forward,
                slots.mixer(),
                slots.feed_forward(),
            )
            else {
                return Err("shared head decoder block and plan disagree".into());
            };
            let block = index as u32;
            let scope = |sublayer| WeightScope::HeadSublayer(SublayerIndex { block, sublayer });
            let (domain, history) = &self.history[index];
            let rotary = Rotary::new(g, &op.rotary)?;
            let eps = paired.epsilon();
            let head_eps =
                operators::attention::head_norm_epsilon(op, eps).map_err(|e| e.to_string())?;
            let tail_eps = |output| operators::post_norm_epsilon(output).unwrap_or(eps) as f32;
            let controls = AttentionControls {
                m,
                segments: geometry.segments,
                coordinates: self.coordinates,
                visible: Some(self.visible[domain]),
                fresh: Some(self.fresh),
                destinations: self.destinations,
                selection: None,
                softplus_gate: operators::attention::gate_function(op) == 1,
            };
            let mixed = attention::attention(
                g,
                weights,
                scope(0),
                &attn,
                hidden,
                controls,
                history.clone(),
                rotary,
                eps as f32,
                head_eps as f32,
                op.scale as f32,
                tail_eps(paired.mixer_output),
                self.scales.get(&(block, 0)).copied(),
                load,
            )?
            .ok_or("a shared head attention stage cannot append without returning rows")?;
            let bounds = [
                WeightKind::DenseGate,
                WeightKind::DenseUp,
                WeightKind::DenseDown,
            ]
            .map(|kind| {
                packing_bound(
                    g,
                    weights,
                    load,
                    WeightRole {
                        scope: scope(1),
                        kind,
                    },
                )
            });
            hidden = attention::dense_with_bounds(
                g,
                weights,
                scope(1),
                &dense,
                mixed,
                m,
                geometry.head.width,
                eps as f32,
                tail_eps(ffn.output),
                self.scales.get(&(block, 1)).copied(),
                bounds,
            )?;
        }
        Ok(hidden)
    }
}

#[derive(Clone, Copy)]
struct Clustered {
    centroids: Projection,
    order: Port,
    count: u64,
    selected: u64,
}

#[derive(Clone, Copy)]
struct Proposals {
    tokens: Port,
    status: Port,
    confidence: Port,
}

impl Proposals {
    fn allocate(g: &mut DraftGraph<'_>, n: u64) -> Self {
        Self {
            tokens: g.output(Element::i32(), &[n]),
            status: g.output(Element::u32(), &[n]),
            confidence: g.output(Element::f32(), &[n]),
        }
    }

    fn pass(&self, g: &mut DraftGraph<'_>, step: u64, m: u64) -> Self {
        let mut slice = |p| g.slice_leading(p, step * m, (step + 1) * m);
        Self {
            tokens: slice(self.tokens),
            status: slice(self.status),
            confidence: slice(self.confidence),
        }
    }
}

struct Readout {
    table: Projection,
    clusters: Option<Clustered>,
    rows: Port,
    shape: SharedHeadGraphClass,
}

impl Readout {
    fn new(
        g: &mut DraftGraph<'_>,
        weights: &mut WeightPorts,
        geometry: &SharedHeadGeometry<'_>,
        shape: SharedHeadGraphClass,
    ) -> Self {
        let plan = geometry.plan;
        // Progressive placement belongs to the target vocabulary. This head
        // owns a separate table in its own residual width.
        let crate::ReadoutHead::Packed {
            weight,
            weight_scale,
        } = plan.projection
        else {
            unreachable!("a shared head owns its vocabulary table")
        };
        Self {
            table: Projection::new(
                g,
                weights,
                WeightKind::Output,
                crate::ScalableWeight {
                    element: weight,
                    scale: weight_scale,
                },
            ),
            clusters: plan.clustered.as_ref().map(|policy| Clustered {
                centroids: Projection::new(
                    g,
                    weights,
                    WeightKind::OutputCentroids,
                    policy.centroids,
                ),
                order: g.external(),
                count: policy.clusters,
                selected: policy.selected_clusters,
            }),
            rows: attention::identity(g, shape.slots),
            shape,
        }
    }

    fn select(
        &self,
        g: &mut DraftGraph<'_>,
        geometry: &SharedHeadGeometry<'_>,
        features: Port,
        out: Proposals,
    ) -> Result<SelectionPorts, String> {
        let (m, v, d, a) = (
            self.shape.slots,
            geometry.target.vocabulary,
            geometry.head.width,
            geometry.plan.activation,
        );
        let project =
            |g: &mut DraftGraph<'_>, table: Projection, rows: Option<Port>, vocab, columns| {
                readout::project(
                    g,
                    features,
                    table.weight,
                    table.scale,
                    rows,
                    m,
                    vocab,
                    d,
                    columns,
                    a,
                    table.element,
                    0.,
                )
            };
        let logits = if let Some(cluster) = self.clusters {
            let (c, k) = (cluster.count, cluster.selected);
            let per_cluster = v / c;
            let columns = k * per_cluster;
            let scores = project(g, cluster.centroids, None, c, c)?;
            let (candidates, _) = readout::top(g, scores, m, c, k, None)?;
            let token_rows = g.local(Element::i32(), &[m, columns]);
            let spec = entries::cluster_token_rows::Spec {
                precision: g.precision(),
            };
            g.call::<entries::cluster_token_rows::Entry>(
                &spec,
                &[
                    ("M", Dim(m)),
                    ("C", Dim(c)),
                    ("B", Dim(per_cluster)),
                    ("K", Dim(k)),
                    ("V", Dim(v)),
                    ("selected", Read(candidates)),
                    ("token_order", Read(cluster.order)),
                    ("rows", Write(token_rows)),
                ],
            )?;
            let compact = project(g, self.table, Some(token_rows), v, columns)?;
            if !self.shape.shaped {
                return readout::compact_select(
                    g,
                    compact,
                    token_rows,
                    out.tokens,
                    out.status,
                    out.confidence,
                    m,
                    v,
                    columns,
                );
            }
            readout::place(g, compact, token_rows, m, v, columns)?
        } else {
            project(g, self.table, None, v, v)?
        };
        readout::select(
            g,
            logits,
            self.rows,
            out.tokens,
            out.status,
            Some(out.confidence),
            m,
            v,
            self.shape.shaped,
        )
    }
}

struct SharedPorts {
    weights: WeightPorts,
    tokens: Port,
    conditioning: Port,
    anchor: Anchor,
    order: Option<Port>,
    controls: Vec<SelectionPorts>,
    proposals: Proposals,
    packed: Port,
}

fn declare(
    g: &mut DraftGraph<'_>,
    load: &ModelLoadPlan,
    geometry: &SharedHeadGeometry<'_>,
    class: SharedHeadGraphClass,
) -> Result<SharedPorts, String> {
    let SharedHeadGraphClass {
        slots: m, steps, ..
    } = class;
    if m == 0 || steps == 0 {
        return Err("empty shared-head transaction".into());
    }
    let count = m.checked_mul(steps).ok_or("proposal count overflows")?;
    let (d, width) = (geometry.target.hidden, geometry.head.width);
    let plan = geometry.plan;
    let mut weights = WeightPorts::default();
    let tokens = g.input(Element::i32(), &[m]);
    let conditioning = g.input(Element::f32(), &[m, d]);
    let input = Projection::matrix(
        g,
        &mut weights,
        load,
        WeightKind::HeadInputProjection,
        plan.input,
    );
    let chain = (steps > 1).then(|| {
        Projection::matrix(
            g,
            &mut weights,
            load,
            WeightKind::HeadChainProjection,
            plan.chain,
        )
    });
    let anchor = Anchor::new(g, geometry, m)?;
    let output_norm = weights.weight(
        g,
        WeightRole {
            scope: HEAD,
            kind: WeightKind::OutputNorm,
        },
    );
    let readout = Readout::new(g, &mut weights, geometry, class);
    let proposals = Proposals::allocate(g, count);
    let mut controls = Vec::with_capacity(steps as usize);
    let mut source = tokens;
    let mut condition = conditioning;
    for step in 0..steps {
        let (embedded, _) = weights::embed(
            g,
            &mut weights,
            EMBEDDING,
            load,
            geometry.target,
            &plan.embedding,
            source,
            m,
            step > 0,
        )?;
        let joined = g.local(plan.activation, &[m, 2 * d]);
        let spec = entries::joined_rows::Spec {
            a: plan.activation,
            precision: g.precision(),
        };
        g.call::<entries::joined_rows::Entry>(
            &spec,
            &[
                ("M", Dim(m)),
                ("D", Dim(d)),
                ("embedding", Read(embedded)),
                ("conditioning", Read(condition)),
                ("joined", Write(joined)),
            ],
        )?;
        let initial = input.rows(g, joined, m, 2 * d, width, plan.activation)?;
        let residual = anchor.decode(g, &mut weights, load, geometry, m, initial)?;
        let hidden = g.reshape(residual, &[m, 1, width]);
        let features = readout::features(
            g,
            hidden,
            Some((output_norm, plan.output_norm)),
            readout.rows,
            m,
            m,
            width,
            1,
            plan.activation,
            geometry.head.output_norm.epsilon as f32,
        )?;
        let out = proposals.pass(g, step, m);
        controls.push(readout.select(g, geometry, features, out)?);
        if step + 1 < steps {
            source = out.tokens;
            condition = chain
                .expect("a multipass head has a chain projection")
                .rows(g, features, m, width, d, plan.activation)?;
        }
    }
    Ok(SharedPorts {
        weights,
        tokens,
        conditioning,
        anchor,
        order: readout.clusters.map(|c| c.order),
        controls,
        proposals,
        packed: g.output(Element::i32(), &[count, 2]),
    })
}

struct PreparedClass {
    plan: DraftPlan,
    ports: SharedPorts,
}

pub struct PreparedSharedHeadGraphs {
    classes: BTreeMap<SharedHeadGraphClass, PreparedClass>,
    order: Option<TokenOrder>,
    segments: usize,
}

impl PreparedSharedHeadGraphs {
    pub fn binding_constant_allocations(&self) -> Result<Vec<u64>, String> {
        Ok(self.order.iter().map(|t| t.bytes.len() as u64).collect())
    }

    pub fn binding_constant_bytes(&self) -> Result<u64, String> {
        Ok(self.order.as_ref().map_or(0, |t| t.bytes.len() as u64))
    }

    pub(crate) fn census(
        catalog: &mut DraftCensus,
        load: &ModelLoadPlan,
        geometry: &SharedHeadGeometry<'_>,
        classes: impl IntoIterator<Item = SharedHeadGraphClass>,
    ) -> Result<(ProgramStorage, usize), SubmitError> {
        let mut storage = ProgramStorage::default();
        let mut launches = 0;
        for class in classes {
            let start = catalog.calls.len();
            let mut graph = DraftGraph::new(&mut *catalog);
            declare(&mut graph, load, geometry, class).map_err(invalid)?;
            launches = launches.max(graph.launches());
            storage = storage.most(graph.storage().map_err(invalid)?);
            if !class.shaped {
                let proposals =
                    u8::try_from(class.steps).map_err(|_| invalid("proposal count exceeds u8"))?;
                catalog
                    .proposals
                    .push((proposals, 1, class.slots, start..catalog.calls.len()));
            }
        }
        if launches == 0 {
            return Err(invalid("no shared-head classes were admitted"));
        }
        Ok((storage, launches))
    }

    pub(crate) fn prepare(
        catalog: &mut TargetCatalog,
        load: &ModelLoadPlan,
        geometry: &SharedHeadGeometry<'_>,
        classes: impl IntoIterator<Item = SharedHeadGraphClass>,
    ) -> Result<Self, SubmitError> {
        let mut prepared = BTreeMap::new();
        for class in classes {
            let mut graph = DraftGraph::new(&mut *catalog);
            let ports = declare(&mut graph, load, geometry, class)
                .map_err(|e| invalid(format!("shared head {class:?}: {e}")))?;
            let plan = graph.finish().map_err(invalid)?;
            if prepared
                .insert(class, PreparedClass { plan, ports })
                .is_some()
            {
                return Err(invalid("shared head class is duplicated"));
            }
        }
        if prepared.is_empty() {
            return Err(invalid("no shared-head classes were admitted"));
        }
        Ok(Self {
            classes: prepared,
            order: geometry.token_order(),
            segments: geometry.segments as usize,
        })
    }

    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    pub fn storage(&self) -> ProgramStorage {
        self.classes
            .values()
            .fold(ProgramStorage::default(), |s, c| s.most(c.plan.storage()))
    }

    pub(crate) fn bind_weights(
        self: &Arc<Self>,
        charges: &Charges,
        resident: &ResidentHead,
    ) -> Result<BoundSharedHeadGraphs, SubmitError> {
        let order = self
            .order
            .as_ref()
            .map(|order| {
                let tensor = Tensor::from_host(charges, Element::i32(), &order.shape, &order.bytes)
                    .map_err(SubmitError::from_tensor)?;
                seismic::kernel::record_host_tensor_shadow(&tensor, &order.bytes);
                Ok::<_, SubmitError>(tensor)
            })
            .transpose()?;
        // Read each artifact scalar only once per load. The slots are shared
        // by the entire chain and all shapes use the same block scopes.
        let mut scales = BTreeMap::new();
        let mut runs = BTreeMap::new();
        for (&class, p) in &self.classes {
            for &(block, sublayer) in p.ports.anchor.scales.keys() {
                if let std::collections::btree_map::Entry::Vacant(e) =
                    scales.entry((block, sublayer))
                {
                    let w = resident
                        .weights
                        .get(WeightRole {
                            scope: WeightScope::HeadSublayer(SublayerIndex { block, sublayer }),
                            kind: WeightKind::LayerScale,
                        })
                        .map_err(invalid)?;
                    let bytes = w
                        .tensor()
                        .read_to_host()
                        .map_err(SubmitError::from_tensor)?;
                    let values = w
                        .element()
                        .decode_f32_host(w.tensor().extents(), &bytes)
                        .ok_or_else(|| invalid("unsupported shared-head scale element"))?;
                    let [value] = values.as_slice() else {
                        return Err(invalid("layer scale must be a scalar"));
                    };
                    e.insert(*value);
                }
            }
            let mut fixed = p.ports.weights.resolve(resident, None)?;
            if let Some(port) = p.ports.order {
                fixed.push((
                    port,
                    order
                        .as_ref()
                        .expect("a clustered head owns its token permutation")
                        .clone(),
                ));
            }
            runs.insert(
                class,
                BoundClass {
                    run: p.plan.bind(charges),
                    fixed,
                },
            );
        }
        Ok(BoundSharedHeadGraphs {
            prepared: Arc::clone(self),
            embedding: resident.embedding.table().clone(),
            runs,
            order,
            scales,
        })
    }
}

struct BoundClass {
    run: DraftRun,
    fixed: Vec<(Port, Tensor)>,
}

pub(crate) struct BoundSharedHeadGraphs {
    prepared: Arc<PreparedSharedHeadGraphs>,
    embedding: crate::device_table::ResidentTable,
    runs: BTreeMap<SharedHeadGraphClass, BoundClass>,
    order: Option<Tensor>,
    scales: BTreeMap<(u32, u32), f32>,
}

fn visible_rows(
    pass: &TargetBatchUpload<'_>,
    domain: usize,
    slots: usize,
    segments: usize,
) -> Result<Vec<u8>, SubmitError> {
    let history = pass
        .histories
        .get(domain)
        .ok_or_else(|| invalid("shared head lacks its target history domain"))?;
    let visible = history
        .visible
        .get(..pass.actual_rows)
        .ok_or_else(|| invalid("target history visibility omits a row"))?;
    if visible.len() > slots {
        return Err(invalid("head pass exceeds slot class"));
    }
    let mut packed = vec![0; slots * segments * 8];
    for (row, ranges) in visible.iter().enumerate() {
        for (i, &[start, end]) in ranges.iter().enumerate() {
            if end == start {
                continue;
            }
            if start < 0 || end < start || i >= segments {
                return Err(invalid("invalid shared-head history range"));
            }
            let at = (row * segments + i) * 8;
            packed[at..at + 4].copy_from_slice(&start.to_le_bytes());
            packed[at + 4..at + 8].copy_from_slice(&end.to_le_bytes());
        }
    }
    Ok(packed)
}

impl Anchor {
    fn bind(
        &self,
        bindings: &mut DraftBindings,
        reads: &crate::TargetReads,
        pass: &TargetBatchUpload<'_>,
        slots: usize,
        segments: usize,
        scales: &BTreeMap<(u32, u32), f32>,
    ) -> Result<(), SubmitError> {
        if reads.history.len() != self.history.len() {
            return Err(invalid(
                "head block count differs from target history reads",
            ));
        }
        for ((domain, history), read) in self.history.iter().zip(&reads.history) {
            if *domain != read.domain || history.k.len() + history.v.len() != read.planes.len() {
                return Err(invalid(
                    "head history planes differ from their declared codec or domain",
                ));
            }
            for (&p, tensor) in history.k.iter().chain(&history.v).zip(&read.planes) {
                bindings.set(p, tensor);
            }
        }
        for (key, &port) in &self.scales {
            bindings.set_f32(port, scales[key]);
        }
        let coordinates = pass
            .coordinates
            .get(..pass.actual_rows)
            .ok_or_else(|| invalid("missing head anchor"))?;
        let mut bytes = i32_bytes(coordinates.iter().flatten().copied());
        bytes.resize(slots * 16, 0);
        bindings.write(self.coordinates, &bytes).map_err(invalid)?;
        for (&domain, &port) in &self.visible {
            bindings
                .write(port, &visible_rows(pass, domain, slots, segments)?)
                .map_err(invalid)?;
        }
        Ok(())
    }
}

pub struct NativeSharedHeadProgram {
    geometry: Decoder,
    graphs: BoundSharedHeadGraphs,
    waiter: CompletionWaiter,
}

impl NativeSharedHeadProgram {
    pub(crate) fn new(
        geometry: Decoder,
        graphs: BoundSharedHeadGraphs,
    ) -> Result<Self, SubmitError> {
        Ok(Self {
            geometry,
            graphs,
            waiter: CompletionWaiter::spawn().map_err(SubmitError::execution)?,
        })
    }

    pub(crate) fn constant_bytes(&self) -> Result<u64, &'static str> {
        Ok(self.graphs.order.as_ref().map_or(0, Tensor::storage_bytes))
    }

    fn queue(
        &mut self,
        core: &HeadLaunchCore,
        workspace: &WorkspaceLease,
        output: &OutputLease,
    ) -> Result<(StepCompletion, HeadOutput), SubmitError> {
        let crate::HeadState::TargetReads {
            reads,
            conditioning,
        } = core.state()
        else {
            return Err(invalid("shared head requires accepted target history"));
        };
        let batch = core.batch();
        let entry = batch.upload();
        let active = batch.actual_slots();
        let slots = row_class(active).ok_or_else(|| invalid("head slots have no class"))?;
        let passes = std::iter::once(entry)
            .chain(batch.chain())
            .collect::<Vec<_>>();
        let class = SharedHeadGraphClass {
            slots: slots as u64,
            steps: batch.steps() as u64,
            shaped: passes
                .iter()
                .any(|p| p.shaping[..p.select_rows.len()].iter().any(readout::shapes)),
        };
        let BoundClass { run, fixed } = self
            .graphs
            .runs
            .get_mut(&class)
            .ok_or_else(|| invalid(format!("unprepared shared-head class {class:?}")))?;
        let ports = &self.graphs.prepared.classes[&class].ports;
        if ports.controls.len() != passes.len() {
            return Err(invalid("shared-head pass count differs from the batch"));
        }
        let entry = &passes[0];
        let mut bindings = run.bind(workspace, output).map_err(invalid)?;
        for (port, tensor) in fixed.iter() {
            bindings.set(*port, tensor);
        }
        ports.anchor.bind(
            &mut bindings,
            reads,
            entry,
            slots,
            self.graphs.prepared.segments,
            &self.graphs.scales,
        )?;
        let width = self.geometry.hidden as usize * 4;
        let mut rows = Vec::with_capacity(slots * width);
        for row in conditioning {
            rows.extend(widen(row.bytes(), self.geometry.activation_dtype));
        }
        if rows.len() != active * width {
            return Err(invalid("conditioning length differs from active slots"));
        }
        rows.resize(slots * width, 0);
        bindings.write(ports.conditioning, &rows).map_err(invalid)?;
        let mut tokens = entry
            .tokens
            .get(..active)
            .ok_or_else(|| invalid("missing shared-head anchor token"))?
            .to_vec();
        // An absent token pads the class without touching the embedding directory.
        tokens.resize(slots, -1);
        let indices = self.graphs.embedding.indices(&tokens).map_err(invalid)?;
        bindings
            .write(ports.tokens, &i32_bytes(indices))
            .map_err(invalid)?;
        let sources = (0..slots)
            .map(|i| if i < active { i } else { 0 })
            .collect::<Vec<_>>();
        for (control, pass) in ports.controls.iter().zip(&passes) {
            control
                .write(&mut bindings, pass, &sources)
                .map_err(invalid)?;
        }
        let tensor = |p| bindings.tensor(p).clone();
        let selected = HeadSelections {
            tokens: output.publish_selection(
                tensor(ports.packed),
                tensor(ports.proposals.tokens),
                Some(tensor(ports.proposals.status)),
            ),
            confidence: Some(output.publish(tensor(ports.proposals.confidence))),
        };
        let completion = run.submit(bindings).map_err(SubmitError::execution)?;
        Ok((completion, HeadOutput::Proposals(selected)))
    }
}

impl HeadProgram for NativeSharedHeadProgram {
    type Submission = DeviceSubmission<HeadLaunchCore, (WorkspaceLease, OutputLease), HeadOutput>;

    fn submit(
        &mut self,
        mut launch: ValidatedHeadLaunch,
    ) -> Result<Self::Submission, (SubmitError, ValidatedHeadLaunch)> {
        let queued = {
            let (core, workspace, output) = launch.execution_parts_mut();
            self.queue(core, workspace, output)
        };
        let (completion, output) = match queued {
            Ok(queued) => queued,
            Err(error) => return Err((error, launch)),
        };
        let (core, workspace, lease) = launch.into_submission_parts();
        Ok(DeviceSubmission::new(
            self.waiter.completion(vec![completion]),
            core,
            (workspace, lease),
            output,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_head_admits_launch_matches_shared_head_graph_classes() {
        let limits = ResourceLimits {
            max_launch_rows: 16,
            max_prefill_rows: 16,
            max_launch_slots: 8,
            max_selected_rows: 8,
            max_drafting_slots: 4,
            exported_logits_rows: 0,
            max_images_per_request: 1,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let proposals = 3usize;
        let classes = shared_head_graph_classes(limits, proposals).unwrap();
        let set: std::collections::BTreeSet<_> = classes.iter().copied().collect();
        for actual_slots in 0..=6 {
            for steps in 0..=5 {
                let admitted = shared_head_admits_launch(limits, proposals, actual_slots, steps);
                let expected = actual_slots >= 1
                    && actual_slots <= shared_head_slot_bound(limits)
                    && row_class(actual_slots).is_some_and(|slots| {
                        set.contains(&SharedHeadGraphClass {
                            slots: slots as u64,
                            steps: steps as u64,
                            shaped: false,
                        })
                    });
                assert_eq!(admitted, expected, "slots={actual_slots} steps={steps}");
            }
        }
    }
}
