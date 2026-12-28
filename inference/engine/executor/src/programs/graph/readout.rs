//! Target readout graphs. Features, logits and selection have distinct
//! sealed graphs, so feature-only work never touches the vocabulary
//! projection. Every entry gathers its rows from the final hidden rows
//! directly: `readout_features_rows` through `out_rows`, `readout_head_rows`
//! through `logit_rows` (the hidden rows of the projected outputs). The host
//! orders the projected rows with the selected ones first, so shaping and
//! sampling read the leading `selected` logits rows; no identity copy or
//! gather node precedes any readout entry.
//!
//! When a separate draft drafts, the features are its conditioning instead:
//! the fusion of the target taps (`project_rows` over the draft input rows
//! the tapped blocks wrote) gathered through `out_rows` (`feature_rows`).
//! Such a load also holds the drafter-free readout's projecting classes
//! (`readout_sources`): a readout none of whose rows demands features runs
//! one of them, as a load without the drafter does, and fuses nothing.

use super::GraphError;
use crate::{
    InvariantError, ModelLoadPlan, ResidentOutput, ResidentTarget, ResourceLimits,
    SubmitError,
    native::{AttestedTarget, ReadoutHeadKernels},
    operators::InputForm,
    programs::graph::draft::{Certified, ElementBoundDraft, GraphDraft},
    programs::graph::facts::Numbers,
    programs::graph::sizing::SizingOutline,
    programs::native_target_graph::PlannedWeights,
};
use magnitude_batching::TargetBatchUpload;
use magnitude_family_contracts::{
    Decoder, ExitNorm, ProgressiveCodeDepth, ProgressivePlane, WeightKind, WeightRole, WeightScope,
};
use magnitude_kernels::{
    block_fwht_256, feature_rows, project_rows, readout_exact_rows, readout_features_rows,
    readout_head_rows, readout_planes_rows, readout_project_rows, readout_refine_rows,
    readout_top_rows, sample_rows, selection_notice, shape_rows, token_confidence,
};
#[cfg(test)]
use seismic::NativeGraphMetadata;
use seismic::{
    Argument, BackendName, BoundNativeGraphPlan, Device, Dim, Element,
    LaunchGraphs, LaunchedGraph, NativeGraphFamily, NativeGraphLayout, NativeGraphPlan,
    NativeGraphStorageBytes, NativePort, WorkflowTensor, WorkflowTensorMut, WorkflowTensorRef,
    WorkflowTensorView,
};
use std::collections::BTreeMap;

/// Penalty history tokens per selected row.
const HISTORY_TOKENS: u64 = 64;

fn error(error: impl std::fmt::Display) -> String {
    error.to_string()
}

/// The target readout's norm: the decoder's exit norm weight when the
/// readout normalizes its input (`InputForm::exit`); none when it sums a
/// hyper-connection exit site's partials.
pub(crate) fn target_readout_norm<'l>(
    load: &'l ModelLoadPlan,
    geometry: &Decoder,
) -> Result<Option<&'l crate::WeightPlan>, String> {
    if !InputForm::exit(geometry).normalized {
        return Ok(None);
    }
    let role = WeightRole {
        scope: WeightScope::Target,
        kind: WeightKind::OutputNorm,
    };
    load.weights()
        .find(|weight| weight.role == role)
        .map(Some)
        .ok_or_else(|| "readout output norm weight is absent".into())
}

/// The element of a readout's norm port: its weight's, or F32 for the empty
/// port of an absent norm (`final_row_ports`).
fn norm_element(norm: Option<&crate::WeightPlan>) -> Element {
    norm.map_or(Element::f32(), |norm| norm.resident)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum ReadoutKind {
    Features,
    Logits,
    /// Sampling of the leading selected logits rows; `shaped` graphs run
    /// `shape_rows` first, the others sample the logits as projected.
    /// `certified` graphs project a progressive head through its certified
    /// levels (`readout_top_rows`, `readout_refine_rows`,
    /// `readout_exact_rows`): every row that can be selected keeps its exact
    /// logit and the others -inf, so the selection is the full readout's.
    /// Their rows are unpenalized and uncut (shaping is a temperature at
    /// most), and no row reads its logits on the host.
    Selection {
        shaped: bool,
        certified: bool,
    },
}

/// Whether `backend` declares every progressive head readout entry.
pub(crate) fn reads_progressive_heads(backend: BackendName) -> Result<bool, String> {
    use seismic::EntryContract;
    Ok(readout_top_rows::Entry::contract_node_shape(backend).is_ok()
        && readout_refine_rows::Entry::contract_node_shape(backend).is_ok()
        && readout_exact_rows::Entry::contract_node_shape(backend).is_ok()
        && readout_planes_rows::Entry::contract_node_shape(backend).is_ok())
}

/// The most selected rows a certified selection class serves on `backend`:
/// the row counts whose levels take less time than the full pass. Metal's
/// batched projection is bound by its matrix arithmetic, not the bytes it
/// reads, so only a single row gains. CUDA's top level at its declared
/// configuration reads one row slower than the full pass (RTX 3090,
/// Qwen3.6-35B-A3B: 2.09 against 0.70 ms), so it certifies none and reads
/// the full pass. Zero on a backend without the levels.
pub(crate) fn certified_rows(backend: BackendName) -> u64 {
    match backend {
        BackendName::Metal => 1,
        BackendName::Cuda | BackendName::Cpu | BackendName::Vulkan => 0,
    }
}

/// The planned vocabulary projection of a readout: its stored form, the
/// topology a graph's builder branches on. Its extents are read from the
/// load's weights (`PlannedWeights`) where the graph binds them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum HeadPlans<'p> {
    /// The output projection of `scope`, resident as `weight`.
    Packed { scope: WeightScope, weight: Element },
    /// The planes of a scope a reader selected, which is stored as them
    /// alone (`ModelLoadPlan::finalize_readout`). `rows` are the classes of
    /// the reader in question that run the certified levels; its other
    /// classes read the planes' full pass.
    Qualified {
        scope: WeightScope,
        depth: ProgressiveCodeDepth,
        rows: &'p [u64],
    },
}

impl<'p> HeadPlans<'p> {
    /// The stored form of `scope`'s projection. A scope has one: its planes
    /// when a reader selected a class, the output projection otherwise.
    pub(crate) fn of(load: &'p ModelLoadPlan, scope: WeightScope) -> Result<Self, String> {
        let weight = |kind| {
            load.weights()
                .find(|weight| weight.role == WeightRole { scope, kind })
        };
        let Some(choice) = load
            .readout_choices()
            .iter()
            .find(|choice| choice.scope == scope)
        else {
            return Ok(Self::Packed {
                scope,
                weight: weight(WeightKind::Output)
                    .ok_or("canonical readout output projection weight is absent")?
                    .resident,
            });
        };
        let mut depths = ProgressivePlane::ALL.map(|plane| {
            weight(WeightKind::OutputPlane(plane))
                .ok_or("qualified readout projection plane is absent")
                .map(|plan| plan.progressive_depth())
        });
        let depth = std::mem::replace(&mut depths[0], Ok(None))?
            .ok_or("progressive projection has no code depth")?;
        for plane in depths {
            plane?;
        }
        Ok(Self::Qualified {
            scope,
            depth,
            rows: &choice.rows,
        })
    }

    /// The stored form is shared by scope; a reader's own choice, which
    /// also identifies its normalization and whether its canonical input was
    /// already prepared, says which of its classes run the certified
    /// levels. A reader with no choice of its own follows its scope's form
    /// and certifies no class.
    pub(crate) fn for_recipe(
        load: &'p ModelLoadPlan,
        scope: WeightScope,
        norm_scope: WeightScope,
        prepared: bool,
    ) -> Result<Self, String> {
        let physical = Self::of(load, scope)?;
        let Self::Qualified { depth, .. } = physical else {
            return Ok(physical);
        };
        Ok(Self::Qualified {
            scope,
            depth,
            rows: load
                .readout_choices()
                .iter()
                .find(|choice| {
                    choice.scope == scope
                        && choice.norm_scope == norm_scope
                        && choice.prepared == prepared
                })
                .map_or(&[], |choice| &choice.rows),
        })
    }

    /// The form a class reads: a qualified scope's planes, certified or not.
    /// It borrows nothing, so a topology key holds it.
    pub(crate) fn selected(self) -> StoredHead {
        match self {
            Self::Packed { scope, weight } => StoredHead::Packed { scope, weight },
            Self::Qualified { scope, depth, .. } => StoredHead::Progressive { scope, depth },
        }
    }

    pub(crate) fn certifies(self, rows: u64) -> bool {
        match self {
            Self::Qualified { rows: classes, .. } => classes.contains(&rows),
            Self::Packed { .. } => false,
        }
    }

    /// The most selected rows its certified classes serve: none for a
    /// packed head.
    fn certified_rows(self) -> u64 {
        match self {
            Self::Packed { .. } => 0,
            Self::Qualified { rows, .. } => rows.iter().copied().max().unwrap_or(0),
        }
    }
}

/// The form a readout class reads its head in: its scope's output
/// projection, or its planes ([`HeadPlans::selected`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StoredHead {
    /// The output projection of `scope`, resident as `weight`.
    Packed { scope: WeightScope, weight: Element },
    /// The progressive planes of `scope`, retaining codes of `depth`.
    Progressive {
        scope: WeightScope,
        depth: ProgressiveCodeDepth,
    },
}

impl StoredHead {
    pub(crate) fn scope(self) -> WeightScope {
        match self {
            Self::Packed { scope, .. } | Self::Progressive { scope, .. } => scope,
        }
    }

    /// The planes a progressive projection reads: every plane through the
    /// certified levels, all but the radii through the full pass.
    fn read_planes(certified: bool) -> impl Iterator<Item = ProgressivePlane> {
        ProgressivePlane::ALL
            .into_iter()
            .filter(move |plane| certified || *plane != ProgressivePlane::Radius)
    }

    pub(crate) fn depth(self) -> Option<ProgressiveCodeDepth> {
        match self {
            Self::Packed { .. } => None,
            Self::Progressive { depth, .. } => Some(depth),
        }
    }

    /// The head's projection ports: which weights it reads (the packed
    /// projection and its per-tensor scale, or the planes `certified` reads,
    /// [`StoredHead::read_planes`]), each port made by its reader's own
    /// `binding`. Every entry that reads the scale admits only a per-tensor
    /// one (`WS <= 1`: `readout_head_rows`, `readout_project_rows`,
    /// `project_rows`).
    pub(crate) fn ports<G: GraphDraft>(
        self,
        graph: &mut G,
        certified: bool,
        binding: &mut impl ProjectionBinding<G>,
    ) -> Result<ProjectionPorts, GraphError> {
        let scope = self.scope();
        Ok(match self {
            Self::Packed { .. } => {
                ProjectionPorts::packed(graph, WeightRole { scope, kind: WeightKind::Output }, binding)?
            }
            Self::Progressive { depth, .. } => ProjectionPorts::Progressive {
                depth,
                planes: StoredHead::read_planes(certified)
                    .map(|plane| {
                        Ok((plane, binding.weight(graph, WeightRole { scope, kind: WeightKind::OutputPlane(plane) })?))
                    })
                    .collect::<Result<_, GraphError>>()?,
            },
        })
    }
}

/// How a reader of a head projection makes its ports ([`StoredHead::ports`]):
/// the choice of ports is the projection's, their binding the reader's.
pub(crate) trait ProjectionBinding<G: GraphDraft> {
    /// The port of the weight of `role`.
    fn weight(&mut self, graph: &mut G, role: WeightRole) -> Result<NativePort, GraphError>;
    /// The port of the per-tensor scale of `role`'s weight, and its extent
    /// (0 without one).
    fn scale(&mut self, graph: &mut G, role: WeightRole) -> Result<(NativePort, Dim), GraphError>;
}

/// Plain ports at the extents its weights give them, which their graph's
/// binder binds by role.
pub(crate) struct PlannedPorts<'w, W: PlannedWeights + ?Sized>(pub &'w W);

impl<G: GraphDraft, W: PlannedWeights + ?Sized> ProjectionBinding<G> for PlannedPorts<'_, W> {
    fn weight(&mut self, graph: &mut G, role: WeightRole) -> Result<NativePort, GraphError> {
        let weight = self.0.weight(role)?;
        graph.port::<Dim>(weight.resident, &weight.shape)
    }

    fn scale(&mut self, graph: &mut G, role: WeightRole) -> Result<(NativePort, Dim), GraphError> {
        let extent = match self.0.weight(role)?.scale.as_deref() {
            Some([extent]) => extent.clone(),
            Some(other) => return Err(format!("readout scale for {role:?} expects 1D shape, got {other:?}").into()),
            None => Dim::from(0),
        };
        Ok((graph.port::<Dim>(Element::f32(), std::slice::from_ref(&extent))?, extent))
    }
}

/// A readout graph's head weight ports, by its `HeadPlans`.
#[derive(Clone)]
pub(crate) enum ProjectionPorts {
    /// The output projection and its accumulator-scale port.
    Packed {
        weight: NativePort,
        scale: NativePort,
        scale_extent: Dim,
    },
    /// The planes the graph reads.
    Progressive {
        depth: ProgressiveCodeDepth,
        planes: Vec<(ProgressivePlane, NativePort)>,
    },
}

impl ProjectionPorts {
    fn packed<G: GraphDraft>(
        graph: &mut G,
        role: WeightRole,
        binding: &mut impl ProjectionBinding<G>,
    ) -> Result<Self, GraphError> {
        let weight = binding.weight(graph, role)?;
        let (scale, scale_extent) = binding.scale(graph, role)?;
        Ok(Self::Packed { weight, scale, scale_extent })
    }
}

pub(crate) struct ShortlistPorts {
    coarse: ProjectionPorts,
    coarse_mode: u64,
}

impl ShortlistPorts {
    pub(crate) fn of<G: GraphDraft>(
        shortlist: crate::DraftShortlist,
        graph: &mut G,
        scope: WeightScope,
        exact: &ProjectionPorts,
        binding: &mut impl ProjectionBinding<G>,
    ) -> Result<Self, GraphError> {
        let coarse = if shortlist.is_in_place() {
            exact.clone()
        } else {
            ProjectionPorts::packed(graph, WeightRole { scope, kind: WeightKind::DraftOutput }, binding)?
        };
        Ok(Self { coarse, coarse_mode: shortlist.coarse_mode() })
    }
}

/// Whether `shape_rows` changes a row with these shaping parameters
/// (`[temperature, top_k, top_p, min_p, repetition, presence, frequency,
/// flags]`, the `shape_rows` contract). Without penalties it is the identity
/// at temperature 0 (greedy) and at temperature 1 with no top-k, top-p or
/// min-p cut.
pub(crate) fn shapes(parameters: &[f32; 8]) -> bool {
    let [
        temperature,
        top_k,
        top_p,
        min_p,
        repetition,
        presence,
        frequency,
        _,
    ] = *parameters;
    let penalized = repetition != 1.0 || presence != 0.0 || frequency != 0.0;
    let cut = top_k > 0.0 || top_p < 1.0 || min_p > 0.0;
    penalized || (temperature != 0.0 && (temperature != 1.0 || cut))
}

/// Whether a certified class serves a row with these shaping parameters: no
/// penalty, and no top-k, top-p or min-p cut unless the row is greedy (a cut
/// always keeps the largest logit), so shaping is at most a temperature,
/// which the certified levels apply to their bounds.
pub(crate) fn certifies(parameters: &[f32; 8]) -> bool {
    let [
        temperature,
        top_k,
        top_p,
        min_p,
        repetition,
        presence,
        frequency,
        _,
    ] = *parameters;
    let penalized = repetition != 1.0 || presence != 0.0 || frequency != 0.0;
    let cut = top_k > 0.0 || top_p < 1.0 || min_p > 0.0;
    !penalized && (temperature == 0.0 || !cut)
}

/// A certified level's score divisor for a row's temperature: the row's
/// temperature, or 1 for a greedy row (temperature 0), whose score is its
/// logit.
fn score_divisor(temperature: f32) -> f32 {
    if temperature > 0.0 { temperature } else { 1.0 }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct ReadoutClass {
    pub rows: u64,
    pub outputs: u64,
    pub projected: u64,
    pub selected: u64,
    pub kind: ReadoutKind,
}

/// What a readout class's graph exports beside its result: its logits (a
/// diagnostic load's), and a selecting class's token rows.
#[derive(Clone, Copy)]
struct ReadoutExports {
    logits: bool,
    token_rows: bool,
}

/// Where a readout's features come from.
#[derive(Clone, Copy)]
enum FeatureSource<'p> {
    Residual {
        width: u64,
    },
    /// The final norm of the hidden rows.
    Output,
    /// A separate draft's fused taps: `fusion` projects the draft input rows.
    Taps {
        fusion: &'p crate::WeightPlan,
        input_basis: Option<magnitude_family_contracts::InputBasis>,
    },
}

impl<'p> FeatureSource<'p> {
    /// The draft's taps when its fusion is planned with the target.
    fn of(load: &'p ModelLoadPlan) -> Self {
        if let Some(width) = load.residual_conditioning() {
            return Self::Residual { width };
        }
        match load.draft_fusion() {
            Some(fusion) => Self::Taps {
                fusion,
                input_basis: load.draft_fusion_input_basis(),
            },
            None => Self::Output,
        }
    }
}

/// One source a load's readout prepares classes from.
#[derive(Clone, Copy)]
struct ReadoutSource<'p> {
    features: FeatureSource<'p>,
    /// Whether its classes fuse a separate draft's taps.
    fuses: bool,
    /// Whether it prepares the features classes, or the projecting ones
    /// alone.
    features_classes: bool,
    /// Whether its selecting classes export the step's token rows
    /// (`ModelLoadPlan::fronts`, [`TokenRowPorts`]).
    token_rows: bool,
}

impl<'p> ReadoutSource<'p> {
    /// Every class from `features`, exporting the step's token rows where
    /// `token_rows`.
    fn whole(features: FeatureSource<'p>, token_rows: bool) -> Self {
        Self { features, fuses: matches!(features, FeatureSource::Taps { .. }), features_classes: true, token_rows }
    }

    /// Its classes of `classes`.
    fn classes(self, classes: Vec<ReadoutClass>) -> Vec<ReadoutClass> {
        classes
            .into_iter()
            .filter(|class| self.features_classes || class.kind != ReadoutKind::Features)
            .collect()
    }
}

/// The sources `load`'s readout prepares classes from: its own
/// ([`FeatureSource::of`]), every class; and where that fuses a separate
/// draft's taps, also the same target's without its drafter
/// ([`FeatureSource::Output`]), its projecting classes, which a readout none
/// of whose rows demands features runs (`BoundTargetReadoutGraphs::class`):
/// what a drafter-free load's readout runs, fusing nothing. A features class
/// is demanded features, so it has no drafter-free one.
fn readout_sources(load: &ModelLoadPlan) -> Vec<ReadoutSource<'_>> {
    let own = ReadoutSource::whole(FeatureSource::of(load), load.chains_front());
    match own.fuses {
        true => vec![own, ReadoutSource { features: FeatureSource::Output, fuses: false, features_classes: false, token_rows: own.token_rows }],
        false => vec![own],
    }
}

/// The feature entries of a readout graph, by its feature source.
enum FeatureEntries<'a, G: GraphDraft + 'a> {
    Residual(G::Binding<'a, feature_rows::Entry>),
    Output(G::Binding<'a, readout_features_rows::Entry>),
    Taps {
        /// Optional `block_fwht_256` applied ahead of a rotated trellis fusion.
        rht: Option<G::Binding<'a, block_fwht_256::Entry>>,
        /// The taps' fusion, by row range.
        fusion: G::Ranged<'a, project_rows::Entry>,
        features: G::Binding<'a, feature_rows::Entry>,
    },
}

/// The draft input rows (bound per run), the fusion weight and its
/// accumulator-scale port of a readout graph that publishes a separate
/// draft's conditioning.
#[derive(Clone)]
pub(crate) struct ReadoutTapPorts {
    pub taps: NativePort,
    pub fusion: NativePort,
    pub fusion_scale: NativePort,
    /// The fusion's packing bound port (`WeightPlan::bound`; empty where
    /// the plan has none).
    pub fusion_bound: NativePort,
    pub fusion_rht: NativePort,
}

#[derive(Clone)]
pub(crate) enum PreparedFeatureInputs {
    /// Features are computed from the decoder's final hidden rows and norm.
    Output(FinalRowPorts),
    /// Features are gathered from residual conditioning rows.
    Residual(NativePort),
    /// Features are fused from draft tap rows.
    Taps(ReadoutTapPorts),
}

#[derive(Clone)]
pub(crate) struct PreparedSelection {
    pub ports: SelectionPorts,
    pub selected: WorkflowTensor,
    /// The step's token rows, in a selecting class of a fronting load.
    pub token_rows: Option<TokenRowPorts>,
}

#[derive(Clone)]
pub(crate) struct PreparedProjection {
    /// The decoder's final hidden rows and norm (shared with
    /// [`PreparedFeatureInputs::Output`] when the feature source is the
    /// decoder output).
    pub final_rows: FinalRowPorts,
    /// The vocabulary projection's ports.
    pub head: ProjectionPorts,
    /// Hidden rows of the projected outputs, selected outputs first.
    pub logit_rows: NativePort,
    /// The exported logits of a diagnostic load's projecting class.
    pub logits: Option<WorkflowTensor>,
    /// Present in selecting classes (`ReadoutKind::Selection`).
    pub selection: Option<PreparedSelection>,
    /// Empty i32 constant ports (`token_rows`, `rht` host tags) bound to `[0]` i32.
    pub empty_i32_ports: Vec<NativePort>,
}

#[derive(Clone)]
pub(crate) struct PreparedTargetReadoutGraph {
    pub plan: NativeGraphPlan,
    pub feature_inputs: PreparedFeatureInputs,
    /// Hidden rows of the feature outputs.
    pub out_rows: NativePort,
    pub features: WorkflowTensor,
    /// Present in projecting classes (`ReadoutKind::Logits` and
    /// `ReadoutKind::Selection`).
    pub projection: Option<PreparedProjection>,
}

/// A selecting readout's export of the step's `[rows, 2]` (token, status)
/// token rows in its window (`selection_notice`'s copy), of a fronting load
/// (`ModelLoadPlan::fronts`): the token row each selection was made on,
/// which the front head launch behind the step reads (`guess_chain`'s
/// `tokens`). Each run binds `tokens`, the step's token rows as a device
/// tensor (the kept host rows, or the selection the step read), and
/// `rows` is its exported copy, held as long as the readout's outputs.
#[derive(Clone)]
pub(crate) struct TokenRowPorts {
    pub tokens: NativePort,
    pub rows: WorkflowTensor,
}

#[derive(Clone)]
pub struct PreparedTargetReadoutGraphs {
    pub(crate) residual_width: Option<u64>,
    /// Each class, by whether it fuses the draft's taps
    /// (`readout_sources`).
    classes: BTreeMap<(bool, ReadoutClass), PreparedTargetReadoutGraph>,
    /// Whether the load's own feature source fuses a separate draft's taps.
    pub(crate) fuses: bool,
    /// Every class: any launch's readout runs in its slots.
    family: NativeGraphFamily,
    /// The classes a prompt chunk's readout runs ([`chunk_holds`]), whose
    /// slots hold no more than it exports.
    chunk_family: NativeGraphFamily,
    max_projected_rows: usize,
    certified_classes: Vec<u64>,
}

pub(crate) struct BoundTargetReadoutGraphs {
    /// The prepared graphs these bind: the load's one copy, shared with
    /// its attested programs.
    pub prepared: std::sync::Arc<PreparedTargetReadoutGraphs>,
    /// By whether the class fuses the draft's taps, and the class.
    bound: BTreeMap<(bool, ReadoutClass), BoundNativeGraphPlan>,
}

/// Whether a readout projecting `projected` rows is of a prompt chunk's
/// classes: at most its final row (`domain::projected_rows`). Such a
/// readout's slots come from the chunk family, and its class's layout is of
/// a regime of its own (`readout_regime`), both sized by what such a
/// readout exports, not by the load's widest export.
pub(crate) fn chunk_holds(projected: u64) -> bool {
    projected <= 1
}

/// Whether the load's projecting readout classes export their logits: only
/// a diagnostic load, which declares rows to export, does. A served load's
/// logits are graph locals its selection consumes.
pub(crate) fn exports_logits(limits: ResourceLimits) -> bool {
    limits.exported_logits_rows > 0
}

/// The most rows one readout projects: the exported rows of a diagnostic
/// load, otherwise the selection bound, since a served load projects exactly
/// the rows it selects.
pub(crate) fn max_projected_rows(limits: ResourceLimits) -> usize {
    if exports_logits(limits) {
        limits.exported_logits_rows
    } else {
        limits.max_selected_rows
    }
}

/// The most selected rows a load's certified selection classes serve: the
/// head's for a served load, none for a diagnostic load, whose selections
/// read the logits it exports.
fn load_certified_rows(limits: ResourceLimits, head: HeadPlans<'_>) -> u64 {
    if exports_logits(limits) {
        0
    } else {
        head.certified_rows()
    }
}

fn qualified_readout_classes(
    limits: ResourceLimits,
    head: HeadPlans<'_>,
) -> Result<Vec<ReadoutClass>, String> {
    Ok(
        readout_classes(limits, load_certified_rows(limits, head))?
            .into_iter()
            .filter(|class| {
                !matches!(
                    class.kind,
                    ReadoutKind::Selection {
                        certified: true,
                        ..
                    }
                ) || head.certifies(class.selected)
            })
            .collect(),
    )
}

/// A served load's classes are its features and its selections, whose
/// projected rows are their selected rows. A diagnostic load's projecting
/// classes export their logits: a logits class per exported row count, and
/// unshaped selection of its leading rows, since shaping must not rewrite
/// the logits it exports. A served load also has certified selections of up
/// to `certified_rows` rows.
fn readout_classes(
    limits: ResourceLimits,
    certified_rows: u64,
) -> Result<Vec<ReadoutClass>, String> {
    let row_classes = magnitude_batching::row_classes(limits.max_launch_rows);
    if row_classes.is_empty() {
        return Err(format!(
            "readout row bound {} has no row class",
            limits.max_launch_rows
        ));
    }
    // Outputs, projected and selected rows are subsets of a class's rows
    // and use the same ladder.
    let ladder = |bound: usize| -> Vec<u64> {
        magnitude_batching::row_classes(bound)
            .into_iter()
            .map(|rows| rows as u64)
            .collect()
    };
    let mut classes = Vec::new();
    for rows in row_classes.into_iter().map(|rows| rows as u64) {
        for outputs in ladder(rows as usize) {
            classes.push(ReadoutClass {
                rows,
                outputs,
                projected: 0,
                selected: 0,
                kind: ReadoutKind::Features,
            });
            if exports_logits(limits) {
                for projected in ladder((outputs as usize).min(limits.exported_logits_rows)) {
                    classes.push(ReadoutClass {
                        rows,
                        outputs,
                        projected,
                        selected: 0,
                        kind: ReadoutKind::Logits,
                    });
                    for selected in ladder((projected as usize).min(limits.max_selected_rows)) {
                        classes.push(ReadoutClass {
                            rows,
                            outputs,
                            projected,
                            selected,
                            kind: ReadoutKind::Selection {
                                shaped: false,
                                certified: false,
                            },
                        });
                    }
                }
            } else {
                for selected in ladder((outputs as usize).min(limits.max_selected_rows)) {
                    let certifying = selected <= certified_rows;
                    for certified in [false, true] {
                        if certified && !certifying {
                            continue;
                        }
                        for shaped in [false, true] {
                            classes.push(ReadoutClass {
                                rows,
                                outputs,
                                projected: selected,
                                selected,
                                kind: ReadoutKind::Selection { shaped, certified },
                            });
                        }
                    }
                }
            }
        }
    }
    Ok(classes)
}

impl PreparedTargetReadoutGraphs {
    pub(crate) fn prepare(
        device: &Device,
        target: &AttestedTarget,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        limits: ResourceLimits,
    ) -> Result<Self, String> {
        let _sizing = super::sizing::SizingScope::enter_with_device(Some(*device.properties()));
        let norm = target_readout_norm(load, geometry)?;
        let head = HeadPlans::for_recipe(load, WeightScope::Target, WeightScope::Target, false)?;
        let (regimes, qualified) = load_readout_regimes::<NativeGraphLayout>(device.backend(), load, geometry, norm, head, limits).map_err(error)?;
        let mut classes = BTreeMap::new();
        let mut plans = Vec::new();
        let mut chunk_plans = Vec::new();
        for &(source, class) in &qualified {
            let layout = regimes
                .get(&(source.fuses, readout_regime(class)))
                .ok_or("readout class has no resource regime")?;
            let variant = PreparedTargetReadoutGraph::prepare(
                device,
                target,
                geometry,
                norm,
                (head, load),
                source.features,
                class,
                exports_logits(limits),
                source.token_rows,
                layout,
            )?;
            plans.push((readout_decodes(class, limits), variant.plan.clone()));
            if chunk_holds(class.projected) {
                chunk_plans.push((readout_decodes(class, limits), variant.plan.clone()));
            }
            classes.insert((source.fuses, class), variant);
        }
        let family = super::serial_family("readout", plans, &readout_graphs(&regimes, &qualified, limits, false).map_err(error)?)
            .map_err(|error| error.to_string())?;
        let family_storage = regimes
            .values()
            .map(Certified::storage_bytes)
            .reduce(NativeGraphStorageBytes::most)
            .ok_or("readout graph family has no classes")?;
        super::assert_storage_eq("readout", &family, family_storage);
        let chunk_family = super::serial_family("chunk readout", chunk_plans, &readout_graphs(&regimes, &qualified, limits, true).map_err(error)?)
            .map_err(|error| error.to_string())?;
        if let Some(chunk_storage) = qualified
            .iter()
            .filter(|(_, class)| chunk_holds(class.projected))
            .filter_map(|(source, class)| regimes.get(&(source.fuses, readout_regime(*class))))
            .map(Certified::storage_bytes)
            .reduce(NativeGraphStorageBytes::most)
        {
            super::assert_storage_eq("chunk readout", &chunk_family, chunk_storage);
        }
        Ok(Self {
            residual_width: load.residual_conditioning(),
            classes,
            fuses: qualified.iter().any(|(source, _)| source.fuses),
            family,
            chunk_family,
            max_projected_rows: max_projected_rows(limits),
            certified_classes: magnitude_batching::row_classes(limits.max_selected_rows)
                .into_iter()
                .map(|rows| rows as u64)
                .filter(|&rows| head.certifies(rows) && !exports_logits(limits))
                .collect(),
        })
    }

    pub fn family(&self) -> &NativeGraphFamily {
        &self.family
    }
    /// The family of the classes a prompt chunk's readout runs
    /// ([`chunk_holds`]).
    pub fn chunk_family(&self) -> &NativeGraphFamily {
        &self.chunk_family
    }
    pub fn workspace_bytes(&self) -> u64 {
        self.family.workspace_bytes()
    }
    pub fn output_bytes(&self) -> u64 {
        self.family.output_bytes()
    }
    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    pub(crate) fn max_projected_rows(&self) -> usize {
        self.max_projected_rows
    }

    pub(crate) fn certifies(&self, rows: u64) -> bool {
        self.certified_classes.contains(&rows)
    }

    pub(crate) fn bind_weights(
        self: &std::sync::Arc<Self>,
        charges: &seismic::Charges,
        resident: &ResidentTarget,
    ) -> Result<BoundTargetReadoutGraphs, String> {
        let mut bound = BTreeMap::new();
        for ((fuses, class), graph) in &self.classes {
            let mut fixed = Vec::new();
            let absent_scale = seismic::Tensor::from_host(
                charges,
                Element::f32(),
                &[0],
                &[],
            )
            .map_err(|error| error.to_string())?;
            let absent_i32 = seismic::Tensor::from_host(
                charges,
                Element::i32(),
                &[0],
                &[],
            )
            .map_err(|error| error.to_string())?;
            let no_rht = seismic::Tensor::from_host(
                charges,
                Element::i32(),
                &[0, 0],
                &[],
            )
            .map_err(|error| error.to_string())?;
            if let Some(rows) = graph.final_rows() {
                // A hyper-connection exit's partials have no norm: the
                // port is empty.
                let norm = resident
                    .output_norm
                    .as_ref()
                    .map_or(&absent_scale, |norm| norm.tensor());
                fixed.push((&rows.norm, norm));
            }
            if let Some(projection) = &graph.projection {
                match (&projection.head, &resident.output) {
                    (
                        ProjectionPorts::Packed { weight, scale, .. },
                        ResidentOutput::Packed(output),
                    ) => {
                        fixed.push((weight, output.tensor()));
                        fixed.push((scale, output.scale().unwrap_or(&absent_scale)));
                    }
                    (
                        ProjectionPorts::Progressive { planes: ports, .. },
                        ResidentOutput::Progressive(planes),
                    ) => {
                        for (plane, port) in ports {
                            fixed.push((port, planes.plane(*plane).tensor()));
                        }
                    }
                    _ => {
                        return Err(
                            "the readout graph's head differs from the resident head".into(),
                        );
                    }
                }
                for port in &projection.empty_i32_ports {
                    fixed.push((port, &absent_i32));
                }
            }
            if let PreparedFeatureInputs::Taps(taps) = &graph.feature_inputs {
                let fusion = resident
                    .fusion
                    .as_ref()
                    .ok_or("a tapped readout has no resident draft fusion")?;
                fixed.push((&taps.fusion, fusion.projection.tensor()));
                fixed.push((
                    &taps.fusion_scale,
                    fusion.projection.scale().unwrap_or(&absent_scale),
                ));
                fixed.push((
                    &taps.fusion_bound,
                    fusion.projection.bound().unwrap_or(&absent_scale),
                ));
                fixed.push((&taps.fusion_rht, &no_rht));
            }
            bound.insert(
                (*fuses, *class),
                graph
                    .plan
                    .bind_static(charges, &fixed)
                    .map_err(|error| format!("readout graph class {class:?}: {error}"))?,
            );
        }
        Ok(BoundTargetReadoutGraphs {
            prepared: self.clone(),
            bound,
        })
    }
}

impl BoundTargetReadoutGraphs {
    /// The graph of `class` for a readout whose rows demand features or
    /// not (`features`): on a load whose readout fuses a draft's taps, the
    /// fusing class where some row demands features, the drafter-free one
    /// otherwise (`readout_sources`); a load's one source else.
    pub(crate) fn class(
        &self,
        class: ReadoutClass,
        features: bool,
    ) -> Result<(&PreparedTargetReadoutGraph, &BoundNativeGraphPlan), String> {
        let fuses = self.prepared.fuses && features;
        let graph = self
            .prepared
            .classes
            .get(&(fuses, class))
            .ok_or_else(|| format!("readout graph class {class:?} (fusing taps: {fuses}) was not sealed"))?;
        let bound = self
            .bound
            .get(&(fuses, class))
            .ok_or_else(|| format!("readout graph class {class:?} (fusing taps: {fuses}) was not bound"))?;
        Ok((graph, bound))
    }
}

/// The host-written inputs of a selection readout.
#[derive(Clone)]
pub(crate) struct SelectionPorts {
    /// Shaping parameters and penalty history; present when the class is
    /// shaped.
    pub shaping: Option<ShapingPorts>,
    /// Per-row flags: nonzero rows sample under their `mask` row.
    pub constrained: NativePort,
    /// Written only when some row is constrained.
    pub mask: NativePort,
    pub draws: NativePort,
    /// Each row's score divisor (its temperature, 1 for a greedy row); in
    /// certified classes, whose levels score rows as the sampler does.
    pub temperature: Option<NativePort>,
}

#[derive(Clone)]
pub(crate) struct ShapingPorts {
    pub parameters: NativePort,
    pub history: NativePort,
}

impl PreparedTargetReadoutGraph {
    /// The decoder's final hidden rows and norm, present when the feature
    /// source is the decoder output or the class projects.
    pub(crate) fn final_rows(&self) -> Option<&FinalRowPorts> {
        match (&self.feature_inputs, &self.projection) {
            (PreparedFeatureInputs::Output(rows), _) => Some(rows),
            (_, Some(projection)) => Some(&projection.final_rows),
            _ => None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare(
        device: &Device,
        target: &AttestedTarget,
        geometry: &Decoder,
        norm_plan: Option<&crate::WeightPlan>,
        (head_plans, weights): (HeadPlans<'_>, &(impl PlannedWeights + ?Sized)),
        source: FeatureSource<'_>,
        class: ReadoutClass,
        export: bool,
        token_rows: bool,
        layout: &NativeGraphLayout,
    ) -> Result<Self, String> {
        let token_copy = match (token_rows, &target.token_copy) {
            (true, Some(copy)) => Some(copy),
            (false, _) => None,
            (true, None) => return Err("a readout exporting token rows has no token row copy".into()),
        };
        let entries = match (source, &target.taps) {
            (FeatureSource::Residual { .. }, _) => FeatureEntries::Residual(
                target
                    .residual_features
                    .as_ref()
                    .ok_or("residual features entry is absent")?,
            ),
            (FeatureSource::Output, _) => FeatureEntries::Output(&target.readout.features),
            (FeatureSource::Taps { .. }, Some(taps)) => FeatureEntries::Taps {
                rht: taps.fusion_rht.as_ref(),
                fusion: &taps.fusion,
                features: &taps.features,
            },
            (FeatureSource::Taps { .. }, None) => {
                return Err("a tapped readout has no tap entries".into());
            }
        };
        let mut prefix = feature_topology(
            device.native_graph_with_layout(layout),
            entries,
            geometry,
            norm_plan,
            source,
            class,
        )
        .map_err(error)?;
        let (graph, projection) = if class.kind != ReadoutKind::Features {
            let final_rows = match &prefix.inputs {
                PreparedFeatureInputs::Output(rows) => rows.clone(),
                PreparedFeatureInputs::Residual(_) | PreparedFeatureInputs::Taps(_) => {
                    final_row_ports(&mut prefix.graph, geometry, norm_plan, class).map_err(error)?
                }
            };
            let (packed, packed_rht, progressive) = match &target.readout.head {
                ReadoutHeadKernels::Packed { head, rht, .. } => (Some(head), rht.as_ref(), None),
                ReadoutHeadKernels::Qualified {
                    packed,
                    progressive,
                    ..
                } => {
                    let ReadoutHeadKernels::Packed { head, rht, .. } = packed.as_ref() else {
                        return Err(
                            "qualified target readout has no canonical packed kernel".into()
                        );
                    };
                    (Some(head), rht.as_ref(), Some(progressive))
                }
            };
            // A class reads the form its scope is stored in: a qualified
            // scope's planes, through the certified levels or the full pass.
            let stored = head_plans.selected();
            let entries = match stored {
                StoredHead::Packed { weight, .. } => {
                    let rht_basis = geometry.input_basis.filter(|_| weight.is_trellis());
                    if let Some(mode) = rht_basis.and_then(|b| b.static_rht_mode()) {
                        HeadEntries::Packed {
                            entry: packed.ok_or("target readout has no packed recipe")?,
                            rht_mode: mode,
                        }
                    } else if let (Some(basis), Some((rht, project))) = (rht_basis, packed_rht) {
                        HeadEntries::PackedRht {
                            features: &target.readout.features,
                            rht,
                            project,
                            basis,
                        }
                    } else {
                        HeadEntries::Packed {
                            entry: packed.ok_or("target readout has no packed recipe")?,
                            rht_mode: 0,
                        }
                    }
                }
                StoredHead::Progressive { .. } => {
                    let kernels = progressive
                        .ok_or("a readout of a scope stored as planes has no kernels for them")?;
                    HeadEntries::Progressive {
                        top: &kernels.top,
                        refine: &kernels.refine,
                        exact: &kernels.exact,
                        planes: &kernels.planes,
                    }
                }
            };
            let projected = head_topology(
                prefix.graph,
                entries,
                (&target.shape, &target.sample),
                token_copy,
                geometry,
                (stored, weights),
                class,
                export,
                final_rows,
            )
            .map_err(error)?;
            (projected.graph, Some(projected.projection))
        } else {
            (prefix.graph, None)
        };
        let plan = graph.seal().map_err(error)?;
        Ok(Self {
            plan,
            feature_inputs: prefix.inputs,
            out_rows: prefix.out_rows,
            features: prefix.features,
            projection,
        })
    }
}

/// The ports and exported features of a readout's feature prefix.
struct FeaturePrefix<G> {
    graph: G,
    inputs: PreparedFeatureInputs,
    out_rows: NativePort,
    features: WorkflowTensor,
}

/// The decoder's final hidden rows (bound per run) and final norm.
#[derive(Clone)]
pub(crate) struct FinalRowPorts {
    pub hidden: NativePort,
    pub norm: NativePort,
}

fn final_row_ports<G: GraphDraft>(
    graph: &mut G,
    geometry: &Decoder,
    norm_plan: Option<&crate::WeightPlan>,
    class: ReadoutClass,
) -> Result<FinalRowPorts, GraphError> {
    let form = InputForm::exit(geometry);
    Ok(FinalRowPorts {
        hidden: graph.port(
            Element::f32(),
            &[class.rows, form.parts * geometry.hidden],
        )?,
        // An absent norm (`NM = 0`) is an empty port.
        norm: match norm_plan {
            Some(norm) => graph.weight_port(norm.resident, &norm.shape)?,
            None => graph.port(norm_element(None), &[0])?,
        },
    })
}

/// The same feature prefix is used by feature-only and projected readout
/// graphs. The checked route seals this prefix only for the feature class.
fn feature_topology<'a, G: GraphDraft + 'a>(
    mut graph: G,
    entries: FeatureEntries<'a, G>,
    geometry: &Decoder,
    norm_plan: Option<&crate::WeightPlan>,
    source: FeatureSource<'_>,
    class: ReadoutClass,
) -> Result<FeaturePrefix<G>, GraphError> {
    let [parts, normalized] = InputForm::exit(geometry).dimensions(geometry.hidden);
    let dimensions = [
        ("M", class.rows),
        ("O", class.outputs),
        ("D", geometry.hidden),
        parts,
        normalized,
    ];
    let (inputs, out_rows, features) = match (entries, source) {
        (FeatureEntries::Residual(entry), FeatureSource::Residual { width }) => {
            let port = graph.port(Element::f32(), &[class.rows, width])?;
            let dims = [("M", class.rows), ("O", class.outputs), ("D", width)];
            let out_rows = graph.input_for(entry, "out_rows", &dims)?;
            let features = graph
                .enqueue(
                    entry,
                    &dims,
                    feature_rows::WorkflowArgs {
                        fused: port.tensor().into(),
                        out_rows: out_rows.tensor().into(),
                    },
                )?
                .value;
            (PreparedFeatureInputs::Residual(port), out_rows, features)
        }
        (FeatureEntries::Output(entry), FeatureSource::Output) => {
            let final_rows = final_row_ports(&mut graph, geometry, norm_plan, class)?;
            let (hidden, norm) = (&final_rows.hidden, &final_rows.norm);
            let out_rows = graph.input_for(entry, "out_rows", &dimensions)?;
            let features = graph
                .enqueue::<readout_features_rows::Entry>(
                    entry,
                    &dimensions,
                    readout_features_rows::WorkflowArgs {
                        hidden: (&hidden.tensor().reshape(&[
                            class.rows,
                            InputForm::exit(geometry).parts,
                            geometry.hidden,
                        ]))
                            .into(),
                        norm: norm.tensor().into(),
                        out_rows: out_rows.tensor().into(),
                        epsilon: readout_epsilon(geometry)?.into(),
                    },
                )?
                .value;
            (PreparedFeatureInputs::Output(final_rows), out_rows, features)
        }
        (
            FeatureEntries::Taps {
                rht,
                fusion,
                features,
            },
            FeatureSource::Taps {
                fusion: plan,
                input_basis,
            },
        ) => {
            let [_, width] = plan.shape[..] else {
                return Err("the draft fusion is not a matrix".into());
            };
            let activation = match geometry.activation_dtype {
                magnitude_family_contracts::ActivationDType::F16 => Element::f16(),
                magnitude_family_contracts::ActivationDType::BF16 => Element::bf16(),
            };
            let taps = graph.port(activation, &[class.rows, width])?;
            let rotated_taps = match (input_basis, rht) {
                (Some(basis), Some(rht_entry)) => {
                    let (seed, layer, role) = basis.dense_fwht_args();
                    Some(crate::operators::routed::graph::apply_rht_2d(
                        &mut graph,
                        rht_entry,
                        taps.tensor(),
                        &Dim::from(class.rows),
                        &Dim::from(width),
                        seed.into(),
                        layer.into(),
                        role,
                    )?)
                }
                (None, None) => None,
                _ => return Err("tapped readout fusion rht entries disagree with input basis".into()),
            };
            let fusion_source = rotated_taps.as_ref().unwrap_or_else(|| taps.tensor());
            let weight = graph.weight_port(plan.resident, &plan.shape)?;
            // The fusion's resident second-level scale, or an absent scale.
            let scale_extent = plan.scale_extent();
            let fusion_scale = graph.port(Element::f32(), &[scale_extent])?;
            // Its packing bound (`WeightPlan::bound`), or an absent one.
            let fusion_bound = graph.port(Element::f32(), &[plan.bound])?;
            let fusion_rht = graph.port(Element::i32(), &[0, 0])?;
            let fused = graph
                .enqueue::<project_rows::Entry>(
                    G::pick(fusion, &Dim::from(class.rows)),
                    &[
                        ("M", class.rows),
                        ("G", 1),
                        ("K", width),
                        ("N", geometry.hidden),
                        ("WS", scale_extent),
                        ("WB", plan.bound),
                        ("RHT", 0),
                    ],
                    project_rows::WorkflowArgs {
                        source: fusion_source.into(),
                        weight: weight.tensor().into(),
                        weight_scale: fusion_scale.tensor().into(),
                        weight_bound: fusion_bound.tensor().into(),
                        rht: fusion_rht.tensor().into(),
                    },
                )?
                .value;
            let out_rows = graph.input_for(features, "out_rows", &dimensions)?;
            let conditioning = graph
                .enqueue::<feature_rows::Entry>(
                    features,
                    &dimensions,
                    feature_rows::WorkflowArgs {
                        fused: (&fused).into(),
                        out_rows: out_rows.tensor().into(),
                    },
                )?
                .value;
            (
                PreparedFeatureInputs::Taps(ReadoutTapPorts {
                    taps,
                    fusion: weight,
                    fusion_scale,
                    fusion_bound,
                    fusion_rht,
                }),
                out_rows,
                conditioning,
            )
        }
        _ => return Err("readout feature entries disagree with their source".into()),
    };
    graph.export(&features)?;
    Ok(FeaturePrefix {
        graph,
        inputs,
        out_rows,
        features,
    })
}

/// The head entries of a readout graph, by its head plans; the packed
/// projection's by row range.
enum HeadEntries<'a, G: GraphDraft + 'a> {
    Packed {
        entry: G::Ranged<'a, readout_head_rows::Entry>,
        rht_mode: u64,
    },
    PackedRht {
        features: G::Binding<'a, readout_features_rows::Entry>,
        rht: G::Binding<'a, block_fwht_256::Entry>,
        project: G::Ranged<'a, readout_project_rows::Entry>,
        basis: magnitude_family_contracts::InputBasis,
    },
    Progressive {
        top: G::Binding<'a, readout_top_rows::Entry>,
        refine: G::Binding<'a, readout_refine_rows::Entry>,
        exact: G::Binding<'a, readout_exact_rows::Entry>,
        planes: G::Binding<'a, readout_planes_rows::Entry>,
    },
}

/// A progressive head's projection entries.
pub(crate) struct ProgressiveEntries<'a, G: GraphDraft + 'a> {
    pub top: G::Binding<'a, readout_top_rows::Entry>,
    pub refine: G::Binding<'a, readout_refine_rows::Entry>,
    pub exact: G::Binding<'a, readout_exact_rows::Entry>,
    pub planes: G::Binding<'a, readout_planes_rows::Entry>,
}

/// The planes a progressive projection reads: the radii only when certified.
pub(crate) struct ProgressivePorts<'p> {
    pub depth: ProgressiveCodeDepth,
    pub top: &'p WorkflowTensor,
    pub bit3: &'p WorkflowTensor,
    pub rest: &'p WorkflowTensor,
    pub scales: &'p WorkflowTensor,
    pub radius: Option<&'p WorkflowTensor>,
}

/// The rows a progressive projection projects: `out_rows` picks `projected`
/// of the `rows` hidden rows (normed by `norm`), the first `selected` of
/// which a certified projection selects.
pub(crate) struct ProgressiveRows<'p> {
    pub hidden: &'p WorkflowTensor,
    pub norm: &'p WorkflowTensor,
    pub form: InputForm,
    pub out_rows: &'p WorkflowTensor,
    pub rows: Dim,
    pub projected: Dim,
    pub selected: Dim,
}

/// Feature semantics are independent of the table's owner and representation.
pub(crate) enum ReadoutInput<'p> {
    RawRms {
        hidden: &'p WorkflowTensor,
        norm: &'p WorkflowTensor,
        form: InputForm,
        out_rows: &'p WorkflowTensor,
        epsilon: Argument<f32>,
        rht_mode: u64,
    },
    PreparedFeatures {
        features: &'p WorkflowTensor,
        canonical_rows: Option<&'p WorkflowTensor>,
        rht_mode: u64,
        coarse_mode: u64,
    },
}

/// A vocabulary projection's entries; a packed projection's by the range of
/// the rows it projects.
pub(crate) enum ProjectionEntries<'a, G: GraphDraft + 'a> {
    RawPacked(G::Ranged<'a, readout_head_rows::Entry>),
    PreparedPacked(G::Ranged<'a, readout_project_rows::Entry>),
    Progressive(ProgressiveEntries<'a, G>),
    Qualified {
        packed: Box<ProjectionEntries<'a, G>>,
        progressive: ProgressiveEntries<'a, G>,
    },
}

impl<'a, G: GraphDraft + 'a> ProjectionEntries<'a, G> {
    /// Host-selected row indices are owned upload inputs of the raw recipe
    /// `ports` select: the packed projection's, or the planes' full pass,
    /// even when its scope is stored as planes.
    pub(crate) fn raw_out_rows<D: Clone + Into<Dim>>(
        &self,
        graph: &mut G,
        ports: &ProjectionPorts,
        dimensions: &[(&str, D)],
    ) -> Result<NativePort, GraphError> {
        match (self, ports) {
            (Self::RawPacked(entry), ProjectionPorts::Packed { .. }) => {
                graph.input_for::<readout_head_rows::Entry>(G::first(*entry), "out_rows", dimensions)
            }
            (Self::Qualified { packed, .. }, ProjectionPorts::Packed { .. }) => {
                packed.raw_out_rows(graph, ports, dimensions)
            }
            (
                Self::Qualified { progressive, .. } | Self::Progressive(progressive),
                ProjectionPorts::Progressive { .. },
            ) => graph
                .input_for::<readout_planes_rows::Entry>(progressive.planes, "out_rows", dimensions),
            _ => Err("raw row indices require a raw projection of their representation".into()),
        }
    }

    pub(crate) fn borrowed(&self) -> Self {
        match self {
            Self::RawPacked(entry) => Self::RawPacked(*entry),
            Self::PreparedPacked(entry) => Self::PreparedPacked(*entry),
            Self::Qualified {
                packed,
                progressive,
            } => Self::Qualified {
                packed: Box::new(packed.borrowed()),
                progressive: ProgressiveEntries {
                    top: progressive.top,
                    refine: progressive.refine,
                    exact: progressive.exact,
                    planes: progressive.planes,
                },
            },
            Self::Progressive(entries) => Self::Progressive(ProgressiveEntries {
                top: entries.top,
                refine: entries.refine,
                exact: entries.exact,
                planes: entries.planes,
            }),
        }
    }
}

impl<'a> ProjectionEntries<'a, seismic::NativeGraph> {
    pub(crate) fn prepared(kernels: &'a crate::native::ProjectionKernels) -> Self {
        match kernels {
            crate::native::ProjectionKernels::RawPacked(kernel) => Self::RawPacked(kernel),
            crate::native::ProjectionKernels::PreparedPacked(kernel) => {
                Self::PreparedPacked(kernel)
            }
            crate::native::ProjectionKernels::Qualified {
                packed,
                progressive,
                ..
            } => Self::Qualified {
                packed: Box::new(Self::prepared(packed)),
                progressive: ProgressiveEntries {
                    top: &progressive.top,
                    refine: &progressive.refine,
                    exact: &progressive.exact,
                    planes: &progressive.planes,
                },
            },
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CheckedProjectionEntries {
    RawPacked([(&'static str, Element); 3]),
    PreparedPacked([(&'static str, Element); 2]),
    Qualified {
        packed: Box<CheckedProjectionEntries>,
        normalized: [(&'static str, Element); 2],
        activation: [(&'static str, Element); 1],
    },
}
impl CheckedProjectionEntries {
    pub(crate) fn new(
        head: crate::ReadoutHead,
        norm: Element,
        activation: Element,
        prepared_features: bool,
    ) -> Self {
        match head {
            crate::ReadoutHead::Qualified {
                weight,
                weight_scale,
            } => Self::Qualified {
                packed: Box::new(Self::new(
                    crate::ReadoutHead::Packed {
                        weight,
                        weight_scale,
                    },
                    norm,
                    activation,
                    prepared_features,
                )),
                normalized: [("NW", norm), ("A", activation)],
                activation: [("A", activation)],
            },
            crate::ReadoutHead::Packed { weight, .. } if prepared_features => {
                Self::PreparedPacked([("OW", weight), ("A", activation)])
            }
            crate::ReadoutHead::Packed { weight, .. } => {
                Self::RawPacked([("NW", norm), ("OW", weight), ("A", activation)])
            }
        }
    }
    pub(crate) fn entries<G: crate::programs::graph::draft::ElementBoundDraft>(
        &self,
    ) -> ProjectionEntries<'_, G> {
        match self {
            Self::RawPacked(elements) => ProjectionEntries::RawPacked(G::bind_ranged(&elements[..])),
            Self::PreparedPacked(elements) => ProjectionEntries::PreparedPacked(G::bind_ranged(&elements[..])),
            Self::Qualified {
                packed,
                normalized,
                activation,
            } => ProjectionEntries::Qualified {
                packed: Box::new(packed.entries()),
                progressive: ProgressiveEntries {
                    top: G::bind(&normalized[..]),
                    refine: G::bind(&activation[..]),
                    exact: G::bind(&activation[..]),
                    planes: G::bind(&normalized[..]),
                },
            },
        }
    }
}

pub(crate) struct ShortlistEntries<'a, G: GraphDraft + 'a> {
    pub coarse: G::Ranged<'a, readout_project_rows::Entry>,
    pub selection: G::Binding<'a, magnitude_kernels::draft_top_k::Entry>,
    pub rows: G::Binding<'a, magnitude_kernels::shortlist_token_rows::Entry>,
    pub compact_select: G::Binding<'a, magnitude_kernels::select_compact_rows::Entry>,
    pub placement: G::Binding<'a, magnitude_kernels::place_logits_rows::Entry>,
}

impl<'a> ShortlistEntries<'a, seismic::NativeGraph> {
    pub(crate) fn prepared(kernels: &'a crate::native::ShortlistReadoutKernels) -> Self {
        Self {
            coarse: &kernels.coarse,
            selection: &kernels.selection,
            rows: &kernels.rows,
            compact_select: &kernels.compact_select,
            placement: &kernels.placement,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct CheckedShortlistEntries {
    coarse: [(&'static str, Element); 2],
    fixed: [(&'static str, Element); 0],
}

impl CheckedShortlistEntries {
    pub(crate) fn new(shortlist: crate::DraftShortlist, activation: Element) -> Self {
        Self {
            coarse: [("OW", shortlist.coarse_element()), ("A", activation)],
            fixed: [],
        }
    }

    pub(crate) fn entries<G: ElementBoundDraft>(&self) -> ShortlistEntries<'_, G> {
        ShortlistEntries {
            coarse: G::bind_ranged(&self.coarse[..]),
            selection: G::bind(&self.fixed[..]),
            rows: G::bind(&self.fixed[..]),
            compact_select: G::bind(&self.fixed[..]),
            placement: G::bind(&self.fixed[..]),
        }
    }
}

/// A projection's extents: `projected` of `rows` hidden rows of width
/// `hidden`, the first `selected` of which a certified projection selects,
/// onto `columns` of a `vocabulary`-row table.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct ProjectionGeometry<D = Dim> {
    pub rows: D,
    pub projected: D,
    pub selected: D,
    pub vocabulary: D,
    pub hidden: D,
    pub columns: D,
}

impl<D> Numbers<D> for ProjectionGeometry<D> {
    type Of<E> = ProjectionGeometry<E>;
    fn map<E>(self, f: &mut impl FnMut(D) -> E) -> ProjectionGeometry<E> {
        ProjectionGeometry {
            rows: f(self.rows),
            projected: f(self.projected),
            selected: f(self.selected),
            vocabulary: f(self.vocabulary),
            hidden: f(self.hidden),
            columns: f(self.columns),
        }
    }
}

/// A vocabulary projection's logits, and a certified projection's own
/// selection inputs and whole-vocabulary view.
pub(crate) struct Readout {
    /// The projected rows' logits: exact, or a certified projection's exact
    /// logits at its survivors and −inf elsewhere.
    pub logits: WorkflowTensor,
    pub certified: Option<CertifiedReadout>,
}

pub(crate) struct CertifiedReadout {
    /// The sampler inputs its levels read, score divisors included.
    pub selecting: SelectionInputs,
    /// Its first level's logits of every vocabulary row, each within its
    /// radius of the exact logit: the only logits of the whole vocabulary a
    /// certified projection computes.
    pub view: WorkflowTensor,
}

/// One authority for normalization, canonical token mapping, coefficient
/// scaling, capping, and physical vocabulary projection. Proposal policies
/// consume the result; they do not own a private projection recipe.
#[allow(clippy::too_many_arguments)]
pub(crate) fn project_readout<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: ProjectionEntries<'a, G>,
    ports: &ProjectionPorts,
    input: ReadoutInput<'_>,
    geometry: ProjectionGeometry,
    softcap: Argument<f32>,
    sampler: Option<G::Binding<'a, sample_rows::Entry>>,
    constants: &mut Vec<crate::programs::native_constants::GraphConstant>,
) -> Result<Readout, GraphError> {
    if let ProjectionEntries::Qualified {
        packed,
        progressive,
    } = entries
    {
        let chosen = match ports {
            ProjectionPorts::Packed { .. } => *packed,
            ProjectionPorts::Progressive { .. } => ProjectionEntries::Progressive(progressive),
        };
        return project_readout(
            graph, chosen, ports, input, geometry, softcap, sampler, constants,
        );
    }

    match (input, entries, ports) {
        (ReadoutInput::RawRms { hidden, norm, form, out_rows, epsilon, rht_mode }, ProjectionEntries::RawPacked(entry),
            ProjectionPorts::Packed { weight, scale, scale_extent }) => {
            if !geometry.columns.equals(&geometry.vocabulary) { return Err("raw packed full projection columns disagree with its table".into()); }
            let [parts, normalized] = form.dimensions(geometry.hidden.clone());
            // A projection's kernel is the range of the rows it projects.
            let entry = G::pick(entry, &geometry.projected);
            let rht_constant = crate::programs::native_constants::GraphConstant::i32(graph, &[])?;
            let rht = rht_constant.port().tensor().reshape(&[Dim::from(0u64), Dim::from(rht_mode)]);
            constants.push(rht_constant);
            let dims = [("M", geometry.rows), ("O", geometry.projected), ("V", geometry.vocabulary),
                ("D", geometry.hidden), parts, normalized, ("WS", scale_extent.clone()),
                ("RHT", Dim::from(rht_mode))];
            Ok(Readout { logits: graph.enqueue(entry, &dims, readout_head_rows::WorkflowArgs {
                hidden: hidden.into(), norm: norm.into(), weight: weight.tensor().into(),
                out_rows: out_rows.into(), weight_scale: scale.tensor().into(), epsilon, softcap,
                rht: (&rht).into(),
            })?.value, certified: None })
        }
        (ReadoutInput::PreparedFeatures { features, canonical_rows, rht_mode, coarse_mode }, ProjectionEntries::PreparedPacked(entry),
            ProjectionPorts::Packed { weight, scale, scale_extent }) => {
            let entry = G::pick(entry, &geometry.projected);
            let operands = [geometry.projected.clone(), Dim::from(u64::from(canonical_rows.is_some())), geometry.columns.clone()];
            let empty = if canonical_rows.is_none() {
                let constant = crate::programs::native_constants::GraphConstant::i32(graph, &[])?;
                let rows = constant.port().tensor().reshape(&operands);
                constants.push(constant); Some(rows)
            } else { None };
            let rht_constant = crate::programs::native_constants::GraphConstant::i32(graph, &[])?;
            let rht = rht_constant.port().tensor().reshape(&[Dim::from(0u64), Dim::from(rht_mode)]);
            constants.push(rht_constant);
            let coarse_constant = crate::programs::native_constants::GraphConstant::i32(graph, &[])?;
            let coarse = coarse_constant.port().tensor().reshape(&[Dim::from(0u64), Dim::from(coarse_mode)]);
            constants.push(coarse_constant);
            let indexed = canonical_rows.map(|rows| rows.reshape(&operands));
            let [projected, indexes, columns] = operands;
            let dims = [("O", projected), ("V", geometry.vocabulary), ("D", geometry.hidden),
                ("S", columns), ("I", indexes), ("WS", scale_extent.clone()),
                ("RHT", Dim::from(rht_mode)), ("COARSE", Dim::from(coarse_mode))];
            let token_rows = match indexed.as_ref() { Some(rows) => rows.into(),
                None => empty.as_ref().expect("implicit canonical rows own an empty operand").into() };
            Ok(Readout { logits: graph.enqueue(entry, &dims, readout_project_rows::WorkflowArgs {
                features: features.into(), weight: weight.tensor().into(), token_rows,
                weight_scale: scale.tensor().into(), softcap,
                rht: (&rht).into(),
                coarse: (&coarse).into(),
            })?.value, certified: None })
        }
        (ReadoutInput::RawRms { hidden, norm, form, out_rows, epsilon, .. }, ProjectionEntries::Progressive(entries),
            ProjectionPorts::Progressive { depth, planes }) => {
            if !geometry.columns.equals(&geometry.vocabulary) { return Err("progressive full projection columns disagree with its table".into()); }
            let plane = |requested| planes.iter().find(|(kind, _)| *kind == requested).map(|(_, port)| port.tensor());
            let missing = || "progressive projection plane is absent".to_owned();
            progressive_projection(graph, entries, sampler.ok_or("progressive projection requires selection score authority")?,
                ProgressivePorts { depth: *depth,
                    top: plane(ProgressivePlane::Top).ok_or_else(missing)?,
                    bit3: plane(ProgressivePlane::Next).ok_or_else(missing)?,
                    rest: plane(ProgressivePlane::Rest).ok_or_else(missing)?,
                    scales: plane(ProgressivePlane::Scales).ok_or_else(missing)?,
                    radius: plane(ProgressivePlane::Radius) },
                ProgressiveRows { hidden, norm, form, out_rows, rows: geometry.rows, projected: geometry.projected, selected: geometry.selected },
                (geometry.vocabulary, geometry.hidden), epsilon, softcap)
        }
        _ => Err("readout feature semantics, physical representation, and projection capability disagree".into()),
    }
}

pub(crate) fn top_candidates<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: G::Binding<'a, magnitude_kernels::draft_top_k::Entry>,
    logits: &WorkflowTensor,
    (rows, vocabulary, count): (&Dim, &Dim, &Dim),
) -> Result<WorkflowTensorView, GraphError> {
    let dimensions = [("M", rows.clone()), ("V", vocabulary.clone()), ("K", count.clone())];
    let mut candidates = graph.local_for(entry, "candidates", &dimensions)?;
    let mut unary = graph.local_for(entry, "unary", &dimensions)?;
    graph.enqueue::<magnitude_kernels::draft_top_k::Entry>(
        entry,
        &dimensions,
        magnitude_kernels::draft_top_k::WorkflowArgs {
            logits: logits.into(),
            candidates: candidates.tensor_mut().into(),
            unary: unary.tensor_mut().into(),
        },
    )?;
    Ok(candidates.tensor().reshape(&[rows.clone(), count.clone(), Dim::from(2)]))
}

pub(crate) fn place_logits<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: G::Binding<'a, magnitude_kernels::place_logits_rows::Entry>,
    (scores, token_rows): (&WorkflowTensor, &WorkflowTensor),
    (rows, vocabulary, columns): (&Dim, &Dim, &Dim),
) -> Result<WorkflowTensor, GraphError> {
    let dimensions = [("M", rows.clone()), ("V", vocabulary.clone()), ("S", columns.clone())];
    let mut logits = graph.local_for(entry, "logits", &dimensions)?;
    graph.enqueue::<magnitude_kernels::place_logits_rows::Entry>(
        entry,
        &dimensions,
        magnitude_kernels::place_logits_rows::WorkflowArgs {
            scores: scores.into(),
            token_rows: token_rows.into(),
            logits: logits.tensor_mut().into(),
        },
    )?;
    Ok(logits.tensor().clone())
}

pub(crate) struct Shortlisted {
    scores: WorkflowTensor,
    token_rows: WorkflowTensor,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn shortlist_readout<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: &ShortlistEntries<'a, G>,
    exact: ProjectionEntries<'a, G>,
    (ports, exact_ports): (&ShortlistPorts, &ProjectionPorts),
    (features, rht_mode): (&WorkflowTensor, u64),
    geometry: ProjectionGeometry,
    softcap: Argument<f32>,
    constants: &mut Vec<crate::programs::native_constants::GraphConstant>,
) -> Result<Shortlisted, GraphError> {
    let rows = geometry.projected.clone();
    let count = Dim::from(crate::shortlist::SHORTLIST_K);
    let coarse = project_readout(
        graph,
        ProjectionEntries::PreparedPacked(entries.coarse),
        &ports.coarse,
        ReadoutInput::PreparedFeatures {
            features,
            canonical_rows: None,
            rht_mode,
            coarse_mode: ports.coarse_mode,
        },
        geometry.clone(),
        Argument::from(0.0),
        None,
        constants,
    )?
    .logits;
    let candidates = top_candidates(graph, entries.selection, &coarse, (&rows, &geometry.vocabulary, &count))?;
    let token_rows = graph
        .enqueue::<magnitude_kernels::shortlist_token_rows::Entry>(
            entries.rows,
            &[("M", rows), ("K", count.clone())],
            magnitude_kernels::shortlist_token_rows::WorkflowArgs { selected: (&candidates).into() },
        )?
        .value;
    let scores = project_readout(
        graph,
        exact,
        exact_ports,
        ReadoutInput::PreparedFeatures {
            features,
            canonical_rows: Some(&token_rows),
            rht_mode,
            coarse_mode: 0,
        },
        ProjectionGeometry { columns: count, ..geometry },
        softcap,
        None,
        constants,
    )?
    .logits;
    Ok(Shortlisted { scores, token_rows })
}

impl Shortlisted {
    pub(crate) fn select<'a, G: GraphDraft + 'a>(
        &self,
        graph: &mut G,
        entries: &ShortlistEntries<'a, G>,
        (rows, vocabulary): (&Dim, &Dim),
        inputs: SelectionInputs,
        result: WorkflowTensorMut<'_>,
        confidence: Option<WorkflowTensorMut<'_>>,
    ) -> Result<SelectionPorts, GraphError> {
        let dimensions = [
            ("M", rows.clone()),
            ("W", (vocabulary + 31u64) / 32u64),
            ("S", Dim::from(crate::shortlist::SHORTLIST_K)),
        ];
        let mut unread;
        let confidence = match confidence {
            Some(confidence) => confidence,
            None => {
                unread = graph.local_for(entries.compact_select, "confidence", &dimensions)?;
                unread.tensor_mut().into()
            }
        };
        graph.enqueue::<magnitude_kernels::select_compact_rows::Entry>(
            entries.compact_select,
            &dimensions,
            magnitude_kernels::select_compact_rows::WorkflowArgs {
                scores: (&self.scores).into(),
                token_rows: (&self.token_rows).into(),
                mask: inputs.mask.tensor().into(),
                constrained: inputs.constrained.tensor().into(),
                draws: inputs.draws.tensor().into(),
                result,
                confidence,
            },
        )?;
        Ok(SelectionPorts {
            shaping: None,
            constrained: inputs.constrained,
            mask: inputs.mask,
            draws: inputs.draws,
            temperature: inputs.temperature,
        })
    }

    pub(crate) fn place<'a, G: GraphDraft + 'a>(
        &self,
        graph: &mut G,
        entries: &ShortlistEntries<'a, G>,
        (rows, vocabulary): (&Dim, &Dim),
    ) -> Result<WorkflowTensor, GraphError> {
        let columns = Dim::from(crate::shortlist::SHORTLIST_K);
        place_logits(graph, entries.placement, (&self.scores, &self.token_rows), (rows, vocabulary, &columns))
    }
}

/// The projection of `rows` onto a progressive head of `[vocabulary,
/// hidden]`: with the radii, a certified selection's three levels (logits
/// exact at its survivors, -inf elsewhere), the sampler inputs they read,
/// score divisors included, and the first level's view; otherwise the full
/// exact pass.
pub(crate) fn progressive_projection<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: ProgressiveEntries<'a, G>,
    sampler: G::Binding<'a, sample_rows::Entry>,
    planes: ProgressivePorts<'_>,
    rows: ProgressiveRows<'_>,
    (vocabulary, hidden): (Dim, Dim),
    epsilon: Argument<f32>,
    softcap: Argument<f32>,
) -> Result<Readout, GraphError> {
    let [parts, normalized] = rows.form.dimensions(hidden.clone());
    // The entries read the rows as their `[M, PT, D]` parts.
    let partials = rows.hidden.reshape(&[rows.rows.clone(), Dim::from(rows.form.parts), hidden.clone()]);
    let depth = Dim::from(u64::from(planes.depth.rest_planes()));
    let dimensions = [
        ("M", rows.rows),
        ("O", rows.projected.clone()),
        ("V", vocabulary.clone()),
        ("D", hidden.clone()),
        parts,
        normalized,
        ("P", depth.clone()),
    ];
    let Some(radius) = planes.radius else {
        let logits = graph
            .enqueue::<readout_planes_rows::Entry>(
                entries.planes,
                &dimensions,
                readout_planes_rows::WorkflowArgs {
                    softcap,
                    hidden: (&partials).into(),
                    norm: rows.norm.into(),
                    top: planes.top.into(),
                    bit3: planes.bit3.into(),
                    rest: planes.rest.into(),
                    scales: planes.scales.into(),
                    out_rows: rows.out_rows.into(),
                    epsilon,
                },
            )?
            .value;
        return Ok(Readout {
            logits,
            certified: None,
        });
    };
    let selecting = SelectionInputs {
        temperature: Some(graph.input_for(entries.top, "temperature", &dimensions)?),
        ..selection_inputs(graph, sampler, &rows.selected, &vocabulary)?
    };
    let (draws, temperature, mask, constrained) = (
        selecting.draws.tensor(),
        selecting
            .temperature
            .as_ref()
            .expect("a certified projection scores by temperature")
            .tensor(),
        selecting.mask.tensor(),
        selecting.constrained.tensor(),
    );
    let first = graph.enqueue::<readout_top_rows::Entry>(
        entries.top,
        &dimensions,
        readout_top_rows::WorkflowArgs {
            softcap,
            hidden: (&partials).into(),
            norm: rows.norm.into(),
            top: planes.top.into(),
            bit3: planes.bit3.into(),
            rest: planes.rest.into(),
            scales: planes.scales.into(),
            radius: radius.into(),
            out_rows: rows.out_rows.into(),
            draws: draws.into(),
            temperature: temperature.into(),
            mask: mask.into(),
            constrained: constrained.into(),
            epsilon,
        },
    )?;
    let levels = [
        ("O", rows.projected),
        ("V", vocabulary),
        ("D", hidden),
        ("P", depth),
    ];
    let second = graph.enqueue::<readout_refine_rows::Entry>(
        entries.refine,
        &levels,
        readout_refine_rows::WorkflowArgs {
            softcap,
            features: (&first.r2).into(),
            top: planes.top.into(),
            bit3: planes.bit3.into(),
            rest: planes.rest.into(),
            scales: planes.scales.into(),
            radius: radius.into(),
            coarse: (&first.r0).into(),
            floor: (&first.r1).into(),
            length: (&first.r3).into(),
            draws: draws.into(),
            temperature: temperature.into(),
            mask: mask.into(),
            constrained: constrained.into(),
        },
    )?;
    let logits = graph
        .enqueue::<readout_exact_rows::Entry>(
            entries.exact,
            &levels,
            readout_exact_rows::WorkflowArgs {
                softcap,
                features: (&first.r2).into(),
                top: planes.top.into(),
                bit3: planes.bit3.into(),
                rest: planes.rest.into(),
                scales: planes.scales.into(),
                radius: radius.into(),
                fine: (&second.r0).into(),
                floor: (&second.r1).into(),
                length: (&first.r3).into(),
                draws: draws.into(),
                temperature: temperature.into(),
                mask: mask.into(),
                constrained: constrained.into(),
            },
        )?
        .value;
    Ok(Readout {
        logits,
        certified: Some(CertifiedReadout {
            selecting,
            view: first.r0,
        }),
    })
}

/// A projecting readout's head and selection suffix.
struct Projected<G> {
    graph: G,
    projection: PreparedProjection,
}

/// The projection of the class's projected rows (the head as placed, or a
/// certified class's levels over the progressive planes), then its
/// selection. The logits are exported only by a diagnostic load (`export`);
/// otherwise they are a graph local its selection consumes (and shaping
/// rewrites in place).
#[allow(clippy::too_many_arguments)]
fn head_topology<'a, G: GraphDraft + 'a>(
    mut graph: G,
    entries: HeadEntries<'a, G>,
    (shape, sampler): (
        G::Binding<'a, shape_rows::Entry>,
        G::Binding<'a, sample_rows::Entry>,
    ),
    token_copy: Option<G::Binding<'a, selection_notice::Entry>>,
    geometry: &Decoder,
    (plans, weights): (StoredHead, &(impl PlannedWeights + ?Sized)),
    class: ReadoutClass,
    export: bool,
    final_rows: FinalRowPorts,
) -> Result<Projected<G>, GraphError> {
    let (hidden, norm) = (&final_rows.hidden, &final_rows.norm);
    let epsilon = Argument::from(readout_epsilon(geometry)?);
    let vocabulary = Dim::from(geometry.active_vocabulary());
    let width = Dim::from(geometry.hidden);
    let (rows_dim, projected, selected) = (
        Dim::from(class.rows),
        Dim::from(class.projected),
        Dim::from(class.selected),
    );
    let form = InputForm::exit(geometry);
    let [parts, normalized] = form.dimensions(width.clone());
    let mut dimensions = vec![
        ("M", rows_dim.clone()),
        ("O", projected.clone()),
        ("V", vocabulary.clone()),
        ("D", width.clone()),
        parts,
        normalized,
    ];
    if let Some(depth) = plans.depth() {
        dimensions.push(("P", Dim::from(u64::from(depth.rest_planes()))));
    }
    let certified = matches!(
        class.kind,
        ReadoutKind::Selection {
            certified: true,
            ..
        }
    );
    let head = plans.ports(&mut graph, certified, &mut PlannedPorts(weights))?;
    let mut constants = Vec::new();
    let (rows, Readout { logits, certified }) = match (entries, &head) {
        (
            HeadEntries::Packed { entry, rht_mode },
            ProjectionPorts::Packed { scale_extent, .. },
        ) if !certified => {
            dimensions.push(("WS", scale_extent.clone()));
            dimensions.push(("RHT", Dim::from(rht_mode)));
            let rows = graph.input_for(G::first(entry), "out_rows", &dimensions)?;
            let readout = project_readout(
                &mut graph,
                ProjectionEntries::RawPacked(entry),
                &head,
                ReadoutInput::RawRms {
                    hidden: hidden.tensor(),
                    norm: norm.tensor(),
                    form,
                    out_rows: rows.tensor(),
                    epsilon,
                    rht_mode,
                },
                ProjectionGeometry {
                    rows: rows_dim,
                    projected,
                    selected: selected.clone(),
                    vocabulary: vocabulary.clone(),
                    hidden: width,
                    columns: vocabulary.clone(),
                },
                readout_softcap(geometry).into(),
                Some(sampler),
                &mut constants,
            )?;
            (rows, readout)
        }
        (
            HeadEntries::PackedRht {
                features: feat_entry,
                rht: rht_entry,
                project,
                basis,
            },
            ProjectionPorts::Packed { .. },
        ) if !certified => {
            let hidden_3d = hidden.tensor().reshape(&[
                rows_dim.clone(),
                parts.1.clone(),
                width.clone(),
            ]);
            let feat_dims = [
                ("M", rows_dim.clone()),
                ("O", projected.clone()),
                ("D", width.clone()),
                parts,
                normalized,
            ];
            let rows = graph.input_for(feat_entry, "out_rows", &feat_dims)?;
            let feat = graph
                .enqueue::<readout_features_rows::Entry>(
                    feat_entry,
                    &feat_dims,
                    readout_features_rows::WorkflowArgs {
                        hidden: (&hidden_3d).into(),
                        norm: norm.tensor().into(),
                        out_rows: rows.tensor().into(),
                        epsilon,
                    },
                )?
                .value;
            let (seed, layer, role) = basis.dense_fwht_args();
            let feat_rot = crate::operators::routed::graph::apply_rht_2d(
                &mut graph,
                rht_entry,
                &feat,
                &projected,
                &width,
                seed.into(),
                layer.into(),
                role,
            )?;
            let readout = project_readout(
                &mut graph,
                ProjectionEntries::PreparedPacked(project),
                &head,
                ReadoutInput::PreparedFeatures {
                    features: &feat_rot,
                    canonical_rows: None,
                    rht_mode: 0,
                    coarse_mode: 0,
                },
                ProjectionGeometry {
                    rows: rows_dim,
                    projected,
                    selected: selected.clone(),
                    vocabulary: vocabulary.clone(),
                    hidden: width,
                    columns: vocabulary.clone(),
                },
                readout_softcap(geometry).into(),
                Some(sampler),
                &mut constants,
            )?;
            (rows, readout)
        }
        (
            HeadEntries::Progressive {
                top,
                refine,
                exact,
                planes,
            },
            ProjectionPorts::Progressive { .. },
        ) => {
            let rows = if certified {
                graph.input_for(top, "out_rows", &dimensions)?
            } else {
                graph.input_for(planes, "out_rows", &dimensions)?
            };
            let readout = project_readout(
                &mut graph,
                ProjectionEntries::Progressive(ProgressiveEntries {
                    top,
                    refine,
                    exact,
                    planes,
                }),
                &head,
                ReadoutInput::RawRms {
                    hidden: hidden.tensor(),
                    norm: norm.tensor(),
                    form,
                    out_rows: rows.tensor(),
                    epsilon,
                    rht_mode: 0,
                },
                ProjectionGeometry {
                    rows: rows_dim,
                    projected,
                    selected: selected.clone(),
                    vocabulary: vocabulary.clone(),
                    hidden: width,
                    columns: vocabulary.clone(),
                },
                readout_softcap(geometry).into(),
                Some(sampler),
                &mut constants,
            )?;
            (rows, readout)
        }
        _ => return Err("readout head entries disagree with the physical projection".into()),
    };
    let empty_i32_ports: Vec<NativePort> =
        constants.into_iter().map(|c| c.port().clone()).collect();
    if export {
        graph.export(&logits)?;
    }
    let exported = export.then(|| logits.clone());
    let ReadoutKind::Selection { shaped, .. } = class.kind else {
        return Ok(Projected {
            graph,
            projection: PreparedProjection {
                final_rows,
                head,
                logit_rows: rows,
                logits: exported,
                selection: None,
                empty_i32_ports,
            },
        });
    };
    let inputs = match certified {
        Some(certified) => certified.selecting,
        None => selection_inputs(&mut graph, sampler, &selected, &vocabulary)?,
    };
    let mut result = graph.local_for(
        sampler,
        "result",
        &[("M", selected.clone()), ("V", vocabulary.clone())],
    )?;
    let mut leading = logits.slice_leading(0, &selected);
    let ports = sample(
        &mut graph,
        shape,
        sampler,
        &vocabulary,
        &mut leading,
        &selected,
        shaped,
        inputs,
        result.tensor_mut().into(),
    )?;
    // The step's token rows, copied out of the bound rows so they are held
    // as long as the selection is.
    let token_rows = match token_copy {
        None => None,
        Some(entry) => {
            let rows = Dim::from(class.rows);
            let tokens = graph.port(Element::i32(), &[class.rows, 2])?;
            let mut copied = graph.local_for(entry, "notice", &[("M", &rows)])?;
            graph.enqueue::<selection_notice::Entry>(
                entry,
                &[("M", &rows)],
                selection_notice::WorkflowArgs { selection: tokens.tensor().into(), notice: copied.tensor_mut().into() },
            )?;
            graph.export(copied.tensor())?;
            Some(TokenRowPorts { tokens, rows: copied.tensor().clone() })
        }
    };
    graph.export(result.tensor())?;
    let selected = result.tensor().clone();
    Ok(Projected {
        graph,
        projection: PreparedProjection {
            final_rows,
            head,
            logit_rows: rows,
            logits: exported,
            selection: Some(PreparedSelection {
                ports,
                selected,
                token_rows,
            }),
            empty_i32_ports,
        },
    })
}

/// The epsilon of the decoder's final normalization, which the readout
/// entries fuse, and the decoder's one epsilon (`operators::admit`).
pub(crate) fn readout_epsilon(geometry: &Decoder) -> Result<f32, String> {
    match &geometry.exit.norm {
        ExitNorm::Rms(norm) => Ok(norm.epsilon as f32),
        ExitNorm::BlockAttention { norm, .. } => Ok(norm.epsilon as f32),
        // A low-rank exit site mixes the streams in the last block with its
        // norm, and the readout sums its partials and normalizes nothing; a
        // Sinkhorn exit's collapse the readout normalizes by the exit norm.
        ExitNorm::HyperConnectionHead(exit) => crate::operators::ExitMix::of(exit)
            .map(|exit| exit.epsilon() as f32)
            .map_err(|error| error.to_string()),
        _ => Err("readout requires an RMS final normalization".into()),
    }
}

/// The head entries' `softcap` scalar: the exit softcap, 0 for none (the
/// entries' contract).
pub(crate) fn readout_softcap(geometry: &Decoder) -> f32 {
    geometry.exit.softcap.map_or(0.0, |cap| cap as f32)
}

#[cfg(test)]
fn checked_readout_class_storage<W: PlannedWeights + ?Sized>(
    backend: BackendName,
    geometry: &Decoder,
    norm_plan: Option<&crate::WeightPlan>,
    head: (HeadPlans<'_>, &W),
    class: ReadoutClass,
    export: bool,
) -> Result<NativeGraphStorageBytes, GraphError> {
    Ok(checked_readout_class_draft(
        NativeGraphMetadata::new(backend),
        geometry,
        norm_plan,
        head,
        FeatureSource::Output,
        class,
        ReadoutExports { logits: export, token_rows: false },
    )?
    .seal()?)
}

fn checked_feature_prefix<G: ElementBoundDraft>(
    graph: G,
    geometry: &Decoder,
    norm_plan: Option<&crate::WeightPlan>,
    source: FeatureSource<'_>,
    class: ReadoutClass,
) -> Result<FeaturePrefix<G>, GraphError> {
    let activation = match geometry.activation_dtype {
        magnitude_family_contracts::ActivationDType::F16 => Element::f16(),
        magnitude_family_contracts::ActivationDType::BF16 => Element::bf16(),
    };
    let norm = norm_element(norm_plan);
    let feature_elements = [("NW", norm), ("A", activation)];
    let fusion_elements = match source {
        FeatureSource::Output | FeatureSource::Residual { .. } => Vec::new(),
        FeatureSource::Taps { fusion, .. } => vec![
            ("A", activation),
            ("W", fusion.resident),
            ("Y", Element::f32()),
        ],
    };
    let tap_feature_elements = [("A", activation)];
    let residual_elements = [("A", Element::f32())];
    let entries = match source {
        FeatureSource::Residual { .. } => FeatureEntries::Residual(G::bind(&residual_elements[..])),
        FeatureSource::Output => FeatureEntries::Output(G::bind(&feature_elements[..])),
        FeatureSource::Taps { input_basis, .. } => FeatureEntries::Taps {
            rht: input_basis.map(|_| G::bind(&tap_feature_elements[..])),
            fusion: G::bind_ranged(&fusion_elements[..]),
            features: G::bind(&tap_feature_elements[..]),
        },
    };
    feature_topology(graph, entries, geometry, norm_plan, source, class)
}

fn checked_readout_class_draft<G: ElementBoundDraft, W: PlannedWeights + ?Sized>(
    graph: G,
    geometry: &Decoder,
    norm_plan: Option<&crate::WeightPlan>,
    (head, weights): (HeadPlans<'_>, &W),
    source: FeatureSource<'_>,
    class: ReadoutClass,
    ReadoutExports { logits: export, token_rows }: ReadoutExports,
) -> Result<G, GraphError> {
    let mut prefix = checked_feature_prefix(graph, geometry, norm_plan, source, class)?;
    if class.kind == ReadoutKind::Features {
        return Ok(prefix.graph);
    }
    let final_rows = match prefix.inputs {
        PreparedFeatureInputs::Output(rows) => rows,
        PreparedFeatureInputs::Residual(_) | PreparedFeatureInputs::Taps(_) => {
            final_row_ports(&mut prefix.graph, geometry, norm_plan, class)?
        }
    };
    let activation = match geometry.activation_dtype {
        magnitude_family_contracts::ActivationDType::F16 => Element::f16(),
        magnitude_family_contracts::ActivationDType::BF16 => Element::bf16(),
    };
    let norm = norm_element(norm_plan);
    let head = head.selected();
    let packed_elements = match head {
        StoredHead::Packed { weight, .. } => vec![("NW", norm), ("OW", weight), ("A", activation)],
        StoredHead::Progressive { .. } => Vec::new(),
    };
    let prepared_elements = match head {
        StoredHead::Packed { weight, .. } => vec![("OW", weight), ("A", activation)],
        StoredHead::Progressive { .. } => Vec::new(),
    };
    let normed_elements = [("NW", norm), ("A", activation)];
    let level_elements = [("A", activation)];
    let entries = match head {
        StoredHead::Packed { weight, .. } => {
            let rht_basis = geometry.input_basis.filter(|_| weight.is_trellis());
            if let Some(mode) = rht_basis.and_then(|b| b.static_rht_mode()) {
                HeadEntries::Packed {
                    entry: G::bind_ranged(&packed_elements[..]),
                    rht_mode: mode,
                }
            } else if let Some(basis) = rht_basis {
                HeadEntries::PackedRht {
                    features: G::bind(&normed_elements[..]),
                    rht: G::bind(&level_elements[..]),
                    project: G::bind_ranged(&prepared_elements[..]),
                    basis,
                }
            } else {
                HeadEntries::Packed {
                    entry: G::bind_ranged(&packed_elements[..]),
                    rht_mode: 0,
                }
            }
        }
        StoredHead::Progressive { .. } => HeadEntries::Progressive {
            top: G::bind(&normed_elements[..]),
            refine: G::bind(&level_elements[..]),
            exact: G::bind(&level_elements[..]),
            planes: G::bind(&normed_elements[..]),
        },
    };
    let sample_elements: [(&str, Element); 0] = [];
    Ok(head_topology(
        prefix.graph,
        entries,
        (G::bind(&sample_elements[..]), G::bind(&sample_elements[..])),
        token_rows.then(|| G::bind(&sample_elements[..])),
        geometry,
        (head, weights),
        class,
        export,
        final_rows,
    )?
    .graph)
}

#[cfg(test)]
pub(crate) fn checked_projected_graph_storage(
    backend: BackendName,
    geometry: &Decoder,
    norm_plan: Option<&crate::WeightPlan>,
    load: &ModelLoadPlan,
    rows: u64,
    outputs: u64,
    projected: u64,
) -> Result<NativeGraphStorageBytes, GraphError> {
    checked_readout_class_storage(
        backend,
        geometry,
        norm_plan,
        (HeadPlans::of(load, WeightScope::Target)?, load),
        ReadoutClass {
            rows,
            outputs,
            projected,
            selected: 0,
            kind: ReadoutKind::Logits,
        },
        true,
    )
}

#[cfg(test)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn checked_selection_graph_storage(
    backend: BackendName,
    geometry: &Decoder,
    norm_plan: Option<&crate::WeightPlan>,
    load: &ModelLoadPlan,
    rows: u64,
    outputs: u64,
    selected: u64,
    shaped: bool,
) -> Result<NativeGraphStorageBytes, GraphError> {
    checked_readout_class_storage(
        backend,
        geometry,
        norm_plan,
        (HeadPlans::of(load, WeightScope::Target)?, load),
        ReadoutClass {
            rows,
            outputs,
            projected: selected,
            selected,
            kind: ReadoutKind::Selection {
                shaped,
                certified: false,
            },
        },
        false,
    )
}

#[cfg(test)]
pub(crate) fn checked_readout_family_storage(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &Decoder,
    limits: ResourceLimits,
) -> Result<NativeGraphStorageBytes, GraphError> {
    let (family, _) = checked_readout_storage(backend, load, geometry, limits)?;
    Ok(family)
}

/// The readout family's storage ([`checked_readout_family_storage`]) and
/// what its graphs hold ([`readout_graphs`]): what a load commits of its
/// readout. A prompt chunk's family is charged by the class a group claims
/// as it opens, from the pools themselves, never here.
#[cfg(test)]
pub(crate) fn checked_readout_storage(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &Decoder,
    limits: ResourceLimits,
) -> Result<(NativeGraphStorageBytes, LaunchGraphs), GraphError> {
    let (storage, graphs, _) = checked_readout_storage_with_census(backend, load, geometry, limits)?;
    Ok((storage, graphs))
}

pub(crate) fn checked_readout_storage_with_census(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &Decoder,
    limits: ResourceLimits,
) -> Result<(NativeGraphStorageBytes, LaunchGraphs, super::sizing::ReadoutSizingCensus), GraphError> {
    let norm = target_readout_norm(load, geometry)?;
    let head = HeadPlans::for_recipe(load, WeightScope::Target, WeightScope::Target, false)?;
    let (regimes, classes, _) = load_readout_sizing_regimes(backend, load, geometry, norm, head, limits)?;
    summarize_readout_regimes(&regimes, &classes, limits)
}

/// Certify `load`'s readout family alongside its drafter-free target readout
/// family (`FeatureSource::Output`, `token_rows: false`) in one pass, reusing
/// any un-fused regimes already certified for `load`.
#[allow(clippy::type_complexity)]
pub(crate) fn checked_readout_storage_with_undrafted(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &Decoder,
    limits: ResourceLimits,
) -> Result<
    (
        (NativeGraphStorageBytes, LaunchGraphs, super::sizing::ReadoutSizingCensus),
        (NativeGraphStorageBytes, LaunchGraphs, super::sizing::ReadoutSizingCensus),
    ),
    GraphError,
> {
    let norm = target_readout_norm(load, geometry)?;
    let head = HeadPlans::for_recipe(load, WeightScope::Target, WeightScope::Target, false)?;
    let qualified = qualified_readout_classes(limits, head)?;
    let (mut regimes, mut classes): (BTreeMap<SourcedRegime, SizingOutline>, Vec<_>) =
        (BTreeMap::new(), Vec::new());
    for source in readout_sources(load) {
        let source_classes = source.classes(qualified.clone());
        let (certified, _) = certify_readout_sizing_regimes(
            backend,
            geometry,
            norm,
            (head, load),
            source,
            &source_classes,
            limits,
        )?;
        regimes.extend(
            certified
                .into_iter()
                .map(|(regime, outline)| ((source.fuses, regime), outline)),
        );
        classes.extend(source_classes.into_iter().map(|class| (source, class)));
    }
    let drafted = summarize_readout_regimes(&regimes, &classes, limits)?;
    let own = ReadoutSource::whole(FeatureSource::of(load), load.chains_front());
    let plain_source = ReadoutSource::whole(FeatureSource::Output, false);
    let undrafted = if matches!(own.features, FeatureSource::Output) && !own.token_rows {
        drafted.clone()
    } else if own.fuses && !own.token_rows {
        let mut plain_regimes: BTreeMap<SourcedRegime, SizingOutline> = regimes
            .into_iter()
            .filter(|((fuses, _), _)| !*fuses)
            .collect();
        let features_classes: Vec<ReadoutClass> = qualified
            .iter()
            .copied()
            .filter(|class| class.kind == ReadoutKind::Features)
            .collect();
        if !features_classes.is_empty() {
            let (certified, _) = certify_readout_sizing_regimes(
                backend,
                geometry,
                norm,
                (head, load),
                plain_source,
                &features_classes,
                limits,
            )?;
            plain_regimes.extend(
                certified
                    .into_iter()
                    .map(|(regime, outline)| ((false, regime), outline)),
            );
        }
        let plain_classes: Vec<(ReadoutSource<'_>, ReadoutClass)> = qualified
            .into_iter()
            .map(|class| (plain_source, class))
            .collect();
        summarize_readout_regimes(&plain_regimes, &plain_classes, limits)?
    } else {
        let (certified, _) = certify_readout_sizing_regimes(
            backend,
            geometry,
            norm,
            (head, load),
            plain_source,
            &qualified,
            limits,
        )?;
        let plain_regimes: BTreeMap<SourcedRegime, SizingOutline> = certified
            .into_iter()
            .map(|(regime, outline)| ((false, regime), outline))
            .collect();
        let plain_classes: Vec<(ReadoutSource<'_>, ReadoutClass)> = qualified
            .into_iter()
            .map(|class| (plain_source, class))
            .collect();
        summarize_readout_regimes(&plain_regimes, &plain_classes, limits)?
    };
    Ok((drafted, undrafted))
}

fn summarize_readout_regimes(
    regimes: &BTreeMap<SourcedRegime, SizingOutline>,
    classes: &[(ReadoutSource<'_>, ReadoutClass)],
    limits: ResourceLimits,
) -> Result<(NativeGraphStorageBytes, LaunchGraphs, super::sizing::ReadoutSizingCensus), GraphError> {
    let most = |layouts: &mut dyn Iterator<Item = &SizingOutline>| {
        layouts.map(Certified::storage_bytes).reduce(NativeGraphStorageBytes::most)
    };
    let family = most(&mut regimes.values()).ok_or("readout graph family has no classes")?;
    let mut census = super::sizing::ReadoutSizingCensus::default();
    for outline in regimes.values() {
        census.kernels.extend(outline.kernels().iter().cloned());
    }
    // Plain decode readout calls: un-fused, non-chunk, unshaped uncertified selection
    // (the canonical full-projection selection readout: features + head + sample).
    let decode_outline = regimes
        .iter()
        .find_map(|(&(fuses, (kind, _, chunk)), outline)| {
            (!fuses
                && !chunk
                && kind == ReadoutKind::Selection { shaped: false, certified: false })
            .then_some(outline)
        })
        .or_else(|| {
            regimes.iter().find_map(|(&(fuses, (kind, _, chunk)), outline)| {
                (!fuses && !chunk && matches!(kind, ReadoutKind::Selection { shaped: false, .. }))
                    .then_some(outline)
            })
        })
        .or_else(|| regimes.get(&(false, (ReadoutKind::Logits, 0, false))));
    if let Some(outline) = decode_outline {
        census.decode_calls = outline.launches().to_vec();
    }
    let graphs = readout_graphs(regimes, classes, limits, false)?;
    Ok((family, graphs, census))
}

/// A readout regime of one of a load's sources: whether that source fuses a
/// separate draft's taps (`ReadoutSource::fuses`), and the regime. A fusing
/// source's graphs and its drafter-free source's are distinct graphs of one
/// family, each certified, sealed and charged as its own.
type SourcedRegime = (bool, ReadoutRegime);

/// Structural sizing key for readout assessment: `(kind, chunk)`.
///
/// Collapses `selected` out of [`ReadoutRegime`] during [`SizingOutline`]
/// assessment. Invariance proof (from [`checked_readout_class_draft`]):
/// - `feature_topology` depends only on `source`, `kind != Features`, `rows`
///   (`M`), and `outputs` (`O`); it never inspects `selected`.
/// - `head_topology` (and `project_readout` / `progressive_projection` /
///   `sample`) branches only on `head`, `kind` (`Features` / `Logits` /
///   `Selection { shaped, certified }`), `export`, and `token_rows`. Within a
///   `(source, kind, chunk)` group, every `selected` value produces the exact
///   same port list, node list, entry bindings, operand links, `plan_heap`,
///   `bound_heap`, `recorded` (`GraphCensus`), `CompiledStoragePlan` topology,
///   and deduplicated `KernelRequest` set (none of `M`, `O`, or `Sx` is a
///   static kernel dimension).
/// - `selected` varies only the dynamic row dimensions `"M"` of `sample_rows`
///   (ports `mask`, `constrained`, `draws`, `result` and node), `"Sx"` of
///   `shape_rows` when `shaped` (ports `params`, `history` and node), and `"O"`
///   of projecting/certifying entries when `projected == selected`. All port,
///   result, and scratch byte formulas of readout entries are monotonically
///   non-decreasing in `(rows, outputs, projected, selected)`, and the
///   componentwise maximum `(max_rows, max_outputs, max_projected,
///   max_selected)` is itself an admitted class in the largest-`selected`
///   regime, so certifying one `SizingDraft` over all slices in `(kind, chunk)`
///   yields the exact `NativeGraphStorageBytes::most` over its unrolled
///   `selected` regimes.
/// - Drafting the group's template from its smallest `selected` matches the
///   first [`ReadoutRegime`] in `BTreeMap` order, preserving
///   [`super::sizing::ReadoutSizingCensus::decode_calls`] bit-for-bit.
/// - [`readout_graphs_by`] still enumerates one [`LaunchedGraph`] per
///   [`SourcedRegime`] `(fuses, (kind, selected, chunk))`, reading the
///   `selected`-invariant `recorded` census from `(fuses, (kind, chunk))`.
/// Every regime `load`'s readout certifies, from each of its sources
/// ([`readout_sources`]), with every class it prepares by its source: the
/// one account of a load's readout graphs, for the sealer
/// (`PreparedTargetReadoutGraphs::prepare`).
fn load_readout_regimes<'p, L: Certified>(
    backend: BackendName,
    load: &'p ModelLoadPlan,
    geometry: &Decoder,
    norm: Option<&crate::WeightPlan>,
    head: HeadPlans<'_>,
    limits: ResourceLimits,
) -> Result<(BTreeMap<SourcedRegime, L>, Vec<(ReadoutSource<'p>, ReadoutClass)>), GraphError> {
    let qualified = qualified_readout_classes(limits, head)?;
    let (mut regimes, mut classes) = (BTreeMap::new(), Vec::new());
    for source in readout_sources(load) {
        let source_classes = source.classes(qualified.clone());
        regimes.extend(
            certify_readout_regimes_by::<ReadoutRegime, L>(
                backend,
                geometry,
                norm,
                (head, load),
                source,
                &source_classes,
                limits,
                readout_regime,
            )?
            .into_iter()
            .map(|(regime, layout)| ((source.fuses, regime), layout)),
        );
        classes.extend(source_classes.into_iter().map(|class| (source, class)));
    }
    Ok((regimes, classes))
}

/// Collapsed [`SizingOutline`] certification for [`checked_readout_storage_with_census`],
/// drafting one [`SizingDraft`] per [`ReadoutSizingKey`] `(kind, chunk)` and
/// certifying each distinct [`ReadoutRegime`] within it via `certify_each` so
/// per-regime launch guards come directly from the compiled contract.
fn load_readout_sizing_regimes<'p>(
    backend: BackendName,
    load: &'p ModelLoadPlan,
    geometry: &Decoder,
    norm: Option<&crate::WeightPlan>,
    head: HeadPlans<'_>,
    limits: ResourceLimits,
) -> Result<(BTreeMap<SourcedRegime, SizingOutline>, Vec<(ReadoutSource<'p>, ReadoutClass)>, usize), GraphError> {
    let qualified = qualified_readout_classes(limits, head)?;
    let (mut regimes, mut classes, mut drafts) = (BTreeMap::new(), Vec::new(), 0usize);
    for source in readout_sources(load) {
        let source_classes = source.classes(qualified.clone());
        let (certified, count) = certify_readout_sizing_regimes(
            backend,
            geometry,
            norm,
            (head, load),
            source,
            &source_classes,
            limits,
        )?;
        drafts += count;
        regimes.extend(
            certified
                .into_iter()
                .map(|(regime, outline)| ((source.fuses, regime), outline)),
        );
        classes.extend(source_classes.into_iter().map(|class| (source, class)));
    }
    Ok((regimes, classes, drafts))
}

/// The structure a readout class selects: its kind; for a selection, the
/// selected-row count its sampling view is built from; and whether it is a
/// prompt chunk's class ([`chunk_holds`]). A regime's classes share the
/// layout of its widest, so a chunk's classes form regimes of their own:
/// the chunk family's slots hold what a chunk exports.
type ReadoutRegime = (ReadoutKind, u64, bool);

/// Whether a decode step's launch may read out `class`: one of no more than
/// its rows (`ResourceLimits::decode_rows`).
fn readout_decodes(class: ReadoutClass, limits: ResourceLimits) -> bool {
    class.rows <= limits.decode_rows()
}

/// What the readout family of `classes` holds (`seismic::LaunchGraphs::of`),
/// each launch one run of its class's regime's graph, those of a class a
/// decode step's launch reads out ([`readout_decodes`]) kept live; or, with
/// `chunk`, the chunk family's, of its classes ([`chunk_holds`]), whose
/// slots a decode step's readout of one row takes where they are free
/// (`AllocatedResources::readout_pool`).
fn readout_graphs(
    regimes: &BTreeMap<SourcedRegime, impl Certified>,
    classes: &[(ReadoutSource<'_>, ReadoutClass)],
    limits: ResourceLimits,
    chunk: bool,
) -> Result<LaunchGraphs, GraphError> {
    readout_graphs_by(regimes, classes, limits, chunk, |regime| regime)
}

fn readout_graphs_by<K: Ord>(
    regimes: &BTreeMap<K, impl Certified>,
    classes: &[(ReadoutSource<'_>, ReadoutClass)],
    limits: ResourceLimits,
    chunk: bool,
    key: impl Fn(SourcedRegime) -> K,
) -> Result<LaunchGraphs, GraphError> {
    let mut decodes = BTreeMap::<SourcedRegime, bool>::new();
    for &(source, class) in classes.iter().filter(|(_, class)| !chunk || chunk_holds(class.projected)) {
        *decodes.entry((source.fuses, readout_regime(class))).or_default() |= readout_decodes(class, limits);
    }
    let graphs = decodes
        .into_iter()
        .map(|(regime, decodes)| {
            let layout = regimes.get(&key(regime)).ok_or("readout class has no resource regime")?;
            Ok(LaunchedGraph { graph: layout.storage_bytes().recorded, pinned_runs: u64::from(decodes), runs: 1 })
        })
        .collect::<Result<Vec<_>, GraphError>>()?;
    Ok(LaunchGraphs::of_serial(graphs).ok_or("readout graph census overflows")?)
}

fn readout_regime(class: ReadoutClass) -> ReadoutRegime {
    let chunk = chunk_holds(class.projected);
    match class.kind {
        ReadoutKind::Selection { .. } => (class.kind, class.selected, chunk),
        kind => (kind, 0, chunk),
    }
}

/// The layouts of the classes a readout prepares from `source`, by regime.
#[cfg(test)]
fn certify_readout_regimes<L: Certified>(
    backend: BackendName,
    geometry: &Decoder,
    norm: Option<&crate::WeightPlan>,
    (head, weights): (HeadPlans<'_>, &(impl PlannedWeights + ?Sized)),
    source: ReadoutSource<'_>,
    limits: ResourceLimits,
) -> Result<BTreeMap<ReadoutRegime, L>, GraphError> {
    let source_classes = source.classes(qualified_readout_classes(limits, head)?);
    certify_readout_regimes_by(
        backend,
        geometry,
        norm,
        (head, weights),
        source,
        &source_classes,
        limits,
        readout_regime,
    )
}

#[allow(clippy::too_many_arguments)]
fn certify_readout_sizing_regimes(
    backend: BackendName,
    geometry: &Decoder,
    norm: Option<&crate::WeightPlan>,
    (head, weights): (HeadPlans<'_>, &(impl PlannedWeights + ?Sized)),
    source: ReadoutSource<'_>,
    source_classes: &[ReadoutClass],
    limits: ResourceLimits,
) -> Result<(BTreeMap<ReadoutRegime, SizingOutline>, usize), GraphError> {
    let out = certify_readout_regimes_by::<ReadoutRegime, SizingOutline>(
        backend,
        geometry,
        norm,
        (head, weights),
        source,
        source_classes,
        limits,
        readout_regime,
    )?;
    let draft_count = out.len();
    Ok((out, draft_count))
}

#[allow(clippy::too_many_arguments)]
fn certify_readout_regimes_by<K: Ord, L: Certified>(
    backend: BackendName,
    geometry: &Decoder,
    norm: Option<&crate::WeightPlan>,
    (head, weights): (HeadPlans<'_>, &(impl PlannedWeights + ?Sized)),
    source: ReadoutSource<'_>,
    source_classes: &[ReadoutClass],
    limits: ResourceLimits,
    key: impl Fn(ReadoutClass) -> K,
) -> Result<BTreeMap<K, L>, GraphError> {
    let mut regimes: BTreeMap<K, Vec<ReadoutClass>> = BTreeMap::new();
    for &class in source_classes {
        regimes.entry(key(class)).or_default().push(class);
    }
    let exports = ReadoutExports {
        logits: exports_logits(limits),
        token_rows: source.token_rows,
    };
    regimes
        .into_iter()
        .map(|(regime, classes)| {
            let (layout, _) = L::certify_group(backend, &classes, |draft, class| {
                let draft = checked_readout_class_draft(
                    draft,
                    geometry,
                    norm,
                    (head, weights),
                    source.features,
                    class,
                    exports,
                )?;
                Ok((draft, ()))
            })?;
            Ok((regime, layout))
        })
        .collect()
}

#[cfg(test)]
pub(crate) fn checked_features_graph_storage(
    backend: BackendName,
    geometry: &Decoder,
    norm_plan: Option<&crate::WeightPlan>,
    rows: u64,
    outputs: u64,
) -> Result<NativeGraphStorageBytes, GraphError> {
    Ok(checked_feature_prefix(
        NativeGraphMetadata::new(backend),
        geometry,
        norm_plan,
        FeatureSource::Output,
        ReadoutClass {
            rows,
            outputs,
            projected: 0,
            selected: 0,
            kind: ReadoutKind::Features,
        },
    )?
    .graph
    .seal()?)
}

/// The host-written selection inputs of `rows` selected rows: a sampler's
/// mask, flags and draws, and a certified class's score divisors.
pub(crate) struct SelectionInputs {
    pub mask: NativePort,
    pub constrained: NativePort,
    pub draws: NativePort,
    pub temperature: Option<NativePort>,
}

/// The sampler's inputs of `rows` selected rows.
pub(crate) fn selection_inputs<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    sample: G::Binding<'a, sample_rows::Entry>,
    rows: &Dim,
    vocabulary: &Dim,
) -> Result<SelectionInputs, GraphError> {
    let dimensions = [("M", rows.clone()), ("V", vocabulary.clone())];
    Ok(SelectionInputs {
        mask: graph.input_for(sample, "mask", &dimensions)?,
        constrained: graph.input_for(sample, "constrained", &dimensions)?,
        draws: graph.input_for(sample, "draws", &dimensions)?,
        temperature: None,
    })
}

/// Sampling of `rows` logits rows into `result`, after `shape_rows` shapes
/// them in place when `shaped`, reading `inputs`. The target readout and the
/// draft head select through this one node sequence and control layout. A constrained row's
/// mask applies before shaping cuts (shaping reads the same mask and flag
/// inputs as sampling), so top-k, min-p and top-p rank only admitted tokens.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sample<'a, G, L>(
    graph: &mut G,
    shape: G::Binding<'a, shape_rows::Entry>,
    sample: G::Binding<'a, sample_rows::Entry>,
    vocabulary: &Dim,
    logits: &mut L,
    rows: &Dim,
    shaped: bool,
    inputs: SelectionInputs,
    result: WorkflowTensorMut<'_>,
) -> Result<SelectionPorts, GraphError>
where
    G: GraphDraft + 'a,
    for<'x> &'x L: Into<WorkflowTensorRef<'x>>,
    for<'x> &'x mut L: Into<WorkflowTensorMut<'x>>,
{
    let sample_dims = [("M", rows.clone()), ("V", vocabulary.clone())];
    let SelectionInputs {
        mask,
        constrained,
        draws,
        temperature,
    } = inputs;
    // Shaping rewrites the logits in place, so sampling reads the same rows.
    let shaping = if shaped {
        let shape_dims = [
            ("Sx", rows.clone()),
            ("V", vocabulary.clone()),
            ("Hn", Dim::from(HISTORY_TOKENS)),
        ];
        let parameters = graph.input_for(shape, "params", &shape_dims)?;
        let history = graph.input_for(shape, "history", &shape_dims)?;
        graph.enqueue::<shape_rows::Entry>(
            shape,
            &shape_dims,
            shape_rows::WorkflowArgs {
                logits: (&mut *logits).into(),
                mask: mask.tensor().into(),
                constrained: constrained.tensor().into(),
                params: parameters.tensor().into(),
                history: history.tensor().into(),
            },
        )?;
        Some(ShapingPorts {
            parameters,
            history,
        })
    } else {
        None
    };
    graph.enqueue::<sample_rows::Entry>(
        sample,
        &sample_dims,
        sample_rows::WorkflowArgs {
            logits: (&*logits).into(),
            mask: mask.tensor().into(),
            constrained: constrained.tensor().into(),
            draws: draws.tensor().into(),
            result,
        },
    )?;
    Ok(SelectionPorts {
        shaping,
        constrained,
        mask,
        draws,
        temperature,
    })
}

/// Each of `selected` selections' probability under the whole vocabulary's
/// logits it was selected from (`token_confidence`), into `confidence`:
/// selection `m` reads row `rows[m]` of `logits`' `projected` rows. Those
/// are a projection's exact logits as its sampler read them (shaped in
/// place when shaped), or a certified projection's first view
/// ([`CertifiedReadout::view`]), whose exact logits are only its
/// survivors'. Every drafter that samples its proposals takes it through
/// [`select`], from the logits it sampled.
#[allow(clippy::too_many_arguments)]
fn confidence<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entry: G::Binding<'a, token_confidence::Entry>,
    logits: &WorkflowTensor,
    rows: &WorkflowTensor,
    selection: WorkflowTensorRef<'_>,
    confidence: WorkflowTensorMut<'_>,
    (selected, projected, vocabulary): (&Dim, &Dim, &Dim),
) -> Result<(), GraphError> {
    graph.enqueue::<token_confidence::Entry>(
        entry,
        &[("M", selected), ("N", projected), ("V", vocabulary)],
        token_confidence::WorkflowArgs {
            logits: logits.into(),
            rows: rows.into(),
            selection,
            confidence,
        },
    )?;
    Ok(())
}

/// The entries of a drafter's selection: shaping, sampling and confidence.
pub(crate) struct SelectionEntries<'a, G: GraphDraft + 'a> {
    pub shape: G::Binding<'a, shape_rows::Entry>,
    pub sample: G::Binding<'a, sample_rows::Entry>,
    pub confidence: G::Binding<'a, token_confidence::Entry>,
}

/// A drafter's selection of `rows` logits rows: sampling into `result`
/// ([`sample`]), then each selection's confidence under the very logits it
/// was drawn from, as shaping left them, into `confidence` ([`confidence`]):
/// selection `s` was drawn from logits row `s` (`identity`, `0..rows`). A
/// certified projection's confidence reads its first view instead (`view`),
/// the only logits of its whole vocabulary it computes. Both come from one
/// operand, so no drafter rates a proposal by logits it did not draw it from.
#[allow(clippy::too_many_arguments)]
pub(crate) fn select<'a, G: GraphDraft + 'a>(
    graph: &mut G,
    entries: SelectionEntries<'a, G>,
    vocabulary: &Dim,
    logits: &mut WorkflowTensor,
    view: Option<&WorkflowTensor>,
    identity: &WorkflowTensor,
    rows: &Dim,
    shaped: bool,
    inputs: SelectionInputs,
    result: &mut WorkflowTensorView,
    confidences: &mut WorkflowTensorView,
) -> Result<SelectionPorts, GraphError> {
    let ports = sample(
        graph,
        entries.shape,
        entries.sample,
        vocabulary,
        logits,
        rows,
        shaped,
        inputs,
        (&mut *result).into(),
    )?;
    confidence(
        graph,
        entries.confidence,
        view.unwrap_or(&*logits),
        identity,
        (&*result).into(),
        confidences.into(),
        (rows, rows, vocabulary),
    )?;
    Ok(ports)
}

/// Selection controls of a padded selection class from a pass's packed
/// selections. Padding rows repeat the first selected row. An unconstrained
/// row carries only its flag: the mask input is written only when some row
/// is constrained, and then holds zeros in the rows that are not. A graph
/// that selects over the leading `row_words * 32` tokens takes each mask's
/// leading `row_words` words.
pub(crate) fn write_selection(
    batch: &TargetBatchUpload<'_>,
    active: &mut seismic::NativeGraphFamilyActive<'_>,
    ports: &SelectionPorts,
    selected_class: usize,
    row_words: usize,
) -> Result<(), SubmitError> {
    let actual_selected = batch.select_rows.len();
    let sources = (0..selected_class)
        .map(|index| if index < actual_selected { index } else { 0 })
        .collect::<Vec<_>>();
    write_selection_rows(batch, active, ports, &sources, row_words)
}

/// Selection controls whose graph row `j` takes the pass's packed selection
/// `sources[j]`.
pub(crate) fn write_selection_rows(
    batch: &TargetBatchUpload<'_>,
    active: &mut seismic::NativeGraphFamilyActive<'_>,
    ports: &SelectionPorts,
    sources: &[usize],
    row_words: usize,
) -> Result<(), SubmitError> {
    fn invalid(detail: &str) -> SubmitError {
        SubmitError::Invariant(InvariantError {
            context: "selection controls",
            detail: detail.into(),
        })
    }
    let selected_class = sources.len();
    if let Some(shaping) = &ports.shaping {
        let param_bytes = selected_class * batch.shaping.first().map_or(0, |row| row.len()) * 4;
        active
            .write_input_with(&shaping.parameters, param_bytes, |dst| {
                let mut offset = 0;
                for &source in sources {
                    for value in batch.shaping[source] {
                        dst[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                        offset += 4;
                    }
                }
            })
            .map_err(SubmitError::from)?;
        let history_bytes = selected_class * batch.history.first().map_or(0, |row| row.len()) * 4;
        active
            .write_input_with(&shaping.history, history_bytes, |dst| {
                let mut offset = 0;
                for &source in sources {
                    for value in batch.history[source] {
                        dst[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                        offset += 4;
                    }
                }
            })
            .map_err(SubmitError::from)?;
    }
    let draw_bytes = selected_class * batch.draws.first().map_or(0, |row| row.len()) * 4;
    active
        .write_input_with(&ports.draws, draw_bytes, |dst| {
            let mut offset = 0;
            for &source in sources {
                for value in batch.draws[source] {
                    dst[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
                    offset += 4;
                }
            }
        })
        .map_err(SubmitError::from)?;
    if let Some(temperature) = &ports.temperature {
        active
            .write_input_with(temperature, selected_class * 4, |dst| {
                for (index, &source) in sources.iter().enumerate() {
                    let bytes = score_divisor(batch.shaping[source][0]).to_le_bytes();
                    dst[index * 4..(index + 1) * 4].copy_from_slice(&bytes);
                }
            })
            .map_err(SubmitError::from)?;
    }
    let mut any_constrained = false;
    active
        .write_input_with(&ports.constrained, selected_class * 4, |dst| {
            for (index, &source) in sources.iter().enumerate() {
                let mask_row = batch.mask_rows[source];
                any_constrained |= mask_row >= 0;
                dst[index * 4..(index + 1) * 4]
                    .copy_from_slice(&i32::from(mask_row >= 0).to_le_bytes());
            }
        })
        .map_err(SubmitError::from)?;
    if !any_constrained {
        return Ok(());
    }
    if row_words > batch.mask_words {
        return Err(invalid("selection graph is wider than the vocabulary"));
    }
    for &source in sources {
        let Ok(mask_row) = usize::try_from(batch.mask_rows[source]) else {
            continue;
        };
        let mask = batch
            .masks
            .get(mask_row)
            .ok_or_else(|| invalid("selection mask is absent"))?;
        if mask.len() != batch.mask_words {
            return Err(invalid("selection mask width differs from the vocabulary"));
        }
    }
    let row_bytes = row_words * 4;
    let expected_bytes = selected_class * row_bytes;
    active
        .write_input_with(&ports.mask, expected_bytes, |dst| {
            for (index, &source) in sources.iter().enumerate() {
                let row_dst = &mut dst[index * row_bytes..(index + 1) * row_bytes];
                let Ok(mask_row) = usize::try_from(batch.mask_rows[source]) else {
                    row_dst.fill(0);
                    continue;
                };
                let src = &batch.masks[mask_row][..row_words];
                #[cfg(target_endian = "little")]
                {
                    let src_bytes = unsafe {
                        std::slice::from_raw_parts(src.as_ptr().cast::<u8>(), row_bytes)
                    };
                    row_dst.copy_from_slice(src_bytes);
                }
                #[cfg(not(target_endian = "little"))]
                {
                    for (dst_word, &word) in row_dst.chunks_exact_mut(4).zip(src) {
                        dst_word.copy_from_slice(&word.to_le_bytes());
                    }
                }
            }
        })
        .map_err(SubmitError::from)
}

#[cfg(test)]
mod resource_regime_tests {
    use super::*;
    use crate::ComponentSelection;

    /// Every reader of a scope stored as planes reads them. The reader that
    /// selected a class runs the certified levels at that class and the
    /// planes' full pass at its others; a reader of the same projection
    /// with no choice of its own (an embedded head's block) certifies no
    /// class; and a row whose sampling cuts or penalizes is never certified.
    #[test]
    fn readers_of_a_scope_stored_as_planes_read_the_planes() {
        let definition = crate::planning::fixtures::fixture_definition();
        let mut manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let output = manifest
            .target
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == definition.decoder.exit.output.name)
            .unwrap();
        output.encoding = magnitude_artifacts::gguf::Encoding::Q8_0;
        output.nbytes = output.shape.iter().product::<u64>() / 32 * 34;
        let backend = BackendName::Metal;
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            crate::planning::resident_layout(crate::ExecutionPath::Native, backend),
            crate::PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
        )
        .unwrap()
        .with_readout_candidates(&definition)
        .unwrap()
        .finalize_readout(&[crate::planning::ReadoutClassChoice {
            scope: WeightScope::Target,
            norm_scope: WeightScope::Target,
            prepared: false,
            rows: vec![1],
        }])
        .unwrap();
        let selecting =
            HeadPlans::for_recipe(&load, WeightScope::Target, WeightScope::Target, false).unwrap();
        assert!(selecting.certifies(1));
        assert!(!selecting.certifies(2));
        let following =
            HeadPlans::for_recipe(&load, WeightScope::Target, WeightScope::HeadBlock(0), true)
                .unwrap();
        assert!(!following.certifies(1));
        for reader in [selecting, following] {
            assert!(matches!(reader.selected(), StoredHead::Progressive { .. }));
        }
        // The class of two selected rows, which no reader selected, seals
        // over the planes' full pass.
        let limits = ResourceLimits {
            max_launch_rows: 8,
            max_prefill_rows: 8,
            max_launch_slots: 8,
            max_selected_rows: 2,
            max_drafting_slots: 2,
            exported_logits_rows: 0,
            max_images_per_request: 0,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let norm = target_readout_norm(&load, &definition.decoder).unwrap();
        let classes = qualified_readout_classes(limits, selecting).unwrap();
        let uncertified = classes
            .iter()
            .copied()
            .find(|class| {
                class.selected == 2
                    && matches!(
                        class.kind,
                        ReadoutKind::Selection {
                            certified: false,
                            ..
                        }
                    )
            })
            .unwrap();
        assert!(!classes.iter().any(|class| class.selected == 2
            && matches!(
                class.kind,
                ReadoutKind::Selection {
                    certified: true,
                    ..
                }
            )));
        checked_readout_class_draft(
            NativeGraphMetadata::new(backend),
            &definition.decoder,
            norm,
            (selecting, &load),
            FeatureSource::Output,
            uncertified,
            ReadoutExports { logits: false, token_rows: load.chains_front() },
        )
        .unwrap();
        // Top-p, and a repetition penalty, at a sampling temperature.
        assert!(!certifies(&[1.0, 0.0, 0.9, 0.0, 1.0, 0.0, 0.0, 0.0]));
        assert!(!certifies(&[1.0, 0.0, 1.0, 0.0, 1.1, 0.0, 0.0, 0.0]));
        assert!(certifies(&[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]));
    }

    /// A load whose readout fuses a separate draft's taps also holds the
    /// readout of the same target without its drafter: every projecting
    /// class, certified into exactly the layouts a drafter-free load's
    /// readout certifies, and no features class, which only rows demanding
    /// features run.
    #[test]
    fn a_tapped_load_holds_the_drafter_free_readouts_projecting_classes() {
        use crate::planning::fixtures::{separate_draft_fixture, LIMITS};
        let (definition, manifest) = separate_draft_fixture(false);
        let (mut plain_definition, mut plain_manifest) = (definition.clone(), manifest.clone());
        plain_definition.draft = None;
        plain_manifest.draft = None;
        let load = |definition: &magnitude_family_contracts::ModelDefinition, manifest, method| {
            ModelLoadPlan::derive(
                manifest,
                definition,
                ComponentSelection { head: method != crate::PlannedMethod::Plain, vision: false },
                seismic::Layout::Rows16,
                method,
                LIMITS,
            )
            .unwrap()
        };
        let drafting = crate::PlannedMethod::DFlash { proposals: 3, widths: crate::DraftWidths::Adaptive };
        let tapped = load(&definition, &manifest, drafting);
        let alone = load(&plain_definition, &plain_manifest, crate::PlannedMethod::Plain);
        let shape = |sources: Vec<ReadoutSource<'_>>| {
            sources
                .iter()
                .map(|source| (matches!(source.features, FeatureSource::Taps { .. }), source.fuses, source.features_classes))
                .collect::<Vec<_>>()
        };
        assert_eq!(shape(readout_sources(&tapped)), [(true, true, true), (false, false, false)]);
        assert_eq!(shape(readout_sources(&alone)), [(false, false, true)]);
        let unfused = readout_sources(&tapped)[1];
        for backend in [BackendName::Cpu, BackendName::Metal, BackendName::Cuda, BackendName::Vulkan] {
            let regimes = |load: &ModelLoadPlan, source| {
                let head = HeadPlans::for_recipe(load, WeightScope::Target, WeightScope::Target, false).unwrap();
                let norm = target_readout_norm(load, &definition.decoder).unwrap();
                certify_readout_regimes::<NativeGraphLayout>(backend, &definition.decoder, norm, (head, load), source, LIMITS).unwrap()
            };
            let unfused = regimes(&tapped, unfused);
            let drafter_free = regimes(&alone, readout_sources(&alone)[0]);
            // The planner charges each source's graphs as its own, a fused
            // regime and its drafter-free one alike: every graph of both,
            // none of one in place of the other's.
            let fused = regimes(&tapped, readout_sources(&tapped)[0]);
            let (_, charged) = checked_readout_storage(backend, &tapped, &definition.decoder, LIMITS).unwrap();
            let recorded = fused.values().chain(unfused.values()).map(|layout| layout.storage_bytes().recorded.graphs).sum::<u64>();
            assert_eq!(charged.union.graphs, recorded, "{backend:?}");
            assert!(unfused.keys().all(|(kind, ..)| *kind != ReadoutKind::Features), "{backend:?}");
            let projecting = drafter_free
                .iter()
                .filter(|((kind, ..), _)| *kind != ReadoutKind::Features)
                .map(|(regime, layout)| (*regime, layout.storage_bytes()))
                .collect::<Vec<_>>();
            assert_eq!(
                unfused.iter().map(|(regime, layout)| (*regime, layout.storage_bytes())).collect::<Vec<_>>(),
                projecting,
                "{backend:?}"
            );
        }
    }

    #[test]
    fn every_readout_class_fits_its_shared_regime_layout() {
        // A Q8_0 head, so a backend that reads progressive heads places it
        // in planes and certifies selection classes.
        let definition = crate::planning::fixtures::fixture_definition();
        let mut manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let output = manifest
            .target
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == definition.decoder.exit.output.name)
            .unwrap();
        output.encoding = magnitude_artifacts::gguf::Encoding::Q8_0;
        output.nbytes = output.shape.iter().product::<u64>() / 32 * 34;
        let served = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 512,
            max_selected_rows: 32,
            max_drafting_slots: 32,
            exported_logits_rows: 0,
            max_images_per_request: 0,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let diagnostic = ResourceLimits {
            exported_logits_rows: 64,
            ..served
        };
        for backend in [
            BackendName::Cpu,
            BackendName::Metal,
            BackendName::Cuda,
            BackendName::Vulkan,
        ] {
            let layout = crate::planning::resident_layout(crate::ExecutionPath::Native, backend);
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                ComponentSelection {
                    head: false,
                    vision: false,
                },
                layout,
                crate::PlannedMethod::Plain,
                crate::planning::fixtures::LIMITS,
            )
            .unwrap();
            let progressive = reads_progressive_heads(backend).unwrap();
            let load = if progressive {
                load.with_readout_candidates(&definition)
                    .unwrap()
                    .finalize_readout(&[crate::planning::ReadoutClassChoice {
                        scope: WeightScope::Target,
                        norm_scope: WeightScope::Target,
                        prepared: false,
                        rows: magnitude_batching::row_classes(served.max_selected_rows)
                            .into_iter()
                            .map(|rows| rows as u64)
                            .collect(),
                    }])
                    .unwrap()
            } else {
                load
            };
            let head =
                HeadPlans::for_recipe(&load, WeightScope::Target, WeightScope::Target, false)
                    .unwrap();
            assert_eq!(head.certified_rows() > 0, progressive, "{backend:?}");
            // One stored form: a selected scope places its planes and not
            // its output projection, which stays planned.
            let output = WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            };
            assert_eq!(
                load.weights().any(|weight| weight.role == output),
                !progressive,
                "{backend:?}"
            );
            assert!(load.planned_output(WeightScope::Target).is_some());
            let norm = target_readout_norm(&load, &definition.decoder).unwrap();
            for limits in [served, diagnostic] {
                let classes =
                    readout_classes(limits, load_certified_rows(limits, head)).unwrap();
                // A diagnostic load's selections read the logits it exports.
                assert_eq!(
                    classes.iter().any(|class| matches!(
                        class.kind,
                        ReadoutKind::Selection {
                            certified: true,
                            ..
                        }
                    )),
                    progressive && !exports_logits(limits),
                    "{backend:?}"
                );
                let regimes = certify_readout_regimes::<NativeGraphLayout>(
                    backend,
                    &definition.decoder,
                    norm,
                    (head, &load),
                    ReadoutSource::whole(FeatureSource::Output, load.chains_front()),
                    limits,
                )
                .unwrap();
                for &class in &classes {
                    let layout = &regimes[&readout_regime(class)];
                    let bytes = checked_readout_class_draft(
                        NativeGraphMetadata::new(backend),
                        &definition.decoder,
                        norm,
                        (head, &load),
                        FeatureSource::Output,
                        class,
                        ReadoutExports { logits: exports_logits(limits), token_rows: load.chains_front() },
                    )
                    .unwrap()
                    .seal_with_layout(layout)
                    .unwrap();
                    assert_eq!(bytes, layout.storage_bytes(), "{backend:?} {class:?}");
                }
            }
        }
    }

    /// A hyper-connection exit has no output norm: its readout sums the exit
    /// site's partials (`PT = S`, `NM = 0`) over an empty norm port, and
    /// every class of its readout graph family builds and seals at its
    /// certified regime layout on Metal (progressive head) and CPU.
    #[test]
    fn a_hyper_connection_exit_certifies_its_readout_graphs_without_a_norm() {
        let definition = crate::planning::fixtures::hyper_connection_fixture_definition();
        let decoder = &definition.decoder;
        let mut manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let output = manifest
            .target
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == decoder.exit.output.name)
            .unwrap();
        output.encoding = magnitude_artifacts::gguf::Encoding::Q8_0;
        output.nbytes = output.shape.iter().product::<u64>() / 32 * 34;
        let limits = ResourceLimits {
            max_launch_rows: 8,
            max_prefill_rows: 8,
            max_launch_slots: 8,
            max_selected_rows: 4,
            max_drafting_slots: 4,
            exported_logits_rows: 0,
            max_images_per_request: 0,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        for backend in [BackendName::Metal, BackendName::Cpu] {
            let load = ModelLoadPlan::derive(
                &manifest,
                &definition,
                ComponentSelection {
                    head: false,
                    vision: false,
                },
                crate::planning::resident_layout(crate::ExecutionPath::Native, backend),
                crate::PlannedMethod::Plain,
                crate::planning::fixtures::LIMITS,
            )
            .unwrap();
            let progressive = reads_progressive_heads(backend).unwrap();
            let load = if progressive {
                load.with_readout_candidates(&definition)
                    .unwrap()
                    .finalize_readout(&[crate::planning::ReadoutClassChoice {
                        scope: WeightScope::Target,
                        norm_scope: WeightScope::Target,
                        prepared: false,
                        rows: vec![1, 2],
                    }])
                    .unwrap()
            } else {
                load
            };
            assert_eq!(target_readout_norm(&load, decoder), Ok(None), "{backend:?}");
            assert!(
                !load
                    .weights()
                    .any(|weight| weight.role.kind == WeightKind::OutputNorm),
                "{backend:?}"
            );
            let head =
                HeadPlans::for_recipe(&load, WeightScope::Target, WeightScope::Target, false)
                    .unwrap();
            assert_eq!(head.certified_rows() > 0, progressive, "{backend:?}");
            let regimes = certify_readout_regimes::<NativeGraphLayout>(
                backend,
                decoder,
                None,
                (head, &load),
                ReadoutSource::whole(FeatureSource::Output, load.chains_front()),
                limits,
            )
            .unwrap();
            for class in
                readout_classes(limits, load_certified_rows(limits, head)).unwrap()
            {
                let layout = &regimes[&readout_regime(class)];
                let bytes = checked_readout_class_draft(
                    NativeGraphMetadata::new(backend),
                    decoder,
                    None,
                    (head, &load),
                    FeatureSource::Output,
                    class,
                    ReadoutExports { logits: false, token_rows: load.chains_front() },
                )
                .unwrap()
                .seal_with_layout(layout)
                .unwrap();
                assert_eq!(bytes, layout.storage_bytes(), "{backend:?} {class:?}");
            }
            checked_readout_family_storage(backend, &load, decoder, limits).unwrap();
        }
    }

    #[test]
    fn a_served_readout_selects_within_the_bound_and_exports_no_logits() {
        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 512,
            max_selected_rows: 32,
            max_drafting_slots: 32,
            exported_logits_rows: 0,
            max_images_per_request: 0,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let classes = readout_classes(limits, 4).unwrap();
        assert!(
            classes
                .iter()
                .all(|class| class.kind != ReadoutKind::Logits)
        );
        assert!(classes.iter().all(|class| class.selected <= 32));
        assert!(
            classes
                .iter()
                .all(|class| class.projected == class.selected)
        );
        assert!(
            classes
                .iter()
                .any(|class| matches!(class.kind, ReadoutKind::Selection { shaped: true, .. }))
        );
        // Certified selections serve at most the bound's rows.
        assert!(classes.iter().all(|class| {
            !matches!(
                class.kind,
                ReadoutKind::Selection {
                    certified: true,
                    ..
                }
            ) || class.selected <= 4
        }));
        let diagnostic = readout_classes(
            ResourceLimits {
                exported_logits_rows: 64,
                ..limits
            },
            4,
        )
        .unwrap();
        // A diagnostic load exports logits, so it neither shapes nor
        // certifies.
        assert!(diagnostic.iter().all(|class| !matches!(
            class.kind,
            ReadoutKind::Selection { shaped: true, .. }
                | ReadoutKind::Selection {
                    certified: true,
                    ..
                }
        )));
        assert!(diagnostic.iter().all(|class| class.projected <= 64));
    }

    #[test]
    fn readout_family_composition_matches_unrolled_bit_for_bit() {
        let unrolled = |backend: BackendName,
                        load: &ModelLoadPlan,
                        geometry: &Decoder,
                        limits: ResourceLimits| {
            let norm = target_readout_norm(load, geometry).unwrap();
            let head =
                HeadPlans::for_recipe(load, WeightScope::Target, WeightScope::Target, false)
                    .unwrap();
            let (regimes, classes) =
                load_readout_regimes::<SizingOutline>(backend, load, geometry, norm, head, limits)
                    .unwrap();
            let family = regimes
                .values()
                .map(Certified::storage_bytes)
                .reduce(NativeGraphStorageBytes::most)
                .unwrap();
            let mut census = crate::programs::graph::sizing::ReadoutSizingCensus::default();
            for outline in regimes.values() {
                census.kernels.extend(outline.kernels().iter().cloned());
            }
            let decode_outline = regimes
                .iter()
                .find(|(&(fuses, (kind, _, chunk)), _)| {
                    !fuses
                        && !chunk
                        && matches!(
                            kind,
                            ReadoutKind::Selection {
                                shaped: false,
                                certified: false
                            }
                        )
                })
                .or_else(|| {
                    regimes.iter().find(|(&(fuses, (kind, _, chunk)), _)| {
                        !fuses && !chunk && matches!(kind, ReadoutKind::Selection { shaped: false, .. })
                    })
                })
                .or_else(|| {
                    regimes.iter().find(|(&(fuses, (kind, _, chunk)), _)| {
                        !fuses && !chunk && matches!(kind, ReadoutKind::Logits)
                    })
                })
                .map(|(_, outline)| outline);
            if let Some(outline) = decode_outline {
                census.decode_calls = outline.launches().to_vec();
            }
            let graphs = readout_graphs(&regimes, &classes, limits, false).unwrap();
            (family, graphs, census, regimes.len())
        };

        let check = |label: &str,
                     backend: BackendName,
                     load: &ModelLoadPlan,
                     geometry: &Decoder,
                     limits: ResourceLimits| {
            let (storage, graphs, census) =
                checked_readout_storage_with_census(backend, load, geometry, limits).unwrap();
            let (unrolled_storage, unrolled_graphs, unrolled_census, unrolled_count) =
                unrolled(backend, load, geometry, limits);
            let norm = target_readout_norm(load, geometry).unwrap();
            let head =
                HeadPlans::for_recipe(load, WeightScope::Target, WeightScope::Target, false)
                    .unwrap();
            let (_, _, draft_count) =
                load_readout_sizing_regimes(backend, load, geometry, norm, head, limits).unwrap();
            assert!(
                draft_count < unrolled_count,
                "{label} {backend:?}: expected collapsed drafts ({draft_count}) < unrolled ({unrolled_count})",
            );
            assert_eq!(storage, unrolled_storage, "{label} {backend:?} storage");
            assert_eq!(graphs, unrolled_graphs, "{label} {backend:?} graphs");
            assert_eq!(census, unrolled_census, "{label} {backend:?} census");
        };

        let served = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            max_launch_slots: 512,
            max_selected_rows: 32,
            max_drafting_slots: 32,
            exported_logits_rows: 0,
            max_images_per_request: 0,
            max_image_cells: 0,
            lookahead: false,
            chain_capacity: std::num::NonZeroUsize::MIN,
            conversations: std::num::NonZeroUsize::MIN,
        };
        let diagnostic = ResourceLimits {
            exported_logits_rows: 64,
            ..served
        };

        let definition = crate::planning::fixtures::fixture_definition();
        let mut manifest = crate::planning::fixtures::fixture_manifest(&definition);
        let output = manifest
            .target
            .tensors
            .iter_mut()
            .find(|tensor| tensor.name == definition.decoder.exit.output.name)
            .unwrap();
        output.encoding = magnitude_artifacts::gguf::Encoding::Q8_0;
        output.nbytes = output.shape.iter().product::<u64>() / 32 * 34;

        let (tapped_definition, tapped_manifest) =
            crate::planning::fixtures::separate_draft_fixture(false);

        for backend in [
            BackendName::Cpu,
            BackendName::Metal,
            BackendName::Cuda,
            BackendName::Vulkan,
        ] {
            let layout = crate::planning::resident_layout(crate::ExecutionPath::Native, backend);
            let packed = ModelLoadPlan::derive(
                &manifest,
                &definition,
                ComponentSelection {
                    head: false,
                    vision: false,
                },
                layout,
                crate::PlannedMethod::Plain,
                crate::planning::fixtures::LIMITS,
            )
            .unwrap();
            for (tag, limits) in [("packed/served", served), ("packed/diagnostic", diagnostic)] {
                check(tag, backend, &packed, &definition.decoder, limits);
            }

            if reads_progressive_heads(backend).unwrap() {
                let qualified = packed
                    .with_readout_candidates(&definition)
                    .unwrap()
                    .finalize_readout(&[crate::planning::ReadoutClassChoice {
                        scope: WeightScope::Target,
                        norm_scope: WeightScope::Target,
                        prepared: false,
                        rows: magnitude_batching::row_classes(served.max_selected_rows)
                            .into_iter()
                            .map(|rows| rows as u64)
                            .collect(),
                    }])
                    .unwrap();
                for (tag, limits) in [
                    ("qualified/served", served),
                    ("qualified/diagnostic", diagnostic),
                ] {
                    check(tag, backend, &qualified, &definition.decoder, limits);
                }
            }

            let tapped = ModelLoadPlan::derive(
                &tapped_manifest,
                &tapped_definition,
                ComponentSelection {
                    head: true,
                    vision: false,
                },
                seismic::Layout::Rows16,
                crate::PlannedMethod::DFlash {
                    proposals: 3,
                    widths: crate::DraftWidths::Adaptive,
                },
                crate::planning::fixtures::LIMITS,
            )
            .unwrap();
            for (tag, limits) in [("tapped/served", served), ("tapped/diagnostic", diagnostic)] {
                check(tag, backend, &tapped, &tapped_definition.decoder, limits);
            }
        }
    }
}

#[cfg(test)]
mod select_tests {
    use super::{SelectionEntries, select, selection_inputs};
    use crate::programs::graph::draft::GraphDraft;
    use magnitude_kernels::{sample_rows, shape_rows, token_confidence};
    use seismic::{BackendName, Dim, Element, NativeSpecialization, Tensor};

    /// The specialization of an entry whose implementation lists `statics`,
    /// each fixed from `extents`, at its defaults for the rest.
    fn specialization(
        statics: &[String],
        defaults: impl Fn(&NativeSpecialization) -> NativeSpecialization,
        extents: &[(&str, u64)],
    ) -> NativeSpecialization {
        defaults(&statics.iter().fold(NativeSpecialization::new(), |fixed, name| {
            let (_, value) = extents
                .iter()
                .find(|(extent, _)| extent == name)
                .unwrap_or_else(|| panic!("static {name} has no extent"));
            fixed.with_static(name.clone(), *value)
        }))
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|value| value.to_le_bytes()).collect()
    }

    fn words(bytes: &[u8]) -> impl Iterator<Item = [u8; 4]> + '_ {
        bytes.chunks_exact(4).map(|word| word.try_into().unwrap())
    }

    fn softmax_at(line: &[f32], token: usize) -> f32 {
        let maximum = line.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let total = line.iter().map(|logit| (logit - maximum).exp()).sum::<f32>();
        (line[token] - maximum).exp() / total
    }

    /// A drafter whose selection reads logits biased past its readout (as
    /// DSpark's Markov chain biases its readout's) is confident in each
    /// proposal by its probability under those biased logits, the ones it
    /// drew it from, not under the readout's.
    #[test]
    fn a_selection_is_confident_by_the_logits_it_was_drawn_from() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let (rows, vocabulary) = (2u64, 300u64);
        let extents = [
            ("M", rows),
            ("N", rows),
            ("Sx", rows),
            ("V", vocabulary),
            ("Hn", super::HISTORY_TOKENS),
        ];
        let sample_implementation = sample_rows::native_implementation(&device).unwrap().unwrap();
        let sample = sample_rows::native_for_device(
            &device,
            &specialization(
                &sample_implementation.statics,
                |fixed| sample_implementation.default_specialization(fixed).unwrap(),
                &extents,
            ),
        )
        .unwrap();
        let shape_implementation = shape_rows::native_implementation(&device).unwrap().unwrap();
        let shape = shape_rows::native_for_device(
            &device,
            &specialization(
                &shape_implementation.statics,
                |fixed| shape_implementation.default_specialization(fixed).unwrap(),
                &extents,
            ),
        )
        .unwrap();
        let confidence_implementation =
            token_confidence::native_implementation(&device).unwrap().unwrap();
        let confidence = token_confidence::native_for_device(
            &device,
            &specialization(
                &confidence_implementation.statics,
                |fixed| confidence_implementation.default_specialization(fixed).unwrap(),
                &extents,
            ),
        )
        .unwrap();
        // The readout's logits, and a bias that makes token 7 + 100 r row
        // r's largest, which the readout alone rates far lower.
        let readout = (0..rows * vocabulary)
            .map(|index| ((index * 37 % 101) as f32 - 50.0) / 16.0)
            .collect::<Vec<_>>();
        let chosen = |row: u64| (7 + 100 * row) as usize;
        let biased = readout
            .iter()
            .enumerate()
            .map(|(index, logit)| {
                let (row, token) = (index as u64 / vocabulary, index % vocabulary as usize);
                logit + if token == chosen(row) { 12.0 } else { 0.0 }
            })
            .collect::<Vec<_>>();

        let mut graph = device.native_graph();
        let logits_port = GraphDraft::port(&mut graph, Element::f32(), &[rows, vocabulary]).unwrap();
        let identity_port = GraphDraft::port(&mut graph, Element::i32(), &[rows]).unwrap();
        let inputs =
            selection_inputs(&mut graph, &sample, &Dim::from(rows), &Dim::from(vocabulary)).unwrap();
        let (mask, constrained, draws) =
            (inputs.mask.clone(), inputs.constrained.clone(), inputs.draws.clone());
        let result_port = GraphDraft::local_for(
            &mut graph,
            &sample,
            "result",
            &[("M", rows), ("V", vocabulary)],
        )
        .unwrap();
        let confidence_port = GraphDraft::local_for(
            &mut graph,
            &confidence,
            "confidence",
            &[("M", rows), ("N", rows), ("V", vocabulary)],
        )
        .unwrap();
        let mut logits = logits_port.tensor().clone();
        let mut result = result_port.tensor().slice_leading(0, rows);
        let mut confidences = confidence_port.tensor().slice_leading(0, rows);
        select(
            &mut graph,
            SelectionEntries {
                shape: &shape,
                sample: &sample,
                confidence: &confidence,
            },
            &Dim::from(vocabulary),
            &mut logits,
            None,
            identity_port.tensor(),
            &Dim::from(rows),
            false,
            inputs,
            &mut result,
            &mut confidences,
        )
        .unwrap();
        GraphDraft::export(&mut graph, result_port.tensor()).unwrap();
        GraphDraft::export(&mut graph, confidence_port.tensor()).unwrap();
        let plan = GraphDraft::seal(graph).unwrap();

        let charges = seismic::Charges::tally(&device);
        let tensor = |element: Element, extents: &[u64], bytes: Vec<u8>| {
            Tensor::from_host(&charges, element, extents, &bytes).unwrap()
        };
        let mask_words = vocabulary.div_ceil(32);
        let mut bindings = plan.bindings();
        let bound = [
            (&logits_port, tensor(Element::f32(), &[rows, vocabulary], f32_bytes(&biased))),
            (
                &identity_port,
                tensor(Element::i32(), &[rows], (0..rows as i32).flat_map(i32::to_le_bytes).collect()),
            ),
        ];
        for (port, tensor) in &bound {
            bindings.set(&charges, port, tensor).unwrap();
        }
        // The sampler's inputs are written into the run's slot, as a
        // drafter's are: no row constrained, zero draws select greedily.
        let mut slot = plan.new_slot(&charges).unwrap();
        slot.write_input(&mask, &vec![0; (rows * mask_words * 4) as usize]).unwrap();
        slot.write_input(&constrained, &vec![0; (rows * 4) as usize]).unwrap();
        slot.write_input(&draws, &vec![0; (rows * 6 * 4) as usize]).unwrap();
        let (outputs, completion) = slot
            .attach(bindings, plan.new_outputs(&charges).unwrap())
            .unwrap()
            .submit()
            .unwrap();
        completion.wait().unwrap();
        let selected = words(&outputs.exported(result_port.tensor()).unwrap().read_to_host().unwrap())
            .map(i32::from_le_bytes)
            .collect::<Vec<_>>();
        let confident = words(&outputs.exported(confidence_port.tensor()).unwrap().read_to_host().unwrap())
            .map(f32::from_le_bytes)
            .collect::<Vec<_>>();
        for row in 0..rows {
            let token = chosen(row);
            assert_eq!(selected[2 * row as usize..][..2], [token as i32, 0], "row {row}");
            let line = |logits: &[f32]| logits[(row * vocabulary) as usize..][..vocabulary as usize].to_vec();
            let expected = softmax_at(&line(&biased), token);
            let unbiased = softmax_at(&line(&readout), token);
            let actual = confident[row as usize];
            assert!(
                (actual - expected).abs() <= 1e-5 + 1e-4 * expected,
                "row {row}: confidence {actual} against the biased logits' {expected}"
            );
            assert!(expected - unbiased > 0.5, "row {row}: the bias decides ({expected} against {unbiased})");
        }
    }

    #[test]
    fn zero_alloc_selection_mask_upload_enforces_constrained_and_unconstrained_rows() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).unwrap();
        let (rows, vocabulary) = (2u64, 300u64);
        let mask_words = vocabulary.div_ceil(32) as usize;
        let extents = [
            ("M", rows),
            ("N", rows),
            ("Sx", rows),
            ("V", vocabulary),
            ("Hn", super::HISTORY_TOKENS),
        ];
        let sample_impl = sample_rows::native_implementation(&device).unwrap().unwrap();
        let sample = sample_rows::native_for_device(
            &device,
            &specialization(
                &sample_impl.statics,
                |fixed| sample_impl.default_specialization(fixed).unwrap(),
                &extents,
            ),
        )
        .unwrap();
        let shape_impl = shape_rows::native_implementation(&device).unwrap().unwrap();
        let shape = shape_rows::native_for_device(
            &device,
            &specialization(
                &shape_impl.statics,
                |fixed| shape_impl.default_specialization(fixed).unwrap(),
                &extents,
            ),
        )
        .unwrap();
        let confidence_impl = token_confidence::native_implementation(&device).unwrap().unwrap();
        let confidence = token_confidence::native_for_device(
            &device,
            &specialization(
                &confidence_impl.statics,
                |fixed| confidence_impl.default_specialization(fixed).unwrap(),
                &extents,
            ),
        )
        .unwrap();

        let mut graph = device.native_graph();
        let logits_port = GraphDraft::port(&mut graph, Element::f32(), &[rows, vocabulary]).unwrap();
        let identity_port = GraphDraft::port(&mut graph, Element::i32(), &[rows]).unwrap();
        let inputs =
            selection_inputs(&mut graph, &sample, &Dim::from(rows), &Dim::from(vocabulary)).unwrap();
        let ports = super::SelectionPorts {
            shaping: None,
            constrained: inputs.constrained.clone(),
            mask: inputs.mask.clone(),
            draws: inputs.draws.clone(),
            temperature: None,
        };
        let result_port = GraphDraft::local_for(
            &mut graph,
            &sample,
            "result",
            &[("M", rows), ("V", vocabulary)],
        )
        .unwrap();
        let confidence_port = GraphDraft::local_for(
            &mut graph,
            &confidence,
            "confidence",
            &[("M", rows), ("N", rows), ("V", vocabulary)],
        )
        .unwrap();
        let mut logits = logits_port.tensor().clone();
        let mut result = result_port.tensor().slice_leading(0, rows);
        let mut confidences = confidence_port.tensor().slice_leading(0, rows);
        select(
            &mut graph,
            SelectionEntries {
                shape: &shape,
                sample: &sample,
                confidence: &confidence,
            },
            &Dim::from(vocabulary),
            &mut logits,
            None,
            identity_port.tensor(),
            &Dim::from(rows),
            false,
            inputs,
            &mut result,
            &mut confidences,
        )
        .unwrap();
        GraphDraft::export(&mut graph, result_port.tensor()).unwrap();
        let plan = GraphDraft::seal(graph).unwrap();

        let charges = seismic::Charges::tally(&device);
        let family = seismic::NativeGraphFamily::new(std::slice::from_ref(&plan), 0).unwrap();
        let mut family_slot = family.new_slot(&charges, &[family.upload_bytes()]).unwrap();

        // Row 0's argmax is token 7, but mask forces token 42.
        // Row 1 is unconstrained and should pick its argmax token 107.
        let mut host_logits = vec![0.0f32; (rows * vocabulary) as usize];
        host_logits[7] = 10.0;
        host_logits[42] = 5.0;
        host_logits[vocabulary as usize + 107] = 10.0;
        let mut row0_mask = vec![0u32; mask_words];
        row0_mask[42 / 32] = 1u32 << (42 % 32);

        let batch = magnitude_batching::TargetBatchUpload {
            class: magnitude_batching::LaunchClass::covering(
                rows as usize,
                1,
                magnitude_batching::Demand::SELECT,
                magnitude_batching::ClassLimits {
                    rows: 64,
                    segments: 64,
                    slots: 64,
                },
            )
            .unwrap(),
            actual_rows: rows as usize,
            actual_slots: 1,
            mask_words,
            mask_count: 1,
            tokens: &[],
            coordinates: &[],
            histories: &[],
            row_slots: &[],
            demand: &[],
            segments: &[],
            bank: &[],
            previous_tape: &[],
            following_bank: &[],
            stop: &[],
            front: &[],
            plane_base: &[],
            out_rows: &[],
            select_rows: &[0, 1],
            draws: &[[0; 6], [0; 6]],
            mask_rows: &[0, -1],
            masks: &[row0_mask.into()],
            shaping: &[],
            history: &[],
        };
        let mut bindings = plan.bindings();
        let logits_tensor =
            Tensor::from_host(&charges, Element::f32(), &[rows, vocabulary], &f32_bytes(&host_logits))
                .unwrap();
        let id_tensor = Tensor::from_host(
            &charges,
            Element::i32(),
            &[rows],
            &(0..rows as i32).flat_map(i32::to_le_bytes).collect::<Vec<_>>(),
        )
        .unwrap();
        bindings.set(&charges, &logits_port, &logits_tensor).unwrap();
        bindings.set(&charges, &identity_port, &id_tensor).unwrap();

        let mut active = family_slot.activate(&plan).unwrap();
        super::write_selection_rows(&batch, &mut active, &ports, &[0, 1], mask_words).unwrap();
        let (outputs, completion) = active
            .attach(bindings, plan.new_outputs(&charges).unwrap())
            .unwrap()
            .submit()
            .unwrap();
        completion.wait().unwrap();

        let selected = words(&outputs.exported(result_port.tensor()).unwrap().read_to_host().unwrap())
            .map(i32::from_le_bytes)
            .collect::<Vec<_>>();
        assert_eq!(selected[0], 42, "constrained row 0 must select masked token 42");
        assert_eq!(selected[2], 107, "unconstrained row 1 must select argmax token 107");
    }
}
