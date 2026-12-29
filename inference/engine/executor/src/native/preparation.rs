use super::specialization::{Specializer, Tuning, UntunedEntries};
use super::readout::{ReadoutRecipe, RecipePreparation};
use super::tuning::streams::{StreamMixDownTuning, StreamMixUpTuning};
use super::tuning::{
    EntryTuning, ModelInputs, TunedEntry, Tuner, TuningLimits, TuningWeights, decode_experts,
    attention::{
        AttentionDecodeK8V4Tuning, AttentionDecodeTuning, AttentionMix, AttentionOutputTuning,
        AttentionPrefillK8V4Tuning, AttentionPrefillTuning, AttentionProjectTuning,
        AttentionRelBiasTuning, AttentionSelection, LowRankQueryProjectTuning,
        PooledProjectInput, PooledProjectTuning, PrefillListing, PrefillRows, history_window,
        picked_rows,
    },
    cases::{DenseExpandTuning, DenseOutputTuning, DenseUpTuning},
    ranged::{EVERY_ROW, narrow_served, union_range},
    general_routed::{
        RoutedDownProjectTuning, RoutedDownTuning, RoutedExpandDecodeTuning, RoutedExpertTilesTuning, RoutedGateUpTuning,
        RoutedGatedTilesTuning, RoutedScatterTuning, RoutedSelectStreamedTuning,
        RoutedSelectTuning, RoutedUpPartTuning, RoutedUpTilesTuning, RoutedUpTuning, routing_shape,
    },
    post_norm::{
        ProjectRowsCaller, ProjectRowsTuning, ProjectSegmentsCaller, ProjectSegmentsTuning,
    },
    readout::{
        DraftRowsTuning, HeadRowsTuning, PreparedProjectionTuning, SampleRowsTuning,
        SelectedRowsTuning, ShapeRowsTuning,
    },
    recurrent::{
        DeltaProductChunkTuning, DeltaProductProjectConvolvedTuning, DeltaProductProjectTuning,
        DeltaProductState, DeltaProductStepConvolvedTuning, DeltaProductStepTuning,
        KimiChunkTuning, KimiProjectTuning, KimiState, KimiStepTuning,
        RecurrentChunkTuning, RecurrentOutputTuning, RecurrentProjectConvolvedTuning,
        RecurrentProjectTuning, RecurrentShape, RecurrentState, RecurrentStepConvolvedTuning,
        RecurrentStepTuning,
    },
    routed::{
        RoutedChoicesTuning, RoutedCombineTuning, RoutedExpandTuning, RoutedExpertsTuning,
        RoutedGateUpPartTuning, RoutedGroupTuning, RoutedOutputProjectTuning, RoutedOutputTuning,
        RoutedRouteSharedTuning, RoutedRouteStreamedTuning, RoutedRouteTuning, RoutedShape, DECODE_SERVED, GROUPED_SERVED,
    },
    short_conv::{ShortConvOutputTuning, ShortConvProjectTuning},
    state_space::{
        StateSpaceChunkTuning, StateSpaceOutputTuning, StateSpaceProjectTuning, StateSpaceState,
        StateSpaceStepTuning,
    },
    vision::{VisionLinearTuning, VisionPatchStemTuning},
};
use super::*;
use crate::operators::attention::pooled::Pooling;
use crate::operators::gated_delta::graph::StepForm;
use crate::operators::routed::fused_graph::DecodeForm;
use crate::operators::streams::{BlockStreams, SinkhornBinding, SiteEntryBindings, StaticBinding};
use crate::programs::invocation_demand::{GraphInvocationDemand, InvocationCounts};
use crate::{
    DenseBinding, DraftProgramPlan, DrafterProgramPlan, GeneralRoutedBinding, HeadProgramPlan,
    ModelLoadPlan, ReadoutHead, RecurrentForm, SharedHeadProgramPlan, ShortConvBinding,
    StateSpaceBinding, SublayerTail,
};
use magnitude_family_contracts::{
    ModelDefinition, SublayerIndex, WeightKind, WeightScope,
};
use magnitude_kernels::{
    attention_append_dense, attention_rel_bias, block_fwht_256, candidate_blocks, candidate_rows,
    cluster_token_rows,
    conditioning_overlay, corrector_attention,
    corrector_factors, corrector_features, corrector_nodes, corrector_path, corrector_rows,
    draft_convolve_input, draft_convolve_residual, draft_convolve_residual_norm, draft_gated_rows,
    draft_select_chain, draft_top_k, feature_copy,
    feature_rows, gated_delta_splice_ab, gated_post_norm_residual, glu_rows, import_dense,
    indexer_keys, indexer_score, moe_tail,
    ngram_add, ngram_gate,
    ngram_inject, ngram_rows, pool_rows, rows_topk, scale_inject, select_unit_segments, unit_reads,
    packing_bound,
    per_layer_inputs, place_logits_rows, post_norm_residual, repack_weight, repeat_rows,
    routed_down_norm_combine, routed_expert_norm,
    select_compact_rows, selection_notice, shortlist_token_rows, guess_chain, stored_rows,
    stream_collapse, stream_group_rms, stream_join, stream_mix_activate, stream_mix_sinkhorn,
    stream_mix_up_collapse, stream_read_static, tap_rows,
    token_confidence, widen_rows,
};
use seismic::KernelRequest;
use super::RangedKernels;
use std::collections::HashSet;
use std::ops::Range;
use std::{cell::RefCell, rc::Rc};
/// Each recipe's formed levels, by the programs they are.
type ReadoutRecipeStates = Rc<RefCell<HashMap<String, RecipePreparation>>>;

/// The active drafter's prepared kernels, mutually exclusive by construction.
#[derive(Debug)]
pub(super) enum PreparedDrafter {
    Head(Box<HeadKernels>),
    SharedHead(Box<SharedHeadKernels>),
    Draft(Box<DraftKernels>),
}

/// The phase-one catalog. Every handle is prepared before qualification and
/// retained for warm calls; this type has no API capable of preparing again.
#[derive(Debug)]
pub(super) struct NativePreparationCache {
    pub(super) owner: Tensor,
    pub(super) import: ImportKernels,
    pub(super) glue: GlueKernels,
    pub(super) target: TargetKernels,
    pub(super) attention_rel_bias: Option<NativeKernel<attention_rel_bias::Entry>>,
    pub(super) block_attn_res_projects:
        HashMap<ProjectRowsKey, RangedKernels<project_rows::Entry>>,
    pub(super) block_attn_res_segments:
        HashMap<ProjectSegmentsKey, RangedKernels<magnitude_kernels::project_segments::Entry>>,
    pub(super) drafter: Option<PreparedDrafter>,
    pub(super) vision: Option<VisionKernels>,
    pub(super) tuned: Vec<TunedEntry>,
    /// Units prepared at their canonical defaults for want of a stored
    /// tuning record.
    pub(super) unprepared: usize,
    pub(super) readout_choices: Vec<crate::ReadoutClassChoice>,
}

/// Everything program preparation reads.
pub(super) struct PreparationInputs<'a> {
    /// What preparation allocates through, on its device: the programs'
    /// claim.
    pub charges: &'a seismic::Charges,
    pub plan: &'a ProgramPlan,
    pub load: &'a ModelLoadPlan,
    pub limits: TuningLimits,
    pub tuning: TuningContext<'a>,
    /// What a search is held to, read live; a load, which never searches,
    /// has none.
    pub room: Option<&'a dyn super::tuning::TuningRoom>,
    pub selection_limits: crate::ResourceLimits,
    pub method: crate::PlannedMethod,
    pub graph_demand: GraphInvocationDemand,
    /// Optional absolute wall-clock search cutoff independent of
    /// `tuning.settings.budget` (which remains part of cache-key identity).
    /// Used by multi-rank search to enforce one shared allowance across ranks
    /// even across census time, without altering record keys.
    pub cutoff: Option<std::time::Instant>,
}

/// Prepare one entry without tuning parameters ([`seismic::Untuned`]).
/// Evaluates to `Option`: `None` during a count or a listing.
macro_rules! fixed {
    ($spec:expr, $module:ident, $bindings:expr, $elements:expr) => {
        fixed!($spec, $module, $bindings, $elements, statics & [])
    };
    ($spec:expr, $module:ident, $bindings:expr, $elements:expr, statics $statics:expr) => {
        $spec.fixed(&$bindings, $statics, $module::native_entry_with($elements))?
    };
    ($spec:expr, $module:ident, $bindings:expr) => {
        $spec.fixed(&$bindings, &[], $module::native_entry())?
    };
}

/// The layers each binding is prepared for, in model order. Tuning cases
/// rotate through these layers' resident weights.
struct BindingLayers<K> {
    layers: HashMap<K, Vec<WeightScope>>,
}

impl<K: Copy + Eq + std::hash::Hash> BindingLayers<K> {
    fn of(bindings: impl IntoIterator<Item = (K, WeightScope)>) -> Self {
        let mut layers: HashMap<K, Vec<WeightScope>> = HashMap::new();
        for (binding, scope) in bindings {
            layers.entry(binding).or_default().push(scope);
        }
        Self { layers }
    }

    fn scopes(&self, binding: K) -> Vec<WeightScope> {
        self.layers[&binding].clone()
    }
}

/// Each distinct binding of `bindings` in order of first appearance, with
/// the layers it is prepared for in model order.
fn ordered_layers<K: Eq>(
    bindings: impl IntoIterator<Item = (K, WeightScope)>,
) -> Vec<(K, Vec<WeightScope>)> {
    let mut ordered: Vec<(K, Vec<WeightScope>)> = Vec::new();
    for (binding, scope) in bindings {
        match ordered.iter_mut().find(|(known, _)| *known == binding) {
            Some((_, scopes)) => scopes.push(scope),
            None => ordered.push((binding, vec![scope])),
        }
    }
    ordered
}

/// The scope of sublayer `sublayer` (0 the mixer, 1 the feed-forward) of
/// target block `index`.
fn sublayer_scope(index: usize, sublayer: u32) -> WeightScope {
    WeightScope::TargetSublayer(SublayerIndex {
        block: u32::try_from(index).expect("block count fits u32"),
        sublayer,
    })
}

fn head_scope(index: usize) -> WeightScope {
    WeightScope::HeadBlock(u32::try_from(index).expect("head block count fits u32"))
}

fn head_sublayer_scope(index: usize, sublayer: u32) -> WeightScope {
    WeightScope::HeadSublayer(SublayerIndex {
        block: u32::try_from(index).expect("head block count fits u32"),
        sublayer,
    })
}

impl NativePreparationCache {
    /// A load's preparation: one walk forms every entry at the choice its
    /// stored tuning record names, or at its canonical default where no
    /// record is stored, when the load serves defaults; a load that reports
    /// such units ends at the first with [`CatalogFailure::Unprepared`].
    /// Nothing is searched, measured or published.
    pub(super) fn prepare_programs(
        inputs: PreparationInputs<'_>,
        unprepared: super::tuning::UnpreparedUnits,
    ) -> Result<Self, CatalogFailure> {
        let PreparationInputs {
            charges,
            plan,
            load,
            limits,
            tuning,
            room: _,
            selection_limits,
            method,
            graph_demand,
            cutoff: _,
        } = inputs;
        let device = &charges.device();
        let _sizing = crate::programs::graph::sizing::SizingScope::enter_with_device(Some(
            *device.properties(),
        ));
        let began = std::time::Instant::now();
        let owner = AttestedPrograms::owner(charges)?;
        let objective = super::tuning::Objective::new(graph_demand.terms.clone());
        let walks = Walks {
            plan,
            definition: tuning.definition,
            load,
            limits,
            epsilon: epsilon(tuning.definition)?,
            recipe_states: ReadoutRecipeStates::default(),
            selection_limits: Some(selection_limits),
            method: Some(method),
            graph_demand: Some(Rc::new(graph_demand)),
        };
        let invocations = invocation_demand(&walks, device, load, objective)?;
        let demanded = began.elapsed();
        let forming = device.programs_formed();
        // Phase 1: walk the model once without compiling to resolve all stored
        // tuning choices (failing fast on `UnpreparedUnits::Report`) and
        // collect every unique `(entry, elements, specialization)` formation.
        let mut collector = Specializer::collect(device);
        let _ = imports(&mut collector, plan)?;
        let (mut collected, tuner) = {
            let mut collection = walks.preparation(
                collector,
                Tuning::Tuner(Box::new(Tuner::serve(
                    charges,
                    tuning,
                    limits,
                    TuningWeights::deferred(charges, load, tuning.weights),
                    invocations,
                    unprepared,
                ))),
            );
            let _ = collection.walk(plan)?;
            (collection.spec.into_collected(), collection.tuning.into_tuner())
        };
        // Phase 2: form all unique programs in parallel across the device's
        // formation worker pool, reporting `TuningEvent::Compiling` progress
        // whenever any programs actually compile (warm 0-compile loads stay
        // cleanly on `Initializing`).
        let formations = collected.take_formations();
        let workers = device
            .staffed_workers()
            .unwrap_or_else(|| device.formation_workers());
        let prepared_kernels =
            form_planned_in_parallel(device, &workers, formations, tuning.observer)?;
        // Phase 3: assemble the typed catalog from the already-formed kernel
        // map and already-resolved tuner choices (O(1) map lookups).
        let (
            import,
            glue,
            target,
            attention_rel_bias,
            block_attn_res_projects,
            block_attn_res_segments,
            drafter,
            vision,
            tuned,
            unprepared,
            readout_choices,
        ) = {
            let mut spec = collected.into_prepare(prepared_kernels);
            let import = imports(&mut spec, plan)?;
            let mut preparation = walks.preparation(spec, Tuning::Tuner(tuner));
            let glue = preparation.walk(plan)?;
            let Preparation {
                tuning,
                target,
                attention_rel_bias,
                block_attn_res_projects,
                block_attn_res_segments,
                drafter,
                vision,
                readout_choices,
                ..
            } = preparation;
            let tuner = tuning.into_tuner();
            let unprepared = tuner.unprepared();
            (
                import,
                glue,
                target,
                attention_rel_bias,
                block_attn_res_projects,
                block_attn_res_segments,
                drafter,
                vision,
                (*tuner).conclude(),
                unprepared,
                readout_choices,
            )
        };
        let formed = device.programs_formed();
        tracing::info!(
            "programs walked in {:.2} s: imports and launch demand {:.2} s, serving walk {:.2} s, \
             forming {} programs in {:.2} s of its threads: {} compiled, {} stored loads that \
             missed (damaged, or declined by the platform)",
            began.elapsed().as_secs_f64(),
            demanded.as_secs_f64(),
            (began.elapsed() - demanded).as_secs_f64(),
            formed.programs - forming.programs,
            formed.seconds - forming.seconds,
            formed.compiles - forming.compiles,
            formed.load_misses - forming.load_misses,
        );
        Ok(Self {
            readout_choices,
            owner,
            import,
            glue,
            target,
            attention_rel_bias,
            block_attn_res_projects,
            block_attn_res_segments,
            drafter,
            vision,
            tuned,
            unprepared,
        })
    }

    /// The search: every unit without a stored tuning record is searched on
    /// the device within the tuning budget and its record published. A count
    /// walk finds those units and their launches, and the entries without
    /// tuning parameters; the mandatory phase forms and publishes each
    /// unit's canonical default and forms those entries; a census walk
    /// collects the units with optional work, which are then searched
    /// together within the tuning time left. Each walk's preparation ends
    /// with its walk: the tuner, which borrows the import kernels, passes on
    /// to the next. No walk prepares the choices for serving: a load does,
    /// from the records. Returns every unit's outcome.
    ///
    /// The vision projections, whose objective term is their own, are
    /// searched apart, after the text's units and within a tuning budget of
    /// their own, as the second search of the one tuning run: the text's
    /// search is the same with or without a vision program ([`Search`]).
    pub(super) fn search_programs(
        inputs: PreparationInputs<'_>,
    ) -> Result<Vec<TunedEntry>, CatalogFailure> {
        let PreparationInputs {
            charges,
            plan,
            load,
            limits,
            tuning,
            room,
            selection_limits,
            method,
            graph_demand,
            cutoff,
        } = inputs;
        let device = &charges.device();
        let _sizing = crate::programs::graph::sizing::SizingScope::enter_with_device(Some(
            *device.properties(),
        ));
        // Collect import formations lazily without compiling them serially; the
        // first round's `enter_census_with_imports` compiles them in parallel
        // on the worker pool under `TuningEvent::Compiling` progress before any
        // tuning input is built.
        let mut deferred_imports = Some(collect_imports(device, plan)?);
        let objective = super::tuning::Objective::new(graph_demand.terms.clone());
        let walks = Walks {
            plan,
            definition: tuning.definition,
            load,
            limits,
            epsilon: epsilon(tuning.definition)?,
            recipe_states: ReadoutRecipeStates::default(),
            selection_limits: Some(selection_limits),
            method: Some(method),
            graph_demand: Some(Rc::new(graph_demand)),
        };
        let invocations = invocation_demand(&walks, device, load, objective)?;
        let mut formed = HashSet::new();
        let mut rounds = |mut tuner, search: Search| {
            // The search runs in rounds on one tuning clock and budget. A
            // round whose search replaced a choice a dependant was counted
            // at (`Tuner::stale`) is followed by one that counts it at the
            // replacement and forms and searches it there; nothing else is
            // counted again.
            loop {
                let round_imports = deferred_imports.take().unwrap_or_default();
                let (mut searched, round_formed) = walks.search_round(
                    device,
                    tuner,
                    std::mem::take(&mut formed),
                    round_imports,
                    search,
                )?;
                formed = round_formed;
                if !searched.stale() {
                    break Ok::<_, CatalogFailure>(searched);
                }
                searched.enter_recount();
                tuner = searched;
            }
        };
        // One tuning run: the text search, then the vision search of a
        // model that sees images, each within the tuning budget from when it
        // begins, on one clock whose progress is over both.
        let searches = if plan.vision().is_some() { 2 } else { 1 };
        let mut tuner = Tuner::count(
            charges,
            tuning,
            limits,
            TuningWeights::deferred(charges, load, tuning.weights),
            invocations,
        )
        .held_to(room)
        .searches(searches);
        if let Some(cutoff) = cutoff {
            tuner = tuner.with_cutoff(cutoff);
        }
        let mut searched = rounds(Box::new(tuner), Search::Text)?;
        if plan.vision().is_some() {
            searched.enter_next_search();
            searched = rounds(searched, Search::Vision)?;
        }
        // The tuner borrows the import kernels: it ends here, before them.
        Ok((*searched).conclude())
    }
}

/// The logical calls of every tuned entry, collected by a metadata-only walk
/// before any tuner reads a record or opens a search: the same operator walk
/// under the same settings, so every key it records is the key the tuner
/// looks up. Physical weight provenance is absent from this map's role and
/// frequency decisions.
fn invocation_demand(
    walks: &Walks<'_>,
    device: &Device,
    load: &ModelLoadPlan,
    objective: super::tuning::Objective,
) -> Result<super::specialization::InvocationDemand, CatalogFailure> {
    let model = ModelInputs {
        definition: walks.definition,
        limits: walks.limits,
        load,
    };
    let (_, served) = walks.walk(
        Specializer::count(device),
        Tuning::served_ranges(model),
        None,
    )?;
    let (_, demand) = walks.walk(
        Specializer::count(device),
        Tuning::demand(model, device, objective, served.into_served_rows()),
        None,
    )?;
    Ok(demand.into_invocations())
}

/// Form every collected unique `(entry, elements, specialization)` kernel in
/// parallel across `workers`. Emits [`super::tuning::TuningEvent::Compiling`]
/// progress once any program actually compiles (leaving warm 0-compile loads
/// cleanly in `Initializing`).
fn form_planned_in_parallel<'a>(
    device: &Device,
    workers: &seismic::Workers,
    formations: Vec<super::specialization::PlannedFormation<'a>>,
    observer: &dyn super::tuning::TuningObserver,
) -> Result<super::specialization::PreparedKernelMap, CatalogFailure> {
    let total = formations.len();
    let mut prepared = super::specialization::PreparedKernelMap::with_capacity(total);
    if total == 0 {
        return Ok(prepared);
    }
    let compiles_before = device.programs_formed().compiles;
    let mut reported_compiling = false;
    let slots: Vec<std::sync::Mutex<Option<super::specialization::PlannedFormation<'a>>>> =
        formations
            .into_iter()
            .map(|formation| std::sync::Mutex::new(Some(formation)))
            .collect();
    let chunk_size = ((workers.width() + 1) * 2).max(8);
    for chunk in slots.chunks(chunk_size) {
        let outcomes = workers.each(chunk, |slot| {
            let formation = slot
                .lock()
                .expect("a planned formation is taken once")
                .take()
                .expect("a planned formation runs once");
            formation()
        });
        for outcome in outcomes {
            let (key, kernel) = outcome?;
            prepared.insert(key, kernel);
        }
        if !reported_compiling && device.programs_formed().compiles > compiles_before {
            reported_compiling = true;
        }
        if reported_compiling {
            observer.event(&super::tuning::TuningEvent::Compiling {
                completed: prepared.len(),
                total,
            });
        }
    }
    Ok(prepared)
}

/// The requests of the native kernels preparing `plan` on `backend` prepares,
/// named without a device: the weight-import entries and the entries the
/// program walk prepares, each once, in walk order.
pub(crate) fn kernel_requests(
    backend: BackendName,
    plan: &ProgramPlan,
    definition: &ModelDefinition,
    load: &ModelLoadPlan,
    limits: TuningLimits,
) -> Result<Vec<KernelRequest>, CatalogFailure> {
    let mut spec = Specializer::list(backend);
    imports(&mut spec, plan)?;
    let walks = Walks {
        plan,
        definition,
        load,
        limits,
        epsilon: epsilon(definition)?,
        recipe_states: ReadoutRecipeStates::default(),
        selection_limits: None,
        method: None,
        graph_demand: None,
    };
    let (spec, _) = walks.walk(
        spec,
        Tuning::Listing(ModelInputs {
            definition,
            limits,
            load,
        }),
        None,
    )?;
    let mut seen = HashSet::new();
    Ok(spec
        .into_requests()
        .into_iter()
        .filter(|request| seen.insert(request.clone()))
        .collect())
}

/// Every admitted definition normalizes with one epsilon, which the
/// readout's final norm states.
fn epsilon(definition: &ModelDefinition) -> Result<f32, CatalogFailure> {
    crate::programs::graph::readout::readout_epsilon(&definition.decoder).map_err(|outcome| {
        CatalogFailure::Preparation {
            entry: "normalization",
            bindings: "decoder epsilon".into(),
            outcome,
        }
    })
}

/// Collect lazy formations of `plan`'s unique weight-import kernels so a search
/// can compile them in parallel inside `Tuner::enter_census_with_imports` under
/// `TuningEvent::Compiling` progress rather than serially before the count walk.
fn collect_imports<'a>(
    device: &'a Device,
    plan: &ProgramPlan,
) -> Result<super::import::DeferredImports<'a>, CatalogFailure> {
    use seismic::Entry as _;
    let spec = Specializer::count(device);
    let mut deferred = super::import::DeferredImports::default();
    let mut seen_dense = HashSet::new();
    let mut seen_repack = HashSet::new();
    let mut seen_bound = HashSet::new();
    for slot in plan.imports() {
        match *slot {
            ImportProgramSlot::Dense { source, resident } => {
                if !seen_dense.insert((source, resident)) {
                    continue;
                }
                let bindings = dense_binding_name(source, resident);
                let entry = import_dense::native_entry_with(import_dense::Elements {
                    E: Element::dense(source),
                    U: Element::dense(resident),
                });
                let specialization = spec.fixed_specialization(&bindings, &[], &entry)?;
                deferred.push(Box::new(move || {
                    super::specialization::prepare_program(device, entry, &specialization)
                        .map(|kernel| super::import::FormedImport::Dense((source, resident), kernel))
                        .map_err(|error| CatalogFailure::Preparation {
                            entry: import_dense::Entry::NAME,
                            bindings,
                            outcome: error.to_string(),
                        })
                }));
            }
            ImportProgramSlot::Repack { source, resident } => {
                if crate::planning::packing_run(resident).is_some() && seen_bound.insert(resident) {
                    let bindings = resident.name().to_owned();
                    let entry =
                        packing_bound::native_entry_with(packing_bound::Elements { W: resident });
                    let specialization = spec.fixed_specialization(&bindings, &[], &entry)?;
                    deferred.push(Box::new(move || {
                        super::specialization::prepare_program(device, entry, &specialization)
                            .map(|kernel| {
                                super::import::FormedImport::PackingBound(resident, kernel)
                            })
                            .map_err(|error| CatalogFailure::Preparation {
                                entry: packing_bound::Entry::NAME,
                                bindings,
                                outcome: error.to_string(),
                            })
                    }));
                }
                if !seen_repack.insert((source, resident)) {
                    continue;
                }
                let bindings = element_binding_name(source, resident);
                let entry = repack_weight::native_entry_with(repack_weight::Elements {
                    E: source,
                    U: resident,
                });
                let specialization = spec.fixed_specialization(&bindings, &[], &entry)?;
                deferred.push(Box::new(move || {
                    super::specialization::prepare_program(device, entry, &specialization)
                        .map(|kernel| {
                            super::import::FormedImport::Repack((source, resident), kernel)
                        })
                        .map_err(|error| CatalogFailure::Preparation {
                            entry: repack_weight::Entry::NAME,
                            bindings,
                            outcome: error.to_string(),
                        })
                }));
            }
        }
    }
    Ok(deferred)
}

/// Prepare the weight-import entries of `plan`'s import slots.
pub(super) fn imports(
    spec: &mut Specializer<'_>,
    plan: &ProgramPlan,
) -> Result<ImportKernels, CatalogFailure> {
    let mut import = ImportKernels {
        import_dense: HashMap::new(),
        repack_weight: HashMap::new(),
        packing_bound: HashMap::new(),
    };
    for slot in plan.imports() {
        match *slot {
            ImportProgramSlot::Dense { source, resident } => {
                if import.import_dense.contains_key(&(source, resident)) {
                    continue;
                }
                let bindings = dense_binding_name(source, resident);
                if let Some(kernel) = fixed!(
                    spec,
                    import_dense,
                    bindings,
                    import_dense::Elements {
                        E: Element::dense(source),
                        U: Element::dense(resident),
                    }
                ) {
                    import.import_dense.insert((source, resident), kernel);
                }
            }
            ImportProgramSlot::Repack { source, resident } => {
                // A resident element with a packing bound makes it with its
                // own entry after every import into it.
                if crate::planning::packing_run(resident).is_some()
                    && !import.packing_bound.contains_key(&resident)
                {
                    if let Some(kernel) = fixed!(
                        spec,
                        packing_bound,
                        resident.name().to_owned(),
                        packing_bound::Elements { W: resident }
                    ) {
                        import.packing_bound.insert(resident, kernel);
                    }
                }
                if import.repack_weight.contains_key(&(source, resident)) {
                    continue;
                }
                let bindings = element_binding_name(source, resident);
                if let Some(kernel) = fixed!(
                    spec,
                    repack_weight,
                    bindings,
                    repack_weight::Elements {
                        E: source,
                        U: resident,
                    }
                ) {
                    import.repack_weight.insert((source, resident), kernel);
                }
            }
        }
    }
    Ok(import)
}

/// The selected-row counts of a reader whose selections are row classes up
/// to `bound`.
fn selected_row_classes(bound: usize) -> Vec<u64> {
    magnitude_batching::row_classes(bound)
        .into_iter()
        .map(|rows| rows as u64)
        .collect()
}

/// What every walk of one preparation shares: the program and model it
/// walks, the settings each walk is prepared under, and the launches a
/// tuned walk's units are weighed by. The one maker of a [`Preparation`].
struct Walks<'p> {
    plan: &'p ProgramPlan,
    definition: &'p ModelDefinition,
    load: &'p ModelLoadPlan,
    limits: TuningLimits,
    epsilon: f32,
    recipe_states: ReadoutRecipeStates,
    selection_limits: Option<crate::ResourceLimits>,
    method: Option<crate::PlannedMethod>,
    /// None for a listing, which weighs nothing.
    graph_demand: Option<Rc<GraphInvocationDemand>>,
}

impl Walks<'_> {
    /// The preparation of one walk under `spec` and `tuning`.
    fn preparation<'a>(&self, spec: Specializer<'a>, tuning: Tuning<'a>) -> Preparation<'a> {
        Preparation {
            limits: self.limits,
            graph_demand: self.graph_demand.clone(),
            spec,
            tuning,
            recipe_states: self.recipe_states.clone(),
            selection_limits: self.selection_limits,
            method: self.method,
            readout_choices: Vec::new(),
            readout_packed: HashSet::new(),
            epsilon: self.epsilon,
            hidden: self.definition.decoder.hidden,
            vocabulary: self.load.target_readout_vocabulary(&self.definition.decoder),
            drafter_vocabulary: self.definition.decoder.active_vocabulary(),
            block_attn_res: matches!(
                self.definition.decoder.residual,
                magnitude_family_contracts::ResidualForm::BlockAttention { .. }
            ),
            target: TargetKernels::default(),
            attention_rel_bias: None,
            block_attn_res_projects: HashMap::new(),
            block_attn_res_segments: HashMap::new(),
            resident_routes: HashMap::new(),
            resident_selects: HashMap::new(),
            resident_plain_routes: HashMap::new(),
            resident_outputs: HashMap::new(),
            resident_downs: HashMap::new(),
            resident_choices: HashMap::new(),
            resident_gate_ups: HashMap::new(),
            resident_ups: HashMap::new(),
            drafter: self.plan.drafter().map(|drafter| match drafter {
                DrafterProgramPlan::Head(_) => PreparedDrafter::Head(Box::default()),
                DrafterProgramPlan::SharedHead(_) => PreparedDrafter::SharedHead(Box::default()),
                DrafterProgramPlan::Draft(_) => PreparedDrafter::Draft(Box::default()),
            }),
            vision: self.plan.vision().map(|_| VisionKernels::default()),
            search: None,
            served_rows: EVERY_ROW,
        }
    }

    /// One walk that keeps none of the kernels it meets: its specializer
    /// and tuning, walked over the entries of `search`, or every entry.
    fn walk<'a>(
        &self,
        spec: Specializer<'a>,
        tuning: Tuning<'a>,
        search: Option<Search>,
    ) -> Result<(Specializer<'a>, Tuning<'a>), CatalogFailure> {
        let mut preparation = self.preparation(spec, tuning);
        preparation.search = search;
        match search {
            None | Some(Search::Text) => preparation.walk(self.plan).map(drop)?,
            Some(Search::Vision) => preparation.vision(self.plan)?,
        }
        let Preparation { spec, tuning, .. } = preparation;
        Ok((spec, tuning))
    }

    /// One round of the search, each of its walks in a frame of its own:
    /// the count, which also collects every entry without tuning parameters
    /// but those of `formed`; the census; the search of the censused units;
    /// and, with a development survey installed, the survey; each over the
    /// entries of `search`. Returns the searched tuner and every entry formed
    /// by this round or those before.
    fn search_round<'a>(
        &self,
        device: &'a Device,
        tuner: Box<Tuner<'a>>,
        formed: HashSet<KernelRequest>,
        imports: super::import::DeferredImports<'a>,
        search: Search,
    ) -> Result<(Box<Tuner<'a>>, HashSet<KernelRequest>), CatalogFailure> {
        let (counted, untuned) = self.count(device, tuner, formed, search)?;
        let formed = untuned.formed();
        let mut searched = self.census(device, counted, untuned, imports, search)?;
        searched.run_search()?;
        #[cfg(feature = "tuning-survey")]
        let searched = if !super::tuning::survey::installed() {
            searched
        } else {
            self.survey(device, searched, search)?
        };
        Ok((searched, formed))
    }

    /// A round's count: it also collects every entry without tuning
    /// parameters but those of `formed`, which the mandatory phase forms
    /// with the units' canonical programs, so a load after the search forms
    /// nothing the search did not.
    fn count<'a>(
        &self,
        device: &'a Device,
        tuner: Box<Tuner<'a>>,
        formed: HashSet<KernelRequest>,
        search: Search,
    ) -> Result<(Box<Tuner<'a>>, UntunedEntries<'a>), CatalogFailure> {
        let (spec, tuning) = self.walk(
            Specializer::count_untuned(device, formed),
            Tuning::Tuner(tuner),
            Some(search),
        )?;
        Ok((tuning.into_tuner(), spec.into_untuned()))
    }

    /// A round's census of the units with optional work, once the count's
    /// mandatory phase formed `untuned`, `imports`, and every unit's canonical
    /// default.
    fn census<'a>(
        &self,
        device: &Device,
        mut counted: Box<Tuner<'a>>,
        untuned: UntunedEntries<'a>,
        imports: super::import::DeferredImports<'a>,
        search: Search,
    ) -> Result<Box<Tuner<'a>>, CatalogFailure> {
        counted.enter_census_with_imports(untuned, imports)?;
        let (_, tuning) = self.walk(
            Specializer::count(device),
            Tuning::Tuner(counted),
            Some(search),
        )?;
        Ok(tuning.into_tuner())
    }

    /// A development survey measures the units it owns in the search's
    /// process, after the round's search: one walk that forms nothing and
    /// reads every settled unit's published choice, before the search checks
    /// whether a prerequisite's choice left a dependant stale.
    #[cfg(feature = "tuning-survey")]
    fn survey<'a>(
        &self,
        device: &Device,
        searched: Box<Tuner<'a>>,
        search: Search,
    ) -> Result<Box<Tuner<'a>>, CatalogFailure> {
        let (_, tuning) =
            self.walk(Specializer::count(device), Tuning::Tuner(searched), Some(search))?;
        Ok(tuning.into_tuner())
    }
}

struct Preparation<'a> {
    limits: TuningLimits,
    graph_demand: Option<Rc<GraphInvocationDemand>>,
    spec: Specializer<'a>,
    tuning: Tuning<'a>,
    recipe_states: ReadoutRecipeStates,
    selection_limits: Option<crate::ResourceLimits>,
    method: Option<crate::PlannedMethod>,
    readout_choices: Vec<crate::ReadoutClassChoice>,
    /// Candidate scopes a reader's recipe left packed: no reader of them
    /// may store them as planes.
    readout_packed: HashSet<WeightScope>,
    epsilon: f32,
    /// Model width: the static dimension of the feature readout.
    hidden: u64,
    /// The target's readout vocabulary: rank-local sharded target readout
    /// width on `P >= 2`, or the full active vocabulary on `P == 1`.
    vocabulary: u64,
    /// The drafter's readout vocabulary: always the full unsharded active
    /// vocabulary (`definition.decoder.active_vocabulary()`), since rank-0
    /// drafters run unsharded over the complete token space even when target
    /// readout is vocab-sharded across ranks.
    drafter_vocabulary: u64,
    block_attn_res: bool,
    target: TargetKernels,
    attention_rel_bias: Option<NativeKernel<attention_rel_bias::Entry>>,
    block_attn_res_projects: HashMap<ProjectRowsKey, RangedKernels<project_rows::Entry>>,
    block_attn_res_segments:
        HashMap<ProjectSegmentsKey, RangedKernels<magnitude_kernels::project_segments::Entry>>,
    /// The tuning case of each fused binding's resident decode route over
    /// every row it serves, whose ranges a streamed layer's route follows
    /// (`Self::bank_route`).
    resident_routes: HashMap<RoutedBinding, RoutedRouteSharedTuning>,
    /// The tuning case of each general binding's resident selection: the
    /// unit a streamed layer's selection follows.
    resident_selects: HashMap<GeneralRoutedBinding, RoutedSelectTuning>,
    /// Resident plain-input (`LowRankGated` `HyperConnections`) general routed
    /// layers' route tunings, reused with `S = 0` when preparing
    /// `routed_route_streamed` for streamed banks.
    resident_plain_routes: HashMap<GeneralRoutedBinding, RoutedRouteSharedTuning>,
    /// Each fused binding's resident output over every row it serves, whose
    /// ranges a streamed layer's combine with the CPU site follows.
    resident_outputs: HashMap<RoutedBinding, RoutedOutputTuning>,
    /// Each general binding's resident down over every row it serves, whose
    /// ranges a streamed layer's combine with the CPU site follows.
    resident_downs: HashMap<GeneralRoutedBinding, RoutedDownTuning>,
    /// Each fused binding's resident choices' gate/up, which a streamed
    /// layer's gate/up passes follow.
    resident_choices: HashMap<RoutedBinding, RoutedChoicesTuning>,
    /// Each gated general binding's resident gate/up, which a streamed
    /// layer's gate/up passes follow.
    resident_gate_ups: HashMap<GeneralRoutedBinding, RoutedGateUpTuning>,
    resident_ups: HashMap<GeneralRoutedBinding, RoutedUpTuning>,
    drafter: Option<PreparedDrafter>,
    vision: Option<VisionKernels>,
    /// The search whose units the walk prepares; none for a walk of every
    /// entry (a load's, a demand walk or a listing).
    search: Option<Search>,
    /// The reachable row-count range of the graph call site currently being
    /// prepared, derived from its shape contracts.
    served_rows: Range<u64>,
}

/// Reachable row-count ranges of a separate draft's non-injection passes,
/// derived from `draft_graph_classes` shape contracts.
#[derive(Clone, Debug)]
struct DraftServedBounds {
    block: Range<u64>,
    outputs: Range<u64>,
    mask_outputs: Range<u64>,
    slots: Range<u64>,
    max_mask_outputs: u64,
}

/// One search of the units of a load. The vision projections tune by an
/// objective term of their own, so they are searched apart from the text's
/// units, after them and within a tuning budget of their own
/// (`search_programs`): the text's search is the same with or without a
/// vision program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Search {
    /// Every entry but the vision projections.
    Text,
    /// The vision projections alone.
    Vision,
}

impl<'a> Preparation<'a> {
    /// Store `scope` as its planes when its head admits them and the
    /// backend has their kernels (`super::readout`): this reader's
    /// selections of up to the backend's `certified_rows` run the certified
    /// levels, its other reads the planes' full pass. `selected_rows` are
    /// the reader's selection classes. Every reader of a scope reads the one
    /// form it is stored in.
    #[allow(clippy::too_many_arguments)]
    fn qualified_readout(
        &mut self,
        scope: WeightScope,
        norm_scope: WeightScope,
        norm: Element,
        activation: Element,
        vocabulary: u64,
        prepared: bool,
        selected_rows: Vec<u64>,
        canonical: Option<ProjectionKernels>,
    ) -> Result<Option<ProjectionKernels>, CatalogFailure> {
        if self
            .selection_limits
            .is_none_or(|limits| limits.exported_logits_rows != 0)
        {
            return Ok(None);
        }
        let Some(device) = self.tuning.device() else {
            return Ok(None);
        };
        let device = &device;
        let backend = device.backend();
        if !crate::programs::graph::readout::reads_progressive_heads(backend)
            .map_err(|outcome| CatalogFailure::Preparation {
                entry: "readout_recipe",
                bindings: format!("{scope:?}"),
                outcome,
            })?
        {
            return Ok(None);
        }
        let model = self.tuning.model();
        let Some(rest) = model.load.readout_candidates().iter().find(|plan| {
            plan.role
                == magnitude_family_contracts::WeightRole {
                    scope,
                    kind: WeightKind::OutputPlane(
                        magnitude_family_contracts::ProgressivePlane::Rest,
                    ),
                }
        }) else {
            return Ok(None);
        };
        let failure = |outcome| CatalogFailure::Preparation {
            entry: "readout_recipe",
            bindings: format!("{scope:?}"),
            outcome,
        };
        let depth = rest
            .progressive_depth()
            .expect("a progressive plane has a code depth");
        let scale_extent = model
            .scale_extent(scope, WeightKind::Output)
            .map_err(failure)?;
        let packed =
            super::tuning::weight_plan(model.load, scope, WeightKind::Output).map_err(failure)?;
        let [stored_vocabulary, hidden] = packed.shape[..] else {
            return Err(failure(format!(
                "output projection shape {:?} is not a matrix",
                packed.shape
            )));
        };
        let (parts, norm_extent) = model.readout_form(norm_scope, hidden).map_err(failure)?;
        let recipe = ReadoutRecipe {
            norm,
            activation,
            vocabulary: stored_vocabulary.min(vocabulary),
            hidden,
            parts,
            norm_extent,
            depth,
            scale_extent,
        };
        // Readers of one scope differ only in their input form, which every
        // level's domain admits: a scope is planes for all its readers or
        // for none.
        let admitted = recipe.admitted(backend)?;
        let stored = self
            .readout_choices
            .iter()
            .any(|choice| choice.scope == scope);
        if (admitted && self.readout_packed.contains(&scope)) || (!admitted && stored) {
            return Err(failure(
                "readers of one scope disagree on whether its levels admit their recipes".into(),
            ));
        }
        if !admitted {
            self.readout_packed.insert(scope);
            return Ok(None);
        }
        let [top, levels @ ..] = recipe.digests(device)?;
        let preparation = self
            .recipe_states
            .borrow_mut()
            .entry(format!(
                "readout-physical-programs/device={:?}/top={top}/levels={levels:?}",
                device.tuning_identity(),
            ))
            .or_insert_with(|| Rc::new(RefCell::new(None)))
            .clone();
        let certified = crate::programs::graph::readout::certified_rows(backend);
        let rows = selected_rows.into_iter().filter(|&rows| rows <= certified);
        if let Some(choice) = self.readout_choices.iter_mut().find(|choice| {
            choice.scope == scope && choice.norm_scope == norm_scope && choice.prepared == prepared
        }) {
            choice.rows.extend(rows);
            choice.rows.sort_unstable();
            choice.rows.dedup();
        } else {
            self.readout_choices.push(crate::ReadoutClassChoice {
                scope,
                norm_scope,
                prepared,
                rows: rows.collect(),
            });
        }
        // A count or a listing forms no kernels, the canonical projection
        // among them: the stored form above is all such a pass records.
        let Some(packed) = canonical else {
            return Ok(None);
        };
        Ok(Some(ProjectionKernels::Qualified {
            packed: Box::new(packed),
            progressive: recipe.form_shared(device, &preparation)?,
        }))
    }

    /// Prepare every program entry, in a fixed order.
    fn walk(&mut self, plan: &ProgramPlan) -> Result<GlueKernels, CatalogFailure> {
        if let Some(demand) = &self.graph_demand {
            let mut selection = demand.target.clone();
            if plan.drafts_with_head() {
                selection.add(&demand.head);
            }
            self.tuning.set_invocations(selection, true);
        }
        let glue = self.glue(plan)?;
        if let Some(demand) = &self.graph_demand {
            self.tuning.set_invocations(demand.target.clone(), true);
        }
        self.target(plan)?;
        match plan.drafter() {
            Some(DrafterProgramPlan::Head(head)) => self.head(head)?,
            Some(DrafterProgramPlan::SharedHead(head)) => self.shared_head(head)?,
            Some(DrafterProgramPlan::Draft(draft)) => self.draft(draft)?,
            None => {}
        }
        self.vision(plan)?;
        Ok(glue)
    }

    /// Token selection, the conditioning overlay and the state row copies.
    fn glue(&mut self, plan: &ProgramPlan) -> Result<GlueKernels, CatalogFailure> {
        let copies = plan.state().copies();
        let copy = |spec: &mut Specializer<'_>, element: Element, bindings: &'static str| {
            if !copies.contains(&element) {
                return Ok(None);
            }
            Ok::<_, CatalogFailure>(fixed!(
                spec,
                copy_rows,
                bindings,
                copy_rows::Elements { A: element }
            ))
        };
        Ok(GlueKernels {
            shape_rows: self.spec.tuned(
                &mut self.tuning,
                &ShapeRowsTuning {
                    vocabulary: self.vocabulary,
                },
            )?,
            sample_rows: self.spec.tuned(
                &mut self.tuning,
                &SampleRowsTuning {
                    vocabulary: self.vocabulary,
                },
            )?,
            // Every drafter's proposals, a fronting load's head's among
            // them: it drafts a verify pass's (§7.1).
            token_confidence: match plan.drafter().is_some() {
                true => fixed!(self.spec, token_confidence, String::new()),
                false => None,
            },
            conditioning_overlay: fixed!(self.spec, conditioning_overlay, "fixed"),
            selection_notice: match plan.copies_token_rows() {
                true => fixed!(self.spec, selection_notice, "fixed"),
                false => None,
            },
            feature_copy: fixed!(
                self.spec,
                feature_copy,
                "activation",
                feature_copy::Elements {
                    A: plan
                        .head()
                        .and_then(|head| head.blocks().first())
                        .map_or(plan.target().embedding().activation, |head| head
                            .conditioning)
                }
            ),
            copy_rows_f32: copy(&mut self.spec, Element::f32(), "A=f32")?,
            copy_rows_f16: copy(&mut self.spec, Element::f16(), "A=f16")?,
            copy_rows_bf16: copy(&mut self.spec, Element::bf16(), "A=bf16")?,
            copy_rows_u32: copy(&mut self.spec, Element::u32(), "A=u32")?,
            copy_rows_i32: copy(&mut self.spec, Element::i32(), "A=i32")?,
        })
    }

    fn target(&mut self, plan: &ProgramPlan) -> Result<(), CatalogFailure> {
        if plan.head().is_some_and(|head| {
            head.blocks()
                .iter()
                .any(|head| head.conditioning == Element::f32())
        }) {
            self.target.residual_features = fixed!(
                self.spec,
                feature_rows,
                "residual",
                feature_rows::Elements { A: Element::f32() }
            );
        }
        let spec = &mut self.spec;
        let target = plan.target();
        let b = target.embedding();
        if let Some(kernel) = spec.fixed(
            &format!("{b:?}"),
            &[("D", self.hidden), ("RHT", b.rht_mode())],
            embedding_rows::native_entry_with(embedding_rows::Elements {
                EW: b.table,
                A: b.activation,
            }),
        )? {
            self.target.embedding.insert(b, kernel);
        }
        if let Some(nw) = target.entry_norm() {
            if let Some(kernel) = spec.fixed(
                &format!("entry_norm {nw:?}"),
                &[],
                post_norm_residual::native_entry_with(post_norm_residual::Elements { NW: nw }),
            )? {
                self.target.entry_norm.insert(nw, kernel);
            }
        }
        // The decoder blocks of a draft head reading target history are
        // prepared with the target's, by binding: their layers are the
        // head's.
        let head_blocks = plan
            .shared_head()
            .map_or(&[][..], |head| head.blocks.as_slice());
        let mut mixer_demand = HashMap::new();
        let mut feed_demand = HashMap::new();
        if let Some(demand) = &self.graph_demand {
            for (blocks, calls) in [
                (target.blocks(), &demand.target),
                (head_blocks, &demand.head),
            ] {
                for block in blocks {
                    mixer_demand
                        .entry(block.mixer())
                        .or_insert_with(InvocationCounts::default)
                        .add(calls);
                    if let Some(feed) = block.feed_forward() {
                        feed_demand
                            .entry(feed)
                            .or_insert_with(InvocationCounts::default)
                            .add(calls);
                    }
                }
            }
        }
        let attention_layers = BindingLayers::of(
            target
                .blocks()
                .iter()
                .enumerate()
                .map(|(index, block)| (block, sublayer_scope(index, 0)))
                .chain(
                    head_blocks
                        .iter()
                        .enumerate()
                        .map(|(index, block)| (block, head_sublayer_scope(index, 0))),
                )
                .filter_map(|(block, scope)| match block.mixer() {
                    MixerProgramSlot::Attention(binding) => Some((binding, scope)),
                    _ => None,
                }),
        );
        let recurrent_layers = BindingLayers::of(target.blocks().iter().enumerate().filter_map(
            |(index, block)| match block.mixer() {
                MixerProgramSlot::Recurrent(binding) => Some((binding, sublayer_scope(index, 0))),
                _ => None,
            },
        ));
        let state_space_layers = BindingLayers::of(target.blocks().iter().enumerate().filter_map(
            |(index, block)| match block.mixer() {
                MixerProgramSlot::StateSpace(binding) => Some((binding, sublayer_scope(index, 0))),
                _ => None,
            },
        ));
        let short_conv_layers = BindingLayers::of(target.blocks().iter().enumerate().filter_map(
            |(index, block)| match block.mixer() {
                MixerProgramSlot::ShortConv(binding) => Some((binding, sublayer_scope(index, 0))),
                _ => None,
            },
        ));
        let dense_layers = BindingLayers::of(
            target
                .blocks()
                .iter()
                .enumerate()
                .map(|(index, block)| (block, sublayer_scope(index, 1)))
                .chain(
                    head_blocks
                        .iter()
                        .enumerate()
                        .map(|(index, block)| (block, head_sublayer_scope(index, 1))),
                )
                .filter_map(|(block, scope)| match block.feed_forward()? {
                    FeedForwardProgramSlot::Dense(binding) => Some((binding, scope)),
                    FeedForwardProgramSlot::Routed(_)
                    | FeedForwardProgramSlot::GeneralRouted(_)
                    | FeedForwardProgramSlot::Parallel(_) => None,
                }),
        );
        let routed_layers = BindingLayers::of(target.blocks().iter().enumerate().filter_map(
            |(index, block)| match block.feed_forward()? {
                FeedForwardProgramSlot::Routed(binding) => {
                    Some((binding, sublayer_scope(index, 1)))
                }
                FeedForwardProgramSlot::Dense(_)
                | FeedForwardProgramSlot::GeneralRouted(_)
                | FeedForwardProgramSlot::Parallel(_) => None,
            },
        ));
        let general_routed_layers = BindingLayers::of(
            target
                .blocks()
                .iter()
                .enumerate()
                .filter_map(|(index, block)| match block.feed_forward()? {
                    FeedForwardProgramSlot::GeneralRouted(binding) => {
                        Some((binding, sublayer_scope(index, 1)))
                    }
                    FeedForwardProgramSlot::Dense(_)
                    | FeedForwardProgramSlot::Routed(_)
                    | FeedForwardProgramSlot::Parallel(_) => None,
                }),
        );
        let parallel_layers = BindingLayers::of(target.blocks().iter().enumerate().filter_map(
            |(index, block)| match block.feed_forward()? {
                FeedForwardProgramSlot::Parallel(binding) => {
                    Some((binding, sublayer_scope(index, 1)))
                }
                FeedForwardProgramSlot::Dense(_)
                | FeedForwardProgramSlot::Routed(_)
                | FeedForwardProgramSlot::GeneralRouted(_) => None,
            },
        ));
        // Each binding is walked once: its case binds every layer it serves,
        // and a walk that tunes nothing (the count, the census) must not
        // meet it again at each of them, or its launches per step would be
        // counted once per layer.
        let shared_head_served = self.shared_head_served_rows();
        let is_block_attn_res = self.block_attn_res;
        let mut mixers = HashSet::new();
        let mut feeds = HashSet::new();
        for (block, block_served) in target
            .blocks()
            .iter()
            .map(|block| (block, EVERY_ROW))
            .chain(
                head_blocks
                    .iter()
                    .map(|block| (block, shared_head_served.clone())),
            )
        {
            self.with_served_rows(block_served, |this| {
                if let Some(calls) = mixer_demand.get(&block.mixer()) {
                    this.tuning.set_invocations(calls.clone(), false);
                }
                match Some(block.mixer()).filter(|slot| mixers.insert(*slot)) {
                    Some(MixerProgramSlot::Attention(_)) if is_block_attn_res => {}
                    Some(MixerProgramSlot::Attention(b))
                        if !this.target.attention.contains_key(&b) =>
                    {
                        if let Some(kernels) = this.attention(b, attention_layers.scopes(b))? {
                            this.target.attention.insert(b, kernels);
                        }
                    }
                    Some(MixerProgramSlot::Recurrent(b))
                        if !this.target.recurrent.contains_key(&b) =>
                    {
                        if let Some(kernels) = this.recurrent(b, recurrent_layers.scopes(b))? {
                            this.target.recurrent.insert(b, kernels);
                        }
                    }
                    Some(MixerProgramSlot::StateSpace(b))
                        if !this.target.state_space.contains_key(&b) =>
                    {
                        if let Some(kernels) =
                            this.state_space(b, state_space_layers.scopes(b))?
                        {
                            this.target.state_space.insert(b, kernels);
                        }
                    }
                    Some(MixerProgramSlot::ShortConv(b))
                        if !this.target.short_conv.contains_key(&b) =>
                    {
                        if let Some(kernels) = this.short_conv(b, short_conv_layers.scopes(b))? {
                            this.target.short_conv.insert(b, kernels);
                        }
                    }
                    Some(
                        MixerProgramSlot::Attention(_)
                        | MixerProgramSlot::Recurrent(_)
                        | MixerProgramSlot::StateSpace(_)
                        | MixerProgramSlot::ShortConv(_),
                    )
                    | None => {}
                }
                if let Some(calls) = block.feed_forward().and_then(|feed| feed_demand.get(&feed)) {
                    this.tuning.set_invocations(calls.clone(), false);
                }
                match block.feed_forward().filter(|slot| feeds.insert(*slot)) {
                    Some(FeedForwardProgramSlot::Dense(b))
                        if !this.target.dense.contains_key(&b) =>
                    {
                        if let Some(kernels) = this.dense(b, dense_layers.scopes(b))? {
                            this.target.dense.insert(b, kernels);
                        }
                    }
                    Some(FeedForwardProgramSlot::Routed(b))
                        if !this.target.routed.contains_key(&b) =>
                    {
                        if let Some(kernels) = this.routed(b, routed_layers.scopes(b))? {
                            this.target.routed.insert(b, kernels);
                        }
                    }
                    Some(FeedForwardProgramSlot::GeneralRouted(b))
                        if !this.target.general_routed.contains_key(&b) =>
                    {
                        if let Some(kernels) =
                            this.general_routed(b, general_routed_layers.scopes(b))?
                        {
                            this.target.general_routed.insert(b, kernels);
                        }
                    }
                    Some(FeedForwardProgramSlot::Parallel(b))
                        if !this.target.parallel.contains_key(&b) =>
                    {
                        if let Some(kernels) = this.parallel(b, parallel_layers.scopes(b))? {
                            this.target.parallel.insert(b, kernels);
                        }
                    }
                    Some(
                        FeedForwardProgramSlot::Dense(_)
                        | FeedForwardProgramSlot::Routed(_)
                        | FeedForwardProgramSlot::GeneralRouted(_)
                        | FeedForwardProgramSlot::Parallel(_),
                    )
                    | None => {}
                }
                Ok::<_, CatalogFailure>(())
            })?;
        }
        if is_block_attn_res {
            let mut rel_bias_scopes = Vec::new();
            let mut rel_bias_activation = None;
            let mut rel_bias_widths = None;
            let mut rel_bias_demand = InvocationCounts::default();
            for (index, block) in target.blocks().iter().enumerate() {
                if let MixerProgramSlot::Attention(binding) = block.mixer() {
                    rel_bias_scopes.push(sublayer_scope(index, 0));
                    rel_bias_activation.get_or_insert(binding.activation);
                    rel_bias_widths.get_or_insert(binding.shape.widths);
                    if let Some(demand) = &self.graph_demand {
                        rel_bias_demand.add(&demand.target);
                    }
                }
            }
            if let Some(activation) = rel_bias_activation {
                let window = history_window(&self.tuning.model(), &rel_bias_scopes).map_err(
                    |outcome| CatalogFailure::Preparation {
                        entry: "attention_rel_bias",
                        bindings: format!("A={}", activation.name()),
                        outcome,
                    },
                )?;
                self.tuning.set_invocations(rel_bias_demand, false);
                if let Some(kernel) = self.spec.tuned(
                    &mut self.tuning,
                    &AttentionRelBiasTuning {
                        activation,
                        scopes: rel_bias_scopes,
                        window,
                        kv_heads: rel_bias_widths.map_or(1, |w| w.kv_heads),
                        group: rel_bias_widths.map_or(1, |w| w.group),
                        head_dim: rel_bias_widths.map_or(128, |w| w.width),
                    },
                )? {
                    self.attention_rel_bias = Some(kernel);
                }
            }
            self.block_attn_res_projections()?;
        }
        if let Some(demand) = &self.graph_demand {
            self.tuning.set_invocations(demand.target.clone(), true);
        }
        let per_layer_layers = BindingLayers::of(
            target
                .blocks()
                .iter()
                .enumerate()
                .filter_map(|(index, block)| Some((block.per_layer()?, sublayer_scope(index, 2)))),
        );
        let mut per_layers = HashSet::new();
        for b in target.blocks().iter().filter_map(|block| block.per_layer()) {
            if per_layers.insert(b) && !self.target.per_layer.contains_key(&b) {
                if let Some(kernels) = self.per_layer(b, per_layer_layers.scopes(b))? {
                    self.target.per_layer.insert(b, kernels);
                }
            }
        }
        if let Some(b) = target.per_layer() {
            if let Some(kernels) = self.per_layer_entry(b)? {
                self.target.per_layer_entry.insert(b, kernels);
            }
        }
        let ngram_layers = BindingLayers::of(
            target
                .blocks()
                .iter()
                .enumerate()
                .filter_map(|(index, block)| Some((block.ngram()?, sublayer_scope(index, 2)))),
        );
        let mut ngrams = HashSet::new();
        for b in target.blocks().iter().filter_map(|block| block.ngram()) {
            if ngrams.insert(b) && !self.target.ngram.contains_key(&b) {
                if let Some(kernels) = self.ngram(b, ngram_layers.scopes(b))? {
                    self.target.ngram.insert(b, kernels);
                }
            }
        }
        // Each streamed binding's layers, as its bank names them: a block's
        // feed-forward, or its parallel block's routed branch.
        let model = self.tuning.model();
        let streamed = target
            .blocks()
            .iter()
            .enumerate()
            .filter_map(|(index, block)| Some((block.bank()?, sublayer_scope(index, 1))))
            .map(|(binding, scope)| {
                let (_, layer) = model
                    .load
                    .expert_bank()
                    .and_then(|bank| bank.feed_forward(scope))
                    .ok_or_else(|| CatalogFailure::Preparation {
                        entry: "routed_bank",
                        bindings: format!("{binding:?}"),
                        outcome: format!("the load's bank streams no layer of {scope:?}"),
                    })?;
                Ok((binding, layer.scope))
            })
            .collect::<Result<Vec<_>, CatalogFailure>>()?;
        let banks = ordered_layers(streamed);
        for (binding, layers) in banks {
            if !self.target.banks.contains_key(&binding) {
                if let Some(kernels) = self.bank(binding.0, binding.1, &layers)? {
                    self.target.banks.insert(binding, kernels);
                }
            }
        }
        let mut sites = Vec::new();
        let mut low_rank = Vec::new();
        let mut sinkhorn = Vec::new();
        let mut static_streams = Vec::new();
        for (index, block) in target.blocks().iter().enumerate() {
            match block.block_streams() {
                None => {}
                Some(BlockStreams::LowRank(binding)) => {
                    low_rank.push(binding.geometry);
                    sites.extend(binding.entries().scoped([
                        sublayer_scope(index, 0),
                        sublayer_scope(index, 1),
                        WeightScope::Target,
                    ]));
                }
                Some(BlockStreams::Sinkhorn(binding)) => sinkhorn.push(binding),
                Some(BlockStreams::Static(binding)) => static_streams.push(binding),
            }
        }
        let mut streams = std::mem::take(&mut self.target.streams);
        self.streams(&mut streams, &sites, &low_rank, &sinkhorn, &static_streams)?;
        self.target.streams = streams;
        let b = target.readout();
        let bindings = format!("{b:?}");
        let features = self.readout_features(WeightScope::Target, &bindings, b.norm, b.activation)?;
        let head = match b.head {
            ReadoutHead::Packed { weight, .. } | ReadoutHead::Qualified { weight, .. } => {
                let head = self.projection(HeadRowsTuning {
                    projection_scope: WeightScope::Target,
                    norm_scope: WeightScope::Target,
                    norm: b.norm,
                    weight,
                    activation: b.activation,
                    epsilon: self.epsilon,
                    rows: Some(self.vocabulary),
                    rht: b.fused_rht(),
                })?;
                let selected = self.projection(SelectedRowsTuning {
                    norm: b.norm,
                    weight,
                    activation: b.activation,
                    epsilon: self.epsilon,
                    rows: Some(self.vocabulary),
                })?;
                let rht = match b.input_basis.filter(|_| b.needs_external_rht()) {
                    Some(_) => {
                        let rht_k = fixed!(
                            self.spec,
                            block_fwht_256,
                            format!("A={}", b.activation.name()),
                            block_fwht_256::Elements { A: b.activation }
                        );
                        let softcap = self
                            .tuning
                            .model()
                            .definition
                            .decoder
                            .exit
                            .softcap
                            .map_or(0.0, |c| c as f32);
                        let project = self.projection(PreparedProjectionTuning {
                            scope: WeightScope::Target,
                            kind: WeightKind::Output,
                            weight,
                            activation: b.activation,
                            rows: Some(self.vocabulary),
                            columns: Some(self.vocabulary),
                            indexed: false,
                            softcap,
                            rht: 0,
                            coarse: 0,
                        })?;
                        match (rht_k, project) {
                            (Some(r), Some(p)) => Some(Some((r, p))),
                            _ => None,
                        }
                    }
                    None => Some(None),
                };
                head.zip(selected).zip(rht).map(|((head, selected), rht)| {
                    ReadoutHeadKernels::Packed { head, selected, rht }
                })
            }
        };
        let qualified = self.qualified_readout(
            WeightScope::Target,
            WeightScope::Target,
            b.norm,
            b.activation,
            self.vocabulary,
            false,
            selected_row_classes(
                self.selection_limits
                    .map_or(0, |limits| limits.max_selected_rows),
            ),
            head.as_ref().map(|head| match head {
                ReadoutHeadKernels::Packed { head, .. } => {
                    ProjectionKernels::RawPacked(head.clone())
                }
                _ => unreachable!("ordinary target readout is canonical packed"),
            }),
        )?;
        let head = match (head, qualified) {
            (
                Some(ReadoutHeadKernels::Packed { head, selected, rht }),
                Some(ProjectionKernels::Qualified { progressive, .. }),
            ) => Some(ReadoutHeadKernels::Qualified {
                packed: Box::new(ReadoutHeadKernels::Packed { head, selected, rht }),
                progressive,
            }),
            (head, _) => head,
        };
        if let (Some(features), Some(head)) = (features, head) {
            self.target
                .readout
                .insert(b, ReadoutKernels { features, head });
        }
        if let Some(b) = target.features() {
            if let Some(kernel) =
                self.readout_features(WeightScope::Target, &format!("{b:?}"), b.norm, b.activation)?
            {
                self.target.features.insert(b, kernel);
            }
        }
        if let Some(taps) = target.taps().filter(|t| t.linear_fusion) {
            self.taps(taps)?;
        }
        Ok(())
    }

    /// A separate draft's target taps: the tap, the fusion projection of the
    /// taps (`project_rows` into F32) and the conditioning feature rows.
    fn taps(&mut self, taps: &crate::TapProgramPlan) -> Result<(), CatalogFailure> {
        let activation = taps.activation;
        let bindings = format!("A={}", activation.name());
        let tap = fixed!(
            self.spec,
            tap_rows,
            bindings,
            tap_rows::Elements { A: activation }
        );
        let collapse = match taps.streams {
            None => Some(None),
            Some(streams) => self
                .spec
                .fixed(
                    &format!("H={} S={streams} P=0", self.hidden),
                    &[("H", self.hidden), ("S", streams), ("P", 0)],
                    stream_collapse::native_entry(),
                )?
                .map(Some),
        };
        let fusion_rht = match taps.input_basis {
            None => Some(None),
            Some(_) => fixed!(
                self.spec,
                block_fwht_256,
                format!("A={}", activation.name()),
                block_fwht_256::Elements { A: activation }
            )
            .map(Some),
        };
        let fusion = self.projection(ProjectRowsTuning::single(
            taps.fusion,
            activation,
            WeightKind::DraftFusion,
            1,
            Element::f32(),
            vec![WeightScope::Draft],
        ))?;
        let features = fixed!(
            self.spec,
            feature_rows,
            bindings,
            feature_rows::Elements { A: activation }
        );
        if let (Some(tap), Some(collapse), Some(fusion_rht), Some(fusion), Some(features)) =
            (tap, collapse, fusion_rht, fusion, features)
        {
            self.target.taps = Some(TapKernels {
                tap,
                collapse,
                fusion_rht,
                fusion,
                features,
            });
        }
        Ok(())
    }

    /// `readout_features_rows` over `scope`'s readout input form
    /// (`ModelInputs::readout_form`): a low-rank exit site's collapsed plain
    /// row (`PT = 1, NM = 0`), or the final row under the output norm
    /// (`PT = 1, NM = D`).
    fn readout_features(
        &mut self,
        scope: WeightScope,
        bindings: &str,
        norm: Element,
        activation: Element,
    ) -> Result<Option<NativeKernel<readout_features_rows::Entry>>, CatalogFailure> {
        let form = self
            .tuning
            .model()
            .readout_form(scope, self.hidden)
            .map_err(|outcome| CatalogFailure::Preparation {
                entry: "readout_features_rows",
                bindings: bindings.into(),
                outcome,
            })?;
        self.features_at(bindings, norm, activation, self.hidden, form)
    }

    /// `readout_features_rows` over rows `width` wide in the input form
    /// `(parts, norm extent)`.
    fn features_at(
        &mut self,
        bindings: &str,
        norm: Element,
        activation: Element,
        width: u64,
        (parts, norm_extent): (u64, u64),
    ) -> Result<Option<NativeKernel<readout_features_rows::Entry>>, CatalogFailure> {
        self.spec.fixed(
            bindings,
            &[("D", width), ("PT", parts), ("NM", norm_extent)],
            readout_features_rows::native_entry_with(readout_features_rows::Elements {
                NW: norm,
                A: activation,
            }),
        )
    }

    /// Prepare the affine history prefill kernels: `Unlisted` and, when a
    /// launch lists the tiles its rows see, `Listed` as well.
    fn affine_prefill_kernels(
        &mut self,
        binding: AttentionBinding,
        window: Option<u64>,
        base: AttentionMix,
    ) -> Result<
        Option<(
            NativeKernel<attention_prefill_k8v4::Entry>,
            Option<NativeKernel<attention_prefill_k8v4::Entry>>,
        )>,
        CatalogFailure,
    > {
        let lists = crate::operators::attention::graph::lists_history_tiles(binding)
            && crate::planning::reads_decoded_history(
                self.spec.backend(),
                self.spec.forms_tensor_operations(),
                binding.shape.widths.width,
                binding.selection.is_some(),
            );
        // A launch whose rows see at most one request's history lists the tiles
        // they see; the unlisted kernel serves the others, or every launch
        // where nothing lists.
        let capacity = super::tuning::request_history_rows(
            &self.tuning.model(),
            magnitude_state::KvCodec::AffineK8V4,
            window,
        )
        .map_err(|outcome| CatalogFailure::Preparation {
            entry: "attention_prefill_k8v4",
            bindings: format!("{:?}", binding.shape),
            outcome,
        })?;
        let mut unlisted = base.clone();
        if lists {
            unlisted.listing = PrefillListing::Unlisted { capacity };
        }
        let prefill = self
            .spec
            .tuned(&mut self.tuning, &AttentionPrefillK8V4Tuning(unlisted))?;
        let prefill_listed = if lists {
            let mut listed = base;
            listed.listing = PrefillListing::Listed { capacity };
            self.spec
                .tuned(&mut self.tuning, &AttentionPrefillK8V4Tuning(listed))?
        } else {
            None
        };
        Ok(prefill.map(|prefill| (prefill, prefill_listed)))
    }

    fn attention(
        &mut self,
        binding: AttentionBinding,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<AttentionKernels>, CatalogFailure> {
        let AttentionBinding {
            shape,
            activation,
            output,
            ..
        } = binding;
        let project = self.projection(AttentionProjectTuning {
            binding,
            scopes: scopes.clone(),
            epsilon: self.epsilon,
        })?;
        // A low-rank query's widening and up projection, tuned over the
        // layers' `up` weights.
        let low_rank_query = match binding.low_rank_query {
            None => Some(None),
            Some(low_rank) => {
                let widen = fixed!(
                    self.spec,
                    widen_rows,
                    format!("A={}", activation.name()),
                    widen_rows::Elements { A: activation }
                );
                let project = self.projection(LowRankQueryProjectTuning {
                    binding,
                    low_rank,
                    scopes: scopes.clone(),
                })?;
                widen
                    .zip(project)
                    .map(|(widen, project)| Some(LowRankQueryKernels { widen, project }))
            }
        };
        let picked = self.picked(binding, &scopes)?;
        let window = history_window(&self.tuning.model(), &scopes).map_err(|outcome| {
            CatalogFailure::Preparation {
                entry: "attention_decode",
                bindings: format!("{shape:?}"),
                outcome,
            }
        })?;
        let index_list = picked_rows(&self.tuning.model(), &scopes).map_err(|outcome| {
            CatalogFailure::Preparation {
                entry: "attention_decode",
                bindings: format!("{shape:?}"),
                outcome,
            }
        })?;
        let epsilon = self.epsilon;
        let mix = || AttentionMix {
            codec: binding.history,
            activation,
            shape: shape.unit(),
            scopes: scopes.clone(),
            epsilon,
            listing: PrefillListing::Every,
            window,
            selection: binding
                .selection
                .map_or(AttentionSelection::None, AttentionSelection::Scored),
            picked: index_list,
        };
        // The history's prefill reads every visible row (for a selected read,
        // only classes without scoring, whose history never exceeds
        // `(top + 1) * block - 1` tokens); its WorkList form is the
        // selection's.
        let visible = || AttentionMix {
            selection: binding
                .selection
                .map_or(AttentionSelection::None, AttentionSelection::Unscored),
            ..mix()
        };
        let append_statics =
            crate::operators::attention::graph::append_form_statics(&shape, binding.history)
                .map_err(|outcome| CatalogFailure::Preparation {
                    entry: "attention_decode",
                    bindings: format!("{shape:?}"),
                    outcome,
                })?;
        let history = match binding.history.encoding() {
            magnitude_state::HistoryEncoding::Dense => {
                // One decode kernel serves every decode row: its tuned
                // parameters set each row's reduction order, so no row class
                // is tuned apart.
                let decode = if crate::operators::attention::graph::dense_decodes(
                    self.spec.backend(),
                    binding,
                )? {
                    self.spec
                        .tuned(&mut self.tuning, &AttentionDecodeTuning(mix()))?
                        .map(DenseDecodeKernels::Decode)
                } else {
                    // The prefill entry attends the decode row classes, tuned
                    // on them alone.
                    self.spec
                        .tuned(&mut self.tuning, &AttentionPrefillTuning(visible(), PrefillRows::Decode))?
                        .map(DenseDecodeKernels::Prefill)
                };
                let prefill = self
                    .spec
                    .tuned(&mut self.tuning, &AttentionPrefillTuning(visible(), PrefillRows::Prefill))?;
                let append = fixed!(
                    self.spec,
                    attention_append_dense,
                    format!("{shape:?}"),
                    attention_append_dense::Elements {
                        A: binding.activation
                    },
                    statics & append_statics
                );
                decode
                    .zip(prefill)
                    .zip(append)
                    .map(
                        |((decode, prefill), append)| AttentionHistoryKernels::Dense {
                            append,
                            decode,
                            prefill,
                        },
                    )
            }
            magnitude_state::HistoryEncoding::Affine => {
                // Ranged across decode rows (`1..2` vs `2..VERIFY_ROWS+1`) so
                // multi-row verify selects `attention_decode_k8v4_partial_multi`
                // without affecting `M = 1` decode.
                let decode = self.served_projection(
                    DECODE_SERVED,
                    AttentionDecodeK8V4Tuning(mix()),
                )?;
                // Where the entry's forms differ by it, a launch that lists
                // the history row tiles its rows see and one that does not
                // are two kernels with their own admissible forms.
                // (`StateResourcePlan::lists_history_tiles`, of the opened
                // device's own fact; graph preparation checks they agree.)
                let prefill = self.affine_prefill_kernels(binding, window, visible())?;
                let append = fixed!(
                    self.spec,
                    attention_append_k8v4,
                    format!("{shape:?};codec={:?}", binding.history),
                    attention_append_k8v4::Elements {
                        A: binding.activation
                    },
                    statics & append_statics
                );
                decode
                    .zip(prefill)
                    .zip(append)
                    .map(
                        |((decode, (prefill, prefill_listed)), append)| {
                            AttentionHistoryKernels::AffineK8V4 {
                                append,
                                decode,
                                prefill,
                                prefill_listed,
                            }
                        },
                    )
            }
            magnitude_state::HistoryEncoding::Unsupported => {
                unreachable!("the attention form refuses a rotated K4/V4 history")
            }
        };
        // A selected read's keys, indexer and reads, and its codec's
        // WorkList prefill.
        let selection = match binding.selection {
            None => Some(None),
            Some(selection) => {
                let prefill = match binding.history.encoding() {
                    magnitude_state::HistoryEncoding::Affine => self
                        .affine_prefill_kernels(binding, window, mix())?
                        .map(|(prefill, prefill_listed)| SelectedPrefillKernel::AffineK8V4 {
                            prefill,
                            prefill_listed,
                        }),
                    _ => self
                        .spec
                        .tuned(&mut self.tuning, &AttentionPrefillTuning(mix(), PrefillRows::Prefill))?
                        .map(SelectedPrefillKernel::Dense),
                };
                // Every entry is prepared whatever another yields: a demand
                // walk collects each one's launches.
                self.selection(binding, selection, &scopes, prefill)?.map(Some)
            }
        };
        // A grouped output's first product publishes the activation rows the
        // output projection reads.
        let grouped = match binding.grouped {
            None => Some(None),
            Some(grouped) => self
                .projection(ProjectRowsTuning::single(
                    grouped.element,
                    activation,
                    WeightKind::AttentionOutputGrouped,
                    grouped.shape.groups,
                    activation,
                    scopes.clone(),
                ))?
                .map(Some),
        };
        // An absorbed query's per-head products publish the activation
        // rows the history entry attends with.
        let absorbed = match binding.absorbed() {
            None => Some(None),
            Some(absorbed) => self
                .projection(ProjectRowsTuning::single(
                    absorbed.element,
                    activation,
                    WeightKind::QueryKeys,
                    absorbed.shape.heads,
                    activation,
                    scopes.clone(),
                ))?
                .map(Some),
        };
        let output = match binding.tail {
            SublayerTail::Residual => self
                .projection(AttentionOutputTuning {
                    output,
                    activation,
                    shape: shape.unit(),
                    input: binding.output_input(),
                    scopes: scopes.clone(),
                    rht: binding.fused_rht_out(),
                })?
                .map(SublayerOutput::Residual),
            SublayerTail::PostNorm { norm, .. } => self
                .post_norm(
                    WeightKind::AttentionOutput,
                    output,
                    activation,
                    norm,
                    binding.fused_rht_out(),
                    scopes.clone(),
                )?
                .map(SublayerOutput::PostNorm),
            SublayerTail::GatedPostNorm { norm, gate } => self
                .gated_post_norm(
                    WeightKind::AttentionOutput,
                    output,
                    activation,
                    norm,
                    gate,
                    binding.fused_rht_out(),
                    scopes.clone(),
                )?
                .map(SublayerOutput::GatedPostNorm),
        };
        let rht = match binding.input_basis.filter(|_| binding.uses_rht()) {
            None => Some(None),
            Some(basis) => {
                let rht_in = binding.rht_in();
                let rht_out = binding.rht_out();
                let rht_ik = binding.rht_indexer_key();
                let rht_iq = binding.rht_indexer_query();
                let fused_in = binding.fused_rht_in();
                let fused_out = binding.fused_rht_out();
                let fused_ik = binding.fused_rht_ik();
                let fused_iq = binding.fused_rht_iq();
                let ext_in = binding.needs_external_rht_in();
                let ext_out = binding.needs_external_rht_out();
                let ext_ik = binding.needs_external_rht_ik();
                let ext_iq = binding.needs_external_rht_iq();
                let iq_pre_norm = binding
                    .selection
                    .is_some_and(|sel| sel.indexer.pre_norm.is_some());
                let need_shared_rot = ext_in || ext_ik || (ext_iq && !iq_pre_norm);
                let need_pre_norm = need_shared_rot && !binding.plain_input;
                let need_rht_f32 =
                    (need_shared_rot && binding.plain_input) || (ext_iq && iq_pre_norm);
                let need_rht_act = ext_out || need_pre_norm;
                let rht_f32 = if need_rht_f32 {
                    fixed!(
                        self.spec,
                        block_fwht_256,
                        "A=f32",
                        block_fwht_256::Elements { A: Element::f32() }
                    )
                    .map(Some)
                } else {
                    Some(None)
                };
                let rht_act = if need_rht_act {
                    fixed!(
                        self.spec,
                        block_fwht_256,
                        format!("A={}", activation.name()),
                        block_fwht_256::Elements { A: activation }
                    )
                    .map(Some)
                } else {
                    Some(None)
                };
                let pre_norm = if need_pre_norm {
                    let hidden = shape.widths.hidden;
                    let feat = fixed!(
                        self.spec,
                        readout_features_rows,
                        format!("D={hidden},NW={},A={}", binding.norm.name(), activation.name()),
                        readout_features_rows::Elements {
                            NW: binding.norm,
                            A: activation,
                        },
                        statics &[("D", hidden), ("PT", 1), ("NM", hidden)]
                    );
                    let widen = fixed!(
                        self.spec,
                        widen_rows,
                        format!("A={}", activation.name()),
                        widen_rows::Elements { A: activation }
                    );
                    feat.zip(widen).map(Some)
                } else {
                    Some(None)
                };
                match (rht_f32, rht_act, pre_norm) {
                    (Some(rht_f32), Some(rht_act), Some(pre_norm)) => {
                        Some(Some(AttentionRhtKernels {
                            basis,
                            rht_in,
                            rht_out,
                            rht_ik,
                            rht_iq,
                            fused_in,
                            fused_out,
                            fused_ik,
                            fused_iq,
                            rht_f32,
                            rht_act,
                            pre_norm,
                        }))
                    }
                    _ => None,
                }
            }
        };
        Ok(match (
            project,
            history,
            output,
            grouped,
            absorbed,
            selection,
            low_rank_query,
            picked,
            rht,
        ) {
            (
                Some(project),
                Some(history),
                Some(output),
                Some(grouped),
                Some(absorbed),
                Some(selection),
                Some(low_rank_query),
                Some(picked),
                Some(rht),
            ) => Some(AttentionKernels {
                codec: binding.history,
                project,
                history,
                output,
                grouped,
                absorbed,
                selection,
                low_rank_query,
                picked,
                rht,
            }),
            _ => None,
        })
    }

    /// An indexing index-list source's entries (`PickedKernels`): an own
    /// source's `u | g` and index-key projections, its indexer's query and
    /// head-weight projections, each tuned over the layers' weights at the
    /// elements `PickedElements` assigns, and the widening, pooling, keys,
    /// scores, picks and candidate pool at their statics. `Some(None)` for a
    /// binding without an indexing source.
    fn picked(
        &mut self,
        binding: AttentionBinding,
        scopes: &[WeightScope],
    ) -> Result<Option<Option<PickedKernels>>, CatalogFailure> {
        let Some(elements) = crate::operators::attention::pooled::PickedElements::of(binding) else {
            return Ok(Some(None));
        };
        let index = elements.indexer.indexer;
        let shape = binding.shape;
        let activation = binding.activation;
        let project = |this: &mut Self, elements, segments, input| {
            this.projection(PooledProjectTuning {
                elements,
                segments,
                input,
                scopes: scopes.to_vec(),
                epsilon: this.epsilon,
                rht: 0,
            })
        };
        let hidden = PooledProjectInput::Hidden { hidden: shape.widths.hidden };
        let pairs = shape.widths.rotary_pairs;
        let rotary = [
            ("RA", u64::from(shape.form.rotary_adjacent)),
            ("RT", u64::from(shape.form.rotary_trailing)),
        ];
        // An own source's rows and keys.
        let rows = match (binding.picked, elements.rows) {
            (Some(crate::PickedBinding::Own(pooled)), Some(rows)) => {
                let gate = pooled.gate.map(|_| WeightKind::PooledGate);
                let tokens = project(
                    self,
                    rows.project,
                    [Some(WeightKind::PooledProjection), gate],
                    hidden,
                )?;
                let key_project = project(
                    self,
                    rows.key_project,
                    [Some(WeightKind::IndexerKey), None],
                    match rows.pooling {
                        Pooling::Grouped => PooledProjectInput::Plain { width: shape.widths.width },
                        Pooling::Identity => PooledProjectInput::Tokens { width: shape.widths.width },
                    },
                )?;
                let widen = match rows.pooling {
                    Pooling::Identity => fixed!(
                        self.spec,
                        widen_rows,
                        format!("A={}", activation.name()),
                        widen_rows::Elements { A: activation }
                    )
                    .map(Some),
                    Pooling::Grouped => Some(None),
                };
                let width = [("P", pairs), ("S", shape.widths.width - 2 * pairs)];
                let pool = match rows.pooling {
                    Pooling::Identity => fixed!(
                        self.spec,
                        attention_append_dense,
                        format!("{pooled:?};{shape:?}"),
                        attention_append_dense::Elements { A: activation },
                        statics
                            & [width.as_slice(), &Pooling::identity_append(pooled.rounding.rounds()), &rotary].concat()
                    )
                    .map(PoolKernel::Identity),
                    Pooling::Grouped => fixed!(
                        self.spec,
                        pool_rows,
                        format!("{pooled:?};{shape:?}"),
                        pool_rows::Elements { A: activation, Y: activation },
                        statics
                            & [
                                width.as_slice(),
                                &[("GT", pooled.gt()), ("PR", 0), ("TN", 0), ("RATE", pooled.rate)],
                                &rotary,
                            ]
                            .concat()
                    )
                    .map(PoolKernel::Grouped),
                };
                let keys = fixed!(
                    self.spec,
                    indexer_keys,
                    format!("{index:?};P={pairs}"),
                    indexer_keys::Elements { A: activation },
                    statics & [[("P", pairs), ("S", index.width - 2 * pairs)].as_slice(), &rotary].concat()
                );
                match (tokens, widen, pool, key_project, keys) {
                    (Some(project), Some(widen), Some(pool), Some(key_project), Some(keys)) => {
                        Some(Some(PooledKernels {
                            project,
                            widen,
                            pool,
                            key_project,
                            keys,
                        }))
                    }
                    _ => None,
                }
            }
            (Some(crate::PickedBinding::Reindex { .. }), None) => Some(None),
            (picked, rows) => unreachable!(
                "PickedElements::of gives an own source rows and a reindexing source none: \
                 {picked:?} with rows {rows:?}"
            ),
        };
        let indexer = self.indexer(binding, elements.indexer, scopes)?;
        Ok(rows.zip(indexer).map(|(rows, indexer)| Some(PickedKernels { rows, indexer })))
    }

    /// An indexer's entries (`IndexerKernels`, `operators::attention::selection`):
    /// its query and head-weight projections, each tuned over the layers'
    /// weights at the elements `IndexerElements` assigns, its scores at the
    /// attention's rotary, its picks and a producing indexer's candidate
    /// pool.
    fn indexer(
        &mut self,
        binding: AttentionBinding,
        elements: crate::operators::attention::selection::IndexerElements,
        scopes: &[WeightScope],
    ) -> Result<Option<IndexerKernels>, CatalogFailure> {
        let index = elements.indexer;
        let shape = binding.shape;
        let activation = binding.activation;
        let pairs = shape.widths.rotary_pairs;
        let project = |this: &mut Self, elements, kind, input, rht| {
            this.projection(PooledProjectTuning {
                elements,
                segments: [Some(kind), None],
                input,
                scopes: scopes.to_vec(),
                epsilon: this.epsilon,
                rht,
            })
        };
        let hidden = PooledProjectInput::Hidden { hidden: shape.widths.hidden };
        let pre_norm_width = elements.query_rank.unwrap_or(shape.widths.hidden);
        let query_pre_norm = match elements.pre_norm {
            None => Some(None),
            Some((input_norm_el, pn_weight_el, pn_bias_el)) => {
                let input_norm = fixed!(
                    self.spec,
                    vision_norm,
                    format!("indexer_pre_in:H={pre_norm_width},NW={}", input_norm_el.name()),
                    vision_norm::Elements {
                        NWE: input_norm_el,
                        NBE: Element::f32(),
                        Y: Element::f32(),
                    },
                    statics &[("G", 1), ("H", pre_norm_width), ("NW", 1), ("NB", 0), ("NO", 0)]
                );
                let pre_norm = fixed!(
                    self.spec,
                    vision_norm,
                    format!(
                        "indexer_pre:H={pre_norm_width},NW={},NB={}",
                        pn_weight_el.name(),
                        pn_bias_el.name(),
                    ),
                    vision_norm::Elements {
                        NWE: pn_weight_el,
                        NBE: pn_bias_el,
                        Y: Element::f32(),
                    },
                    statics &[("G", 1), ("H", pre_norm_width), ("NW", 1), ("NB", 1), ("NO", 0)]
                );
                input_norm
                    .zip(pre_norm)
                    .map(|(input_norm, pre_norm)| Some(IndexerPreNormKernels { input_norm, pre_norm }))
            }
        };
        let query_project = match elements.query_project {
            None => Some(None),
            Some(query_elements) => project(
                self,
                query_elements,
                WeightKind::IndexerQuery,
                if elements.pre_norm.is_some() || binding.needs_external_rht_iq() {
                    PooledProjectInput::Plain { width: pre_norm_width }
                } else {
                    match elements.query_rank {
                        None => hidden,
                        Some(rank) => PooledProjectInput::QueryRank { rank },
                    }
                },
                binding.fused_rht_iq(),
            )?
            .map(Some),
        };
        let weights_project = match elements.weights_project {
            None => Some(None),
            Some(elements) => project(self, elements, WeightKind::IndexerHeadWeights, hidden, 0)?.map(Some),
        };
        let score = fixed!(
            self.spec,
            indexer_score,
            format!("{index:?};P={pairs}"),
            indexer_score::Elements { A: activation },
            statics
                & [
                    ("H", index.heads),
                    ("P", pairs),
                    ("S", index.width - 2 * pairs),
                    ("NQ", index.query_norm),
                    ("HW", if index.head_weights.is_some() { index.heads } else { 0 }),
                    ("RA", u64::from(shape.form.rotary_adjacent)),
                    ("RT", u64::from(shape.form.rotary_trailing)),
                ]
        );
        let topk = fixed!(self.spec, rows_topk, format!("{index:?}"));
        // A producing indexer's candidate pool.
        let candidates = match index.candidates {
            crate::CandidatesBinding::Produce(pool) => {
                let blocks = fixed!(self.spec, candidate_blocks, format!("{pool:?}"));
                let listed = fixed!(self.spec, candidate_rows, format!("{pool:?}"));
                blocks
                    .zip(listed)
                    .map(|(blocks, rows)| Some(CandidateKernels { blocks, rows }))
            }
            crate::CandidatesBinding::All | crate::CandidatesBinding::Restrict(_) => Some(None),
        };
        Ok(match (query_pre_norm, query_project, weights_project, score, topk, candidates) {
            (
                Some(query_pre_norm),
                Some(query_project),
                Some(weights_project),
                Some(score),
                Some(topk),
                Some(candidates),
            ) => Some(IndexerKernels {
                query_pre_norm,
                query_project,
                weights_project,
                score,
                topk,
                candidates,
            }),
            _ => None,
        })
    }

    /// A selected read's entries over token rows (`SelectionKernels`): its
    /// keys' `u | g` projection over `x` (tuned over the layers' weights at
    /// the elements `pooled::tokens_project` assigns), their widening and
    /// pooling into F32 keys (`pool_rows`), its indexer ([`Self::indexer`]),
    /// its reads (`unit_reads`, and `candidate_rows` listing a row's units,
    /// no fill), beside the codec's WorkList `prefill`.
    fn selection(
        &mut self,
        binding: AttentionBinding,
        selection: crate::SelectionBinding,
        scopes: &[WeightScope],
        prefill: Option<SelectedPrefillKernel>,
    ) -> Result<Option<SelectionKernels>, CatalogFailure> {
        let shape = binding.shape;
        let activation = binding.activation;
        let (keys, index) = (selection.keys, selection.indexer);
        let pairs = shape.widths.rotary_pairs;
        let fuse_key = binding.fuses_indexer_key();
        let fuse_query = binding.fuses_indexer_query();
        let project = if fuse_key {
            Some(None)
        } else {
            let ext_ik = binding.needs_external_rht_ik();
            self.projection(PooledProjectTuning {
                elements: crate::operators::attention::pooled::tokens_project(
                    activation,
                    if ext_ik { Element::f32() } else { binding.norm },
                    keys.projection,
                    keys.gate,
                    Pooling::Grouped,
                ),
                segments: [Some(WeightKind::IndexerKey), keys.gate.map(|_| WeightKind::IndexerKeyGate)],
                input: if ext_ik {
                    PooledProjectInput::Plain { width: shape.widths.hidden }
                } else {
                    PooledProjectInput::Hidden { hidden: shape.widths.hidden }
                },
                scopes: scopes.to_vec(),
                epsilon: self.epsilon,
                rht: binding.fused_rht_ik(),
            })?
            .map(Some)
        };
        let pool = if selection.shape.block == 1 {
            let token_norm = if keys.token_norm {
                fixed!(
                    self.spec,
                    vision_norm,
                    format!("indexer_key_ln:H={}", index.width),
                    vision_norm::Elements {
                        NWE: Element::f32(),
                        NBE: Element::f32(),
                        Y: Element::f32(),
                    },
                    statics &[("G", 1), ("H", index.width), ("NW", 1), ("NB", 1), ("NO", 0)]
                )
                .map(Some)
            } else {
                Some(None)
            };
            let append = fixed!(
                self.spec,
                attention_append_dense,
                format!("selection_identity:{selection:?};{shape:?}"),
                attention_append_dense::Elements { A: Element::f32() },
                statics &[
                    ("KV", 1),
                    ("P", pairs),
                    ("S", index.width - 2 * pairs),
                    ("F", 1),
                    ("N", u64::from(!keys.token_norm)),
                    ("NV", 0),
                    ("RA", u64::from(shape.form.rotary_adjacent)),
                    ("RT", u64::from(shape.form.rotary_trailing)),
                    ("VK", 1),
                    ("KR", 0),
                ]
            );
            token_norm.zip(append).map(|(token_norm, append)| {
                SelectionKeyPoolKernel::Identity { token_norm, append }
            })
        } else {
            fixed!(
                self.spec,
                pool_rows,
                format!("{selection:?};{shape:?}"),
                pool_rows::Elements { A: activation, Y: Element::f32() },
                statics
                    & [
                        ("P", pairs),
                        ("S", index.width - 2 * pairs),
                        ("GT", keys.gt()),
                        ("PR", keys.pr(selection.shape.block)),
                        ("TN", keys.tn()),
                        ("RATE", selection.shape.block),
                        ("RA", u64::from(shape.form.rotary_adjacent)),
                        ("RT", u64::from(shape.form.rotary_trailing)),
                    ]
            )
            .map(SelectionKeyPoolKernel::Grouped)
        };
        let indexer = self.indexer(
            binding,
            crate::operators::attention::selection::IndexerElements::of(
                binding,
                index,
                fuse_query,
            ),
            scopes,
        )?;
        let reads = fixed!(self.spec, unit_reads, format!("{selection:?}"));
        let rows = fixed!(self.spec, candidate_rows, format!("{selection:?}"));
        let unit_segments = if <select_unit_segments::Entry as seismic::EntryContract>::contract_node_shape(
            self.spec.backend(),
        )
        .is_ok()
        {
            fixed!(self.spec, select_unit_segments, format!("{selection:?}"))
        } else {
            None
        };
        Ok(match (project, pool, indexer, reads, rows, prefill) {
            (Some(project), Some(pool), Some(indexer), Some(reads), Some(rows), Some(prefill)) => {
                Some(SelectionKernels {
                    keys: SelectionKeyKernels { project, pool },
                    indexer,
                    reads,
                    rows,
                    unit_segments,
                    prefill,
                })
            }
            _ => None,
        })
    }

    /// The state-space entries (`operators::state_space`): the projection and
    /// output reuse the attention projection entries at this geometry.
    fn state_space(
        &mut self,
        binding: StateSpaceBinding,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<StateSpaceKernels>, CatalogFailure> {
        let project = self.projection(StateSpaceProjectTuning {
            binding,
            scopes: scopes.clone(),
            epsilon: self.epsilon,
        })?;
        let state = || StateSpaceState {
            activation: binding.activation,
            shape: binding.shape,
            scopes: scopes.clone(),
        };
        let step = self
            .spec
            .tuned(&mut self.tuning, &StateSpaceStepTuning(state()))?;
        let chunk = self
            .spec
            .tuned(&mut self.tuning, &StateSpaceChunkTuning(state()))?;
        let shape = binding.shape;
        let gate = fixed!(
            self.spec,
            state_space_gate,
            format!("{binding:?}"),
            state_space_gate::Elements {
                A: binding.activation
            },
            statics
                & [
                    ("G", shape.norm_groups()),
                    ("U", shape.norm_heads),
                    ("P", shape.head_width)
                ]
        );
        let output = self.projection(StateSpaceOutputTuning { binding, scopes })?;
        Ok(match (project, step, chunk, gate, output) {
            (Some(project), Some(step), Some(chunk), Some(gate), Some(output)) => {
                Some(StateSpaceKernels {
                    project,
                    step,
                    chunk,
                    gate,
                    output,
                })
            }
            _ => None,
        })
    }

    /// The short-convolution entries (`operators::short_conv`): the output
    /// reuses the attention output entry at one head of `channels`.
    fn short_conv(
        &mut self,
        binding: ShortConvBinding,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<ShortConvKernels>, CatalogFailure> {
        let project = self.projection(ShortConvProjectTuning {
            binding,
            scopes: scopes.clone(),
            epsilon: self.epsilon,
        })?;
        let rows = fixed!(
            self.spec,
            short_conv_rows,
            format!("{binding:?}"),
            short_conv_rows::Elements {
                A: binding.activation
            }
        );
        let output = match binding.tail {
            SublayerTail::Residual => self
                .projection(ShortConvOutputTuning {
                    binding,
                    scopes,
                })?
                .map(SublayerOutput::Residual),
            SublayerTail::PostNorm { norm, .. } => self
                .post_norm(
                    WeightKind::RecurrentOutput,
                    binding.output,
                    binding.activation,
                    norm,
                    0,
                    scopes,
                )?
                .map(SublayerOutput::PostNorm),
            SublayerTail::GatedPostNorm { norm, gate } => self
                .gated_post_norm(
                    WeightKind::RecurrentOutput,
                    binding.output,
                    binding.activation,
                    norm,
                    gate,
                    0,
                    scopes,
                )?
                .map(SublayerOutput::GatedPostNorm),
        };
        Ok(match (project, rows, output) {
            (Some(project), Some(rows), Some(output)) => Some(ShortConvKernels {
                project,
                rows,
                output,
            }),
            _ => None,
        })
    }

    fn recurrent(
        &mut self,
        b: RecurrentBinding,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<RecurrentKernels>, CatalogFailure> {
        let shape = RecurrentShape {
            key_heads: b.key_heads,
            value_heads: b.value_heads,
            width: b.width,
            value_width: b.value_width(),
            householder_steps: b.householder_steps(),
            convolution_width: b.convolution_width,
            decay_width: b.decay_width,
            scopes,
        };
        let epsilon = self.epsilon;
        let state = || RecurrentState {
            recurrent_norm: b.recurrent_norm,
            activation: b.activation,
            shape: shape.clone(),
            epsilon,
        };
        let form = match b.form {
            RecurrentForm::PerHead => self.gated_delta(b, &shape, state())?,
            RecurrentForm::DeltaProduct { decay_min, .. } => {
                self.delta_product(b, f32::from_bits(decay_min), &shape, state())?
            }
            RecurrentForm::PerChannel { gate_up, alpha_up, gate_rank, alpha_rank, .. } => {
                self.kimi_delta(b, [gate_up, alpha_up], [gate_rank, alpha_rank], &shape, state())?
            }
        };
        let output = self.projection(RecurrentOutputTuning {
            output: b.output,
            activation: b.activation,
            shape: shape.clone(),
            rht: b.fused_rht_out(),
        })?;
        let rht = match b.input_basis.filter(|_| b.uses_rht()) {
            None => Some(None),
            Some(basis) => {
                let rht_qkv_gate = b.rht_qkv_gate();
                let rht_out = b.rht_out();
                let fused_in = b.fused_rht_in();
                let fused_out = b.fused_rht_out();
                let ext_in = b.needs_external_rht_in();
                let ext_out = b.needs_external_rht_out();
                let need_pre_norm = ext_in && !b.plain_input;
                let need_rht_f32 = ext_in && b.plain_input;
                let need_rht_act = ext_out || need_pre_norm;
                let rht_f32 = if need_rht_f32 {
                    fixed!(
                        self.spec,
                        block_fwht_256,
                        "A=f32",
                        block_fwht_256::Elements { A: Element::f32() }
                    )
                    .map(Some)
                } else {
                    Some(None)
                };
                let rht_act = if need_rht_act {
                    fixed!(
                        self.spec,
                        block_fwht_256,
                        format!("A={}", b.activation.name()),
                        block_fwht_256::Elements { A: b.activation }
                    )
                    .map(Some)
                } else {
                    Some(None)
                };
                let pre_norm = if need_pre_norm {
                    let hidden = self.hidden;
                    let feat = fixed!(
                        self.spec,
                        readout_features_rows,
                        format!("D={hidden},NW={},A={}", b.norm.name(), b.activation.name()),
                        readout_features_rows::Elements {
                            NW: b.norm,
                            A: b.activation,
                        },
                        statics &[("D", hidden), ("PT", 1), ("NM", hidden)]
                    );
                    let widen = fixed!(
                        self.spec,
                        widen_rows,
                        format!("A={}", b.activation.name()),
                        widen_rows::Elements { A: b.activation }
                    );
                    feat.zip(widen).map(Some)
                } else {
                    Some(None)
                };
                let splice_ab = if b.needs_external_splice_ab() {
                    let hidden = self.hidden;
                    let (nw, nm) = if b.plain_input {
                        (Element::f32(), 0)
                    } else {
                        (b.norm, hidden)
                    };
                    let unrot_narrow = fixed!(
                        self.spec,
                        readout_features_rows,
                        format!("D={hidden},NW={},A={}", nw.name(), b.activation.name()),
                        readout_features_rows::Elements {
                            NW: nw,
                            A: b.activation,
                        },
                        statics &[("D", hidden), ("PT", 1), ("NM", nm)]
                    );
                    let ab_project = self.projection(ProjectSegmentsTuning {
                        weights: [b.alpha, b.beta, b.alpha, b.alpha],
                        activation: b.activation,
                        output: b.activation,
                        callers: vec![ProjectSegmentsCaller {
                            kinds: [
                                Some(WeightKind::RecurrentAlpha),
                                Some(WeightKind::RecurrentBeta),
                                None,
                                None,
                            ],
                            scopes: shape.scopes.clone(),
                        }],
                    })?;
                    let splice = fixed!(
                        self.spec,
                        gated_delta_splice_ab,
                        format!("A={}", b.activation.name()),
                        gated_delta_splice_ab::Elements { A: b.activation }
                    );
                    match (unrot_narrow, ab_project, splice) {
                        (Some(unrot_narrow), Some(ab_project), Some(splice)) => {
                            Some(Some(RecurrentSpliceAbKernels {
                                unrot_narrow,
                                ab_project,
                                splice,
                            }))
                        }
                        _ => None,
                    }
                } else {
                    Some(None)
                };
                match (rht_f32, rht_act, pre_norm, splice_ab) {
                    (Some(rht_f32), Some(rht_act), Some(pre_norm), Some(splice_ab)) => {
                        Some(Some(RecurrentRhtKernels {
                            basis,
                            rht_qkv_gate,
                            rht_out,
                            fused_in,
                            fused_out,
                            rht_f32,
                            rht_act,
                            pre_norm,
                            splice_ab,
                        }))
                    }
                    _ => None,
                }
            }
        };
        Ok(match (form, output, rht) {
            (Some(form), Some(output), Some(rht)) => Some(RecurrentKernels { form, output, rht }),
            _ => None,
        })
    }

    /// A Gated DeltaNet layer's projection and state entries.
    fn gated_delta(
        &mut self,
        b: RecurrentBinding,
        shape: &RecurrentShape,
        state: RecurrentState,
    ) -> Result<Option<RecurrentFormKernels>, CatalogFailure> {
        let form =
            StepForm::of(self.spec.backend()).map_err(|outcome| CatalogFailure::Preparation {
                entry: "gated_delta_step_convolved",
                bindings: format!("{b:?}"),
                outcome,
            })?;
        let epsilon = self.epsilon;
        let project_tuning = || RecurrentProjectTuning {
            norm: b.norm,
            qkv: b.qkv,
            gate: b.gate,
            alpha: b.alpha,
            beta: b.beta,
            activation: b.activation,
            shape: shape.clone(),
            epsilon,
            pre_normed: b.needs_external_rht_in() && !b.plain_input,
            rht: b.fused_rht_in(),
        };
        let step = match form {
            StepForm::Step => self
                .spec
                .tuned(&mut self.tuning, &RecurrentStepTuning(state.clone()))?
                .map(RecurrentStepKernels::Step),
            StepForm::Convolved => {
                let project = self.projection(RecurrentProjectConvolvedTuning(project_tuning()))?;
                let step = self
                    .spec
                    .tuned(&mut self.tuning, &RecurrentStepConvolvedTuning(state.clone()))?;
                project
                    .zip(step)
                    .map(|(project, step)| RecurrentStepKernels::Convolved { project, step })
            }
        };
        let chunk = self
            .spec
            .tuned(&mut self.tuning, &RecurrentChunkTuning(state))?;
        let project = self.projection(project_tuning())?;
        Ok(match (project, step, chunk) {
            (Some(project), Some(step), Some(chunk)) => Some(RecurrentFormKernels::Gated {
                project,
                step,
                chunk,
            }),
            _ => None,
        })
    }

    /// A Gated DeltaProduct layer's projection and state entries.
    fn delta_product(
        &mut self,
        b: RecurrentBinding,
        decay_min: f32,
        shape: &RecurrentShape,
        state: RecurrentState,
    ) -> Result<Option<RecurrentFormKernels>, CatalogFailure> {
        let form = StepForm::delta_product(self.spec.backend()).map_err(|outcome| {
            CatalogFailure::Preparation {
                entry: "delta_product_step_convolved",
                bindings: format!("{b:?}"),
                outcome,
            }
        })?;
        let epsilon = self.epsilon;
        let project_tuning = || RecurrentProjectTuning {
            norm: b.norm,
            qkv: b.qkv,
            gate: b.gate,
            alpha: b.alpha,
            beta: b.beta,
            activation: b.activation,
            shape: shape.clone(),
            epsilon,
            pre_normed: false,
            rht: (0, 0),
        };
        let dp_state = DeltaProductState { state, decay_min };
        let step = match form {
            StepForm::Step => self
                .spec
                .tuned(&mut self.tuning, &DeltaProductStepTuning(dp_state.clone()))?
                .map(DeltaProductStepKernels::Step),
            StepForm::Convolved => {
                let project =
                    self.projection(DeltaProductProjectConvolvedTuning(project_tuning()))?;
                let step = self
                    .spec
                    .tuned(&mut self.tuning, &DeltaProductStepConvolvedTuning(dp_state.clone()))?;
                project
                    .zip(step)
                    .map(|(project, step)| DeltaProductStepKernels::Convolved { project, step })
            }
        };
        let chunk = self
            .spec
            .tuned(&mut self.tuning, &DeltaProductChunkTuning(dp_state))?;
        let project = self.projection(DeltaProductProjectTuning(project_tuning()))?;
        Ok(match (project, step, chunk) {
            (Some(project), Some(step), Some(chunk)) => Some(RecurrentFormKernels::DeltaProduct {
                project,
                step,
                chunk,
            }),
            _ => None,
        })
    }

    /// A Kimi Delta Attention layer's projection, up projections (publishing
    /// its gate and decay inputs in A) and state entries.
    fn kimi_delta(
        &mut self,
        b: RecurrentBinding,
        [gate_up, alpha_up]: [Element; 2],
        ranks: [u64; 2],
        shape: &RecurrentShape,
        state: RecurrentState,
    ) -> Result<Option<RecurrentFormKernels>, CatalogFailure> {
        let state = KimiState(state);
        let step = self
            .spec
            .tuned(&mut self.tuning, &KimiStepTuning(state.clone()))?;
        let chunk = self.spec.tuned(&mut self.tuning, &KimiChunkTuning(state))?;
        let project = self.projection(KimiProjectTuning {
            norm: b.norm,
            qkv: b.qkv,
            gate: b.gate,
            alpha: b.alpha,
            beta: b.beta,
            activation: b.activation,
            ranks,
            shape: shape.clone(),
            epsilon: self.epsilon,
        })?;
        let mut up = |weight, kind| {
            self.projection(ProjectRowsTuning::single(
                weight,
                b.activation,
                kind,
                1,
                b.activation,
                shape.scopes.clone(),
            ))
        };
        let gate_up = up(gate_up, WeightKind::RecurrentGateUp)?;
        let alpha_up = up(alpha_up, WeightKind::RecurrentAlphaUp)?;
        Ok(match (project, gate_up, alpha_up, step, chunk) {
            (Some(project), Some(gate_up), Some(alpha_up), Some(step), Some(chunk)) => {
                Some(RecurrentFormKernels::Kimi(KimiKernels {
                    project,
                    gate_up,
                    alpha_up,
                    step,
                    chunk,
                }))
            }
            _ => None,
        })
    }

    fn dense(
        &mut self,
        binding: DenseBinding,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<DenseKernels>, CatalogFailure> {
        let DenseBinding {
            features,
            norm,
            gate,
            up,
            down,
            activation,
            function,
            limit,
            tail,
            // The tunings read their scale ports' extents from the plan.
            scales: _,
            plain_input,
            input_basis: _,
        } = binding;
        let hidden = self.hidden;
        let expand = match gate {
            Some(gate) => self
                .projection(DenseExpandTuning {
                    hidden,
                    features,
                    norm,
                    gate,
                    up,
                    activation,
                    gate_kind: WeightKind::DenseGate,
                    up_kind: WeightKind::DenseUp,
                    function,
                    limit,
                    scopes: scopes.clone(),
                    epsilon: self.epsilon,
                    pre_normed: false,
                    rht: binding.fused_rht_up(),
                })?
                .map(DenseExpansionKernel::Gated),
            None => self
                .projection(DenseUpTuning {
                    hidden,
                    features,
                    norm,
                    up,
                    activation,
                    up_kind: WeightKind::DenseUp,
                    function,
                    scopes: scopes.clone(),
                    epsilon: self.epsilon,
                })?
                .map(DenseExpansionKernel::Plain),
        };
        let output = match tail {
            SublayerTail::Residual => self
                .projection(DenseOutputTuning {
                    hidden,
                    features,
                    down,
                    activation,
                    down_kind: WeightKind::DenseDown,
                    scopes: scopes.clone(),
                    inject_width: 0,
                })?
                .map(SublayerOutput::Residual),
            SublayerTail::PostNorm { norm, .. } => self
                .post_norm(
                    WeightKind::DenseDown,
                    down,
                    activation,
                    norm,
                    binding.fused_rht_down(),
                    scopes.clone(),
                )?
                .map(SublayerOutput::PostNorm),
            SublayerTail::GatedPostNorm { norm, gate } => self
                .gated_post_norm(
                    WeightKind::DenseDown,
                    down,
                    activation,
                    norm,
                    gate,
                    binding.fused_rht_down(),
                    scopes.clone(),
                )?
                .map(SublayerOutput::GatedPostNorm),
        };
        let rht = match binding.input_basis.filter(|_| binding.uses_rht()) {
            None => Some(None),
            Some(basis) => {
                let rht_up = binding.rht_up();
                let rht_down = binding.rht_down();
                let fused_up = binding.fused_rht_up();
                let fused_down = binding.fused_rht_down();
                let ext_up = binding.needs_external_rht_up();
                let ext_down = binding.needs_external_rht_down();
                let rht_k = if ext_up || ext_down {
                    fixed!(
                        self.spec,
                        block_fwht_256,
                        format!("A={}", activation.name()),
                        block_fwht_256::Elements { A: activation }
                    )
                    .map(Some)
                } else {
                    Some(None)
                };
                let pre_norm = if ext_up {
                    let (nw, nm) = if plain_input {
                        (Element::f32(), 0)
                    } else {
                        (norm, hidden)
                    };
                    fixed!(
                        self.spec,
                        readout_features_rows,
                        format!("D={hidden},NW={},A={}", nw.name(), activation.name()),
                        readout_features_rows::Elements {
                            NW: nw,
                            A: activation,
                        },
                        statics &[("D", hidden), ("PT", 1), ("NM", nm)]
                    )
                    .map(Some)
                } else {
                    Some(None)
                };
                let gated_up = match (ext_up, gate) {
                    (true, Some(gate_el)) => {
                        let seg = self.projection(ProjectSegmentsTuning {
                            weights: [gate_el, up, gate_el, gate_el],
                            activation,
                            output: activation,
                            callers: vec![ProjectSegmentsCaller {
                                kinds: [
                                    Some(WeightKind::DenseGate),
                                    Some(WeightKind::DenseUp),
                                    None,
                                    None,
                                ],
                                scopes,
                            }],
                        })?;
                        let glu = fixed!(
                            self.spec,
                            glu_rows,
                            format!("A={}", activation.name()),
                            glu_rows::Elements { A: activation }
                        );
                        seg.zip(glu).map(Some)
                    }
                    _ => Some(None),
                };
                match (rht_k, pre_norm, gated_up) {
                    (Some(rht), Some(pre_norm), Some(gated_up)) => Some(Some(DenseRhtKernels {
                        basis,
                        rht_up,
                        rht_down,
                        fused_up,
                        fused_down,
                        rht,
                        pre_norm,
                        gated_up,
                    })),
                    _ => None,
                }
            }
        };
        Ok(match (expand, output, rht) {
            (Some(expand), Some(output), Some(rht)) => Some(DenseKernels { expand, output, rht }),
            _ => None,
        })
    }

    /// A per-layer input sublayer: its gate, then the post-norm tail of its
    /// projection back to the hidden width.
    fn per_layer(
        &mut self,
        binding: crate::PerLayerBinding,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<PerLayerKernels>, CatalogFailure> {
        let SublayerTail::PostNorm { norm, .. } = binding.tail else {
            return Err(CatalogFailure::Preparation {
                entry: "per_layer_gate",
                bindings: format!("{binding:?}"),
                outcome: "a per-layer input sublayer ends in a post-norm tail".into(),
            });
        };
        let gate = self.projection(super::tuning::per_layer::PerLayerGateTuning {
            binding,
            scopes: scopes.clone(),
        })?;
        let output = self.post_norm(
            WeightKind::PerLayerProjection,
            binding.projection,
            binding.activation,
            norm,
            0,
            scopes,
        )?;
        Ok(gate
            .zip(output)
            .map(|(gate, output)| PerLayerKernels { gate, output }))
    }

    /// An n-gram input sublayer; `scopes` are its sublayers' scopes.
    fn ngram(
        &mut self,
        binding: crate::NGramBinding,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<NGramKernels>, CatalogFailure> {
        let projection = |kind| {
            ProjectRowsTuning::single(
                match kind {
                    WeightKind::NGramKey => binding.key,
                    _ => binding.value,
                },
                binding.activation,
                kind,
                1,
                Element::f32(),
                scopes.clone(),
            )
        };
        let key = self.projection(projection(WeightKind::NGramKey))?;
        let value = self.projection(projection(WeightKind::NGramValue))?;
        let rows = self.spec.fixed(
            "fixed",
            &binding.rule.statics(),
            ngram_rows::native_entry(),
        )?;
        let stored = self.spec.fixed(
            &format!(
                "E={},A={}",
                binding.table.name(),
                binding.activation.name()
            ),
            &[("W", binding.width)],
            stored_rows::native_entry_with(stored_rows::Elements {
                E: binding.table,
                A: binding.activation,
            }),
        )?;
        let norm = format!("NW={}", binding.norm.name());
        let gate = self.spec.fixed(
            &norm,
            &[
                ("H", binding.hidden),
                ("S", binding.streams),
                ("PR", binding.gate.product()),
                ("NM", binding.rule.media_blocking),
            ],
            ngram_gate::native_entry_with(ngram_gate::Elements { NW: binding.norm }),
        )?;
        let output = match binding.convolution {
            None => self
                .spec
                .fixed(
                    "fixed",
                    &[("H", binding.hidden), ("S", binding.streams)],
                    ngram_add::native_entry(),
                )?
                .map(NGramOutputKernel::Add),
            Some(taps) => self
                .spec
                .fixed(
                    &norm,
                    &[
                        ("H", binding.hidden),
                        ("S", binding.streams),
                        ("K", taps.kernel),
                    ],
                    ngram_inject::native_entry_with(ngram_inject::Elements { NW: binding.norm }),
                )?
                .map(NGramOutputKernel::Inject),
        };
        let rht = match binding.input_basis {
            Some(_) => fixed!(
                self.spec,
                block_fwht_256,
                format!("A={}", binding.activation.name()),
                block_fwht_256::Elements { A: binding.activation }
            )
            .map(Some),
            None => Some(None),
        };
        Ok(match (rows, stored, rht, key, value, gate, output) {
            (
                Some(rows),
                Some(stored),
                Some(rht),
                Some(key),
                Some(value),
                Some(gate),
                Some(output),
            ) => Some(NGramKernels {
                rows,
                stored,
                rht,
                key,
                value,
                gate,
                output,
            }),
            _ => None,
        })
    }

    /// The hyper-connection streams entries of mix sites `sites` (each
    /// site's entry bindings at its scope) that `prepared` lacks: each
    /// distinct `stream_mix_down` and `stream_mix_up` binding prepared once,
    /// tuned over every site that binds it in site order; the Sinkhorn
    /// entries of each distinct block binding `sinkhorn`, untuned; and the
    /// widening of the embedded rows.
    fn streams(
        &mut self,
        prepared: &mut StreamsEntryKernels,
        sites: &[(SiteEntryBindings, WeightScope)],
        low_rank: &[crate::operators::streams::LowRankGeometry],
        sinkhorn: &[SinkhornBinding],
        static_streams: &[StaticBinding],
    ) -> Result<(), CatalogFailure> {
        if sites.is_empty()
            && low_rank.is_empty()
            && sinkhorn.is_empty()
            && static_streams.is_empty()
        {
            return Ok(());
        }
        for &binding in static_streams {
            if prepared.static_streams.contains_key(&binding) {
                continue;
            }
            let StaticBinding { hidden, streams } = binding;
            let join_width = streams + streams * streams;
            let spec = &mut self.spec;
            let read_site = spec.fixed(
                &format!("H={hidden} S={streams} W=1 D=0"),
                &[("H", hidden), ("S", streams), ("W", 1), ("D", 0)],
                stream_read_static::native_entry(),
            )?;
            let read_dual = spec.fixed(
                &format!("H={hidden} S={streams} W=1 D=1"),
                &[("H", hidden), ("S", streams), ("W", 1), ("D", 1)],
                stream_read_static::native_entry(),
            )?;
            let read_only = spec.fixed(
                &format!("H={hidden} S={streams} W=0 D=0"),
                &[("H", hidden), ("S", streams), ("W", 0), ("D", 0)],
                stream_read_static::native_entry(),
            )?;
            let join = spec.fixed(
                &format!("H={hidden} SN={streams} IN={join_width}"),
                &[("H", hidden), ("SN", streams), ("IN", join_width)],
                stream_join::native_entry(),
            )?;
            if !prepared.extract.contains_key(&(hidden, streams)) {
                if let Some(extract) = spec.fixed(
                    &format!("H={hidden} S={streams} P=1"),
                    &[("H", hidden), ("S", streams), ("P", 1)],
                    stream_collapse::native_entry(),
                )? {
                    prepared.extract.insert((hidden, streams), extract);
                }
            }
            if let (Some(read_site), Some(read_dual), Some(read_only), Some(join)) =
                (read_site, read_dual, read_only, join)
            {
                prepared.join.insert((hidden, streams, join_width), join.clone());
                prepared.static_streams.insert(
                    binding,
                    StaticStreamKernels {
                        read_site,
                        read_dual,
                        read_only,
                        join,
                    },
                );
            }
        }
        for &binding in sinkhorn {
            if prepared.sinkhorn.contains_key(&binding) {
                continue;
            }
            let SinkhornBinding { hidden, streams, exit, .. } = binding;
            let carried = binding.carried();
            let join_width = streams + streams * streams;
            let label = format!("H={hidden} S={streams} P={carried}");
            let spec = &mut self.spec;
            let site = spec.at_defaults(
                &label,
                &[("H", hidden), ("S", streams), ("P", carried)],
                stream_mix_sinkhorn::native_entry(),
            )?;
            let collapse = spec.fixed(
                &format!("H={hidden} S={streams} P={}", exit.previous()),
                &[("H", hidden), ("S", streams), ("P", exit.previous())],
                stream_collapse::native_entry(),
            )?;
            let join = spec.fixed(
                &format!("H={hidden} SN={streams} IN={join_width}"),
                &[("H", hidden), ("SN", streams), ("IN", join_width)],
                stream_join::native_entry(),
            )?;
            let extract = if exit.previous() == 1 {
                collapse.clone()
            } else if let Some(existing) = prepared.extract.get(&(hidden, streams)) {
                Some(existing.clone())
            } else {
                spec.fixed(
                    &format!("H={hidden} S={streams} P=1"),
                    &[("H", hidden), ("S", streams), ("P", 1)],
                    stream_collapse::native_entry(),
                )?
            };
            if let Some(extract) = extract {
                prepared.extract.insert((hidden, streams), extract);
            }
            if let (Some(site), Some(collapse), Some(join)) = (site, collapse, join) {
                prepared.join.insert((hidden, streams, join_width), join.clone());
                prepared.sinkhorn.insert(binding, SinkhornKernels { site, collapse, join });
            }
        }
        let mut seen_low_rank = HashSet::new();
        for &geom in low_rank {
            if !seen_low_rank.insert((geom.hidden, geom.streams)) {
                continue;
            }
            let (hidden, streams) = (geom.hidden, geom.streams);
            if !prepared.join.contains_key(&(hidden, streams, streams)) {
                if let Some(join) = self.spec.fixed(
                    &format!("H={hidden} SN={streams} IN={streams}"),
                    &[("H", hidden), ("SN", streams), ("IN", streams)],
                    stream_join::native_entry(),
                )? {
                    prepared.join.insert((hidden, streams, streams), join);
                }
            }
            if !prepared.extract.contains_key(&(hidden, streams)) {
                if let Some(extract) = self.spec.fixed(
                    &format!("H={hidden} S={streams} P=1"),
                    &[("H", hidden), ("S", streams), ("P", 1)],
                    stream_collapse::native_entry(),
                )? {
                    prepared.extract.insert((hidden, streams), extract);
                }
            }
        }
        let downs = ordered_layers(sites.iter().map(|(site, scope)| (site.down, *scope)));
        for (binding, scopes) in downs {
            if prepared.down.contains_key(&binding) {
                continue;
            }
            let kernel = match binding.fused_rht {
                Some(rht_mode) => self
                    .projection(StreamMixDownTuning {
                        binding,
                        scopes,
                        epsilon: self.epsilon,
                    })?
                    .map(|kernel| MixDownKernel::Fused { kernel, rht_mode }),
                None => {
                    let basis = binding
                        .input_basis
                        .expect("unfused stream_mix_down requires an input basis");
                    let rms = fixed!(
                        self.spec,
                        stream_group_rms,
                        format!("NW={},A={}", binding.norm.name(), binding.activation.name()),
                        stream_group_rms::Elements {
                            NW: binding.norm,
                            A: binding.activation,
                        }
                    );
                    let rht = fixed!(
                        self.spec,
                        block_fwht_256,
                        format!("A={}", binding.activation.name()),
                        block_fwht_256::Elements { A: binding.activation }
                    );
                    let down = self.projection(ProjectRowsTuning::single(
                        binding.down,
                        binding.activation,
                        WeightKind::HyperConnectionDown,
                        1,
                        Element::f32(),
                        scopes.clone(),
                    ))?;
                    let inject = match binding.inject {
                        Some(el) => self
                            .projection(ProjectRowsTuning::single(
                                el,
                                binding.activation,
                                WeightKind::HyperConnectionInject,
                                1,
                                Element::f32(),
                                scopes,
                            ))?
                            .map(Some),
                        None => Some(None),
                    };
                    let activate = fixed!(
                        self.spec,
                        stream_mix_activate,
                        format!("A={}", binding.activation.name()),
                        stream_mix_activate::Elements { A: binding.activation }
                    );
                    match (rms, rht, down, inject, activate) {
                        (Some(rms), Some(rht), Some(down), Some(inject), Some(activate)) => {
                            Some(MixDownKernel::Rotated {
                                basis,
                                down_rht: binding.down_rht(),
                                inject_rht: binding.inject_rht(),
                                rms,
                                rht,
                                down,
                                inject,
                                activate,
                            })
                        }
                        _ => None,
                    }
                }
            };
            if let Some(kernel) = kernel {
                prepared.down.insert(binding, kernel);
            }
        }
        let ups = ordered_layers(sites.iter().map(|(site, scope)| (site.up, *scope)));
        for (binding, scopes) in ups {
            if prepared.up.contains_key(&binding) {
                continue;
            }
            let kernel = match binding.fused_rht {
                Some(rht_mode) => self
                    .projection(StreamMixUpTuning { binding, scopes })?
                    .map(|kernel| MixUpKernel::Fused { kernel, rht_mode }),
                None => {
                    let basis = binding
                        .input_basis
                        .expect("unfused stream_mix_up requires an input basis");
                    let rht = fixed!(
                        self.spec,
                        block_fwht_256,
                        format!("A={}", binding.activation.name()),
                        block_fwht_256::Elements { A: binding.activation }
                    );
                    let up = self.projection(ProjectRowsTuning::single(
                        binding.up,
                        binding.activation,
                        WeightKind::HyperConnectionUp,
                        1,
                        Element::f32(),
                        scopes,
                    ))?;
                    let collapse = fixed!(
                        self.spec,
                        stream_mix_up_collapse,
                        format!("NW={}", binding.norm.name()),
                        stream_mix_up_collapse::Elements { NW: binding.norm }
                    );
                    match (rht, up, collapse) {
                        (Some(rht), Some(up), Some(collapse)) => Some(MixUpKernel::Rotated {
                            basis,
                            rht,
                            up,
                            collapse,
                        }),
                        _ => None,
                    }
                }
            };
            if let Some(kernel) = kernel {
                prepared.up.insert(binding, kernel);
            }
        }
        if prepared.repeat.is_none() {
            let spec = &mut self.spec;
            prepared.repeat = fixed!(spec, repeat_rows, "fixed");
        }
        Ok(())
    }

    /// The per-layer entry: the embedding's projection into F32 per-layer
    /// channels and their combination with the host-table rows.
    fn per_layer_entry(
        &mut self,
        binding: crate::PerLayerEntryBinding,
    ) -> Result<Option<PerLayerEntryKernels>, CatalogFailure> {
        let project = self.projection(ProjectRowsTuning::single(
            binding.projection,
            binding.activation,
            WeightKind::PerLayerModelProjection,
            1,
            Element::f32(),
            vec![WeightScope::Target],
        ))?;
        let spec = &mut self.spec;
        let activation = binding
            .activation
            .dtype()
            .ok_or_else(|| CatalogFailure::Preparation {
                entry: "import_dense",
                bindings: format!("{binding:?}"),
                outcome: "the activation element is not dense".into(),
            })?;
        let round = fixed!(
            spec,
            import_dense,
            dense_binding_name(seismic::DType::F32, activation),
            import_dense::Elements {
                E: Element::f32(),
                U: binding.activation,
            }
        );
        let table = match (binding.table_source.dtype(), binding.table.dtype()) {
            (Some(source), Some(resident)) => fixed!(
                spec,
                import_dense,
                dense_binding_name(source, resident),
                import_dense::Elements {
                    E: binding.table_source,
                    U: binding.table,
                }
            )
            .map(TableConversion::Dense),
            _ => fixed!(
                spec,
                repack_weight,
                element_binding_name(binding.table_source, binding.table),
                repack_weight::Elements {
                    E: binding.table_source,
                    U: binding.table,
                }
            )
            .map(TableConversion::Repack),
        };
        let copy = fixed!(spec, conditioning_overlay, "fixed");
        let inputs = self.spec.fixed(
            &format!("TW={},NW={}", binding.table.name(), binding.norm.name()),
            &[("L", binding.layers), ("P", binding.width)],
            per_layer_inputs::native_entry_with(per_layer_inputs::Elements {
                TW: binding.table,
                NW: binding.norm,
            }),
        )?;
        Ok(match (round, project, table, inputs, copy) {
            (Some(round), Some(project), Some(table), Some(inputs), Some(copy)) => {
                Some(PerLayerEntryKernels {
                    round,
                    project,
                    table,
                    inputs,
                    copy,
                })
            }
            _ => None,
        })
    }

    /// A dense branch beside a routed branch; `scopes` are the parallel
    /// sublayers' scopes, whose branches hold the weights.
    fn parallel(
        &mut self,
        binding: crate::ParallelBinding,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<ParallelKernels>, CatalogFailure> {
        let branch_scopes = |branch: usize| {
            scopes
                .iter()
                .map(|scope| match *scope {
                    WeightScope::TargetSublayer(sublayer) => {
                        Ok(crate::operators::parallel::DenseBesideRouted::scopes(sublayer)[branch])
                    }
                    other => Err(CatalogFailure::Preparation {
                        entry: "moe_tail",
                        bindings: format!("{binding:?}"),
                        outcome: format!("parallel branches in {other:?}"),
                    }),
                })
                .collect::<Result<Vec<_>, _>>()
        };
        let (dense_scopes, routed_scopes) = (branch_scopes(0)?, branch_scopes(1)?);
        let dense = binding.dense;
        let expand = self.projection(DenseExpandTuning {
            hidden: self.hidden,
            features: dense.features,
            norm: dense.norm,
            gate: dense.gate,
            up: dense.up,
            activation: dense.activation,
            gate_kind: WeightKind::DenseGate,
            up_kind: WeightKind::DenseUp,
            function: dense.function,
            limit: dense.limit,
            scopes: dense_scopes.clone(),
            epsilon: self.epsilon,
            pre_normed: false,
            rht: 0,
        })?;
        let down = self.projection(ProjectRowsTuning::single(
            dense.down,
            dense.activation,
            WeightKind::DenseDown,
            1,
            Element::f32(),
            dense_scopes,
        ))?;
        let routed = self.general_routed(binding.routed, routed_scopes)?;
        let tail = fixed!(
            self.spec,
            moe_tail,
            format!("NW={}", binding.norm.name()),
            moe_tail::Elements { NW: binding.norm }
        );
        Ok(match (expand, down, routed, tail) {
            (Some(expand), Some(down), Some(routed), Some(tail)) => Some(ParallelKernels {
                expand,
                down,
                routed,
                tail,
            }),
            _ => None,
        })
    }

    /// Execute `f` with `self.served_rows` set to `served`, restoring the
    /// prior range afterwards.
    fn with_served_rows<R>(&mut self, served: Range<u64>, f: impl FnOnce(&mut Self) -> R) -> R {
        let previous = std::mem::replace(&mut self.served_rows, served);
        let result = f(self);
        self.served_rows = previous;
        result
    }

    /// Reachable row-count range of a shared draft head reading target
    /// history (`shared_head_graph_classes`): every pass runs one row per
    /// active drafting slot.
    fn shared_head_served_rows(&self) -> Range<u64> {
        let Some(limits) = self.selection_limits else {
            return EVERY_ROW;
        };
        let slot_bound = crate::programs::native_shared_head::shared_head_slot_bound(limits);
        let max_slots = magnitude_batching::row_classes(slot_bound)
            .last()
            .copied()
            .unwrap_or(0) as u64;
        if max_slots == 0 {
            EVERY_ROW
        } else {
            1..(max_slots + 1)
        }
    }

    /// Reachable row-count ranges of a causal draft head's drafting and
    /// readout passes (`head_graph_classes`). Priming/causal-only passes
    /// still run up to `max_launch_rows` (`EVERY_ROW`).
    fn head_served_bounds(&self, head_plan: &HeadProgramPlan) -> Option<(Range<u64>, Range<u64>)> {
        let limits = self.selection_limits?;
        let row_classes = magnitude_batching::row_classes(limits.max_launch_rows);
        let slot_bound = limits.max_launch_slots.min(limits.max_launch_rows);
        let slot_classes = magnitude_batching::row_classes(slot_bound);
        let method = self.method?;
        let model = self.tuning.model();
        let proposals = method.draft_rows();
        let fronts = model.load.chains_front();
        let banked = head_plan.has_bank();
        let front_max = if fronts {
            row_classes
                .iter()
                .map(|&rows| rows as u64)
                .filter(|&rows| rows <= magnitude_kernels::constants::VERIFY_ROWS)
                .max()
                .unwrap_or(0)
        } else {
            0
        };
        let mut max_draft_slots = 0u64;
        let mut max_draft_rows = front_max;
        for slots in slot_classes.iter().map(|&slots| slots as u64) {
            let Some(entry_bound) = crate::programs::native_head::head_draft_entry_bound(
                limits,
                proposals,
                banked,
                slots,
            ) else {
                continue;
            };
            max_draft_slots = max_draft_slots.max(slots);
            if let Some(entry_max) = row_classes
                .iter()
                .map(|&rows| rows as u64)
                .filter(|&rows| rows >= slots && rows <= entry_bound)
                .max()
            {
                max_draft_rows = max_draft_rows.max(entry_max);
            }
        }
        if max_draft_rows == 0 {
            return None;
        }
        let max_readout_rows = max_draft_slots.max(front_max).max(1);
        Some((1..(max_draft_rows + 1), 1..(max_readout_rows + 1)))
    }

    /// Reachable row-count ranges of a separate draft's block, readout,
    /// selector, markov, and corrector passes (`draft_graph_classes`).
    /// Context injection runs at `entry_rows` up to `max_launch_rows`
    /// (`EVERY_ROW`).
    fn draft_served_bounds(&self, draft_plan: &DraftProgramPlan) -> Option<DraftServedBounds> {
        let limits = self.selection_limits?;
        let model = self.tuning.model();
        let draft = model.definition.draft.as_ref()?;
        let method = self.method?;
        let max_proposals = method.draft_rows();
        let banked = draft_plan.has_bank();
        let slot_classes = magnitude_batching::row_classes(limits.max_drafting_slots);
        let generated = method.block_widths();
        let mut max_block_rows = 0u64;
        let mut max_output_rows = 0u64;
        let mut max_mask_outputs = 0u64;
        let mut max_slots = 0u64;
        for &g in &generated {
            let block = draft.block_rows(g as u64);
            let mask_rows = block.saturating_sub(1);
            for &slots in &slot_classes {
                let slots = slots as u64;
                if crate::programs::native_draft::draft_entry_bound(
                    limits,
                    max_proposals,
                    draft,
                    banked,
                    slots,
                    g as u64,
                )
                .is_some()
                {
                    max_slots = max_slots.max(slots);
                    max_block_rows = max_block_rows.max(slots * block);
                    max_output_rows = max_output_rows.max(slots * (g as u64));
                    max_mask_outputs = max_mask_outputs.max(slots * mask_rows);
                }
            }
        }
        if max_block_rows == 0 {
            return None;
        }
        Some(DraftServedBounds {
            block: 1..(max_block_rows + 1),
            outputs: 1..(max_output_rows.max(1) + 1),
            mask_outputs: 1..(max_mask_outputs.max(1) + 1),
            slots: 1..(max_slots.max(1) + 1),
            max_mask_outputs,
        })
    }

    /// A projecting entry's kernels: `case` tuned at each range of its rows
    /// ([`Specializer::tuned_ranges`]), each range its own unit, which a
    /// graph node binds by its rows.
    fn projection<T: EntryTuning>(
        &mut self,
        case: T,
    ) -> Result<Option<RangedKernels<T::Entry>>, CatalogFailure> {
        self.served_projection(EVERY_ROW, case)
    }

    /// [`Self::projection`] of an entry whose launches take the rows of
    /// `served` alone (a routed form's decode or grouped rows): its
    /// partition's ranges of them, intersected with the active graph call
    /// site's reachable row range (`self.served_rows`).
    fn served_projection<T: EntryTuning>(
        &mut self,
        served: Range<u64>,
        case: T,
    ) -> Result<Option<RangedKernels<T::Entry>>, CatalogFailure> {
        let served = narrow_served(served, self.served_rows.clone());
        self.spec.tuned_ranges(&mut self.tuning, served, case)
    }

    /// [`Self::served_projection`] for a grouped routed-experts entry that
    /// executes across merged prompt passes (`routed_experts`,
    /// `routed_experts_up`): when the entry serves target layers, its demand
    /// walk uses `graph_demand.target_pass` over those target layers rather
    /// than per-launch `target` demand.
    fn served_pass_projection<T: EntryTuning>(
        &mut self,
        served: Range<u64>,
        scopes: &[WeightScope],
        case: T,
    ) -> Result<Option<RangedKernels<T::Entry>>, CatalogFailure> {
        let target_layers = scopes
            .iter()
            .filter(|scope| matches!(scope, WeightScope::TargetSublayer(_)))
            .count();
        let previous = self
            .graph_demand
            .as_ref()
            .filter(|_| target_layers > 0)
            .and_then(|demand| {
                self.tuning
                    .swap_invocations(demand.target_pass.scaled(target_layers), false)
            });
        let result = self.served_projection(served, case);
        if let Some((calls, repeat_case)) = previous {
            self.tuning.set_invocations(calls, repeat_case);
        }
        result
    }

    /// [`Self::served_projection`] of a dependant of `prerequisite`'s
    /// ranges over the same rows ([`Specializer::tuned_ranges_following`]):
    /// each range keeps the bits of the prerequisite's kernel of its rows.
    fn served_projection_following<T: EntryTuning, P: EntryTuning>(
        &mut self,
        served: Range<u64>,
        case: T,
        prerequisite: P,
    ) -> Result<Option<RangedKernels<T::Entry>>, CatalogFailure> {
        let served = narrow_served(served, self.served_rows.clone());
        self.spec
            .tuned_ranges_following(&mut self.tuning, served, case, prerequisite)
    }

    /// Tune and prepare every `project_rows` and `project_segments` kernel
    /// executed by `PreparedBlockAttnRes` (target `ResidualForm::BlockAttention`
    /// decoders) as `RangedKernels` over `EVERY_ROW`, weighted by their live
    /// per-step invocation counts.
    fn block_attn_res_projections(&mut self) -> Result<(), CatalogFailure> {
        use magnitude_family_contracts::{
            AttentionGate, AttentionSinks, BlockAttentionStream, CrossPassInput, InputNorm,
            MessageControllerPart, Operator, WeightRole,
        };

        #[derive(Clone, Copy)]
        struct Meta {
            element: Element,
            n: u64,
            k: u64,
            scale_extent: u64,
            bound_extent: u64,
        }

        struct RowJob {
            key: ProjectRowsKey,
            callers: Vec<ProjectRowsCaller>,
            calls: usize,
            served: Range<u64>,
        }

        struct SegJob {
            key: ProjectSegmentsKey,
            callers: Vec<ProjectSegmentsCaller>,
            calls: usize,
        }

        let output_served = DECODE_SERVED;

        let (row_jobs, seg_jobs) = {
            let model = self.tuning.model();
            let decoder = &model.definition.decoder;
            let load = model.load;
            let activation =
                Element::dense(crate::planning::activation_dtype(decoder.activation_dtype));

            let weight_meta = |role: WeightRole| -> Option<Meta> {
                let wp = load.weight_by_role(role)?;
                let [n, k] = match wp.shape.as_slice() {
                    [rows, cols] if *rows > 0 && *cols > 0 => [*rows, *cols],
                    _ => return None,
                };
                Some(Meta {
                    element: wp.resident,
                    n,
                    k,
                    scale_extent: wp.scale_extent(),
                    bound_extent: wp.bound,
                })
            };

            let mut row_jobs: Vec<RowJob> = Vec::new();
            let mut row_index: HashMap<ProjectRowsKey, usize> = HashMap::new();
            let mut record_row = |a: Element,
                                  w: Meta,
                                  y: Element,
                                  g: u64,
                                  kinds: &[WeightKind],
                                  scope: WeightScope,
                                  calls: usize| {
                let stacked = kinds.len() > 1;
                let key = ProjectRowsKey {
                    activation: a,
                    weight: w.element,
                    output: y,
                    groups: g,
                    k: w.k,
                    n: w.n,
                    scale_extent: if stacked { 0 } else { w.scale_extent },
                    bound_extent: if stacked { 0 } else { w.bound_extent },
                };
                if let Some(&idx) = row_index.get(&key) {
                    let job = &mut row_jobs[idx];
                    if let Some(caller) = job.callers.iter_mut().find(|c| c.kinds == kinds) {
                        if !caller.scopes.contains(&scope) {
                            caller.scopes.push(scope);
                        }
                    } else {
                        job.callers.push(ProjectRowsCaller {
                            kinds: kinds.to_vec(),
                            scopes: vec![scope],
                        });
                    }
                    job.calls += calls;
                    let caller_served = if kinds == [WeightKind::Output] {
                        output_served.clone()
                    } else {
                        EVERY_ROW
                    };
                    job.served = super::tuning::ranged::union_range(job.served.clone(), caller_served);
                } else {
                    let idx = row_jobs.len();
                    row_index.insert(key, idx);
                    let caller_served = if kinds == [WeightKind::Output] {
                        output_served.clone()
                    } else {
                        EVERY_ROW
                    };
                    row_jobs.push(RowJob {
                        key,
                        callers: vec![ProjectRowsCaller {
                            kinds: kinds.to_vec(),
                            scopes: vec![scope],
                        }],
                        calls,
                        served: caller_served,
                    });
                }
            };

            let mut seg_jobs: Vec<SegJob> = Vec::new();
            let mut seg_index: HashMap<ProjectSegmentsKey, usize> = HashMap::new();
            let mut record_seg = |a: Element,
                                  segs: &[(WeightKind, Meta)],
                                  y: Element,
                                  scope: WeightScope,
                                  calls: usize| {
                if segs.len() < 2 || segs.len() > 4 {
                    return;
                }
                let k_dim = segs[0].1.k;
                if !segs.iter().all(|(_, w)| w.k == k_dim && w.n > 0) {
                    return;
                }
                let pad_elem = segs[0].1.element;
                let mut slot = [(pad_elem, 0u64, 0u64, 0u64); 4];
                let mut kinds = [None; 4];
                for (i, (kind, w)) in segs.iter().enumerate() {
                    slot[i] = (w.element, w.n, w.scale_extent, w.bound_extent);
                    kinds[i] = Some(*kind);
                }
                let key = ProjectSegmentsKey {
                    activation: a,
                    output: y,
                    k: k_dim,
                    segments: slot,
                };
                if let Some(&idx) = seg_index.get(&key) {
                    let job = &mut seg_jobs[idx];
                    if let Some(caller) = job.callers.iter_mut().find(|c| c.kinds == kinds) {
                        if !caller.scopes.contains(&scope) {
                            caller.scopes.push(scope);
                        }
                    } else {
                        job.callers.push(ProjectSegmentsCaller {
                            kinds,
                            scopes: vec![scope],
                        });
                    }
                    job.calls += calls;
                } else {
                    let idx = seg_jobs.len();
                    seg_index.insert(key, idx);
                    seg_jobs.push(SegJob {
                        key,
                        callers: vec![ProjectSegmentsCaller {
                            kinds,
                            scopes: vec![scope],
                        }],
                        calls,
                    });
                }
            };

            if let Some(out_meta) = weight_meta(WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Output,
            }) {
                // Live graphed serving runs `readout_head_rows` for the target
                // LM head; `PreparedBlockAttnRes::projects[Output]` is only
                // reached by ungraphed fallback/test calls, so give it zero
                // live demand instead of burning tuning budget on N=vocab.
                record_row(
                    activation,
                    out_meta,
                    Element::f32(),
                    1,
                    &[WeightKind::Output],
                    WeightScope::Target,
                    0,
                );
            }

            for (b_idx, block) in decoder.blocks.iter().enumerate() {
                for (s_idx, sublayer) in block.sublayers.iter().enumerate() {
                    let scope = sublayer_scope(b_idx, s_idx as u32);
                    if let InputNorm::BlockAttention(input) = &sublayer.input {
                        let streams: &[BlockAttentionStream] = match &input.cross_pass {
                            CrossPassInput::None => &[],
                            CrossPassInput::Single(_) => &[BlockAttentionStream::Shared],
                            CrossPassInput::SplitQkv { .. } => &[
                                BlockAttentionStream::Query,
                                BlockAttentionStream::Key,
                                BlockAttentionStream::Value,
                            ],
                        };
                        let mut split_metas: Vec<(BlockAttentionStream, Meta, Meta, Meta)> =
                            Vec::with_capacity(streams.len());
                        for &stream in streams {
                            let down_kind = WeightKind::MessageController {
                                stream,
                                part: MessageControllerPart::Down,
                            };
                            let gain_kind = WeightKind::MessageController {
                                stream,
                                part: MessageControllerPart::Gain,
                            };
                            let forget_kind = WeightKind::MessageController {
                                stream,
                                part: MessageControllerPart::Forget,
                            };
                            if let (Some(down_w), Some(gain_w), Some(forget_w)) = (
                                weight_meta(WeightRole { scope, kind: down_kind }),
                                weight_meta(WeightRole { scope, kind: gain_kind }),
                                weight_meta(WeightRole { scope, kind: forget_kind }),
                            ) {
                                split_metas.push((stream, down_w, gain_w, forget_w));
                            }
                        }
                        let resolved = |w: Meta| {
                            crate::operators::block_attn_res::ResolvedWeightMeta {
                                element: w.element,
                                rank: 2,
                                rows: w.n,
                                cols: w.k,
                                unscaled_unbounded: w.scale_extent == 0 && w.bound_extent == 0,
                            }
                        };
                        let down_g3 = split_metas.len() == 3 && {
                            let down_metas: Vec<_> =
                                split_metas.iter().map(|(_, d, _, _)| resolved(*d)).collect();
                            crate::operators::block_attn_res::dense_unscaled_group_compat(
                                &down_metas,
                            )
                        };
                        let gf_g3 = split_metas.len() == 3 && {
                            let gf_metas: Vec<_> = split_metas
                                .iter()
                                .flat_map(|(_, _, g, f)| [resolved(*g), resolved(*f)])
                                .collect();
                            crate::operators::block_attn_res::dense_unscaled_group_compat(&gf_metas)
                        };
                        let grouped_fast = down_g3 && gf_g3;
                        if down_g3 {
                            let d0 = split_metas[0].1;
                            let down_kinds = [
                                WeightKind::MessageController {
                                    stream: split_metas[0].0,
                                    part: MessageControllerPart::Down,
                                },
                                WeightKind::MessageController {
                                    stream: split_metas[1].0,
                                    part: MessageControllerPart::Down,
                                },
                                WeightKind::MessageController {
                                    stream: split_metas[2].0,
                                    part: MessageControllerPart::Down,
                                },
                            ];
                            record_row(
                                activation,
                                d0,
                                activation,
                                3,
                                &down_kinds,
                                scope,
                                usize::from(grouped_fast),
                            );
                        }
                        if gf_g3 {
                            let g0 = split_metas[0].2;
                            let gf_meta = Meta { n: g0.n * 2, ..g0 };
                            let gf_kinds = [
                                WeightKind::MessageController {
                                    stream: split_metas[0].0,
                                    part: MessageControllerPart::Gain,
                                },
                                WeightKind::MessageController {
                                    stream: split_metas[0].0,
                                    part: MessageControllerPart::Forget,
                                },
                                WeightKind::MessageController {
                                    stream: split_metas[1].0,
                                    part: MessageControllerPart::Gain,
                                },
                                WeightKind::MessageController {
                                    stream: split_metas[1].0,
                                    part: MessageControllerPart::Forget,
                                },
                                WeightKind::MessageController {
                                    stream: split_metas[2].0,
                                    part: MessageControllerPart::Gain,
                                },
                                WeightKind::MessageController {
                                    stream: split_metas[2].0,
                                    part: MessageControllerPart::Forget,
                                },
                            ];
                            record_row(
                                activation,
                                gf_meta,
                                Element::f32(),
                                3,
                                &gf_kinds,
                                scope,
                                usize::from(grouped_fast),
                            );
                        }
                        let single_calls = usize::from(!grouped_fast);
                        for &(stream, down_w, gain_w, forget_w) in &split_metas {
                            let down_kind = WeightKind::MessageController {
                                stream,
                                part: MessageControllerPart::Down,
                            };
                            let gain_kind = WeightKind::MessageController {
                                stream,
                                part: MessageControllerPart::Gain,
                            };
                            let forget_kind = WeightKind::MessageController {
                                stream,
                                part: MessageControllerPart::Forget,
                            };
                            record_row(
                                activation,
                                down_w,
                                activation,
                                1,
                                &[down_kind],
                                scope,
                                single_calls,
                            );
                            record_row(
                                activation,
                                gain_w,
                                Element::f32(),
                                1,
                                &[gain_kind],
                                scope,
                                0,
                            );
                            record_row(
                                activation,
                                forget_w,
                                Element::f32(),
                                1,
                                &[forget_kind],
                                scope,
                                0,
                            );
                            record_seg(
                                activation,
                                &[(gain_kind, gain_w), (forget_kind, forget_w)],
                                Element::f32(),
                                scope,
                                single_calls,
                            );
                        }
                    }

                    if let Operator::Attention(attn) = &sublayer.op {
                        let wq = weight_meta(WeightRole { scope, kind: WeightKind::Query });
                        let wk = weight_meta(WeightRole { scope, kind: WeightKind::Key });
                        let wv = weight_meta(WeightRole { scope, kind: WeightKind::Value });
                        let wg = weight_meta(WeightRole { scope, kind: WeightKind::AttentionGate });
                        let wr = weight_meta(WeightRole { scope, kind: WeightKind::RelativeQuery });
                        let wo =
                            weight_meta(WeightRole { scope, kind: WeightKind::AttentionOutput });

                        let split_streams = matches!(
                            &sublayer.input,
                            InputNorm::BlockAttention(i)
                                if matches!(i.cross_pass, CrossPassInput::SplitQkv { .. })
                        );
                        let fused_qgr = matches!(attn.gate, AttentionGate::Separate { .. })
                            && attn.relative_bias.is_some()
                            && wq.is_some()
                            && wg.is_some()
                            && wr.is_some();
                        let fused_kv = !split_streams && wk.is_some() && wv.is_some();

                        if let Some(w) = wq {
                            record_row(
                                activation,
                                w,
                                activation,
                                1,
                                &[WeightKind::Query],
                                scope,
                                usize::from(!fused_qgr),
                            );
                        }
                        if let Some(w) = wk {
                            record_row(
                                activation,
                                w,
                                activation,
                                1,
                                &[WeightKind::Key],
                                scope,
                                usize::from(!fused_kv),
                            );
                        }
                        if let Some(w) = wv {
                            record_row(
                                activation,
                                w,
                                activation,
                                1,
                                &[WeightKind::Value],
                                scope,
                                usize::from(!fused_kv),
                            );
                        }
                        if let Some(w) = wg {
                            record_row(
                                activation,
                                w,
                                activation,
                                1,
                                &[WeightKind::AttentionGate],
                                scope,
                                usize::from(!fused_qgr),
                            );
                        }
                        if let Some(w) = wr {
                            record_row(
                                activation,
                                w,
                                activation,
                                1,
                                &[WeightKind::RelativeQuery],
                                scope,
                                usize::from(!fused_qgr),
                            );
                        }
                        if let Some(w) = wo {
                            let wo_sharded = load
                                .weight_by_role(WeightRole {
                                    scope,
                                    kind: WeightKind::AttentionOutput,
                                })
                                .is_some_and(|wp| wp.slice != crate::mesh::AxisSlice::Full);
                            let out_elem = if sublayer.post_conv.is_some() && !wo_sharded {
                                activation
                            } else {
                                Element::f32()
                            };
                            record_row(
                                activation,
                                w,
                                out_elem,
                                1,
                                &[WeightKind::AttentionOutput],
                                scope,
                                1,
                            );
                        }
                        if let (Some(wq), Some(wg), Some(wr)) = (wq, wg, wr) {
                            record_seg(
                                activation,
                                &[
                                    (WeightKind::Query, wq),
                                    (WeightKind::AttentionGate, wg),
                                    (WeightKind::RelativeQuery, wr),
                                ],
                                activation,
                                scope,
                                usize::from(fused_qgr),
                            );
                        }
                        if let (Some(wk), Some(wv)) = (wk, wv) {
                            record_seg(
                                activation,
                                &[(WeightKind::Key, wk), (WeightKind::Value, wv)],
                                activation,
                                scope,
                                usize::from(fused_kv),
                            );
                        }
                        if matches!(attn.sinks, AttentionSinks::Dynamic(_)) {
                            if let Some(w) =
                                weight_meta(WeightRole { scope, kind: WeightKind::AttentionSinks })
                            {
                                record_row(
                                    activation,
                                    w,
                                    Element::f32(),
                                    1,
                                    &[WeightKind::AttentionSinks],
                                    scope,
                                    1,
                                );
                            }
                        }
                        for kind in [
                            WeightKind::KeyShortConvDynamic,
                            WeightKind::ValueShortConvDynamic,
                        ] {
                            if let Some(w) = weight_meta(WeightRole { scope, kind }) {
                                record_row(
                                    activation,
                                    w,
                                    Element::f32(),
                                    1,
                                    &[kind],
                                    scope,
                                    1,
                                );
                            }
                        }
                    }
                }
            }
            (row_jobs, seg_jobs)
        };

        for job in row_jobs {
            if let Some(demand) = &self.graph_demand {
                let counts = if job.calls == 0 {
                    InvocationCounts::default()
                } else {
                    demand.target.scaled(job.calls)
                };
                self.tuning.set_invocations(counts, false);
            }
            if let Some(ranged) = self.served_projection(
                job.served,
                ProjectRowsTuning {
                    weight: job.key.weight,
                    activation: job.key.activation,
                    groups: job.key.groups,
                    output: job.key.output,
                    callers: job.callers,
                    rht: 0,
                },
            )? {
                self.block_attn_res_projects.insert(job.key, ranged);
            }
        }

        for job in seg_jobs {
            if let Some(demand) = &self.graph_demand {
                let counts = if job.calls == 0 {
                    InvocationCounts::default()
                } else {
                    demand.target.scaled(job.calls)
                };
                self.tuning.set_invocations(counts, false);
            }
            if let Some(ranged) = self.projection(ProjectSegmentsTuning {
                weights: job.key.segments.map(|s| s.0),
                activation: job.key.activation,
                output: job.key.output,
                callers: job.callers,
            })? {
                self.block_attn_res_segments.insert(job.key, ranged);
            }
        }

        Ok(())
    }

    /// A post-norm tail: the output projection `kind` into F32 rows, then the
    /// row op that normalizes them into the residual.
    fn post_norm(
        &mut self,
        kind: WeightKind,
        weight: Element,
        activation: Element,
        norm: Element,
        rht: u64,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<PostNormKernels>, CatalogFailure> {
        let project = self.projection(
            ProjectRowsTuning::single(weight, activation, kind, 1, Element::f32(), scopes)
                .with_rht(rht),
        )?;
        let residual = fixed!(
            self.spec,
            post_norm_residual,
            format!("NW={}", norm.name()),
            post_norm_residual::Elements { NW: norm }
        );
        Ok(project
            .zip(residual)
            .map(|(project, residual)| PostNormKernels { project, residual }))
    }

    /// A gated post-norm tail: the output projection `kind` into F32 rows, then
    /// the row op that normalizes and spherically gates them into the residual.
    #[allow(clippy::too_many_arguments)]
    fn gated_post_norm(
        &mut self,
        kind: WeightKind,
        weight: Element,
        activation: Element,
        norm: Element,
        gate: Element,
        rht: u64,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<GatedPostNormKernels>, CatalogFailure> {
        let project = self.projection(
            ProjectRowsTuning::single(weight, activation, kind, 1, Element::f32(), scopes)
                .with_rht(rht),
        )?;
        let residual = fixed!(
            self.spec,
            gated_post_norm_residual,
            format!("NW={},GW={}", norm.name(), gate.name()),
            gated_post_norm_residual::Elements { NW: norm, GW: gate }
        );
        Ok(project
            .zip(residual)
            .map(|(project, residual)| GatedPostNormKernels { project, residual }))
    }

    /// The experts a decode launch of `scopes` reads its gate and up stacks
    /// at, and its down stack at ([`decode_experts`]), of a layer of
    /// `experts`: the bank's slots where the load serves them.
    fn decode_reads(&self, scopes: &[WeightScope], experts: u64) -> (u64, u64) {
        let load = self.tuning.model().load;
        (
            decode_experts(load, scopes, &[WeightKind::ExpertGate, WeightKind::ExpertUp], experts),
            decode_experts(load, scopes, &[WeightKind::ExpertDown], experts),
        )
    }

    /// The general routed entries (`operators::routed`), with the shared
    /// expert and latent projections as dense entries over their own weight
    /// kinds.
    fn general_routed(
        &mut self,
        binding: GeneralRoutedBinding,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<GeneralRoutedKernels>, CatalogFailure> {
        let shape = binding.shape;
        let activation = binding.activation;
        let epsilon = self.epsilon;
        let select = if binding.plain_input {
            let route_shape = RoutedShape {
                hidden: shape.hidden,
                experts: shape.experts,
                selected: shape.selected,
                features: shape.intermediate,
                shared: 0,
            };
            let route_tuning = RoutedRouteTuning {
                norm: Element::f32(),
                router: binding.router,
                activation,
                shape: route_shape,
                scopes: scopes.clone(),
                epsilon,
                decode: true,
            };
            let select = self
                .spec
                .tuned(&mut self.tuning, &route_tuning)?
                .map(GeneralRoutedSelectKernel::PlainRoute);
            self.resident_plain_routes.insert(
                binding,
                RoutedRouteSharedTuning {
                    route: route_tuning,
                    shared_gate: activation,
                    shared_up: activation,
                    shared_rht: 0,
                },
            );
            select
        } else {
            let resident_select = RoutedSelectTuning {
                binding,
                scopes: scopes.clone(),
                epsilon,
            };
            let select = self
                .spec
                .tuned(&mut self.tuning, &resident_select)?
                .map(GeneralRoutedSelectKernel::Select);
            self.resident_selects.insert(binding, resident_select);
            select
        };
        let (up_experts, down_experts) = self.decode_reads(&scopes, shape.local_experts);
        let decode = || RoutedExpandDecodeTuning {
            binding,
            scopes: scopes.clone(),
            experts: up_experts,
        };
        let chunk_div = self.tuning.model().load.pass_chunk_div();
        let tiles = || RoutedExpertTilesTuning {
            binding,
            scopes: scopes.clone(),
            chunk_div,
        };
        let experts = if shape.experts_expansion.gated {
            let resident_gate_up = RoutedGateUpTuning(decode());
            let decode = self.served_projection(DECODE_SERVED, resident_gate_up.clone())?;
            self.resident_gate_ups.insert(binding, resident_gate_up);
            let grouped =
                self.served_pass_projection(GROUPED_SERVED, &scopes, RoutedGatedTilesTuning(tiles()))?;
            decode
                .zip(grouped)
                .map(|(decode, grouped)| ExpertKernels::Gated { decode, grouped })
        } else {
            let resident_up = RoutedUpTuning(decode());
            let decode = self.served_projection(DECODE_SERVED, resident_up.clone())?;
            self.resident_ups.insert(binding, resident_up);
            let grouped =
                self.served_pass_projection(GROUPED_SERVED, &scopes, RoutedUpTilesTuning(tiles()))?;
            decode
                .zip(grouped)
                .map(|(decode, grouped)| ExpertKernels::Plain { decode, grouped })
        };
        let resident_down = RoutedDownTuning {
            binding,
            scopes: scopes.clone(),
            experts: down_experts,
        };
        let down = self.served_projection(DECODE_SERVED, resident_down.clone())?;
        self.resident_downs.insert(binding, resident_down.clone());
        let group = self.spec.tuned(
            &mut self.tuning,
            &RoutedGroupTuning {
                shape: routing_shape(&binding),
                layers: scopes.len(),
            },
        )?;
        let scatter = self.spec.tuned(
            &mut self.tuning,
            &RoutedScatterTuning {
                binding,
                layers: scopes.len(),
            },
        )?;
        let shared = match (shape.shared, binding.shared) {
            (Some((shared_features, expansion)), Some((gate, up, down))) => {
                let expansion = match gate {
                    Some(gate) => self
                        .projection(DenseExpandTuning {
                            hidden: shape.hidden,
                            features: shared_features,
                            norm: binding.norm,
                            gate,
                            up,
                            activation,
                            gate_kind: WeightKind::SharedGate,
                            up_kind: WeightKind::SharedUp,
                            function: expansion.activation,
                            limit: expansion.limit,
                            scopes: scopes.clone(),
                            epsilon,
                            pre_normed: binding.plain_input,
                            rht: 0,
                        })?
                        .map(DenseExpansionKernel::Gated),
                    None => self
                        .projection(DenseUpTuning {
                            hidden: shape.hidden,
                            features: shared_features,
                            norm: binding.norm,
                            up,
                            activation,
                            up_kind: WeightKind::SharedUp,
                            function: expansion.activation,
                            scopes: scopes.clone(),
                            epsilon,
                        })?
                        .map(DenseExpansionKernel::Plain),
                };
                let output = match binding.shared_output_norm {
                    Some(norm) => self
                        .post_norm(WeightKind::SharedDown, down, activation, norm, 0, scopes.clone())?
                        .map(SublayerOutput::PostNorm),
                    None => self
                        .projection(DenseOutputTuning {
                            hidden: shape.hidden,
                            features: shared_features,
                            down,
                            activation,
                            down_kind: WeightKind::SharedDown,
                            scopes: scopes.clone(),
                            inject_width: u64::from(shape.shared_gate),
                        })?
                        .map(SublayerOutput::Residual),
                };
                Some(expansion.zip(output))
            }
            (None, None) => None,
            _ => {
                return Err(CatalogFailure::Preparation {
                    entry: "dense_output",
                    bindings: format!("{binding:?}"),
                    outcome: "the shared expert's shape and binding disagree".into(),
                });
            }
        };
        let latent = match binding.latent {
            Some((down, up)) => {
                let project = self.projection(ProjectRowsTuning::single(
                    down,
                    activation,
                    WeightKind::LatentDown,
                    1,
                    activation,
                    scopes.clone(),
                ))?;
                let output = self.projection(DenseOutputTuning {
                    hidden: shape.hidden,
                    features: shape.expert_hidden,
                    down: up,
                    activation,
                    down_kind: WeightKind::LatentUp,
                    scopes: scopes.clone(),
                    inject_width: 0,
                })?;
                Some(project.zip(output))
            }
            None => None,
        };
        let latent_norm = match binding.latent_norm {
            Some(norm_element) => Some(fixed!(
                self.spec,
                readout_features_rows,
                format!("D={},NW={},A={}", shape.expert_hidden, norm_element.name(), activation.name()),
                readout_features_rows::Elements {
                    NW: norm_element,
                    A: activation,
                },
                statics &[("D", shape.expert_hidden), ("PT", 1), ("NM", shape.expert_hidden)]
            )),
            None => None,
        };
        let expert_norm = match binding.expert_output_norm {
            Some(norm_element) => {
                let norm = fixed!(
                    self.spec,
                    routed_expert_norm,
                    format!("A={},NW={}", activation.name(), norm_element.name()),
                    routed_expert_norm::Elements {
                        A: activation,
                        NW: norm_element,
                    }
                );
                let case = RoutedDownProjectTuning {
                    resident: resident_down.clone(),
                    layers: scopes.clone(),
                    bank: None,
                };
                let project =
                    self.served_projection_following(DECODE_SERVED, case, resident_down)?;
                let sum_element = crate::operators::routed::graph::sum_element(&binding);
                let combine = fixed!(
                    self.spec,
                    routed_down_norm_combine,
                    format!(
                        "A={},NW={},R={}",
                        activation.name(),
                        norm_element.name(),
                        sum_element.name()
                    ),
                    routed_down_norm_combine::Elements {
                        A: activation,
                        NW: norm_element,
                        R: sum_element,
                    }
                );
                Some(
                    norm.zip(project)
                        .zip(combine)
                        .map(|((norm, project), combine)| ExpertOutputNormKernels {
                            norm,
                            project,
                            combine,
                        }),
                )
            }
            None => None,
        };
        let rht = if binding.shape.input_basis || binding.shared_uses_rht() {
            Some(fixed!(
                self.spec,
                block_fwht_256,
                format!("A={}", activation.name()),
                block_fwht_256::Elements { A: activation }
            ))
        } else {
            None
        };
        let shared_rht = match binding
            .shared_input_basis
            .filter(|_| binding.shared_uses_rht())
        {
            None => Some(None),
            Some(basis) => {
                let rht_up = binding.shared_rht_up();
                let rht_down = binding.shared_rht_down();
                let (nw, nm) = if binding.plain_input {
                    (Element::f32(), 0)
                } else {
                    (binding.norm, shape.hidden)
                };
                let pre_norm = fixed!(
                    self.spec,
                    readout_features_rows,
                    format!("D={},NW={},A={}", shape.hidden, nw.name(), activation.name()),
                    readout_features_rows::Elements {
                        NW: nw,
                        A: activation,
                    },
                    statics &[("D", shape.hidden), ("PT", 1), ("NM", nm)]
                );
                let gated_up = match (rht_up, binding.shared) {
                    (true, Some((Some(gate_el), up_el, _))) => {
                        let seg = self.projection(ProjectSegmentsTuning {
                            weights: [gate_el, up_el, gate_el, gate_el],
                            activation,
                            output: activation,
                            callers: vec![ProjectSegmentsCaller {
                                kinds: [
                                    Some(WeightKind::SharedGate),
                                    Some(WeightKind::SharedUp),
                                    None,
                                    None,
                                ],
                                scopes: scopes.clone(),
                            }],
                        })?;
                        let glu = fixed!(
                            self.spec,
                            glu_rows,
                            format!("A={}", activation.name()),
                            glu_rows::Elements { A: activation }
                        );
                        seg.zip(glu).map(Some)
                    }
                    _ => Some(None),
                };
                match (pre_norm, gated_up) {
                    (Some(pre_norm), Some(gated_up)) => Some(Some(SharedRhtKernels {
                        basis,
                        rht_up,
                        rht_down,
                        pre_norm,
                        gated_up,
                    })),
                    _ => None,
                }
            }
        };
        let shared_gate = if shape.shared_gate {
            let (nw, nm) = if binding.plain_input {
                (Element::f32(), 0)
            } else {
                (binding.norm, shape.hidden)
            };
            let pre_norm = fixed!(
                self.spec,
                readout_features_rows,
                format!("D={},NW={},A={}", shape.hidden, nw.name(), activation.name()),
                readout_features_rows::Elements {
                    NW: nw,
                    A: activation,
                },
                statics &[("D", shape.hidden), ("PT", 1), ("NM", nm)]
            );
            let project = self.projection(ProjectRowsTuning::single(
                Element::f32(),
                activation,
                WeightKind::SharedRouter,
                1,
                Element::f32(),
                scopes.clone(),
            ))?;
            let si = self
                .spec
                .fixed("S=1", &[("S", 1)], scale_inject::native_entry())?;
            pre_norm
                .zip(project)
                .zip(si)
                .map(|((pre_norm, project), scale_inject)| {
                    Some(SharedGateKernels {
                        pre_norm,
                        project,
                        scale_inject,
                    })
                })
        } else {
            Some(None)
        };
        let tail = match binding.tail {
            SublayerTail::Residual => None,
            SublayerTail::PostNorm { norm, .. } => Some(
                fixed!(
                    self.spec,
                    post_norm_residual,
                    format!("NW={}", norm.name()),
                    post_norm_residual::Elements { NW: norm }
                )
                .map(GeneralRoutedTailKernel::PostNorm),
            ),
            SublayerTail::GatedPostNorm { norm, gate } => Some(
                fixed!(
                    self.spec,
                    gated_post_norm_residual,
                    format!("NW={},GW={}", norm.name(), gate.name()),
                    gated_post_norm_residual::Elements { NW: norm, GW: gate }
                )
                .map(GeneralRoutedTailKernel::GatedPostNorm),
            ),
        };
        // `None` anywhere is a tuning count or a missing implementation.
        Ok(match (select, experts, down, group, scatter) {
            (Some(select), Some(experts), Some(down), Some(group), Some(scatter)) => {
                let shared = match shared {
                    Some(Some(shared)) => Some(shared),
                    Some(None) => return Ok(None),
                    None => None,
                };
                let latent = match latent {
                    Some(Some(latent)) => Some(latent),
                    Some(None) => return Ok(None),
                    None => None,
                };
                let latent_norm = match latent_norm {
                    Some(Some(latent_norm)) => Some(latent_norm),
                    Some(None) => return Ok(None),
                    None => None,
                };
                let expert_norm = match expert_norm {
                    Some(Some(expert_norm)) => Some(expert_norm),
                    Some(None) => return Ok(None),
                    None => None,
                };
                let rht = match rht {
                    Some(Some(rht)) => Some(rht),
                    Some(None) => return Ok(None),
                    None => None,
                };
                let shared_rht = match shared_rht {
                    Some(shared_rht) => shared_rht,
                    None => return Ok(None),
                };
                let shared_gate = match shared_gate {
                    Some(shared_gate) => shared_gate,
                    None => return Ok(None),
                };
                let tail = match tail {
                    Some(Some(tail)) => Some(tail),
                    Some(None) => return Ok(None),
                    None => None,
                };
                Some(GeneralRoutedKernels {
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
                    tail,
                })
            }
            _ => None,
        })
    }

    /// The bank entries of a streamed routed layer of feed-forward `slot`
    /// (either routed form) whose bank is `bank`, over its streamed `layers`.
    fn bank(
        &mut self,
        slot: crate::planning::BankedFeedForward,
        bank: crate::BankBinding,
        layers: &[WeightScope],
    ) -> Result<Option<super::ExpertBankKernels>, CatalogFailure> {
        use magnitude_kernels::{
            routed_copy, routed_land, routed_list_grid, routed_pass_map, routed_round, routed_scratch_grids,
            routed_scratch_request, routed_seed_commit, routed_step,
        };
        let bindings = format!("{slot:?} {bank:?}");
        let ([experts, selected], route) = self.bank_route(slot, bank, layers, &bindings)?;
        let spec = &mut self.spec;
        let crate::planning::RecordTensors { gate, up, down } = bank.record;
        // A landing launch converts each record from its stored element
        // into its resident one; an up-only record's gate views are empty,
        // in its up's elements.
        let gate = gate.unwrap_or(up);
        let activation = match slot {
            crate::planning::BankedFeedForward::Routed(binding) => binding.activation,
            crate::planning::BankedFeedForward::GeneralRouted(binding)
            | crate::planning::BankedFeedForward::Parallel(crate::ParallelBinding { routed: binding, .. }) => binding.activation,
        };
        let land = spec.fixed(
            &bindings,
            &[("K", selected)],
            routed_land::native_entry_with(routed_land::Elements {
                SG: gate.source,
                SU: up.source,
                SD: down.source,
                UG: gate.resident,
                UU: up.resident,
                UD: down.resident,
                A: activation,
            }),
        )?;
        let step = spec.fixed(&bindings, &[], routed_step::native_entry())?;
        let table = bank.words.scratch();
        let scratch = [("FLIGHT", table.slots()), ("LANES", table.lanes())];
        // The scratch flags are the widest layer's (`BankPart::ScratchFlags`).
        let scratch_request = spec.fixed(
            &bindings,
            &[&[("K", selected), ("E", bank.widest)], scratch.as_slice()].concat(),
            routed_scratch_request::native_entry(),
        )?;
        let round = spec.fixed(
            &bindings,
            &scratch,
            routed_round::native_entry_with(routed_round::Elements {
                SG: gate.source,
                SU: up.source,
                SD: down.source,
                UG: gate.resident,
                UU: up.resident,
                UD: down.resident,
            }),
        )?;
        let scratch_grids = spec.fixed(
            &bindings,
            &[scratch.as_slice(), &[("RW", bank.window_rounds)]].concat(),
            routed_scratch_grids::native_entry(),
        )?;
        let pass_map = spec.fixed(&bindings, &[], routed_pass_map::native_entry())?;
        // The device's placements, a prompt group's seeds, whoever places.
        let seed = bank.record.try_map(|_, tensor| {
            let [n, k] = tensor.matrix;
            spec.fixed(
                &bindings,
                &[("S", experts.min(bank.window_slots)), ("D", bank.records), ("L", bank.window_slots), ("N", n), ("K", k)],
                routed_copy::native_entry_with(routed_copy::Elements { U: tensor.resident }),
            )
        })?;
        let seed_commit = spec.fixed(
            &bindings,
            &[&[("X", bank.window_slots), ("BANK", bank.records)], scratch.as_slice()].concat(),
            routed_seed_commit::native_entry(),
        )?;
        let list_grid = spec.fixed(&bindings, &[], routed_list_grid::native_entry())?;
        let combine = self.bank_combine(slot, bank, layers, &bindings)?;
        let site = self.bank_site(slot, bank, &bindings)?;
        let expansion = self.bank_expansion(slot, bank, layers, &bindings)?;
        let stage_host = if bank.tier > 0
            && <magnitude_kernels::routed_stage_host::Entry as seismic::EntryContract>::contract_node_shape(
                self.spec.backend(),
            )
            .is_ok()
        {
            let gate_elem = bank.record.gate.map_or(bank.record.up.resident, |g| g.resident);
            Some(self.spec.fixed(
                &bindings,
                &[("K", bank.selected)],
                magnitude_kernels::routed_stage_host::native_entry_with(
                    magnitude_kernels::routed_stage_host::Elements {
                        UG: gate_elem,
                        UU: bank.record.up.resident,
                        UD: bank.record.down.resident,
                    },
                ),
            )?)
        } else {
            None
        };
        /// Every tensor's kernel, or none where one is a count or a listing.
        fn formed<T>(kernels: crate::planning::RecordTensors<Option<T>>) -> Option<crate::planning::RecordTensors<T>> {
            kernels.try_map(|_, kernel| kernel.ok_or(())).ok()
        }
        // `None` anywhere: a count or a listing, which forms nothing.
        let (
            Some(route),
            Some(land),
            Some(step),
            Some(scratch_request),
            Some(round),
            Some(scratch_grids),
            Some(pass_map),
            Some(seed_commit),
            Some(list_grid),
        ) = (route, land, step, scratch_request, round, scratch_grids, pass_map, seed_commit, list_grid)
        else {
            return Ok(None);
        };
        let Some(seed) = formed(seed) else {
            return Ok(None);
        };
        let placement = super::DevicePlacement { seed, seed_commit, list_grid };
        let combine = match combine {
            Some(None) => return Ok(None),
            combine => combine.flatten(),
        };
        let site = match site {
            Some(None) => return Ok(None),
            site => site.flatten(),
        };
        let expansion = match expansion {
            Some(None) => return Ok(None),
            expansion => expansion.flatten(),
        };
        let stage_host = match stage_host {
            Some(None) => return Ok(None),
            stage_host => stage_host.flatten(),
        };
        Ok(Some(super::ExpertBankKernels {
            route,
            land,
            step,
            scratch_request,
            round,
            scratch_grids,
            pass_map,
            placement,
            site,
            combine,
            expansion,
            stage_host,
        }))
    }

    /// The expansion passes of a streamed layer of feed-forward `slot` whose
    /// bank is `bank` (`routed_gate_up_part` for gated experts,
    /// `routed_up_part` for plain experts), over its streamed `layers`;
    /// `Some(None)` where it is a count or a listing. Each follows its
    /// binding's resident expansion range by range
    /// (`Specializer::tuned_ranges_following`), so each choice's product
    /// keeps that expansion's bits at every row.
    fn bank_expansion(
        &mut self,
        slot: crate::planning::BankedFeedForward,
        bank: crate::BankBinding,
        layers: &[WeightScope],
        bindings: &str,
    ) -> Result<Option<Option<super::BankExpansionPart>>, CatalogFailure> {
        use crate::planning::BankedFeedForward;
        let unprepared = |entry| CatalogFailure::Preparation {
            entry,
            bindings: bindings.to_owned(),
            outcome: "a streamed layer's expansion was not prepared before it".into(),
        };
        let layers = layers.to_vec();
        match slot {
            BankedFeedForward::Routed(b) => {
                let resident = self
                    .resident_choices
                    .get(&b)
                    .cloned()
                    .ok_or_else(|| unprepared("routed_gate_up_part"))?;
                let case = RoutedGateUpPartTuning { resident: resident.clone(), layers, bank };
                self.served_projection_following(DECODE_SERVED, case, resident)
                    .map(|r| Some(r.map(super::BankExpansionPart::Gated)))
            }
            BankedFeedForward::GeneralRouted(b)
            | BankedFeedForward::Parallel(crate::ParallelBinding { routed: b, .. }) => {
                if b.shape.experts_expansion.gated {
                    let resident = self
                        .resident_gate_ups
                        .get(&b)
                        .cloned()
                        .ok_or_else(|| unprepared("routed_gate_up_part"))?;
                    let case = RoutedGateUpPartTuning { resident: resident.clone(), layers, bank };
                    self.served_projection_following(DECODE_SERVED, case, resident)
                        .map(|r| Some(r.map(super::BankExpansionPart::Gated)))
                } else {
                    let resident = self
                        .resident_ups
                        .get(&b)
                        .cloned()
                        .ok_or_else(|| unprepared("routed_up_part"))?;
                    let case = RoutedUpPartTuning { resident: resident.clone(), layers, bank };
                    self.served_projection_following(DECODE_SERVED, case, resident)
                        .map(|r| Some(r.map(super::BankExpansionPart::Plain)))
                }
            }
        }
    }

    /// The split decode combine of a streamed layer of feed-forward `slot`
    /// whose bank is `bank`, over its streamed `layers`: for general routed
    /// layers, prepared whenever the backend declares `routed_down_project`
    /// and `routed_down_sited` (independent of `bank.tier > 0`); for fused
    /// layers, only where `BankCombine::served` holds.
    fn bank_combine(
        &mut self,
        slot: crate::planning::BankedFeedForward,
        bank: crate::BankBinding,
        layers: &[WeightScope],
        bindings: &str,
    ) -> Result<Option<Option<super::BankCombine>>, CatalogFailure> {
        use crate::planning::BankedFeedForward;
        use magnitude_kernels::{routed_down_sited, routed_output_sited};
        let failure = |entry: &'static str, outcome: String| CatalogFailure::Preparation {
            entry,
            bindings: bindings.to_owned(),
            outcome,
        };
        if !super::BankCombine::served(slot, bank, self.spec.backend()) {
            return Ok(None);
        }
        let combine = match slot {
            BankedFeedForward::Routed(b) => {
                let resident = self.resident_outputs.get(&b).cloned().ok_or_else(|| {
                    failure("routed_output_project", "a streamed layer's output was not prepared before it".into())
                })?;
                if <magnitude_kernels::routed_output_streamed::Entry as seismic::EntryContract>::contract_node_shape(self.spec.backend()).is_ok() {
                    let case = crate::native::tuning::routed::RoutedOutputStreamedTuning {
                        resident: resident.clone(),
                        layers: layers.to_vec(),
                    };
                    self.served_projection_following(DECODE_SERVED, case, resident)?
                        .map(super::BankCombine::FusedInline)
                } else {
                    let case = RoutedOutputProjectTuning { resident: resident.clone(), layers: layers.to_vec() };
                    let project = self.served_projection_following(DECODE_SERVED, case, resident)?;
                    let (streams, inject) =
                        self.tuning.model().join(layers).map_err(|outcome| failure("routed_output_sited", outcome))?;
                    let sited = self.spec.fixed(
                        bindings,
                        &[("H", b.hidden), ("SN", streams), ("IN", inject), ("K", bank.selected)],
                        routed_output_sited::native_entry_with(routed_output_sited::Elements { A: b.activation }),
                    )?;
                    project.zip(sited).map(|(project, sited)| super::BankCombine::Fused { project, sited })
                }
            }
            BankedFeedForward::GeneralRouted(b) | BankedFeedForward::Parallel(crate::ParallelBinding { routed: b, .. }) => {
                let resident = self.resident_downs.get(&b).cloned().ok_or_else(|| {
                    failure("routed_down_project", "a streamed layer's down was not prepared before it".into())
                })?;
                let case = RoutedDownProjectTuning {
                    resident: resident.clone(),
                    layers: layers.to_vec(),
                    bank: Some(bank),
                };
                let project = self.served_projection_following(DECODE_SERVED, case, resident)?;
                let sited = self.spec.fixed(
                    bindings,
                    &[("H", b.shape.expert_hidden), ("K", bank.selected)],
                    routed_down_sited::native_entry_with(routed_down_sited::Elements {
                        A: b.activation,
                        R: crate::operators::routed::graph::sum_element(&b),
                    }),
                )?;
                project.zip(sited).map(|(project, sited)| super::BankCombine::General { project, sited })
            }
        };
        Ok(Some(combine))
    }

    /// The CPU site request entry of a streamed layer of feed-forward `slot`
    /// whose bank is `bank`: none where the bank has no host tier or the
    /// backend serves none of the site's entries (`BankSite::served`);
    /// `Some(None)` where it is a count or a listing.
    fn bank_site(
        &mut self,
        slot: crate::planning::BankedFeedForward,
        bank: crate::BankBinding,
        bindings: &str,
    ) -> Result<Option<Option<super::BankSite>>, CatalogFailure> {
        use crate::planning::BankedFeedForward;
        use magnitude_kernels::routed_site_request;
        let failure = |entry: &'static str, outcome: String| CatalogFailure::Preparation {
            entry,
            bindings: bindings.to_owned(),
            outcome,
        };
        if !super::BankSite::served(slot, bank, self.spec.backend()).map_err(|outcome| failure("routed_bank_site", outcome))? {
            return Ok(None);
        }
        let form = super::SiteForm::of(slot);
        let hidden = match slot {
            BankedFeedForward::Routed(b) => b.hidden,
            BankedFeedForward::GeneralRouted(b) | BankedFeedForward::Parallel(crate::ParallelBinding { routed: b, .. }) => {
                b.shape.expert_hidden
            }
        };
        let request = self.spec.fixed(
            bindings,
            &[("H", hidden), ("K", bank.selected)],
            routed_site_request::native_entry_with(routed_site_request::Elements { A: form.activation }),
        )?;
        Ok(Some(request.map(|request| super::BankSite { request, form, admitted: None })))
    }

    /// The extents of a streamed layer of feed-forward `slot` (H, E, K, F:
    /// H its records' width, a latent operator's own), and its decode route
    /// and resolve by `AHEAD` (without hints, the last streamed layer; then
    /// at each count of leads, `ExpertBankPlan::ahead`) in that form, over
    /// its streamed `layers`.
    /// Each is a unit of its own that follows its resident decode entry of
    /// this binding (`Specializer::tuned_following`; the fused form's route,
    /// a projection, range by range, `Specializer::tuned_ranges_following`):
    /// at that entry's arithmetic choice, so its bits, and tuned in its
    /// launch shape over the layers that launch it at its `AHEAD`; none at an
    /// `AHEAD` none of `layers` launches.
    fn bank_route(
        &mut self,
        slot: crate::planning::BankedFeedForward,
        bank: crate::BankBinding,
        layers: &[WeightScope],
        bindings: &str,
    ) -> Result<([u64; 2], Option<super::BankRouteKernels>), CatalogFailure> {
        use crate::planning::BankedFeedForward;
        let failure = |entry, outcome| CatalogFailure::Preparation {
            entry,
            bindings: bindings.to_owned(),
            outcome,
        };
        match slot {
            BankedFeedForward::Routed(b) => {
                if layers.is_empty() {
                    return Ok(([b.experts, b.selected], None));
                }
                let entry = "routed_route_streamed";
                let resident = self.resident_routes.get(&b).cloned().ok_or_else(|| {
                    failure(entry, "a streamed layer's decode needs the shared-route form".into())
                })?;
                let route_case = RoutedRouteStreamedTuning {
                    resident: resident.clone(),
                    layers: layers.to_vec(),
                    bank,
                };
                let route = self.served_projection_following(DECODE_SERVED, route_case, resident.clone())?;
                Ok((
                    [b.experts, b.selected],
                    route.map(|route| super::BankRouteKernels::Fused { activation: b.activation, route }),
                ))
            }
            BankedFeedForward::GeneralRouted(b) if b.plain_input => {
                if layers.is_empty() {
                    return Ok(([b.shape.experts, b.shape.selected], None));
                }
                let entry = "routed_route_streamed";
                let resident = self.resident_plain_routes.get(&b).cloned().ok_or_else(|| {
                    failure(entry, "a streamed plain-input layer's route was not prepared before it".into())
                })?;
                let route_case = RoutedRouteStreamedTuning {
                    resident,
                    layers: layers.to_vec(),
                    bank,
                };
                let route = self.served_projection(DECODE_SERVED, route_case)?;
                Ok((
                    [b.shape.experts, b.shape.selected],
                    route.map(|route| super::BankRouteKernels::Fused { activation: b.activation, route }),
                ))
            }
            // A parallel block's routed branch is general: its selection is
            // the branch's.
            BankedFeedForward::GeneralRouted(b) | BankedFeedForward::Parallel(crate::ParallelBinding { routed: b, .. }) => {
                if layers.is_empty() {
                    return Ok(([b.shape.experts, b.shape.selected], None));
                }
                let entry = "routed_select_streamed";
                let resident = self.resident_selects.get(&b).cloned().ok_or_else(|| {
                    failure(entry, "a streamed layer's selection was not prepared before it".into())
                })?;
                let select_case = RoutedSelectStreamedTuning {
                    resident: resident.clone(),
                    layers: layers.to_vec(),
                    bank,
                };
                let select = self.spec.tuned_following(&mut self.tuning, &select_case, &resident)?;
                Ok((
                    [b.shape.experts, b.shape.selected],
                    select.map(|select| super::BankRouteKernels::General { activation: b.activation, select }),
                ))
            }
        }
    }

    fn routed(
        &mut self,
        b: RoutedBinding,
        scopes: Vec<WeightScope>,
    ) -> Result<Option<RoutedKernels>, CatalogFailure> {
        let route_shape = RoutedShape::of(&b);
        let local_shape = RoutedShape::local_of(&b);
        let (up_experts, down_experts) = self.decode_reads(&scopes, b.local_experts);
        let form =
            DecodeForm::of(self.spec.backend()).map_err(|outcome| CatalogFailure::Preparation {
                entry: "routed_route_shared",
                bindings: format!("{b:?}"),
                outcome,
            })?;
        let route_tuning = RoutedRouteTuning {
            norm: b.norm,
            router: b.router,
            activation: b.activation,
            shape: route_shape,
            scopes: scopes.clone(),
            epsilon: self.epsilon,
            decode: form == DecodeForm::Expand,
        };
        let route = self.spec.tuned(&mut self.tuning, &route_tuning)?;
        let group = self.spec.tuned(
            &mut self.tuning,
            &RoutedGroupTuning {
                shape: local_shape,
                layers: scopes.len(),
            },
        )?;
        let decode = match form {
            DecodeForm::Expand => self
                .served_projection(
                    DECODE_SERVED,
                    RoutedExpandTuning {
                        expert_gate: b.expert_gate,
                        expert_up: b.expert_up,
                        shared_gate: b.shared_gate,
                        shared_up: b.shared_up,
                        activation: b.activation,
                        shape: local_shape,
                        scopes: scopes.clone(),
                        experts: up_experts,
                        expert_rht: b.expert_rht,
                        shared_rht: b.shared_rht_up,
                    },
                )?
                .map(RoutedDecodeKernels::Expand),
            DecodeForm::SharedRoute => {
                let shared_route = RoutedRouteSharedTuning {
                    route: route_tuning,
                    shared_gate: b.shared_gate,
                    shared_up: b.shared_up,
                    shared_rht: b.shared_rht_up,
                };
                let route = self.served_projection(DECODE_SERVED, shared_route.clone())?;
                self.resident_routes.insert(b, shared_route);
                let resident_choices = RoutedChoicesTuning {
                    expert_gate: b.expert_gate,
                    expert_up: b.expert_up,
                    activation: b.activation,
                    shape: local_shape,
                    scopes: scopes.clone(),
                    experts: up_experts,
                    expert_rht: b.expert_rht,
                };
                let choices = self.served_projection(DECODE_SERVED, resident_choices.clone())?;
                self.resident_choices.insert(b, resident_choices);
                route
                    .zip(choices)
                    .map(|(route, choices)| RoutedDecodeKernels::SharedRoute { route, choices })
            }
        };
        let resident_output = RoutedOutputTuning {
            expert_down: b.expert_down,
            shared_down: b.shared_down,
            norm: b.norm,
            activation: b.activation,
            shape: local_shape,
            scopes: scopes.clone(),
            experts: down_experts,
            expert_rht: b.expert_rht,
            shared_rht: b.shared_rht_down,
        };
        let output = self.served_projection(DECODE_SERVED, resident_output.clone())?;
        self.resident_outputs.insert(b, resident_output);
        // On `DecodeForm::Expand` (CPU), static RHT fuses directly into
        // `routed_expand`; only custom-seed bases (`input_basis && expert_rht == 0`)
        // fall back to the grouped path at decode row counts.
        let grouped_served = if form == DecodeForm::Expand && b.input_basis && b.expert_rht == 0 {
            1..u64::MAX
        } else {
            GROUPED_SERVED
        };
        let experts = self.served_pass_projection(
            grouped_served.clone(),
            &scopes,
            RoutedExpertsTuning {
                expert_gate: b.expert_gate,
                expert_up: b.expert_up,
                expert_down: b.expert_down,
                activation: b.activation,
                shape: local_shape,
                scopes: scopes.clone(),
                chunk_div: self.tuning.model().load.pass_chunk_div(),
                input_basis: b.input_basis,
            },
        )?;
        let combine = self.served_projection(
            grouped_served,
            RoutedCombineTuning {
                shared_gate: b.shared_gate,
                shared_up: b.shared_up,
                shared_down: b.shared_down,
                activation: b.activation,
                shape: local_shape,
                scopes,
                shared_rht_up: b.shared_rht_up,
                shared_rht_down: b.shared_rht_down,
            },
        )?;
        let rht = if b.input_basis {
            Some(fixed!(
                self.spec,
                block_fwht_256,
                format!("A={}", b.activation.name()),
                block_fwht_256::Elements { A: b.activation }
            ))
        } else {
            None
        };
        Ok(match (route, decode, output, group, experts, combine) {
            (
                Some(route),
                Some(decode),
                Some(output),
                Some(group),
                Some(experts),
                Some(combine),
            ) => {
                let rht = match rht {
                    Some(Some(rht)) => Some(rht),
                    Some(None) => return Ok(None),
                    None => None,
                };
                Some(RoutedKernels {
                    route,
                    decode,
                    output,
                    operand_norm: b.norm,
                    group,
                    experts,
                    combine,
                    rht,
                })
            }
            _ => None,
        })
    }

    #[inline(never)]
    fn head_readout(
        &mut self,
        head_index: usize,
        b: crate::HeadBinding,
        bindings: &str,
        head_readout_served: &Range<u64>,
    ) -> Result<
        (
            Option<NativeKernel<readout_features_rows::Entry>>,
            Option<ProjectionKernels>,
            Option<super::ShortlistReadoutKernels>,
            Option<Option<NativeKernel<block_fwht_256::Entry>>>,
        ),
        CatalogFailure,
    > {
        let features = self.readout_features(
            head_scope(head_index),
            bindings,
            b.output_norm,
            b.activation,
        )?;
        let shortlist_columns = b.shortlist.map(|_| crate::shortlist::SHORTLIST_K);
        let logits = self.with_served_rows(head_readout_served.clone(), |this| {
            match b.projection {
                ReadoutHead::Packed { weight, .. } | ReadoutHead::Qualified { weight, .. } => this
                    .projection(PreparedProjectionTuning {
                        scope: WeightScope::Target,
                        kind: WeightKind::Output,
                        weight,
                        activation: b.activation,
                        rows: None,
                        columns: shortlist_columns,
                        indexed: shortlist_columns.is_some(),
                        softcap: 0.0,
                        rht: b.fused_projection_rht(),
                        coarse: 0,
                    })
                    .map(|kernels| kernels.map(ProjectionKernels::PreparedPacked)),
            }
        })?;
        let qualified = if shortlist_columns.is_none() {
            self.qualified_readout(
                WeightScope::Target,
                head_scope(head_index),
                b.output_norm,
                b.activation,
                self.drafter_vocabulary,
                true,
                selected_row_classes(self.selection_limits.map_or(0, |limits| {
                    limits.max_launch_slots.min(limits.max_launch_rows)
                })),
                logits.clone(),
            )?
        } else {
            None
        };
        let logits = qualified.or(logits);
        let shortlist = match b.shortlist {
            Some(shortlist_plan) => {
                let (coarse_scope, coarse_kind) = if shortlist_plan.is_in_place() {
                    (WeightScope::Target, WeightKind::Output)
                } else {
                    (head_scope(head_index), WeightKind::DraftOutput)
                };
                let coarse = self.with_served_rows(head_readout_served.clone(), |this| {
                    this.projection(PreparedProjectionTuning {
                        scope: coarse_scope,
                        kind: coarse_kind,
                        weight: shortlist_plan.coarse_element(),
                        activation: b.activation,
                        rows: None,
                        columns: None,
                        indexed: false,
                        softcap: 0.0,
                        rht: b.fused_projection_rht(),
                        coarse: shortlist_plan.coarse_mode(),
                    })
                })?;
                let selection = fixed!(self.spec, draft_top_k, "head shortlist");
                let rows = fixed!(self.spec, shortlist_token_rows, "head shortlist");
                let compact_select = fixed!(self.spec, select_compact_rows, "head shortlist");
                let placement = fixed!(self.spec, place_logits_rows, "head shortlist");
                match (coarse, selection, rows, compact_select, placement) {
                    (
                        Some(coarse),
                        Some(selection),
                        Some(rows),
                        Some(compact_select),
                        Some(placement),
                    ) => Some(super::ShortlistReadoutKernels {
                        coarse,
                        selection,
                        rows,
                        compact_select,
                        placement,
                    }),
                    _ => None,
                }
            }
            None => None,
        };
        let projection_rht = match b
            .projection_input_basis
            .filter(|_| b.needs_external_projection_rht())
        {
            Some(_) => fixed!(
                self.spec,
                block_fwht_256,
                format!("A={}", b.activation.name()),
                block_fwht_256::Elements { A: b.activation }
            )
            .map(Some),
            None => Some(None),
        };
        Ok((features, logits, shortlist, projection_rht))
    }

    fn head(&mut self, head_plan: &HeadProgramPlan) -> Result<(), CatalogFailure> {
        if let Some(demand) = &self.graph_demand {
            let mut calls = demand.head.clone();
            calls.add(&demand.head_prefix);
            self.tuning.set_invocations(calls, true);
        }
        let scoped = |scope: fn(usize) -> WeightScope| {
            BindingLayers::of(
                head_plan
                    .blocks()
                    .iter()
                    .enumerate()
                    .map(|(index, binding)| (*binding, scope(index))),
            )
        };
        let (head_draft_served, head_readout_served) = self
            .head_served_bounds(head_plan)
            .unwrap_or((EVERY_ROW, EVERY_ROW));
        let layers = scoped(head_scope);
        let attention_layers = scoped(|index| head_sublayer_scope(index, 0));
        let feed_forward_layers = scoped(|index| head_sublayer_scope(index, 1));
        let mut registered = HashSet::new();
        for (head_index, &b) in head_plan.blocks().iter().enumerate() {
            if !registered.insert(b)
                || matches!(
                    &self.drafter,
                    Some(PreparedDrafter::Head(head)) if head.input.contains_key(&b)
                )
            {
                continue;
            }
            if let Some(demand) = &self.graph_demand {
                let mut calls = demand.head.clone();
                calls.add(&demand.head_prefix);
                self.tuning.set_invocations(calls, true);
            }
            let bindings = format!("{b:?}");
            let stream_kernels = match b.streams {
                Some(streams) => {
                    let mut prepared = StreamsEntryKernels::default();
                    let sites = streams
                        .entries()
                        .scoped([
                            head_sublayer_scope(head_index, 0),
                            head_sublayer_scope(head_index, 1),
                            head_scope(head_index),
                        ])
                        .collect::<Vec<_>>();
                    self.streams(&mut prepared, &sites, &[streams.geometry], &[], &[])?;
                    prepared.kernels(BlockStreams::LowRank(streams))
                }
                None => None,
            };
            let copy = fixed!(
                self.spec,
                feature_copy,
                &bindings,
                feature_copy::Elements { A: b.conditioning }
            );
            let gather = fixed!(
                self.spec,
                feature_rows,
                &bindings,
                feature_rows::Elements { A: b.conditioning }
            );
            let input = self.projection(DraftRowsTuning {
                conditioning: b.conditioning,
                streams: b.streams.map_or(1, |s| s.geometry.streams),
                embedding: b.embedding_table,
                embedding_norm: b.embedding_norm,
                hidden_norm: b.hidden_norm,
                combine: b.combine,
                activation: b.activation,
                scopes: layers.scopes(b),
                epsilon: self.epsilon,
            })?;
            // Priming injects K/V only: it does not run attention or FFN.
            if let Some(demand) = &self.graph_demand {
                self.tuning.set_invocations(demand.head.clone(), true);
            }
            // The draft head's history is always dense (its binding says so).
            let attention = self.with_served_rows(head_draft_served.clone(), |this| {
                this.attention(b.attention, attention_layers.scopes(b))
            })?;
            if let Some(demand) = &self.graph_demand {
                self.tuning
                    .set_invocations(demand.head_prefix.clone(), true);
            }
            let priming_project = self.projection(AttentionProjectTuning {
                binding: b.attention.as_key_value_only(b.attention.norm),
                scopes: attention_layers.scopes(b),
                epsilon: self.epsilon,
            })?;
            if let Some(demand) = &self.graph_demand {
                self.tuning.set_invocations(demand.head.clone(), true);
            }
            let feed_forward = self.with_served_rows(head_draft_served.clone(), |this| {
                match b.feed_forward {
                    FeedForwardProgramSlot::Dense(binding) => this
                        .dense(binding, feed_forward_layers.scopes(b))
                        .map(|kernels| kernels.map(AttestedFeedForward::Dense)),
                    FeedForwardProgramSlot::Routed(binding) => this
                        .routed(binding, feed_forward_layers.scopes(b))
                        .map(|kernels| kernels.map(AttestedFeedForward::Routed)),
                    FeedForwardProgramSlot::GeneralRouted(binding) => this
                        .general_routed(binding, feed_forward_layers.scopes(b))
                        .map(|kernels| kernels.map(AttestedFeedForward::GeneralRouted)),
                    // `operators::admit` refuses a draft head's parallel form.
                    FeedForwardProgramSlot::Parallel(_) => Err(CatalogFailure::Preparation {
                        entry: "routed_select",
                        bindings: format!("{b:?}"),
                        outcome: "draft heads run no parallel feed-forward form".into(),
                    }),
                }
            })?;
            let bank = match head_plan.bank(head_index) {
                Some((slot, bank)) if !self.head_kernels().banks.contains_key(&(slot, bank)) => {
                    self.with_served_rows(head_draft_served.clone(), |this| {
                        this.bank(slot, bank, &feed_forward_layers.scopes(b))
                    })?
                    .map(|kernels| ((slot, bank), kernels))
                }
                _ => None,
            };
            if let Some(demand) = &self.graph_demand {
                let mut calls = InvocationCounts::default();
                for _ in &layers.scopes(b) {
                    calls.add(&demand.head);
                }
                self.tuning.set_invocations(calls, false);
            }
            let (features, logits, shortlist, projection_rht) =
                self.head_readout(head_index, b, &bindings, &head_readout_served)?;
            let head = self.head_kernels();
            if let (
                Some(input),
                Some(attention),
                Some(priming_project),
                Some(feed_forward),
                Some(features),
                Some(projection_rht),
                Some(logits),
            ) = (
                input,
                attention,
                priming_project,
                feed_forward,
                features,
                projection_rht,
                logits,
            ) {
                if let Some(shortlist) = shortlist {
                    head.shortlist.insert(b, shortlist);
                }
                if let Some(rht) = projection_rht {
                    head.projection_rht.insert(b, rht);
                }
                if let Some(streams) = stream_kernels {
                    head.streams.insert(b, streams);
                }
                if let Some(copy) = copy {
                    head.copy.insert(b, copy);
                }
                if let Some(gather) = gather {
                    head.gather.insert(b, gather);
                }
                head.input.insert(b, input);
                head.attention.insert(b, attention);
                head.priming_project.insert(b, priming_project);
                match feed_forward {
                    AttestedFeedForward::Dense(dense) => {
                        head.dense.insert(b, dense);
                    }
                    AttestedFeedForward::Routed(routed) => {
                        head.routed.insert(b, routed);
                    }
                    AttestedFeedForward::GeneralRouted(general) => {
                        head.general_routed.insert(b, general);
                    }
                    AttestedFeedForward::Parallel(_) => {
                        return Err(CatalogFailure::Preparation {
                            entry: "routed_select",
                            bindings: format!("{b:?}"),
                            outcome: "draft heads run no parallel feed-forward form".into(),
                        });
                    }
                }
                if let Some((key, bank)) = bank {
                    head.banks.insert(key, bank);
                }
                head.features.insert(b, features);
                head.logits.insert(b, logits);
            }
        }
        // Token selection over the full unsharded draft vocabulary.
        let vocabulary = self.drafter_vocabulary;
        let shape = self
            .spec
            .tuned(&mut self.tuning, &ShapeRowsTuning { vocabulary })?;
        let sample = self
            .spec
            .tuned(&mut self.tuning, &SampleRowsTuning { vocabulary })?;
        let chain = match self.tuning.model().load.chains_front() {
            true => fixed!(self.spec, guess_chain, "head"),
            false => None,
        };
        let head = self.head_kernels();
        head.shape = shape;
        head.sample = sample;
        head.chain = chain;
        Ok(())
    }

    /// A draft head reading target history, apart from its decoder blocks
    /// (prepared with the target's): the join of its input halves, the
    /// projections into and out of its width, its normalized output and its
    /// own vocabulary table.
    fn shared_head(&mut self, head: &SharedHeadProgramPlan) -> Result<(), CatalogFailure> {
        let served = self.shared_head_served_rows();
        self.with_served_rows(served, |this| this.shared_head_body(head))
    }

    fn shared_head_body(&mut self, head: &SharedHeadProgramPlan) -> Result<(), CatalogFailure> {
        if let Some(demand) = &self.graph_demand {
            self.tuning.set_invocations(demand.head.clone(), true);
        }
        let activation = head.activation;
        let scopes = vec![head_scope(0)];
        let bindings = format!("A={}", activation.name());
        let join = fixed!(
            self.spec,
            tap_rows,
            bindings,
            tap_rows::Elements { A: activation }
        );
        // Both projections publish F32 rows: the residual the blocks read,
        // and the hidden row the next step joins.
        let project = |this: &mut Self, weight: Element, kind: WeightKind| {
            this.projection(ProjectRowsTuning::single(
                weight,
                activation,
                kind,
                1,
                Element::f32(),
                scopes.clone(),
            ))
        };
        let input = project(self, head.input.element, WeightKind::HeadInputProjection)?;
        let chain = project(self, head.chain.element, WeightKind::HeadChainProjection)?;
        let features = self.features_at(
            &format!("NW={},A={}", head.output_norm.name(), activation.name()),
            head.output_norm,
            activation,
            head.width,
            (1, head.width),
        )?;
        let compact_columns = head.clustered.as_ref().map(|cluster| {
            cluster.selected_clusters * (cluster.token_order.len() as u64 / cluster.clusters)
        });
        let projection = match head.projection {
            ReadoutHead::Packed { weight, .. } | ReadoutHead::Qualified { weight, .. } => self
                .projection(PreparedProjectionTuning {
                    scope: head_scope(0),
                    kind: WeightKind::Output,
                    weight,
                    activation,
                    rows: None,
                    columns: compact_columns,
                    indexed: head.clustered.is_some(),
                    softcap: 0.0,
                    rht: 0,
                    coarse: 0,
                })?
                .map(ProjectionKernels::PreparedPacked),
        };
        let qualified = if head.clustered.is_none() {
            self.qualified_readout(
                head_scope(0),
                head_scope(0),
                head.output_norm,
                activation,
                self.drafter_vocabulary,
                true,
                selected_row_classes(self.selection_limits.map_or(0, |limits| {
                    limits
                        .max_launch_slots
                        .min(limits.max_launch_rows)
                        .min(limits.max_drafting_slots)
                })),
                projection.clone(),
            )?
        } else {
            None
        };
        let projection = qualified.or(projection);
        let clustered = match &head.clustered {
            Some(cluster) => {
                let centroids = self.projection(PreparedProjectionTuning {
                    scope: head_scope(0),
                    kind: WeightKind::OutputCentroids,
                    weight: cluster.centroids.element,
                    activation,
                    rows: None,
                    columns: None,
                    indexed: false,
                    softcap: 0.0,
                    rht: 0,
                    coarse: 0,
                })?;
                let selection = fixed!(self.spec, draft_top_k, "");
                let rows = fixed!(self.spec, cluster_token_rows, "");
                let placement = fixed!(self.spec, place_logits_rows, "");
                match (centroids, selection, rows, placement) {
                    (Some(centroids), Some(selection), Some(rows), Some(placement)) => {
                        Some(ClusteredReadoutKernels {
                            centroids,
                            selection,
                            rows,
                            placement,
                        })
                    }
                    _ => None,
                }
            }
            None => None,
        };
        let kernels = self.shared_head_kernels();
        kernels.join = join;
        kernels.input = input;
        kernels.features = features;
        kernels.projection = projection;
        kernels.clustered = clustered;
        kernels.chain = chain;
        Ok(())
    }

    /// A separate draft: per distinct binding, its layers' attention (block
    /// and injection) and dense entries; the block embedding; the output
    /// norm and projection of the proposing rows; DSpark's chain entries.
    fn draft(&mut self, draft_plan: &DraftProgramPlan) -> Result<(), CatalogFailure> {
        if let Some(demand) = &self.graph_demand {
            self.tuning.set_invocations(demand.draft.clone(), true);
        }
        let draft_scope = |index: usize, sublayer: u32| {
            WeightScope::DraftSublayer(SublayerIndex {
                block: u32::try_from(index).expect("draft block count fits u32"),
                sublayer,
            })
        };
        let attention_layers = BindingLayers::of(draft_plan.blocks().iter().enumerate().flat_map(
            |(index, b)| {
                [
                    (b.attention, draft_scope(index, 0)),
                    (b.injection, draft_scope(index, 0)),
                ]
            },
        ));
        let dense_layers = BindingLayers::of(draft_plan.blocks().iter().enumerate().filter_map(
            |(index, b)| match b.feed_forward {
                FeedForwardProgramSlot::Dense(binding) => Some((binding, draft_scope(index, 1))),
                _ => None,
            },
        ));
        let routed_layers = BindingLayers::of(draft_plan.blocks().iter().enumerate().filter_map(
            |(index, b)| match b.feed_forward {
                FeedForwardProgramSlot::Routed(binding) => Some((binding, draft_scope(index, 1))),
                _ => None,
            },
        ));
        let general_routed_layers = BindingLayers::of(
            draft_plan
                .blocks()
                .iter()
                .enumerate()
                .filter_map(|(index, b)| match b.feed_forward {
                    FeedForwardProgramSlot::GeneralRouted(binding) => {
                        Some((binding, draft_scope(index, 1)))
                    }
                    _ => None,
                }),
        );
        let bank_layers = BindingLayers::of(
            draft_plan
                .blocks()
                .iter()
                .enumerate()
                .filter_map(|(index, b)| b.bank().map(|bank| (bank, draft_scope(index, 1)))),
        );
        let draft_bounds = self.draft_served_bounds(draft_plan);
        let block_served = draft_bounds
            .as_ref()
            .map_or(EVERY_ROW, |bounds| bounds.block.clone());
        let readout_served = draft_bounds.as_ref().map_or(EVERY_ROW, |bounds| {
            1..bounds.outputs.end.max(bounds.mask_outputs.end)
        });
        let markov_served = draft_bounds
            .as_ref()
            .map_or(EVERY_ROW, |bounds| bounds.outputs.clone());
        let mut attention_served: HashMap<AttentionBinding, Range<u64>> = HashMap::new();
        for b in draft_plan.blocks() {
            attention_served
                .entry(b.attention)
                .and_modify(|existing| {
                    *existing = union_range(existing.clone(), block_served.clone())
                })
                .or_insert_with(|| block_served.clone());
            attention_served
                .entry(b.injection)
                .and_modify(|existing| *existing = union_range(existing.clone(), EVERY_ROW))
                .or_insert(EVERY_ROW);
        }
        let mut registered_attention = HashSet::new();
        let mut registered_dense = HashSet::new();
        let mut registered_routed = HashSet::new();
        let mut registered_general_routed = HashSet::new();
        let mut registered_banks = HashSet::new();
        for b in draft_plan.blocks() {
            for attention in [b.attention, b.injection] {
                if !registered_attention.insert(attention)
                    || self.draft_kernels().attention.contains_key(&attention)
                {
                    continue;
                }
                let served = attention_served
                    .get(&attention)
                    .cloned()
                    .unwrap_or(EVERY_ROW);
                if let Some(kernels) = self.with_served_rows(served, |this| {
                    this.attention(attention, attention_layers.scopes(attention))
                })? {
                    self.draft_kernels().attention.insert(attention, kernels);
                }
            }
            self.with_served_rows(block_served.clone(), |this| {
                match b.feed_forward {
                    FeedForwardProgramSlot::Dense(dense) => {
                        if registered_dense.insert(dense)
                            && !this.draft_kernels().dense.contains_key(&dense)
                        {
                            if let Some(kernels) = this.dense(dense, dense_layers.scopes(dense))? {
                                this.draft_kernels().dense.insert(dense, kernels);
                            }
                        }
                    }
                    FeedForwardProgramSlot::Routed(routed) => {
                        if registered_routed.insert(routed)
                            && !this.draft_kernels().routed.contains_key(&routed)
                        {
                            if let Some(kernels) =
                                this.routed(routed, routed_layers.scopes(routed))?
                            {
                                this.draft_kernels().routed.insert(routed, kernels);
                            }
                        }
                    }
                    FeedForwardProgramSlot::GeneralRouted(routed) => {
                        if registered_general_routed.insert(routed)
                            && !this.draft_kernels().general_routed.contains_key(&routed)
                        {
                            if let Some(kernels) = this
                                .general_routed(routed, general_routed_layers.scopes(routed))?
                            {
                                this.draft_kernels().general_routed.insert(routed, kernels);
                            }
                        }
                    }
                    FeedForwardProgramSlot::Parallel(_) => {
                        return Err(CatalogFailure::Preparation {
                            entry: "draft_feed_forward",
                            bindings: format!("{:?}", b.feed_forward),
                            outcome: "draft layers run no parallel feed-forward form".into(),
                        });
                    }
                }
                if let Some((slot, bank)) = b.bank() {
                    if registered_banks.insert((slot, bank))
                        && !this.draft_kernels().banks.contains_key(&(slot, bank))
                    {
                        if let Some(kernels) =
                            this.bank(slot, bank, &bank_layers.scopes((slot, bank)))?
                        {
                            this.draft_kernels().banks.insert((slot, bank), kernels);
                        }
                    }
                }
                Ok::<_, CatalogFailure>(())
            })?;
        }
        if let Some(binding) = draft_plan.streams() {
            let mut streams = std::mem::take(&mut self.draft_kernels().streams);
            let result = self.with_served_rows(block_served.clone(), |this| {
                this.streams(&mut streams, &[], &[], &[binding], &[])
            });
            self.draft_kernels().streams = streams;
            result?;
        }
        let b = draft_plan.embedding();
        let embedding = self.spec.fixed(
            &format!("{b:?}"),
            &[("D", self.hidden), ("RHT", b.rht_mode())],
            embedding_rows::native_entry_with(embedding_rows::Elements {
                EW: b.table,
                A: b.activation,
            }),
        )?;
        let entry_norm = match draft_plan.entry_norm() {
            Some(nw) => self.spec.fixed(
                &format!("entry_norm {nw:?}"),
                &[],
                post_norm_residual::native_entry_with(post_norm_residual::Elements { NW: nw }),
            )?,
            None => None,
        };
        let fused_projection_rht = draft_plan
            .projection_input_basis()
            .and_then(|b| b.static_rht_mode())
            .unwrap_or(0);
        let needs_external_projection_rht =
            draft_plan.projection_input_basis().is_some() && fused_projection_rht == 0;
        let projection_rht = match draft_plan
            .projection_input_basis()
            .filter(|_| needs_external_projection_rht)
        {
            Some(_) => fixed!(
                self.spec,
                block_fwht_256,
                format!("A={}", draft_plan.activation().name()),
                block_fwht_256::Elements {
                    A: draft_plan.activation()
                }
            ),
            None => None,
        };
        let (head, shortlist_features, shortlist) = match draft_plan.shortlist() {
            Some(shortlist_plan) => {
                let shortlist_features = self.readout_features(
                    WeightScope::Draft,
                    &format!(
                        "draft shortlist NW={} A={}",
                        draft_plan.output_norm().name(),
                        draft_plan.activation().name()
                    ),
                    draft_plan.output_norm(),
                    draft_plan.activation(),
                )?;
                let head = self.with_served_rows(readout_served.clone(), |this| {
                    match draft_plan.projection() {
                        ReadoutHead::Packed { weight, .. }
                        | ReadoutHead::Qualified { weight, .. } => this
                            .projection(PreparedProjectionTuning {
                                scope: draft_plan.projection_scope(),
                                kind: WeightKind::Output,
                                weight,
                                activation: draft_plan.activation(),
                                rows: Some(this.drafter_vocabulary),
                                columns: Some(crate::shortlist::SHORTLIST_K),
                                indexed: true,
                                softcap: 0.0,
                                rht: fused_projection_rht,
                                coarse: 0,
                            })
                            .map(|kernels| kernels.map(ProjectionKernels::PreparedPacked)),
                    }
                })?;
                let (coarse_scope, coarse_kind) = if shortlist_plan.is_in_place() {
                    (draft_plan.projection_scope(), WeightKind::Output)
                } else {
                    (WeightScope::Draft, WeightKind::DraftOutput)
                };
                let coarse = self.with_served_rows(readout_served.clone(), |this| {
                    this.projection(PreparedProjectionTuning {
                        scope: coarse_scope,
                        kind: coarse_kind,
                        weight: shortlist_plan.coarse_element(),
                        activation: draft_plan.activation(),
                        rows: Some(this.drafter_vocabulary),
                        columns: None,
                        indexed: false,
                        softcap: 0.0,
                        rht: fused_projection_rht,
                        coarse: shortlist_plan.coarse_mode(),
                    })
                })?;
                let selection = fixed!(self.spec, draft_top_k, "draft shortlist");
                let rows = fixed!(self.spec, shortlist_token_rows, "draft shortlist");
                let compact_select = fixed!(self.spec, select_compact_rows, "draft shortlist");
                let placement = fixed!(self.spec, place_logits_rows, "draft shortlist");
                let shortlist = match (coarse, selection, rows, compact_select, placement) {
                    (
                        Some(coarse),
                        Some(selection),
                        Some(rows),
                        Some(compact_select),
                        Some(placement),
                    ) => Some(super::ShortlistReadoutKernels {
                        coarse,
                        selection,
                        rows,
                        compact_select,
                        placement,
                    }),
                    _ => None,
                };
                (head, shortlist_features, shortlist)
            }
            None if needs_external_projection_rht => {
                let shortlist_features = self.readout_features(
                    WeightScope::Draft,
                    &format!(
                        "draft rht readout NW={} A={}",
                        draft_plan.output_norm().name(),
                        draft_plan.activation().name()
                    ),
                    draft_plan.output_norm(),
                    draft_plan.activation(),
                )?;
                let head = self.with_served_rows(readout_served.clone(), |this| {
                    match draft_plan.projection() {
                        ReadoutHead::Packed { weight, .. }
                        | ReadoutHead::Qualified { weight, .. } => this
                            .projection(PreparedProjectionTuning {
                                scope: draft_plan.projection_scope(),
                                kind: WeightKind::Output,
                                weight,
                                activation: draft_plan.activation(),
                                rows: Some(this.drafter_vocabulary),
                                columns: Some(this.drafter_vocabulary),
                                indexed: false,
                                softcap: 0.0,
                                rht: 0,
                                coarse: 0,
                            })
                            .map(|kernels| kernels.map(ProjectionKernels::PreparedPacked)),
                    }
                })?;
                (head, shortlist_features, None)
            }
            None => {
                let head = self.with_served_rows(readout_served.clone(), |this| {
                    match draft_plan.projection() {
                        ReadoutHead::Packed { weight, .. }
                        | ReadoutHead::Qualified { weight, .. } => this
                            .projection(HeadRowsTuning {
                                projection_scope: draft_plan.projection_scope(),
                                norm_scope: WeightScope::Draft,
                                norm: draft_plan.output_norm(),
                                weight,
                                activation: draft_plan.activation(),
                                epsilon: this.epsilon,
                                rows: Some(this.drafter_vocabulary),
                                rht: fused_projection_rht,
                            })
                            .map(|kernels| kernels.map(ProjectionKernels::RawPacked)),
                    }
                })?;
                // A draft through the target's projection reads it as it is stored:
                // its planes, through their full pass, when the scope is stored as
                // them. The draft certifies no class of its own: its proposals'
                // confidences read every logit.
                let head = match draft_plan.projection_scope() {
                    WeightScope::Target => self
                        .qualified_readout(
                            WeightScope::Target,
                            WeightScope::Draft,
                            draft_plan.output_norm(),
                            draft_plan.activation(),
                            self.drafter_vocabulary,
                            false,
                            Vec::new(),
                            head.clone(),
                        )?
                        .or(head),
                    _ => head,
                };
                (head, None, None)
            }
        };
        let shape = self.spec.tuned(
            &mut self.tuning,
            &ShapeRowsTuning {
                vocabulary: self.drafter_vocabulary,
            },
        )?;
        let sample = self.spec.tuned(
            &mut self.tuning,
            &SampleRowsTuning {
                vocabulary: self.drafter_vocabulary,
            },
        )?;
        let widen = fixed!(
            self.spec,
            widen_rows,
            format!("A={}", draft_plan.activation().name()),
            widen_rows::Elements {
                A: draft_plan.activation()
            }
        );
        let markov = match draft_plan.markov() {
            None => None,
            Some(markov) => {
                let activation = draft_plan.activation();
                let bindings = format!("{markov:?}");
                let rank = markov.rank;
                let embedding = self.spec.fixed(
                    &bindings,
                    &[("D", rank), ("RHT", 0)],
                    embedding_rows::native_entry_with(embedding_rows::Elements {
                        EW: markov.embedding,
                        A: activation,
                    }),
                )?;
                let projection = self.with_served_rows(markov_served, |this| {
                    this.projection(DenseOutputTuning {
                        hidden: this.hidden,
                        features: markov.rank,
                        down: markov.projection,
                        activation,
                        down_kind: markov.projection_kind,
                        scopes: vec![WeightScope::Draft],
                        inject_width: 0,
                    })
                })?;
                match (embedding, projection) {
                    (Some(embedding), Some(projection)) => Some(MarkovKernels {
                        embedding,
                        projection,
                    }),
                    _ => None,
                }
            }
        };
        self.draft_stages(draft_plan, draft_bounds.as_ref())?;
        let draft = self.draft_kernels();
        draft.embedding = embedding;
        draft.entry_norm = entry_norm;
        draft.head = head;
        draft.shortlist_features = shortlist_features;
        draft.projection_rht = projection_rht;
        draft.shortlist = shortlist;
        draft.shape = shape;
        draft.sample = sample;
        draft.widen = widen;
        draft.markov = markov;
        Ok(())
    }

    /// The unfused draft stages: every projection (per kind, weight and
    /// published element, over every scope sharing it) and norm (per element
    /// and width) of `super::draft::stage_entries`, then a convolved
    /// backbone's convolution halves and gated product, DFlash2's top-k,
    /// codebook gathers and path step, and LiLiCorr's corrector entries.
    /// Leaves a stage absent during a tuning count.
    fn draft_stages(
        &mut self,
        plan: &crate::DraftProgramPlan,
        bounds: Option<&DraftServedBounds>,
    ) -> Result<(), CatalogFailure> {
        let activation = plan.activation();
        let (projections, segments, norm_keys) = super::draft::stage_entries(plan);
        let stage_served = |kind: WeightKind| -> Range<u64> {
            let Some(bounds) = bounds else {
                return EVERY_ROW;
            };
            match kind {
                WeightKind::SelectorHidden => bounds.outputs.clone(),
                WeightKind::Corrector(
                    magnitude_family_contracts::CorrectorWeight::Affine { site, .. },
                ) => match site {
                    magnitude_family_contracts::CorrectorSite::Context
                    | magnitude_family_contracts::CorrectorSite::Anchor => bounds.slots.clone(),
                    magnitude_family_contracts::CorrectorSite::Pass => bounds.mask_outputs.clone(),
                    _ => plan
                        .corrector()
                        .and_then(|corrector| {
                            bounds
                                .max_mask_outputs
                                .checked_mul(corrector.top_k)
                                .filter(|&rows| rows > 0)
                                .map(|rows| 1..(rows + 1))
                        })
                        .unwrap_or(EVERY_ROW),
                },
                _ => bounds.block.clone(),
            }
        };
        for ((kind, weight, output), scopes) in projections {
            let served = stage_served(kind);
            if let Some(kernel) = self.with_served_rows(served, |this| {
                this.projection(ProjectRowsTuning::single(
                    weight,
                    activation,
                    kind,
                    1,
                    output,
                    scopes,
                ))
            })? {
                self.draft_kernels()
                    .projections
                    .insert((kind, weight, output), kernel);
            }
        }
        let segment_served = bounds.map_or(EVERY_ROW, |bounds| bounds.block.clone());
        for ((kinds, weights, output), scopes) in segments {
            if let Some(kernel) = self.with_served_rows(segment_served.clone(), |this| {
                this.projection(ProjectSegmentsTuning {
                    weights,
                    activation,
                    output,
                    callers: vec![ProjectSegmentsCaller { kinds, scopes }],
                })
            })? {
                self.draft_kernels()
                    .segments
                    .insert((kinds, weights, output), kernel);
            }
        }
        for (norm, width) in norm_keys {
            if let Some(kernel) = self.features_at(
                &format!("draft NW={} D={width}", norm.name()),
                norm,
                activation,
                width,
                (1, width),
            )? {
                self.draft_kernels().norms.insert((norm, width), kernel);
            }
        }
        let bindings = format!("A={}", activation.name());
        if let Some(convolutions) = plan.convolutions() {
            let convolve_input = fixed!(
                self.spec,
                draft_convolve_input,
                format!("A={},Y={}", activation.name(), activation.name()),
                draft_convolve_input::Elements {
                    A: activation,
                    Y: activation,
                }
            );
            let convolve_input_f32 = fixed!(
                self.spec,
                draft_convolve_input,
                format!("A={},Y=f32", activation.name()),
                draft_convolve_input::Elements {
                    A: activation,
                    Y: Element::f32(),
                }
            );
            let convolve_residual = fixed!(self.spec, draft_convolve_residual, "");
            let mut convolve_residual_norm = HashMap::new();
            let mut all_residual_norms = true;
            for layer in &convolutions.layers {
                for nw in [layer.attention_norm, layer.feed_forward_norm] {
                    if !convolve_residual_norm.contains_key(&nw) {
                        if let Some(kernel) = fixed!(
                            self.spec,
                            draft_convolve_residual_norm,
                            format!("NW={},A={}", nw.name(), activation.name()),
                            draft_convolve_residual_norm::Elements {
                                NW: nw,
                                A: activation,
                            }
                        ) {
                            convolve_residual_norm.insert(nw, kernel);
                        } else {
                            all_residual_norms = false;
                        }
                    }
                }
            }
            let mut expand_groups: Vec<((Element, Element), u64, Vec<WeightScope>)> = Vec::new();
            for (index, layer) in convolutions.layers.iter().enumerate() {
                if layer.uses_fused_expand(convolutions.input_basis) {
                    let key = (layer.gate.element, layer.up.element);
                    let features = match plan.blocks().get(index).map(|l| l.feed_forward) {
                        Some(FeedForwardProgramSlot::Dense(dense)) => dense.features,
                        _ => 0,
                    };
                    let scope = WeightScope::DraftSublayer(SublayerIndex {
                        block: index as u32,
                        sublayer: 1,
                    });
                    if let Some((_, _, scopes)) =
                        expand_groups.iter_mut().find(|(k, _, _)| *k == key)
                    {
                        scopes.push(scope);
                    } else {
                        expand_groups.push((key, features, vec![scope]));
                    }
                }
            }
            let mut expand = HashMap::new();
            let mut all_expands = true;
            let expand_served = bounds.map_or(EVERY_ROW, |bounds| bounds.block.clone());
            for ((gate, up), features, scopes) in expand_groups {
                if let Some(kernel) = self.with_served_rows(expand_served.clone(), |this| {
                    this.projection(DenseExpandTuning {
                        hidden: plan.hidden(),
                        features,
                        norm: Element::f32(),
                        gate,
                        up,
                        activation,
                        gate_kind: WeightKind::DenseGate,
                        up_kind: WeightKind::DenseUp,
                        function: 0,
                        limit: None,
                        scopes,
                        epsilon: this.epsilon,
                        pre_normed: true,
                        rht: 0,
                    })
                })? {
                    expand.insert((gate, up), kernel);
                } else {
                    all_expands = false;
                }
            }
            let gated = fixed!(
                self.spec,
                draft_gated_rows,
                bindings,
                draft_gated_rows::Elements { A: activation }
            );
            let rht = match convolutions.input_basis {
                None => Some(None),
                Some(_) => fixed!(
                    self.spec,
                    block_fwht_256,
                    format!("A={}", activation.name()),
                    block_fwht_256::Elements { A: activation }
                )
                .map(Some),
            };
            self.draft_kernels().convolved = match (
                convolve_input,
                convolve_input_f32,
                convolve_residual,
                gated,
                rht,
                all_residual_norms,
                all_expands,
            ) {
                (
                    Some(convolve_input),
                    Some(convolve_input_f32),
                    Some(convolve_residual),
                    Some(gated),
                    Some(rht),
                    true,
                    true,
                ) => Some(ConvolvedKernels {
                    convolve_input,
                    convolve_input_f32,
                    convolve_residual,
                    convolve_residual_norm,
                    expand,
                    gated,
                    rht,
                }),
                _ => None,
            };
        }
        if let Some(selector) = plan.selector() {
            let top_k = fixed!(self.spec, draft_top_k, "");
            let chain = self.spec.fixed(
                &format!("selector chain EW={} A={}", selector.predecessor.name(), activation.name()),
                &[("R", selector.rank)],
                draft_select_chain::native_entry_with(draft_select_chain::Elements {
                    EW: selector.predecessor,
                    A: activation,
                }),
            )?;
            let successor = self.spec.fixed(
                &format!("selector EW={}", selector.successor.name()),
                &[("D", selector.rank), ("RHT", 0)],
                embedding_rows::native_entry_with(embedding_rows::Elements {
                    EW: selector.successor,
                    A: activation,
                }),
            )?;
            let rht = match selector.input_basis {
                None => Some(None),
                Some(_) => fixed!(
                    self.spec,
                    block_fwht_256,
                    format!("A={}", activation.name()),
                    block_fwht_256::Elements { A: activation }
                )
                .map(Some),
            };
            self.draft_kernels().selector = match (top_k, chain, successor, rht) {
                (Some(top_k), Some(chain), Some(successor), Some(rht)) => {
                    Some(SelectorKernels {
                        top_k,
                        successor,
                        chain,
                        rht,
                    })
                }
                _ => None,
            };
        }
        if let Some(corrector) = plan.corrector() {
            let corrector = corrector.clone();
            let kernels = self.corrector(&corrector, activation)?;
            self.draft_kernels().corrector = kernels;
        }
        Ok(())
    }

    /// LiLiCorr's corrector entries beside its projections and norms, at its
    /// geometry. `None` during a tuning count.
    fn corrector(
        &mut self,
        binding: &crate::CorrectorBinding,
        activation: Element,
    ) -> Result<Option<CorrectorKernels>, CatalogFailure> {
        let (width, top_k) = (binding.width, binding.top_k);
        let slots = binding.slots;
        let nodes = slots * top_k;
        let bindings = format!("A={}", activation.name());
        let top = fixed!(self.spec, draft_top_k, "");
        let features = fixed!(
            self.spec,
            corrector_features,
            bindings,
            corrector_features::Elements { A: activation },
            statics & [("V", self.drafter_vocabulary), ("K", top_k), ("H", width)]
        );
        let mut rows = HashMap::new();
        let mut complete = true;
        for key in super::draft::corrector_rows_keys(binding, activation) {
            let (columns, residual, output) = key;
            match fixed!(
                self.spec,
                corrector_rows,
                format!("Y={}", output.name()),
                corrector_rows::Elements { Y: output },
                statics & [("N", columns), ("R", residual)]
            ) {
                Some(kernel) => {
                    rows.insert(key, kernel);
                }
                None => complete = false,
            }
        }
        let node_rows = self.spec.fixed(
            "",
            &[
                ("J", slots),
                ("K", top_k),
                ("H", width),
                ("TB", u64::from(binding.token.is_some())),
            ],
            corrector_nodes::native_entry(),
        )?;
        let attention = fixed!(
            self.spec,
            corrector_attention,
            bindings,
            corrector_attention::Elements { A: activation },
            statics & [("N", nodes), ("NH", binding.heads), ("W", width / binding.heads)]
        );
        let factors = fixed!(
            self.spec,
            corrector_factors,
            bindings,
            corrector_factors::Elements { A: activation },
            statics & [("N", nodes), ("H", width)]
        );
        let path = self.spec.fixed(
            "",
            &[("J", slots), ("K", top_k), ("F", binding.factor)],
            corrector_path::native_entry(),
        )?;
        Ok(
            match (complete, top, features, node_rows, attention, factors, path) {
                (
                    true,
                    Some(top_k),
                    Some(features),
                    Some(nodes),
                    Some(attention),
                    Some(factors),
                    Some(path),
                ) => Some(CorrectorKernels {
                    top_k,
                    features,
                    rows,
                    nodes,
                    attention,
                    factors,
                    path,
                }),
                _ => None,
            },
        )
    }

    fn head_kernels(&mut self) -> &mut HeadKernels {
        match self.drafter.as_mut() {
            Some(PreparedDrafter::Head(head)) => head,
            _ => panic!("a head plan creates the head group"),
        }
    }

    fn shared_head_kernels(&mut self) -> &mut SharedHeadKernels {
        match self.drafter.as_mut() {
            Some(PreparedDrafter::SharedHead(shared_head)) => shared_head,
            _ => panic!("a shared head plan creates its group"),
        }
    }

    fn draft_kernels(&mut self) -> &mut DraftKernels {
        match self.drafter.as_mut() {
            Some(PreparedDrafter::Draft(draft)) => draft,
            _ => panic!("a draft plan creates the draft group"),
        }
    }

    /// The vision group's kernels, which a vision plan creates.
    fn vision_kernels(&mut self) -> &mut VisionKernels {
        self.vision.as_mut().expect("a vision plan creates the vision group")
    }

    fn vision(&mut self, plan: &ProgramPlan) -> Result<(), CatalogFailure> {
        let Some(vision_plan) = plan.vision() else {
            return Ok(());
        };
        let geometry = vision_plan.geometry();
        for kernel in vision_plan.kernels() {
            let projects = matches!(kernel.entry, VisionEntry::PatchStem | VisionEntry::Linear);
            let walked = match self.search {
                None => true,
                Some(Search::Text) => !projects,
                Some(Search::Vision) => projects,
            };
            if !walked {
                continue;
            }
            let label = format!("{kernel:?}");
            let statics = kernel.statics.as_slice();
            macro_rules! element {
                ($module:ident, $name:literal) => {
                    super::vision::element(<$module::Entry as seismic::Entry>::NAME, kernel, $name)?
                };
            }
            macro_rules! prepare {
                ($module:ident, $map:ident, $elements:expr) => {{
                    let elements = $elements;
                    if let Some(native) =
                        fixed!(self.spec, $module, label, elements, statics & statics)
                    {
                        self.vision_kernels().$map.insert(kernel.clone(), native);
                    }
                }};
            }
            // A projecting entry's kernels by rows (`Self::projection`). Its
            // demand is each image term's image: one launch per invocation,
            // at the rows the invocation takes.
            macro_rules! project {
                ($map:ident, $case:ident) => {{
                    let projections = vision_plan.projections(kernel);
                    if let Some(demand) = &self.graph_demand {
                        let calls = demand.image_launches(|cells| {
                            projections
                                .iter()
                                .map(|projection| geometry.rows(projection.rows, cells))
                                .collect()
                        });
                        self.tuning.set_invocations(calls, false);
                    }
                    let case = $case::new(kernel, projections, geometry)?;
                    if let Some(kernels) = self.projection(case)? {
                        self.vision_kernels().$map.insert(kernel.clone(), kernels);
                    }
                }};
            }
            match kernel.entry {
                VisionEntry::PatchStem => project!(patch_stem, VisionPatchStemTuning),
                VisionEntry::Norm => prepare!(
                    vision_norm,
                    norm,
                    vision_norm::Elements {
                        NWE: element!(vision_norm, "NWE"),
                        NBE: element!(vision_norm, "NBE"),
                        Y: element!(vision_norm, "Y"),
                    }
                ),
                VisionEntry::Linear => project!(linear, VisionLinearTuning),
                VisionEntry::Clamp => prepare!(
                    vision_clamp,
                    clamp,
                    vision_clamp::Elements {
                        A: element!(vision_clamp, "A"),
                    }
                ),
                VisionEntry::Attention => prepare!(
                    vision_attention,
                    attention,
                    vision_attention::Elements {
                        A: element!(vision_attention, "A"),
                    }
                ),
                VisionEntry::GatedConvolution => prepare!(
                    vision_gated_convolution,
                    gated_convolution,
                    vision_gated_convolution::Elements {
                        A: element!(vision_gated_convolution, "A"),
                        KE: element!(vision_gated_convolution, "KE"),
                    }
                ),
                VisionEntry::Pool => prepare!(
                    vision_pool,
                    pool,
                    vision_pool::Elements {
                        SB: element!(vision_pool, "SB"),
                        SS: element!(vision_pool, "SS"),
                    }
                ),
                VisionEntry::Position => prepare!(
                    vision_position,
                    position,
                    vision_position::Elements {
                        PE: element!(vision_position, "PE"),
                    }
                ),
                VisionEntry::PostNormResidual => prepare!(
                    post_norm_residual,
                    post_norm,
                    post_norm_residual::Elements {
                        NW: element!(post_norm_residual, "NW"),
                    }
                ),
                VisionEntry::ResidualAdd => {
                    if let Some(native) =
                        self.spec.fixed(&label, statics, stream_join::native_entry())?
                    {
                        self.vision_kernels()
                            .residual_add
                            .insert(kernel.clone(), native);
                    }
                }
                VisionEntry::Frame => {
                    if let Some(native) =
                        self.spec.fixed(&label, statics, vision_frame::native_entry())?
                    {
                        self.vision_kernels().frame.insert(kernel.clone(), native);
                    }
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::planning::fixtures::{LIMITS, descriptor, fixture_definition, fixture_manifest};
    use crate::{ComponentSelection, ModelLoadPlan, PlannedMethod};
    use magnitude_family_contracts::{
        HeadNorm, HistoryRows, Operator, OutputProjection, ProjectedRows, QueryProjection, RmsNorm,
        Rotary, RowProducer, ValueSource,
    };
    use magnitude_state::KvCodec;
    use seismic::{BackendName, Layout};

    struct TestMetalQueries {
        tensor_ops: bool,
    }

    impl seismic::device::metal::Queries for TestMetalQueries {
        fn max_threadgroup_memory_length(&self) -> Option<u64> {
            Some(32 * 1024)
        }
        fn gpu_cores(&self) -> Option<u64> {
            Some(16)
        }
        fn thread_execution_width(&self) -> Option<u64> {
            Some(32)
        }
        fn max_threads_per_threadgroup(&self) -> Option<u64> {
            Some(1024)
        }
        fn max_grid_dim(&self) -> Option<u64> {
            Some(u64::from(u32::MAX))
        }
        fn apple10_family(&self) -> Option<bool> {
            Some(self.tensor_ops)
        }
        fn tensor_matmul_forms(&self) -> Option<bool> {
            Some(self.tensor_ops)
        }
    }

    struct TestCpuQueries;

    impl seismic::device::cpu::Queries for TestCpuQueries {
        fn worker_cores(&self) -> Option<u64> {
            Some(4)
        }
        fn bf16_tiles(&self) -> Option<bool> {
            Some(false)
        }
    }

    fn metal_properties(tensor_ops: bool) -> seismic::device::DeviceProperties {
        seismic::device::DeviceProperties::Metal(
            seismic::device::metal::describe(
                &TestMetalQueries { tensor_ops },
                &seismic::device::metal::Probed::default(),
            )
            .expect("all Metal queries answered"),
        )
    }

    fn cpu_properties() -> seismic::device::DeviceProperties {
        seismic::device::DeviceProperties::Cpu(
            seismic::device::cpu::describe(
                &TestCpuQueries,
                &seismic::device::cpu::Probed::default(),
            )
            .expect("all CPU queries answered"),
        )
    }

    fn affine_fixture(head_width: u64) -> (ModelDefinition, ModelLoadPlan, ProgramPlan) {
        let mut definition = fixture_definition();
        let hidden = definition.decoder.hidden;
        let Operator::Attention(attention) =
            &mut definition.decoder.blocks[0].sublayers[0].op
        else {
            unreachable!("fixture block starts with attention");
        };
        attention.width = head_width;
        attention.query = QueryProjection::Full(descriptor(
            "qg",
            &[2 * attention.heads * head_width, hidden],
        ));
        attention.query_norm = HeadNorm::Rms(RmsNorm {
            weight: descriptor("qn", &[head_width]),
            epsilon: 1e-6,
        });
        if let HistoryRows::Own(RowProducer::Projected(ProjectedRows {
            key,
            value: ValueSource::Projected(value),
            key_norm: HeadNorm::Rms(key_norm),
            ..
        })) = &mut attention.history[0].rows
        {
            *key = descriptor("k", &[attention.kv_heads * head_width, hidden]);
            *value = descriptor("v", &[attention.kv_heads * head_width, hidden]);
            key_norm.weight = descriptor("kn", &[head_width]);
        }
        if let Rotary::Interleaved {
            width, sections, ..
        } = &mut attention.rotary
        {
            *width = head_width / 2;
            *sections = vec![head_width / 4];
        }
        attention.scale = 1.0 / (head_width as f64).sqrt();
        attention.output = OutputProjection::Full(descriptor(
            "o",
            &[hidden, attention.heads * head_width],
        ));
        let manifest = fixture_manifest(&definition);
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection {
                head: false,
                vision: false,
            },
            Layout::Rows16,
            PlannedMethod::Plain,
            LIMITS,
        )
        .unwrap();
        let programs = load.program_plan(&definition, KvCodec::AffineK8V4).unwrap();
        (definition, load, programs)
    }

    fn prefill_listings_in_requests(
        backend: BackendName,
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        programs: &ProgramPlan,
    ) -> Vec<Option<u64>> {
        let limits = TuningLimits::of(LIMITS, load, definition);
        let mut levels: Vec<Option<u64>> =
            kernel_requests(backend, programs, definition, load, limits)
                .unwrap()
                .into_iter()
                .filter(|request| request.entry == "attention_prefill_k8v4")
                .map(|request| request.statics.get("L").copied())
                .collect();
        levels.sort_unstable();
        levels
    }

    fn prefill_listings_in_demand(
        definition: &ModelDefinition,
        load: &ModelLoadPlan,
        programs: &ProgramPlan,
        properties: seismic::device::DeviceProperties,
        tensor_operations: bool,
    ) -> Vec<Option<u64>> {
        let limits = TuningLimits::of(LIMITS, load, definition);
        let terms = super::tuning::workload::terms(limits, &[], false);
        let graph_demand = GraphInvocationDemand::new(
            PlannedMethod::Plain,
            terms.clone(),
            None,
            limits.max_rows,
            limits.max_pass_rows,
        );
        let walks = Walks {
            plan: programs,
            definition,
            load,
            limits,
            epsilon: epsilon(definition).unwrap(),
            recipe_states: ReadoutRecipeStates::default(),
            selection_limits: Some(LIMITS),
            method: Some(PlannedMethod::Plain),
            graph_demand: Some(Rc::new(graph_demand)),
        };
        let model = ModelInputs {
            definition,
            limits,
            load,
        };
        let (_, served) = walks
            .walk(
                Specializer::count_properties(properties, tensor_operations),
                Tuning::served_ranges(model),
                None,
            )
            .unwrap();
        let (_, demand) = walks
            .walk(
                Specializer::count_properties(properties, tensor_operations),
                Tuning::demand_properties(
                    model,
                    properties,
                    super::tuning::Objective::new(terms),
                    served.into_served_rows(),
                ),
                None,
            )
            .unwrap();
        let mut levels: Vec<Option<u64>> = demand
            .into_invocations()
            .units
            .into_keys()
            .filter(|(entry, _, _)| *entry == "attention_prefill_k8v4")
            .map(|(_, _, statics)| statics.get("L").copied())
            .collect();
        levels.sort_unstable();
        levels
    }

    #[test]
    fn affine_prefill_demand_and_listing_visit_listed_only_when_decoded_history_is_read() {
        let (def64, load64, prog64) = affine_fixture(64);
        let (def128, load128, prog128) = affine_fixture(128);

        // Listing: Metal enables tensor operations (reads decoded history for any head width);
        // Vulkan and CPU never read decoded history.
        assert_eq!(
            prefill_listings_in_requests(BackendName::Metal, &def64, &load64, &prog64),
            vec![Some(0), Some(1)]
        );
        assert_eq!(
            prefill_listings_in_requests(BackendName::Vulkan, &def64, &load64, &prog64),
            vec![None]
        );
        assert_eq!(
            prefill_listings_in_requests(BackendName::Cpu, &def64, &load64, &prog64),
            vec![None]
        );

        // Demand: Metal 3 (`tensor_operations = false`) reads decoded history at head width 128
        // (both unlisted and listed) and does not at head width 64 (only unlisted); Metal 4
        // reads decoded history at head width 64 (both); CPU does not (only unlisted).
        assert_eq!(
            prefill_listings_in_demand(&def128, &load128, &prog128, metal_properties(false), false),
            vec![Some(0), Some(1)]
        );
        assert_eq!(
            prefill_listings_in_demand(&def64, &load64, &prog64, metal_properties(true), true),
            vec![Some(0), Some(1)]
        );
        assert_eq!(
            prefill_listings_in_demand(&def64, &load64, &prog64, metal_properties(false), false),
            vec![Some(0)]
        );
        assert_eq!(
            prefill_listings_in_demand(&def64, &load64, &prog64, cpu_properties(), false),
            vec![None]
        );
    }

    /// Regression check for Issue #371: `Preparation::bank` must visit
    /// `routed_stage_host` before its count/listing early returns so both
    /// `Mode::List` (`kernel_requests`) and `Mode::CountUntuned` (`Prepare`'s
    /// census) collect it on discrete linked-tier backends (`Vulkan`, `Cuda`).
    #[test]
    fn bank_listing_collects_routed_stage_host_for_linked_tier() {
        use crate::planning::fixtures::{qwen4exp_fixture_definition, streamed_experts_manifest};
        use crate::planning::{HostTier, resident_layout};

        let definition = qwen4exp_fixture_definition();
        let manifest = streamed_experts_manifest(&definition);
        let selection = ComponentSelection {
            head: false,
            vision: false,
        };
        for backend in [BackendName::Vulkan, BackendName::Cuda] {
            let layout = resident_layout(crate::ExecutionPath::Native, backend);
            let resident = ModelLoadPlan::derive(
                &manifest,
                &definition,
                selection,
                layout,
                PlannedMethod::Plain,
                LIMITS,
            )
            .unwrap();
            let substrate = crate::planning::bank_substrate(
                backend,
                seismic::NativeAllocations::EXACT,
                Some(HostTier::Linked),
                backend.fills_beside_compute(),
                false,
                &definition,
            )
            .unwrap();
            let load = resident
                .with_expert_bank_at_floor(&definition, substrate)
                .unwrap();
            let programs = load.program_plan(&definition, KvCodec::Dense).unwrap();
            let limits = TuningLimits::of(LIMITS, &load, &definition);
            let requests = kernel_requests(backend, &programs, &definition, &load, limits).unwrap();
            assert!(
                requests
                    .iter()
                    .any(|request| request.entry == "routed_stage_host"),
                "expected `routed_stage_host` in {backend:?} linked-tier listing"
            );
        }
    }

    /// Regression check: a multi-stream hyper-connection MTP draft head
    /// (`streams = 4`, such as Qwen3.8 Flash Next) collapses its exit mix site
    /// inside `stream_mix_up` to `InputForm::PLAIN` (`PT = 1, NM = 0`).
    /// `Preparation::head` must prepare `readout_features_rows` through
    /// `ModelInputs::readout_form` (`PT = 1, NM = 0`), never `PT = streams`,
    /// both with a `q2g64` shortlist and without one, across every backend.
    #[test]
    fn multi_stream_head_readout_features_prepares_collapsed_pt_1() {
        use crate::planning::fixtures::{
            exit_norm, fixture_manifest, hyper_connection_fixture_definition, mix_input,
            with_mtp_head,
        };
        use crate::planning::resident_layout;
        use magnitude_family_contracts::{ExitNorm, HeadChain, HeadInput, OutputForm, WeightDescriptor};

        let base = with_mtp_head(hyper_connection_fixture_definition());
        let build_fixture = |vocabulary: u64| {
            let mut definition = base.clone();
            let hidden = definition.decoder.hidden;
            definition.decoder.vocabulary = vocabulary;
            definition.decoder.entry.embedding.shape[0] = vocabulary;
            definition.decoder.exit.output.shape[0] = vocabulary;
            let mut site = match &definition.decoder.exit.norm {
                ExitNorm::HyperConnectionHead(exit) => {
                    match crate::operators::ExitMix::of(exit).unwrap() {
                        crate::operators::ExitMix::Own(site) => site.clone(),
                        _ => unreachable!("hyper-connection fixture uses an own exit site"),
                    }
                }
                _ => unreachable!("hyper-connection fixture uses a hyper-connection exit"),
            };
            let head = &mut definition.head.as_mut().unwrap().blocks[0];
            head.residual = definition.decoder.residual.clone();
            head.chain = HeadChain::Residual;
            let HeadInput::Combine { hidden_norm, .. } = &mut head.input else {
                unreachable!("MTP fixture uses Combine input")
            };
            hidden_norm.weight.shape = vec![4 * hidden];
            for (index, sublayer) in head.blocks[0].sublayers.iter_mut().enumerate() {
                site.norm.weight.name = format!("head_mix_{index}_norm");
                site.down.name = format!("head_mix_{index}_down");
                site.up.name = format!("head_mix_{index}_up");
                site.inject = Some(WeightDescriptor::stored(
                    &format!("head_mix_{index}_inject"),
                    &[4, 4 * hidden],
                ));
                sublayer.input = mix_input(site.clone());
                sublayer.output = OutputForm::Scatter;
            }
            site.norm.weight.name = "head_exit_norm".into();
            site.down.name = "head_exit_down".into();
            site.up.name = "head_exit_up".into();
            site.inject = None;
            head.output_norm = exit_norm(site);
            definition.validate().unwrap();
            definition
        };

        for (vocabulary, expect_shortlist) in [(4096, true), (256, false)] {
            let definition = build_fixture(vocabulary);
            let manifest = fixture_manifest(&definition);
            let selection = ComponentSelection {
                head: true,
                vision: false,
            };
            for backend in BackendName::ALL {
                let layout = resident_layout(crate::ExecutionPath::Native, backend);
                let load = ModelLoadPlan::derive(
                    &manifest,
                    &definition,
                    selection,
                    layout,
                    PlannedMethod::Plain,
                    LIMITS,
                )
                .unwrap();
                let programs = load.program_plan(&definition, KvCodec::Dense).unwrap();
                let head_binding = programs.head().unwrap().blocks()[0];
                assert_eq!(
                    head_binding.streams.unwrap().geometry.streams,
                    4,
                    "fixture head must have 4 streams on {backend:?}"
                );
                assert_eq!(
                    head_binding.shortlist.is_some(),
                    expect_shortlist,
                    "shortlist mismatch for vocab={vocabulary} on {backend:?}"
                );
                let limits = TuningLimits::of(LIMITS, &load, &definition);
                let requests =
                    kernel_requests(backend, &programs, &definition, &load, limits).unwrap();
                let readout_features: Vec<_> = requests
                    .iter()
                    .filter(|request| request.entry == "readout_features_rows")
                    .collect();
                assert!(
                    !readout_features.is_empty(),
                    "expected readout_features_rows requests on {backend:?}"
                );
                for request in readout_features {
                    if backend == BackendName::Cpu {
                        assert!(
                            !request.statics.contains_key("PT"),
                            "CPU readout_features_rows must stay shape-polymorphic"
                        );
                    } else {
                        assert_eq!(
                            request.statics.get("PT").copied(),
                            Some(1),
                            "multi-stream readout_features_rows must prepare PT=1 (collapsed) on {backend:?} (vocab={vocabulary}), got {:?}",
                            request.statics
                        );
                        assert_eq!(
                            request.statics.get("NM").copied(),
                            Some(0),
                            "multi-stream readout_features_rows must prepare NM=0 on {backend:?} (vocab={vocabulary}), got {:?}",
                            request.statics
                        );
                    }
                }
            }
        }
    }
}
