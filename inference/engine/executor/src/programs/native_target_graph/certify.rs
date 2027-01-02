use super::{
    GroupRows,
    block::{BlockGraphInputs, certify_block_group, probe_block_axes},
    classes::{
        BlockListings, BlockServed, ClassAxes, FamilyOutline, Holder, Passes, PickedRead, ServedForm,
        StageAxes, Topology,
        block_listings,
        block_listings_and_controls, block_sealed_stages, block_served,
        block_stages, block_upload_regions, chained_once_runs, class_topology, decode_launch,
        has_untapped_graph, once_class, once_graphs, run_task_classes, segment_classes,
        slot_classes, slot_scores,
    },
    entry::{EntryTokens, certify_entry, notice_bytes, notice_rows, target_view},
    heap::{
        GraphCounts, PlannedHeap, PlannedSealedGraphs, SealedGraphsHeap, block_binding_storage,
        block_graph_storage,
    },
    prepared::{BlockGraphShape, OnceGraphShape},
};
#[cfg(debug_assertions)]
use super::classes::{
    BindingKey, BlockGraphEnumeration, BlockOutputScales, LaunchRuns, StagedClass, UnreadScales,
    binding_key, enumerate_block_graphs,
};
use crate::{
    ModelLoadPlan, PassLaunches, ResourceLimits, StateResourcePlan, TargetProgramPlan,
    operators::{
        BlockKeeps, paired_block,
        per_layer::graph::{
            CheckedPerLayerEntryEntries, per_layer_entry, split_entry,
        },
        routed::split::{OnceStage, RunStage, Stage},
    },
    programs::{
        graph::{
            GraphError, RowForm,
            draft::Certified,
            sizing::{BlockDecodeCensus, SizingOutline, TargetFamilySizingCensus},
        },
        native_constants::{CheckedGraphFamilyResources, CheckedGraphResources, GraphConstant},
    },
};
use magnitude_family_contracts::{Decoder, WeightKind, WeightRole, WeightScope};
use seismic::{
    BackendName, GraphCensus, HostHeap, LaunchGraphs, LaunchedGraph,
    NativeGraphLayout,
};
use std::any::Any;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::hash::{BuildHasher, Hasher};
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Default)]
pub(super) struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517cc1b727220a95;

    #[inline]
    fn mix(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        let mut h = self.hash;
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.mix(word);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u32::from_ne_bytes(bytes[..4].try_into().unwrap());
            self.mix(u64::from(word));
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let word = u16::from_ne_bytes(bytes[..2].try_into().unwrap());
            self.mix(u64::from(word));
            bytes = &bytes[2..];
        }
        if let Some(&byte) = bytes.first() {
            self.mix(u64::from(byte));
        }
    }

    #[inline]
    fn write_u8(&mut self, i: u8) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u16(&mut self, i: u16) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.mix(u64::from(i));
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.mix(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.mix(i as u64);
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    #[inline]
    fn build_hasher(&self) -> FxHasher {
        FxHasher::default()
    }
}

pub(super) type FxHashMap<K, V> = HashMap<K, V, FxBuildHasher>;
pub(super) type FxHashSet<T> = HashSet<T, FxBuildHasher>;

#[inline]
pub(super) fn fx_map<K, V>() -> FxHashMap<K, V> {
    HashMap::with_hasher(FxBuildHasher)
}

#[inline]
pub(super) fn fx_set<T>() -> FxHashSet<T> {
    HashSet::with_hasher(FxBuildHasher)
}

/// The same decoder class ladder as `PreparedTargetGraphs::prepare`. The
/// Certified resource envelope for a `ResidualForm::BlockAttention` target
/// (Inkling 2): sizes the F32 source stack (`blocks`, `bank`, `partial`,
/// `prelude`), scratch activations, and optional DSpark tap buffer without
/// building sealed per-block graphs.
fn checked_block_attn_res_family(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &Decoder,
    state: &StateResourcePlan,
    plan: &TargetProgramPlan,
    limits: ResourceLimits,
    pass: PassLaunches,
) -> Result<CheckedTargetFamily, GraphError> {
    let bar = crate::operators::block_attn_res::BlockAttnResPlan::of(geometry)
        .map_err(|error| GraphError::from(error.to_string()))?;
    let schedule = super::block_attn_res_graph::BarSchedule::of(geometry, &bar)
        .map_err(GraphError::from)?;
    let max_rows = limits.max_launch_rows as u64;
    let hidden = geometry.hidden;
    let output_bytes = max_rows.saturating_mul(hidden).saturating_mul(4);
    let upload_bytes = max_rows.saturating_mul(64);
    let split_shapes = super::block_attn_res_graph::bar_split_shapes(load, geometry);
    let fused_specs =
        super::block_attn_res_graph::bar_fused_weight_specs(load, geometry, &schedule);
    let workspace_arena_bytes = super::block_attn_res_graph::bar_workspace_arena_bytes_for_load(
        backend, load, geometry, max_rows,
    )
    .map_err(GraphError::from)?;
    let max_spans = super::block_attn_res_graph::bar_admitted_max_spans(state);
    let binding_constant_allocations =
        super::block_attn_res_graph::bar_binding_constant_allocations(
            &schedule,
            &split_shapes,
            &fused_specs,
            workspace_arena_bytes,
            max_rows,
            hidden,
            pass.get(),
            max_spans,
        )
        .map_err(GraphError::from)?;
    let binding_constant_bytes = binding_constant_allocations
        .iter()
        .try_fold(0u64, |acc, &b| acc.checked_add(b))
        .ok_or_else(|| GraphError::from("BlockAttnRes binding constant bytes overflow".to_owned()))?;
    // `BoundBlockAttnRes` eagerly allocates its step buffers, floor split
    // buffers, fused static weights, shared workspace arena, and 2-slot decode
    // buffers directly from `BoundBlockAttnRes::charges`
    // (`binding_constant_bytes`), not from the shared target-graph workspace
    // arena (`storage.workspace`).
    let storage = seismic::NativeGraphStorageBytes {
        workspace: 0,
        sync: 0,
        output: output_bytes,
        upload: upload_bytes,
        recorded: Default::default(),
    };
    let resources = CheckedGraphResources {
        storage,
        graphs: LaunchGraphs::default(),
        binding_constant_bytes,
        binding_constant_allocations,
        host_heap: HostHeap::default(),
    };
    let group_rows = super::block_attn_res_graph::bar_group_rows(load, geometry, plan, max_rows);
    let group_demand = crate::planning::ByPass::of(pass, |places| {
        let buffers = group_rows
            .group_demand(&[], places.get())
            .map_err(GraphError::from)?;
        let bar_elastic = super::block_attn_res_graph::bar_group_elastic_bytes(
            bar.max_sources as u64,
            bar.max_bank as u64,
            max_rows,
            hidden,
            &split_shapes,
            places.get(),
        )
        .map_err(GraphError::from)?;
        buffers
            .checked_plus(crate::memory::ClaimDemand {
                device: bar_elastic,
                ..Default::default()
            })
            .ok_or_else(|| GraphError::from("BlockAttnRes group bytes overflow".to_string()))
    })?;
    let resolve_weight = |role: WeightRole| -> Option<&crate::WeightPlan> {
        load.weight_by_role(role)
            .or_else(|| load.expert_bank().and_then(|bank| bank.resident_plan(role)))
    };

    fn eval_single_launch(
        _: BackendName,
        _: &[(&str, seismic::Element)],
        _: &[(&str, u64)],
        _: &[(&str, u64, bool)],
    ) -> Result<u64, seismic::ContractError> {
        Ok(1)
    }

    fn eval_streamed_only_launch(
        _: BackendName,
        _: &[(&str, seismic::Element)],
        _: &[(&str, u64)],
        words: &[(&str, u64, bool)],
    ) -> Result<u64, seismic::ContractError> {
        let is_whole = words.iter().any(|&(name, word, set)| {
            name == "policy" && word == magnitude_kernels::constants::POLICY_WHOLE && set
        });
        Ok(u64::from(!is_whole))
    }

    let build_call = |op: &crate::operators::block_attn_res::BarStageOp| -> crate::programs::graph::sizing::SizedCall {
        let bound_ports = op
            .weights
            .iter()
            .enumerate()
            .filter_map(|(ordinal, &role)| {
                let w = resolve_weight(role)?;
                Some(crate::programs::graph::sizing::SizedBoundPort {
                    parameter_ordinal: ordinal,
                    element: w.resident,
                    extents: w.shape.clone(),
                    bytes: w.resident_bytes,
                    is_weight: true,
                    is_upload: false,
                })
            })
            .collect();
        crate::programs::graph::sizing::SizedCall {
            entry: op.entry,
            backend,
            elements: Vec::new(),
            dimensions: op
                .dimensions
                .iter()
                .map(|&(name, value)| (name.to_owned(), value))
                .collect(),
            bound_ports,
            timeline_before: 0,
            eval_launches: if op.streamed_only {
                eval_streamed_only_launch
            } else {
                eval_single_launch
            },
        }
    };

    let mut entry_calls: Vec<crate::programs::graph::sizing::SizedCall> = bar
        .entry_ops(geometry)
        .iter()
        .chain(bar.exit_ops(geometry).iter())
        .map(&build_call)
        .collect();
    if entry_calls.is_empty() {
        entry_calls.push(crate::programs::graph::sizing::SizedCall {
            entry: "embedding_rows",
            backend,
            elements: Vec::new(),
            dimensions: vec![("D".to_owned(), hidden)],
            bound_ports: Vec::new(),
            timeline_before: 0,
            eval_launches: eval_single_launch,
        });
    }
    let resolve_meta = |role: WeightRole| {
        resolve_weight(role).map(|w| {
            crate::operators::block_attn_res::ResolvedWeightMeta::from_parts(
                w.resident,
                &w.shape,
                w.scale.is_none() && w.bound == 0,
            )
        })
    };
    let visit_stages = bar
        .visit_stages_with(geometry, &resolve_meta)
        .map_err(|error| GraphError::from(error.to_string()))?;

    let mut block_shapes: Vec<BlockDecodeCensus> = Vec::new();
    let mut block_map = Vec::with_capacity(visit_stages.len());
    for stage in &visit_stages {
        let attn_calls: Vec<_> = stage.attention_ops.iter().map(&build_call).collect();
        let ffn_scope = WeightScope::TargetSublayer(magnitude_family_contracts::SublayerIndex {
            block: stage.visit as u32,
            sublayer: 1,
        });
        let is_banked = load
            .expert_bank()
            .is_some_and(|bank| bank.layer(ffn_scope).is_some());

        let shape = if is_banked {
            if let Some(streamed_ops) = &stage.ffn_streamed_ops {
                let mut streamed_calls = attn_calls.clone();
                streamed_calls.extend(streamed_ops.iter().map(&build_call));
                let mut resident_calls = attn_calls;
                resident_calls.extend(stage.ffn_resident_ops.iter().map(&build_call));
                BlockDecodeCensus {
                    calls: streamed_calls,
                    timelines: 1,
                    resident: Some((resident_calls, 0)),
                }
            } else {
                let mut calls = attn_calls;
                calls.extend(stage.ffn_resident_ops.iter().map(&build_call));
                BlockDecodeCensus {
                    calls,
                    timelines: 0,
                    resident: None,
                }
            }
        } else {
            let mut calls = attn_calls;
            calls.extend(stage.ffn_resident_ops.iter().map(&build_call));
            BlockDecodeCensus {
                calls,
                timelines: 0,
                resident: None,
            }
        };

        let idx = if let Some(pos) = block_shapes.iter().position(|s| s == &shape) {
            pos
        } else {
            block_shapes.push(shape);
            block_shapes.len() - 1
        };
        block_map.push(idx);
    }
    let prefill_arena = crate::planning::ByPass::of(pass, |_| Ok::<_, GraphError>(0u64))?;
    let group_largest_allocation = crate::planning::ByPass::of(pass, |places| {
        group_rows
            .group_largest_allocation(&[], places.get())
            .map_err(GraphError::from)
    })?;
    Ok(CheckedTargetFamily {
        resources,
        sealed: PlannedSealedGraphs::default(),
        upload_regions: vec![upload_bytes.max(1)],
        graphs: LaunchGraphs::default(),
        group_demand,
        group_largest_allocation,
        prefill_arena,
        census: TargetFamilySizingCensus {
            entry_calls,
            block_shapes,
            block_map,
            ..TargetFamilySizingCensus::default()
        },
        cache: Arc::new(()),
    })
}

/// family takes independent maxima because its workspace, output and upload
/// holdings may peak in different members.
#[cfg(test)]
pub(crate) fn checked_target_family_storage(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &Decoder,
    state: &StateResourcePlan,
    plan: &TargetProgramPlan,
    limits: ResourceLimits,
) -> Result<CheckedGraphResources, GraphError> {
    if matches!(
        geometry.residual,
        magnitude_family_contracts::ResidualForm::BlockAttention { .. }
    ) {
        return checked_block_attn_res_family(
            backend,
            load,
            geometry,
            state,
            plan,
            limits,
            PassLaunches::whole_chain(limits),
        )
        .map(|certificate| certificate.resources);
    }
    certify_target_family::<NativeGraphLayout>(
        backend,
        load,
        geometry,
        state,
        plan,
        limits,
        PassLaunches::whole_chain(limits),
    )
    .map(|certificate| certificate.resources)
}

/// The target family a load of `plan` prepares, as its assessment charges
/// it ([`CheckedTargetFamily`]), from the one composition the sealer
/// follows.
pub(crate) fn checked_target_family(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &Decoder,
    state: &StateResourcePlan,
    plan: &TargetProgramPlan,
    limits: ResourceLimits,
    pass: PassLaunches,
) -> Result<CheckedTargetFamily, GraphError> {
    if matches!(
        geometry.residual,
        magnitude_family_contracts::ResidualForm::BlockAttention { .. }
    ) {
        return checked_block_attn_res_family(backend, load, geometry, state, plan, limits, pass);
    }
    let outline = FamilyOutline::of(backend, load, geometry, state, plan, limits)?;
    let layouts = FamilyLayouts::<SizingOutline>::of_entries(backend, load, geometry, plan, &outline)?;
    let cache = Arc::new(Mutex::new(layouts));
    let cache_handle: Arc<dyn Any + Send + Sync> = cache.clone();
    let mut guard = cache.lock().expect("target family layout cache mutex poisoned");
    guard.certify_checked(outline, load, geometry, state, plan, limits, pass, cache_handle)
}

/// [`checked_target_family`] of `plan`'s family and of the same target's
/// without its drafter's writes (`certify_target_and_undrafted`).
pub(crate) fn checked_target_and_undrafted(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &Decoder,
    state: &StateResourcePlan,
    plan: &TargetProgramPlan,
    limits: ResourceLimits,
    pass: PassLaunches,
) -> Result<[CheckedTargetFamily; 2], GraphError> {
    if matches!(
        geometry.residual,
        magnitude_family_contracts::ResidualForm::BlockAttention { .. }
    ) {
        let a = checked_block_attn_res_family(backend, load, geometry, state, plan, limits, pass)?;
        let b = a.clone_checked();
        return Ok([a, b]);
    }
    let outline = FamilyOutline::of(backend, load, geometry, state, plan, limits)?;
    let layouts = FamilyLayouts::<SizingOutline>::of_entries(backend, load, geometry, plan, &outline)?;
    let cache = Arc::new(Mutex::new(layouts));
    let cache_handle: Arc<dyn Any + Send + Sync> = cache.clone();
    let mut guard = cache.lock().expect("target family layout cache mutex poisoned");
    guard.certify_checked_pair(outline, load, geometry, state, plan, limits, pass, cache_handle)
}

/// What the load's assessment charges of the target family, from the one
/// composition the sealer follows ([`checked_target_family`]).
pub(crate) struct CheckedTargetFamily {
    /// The family's storage.
    pub resources: CheckedGraphResources,
    /// The graphs a load of it seals and the host heap they hold.
    pub sealed: PlannedSealedGraphs,
    /// The upload regions of a workspace slot
    /// (`PreparedTargetGraphs::upload_regions`).
    pub upload_regions: Vec<u64>,
    /// What its graphs are made of (`TargetFamilyCertificate::graphs`).
    pub graphs: LaunchGraphs,
    /// Per-contract demand the own buffers and elastic prefill workspace arena
    /// of a prompt group hold beside the floor's (`GroupRows::group_demand`),
    /// granted when a group opens: at the places each pass size merges, up to
    /// the plan's chain places.
    pub group_demand: crate::planning::ByPass<crate::memory::ClaimDemand>,
    /// Largest single contiguous buffer allocation required by `GroupBuffers`
    /// at `pass` after chunking multi-place row buffers by `max_allocation`
    /// (maximum of any 1-place slice of a chunkable row buffer, per-place
    /// operand carries, and unchunkable pass buffers `merged.experts` /
    /// `merged.table`).
    pub group_largest_allocation: crate::planning::ByPass<u64>,
    /// Elastic prefill workspace arena bytes (`prefill_arena_bytes`) allocated
    /// as a single `NativeExecutionArena` when a prompt group of `pass` places
    /// opens (`BoundTargetGraphs::prefill_arena`).
    pub prefill_arena: crate::planning::ByPass<u64>,
    /// Accumulated launch census and deduplicated kernel set recorded by
    /// `SizingDraft` during assessment (empty when certified via `NativeGraphLayout`).
    pub census: TargetFamilySizingCensus,
    /// Shared `Mutex<FamilyLayouts<SizingOutline>>` cache so subsequent
    /// certifications of the same target (resident form, smaller scratch
    /// windows, different pass sizes) reuse all invariant entry, per-layer,
    /// and block-shape layouts.
    cache: Arc<dyn Any + Send + Sync>,
}

impl CheckedTargetFamily {
    fn clone_checked(&self) -> Self {
        Self {
            resources: CheckedGraphResources {
                storage: self.resources.storage,
                binding_constant_bytes: self.resources.binding_constant_bytes,
                binding_constant_allocations: self.resources.binding_constant_allocations.clone(),
                graphs: self.resources.graphs.clone(),
                host_heap: self.resources.host_heap,
            },
            sealed: self.sealed,
            upload_regions: self.upload_regions.clone(),
            graphs: self.graphs.clone(),
            group_demand: self.group_demand.clone(),
            group_largest_allocation: self.group_largest_allocation.clone(),
            prefill_arena: self.prefill_arena.clone(),
            census: self.census.clone(),
            cache: Arc::clone(&self.cache),
        }
    }

    /// Opaque handle to the shared target-family layout cache, passed back to
    /// [`Self::certify_with_cache`] across `bank`, `resident`, `WindowedBankForm`,
    /// and `at_pass` certifications.
    pub(crate) fn cache_handle(&self) -> Arc<dyn Any + Send + Sync> {
        Arc::clone(&self.cache)
    }

    /// Certify a target family reusing an existing layout cache from another
    /// holding/pass (or plain/drafted variant) of the same target (falling back
    /// to a fresh cache if the scope differs).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn certify_with_cache(
        cache: &Arc<dyn Any + Send + Sync>,
        backend: BackendName,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        state: &StateResourcePlan,
        plan: &TargetProgramPlan,
        limits: ResourceLimits,
        pass: PassLaunches,
    ) -> Result<CheckedTargetFamily, GraphError> {
        if matches!(
            geometry.residual,
            magnitude_family_contracts::ResidualForm::BlockAttention { .. }
        ) {
            return checked_block_attn_res_family(backend, load, geometry, state, plan, limits, pass);
        }
        let outline = FamilyOutline::of(backend, load, geometry, state, plan, limits)?;
        let mutex = cache
            .as_ref()
            .downcast_ref::<Mutex<FamilyLayouts<SizingOutline>>>()
            .expect("invariant violated: target cache handle is not FamilyLayouts<SizingOutline>");
        let mut guard = mutex.lock().expect("target family layout cache mutex poisoned");
        if guard.matches_scope(backend, load, &outline, plan) {
            guard.ensure_entries(backend, load, geometry, &outline)?;
            guard.certify_checked(outline, load, geometry, state, plan, limits, pass, Arc::clone(cache))
        } else {
            drop(guard);
            let layouts = FamilyLayouts::<SizingOutline>::of_entries(backend, load, geometry, plan, &outline)?;
            let fresh = Arc::new(Mutex::new(layouts));
            let fresh_handle: Arc<dyn Any + Send + Sync> = fresh.clone();
            let mut guard = fresh.lock().expect("target family layout cache mutex poisoned");
            guard.certify_checked(outline, load, geometry, state, plan, limits, pass, fresh_handle)
        }
    }

    /// Certify a target family and its undrafted counterpart reusing an
    /// existing layout cache from another holding/pass or plain variant of the
    /// same target (falling back to a fresh cache if the scope differs).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn certify_and_undrafted_with_cache(
        cache: &Arc<dyn Any + Send + Sync>,
        backend: BackendName,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        state: &StateResourcePlan,
        plan: &TargetProgramPlan,
        limits: ResourceLimits,
        pass: PassLaunches,
    ) -> Result<[CheckedTargetFamily; 2], GraphError> {
        let outline = FamilyOutline::of(backend, load, geometry, state, plan, limits)?;
        let mutex = cache
            .as_ref()
            .downcast_ref::<Mutex<FamilyLayouts<SizingOutline>>>()
            .expect("invariant violated: target cache handle is not FamilyLayouts<SizingOutline>");
        let mut guard = mutex.lock().expect("target family layout cache mutex poisoned");
        if guard.matches_scope(backend, load, &outline, plan) {
            guard.ensure_entries(backend, load, geometry, &outline)?;
            guard.certify_checked_pair(outline, load, geometry, state, plan, limits, pass, Arc::clone(cache))
        } else {
            drop(guard);
            let layouts = FamilyLayouts::<SizingOutline>::of_entries(backend, load, geometry, plan, &outline)?;
            let fresh = Arc::new(Mutex::new(layouts));
            let fresh_handle: Arc<dyn Any + Send + Sync> = fresh.clone();
            let mut guard = fresh.lock().expect("target family layout cache mutex poisoned");
            guard.certify_checked_pair(outline, load, geometry, state, plan, limits, pass, fresh_handle)
        }
    }
}

pub(super) struct TargetFamilyCertificate<L = NativeGraphLayout> {
    pub(super) outline: FamilyOutline,
    /// How each block is served (`block_served`).
    pub(super) served: Vec<BlockServed>,
    /// What its prompt groups' buffers span.
    pub(super) group: GroupRows,
    pub(super) resources: CheckedGraphResources,
    /// What the family's decode and largest launches replay
    /// (`seismic::NativeGraphFamily::graphs`), bounded from the layouts the
    /// plans seal into.
    pub(super) graphs: LaunchGraphs,
    /// The graphs a load seals into these layouts, and their host heap.
    pub(super) sealed: PlannedSealedGraphs,
    /// The upload regions of a workspace slot: one for each graph run that
    /// writes input one step queues on it before any completes, each
    /// holding that run's input until it completes. The embedding entry's,
    /// the per-layer entry's of a per-layer model, each the largest input
    /// its layouts place, the launch's controls, which its blocks bind
    /// (`LaunchControlLayout`), and each block's (`block_upload_regions`).
    pub(super) upload_regions: Vec<u64>,
    pub(super) entries: BTreeMap<EntryTokens, L>,
    /// The per-layer entry graph's layout, of a per-layer entry.
    pub(super) per_layer: Option<L>,
    /// Per block, its certified graphs by topology (`class_topology`).
    pub(super) blocks: Vec<BTreeMap<Topology, CertifiedBlockGraph<L>>>,
    /// Per tapped block, its untapped graphs' (`FamilyOutline::untapped`):
    /// its undrafted shape's, as a load without the drafter certifies them;
    /// none for a block that taps nothing.
    pub(super) untapped: Vec<BTreeMap<Topology, CertifiedBlockGraph<L>>>,
    /// Per block, the class axes each `(RowForm, RunStage)` actually reads,
    /// derived once at certification.
    pub(super) stage_axes: StageAxes,
    /// The passes a group runs, settled by `execution_plan` and bounded by `chain_capacity`.
    pub(super) passes: Passes,
    /// Largest 1-place prefill block workspace (`rows > VERIFY_ROWS`,
    /// `OnceStage::Fill`, or 1-place `OnceStage::Pass`). Allocated elastically
    /// in `BoundTargetGraphs::prefill_arena` whenever exceeding the decode-only
    /// startup floor workspace (`resources.storage.workspace`).
    pub(super) prefill_floor_workspace: u64,
    /// Multi-launch `OnceStage::Pass` workspace bytes (`pass_rows > passes.region`),
    /// keyed by `pass_rows`. Shares the same elastic `BoundTargetGraphs::prefill_arena`.
    pub(super) pass_workspaces: BTreeMap<u64, u64>,
}

/// Unified elastic prefill workspace arena bytes required for a prompt group of
/// `places` places beyond the decode-only startup floor workspace
/// (`floor_workspace`), covering both 1-place prefill (`rows > VERIFY_ROWS`,
/// `Fill`, 1-place `Pass`) and multi-launch `OnceStage::Pass` graphs up to
/// `places`. Returns `0` when every prefill graph up to `places` fits in the
/// decode floor arena.
pub(super) fn prefill_arena_bytes(
    floor_workspace: u64,
    prefill_floor_workspace: u64,
    passes: Passes,
    pass_workspaces: &BTreeMap<u64, u64>,
    places: usize,
) -> u64 {
    prefill_arena_bytes_for(
        floor_workspace,
        prefill_floor_workspace,
        &BTreeMap::new(),
        passes,
        pass_workspaces,
        places,
        None,
    )
}

/// Row-bucketed variant of [`prefill_arena_bytes`]: when `places == 1` and
/// `max_rows` is `Some(rows)` with a populated `prefill_workspaces` table
/// (keyed by sealed prefill row bucket, with key `0` holding row-independent
/// 1-place `OnceStage::Fill` / `OnceStage::Pass` workspaces), sizes the
/// elastic prefill arena to the smallest sealed prefill row bucket `>= rows`
/// (covering every smaller bucket and key `0`) instead of allocating the
/// worst-case `max_launch_rows` workspace for a short 20–62 token turn.
///
/// For `places >= 2`, `max_rows == None`, or rows beyond the largest sealed
/// bucket, preserves exact worst-case `prefill_floor_workspace` /
/// `pass_workspaces` sizing.
pub(super) fn prefill_arena_bytes_for(
    floor_workspace: u64,
    prefill_floor_workspace: u64,
    prefill_workspaces: &BTreeMap<u64, u64>,
    passes: Passes,
    pass_workspaces: &BTreeMap<u64, u64>,
    places: usize,
    max_rows: Option<u64>,
) -> u64 {
    if places == 0 {
        return 0;
    }
    let mut needed = if places == 1 {
        match max_rows {
            Some(rows) if !prefill_workspaces.is_empty() => {
                match prefill_workspaces.range(rows..).next().map(|(&bucket, _)| bucket) {
                    Some(bucket) => prefill_workspaces
                        .range(..=bucket)
                        .map(|(_, &ws)| ws)
                        .max()
                        .unwrap_or(0),
                    None => prefill_floor_workspace,
                }
            }
            _ => prefill_floor_workspace,
        }
    } else {
        prefill_floor_workspace
    };
    if places >= 2 {
        let max_rows = passes.of_chain(places);
        let max_pass_ws = pass_workspaces
            .range(..=max_rows)
            .map(|(_, &ws)| ws)
            .max()
            .unwrap_or(0);
        needed = needed.max(max_pass_ws);
    }
    if needed > floor_workspace {
        needed
    } else {
        0
    }
}

#[cfg(test)]
mod prefill_arena_bucket_tests {
    use super::*;

    /// Issue #413 (Bug B2): 1-place short prompts (e.g. 20 or 62 tokens) must
    /// size the elastic `prefill_arena` to their ceiling sealed row bucket
    /// (plus key `0` row-independent `OnceStage` workspace) rather than
    /// allocating the worst-case 2048-row `prefill_floor_workspace` (554 MB),
    /// while `places >= 2` and `max_rows == None` preserve worst-case sizing.
    #[test]
    fn prefill_arena_bytes_for_buckets_short_single_place_prompts_and_preserves_worst_case() {
        const MIB: u64 = 1 << 20;
        let floor_ws = 24 * MIB;
        let prefill_floor_ws = 554 * MIB;
        let mut prefill_ws = BTreeMap::new();
        prefill_ws.insert(0, 16 * MIB); // 1-place Fill / Pass fits in floor_ws
        prefill_ws.insert(32, 20 * MIB); // <= floor_ws -> 0 extra arena!
        prefill_ws.insert(64, 48 * MIB); // 48 MiB instead of 554 MiB
        prefill_ws.insert(512, 180 * MIB);
        prefill_ws.insert(2048, 554 * MIB);
        let mut pass_ws = BTreeMap::new();
        pass_ws.insert(4096, 700 * MIB);
        let passes = Passes { region: 2048, launches: 2 };

        // 20-token prompt -> bucket 32 (20 MiB <= 24 MiB floor) -> 0 bytes!
        assert_eq!(
            prefill_arena_bytes_for(floor_ws, prefill_floor_ws, &prefill_ws, passes, &pass_ws, 1, Some(20)),
            0
        );
        // 62-token prompt -> bucket 64 -> 48 MiB (not 554 MiB!).
        assert_eq!(
            prefill_arena_bytes_for(floor_ws, prefill_floor_ws, &prefill_ws, passes, &pass_ws, 1, Some(62)),
            48 * MIB
        );
        // 715-token prompt -> bucket 2048 -> 554 MiB (transparent upgrade).
        assert_eq!(
            prefill_arena_bytes_for(floor_ws, prefill_floor_ws, &prefill_ws, passes, &pass_ws, 1, Some(715)),
            554 * MIB
        );
        // `max_rows = None` (worst-case certification) -> 554 MiB unchanged.
        assert_eq!(
            prefill_arena_bytes_for(floor_ws, prefill_floor_ws, &prefill_ws, passes, &pass_ws, 1, None),
            554 * MIB
        );
        // `places >= 2` -> full worst-case `prefill_floor_ws.max(pass_ws)` unchanged.
        assert_eq!(
            prefill_arena_bytes_for(floor_ws, prefill_floor_ws, &prefill_ws, passes, &pass_ws, 2, Some(20)),
            700 * MIB
        );
        // Row-independent key `0` (e.g. large 1-place `OnceStage::Pass`) is always covered.
        prefill_ws.insert(0, 64 * MIB);
        assert_eq!(
            prefill_arena_bytes_for(floor_ws, prefill_floor_ws, &prefill_ws, passes, &pass_ws, 1, Some(20)),
            64 * MIB
        );
    }
}

/// What every class of one block's row regime prepares to: one topology.
#[derive(Clone)]
pub(super) struct CertifiedBlockGraph<L = NativeGraphLayout> {
    /// The layout its plans seal into.
    pub(super) layout: L,
    /// The host heap of the vectors each of its prepared graphs owns
    /// (`owned_vectors_heap`). Every weight, constant and state port is a
    /// port of the graph, and the layout holds its classes to its ports,
    /// so the template's lengths are each class's.
    pub(super) owned: HostHeap,
    /// The class axes this stage actually reads (`probe_block_axes`).
    pub(super) axes: ClassAxes,
}

pub(super) fn certify_target_family<L: Certified + Send + Sync>(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &Decoder,
    state: &StateResourcePlan,
    plan: &TargetProgramPlan,
    limits: ResourceLimits,
    pass: PassLaunches,
) -> Result<TargetFamilyCertificate<L>, GraphError> {
    let outline = FamilyOutline::of(backend, load, geometry, state, plan, limits)?;
    FamilyLayouts::of_entries(backend, load, geometry, plan, &outline)?
        .certify(outline, load, geometry, state, plan, limits, pass)
}

/// The family of `plan`, and the family of the same target without its
/// drafter's writes (`FamilyOutline::undrafted`), what a load of the target
/// alone seals: from one certification of the layouts they share, each
/// family's composition, bindings, upload regions, census and floor extents
/// its own. A plan that drafts with nothing has one family, twice.
pub(super) fn certify_target_and_undrafted<L: Certified + Send + Sync>(
    backend: BackendName,
    load: &ModelLoadPlan,
    geometry: &Decoder,
    state: &StateResourcePlan,
    plan: &TargetProgramPlan,
    limits: ResourceLimits,
    pass: PassLaunches,
) -> Result<[TargetFamilyCertificate<L>; 2], GraphError> {
    let outline = FamilyOutline::of(backend, load, geometry, state, plan, limits)?;
    let undrafted = outline.undrafted();
    let mut layouts = FamilyLayouts::of_entries(backend, load, geometry, plan, &outline)?;
    Ok([
        layouts.certify(outline, load, geometry, state, plan, limits, pass)?,
        layouts.certify(undrafted, load, geometry, state, plan, limits, pass)?,
    ])
}

/// What a certified graph adds to its family's resources: its storage and
/// constants as a template certified at its rows' classes, or as the one
/// class of a block's pass or fill.
#[derive(Clone)]
enum Included {
    PerRow(Vec<(u64, Vec<GraphConstant>)>),
    Once(Vec<GraphConstant>),
}

/// One block shape's certified graphs by topology, with what each adds to
/// its family's resources.
type ShapeLayouts<L> = BTreeMap<Topology, (CertifiedBlockGraph<L>, Included)>;

#[derive(Clone, Debug, PartialEq, Eq)]
struct PerLayerWeightKey {
    resident: seismic::Element,
    shape: Vec<u64>,
    scale_extent: u64,
    bound: u64,
}

impl PerLayerWeightKey {
    fn of(load: &ModelLoadPlan, kind: WeightKind) -> Option<Self> {
        load.weight_by_role(WeightRole {
            scope: WeightScope::Target,
            kind,
        })
        .map(|weight| Self {
            resident: weight.resident,
            shape: weight.shape.clone(),
            scale_extent: weight.scale_extent(),
            bound: weight.bound,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct PerLayerScope {
    binding: crate::PerLayerEntryBinding,
    projection: Option<PerLayerWeightKey>,
    norm: Option<PerLayerWeightKey>,
}

impl PerLayerScope {
    fn of(load: &ModelLoadPlan, plan: &TargetProgramPlan) -> Option<Self> {
        plan.per_layer().map(|binding| Self {
            binding,
            projection: PerLayerWeightKey::of(load, WeightKind::PerLayerModelProjection),
            norm: PerLayerWeightKey::of(load, WeightKind::PerLayerProjectionNorm),
        })
    }
}

/// Invariant scope over which cached entry and block layouts in
/// `FamilyLayouts` are valid.
#[derive(Clone, Debug, PartialEq, Eq)]
struct LayoutsScope {
    backend: BackendName,
    row_classes: Vec<u64>,
    max_slots: u64,
    max_segments: u64,
    per_layer: Option<PerLayerScope>,
}

impl LayoutsScope {
    fn of(
        backend: BackendName,
        load: &ModelLoadPlan,
        outline: &FamilyOutline,
        plan: &TargetProgramPlan,
    ) -> Self {
        Self {
            backend,
            row_classes: outline.row_classes.clone(),
            max_slots: outline.max_slots,
            max_segments: outline.max_segments,
            per_layer: PerLayerScope::of(load, plan),
        }
    }
}

/// Entry-graph properties that depend on the load plan (`fronts`, token-row
/// copies, and embedding table shape/elements/holding). When only this scope
/// changes (e.g., plain -> drafted or banked -> resident), `entries` is
/// re-certified while `per_layer`, `launches`, `groups`, and `once_layouts`
/// remain valid.
#[derive(Clone, Debug, PartialEq, Eq)]
struct EntryScope {
    copies_token_rows: bool,
    notifies_selection: bool,
    keeps_token_rows: bool,
    fronts: bool,
    target_table: Option<(
        Vec<u64>,
        seismic::Element,
        seismic::Element,
        crate::planning::Holding,
        Option<Vec<u64>>,
    )>,
}

impl EntryScope {
    fn of(load: &ModelLoadPlan) -> Self {
        let target_table = load
            .weight_by_role(WeightRole {
                scope: WeightScope::Target,
                kind: WeightKind::Embedding,
            })
            .map(|weight| {
                (
                    weight.shape.clone(),
                    weight.source,
                    weight.resident,
                    weight.holding,
                    weight.scale.as_ref().map(|s| s.resident_shape()),
                )
            });
        Self {
            copies_token_rows: load.copies_token_rows(),
            notifies_selection: load.notifies_selection(),
            keeps_token_rows: load.keeps_token_rows(),
            fronts: load.fronts_target(),
            target_table,
        }
    }
}

/// A shape's group graphs at a group's passes; its block's own, or of a
/// tapped block's untapped shape (`untapped`). The shape holds how its
/// blocks are served (`BlockGraphShape::served`), which decides the stages
/// its launches' and groups' graphs are sealed in.
#[derive(Clone, PartialEq)]
struct GroupKey {
    passes: Passes,
    pass_chunk_div: u64,
    untapped: bool,
    shape: BlockGraphShape,
}

impl GroupKey {
    fn fx_hash(&self) -> u64 {
        use std::hash::Hash;
        let mut h = FxHasher::default();
        self.passes.region.hash(&mut h);
        self.passes.launches.hash(&mut h);
        self.pass_chunk_div.hash(&mut h);
        self.untapped.hash(&mut h);
        self.shape.fx_hash().hash(&mut h);
        h.finish()
    }
}

#[derive(Clone, PartialEq)]
struct OnceKey {
    stage: OnceStage,
    rows: u64,
    streams: bool,
    pass_chunk_div: u64,
    shape: OnceGraphShape,
}

impl OnceKey {
    fn fx_hash(&self) -> u64 {
        use std::hash::Hash;
        let mut h = FxHasher::default();
        std::mem::discriminant(&self.stage).hash(&mut h);
        self.rows.hash(&mut h);
        self.streams.hash(&mut h);
        self.pass_chunk_div.hash(&mut h);
        self.shape.fx_hash().hash(&mut h);
        h.finish()
    }
}

/// The layouts a target's families seal into, each certified once: the
/// entries', and each block shape's (`BlockGraphShape`, which decides
/// every graph a block prepares, the sealer sharing one plan between the
/// blocks of a shape): the launches' own, and its group's at the passes
/// the group runs. The families of one target differ only in which shape
/// each block is of, so each reads its blocks' layouts here.
struct FamilyLayouts<L> {
    scope: LayoutsScope,
    entry_scope: EntryScope,
    entry_generation: u64,
    entries: BTreeMap<EntryTokens, L>,
    per_layer: Option<L>,
    empty_layouts: Arc<ShapeLayouts<L>>,
    /// A shape's launch graphs, keyed by the shape, which holds the stages
    /// they are sealed in (`BlockGraphShape::served`).
    launches: Vec<(BlockGraphShape, Arc<ShapeLayouts<L>>)>,
    launch_index: FxHashMap<u64, Vec<usize>>,
    /// A shape's group graphs at a group's passes: a block's own, its
    /// combines and its passes and fills; or, of a tapped block's untapped
    /// shape (`untapped == true`), its combines alone.
    groups: Vec<(GroupKey, Arc<ShapeLayouts<L>>)>,
    group_index: FxHashMap<u64, Vec<usize>>,
    /// Cached `OnceStage::Pass` and `OnceStage::Fill` layouts keyed by
    /// feed-forward-only [`OnceKey`], shared across blocks with identical routed sublayers.
    once_layouts: Vec<(OnceKey, CertifiedBlockGraph<L>, Vec<GraphConstant>)>,
    once_index: FxHashMap<u64, Vec<usize>>,
    /// Cached deduplicated kernel sets keyed by
    /// `(entry_generation, sorted_launch_ids, sorted_group_ids)` so repeat
    /// `certify_checked` calls clone the pre-built `HashSet` with zero SipHash
    /// hashing of `KernelRequest`s.
    cached_kernels: FxHashMap<(u64, Vec<usize>, Vec<usize>), HashSet<seismic::KernelRequest>>,
}

/// Core outputs of certifying one family outline against `FamilyLayouts`,
/// before expanding per-block layout maps (only needed by `TargetFamilyCertificate`).
struct CertifiedCore<L> {
    outline: FamilyOutline,
    served: Vec<BlockServed>,
    group: GroupRows,
    resources: CheckedGraphResources,
    graphs: LaunchGraphs,
    sealed: PlannedSealedGraphs,
    upload_regions: Vec<u64>,
    passes: Passes,
    prefill_floor_workspace: u64,
    pass_workspaces: BTreeMap<u64, u64>,
    /// `(block_index, launch_id, group_id, launches, groups)` per distinct block shape.
    distinct_blocks: Vec<(usize, usize, Option<usize>, Arc<ShapeLayouts<L>>, Arc<ShapeLayouts<L>>)>,
    distinct_untapped: Vec<(usize, Arc<ShapeLayouts<L>>, Arc<ShapeLayouts<L>>)>,
    untapped_holders: Vec<Option<Holder>>,
    stage_axes: StageAxes,
}

/// Run `work` for each item in `items` across the persistent assessment pool,
/// returning results (or the first error in input order) in exact input order.
fn run_in_parallel<T: Send + Sync, R: Send, E: Send>(
    items: Vec<T>,
    work: impl Fn(&T) -> Result<R, E> + Sync,
) -> Result<Vec<R>, E> {
    crate::assessment::pool::par_for_results(&items, work)
}

/// Shared read-only inputs for certifying a single family outline against
/// `FamilyLayouts`.
struct CertifyContext<'a> {
    outline: &'a FamilyOutline,
    load: &'a ModelLoadPlan,
    geometry: &'a Decoder,
    state: &'a StateResourcePlan,
    plan: &'a TargetProgramPlan,
    regimes: &'a [Vec<u64>],
}

struct RunTask {
    slot_idx: usize,
    block_index: usize,
    of_untapped: bool,
    rows: Vec<u64>,
    listed: bool,
    scored: bool,
    stage: RunStage,
    largest: u64,
    is_attention: bool,
}

struct MissingGroup {
    index: usize,
    of_untapped: bool,
    key_hash: u64,
    key: GroupKey,
}

type BlockMetaMap = FxHashMap<(usize, bool), BlockGraphShape>;

struct ResolvedFamilyIds {
    distinct_blocks: Vec<usize>,
    distinct_untapped: Vec<usize>,
    untapped_holders: Vec<Option<Holder>>,
    block_launch_ids: FxHashMap<usize, usize>,
    untapped_launch_ids: FxHashMap<usize, usize>,
    block_group_ids: FxHashMap<usize, Option<usize>>,
    untapped_group_ids: FxHashMap<usize, Option<usize>>,
}

/// A block's pass and fill, of the one class of `rows` rows; a fill reads
/// no rows.
fn certify_once_block<L: Certified>(
    ctx: &CertifyContext<'_>,
    index: usize,
    stage: OnceStage,
    rows: u64,
) -> Result<(L, Vec<GraphConstant>, HostHeap), GraphError> {
    let slot = ctx.plan.blocks()[index];
    let staged = once_class(rows, stage);
    let base_inputs = BlockGraphInputs::of_class(
        ctx.load,
        ctx.geometry,
        ctx.state,
        index,
        staged,
        rows,
        ctx.outline.carries[index],
        ctx.outline.served(index),
    );
    let (layout, per_row, owned) = certify_block_group::<L>(
        ctx.outline.backend,
        slot,
        None,
        &base_inputs,
        &[staged],
    )
    .map_err(|error| error.context(format!("target block {index}'s {stage:?}")))?;
    let constants = per_row.into_iter().flat_map(|(_, c)| c).collect();
    Ok((layout, constants, owned))
}

fn certify_run_task<L: Certified>(
    ctx: &CertifyContext<'_>,
    task: &RunTask,
    prefill_listings: &[BlockListings],
    pass_rows: u64,
) -> Result<(usize, Topology, CertifiedBlockGraph<L>, Included), GraphError> {
    let index = task.block_index;
    let slot = ctx.plan.blocks()[index];
    let paired = paired_block(&ctx.geometry.blocks[index]).map_err(|error| error.to_string())?;
    let keeps = paired.keeps();
    let regime_rows = &task.rows;
    let empty_listings = BlockListings::default();
    let listings = if task.listed {
        &prefill_listings[task.slot_idx]
    } else {
        &empty_listings
    };
    let tap = ctx
        .outline
        .tap_width
        .map(|width| (width, ctx.outline.tapped[index].positions()))
        .filter(|(_, positions)| !task.of_untapped && positions.any());
    let base_listed = listings.tiles.first().copied().unwrap_or(0);
    let drafted = (
        (task.largest, 1, 1, base_listed, u64::from(task.scored)),
        Stage::Run(task.stage),
    );
    let base_inputs = BlockGraphInputs {
        residual: !task.of_untapped && ctx.outline.exports_residual(index),
        ..BlockGraphInputs::of_class(
            ctx.load,
            ctx.geometry,
            ctx.state,
            index,
            drafted,
            pass_rows,
            ctx.outline.carries[index],
            ctx.outline.served(index),
        )
    };
    let axes = probe_block_axes(
        ctx.outline.backend,
        slot,
        tap,
        &base_inputs,
        keeps,
        ctx.outline.max_slots,
        ctx.outline.max_segments,
        task.listed,
    )
    .map_err(|error| error.context(format!("target block {index}")))?;
    let concrete = run_task_classes(
        keeps,
        regime_rows,
        ctx.outline.max_slots,
        ctx.outline.max_segments,
        listings,
        task.listed,
        task.scored,
        task.stage,
        axes,
    );
    let (layout, per_row, owned) = certify_block_group::<L>(
        ctx.outline.backend,
        slot,
        tap,
        &base_inputs,
        &concrete,
    )
    .map_err(|error| error.context(format!("target block {index}")))?;
    Ok((
        task.slot_idx,
        ctx.outline.block_topology(index, drafted),
        CertifiedBlockGraph { layout, owned, axes },
        Included::PerRow(per_row),
    ))
}

/// The run graphs of `entries`' shapes (each a block and whether of its
/// untapped shape) to certify, in each stage its form seals
/// (`ServedForm::sealed_stages`): the group's (`RunStage::Combine`) where
/// `group`, else the launches'.
fn collect_run_tasks(
    ctx: &CertifyContext<'_>,
    entries: &[(usize, bool)],
    group: bool,
) -> Result<(Vec<BlockListings>, Vec<RunTask>), GraphError> {
    let has_prefill = !crate::operators::attention::graph::decodes(ctx.outline.largest_rows);
    let mut prefill_listings: Vec<BlockListings> = Vec::with_capacity(entries.len());
    let mut tasks: Vec<RunTask> = Vec::new();
    for (slot_idx, &(index, of_untapped)) in entries.iter().enumerate() {
        let slot = ctx.plan.blocks()[index];
        let served = ctx.outline.served(index);
        let listings = if has_prefill {
            block_listings(ctx.state, ctx.outline.backend, slot, index, ctx.outline.largest_rows)?
        } else {
            BlockListings::default()
        };
        let scores = slot_scores(slot);
        let is_attention = matches!(slot.mixer(), crate::MixerProgramSlot::Attention(_));
        for regime_rows in ctx.regimes {
            let largest = *regime_rows.last().expect("a regime holds a row class");
            let is_decode = crate::operators::attention::graph::decodes(largest);
            let stages = served.sealed_stages(largest);
            let has_stage = stages.iter().any(|&stage| (stage == RunStage::Combine) == group);
            if !has_stage {
                continue;
            }
            let topologies = [(false, false), (true, false)]
                .into_iter()
                .chain(scores.then_some((false, true)))
                .chain(scores.then_some((true, true)));
            for (listed, scored) in topologies {
                if listed && (is_decode || listings.tiles.is_empty()) {
                    continue;
                }
                for &stage in stages.iter().filter(|&&stage| (stage == RunStage::Combine) == group) {
                    let mut by_tile: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
                    for &rows in regime_rows {
                        let tag = ctx.outline.tile_tag(index, rows, scored, Stage::Run(stage));
                        by_tile.entry(tag).or_default().push(rows);
                    }
                    for rows in by_tile.into_values() {
                        let largest = *rows.last().expect("a tiled regime holds a row class");
                        tasks.push(RunTask {
                            slot_idx,
                            block_index: index,
                            of_untapped,
                            rows,
                            listed,
                            scored,
                            stage,
                            largest,
                            is_attention,
                        });
                    }
                }
            }
        }
        prefill_listings.push(listings);
    }
    // Schedule heaviest tasks first (Attention, listed, largest rows)
    // to minimize tail latency under work-stealing.
    tasks.sort_unstable_by_key(|t| (
        !t.is_attention,
        !t.listed,
        std::cmp::Reverse(t.largest),
        t.slot_idx,
    ));
    Ok((prefill_listings, tasks))
}

impl<L: Certified + Send + Sync> FamilyLayouts<L> {
    /// The entry graphs' layouts, the same in every family of the target.
    fn of_entries(
        backend: BackendName,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        plan: &TargetProgramPlan,
        outline: &FamilyOutline,
    ) -> Result<Self, GraphError> {
        let FamilyOutline { ref row_classes, .. } = *outline;
        let entries = [EntryTokens::Uploaded, EntryTokens::Selected]
            .into_iter()
            .map(|source| Ok((source, certify_entry(backend, load, geometry, source, row_classes)?)))
            .collect::<Result<BTreeMap<_, _>, GraphError>>()?;
        let per_layer = match (plan.per_layer(), &geometry.entry.per_layer) {
            (None, None) => None,
            (Some(binding), Some(entry)) => {
                let checked = CheckedPerLayerEntryEntries::new(binding);
                let (topology, numbers) = split_entry(&binding, entry);
                let topology = crate::programs::graph::facts::constant_reals(topology);
                let numbers = crate::programs::graph::facts::constant(numbers);
                let projection = target_view(load, WeightKind::PerLayerModelProjection)?;
                let norm = target_view(load, WeightKind::PerLayerProjectionNorm)?;
                let (layout, _) = L::certify_group(backend, row_classes, |mut graph, rows| {
                    per_layer_entry(
                        &mut graph,
                        checked.entries(),
                        &topology,
                        &numbers,
                        &projection,
                        &norm,
                        &seismic::Dim::from(rows),
                    )?;
                    Ok((graph, ()))
                })
                .map_err(|error| error.context("per-layer entry graph"))?;
                Some(layout)
            }
            _ => return Err("the per-layer entry's binding and geometry disagree".into()),
        };
        let scope = LayoutsScope::of(backend, load, outline, plan);
        let entry_scope = EntryScope::of(load);
        Ok(Self {
            scope,
            entry_scope,
            entry_generation: 0,
            entries,
            per_layer,
            empty_layouts: Arc::new(ShapeLayouts::new()),
            launches: Vec::new(),
            launch_index: fx_map(),
            groups: Vec::new(),
            group_index: fx_map(),
            once_layouts: Vec::new(),
            once_index: fx_map(),
            cached_kernels: fx_map(),
        })
    }

    fn find_launch(&self, hash: u64, key: &BlockGraphShape) -> Option<usize> {
        self.launch_index
            .get(&hash)
            .and_then(|bucket| bucket.iter().copied().find(|&id| self.launches[id].0 == *key))
    }

    fn insert_launch(&mut self, hash: u64, key: BlockGraphShape, value: Arc<ShapeLayouts<L>>) -> usize {
        let id = self.launches.len();
        self.launches.push((key, value));
        self.launch_index.entry(hash).or_default().push(id);
        id
    }

    fn find_group(&self, hash: u64, key: &GroupKey) -> Option<usize> {
        self.group_index
            .get(&hash)
            .and_then(|bucket| bucket.iter().copied().find(|&id| self.groups[id].0 == *key))
    }

    fn insert_group(&mut self, hash: u64, key: GroupKey, value: Arc<ShapeLayouts<L>>) -> usize {
        let id = self.groups.len();
        self.groups.push((key, value));
        self.group_index.entry(hash).or_default().push(id);
        id
    }

    fn find_once(&self, hash: u64, key: &OnceKey) -> Option<usize> {
        self.once_index
            .get(&hash)
            .and_then(|bucket| bucket.iter().copied().find(|&id| self.once_layouts[id].0 == *key))
    }

    fn insert_once(
        &mut self,
        hash: u64,
        key: OnceKey,
        graph: CertifiedBlockGraph<L>,
        constants: Vec<GraphConstant>,
    ) -> usize {
        let id = self.once_layouts.len();
        self.once_layouts.push((key, graph, constants));
        self.once_index.entry(hash).or_default().push(id);
        id
    }

    fn matches_scope(
        &self,
        backend: BackendName,
        load: &ModelLoadPlan,
        outline: &FamilyOutline,
        plan: &TargetProgramPlan,
    ) -> bool {
        self.scope.backend == backend
            && self.scope.row_classes == outline.row_classes
            && self.scope.max_slots == outline.max_slots
            && self.scope.max_segments == outline.max_segments
            && self.scope.per_layer == PerLayerScope::of(load, plan)
    }

    fn ensure_entries(
        &mut self,
        backend: BackendName,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        outline: &FamilyOutline,
    ) -> Result<(), GraphError> {
        let entry_scope = EntryScope::of(load);
        if self.entry_scope != entry_scope {
            let FamilyOutline { ref row_classes, .. } = *outline;
            self.entries = [EntryTokens::Uploaded, EntryTokens::Selected]
                .into_iter()
                .map(|source| Ok((source, certify_entry(backend, load, geometry, source, row_classes)?)))
                .collect::<Result<BTreeMap<_, _>, GraphError>>()?;
            self.entry_scope = entry_scope;
            self.entry_generation += 1;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn certify_checked_pair(
        &mut self,
        outline: FamilyOutline,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        state: &StateResourcePlan,
        plan: &TargetProgramPlan,
        limits: ResourceLimits,
        pass: PassLaunches,
        cache: Arc<dyn Any + Send + Sync>,
    ) -> Result<[CheckedTargetFamily; 2], GraphError> {
        let is_drafted = outline.tap_width.is_some() || outline.residual.is_some();
        let undrafted = is_drafted.then(|| outline.undrafted());
        let target = self.certify_checked(
            outline,
            load,
            geometry,
            state,
            plan,
            limits,
            pass,
            Arc::clone(&cache),
        )?;
        let undrafted = match undrafted {
            Some(undrafted) => self.certify_checked(
                undrafted,
                load,
                geometry,
                state,
                plan,
                limits,
                pass,
                cache,
            )?,
            None => target.clone_checked(),
        };
        Ok([target, undrafted])
    }

    /// Certify `outline` directly into a [`CheckedTargetFamily`] without
    /// cloning per-block layout maps across identical-shape blocks.
    #[allow(clippy::too_many_arguments)]
    fn certify_checked(
        &mut self,
        outline: FamilyOutline,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        state: &StateResourcePlan,
        plan: &TargetProgramPlan,
        limits: ResourceLimits,
        pass: PassLaunches,
        cache: Arc<dyn Any + Send + Sync>,
    ) -> Result<CheckedTargetFamily, GraphError> {
        let core = self.certify_core(outline, load, geometry, state, plan, limits, pass)?;
        let held_pass = crate::PassLaunches::new(
            std::num::NonZeroUsize::new(core.passes.launches()).expect("a pass covers a launch"),
        );
        let floor_workspace = core.resources.storage.workspace;
        let prefill_arena = crate::planning::ByPass::of(held_pass, |pass| {
            Ok::<_, GraphError>(prefill_arena_bytes(
                floor_workspace,
                core.prefill_floor_workspace,
                core.passes,
                &core.pass_workspaces,
                pass.get(),
            ))
        })?;
        let group_demand = crate::planning::ByPass::of(held_pass, |pass| {
            let buffers = core.group.group_demand(&core.served, pass.get())?;
            let arena = *prefill_arena.at(pass);
            buffers
                .checked_plus(crate::memory::ClaimDemand { device: arena, ..Default::default() })
                .ok_or_else(|| "group bytes overflow".to_owned())
        })?;
        let group_largest_allocation = crate::planning::ByPass::of(held_pass, |pass| {
            core.group.group_largest_allocation(&core.served, pass.get())
        })?;
        let mut census = TargetFamilySizingCensus::default();
        let mut launch_ids: Vec<usize> = Vec::with_capacity(core.distinct_blocks.len());
        let mut group_ids: Vec<usize> = Vec::with_capacity(core.distinct_blocks.len());
        for &(_, launch_id, group_id, _, _) in &core.distinct_blocks {
            launch_ids.push(launch_id);
            if let Some(gid) = group_id {
                group_ids.push(gid);
            }
        }
        launch_ids.sort_unstable();
        launch_ids.dedup();
        group_ids.sort_unstable();
        group_ids.dedup();
        let kernel_cache_key = (self.entry_generation, launch_ids, group_ids);
        if let Some(cached) = self.cached_kernels.get(&kernel_cache_key) {
            census.kernels = cached.clone();
        } else {
            let mut seen: FxHashSet<&seismic::KernelRequest> = fx_set();
            for layout in self.entries.values().chain(&self.per_layer) {
                if let Some((_, kernels, _)) = layout.sizing_census() {
                    seen.extend(kernels.iter());
                }
            }
            for &id in &kernel_cache_key.1 {
                for (graph, _) in self.launches[id].1.values() {
                    if let Some((_, kernels, _)) = graph.layout.sizing_census() {
                        seen.extend(kernels.iter());
                    }
                }
            }
            for &id in &kernel_cache_key.2 {
                for (graph, _) in self.groups[id].1.values() {
                    if let Some((_, kernels, _)) = graph.layout.sizing_census() {
                        seen.extend(kernels.iter());
                    }
                }
            }
            if !seen.is_empty() {
                let mut kernels = HashSet::with_capacity(seen.len());
                kernels.extend(seen.into_iter().cloned());
                census.kernels = kernels.clone();
                self.cached_kernels.insert(kernel_cache_key, kernels);
            }
        }
        if let Some(uploaded) = self.entries.get(&EntryTokens::Uploaded) {
            if let Some((calls, _, timelines)) = uploaded.sizing_census() {
                census.entry_calls.extend_from_slice(calls);
                census.entry_timelines += timelines;
            }
        }
        if let Some(per_layer) = &self.per_layer {
            if let Some((calls, _, timelines)) = per_layer.sizing_census() {
                census.entry_calls.extend_from_slice(calls);
                census.entry_timelines += timelines;
            }
        }
        let decode_form = RowForm::of(1);
        fn find_decode<'a, L>(
            launches: &'a ShapeLayouts<L>,
            groups: &'a ShapeLayouts<L>,
            decode_form: RowForm,
            stage: RunStage,
        ) -> Option<&'a CertifiedBlockGraph<L>> {
            let scored = (decode_form, false, true, Stage::Run(stage), 0);
            let plain = (decode_form, false, false, Stage::Run(stage), 0);
            launches
                .get(&scored)
                .or_else(|| groups.get(&scored))
                .or_else(|| launches.get(&plain))
                .or_else(|| groups.get(&plain))
                .map(|(graph, _)| graph)
        }
        let mut shape_index_by_first: FxHashMap<usize, usize> = fx_map();
        for (index, _, _, launches, groups) in &core.distinct_blocks {
            if let Some(whole) = find_decode(launches, groups, decode_form, RunStage::Whole) {
                if let Some((calls, _, timelines)) = whole.layout.sizing_census() {
                    let resident = find_decode(launches, groups, decode_form, RunStage::Resident).and_then(|res| {
                        res.layout
                            .sizing_census()
                            .map(|(c, _, t)| (c.to_vec(), t))
                    });
                    let shape_idx = census.block_shapes.len();
                    census.block_shapes.push(BlockDecodeCensus {
                        calls: calls.to_vec(),
                        timelines,
                        resident,
                    });
                    shape_index_by_first.insert(*index, shape_idx);
                }
            }
        }
        if !shape_index_by_first.is_empty() {
            census.block_map = (0..core.outline.shapes.len())
                .map(|index| shape_index_by_first[&core.outline.first_of_shape(index)])
                .collect();
        }
        Ok(CheckedTargetFamily {
            resources: core.resources,
            sealed: core.sealed,
            upload_regions: core.upload_regions,
            graphs: core.graphs,
            group_demand,
            group_largest_allocation,
            prefill_arena,
            census,
            cache,
        })
    }

    /// The family of `outline`, its blocks' layouts certified where no
    /// family certified their shape's.
    #[allow(clippy::too_many_arguments)]
    fn certify(
        &mut self,
        outline: FamilyOutline,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        state: &StateResourcePlan,
        plan: &TargetProgramPlan,
        limits: ResourceLimits,
        pass: PassLaunches,
    ) -> Result<TargetFamilyCertificate<L>, GraphError> {
        let core = self.certify_core(outline, load, geometry, state, plan, limits, pass)?;
        let block_count = core.outline.shapes.len();
        let mut blocks = vec![BTreeMap::new(); block_count];
        for (index, _, _, launches, groups) in &core.distinct_blocks {
            let map = launches
                .iter()
                .chain(groups.iter())
                .map(|(&topology, (graph, _))| (topology, graph.clone()))
                .collect::<BTreeMap<_, _>>();
            blocks[*index] = map;
        }
        for index in 0..block_count {
            let first = core.outline.first_of_shape(index);
            if first != index {
                blocks[index] = blocks[first].clone();
            }
        }
        let mut untapped_held = vec![BTreeMap::new(); block_count];
        for (index, launches, groups) in &core.distinct_untapped {
            untapped_held[*index] = launches
                .iter()
                .chain(groups.iter())
                .map(|(&topology, (graph, _))| (topology, graph.clone()))
                .collect::<BTreeMap<_, _>>();
        }
        let untapped = core
            .untapped_holders
            .iter()
            .map(|holder| match holder {
                None => BTreeMap::new(),
                Some(Holder::Block(block)) => blocks[*block].clone(),
                Some(Holder::Untapped(first)) => untapped_held[*first].clone(),
            })
            .collect::<Vec<_>>();
        Ok(TargetFamilyCertificate {
            outline: core.outline,
            served: core.served,
            group: core.group,
            resources: core.resources,
            graphs: core.graphs,
            sealed: core.sealed,
            upload_regions: core.upload_regions,
            entries: self.entries.clone(),
            per_layer: self.per_layer.clone(),
            blocks,
            untapped,
            stage_axes: core.stage_axes,
            passes: core.passes,
            prefill_floor_workspace: core.prefill_floor_workspace,
            pass_workspaces: core.pass_workspaces,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn certify_core(
        &mut self,
        outline: FamilyOutline,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        state: &StateResourcePlan,
        plan: &TargetProgramPlan,
        limits: ResourceLimits,
        pass: PassLaunches,
    ) -> Result<CertifiedCore<L>, GraphError> {
        let block_count = geometry.blocks.len();
        let distinct_blocks = (0..block_count)
            .filter(|&index| outline.first_of_shape(index) == index)
            .collect::<Vec<_>>();
        // Precompute row regimes once for the family (identical for all blocks).
        let regimes: Vec<Vec<u64>> = {
            let mut by_form: BTreeMap<RowForm, Vec<u64>> = BTreeMap::new();
            for &rows in &outline.row_classes {
                by_form.entry(RowForm::of(rows)).or_default().push(rows);
            }
            by_form.into_values().collect()
        };
        let passes = Passes {
            region: outline.largest_rows,
            launches: pass.get().min(limits.chain_capacity.get()),
        };
        let untapped_holders = outline.all_untapped_holders();
        let distinct_untapped = (0..block_count)
            .filter(|&index| untapped_holders[index] == Some(Holder::Untapped(index)))
            .collect::<Vec<_>>();
        let shaped = distinct_blocks
            .iter()
            .map(|&index| (index, false))
            .chain(distinct_untapped.iter().map(|&index| (index, true)))
            .collect::<Vec<_>>();
        let (block_launch_ids, untapped_launch_ids, block_group_ids, untapped_group_ids) = {
            let ctx = CertifyContext {
                outline: &outline,
                load,
                geometry,
                state,
                plan,
                regimes: &regimes,
            };
            let (block_meta, block_launch_ids, untapped_launch_ids) =
                self.certify_launches(&ctx, &shaped, passes)?;
            let (block_group_ids, untapped_group_ids) =
                self.certify_groups(&ctx, &shaped, block_meta, passes)?;
            (block_launch_ids, untapped_launch_ids, block_group_ids, untapped_group_ids)
        };
        self.finish_core(
            outline,
            load,
            geometry,
            state,
            plan,
            limits,
            passes,
            ResolvedFamilyIds {
                distinct_blocks,
                distinct_untapped,
                untapped_holders,
                block_launch_ids,
                untapped_launch_ids,
                block_group_ids,
                untapped_group_ids,
            },
        )
    }

    fn certify_launches(
        &mut self,
        ctx: &CertifyContext<'_>,
        shaped: &[(usize, bool)],
        chain: Passes,
    ) -> Result<(BlockMetaMap, FxHashMap<usize, usize>, FxHashMap<usize, usize>), GraphError> {
        let mut block_meta: BlockMetaMap = fx_map();
        let mut block_launch_ids: FxHashMap<usize, usize> = fx_map();
        let mut untapped_launch_ids: FxHashMap<usize, usize> = fx_map();
        let mut pending_launch_lookups: Vec<(usize, bool, u64, BlockGraphShape)> = Vec::new();
        let mut missing_launches: Vec<(usize, bool, u64, BlockGraphShape)> = Vec::new();
        for &(index, of_untapped) in shaped {
            let key = match of_untapped {
                true => ctx
                    .outline
                    .untapped(index)
                    .expect("a distinct untapped shape is a tapped block's"),
                false => ctx.outline.shapes[index].clone(),
            };
            let key_hash = key.fx_hash();
            if let Some(id) = self.find_launch(key_hash, &key) {
                match of_untapped {
                    true => {
                        untapped_launch_ids.insert(index, id);
                    }
                    false => {
                        block_launch_ids.insert(index, id);
                    }
                }
            } else {
                if !missing_launches
                    .iter()
                    .any(|(_, _, pending_hash, pending)| *pending_hash == key_hash && *pending == key)
                {
                    missing_launches.push((index, of_untapped, key_hash, key.clone()));
                }
                pending_launch_lookups.push((index, of_untapped, key_hash, key.clone()));
            }
            block_meta.insert((index, of_untapped), key);
        }
        if !missing_launches.is_empty() {
            let launch_entries: Vec<(usize, bool)> = missing_launches
                .iter()
                .map(|&(index, of_untapped, _, _)| (index, of_untapped))
                .collect();
            let (prefill_tiles, launch_tasks) = collect_run_tasks(ctx, &launch_entries, false)?;
            let mut launch_maps: Vec<ShapeLayouts<L>> = (0..missing_launches.len())
                .map(|_| ShapeLayouts::new())
                .collect();
            if !launch_tasks.is_empty() {
                let results = run_in_parallel(launch_tasks, |task| {
                    certify_run_task::<L>(ctx, task, &prefill_tiles, chain.rows())
                })?;
                for (slot_idx, topology, graph, included) in results {
                    launch_maps[slot_idx].insert(topology, (graph, included));
                }
            }
            for ((_, _, key_hash, key), graphs) in missing_launches.into_iter().zip(launch_maps) {
                self.insert_launch(key_hash, key, Arc::new(graphs));
            }
            for (index, of_untapped, key_hash, key) in pending_launch_lookups {
                let id = self
                    .find_launch(key_hash, &key)
                    .expect("launch key was certified or cached");
                match of_untapped {
                    true => {
                        untapped_launch_ids.insert(index, id);
                    }
                    false => {
                        block_launch_ids.insert(index, id);
                    }
                }
            }
        }
        Ok((block_meta, block_launch_ids, untapped_launch_ids))
    }

    fn certify_groups(
        &mut self,
        ctx: &CertifyContext<'_>,
        shaped: &[(usize, bool)],
        mut block_meta: BlockMetaMap,
        passes: Passes,
    ) -> Result<(FxHashMap<usize, Option<usize>>, FxHashMap<usize, Option<usize>>), GraphError> {
        let mut block_group_ids: FxHashMap<usize, Option<usize>> = fx_map();
        let mut untapped_group_ids: FxHashMap<usize, Option<usize>> = fx_map();
        let mut pending_group_lookups: Vec<(usize, bool, u64, GroupKey)> = Vec::new();
        let mut missing_groups: Vec<MissingGroup> = Vec::new();
        for &(index, of_untapped) in shaped {
            let shape = block_meta
                .remove(&(index, of_untapped))
                .expect("shape metadata recorded in launch phase");
            // Non-split blocks have no `RunStage::Combine` and no `once_graphs`,
            // so their group layout map is always empty.
            if !shape.served().split {
                match of_untapped {
                    true => {
                        untapped_group_ids.insert(index, None);
                    }
                    false => {
                        block_group_ids.insert(index, None);
                    }
                }
                continue;
            }
            let key = GroupKey {
                passes,
                pass_chunk_div: ctx.load.pass_chunk_div(),
                untapped: of_untapped,
                shape,
            };
            let key_hash = key.fx_hash();
            if let Some(id) = self.find_group(key_hash, &key) {
                match of_untapped {
                    true => {
                        untapped_group_ids.insert(index, Some(id));
                    }
                    false => {
                        block_group_ids.insert(index, Some(id));
                    }
                }
            } else {
                if !missing_groups
                    .iter()
                    .any(|pending| pending.key_hash == key_hash && pending.key == key)
                {
                    missing_groups.push(MissingGroup {
                        index,
                        of_untapped,
                        key_hash,
                        key: key.clone(),
                    });
                }
                pending_group_lookups.push((index, of_untapped, key_hash, key));
            }
        }
        if !missing_groups.is_empty() {
            self.certify_missing_groups(ctx, missing_groups, passes)?;
            for (index, of_untapped, key_hash, key) in pending_group_lookups {
                let id = self
                    .find_group(key_hash, &key)
                    .expect("group key was certified or cached");
                match of_untapped {
                    true => {
                        untapped_group_ids.insert(index, Some(id));
                    }
                    false => {
                        block_group_ids.insert(index, Some(id));
                    }
                }
            }
        }
        Ok((block_group_ids, untapped_group_ids))
    }

    fn certify_missing_groups(
        &mut self,
        ctx: &CertifyContext<'_>,
        missing_groups: Vec<MissingGroup>,
        passes: Passes,
    ) -> Result<(), GraphError> {
        let group_entries: Vec<(usize, bool)> = missing_groups
            .iter()
            .map(|entry| (entry.index, entry.of_untapped))
            .collect();
        let (prefill_tiles, combine_tasks) = collect_run_tasks(ctx, &group_entries, true)?;
        let mut missing_once: Vec<(u64, OnceKey, usize)> = Vec::new();
        let mut shape_once_keys: Vec<Vec<(OnceStage, u64, u64, OnceKey)>> =
            Vec::with_capacity(missing_groups.len());
        for entry in &missing_groups {
            if entry.of_untapped {
                shape_once_keys.push(Vec::new());
                continue;
            }
            let once_shape = entry.key.shape.once_shape();
            let served = entry.key.shape.served();
            let mut keys_for_shape = Vec::new();
            for (stage, rows) in once_graphs(served.streams, served.split, passes) {
                let once_key = OnceKey {
                    stage,
                    rows,
                    streams: served.streams,
                    pass_chunk_div: if stage == OnceStage::Pass { ctx.load.pass_chunk_div() } else { 1 },
                    shape: once_shape.clone(),
                };
                let once_hash = once_key.fx_hash();
                if self.find_once(once_hash, &once_key).is_none()
                    && !missing_once
                        .iter()
                        .any(|(pending_hash, k, _)| *pending_hash == once_hash && *k == once_key)
                {
                    missing_once.push((once_hash, once_key.clone(), entry.index));
                }
                keys_for_shape.push((stage, rows, once_hash, once_key));
            }
            shape_once_keys.push(keys_for_shape);
        }
        enum GroupTask {
            Combine(RunTask),
            Once {
                once_idx: usize,
                block_index: usize,
                stage: OnceStage,
                rows: u64,
            },
        }
        enum GroupTaskResult<L> {
            Combine(usize, Topology, CertifiedBlockGraph<L>, Included),
            Once(usize, CertifiedBlockGraph<L>, Vec<GraphConstant>),
        }
        let mut group_tasks: Vec<GroupTask> =
            Vec::with_capacity(combine_tasks.len() + missing_once.len());
        for task in combine_tasks {
            group_tasks.push(GroupTask::Combine(task));
        }
        for (once_idx, (_, once_key, index)) in missing_once.iter().enumerate() {
            group_tasks.push(GroupTask::Once {
                once_idx,
                block_index: *index,
                stage: once_key.stage,
                rows: once_key.rows,
            });
        }
        let mut group_maps: Vec<ShapeLayouts<L>> = (0..missing_groups.len())
            .map(|_| ShapeLayouts::new())
            .collect();
        let mut certified_once: Vec<Option<(CertifiedBlockGraph<L>, Vec<GraphConstant>)>> =
            (0..missing_once.len()).map(|_| None).collect();
        if !group_tasks.is_empty() {
            let results = run_in_parallel(group_tasks, |task| match task {
                GroupTask::Combine(run_task) => {
                    let (slot_idx, topology, graph, included) =
                        certify_run_task::<L>(ctx, run_task, &prefill_tiles, passes.rows())?;
                    Ok::<_, GraphError>(GroupTaskResult::Combine(slot_idx, topology, graph, included))
                }
                GroupTask::Once { once_idx, block_index, stage, rows } => {
                    let (layout, constants, owned) =
                        certify_once_block::<L>(ctx, *block_index, *stage, *rows)?;
                    Ok::<_, GraphError>(GroupTaskResult::Once(
                        *once_idx,
                        CertifiedBlockGraph { layout, owned, axes: ClassAxes::default() },
                        constants,
                    ))
                }
            })?;
            for res in results {
                match res {
                    GroupTaskResult::Combine(slot_idx, topology, graph, included) => {
                        group_maps[slot_idx].insert(topology, (graph, included));
                    }
                    GroupTaskResult::Once(once_idx, graph, constants) => {
                        certified_once[once_idx] = Some((graph, constants));
                    }
                }
            }
        }
        for ((once_hash, once_key, _), certified) in missing_once.into_iter().zip(certified_once) {
            let (graph, constants) = certified.expect("every missing once key was certified");
            self.insert_once(once_hash, once_key, graph, constants);
        }
        for (slot_idx, once_list) in shape_once_keys.into_iter().enumerate() {
            for (stage, rows, once_hash, once_key) in once_list {
                let id = self
                    .find_once(once_hash, &once_key)
                    .expect("once key was certified or cached");
                let (_, graph, constants) = &self.once_layouts[id];
                group_maps[slot_idx].insert(
                    class_topology(once_class(rows, stage)),
                    (graph.clone(), Included::Once(constants.clone())),
                );
            }
        }
        for (entry, graphs) in missing_groups.into_iter().zip(group_maps) {
            self.insert_group(entry.key_hash, entry.key, Arc::new(graphs));
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_core(
        &self,
        outline: FamilyOutline,
        load: &ModelLoadPlan,
        geometry: &Decoder,
        state: &StateResourcePlan,
        plan: &TargetProgramPlan,
        limits: ResourceLimits,
        passes: Passes,
        ids: ResolvedFamilyIds,
    ) -> Result<CertifiedCore<L>, GraphError> {
        let mut family = CheckedGraphFamilyResources::new();
        for layout in self.entries.values().chain(&self.per_layer) {
            family.include(layout.storage_bytes(), []);
        }
        let distinct_block_pairs: Vec<(usize, usize, Option<usize>, Arc<ShapeLayouts<L>>, Arc<ShapeLayouts<L>>)> =
            ids.distinct_blocks
                .iter()
                .map(|&index| {
                    let launch_id = ids.block_launch_ids[&index];
                    let group_id = ids.block_group_ids[&index];
                    let group_arc = match group_id {
                        Some(id) => Arc::clone(&self.groups[id].1),
                        None => Arc::clone(&self.empty_layouts),
                    };
                    (
                        index,
                        launch_id,
                        group_id,
                        Arc::clone(&self.launches[launch_id].1),
                        group_arc,
                    )
                })
                .collect();
        let distinct_untapped_pairs: Vec<(usize, Arc<ShapeLayouts<L>>, Arc<ShapeLayouts<L>>)> =
            ids.distinct_untapped
                .iter()
                .map(|&index| {
                    let launch_id = ids.untapped_launch_ids[&index];
                    let group_arc = match ids.untapped_group_ids[&index] {
                        Some(id) => Arc::clone(&self.groups[id].1),
                        None => Arc::clone(&self.empty_layouts),
                    };
                    (index, Arc::clone(&self.launches[launch_id].1), group_arc)
                })
                .collect();
        let mut prefill_floor_workspace: u64 = 0;
        let mut pass_workspaces: BTreeMap<u64, u64> = BTreeMap::new();
        for (_, _, _, launches, groups) in &distinct_block_pairs {
            for (&topology, (graph, included)) in launches.iter().chain(groups.iter()) {
                let mut storage = graph.layout.storage_bytes();
                let is_multi_pass = topology.3 == Stage::Once(OnceStage::Pass) && topology.4 > passes.region;
                let is_prefill = !topology.0.is_decode() || matches!(topology.3, Stage::Once(_));
                if is_multi_pass {
                    pass_workspaces
                        .entry(topology.4)
                        .and_modify(|ws| *ws = (*ws).max(storage.workspace))
                        .or_insert(storage.workspace);
                    storage.workspace = 0;
                } else if is_prefill {
                    prefill_floor_workspace = prefill_floor_workspace.max(storage.workspace);
                    storage.workspace = 0;
                }
                match included {
                    Included::PerRow(per_row) => {
                        family.include(
                            storage,
                            per_row.iter().flat_map(|(_, constants)| constants.iter().cloned()),
                        );
                    }
                    Included::Once(constants) => family.include(storage, constants.iter().cloned()),
                }
            }
        }
        let untapped_rows = outline.untapped_rows;
        for (_, launches, groups) in &distinct_untapped_pairs {
            for (&topology, (graph, included)) in launches.iter().chain(groups.iter()) {
                let Included::PerRow(per_row) = included else {
                    unreachable!("an untapped shape certifies only run graphs")
                };
                if per_row
                    .iter()
                    .any(|(rows, _)| has_untapped_graph(true, *rows, untapped_rows))
                {
                    let mut storage = graph.layout.storage_bytes();
                    if !topology.0.is_decode() {
                        prefill_floor_workspace = prefill_floor_workspace.max(storage.workspace);
                        storage.workspace = 0;
                    }
                    family.include(
                        storage,
                        per_row
                            .iter()
                            .filter(|(rows, _)| has_untapped_graph(true, *rows, untapped_rows))
                            .flat_map(|(_, constants)| constants.iter().cloned()),
                    );
                }
            }
        }
        let served = block_served(&outline, geometry, passes)?;
        // Flat index of every distinct certified block graph by `(holder, topology)`.
        let mut by_holder: FxHashMap<(Holder, Topology), &CertifiedBlockGraph<L>> = fx_map();
        let mut holder_maps: FxHashMap<Holder, (&ShapeLayouts<L>, &ShapeLayouts<L>)> = fx_map();
        for (index, _, _, launches, groups) in &distinct_block_pairs {
            let holder = Holder::Block(*index);
            holder_maps.insert(holder, (launches.as_ref(), groups.as_ref()));
            for (&topology, (graph, _)) in launches.iter().chain(groups.iter()) {
                by_holder.insert((holder, topology), graph);
            }
        }
        for (index, launches, groups) in &distinct_untapped_pairs {
            let holder = Holder::Untapped(*index);
            holder_maps.insert(holder, (launches.as_ref(), groups.as_ref()));
            for (&topology, (graph, _)) in launches.iter().chain(groups.iter()) {
                by_holder.insert((holder, topology), graph);
            }
        }
        let mut distinct_stage_axes: FxHashMap<usize, Arc<BTreeMap<(RowForm, RunStage), ClassAxes>>> = fx_map();
        for (index, _, _, launches, groups) in &distinct_block_pairs {
            let mut map: BTreeMap<(RowForm, RunStage), ClassAxes> = BTreeMap::new();
            for (&(form, _, _, stage, _), (graph, _)) in launches.iter().chain(groups.iter()) {
                if let Stage::Run(run) = stage {
                    let entry = map.entry((form, run)).or_default();
                    *entry = entry.union(graph.axes);
                }
            }
            distinct_stage_axes.insert(*index, Arc::new(map));
        }
        let stage_axes = StageAxes::new(
            (0..plan.blocks().len())
                .map(|index| Arc::clone(&distinct_stage_axes[&outline.first_of_shape(index)]))
                .collect(),
        );
        let constants = family.constant_heap()?;
        let composition = TargetFamilyComposition::compose(
            &outline,
            &served,
            passes,
            load,
            state,
            plan,
            limits,
            &self.entries,
            self.per_layer.as_ref(),
            &by_holder,
            &holder_maps,
            &ids.untapped_holders,
            &stage_axes,
            constants,
        )?;
        #[cfg(debug_assertions)]
        verify_composition_against_enumeration(
            &composition,
            &outline,
            &served,
            passes,
            load,
            state,
            plan,
            limits,
            &self.entries,
            self.per_layer.as_ref(),
            &by_holder,
            &holder_maps,
            &ids.untapped_holders,
            &stage_axes,
            constants,
        )?;
        // The decode floor group's buffers and the selection notice, which the
        // family binds with its constants (`PreparedTargetGraphs::binding_constant_bytes`).
        // Split crossing and merged pass buffers (`merged.experts`, `merged.table`)
        // are allocated elastically in `BoundTargetGraphs::hold_group` and
        // charged in `group_bytes`, freeing 100% of prefill pass storage for decode.
        let mut resources = family.finish()?;
        let notice = notice_bytes(notice_rows(load, outline.largest_rows))?;
        let carries = outline.carries.iter().any(|c| c.carry_out.is_some());
        let group_rows = GroupRows::of(
            outline.backend,
            load,
            geometry,
            state,
            plan,
            outline.tap_width,
            outline.largest_rows,
            carries,
            &composition.picked,
            outline.max_segments,
        )?;
        let floor = group_rows.floor_extents();
        let floor_allocs = floor.allocations()?;
        let group = floor.bytes()?;
        resources.binding_constant_allocations.extend(floor_allocs);
        if notice > 0 {
            resources.binding_constant_allocations.push(notice);
        }
        resources.binding_constant_bytes = resources
            .binding_constant_bytes
            .checked_add(group)
            .and_then(|bytes| bytes.checked_add(notice))
            .ok_or("target binding charge overflows")?;
        Ok(CertifiedCore {
            outline,
            served,
            group: group_rows,
            resources,
            graphs: composition.graphs,
            sealed: composition.sealed,
            upload_regions: composition.upload_regions,
            passes,
            prefill_floor_workspace,
            pass_workspaces,
            distinct_blocks: distinct_block_pairs,
            distinct_untapped: distinct_untapped_pairs,
            untapped_holders: ids.untapped_holders,
            stage_axes,
        })
    }
}

/// Single-owner closed-form composition of a target family's sealed-graph
/// host heap (`PlannedSealedGraphs`), launch-graph census (`LaunchGraphs`),
/// and workspace upload regions (`Vec<u64>`), shared by both load
/// reservation (`NativeGraphLayout`) and assessment (`SizingOutline`).
struct TargetFamilyComposition {
    sealed: PlannedSealedGraphs,
    graphs: LaunchGraphs,
    upload_regions: Vec<u64>,
    picked: Vec<Option<PickedRead>>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum Graphed {
    Entry(EntryTokens),
    PerLayer,
    Block(usize, Topology),
    Untapped(usize, Topology),
}

fn add_count(counts: &mut GraphCounts, stage: Stage, n: usize) {
    match stage {
        Stage::Once(OnceStage::Pass) => counts.passes += n,
        Stage::Run(_) | Stage::Once(OnceStage::Fill) => counts.runs += n,
    }
}

impl TargetFamilyComposition {
    #[allow(clippy::too_many_arguments)]
    fn compose<L: Certified>(
        outline: &FamilyOutline,
        served: &[BlockServed],
        passes: Passes,
        load: &ModelLoadPlan,
        state: &StateResourcePlan,
        plan: &TargetProgramPlan,
        limits: ResourceLimits,
        entries: &BTreeMap<EntryTokens, L>,
        per_layer: Option<&L>,
        by_holder: &FxHashMap<(Holder, Topology), &CertifiedBlockGraph<L>>,
        holder_maps: &FxHashMap<Holder, (&ShapeLayouts<L>, &ShapeLayouts<L>)>,
        untapped_holders: &[Option<Holder>],
        stage_axes: &StageAxes,
        constants: HostHeap,
    ) -> Result<Self, GraphError> {
        let FamilyOutline {
            ref row_classes,
            max_slots,
            max_segments,
            ref keeps,
            untapped_rows,
            ..
        } = *outline;
        let blocks = plan.blocks();
        let block_count = blocks.len();
        let (prefill_listings, controls) = block_listings_and_controls(outline, state, plan)?;
        let empty_listings = BlockListings::default();

        // Determine per-block sharing under UnreadScales::Distinct (at_most) and
        // UnreadScales::Equal (at_least) in O(B) using `outline.first_of_shape`
        // and `untapped_holders` (avoiding O(B^2) `BlockGraphShape` comparisons).
        let units: Vec<bool> = (0..block_count)
            .map(|index| {
                !crate::native::output_tails(blocks[index])
                    .into_iter()
                    .any(crate::native::reads_layer_scale)
            })
            .collect();
        let mut seals_own_most = vec![false; block_count];
        let mut seals_own_least = vec![false; block_count];
        let mut has_unit_block = vec![false; block_count];
        for index in 0..block_count {
            let first = outline.first_of_shape(index);
            seals_own_least[index] = first == index;
            if !units[index] {
                seals_own_most[index] = true;
            } else {
                seals_own_most[index] = !has_unit_block[first];
                has_unit_block[first] = true;
            }
        }
        let mut seals_untapped_most = vec![false; block_count];
        let mut seals_untapped_least = vec![false; block_count];
        let mut seen_unit_untapped_block = vec![false; block_count];
        let mut seen_unit_untapped_own = vec![false; block_count];
        for index in 0..block_count {
            let Some(holder) = untapped_holders[index] else {
                continue;
            };
            seals_untapped_least[index] = holder == Holder::Untapped(index);
            if !units[index] {
                seals_untapped_most[index] = true;
            } else {
                let (shared_with_block, seen) = match holder {
                    Holder::Block(b) => (has_unit_block[b], &mut seen_unit_untapped_block[b]),
                    Holder::Untapped(u) => (false, &mut seen_unit_untapped_own[u]),
                };
                seals_untapped_most[index] = !shared_with_block && !*seen;
                *seen = true;
            }
        }

        let lookup = |holder: Holder, topology: Topology, index: usize, of_untapped: bool| {
            by_holder.get(&(holder, topology)).copied().ok_or_else(|| {
                GraphError::from(format!(
                    "target graph topology {topology:?} of block {index} (untapped: {of_untapped}) has no certified layout"
                ))
            })
        };

        // Intern table for `LaunchGraphs` layouts (`u32` fits in the exact same
        // 16-byte tuple padding as `u16` while eliminating any 65,535-layout
        // overflow cliff for large 1M-context multi-shape models).
        let mut graphed_table: Vec<Graphed> = Vec::new();
        let mut graphed_ids: FxHashMap<Graphed, u32> = fx_map();
        let mut intern = |graphed: Graphed| -> u32 {
            *graphed_ids.entry(graphed).or_insert_with(|| {
                let id = u32::try_from(graphed_table.len()).expect("distinct graphed layouts exceed u32");
                graphed_table.push(graphed);
                id
            })
        };
        let mut entry_ids: Vec<u32> = Vec::with_capacity(entries.len() + usize::from(per_layer.is_some()));
        for &source in entries.keys() {
            entry_ids.push(intern(Graphed::Entry(source)));
        }
        if per_layer.is_some() {
            entry_ids.push(intern(Graphed::PerLayer));
        }

        // 1. Sealed & bound host heaps (closed-form O(B × R × T) arithmetic).
        let row_count = row_classes.len() as u64;
        let mut planned_most = PlannedHeap::default();
        let mut bound = HostHeap::default();
        for layout in entries.values().chain(per_layer) {
            planned_most.seal_many(layout, row_count)?;
            bound = bound
                .plus(
                    layout
                        .bound_heap()
                        .times(row_count)
                        .ok_or("planned graph binding heap overflows")?,
                )
                .ok_or("planned graph binding heap overflows")?;
        }
        let mut planned_least = planned_most.clone();
        let mut sealed_most = GraphCounts::default();
        let mut sealed_least = GraphCounts::default();
        let mut block_classes = vec![GraphCounts::default(); block_count];
        let mut block_bindings = vec![GraphCounts::default(); block_count];
        let mut once_staged: Vec<(u32, OnceStage, u64)> = Vec::new();

        let seg_count = segment_classes(max_segments).count() as u64;
        let scores: Vec<bool> = blocks.iter().map(|&slot| slot_scores(slot)).collect();

        for index in 0..block_count {
            let first = outline.first_of_shape(index);
            let block_holder = Holder::Block(first);
            let u_holder = untapped_holders[index];
            let block_keeps = keeps[index];
            let block_scores = scores[index];
            let history_segs = if block_keeps.history() { seg_count } else { 1 };
            let seal_own_m = seals_own_most[index];
            let seal_own_l = seals_own_least[index];
            let seal_u_m = seals_untapped_most[index];
            let seal_u_l = seals_untapped_least[index];

            for &rows in row_classes {
                let slot_count = if block_keeps.bank() {
                    slot_classes(rows.min(max_slots)).count() as u64
                } else {
                    1
                };
                let listings = if crate::operators::attention::graph::decodes(rows) {
                    &empty_listings
                } else {
                    &prefill_listings[index]
                };
                let listing_segs = if !block_keeps.history() || listings.tiles.is_empty() {
                    0
                } else if listings.every_segment_count {
                    seg_count
                } else {
                    segment_classes(max_segments)
                        .filter(|&s| listings.segments(s, max_segments) == s)
                        .count() as u64
                };

                let form = RowForm::of(rows);
                let stages = block_sealed_stages(served, index, rows);
                let has_untapped = has_untapped_graph(u_holder.is_some(), rows, untapped_rows);

                for &stage in stages {
                    let run_stage = Stage::Run(stage);
                    let axes = stage_axes.of(index, form, stage);
                    let stage_segs = if axes.segments { history_segs } else { 1 };
                    let stage_slots = if axes.slots { slot_count } else { 1 };
                    let n_plain = stage_segs * stage_slots;
                    let n_scored = if axes.segments && block_keeps.history() && block_scores {
                        stage_segs * stage_slots
                    } else {
                        0
                    };
                    let n_listed = if axes.listed {
                        listing_segs * stage_slots * (listings.tiles.len() as u64)
                    } else {
                        0
                    };
                    let n_listed_scored = if axes.listed && axes.segments && block_keeps.history() && block_scores {
                        n_listed
                    } else {
                        0
                    };
                    for (listed, scored, count) in [
                        (false, false, n_plain),
                        (false, true, n_scored),
                        (true, false, n_listed),
                        (true, true, n_listed_scored),
                    ] {
                        if count == 0 {
                            continue;
                        }
                        let topology = (
                            form,
                            listed,
                            scored,
                            run_stage,
                            outline.tile_tag(index, rows, scored, run_stage),
                        );
                        let certified = lookup(block_holder, topology, index, false)?;
                        let count_usize = usize::try_from(count)
                            .map_err(|_| GraphError::from("planned graph count overflows"))?;
                        // Static bindings are deduplicated per `(block, rows, Topology)`.
                        bound = bound
                            .plus(certified.layout.bound_heap())
                            .ok_or("planned graph binding heap overflows")?;
                        add_count(&mut block_classes[index], run_stage, count_usize);
                        add_count(&mut block_bindings[index], run_stage, 1);
                        if seal_own_m {
                            planned_most.seal_block_many(certified, count)?;
                            add_count(&mut sealed_most, run_stage, count_usize);
                        }
                        if seal_own_l {
                            planned_least.seal_block_many(certified, count)?;
                            add_count(&mut sealed_least, run_stage, count_usize);
                        }
                        intern(Graphed::Block(first, topology));

                        if has_untapped {
                            let uh = u_holder.expect("checked is_some");
                            let u_certified = lookup(uh, topology, index, true)?;
                            bound = bound
                                .plus(u_certified.layout.bound_heap())
                                .ok_or("planned graph binding heap overflows")?;
                            block_classes[index].untapped += count_usize;
                            block_bindings[index].untapped += 1;
                            if seal_u_m {
                                planned_most.seal_block_many(u_certified, count)?;
                                add_count(&mut sealed_most, run_stage, count_usize);
                            }
                            if seal_u_l {
                                planned_least.seal_block_many(u_certified, count)?;
                                add_count(&mut sealed_least, run_stage, count_usize);
                            }
                            let u_graphed = match uh {
                                Holder::Block(block) => Graphed::Block(outline.first_of_shape(block), topology),
                                Holder::Untapped(first_u) => Graphed::Untapped(first_u, topology),
                            };
                            intern(u_graphed);
                        }
                    }
                }
            }

            for (once_stage, pass_rows) in once_graphs(served[index].form.streams, served[index].form.split, passes) {
                let stage = Stage::Once(once_stage);
                let topology = class_topology(once_class(pass_rows, once_stage));
                let certified = lookup(block_holder, topology, index, false)?;
                bound = bound
                    .plus(certified.layout.bound_heap())
                    .ok_or("planned graph binding heap overflows")?;
                add_count(&mut block_classes[index], stage, 1);
                add_count(&mut block_bindings[index], stage, 1);
                if seal_own_m {
                    planned_most.seal_block_many(certified, 1)?;
                    add_count(&mut sealed_most, stage, 1);
                }
                if seal_own_l {
                    planned_least.seal_block_many(certified, 1)?;
                    add_count(&mut sealed_least, stage, 1);
                }
                let id = intern(Graphed::Block(first, topology));
                once_staged.push((id, once_stage, pass_rows));
            }
        }

        let bound = bound
            .plus(block_binding_storage(&block_bindings)?)
            .ok_or("planned graph binding heap overflows")?;
        let at_most = SealedGraphsHeap {
            graphs: planned_most.graphs,
            plans: planned_most.plans,
            storage: block_graph_storage(&block_classes, sealed_most)?,
            owned: planned_most.owned,
        };
        let at_least = SealedGraphsHeap {
            graphs: planned_least.graphs,
            plans: planned_least.plans,
            storage: block_graph_storage(&block_classes, sealed_least)?,
            owned: planned_least.owned,
        };
        let sealed = PlannedSealedGraphs {
            at_most,
            at_least,
            bound,
            constants,
        };

        // 2. Upload regions (cached per distinct (first, untapped_holder): a
        // shape holds how its blocks are served, so their stages).
        let upload = |layout: &L| layout.storage_bytes().upload;
        let largest = |layouts: &mut dyn Iterator<Item = &L>| {
            layouts.map(upload).max().filter(|&bytes| bytes > 0)
        };
        let mut upload_regions = Vec::new();
        if let Some(bytes) = largest(&mut entries.values()) {
            upload_regions.push(bytes);
        }
        if let Some(bytes) = largest(&mut per_layer.into_iter()) {
            upload_regions.push(bytes);
        }
        upload_regions.push(controls.region_bytes());
        let mut region_cache: FxHashMap<(usize, Option<Holder>), Vec<u64>> = fx_map();
        for index in 0..block_count {
            let first = outline.first_of_shape(index);
            let u_holder = untapped_holders[index];
            let regions = region_cache
                .entry((first, u_holder))
                .or_insert_with(|| {
                    let (b_launches, b_groups) = holder_maps[&Holder::Block(first)];
                    let u_maps = u_holder.map(|uh| holder_maps[&uh]);
                    block_upload_regions(
                        row_classes.iter().copied(),
                        |rows| block_stages(served, index, rows),
                        |rows, stage| {
                            let form = RowForm::of(rows);
                            let block_iter = b_launches.iter().chain(b_groups.iter());
                            let untapped_iter = u_maps
                                .filter(|_| has_untapped_graph(true, rows, untapped_rows))
                                .into_iter()
                                .flat_map(|(ul, ug)| ul.iter().chain(ug.iter()));
                            block_iter
                                .chain(untapped_iter)
                                .filter(|(&(f, _, scored, of, tag), _)| {
                                    f == form
                                        && matches!(of, Stage::Run(of) if of.place() == stage)
                                        && tag == outline.tile_tag(index, rows, scored, of)
                                })
                                .map(|(_, (graph, _))| upload(&graph.layout))
                                .max()
                                .unwrap_or(0)
                        },
                    )
                });
            upload_regions.extend_from_slice(regions);
        }

        // 3. LaunchGraphs (`most`, `decode`, `chained`), grouped by distinct block
        // equivalence classes and evaluated over exact `LaunchClassSignature`s.
        let windows = load.expert_bank().map_or(1, crate::ExpertBankPlan::windows);
        let single_pass = passes.of_chain(1);

        struct BlockGroup<'a> {
            first: usize,
            u_holder: Option<Holder>,
            keeps: BlockKeeps,
            scores: bool,
            /// How its blocks are served, which their shape (`first`) holds.
            served: ServedForm,
            listings: &'a BlockListings,
            count: u64,
            once_runs: Vec<(u32, u64)>,
        }

        let mut block_groups: Vec<BlockGroup<'_>> = Vec::new();
        for index in 0..block_count {
            let first = outline.first_of_shape(index);
            let u_holder = untapped_holders[index];
            let block_keeps = keeps[index];
            let block_scores = scores[index];
            let form = served[index].form;
            let listings = &prefill_listings[index];

            if let Some(group) = block_groups.iter_mut().find(|g| {
                g.first == first
                    && g.u_holder == u_holder
                    && g.keeps == block_keeps
                    && g.scores == block_scores
                    && g.listings == listings
            }) {
                group.count += 1;
            } else {
                let once_runs = once_graphs(form.streams, form.split, passes)
                    .into_iter()
                    .map(|(once_stage, pass_rows)| {
                        let topology = class_topology(once_class(pass_rows, once_stage));
                        let id = graphed_ids[&Graphed::Block(first, topology)];
                        let repeat = if form.streams && (once_stage == OnceStage::Fill || pass_rows == single_pass) {
                            windows
                        } else {
                            1
                        };
                        (id, repeat)
                    })
                    .collect();
                block_groups.push(BlockGroup {
                    first,
                    u_holder,
                    keeps: block_keeps,
                    scores: block_scores,
                    served: form,
                    listings,
                    count: 1,
                    once_runs,
                });
            }
        }

        let mut seg_pairs: Vec<(bool, bool)> = Vec::with_capacity(3);
        for s in segment_classes(max_segments) {
            let pair = (s == 1, s == max_segments);
            if !seg_pairs.contains(&pair) {
                seg_pairs.push(pair);
            }
        }

        let k = graphed_table.len();
        let mut most = vec![0u64; k];
        let mut decode = vec![0u64; k];
        let mut runs = vec![0u64; k];
        let mut sigs: FxHashSet<(bool, bool, bool, u64, bool)> = fx_set();

        for &rows in row_classes {
            let direct_launch = load.target_prefill_submission(rows, limits)
                == crate::programs::graph::SubmissionMode::Direct;
            let is_decode_launch = decode_launch((rows, 1, 1, 0, 0), limits) && !direct_launch;
            let is_decode_rows = crate::operators::attention::graph::decodes(rows);
            let form = RowForm::of(rows);

            sigs.clear();
            for g in &block_groups {
                let max_slot = if g.keeps.bank() { rows.min(max_slots) } else { 1 };
                let slot_flags: &[bool] = if max_slot >= 2 { &[true, false] } else { &[true] };
                let listings = if is_decode_rows { &empty_listings } else { g.listings };
                if g.keeps.history() {
                    for &(first_seg, max_seg) in &seg_pairs {
                        let lists = !listings.tiles.is_empty() && (listings.every_segment_count || max_seg);
                        for &first_slot in slot_flags {
                            sigs.insert((first_seg, max_seg, first_slot, 0, false));
                            if g.scores {
                                sigs.insert((first_seg, max_seg, first_slot, 0, true));
                            }
                            if lists {
                                for &tile in &listings.tiles {
                                    sigs.insert((first_seg, max_seg, first_slot, tile, false));
                                    if g.scores {
                                        sigs.insert((first_seg, max_seg, first_slot, tile, true));
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for &first_slot in slot_flags {
                        sigs.insert((true, max_segments == 1, first_slot, 0, false));
                    }
                }
            }

            for &(first_seg, max_seg, first_slot, listed, scored) in &sigs {
                runs.fill(0);
                if !direct_launch {
                    for &id in &entry_ids {
                        runs[id as usize] += 1;
                    }
                }
                for g in &block_groups {
                    if g.served.stages(rows).contains(&RunStage::Front) {
                        for &(id, repeat) in &g.once_runs {
                            runs[id as usize] += repeat * g.count;
                        }
                    }
                    let max_slot = if g.keeps.bank() { rows.min(max_slots) } else { 1 };
                    if !first_slot && max_slot < 2 {
                        continue;
                    }
                    let listings = if is_decode_rows { &empty_listings } else { g.listings };
                    let matches = if g.keeps.history() {
                        if listed == 0 && !scored {
                            true
                        } else if listed == 0 && scored {
                            g.scores
                        } else if listed > 0 && !scored {
                            (listings.every_segment_count || max_seg) && listings.tiles.contains(&listed)
                        } else {
                            g.scores && (listings.every_segment_count || max_seg) && listings.tiles.contains(&listed)
                        }
                    } else {
                        first_seg && listed == 0 && !scored
                    };
                    if !matches {
                        continue;
                    }
                    if !direct_launch {
                        for &stage in g.served.sealed_stages(rows) {
                            let axes = stage_axes.of(g.first, form, stage);
                            let scored_flag = scored && axes.segments;
                            let topo = (
                                form,
                                listed > 0 && axes.listed,
                                scored_flag,
                                Stage::Run(stage),
                                outline.tile_tag(g.first, rows, scored_flag, Stage::Run(stage)),
                            );
                            let id = graphed_ids[&Graphed::Block(g.first, topo)];
                            runs[id as usize] += g.count;
                            if has_untapped_graph(g.u_holder.is_some(), rows, untapped_rows) {
                                if let Some(uh) = g.u_holder {
                                    let u_graphed = match uh {
                                        Holder::Block(block) => Graphed::Block(outline.first_of_shape(block), topo),
                                        Holder::Untapped(first_u) => Graphed::Untapped(first_u, topo),
                                    };
                                    let u_id = graphed_ids[&u_graphed];
                                    runs[u_id as usize] += g.count;
                                }
                            }
                        }
                    }
                }
                for i in 0..k {
                    let count = runs[i];
                    if count > most[i] {
                        most[i] = count;
                    }
                    if is_decode_launch && count > decode[i] {
                        decode[i] = count;
                    }
                }
            }
        }

        let overflow = || GraphError::from("a target family's graph census overflows");
        let direct_once = load.direct_prefill_once();
        let recorded = |graphed: Graphed| -> Result<GraphCensus, GraphError> {
            let layout = match graphed {
                Graphed::Entry(source) => &entries[&source],
                Graphed::PerLayer => per_layer.ok_or("a per-layer run has no layout")?,
                Graphed::Block(index, topology) => {
                    if direct_once && matches!(topology.3, Stage::Once(_)) {
                        return Ok(GraphCensus::default());
                    }
                    &by_holder
                        .get(&(Holder::Block(index), topology))
                        .ok_or_else(|| {
                            format!("target graph topology {topology:?} of block {index} has no certified layout")
                        })?
                        .layout
                }
                Graphed::Untapped(index, topology) => {
                    if direct_once && matches!(topology.3, Stage::Once(_)) {
                        return Ok(GraphCensus::default());
                    }
                    &by_holder
                        .get(&(Holder::Untapped(index), topology))
                        .ok_or("an untapped block class has no certified layout")?
                        .layout
                }
            };
            Ok(layout.storage_bytes().recorded)
        };
        let chained = match outline.backend.graphs_update_in_flight() {
            true => Vec::new(),
            false => {
                // Pre-aggregate per-`(once, rows)` recorded census once outside
                // the `2..=chain_capacity` loop: `GraphCensus::{plus, times}`
                // distribute over positive run counts, avoiding O(chain_capacity
                // * once_staged * passes) work at 1M context.
                let mut once_census: FxHashMap<(OnceStage, u64), GraphCensus> = fx_map();
                if !direct_once {
                    for &(id, once, rows) in &once_staged {
                        let c = recorded(graphed_table[id as usize])?;
                        let entry = once_census.entry((once, rows)).or_default();
                        *entry = entry.plus(c).ok_or_else(overflow)?;
                    }
                }
                (2..=limits.chain_capacity.get())
                    .map(|launches| {
                        if once_census.is_empty() {
                            return Ok(GraphCensus::default());
                        }
                        chained_once_runs(passes, launches, windows)
                            .into_iter()
                            .try_fold(GraphCensus::default(), |census, (key, count)| {
                                match once_census.get(&key) {
                                    Some(&per_run) => census
                                        .plus(per_run.times(count).ok_or_else(overflow)?)
                                        .ok_or_else(overflow),
                                    None => Ok(census),
                                }
                            })
                    })
                    .collect::<Result<Vec<_>, _>>()?
            }
        };
        if decode.iter().all(|&count| count == 0) {
            return Err("a target family has no decode launch class".into());
        }
        let mut order: Vec<usize> = (0..graphed_table.len()).filter(|&i| most[i] > 0).collect();
        order.sort_unstable_by_key(|&i| graphed_table[i]);
        let graphs = order
            .into_iter()
            .map(|i| {
                Ok(LaunchedGraph {
                    graph: recorded(graphed_table[i])?,
                    pinned_runs: decode[i],
                    runs: most[i],
                })
            })
            .collect::<Result<Vec<_>, GraphError>>()?;
        let graphs = LaunchGraphs::of(graphs, chained).ok_or_else(overflow)?;
        Ok(Self {
            sealed,
            graphs,
            upload_regions,
            picked: controls.picked,
        })
    }
}

/// Debug-only independent verification that `TargetFamilyComposition`'s
/// closed-form `(sealed, graphs, upload_regions)` matches the full
/// `enumerate_block_graphs` tuple enumeration bit-for-bit.
#[cfg(debug_assertions)]
#[allow(clippy::too_many_arguments)]
fn verify_composition_against_enumeration<L: Certified>(
    composition: &TargetFamilyComposition,
    outline: &FamilyOutline,
    served: &[BlockServed],
    passes: Passes,
    load: &ModelLoadPlan,
    state: &StateResourcePlan,
    plan: &TargetProgramPlan,
    limits: ResourceLimits,
    entries: &BTreeMap<EntryTokens, L>,
    per_layer: Option<&L>,
    by_holder: &FxHashMap<(Holder, Topology), &CertifiedBlockGraph<L>>,
    holder_maps: &FxHashMap<Holder, (&ShapeLayouts<L>, &ShapeLayouts<L>)>,
    untapped_holders: &[Option<Holder>],
    stage_axes: &StageAxes,
    constants: HostHeap,
) -> Result<(), GraphError> {
    let certified_of = |index: usize, class: StagedClass, of_untapped: bool| -> Result<&CertifiedBlockGraph<L>, GraphError> {
        let holder = match of_untapped {
            true => untapped_holders[index],
            false => Some(Holder::Block(outline.first_of_shape(index))),
        };
        holder
            .and_then(|holder| by_holder.get(&(holder, outline.block_topology(index, class))).copied())
            .ok_or_else(|| {
                GraphError::from(format!(
                    "target graph class {class:?} of block {index} (untapped: {of_untapped}) has no certified layout"
                ))
            })
    };
    let stage_axes_fn = |index: usize, form: RowForm, stage: RunStage| stage_axes.of(index, form, stage);
    let enumerate = |unread| {
        enumerate_block_graphs(outline, served, passes, state, plan, BlockOutputScales::Planned(unread), stage_axes_fn)
    };
    let enumeration = enumerate(UnreadScales::Distinct)?;
    let least = match enumeration.exact {
        true => None,
        false => Some(enumerate(UnreadScales::Equal)?),
    };
    let count = |enumeration: &BlockGraphEnumeration| {
        let mut planned = PlannedHeap::default();
        for _ in &outline.row_classes {
            for layout in entries.values().chain(per_layer) {
                planned.seal(layout)?;
            }
        }
        let mut sealed = GraphCounts::default();
        let sealing = enumeration
            .sealing
            .iter()
            .map(|&(index, class)| (index, class, false))
            .chain(
                enumeration
                    .untapped_sealing
                    .iter()
                    .map(|&(index, class)| (index, class, true)),
            );
        for (index, class, of_untapped) in sealing {
            planned.seal_block(certified_of(index, class, of_untapped)?)?;
            sealed.count(class.1);
        }
        Ok::<_, GraphError>((planned, sealed))
    };
    let (planned, sealed_blocks) = count(&enumeration)?;
    let mut bound = HostHeap::default();
    let mut binding = |layout: &L| {
        bound = bound
            .plus(layout.bound_heap())
            .ok_or("planned graph binding heap overflows")?;
        Ok::<_, GraphError>(())
    };
    for _ in &outline.row_classes {
        for layout in entries.values().chain(per_layer) {
            binding(layout)?;
        }
    }
    let mut block_classes = vec![GraphCounts::default(); outline.shapes.len()];
    let mut block_bindings = vec![GraphCounts::default(); outline.shapes.len()];
    let mut seen_bindings: FxHashSet<(usize, BindingKey, bool)> = FxHashSet::default();
    let bound_classes = enumeration
        .sealing
        .iter()
        .copied()
        .chain(enumeration.sharing.iter().map(|&(index, class, _)| (index, class)))
        .map(|(index, class)| (index, class, false))
        .chain(
            enumeration
                .untapped_sealing
                .iter()
                .copied()
                .chain(enumeration.untapped_sharing.iter().map(|&(index, class, _)| (index, class)))
                .map(|(index, class)| (index, class, true)),
        );
    for (index, class, of_untapped) in bound_classes {
        match of_untapped {
            true => block_classes[index].untapped += 1,
            false => block_classes[index].count(class.1),
        }
        if seen_bindings.insert((index, binding_key(class), of_untapped)) {
            binding(&certified_of(index, class, of_untapped)?.layout)?;
            match of_untapped {
                true => block_bindings[index].untapped += 1,
                false => block_bindings[index].count(class.1),
            }
        }
    }
    let bound = bound
        .plus(block_binding_storage(&block_bindings)?)
        .ok_or("planned graph binding heap overflows")?;
    let graphs_heap = |(planned, sealed_blocks): (PlannedHeap, GraphCounts)| {
        Ok::<_, GraphError>(SealedGraphsHeap {
            graphs: planned.graphs,
            plans: planned.plans,
            storage: block_graph_storage(&block_classes, sealed_blocks)?,
            owned: planned.owned,
        })
    };
    let at_most = graphs_heap((planned, sealed_blocks))?;
    let at_least = match &least {
        None => at_most,
        Some(least) => graphs_heap(count(least)?)?,
    };
    let ref_sealed = PlannedSealedGraphs {
        at_most,
        at_least,
        bound,
        constants,
    };
    debug_assert_eq!(
        composition.sealed, ref_sealed,
        "TargetFamilyComposition sealed diverged from enumerate_block_graphs"
    );

    let upload = |layout: &L| layout.storage_bytes().upload;
    let largest = |layouts: &mut dyn Iterator<Item = &L>| {
        layouts.map(upload).max().filter(|&bytes| bytes > 0)
    };
    let ref_upload_regions: Vec<u64> = largest(&mut entries.values())
        .into_iter()
        .chain(largest(&mut per_layer.into_iter()))
        .chain([enumeration.controls.region_bytes()])
        .chain((0..outline.shapes.len()).flat_map(|index| {
            let first = outline.first_of_shape(index);
            let (b_launches, b_groups) = holder_maps[&Holder::Block(first)];
            let u_maps = untapped_holders[index].map(|uh| holder_maps[&uh]);
            block_upload_regions(
                outline.row_classes.iter().copied(),
                |rows| block_stages(served, index, rows),
                |rows, stage| {
                    let form = RowForm::of(rows);
                    let block_iter = b_launches.iter().chain(b_groups.iter());
                    let untapped_iter = u_maps
                        .filter(|_| has_untapped_graph(true, rows, outline.untapped_rows))
                        .into_iter()
                        .flat_map(|(ul, ug)| ul.iter().chain(ug.iter()));
                    block_iter
                        .chain(untapped_iter)
                        .filter(|(&(f, _, _, of, _), _)| {
                            f == form && matches!(of, Stage::Run(of) if of.place() == stage)
                        })
                        .map(|(_, (graph, _))| upload(&graph.layout))
                        .max()
                        .unwrap_or(0)
                },
            )
        }))
        .collect();
    debug_assert_eq!(
        composition.upload_regions, ref_upload_regions,
        "TargetFamilyComposition upload_regions diverged from enumerate_block_graphs"
    );

    let mut graphed_table: Vec<Graphed> = Vec::new();
    let mut graphed_ids: HashMap<Graphed, u32> = HashMap::new();
    let mut intern = |graphed: Graphed| -> u32 {
        *graphed_ids.entry(graphed).or_insert_with(|| {
            let id = u32::try_from(graphed_table.len()).expect("distinct graphed layouts exceed u32");
            graphed_table.push(graphed);
            id
        })
    };
    let mut entry_ids = Vec::new();
    for &source in entries.keys() {
        entry_ids.push(intern(Graphed::Entry(source)));
    }
    if per_layer.is_some() {
        entry_ids.push(intern(Graphed::PerLayer));
    }
    let mut once_staged: Vec<(u32, OnceStage, u64)> = Vec::new();
    let mut run_entries: Vec<(usize, StagedClass, u32)> = Vec::new();
    for (index, staged) in enumeration
        .sealing
        .iter()
        .copied()
        .chain(enumeration.sharing.iter().map(|&(index, class, _)| (index, class)))
    {
        let id = intern(Graphed::Block(outline.first_of_shape(index), outline.block_topology(index, staged)));
        if let Stage::Once(once) = staged.1 {
            once_staged.push((id, once, staged.0.0));
        }
        run_entries.push((index, staged, id));
    }
    for (index, staged) in enumeration
        .untapped_sealing
        .iter()
        .copied()
        .chain(enumeration.untapped_sharing.iter().map(|&(index, class, _)| (index, class)))
    {
        let topology = outline.block_topology(index, staged);
        let graphed = match untapped_holders[index].expect("an untapped graph is a tapped block's") {
            Holder::Block(block) => Graphed::Block(outline.first_of_shape(block), topology),
            Holder::Untapped(first) => Graphed::Untapped(first, topology),
        };
        let id = intern(graphed);
        run_entries.push((index, staged, id));
    }
    let launch_runs = LaunchRuns::of(served, stage_axes_fn, run_entries);
    let windows = load.expert_bank().map_or(1, crate::ExpertBankPlan::windows);
    let k = graphed_table.len();
    let mut most = vec![0u64; k];
    let mut decode = vec![0u64; k];
    let mut runs = vec![0u64; k];
    for &class in &enumeration.launch_classes {
        let direct_launch = load.target_prefill_submission(class.0, limits)
            == crate::programs::graph::SubmissionMode::Direct;
        runs.fill(0);
        if !direct_launch {
            for &id in &entry_ids {
                runs[id as usize] += 1;
            }
        }
        for &id in launch_runs.of_class(class, passes, windows) {
            let launch_graphed = match graphed_table[id as usize] {
                Graphed::Block(_, (_, _, _, Stage::Once(_), _)) => true,
                Graphed::Entry(_)
                | Graphed::PerLayer
                | Graphed::Block(..)
                | Graphed::Untapped(..) => !direct_launch,
            };
            if launch_graphed {
                runs[id as usize] += 1;
            }
        }
        let is_decode = decode_launch(class, limits) && !direct_launch;
        for i in 0..k {
            let count = runs[i];
            if count > most[i] {
                most[i] = count;
            }
            if is_decode && count > decode[i] {
                decode[i] = count;
            }
        }
    }
    let overflow = || GraphError::from("a target family's graph census overflows");
    let direct_once = load.direct_prefill_once();
    let recorded = |graphed: Graphed| -> Result<GraphCensus, GraphError> {
        let layout = match graphed {
            Graphed::Entry(source) => &entries[&source],
            Graphed::PerLayer => per_layer.ok_or("a per-layer run has no layout")?,
            Graphed::Block(index, topology) => {
                if direct_once && matches!(topology.3, Stage::Once(_)) {
                    return Ok(GraphCensus::default());
                }
                &by_holder[&(Holder::Block(index), topology)].layout
            }
            Graphed::Untapped(index, topology) => {
                if direct_once && matches!(topology.3, Stage::Once(_)) {
                    return Ok(GraphCensus::default());
                }
                &by_holder[&(Holder::Untapped(index), topology)].layout
            }
        };
        Ok(layout.storage_bytes().recorded)
    };
    let chain = |launches: usize| {
        if direct_once {
            return Ok(GraphCensus::default());
        }
        let further: HashMap<(OnceStage, u64), u64> =
            chained_once_runs(passes, launches, windows).into_iter().collect();
        let mut runs = vec![0u64; graphed_table.len()];
        for &(id, once, rows) in &once_staged {
            if let Some(&count) = further.get(&(once, rows)) {
                runs[id as usize] += count;
            }
        }
        runs.iter().enumerate().filter(|&(_, &count)| count > 0).try_fold(
            GraphCensus::default(),
            |census, (id, &count)| {
                census
                    .plus(recorded(graphed_table[id])?.times(count).ok_or_else(overflow)?)
                    .ok_or_else(overflow)
            },
        )
    };
    let chained = match outline.backend.graphs_update_in_flight() {
        true => Vec::new(),
        false => (2..=limits.chain_capacity.get())
            .map(chain)
            .collect::<Result<Vec<_>, _>>()?,
    };
    let mut order: Vec<usize> = (0..graphed_table.len()).filter(|&i| most[i] > 0).collect();
    order.sort_unstable_by_key(|&i| graphed_table[i]);
    let ref_graphs = order
        .into_iter()
        .map(|i| {
            Ok(LaunchedGraph {
                graph: recorded(graphed_table[i])?,
                pinned_runs: decode[i],
                runs: most[i],
            })
        })
        .collect::<Result<Vec<_>, GraphError>>()?;
    let ref_graphs = LaunchGraphs::of(ref_graphs, chained).ok_or_else(overflow)?;
    debug_assert_eq!(
        composition.graphs, ref_graphs,
        "TargetFamilyComposition graphs diverged from enumerate_block_graphs"
    );
    Ok(())
}

#[cfg(test)]
mod cache_scope_tests {
    use super::{EntryScope, LayoutsScope, PerLayerScope, PerLayerWeightKey};
    use crate::planning::Holding;
    use crate::PerLayerEntryBinding;
    use seismic::{BackendName, Element};

    #[test]
    fn entry_scope_distinguishes_holding_and_source_element() {
        let base = EntryScope {
            copies_token_rows: false,
            notifies_selection: false,
            keeps_token_rows: false,
            fronts: false,
            target_table: Some((vec![1024, 256], Element::f16(), Element::bf16(), Holding::Whole, None)),
        };
        let banked_zero = EntryScope {
            target_table: Some((
                vec![1024, 256],
                Element::f16(),
                Element::bf16(),
                Holding::Banked { group: 0 },
                None,
            )),
            ..base.clone()
        };
        let banked_one = EntryScope {
            target_table: Some((
                vec![1024, 256],
                Element::f16(),
                Element::bf16(),
                Holding::Banked { group: 1 },
                None,
            )),
            ..base.clone()
        };
        let different_source = EntryScope {
            target_table: Some((vec![1024, 256], Element::bf16(), Element::bf16(), Holding::Whole, None)),
            ..base.clone()
        };
        let scaled = EntryScope {
            target_table: Some((
                vec![1024, 256],
                Element::f16(),
                Element::bf16(),
                Holding::Whole,
                Some(vec![1024]),
            )),
            ..base.clone()
        };
        assert_eq!(base, base.clone());
        assert_ne!(base, banked_zero);
        assert_ne!(banked_zero, banked_one);
        assert_ne!(base, different_source);
        assert_ne!(base, scaled);
    }

    #[test]
    fn layouts_scope_distinguishes_per_layer_binding_and_weights() {
        let binding_a = PerLayerEntryBinding {
            hidden: 256,
            layers: 4,
            width: 64,
            table_source: Element::bf16(),
            table: Element::bf16(),
            projection: Element::bf16(),
            norm: Element::f32(),
            activation: Element::bf16(),
        };
        let binding_b = PerLayerEntryBinding {
            projection: Element::f16(),
            ..binding_a
        };
        let proj_a = PerLayerWeightKey {
            resident: Element::bf16(),
            shape: vec![256, 256],
            scale_extent: 0,
            bound: 0,
        };
        let proj_b = PerLayerWeightKey {
            shape: vec![512, 256],
            ..proj_a.clone()
        };
        let norm = PerLayerWeightKey {
            resident: Element::f32(),
            shape: vec![64],
            scale_extent: 0,
            bound: 0,
        };
        let base = LayoutsScope {
            backend: BackendName::Cpu,
            row_classes: vec![1, 16],
            max_slots: 1,
            max_segments: 4,
            per_layer: Some(PerLayerScope {
                binding: binding_a,
                projection: Some(proj_a.clone()),
                norm: Some(norm.clone()),
            }),
        };
        let different_binding = LayoutsScope {
            per_layer: Some(PerLayerScope {
                binding: binding_b,
                projection: Some(proj_a),
                norm: Some(norm.clone()),
            }),
            ..base.clone()
        };
        let different_weight = LayoutsScope {
            per_layer: Some(PerLayerScope {
                binding: binding_a,
                projection: Some(proj_b),
                norm: Some(norm),
            }),
            ..base.clone()
        };
        assert_eq!(base, base.clone());
        assert_ne!(base, different_binding);
        assert_ne!(base, different_weight);
    }

    #[test]
    fn chained_once_runs_closed_form_matches_exhaustive_merge_sets() {
        use super::super::classes::{Passes, chained_once_runs};
        use crate::operators::routed::split::OnceStage;

        for max_launches in 1..=16usize {
            let passes = Passes { region: 512, launches: max_launches };
            for launches in 0..=40usize {
                for windows in 1..=3u64 {
                    let mut most = vec![0u64; max_launches + 1];
                    for merged in 1..=launches {
                        let singles = launches - merged;
                        let full = merged / max_launches;
                        let rest = merged % max_launches;
                        let of_length = |length: usize| {
                            usize::from(length == 1) * singles
                                + usize::from(length == max_launches) * full
                                + usize::from(length == rest)
                        };
                        for length in [1, max_launches, rest].into_iter().filter(|&l| l > 0) {
                            most[length] = most[length].max(of_length(length) as u64);
                        }
                    }
                    let expected: Vec<((OnceStage, u64), u64)> = most
                        .into_iter()
                        .enumerate()
                        .skip(1)
                        .map(|(length, count)| {
                            let base = if length == 1 { windows } else { 1 };
                            ((OnceStage::Pass, passes.of_chain(length)), (count * windows).saturating_sub(base))
                        })
                        .chain([(
                            (OnceStage::Fill, passes.rows()),
                            (launches as u64 * windows).saturating_sub(windows),
                        )])
                        .filter(|&(_, further)| further > 0)
                        .collect();
                    assert_eq!(
                        chained_once_runs(passes, launches, windows),
                        expected,
                        "mismatch at max_launches={max_launches}, launches={launches}, windows={windows}"
                    );
                }
            }
        }
    }

    /// Structural regression for BUG-019: even when a target family legitimately
    /// exceeds 65,535 distinct `Graphed` layouts (`36` distinct block shapes ×
    /// `2048` `OnceStage::Pass` lengths = `73,728+`), `checked_target_family`
    /// and its debug `verify_composition_against_enumeration` check must both
    /// succeed without overflowing `u16`.
    #[test]
    fn checked_target_family_exceeds_u16_distinct_graphed_layouts() {
        use crate::planning::fixtures::{
            LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition,
        };
        use crate::{
            ComponentSelection, ExecutionPath, ModelLoadPlan, PassLaunches, PlannedMethod,
            ResourceCapacity, ResourceLimits, ResourcePlanner, resident_layout,
        };
        use magnitude_family_contracts::Operator;
        use magnitude_state::KvCodec;
        use std::num::NonZeroUsize;

        let mut definition = routed_fixture_definition(RoutedShape {
            layers: 36,
            experts: 16,
            selected: 2,
            hidden: 256,
            intermediate: 128,
        });
        definition.decoder.context_limit = 1_048_576;
        // Distinct attention scale per block gives 36 distinct `BlockGraphShape`s
        // while keeping a single shared `OnceGraphShape` (feed-forward only).
        for (i, block) in definition.decoder.blocks.iter_mut().enumerate() {
            if let Operator::Attention(attn) = &mut block.sublayers[0].op {
                attn.scale *= 1.0 + (i as f64) * 1e-4;
            }
        }
        let manifest = gemma_moe_fixture_manifest(&definition);
        let backend = BackendName::Metal;
        let places = 2048usize;
        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            chain_capacity: NonZeroUsize::new(places).unwrap(),
            ..LIMITS
        };
        let load = ModelLoadPlan::derive(
            &manifest,
            &definition,
            ComponentSelection { head: false, vision: false },
            resident_layout(ExecutionPath::Native, backend),
            PlannedMethod::Plain,
            limits,
        )
        .unwrap();
        let capacity = ResourceCapacity {
            domain_bytes: 32u64 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            KvCodec::Dense,
            limits,
            capacity,
        )
        .unwrap();
        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let pass = PassLaunches::new(NonZeroUsize::new(places).unwrap());
        let checked = super::checked_target_family(
            backend,
            &load,
            &definition.decoder,
            &state,
            plan.target(),
            limits,
            pass,
        )
        .expect("certifying >65,535 distinct graphed layouts must not overflow u16");
        assert_eq!(checked.group_demand.most(), pass);
    }

    #[test]
    fn certified_engram_graphs_hold_no_copy_of_the_token_map() {
        use crate::planning::fixtures::{LIMITS, engram_fixture_definition, stored_table_manifest};
        use crate::{
            ComponentSelection, ExecutionPath, ModelLoadPlan, PassLaunches, PlannedMethod,
            ResourceCapacity, ResourcePlanner, resident_layout,
        };
        use magnitude_family_contracts::Operator;
        use magnitude_state::KvCodec;
        use std::sync::Arc;

        let definition = engram_fixture_definition();
        let map = definition
            .decoder
            .blocks
            .iter()
            .flat_map(|block| &block.sublayers)
            .find_map(|sublayer| match &sublayer.op {
                Operator::NGramInput(ngram) => ngram.hash.token_map.clone(),
                _ => None,
            })
            .expect("the fixture's Engram input hashes mapped tokens");
        let load = ModelLoadPlan::derive(
            &stored_table_manifest(&definition),
            &definition,
            ComponentSelection { head: false, vision: false },
            resident_layout(ExecutionPath::Native, BackendName::Cuda),
            PlannedMethod::Plain,
            LIMITS,
        )
        .unwrap();
        let state = ResourcePlanner::state_plan(
            &definition,
            &load,
            PlannedMethod::Plain,
            KvCodec::Dense,
            LIMITS,
            ResourceCapacity {
                domain_bytes: 1 << 30,
                tensor_operations: crate::TensorOperations::Absent,
                allocations: seismic::NativeAllocations::EXACT,
            },
        )
        .unwrap();
        let plan = load.program_plan(&definition, KvCodec::Dense).unwrap();
        let holders = Arc::strong_count(map.le_bytes());
        let certified = super::checked_target_family(
            BackendName::Cuda,
            &load,
            &definition.decoder,
            &state,
            plan.target(),
            LIMITS,
            PassLaunches::whole_chain(LIMITS),
        )
        .unwrap();
        let shared = Arc::strong_count(map.le_bytes()) - holders;
        assert!(shared > 1, "the certified graphs share {shared} token maps with their definition");
        drop(certified);
        assert_eq!(Arc::strong_count(map.le_bytes()), holders);
    }

    /// Regression for issue #808: on windowed + pooled-indexer models (like
    /// DeepSeek-V4.1-Flash), `LayerRef::Target(block)` is a context-invariant
    /// 128-row sliding window while the pooled history and sparse-indexer row
    /// tiling grow with `context_limit`. Reusing `FamilyLayouts` via
    /// `certify_with_cache` across `32K` (`tile_tag = 0`) and `262K`
    /// (`tile_tag >= 2`, crossing `INDEXER_SCORE_TILE_BUDGET_BYTES`) must
    /// distinguish both `BlockStateShape::pooled` and `BlockGraphShape::tiling`
    /// instead of hitting a stale `32K` layout and failing with
    /// `has no certified layout`.
    #[test]
    fn certify_with_cache_handles_windowed_pooled_indexer_across_tile_boundary() {
        use super::super::classes::FamilyOutline;
        use super::{CheckedTargetFamily, checked_target_family};
        use crate::operators::attention::tests::selected::{CompressedForm, SMALL_POOL, compressed};
        use crate::operators::routed::split::{RunStage, Stage};
        use crate::{
            ComponentSelection, ExecutionPath, ModelLoadPlan, PassLaunches, PlannedMethod,
            ResourceCapacity, ResourceLimits, ResourcePlanner, resident_layout,
        };
        use magnitude_state::KvCodec;
        use std::num::NonZeroUsize;

        let limits = ResourceLimits {
            max_launch_rows: 512,
            max_prefill_rows: 512,
            ..crate::planning::fixtures::LIMITS
        };
        let capacity = ResourceCapacity {
            domain_bytes: 32u64 << 30,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        };
        let backend = BackendName::Metal;
        let pass = PassLaunches::new(NonZeroUsize::MIN);

        for form in [CompressedForm::FullAndReuse, SMALL_POOL] {
            let (mut def_small, manifest) = compressed(form);
            def_small.decoder.context_limit = 32_768;
            let mut def_large = def_small.clone();
            def_large.decoder.context_limit = 262_144;

            let load = ModelLoadPlan::derive(
                &manifest,
                &def_small,
                ComponentSelection { head: false, vision: false },
                resident_layout(ExecutionPath::Native, backend),
                PlannedMethod::Plain,
                limits,
            )
            .unwrap();
            let state_small = ResourcePlanner::state_plan(
                &def_small,
                &load,
                PlannedMethod::Plain,
                KvCodec::Dense,
                limits,
                capacity,
            )
            .unwrap();
            let state_large = ResourcePlanner::state_plan(
                &def_large,
                &load,
                PlannedMethod::Plain,
                KvCodec::Dense,
                limits,
                capacity,
            )
            .unwrap();
            let plan_small = load.program_plan(&def_small, KvCodec::Dense).unwrap();
            let plan_large = load.program_plan(&def_large, KvCodec::Dense).unwrap();

            let outline_small = FamilyOutline::of(
                backend,
                &load,
                &def_small.decoder,
                &state_small,
                plan_small.target(),
                limits,
            )
            .unwrap();
            let outline_large = FamilyOutline::of(
                backend,
                &load,
                &def_large.decoder,
                &state_large,
                plan_large.target(),
                limits,
            )
            .unwrap();
            assert_eq!(
                outline_small.tile_tag(0, 512, false, Stage::Run(RunStage::Whole)),
                0,
                "{form:?}: 32K must be untiled (tile_tag = 0)"
            );
            assert!(
                outline_large.tile_tag(0, 512, false, Stage::Run(RunStage::Whole)) >= 2,
                "{form:?}: 262K must cross INDEXER_SCORE_TILE_BUDGET_BYTES (tile_tag >= 2)"
            );
            assert_ne!(
                outline_small.shapes[0], outline_large.shapes[0],
                "{form:?}: block 0 shape must distinguish 32K vs 262K pooled state and tiling"
            );
            assert_ne!(
                outline_small.shapes[1], outline_large.shapes[1],
                "{form:?}: block 1 shape must distinguish 32K vs 262K pooled state"
            );

            let small_checked = checked_target_family(
                backend,
                &load,
                &def_small.decoder,
                &state_small,
                plan_small.target(),
                limits,
                pass,
            )
            .unwrap();
            let reused_large = CheckedTargetFamily::certify_with_cache(
                &small_checked.cache_handle(),
                backend,
                &load,
                &def_large.decoder,
                &state_large,
                plan_large.target(),
                limits,
                pass,
            )
            .unwrap_or_else(|err| {
                panic!("{form:?}: certify_with_cache failed across 32K -> 262K tile transition: {err}")
            });
            let cold_large = checked_target_family(
                backend,
                &load,
                &def_large.decoder,
                &state_large,
                plan_large.target(),
                limits,
                pass,
            )
            .unwrap();
            assert_eq!(reused_large.resources.storage, cold_large.resources.storage);
            assert_eq!(reused_large.prefill_arena, cold_large.prefill_arena);
            assert_eq!(reused_large.group_demand, cold_large.group_demand);
        }
    }
}
