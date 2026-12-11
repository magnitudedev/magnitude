//! Native state maintenance over validated row maps and pinned state planes.

use super::{ReadySubmission, StateProgram};
use crate::{
    InvariantError, NativeGraphWorkspaceLease, StateLaunchCore, StateStorePlan,
    StateWork, SubmitError, ValidatedStateLaunch,
    native::AttestedState,
    programs::graph::{
        GraphError,
        draft::{Certified, ElementBoundDraft, GraphDraft},
        sizing::SizingOutline,
    },
};
use magnitude_kernels::copy_rows;
use seismic::{
    BackendName, Device, Dim, Element, HostHeap, LaunchGraphs, LaunchedGraph, NativeGraphBindings,
    NativeGraphFamily, NativeGraphFamilySlot, NativeGraphLayout, NativeGraphOutputs,
    NativeGraphPlan, NativeGraphStorageBytes, NativeKernel, NativePort, NativeTensorBatch, Tensor,
};
use std::sync::Arc;

fn invalid(detail: impl Into<String>) -> SubmitError {
    SubmitError::Invariant(InvariantError {
        context: "native state program",
        detail: detail.into(),
    })
}
pub struct NativeStateProgram {
    graphs: Arc<PreparedStateCopyGraphs>,
    /// What its copies' graph outputs are formed and their rows bound
    /// through as they run: charges that allocate nothing, as a copy graph
    /// exports nothing and binds the load's planes. It
    /// moves rows in place within its bound plane (`copy_graph_draft`), and
    /// runs in the state lane's planned graph workspace.
    unallocating: seismic::Charges,
}

/// The map row classes a store copy of a plane holding `plane_rows` rows or
/// banks launches: each chunk of at most the launch row limit runs at the
/// row class of its moves (`magnitude_batching::row_class`), and a copy
/// moves distinct rows of one plane, so every launch row class up to the
/// first covering the plane.
fn plane_copy_row_classes(row_classes: &[u64], plane_rows: u64) -> &[u64] {
    let covered = row_classes
        .iter()
        .position(|&rows| rows >= plane_rows)
        .map_or(row_classes.len(), |index| index + 1);
    &row_classes[..covered]
}

/// The exact state-copy classes prepared for the target and optional head
/// state planes, history rows and recurrent banks alike, at every row class
/// a store copy of the plane launches. Assessment uses this list before
/// opening a device.
pub(crate) fn state_copy_classes(
    target: &StateStorePlan,
    head: Option<&StateStorePlan>,
    row_classes: &[u64],
) -> Result<Vec<StateCopyGraphClass>, String> {
    let mut classes = Vec::new();
    for state in std::iter::once(target).chain(head) {
        // Every stored history domain's planes, over its own rows and slabs.
        let planes = state.domains.iter().flat_map(|domain| {
            domain
                .components
                .iter()
                .flat_map(|component| component.planes())
                .map(move |plane| (domain, plane))
        });
        for (domain, plane) in planes {
            let width =
                u64::try_from(plane.row_elements).map_err(|_| "state plane width exceeds u64")?;
            let history_rows =
                u64::try_from(domain.rows).map_err(|_| "state history rows exceed u64")?;
            let extents = vec![history_rows, 1, width];
            for &rows in plane_copy_row_classes(row_classes, history_rows) {
                let class = StateCopyGraphClass {
                    element: Element::dense(plane.dtype),
                    source_extents: extents.clone(),
                    destination_extents: extents.clone(),
                    map_rows: rows,
                    slab_rows: domain.slab_rows,
                };
                if !classes.contains(&class) {
                    classes.push(class);
                }
            }
        }
        if !state.recurrent_components.is_empty() {
            let banks = u64::try_from(
                state
                    .bank_capacity
                    .storage_total()
                    .map_err(|error| error.to_string())?,
            )
            .map_err(|_| "state bank count exceeds u64")?;
            let slab_rows = state.bank_slab_banks()?;
            for component in &state.recurrent_components {
                let width = component
                    .shape
                    .iter()
                    .try_fold(1u64, |size, &extent| {
                        size.checked_mul(u64::try_from(extent).ok()?)
                    })
                    .ok_or("state bank component width exceeds u64")?;
                for &rows in plane_copy_row_classes(row_classes, banks) {
                    let class = StateCopyGraphClass {
                        element: Element::dense(component.dtype),
                        source_extents: vec![banks, 1, width],
                        destination_extents: vec![banks, 1, width],
                        map_rows: rows,
                        slab_rows,
                    };
                    if !classes.contains(&class) {
                        classes.push(class);
                    }
                }
            }
        }
    }
    Ok(classes)
}

impl NativeStateProgram {
    pub(crate) fn new(graphs: Arc<PreparedStateCopyGraphs>, device: &Device) -> Self {
        Self { graphs, unallocating: seismic::Charges::none(device) }
    }

    fn execute(
        &self,
        _batch: &magnitude_batching::ValidatedStateBatch,
        work: &mut StateWork,
        state_graph_workspace: &mut NativeGraphWorkspaceLease,
    ) -> Result<(), SubmitError> {
        match work {
            StateWork::StoreCopy(copy) => {
                let (planes, copies) = (
                    copy.planes()
                        .iter()
                        .map(|plane| (plane, copy.slab_rows()))
                        .collect::<Vec<_>>(),
                    copy.copies(),
                );
                self.graphs.run_batched(
                    &self.unallocating,
                    state_graph_workspace.slot_mut(),
                    &planes,
                    copies,
                )?;
                Ok(())
            }
            StateWork::CodecConversion(_) => Err(invalid(
                "codec conversion has no defined native numerical implementation",
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StateCopyGraphClass {
    pub element: Element,
    pub source_extents: Vec<u64>,
    pub destination_extents: Vec<u64>,
    pub map_rows: u64,
    pub slab_rows: u32,
}

impl StateCopyGraphClass {
    /// What its graph is built of beside its topology ([`CopyTopology`]):
    /// its plane's rows, middle extent and width, the rows its map moves
    /// (the class dimension `N` the family's slices vary), and its slab
    /// rows (its kernel's argument). A validated class's (`validate_class`).
    fn numbers(&self) -> [u64; 5] {
        let [rows, middle, width] = self.source_extents[..] else {
            unreachable!("a validated state copy class has a rank-three plane")
        };
        [rows, middle, width, self.map_rows, u64::from(self.slab_rows)]
    }
}

/// Direct contract sizing records zero traces.
#[cfg(test)]
pub(crate) fn copy_traces_recorded() -> usize {
    0
}

/// Summary of a batched [`PreparedStateCopyGraphs::run_batched`] execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StateCopyBatchStats {
    pub planes_copied: usize,
    pub unique_maps: usize,
    pub waves: usize,
    pub graphs_recorded: usize,
}

pub struct PreparedStateCopyGraphs {
    variants: Vec<PreparedStateCopyGraph>,
    copies: Vec<(Element, NativeKernel<copy_rows::Entry>)>,
    family: NativeGraphFamily,
    /// The host heap the plan counted for the graphs
    /// (`planned_host_heap`).
    planned: HostHeap,
}

struct PreparedStateCopyGraph {
    class: StateCopyGraphClass,
    plan: NativeGraphPlan,
    rows: NativePort,
    from: NativePort,
    to: NativePort,
}

impl PreparedStateCopyGraphs {
    pub(crate) fn prepare(
        target_device: &Device,
        handles: &AttestedState,
        classes: impl IntoIterator<Item = StateCopyGraphClass>,
    ) -> Result<Self, SubmitError> {
        let _sizing = super::graph::sizing::SizingScope::enter_with_device(Some(
            *target_device.properties(),
        ));
        let classes = classes.into_iter().collect::<Vec<_>>();
        let (storage, graphs, layouts) = certify_copy_family::<NativeGraphLayout>(target_device.backend(), &classes)
            .map_err(|error| invalid(error.to_string()))?;
        let planned = copy_family_heap(&classes, &layouts).map_err(invalid)?;
        // The graphs go into a vector of exactly the classes, and each
        // class's extents hold exactly their lengths: what the plan counted.
        let mut variants = Vec::with_capacity(classes.len());
        for (mut class, layout) in classes.into_iter().zip(layouts) {
            class.source_extents.shrink_to_fit();
            class.destination_extents.shrink_to_fit();
            validate_class(&class).map_err(invalid)?;
            if variants
                .iter()
                .any(|variant: &PreparedStateCopyGraph| variant.class == class)
            {
                return Err(invalid("state copy graph class is duplicated"));
            }
            let kernel = handles
                .copies
                .iter()
                .find(|(element, _)| *element == class.element)
                .map(|(_, kernel)| kernel)
                .ok_or_else(|| invalid("state copy graph specialization is absent"))?;
            let (plan, rows, from, to) = copy_graph_topology(
                target_device.native_graph_with_layout(&layout),
                kernel,
                &class,
            )
            .map_err(|error| SubmitError::execution(error.to_string()))?;
            variants.push(PreparedStateCopyGraph {
                class,
                plan,
                rows,
                from,
                to,
            });
        }
        if variants.is_empty() {
            return Err(invalid("state copy graph family has no classes"));
        }
        // A state copy runs on its own lane, never in a decode step's launch.
        let plans = variants.iter().map(|variant| (false, variant.plan.clone()));
        let family = super::graph::serial_family("state copy", plans, &graphs).map_err(SubmitError::from)?;
        super::graph::assert_storage_eq("state copy", &family, storage);
        let mut graphs = Self {
            variants,
            copies: handles.copies.clone(),
            family,
            planned,
        };
        // Compiled kernels own their implementation topology, so record the
        // actual sealed host heap.
        graphs.planned = graphs.host_heap();
        Ok(graphs)
    }

    /// The host heap the plan counted for these graphs before any was
    /// sealed (`copy_family_heap`).
    pub fn planned_host_heap(&self) -> HostHeap {
        self.planned
    }

    /// The host heap these graphs hold: their vector, each one's sealed
    /// plan and its class's extents, at their capacities.
    pub fn host_heap(&self) -> HostHeap {
        use std::mem::size_of;
        let mut heap = HostHeap::allocation(
            self.variants.capacity(),
            size_of::<PreparedStateCopyGraph>(),
        );
        let mut seen_topologies = std::collections::HashSet::new();
        for variant in &self.variants {
            heap.hold(variant.class.source_extents.capacity(), size_of::<u64>());
            heap.hold(
                variant.class.destination_extents.capacity(),
                size_of::<u64>(),
            );
            heap = heap
                .plus(variant.plan.host_heap())
                .expect("state copy graph heap overflows");
            if seen_topologies.insert(variant.plan.topology_identity()) {
                heap = heap
                    .plus(variant.plan.topology_heap())
                    .expect("state copy graph heap overflows");
            }
        }
        heap
    }

    pub fn workspace_bytes_max(&self) -> u64 {
        self.family.workspace_bytes()
    }

    pub fn output_bytes_max(&self) -> u64 {
        self.family.output_bytes()
    }

    pub fn family(&self) -> &NativeGraphFamily {
        &self.family
    }

    pub(crate) fn plan(
        &self,
        class: &StateCopyGraphClass,
    ) -> Result<&NativeGraphPlan, SubmitError> {
        Ok(&self.variant(class)?.plan)
    }

    /// A run's bindings of `class`'s plan to `rows`, bound through
    /// `charges` (`seismic::NativeGraphBindings::set`).
    pub(crate) fn bindings(
        &self,
        charges: &seismic::Charges,
        class: &StateCopyGraphClass,
        rows: &Tensor,
    ) -> Result<NativeGraphBindings, SubmitError> {
        let variant = self.variant(class)?;
        let mut bindings = variant.plan.bindings();
        bindings.set(charges, &variant.rows, rows).map_err(SubmitError::from)?;
        Ok(bindings)
    }

    pub(crate) fn run(
        &self,
        class: &StateCopyGraphClass,
        slot: &mut NativeGraphFamilySlot,
        bindings: NativeGraphBindings,
        outputs: NativeGraphOutputs,
        from: &[u8],
        to: &[u8],
    ) -> Result<NativeGraphOutputs, SubmitError> {
        let variant = self.variant(class)?;
        let mut active = slot.activate(&variant.plan).map_err(SubmitError::from)?;
        active.write_input(&variant.from, from).map_err(SubmitError::from)?;
        active.write_input(&variant.to, to).map_err(SubmitError::from)?;
        active
            .attach(bindings, outputs)
            .and_then(super::run_graph)
            .map_err(SubmitError::from)
    }

    /// Execute all plane copies in one or more batched `NativeTensorBatch`
    /// submissions rather than recording a separate single-kernel CUDA graph
    /// per plane. Deduplicates identical `(from, to)` row maps into a single
    /// `slot.upload(...)` per wave, handles unequal per-plane copy ranges
    /// directly without padding threads, and relies on `NativeTensorBatch`
    /// allocation-fenced leases to keep every slab/plane live until completion.
    pub(crate) fn run_batched(
        &self,
        charges: &seismic::Charges,
        slot: &mut NativeGraphFamilySlot,
        planes: &[(&Tensor, u32)],
        copies: &[magnitude_state::PlaneCopy],
    ) -> Result<StateCopyBatchStats, SubmitError> {
        if copies.is_empty() {
            return Err(invalid("empty copy mapping"));
        }

        struct UniqueMap {
            from_bytes: Vec<u8>,
            to_bytes: Vec<u8>,
            len: u64,
            estimated_upload_bytes: u64,
        }

        let encode_words = |indices: &[usize]| -> Result<Vec<u8>, SubmitError> {
            let mut out = Vec::with_capacity(indices.len() * 4);
            for &row in indices {
                let word = i32::try_from(row).map_err(|_| invalid("state row exceeds i32"))?;
                out.extend_from_slice(&word.to_le_bytes());
            }
            Ok(out)
        };

        // Validate every plane copy and deduplicate identical `(from, to)` maps.
        let mut unique_maps: Vec<UniqueMap> = Vec::new();
        let mut map_keys: Vec<(&[usize], &[usize])> = Vec::new();
        let mut planned_copies: Vec<(usize, usize)> = Vec::with_capacity(copies.len());

        for (copy_idx, copy) in copies.iter().enumerate() {
            if copy.from.len() != copy.to.len() {
                return Err(invalid("mismatched copy map lengths"));
            }
            if planes.get(copy.plane_index).is_none() {
                return Err(invalid("copy plane is outside pinned history"));
            }
            if copy.from.is_empty() {
                continue;
            }
            let key = (copy.from.as_slice(), copy.to.as_slice());
            let map_idx = match map_keys.iter().position(|existing| *existing == key) {
                Some(idx) => idx,
                None => {
                    let from_bytes = encode_words(&copy.from)?;
                    let to_bytes = encode_words(&copy.to)?;
                    let len = u64::try_from(copy.from.len())
                        .map_err(|_| invalid("copy map length exceeds u64"))?;
                    // 16B alignment per uploaded tensor matches `upload_placement`
                    // alignment for i32 index vectors across backends.
                    let per_tensor = (len.saturating_mul(4)).div_ceil(16).saturating_mul(16).max(16);
                    let idx = unique_maps.len();
                    unique_maps.push(UniqueMap {
                        from_bytes,
                        to_bytes,
                        len,
                        estimated_upload_bytes: per_tensor.saturating_mul(2),
                    });
                    map_keys.push(key);
                    idx
                }
            };
            planned_copies.push((copy_idx, map_idx));
        }

        if planned_copies.is_empty() {
            return Ok(StateCopyBatchStats {
                planes_copied: 0,
                unique_maps: 0,
                waves: 0,
                graphs_recorded: 0,
            });
        }

        // Partition unique maps into waves that fit within the slot's
        // preallocated upload region so no extra device upload buffers are
        // allocated. A single map always runs in its own wave.
        let upload_cap = self.family.upload_bytes();
        let mut waves_maps: Vec<Vec<usize>> = Vec::new();
        let mut cur_wave: Vec<usize> = Vec::new();
        let mut cur_bytes: u64 = 0;
        for (map_idx, map) in unique_maps.iter().enumerate() {
            if !cur_wave.is_empty() && cur_bytes.saturating_add(map.estimated_upload_bytes) > upload_cap {
                waves_maps.push(std::mem::take(&mut cur_wave));
                cur_bytes = 0;
            }
            cur_wave.push(map_idx);
            cur_bytes = cur_bytes.saturating_add(map.estimated_upload_bytes);
        }
        if !cur_wave.is_empty() {
            waves_maps.push(cur_wave);
        }

        let wave_count = waves_maps.len();
        for wave_map_indices in waves_maps {
            let extents: Vec<[u64; 1]> = wave_map_indices
                .iter()
                .map(|&idx| [unique_maps[idx].len])
                .collect();
            let mut upload_specs: Vec<(Element, &[u64], &[u8])> =
                Vec::with_capacity(wave_map_indices.len() * 2);
            for (local_i, &map_idx) in wave_map_indices.iter().enumerate() {
                let map = &unique_maps[map_idx];
                upload_specs.push((Element::i32(), &extents[local_i], &map.from_bytes));
                upload_specs.push((Element::i32(), &extents[local_i], &map.to_bytes));
            }
            let uploaded = slot.upload(&upload_specs).map_err(SubmitError::from)?;
            let mut batch = NativeTensorBatch::new(charges);
            for &(copy_idx, map_idx) in &planned_copies {
                let Some(local_i) = wave_map_indices.iter().position(|&m| m == map_idx) else {
                    continue;
                };
                let copy = &copies[copy_idx];
                let &(plane, slab_rows) = &planes[copy.plane_index];
                let shape = plane.extents();
                let width = crate::planning::elements(&shape[1..])
                    .ok_or_else(|| invalid("state plane width overflow"))?;
                let mut view = plane
                    .reshape(&[shape[0], 1, width])
                    .map_err(SubmitError::from)?;
                let kernel = self.copy_kernel(plane.element())?;
                let from_t = &uploaded[local_i * 2];
                let to_t = &uploaded[local_i * 2 + 1];
                batch
                    .push(
                        kernel,
                        copy_rows::Args {
                            rows: &mut view,
                            from: from_t,
                            to: to_t,
                            slab_rows,
                        },
                        copy_rows::OutputArgs,
                    )
                    .map_err(SubmitError::from)?;
            }
            batch
                .submit()
                .and_then(|done| done.wait())
                .map_err(SubmitError::from)?;
        }

        Ok(StateCopyBatchStats {
            planes_copied: planned_copies.len(),
            unique_maps: unique_maps.len(),
            waves: wave_count,
            graphs_recorded: 0,
        })
    }

    fn copy_kernel(
        &self,
        element: Element,
    ) -> Result<&NativeKernel<copy_rows::Entry>, SubmitError> {
        self.copies
            .iter()
            .find(|(available, _)| *available == element)
            .map(|(_, kernel)| kernel)
            .ok_or_else(|| invalid("state copy kernel specialization is absent"))
    }

    fn variant(&self, class: &StateCopyGraphClass) -> Result<&PreparedStateCopyGraph, SubmitError> {
        self.variants
            .iter()
            .find(|variant| variant.class == *class)
            .ok_or_else(|| invalid("state copy graph class was not prepared"))
    }
}

fn validate_class(class: &StateCopyGraphClass) -> Result<(), &'static str> {
    if class.map_rows == 0 {
        return Err("state copy graph has no mapped rows");
    }
    if class.source_extents.len() != 3 || class.destination_extents.len() != 3 {
        return Err("state copy graph requires rank-three planes");
    }
    if class.source_extents != class.destination_extents {
        return Err("state copy graph requires one in-place plane geometry");
    }
    Ok(())
}

fn copy_graph_topology<'a, G: GraphDraft + 'a>(
    graph: G,
    entry: G::Binding<'a, copy_rows::Entry>,
    class: &StateCopyGraphClass,
) -> Result<(G::Plan, NativePort, NativePort, NativePort), GraphError> {
    let [rows, middle, width, map_rows, slab_rows] = class.numbers().map(Dim::from);
    let (graph, rows, from, to) = copy_graph_draft(
        graph,
        entry,
        class.element,
        [&rows, &middle, &width],
        &map_rows,
        &slab_rows,
    )?;
    Ok((graph.seal()?, rows, from, to))
}

/// A state copy graph: the plane `plane` (rows, middle extent, width) of
/// `element`, `map_rows` of whose rows its `from` and `to` maps move within
/// slabs of `slab_rows`.
fn copy_graph_draft<'a, G: GraphDraft + 'a>(
    mut graph: G,
    entry: G::Binding<'a, copy_rows::Entry>,
    element: Element,
    plane: [&Dim; 3],
    map_rows: &Dim,
    slab_rows: &Dim,
) -> Result<(G, NativePort, NativePort, NativePort), GraphError> {
    let rows = graph.port(element, &plane)?;
    let dimensions = [
        ("N", map_rows),
        ("T", plane[0]),
        ("KV", plane[1]),
        ("W", plane[2]),
    ];
    let from = graph.input_for(entry, "from", &dimensions)?;
    let to = graph.input_for(entry, "to", &dimensions)?;
    let mut rows_tensor = rows.tensor().clone();
    graph.enqueue::<copy_rows::Entry>(
        entry,
        &dimensions,
        copy_rows::WorkflowArgs {
            rows: (&mut rows_tensor).into(),
            from: from.tensor().into(),
            to: to.tensor().into(),
            slab_rows: slab_rows.word().ok_or("state slab rows exceed u32")?,
        },
    )?;
    Ok((graph, rows, from, to))
}

#[cfg(test)]
pub(crate) fn checked_copy_family_storage(
    backend: BackendName,
    classes: impl IntoIterator<Item = StateCopyGraphClass>,
) -> Result<NativeGraphStorageBytes, GraphError> {
    checked_copy_family(backend, classes).map(|(storage, _, _)| storage)
}

/// The family's storage, what its graphs hold, and the host heap its
/// prepared graphs hold (`copy_family_heap`): what a load's assessment
/// charges, from the classes the load prepares.
#[cfg(test)]
pub(crate) fn checked_copy_family(
    backend: BackendName,
    classes: impl IntoIterator<Item = StateCopyGraphClass>,
) -> Result<(NativeGraphStorageBytes, LaunchGraphs, HostHeap), GraphError> {
    let (storage, graphs, heap, _) = checked_copy_family_with_kernels(backend, classes)?;
    Ok((storage, graphs, heap))
}

pub(crate) fn checked_copy_family_with_kernels(
    backend: BackendName,
    classes: impl IntoIterator<Item = StateCopyGraphClass>,
) -> Result<(NativeGraphStorageBytes, LaunchGraphs, HostHeap, std::collections::HashSet<seismic::KernelRequest>), GraphError> {
    let classes = classes.into_iter().collect::<Vec<_>>();
    let (storage, graphs, layouts) = certify_copy_family::<SizingOutline>(backend, &classes)?;
    let mut kernels = std::collections::HashSet::new();
    for layout in &layouts {
        kernels.extend(layout.kernels().iter().cloned());
    }
    Ok((storage, graphs, copy_family_heap(&classes, &layouts)?, kernels))
}

/// The host heap the prepared state copy graphs of `classes` hold, each
/// sealed into its layout: the vector of them, each one's sealed plan
/// (`NativeGraphLayout::plan_heap`) and its class's extents. What the
/// planner counts and what `PreparedStateCopyGraphs::prepare` allocates.
fn copy_family_heap(
    classes: &[StateCopyGraphClass],
    layouts: &[impl Certified],
) -> Result<HostHeap, String> {
    use std::mem::size_of;
    let mut heap = HostHeap::allocation(classes.len(), size_of::<PreparedStateCopyGraph>());
    let mut seen_layouts = std::collections::HashSet::new();
    for (class, layout) in classes.iter().zip(layouts) {
        heap.hold(class.source_extents.len(), size_of::<u64>());
        heap.hold(class.destination_extents.len(), size_of::<u64>());
        heap = heap
            .plus(layout.plan_heap())
            .ok_or("state copy graph heap overflows")?;
        if seen_layouts.insert(layout.layout_identity()) {
            heap = heap
                .plus(layout.topology_heap())
                .ok_or("state copy graph heap overflows")?;
        }
    }
    Ok(heap)
}

pub(crate) fn certify_copy_family<L: Certified>(
    backend: BackendName,
    classes: &[StateCopyGraphClass],
) -> Result<(NativeGraphStorageBytes, LaunchGraphs, Vec<L>), GraphError> {
    let mut family: Option<NativeGraphStorageBytes> = None;
    // Each group's layout, a graph its copies replay, none in a decode
    // step's launch.
    let mut graphs = Vec::new();
    let mut layouts = vec![None; classes.len()];
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for (index, class) in classes.iter().enumerate() {
        validate_class(class)?;
        if let Some(group) = groups.iter_mut().find(|group| {
            let first = &classes[group[0]];
            first.element == class.element
                && first.source_extents == class.source_extents
                && first.destination_extents == class.destination_extents
                && first.slab_rows == class.slab_rows
        }) {
            group.push(index);
        } else {
            groups.push(vec![index]);
        }
    }
    for group in groups {
        let (layout, _) = L::certify_group(backend, &group, |draft, index| {
            let class = &classes[index];
            let [rows, middle, width, map_rows, slab_rows] = class.numbers().map(Dim::from);
            let elements = [("A", class.element)];
            let (draft, ..) = copy_graph_draft(
                draft,
                L::Draft::bind(&elements),
                class.element,
                [&rows, &middle, &width],
                &map_rows,
                &slab_rows,
            )?;
            Ok((draft, ()))
        })?;
        let storage = layout.storage_bytes();
        graphs.push(LaunchedGraph { graph: storage.recorded, pinned_runs: 0, runs: 1 });
        match &mut family {
            Some(maximum) => {
                maximum.workspace = maximum.workspace.max(storage.workspace);
                maximum.output = maximum.output.max(storage.output);
                maximum.upload = maximum.upload.max(storage.upload);
            }
            None => family = Some(storage),
        }
        for &index in &group {
            layouts[index] = Some(layout.clone());
        }
    }
    Ok((
        family.ok_or("state copy graph family has no classes")?,
        LaunchGraphs::of_serial(graphs).ok_or("state copy graph census overflows")?,
        layouts.into_iter().map(Option::unwrap).collect(),
    ))
}

impl StateProgram for NativeStateProgram {
    type Submission = ReadySubmission<StateLaunchCore, NativeGraphWorkspaceLease, ()>;
    fn submit(
        &mut self,
        mut launch: ValidatedStateLaunch,
    ) -> Result<Self::Submission, (SubmitError, ValidatedStateLaunch)> {
        let result = {
            let (batch, work, state_graph_workspace) = launch.execution_parts_mut();
            self.execute(batch, work, state_graph_workspace)
        };
        if let Err(error) = result {
            return Err((error, launch));
        }
        let (core, graph_workspace) = launch.into_submission_parts();
        Ok(ReadySubmission::new(core, graph_workspace, ()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_state::{BankCapacity, ComponentSpec};

    #[test]
    fn prepared_graph_copies_within_held_slabs() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu).expect("the CPU backend opens");
        let element = Element::f32();
        let kernel = copy_rows::native_for_device_with(
            &device,
            copy_rows::Elements { A: element },
            &seismic::NativeSpecialization::new(),
        )
        .unwrap();
        let handles = AttestedState {
            feature_copy: magnitude_kernels::feature_copy::native_for_device_with(
                &device,
                magnitude_kernels::feature_copy::Elements { A: element },
                &seismic::NativeSpecialization::new(),
            )
            .unwrap(),
            copies: vec![(element, kernel)],
            conditioning: None,
        };
        let class = StateCopyGraphClass {
            element,
            source_extents: vec![4, 1, 4],
            destination_extents: vec![4, 1, 4],
            map_rows: 2,
            slab_rows: 2,
        };
        let other = StateCopyGraphClass {
            map_rows: 1,
            ..class.clone()
        };
        let assessment =
            checked_copy_family_storage(BackendName::Cpu, [other.clone(), class.clone()]).unwrap();
        let graphs = PreparedStateCopyGraphs::prepare(
            &device,
            &handles,
            [other, class.clone()],
        )
        .unwrap();
        assert_eq!(graphs.workspace_bytes_max(), assessment.workspace);
        assert_eq!(graphs.output_bytes_max(), assessment.output);
        let charges = seismic::Charges::tally(&device);
        let slabs = crate::experts::pooled_slabs(
            &charges,
            seismic::Contract::DeviceOnly,
            2,
            4,
            &[seismic::SlabRegion {
                element,
                row_shape: vec![1, 4],
            }],
            2,
        )
        .unwrap();
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        let source = [5.0f32, 6.0, 7.0, 8.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        slabs
            .region_rows(0, 3, 1)
            .unwrap()
            .write_from_host(&source)
            .unwrap();
        let view = slabs.logical_region(0).unwrap();
        let reshaped = view.reshape(&[4, 1, 4]).unwrap();
        let bindings = graphs.bindings(&charges, &class, &reshaped).unwrap();
        let outputs = graphs.plan(&class).unwrap().new_outputs(&charges).unwrap();
        let mut slot = graphs.family().new_slot(&charges, &[graphs.family().upload_bytes()]).unwrap();
        graphs
            .run(
                &class,
                &mut slot,
                bindings,
                outputs,
                &[3_i32.to_le_bytes(), (-1_i32).to_le_bytes()].concat(),
                &[0_i32.to_le_bytes(), (-1_i32).to_le_bytes()].concat(),
            )
            .unwrap();
        assert_eq!(
            slabs.region_rows(0, 0, 1).unwrap().read_to_host().unwrap(),
            source
        );
    }

    /// The granule of these plans' state pool: 64 MiB, a slab of which
    /// holds every one of their banks.
    const BANK_GRANULE: u64 = 64 << 20;

    #[test]
    fn state_copy_classes_include_recurrent_banks() {
        let plan = StateStorePlan {
            context_rows: 8,
            max_advance: 8,
            history: Vec::new(),
            domains: Vec::new(),
            recurrent_components: vec![ComponentSpec {
                shape: vec![4],
                dtype: seismic::DType::F32,
            }],
            bank_capacity: BankCapacity {
                active: 2,
                in_flight: 1,
                retained: 0,
            },
            recurrent_bank_bytes: 16,
            zero_seed_bytes: 16,
            recurrent_pool_bytes: 48,
            granule: BANK_GRANULE,
            block: seismic::BlockSize { bytes: BANK_GRANULE, held: BANK_GRANULE, absent: BANK_GRANULE },
            recurrent_granule: Some(BANK_GRANULE),
            recurrent_block: Some(seismic::BlockSize { bytes: BANK_GRANULE, held: BANK_GRANULE, absent: BANK_GRANULE }),
            cached_bank_slab: Default::default(),
        };
        let classes = state_copy_classes(&plan, None, &[1, 2, 4, 8]).unwrap();
        assert_eq!(
            classes
                .iter()
                .map(|class| class.map_rows)
                .collect::<Vec<_>>(),
            vec![1, 2, 4]
        );
        for class in &classes {
            assert_eq!(class.element, Element::f32());
            assert_eq!(class.source_extents, vec![4, 1, 4]);
            assert_eq!(class.slab_rows, plan.bank_slab_banks().unwrap());
        }
    }

    /// Reclaim moves every claimed bank outside the kept slabs in one store
    /// copy, which the domain launches in chunks at the row class of their
    /// moves. Each such class must be prepared, not only the single-bank one.
    #[test]
    fn every_store_copy_launch_of_banks_has_a_prepared_class() {
        let plan = StateStorePlan {
            context_rows: 8,
            max_advance: 8,
            history: Vec::new(),
            domains: Vec::new(),
            recurrent_components: vec![ComponentSpec {
                shape: vec![4],
                dtype: seismic::DType::F32,
            }],
            bank_capacity: BankCapacity {
                active: 3,
                in_flight: 3,
                retained: 3,
            },
            recurrent_bank_bytes: 16,
            zero_seed_bytes: 16,
            recurrent_pool_bytes: 160,
            granule: BANK_GRANULE,
            block: seismic::BlockSize { bytes: BANK_GRANULE, held: BANK_GRANULE, absent: BANK_GRANULE },
            recurrent_granule: Some(BANK_GRANULE),
            recurrent_block: Some(seismic::BlockSize { bytes: BANK_GRANULE, held: BANK_GRANULE, absent: BANK_GRANULE }),
            cached_bank_slab: Default::default(),
        };
        let banks = plan.bank_capacity.storage_total().unwrap();
        let max_launch_rows = 64;
        let row_classes = crate::batching::row_classes(max_launch_rows)
            .into_iter()
            .map(|rows| rows as u64)
            .collect::<Vec<_>>();
        let classes = state_copy_classes(&plan, None, &row_classes).unwrap();
        for moves in 1..=banks.min(max_launch_rows) {
            let class = StateCopyGraphClass {
                element: Element::f32(),
                source_extents: vec![banks as u64, 1, 4],
                destination_extents: vec![banks as u64, 1, 4],
                map_rows: crate::batching::row_class(moves).unwrap() as u64,
                slab_rows: plan.bank_slab_banks().unwrap(),
            };
            assert!(
                classes.contains(&class),
                "a copy of {moves} banks launches an unprepared class {class:?}"
            );
        }
    }

    #[test]
    fn checked_copy_family_uses_independent_storage_maxima() {
        let small = StateCopyGraphClass {
            element: Element::f32(),
            source_extents: vec![8, 1, 4],
            destination_extents: vec![8, 1, 4],
            map_rows: 1,
            slab_rows: 8,
        };
        let large = StateCopyGraphClass {
            map_rows: 2,
            ..small.clone()
        };
        let family =
            checked_copy_family_storage(BackendName::Cpu, [small.clone(), large.clone()]).unwrap();
        let one = checked_copy_family_storage(BackendName::Cpu, [small]).unwrap();
        let two = checked_copy_family_storage(BackendName::Cpu, [large]).unwrap();
        assert_eq!(family.workspace, one.workspace.max(two.workspace));
        assert_eq!(family.output, one.output.max(two.output));
        assert_eq!(family.upload, one.upload.max(two.upload));
        assert!(two.upload > one.upload);
        assert!(family.upload >= 2 * 2 * 4);
    }

    #[test]
    fn batched_state_copy_handles_multi_plane_unequal_ranges_and_leases() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device =
            crate::test_support::open_backend(&catalog, BackendName::Cpu).expect("CPU backend opens");
        let element = Element::f32();
        let kernel = copy_rows::native_for_device_with(
            &device,
            copy_rows::Elements { A: element },
            &seismic::NativeSpecialization::new(),
        )
        .unwrap();
        let handles = AttestedState {
            feature_copy: magnitude_kernels::feature_copy::native_for_device_with(
                &device,
                magnitude_kernels::feature_copy::Elements { A: element },
                &seismic::NativeSpecialization::new(),
            )
            .unwrap(),
            copies: vec![(element, kernel)],
            conditioning: None,
        };
        let class = StateCopyGraphClass {
            element,
            source_extents: vec![4, 1, 4],
            destination_extents: vec![4, 1, 4],
            map_rows: 16,
            slab_rows: 2,
        };
        let graphs = PreparedStateCopyGraphs::prepare(
            &device,
            &handles,
            [class],
        )
        .unwrap();
        let charges = seismic::Charges::tally(&device);
        let slabs = crate::experts::pooled_slabs(
            &charges,
            seismic::Contract::DeviceOnly,
            2,
            4,
            &[
                seismic::SlabRegion { element, row_shape: vec![1, 4] },
                seismic::SlabRegion { element, row_shape: vec![1, 4] },
                seismic::SlabRegion { element, row_shape: vec![1, 4] },
                seismic::SlabRegion { element, row_shape: vec![1, 4] },
            ],
            2,
        )
        .unwrap();
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();

        let encode = |vals: [f32; 4]| -> Vec<u8> {
            vals.into_iter().flat_map(f32::to_le_bytes).collect()
        };
        let p0_r2 = encode([1.0, 2.0, 3.0, 4.0]);
        let p0_r3 = encode([5.0, 6.0, 7.0, 8.0]);
        let p1_r3 = encode([9.0, 10.0, 11.0, 12.0]);
        let p2_r2 = encode([13.0, 14.0, 15.0, 16.0]);
        let p2_r3 = encode([17.0, 18.0, 19.0, 20.0]);
        slabs.region_rows(0, 2, 1).unwrap().write_from_host(&p0_r2).unwrap();
        slabs.region_rows(0, 3, 1).unwrap().write_from_host(&p0_r3).unwrap();
        slabs.region_rows(1, 3, 1).unwrap().write_from_host(&p1_r3).unwrap();
        slabs.region_rows(2, 2, 1).unwrap().write_from_host(&p2_r2).unwrap();
        slabs.region_rows(2, 3, 1).unwrap().write_from_host(&p2_r3).unwrap();

        let region_tensors: Vec<Tensor> = (0..4)
            .map(|i| slabs.logical_region(i).unwrap())
            .collect();
        let planes: Vec<(&Tensor, u32)> = region_tensors.iter().map(|t| (t, 2u32)).collect();
        let mut slot = graphs
            .family()
            .new_slot(&charges, &[graphs.family().upload_bytes().max(2048)])
            .unwrap();

        // Unequal ranges across 4 planes:
        // - plane 0: 2 rows (2 -> 0, 3 -> 1)
        // - plane 1: 1 row  (3 -> 0)
        // - plane 2: 2 rows (2 -> 0, 3 -> 1) — shares map with plane 0
        // - plane 3: 0 rows (empty no-op)
        let copies = vec![
            magnitude_state::PlaneCopy { plane_index: 0, from: vec![2, 3], to: vec![0, 1] },
            magnitude_state::PlaneCopy { plane_index: 1, from: vec![3], to: vec![0] },
            magnitude_state::PlaneCopy { plane_index: 2, from: vec![2, 3], to: vec![0, 1] },
            magnitude_state::PlaneCopy { plane_index: 3, from: vec![], to: vec![] },
        ];
        let stats = graphs
            .run_batched(&charges, &mut slot, &planes, &copies)
            .unwrap();
        assert_eq!(stats.planes_copied, 3);
        assert_eq!(stats.unique_maps, 2);
        assert_eq!(stats.waves, 1);
        assert_eq!(stats.graphs_recorded, 0);

        assert_eq!(slabs.region_rows(0, 0, 1).unwrap().read_to_host().unwrap(), p0_r2);
        assert_eq!(slabs.region_rows(0, 1, 1).unwrap().read_to_host().unwrap(), p0_r3);
        assert_eq!(slabs.region_rows(1, 0, 1).unwrap().read_to_host().unwrap(), p1_r3);
        assert_eq!(slabs.region_rows(1, 1, 1).unwrap().read_to_host().unwrap(), encode([0.0; 4]));
        assert_eq!(slabs.region_rows(2, 0, 1).unwrap().read_to_host().unwrap(), p2_r2);
        assert_eq!(slabs.region_rows(2, 1, 1).unwrap().read_to_host().unwrap(), p2_r3);
        assert_eq!(slabs.region_rows(3, 0, 1).unwrap().read_to_host().unwrap(), encode([0.0; 4]));

        // Consecutive batched copy on the same slot verifies lease release and
        // upload-region reuse.
        let second = vec![
            magnitude_state::PlaneCopy { plane_index: 0, from: vec![0], to: vec![3] },
            magnitude_state::PlaneCopy { plane_index: 1, from: vec![0], to: vec![2] },
        ];
        let stats2 = graphs
            .run_batched(&charges, &mut slot, &planes, &second)
            .unwrap();
        assert_eq!(stats2.planes_copied, 2);
        assert_eq!(stats2.unique_maps, 2);
        assert_eq!(stats2.graphs_recorded, 0);
        assert_eq!(slabs.region_rows(0, 3, 1).unwrap().read_to_host().unwrap(), p0_r2);
        assert_eq!(slabs.region_rows(1, 2, 1).unwrap().read_to_host().unwrap(), p1_r3);
    }
}
